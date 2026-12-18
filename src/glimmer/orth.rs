// SPDX-License-Identifier: Apache-2.0
//! Non-shear subspace orthogonalization (loomv6 / Order-28) for Muse Glimmer 1.5 LoRA adapters.
//!
//! When training a second adapter (e.g. Register Kit on layers `40..=47`) behind a kept parent
//! adapter (e.g. House Extra on layers `48..=51`), this module:
//! - Builds orthonormal read (`A` row space) and write (`B` column space) union bases from the
//!   parent adapter using twice-iterated modified Gram-Schmidt.
//! - Projects both gradients and post-step `(A, B)` parameters strictly orthogonal to those
//!   unions so overlap stays at numerical zero (`< 1e-12`).
//! - Reports exact Frobenius overlap so sits can assert non-shear mechanically.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use safetensors::tensor::Dtype as StDtype;
use safetensors::SafeTensors;

use crate::glimmer::body::{GlimmerLora, GlimmerLoraGrads, GlimmerLoraMat, LayerLora};
use crate::glimmer::config::GlimmerConfig;

/// Orthonormal column basis `[dim]` vectors stored flat (`n_vecs * dim`).
#[derive(Clone, Debug)]
pub struct OrthoBasis {
    pub dim: usize,
    pub vecs: Vec<Vec<f64>>,
}

impl OrthoBasis {
    pub fn empty(dim: usize) -> Self {
        Self {
            dim,
            vecs: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.vecs.is_empty()
    }

    /// Add a candidate vector using twice-iterated modified Gram-Schmidt.
    /// Drops vectors whose residual norm is below `tol` (linearly dependent).
    pub fn push_vector(&mut self, v: &[f64], tol: f64) {
        assert_eq!(v.len(), self.dim);
        let mut cur = v.to_vec();
        for _ in 0..2 {
            for b in &self.vecs {
                let dot: f64 = cur.iter().zip(b).map(|(x, y)| x * y).sum();
                for (x, y) in cur.iter_mut().zip(b) {
                    *x -= dot * y;
                }
            }
        }
        let norm = cur.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > tol {
            let inv = 1.0 / norm;
            for x in &mut cur {
                *x *= inv;
            }
            self.vecs.push(cur);
        }
    }

    /// Project a vector orthogonal to this basis in place: `v -= U (U^T v)`.
    pub fn project_out_in_place(&self, v: &mut [f64]) {
        assert_eq!(v.len(), self.dim);
        for _ in 0..2 {
            for b in &self.vecs {
                let dot: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
                for (x, y) in v.iter_mut().zip(b) {
                    *x -= dot * y;
                }
            }
        }
    }

    /// Fraction of vector energy lying inside this basis: `||U^T v||^2 / ||v||^2`.
    pub fn energy_overlap(&self, v: &[f64]) -> f64 {
        assert_eq!(v.len(), self.dim);
        let norm_sq: f64 = v.iter().map(|x| x * x).sum();
        if norm_sq <= 1e-30 || self.vecs.is_empty() {
            return 0.0;
        }
        let proj_sq: f64 = self
            .vecs
            .iter()
            .map(|b| {
                let dot: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
                dot * dot
            })
            .sum();
        proj_sq / norm_sq
    }
}

/// Read (`in_dim`) and write (`out_dim`) subspace unions keyed by `(in_dim, out_dim)`.
#[derive(Clone, Debug)]
pub struct OrthSubspace {
    pub read_bases: BTreeMap<usize, OrthoBasis>,
    pub write_bases: BTreeMap<usize, OrthoBasis>,
}

impl OrthSubspace {
    /// Build orthonormal read (`A` rows) and write (`B` columns) union bases from a parent LoRA.
    ///
    /// By default (matching the House Extra -> Register Kit recipe), collects subspaces from
    /// every `o_proj` (and any other active projection) across the parent adapter.
    pub fn from_parent_lora(parent: &GlimmerLora, tol: f64) -> Self {
        let mut read_bases: BTreeMap<usize, OrthoBasis> = BTreeMap::new();
        let mut write_bases: BTreeMap<usize, OrthoBasis> = BTreeMap::new();

        for l in &parent.layers {
            for m in [
                &l.q, &l.k, &l.v, &l.gate, &l.o, &l.ff_gate, &l.ff_up, &l.ff_down,
            ]
            .into_iter()
            .flatten()
            {
                let rb = read_bases
                    .entry(m.in_dim)
                    .or_insert_with(|| OrthoBasis::empty(m.in_dim));
                for r in 0..m.rank {
                    let row: Vec<f64> = m.a[r * m.in_dim..(r + 1) * m.in_dim]
                        .iter()
                        .map(|&x| x as f64)
                        .collect();
                    rb.push_vector(&row, tol);
                }

                let wb = write_bases
                    .entry(m.out_dim)
                    .or_insert_with(|| OrthoBasis::empty(m.out_dim));
                for r in 0..m.rank {
                    let col: Vec<f64> = (0..m.out_dim)
                        .map(|o| m.b[o * m.rank + r] as f64)
                        .collect();
                    wb.push_vector(&col, tol);
                }
            }
        }

        Self {
            read_bases,
            write_bases,
        }
    }

    /// Project LoRA gradients strictly orthogonal to the parent's read/write unions.
    pub fn project_grads(&self, grads: &mut GlimmerLoraGrads, lora: &GlimmerLora) {
        for (lg, ll) in grads.layers.iter_mut().zip(&lora.layers) {
            for (og, om) in [
                (&mut lg.q, &ll.q),
                (&mut lg.k, &ll.k),
                (&mut lg.v, &ll.v),
                (&mut lg.gate, &ll.gate),
                (&mut lg.o, &ll.o),
                (&mut lg.ff_gate, &ll.ff_gate),
                (&mut lg.ff_up, &ll.ff_up),
                (&mut lg.ff_down, &ll.ff_down),
            ] {
                if let (Some(g), Some(m)) = (og, om) {
                    if let Some(rb) = self.read_bases.get(&m.in_dim) {
                        for r in 0..m.rank {
                            rb.project_out_in_place(&mut g.a[r * m.in_dim..(r + 1) * m.in_dim]);
                        }
                    }
                    if let Some(wb) = self.write_bases.get(&m.out_dim) {
                        let mut col = vec![0.0f64; m.out_dim];
                        for r in 0..m.rank {
                            for o in 0..m.out_dim {
                                col[o] = g.b[o * m.rank + r];
                            }
                            wb.project_out_in_place(&mut col);
                            for o in 0..m.out_dim {
                                g.b[o * m.rank + r] = col[o];
                            }
                        }
                    }
                }
            }
        }
    }

    /// Project LoRA parameters `(A, B)` strictly orthogonal to the parent's read/write unions.
    pub fn project_lora(&self, lora: &mut GlimmerLora) {
        lora.for_each_mut(|m| {
            if let Some(rb) = self.read_bases.get(&m.in_dim) {
                let mut row = vec![0.0f64; m.in_dim];
                for r in 0..m.rank {
                    for c in 0..m.in_dim {
                        row[c] = m.a[r * m.in_dim + c] as f64;
                    }
                    rb.project_out_in_place(&mut row);
                    for c in 0..m.in_dim {
                        m.a[r * m.in_dim + c] = row[c] as f32;
                    }
                }
            }
            if let Some(wb) = self.write_bases.get(&m.out_dim) {
                let mut col = vec![0.0f64; m.out_dim];
                for r in 0..m.rank {
                    for o in 0..m.out_dim {
                        col[o] = m.b[o * m.rank + r] as f64;
                    }
                    wb.project_out_in_place(&mut col);
                    for o in 0..m.out_dim {
                        m.b[o * m.rank + r] = col[o] as f32;
                    }
                }
            }
        });
    }

    /// Maximum `(read_overlap, write_overlap)` energy fraction across all active LoRA factors.
    pub fn max_overlap(&self, lora: &GlimmerLora) -> (f64, f64) {
        let mut max_r = 0.0f64;
        let mut max_w = 0.0f64;
        for l in &lora.layers {
            for m in [
                &l.q, &l.k, &l.v, &l.gate, &l.o, &l.ff_gate, &l.ff_up, &l.ff_down,
            ]
            .into_iter()
            .flatten()
            {
                if let Some(rb) = self.read_bases.get(&m.in_dim) {
                    for r in 0..m.rank {
                        let row: Vec<f64> = m.a[r * m.in_dim..(r + 1) * m.in_dim]
                            .iter()
                            .map(|&x| x as f64)
                            .collect();
                        max_r = max_r.max(rb.energy_overlap(&row));
                    }
                }
                if let Some(wb) = self.write_bases.get(&m.out_dim) {
                    for r in 0..m.rank {
                        let col: Vec<f64> = (0..m.out_dim)
                            .map(|o| m.b[o * m.rank + r] as f64)
                            .collect();
                        max_w = max_w.max(wb.energy_overlap(&col));
                    }
                }
            }
        }
        (max_r, max_w)
    }

    pub fn summary(&self) -> (usize, usize) {
        let n_read: usize = self.read_bases.values().map(|b| b.vecs.len()).sum();
        let n_write: usize = self.write_bases.values().map(|b| b.vecs.len()).sum();
        (n_read, n_write)
    }
}

/// Load a PEFT-layout `adapter_model.safetensors` produced by `glimmer-sft`.
pub fn load_lora_safetensors(path: &Path, cfg: &GlimmerConfig, alpha: f64) -> Result<GlimmerLora> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let st = SafeTensors::deserialize(&bytes)
        .with_context(|| format!("parse safetensors {}", path.display()))?;
    let mut layers = vec![
        LayerLora {
            q: None,
            k: None,
            v: None,
            gate: None,
            o: None,
            ff_gate: None,
            ff_up: None,
            ff_down: None,
        };
        cfg.num_hidden_layers
    ];

    let mut found_rank: Option<usize> = None;
    let suffix_map = [
        ("self_attn.q_proj", 0usize),
        ("self_attn.k_proj", 1),
        ("self_attn.v_proj", 2),
        ("self_attn.gate_proj", 3),
        ("self_attn.o_proj", 4),
        ("mlp.gate_proj", 5),
        ("mlp.up_proj", 6),
        ("mlp.down_proj", 7),
    ];

    for i in 0..cfg.num_hidden_layers {
        for (suffix, slot) in suffix_map {
            let base = format!("base_model.model.model.language_model.layers.{i}.{suffix}");
            let a_name = format!("{base}.lora_A.weight");
            let b_name = format!("{base}.lora_B.weight");
            let has_a = st.tensor(&a_name).is_ok();
            let has_b = st.tensor(&b_name).is_ok();
            if has_a != has_b {
                bail!("unpaired LoRA tensor for {base}");
            }
            if !has_a {
                continue;
            }
            let va = st.tensor(&a_name)?;
            let vb = st.tensor(&b_name)?;
            if va.shape().len() != 2 || vb.shape().len() != 2 {
                bail!("expected 2D LoRA tensors for {base}");
            }
            let rank = va.shape()[0];
            let in_dim = va.shape()[1];
            let out_dim = vb.shape()[0];
            if vb.shape()[1] != rank {
                bail!("rank mismatch in {base}: A has {rank}, B has {}", vb.shape()[1]);
            }
            if let Some(prev) = found_rank {
                if prev != rank {
                    bail!("mixed ranks in {}: saw {prev} and {rank}", path.display());
                }
            } else {
                found_rank = Some(rank);
            }
            let a = tensor_to_f32(&va, &a_name)?;
            let b = tensor_to_f32(&vb, &b_name)?;
            let mat = GlimmerLoraMat {
                in_dim,
                out_dim,
                rank,
                scale: alpha / rank.max(1) as f64,
                a,
                b,
            };
            let ll = &mut layers[i];
            match slot {
                0 => ll.q = Some(mat),
                1 => ll.k = Some(mat),
                2 => ll.v = Some(mat),
                3 => ll.gate = Some(mat),
                4 => ll.o = Some(mat),
                5 => ll.ff_gate = Some(mat),
                6 => ll.ff_up = Some(mat),
                7 => ll.ff_down = Some(mat),
                _ => unreachable!(),
            }
        }
    }

    let rank = found_rank.with_context(|| format!("no LoRA tensors found in {}", path.display()))?;
    Ok(GlimmerLora {
        rank,
        alpha,
        layers,
    })
}

fn tensor_to_f32(v: &safetensors::tensor::TensorView<'_>, name: &str) -> Result<Vec<f32>> {
    match v.dtype() {
        StDtype::F32 => Ok(v
            .data()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        StDtype::BF16 => Ok(v
            .data()
            .chunks_exact(2)
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()),
        StDtype::F16 => Ok(v
            .data()
            .chunks_exact(2)
            .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()),
        other => bail!("unsupported dtype {other:?} for {name}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::body::GlimmerLoraTargets;
    use crate::glimmer::sit::save_lora_safetensors;
    use rand_chacha::rand_core::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn orth_projection_zeros_read_and_write_overlap_with_parent() {
        let cfg = GlimmerConfig::tiny();
        let mut parent =
            GlimmerLora::init_layers(&cfg, 2, 3, 4, 8.0, &GlimmerLoraTargets::o_proj_only(), 11);
        let mut rng = ChaCha8Rng::seed_from_u64(77);
        parent.for_each_mut(|m| {
            for b in &mut m.b {
                *b = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.2;
            }
        });

        let tmp = tempfile::tempdir().unwrap();
        let p_path = tmp.path().join("extra.safetensors");
        save_lora_safetensors(&parent, &p_path).unwrap();
        let reloaded = load_lora_safetensors(&p_path, &cfg, 8.0).unwrap();
        assert_eq!(reloaded.rank, 4);

        let sub = OrthSubspace::from_parent_lora(&reloaded, 1e-10);
        let (nr, nw) = sub.summary();
        assert_eq!(nr, 8, "2 layers x rank 4 read vectors");
        assert_eq!(nw, 8, "2 layers x rank 4 write vectors");

        let mut child =
            GlimmerLora::init_layers(&cfg, 0, 1, 4, 8.0, &GlimmerLoraTargets::o_proj_only(), 22);
        child.for_each_mut(|m| {
            for b in &mut m.b {
                *b = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.2;
            }
        });
        let (or_before, ow_before) = sub.max_overlap(&child);
        assert!(or_before > 1e-2 && ow_before > 1e-2);

        sub.project_lora(&mut child);
        let (or_after, ow_after) = sub.max_overlap(&child);
        assert!(or_after < 1e-11, "read overlap remained {or_after}");
        assert!(ow_after < 1e-11, "write overlap remained {ow_after}");
    }
}
