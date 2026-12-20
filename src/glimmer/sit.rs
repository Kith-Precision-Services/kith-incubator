// SPDX-License-Identifier: Apache-2.0
//! Clean SFT LoRA sit driver (AdamW + PEFT safetensors export) for Muse Glimmer 1.5.
//!
//! Designed for deterministic SFT on known curated datasets (zero teacher scoring required):
//! translates rows via `crate::glimmer::template`, trains LoRA with exact whole-turn masking,
//! and writes HF/PEFT-compatible `adapter_model.safetensors`.

use std::path::Path;

use anyhow::{Context, Result};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use serde::{Deserialize, Serialize};

use crate::glimmer::body::{
    par_for, parallel_workers, GlimmerBackend, GlimmerBody, GlimmerLora, GlimmerLoraGrads,
};
use crate::glimmer::cache::{CachedHiddenRow, GlimmerTail};
use crate::glimmer::orth::OrthSubspace;

/// One pre-tokenized SFT row (`loss_mask` marks supervised assistant tokens).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GlimmerSitRow {
    pub ids: Vec<u32>,
    pub loss_mask: Vec<bool>,
}

/// Hyperparameters for a Glimmer 1.5 LoRA SFT sit.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GlimmerSitConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub grad_clip: f64,
}

impl Default for GlimmerSitConfig {
    fn default() -> Self {
        Self {
            lr: 1e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.0,
            grad_clip: 1.0,
        }
    }
}

struct MatMoments {
    ma: Vec<f64>,
    va: Vec<f64>,
    mb: Vec<f64>,
    vb: Vec<f64>,
}

/// AdamW optimizer state matching a `GlimmerLora` adapter.
pub struct GlimmerAdamW {
    step: u64,
    layers: Vec<[Option<MatMoments>; 8]>,
}

impl GlimmerAdamW {
    pub fn zeros_like(lora: &GlimmerLora) -> Self {
        let layers = lora
            .layers
            .iter()
            .map(|l| {
                let mk = |opt: &Option<crate::glimmer::body::GlimmerLoraMat>| {
                    opt.as_ref().map(|m| MatMoments {
                        ma: vec![0.0; m.a.len()],
                        va: vec![0.0; m.a.len()],
                        mb: vec![0.0; m.b.len()],
                        vb: vec![0.0; m.b.len()],
                    })
                };
                [
                    mk(&l.q),
                    mk(&l.k),
                    mk(&l.v),
                    mk(&l.gate),
                    mk(&l.o),
                    mk(&l.ff_gate),
                    mk(&l.ff_up),
                    mk(&l.ff_down),
                ]
            })
            .collect();
        Self { step: 0, layers }
    }

    pub fn apply(&mut self, lora: &mut GlimmerLora, grads: &GlimmerLoraGrads, cfg: &GlimmerSitConfig) {
        let gnorm = self.grad_norm_sq(grads).sqrt();
        let clip_scale = if cfg.grad_clip > 0.0 && gnorm > cfg.grad_clip {
            cfg.grad_clip / gnorm
        } else {
            1.0
        };
        self.apply_with_clip_scale(lora, grads, cfg, clip_scale);
    }

    pub(crate) fn grad_norm_sq(&self, grads: &GlimmerLoraGrads) -> f64 {
        let total_params: usize = grads
            .layers
            .iter()
            .map(|lg| {
                [&lg.q, &lg.k, &lg.v, &lg.gate, &lg.o, &lg.ff_gate, &lg.ff_up, &lg.ff_down]
                    .into_iter()
                    .filter_map(|o| o.as_ref().map(|g| g.a.len() + g.b.len()))
                    .sum::<usize>()
            })
            .sum();
        let n_workers = parallel_workers(total_params, grads.layers.len(), 262_144);
        if n_workers <= 1 {
            grads
                .layers
                .iter()
                .map(|lg| {
                    let mut s = 0.0f64;
                    for opt in [&lg.q, &lg.k, &lg.v, &lg.gate, &lg.o, &lg.ff_gate, &lg.ff_up, &lg.ff_down] {
                        if let Some(g) = opt {
                            s += g.a.iter().map(|&v| v * v).sum::<f64>();
                            s += g.b.iter().map(|&v| v * v).sum::<f64>();
                        }
                    }
                    s
                })
                .sum()
        } else {
            let chunk = grads.layers.len().div_ceil(n_workers);
            let n_ch = grads.layers.len().div_ceil(chunk);
            let mut partials = vec![0.0f64; n_ch];
            let p_ptr = partials.as_mut_ptr() as usize;
            let gl = &grads.layers;
            par_for(n_ch, |wi| {
                let l0 = wi * chunk;
                let l1 = (l0 + chunk).min(gl.len());
                let mut s = 0.0f64;
                for lg in &gl[l0..l1] {
                    for opt in [&lg.q, &lg.k, &lg.v, &lg.gate, &lg.o, &lg.ff_gate, &lg.ff_up, &lg.ff_down] {
                        if let Some(g) = opt {
                            s += g.a.iter().map(|&v| v * v).sum::<f64>();
                            s += g.b.iter().map(|&v| v * v).sum::<f64>();
                        }
                    }
                }
                unsafe { *(p_ptr as *mut f64).add(wi) = s };
            });
            partials.into_iter().sum()
        }
    }

    pub(crate) fn apply_with_clip_scale(
        &mut self,
        lora: &mut GlimmerLora,
        grads: &GlimmerLoraGrads,
        cfg: &GlimmerSitConfig,
        clip_scale: f64,
    ) {
        self.step += 1;
        let t = self.step as f64;
        let b1 = cfg.beta1;
        let b2 = cfg.beta2;
        let bc1 = 1.0 - b1.powf(t);
        let bc2 = 1.0 - b2.powf(t);

        let total_params: usize = grads
            .layers
            .iter()
            .map(|lg| {
                [&lg.q, &lg.k, &lg.v, &lg.gate, &lg.o, &lg.ff_gate, &lg.ff_up, &lg.ff_down]
                    .into_iter()
                    .filter_map(|o| o.as_ref().map(|g| g.a.len() + g.b.len()))
                    .sum::<usize>()
            })
            .sum();
        let n_workers = parallel_workers(total_params, grads.layers.len(), 262_144);

        let apply_layer = |ll: &mut crate::glimmer::body::LayerLora,
                           lg: &crate::glimmer::body::LayerLoraGrads,
                           lm: &mut [Option<MatMoments>; 8]| {
            let pairs = [
                (&mut ll.q, &lg.q),
                (&mut ll.k, &lg.k),
                (&mut ll.v, &lg.v),
                (&mut ll.gate, &lg.gate),
                (&mut ll.o, &lg.o),
                (&mut ll.ff_gate, &lg.ff_gate),
                (&mut ll.ff_up, &lg.ff_up),
                (&mut ll.ff_down, &lg.ff_down),
            ];
            for (idx, (om, og)) in pairs.into_iter().enumerate() {
                if let (Some(mat), Some(g), Some(st)) = (om, og, lm[idx].as_mut()) {
                    update_slice(&mut mat.a, &g.a, &mut st.ma, &mut st.va, clip_scale, cfg, b1, b2, bc1, bc2);
                    update_slice(&mut mat.b, &g.b, &mut st.mb, &mut st.vb, clip_scale, cfg, b1, b2, bc1, bc2);
                }
            }
        };
        if n_workers <= 1 {
            for ((ll, lg), lm) in lora
                .layers
                .iter_mut()
                .zip(&grads.layers)
                .zip(&mut self.layers)
            {
                apply_layer(ll, lg, lm);
            }
        } else {
            let chunk = lora.layers.len().div_ceil(n_workers);
            let n_ch = lora.layers.len().div_ceil(chunk);
            let ll_ptr = lora.layers.as_mut_ptr() as usize;
            let lm_ptr = self.layers.as_mut_ptr() as usize;
            let lg_ref = &grads.layers;
            par_for(n_ch, |wi| {
                let l0 = wi * chunk;
                let l1 = (l0 + chunk).min(lg_ref.len());
                let llc = unsafe {
                    std::slice::from_raw_parts_mut(
                        (ll_ptr as *mut crate::glimmer::body::LayerLora).add(l0),
                        l1 - l0,
                    )
                };
                let lmc = unsafe {
                    std::slice::from_raw_parts_mut((lm_ptr as *mut [Option<MatMoments>; 8]).add(l0), l1 - l0)
                };
                for ((ll, lg), lm) in llc.iter_mut().zip(&lg_ref[l0..l1]).zip(lmc.iter_mut()) {
                    apply_layer(ll, lg, lm);
                }
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn update_slice(
    w: &mut [f32],
    g: &[f64],
    m: &mut [f64],
    v: &mut [f64],
    clip_scale: f64,
    cfg: &GlimmerSitConfig,
    b1: f64,
    b2: f64,
    bc1: f64,
    bc2: f64,
) {
    for i in 0..w.len() {
        let gi = g[i] * clip_scale;
        m[i] = b1 * m[i] + (1.0 - b1) * gi;
        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
        let m_hat = m[i] / bc1;
        let v_hat = v[i] / bc2;
        let mut wi = w[i] as f64;
        if cfg.weight_decay > 0.0 {
            wi *= 1.0 - cfg.lr * cfg.weight_decay;
        }
        wi -= cfg.lr * m_hat / (v_hat.sqrt() + cfg.eps);
        w[i] = wi as f32;
    }
}

/// Run one gradient-accumulated SFT step over `batch`. Returns mean cross-entropy loss.
pub fn run_glimmer_sft_step(
    body: &GlimmerBody,
    lora: &mut GlimmerLora,
    opt: &mut GlimmerAdamW,
    batch: &[GlimmerSitRow],
    cfg: &GlimmerSitConfig,
) -> Result<f64> {
    if batch.is_empty() {
        return Ok(0.0);
    }
    let mut accum = GlimmerLoraGrads::zeros_like(lora);
    let mut total_loss = 0.0f64;
    let mut used = 0usize;
    for row in batch {
        let (loss, n_sup, grads) = body.forward_loss_and_grads(&row.ids, &row.loss_mask, lora)?;
        if n_sup > 0 {
            accum.add_scaled(&grads, 1.0);
            total_loss += loss;
            used += 1;
        }
    }
    if used == 0 {
        return Ok(0.0);
    }
    let mut mean_grads = GlimmerLoraGrads::zeros_like(lora);
    mean_grads.add_scaled(&accum, 1.0 / used as f64);
    opt.apply(lora, &mean_grads, cfg);
    Ok(total_loss / used as f64)
}

/// Run one gradient-accumulated tail-only SFT step over cached hidden states, optionally carrying
/// a frozen parent `keep_lora` and projecting both gradients and post-step weights orthogonal to
/// `orth` (loomv6 / Order-28 non-shear Register Kit behind House Extra).
pub fn run_glimmer_tail_sft_step(
    tail: &GlimmerTail,
    lora: &mut GlimmerLora,
    opt: &mut GlimmerAdamW,
    batch: &[CachedHiddenRow],
    cfg: &GlimmerSitConfig,
    keep_lora: Option<&GlimmerLora>,
    orth: Option<&OrthSubspace>,
) -> Result<f64> {
    run_glimmer_tail_sft_step_on(tail, lora, opt, batch, cfg, keep_lora, orth, GlimmerBackend::Cpu)
}

#[allow(clippy::too_many_arguments)]
pub fn run_glimmer_tail_sft_step_on(
    tail: &GlimmerTail,
    lora: &mut GlimmerLora,
    opt: &mut GlimmerAdamW,
    batch: &[CachedHiddenRow],
    cfg: &GlimmerSitConfig,
    keep_lora: Option<&GlimmerLora>,
    orth: Option<&OrthSubspace>,
    backend: GlimmerBackend<'_>,
) -> Result<f64> {
    if batch.is_empty() {
        return Ok(0.0);
    }
    let mut accum = GlimmerLoraGrads::zeros_like(lora);
    let mut total_loss = 0.0f64;
    let mut used = 0usize;
    for row in batch {
        let (loss, n_sup, grads) = tail.forward_loss_and_grads_on(row, lora, keep_lora, backend)?;
        if n_sup > 0 {
            accum.add_scaled(&grads, 1.0);
            total_loss += loss;
            used += 1;
        }
    }
    if used == 0 {
        return Ok(0.0);
    }
    let mut mean_grads = GlimmerLoraGrads::zeros_like(lora);
    mean_grads.add_scaled(&accum, 1.0 / used as f64);
    if let Some(sub) = orth {
        sub.project_grads(&mut mean_grads, lora);
    }
    opt.apply(lora, &mean_grads, cfg);
    if let Some(sub) = orth {
        sub.project_lora(lora);
    }
    Ok(total_loss / used as f64)
}

/// Save a `GlimmerLora` adapter as HF/PEFT-compatible `adapter_model.safetensors`.
pub fn save_lora_safetensors(lora: &GlimmerLora, path: &Path) -> Result<()> {
    let named = lora.export_named();
    let bytes_owned: Vec<(String, Vec<usize>, Vec<u8>)> = named
        .into_iter()
        .map(|(name, shape, data)| {
            let mut buf = Vec::with_capacity(data.len() * 4);
            for v in data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            (name, shape, buf)
        })
        .collect();
    let views: Vec<(&str, TensorView<'_>)> = bytes_owned
        .iter()
        .map(|(name, shape, raw)| {
            let view = TensorView::new(StDtype::F32, shape.clone(), raw)
                .with_context(|| format!("build TensorView for {name}"))?;
            Ok((name.as_str(), view))
        })
        .collect::<Result<Vec<_>>>()?;
    safetensors::serialize_to_file(views, None, path)
        .with_context(|| format!("write safetensors {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::body::GlimmerLoraTargets;
    use crate::glimmer::config::GlimmerConfig;

    #[test]
    fn sft_step_reduces_loss_and_exports_safetensors() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 123);
        let mut lora = GlimmerLora::init(&cfg, 2, 4.0, &GlimmerLoraTargets::all(), 5);
        let mut opt = GlimmerAdamW::zeros_like(&lora);
        let scfg = GlimmerSitConfig {
            lr: 5e-3,
            ..Default::default()
        };
        let batch = vec![GlimmerSitRow {
            ids: vec![1, 8, 12, 16, 20, 2],
            loss_mask: vec![false, true, true, true, true, false],
        }];
        let first = run_glimmer_sft_step(&body, &mut lora, &mut opt, &batch, &scfg).unwrap();
        let mut last = first;
        for _ in 0..8 {
            last = run_glimmer_sft_step(&body, &mut lora, &mut opt, &batch, &scfg).unwrap();
        }
        assert!(last < first, "expected loss drop: first={first:.4} last={last:.4}");

        let tmp = tempfile::tempdir().unwrap();
        let out_path = tmp.path().join("adapter_model.safetensors");
        save_lora_safetensors(&lora, &out_path).unwrap();
        let bytes = std::fs::read(&out_path).unwrap();
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        assert_eq!(st.names().len(), 4 * 8 * 2);
    }
}
