// SPDX-License-Identifier: Apache-2.0
//! Clean SFT LoRA sit driver (AdamW + PEFT safetensors export) for Muse Glimmer 1.5.
//!
//! Designed for deterministic SFT on known curated datasets (zero teacher scoring required):
//! translates rows via `crate::glimmer::template`, trains LoRA with exact whole-turn masking,
//! and writes HF/PEFT-compatible `adapter_model.safetensors`.

use std::path::Path;

use anyhow::{bail, Context, Result};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use serde::{Deserialize, Deserializer, Serialize};

use crate::glimmer::body::{
    par_for, parallel_workers, GlimmerBackend, GlimmerBody, GlimmerLora, GlimmerLoraGrads,
};
use crate::glimmer::cache::{CachedHiddenRow, GlimmerTail};
use crate::glimmer::orth::OrthSubspace;
use crate::lora::gguf::{self, TypedTensor, Value, TYPE_F32};

fn de_bool_or_int_vec<'de, D>(deserializer: D) -> std::result::Result<Vec<bool>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum BoolOrInt {
        Bool(bool),
        Int(u8),
    }
    let raw = Vec::<BoolOrInt>::deserialize(deserializer)?;
    raw.into_iter()
        .map(|v| match v {
            BoolOrInt::Bool(b) => Ok(b),
            BoolOrInt::Int(0) => Ok(false),
            BoolOrInt::Int(1) => Ok(true),
            BoolOrInt::Int(other) => Err(serde::de::Error::custom(format!(
                "loss_mask integer element must be 0 or 1, got {other}"
            ))),
        })
        .collect()
}

/// One pre-tokenized SFT row (`loss_mask` marks supervised next-token positions unless converted
/// from canonical token-aligned `[0..0, 1..1]` via `shift_target_sup_masks`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GlimmerSitRow {
    #[serde(alias = "input_ids")]
    pub ids: Vec<u32>,
    #[serde(deserialize_with = "de_bool_or_int_vec")]
    pub loss_mask: Vec<bool>,
}

/// Shift canonical token-aligned target masks (`[0..0, 1..1]`, ending in `true`) into next-token
/// predictor masks (`loss_mask[pos]` predicts `ids[pos + 1]`, ending in `false`).
pub fn shift_target_sup_masks(rows: &mut [GlimmerSitRow]) -> Result<usize> {
    let mut shifted = 0usize;
    for (idx, r) in rows.iter_mut().enumerate() {
        if r.ids.len() != r.loss_mask.len() {
            bail!("row {idx}: ids len ({}) != loss_mask len ({})", r.ids.len(), r.loss_mask.len());
        }
        if r.loss_mask.last().copied() != Some(true) {
            bail!(
                "row {idx}: --shift-target-mask expects canonical token-aligned loss_mask ending in 1/true"
            );
        }
        let mut next = Vec::with_capacity(r.loss_mask.len());
        next.extend_from_slice(&r.loss_mask[1..]);
        next.push(false);
        r.loss_mask = next;
        shifted += 1;
    }
    Ok(shifted)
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
    pub kl_beta: f64,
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
            kl_beta: 0.0,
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
    let (ce, _kl) = run_glimmer_tail_ce_kl_step_on(
        tail, lora, opt, batch, cfg, keep_lora, orth, false, backend,
    )?;
    Ok(ce)
}

/// Run one gradient-accumulated tail-only CE + KL(`p_ref || p_cand`) SFT step over cached hidden states.
/// Returns `(mean_ce, mean_kl)`.
#[allow(clippy::too_many_arguments)]
pub fn run_glimmer_tail_ce_kl_step_on(
    tail: &GlimmerTail,
    lora: &mut GlimmerLora,
    opt: &mut GlimmerAdamW,
    batch: &[CachedHiddenRow],
    cfg: &GlimmerSitConfig,
    keep_lora: Option<&GlimmerLora>,
    orth: Option<&OrthSubspace>,
    need_kl_metric: bool,
    backend: GlimmerBackend<'_>,
) -> Result<(f64, f64)> {
    run_glimmer_tail_ce_kl_step_with_refs_on(
        tail, lora, opt, batch, &[], cfg, keep_lora, orth, need_kl_metric, backend,
    )
}

/// Run one gradient-accumulated tail-only CE + KL(`p_ref || p_cand`) SFT step, optionally
/// reusing precomputed frozen reference hidden vectors aligned with `batch`.
#[allow(clippy::too_many_arguments)]
pub fn run_glimmer_tail_ce_kl_step_with_refs_on(
    tail: &GlimmerTail,
    lora: &mut GlimmerLora,
    opt: &mut GlimmerAdamW,
    batch: &[CachedHiddenRow],
    ref_caches: &[Option<&[f32]>],
    cfg: &GlimmerSitConfig,
    keep_lora: Option<&GlimmerLora>,
    orth: Option<&OrthSubspace>,
    need_kl_metric: bool,
    backend: GlimmerBackend<'_>,
) -> Result<(f64, f64)> {
    if batch.is_empty() {
        return Ok((0.0, 0.0));
    }
    let mut accum = GlimmerLoraGrads::zeros_like(lora);
    let mut total_ce = 0.0f64;
    let mut total_kl = 0.0f64;
    let mut used = 0usize;
    for (bi, row) in batch.iter().enumerate() {
        let ref_sup = ref_caches.get(bi).and_then(|o| *o);
        let (ce, kl, n_sup, grads) = tail.forward_ce_kl_loss_and_grads_with_ref_on(
            row, ref_sup, lora, keep_lora, cfg.kl_beta, need_kl_metric, backend,
        )?;
        if n_sup > 0 {
            accum.add_scaled(&grads, 1.0);
            total_ce += ce;
            total_kl += kl;
            used += 1;
        }
    }
    if used == 0 {
        return Ok((0.0, 0.0));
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
    Ok((total_ce / used as f64, total_kl / used as f64))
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

/// Save a `GlimmerLora` adapter directory (`adapter_model.safetensors` + PEFT `adapter_config.json`)
/// ready for `annul_muse_serve --lora <dir>:1.0`.
pub fn save_lora_peft_dir(lora: &GlimmerLora, dir: &Path, base_model: Option<&str>) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    save_lora_safetensors(lora, &dir.join("adapter_model.safetensors"))?;
    let mut target_modules: Vec<&'static str> = Vec::new();
    let mut layers_to_transform: Vec<usize> = Vec::new();
    for (l, ll) in lora.layers.iter().enumerate() {
        if ll.has_any() {
            layers_to_transform.push(l);
        }
        for (mod_name, present) in [
            ("q_proj", ll.q.is_some()),
            ("k_proj", ll.k.is_some()),
            ("v_proj", ll.v.is_some()),
            ("gate_proj", ll.gate.is_some()),
            ("o_proj", ll.o.is_some()),
            ("ff_gate_proj", ll.ff_gate.is_some()),
            ("up_proj", ll.ff_up.is_some()),
            ("down_proj", ll.ff_down.is_some()),
        ] {
            if present && !target_modules.contains(&mod_name) {
                target_modules.push(mod_name);
            }
        }
    }
    let cfg = serde_json::json!({
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": lora.rank,
        "lora_alpha": lora.alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": false,
        "target_modules": target_modules,
        "layers_to_transform": layers_to_transform,
        "base_model_name_or_path": base_model.unwrap_or(""),
    });
    std::fs::write(
        dir.join("adapter_config.json"),
        serde_json::to_string_pretty(&cfg)?,
    )?;
    Ok(())
}

/// Export a `GlimmerLora` adapter as standard Annul/llama.cpp GGUF v3 LoRA sidecar
/// (`blk.{l}.{stem}.weight.lora_{a,b}` `TYPE_F32`), matching `convert_lora_to_gguf.py`.
pub fn export_glimmer_lora_gguf(
    lora: &GlimmerLora,
    arch: &str,
    name: &str,
    path: &Path,
) -> Result<String> {
    let kv = vec![
        ("general.architecture".to_string(), Value::Str(arch.to_string())),
        ("general.type".to_string(), Value::Str("adapter".into())),
        ("adapter.type".to_string(), Value::Str("lora".into())),
        ("general.name".to_string(), Value::Str(name.to_string())),
        ("adapter.lora.alpha".to_string(), Value::F32(lora.alpha as f32)),
        ("general.quantization_version".to_string(), Value::U32(2)),
    ];
    let mut tensors = Vec::new();
    for (l, ll) in lora.layers.iter().enumerate() {
        for (stem, opt) in [
            ("attn_q", &ll.q),
            ("attn_k", &ll.k),
            ("attn_v", &ll.v),
            ("attn_output", &ll.o),
            ("attn_gate", &ll.gate),
            ("ffn_gate", &ll.ff_gate),
            ("ffn_up", &ll.ff_up),
            ("ffn_down", &ll.ff_down),
        ] {
            let Some(m) = opt else { continue };
            let base = format!("blk.{l}.{stem}.weight");
            tensors.push(
                TypedTensor::from_shape(
                    format!("{base}.lora_a"),
                    &[m.rank, m.in_dim],
                    TYPE_F32,
                    m.a.clone(),
                )
                .map_err(|e| anyhow::anyhow!("gguf {base}.lora_a: {e}"))?,
            );
            tensors.push(
                TypedTensor::from_shape(
                    format!("{base}.lora_b"),
                    &[m.out_dim, m.rank],
                    TYPE_F32,
                    m.b.clone(),
                )
                .map_err(|e| anyhow::anyhow!("gguf {base}.lora_b: {e}"))?,
            );
        }
    }
    if tensors.is_empty() {
        bail!("cannot export empty LoRA GGUF");
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = gguf::encode_typed(&kv, &tensors);
    let sha = gguf::write_file_atomic(path, &bytes)
        .map_err(|e| anyhow::anyhow!("write {}: {e}", path.display()))?;
    Ok(sha)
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

    #[test]
    fn sit_row_accepts_int_and_bool_masks_and_shifts_target_sup() {
        let int_json = r#"{"input_ids":[200000,10,20,30,200008],"loss_mask":[0,0,1,1,1]}"#;
        let bool_json = r#"{"ids":[200000,10,20,30,200008],"loss_mask":[false,false,true,true,true]}"#;
        let mut r_int: GlimmerSitRow = serde_json::from_str(int_json).unwrap();
        let r_bool: GlimmerSitRow = serde_json::from_str(bool_json).unwrap();
        assert_eq!(r_int.ids, r_bool.ids);
        assert_eq!(r_int.loss_mask, r_bool.loss_mask);
        let shifted = shift_target_sup_masks(std::slice::from_mut(&mut r_int)).unwrap();
        assert_eq!(shifted, 1);
        assert_eq!(r_int.loss_mask, vec![false, true, true, true, false]);
    }

    #[test]
    fn save_peft_dir_and_export_lora_gguf_layout() {
        let cfg = GlimmerConfig::tiny();
        let mut lora = GlimmerLora::init_layers(&cfg, 2, 3, 4, 16.0, &GlimmerLoraTargets::o_proj_only(), 11);
        lora.layers[2].o.as_mut().unwrap().b[0] = 0.25;
        let tmp = tempfile::tempdir().unwrap();
        let peft_dir = tmp.path().join("lora-dir");
        save_lora_peft_dir(&lora, &peft_dir, Some("Muse-Glimmer-1.5-30B")).unwrap();
        assert!(peft_dir.join("adapter_model.safetensors").is_file());
        let ac: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(peft_dir.join("adapter_config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(ac["r"], 4);
        assert_eq!(ac["lora_alpha"], 16.0);
        assert_eq!(ac["target_modules"], serde_json::json!(["o_proj"]));
        assert_eq!(ac["layers_to_transform"], serde_json::json!([2, 3]));

        let gguf_path = tmp.path().join("adapter.gguf");
        export_glimmer_lora_gguf(&lora, "muse-glimmer", "Calm Loop Joint Lora", &gguf_path).unwrap();
        let bytes = std::fs::read(&gguf_path).unwrap();
        assert_eq!(&bytes[..4], b"GGUF");
        let info = crate::lora::gguf::decode(&bytes).unwrap();
        assert_eq!(info.get_str("general.architecture"), Some("muse-glimmer"));
        assert_eq!(info.get_str("general.type"), Some("adapter"));
        assert_eq!(info.get_str("adapter.type"), Some("lora"));
        let a2 = info.tensor("blk.2.attn_output.weight.lora_a").unwrap();
        let b2 = info.tensor("blk.2.attn_output.weight.lora_b").unwrap();
        let qd = cfg.q_dim() as u64;
        let h = cfg.hidden_size as u64;
        assert_eq!(a2.dtype, TYPE_F32);
        assert_eq!(a2.ne, vec![qd, 4]);
        assert_eq!(b2.dtype, TYPE_F32);
        assert_eq!(b2.ne, vec![4, h]);
    }
}
