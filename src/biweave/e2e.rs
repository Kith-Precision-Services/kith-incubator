// SPDX-License-Identifier: Apache-2.0
//! End-to-end pure-Rust Biweave connector dataset I/O, training loop, inspection, and verification.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};

use super::config::{LossKind, TrainConfig};
use super::projector::{decode_f32_tensor, sha256_hex, AdamWState, BiweaveProjector, ProjectorGrads};

/// Paired frozen-trunk features (`[N, in_dim]`) and target LLM hidden states (`[N, out_dim]`).
#[derive(Clone, Debug)]
pub struct FeaturePairDataset {
    pub n_samples: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub trunk_feats: Vec<f32>,
    pub target_hidden: Vec<f32>,
}

impl FeaturePairDataset {
    pub fn new(
        n_samples: usize,
        in_dim: usize,
        out_dim: usize,
        trunk_feats: Vec<f32>,
        target_hidden: Vec<f32>,
    ) -> Result<Self> {
        ensure!(n_samples > 0 && in_dim > 0 && out_dim > 0, "biweave: dataset dims must be > 0");
        ensure!(
            trunk_feats.len() == n_samples * in_dim,
            "biweave: trunk_feats len {} != {}*{}",
            trunk_feats.len(),
            n_samples,
            in_dim
        );
        ensure!(
            target_hidden.len() == n_samples * out_dim,
            "biweave: target_hidden len {} != {}*{}",
            target_hidden.len(),
            n_samples,
            out_dim
        );
        Ok(Self {
            n_samples,
            in_dim,
            out_dim,
            trunk_feats,
            target_hidden,
        })
    }

    /// Save paired feature tensors as a zero-pickle safetensors file (`trunk_feats`, `target_hidden`).
    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        let mut b_in = Vec::with_capacity(self.trunk_feats.len() * 4);
        for &v in &self.trunk_feats {
            b_in.extend_from_slice(&v.to_le_bytes());
        }
        let mut b_out = Vec::with_capacity(self.target_hidden.len() * 4);
        for &v in &self.target_hidden {
            b_out.extend_from_slice(&v.to_le_bytes());
        }
        let tensors = vec![
            (
                "trunk_feats".to_string(),
                TensorView::new(Dtype::F32, vec![self.n_samples, self.in_dim], &b_in)?,
            ),
            (
                "target_hidden".to_string(),
                TensorView::new(Dtype::F32, vec![self.n_samples, self.out_dim], &b_out)?,
            ),
        ];
        let mut meta = HashMap::new();
        meta.insert("format".to_string(), "biweave_feature_pairs_v1".to_string());
        let bytes = safetensors::serialize(tensors, Some(meta))?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, bytes).with_context(|| format!("biweave: writing {}", path.display()))?;
        Ok(())
    }

    /// Load paired feature tensors (`trunk_feats` and `target_hidden`, F32 or BF16) from safetensors.
    pub fn load_safetensors(path: &Path) -> Result<Self> {
        let raw = fs::read(path).with_context(|| format!("biweave: reading {}", path.display()))?;
        let st = SafeTensors::deserialize(&raw)?;
        let (s_in, trunk_feats) = decode_f32_tensor(&st, "trunk_feats")?;
        let (s_out, target_hidden) = decode_f32_tensor(&st, "target_hidden")?;
        ensure!(s_in.len() == 2 && s_out.len() == 2, "biweave: feature pairs must be 2D");
        ensure!(
            s_in[0] == s_out[0],
            "biweave: sample count mismatch trunk_feats={} vs target_hidden={}",
            s_in[0],
            s_out[0]
        );
        Self::new(s_in[0], s_in[1], s_out[1], trunk_feats, target_hidden)
    }

    fn gather_batch(&self, indices: &[usize], x_buf: &mut Vec<f32>, y_buf: &mut Vec<f32>) {
        x_buf.clear();
        y_buf.clear();
        x_buf.reserve(indices.len() * self.in_dim);
        y_buf.reserve(indices.len() * self.out_dim);
        for &idx in indices {
            x_buf.extend_from_slice(&self.trunk_feats[idx * self.in_dim..(idx + 1) * self.in_dim]);
            y_buf.extend_from_slice(
                &self.target_hidden[idx * self.out_dim..(idx + 1) * self.out_dim],
            );
        }
    }
}

/// Evaluation metrics on a batch or held-out feature-pair split.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct EvalMetrics {
    pub loss: f32,
    pub mse: f32,
    pub mean_cosine: f32,
    pub pred_rms: f32,
    pub target_rms: f32,
}

/// Compute scalar loss, `EvalMetrics`, and exact `dL/dpred` (`[n_tokens, out_dim]`).
pub fn loss_and_grad(
    pred: &[f32],
    target: &[f32],
    n_tokens: usize,
    out_dim: usize,
    kind: LossKind,
) -> Result<(EvalMetrics, Vec<f32>)> {
    ensure!(pred.len() == n_tokens * out_dim && target.len() == n_tokens * out_dim);
    let mut dy = vec![0.0_f32; pred.len()];
    let inv_n = 1.0_f64 / (n_tokens as f64);
    let inv_d = 1.0_f64 / (out_dim as f64);
    let cos_eps = 1e-8_f64;

    let mut total_loss = 0.0_f64;
    let mut total_mse = 0.0_f64;
    let mut total_cos = 0.0_f64;
    let mut total_pred_rms = 0.0_f64;
    let mut total_tgt_rms = 0.0_f64;

    for t in 0..n_tokens {
        let p = &pred[t * out_dim..(t + 1) * out_dim];
        let q = &target[t * out_dim..(t + 1) * out_dim];
        let g = &mut dy[t * out_dim..(t + 1) * out_dim];

        let mut dot = 0.0_f64;
        let mut p2 = 0.0_f64;
        let mut q2 = 0.0_f64;
        let mut sq_err = 0.0_f64;
        for r in 0..out_dim {
            let pr = p[r] as f64;
            let qr = q[r] as f64;
            dot += pr * qr;
            p2 += pr * pr;
            q2 += qr * qr;
            let diff = pr - qr;
            sq_err += diff * diff;
        }
        let mse_t = sq_err * inv_d;
        let pn = (p2 + cos_eps).sqrt();
        let qn = (q2 + cos_eps).sqrt();
        let cos_t = dot / (pn * qn);

        total_mse += mse_t;
        total_cos += cos_t;
        total_pred_rms += (p2 * inv_d).sqrt();
        total_tgt_rms += (q2 * inv_d).sqrt();

        let (w_cos, w_mse) = match kind {
            LossKind::Mse => (0.0_f64, 1.0_f64),
            LossKind::Cosine => (1.0_f64, 0.0_f64),
            LossKind::CosineMse { mse_weight } => (1.0_f64, mse_weight as f64),
        };
        total_loss += w_cos * (1.0 - cos_t) + w_mse * mse_t;

        let mse_scale = w_mse * inv_n * 2.0 * inv_d;
        let cos_scale = -w_cos * inv_n / (pn * qn);
        let p_proj = dot / (p2 + cos_eps);
        for r in 0..out_dim {
            let pr = p[r] as f64;
            let qr = q[r] as f64;
            let dm = mse_scale * (pr - qr);
            let dc = if w_cos > 0.0 { cos_scale * (qr - p_proj * pr) } else { 0.0 };
            g[r] = (dm + dc) as f32;
        }
    }

    Ok((
        EvalMetrics {
            loss: (total_loss * inv_n) as f32,
            mse: (total_mse * inv_n) as f32,
            mean_cosine: (total_cos * inv_n) as f32,
            pred_rms: (total_pred_rms * inv_n) as f32,
            target_rms: (total_tgt_rms * inv_n) as f32,
        },
        dy,
    ))
}

/// Evaluate a projector on a full dataset without modifying weights.
pub fn evaluate_dataset(
    proj: &BiweaveProjector,
    data: &FeaturePairDataset,
    kind: LossKind,
) -> Result<EvalMetrics> {
    let (pred, _) = proj.forward(&data.trunk_feats, data.n_samples)?;
    let (m, _) = loss_and_grad(&pred, &data.target_hidden, data.n_samples, data.out_dim, kind)?;
    Ok(m)
}

/// Structured receipt emitted at the end of a Biweave connector training run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainReceipt {
    pub target: String,
    pub modality: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub norm_mode: String,
    pub param_count: usize,
    pub steps: usize,
    pub initial_val: EvalMetrics,
    pub best_val: EvalMetrics,
    pub best_step: usize,
    pub final_train_loss: f32,
    pub exported_path: String,
    pub exported_sha256: String,
    pub license: String,
}

/// Train a Biweave connector end-to-end in pure Rust, saving the best held-out checkpoint
/// atomically to `out_path`.
pub fn train_connector(
    cfg: &TrainConfig,
    train_data: &FeaturePairDataset,
    val_data: &FeaturePairDataset,
    init_from: Option<&Path>,
    out_path: &Path,
) -> Result<(BiweaveProjector, TrainReceipt)> {
    cfg.validate()?;
    ensure!(
        train_data.in_dim == cfg.target.in_dim && train_data.out_dim == cfg.target.out_dim,
        "biweave: train dataset shape ({}, {}) != target ({}, {})",
        train_data.in_dim,
        train_data.out_dim,
        cfg.target.in_dim,
        cfg.target.out_dim
    );
    ensure!(
        val_data.in_dim == cfg.target.in_dim && val_data.out_dim == cfg.target.out_dim,
        "biweave: val dataset shape ({}, {}) != target ({}, {})",
        val_data.in_dim,
        val_data.out_dim,
        cfg.target.in_dim,
        cfg.target.out_dim
    );

    let mut proj = match init_from {
        Some(p) => BiweaveProjector::load_safetensors(p)?,
        None => BiweaveProjector::init(cfg.target.clone(), cfg.seed)?,
    };
    let mut state = AdamWState::new(&proj);
    let mut grads = ProjectorGrads::zeros_like(&proj);

    let initial_val = evaluate_dataset(&proj, val_data, cfg.loss)?;
    let mut best_val = initial_val;
    let mut best_step = 0usize;
    let mut best_proj = proj.clone();

    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ 0x9E37_79B9_7F4A_7C15);
    let bs = cfg.batch_size.min(train_data.n_samples);
    let mut idx_buf = Vec::with_capacity(bs);
    let mut x_buf = Vec::with_capacity(bs * train_data.in_dim);
    let mut y_buf = Vec::with_capacity(bs * train_data.out_dim);
    let mut final_train_loss = initial_val.loss;

    for step in 0..cfg.steps {
        idx_buf.clear();
        for _ in 0..bs {
            idx_buf.push((rng.next_u64() as usize) % train_data.n_samples);
        }
        train_data.gather_batch(&idx_buf, &mut x_buf, &mut y_buf);

        let (pred, cache) = proj.forward(&x_buf, bs)?;
        let (m, dy) = loss_and_grad(&pred, &y_buf, bs, train_data.out_dim, cfg.loss)?;
        final_train_loss = m.loss;

        grads.zero_out();
        proj.backward(&x_buf, &cache, &dy, &mut grads, None)?;

        let lr = cfg.lr_at_step(step);
        proj.adamw_step(
            &mut grads,
            &mut state,
            lr,
            cfg.beta1,
            cfg.beta2,
            cfg.adam_eps,
            cfg.weight_decay,
            cfg.grad_clip,
        )?;

        let is_last = step + 1 == cfg.steps;
        if is_last || (cfg.eval_every > 0 && (step + 1) % cfg.eval_every == 0) {
            let v = evaluate_dataset(&proj, val_data, cfg.loss)?;
            if v.loss < best_val.loss {
                best_val = v;
                best_step = step + 1;
                best_proj = proj.clone();
            }
        }
    }

    let exported_sha256 =
        best_proj.save_safetensors(out_path, cfg.export_bf16, &cfg.stage, &cfg.license)?;

    let receipt = TrainReceipt {
        target: best_proj.spec.name.clone(),
        modality: best_proj.spec.modality.tensor_prefix().to_string(),
        in_dim: best_proj.spec.in_dim,
        out_dim: best_proj.spec.out_dim,
        norm_mode: best_proj.spec.norm_mode.metadata_str().to_string(),
        param_count: best_proj.param_count(),
        steps: cfg.steps,
        initial_val,
        best_val,
        best_step,
        final_train_loss,
        exported_path: out_path.display().to_string(),
        exported_sha256,
        license: cfg.license.clone(),
    };
    Ok((best_proj, receipt))
}

/// Summary returned by `inspect_projector`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProjectorInspection {
    pub path: String,
    pub bytes: usize,
    pub sha256: String,
    pub modality: String,
    pub target: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub norm_mode: String,
    pub param_count: usize,
    pub all_finite: bool,
    pub gamma_mean: Option<f32>,
    pub metadata: HashMap<String, String>,
}

/// Inspect and validate any Annul-compatible Biweave safetensors projector on disk.
pub fn inspect_projector(path: &Path) -> Result<ProjectorInspection> {
    let raw = fs::read(path).with_context(|| format!("biweave: reading {}", path.display()))?;
    let sha256 = sha256_hex(&raw);
    let (_, hdr) = SafeTensors::read_metadata(&raw)?;
    let metadata = hdr.metadata().clone().unwrap_or_default();
    let proj = BiweaveProjector::load_safetensors(path)?;

    let all_finite = proj.fc1_w.iter().all(|v| v.is_finite())
        && proj.fc1_b.iter().all(|v| v.is_finite())
        && proj.fc2_w.iter().all(|v| v.is_finite())
        && proj.fc2_b.iter().all(|v| v.is_finite())
        && proj.norm_gamma.iter().all(|v| v.is_finite());
    let gamma_mean = if proj.norm_gamma.is_empty() {
        None
    } else {
        Some(proj.norm_gamma.iter().copied().sum::<f32>() / proj.norm_gamma.len() as f32)
    };

    let param_count = proj.param_count();
    Ok(ProjectorInspection {
        path: path.display().to_string(),
        bytes: raw.len(),
        sha256,
        modality: proj.spec.modality.tensor_prefix().to_string(),
        target: proj.spec.name,
        in_dim: proj.spec.in_dim,
        out_dim: proj.spec.out_dim,
        norm_mode: proj.spec.norm_mode.metadata_str().to_string(),
        param_count,
        all_finite,
        gamma_mean,
        metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biweave::config::{BiweaveModality, NormMode, TargetSpec};

    fn check_fd_grad(norm_mode: NormMode, modality: BiweaveModality, loss_kind: LossKind) {
        let spec = TargetSpec {
            name: "fd_unit".to_string(),
            modality,
            in_dim: 6,
            out_dim: 5,
            norm_mode,
            norm_eps: 1e-5,
            gamma_init: 0.25,
            backbone: None,
        };
        let mut proj = BiweaveProjector::init(spec, 42).expect("init");
        let n = 3usize;
        let mut x: Vec<f32> = (0..(n * 6)).map(|i| ((i as f32) * 0.37).sin()).collect();
        let target: Vec<f32> = (0..(n * 5)).map(|i| ((i as f32) * 0.53).cos() * 0.3).collect();

        let (pred, cache) = proj.forward(&x, n).expect("fwd");
        let (_, dy) = loss_and_grad(&pred, &target, n, 5, loss_kind).expect("loss");
        let mut grads = ProjectorGrads::zeros_like(&proj);
        let mut dx = vec![0.0_f32; x.len()];
        proj.backward(&x, &cache, &dy, &mut grads, Some(&mut dx)).expect("bwd");

        let eps = 1e-3_f32;
        let eval_loss = |p: &BiweaveProjector, inp: &[f32]| -> f32 {
            let (pr, _) = p.forward(inp, n).expect("fwd");
            loss_and_grad(&pr, &target, n, 5, loss_kind).expect("loss").0.loss
        };

        // Check every fc1_w, fc1_b, fc2_w, fc2_b, norm_gamma, and input x element.
        let check_scalar = |analytic: f32, numeric: f32, label: &str| {
            let abs_err = (analytic - numeric).abs();
            let denom = analytic.abs().max(numeric.abs()).max(1e-3);
            let rel = abs_err / denom;
            assert!(
                abs_err < 1e-4 || rel < 1e-2,
                "{label}: analytic={analytic} numeric={numeric} abs_err={abs_err} rel_err={rel}"
            );
        };

        for i in 0..proj.fc1_w.len() {
            let orig = proj.fc1_w[i];
            proj.fc1_w[i] = orig + eps;
            let lp = eval_loss(&proj, &x);
            proj.fc1_w[i] = orig - eps;
            let lm = eval_loss(&proj, &x);
            proj.fc1_w[i] = orig;
            check_scalar(grads.fc1_w[i], (lp - lm) / (2.0 * eps), "fc1_w");
        }
        for i in 0..proj.fc1_b.len() {
            let orig = proj.fc1_b[i];
            proj.fc1_b[i] = orig + eps;
            let lp = eval_loss(&proj, &x);
            proj.fc1_b[i] = orig - eps;
            let lm = eval_loss(&proj, &x);
            proj.fc1_b[i] = orig;
            check_scalar(grads.fc1_b[i], (lp - lm) / (2.0 * eps), "fc1_b");
        }
        for i in 0..proj.fc2_w.len() {
            let orig = proj.fc2_w[i];
            proj.fc2_w[i] = orig + eps;
            let lp = eval_loss(&proj, &x);
            proj.fc2_w[i] = orig - eps;
            let lm = eval_loss(&proj, &x);
            proj.fc2_w[i] = orig;
            check_scalar(grads.fc2_w[i], (lp - lm) / (2.0 * eps), "fc2_w");
        }
        for i in 0..proj.fc2_b.len() {
            let orig = proj.fc2_b[i];
            proj.fc2_b[i] = orig + eps;
            let lp = eval_loss(&proj, &x);
            proj.fc2_b[i] = orig - eps;
            let lm = eval_loss(&proj, &x);
            proj.fc2_b[i] = orig;
            check_scalar(grads.fc2_b[i], (lp - lm) / (2.0 * eps), "fc2_b");
        }
        for i in 0..proj.norm_gamma.len() {
            let orig = proj.norm_gamma[i];
            proj.norm_gamma[i] = orig + eps;
            let lp = eval_loss(&proj, &x);
            proj.norm_gamma[i] = orig - eps;
            let lm = eval_loss(&proj, &x);
            proj.norm_gamma[i] = orig;
            check_scalar(grads.norm_gamma[i], (lp - lm) / (2.0 * eps), "norm_gamma");
        }
        for i in 0..x.len() {
            let orig = x[i];
            x[i] = orig + eps;
            let lp = eval_loss(&proj, &x);
            x[i] = orig - eps;
            let lm = eval_loss(&proj, &x);
            x[i] = orig;
            check_scalar(dx[i], (lp - lm) / (2.0 * eps), "dx");
        }
    }

    #[test]
    fn analytical_backward_matches_finite_differences() {
        check_fd_grad(
            NormMode::WeightlessRmsNorm,
            BiweaveModality::Vision,
            LossKind::CosineMse { mse_weight: 1.0 },
        );
        check_fd_grad(
            NormMode::LearnedGammaRmsNorm,
            BiweaveModality::Audio,
            LossKind::CosineMse { mse_weight: 2.0 },
        );
        check_fd_grad(NormMode::LearnedGammaRmsNorm, BiweaveModality::Vision, LossKind::Mse);
        check_fd_grad(NormMode::WeightlessRmsNorm, BiweaveModality::Audio, LossKind::Cosine);
    }

    #[test]
    fn safetensors_roundtrip_and_e2e_convergence() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spec = TargetSpec {
            name: "dory2".to_string(),
            modality: BiweaveModality::Vision,
            in_dim: 16,
            out_dim: 12,
            norm_mode: NormMode::LearnedGammaRmsNorm,
            norm_eps: 1e-5,
            gamma_init: 0.05,
            backbone: Some("dory2-4b".to_string()),
        };

        // Synthetic teacher connector generates ground-truth targets on clean random features.
        let teacher = BiweaveProjector::init(spec.clone(), 999).expect("teacher");
        let make_split = |n: usize, seed: u64| -> FeaturePairDataset {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut x = Vec::with_capacity(n * spec.in_dim);
            for _ in 0..(n * spec.in_dim) {
                let u = (rng.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0;
                x.push(u);
            }
            let (y, _) = teacher.forward(&x, n).expect("teacher fwd");
            FeaturePairDataset::new(n, spec.in_dim, spec.out_dim, x, y).expect("dataset")
        };

        let train_ds = make_split(256, 101);
        let val_ds = make_split(32, 202);
        let ds_path = dir.path().join("train_pairs.safetensors");
        train_ds.save_safetensors(&ds_path).expect("save ds");
        let reloaded_ds = FeaturePairDataset::load_safetensors(&ds_path).expect("load ds");
        assert_eq!(reloaded_ds.trunk_feats, train_ds.trunk_feats);

        let mut cfg = TrainConfig::default_for(spec);
        cfg.steps = 400;
        cfg.batch_size = 16;
        cfg.lr = 8e-3;
        cfg.min_lr = 8e-4;
        cfg.warmup_steps = 20;
        cfg.eval_every = 25;
        cfg.export_bf16 = true;

        let out_path = dir.path().join("biweave_vision_proj.safetensors");
        let (trained, receipt) =
            train_connector(&cfg, &reloaded_ds, &val_ds, None, &out_path).expect("train");

        assert!(
            receipt.best_val.loss < receipt.initial_val.loss * 0.25,
            "expected >75% loss drop: init={} best={}",
            receipt.initial_val.loss,
            receipt.best_val.loss
        );
        assert!(
            receipt.best_val.mean_cosine > 0.90,
            "expected cosine > 0.90, got {}",
            receipt.best_val.mean_cosine
        );
        assert_eq!(receipt.license, "openmdw-1.1");

        // Reload exported BF16 safetensors and inspect metadata + forward parity.
        let insp = inspect_projector(&out_path).expect("inspect");
        assert!(insp.all_finite);
        assert_eq!(insp.sha256, receipt.exported_sha256);
        assert_eq!(insp.modality, "vision_proj");
        assert_eq!(insp.metadata.get("license").map(String::as_str), Some("openmdw-1.1"));
        assert_eq!(insp.metadata.get("format").map(String::as_str), Some("biweave_v0.2.0"));

        let reloaded = BiweaveProjector::load_safetensors(&out_path).expect("reload");
        let (y_orig, _) = trained.forward(&val_ds.trunk_feats, val_ds.n_samples).expect("fwd1");
        let (y_rel, _) = reloaded.forward(&val_ds.trunk_feats, val_ds.n_samples).expect("fwd2");
        let max_diff = y_orig
            .iter()
            .zip(y_rel.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 5e-3, "BF16 roundtrip max_diff={max_diff}");
    }
}
