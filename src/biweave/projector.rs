// SPDX-License-Identifier: Apache-2.0
//! Exact-math Biweave v0.2.0 connector (`Linear -> exact erf GELU -> Linear -> RMSNorm`),
//! analytical backward pass, decoupled AdamW optimizer, and Annul-compatible safetensors I/O.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use sha2::{Digest, Sha256};

use super::config::{BiweaveModality, NormMode, TargetSpec};

/// Exact Gaussian error function `erf(x)` via Abramowitz & Stegun 7.1.26 (`max_err < 1.5e-7`,
/// zero C runtime dependency, exact match to `std::erff` in Annul).
#[inline]
pub fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0_f64 } else { 1.0_f64 };
    let ax = (x as f64).abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    (sign * (1.0 - poly * (-ax * ax).exp())) as f32
}

/// Exact erf GELU matching `gelu_exact_erf` in Annul's `biweave_vision_adapter.hpp` and
/// `biweave_audio_adapter.hpp`.
#[inline]
pub fn gelu_exact_erf(x: f32) -> f32 {
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + erf_f32(x * inv_sqrt2))
}

/// Exact analytical derivative `d/dx gelu_exact_erf(x)`.
#[inline]
pub fn gelu_exact_erf_grad(x: f32) -> f32 {
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    let inv_sqrt2pi = 0.39894228_f32; // 1 / sqrt(2 * pi)
    let cdf = 0.5 * (1.0 + erf_f32(x * inv_sqrt2));
    let pdf = inv_sqrt2pi * (-0.5 * x * x).exp();
    cdf + x * pdf
}

/// Intermediate activations retained for exact reverse-mode differentiation.
#[derive(Clone, Debug)]
pub struct ForwardCache {
    pub n_tokens: usize,
    pub pre_gelu: Vec<f32>, // [N, out_dim]
    pub post_gelu: Vec<f32>, // [N, out_dim]
    pub pre_norm: Vec<f32>, // [N, out_dim]
    pub inv_rms: Vec<f32>,  // [N]
}

/// Analytical gradients for all trainable connector tensors.
#[derive(Clone, Debug)]
pub struct ProjectorGrads {
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
    pub norm_gamma: Vec<f32>,
}

impl ProjectorGrads {
    pub fn zeros_like(proj: &BiweaveProjector) -> Self {
        Self {
            fc1_w: vec![0.0; proj.fc1_w.len()],
            fc1_b: vec![0.0; proj.fc1_b.len()],
            fc2_w: vec![0.0; proj.fc2_w.len()],
            fc2_b: vec![0.0; proj.fc2_b.len()],
            norm_gamma: vec![0.0; proj.norm_gamma.len()],
        }
    }

    pub fn zero_out(&mut self) {
        self.fc1_w.fill(0.0);
        self.fc1_b.fill(0.0);
        self.fc2_w.fill(0.0);
        self.fc2_b.fill(0.0);
        self.norm_gamma.fill(0.0);
    }

    /// Global L2 norm across every gradient element (returns `None` if any value is non-finite).
    pub fn global_l2_norm(&self) -> Option<f32> {
        let mut sq = 0.0_f64;
        for slice in [
            self.fc1_w.as_slice(),
            self.fc1_b.as_slice(),
            self.fc2_w.as_slice(),
            self.fc2_b.as_slice(),
            self.norm_gamma.as_slice(),
        ] {
            for &v in slice {
                if !v.is_finite() {
                    return None;
                }
                sq += (v as f64) * (v as f64);
            }
        }
        Some(sq.sqrt() as f32)
    }

    /// Scale every gradient tensor by `factor`.
    pub fn scale(&mut self, factor: f32) {
        for v in &mut self.fc1_w { *v *= factor; }
        for v in &mut self.fc1_b { *v *= factor; }
        for v in &mut self.fc2_w { *v *= factor; }
        for v in &mut self.fc2_b { *v *= factor; }
        for v in &mut self.norm_gamma { *v *= factor; }
    }
}

/// Decoupled AdamW moment buffers matching `BiweaveProjector`.
#[derive(Clone, Debug)]
pub struct AdamWState {
    pub step: u64,
    pub m_fc1_w: Vec<f32>,
    pub v_fc1_w: Vec<f32>,
    pub m_fc1_b: Vec<f32>,
    pub v_fc1_b: Vec<f32>,
    pub m_fc2_w: Vec<f32>,
    pub v_fc2_w: Vec<f32>,
    pub m_fc2_b: Vec<f32>,
    pub v_fc2_b: Vec<f32>,
    pub m_gamma: Vec<f32>,
    pub v_gamma: Vec<f32>,
}

impl AdamWState {
    pub fn new(proj: &BiweaveProjector) -> Self {
        Self {
            step: 0,
            m_fc1_w: vec![0.0; proj.fc1_w.len()],
            v_fc1_w: vec![0.0; proj.fc1_w.len()],
            m_fc1_b: vec![0.0; proj.fc1_b.len()],
            v_fc1_b: vec![0.0; proj.fc1_b.len()],
            m_fc2_w: vec![0.0; proj.fc2_w.len()],
            v_fc2_w: vec![0.0; proj.fc2_w.len()],
            m_fc2_b: vec![0.0; proj.fc2_b.len()],
            v_fc2_b: vec![0.0; proj.fc2_b.len()],
            m_gamma: vec![0.0; proj.norm_gamma.len()],
            v_gamma: vec![0.0; proj.norm_gamma.len()],
        }
    }
}

/// Per-LLM Biweave modality connector (`vision_proj` or `audio_proj`).
///
/// Row-major storage matches Annul's `BiweaveVisionProjector` and `BiweaveAudioProjector`:
/// - `fc1_w`: `[out_dim, in_dim]`
/// - `fc1_b`: `[out_dim]`
/// - `fc2_w`: `[out_dim, out_dim]`
/// - `fc2_b`: `[out_dim]`
/// - `norm_gamma`: `[out_dim]` when `norm_mode == LearnedGammaRmsNorm`, empty otherwise.
#[derive(Clone, Debug)]
pub struct BiweaveProjector {
    pub spec: TargetSpec,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
    pub norm_gamma: Vec<f32>,
}

/// Deterministic Box-Muller normal sample from `ChaCha8Rng`.
fn next_normal(rng: &mut ChaCha8Rng) -> f32 {
    let u1 = ((rng.next_u32() as f64 + 1.0) / (u32::MAX as f64 + 2.0)).clamp(1e-12, 1.0 - 1e-12);
    let u2 = (rng.next_u32() as f64) / (u32::MAX as f64 + 1.0);
    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
}

impl BiweaveProjector {
    /// Deterministically initialize a fresh connector with Xavier-normal weights, zero biases,
    /// and target-calibrated `norm_gamma` (when `LearnedGammaRmsNorm`).
    pub fn init(spec: TargetSpec, seed: u64) -> Result<Self> {
        spec.validate()?;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let id = spec.in_dim;
        let od = spec.out_dim;

        let std1 = (2.0_f64 / (id + od) as f64).sqrt() as f32;
        let std2 = (2.0_f64 / (od + od) as f64).sqrt() as f32;

        let mut fc1_w = Vec::with_capacity(od * id);
        for _ in 0..(od * id) {
            fc1_w.push(next_normal(&mut rng) * std1);
        }
        let mut fc2_w = Vec::with_capacity(od * od);
        for _ in 0..(od * od) {
            fc2_w.push(next_normal(&mut rng) * std2);
        }
        let norm_gamma = match spec.norm_mode {
            NormMode::WeightlessRmsNorm => Vec::new(),
            NormMode::LearnedGammaRmsNorm => vec![spec.gamma_init; od],
        };

        Ok(Self {
            spec,
            fc1_w,
            fc1_b: vec![0.0; od],
            fc2_w,
            fc2_b: vec![0.0; od],
            norm_gamma,
        })
    }

    /// Total number of trainable scalar parameters.
    pub fn param_count(&self) -> usize {
        self.fc1_w.len()
            + self.fc1_b.len()
            + self.fc2_w.len()
            + self.fc2_b.len()
            + self.norm_gamma.len()
    }

    /// Forward pass returning `[n_tokens, out_dim]` embeddings and intermediate `ForwardCache`.
    pub fn forward(&self, x: &[f32], n_tokens: usize) -> Result<(Vec<f32>, ForwardCache)> {
        let id = self.spec.in_dim;
        let od = self.spec.out_dim;
        ensure!(
            x.len() == n_tokens * id,
            "biweave: input len {} != n_tokens ({}) * in_dim ({})",
            x.len(),
            n_tokens,
            id
        );

        let mut pre_gelu = vec![0.0_f32; n_tokens * od];
        let mut post_gelu = vec![0.0_f32; n_tokens * od];
        let mut pre_norm = vec![0.0_f32; n_tokens * od];
        let mut inv_rms = vec![0.0_f32; n_tokens];
        let mut out = vec![0.0_f32; n_tokens * od];

        for t in 0..n_tokens {
            let x_row = &x[t * id..(t + 1) * id];
            let pg_row = &mut pre_gelu[t * od..(t + 1) * od];
            let g_row = &mut post_gelu[t * od..(t + 1) * od];
            for r in 0..od {
                let w_row = &self.fc1_w[r * id..(r + 1) * id];
                let mut acc = self.fc1_b[r];
                for c in 0..id {
                    acc += x_row[c] * w_row[c];
                }
                pg_row[r] = acc;
                g_row[r] = gelu_exact_erf(acc);
            }

            let pn_row = &mut pre_norm[t * od..(t + 1) * od];
            let y_row = &mut out[t * od..(t + 1) * od];
            let mut sum_sq = 0.0_f64;
            for r in 0..od {
                let w_row = &self.fc2_w[r * od..(r + 1) * od];
                let mut acc = self.fc2_b[r];
                for c in 0..od {
                    acc += g_row[c] * w_row[c];
                }
                pn_row[r] = acc;
                sum_sq += (acc as f64) * (acc as f64);
            }
            let ir = (1.0 / (sum_sq / od as f64 + self.spec.norm_eps as f64).sqrt()) as f32;
            inv_rms[t] = ir;
            match self.spec.norm_mode {
                NormMode::WeightlessRmsNorm => {
                    for r in 0..od {
                        y_row[r] = pn_row[r] * ir;
                    }
                }
                NormMode::LearnedGammaRmsNorm => {
                    for r in 0..od {
                        y_row[r] = (pn_row[r] * ir) * self.norm_gamma[r];
                    }
                }
            }
        }

        Ok((
            out,
            ForwardCache {
                n_tokens,
                pre_gelu,
                post_gelu,
                pre_norm,
                inv_rms,
            },
        ))
    }

    /// Exact analytical backward pass accumulating gradients into `grads`.
    /// When `dx_out` is `Some`, also writes `dL/dx` (`[n_tokens, in_dim]`).
    pub fn backward(
        &self,
        x: &[f32],
        cache: &ForwardCache,
        dy: &[f32],
        grads: &mut ProjectorGrads,
        mut dx_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let n = cache.n_tokens;
        let id = self.spec.in_dim;
        let od = self.spec.out_dim;
        ensure!(x.len() == n * id, "biweave: backward x shape mismatch");
        ensure!(dy.len() == n * od, "biweave: backward dy shape mismatch");
        if let Some(ref dx) = dx_out {
            ensure!(dx.len() == n * id, "biweave: backward dx shape mismatch");
        }

        let mut d_pre_norm = vec![0.0_f32; od];
        let mut d_post_gelu = vec![0.0_f32; od];
        let mut d_pre_gelu = vec![0.0_f32; od];

        for t in 0..n {
            let x_row = &x[t * id..(t + 1) * id];
            let pg_row = &cache.pre_gelu[t * od..(t + 1) * od];
            let g_row = &cache.post_gelu[t * od..(t + 1) * od];
            let pn_row = &cache.pre_norm[t * od..(t + 1) * od];
            let dy_row = &dy[t * od..(t + 1) * od];
            let ir = cache.inv_rms[t];

            // 1. Backprop through per-token RMSNorm (+ optional norm_gamma):
            //    y_r = pn_r * ir * g_r
            //    dL/dpn_r = ir * (u_r - pn_r * (ir^2 / od) * sum_j(u_j * pn_j))
            //    where u_r = dy_r * g_r (or dy_r when weightless).
            let mut dot_u_pn = 0.0_f64;
            for r in 0..od {
                let u = match self.spec.norm_mode {
                    NormMode::WeightlessRmsNorm => dy_row[r],
                    NormMode::LearnedGammaRmsNorm => {
                        grads.norm_gamma[r] += dy_row[r] * pn_row[r] * ir;
                        dy_row[r] * self.norm_gamma[r]
                    }
                };
                d_pre_norm[r] = u;
                dot_u_pn += (u as f64) * (pn_row[r] as f64);
            }
            let coeff = (dot_u_pn * (ir as f64) * (ir as f64) / (od as f64)) as f32;
            for r in 0..od {
                d_pre_norm[r] = ir * (d_pre_norm[r] - pn_row[r] * coeff);
            }

            // 2. Backprop through fc2 (`pn = g @ fc2_w^T + fc2_b`):
            d_post_gelu.fill(0.0);
            for r in 0..od {
                let dr = d_pre_norm[r];
                grads.fc2_b[r] += dr;
                let gw_row = &mut grads.fc2_w[r * od..(r + 1) * od];
                let w_row = &self.fc2_w[r * od..(r + 1) * od];
                for c in 0..od {
                    gw_row[c] += dr * g_row[c];
                    d_post_gelu[c] += dr * w_row[c];
                }
            }

            // 3. Backprop through exact-erf GELU:
            for r in 0..od {
                d_pre_gelu[r] = d_post_gelu[r] * gelu_exact_erf_grad(pg_row[r]);
            }

            // 4. Backprop through fc1 (`pg = x @ fc1_w^T + fc1_b`):
            if let Some(ref mut dx_buf) = dx_out {
                let dx_row = &mut dx_buf[t * id..(t + 1) * id];
                dx_row.fill(0.0);
                for r in 0..od {
                    let dr = d_pre_gelu[r];
                    grads.fc1_b[r] += dr;
                    let gw_row = &mut grads.fc1_w[r * id..(r + 1) * id];
                    let w_row = &self.fc1_w[r * id..(r + 1) * id];
                    for c in 0..id {
                        gw_row[c] += dr * x_row[c];
                        dx_row[c] += dr * w_row[c];
                    }
                }
            } else {
                for r in 0..od {
                    let dr = d_pre_gelu[r];
                    grads.fc1_b[r] += dr;
                    let gw_row = &mut grads.fc1_w[r * id..(r + 1) * id];
                    for c in 0..id {
                        gw_row[c] += dr * x_row[c];
                    }
                }
            }
        }
        Ok(())
    }

    /// Apply one decoupled AdamW update step (weight decay applied only to 2D weight matrices,
    /// never to biases or `norm.gamma`). Returns the pre-clip global gradient L2 norm.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step(
        &mut self,
        grads: &mut ProjectorGrads,
        state: &mut AdamWState,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        grad_clip: f32,
    ) -> Result<f32> {
        let gnorm = grads
            .global_l2_norm()
            .context("biweave: non-finite gradient encountered before optimizer step")?;
        if grad_clip > 0.0 && gnorm > grad_clip {
            grads.scale(grad_clip / gnorm);
        }
        state.step += 1;
        let t = state.step as f64;
        let bc1 = (1.0 - (beta1 as f64).powf(t)) as f32;
        let bc2 = (1.0 - (beta2 as f64).powf(t)) as f32;

        let apply = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], wd: f32| {
            for i in 0..p.len() {
                let gi = g[i];
                m[i] = beta1 * m[i] + (1.0 - beta1) * gi;
                v[i] = beta2 * v[i] + (1.0 - beta2) * gi * gi;
                let m_hat = m[i] / bc1;
                let v_hat = v[i] / bc2;
                let decayed = if wd > 0.0 { p[i] * (1.0 - lr * wd) } else { p[i] };
                p[i] = decayed - lr * m_hat / (v_hat.sqrt() + eps);
            }
        };

        apply(&mut self.fc1_w, &grads.fc1_w, &mut state.m_fc1_w, &mut state.v_fc1_w, weight_decay);
        apply(&mut self.fc1_b, &grads.fc1_b, &mut state.m_fc1_b, &mut state.v_fc1_b, 0.0);
        apply(&mut self.fc2_w, &grads.fc2_w, &mut state.m_fc2_w, &mut state.v_fc2_w, weight_decay);
        apply(&mut self.fc2_b, &grads.fc2_b, &mut state.m_fc2_b, &mut state.v_fc2_b, 0.0);
        if !self.norm_gamma.is_empty() {
            apply(&mut self.norm_gamma, &grads.norm_gamma, &mut state.m_gamma, &mut state.v_gamma, 0.0);
        }
        Ok(gnorm)
    }

    /// Save atomically to Annul-compatible safetensors (`vision_proj.*` or `audio_proj.*`)
    /// and return the file's lowercase hex SHA-256 digest.
    pub fn save_safetensors(
        &self,
        path: &Path,
        export_bf16: bool,
        stage: &str,
        license: &str,
    ) -> Result<String> {
        let pfx = self.spec.modality.tensor_prefix();
        let id = self.spec.in_dim;
        let od = self.spec.out_dim;

        let encode_weights = |vals: &[f32]| -> (Dtype, Vec<u8>) {
            if export_bf16 {
                let mut bytes = Vec::with_capacity(vals.len() * 2);
                for &v in vals {
                    bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
                (Dtype::BF16, bytes)
            } else {
                let mut bytes = Vec::with_capacity(vals.len() * 4);
                for &v in vals {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                (Dtype::F32, bytes)
            }
        };
        let encode_f32 = |vals: &[f32]| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            bytes
        };

        let (dt_w1, b_w1) = encode_weights(&self.fc1_w);
        let b_b1 = encode_f32(&self.fc1_b);
        let (dt_w2, b_w2) = encode_weights(&self.fc2_w);
        let b_b2 = encode_f32(&self.fc2_b);
        let b_gamma = encode_f32(&self.norm_gamma);

        let mut tensors: Vec<(String, TensorView<'_>)> = Vec::with_capacity(5);
        tensors.push((
            format!("{pfx}.fc1.weight"),
            TensorView::new(dt_w1, vec![od, id], &b_w1)?,
        ));
        tensors.push((
            format!("{pfx}.fc1.bias"),
            TensorView::new(Dtype::F32, vec![od], &b_b1)?,
        ));
        tensors.push((
            format!("{pfx}.fc2.weight"),
            TensorView::new(dt_w2, vec![od, od], &b_w2)?,
        ));
        tensors.push((
            format!("{pfx}.fc2.bias"),
            TensorView::new(Dtype::F32, vec![od], &b_b2)?,
        ));
        if self.spec.norm_mode == NormMode::LearnedGammaRmsNorm {
            tensors.push((
                format!("{pfx}.norm.gamma"),
                TensorView::new(Dtype::F32, vec![od], &b_gamma)?,
            ));
        }

        let mut meta = HashMap::new();
        meta.insert("format".to_string(), "biweave_v0.2.0".to_string());
        meta.insert("biweave_format".to_string(), self.spec.modality.format_tag().to_string());
        meta.insert("target".to_string(), self.spec.name.clone());
        meta.insert("norm_mode".to_string(), self.spec.norm_mode.metadata_str().to_string());
        meta.insert("in_dim".to_string(), id.to_string());
        meta.insert("out_dim".to_string(), od.to_string());
        meta.insert("stage".to_string(), stage.to_string());
        meta.insert("license".to_string(), license.to_string());
        if let Some(ref bb) = self.spec.backbone {
            meta.insert("backbone".to_string(), bb.clone());
        }

        let serialized = safetensors::serialize(tensors, Some(meta))
            .context("biweave: safetensors serialize failed")?;
        let sha = sha256_hex(&serialized);

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("biweave: creating {}", parent.display()))?;
            }
        }
        let tmp = path.with_extension("safetensors.tmp");
        fs::write(&tmp, &serialized)
            .with_context(|| format!("biweave: writing {}", tmp.display()))?;
        fs::rename(&tmp, path)
            .with_context(|| format!("biweave: renaming {} -> {}", tmp.display(), path.display()))?;
        Ok(sha)
    }

    /// Load any Annul-compatible Biweave vision or audio connector safetensors file.
    pub fn load_safetensors(path: &Path) -> Result<Self> {
        let raw = fs::read(path).with_context(|| format!("biweave: reading {}", path.display()))?;
        let (_, meta_hdr) = SafeTensors::read_metadata(&raw)
            .with_context(|| format!("biweave: parsing header of {}", path.display()))?;
        let meta = meta_hdr.metadata().as_ref();
        let st = SafeTensors::deserialize(&raw)
            .with_context(|| format!("biweave: deserializing {}", path.display()))?;

        let modality = if st.tensor("vision_proj.fc1.weight").is_ok() {
            BiweaveModality::Vision
        } else if st.tensor("audio_proj.fc1.weight").is_ok() {
            BiweaveModality::Audio
        } else {
            bail!(
                "biweave: {} contains neither `vision_proj.fc1.weight` nor `audio_proj.fc1.weight`",
                path.display()
            );
        };
        let pfx = modality.tensor_prefix();

        let (s1, fc1_w) = decode_f32_tensor(&st, &format!("{pfx}.fc1.weight"))?;
        let (sb1, fc1_b) = decode_f32_tensor(&st, &format!("{pfx}.fc1.bias"))?;
        let (s2, fc2_w) = decode_f32_tensor(&st, &format!("{pfx}.fc2.weight"))?;
        let (sb2, fc2_b) = decode_f32_tensor(&st, &format!("{pfx}.fc2.bias"))?;

        ensure!(s1.len() == 2 && s2.len() == 2, "biweave: fc1/fc2 weights must be 2D");
        let od = s1[0];
        let id = s1[1];
        ensure!(
            sb1 == [od] && s2 == [od, od] && sb2 == [od],
            "biweave: internal projector shape mismatch (fc1={s1:?}, fc2={s2:?})"
        );

        let gamma_key = format!("{pfx}.norm.gamma");
        let (norm_mode, norm_gamma, gamma_init) = if st.tensor(&gamma_key).is_ok() {
            let (sg, g) = decode_f32_tensor(&st, &gamma_key)?;
            ensure!(sg == [od], "biweave: norm.gamma shape {sg:?} != [{od}]");
            let mean_g = g.iter().copied().sum::<f32>() / (od as f32).max(1.0);
            (NormMode::LearnedGammaRmsNorm, g, mean_g.abs().max(1e-4))
        } else {
            (NormMode::WeightlessRmsNorm, Vec::new(), 1.0)
        };

        let target_name = meta
            .and_then(|m| m.get("target"))
            .cloned()
            .unwrap_or_else(|| "custom".to_string());
        let backbone = meta.and_then(|m| m.get("backbone")).cloned();

        let spec = TargetSpec {
            name: target_name,
            modality,
            in_dim: id,
            out_dim: od,
            norm_mode,
            norm_eps: 1e-5,
            gamma_init,
            backbone,
        };
        spec.validate()?;

        Ok(Self {
            spec,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
            norm_gamma,
        })
    }
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub(crate) fn decode_f32_tensor(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let tv = st.tensor(name).with_context(|| format!("biweave: missing tensor `{name}`"))?;
    let shape = tv.shape().to_vec();
    let n: usize = shape.iter().copied().product();
    let data = tv.data();
    let vals = match tv.dtype() {
        Dtype::F32 => {
            ensure!(data.len() == n * 4, "biweave: F32 byte size mismatch on `{name}`");
            data.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        Dtype::BF16 => {
            ensure!(data.len() == n * 2, "biweave: BF16 byte size mismatch on `{name}`");
            data.chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()
        }
        other => bail!("biweave: unsupported dtype `{other:?}` on `{name}` (expected F32 or BF16)"),
    };
    Ok((shape, vals))
}
