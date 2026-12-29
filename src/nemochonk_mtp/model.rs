// SPDX-License-Identifier: Apache-2.0
//! Exact forward & analytical reverse-mode BPTT for Mistral 5 NemoChonk-Nano `blk.40` (native MTP).
//!
//! Unrolls `d = 1..=depth` steps autoregressively:
//! - `d = 1`: consumes exact served `FITQ2` `trunk_last_h` (no exposure bias at step 1).
//! - `d = 2, 3, ...`: feeds its own `mtp_last_h` back through `nextn.hnorm` + `nextn.eh_proj` AND
//!   appends live differentiable `K_d, V_d` onto the cached prefix KV window (capped at `dsa_topk`).
//!
//! Trainable sites (zero runtime overhead once merged via `save_override_safetensors`):
//! - LoRA `(A, B)` on all 9 dense `blk.40` projections (`eh_proj`, `q`, `k`, `v`, `o`, `up_sh`,
//!   `down_sh`, `lat_down`, `lat_up`).
//! - Optional trainable 1D RMSNorms (all 7 norms, scaled by `slot_lr_mult`).
//! - Optional trainable MoE router (`ffn_gate_inp`, `exp_probs_b`).
//! - Optional full-dense fine-tuning on the 9 dense projections.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Result};
use half::bf16;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;

use crate::glimmer::body::{par_for, parallel_workers, Bf16Mat};
use crate::glimmer::vk_mm::GlimmerVulkan;
use crate::loss::solospec::{SoloSpecCeMode, SoloSpecLossConfig, SoloSpecLossKind};
use crate::nemochonk_mtp::gguf::{
    dense_f32_add_dx, dense_f32_matmul_t, NemoChonkMtpConfig, NemoChonkMtpWeights,
};

pub const NUM_LORA_SITES: usize = 9;

/// The 9 dense linear projections inside `blk.40` (`nextn.*` + DSA MQA + Shared FFN + Latent MoE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpSite {
    EhProj = 0,
    AttnQ = 1,
    AttnK = 2,
    AttnV = 3,
    AttnOut = 4,
    FfnUpShexp = 5,
    FfnDownShexp = 6,
    FfnLatentDown = 7,
    FfnLatentUp = 8,
}

impl MtpSite {
    pub const ALL: [MtpSite; NUM_LORA_SITES] = [
        Self::EhProj,
        Self::AttnQ,
        Self::AttnK,
        Self::AttnV,
        Self::AttnOut,
        Self::FfnUpShexp,
        Self::FfnDownShexp,
        Self::FfnLatentDown,
        Self::FfnLatentUp,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::EhProj => "nextn.eh_proj",
            Self::AttnQ => "attn_q",
            Self::AttnK => "attn_k",
            Self::AttnV => "attn_v",
            Self::AttnOut => "attn_output",
            Self::FfnUpShexp => "ffn_up_shexp",
            Self::FfnDownShexp => "ffn_down_shexp",
            Self::FfnLatentDown => "ffn_latent_down",
            Self::FfnLatentUp => "ffn_latent_up",
        }
    }

    pub fn shape(self, c: &NemoChonkMtpConfig) -> (usize, usize) {
        match self {
            Self::EhProj => (c.dim, 2 * c.dim),
            Self::AttnQ => (c.q_dim(), c.dim),
            Self::AttnK => (c.kv_dim(), c.dim),
            Self::AttnV => (c.kv_dim(), c.dim),
            Self::AttnOut => (c.dim, c.q_dim()),
            Self::FfnUpShexp => (c.shared_ffn_dim, c.dim),
            Self::FfnDownShexp => (c.dim, c.shared_ffn_dim),
            Self::FfnLatentDown => (c.moe_latent_dim, c.dim),
            Self::FfnLatentUp => (c.dim, c.moe_latent_dim),
        }
    }
}

/// LoRA matrices (`A: [rank, cols]`, `B: [rows, rank]`) for all 9 `blk.40` dense projections.
#[derive(Clone, Debug)]
pub struct MtpLora {
    pub rank: usize,
    pub alpha: f64,
    pub a: [Vec<f32>; NUM_LORA_SITES],
    pub b: [Vec<f32>; NUM_LORA_SITES],
}

impl MtpLora {
    pub fn new(cfg: &NemoChonkMtpConfig, rank: usize, alpha: f64, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let a = std::array::from_fn(|i| {
            let (_rows, cols) = MtpSite::ALL[i].shape(cfg);
            let scale = 1.0 / (cols as f64).sqrt();
            (0..rank * cols)
                .map(|_| (((rng.next_u32() as f64 / u32::MAX as f64) * 2.0 - 1.0) * scale) as f32)
                .collect()
        });
        let b = std::array::from_fn(|i| {
            let (rows, _cols) = MtpSite::ALL[i].shape(cfg);
            vec![0.0f32; rows * rank]
        });
        Self { rank, alpha, a, b }
    }

    #[inline]
    pub fn scale(&self) -> f64 {
        if self.rank == 0 {
            0.0
        } else {
            self.alpha / self.rank as f64
        }
    }

    /// Merge LoRA deltas into base `blk.40` weights in-place (`W += (alpha/r) * B @ A`).
    pub fn merge_into(&self, weights: &mut NemoChonkMtpWeights) {
        let s = self.scale();
        if s == 0.0 {
            return;
        }
        let c = weights.cfg.clone();
        for site in MtpSite::ALL {
            let idx = site as usize;
            let (rows, cols) = site.shape(&c);
            let w = site_weight_mut(weights, site);
            let a = &self.a[idx];
            let b = &self.b[idx];
            let rank = self.rank;
            for r in 0..rows {
                for k in 0..cols {
                    let mut delta = 0.0f64;
                    for j in 0..rank {
                        delta += b[r * rank + j] as f64 * a[j * cols + k] as f64;
                    }
                    w[r * cols + k] = (w[r * cols + k] as f64 + s * delta) as f32;
                }
            }
        }
    }

    /// Save LoRA sidecar (`blk40_mtp_lora.safetensors`). No-op when `rank == 0`.
    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        if self.rank == 0 {
            return Ok(());
        }
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for site in MtpSite::ALL {
            let i = site as usize;
            let name = site.name();
            let cols = self.a[i].len() / self.rank.max(1);
            let rows = self.b[i].len() / self.rank.max(1);
            let ab: Vec<u8> = self.a[i].iter().flat_map(|v| v.to_le_bytes()).collect();
            let bb: Vec<u8> = self.b[i].iter().flat_map(|v| v.to_le_bytes()).collect();
            owned.push((format!("{name}.lora_A"), vec![self.rank, cols], ab));
            owned.push((format!("{name}.lora_B"), vec![rows, self.rank], bb));
        }
        let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        for (n, sh, b) in &owned {
            views.insert(n.clone(), TensorView::new(StDtype::F32, sh.clone(), b)?);
        }
        let meta = std::collections::HashMap::from([
            ("rank".to_string(), self.rank.to_string()),
            ("alpha".to_string(), self.alpha.to_string()),
        ]);
        if let Some(p) = path.parent() {
            if !p.as_os_str().is_empty() {
                std::fs::create_dir_all(p)?;
            }
        }
        safetensors::serialize_to_file(&views, Some(meta), path)?;
        Ok(())
    }

    /// Load LoRA sidecar (`blk40_mtp_lora.safetensors`).
    pub fn load_safetensors(path: &Path, cfg: &NemoChonkMtpConfig, alpha_override: Option<f64>) -> Result<Self> {
        let raw = std::fs::read(path)?;
        let (_, meta) = SafeTensors::read_metadata(&raw)?;
        let st = SafeTensors::deserialize(&raw)?;
        let read_f32 = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> {
            let tv = st.tensor(name)?;
            if tv.dtype() != StDtype::F32 {
                bail!("expected F32 for {name}, got {:?}", tv.dtype());
            }
            let vals = tv.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            Ok((tv.shape().to_vec(), vals))
        };
        let (sa0, _) = read_f32(&format!("{}.lora_A", MtpSite::EhProj.name()))?;
        if sa0.len() != 2 || sa0[0] == 0 {
            bail!("invalid LoRA A tensor shape at {}: expected 2D [rank, cols] with rank > 0, got {sa0:?}", MtpSite::EhProj.name());
        }
        let rank = sa0[0];
        let alpha = match alpha_override {
            Some(a) => a,
            None => match meta.metadata().as_ref().and_then(|m| m.get("alpha")) {
                Some(s) => {
                    let parsed: f64 = s.parse().map_err(|_| anyhow::anyhow!("invalid metadata alpha={s:?}"))?;
                    if !parsed.is_finite() {
                        bail!("non-finite metadata alpha={s:?}");
                    }
                    parsed
                }
                None => rank as f64,
            },
        };
        let mut a: [Vec<f32>; NUM_LORA_SITES] = std::array::from_fn(|_| Vec::new());
        let mut b: [Vec<f32>; NUM_LORA_SITES] = std::array::from_fn(|_| Vec::new());
        for site in MtpSite::ALL {
            let (rows, cols) = site.shape(cfg);
            let (sa, va) = read_f32(&format!("{}.lora_A", site.name()))?;
            let (sb, vb) = read_f32(&format!("{}.lora_B", site.name()))?;
            if sa != vec![rank, cols] || sb != vec![rows, rank] {
                bail!("LoRA shape mismatch at {}: A={sa:?} B={sb:?}", site.name());
            }
            a[site as usize] = va;
            b[site as usize] = vb;
        }
        Ok(Self {
            rank,
            alpha,
            a,
            b,
        })
    }
}

/// Gradients for LoRA `(A, B)`.
#[derive(Clone, Debug)]
pub struct MtpLoraGrads {
    pub a: [Vec<f64>; NUM_LORA_SITES],
    pub b: [Vec<f64>; NUM_LORA_SITES],
}

impl MtpLoraGrads {
    pub fn zeros(lora: &MtpLora) -> Self {
        Self {
            a: std::array::from_fn(|i| vec![0.0f64; lora.a[i].len()]),
            b: std::array::from_fn(|i| vec![0.0f64; lora.b[i].len()]),
        }
    }

    pub fn zero_out(&mut self) {
        for i in 0..NUM_LORA_SITES {
            self.a[i].fill(0.0);
            self.b[i].fill(0.0);
        }
    }
}

/// Optional trainable 1D RMSNorms and router weights.
#[derive(Clone, Debug)]
pub struct MtpDenseParams {
    pub train_norms: bool,
    pub train_router: bool,
    pub train_full_dense: bool,
}

impl Default for MtpDenseParams {
    fn default() -> Self {
        Self {
            train_norms: true,
            train_router: false,
            train_full_dense: false,
        }
    }
}

/// Gradients for trainable norms, router, and optional full-dense base weights.
#[derive(Clone, Debug)]
pub struct MtpDenseGrads {
    pub enorm: Vec<f64>,
    pub hnorm: Vec<f64>,
    pub shared_head_norm: Vec<f64>,
    pub attn_norm: Vec<f64>,
    pub ffn_norm: Vec<f64>,
    pub ffn_pre_exp_norm: Vec<f64>,
    pub ffn_routed_norm: Vec<f64>,
    pub ffn_gate_inp: Vec<f64>,
    pub exp_probs_b: Vec<f64>,
    pub full_dense: [Vec<f64>; NUM_LORA_SITES],
}

impl MtpDenseGrads {
    pub fn zeros(w: &NemoChonkMtpWeights) -> Self {
        Self {
            enorm: vec![0.0; w.enorm.len()],
            hnorm: vec![0.0; w.hnorm.len()],
            shared_head_norm: vec![0.0; w.shared_head_norm.len()],
            attn_norm: vec![0.0; w.attn_norm.len()],
            ffn_norm: vec![0.0; w.ffn_norm.len()],
            ffn_pre_exp_norm: vec![0.0; w.ffn_pre_exp_norm.len()],
            ffn_routed_norm: vec![0.0; w.ffn_routed_norm.len()],
            ffn_gate_inp: vec![0.0; w.ffn_gate_inp.len()],
            exp_probs_b: vec![0.0; w.exp_probs_b.len()],
            full_dense: std::array::from_fn(|i| vec![0.0; site_weight_ref(w, MtpSite::ALL[i]).len()]),
        }
    }

    pub fn zero_out(&mut self) {
        self.enorm.fill(0.0);
        self.hnorm.fill(0.0);
        self.shared_head_norm.fill(0.0);
        self.attn_norm.fill(0.0);
        self.ffn_norm.fill(0.0);
        self.ffn_pre_exp_norm.fill(0.0);
        self.ffn_routed_norm.fill(0.0);
        self.ffn_gate_inp.fill(0.0);
        self.exp_probs_b.fill(0.0);
        for d in &mut self.full_dense {
            d.fill(0.0);
        }
    }
}

/// Default training hyperparameters (`lr <= 2.5e-4`, `slot_lr_mult = 3..4x`).
#[derive(Clone, Debug)]
pub struct MtpTrainOpts {
    pub depth: usize,
    pub rank: usize,
    pub alpha: f64,
    pub lr: f64,
    pub slot_lr_mult: f64,
    pub weight_decay: f64,
    pub grad_clip: f64,
    pub min_p: f64,
    pub temperature: f64,
    pub loss_cfg: SoloSpecLossConfig,
    pub dense: MtpDenseParams,
}

impl Default for MtpTrainOpts {
    fn default() -> Self {
        Self {
            depth: 3,
            rank: 64,
            alpha: 64.0,
            lr: 2.0e-4,
            slot_lr_mult: 3.0,
            weight_decay: 0.01,
            grad_clip: 1.0,
            min_p: 0.005,
            temperature: 1.0,
            loss_cfg: SoloSpecLossConfig {
                kind: SoloSpecLossKind::ElCe,
                lambda_tv: 2.7,
                lambda_ce: 0.3,
                gamma: 0.0,
                ce_mode: SoloSpecCeMode::SoftDist,
            },
            dense: MtpDenseParams::default(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct MtpEvalMetrics {
    pub steps: usize,
    pub loss: f64,
    pub tv_component: f64,
    pub ce_component: f64,
    pub expected_length: f64,
    /// Per-depth exact acceptance `E[1 - TV(p_d, q_d)]` (`d = 0..depth`).
    pub acc_by_depth: Vec<f64>,
    /// Per-depth top-1 exact agreement (`d = 0..depth`).
    pub top1_by_depth: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct MtpStepResult {
    pub loss: f64,
    pub tv_component: f64,
    pub ce_component: f64,
    pub expected_length: f64,
    pub acc_by_depth: Vec<f64>,
    pub top1_by_depth: Vec<f64>,
    pub d_logits: Vec<Vec<f64>>,
}

#[inline]
pub fn site_weight_ref(w: &NemoChonkMtpWeights, site: MtpSite) -> &[f32] {
    match site {
        MtpSite::EhProj => &w.eh_proj,
        MtpSite::AttnQ => &w.attn_q,
        MtpSite::AttnK => &w.attn_k,
        MtpSite::AttnV => &w.attn_v,
        MtpSite::AttnOut => &w.attn_out,
        MtpSite::FfnUpShexp => &w.ffn_up_shexp,
        MtpSite::FfnDownShexp => &w.ffn_down_shexp,
        MtpSite::FfnLatentDown => &w.ffn_latent_down,
        MtpSite::FfnLatentUp => &w.ffn_latent_up,
    }
}

#[inline]
pub fn site_weight_mut(w: &mut NemoChonkMtpWeights, site: MtpSite) -> &mut [f32] {
    match site {
        MtpSite::EhProj => &mut w.eh_proj,
        MtpSite::AttnQ => &mut w.attn_q,
        MtpSite::AttnK => &mut w.attn_k,
        MtpSite::AttnV => &mut w.attn_v,
        MtpSite::AttnOut => &mut w.attn_out,
        MtpSite::FfnUpShexp => &mut w.ffn_up_shexp,
        MtpSite::FfnDownShexp => &mut w.ffn_down_shexp,
        MtpSite::FfnLatentDown => &mut w.ffn_latent_down,
        MtpSite::FfnLatentUp => &mut w.ffn_latent_up,
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn clamped_relu2(x: f64, c: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let r = c * (x / c).tanh();
    r * r
}

#[inline]
fn clamped_relu2_deriv(x: f64, c: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let t = (x / c).tanh();
    let r = c * t;
    2.0 * r * (1.0 - t * t)
}

fn rms_norm_fwd(x: &[f64], w: &[f32], eps: f64) -> (Vec<f64>, f64) {
    let n = x.len();
    let ss: f64 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (ss / n as f64 + eps).sqrt();
    let y = (0..n).map(|i| x[i] * inv * w[i] as f64).collect();
    (y, inv)
}

fn rms_norm_bwd(
    x: &[f64],
    w: &[f32],
    inv: f64,
    dy: &[f64],
    dx: &mut [f64],
    dw: Option<&mut [f64]>,
) {
    let n = x.len();
    let mut dot_ux = 0.0f64;
    for i in 0..n {
        let u = dy[i] * w[i] as f64;
        dot_ux += u * x[i];
    }
    let coeff = dot_ux * inv * inv / n as f64;
    for i in 0..n {
        let u = dy[i] * w[i] as f64;
        dx[i] += inv * (u - x[i] * coeff);
    }
    if let Some(dw_buf) = dw {
        for i in 0..n {
            dw_buf[i] += dy[i] * x[i] * inv;
        }
    }
}

fn linear_lora_fwd(
    w: &[f32],
    rows: usize,
    cols: usize,
    lora: Option<(&[f32], &[f32], usize, f64)>,
    x: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut y = dense_f32_matmul_t(w, rows, cols, x, 1);
    let h_lo = if let Some((a, b, rank, scale)) = lora {
        if rank > 0 && scale != 0.0 {
            let mut h = vec![0.0f64; rank];
            for j in 0..rank {
                let ar = &a[j * cols..(j + 1) * cols];
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc += ar[c] as f64 * x[c];
                }
                h[j] = acc;
            }
            for r in 0..rows {
                let br = &b[r * rank..(r + 1) * rank];
                let mut acc = 0.0f64;
                for j in 0..rank {
                    acc += br[j] as f64 * h[j];
                }
                y[r] += scale * acc;
            }
            h
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    (y, h_lo)
}

#[allow(clippy::too_many_arguments)]
fn linear_lora_bwd(
    w: &[f32],
    rows: usize,
    cols: usize,
    lora: Option<(&[f32], &[f32], usize, f64)>,
    x: &[f64],
    h_lo: &[f64],
    dy: &[f64],
    dx: &mut [f64],
    mut d_lora: Option<(&mut [f64], &mut [f64])>,
    mut d_full: Option<&mut [f64]>,
) {
    dense_f32_add_dx(w, rows, cols, dy, 1, dx);
    if let Some(df) = d_full.as_deref_mut() {
        for r in 0..rows {
            let g = dy[r];
            if g == 0.0 {
                continue;
            }
            let dfr = &mut df[r * cols..(r + 1) * cols];
            for c in 0..cols {
                dfr[c] += g * x[c];
            }
        }
    }
    if let Some((a, b, rank, scale)) = lora {
        if rank > 0 && scale != 0.0 {
            let mut dh = vec![0.0f64; rank];
            for r in 0..rows {
                let g = scale * dy[r];
                if g == 0.0 {
                    continue;
                }
                let br = &b[r * rank..(r + 1) * rank];
                for j in 0..rank {
                    dh[j] += g * br[j] as f64;
                }
            }
            if let Some((da, db)) = d_lora.as_mut() {
                for r in 0..rows {
                    let g = scale * dy[r];
                    if g == 0.0 {
                        continue;
                    }
                    let dbr = &mut db[r * rank..(r + 1) * rank];
                    for j in 0..rank {
                        dbr[j] += g * h_lo[j];
                    }
                }
                for j in 0..rank {
                    let g = dh[j];
                    if g == 0.0 {
                        continue;
                    }
                    let dar = &mut da[j * cols..(j + 1) * cols];
                    for c in 0..cols {
                        dar[c] += g * x[c];
                    }
                }
            }
            for j in 0..rank {
                let g = dh[j];
                if g == 0.0 {
                    continue;
                }
                let ar = &a[j * cols..(j + 1) * cols];
                for c in 0..cols {
                    dx[c] += g * ar[c] as f64;
                }
            }
        }
    }
}

/// Filter a sparse probability row using Mistral's exact `min_p` threshold (`p >= max_p * min_p`)
/// and renormalize to sum to `1.0`.
pub fn apply_min_p_filter(raw: &[(u32, f64)], min_p: f64) -> Vec<(u32, f64)> {
    let mut max_p = 0.0f64;
    for &(_, p) in raw {
        if p > max_p && p.is_finite() {
            max_p = p;
        }
    }
    if max_p <= 0.0 {
        return Vec::new();
    }
    let thresh = if min_p > 0.0 { max_p * min_p } else { 0.0 };
    let mut kept: Vec<(u32, f64)> = raw
        .iter()
        .copied()
        .filter(|&(_, p)| p.is_finite() && p >= thresh && p > 0.0)
        .collect();
    if kept.is_empty() {
        return raw.iter().copied().filter(|&(_, p)| p > 0.0).collect();
    }
    let s: f64 = kept.iter().map(|&(_, p)| p).sum();
    if s > 0.0 {
        let inv = 1.0 / s;
        for (_, p) in &mut kept {
            *p *= inv;
        }
    }
    kept
}

#[derive(Clone, Debug)]
pub(crate) struct StepCache {
    emb: Vec<f64>,
    h_in: Vec<f64>,
    enorm_inv: f64,
    hnorm_inv: f64,
    cat: Vec<f64>,
    r0: Vec<f64>,
    attn_norm_inv: f64,
    x1: Vec<f64>,
    sc_norm_inv: f64,
    x_sc: Vec<f64>,
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    attn_probs: Vec<Vec<f64>>, // [n_heads][len_vis]
    win_offset: usize,
    attn_out: Vec<f64>,
    r1: Vec<f64>,
    ffn_norm_inv: f64,
    x2: Vec<f64>,
    sh_pre: Vec<f64>,
    sh_act: Vec<f64>,
    topk_ids: Vec<usize>,
    topk_scores: Vec<f64>,
    topk_weights: Vec<f64>,
    exp_pre: Vec<Vec<f64>>,
    exp_down_unweighted: Vec<Vec<f64>>,
    lat_sum: Vec<f64>,
    routed_norm_inv: f64,
    lat_out: Vec<f64>,
    r2: Vec<f64>,
    final_norm_inv: f64,
    h_lo: [Vec<f64>; NUM_LORA_SITES],
}

/// Saved intermediates for exact multi-step BPTT (`d = 1..=depth`).
#[derive(Clone, Debug)]
pub struct MtpUnrolledCache {
    pub k_pre: Vec<f64>,
    pub v_pre: Vec<f64>,
    pub n_pre: usize,
    pub(crate) steps: Vec<StepCache>,
}

/// Output of unrolled `blk.40` forward (`depth` steps).
#[derive(Clone, Debug)]
pub struct MtpUnrolledOut {
    pub h_outs: Vec<Vec<f64>>,
    pub logits: Vec<Vec<f64>>,
    pub cache: MtpUnrolledCache,
}

fn lm_head_fwd_cpu(head: &Bf16Mat, h: &[f64]) -> Vec<f64> {
    let vocab = head.out_dim;
    let dim = head.in_dim;
    let mut out = vec![0.0f64; vocab];
    let out_addr = out.as_mut_ptr() as usize;
    let workers = parallel_workers(vocab, vocab.saturating_mul(dim), 262_144)
        .min(vocab)
        .max(1);
    let data = &head.data;
    par_for(workers, |wi| {
        let chunk = vocab.div_ceil(workers);
        let v0 = wi * chunk;
        let v1 = (v0 + chunk).min(vocab);
        for v in v0..v1 {
            let row = &data[v * dim..(v + 1) * dim];
            let mut acc = 0.0f64;
            for c in 0..dim {
                acc += h[c] * bf16::from_bits(row[c]).to_f32() as f64;
            }
            unsafe {
                *(out_addr as *mut f64).add(v) = acc;
            }
        }
    });
    out
}

fn lm_head_bwd_cpu(head: &Bf16Mat, d_logits: &[f64]) -> Vec<f64> {
    let vocab = head.out_dim;
    let dim = head.in_dim;
    let workers = parallel_workers(vocab, vocab.saturating_mul(dim), 262_144)
        .min(vocab)
        .max(1);
    let data = &head.data;
    let mut partials = vec![vec![0.0f64; dim]; workers];
    let p_addr = partials.as_mut_ptr() as usize;
    par_for(workers, |wi| {
        let chunk = vocab.div_ceil(workers);
        let v0 = wi * chunk;
        let v1 = (v0 + chunk).min(vocab);
        let acc = unsafe { &mut *(p_addr as *mut Vec<f64>).add(wi) };
        for v in v0..v1 {
            let g = d_logits[v];
            if g == 0.0 {
                continue;
            }
            let row = &data[v * dim..(v + 1) * dim];
            for c in 0..dim {
                acc[c] += g * bf16::from_bits(row[c]).to_f32() as f64;
            }
        }
    });
    let mut dh = vec![0.0f64; dim];
    for part in partials {
        for c in 0..dim {
            dh[c] += part[c];
        }
    }
    dh
}

fn lora_arg(lora: Option<&MtpLora>, site: MtpSite) -> Option<(&[f32], &[f32], usize, f64)> {
    lora.map(|l| {
        let i = site as usize;
        (l.a[i].as_slice(), l.b[i].as_slice(), l.rank, l.scale())
    })
}

/// Forward unroll of `blk.40` for `step_tokens.len()` consecutive draft depths.
/// `vk` is reserved for optional Vulkan offload of the `[depth, D] @ [D, V]` LM head.
pub fn forward_mtp_unrolled(
    w: &NemoChonkMtpWeights,
    lora: Option<&MtpLora>,
    step_tokens: &[u32],
    trunk_h: &[f64],
    k_pre: &[f64],
    v_pre: &[f64],
    vk: Option<&GlimmerVulkan>,
) -> Result<MtpUnrolledOut> {
    forward_mtp_unrolled_with_noise(w, lora, step_tokens, trunk_h, k_pre, v_pre, vk, 0.0, None)
}

#[inline]
fn next_standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1 = ((rng.next_u32() as f64) + 1.0) / ((u32::MAX as f64) + 2.0);
    let u2 = (rng.next_u32() as f64) / ((u32::MAX as f64) + 1.0);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Forward unroll of `blk.40` with optional continuous Gaussian feature noise on self-rolled
/// `h_prev` for `d >= 2` (`step_idx >= 1`), keeping discrete tokens strictly teacher-aligned.
#[allow(clippy::too_many_arguments)]
pub fn forward_mtp_unrolled_with_noise(
    w: &NemoChonkMtpWeights,
    lora: Option<&MtpLora>,
    step_tokens: &[u32],
    trunk_h: &[f64],
    k_pre: &[f64],
    v_pre: &[f64],
    vk: Option<&GlimmerVulkan>,
    h_noise_sigma: f64,
    mut noise_rng: Option<&mut ChaCha8Rng>,
) -> Result<MtpUnrolledOut> {
    let c = &w.cfg;
    let d_dim = c.dim;
    let kv_dim = c.kv_dim();
    let hd = c.head_dim;
    let nh = c.n_heads;
    let n_pre = k_pre.len() / kv_dim.max(1);
    let depth = step_tokens.len();
    if trunk_h.len() != d_dim {
        bail!("trunk_h len {} != dim {d_dim}", trunk_h.len());
    }
    if k_pre.len() != n_pre * kv_dim || v_pre.len() != n_pre * kv_dim {
        bail!("prefix KV shape mismatch");
    }

    let mut live_k: Vec<Vec<f64>> = Vec::with_capacity(depth);
    let mut live_v: Vec<Vec<f64>> = Vec::with_capacity(depth);
    let mut steps: Vec<StepCache> = Vec::with_capacity(depth);
    let mut h_outs: Vec<Vec<f64>> = Vec::with_capacity(depth);
    let mut h_prev = trunk_h.to_vec();
    let attn_scale = 1.0 / (hd as f64).sqrt();

    for (step_idx, &tok) in step_tokens.iter().enumerate() {
        let h_in_step = if step_idx >= 1 && h_noise_sigma > 0.0 {
            if let Some(rng) = noise_rng.as_deref_mut() {
                let rms = (h_prev.iter().map(|&v| v * v).sum::<f64>() / d_dim as f64 + c.norm_eps).sqrt();
                let std = h_noise_sigma * rms;
                h_prev.iter().map(|&v| v + std * next_standard_normal(rng)).collect()
            } else {
                h_prev.clone()
            }
        } else {
            h_prev.clone()
        };
        let mut emb = vec![0.0f64; d_dim];
        let tok_u = tok as usize;
        if tok_u >= w.token_embd.out_dim {
            bail!("token_id {tok_u} >= vocab {}", w.token_embd.out_dim);
        }
        let erow = &w.token_embd.data[tok_u * d_dim..(tok_u + 1) * d_dim];
        for j in 0..d_dim {
            emb[j] = bf16::from_bits(erow[j]).to_f32() as f64;
        }
        let (en, enorm_inv) = rms_norm_fwd(&emb, &w.enorm, c.norm_eps);
        let (hn, hnorm_inv) = rms_norm_fwd(&h_in_step, &w.hnorm, c.norm_eps);
        let mut cat = Vec::with_capacity(2 * d_dim);
        cat.extend_from_slice(&en);
        cat.extend_from_slice(&hn);

        let mut h_lo: [Vec<f64>; NUM_LORA_SITES] = std::array::from_fn(|_| Vec::new());
        let (r0, hl0) = linear_lora_fwd(&w.eh_proj, d_dim, 2 * d_dim, lora_arg(lora, MtpSite::EhProj), &cat);
        h_lo[MtpSite::EhProj as usize] = hl0;

        let (x1, attn_norm_inv) = rms_norm_fwd(&r0, &w.attn_norm, c.norm_eps);
        let (x_sc, sc_norm_inv) = if w.has_shortcut_moe() {
            rms_norm_fwd(&r0, &w.ffn_pre_exp_norm, c.norm_eps)
        } else {
            (x1.clone(), attn_norm_inv)
        };

        let (q, hlq) = linear_lora_fwd(&w.attn_q, c.q_dim(), d_dim, lora_arg(lora, MtpSite::AttnQ), &x1);
        let (k, hlk) = linear_lora_fwd(&w.attn_k, kv_dim, d_dim, lora_arg(lora, MtpSite::AttnK), &x1);
        let (v, hlv) = linear_lora_fwd(&w.attn_v, kv_dim, d_dim, lora_arg(lora, MtpSite::AttnV), &x1);
        h_lo[MtpSite::AttnQ as usize] = hlq;
        h_lo[MtpSite::AttnK as usize] = hlk;
        h_lo[MtpSite::AttnV as usize] = hlv;

        live_k.push(k.clone());
        live_v.push(v.clone());

        let total_vis = n_pre + live_k.len();
        let win_offset = total_vis.saturating_sub(c.dsa_topk);
        let len_vis = total_vis - win_offset;
        let get_k = |t_abs: usize| -> &[f64] {
            if t_abs < n_pre {
                &k_pre[t_abs * kv_dim..(t_abs + 1) * kv_dim]
            } else {
                &live_k[t_abs - n_pre]
            }
        };
        let get_v = |t_abs: usize| -> &[f64] {
            if t_abs < n_pre {
                &v_pre[t_abs * kv_dim..(t_abs + 1) * kv_dim]
            } else {
                &live_v[t_abs - n_pre]
            }
        };

        let mut attn_out = vec![0.0f64; c.q_dim()];
        let mut attn_probs = vec![vec![0.0f64; len_vis]; nh];
        for h in 0..nh {
            let qh = &q[h * hd..(h + 1) * hd];
            let kvh = h * c.n_kv_heads / nh;
            let mut max_s = f64::NEG_INFINITY;
            let probs = &mut attn_probs[h];
            for ti in 0..len_vis {
                let kt = &get_k(win_offset + ti)[kvh * hd..(kvh + 1) * hd];
                let mut s = 0.0f64;
                for j in 0..hd {
                    s += qh[j] * kt[j];
                }
                s *= attn_scale;
                probs[ti] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f64;
            for p in probs.iter_mut() {
                *p = (*p - max_s).exp();
                sum_e += *p;
            }
            let inv_sum = 1.0 / sum_e;
            for p in probs.iter_mut() {
                *p *= inv_sum;
            }
            let oh = &mut attn_out[h * hd..(h + 1) * hd];
            for ti in 0..len_vis {
                let pw = probs[ti];
                let vt = &get_v(win_offset + ti)[kvh * hd..(kvh + 1) * hd];
                for j in 0..hd {
                    oh[j] += pw * vt[j];
                }
            }
        }

        let (ao_proj, hlo) = linear_lora_fwd(&w.attn_out, d_dim, c.q_dim(), lora_arg(lora, MtpSite::AttnOut), &attn_out);
        h_lo[MtpSite::AttnOut as usize] = hlo;
        let r1: Vec<f64> = (0..d_dim).map(|j| r0[j] + ao_proj[j]).collect();
        let (x2, ffn_norm_inv) = rms_norm_fwd(&r1, &w.ffn_norm, c.norm_eps);

        // Shared expert (clamped ReLU^2)
        let (sh_pre, hl_su) = linear_lora_fwd(&w.ffn_up_shexp, c.shared_ffn_dim, d_dim, lora_arg(lora, MtpSite::FfnUpShexp), &x2);
        h_lo[MtpSite::FfnUpShexp as usize] = hl_su;
        let sh_act: Vec<f64> = sh_pre.iter().map(|&v| clamped_relu2(v, c.clamp_scale)).collect();
        let (sh_out, hl_sd) = linear_lora_fwd(&w.ffn_down_shexp, d_dim, c.shared_ffn_dim, lora_arg(lora, MtpSite::FfnDownShexp), &sh_act);
        h_lo[MtpSite::FfnDownShexp as usize] = hl_sd;

        // Sigmoid-bias top-k routed latent MoE (`k_nc_router_sigmoid_bias_topk`)
        let r_in = if w.has_shortcut_moe() { &x_sc } else { &x2 };
        let r_logits = dense_f32_matmul_t(&w.ffn_gate_inp, c.n_experts, d_dim, r_in, 1);
        let mut keys: Vec<(f64, usize, f64)> = (0..c.n_experts)
            .map(|e| {
                let sc = sigmoid(r_logits[e]);
                let b = w.exp_probs_b[e] as f64;
                let key = if c.router_bias_in_score_space {
                    sc + b
                } else {
                    r_logits[e] + b
                };
                (key, e, sc)
            })
            .collect();
        keys.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let top_k = c.top_k.min(c.n_experts);
        let topk_ids: Vec<usize> = keys[..top_k].iter().map(|x| x.1).collect();
        let topk_scores: Vec<f64> = keys[..top_k].iter().map(|x| x.2).collect();
        let score_sum: f64 = topk_scores.iter().sum();
        let inv_s = if score_sum > 0.0 { c.routed_scale / score_sum } else { 0.0 };
        let topk_weights: Vec<f64> = topk_scores.iter().map(|&s| s * inv_s).collect();

        let (lat_in, hl_ld) = linear_lora_fwd(&w.ffn_latent_down, c.moe_latent_dim, d_dim, lora_arg(lora, MtpSite::FfnLatentDown), r_in);
        h_lo[MtpSite::FfnLatentDown as usize] = hl_ld;

        let mut exp_pre = Vec::with_capacity(top_k);
        let mut exp_down_unweighted = Vec::with_capacity(top_k);
        let mut lat_sum = vec![0.0f64; c.moe_latent_dim];
        for slot in 0..top_k {
            let eid = topk_ids[slot];
            let up = w.expert_up_matmul_t(eid, &lat_in, 1);
            let act: Vec<f64> = up.iter().map(|&v| clamped_relu2(v, c.clamp_scale)).collect();
            let dn = w.expert_down_matmul_t(eid, &act, 1);
            let wk = topk_weights[slot];
            for j in 0..c.moe_latent_dim {
                lat_sum[j] += wk * dn[j];
            }
            exp_pre.push(up);
            exp_down_unweighted.push(dn);
        }
        let (lat_out, routed_norm_inv) = rms_norm_fwd(&lat_sum, &w.ffn_routed_norm, c.norm_eps);
        let (routed_out, hl_lu) = linear_lora_fwd(&w.ffn_latent_up, d_dim, c.moe_latent_dim, lora_arg(lora, MtpSite::FfnLatentUp), &lat_out);
        h_lo[MtpSite::FfnLatentUp as usize] = hl_lu;

        let r2: Vec<f64> = (0..d_dim).map(|j| r1[j] + sh_out[j] + routed_out[j]).collect();
        let (h_out, final_norm_inv) = rms_norm_fwd(&r2, &w.shared_head_norm, c.norm_eps);
        h_outs.push(h_out.clone());
        steps.push(StepCache {
            emb,
            h_in: h_in_step,
            enorm_inv,
            hnorm_inv,
            cat,
            r0,
            attn_norm_inv,
            x1,
            sc_norm_inv,
            x_sc,
            q,
            k,
            v,
            attn_probs,
            win_offset,
            attn_out,
            r1,
            ffn_norm_inv,
            x2,
            sh_pre,
            sh_act,
            topk_ids,
            topk_scores,
            topk_weights,
            exp_pre,
            exp_down_unweighted,
            lat_sum,
            routed_norm_inv,
            lat_out,
            r2,
            final_norm_inv,
            h_lo,
        });
        h_prev = h_out;
    }

    // Batched LM head (`[depth, D] @ [D, head_vocab]`), using Vulkan when provided.
    let head_vocab = w.head_vocab();
    let logits: Vec<Vec<f64>> = if let Some(vk_dev) = vk {
        let mut flat_h = Vec::with_capacity(depth * d_dim);
        for h in &h_outs {
            flat_h.extend_from_slice(h);
        }
        let flat_l = vk_dev.matmul_t(&flat_h, &w.output_weight.data, depth, head_vocab, d_dim)?;
        flat_l
            .chunks_exact(head_vocab)
            .map(|r| r.to_vec())
            .collect()
    } else {
        h_outs.iter().map(|h| lm_head_fwd_cpu(&w.output_weight, h)).collect()
    };

    Ok(MtpUnrolledOut {
        h_outs,
        logits,
        cache: MtpUnrolledCache {
            k_pre: k_pre.to_vec(),
            v_pre: v_pre.to_vec(),
            n_pre,
            steps,
        },
    })
}

/// Exact division-free `L_EL_CE` / `L_TV_CE` over `min_p`-filtered served `FITQ2` targets.
/// Computes full-vocab softmax in `f64`, exact per-depth acceptance `1 - TV(p_d, q_d)`, and
/// exact gradients `dL / d(logits_d)`.
pub fn compute_mtp_step_loss(
    logits_per_depth: &[Vec<f64>],
    raw_targets_per_depth: &[Vec<(u32, f64)>],
    temperature: f64,
    min_p: f64,
    cfg: &SoloSpecLossConfig,
) -> Result<MtpStepResult> {
    compute_mtp_step_loss_with_masses(
        logits_per_depth,
        raw_targets_per_depth,
        None,
        temperature,
        min_p,
        cfg,
    )
}

/// Exact division-free `L_EL_CE` / `L_TV_CE` with optional per-depth surviving in-vocab mass
/// `target_masses` (`m_d in [0, 1]`) when training against a compact `d2t`-sliced LM head.
///
/// When `m_d < 1.0` (partial OOV target mass at depth `d`), `raw_targets_per_depth[d]` holds the
/// conditional in-vocab distribution `\tilde{p}_d` (`sum == 1.0`), so `q - \tilde{p}_d` retains an
/// exact zero-sum softmax gradient while true acceptance `a_d = m_d * (1 - TV(\tilde{p}_d, q_d))`
/// and CE weight `m_d` remain continuous across the `min_p` threshold and never over-weight
/// OOV-dominated depths or unreachable downstream `ElCe` prefix steps.
pub fn compute_mtp_step_loss_with_masses(
    logits_per_depth: &[Vec<f64>],
    raw_targets_per_depth: &[Vec<(u32, f64)>],
    target_masses: Option<&[f64]>,
    temperature: f64,
    min_p: f64,
    cfg: &SoloSpecLossConfig,
) -> Result<MtpStepResult> {
    cfg.validate().map_err(|e| anyhow::anyhow!("{e}"))?;
    let d_len = logits_per_depth.len();
    if d_len == 0 || d_len != raw_targets_per_depth.len() {
        bail!("loss depth mismatch: logits={d_len} targets={}", raw_targets_per_depth.len());
    }
    if let Some(ms) = target_masses {
        if ms.len() != d_len {
            bail!("target_masses len {} != depth {d_len}", ms.len());
        }
    }
    let inv_t = 1.0 / temperature.max(1e-6);

    let mut q_all: Vec<Vec<f64>> = Vec::with_capacity(d_len);
    let mut p_filt_all: Vec<Vec<(u32, f64)>> = Vec::with_capacity(d_len);
    let mut mass_all = Vec::with_capacity(d_len);
    let mut tv_all = Vec::with_capacity(d_len);
    let mut acc_all = Vec::with_capacity(d_len);
    let mut top1_all = Vec::with_capacity(d_len);
    let mut ce_all = Vec::with_capacity(d_len);
    let mut argmax_p_all = Vec::with_capacity(d_len);

    for d in 0..d_len {
        let row = &logits_per_depth[d];
        let vocab = row.len();
        let mut max_z = f64::NEG_INFINITY;
        for &z in row {
            let s = z * inv_t;
            if s > max_z {
                max_z = s;
            }
        }
        let mut q = vec![0.0f64; vocab];
        let mut sum_e = 0.0f64;
        let mut q_best_id = 0usize;
        let mut q_best_v = f64::NEG_INFINITY;
        for v in 0..vocab {
            let e = (row[v] * inv_t - max_z).exp();
            q[v] = e;
            sum_e += e;
            if row[v] > q_best_v {
                q_best_v = row[v];
                q_best_id = v;
            }
        }
        let inv_s = 1.0 / sum_e;
        let log_z = max_z + sum_e.ln();
        for qv in &mut q {
            *qv *= inv_s;
        }

        let pf = apply_min_p_filter(&raw_targets_per_depth[d], min_p);
        let mut overlap = 0.0f64;
        let mut ce = 0.0f64;
        let mut p_best_id = 0usize;
        let mut p_best_v = -1.0f64;
        for &(tok, pv) in &pf {
            let tu = tok as usize;
            if tu >= vocab {
                continue;
            }
            if pv > p_best_v {
                p_best_v = pv;
                p_best_id = tu;
            }
            overlap += pv.min(q[tu]);
            if matches!(cfg.ce_mode, SoloSpecCeMode::SoftDist) {
                let log_q = row[tu] * inv_t - log_z;
                ce -= pv * log_q;
            }
        }
        if matches!(cfg.ce_mode, SoloSpecCeMode::HardArgmax) && !pf.is_empty() {
            ce = -(row[p_best_id] * inv_t - log_z);
        }
        let eff_mass = if pf.is_empty() {
            0.0
        } else {
            target_masses.map_or(1.0, |ms| ms[d].clamp(0.0, 1.0))
        };
        let acc = (eff_mass * overlap.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let tv = 1.0 - acc;
        mass_all.push(eff_mass);
        tv_all.push(tv);
        acc_all.push(acc);
        top1_all.push(if eff_mass > 0.0 && q_best_id == p_best_id { 1.0 } else { 0.0 });
        ce_all.push(eff_mass * ce);
        argmax_p_all.push(p_best_id);
        p_filt_all.push(pf);
        q_all.push(q);
    }

    // Division-free dL_tv / d(tv_k)
    let mut d_tv_w = vec![0.0f64; d_len];
    let mut expected_length = 0.0f64;
    let mut tv_component = 0.0f64;
    match cfg.kind {
        SoloSpecLossKind::TvCe => {
            for k in 0..d_len {
                let disc = (-cfg.gamma * k as f64).exp();
                tv_component += disc * tv_all[k];
                d_tv_w[k] = cfg.lambda_tv * disc;
            }
            let mut pref = 1.0f64;
            for &a in &acc_all {
                pref *= a;
                expected_length += pref;
            }
        }
        SoloSpecLossKind::ElCe => {
            let mut pref = vec![1.0f64; d_len + 1];
            for k in 0..d_len {
                pref[k + 1] = pref[k] * acc_all[k];
                expected_length += pref[k + 1];
            }
            tv_component = 1.0 - expected_length / d_len as f64;
            // d(tv_component)/d(tv_k) = (1/D) * pref[k] * S_k where S_{D-1} = 1, S_k = 1 + a_{k+1} * S_{k+1}
            let mut s = 0.0f64;
            for k in (0..d_len).rev() {
                let next_s = if k + 1 == d_len { 1.0 } else { 1.0 + acc_all[k + 1] * s };
                d_tv_w[k] = cfg.lambda_tv * (pref[k] * next_s) / d_len as f64;
                s = next_s;
            }
        }
    }

    let mut ce_component = 0.0f64;
    let mut d_logits: Vec<Vec<f64>> = Vec::with_capacity(d_len);
    for d in 0..d_len {
        let disc = (-cfg.gamma * d as f64).exp();
        let m_d = mass_all[d];
        let w_ce = cfg.lambda_ce * disc * m_d;
        ce_component += disc * ce_all[d];
        let vocab = q_all[d].len();
        let q = &q_all[d];
        let pf = &p_filt_all[d];
        let mut grad = vec![0.0f64; vocab];

        // Exact d(tv_d)/dz = m_d * d(1 - overlap_d)/dz: q_j * (M - 1[j in I_+]) where I_+ = {v in S_p : \tilde{p}_v > q_v}
        if d_tv_w[d] != 0.0 && m_d > 0.0 {
            let wt = d_tv_w[d] * m_d * inv_t;
            let mut mass_pos = 0.0f64;
            for &(tok, pv) in pf {
                let tu = tok as usize;
                if tu < vocab && pv > q[tu] {
                    mass_pos += q[tu];
                }
            }
            for v in 0..vocab {
                grad[v] += wt * q[v] * mass_pos;
            }
            for &(tok, pv) in pf {
                let tu = tok as usize;
                if tu < vocab && pv > q[tu] {
                    grad[tu] -= wt * q[tu];
                }
            }
        }

        // Exact d(m_d * CE)/dz: m_d * (q_j - \tilde{p}_j) (SoftDist) or m_d * (q_j - 1[j == argmax_p]) (HardArgmax)
        if w_ce != 0.0 && !pf.is_empty() {
            let wc = w_ce * inv_t;
            for v in 0..vocab {
                grad[v] += wc * q[v];
            }
            match cfg.ce_mode {
                SoloSpecCeMode::SoftDist => {
                    for &(tok, pv) in pf {
                        let tu = tok as usize;
                        if tu < vocab {
                            grad[tu] -= wc * pv;
                        }
                    }
                }
                SoloSpecCeMode::HardArgmax => {
                    grad[argmax_p_all[d]] -= wc;
                }
            }
        }
        d_logits.push(grad);
    }

    Ok(MtpStepResult {
        loss: cfg.lambda_tv * tv_component + cfg.lambda_ce * ce_component,
        tv_component,
        ce_component,
        expected_length,
        acc_by_depth: acc_all,
        top1_by_depth: top1_all,
        d_logits,
    })
}

/// Exact analytical reverse-mode BPTT across all unrolled `blk.40` depths (`d = depth-1 -> 0`).
#[allow(clippy::too_many_arguments)]
pub fn backward_mtp_unrolled(
    w: &NemoChonkMtpWeights,
    lora: Option<&MtpLora>,
    cache: &MtpUnrolledCache,
    d_logits: &[Vec<f64>],
    dense_opts: &MtpDenseParams,
    vk: Option<&GlimmerVulkan>,
    d_lora: Option<&mut MtpLoraGrads>,
    d_dense: &mut MtpDenseGrads,
) -> Result<Vec<f64>> {
    let c = &w.cfg;
    let d_dim = c.dim;
    let kv_dim = c.kv_dim();
    let hd = c.head_dim;
    let nh = c.n_heads;
    let depth = cache.steps.len();
    if d_logits.len() != depth {
        bail!("d_logits depth mismatch");
    }

    // 1. LM head backward -> d_h_outs [depth][D]
    let head_vocab = w.head_vocab();
    let d_h_from_logits: Vec<Vec<f64>> = if let Some(vk_dev) = vk {
        let mut flat_dl = Vec::with_capacity(depth * head_vocab);
        for row in d_logits {
            flat_dl.extend_from_slice(row);
        }
        let mut flat_dh = vec![0.0f64; depth * d_dim];
        vk_dev.matmul_add_dx(&flat_dl, &w.output_weight.data, depth, head_vocab, d_dim, &mut flat_dh)?;
        flat_dh.chunks_exact(d_dim).map(|r| r.to_vec()).collect()
    } else {
        d_logits.iter().map(|dl| lm_head_bwd_cpu(&w.output_weight, dl)).collect()
    };

    let mut d_lora_opt = d_lora;
    let mut d_h_carry = vec![0.0f64; d_dim];
    let mut d_live_k = vec![vec![0.0f64; kv_dim]; depth];
    let mut d_live_v = vec![vec![0.0f64; kv_dim]; depth];
    let attn_scale = 1.0 / (hd as f64).sqrt();
    let n_pre = cache.n_pre;

    for d in (0..depth).rev() {
        let sc = &cache.steps[d];
        let mut d_h_out = d_h_from_logits[d].clone();
        for j in 0..d_dim {
            d_h_out[j] += d_h_carry[j];
        }
        d_h_carry.fill(0.0);

        // Final shared_head_norm
        let mut d_r2 = vec![0.0f64; d_dim];
        rms_norm_bwd(
            &sc.r2,
            &w.shared_head_norm,
            sc.final_norm_inv,
            &d_h_out,
            &mut d_r2,
            dense_opts.train_norms.then_some(d_dense.shared_head_norm.as_mut_slice()),
        );

        let mut d_r1 = d_r2.clone();
        let d_sh_out = &d_r2;
        let d_routed_out = &d_r2;

        macro_rules! full_slice {
            ($site:expr) => {
                if dense_opts.train_full_dense {
                    Some(d_dense.full_dense[$site as usize].as_mut_slice())
                } else {
                    None
                }
            };
        }

        // Routed latent_up
        let mut d_lat_out = vec![0.0f64; c.moe_latent_dim];
        {
            let dl_pair = d_lora_opt.as_deref_mut().map(|g| {
                (
                    g.a[MtpSite::FfnLatentUp as usize].as_mut_slice(),
                    g.b[MtpSite::FfnLatentUp as usize].as_mut_slice(),
                )
            });
            linear_lora_bwd(
                &w.ffn_latent_up,
                d_dim,
                c.moe_latent_dim,
                lora_arg(lora, MtpSite::FfnLatentUp),
                &sc.lat_out,
                &sc.h_lo[MtpSite::FfnLatentUp as usize],
                d_routed_out,
                &mut d_lat_out,
                dl_pair,
                full_slice!(MtpSite::FfnLatentUp),
            );
        }

        // Routed norm
        let mut d_lat_sum = vec![0.0f64; c.moe_latent_dim];
        rms_norm_bwd(
            &sc.lat_sum,
            &w.ffn_routed_norm,
            sc.routed_norm_inv,
            &d_lat_out,
            &mut d_lat_sum,
            dense_opts.train_norms.then_some(d_dense.ffn_routed_norm.as_mut_slice()),
        );

        // Routed experts backward
        let top_k = sc.topk_ids.len();
        let mut d_lat_in = vec![0.0f64; c.moe_latent_dim];
        let mut d_topk_w = vec![0.0f64; top_k];
        for slot in 0..top_k {
            let eid = sc.topk_ids[slot];
            let wk = sc.topk_weights[slot];
            let dn_unw = &sc.exp_down_unweighted[slot];
            d_topk_w[slot] = (0..c.moe_latent_dim).map(|j| d_lat_sum[j] * dn_unw[j]).sum();
            let d_dn: Vec<f64> = d_lat_sum.iter().map(|&g| g * wk).collect();
            let live_dim = sc.exp_pre[slot].len();
            let mut d_act = vec![0.0f64; live_dim];
            w.expert_down_add_dx(eid, &d_dn, 1, &mut d_act);
            let d_up: Vec<f64> = (0..live_dim)
                .map(|j| d_act[j] * clamped_relu2_deriv(sc.exp_pre[slot][j], c.clamp_scale))
                .collect();
            w.expert_up_add_dx(eid, &d_up, 1, &mut d_lat_in);
        }

        let mut d_r_in = vec![0.0f64; d_dim];
        {
            let dl_pair = d_lora_opt.as_deref_mut().map(|g| {
                (
                    g.a[MtpSite::FfnLatentDown as usize].as_mut_slice(),
                    g.b[MtpSite::FfnLatentDown as usize].as_mut_slice(),
                )
            });
            let r_in = if w.has_shortcut_moe() { &sc.x_sc } else { &sc.x2 };
            linear_lora_bwd(
                &w.ffn_latent_down,
                c.moe_latent_dim,
                d_dim,
                lora_arg(lora, MtpSite::FfnLatentDown),
                r_in,
                &sc.h_lo[MtpSite::FfnLatentDown as usize],
                &d_lat_in,
                &mut d_r_in,
                dl_pair,
                full_slice!(MtpSite::FfnLatentDown),
            );
        }

        // Router backward (exact w.r.t. selected top-k sigmoid weights)
        let score_sum: f64 = sc.topk_scores.iter().sum();
        if score_sum > 0.0 && c.routed_scale > 0.0 {
            let dot_wdw: f64 = (0..top_k).map(|s| sc.topk_weights[s] * d_topk_w[s]).sum();
            let inv_s = c.routed_scale / score_sum;
            let avg_dw = dot_wdw / c.routed_scale;
            let r_in = if w.has_shortcut_moe() { &sc.x_sc } else { &sc.x2 };
            for slot in 0..top_k {
                let eid = sc.topk_ids[slot];
                let d_sc = inv_s * (d_topk_w[slot] - avg_dw);
                let s_e = sc.topk_scores[slot];
                let d_lg = d_sc * s_e * (1.0 - s_e);
                let wr = &w.ffn_gate_inp[eid * d_dim..(eid + 1) * d_dim];
                for j in 0..d_dim {
                    d_r_in[j] += d_lg * wr[j] as f64;
                }
                if dense_opts.train_router {
                    let dg = &mut d_dense.ffn_gate_inp[eid * d_dim..(eid + 1) * d_dim];
                    for j in 0..d_dim {
                        dg[j] += d_lg * r_in[j];
                    }
                }
            }
        }

        // Shared expert backward
        let mut d_sh_act = vec![0.0f64; c.shared_ffn_dim];
        {
            let dl_pair = d_lora_opt.as_deref_mut().map(|g| {
                (
                    g.a[MtpSite::FfnDownShexp as usize].as_mut_slice(),
                    g.b[MtpSite::FfnDownShexp as usize].as_mut_slice(),
                )
            });
            linear_lora_bwd(
                &w.ffn_down_shexp,
                d_dim,
                c.shared_ffn_dim,
                lora_arg(lora, MtpSite::FfnDownShexp),
                &sc.sh_act,
                &sc.h_lo[MtpSite::FfnDownShexp as usize],
                d_sh_out,
                &mut d_sh_act,
                dl_pair,
                full_slice!(MtpSite::FfnDownShexp),
            );
        }
        let d_sh_pre: Vec<f64> = (0..c.shared_ffn_dim)
            .map(|j| d_sh_act[j] * clamped_relu2_deriv(sc.sh_pre[j], c.clamp_scale))
            .collect();
        let mut d_x2 = if w.has_shortcut_moe() { vec![0.0f64; d_dim] } else { d_r_in.clone() };
        {
            let dl_pair = d_lora_opt.as_deref_mut().map(|g| {
                (
                    g.a[MtpSite::FfnUpShexp as usize].as_mut_slice(),
                    g.b[MtpSite::FfnUpShexp as usize].as_mut_slice(),
                )
            });
            linear_lora_bwd(
                &w.ffn_up_shexp,
                c.shared_ffn_dim,
                d_dim,
                lora_arg(lora, MtpSite::FfnUpShexp),
                &sc.x2,
                &sc.h_lo[MtpSite::FfnUpShexp as usize],
                &d_sh_pre,
                &mut d_x2,
                dl_pair,
                full_slice!(MtpSite::FfnUpShexp),
            );
        }

        // ffn_norm backward -> d_r1
        rms_norm_bwd(
            &sc.r1,
            &w.ffn_norm,
            sc.ffn_norm_inv,
            &d_x2,
            &mut d_r1,
            dense_opts.train_norms.then_some(d_dense.ffn_norm.as_mut_slice()),
        );

        let mut d_r0 = d_r1.clone();
        // attn_output backward
        let mut d_attn_out = vec![0.0f64; c.q_dim()];
        {
            let dl_pair = d_lora_opt.as_deref_mut().map(|g| {
                (
                    g.a[MtpSite::AttnOut as usize].as_mut_slice(),
                    g.b[MtpSite::AttnOut as usize].as_mut_slice(),
                )
            });
            linear_lora_bwd(
                &w.attn_out,
                d_dim,
                c.q_dim(),
                lora_arg(lora, MtpSite::AttnOut),
                &sc.attn_out,
                &sc.h_lo[MtpSite::AttnOut as usize],
                &d_r1,
                &mut d_attn_out,
                dl_pair,
                full_slice!(MtpSite::AttnOut),
            );
        }

        // Causal MQA attention backward (into d_q and live d_k / d_v!)
        let mut d_q = vec![0.0f64; c.q_dim()];
        let len_vis = sc.attn_probs[0].len();
        let win_off = sc.win_offset;
        let get_k = |t_abs: usize| -> &[f64] {
            if t_abs < n_pre {
                &cache.k_pre[t_abs * kv_dim..(t_abs + 1) * kv_dim]
            } else {
                &cache.steps[t_abs - n_pre].k
            }
        };
        let get_v = |t_abs: usize| -> &[f64] {
            if t_abs < n_pre {
                &cache.v_pre[t_abs * kv_dim..(t_abs + 1) * kv_dim]
            } else {
                &cache.steps[t_abs - n_pre].v
            }
        };
        for h in 0..nh {
            let kvh = h * c.n_kv_heads / nh;
            let doh = &d_attn_out[h * hd..(h + 1) * hd];
            let qh = &sc.q[h * hd..(h + 1) * hd];
            let probs = &sc.attn_probs[h];
            let mut d_p = vec![0.0f64; len_vis];
            let mut dp_dot = 0.0f64;
            for ti in 0..len_vis {
                let t_abs = win_off + ti;
                let vt = &get_v(t_abs)[kvh * hd..(kvh + 1) * hd];
                let mut dv_dot = 0.0f64;
                for j in 0..hd {
                    dv_dot += doh[j] * vt[j];
                }
                d_p[ti] = dv_dot;
                dp_dot += probs[ti] * dv_dot;
                if t_abs >= n_pre {
                    let dlv = &mut d_live_v[t_abs - n_pre][kvh * hd..(kvh + 1) * hd];
                    let pw = probs[ti];
                    for j in 0..hd {
                        dlv[j] += pw * doh[j];
                    }
                }
            }
            let dqh = &mut d_q[h * hd..(h + 1) * hd];
            for ti in 0..len_vis {
                let ds = attn_scale * probs[ti] * (d_p[ti] - dp_dot);
                let t_abs = win_off + ti;
                let kt = &get_k(t_abs)[kvh * hd..(kvh + 1) * hd];
                for j in 0..hd {
                    dqh[j] += ds * kt[j];
                }
                if t_abs >= n_pre {
                    let dlk = &mut d_live_k[t_abs - n_pre][kvh * hd..(kvh + 1) * hd];
                    for j in 0..hd {
                        dlk[j] += ds * qh[j];
                    }
                }
            }
        }

        // Q/K/V backward -> d_x1
        let mut d_x1 = vec![0.0f64; d_dim];
        for (site, out_len, dy_slice) in [
            (MtpSite::AttnQ, c.q_dim(), d_q.as_slice()),
            (MtpSite::AttnK, kv_dim, d_live_k[d].as_slice()),
            (MtpSite::AttnV, kv_dim, d_live_v[d].as_slice()),
        ] {
            let dl_pair = d_lora_opt.as_deref_mut().map(|g| {
                (g.a[site as usize].as_mut_slice(), g.b[site as usize].as_mut_slice())
            });
            linear_lora_bwd(
                site_weight_ref(w, site),
                out_len,
                d_dim,
                lora_arg(lora, site),
                &sc.x1,
                &sc.h_lo[site as usize],
                dy_slice,
                &mut d_x1,
                dl_pair,
                full_slice!(site),
            );
        }

        // attn_norm and optional shortcut ffn_pre_exp_norm backward -> d_r0
        rms_norm_bwd(
            &sc.r0,
            &w.attn_norm,
            sc.attn_norm_inv,
            &d_x1,
            &mut d_r0,
            dense_opts.train_norms.then_some(d_dense.attn_norm.as_mut_slice()),
        );
        if w.has_shortcut_moe() {
            rms_norm_bwd(
                &sc.r0,
                &w.ffn_pre_exp_norm,
                sc.sc_norm_inv,
                &d_r_in,
                &mut d_r0,
                dense_opts.train_norms.then_some(d_dense.ffn_pre_exp_norm.as_mut_slice()),
            );
        }

        // nextn.eh_proj backward -> d_cat
        let mut d_cat = vec![0.0f64; 2 * d_dim];
        {
            let dl_pair = d_lora_opt.as_deref_mut().map(|g| {
                (
                    g.a[MtpSite::EhProj as usize].as_mut_slice(),
                    g.b[MtpSite::EhProj as usize].as_mut_slice(),
                )
            });
            linear_lora_bwd(
                &w.eh_proj,
                d_dim,
                2 * d_dim,
                lora_arg(lora, MtpSite::EhProj),
                &sc.cat,
                &sc.h_lo[MtpSite::EhProj as usize],
                &d_r0,
                &mut d_cat,
                dl_pair,
                full_slice!(MtpSite::EhProj),
            );
        }

        // Split d_cat -> enorm & hnorm backward -> d_h_carry (passed into d-1!)
        let mut d_emb_unused = vec![0.0f64; d_dim];
        rms_norm_bwd(
            &sc.emb,
            &w.enorm,
            sc.enorm_inv,
            &d_cat[..d_dim],
            &mut d_emb_unused,
            dense_opts.train_norms.then_some(d_dense.enorm.as_mut_slice()),
        );
        rms_norm_bwd(
            &sc.h_in,
            &w.hnorm,
            sc.hnorm_inv,
            &d_cat[d_dim..2 * d_dim],
            &mut d_h_carry,
            dense_opts.train_norms.then_some(d_dense.hnorm.as_mut_slice()),
        );
    }

    Ok(d_h_carry)
}

/// Decoupled AdamW optimizer for `MtpLora` + optional 1D RMSNorms / router / full-dense weights.
/// Anchors weight decay of pretrained `ffn_gate_inp` and `full_dense` matrices to `W_0` so
/// unselected router rows and pretrained weights are never pulled toward zero.
pub struct MtpAdamW {
    step: u64,
    ma: [Vec<f64>; NUM_LORA_SITES],
    va: [Vec<f64>; NUM_LORA_SITES],
    mb: [Vec<f64>; NUM_LORA_SITES],
    vb: [Vec<f64>; NUM_LORA_SITES],
    m_norms: [Vec<f64>; 7],
    v_norms: [Vec<f64>; 7],
    m_gate: Vec<f64>,
    v_gate: Vec<f64>,
    w0_gate: Vec<f32>,
    m_full: [Vec<f64>; NUM_LORA_SITES],
    v_full: [Vec<f64>; NUM_LORA_SITES],
    w0_full: [Vec<f32>; NUM_LORA_SITES],
}

impl MtpAdamW {
    pub fn new(w: &NemoChonkMtpWeights, lora: &MtpLora) -> Self {
        let norms = [&w.enorm, &w.hnorm, &w.shared_head_norm, &w.attn_norm, &w.ffn_norm, &w.ffn_pre_exp_norm, &w.ffn_routed_norm];
        Self {
            step: 0,
            ma: std::array::from_fn(|i| vec![0.0; lora.a[i].len()]),
            va: std::array::from_fn(|i| vec![0.0; lora.a[i].len()]),
            mb: std::array::from_fn(|i| vec![0.0; lora.b[i].len()]),
            vb: std::array::from_fn(|i| vec![0.0; lora.b[i].len()]),
            m_norms: std::array::from_fn(|i| vec![0.0; norms[i].len()]),
            v_norms: std::array::from_fn(|i| vec![0.0; norms[i].len()]),
            m_gate: vec![0.0; w.ffn_gate_inp.len()],
            v_gate: vec![0.0; w.ffn_gate_inp.len()],
            w0_gate: w.ffn_gate_inp.clone(),
            m_full: std::array::from_fn(|i| vec![0.0; site_weight_ref(w, MtpSite::ALL[i]).len()]),
            v_full: std::array::from_fn(|i| vec![0.0; site_weight_ref(w, MtpSite::ALL[i]).len()]),
            w0_full: std::array::from_fn(|i| site_weight_ref(w, MtpSite::ALL[i]).to_vec()),
        }
    }

    pub fn step(
        &mut self,
        w: &mut NemoChonkMtpWeights,
        lora: &mut MtpLora,
        dl: &MtpLoraGrads,
        dd: &MtpDenseGrads,
        opts: &MtpTrainOpts,
        lr: f64,
    ) -> f64 {
        let mut norm_sq = 0.0f64;
        for i in 0..NUM_LORA_SITES {
            if lora.rank > 0 {
                norm_sq += dl.a[i].iter().map(|g| g * g).sum::<f64>();
                norm_sq += dl.b[i].iter().map(|g| g * g).sum::<f64>();
            }
            if opts.dense.train_full_dense {
                norm_sq += dd.full_dense[i].iter().map(|g| g * g).sum::<f64>();
            }
        }
        if opts.dense.train_norms {
            for s in [&dd.enorm, &dd.hnorm, &dd.shared_head_norm, &dd.attn_norm, &dd.ffn_norm, &dd.ffn_pre_exp_norm, &dd.ffn_routed_norm] {
                norm_sq += s.iter().map(|g| g * g).sum::<f64>();
            }
        }
        if opts.dense.train_router {
            norm_sq += dd.ffn_gate_inp.iter().map(|g| g * g).sum::<f64>();
        }
        let gnorm = norm_sq.sqrt();
        if !gnorm.is_finite() {
            return gnorm;
        }
        self.step += 1;
        let t = self.step as i32;
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
        let bc1 = 1.0 - b1.powi(t);
        let bc2 = 1.0 - b2.powi(t);
        let clip_s = if opts.grad_clip > 0.0 && gnorm > opts.grad_clip {
            opts.grad_clip / gnorm
        } else {
            1.0
        };

        let apply_zero = |p: &mut [f32], g: &[f64], m: &mut [f64], v: &mut [f64], lr_eff: f64, wd: f64| {
            for j in 0..p.len() {
                let gj = g[j] * clip_s;
                m[j] = b1 * m[j] + (1.0 - b1) * gj;
                v[j] = b2 * v[j] + (1.0 - b2) * gj * gj;
                let mh = m[j] / bc1;
                let vh = v[j] / bc2;
                let cur = p[j] as f64;
                p[j] = (cur * (1.0 - lr_eff * wd) - lr_eff * mh / (vh.sqrt() + eps)) as f32;
            }
        };

        // W_0-anchored AdamW weight decay: unselected router rows & pretrained dense weights stay anchored!
        let apply_anchored = |p: &mut [f32], w0: &[f32], g: &[f64], m: &mut [f64], v: &mut [f64], lr_eff: f64, wd: f64| {
            for j in 0..p.len() {
                let gj = g[j] * clip_s;
                if gj == 0.0 && m[j] == 0.0 && p[j] == w0[j] {
                    continue;
                }
                m[j] = b1 * m[j] + (1.0 - b1) * gj;
                v[j] = b2 * v[j] + (1.0 - b2) * gj * gj;
                let mh = m[j] / bc1;
                let vh = v[j] / bc2;
                let cur = p[j] as f64;
                p[j] = (cur - lr_eff * wd * (cur - w0[j] as f64) - lr_eff * mh / (vh.sqrt() + eps)) as f32;
            }
        };

        for i in 0..NUM_LORA_SITES {
            if lora.rank > 0 {
                apply_zero(&mut lora.a[i], &dl.a[i], &mut self.ma[i], &mut self.va[i], lr, opts.weight_decay);
                apply_zero(&mut lora.b[i], &dl.b[i], &mut self.mb[i], &mut self.vb[i], lr, opts.weight_decay);
            }
            if opts.dense.train_full_dense {
                let lr_fd = if lora.rank == 0 { lr } else { lr * 0.25 };
                apply_anchored(
                    site_weight_mut(w, MtpSite::ALL[i]),
                    &self.w0_full[i],
                    &dd.full_dense[i],
                    &mut self.m_full[i],
                    &mut self.v_full[i],
                    lr_fd,
                    opts.weight_decay,
                );
            }
        }
        if opts.dense.train_norms {
            let lr_n = lr * opts.slot_lr_mult;
            let pairs = [
                (w.enorm.as_mut_slice(), dd.enorm.as_slice()),
                (w.hnorm.as_mut_slice(), dd.hnorm.as_slice()),
                (w.shared_head_norm.as_mut_slice(), dd.shared_head_norm.as_slice()),
                (w.attn_norm.as_mut_slice(), dd.attn_norm.as_slice()),
                (w.ffn_norm.as_mut_slice(), dd.ffn_norm.as_slice()),
                (w.ffn_pre_exp_norm.as_mut_slice(), dd.ffn_pre_exp_norm.as_slice()),
                (w.ffn_routed_norm.as_mut_slice(), dd.ffn_routed_norm.as_slice()),
            ];
            for (i, (p, g)) in pairs.into_iter().enumerate() {
                if !p.is_empty() {
                    apply_zero(p, g, &mut self.m_norms[i], &mut self.v_norms[i], lr_n, 0.0);
                }
            }
        }
        if opts.dense.train_router {
            apply_anchored(
                &mut w.ffn_gate_inp,
                &self.w0_gate,
                &dd.ffn_gate_inp,
                &mut self.m_gate,
                &mut self.v_gate,
                lr * opts.slot_lr_mult,
                opts.weight_decay,
            );
        }
        gnorm
    }
}
