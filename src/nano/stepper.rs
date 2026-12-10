//! Unified optimizer and magnitude-mask protection stepper for Nano's composable head-sit layer.
//!
//! Replaces the duplicated `DevAdam` / `DevStep` / `step_all` helpers with one stepper that:
//! - allocates `counters` sized to `4 * N.max(1)` (fixing the hardcoded-24 OOB for multi-tensor LoRA sits),
//! - accumulates tape gradients into persistent device buffers via `Op::Add` backward,
//! - applies magnitude-mask sit masks (`Off | Plain | KeepUnlessNew`), global L2 grad-norm clipping,
//!   constant or warmup+cosine LR schedules (`round::adamw::lr_at`), AdamW (`Form::Cpu | Rocm`),
//!   post-step `restore_masked`, and optional `protect_linear` orthogonal span projections (the Python reference).

use std::collections::BTreeMap;

use anyhow::{bail, Result};

use super::attr::{as_vk, DevAdam};
use super::sit_mask::{self, Mode};
use crate::core::{DType, Device, Life, Op, Tape, Tensor};
use crate::round::adamw::{clip_grad_norm, lr_at, AdamW, Form};

/// Orthogonal span projection for one Linear layer (the Python reference):
/// `[W, b] <- [W0, b0] + D - (D @ Q) @ Q^T`, where `Q` has shape `[d, k]` (`Q^T Q = I_k`).
#[derive(Clone, Debug)]
pub struct ProtectSpace {
    pub w_idx: usize,
    pub b_idx: Option<usize>,
    pub out_dim: usize,
    pub in_dim: usize,
    pub k: usize,
    /// Row-major `[d, k]` orthonormal columns (`d = in_dim + usize::from(b_idx.is_some())`).
    pub q: Vec<f32>,
    pub w0: Vec<f32>,
    pub b0: Option<Vec<f32>>,
}

impl ProtectSpace {
    pub fn new(
        w_idx: usize,
        b_idx: Option<usize>,
        out_dim: usize,
        in_dim: usize,
        k: usize,
        q: Vec<f32>,
        w0: Vec<f32>,
        b0: Option<Vec<f32>>,
    ) -> Result<Self> {
        if b_idx.is_some() != b0.is_some() {
            bail!("ProtectSpace b_idx ({b_idx:?}) and b0 ({}) must both be Some or both None", b0.is_some());
        }
        if b_idx == Some(w_idx) {
            bail!("ProtectSpace b_idx cannot equal w_idx ({w_idx})");
        }
        let d = in_dim + usize::from(b_idx.is_some());
        if q.len() != d * k {
            bail!("ProtectSpace Q len {} != d*k ({d}*{k})", q.len());
        }
        if w0.len() != out_dim * in_dim {
            bail!("ProtectSpace W0 len {} != out*in ({out_dim}*{in_dim})", w0.len());
        }
        if let Some(ref bv) = b0 {
            if bv.len() != out_dim {
                bail!("ProtectSpace b0 len {} != out ({out_dim})", bv.len());
            }
        }
        Ok(Self { w_idx, b_idx, out_dim, in_dim, k, q, w0, b0 })
    }

    /// Apply `A = A0 + D - (D @ Q) @ Q^T` in place on `w` (and optional `b`).
    pub fn project(&self, w: &mut [f32], mut b: Option<&mut [f32]>) {
        let has_b = self.b_idx.is_some();
        let d = self.in_dim + usize::from(has_b);
        let mut dq = vec![0.0f64; self.k];
        let mut row_d = vec![0.0f64; d];
        for r in 0..self.out_dim {
            let base = r * self.in_dim;
            for j in 0..self.in_dim {
                row_d[j] = w[base + j] as f64 - self.w0[base + j] as f64;
            }
            if has_b {
                let bv = b.as_deref().map(|v| v[r]).unwrap_or(0.0);
                let b0v = self.b0.as_deref().map(|v| v[r]).unwrap_or(0.0);
                row_d[self.in_dim] = bv as f64 - b0v as f64;
            }
            for c in 0..self.k {
                let mut s = 0.0f64;
                for j in 0..d {
                    s += row_d[j] * self.q[j * self.k + c] as f64;
                }
                dq[c] = s;
            }
            for j in 0..self.in_dim {
                let mut proj = 0.0f64;
                for c in 0..self.k {
                    proj += dq[c] * self.q[j * self.k + c] as f64;
                }
                w[base + j] = (self.w0[base + j] as f64 + row_d[j] - proj) as f32;
            }
            if has_b {
                let mut proj = 0.0f64;
                for c in 0..self.k {
                    proj += dq[c] * self.q[self.in_dim * self.k + c] as f64;
                }
                if let Some(ref mut bv) = b {
                    let b0v = self.b0.as_deref().map(|v| v[r]).unwrap_or(0.0);
                    bv[r] = (b0v as f64 + row_d[self.in_dim] - proj) as f32;
                }
            }
        }
    }
}

/// Optimizer and magnitude-mask step configuration.
#[derive(Clone, Debug)]
pub struct StepCfg {
    pub lr: f64,
    pub wd: f64,
    pub max_grad_norm: Option<f64>,
    pub mode: Mode,
    pub adam_form: Form,
    /// When true, restores claimed coordinates to the keep's exact values after each step so AdamW's
    /// decoupled weight decay (and any projection) cannot move them by even 1 ULP (the Python reference).
    pub restore_masked: bool,
    pub warmup_steps: u64,
    /// 0 = constant `lr`; > 0 = warmup + cosine decay via `round::adamw::lr_at`.
    pub total_steps: u64,
}

impl Default for StepCfg {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            wd: 1e-2,
            max_grad_norm: None,
            mode: Mode::Off,
            adam_form: Form::Cpu,
            restore_masked: false,
            warmup_steps: 0,
            total_steps: 0,
        }
    }
}

impl StepCfg {
    /// Learning rate for 1-based step index `step_1based` (1, 2, ...).
    pub fn lr_for(&self, step_1based: u64) -> f64 {
        if self.total_steps > 0 {
            lr_at(step_1based.max(1), self.lr, self.warmup_steps, self.total_steps)
        } else {
            self.lr
        }
    }
}

/// One stepper owning persistent grad accumulators, AdamW state, magnitude-mask claims, and optional `ProtectSpace`s.
pub struct Stepper {
    pub acc: Vec<Tensor>,
    names: Vec<String>,
    claims: BTreeMap<String, Vec<bool>>,
    frozen: Vec<Option<Vec<f32>>>,
    /// Whole-tensor freezes (e.g. `PROTECT_NORMS` LayerNorms under `ProtectSpace`): grad zeroed + weights restored
    /// bit-for-bit after every step regardless of `Mode`, `wd`, or `restore_masked`.
    hard_frozen: Vec<Option<Vec<f32>>>,
    protect: Vec<ProtectSpace>,
    opt: AdamW,
    dev_adam: Option<DevAdam>,
    host_w: Vec<Vec<f32>>,
    pub steps_taken: u64,
}

impl Stepper {
    pub fn new<D: Device + 'static>(
        tape: &mut Tape<D>,
        params: &[Tensor],
        names: Vec<String>,
        init_weights: &[Vec<f32>],
        claims: BTreeMap<String, Vec<bool>>,
        protect: Vec<ProtectSpace>,
        cfg: &StepCfg,
    ) -> Result<Self> {
        if cfg.restore_masked && matches!(cfg.mode, Mode::KeepUnlessNew { .. }) {
            bail!(
                "Stepper::new: restore_masked is incompatible with Mode::KeepUnlessNew \
                 (restoring all claimed coords would overwrite strong new-gradient updates); use Mode::Plain or restore_masked=false"
            );
        }
        for sp in &protect {
            if sp.w_idx >= params.len() {
                bail!("ProtectSpace w_idx {} out of range (params len {})", sp.w_idx, params.len());
            }
            if sp.w0.len() != params[sp.w_idx].numel() {
                bail!("ProtectSpace w0 len {} != params[{}].numel() {}", sp.w0.len(), sp.w_idx, params[sp.w_idx].numel());
            }
            if let Some(bi) = sp.b_idx {
                if bi >= params.len() {
                    bail!("ProtectSpace b_idx {bi} out of range (params len {})", params.len());
                }
                if sp.b0.as_ref().map(|v| v.len()) != Some(params[bi].numel()) {
                    bail!("ProtectSpace b0 len mismatch against params[{bi}].numel() {}", params[bi].numel());
                }
            }
        }
        let shapes: Vec<Vec<usize>> = params.iter().map(|t| t.shape.to_vec()).collect();
        let mut acc = Vec::with_capacity(shapes.len());
        for (i, s) in shapes.iter().enumerate() {
            let t = tape.dev.alloc(&format!("nano.grad-sum.{i}"), s, DType::F32, Life::Persistent)?;
            tape.dev.upload(&t, &vec![0.0; s.iter().product()])?;
            acc.push(t);
        }
        let sizes: Vec<usize> = shapes.iter().map(|s| s.iter().product()).collect();
        let mut opt = AdamW::with_weight_decay(&sizes, cfg.wd);
        opt.form = cfg.adam_form;
        let can_dev = !cfg.restore_masked
            && protect.is_empty()
            && cfg.max_grad_norm.is_none()
            && std::env::var("INCUBATOR_SIT_STEP").as_deref() != Ok("host");
        let dev_adam = if can_dev {
            match as_vk(&mut tape.dev) {
                Some(vk) => Some(DevAdam::new(vk, &shapes, &claims, &names)?),
                None => None,
            }
        } else {
            None
        };
        let frozen: Vec<Option<Vec<f32>>> = names
            .iter()
            .enumerate()
            .map(|(i, n)| claims.contains_key(n).then(|| init_weights[i].clone()))
            .collect();
        let host_w = if dev_adam.is_none() { init_weights.to_vec() } else { Vec::new() };
        let hard_frozen = vec![None; names.len()];
        Ok(Self { acc, names, claims, frozen, hard_frozen, protect, opt, dev_adam, host_w, steps_taken: 0 })
    }

    /// Freeze entire parameter tensors at their initial values across every step (zeroes grad before clipping/AdamW
    /// and restores exact init bytes after step, defeating even weight decay).
    pub fn freeze_params(&mut self, idxs: &[usize], inits: &[Vec<f32>]) -> Result<()> {
        if idxs.is_empty() {
            return Ok(());
        }
        for &i in idxs {
            if i >= self.names.len() {
                bail!("Stepper::freeze_params: index {i} out of range (params len {})", self.names.len());
            }
        }
        self.dev_adam = None;
        if self.host_w.is_empty() {
            self.host_w = inits.to_vec();
        }
        for &i in idxs {
            self.hard_frozen[i] = Some(inits[i].clone());
        }
        Ok(())
    }

    pub fn is_device_step(&self) -> bool {
        self.dev_adam.is_some()
    }

    /// Accumulate gradients from the current tape step into `self.acc`.
    pub fn accumulate<D: Device + 'static>(&self, tape: &mut Tape<D>, params: &[Tensor]) -> Result<()> {
        for (j, t) in params.iter().enumerate() {
            if let Some(g) = tape.grad(t) {
                tape.dev.backward(&Op::Add, &[&self.acc[j], &g], &g, &[Some(&self.acc[j]), None])?;
            }
        }
        Ok(())
    }

    /// Take one AdamW step (with sit_mask, optional clip_grad_norm, optional restore_masked + protect_linear)
    /// and zero the gradient accumulators.
    pub fn step<D: Device + 'static>(&mut self, tape: &mut Tape<D>, params: &[Tensor], cfg: &StepCfg) -> Result<()> {
        let lr = cfg.lr_for(self.steps_taken + 1);
        if let (Some(ds), Some(vk)) = (&mut self.dev_adam, as_vk(&mut tape.dev)) {
            let c = self.opt.next_consts(lr);
            ds.step(vk, params, &self.acc, &cfg.mode, c)?;
            vk.settle()?;
            self.steps_taken += 1;
            return Ok(());
        }
        let mut grads: Vec<Vec<f32>> = self
            .acc
            .iter()
            .map(|a| Ok(tape.read(a)?.iter().map(|&v| v as f32).collect()))
            .collect::<Result<_>>()?;
        for (i, g) in grads.iter().enumerate() {
            if g.iter().any(|v| !v.is_finite()) {
                bail!("Stepper::step: non-finite gradient in parameter {}", self.names[i]);
            }
        }
        for (g, n) in grads.iter_mut().zip(&self.names) {
            if let Some(c) = self.claims.get(n) {
                sit_mask::apply(&cfg.mode, c, g);
            }
        }
        for (i, hf) in self.hard_frozen.iter().enumerate() {
            if hf.is_some() {
                grads[i].fill(0.0);
            }
        }
        if let Some(max_norm) = cfg.max_grad_norm {
            if max_norm > 0.0 {
                let mut gs: Vec<&mut [f32]> = grads.iter_mut().map(|g| g.as_mut_slice()).collect();
                let norm = clip_grad_norm(&mut gs, max_norm);
                if !norm.is_finite() {
                    bail!("Stepper::step: non-finite global grad norm ({norm})");
                }
            }
        }
        {
            let mut ws: Vec<&mut [f32]> = self.host_w.iter_mut().map(|v| v.as_mut_slice()).collect();
            let gs: Vec<&[f32]> = grads.iter().map(|g| g.as_slice()).collect();
            self.opt.step(&mut ws, &gs, lr);
        }
        // hold_keep: alternate projection and mask restoration 3x when protect spaces exist, else 1x restore_masked
        let iters = if !self.protect.is_empty() { 3 } else if cfg.restore_masked { 1 } else { 0 };
        for _ in 0..iters {
            for sp in &self.protect {
                if let Some(bi) = sp.b_idx {
                    let (w_slice, b_slice) = two_mut(&mut self.host_w, sp.w_idx, bi);
                    sp.project(w_slice, Some(b_slice));
                } else {
                    sp.project(&mut self.host_w[sp.w_idx], None);
                }
            }
            if cfg.restore_masked {
                for (i, n) in self.names.iter().enumerate() {
                    if let (Some(c), Some(f)) = (self.claims.get(n), &self.frozen[i]) {
                        for j in 0..c.len() {
                            if c[j] {
                                self.host_w[i][j] = f[j];
                            }
                        }
                    }
                }
            }
        }
        for (i, hf) in self.hard_frozen.iter().enumerate() {
            if let Some(f) = hf {
                self.host_w[i].copy_from_slice(f);
            }
        }
        for (t, w) in params.iter().zip(&self.host_w) {
            tape.dev.upload(t, &w.iter().map(|&v| v as f64).collect::<Vec<_>>())?;
        }
        for a in &self.acc {
            tape.dev.upload(a, &vec![0.0; a.numel()])?;
        }
        self.steps_taken += 1;
        Ok(())
    }

    /// Read current parameter values as `Vec<Vec<f32>>`.
    pub fn read_weights<D: Device + 'static>(&self, tape: &mut Tape<D>, params: &[Tensor]) -> Result<Vec<Vec<f32>>> {
        if self.dev_adam.is_none() {
            return Ok(self.host_w.clone());
        }
        params.iter().map(|t| Ok(tape.read(t)?.iter().map(|&v| v as f32).collect())).collect()
    }

    /// Overwrite parameter weights (e.g. loading the picked checkpoint before final eval / calibration).
    pub fn load_weights<D: Device + 'static>(&mut self, tape: &mut Tape<D>, params: &[Tensor], weights: &[Vec<f32>]) -> Result<()> {
        if self.dev_adam.is_none() {
            self.host_w = weights.to_vec();
        }
        for (t, w) in params.iter().zip(weights) {
            tape.dev.upload(t, &w.iter().map(|&v| v as f64).collect::<Vec<_>>())?;
        }
        Ok(())
    }
}

fn two_mut<T>(slice: &mut [Vec<T>], i: usize, j: usize) -> (&mut [T], &mut [T]) {
    assert_ne!(i, j, "ProtectSpace w_idx and b_idx must differ");
    if i < j {
        let (a, b) = slice.split_at_mut(j);
        (&mut a[i], &mut b[0])
    } else {
        let (a, b) = slice.split_at_mut(i);
        (&mut b[0], &mut a[j])
    }
}
