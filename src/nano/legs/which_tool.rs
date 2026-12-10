//! `which_tool` linear head leg (the Python reference).
//!
//! One logit for `look` over `make` from mean-pooled frozen body features `h_req [B, h]`, z-scored by
//! `which_tool_{mu, sd}` (fit on train with Bessel `N-1`, clamped >= 1e-4). Full-batch class-balanced BCE
//! (`0.5 / n_pos` on look, `0.5 / n_neg` on make), pick min dev balanced BCE, then fit 1D scalar temperature
//! `which_tool_temp` minimizing dev BCE NLL.

use std::path::Path;

use anyhow::{bail, Result};
use rand_chacha::ChaCha20Rng;
use serde_json::{json, Value};

use super::{read_mat_f32, read_vec_f32};
use crate::core::{DType, Device, Tape, Tensor};
use crate::nano::attr::as_vk;
use crate::nano::blocks::{auc, fit_mean_sd, linear, zscore_host};
use crate::nano::losses::{bce_with_logits, fit_temp_bce, host_bce_with_logits, Reduce};
use crate::nano::runner::{EvalReport, NanoLeg, ParamSpec};
use crate::nano::stepper::Stepper;
use crate::nano::tensors;

#[derive(Clone, Debug)]
pub struct WhichToolExport {
    pub h: usize,
    pub x_train: Vec<Vec<f32>>,
    pub y_train: Vec<bool>,
    pub x_dev: Vec<Vec<f32>>,
    pub y_dev: Vec<bool>,
}

impl WhichToolExport {
    pub fn read(dir: &Path) -> Result<Self> {
        let t = tensors::read(&dir.join("export.safetensors"))?;
        let (x_train, h) = read_mat_f32(&t, "X_train")?;
        let y_train: Vec<bool> = read_vec_f32(&t, "y_train")?.into_iter().map(|v| v >= 0.5).collect();
        let (x_dev, hd) = read_mat_f32(&t, "X_dev")?;
        if hd != h {
            bail!("X_dev dim {hd} != X_train dim {h}");
        }
        let y_dev: Vec<bool> = read_vec_f32(&t, "y_dev")?.into_iter().map(|v| v >= 0.5).collect();
        if y_train.len() != x_train.len() || y_dev.len() != x_dev.len() {
            bail!("which_tool export label count mismatch");
        }
        Ok(Self { h, x_train, y_train, x_dev, y_dev })
    }
}

pub struct WhichToolLeg {
    ex: WhichToolExport,
    mu: Vec<f32>,
    sd: Vec<f32>,
    z_train: Vec<Vec<f32>>,
    z_dev: Vec<Vec<f32>>,
    w_train: Vec<f64>,
    w_dev: Vec<f64>,
}

fn balanced_weights(y: &[bool]) -> Vec<f64> {
    let n_pos = y.iter().filter(|&&b| b).count().max(1) as f64;
    let n_neg = y.iter().filter(|&&b| !b).count().max(1) as f64;
    y.iter().map(|&b| if b { 0.5 / n_pos } else { 0.5 / n_neg }).collect()
}

impl WhichToolLeg {
    pub fn new(ex: WhichToolExport) -> Self {
        let (mu, sd) = fit_mean_sd(&ex.x_train, ex.h);
        let z_train: Vec<Vec<f32>> = ex.x_train.iter().map(|r| zscore_host(r, &mu, &sd)).collect();
        let z_dev: Vec<Vec<f32>> = ex.x_dev.iter().map(|r| zscore_host(r, &mu, &sd)).collect();
        let w_train = balanced_weights(&ex.y_train);
        let w_dev = balanced_weights(&ex.y_dev);
        Self { ex, mu, sd, z_train, z_dev, w_train, w_dev }
    }

    pub fn forward_tape<D: Device + 'static>(
        tape: &mut Tape<D>,
        params: &[Tensor],
        z_in: &[f64],
        b: usize,
        h: usize,
    ) -> Result<Tensor> {
        let xt = tape.input("wt.x", &[b, h], DType::F32, z_in)?;
        linear(tape, &xt, &params[0], Some(&params[1]))
    }

    fn read_logits<D: Device + 'static>(&self, tape: &mut Tape<D>, params: &[Tensor], z_rows: &[Vec<f32>]) -> Result<Vec<f64>> {
        let b = z_rows.len();
        let x: Vec<f64> = z_rows.iter().flat_map(|r| r.iter().map(|&v| v as f64)).collect();
        let lt = Self::forward_tape(tape, params, &x, b, self.ex.h)?;
        let v = tape.read(&lt)?;
        tape.end_step()?;
        if let Some(vk) = as_vk(&mut tape.dev) {
            vk.settle()?;
        }
        Ok(v)
    }
}

impl NanoLeg for WhichToolLeg {
    fn leg_name(&self) -> &'static str {
        "which-tool"
    }

    fn schema(&self) -> &'static str {
        "nano.which_tool.rust-sit.v1"
    }

    fn param_specs(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec { name: "which_tool.weight".into(), shape: vec![1, self.ex.h], init: vec![0.0; self.ex.h], claim_src: None },
            ParamSpec { name: "which_tool.bias".into(), shape: vec![1], init: vec![0.0; 1], claim_src: None },
        ]
    }

    fn n_train(&self) -> usize {
        self.ex.x_train.len()
    }

    fn step_batch<D: Device + 'static>(
        &mut self,
        tape: &mut Tape<D>,
        params: &[Tensor],
        stepper: &Stepper,
        batch: &[usize],
        _rng: &mut ChaCha20Rng,
    ) -> Result<f64> {
        let b = batch.len();
        let mut x = Vec::with_capacity(b * self.ex.h);
        let mut y = Vec::with_capacity(b);
        let mut w = Vec::with_capacity(b);
        for &i in batch {
            x.extend(self.z_train[i].iter().map(|&v| v as f64));
            y.push(if self.ex.y_train[i] { 1.0 } else { 0.0 });
            w.push(self.w_train[i]);
        }
        let logits = Self::forward_tape(tape, params, &x, b, self.ex.h)?;
        // the Python reference uses sum(bce * w) where w sums to 1.0 (0.5/n_pos + 0.5/n_neg)
        let loss = bce_with_logits(tape, &logits, &y, Some(&w), 1.0, Reduce::Sum)?;
        let lv = tape.read(&loss)?[0];
        tape.backward(&loss, None)?;
        stepper.accumulate(tape, params)?;
        tape.end_step()?;
        if let Some(vk) = as_vk(&mut tape.dev) {
            vk.settle()?;
        }
        Ok(lv)
    }

    fn eval<D: Device + 'static>(&mut self, tape: &mut Tape<D>, params: &[Tensor]) -> Result<EvalReport> {
        let zd = self.read_logits(tape, params, &self.z_dev)?;
        let mut ld = 0.0f64;
        let mut ok = 0usize;
        for i in 0..zd.len() {
            let y = if self.ex.y_dev[i] { 1.0 } else { 0.0 };
            ld += host_bce_with_logits(zd[i], y) * self.w_dev[i];
            if (zd[i] >= 0.0) == self.ex.y_dev[i] {
                ok += 1;
            }
        }
        let dev_auc = auc(&zd, &self.ex.y_dev);
        let acc = ok as f64 / zd.len().max(1) as f64;
        Ok(EvalReport {
            score: vec![-ld],
            halt_why: Vec::new(),
            metrics: json!({ "dev_loss": ld, "auc_dev": dev_auc, "acc_dev": acc }),
        })
    }

    fn finalize<D: Device + 'static>(
        &mut self,
        tape: &mut Tape<D>,
        params: &[Tensor],
    ) -> Result<(Vec<(String, Vec<usize>, Vec<f32>)>, Value)> {
        let zd = self.read_logits(tape, params, &self.z_dev)?;
        let zt = self.read_logits(tape, params, &self.z_train)?;
        let yd: Vec<f64> = self.ex.y_dev.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
        // the Python reference fits temperature via unweighted BCE NLL on dev
        let temp = fit_temp_bce(&zd, &yd, None)?;
        let entries = vec![
            ("which_tool_mu".into(), vec![self.ex.h], self.mu.clone()),
            ("which_tool_sd".into(), vec![self.ex.h], self.sd.clone()),
            ("which_tool_temp".into(), vec![1], vec![temp as f32]),
            ("which_tool_on".into(), vec![1], vec![1.0]),
        ];
        let extra = json!({
            "h": self.ex.h,
            "train": self.ex.x_train.len(),
            "dev": self.ex.x_dev.len(),
            "auc_train": auc(&zt, &self.ex.y_train),
            "auc_dev": auc(&zd, &self.ex.y_dev),
            "temp": temp,
        });
        Ok((entries, extra))
    }
}
