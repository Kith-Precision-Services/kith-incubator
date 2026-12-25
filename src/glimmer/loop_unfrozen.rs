// SPDX-License-Identifier: Apache-2.0
//! Joint Whole-52-Layer Unfrozen (`32.00 bpw` Split-FP32 master / `16.00 bpw` active RNE BF16)
//! + Weight-Shared Gated Loop Transformer (`GlimmerLoopCtrls`) trainer for Muse Glimmer 1.5.
//!
//! Matches the exact house 4-site gated loop controller specification (`crate::loop_ctrl::LoopCtrls`,
//! `CTRLS = ["q", "k", "v", "ffn"]`) across a middle reasoning block `[start, end)` (e.g. `[20..32)`,
//! three `3:1` SWA/Full cycles `L20..23, L24..27, L28..31`):
//! - Pass 1 runs bare (`0` controller overhead, bit-identical to vanilla 1-pass Muse Glimmer 1.5).
//! - Pass `p >= 2` stacks the previous pass's `[start, end)` layer outputs in reverse order
//!   (`[out_{end-1}, ..., out_{start}]`) with scaleless `RMSNorm(eps = 1e-6)` into `states [S, T, H]`,
//!   mixes 4 per-site messages via `softmax((query . states^T) / sqrt(H))`, and gates the 4 sites
//!   (`q`, `k`, `v`, `ffn`) via:
//!     `z = [rms_1e-6(x); rms_1e-6(m)] @ down[c]^T`
//!     `out = x - tanh(z @ forget[c]^T) * x + tanh(z @ gain[c]^T) * m`
//! - Closed identity init (`query = 0, gain = 0, forget = 0, down ~ N(0, 1/sqrt(2H))`) guarantees
//!   `pass 3 == pass 2 == pass 1` bit-for-bit with `KL == 0.0` at step 0, while gradients reach
//!   `gain` and `forget` from step 1 and open `down` and `query` from step 2 onward.
//! - Uses an exact Two-Sweep weight-shared backward across Coda (`end..num_layers`), Loop
//!   (`start..end` across passes `P..=1`), and Prelude (`0..start`) so shared weights are never
//!   mutated mid-pass while peak RAM stays bounded without materializing multi-layer `f32` `dW` slabs.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use half::bf16;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::glimmer::body::{
    apply_rotate_half_rope, axpy_f64_f32, axpy_f64_f64, dot_f64_f32, forward_layer_inner,
    head_chunk_logits_on, par_for, par_index_range, parallel_workers, rms_norm_backward,
    rms_norm_forward, sigmoid, softmax_logsumexp_row, GlimmerBackend, GlimmerLayer, LayerCache,
    HEAD_CHUNK,
};
use crate::glimmer::cache::{CachedHiddenRow, GlimmerTail};
use crate::glimmer::config::GlimmerConfig;
use crate::glimmer::unfrozen::{
    cpu_attn_bwd, gpu_or_cpu_accum_dw_and_step_with_disk, DiskMasterLo, GlimmerUnfrozenAdaFactor,
};
use crate::glimmer::vk_mm::{VkAttnItem, VkHeadRef};
use crate::loop_ctrl::{LayerGateStats, CTRLS, N_CTRL};
use crate::lora::gguf::{self, TypedTensor, Value, TYPE_F32};
use crate::round::adamw::{clip_grad_norm, AdamW};

const CTRL_RMS_EPS: f64 = 1e-6;

/// Parse a half-open loop layer block spec (`"20-32"`, `"20..32"`, or `"20:32"`) into `(start, end)`
/// with `0 <= start < end <= num_layers`.
pub fn parse_loop_range(spec: &str, num_layers: usize) -> Result<(usize, usize)> {
    let s = spec.trim();
    let (a_str, b_str) = if let Some(pair) = s.split_once("..") {
        pair
    } else if let Some(pair) = s.split_once(':') {
        pair
    } else if let Some(pair) = s.split_once('-') {
        pair
    } else {
        bail!("invalid --loop-layers '{spec}' (expected half-open range like '20-32' or '20..32')");
    };
    let start: usize = a_str
        .trim()
        .parse()
        .with_context(|| format!("bad loop start in '{spec}'"))?;
    let end: usize = b_str
        .trim()
        .parse()
        .with_context(|| format!("bad loop end in '{spec}'"))?;
    if start >= end || end > num_layers {
        bail!(
            "invalid half-open loop range [{start}..{end}) for num_hidden_layers={num_layers}"
        );
    }
    Ok((start, end))
}

/// Box-Muller Gaussian samples matching `crate::loop_ctrl::LoopCtrls::init_closed`.
fn normal_vec_f32(n: usize, std: f64, rng: &mut ChaCha20Rng) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = ((rng.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        let u2 = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt() * std;
        let th = 2.0 * std::f64::consts::PI * u2;
        out.push((r * th.cos()) as f32);
        if out.len() < n {
            out.push((r * th.sin()) as f32);
        }
    }
    out
}

fn stats_of_f32(vals: &[f32]) -> (f64, f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut ss = 0.0f64;
    let mut mx = 0.0f64;
    for &v in vals {
        let vf = v as f64;
        ss += vf * vf;
        let a = vf.abs();
        if a > mx {
            mx = a;
        }
    }
    (ss.sqrt(), (ss / vals.len() as f64).sqrt(), mx)
}

/// Trainable 4-site gated controller parameters for one looped Muse Glimmer layer.
#[derive(Clone, Debug)]
pub struct GlimmerLayerCtrl {
    pub layer: usize,
    /// `[4, H]` message-mixing query per site (`0` at init -> uniform softmax over `S` states).
    pub query: Vec<f32>,
    /// `[R, 2*H]` bottleneck down-projection per site (`N(0, 1/sqrt(2H))` at init).
    pub down: [Vec<f32>; N_CTRL],
    /// `[H, R]` gain projection per site (`0` at init).
    pub gain: [Vec<f32>; N_CTRL],
    /// `[H, R]` forget projection per site (`0` at init).
    pub forget: [Vec<f32>; N_CTRL],
}

/// Trainable gated loop controllers across a middle block `[start, end)`.
#[derive(Clone, Debug)]
pub struct GlimmerLoopCtrls {
    pub start: usize,
    pub end: usize,
    pub rank: usize,
    pub hidden: usize,
    pub layers: BTreeMap<usize, GlimmerLayerCtrl>,
}

impl GlimmerLoopCtrls {
    pub fn init_closed(
        start: usize,
        end: usize,
        rank: usize,
        hidden: usize,
        seed: u64,
    ) -> Result<Self> {
        if start >= end || rank == 0 || hidden == 0 {
            bail!(
                "GlimmerLoopCtrls::init_closed invalid args: start={start}, end={end}, rank={rank}, hidden={hidden}"
            );
        }
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let down_std = 1.0 / ((2 * hidden) as f64).sqrt();
        let mut layers = BTreeMap::new();
        for il in start..end {
            let query = vec![0.0f32; N_CTRL * hidden];
            let down: [Vec<f32>; N_CTRL] =
                std::array::from_fn(|_| normal_vec_f32(rank * 2 * hidden, down_std, &mut rng));
            let gain: [Vec<f32>; N_CTRL] = std::array::from_fn(|_| vec![0.0f32; hidden * rank]);
            let forget: [Vec<f32>; N_CTRL] = std::array::from_fn(|_| vec![0.0f32; hidden * rank]);
            layers.insert(
                il,
                GlimmerLayerCtrl {
                    layer: il,
                    query,
                    down,
                    gain,
                    forget,
                },
            );
        }
        Ok(Self {
            start,
            end,
            rank,
            hidden,
            layers,
        })
    }

    pub fn num_loop_layers(&self) -> usize {
        self.end - self.start
    }

    pub fn total_params(&self) -> usize {
        let per_layer =
            N_CTRL * self.hidden + N_CTRL * (self.rank * 2 * self.hidden + 2 * self.hidden * self.rank);
        self.layers.len() * per_layer
    }

    pub fn stats(&self) -> Vec<LayerGateStats> {
        let mut out = Vec::with_capacity(self.layers.len());
        for (&il, lc) in &self.layers {
            let mut g_all = Vec::with_capacity(N_CTRL * self.hidden * self.rank);
            let mut f_all = Vec::with_capacity(N_CTRL * self.hidden * self.rank);
            let mut d_all = Vec::with_capacity(N_CTRL * self.rank * 2 * self.hidden);
            for c in 0..N_CTRL {
                g_all.extend_from_slice(&lc.gain[c]);
                f_all.extend_from_slice(&lc.forget[c]);
                d_all.extend_from_slice(&lc.down[c]);
            }
            let (gain_frob, gain_rms, gain_max) = stats_of_f32(&g_all);
            let (forget_frob, forget_rms, forget_max) = stats_of_f32(&f_all);
            let (query_frob, _, _) = stats_of_f32(&lc.query);
            let (down_frob, _, _) = stats_of_f32(&d_all);
            out.push(LayerGateStats {
                layer: il,
                gain_frob,
                gain_rms,
                gain_max,
                forget_frob,
                forget_rms,
                forget_max,
                query_frob,
                down_frob,
            });
        }
        out
    }

    /// Export controllers to an Annul GGUF v3 loop sidecar (`general.type = "loop"`), returning SHA-256 hex.
    pub fn export_sidecar_gguf(
        &self,
        out_path: &Path,
        arch: &str,
        passes: u32,
    ) -> Result<String> {
        let kv = vec![
            ("general.architecture".to_string(), Value::Str(arch.to_string())),
            ("general.type".to_string(), Value::Str("loop".to_string())),
            (format!("{arch}.loop.start"), Value::U32(self.start as u32)),
            (format!("{arch}.loop.end"), Value::U32(self.end as u32)),
            (format!("{arch}.loop.count"), Value::U32(passes)),
            (format!("{arch}.loop.gate_rank"), Value::U32(self.rank as u32)),
        ];
        let mut tensors = Vec::with_capacity(self.layers.len() * (1 + 3 * N_CTRL));
        for (&il, lc) in &self.layers {
            tensors.push(
                TypedTensor::from_shape(
                    format!("blk.{il}.loop_msg_query.weight"),
                    &[N_CTRL, self.hidden],
                    TYPE_F32,
                    lc.query.clone(),
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            );
            for (c, c_name) in CTRLS.iter().enumerate() {
                tensors.push(
                    TypedTensor::from_shape(
                        format!("blk.{il}.loop_{c_name}_ctrl_down.weight"),
                        &[self.rank, 2 * self.hidden],
                        TYPE_F32,
                        lc.down[c].clone(),
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
                );
                tensors.push(
                    TypedTensor::from_shape(
                        format!("blk.{il}.loop_{c_name}_ctrl_gain.weight"),
                        &[self.hidden, self.rank],
                        TYPE_F32,
                        lc.gain[c].clone(),
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
                );
                tensors.push(
                    TypedTensor::from_shape(
                        format!("blk.{il}.loop_{c_name}_ctrl_forget.weight"),
                        &[self.hidden, self.rank],
                        TYPE_F32,
                        lc.forget[c].clone(),
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
                );
            }
        }
        let bytes = gguf::encode_typed(&kv, &tensors);
        gguf::write_file_atomic(out_path, &bytes).map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Reload controller weights from an Annul GGUF v3 loop sidecar.
    pub fn load_from_sidecar_gguf(&mut self, path: &Path) -> Result<()> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("read loop GGUF sidecar {}", path.display()))?;
        let info = gguf::decode_any(&bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
        for (&il, lc) in &mut self.layers {
            let q = info
                .dequant_f32(&bytes, &format!("blk.{il}.loop_msg_query.weight"))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            if q.len() != lc.query.len() {
                bail!("blk.{il}.loop_msg_query.weight len {} != {}", q.len(), lc.query.len());
            }
            lc.query = q;
            for (c, c_name) in CTRLS.iter().enumerate() {
                let d = info
                    .dequant_f32(&bytes, &format!("blk.{il}.loop_{c_name}_ctrl_down.weight"))
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let g = info
                    .dequant_f32(&bytes, &format!("blk.{il}.loop_{c_name}_ctrl_gain.weight"))
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let f = info
                    .dequant_f32(&bytes, &format!("blk.{il}.loop_{c_name}_ctrl_forget.weight"))
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                if d.len() != lc.down[c].len()
                    || g.len() != lc.gain[c].len()
                    || f.len() != lc.forget[c].len()
                {
                    bail!("blk.{il}.loop_{c_name} shape mismatch in {}", path.display());
                }
                lc.down[c] = d;
                lc.gain[c] = g;
                lc.forget[c] = f;
            }
        }
        Ok(())
    }

    /// Save controller weights as `F32` safetensors (`loop_ctrls.safetensors`).
    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let f32_bytes = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> =
            Vec::with_capacity(self.layers.len() * (1 + 3 * N_CTRL));
        for (&il, lc) in &self.layers {
            owned.push((
                format!("blk.{il}.loop_msg_query.weight"),
                vec![N_CTRL, self.hidden],
                f32_bytes(&lc.query),
            ));
            for (c, c_name) in CTRLS.iter().enumerate() {
                owned.push((
                    format!("blk.{il}.loop_{c_name}_ctrl_down.weight"),
                    vec![self.rank, 2 * self.hidden],
                    f32_bytes(&lc.down[c]),
                ));
                owned.push((
                    format!("blk.{il}.loop_{c_name}_ctrl_gain.weight"),
                    vec![self.hidden, self.rank],
                    f32_bytes(&lc.gain[c]),
                ));
                owned.push((
                    format!("blk.{il}.loop_{c_name}_ctrl_forget.weight"),
                    vec![self.hidden, self.rank],
                    f32_bytes(&lc.forget[c]),
                ));
            }
        }
        let views: Vec<(&str, TensorView<'_>)> = owned
            .iter()
            .map(|(n, sh, b)| Ok((n.as_str(), TensorView::new(StDtype::F32, sh.clone(), b)?)))
            .collect::<Result<Vec<_>>>()?;
        let mut meta = std::collections::HashMap::new();
        meta.insert("loop_start".to_string(), self.start.to_string());
        meta.insert("loop_end".to_string(), self.end.to_string());
        meta.insert("gate_rank".to_string(), self.rank.to_string());
        meta.insert("hidden_size".to_string(), self.hidden.to_string());
        safetensors::serialize_to_file(views, Some(meta), path)
            .with_context(|| format!("write loop safetensors {}", path.display()))?;
        Ok(())
    }

    pub fn load_safetensors(&mut self, path: &Path) -> Result<()> {
        let raw = std::fs::read(path)
            .with_context(|| format!("read loop safetensors {}", path.display()))?;
        let st = SafeTensors::deserialize(&raw)?;
        let read_f32 = |name: &str, expect: usize| -> Result<Vec<f32>> {
            let tv = st.tensor(name)?;
            if tv.dtype() != StDtype::F32 {
                bail!("tensor {name} in {} is not F32", path.display());
            }
            let vals: Vec<f32> = tv
                .data()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            if vals.len() != expect {
                bail!("tensor {name} len {} != {expect}", vals.len());
            }
            Ok(vals)
        };
        for (&il, lc) in &mut self.layers {
            lc.query = read_f32(&format!("blk.{il}.loop_msg_query.weight"), lc.query.len())?;
            for (c, c_name) in CTRLS.iter().enumerate() {
                lc.down[c] = read_f32(
                    &format!("blk.{il}.loop_{c_name}_ctrl_down.weight"),
                    lc.down[c].len(),
                )?;
                lc.gain[c] = read_f32(
                    &format!("blk.{il}.loop_{c_name}_ctrl_gain.weight"),
                    lc.gain[c].len(),
                )?;
                lc.forget[c] = read_f32(
                    &format!("blk.{il}.loop_{c_name}_ctrl_forget.weight"),
                    lc.forget[c].len(),
                )?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct GlimmerLayerCtrlGrads {
    pub query: Vec<f64>,
    pub down: [Vec<f64>; N_CTRL],
    pub gain: [Vec<f64>; N_CTRL],
    pub forget: [Vec<f64>; N_CTRL],
}

#[derive(Clone, Debug)]
pub struct GlimmerLoopGrads {
    pub layers: BTreeMap<usize, GlimmerLayerCtrlGrads>,
}

impl GlimmerLoopGrads {
    pub fn zeros_like(ctrls: &GlimmerLoopCtrls) -> Self {
        let mut layers = BTreeMap::new();
        for &il in ctrls.layers.keys() {
            layers.insert(
                il,
                GlimmerLayerCtrlGrads {
                    query: vec![0.0f64; N_CTRL * ctrls.hidden],
                    down: std::array::from_fn(|_| vec![0.0f64; ctrls.rank * 2 * ctrls.hidden]),
                    gain: std::array::from_fn(|_| vec![0.0f64; ctrls.hidden * ctrls.rank]),
                    forget: std::array::from_fn(|_| vec![0.0f64; ctrls.hidden * ctrls.rank]),
                },
            );
        }
        Self { layers }
    }
}

/// Torch-exact `f32` AdamW optimizer for `GlimmerLoopCtrls` with separate `(ctrl, query)` parameter groups.
#[derive(Clone, Debug)]
pub struct GlimmerLoopOpt {
    pub opt_ctrl: AdamW,
    pub opt_query: AdamW,
    pub max_grad_norm: f64,
}

impl GlimmerLoopOpt {
    pub fn new(ctrls: &GlimmerLoopCtrls, weight_decay: f64, max_grad_norm: f64) -> Self {
        let mut ctrl_sizes = Vec::with_capacity(ctrls.layers.len() * 3 * N_CTRL);
        let mut query_sizes = Vec::with_capacity(ctrls.layers.len());
        for lc in ctrls.layers.values() {
            query_sizes.push(lc.query.len());
            for c in 0..N_CTRL {
                ctrl_sizes.push(lc.down[c].len());
                ctrl_sizes.push(lc.gain[c].len());
                ctrl_sizes.push(lc.forget[c].len());
            }
        }
        Self {
            opt_ctrl: AdamW::with_weight_decay(&ctrl_sizes, weight_decay),
            opt_query: AdamW::with_weight_decay(&query_sizes, 0.0),
            max_grad_norm,
        }
    }

    /// Clip global L2 norm across all controller + query gradients and apply one AdamW step.
    /// Returns the unclipped global L2 gradient norm.
    pub fn step(
        &mut self,
        ctrls: &mut GlimmerLoopCtrls,
        grads: &GlimmerLoopGrads,
        lr_ctrl: f64,
        lr_query: f64,
    ) -> f64 {
        let mut g_ctrl_f32: Vec<Vec<f32>> = Vec::with_capacity(ctrls.layers.len() * 3 * N_CTRL);
        let mut g_query_f32: Vec<Vec<f32>> = Vec::with_capacity(ctrls.layers.len());
        for &il in ctrls.layers.keys() {
            let lg = &grads.layers[&il];
            g_query_f32.push(lg.query.iter().map(|&v| v as f32).collect());
            for c in 0..N_CTRL {
                g_ctrl_f32.push(lg.down[c].iter().map(|&v| v as f32).collect());
                g_ctrl_f32.push(lg.gain[c].iter().map(|&v| v as f32).collect());
                g_ctrl_f32.push(lg.forget[c].iter().map(|&v| v as f32).collect());
            }
        }
        let gn = {
            let mut all_g: Vec<&mut [f32]> = g_ctrl_f32
                .iter_mut()
                .chain(g_query_f32.iter_mut())
                .map(|v| v.as_mut_slice())
                .collect();
            clip_grad_norm(&mut all_g, self.max_grad_norm)
        };

        let mut p_ctrl_refs: Vec<&mut [f32]> = Vec::with_capacity(g_ctrl_f32.len());
        let mut p_query_refs: Vec<&mut [f32]> = Vec::with_capacity(g_query_f32.len());
        for lc in ctrls.layers.values_mut() {
            p_query_refs.push(lc.query.as_mut_slice());
            let [d0, d1, d2, d3] = &mut lc.down;
            let [g0, g1, g2, g3] = &mut lc.gain;
            let [f0, f1, f2, f3] = &mut lc.forget;
            for (d, g, f) in [
                (d0, g0, f0),
                (d1, g1, f1),
                (d2, g2, f2),
                (d3, g3, f3),
            ] {
                p_ctrl_refs.push(d.as_mut_slice());
                p_ctrl_refs.push(g.as_mut_slice());
                p_ctrl_refs.push(f.as_mut_slice());
            }
        }

        let g_ctrl_refs: Vec<&[f32]> = g_ctrl_f32.iter().map(|v| v.as_slice()).collect();
        let g_query_refs: Vec<&[f32]> = g_query_f32.iter().map(|v| v.as_slice()).collect();
        self.opt_ctrl.step(&mut p_ctrl_refs, &g_ctrl_refs, lr_ctrl);
        self.opt_query.step(&mut p_query_refs, &g_query_refs, lr_query);
        gn
    }
}

/// Compact per-token-row scaled 16-bit signed integer activation/checkpoint buffer (`2.0006 bytes/elem`,
/// 15-bit linear precision `rel_err < 3e-5` across arbitrary exponent dynamic range).
#[derive(Default)]
struct ScaledI16Rows {
    scales: Vec<f32>,
    quants: Vec<i16>,
    rows: usize,
    cols: usize,
}

impl ScaledI16Rows {
    fn empty() -> Self {
        Self {
            scales: Vec::new(),
            quants: Vec::new(),
            rows: 0,
            cols: 0,
        }
    }

    fn encode(src: &[f64], rows: usize, cols: usize) -> Self {
        assert_eq!(src.len(), rows * cols);
        let mut scales = vec![0.0f32; rows];
        let mut quants = vec![0i16; rows * cols];
        let sc_ptr = scales.as_mut_ptr() as usize;
        let q_ptr = quants.as_mut_ptr() as usize;
        let n_workers = parallel_workers(rows * cols, rows, 65_536);
        let run_range = |r0: usize, r1: usize| {
            for r in r0..r1 {
                let row = &src[r * cols..(r + 1) * cols];
                let mut mx = 0.0f64;
                for &v in row {
                    let a = v.abs();
                    if a > mx {
                        mx = a;
                    }
                }
                let sc = (mx / 32767.0) as f32;
                unsafe {
                    *(sc_ptr as *mut f32).add(r) = sc;
                }
                let q_row = unsafe {
                    std::slice::from_raw_parts_mut((q_ptr as *mut i16).add(r * cols), cols)
                };
                if sc > 0.0 {
                    let inv = 1.0 / (sc as f64);
                    for c in 0..cols {
                        q_row[c] = (row[c] * inv).round().clamp(-32767.0, 32767.0) as i16;
                    }
                }
            }
        };
        if n_workers <= 1 {
            run_range(0, rows);
        } else {
            let per = rows.div_ceil(n_workers);
            par_for(rows.div_ceil(per), |wi| {
                let r0 = wi * per;
                run_range(r0, (r0 + per).min(rows));
            });
        }
        Self {
            scales,
            quants,
            rows,
            cols,
        }
    }

    fn decode(&self) -> Vec<f64> {
        let mut out = vec![0.0f64; self.rows * self.cols];
        for r in 0..self.rows {
            let sc = self.scales[r] as f64;
            if sc == 0.0 {
                continue;
            }
            let q_row = &self.quants[r * self.cols..(r + 1) * self.cols];
            let dst = &mut out[r * self.cols..(r + 1) * self.cols];
            for c in 0..self.cols {
                dst[c] = (q_row[c] as f64) * sc;
            }
        }
        out
    }
}

#[inline]
fn decode_bf16_vec(src: &[u16]) -> Vec<f64> {
    src.iter()
        .map(|&b| bf16::from_bits(b).to_f32() as f64)
        .collect()
}

#[inline]
fn encode_f32_vec(src: &[f64]) -> Vec<f32> {
    src.iter().map(|&v| v as f32).collect()
}


/// Stack `prev_outs` (each `[T, H]` in `f32`) in reverse order (`[prev_outs[S-1], ..., prev_outs[0]]`)
/// into `[S, T, H]` and apply scaleless `RMSNorm(eps = 1e-6)` over `H`.
/// Returns `(states [S*T*H], raw_stacked [S*T*H])`.
fn stack_norm_states_from_f32(prev_outs_f32: &[Vec<f32>], t: usize, h: usize) -> (Vec<f64>, Vec<f64>) {
    let s_len = prev_outs_f32.len();
    let stride = t * h;
    let mut raw_stacked = vec![0.0f64; s_len * stride];
    for s in 0..s_len {
        let src = &prev_outs_f32[s_len - 1 - s];
        let dst = &mut raw_stacked[s * stride..(s + 1) * stride];
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            *d = v as f64;
        }
    }
    let states = rms_norm_forward(&raw_stacked, None, CTRL_RMS_EPS, s_len * t, h);
    (states, raw_stacked)
}

fn stack_norm_states_f64(prev_outs: &[Vec<f64>], t: usize, h: usize) -> (Vec<f64>, Vec<f64>) {
    let s_len = prev_outs.len();
    let stride = t * h;
    let mut raw_stacked = vec![0.0f64; s_len * stride];
    for s in 0..s_len {
        let src = &prev_outs[s_len - 1 - s];
        raw_stacked[s * stride..(s + 1) * stride].copy_from_slice(src);
    }
    let states = rms_norm_forward(&raw_stacked, None, CTRL_RMS_EPS, s_len * t, h);
    (states, raw_stacked)
}

fn stack_norm_states_bwd(
    raw_stacked: &[f64],
    d_states: &[f64],
    s_len: usize,
    t: usize,
    h: usize,
    d_prev_outs: &mut [Vec<f64>],
) {
    let stride = t * h;
    let mut d_raw = vec![0.0f64; s_len * stride];
    rms_norm_backward(raw_stacked, None, CTRL_RMS_EPS, s_len * t, h, d_states, &mut d_raw);
    for s in 0..s_len {
        let dst_idx = s_len - 1 - s;
        axpy_f64_f64(&mut d_prev_outs[dst_idx], &d_raw[s * stride..(s + 1) * stride], 1.0);
    }
}

/// Parallel `Y[t, out_d] = X[t, in_d] @ W[out_d, in_d]^T` (`X: f64`, `W: f32`).
fn matmul_f64_f32_t(x: &[f64], w: &[f32], t: usize, out_d: usize, in_d: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; t * out_d];
    if t == 0 || out_d == 0 || in_d == 0 {
        return y;
    }
    let y_ptr = y.as_mut_ptr() as usize;
    let n_workers = parallel_workers(t * out_d * in_d, t, 131_072);
    let run_rows = |t0: usize, t1: usize| {
        for ti in t0..t1 {
            let xr = &x[ti * in_d..(ti + 1) * in_d];
            let yr = unsafe {
                std::slice::from_raw_parts_mut((y_ptr as *mut f64).add(ti * out_d), out_d)
            };
            for o in 0..out_d {
                yr[o] = dot_f64_f32(xr, &w[o * in_d..(o + 1) * in_d]);
            }
        }
    };
    if n_workers <= 1 {
        run_rows(0, t);
    } else {
        let per = t.div_ceil(n_workers);
        par_for(t.div_ceil(per), |wi| {
            let t0 = wi * per;
            run_rows(t0, (t0 + per).min(t));
        });
    }
    y
}

/// Parallel `dW[out_d, in_d] += dY[t, out_d]^T @ X[t, in_d]` (`f64`).
fn accum_at_b_f64(dy: &[f64], x: &[f64], t: usize, out_d: usize, in_d: usize, dw: &mut [f64]) {
    if t == 0 || out_d == 0 || in_d == 0 {
        return;
    }
    let dw_ptr = dw.as_mut_ptr() as usize;
    let n_workers = parallel_workers(t * out_d * in_d, out_d, 131_072);
    let run_rows = |o0: usize, o1: usize| {
        for o in o0..o1 {
            let dst = unsafe {
                std::slice::from_raw_parts_mut((dw_ptr as *mut f64).add(o * in_d), in_d)
            };
            for ti in 0..t {
                let g = dy[ti * out_d + o];
                if g != 0.0 {
                    axpy_f64_f64(dst, &x[ti * in_d..(ti + 1) * in_d], g);
                }
            }
        }
    };
    if n_workers <= 1 {
        run_rows(0, out_d);
    } else {
        let per = out_d.div_ceil(n_workers);
        par_for(out_d.div_ceil(per), |wi| {
            let o0 = wi * per;
            run_rows(o0, (o0 + per).min(out_d));
        });
    }
}

/// Parallel `dX[t, in_d] += dY[t, out_d] @ W[out_d, in_d]` (`dY: f64`, `W: f32`).
fn accum_matmul_f64_f32(dy: &[f64], w: &[f32], t: usize, out_d: usize, in_d: usize, dx: &mut [f64]) {
    if t == 0 || out_d == 0 || in_d == 0 {
        return;
    }
    let dx_ptr = dx.as_mut_ptr() as usize;
    let n_workers = parallel_workers(t * out_d * in_d, t, 131_072);
    let run_rows = |t0: usize, t1: usize| {
        for ti in t0..t1 {
            let dyr = &dy[ti * out_d..(ti + 1) * out_d];
            let dxr = unsafe {
                std::slice::from_raw_parts_mut((dx_ptr as *mut f64).add(ti * in_d), in_d)
            };
            for o in 0..out_d {
                let g = dyr[o];
                if g != 0.0 {
                    axpy_f64_f32(dxr, &w[o * in_d..(o + 1) * in_d], g);
                }
            }
        }
    };
    if n_workers <= 1 {
        run_rows(0, t);
    } else {
        let per = t.div_ceil(n_workers);
        par_for(t.div_ceil(per), |wi| {
            let t0 = wi * per;
            run_rows(t0, (t0 + per).min(t));
        });
    }
}

fn messages_fwd(
    states: &[f64],
    query: &[f32],
    s_len: usize,
    t_len: usize,
    h: usize,
) -> ([Vec<f64>; N_CTRL], Vec<f64>) {
    let inv_sqrt_h = 1.0 / (h as f64).sqrt();
    let mut weights = vec![0.0f64; N_CTRL * t_len * s_len];
    let mut msgs: [Vec<f64>; N_CTRL] = std::array::from_fn(|_| vec![0.0f64; t_len * h]);
    let w_ptr = weights.as_mut_ptr() as usize;
    let m_ptrs: [usize; N_CTRL] = std::array::from_fn(|c| msgs[c].as_mut_ptr() as usize);
    let n_workers = parallel_workers(N_CTRL * t_len * s_len * h, t_len, 131_072);
    let run_toks = |t0: usize, t1: usize| {
        let mut scores = vec![0.0f64; s_len];
        for c in 0..N_CTRL {
            let q_row = &query[c * h..(c + 1) * h];
            for tok in t0..t1 {
                for s in 0..s_len {
                    let st_off = (s * t_len + tok) * h;
                    scores[s] = dot_f64_f32(&states[st_off..st_off + h], q_row) * inv_sqrt_h;
                }
                let w_off = (c * t_len + tok) * s_len;
                let w_row = unsafe {
                    std::slice::from_raw_parts_mut((w_ptr as *mut f64).add(w_off), s_len)
                };
                let _ = softmax_logsumexp_row(&scores, w_row);
                let m_row = unsafe {
                    std::slice::from_raw_parts_mut((m_ptrs[c] as *mut f64).add(tok * h), h)
                };
                for s in 0..s_len {
                    let st_off = (s * t_len + tok) * h;
                    axpy_f64_f64(m_row, &states[st_off..st_off + h], w_row[s]);
                }
            }
        }
    };
    if n_workers <= 1 {
        run_toks(0, t_len);
    } else {
        let per = t_len.div_ceil(n_workers);
        par_for(t_len.div_ceil(per), |wi| {
            let t0 = wi * per;
            run_toks(t0, (t0 + per).min(t_len));
        });
    }
    (msgs, weights)
}

#[allow(clippy::too_many_arguments)]
fn messages_bwd(
    d_msgs: &[Vec<f64>; N_CTRL],
    states: &[f64],
    weights: &[f64],
    query: &[f32],
    s_len: usize,
    t_len: usize,
    h: usize,
    d_states: &mut [f64],
    d_query: &mut [f64],
) {
    let inv_sqrt_h = 1.0 / (h as f64).sqrt();
    let n_workers = parallel_workers(N_CTRL * t_len * s_len * h, t_len, 131_072);
    if n_workers <= 1 {
        let mut dw = vec![0.0f64; s_len];
        for c in 0..N_CTRL {
            let q_row = &query[c * h..(c + 1) * h];
            let dq_row = &mut d_query[c * h..(c + 1) * h];
            for tok in 0..t_len {
                let dm_row = &d_msgs[c][tok * h..(tok + 1) * h];
                let w_off = (c * t_len + tok) * s_len;
                let w_row = &weights[w_off..w_off + s_len];
                let mut dot_wdw = 0.0f64;
                for s in 0..s_len {
                    let st_off = (s * t_len + tok) * h;
                    let st_row = &states[st_off..st_off + h];
                    let mut d_ws = 0.0f64;
                    for d in 0..h {
                        d_ws += dm_row[d] * st_row[d];
                    }
                    dw[s] = d_ws;
                    dot_wdw += w_row[s] * d_ws;
                    axpy_f64_f64(&mut d_states[st_off..st_off + h], dm_row, w_row[s]);
                }
                for s in 0..s_len {
                    let d_score = w_row[s] * (dw[s] - dot_wdw) * inv_sqrt_h;
                    if d_score != 0.0 {
                        let st_off = (s * t_len + tok) * h;
                        axpy_f64_f64(dq_row, &states[st_off..st_off + h], d_score);
                        axpy_f64_f32(&mut d_states[st_off..st_off + h], q_row, d_score);
                    }
                }
            }
        }
        return;
    }
    let per = t_len.div_ceil(n_workers);
    let n_chunks = t_len.div_ceil(per);
    let ds_ptr = d_states.as_mut_ptr() as usize;
    let mut dq_parts: Vec<Vec<f64>> = (0..n_chunks).map(|_| vec![0.0f64; N_CTRL * h]).collect();
    let dq_ptrs: Vec<usize> = dq_parts.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    par_for(n_chunks, |wi| {
        let t0 = wi * per;
        let t1 = (t0 + per).min(t_len);
        let mut dw = vec![0.0f64; s_len];
        let dq_local =
            unsafe { std::slice::from_raw_parts_mut(dq_ptrs[wi] as *mut f64, N_CTRL * h) };
        for c in 0..N_CTRL {
            let q_row = &query[c * h..(c + 1) * h];
            let dq_row = &mut dq_local[c * h..(c + 1) * h];
            for tok in t0..t1 {
                let dm_row = &d_msgs[c][tok * h..(tok + 1) * h];
                let w_off = (c * t_len + tok) * s_len;
                let w_row = &weights[w_off..w_off + s_len];
                let mut dot_wdw = 0.0f64;
                for s in 0..s_len {
                    let st_off = (s * t_len + tok) * h;
                    let st_row = &states[st_off..st_off + h];
                    let mut d_ws = 0.0f64;
                    for d in 0..h {
                        d_ws += dm_row[d] * st_row[d];
                    }
                    dw[s] = d_ws;
                    dot_wdw += w_row[s] * d_ws;
                    let dst_s = unsafe {
                        std::slice::from_raw_parts_mut((ds_ptr as *mut f64).add(st_off), h)
                    };
                    axpy_f64_f64(dst_s, dm_row, w_row[s]);
                }
                for s in 0..s_len {
                    let d_score = w_row[s] * (dw[s] - dot_wdw) * inv_sqrt_h;
                    if d_score != 0.0 {
                        let st_off = (s * t_len + tok) * h;
                        axpy_f64_f64(dq_row, &states[st_off..st_off + h], d_score);
                        let dst_s = unsafe {
                            std::slice::from_raw_parts_mut((ds_ptr as *mut f64).add(st_off), h)
                        };
                        axpy_f64_f32(dst_s, q_row, d_score);
                    }
                }
            }
        }
    });
    for part in &dq_parts {
        axpy_f64_f64(d_query, part, 1.0);
    }
}

struct CtrlSiteCache {
    x: Vec<f64>,
    m: Vec<f64>,
    cat: Vec<f64>,
    z: Vec<f64>,
    gain_act: Vec<f64>,
    forget_act: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn control_fwd(
    x: &[f64],
    m: &[f64],
    down: &[f32],
    gain: &[f32],
    forget: &[f32],
    t_len: usize,
    h: usize,
    r: usize,
    backend: GlimmerBackend<'_>,
) -> Result<(Vec<f64>, CtrlSiteCache)> {
    let nx = rms_norm_forward(x, None, CTRL_RMS_EPS, t_len, h);
    let nm = rms_norm_forward(m, None, CTRL_RMS_EPS, t_len, h);
    let mut cat = vec![0.0f64; t_len * 2 * h];
    for tok in 0..t_len {
        cat[tok * 2 * h..tok * 2 * h + h].copy_from_slice(&nx[tok * h..(tok + 1) * h]);
        cat[tok * 2 * h + h..(tok + 1) * 2 * h].copy_from_slice(&nm[tok * h..(tok + 1) * h]);
    }
    let (z, g_lin, f_lin) = match backend {
        GlimmerBackend::Vulkan(vk) => vk.loop_ctrl_fwd_mm(&cat, down, gain, forget, t_len, h, r)?,
        _ => {
            let z = matmul_f64_f32_t(&cat, down, t_len, r, 2 * h);
            let g_lin = matmul_f64_f32_t(&z, gain, t_len, h, r);
            let f_lin = matmul_f64_f32_t(&z, forget, t_len, h, r);
            (z, g_lin, f_lin)
        }
    };
    let n_el = t_len * h;
    let mut gain_act = vec![0.0f64; n_el];
    let mut forget_act = vec![0.0f64; n_el];
    let mut out = vec![0.0f64; n_el];
    let ga_ptr = gain_act.as_mut_ptr() as usize;
    let fa_ptr = forget_act.as_mut_ptr() as usize;
    let out_ptr = out.as_mut_ptr() as usize;
    par_index_range(n_el, 32_768, |i0, i1| unsafe {
        let gap = ga_ptr as *mut f64;
        let fap = fa_ptr as *mut f64;
        let op = out_ptr as *mut f64;
        for i in i0..i1 {
            let ga = g_lin[i].tanh();
            let fa = f_lin[i].tanh();
            *gap.add(i) = ga;
            *fap.add(i) = fa;
            let kept = x[i] + (-fa * x[i]);
            *op.add(i) = kept + ga * m[i];
        }
    });
    Ok((
        out,
        CtrlSiteCache {
            x: x.to_vec(),
            m: m.to_vec(),
            cat,
            z,
            gain_act,
            forget_act,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn control_bwd(
    d_out: &[f64],
    cache: &CtrlSiteCache,
    down: &[f32],
    gain: &[f32],
    forget: &[f32],
    t_len: usize,
    h: usize,
    r: usize,
    g_down: &mut [f64],
    g_gain: &mut [f64],
    g_forget: &mut [f64],
    backend: GlimmerBackend<'_>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n_el = t_len * h;
    let mut d_x = vec![0.0f64; n_el];
    let mut d_m = vec![0.0f64; n_el];
    let mut d_g_lin = vec![0.0f64; n_el];
    let mut d_f_lin = vec![0.0f64; n_el];
    let dx_ptr = d_x.as_mut_ptr() as usize;
    let dm_ptr = d_m.as_mut_ptr() as usize;
    let dg_ptr = d_g_lin.as_mut_ptr() as usize;
    let df_ptr = d_f_lin.as_mut_ptr() as usize;
    par_index_range(n_el, 32_768, |i0, i1| unsafe {
        let dxp = dx_ptr as *mut f64;
        let dmp = dm_ptr as *mut f64;
        let dgp = dg_ptr as *mut f64;
        let dfp = df_ptr as *mut f64;
        for i in i0..i1 {
            let doi = d_out[i];
            let ga = cache.gain_act[i];
            let fa = cache.forget_act[i];
            *dxp.add(i) = doi * (1.0 - fa);
            *dmp.add(i) = doi * ga;
            *dgp.add(i) = (doi * cache.m[i]) * (1.0 - ga * ga);
            *dfp.add(i) = (-doi * cache.x[i]) * (1.0 - fa * fa);
        }
    });

    let d_cat = match backend {
        GlimmerBackend::Vulkan(vk) => vk.loop_ctrl_bwd_mm(
            &d_g_lin,
            &d_f_lin,
            &cache.z,
            &cache.cat,
            down,
            gain,
            forget,
            t_len,
            h,
            r,
            g_down,
            g_gain,
            g_forget,
        )?,
        _ => {
            accum_at_b_f64(&d_g_lin, &cache.z, t_len, h, r, g_gain);
            accum_at_b_f64(&d_f_lin, &cache.z, t_len, h, r, g_forget);

            let mut d_z = vec![0.0f64; t_len * r];
            accum_matmul_f64_f32(&d_g_lin, gain, t_len, h, r, &mut d_z);
            accum_matmul_f64_f32(&d_f_lin, forget, t_len, h, r, &mut d_z);

            accum_at_b_f64(&d_z, &cache.cat, t_len, r, 2 * h, g_down);

            let mut d_cat = vec![0.0f64; t_len * 2 * h];
            accum_matmul_f64_f32(&d_z, down, t_len, r, 2 * h, &mut d_cat);
            d_cat
        }
    };

    let mut d_nx = vec![0.0f64; n_el];
    let mut d_nm = vec![0.0f64; n_el];
    for tok in 0..t_len {
        d_nx[tok * h..(tok + 1) * h].copy_from_slice(&d_cat[tok * 2 * h..tok * 2 * h + h]);
        d_nm[tok * h..(tok + 1) * h].copy_from_slice(&d_cat[tok * 2 * h + h..(tok + 1) * 2 * h]);
    }
    rms_norm_backward(&cache.x, None, CTRL_RMS_EPS, t_len, h, &d_nx, &mut d_x);
    rms_norm_backward(&cache.m, None, CTRL_RMS_EPS, t_len, h, &d_nm, &mut d_m);
    Ok((d_x, d_m))
}

struct LoopLayerVisitCache {
    base: LayerCache,
    ctrl: Option<ControlledVisitCache>,
}

struct ControlledVisitCache {
    msg_weights: Vec<f64>,
    c_q: CtrlSiteCache,
    c_k: CtrlSiteCache,
    c_v: CtrlSiteCache,
    c_ffn: CtrlSiteCache,
    xq: Vec<f64>,
    xk: Vec<f64>,
    xv: Vec<f64>,
    nq: Vec<f64>,
    nk: Vec<f64>,
    nv: Vec<f64>,
    f_in: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn forward_loop_layer_inner(
    cfg: &GlimmerConfig,
    layer: &GlimmerLayer,
    l: usize,
    t: usize,
    x: &[f64],
    ctrl_and_states: Option<(&GlimmerLayerCtrl, &[f64], usize, usize)>, // (lc, states, s_len, rank)
    backend: GlimmerBackend<'_>,
) -> Result<(Vec<f64>, LoopLayerVisitCache)> {
    let Some((lc_ctrl, states, s_len, rank)) = ctrl_and_states else {
        let (out, base) = forward_layer_inner(cfg, layer, l, t, x, None, None, backend)?;
        return Ok((out, LoopLayerVisitCache { base, ctrl: None }));
    };

    let h = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let inter = cfg.intermediate_size;
    let g_size = cfg.kv_group_size();
    let attn_scale = 1.0 / (hd as f64).sqrt();

    let inp_sa = x.to_vec();
    let (msgs, msg_weights) = messages_fwd(states, &lc_ctrl.query, s_len, t, h);
    let (xq, c_q) = control_fwd(
        &inp_sa,
        &msgs[0],
        &lc_ctrl.down[0],
        &lc_ctrl.gain[0],
        &lc_ctrl.forget[0],
        t,
        h,
        rank,
        backend,
    )?;
    let (xk, c_k) = control_fwd(
        &inp_sa,
        &msgs[1],
        &lc_ctrl.down[1],
        &lc_ctrl.gain[1],
        &lc_ctrl.forget[1],
        t,
        h,
        rank,
        backend,
    )?;
    let (xv, c_v) = control_fwd(
        &inp_sa,
        &msgs[2],
        &lc_ctrl.down[2],
        &lc_ctrl.gain[2],
        &lc_ctrl.forget[2],
        t,
        h,
        rank,
        backend,
    )?;

    let nq = rms_norm_forward(&xq, Some(&layer.input_norm), cfg.rms_norm_eps, t, h);
    let nk = rms_norm_forward(&xk, Some(&layer.input_norm), cfg.rms_norm_eps, t, h);
    let nv = rms_norm_forward(&xv, Some(&layer.input_norm), cfg.rms_norm_eps, t, h);
    let attn_inp = rms_norm_forward(&inp_sa, Some(&layer.input_norm), cfg.rms_norm_eps, t, h);

    let q = layer.q_proj.matmul_t_on(&nq, t, backend)?;
    let k = layer.k_proj.matmul_t_on(&nk, t, backend)?;
    let v = layer.v_proj.matmul_t_on(&nv, t, backend)?;
    let gate_pre = layer.gate_proj.matmul_t_on(&attn_inp, t, backend)?;

    let mut qr = rms_norm_forward(&q, None, cfg.rms_norm_eps, t * n_heads, hd);
    for s in &mut qr {
        *s *= cfg.qk_scale_factor;
    }
    let mut kr = rms_norm_forward(&k, None, cfg.rms_norm_eps, t * n_kv, hd);
    if let Some(theta) = cfg.rope_theta(l) {
        apply_rotate_half_rope(&mut qr, t, n_heads, hd, theta, false);
        apply_rotate_half_rope(&mut kr, t, n_kv, hd, theta, false);
    }

    let window = if cfg.is_sliding(l) {
        Some(cfg.sliding_window)
    } else {
        None
    };
    let (attn_out, attn_lse) = match backend {
        GlimmerBackend::Vulkan(vk) if hd <= 512 => {
            let item = VkAttnItem {
                prefix_len: 0,
                block_len: t,
                k_all: &kr,
                v_all: &v,
            };
            let (ao, lse) =
                vk.attn_fwd(&qr, &[item], n_heads, n_kv, hd, false, window, attn_scale)?;
            (ao, Some(lse))
        }
        _ => {
            let mut attn_out = vec![0.0f64; t * qd];
            let attn_out_ptr = attn_out.as_mut_ptr() as usize;
            par_for(n_heads, |qh| {
                let kvh = qh / g_size;
                let mut probs = vec![0.0f64; t];
                for i in 0..t {
                    let s_start = window.map(|w| i.saturating_sub(w - 1)).unwrap_or(0);
                    let len = i - s_start + 1;
                    let mut max_s = f64::NEG_INFINITY;
                    let q_off = i * qd + qh * hd;
                    for (idx, j) in (s_start..=i).enumerate() {
                        let k_off = j * kvd + kvh * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += qr[q_off + d] * kr[k_off + d];
                        }
                        let s = dot * attn_scale;
                        probs[idx] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for p in &mut probs[..len] {
                        *p = (*p - max_s).exp();
                        sum_e += *p;
                    }
                    let inv_e = 1.0 / sum_e;
                    let out_off = i * qd + qh * hd;
                    let out_ptr = unsafe { (attn_out_ptr as *mut f64).add(out_off) };
                    for (idx, j) in (s_start..=i).enumerate() {
                        let w = probs[idx] * inv_e;
                        let v_off = j * kvd + kvh * hd;
                        for d in 0..hd {
                            unsafe {
                                *out_ptr.add(d) += w * v[v_off + d];
                            }
                        }
                    }
                }
            });
            (attn_out, None)
        }
    };

    let mut gate = vec![0.0f64; t * qd];
    let mut gated = vec![0.0f64; t * qd];
    let gate_ptr = gate.as_mut_ptr() as usize;
    let gated_ptr = gated.as_mut_ptr() as usize;
    par_index_range(t * qd, 32_768, |i0, i1| unsafe {
        let gp = gate_ptr as *mut f64;
        let gdp = gated_ptr as *mut f64;
        for idx in i0..i1 {
            let g = sigmoid(gate_pre[idx]);
            *gp.add(idx) = g;
            *gdp.add(idx) = attn_out[idx] * g;
        }
    });
    let ao = layer.o_proj.matmul_t_on(&gated, t, backend)?;
    let ao_norm = rms_norm_forward(&ao, Some(&layer.post_attn_norm), cfg.post_norm_eps, t, h);
    let ffn_inp: Vec<f64> = (0..t * h).map(|idx| inp_sa[idx] + ao_norm[idx]).collect();

    let (f_in, c_ffn) = control_fwd(
        &ffn_inp,
        &msgs[3],
        &lc_ctrl.down[3],
        &lc_ctrl.gain[3],
        &lc_ctrl.forget[3],
        t,
        h,
        rank,
        backend,
    )?;
    let fn_in = rms_norm_forward(&f_in, Some(&layer.pre_ffn_norm), cfg.rms_norm_eps, t, h);
    let (fg, fu) = match backend {
        GlimmerBackend::Vulkan(vk) => {
            let mut outs = vk.matmul_t_multi(
                &fn_in,
                &[
                    (&layer.ff_gate_proj.data, inter),
                    (&layer.ff_up_proj.data, inter),
                ],
                t,
                h,
            )?;
            let fu = outs.pop().unwrap();
            let fg = outs.pop().unwrap();
            (fg, fu)
        }
        _ => (
            layer.ff_gate_proj.matmul_t_on(&fn_in, t, backend)?,
            layer.ff_up_proj.matmul_t_on(&fn_in, t, backend)?,
        ),
    };
    let mut fm = vec![0.0f64; t * inter];
    let fm_ptr = fm.as_mut_ptr() as usize;
    par_index_range(t * inter, 32_768, |i0, i1| unsafe {
        let fp = fm_ptr as *mut f64;
        for idx in i0..i1 {
            *fp.add(idx) = fg[idx] * sigmoid(fg[idx]) * fu[idx];
        }
    });
    let fo = layer.ff_down_proj.matmul_t_on(&fm, t, backend)?;
    let fo_norm = rms_norm_forward(&fo, Some(&layer.post_ffn_norm), cfg.post_norm_eps, t, h);
    let out: Vec<f64> = (0..t * h).map(|idx| ffn_inp[idx] + fo_norm[idx]).collect();

    Ok((
        out,
        LoopLayerVisitCache {
            base: LayerCache {
                inp_sa,
                attn_inp,
                q,
                k,
                qr,
                kr,
                v,
                attn_out,
                attn_lse,
                gate,
                gated,
                ao,
                ffn_inp,
                fn_in,
                fg,
                fu,
                fm,
                fo,
            },
            ctrl: Some(ControlledVisitCache {
                msg_weights,
                c_q,
                c_k,
                c_v,
                c_ffn,
                xq,
                xk,
                xv,
                nq,
                nk,
                nv,
                f_in,
            }),
        },
    ))
}

struct LayerLocalGrads {
    d_x_in: Option<Vec<f64>>,
    d_fo: Vec<f64>,
    d_fg: Vec<f64>,
    d_fu: Vec<f64>,
    d_ao: Vec<f64>,
    d_q: Vec<f64>,
    d_k: Vec<f64>,
    d_v: Vec<f64>,
    d_gate_pre: Vec<f64>,
}

/// Propagate `d_out [T, H]` backward through one layer visit `(layer, vc)`.
/// When `ctrl_ctx` is `Some`, also accumulates gradients into `d_states` and `g_ctrl`!
#[allow(clippy::too_many_arguments)]
fn backward_loop_layer_visit(
    cfg: &GlimmerConfig,
    layer: &GlimmerLayer,
    l: usize,
    t: usize,
    vc: &LoopLayerVisitCache,
    d_out: &[f64],
    need_dx_in: bool,
    need_o_grad: bool,
    need_pre_o_grads: bool,
    mut ctrl_ctx: Option<(
        &GlimmerLayerCtrl,
        &[f64],
        usize,
        usize,
        &mut [f64],
        &mut GlimmerLayerCtrlGrads,
    )>,
    backend: GlimmerBackend<'_>,
) -> Result<LayerLocalGrads> {
    let h = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let inter = cfg.intermediate_size;
    let g_size = cfg.kv_group_size();
    let attn_scale = 1.0 / (hd as f64).sqrt();
    let lc = &vc.base;
    let has_ctrl = vc.ctrl.is_some() && ctrl_ctx.is_some();

    let mut d_fo = vec![0.0f64; t * h];
    rms_norm_backward(
        &lc.fo,
        Some(&layer.post_ffn_norm),
        cfg.post_norm_eps,
        t,
        h,
        d_out,
        &mut d_fo,
    );
    let mut d_ffn_inp = d_out.to_vec();
    let mut d_fm = vec![0.0f64; t * inter];
    layer.ff_down_proj.matmul_add_dx_on(&d_fo, t, &mut d_fm, backend)?;

    let mut d_fg = vec![0.0f64; t * inter];
    let mut d_fu = vec![0.0f64; t * inter];
    let dfg_ptr = d_fg.as_mut_ptr() as usize;
    let dfu_ptr = d_fu.as_mut_ptr() as usize;
    par_index_range(t * inter, 32_768, |i0, i1| unsafe {
        let fg_p = dfg_ptr as *mut f64;
        let fu_p = dfu_ptr as *mut f64;
        for idx_e in i0..i1 {
            let s = sigmoid(lc.fg[idx_e]);
            let silu_g = lc.fg[idx_e] * s;
            let d_silu = s * (1.0 + lc.fg[idx_e] * (1.0 - s));
            *fu_p.add(idx_e) = d_fm[idx_e] * silu_g;
            *fg_p.add(idx_e) = d_fm[idx_e] * lc.fu[idx_e] * d_silu;
        }
    });
    drop(d_fm);

    let need_fn_in_dx = need_dx_in || need_o_grad || need_pre_o_grads || has_ctrl;
    if !need_fn_in_dx {
        return Ok(LayerLocalGrads {
            d_x_in: None,
            d_fo,
            d_fg,
            d_fu,
            d_ao: Vec::new(),
            d_q: Vec::new(),
            d_k: Vec::new(),
            d_v: Vec::new(),
            d_gate_pre: Vec::new(),
        });
    }

    let mut d_fn_in = vec![0.0f64; t * h];
    match backend {
        GlimmerBackend::Vulkan(vk) => {
            vk.matmul_add_dx_multi(
                &[
                    (&d_fg, &layer.ff_gate_proj.data, inter),
                    (&d_fu, &layer.ff_up_proj.data, inter),
                ],
                t,
                h,
                &mut d_fn_in,
                false,
            )?;
        }
        _ => {
            layer.ff_gate_proj.matmul_add_dx_on(&d_fg, t, &mut d_fn_in, backend)?;
            layer.ff_up_proj.matmul_add_dx_on(&d_fu, t, &mut d_fn_in, backend)?;
        }
    }

    let mut d_msg3_opt: Option<Vec<f64>> = None;
    if let (Some(cv), Some((lc_ctrl, _, _, rank, _, ref mut g_ctrl))) =
        (vc.ctrl.as_ref(), ctrl_ctx.as_mut())
    {
        let mut d_f_in = vec![0.0f64; t * h];
        rms_norm_backward(
            &cv.f_in,
            Some(&layer.pre_ffn_norm),
            cfg.rms_norm_eps,
            t,
            h,
            &d_fn_in,
            &mut d_f_in,
        );
        let (d_ffn_from_ctrl, d_m3) = control_bwd(
            &d_f_in,
            &cv.c_ffn,
            &lc_ctrl.down[3],
            &lc_ctrl.gain[3],
            &lc_ctrl.forget[3],
            t,
            h,
            *rank,
            &mut g_ctrl.down[3],
            &mut g_ctrl.gain[3],
            &mut g_ctrl.forget[3],
            backend,
        )?;
        axpy_f64_f64(&mut d_ffn_inp, &d_ffn_from_ctrl, 1.0);
        d_msg3_opt = Some(d_m3);
    } else {
        let f_in_ref = vc.ctrl.as_ref().map_or(lc.ffn_inp.as_slice(), |cv| cv.f_in.as_slice());
        rms_norm_backward(
            f_in_ref,
            Some(&layer.pre_ffn_norm),
            cfg.rms_norm_eps,
            t,
            h,
            &d_fn_in,
            &mut d_ffn_inp,
        );
    }
    drop(d_fn_in);

    let mut d_ao = vec![0.0f64; t * h];
    rms_norm_backward(
        &lc.ao,
        Some(&layer.post_attn_norm),
        cfg.post_norm_eps,
        t,
        h,
        &d_ffn_inp,
        &mut d_ao,
    );

    if !(need_dx_in || need_pre_o_grads || has_ctrl) {
        return Ok(LayerLocalGrads {
            d_x_in: None,
            d_fo,
            d_fg,
            d_fu,
            d_ao,
            d_q: Vec::new(),
            d_k: Vec::new(),
            d_v: Vec::new(),
            d_gate_pre: Vec::new(),
        });
    }

    let mut d_x_in = d_ffn_inp;
    let mut d_gated = vec![0.0f64; t * qd];
    layer.o_proj.matmul_add_dx_on(&d_ao, t, &mut d_gated, backend)?;

    let mut d_attn_out = vec![0.0f64; t * qd];
    let mut d_gate_pre = vec![0.0f64; t * qd];
    let dao_ptr = d_attn_out.as_mut_ptr() as usize;
    let dgp_ptr = d_gate_pre.as_mut_ptr() as usize;
    par_index_range(t * qd, 32_768, |i0, i1| unsafe {
        let aop = dao_ptr as *mut f64;
        let gpp = dgp_ptr as *mut f64;
        for idx_e in i0..i1 {
            let g = lc.gate[idx_e];
            *aop.add(idx_e) = d_gated[idx_e] * g;
            *gpp.add(idx_e) = d_gated[idx_e] * lc.attn_out[idx_e] * g * (1.0 - g);
        }
    });
    drop(d_gated);

    let window = if cfg.is_sliding(l) {
        Some(cfg.sliding_window)
    } else {
        None
    };
    let (d_qr, d_kr, d_v) = match (backend, lc.attn_lse.as_deref()) {
        (GlimmerBackend::Vulkan(vk), Some(lse)) if hd <= 512 => {
            let item = VkAttnItem {
                prefix_len: 0,
                block_len: t,
                k_all: &lc.kr,
                v_all: &lc.v,
            };
            vk.attn_bwd(
                &lc.qr,
                &lc.attn_out,
                &d_attn_out,
                lse,
                &[item],
                n_heads,
                n_kv,
                hd,
                false,
                window,
                attn_scale,
            )?
        }
        _ => cpu_attn_bwd(
            &lc.qr,
            &lc.kr,
            &lc.v,
            &d_attn_out,
            t,
            n_heads,
            n_kv,
            hd,
            g_size,
            window,
            attn_scale,
        ),
    };
    drop(d_attn_out);

    let (mut d_qn, mut d_kn) = (d_qr, d_kr);
    if let Some(theta) = cfg.rope_theta(l) {
        apply_rotate_half_rope(&mut d_qn, t, n_heads, hd, theta, true);
        apply_rotate_half_rope(&mut d_kn, t, n_kv, hd, theta, true);
    }
    for s in &mut d_qn {
        *s *= cfg.qk_scale_factor;
    }
    let mut d_q = vec![0.0f64; t * qd];
    let mut d_k = vec![0.0f64; t * kvd];
    rms_norm_backward(&lc.q, None, cfg.rms_norm_eps, t * n_heads, hd, &d_qn, &mut d_q);
    rms_norm_backward(&lc.k, None, cfg.rms_norm_eps, t * n_kv, hd, &d_kn, &mut d_k);

    if let (Some(cv), Some((lc_ctrl, states, s_len, rank, d_states, g_ctrl))) =
        (vc.ctrl.as_ref(), ctrl_ctx)
    {
        let mut d_nq = vec![0.0f64; t * h];
        let mut d_nk = vec![0.0f64; t * h];
        let mut d_nv = vec![0.0f64; t * h];
        let mut d_attn_inp = vec![0.0f64; t * h];
        layer.q_proj.matmul_add_dx_on(&d_q, t, &mut d_nq, backend)?;
        layer.k_proj.matmul_add_dx_on(&d_k, t, &mut d_nk, backend)?;
        layer.v_proj.matmul_add_dx_on(&d_v, t, &mut d_nv, backend)?;
        layer.gate_proj.matmul_add_dx_on(&d_gate_pre, t, &mut d_attn_inp, backend)?;

        let mut d_xq = vec![0.0f64; t * h];
        let mut d_xk = vec![0.0f64; t * h];
        let mut d_xv = vec![0.0f64; t * h];
        rms_norm_backward(&cv.xq, Some(&layer.input_norm), cfg.rms_norm_eps, t, h, &d_nq, &mut d_xq);
        rms_norm_backward(&cv.xk, Some(&layer.input_norm), cfg.rms_norm_eps, t, h, &d_nk, &mut d_xk);
        rms_norm_backward(&cv.xv, Some(&layer.input_norm), cfg.rms_norm_eps, t, h, &d_nv, &mut d_xv);
        rms_norm_backward(
            &lc.inp_sa,
            Some(&layer.input_norm),
            cfg.rms_norm_eps,
            t,
            h,
            &d_attn_inp,
            &mut d_x_in,
        );

        let (dx_q, d_m0) = control_bwd(
            &d_xq,
            &cv.c_q,
            &lc_ctrl.down[0],
            &lc_ctrl.gain[0],
            &lc_ctrl.forget[0],
            t,
            h,
            rank,
            &mut g_ctrl.down[0],
            &mut g_ctrl.gain[0],
            &mut g_ctrl.forget[0],
            backend,
        )?;
        let (dx_k, d_m1) = control_bwd(
            &d_xk,
            &cv.c_k,
            &lc_ctrl.down[1],
            &lc_ctrl.gain[1],
            &lc_ctrl.forget[1],
            t,
            h,
            rank,
            &mut g_ctrl.down[1],
            &mut g_ctrl.gain[1],
            &mut g_ctrl.forget[1],
            backend,
        )?;
        let (dx_v, d_m2) = control_bwd(
            &d_xv,
            &cv.c_v,
            &lc_ctrl.down[2],
            &lc_ctrl.gain[2],
            &lc_ctrl.forget[2],
            t,
            h,
            rank,
            &mut g_ctrl.down[2],
            &mut g_ctrl.gain[2],
            &mut g_ctrl.forget[2],
            backend,
        )?;
        axpy_f64_f64(&mut d_x_in, &dx_q, 1.0);
        axpy_f64_f64(&mut d_x_in, &dx_k, 1.0);
        axpy_f64_f64(&mut d_x_in, &dx_v, 1.0);

        let d_m3 = d_msg3_opt.unwrap();
        messages_bwd(
            &[d_m0, d_m1, d_m2, d_m3],
            states,
            &cv.msg_weights,
            &lc_ctrl.query,
            s_len,
            t,
            h,
            d_states,
            &mut g_ctrl.query,
        );
    } else if need_dx_in {
        let mut d_attn_inp = vec![0.0f64; t * h];
        if let Some(cv) = vc.ctrl.as_ref() {
            // Sweep-2 recompute on a controlled visit doesn't need d_x_in, handled here for completeness.
            let mut d_nq = vec![0.0f64; t * h];
            let mut d_nk = vec![0.0f64; t * h];
            let mut d_nv = vec![0.0f64; t * h];
            layer.q_proj.matmul_add_dx_on(&d_q, t, &mut d_nq, backend)?;
            layer.k_proj.matmul_add_dx_on(&d_k, t, &mut d_nk, backend)?;
            layer.v_proj.matmul_add_dx_on(&d_v, t, &mut d_nv, backend)?;
            layer.gate_proj.matmul_add_dx_on(&d_gate_pre, t, &mut d_attn_inp, backend)?;
            rms_norm_backward(&cv.xq, Some(&layer.input_norm), cfg.rms_norm_eps, t, h, &d_nq, &mut d_x_in);
            rms_norm_backward(&cv.xk, Some(&layer.input_norm), cfg.rms_norm_eps, t, h, &d_nk, &mut d_x_in);
            rms_norm_backward(&cv.xv, Some(&layer.input_norm), cfg.rms_norm_eps, t, h, &d_nv, &mut d_x_in);
            rms_norm_backward(&lc.inp_sa, Some(&layer.input_norm), cfg.rms_norm_eps, t, h, &d_attn_inp, &mut d_x_in);
        } else {
            match backend {
                GlimmerBackend::Vulkan(vk) => {
                    vk.matmul_add_dx_multi(
                        &[
                            (&d_q, &layer.q_proj.data, qd),
                            (&d_k, &layer.k_proj.data, kvd),
                            (&d_v, &layer.v_proj.data, kvd),
                            (&d_gate_pre, &layer.gate_proj.data, qd),
                        ],
                        t,
                        h,
                        &mut d_attn_inp,
                        false,
                    )?;
                }
                _ => {
                    layer.q_proj.matmul_add_dx_on(&d_q, t, &mut d_attn_inp, backend)?;
                    layer.k_proj.matmul_add_dx_on(&d_k, t, &mut d_attn_inp, backend)?;
                    layer.v_proj.matmul_add_dx_on(&d_v, t, &mut d_attn_inp, backend)?;
                    layer.gate_proj.matmul_add_dx_on(&d_gate_pre, t, &mut d_attn_inp, backend)?;
                }
            }
            rms_norm_backward(
                &lc.inp_sa,
                Some(&layer.input_norm),
                cfg.rms_norm_eps,
                t,
                h,
                &d_attn_inp,
                &mut d_x_in,
            );
        }
    }

    Ok(LayerLocalGrads {
        d_x_in: need_dx_in.then_some(d_x_in),
        d_fo,
        d_fg,
        d_fu,
        d_ao,
        d_q,
        d_k,
        d_v,
        d_gate_pre,
    })
}

/// Apply one layer's AdaFactor + Split-FP32 updates across `items` (`1..=3*K` visits) in place.
#[allow(clippy::too_many_arguments)]
fn apply_layer_adafactor_updates(
    layer: &mut GlimmerLayer,
    lopt: &mut crate::glimmer::unfrozen::LayerAdaFactorState,
    vcs: &[LoopLayerVisitCache],
    grads: &[LayerLocalGrads],
    visit_t: &[usize],
    opt_run_id: u64,
    total_v_elems: usize,
    lr: f64,
    beta2: f64,
    eps1: f64,
    clip_th: f64,
    wd: f64,
    step: usize,
    seed: u64,
    use_master_lo: bool,
    mut disk_lo: Option<&mut DiskMasterLo>,
    backend: GlimmerBackend<'_>,
    cpu_dw_scratch: &mut Vec<f32>,
) -> Result<(f64, f64, usize)> {
    if lr == 0.0 {
        return Ok((0.0, 0.0, 0));
    }
    let n_vis = vcs.len();
    let mut sum_grms = 0.0f64;
    let mut sum_clip = 0.0f64;
    let mut n_upd = 0usize;

    if let Some(st) = lopt.ff_down.as_mut() {
        let items: Vec<(&[f64], &[f64], usize)> = (0..n_vis)
            .map(|vi| (grads[vi].d_fo.as_slice(), vcs[vi].base.fm.as_slice(), visit_t[vi]))
            .collect();
        let (g, _, c) = gpu_or_cpu_accum_dw_and_step_with_disk(
            backend,
            &items,
            &mut layer.ff_down_proj,
            st,
            opt_run_id,
            total_v_elems,
            lr,
            beta2,
            eps1,
            clip_th,
            wd,
            step,
            seed,
            use_master_lo,
            disk_lo.as_deref_mut(),
            cpu_dw_scratch,
        )?;
        sum_grms += g;
        sum_clip += c;
        n_upd += 1;
    }
    if let Some(st) = lopt.ff_gate.as_mut() {
        let items: Vec<(&[f64], &[f64], usize)> = (0..n_vis)
            .map(|vi| (grads[vi].d_fg.as_slice(), vcs[vi].base.fn_in.as_slice(), visit_t[vi]))
            .collect();
        let (g, _, c) = gpu_or_cpu_accum_dw_and_step_with_disk(
            backend,
            &items,
            &mut layer.ff_gate_proj,
            st,
            opt_run_id,
            total_v_elems,
            lr,
            beta2,
            eps1,
            clip_th,
            wd,
            step,
            seed,
            use_master_lo,
            disk_lo.as_deref_mut(),
            cpu_dw_scratch,
        )?;
        sum_grms += g;
        sum_clip += c;
        n_upd += 1;
    }
    if let Some(st) = lopt.ff_up.as_mut() {
        let items: Vec<(&[f64], &[f64], usize)> = (0..n_vis)
            .map(|vi| (grads[vi].d_fu.as_slice(), vcs[vi].base.fn_in.as_slice(), visit_t[vi]))
            .collect();
        let (g, _, c) = gpu_or_cpu_accum_dw_and_step_with_disk(
            backend,
            &items,
            &mut layer.ff_up_proj,
            st,
            opt_run_id,
            total_v_elems,
            lr,
            beta2,
            eps1,
            clip_th,
            wd,
            step,
            seed,
            use_master_lo,
            disk_lo.as_deref_mut(),
            cpu_dw_scratch,
        )?;
        sum_grms += g;
        sum_clip += c;
        n_upd += 1;
    }
    if let Some(st) = lopt.o.as_mut() {
        let items: Vec<(&[f64], &[f64], usize)> = (0..n_vis)
            .map(|vi| (grads[vi].d_ao.as_slice(), vcs[vi].base.gated.as_slice(), visit_t[vi]))
            .collect();
        let (g, _, c) = gpu_or_cpu_accum_dw_and_step_with_disk(
            backend,
            &items,
            &mut layer.o_proj,
            st,
            opt_run_id,
            total_v_elems,
            lr,
            beta2,
            eps1,
            clip_th,
            wd,
            step,
            seed,
            use_master_lo,
            disk_lo.as_deref_mut(),
            cpu_dw_scratch,
        )?;
        sum_grms += g;
        sum_clip += c;
        n_upd += 1;
    }
    if let Some(st) = lopt.q.as_mut() {
        let items: Vec<(&[f64], &[f64], usize)> = (0..n_vis)
            .map(|vi| {
                let xin = vcs[vi]
                    .ctrl
                    .as_ref()
                    .map_or(vcs[vi].base.attn_inp.as_slice(), |cv| cv.nq.as_slice());
                (grads[vi].d_q.as_slice(), xin, visit_t[vi])
            })
            .collect();
        let (g, _, c) = gpu_or_cpu_accum_dw_and_step_with_disk(
            backend,
            &items,
            &mut layer.q_proj,
            st,
            opt_run_id,
            total_v_elems,
            lr,
            beta2,
            eps1,
            clip_th,
            wd,
            step,
            seed,
            use_master_lo,
            disk_lo.as_deref_mut(),
            cpu_dw_scratch,
        )?;
        sum_grms += g;
        sum_clip += c;
        n_upd += 1;
    }
    if let Some(st) = lopt.k.as_mut() {
        let items: Vec<(&[f64], &[f64], usize)> = (0..n_vis)
            .map(|vi| {
                let xin = vcs[vi]
                    .ctrl
                    .as_ref()
                    .map_or(vcs[vi].base.attn_inp.as_slice(), |cv| cv.nk.as_slice());
                (grads[vi].d_k.as_slice(), xin, visit_t[vi])
            })
            .collect();
        let (g, _, c) = gpu_or_cpu_accum_dw_and_step_with_disk(
            backend,
            &items,
            &mut layer.k_proj,
            st,
            opt_run_id,
            total_v_elems,
            lr,
            beta2,
            eps1,
            clip_th,
            wd,
            step,
            seed,
            use_master_lo,
            disk_lo.as_deref_mut(),
            cpu_dw_scratch,
        )?;
        sum_grms += g;
        sum_clip += c;
        n_upd += 1;
    }
    if let Some(st) = lopt.v.as_mut() {
        let items: Vec<(&[f64], &[f64], usize)> = (0..n_vis)
            .map(|vi| {
                let xin = vcs[vi]
                    .ctrl
                    .as_ref()
                    .map_or(vcs[vi].base.attn_inp.as_slice(), |cv| cv.nv.as_slice());
                (grads[vi].d_v.as_slice(), xin, visit_t[vi])
            })
            .collect();
        let (g, _, c) = gpu_or_cpu_accum_dw_and_step_with_disk(
            backend,
            &items,
            &mut layer.v_proj,
            st,
            opt_run_id,
            total_v_elems,
            lr,
            beta2,
            eps1,
            clip_th,
            wd,
            step,
            seed,
            use_master_lo,
            disk_lo.as_deref_mut(),
            cpu_dw_scratch,
        )?;
        sum_grms += g;
        sum_clip += c;
        n_upd += 1;
    }
    if let Some(st) = lopt.gate.as_mut() {
        let items: Vec<(&[f64], &[f64], usize)> = (0..n_vis)
            .map(|vi| {
                (
                    grads[vi].d_gate_pre.as_slice(),
                    vcs[vi].base.attn_inp.as_slice(),
                    visit_t[vi],
                )
            })
            .collect();
        let (g, _, c) = gpu_or_cpu_accum_dw_and_step_with_disk(
            backend,
            &items,
            &mut layer.gate_proj,
            st,
            opt_run_id,
            total_v_elems,
            lr,
            beta2,
            eps1,
            clip_th,
            wd,
            step,
            seed,
            use_master_lo,
            disk_lo.as_deref_mut(),
            cpu_dw_scratch,
        )?;
        sum_grms += g;
        sum_clip += c;
        n_upd += 1;
    }

    Ok((sum_grms, sum_clip, n_upd))
}

#[derive(Clone, Debug)]
pub struct LoopUnfrozenStepConfig {
    pub lr_body: f64,
    pub lr_loop: f64,
    pub kl_beta: f64,
    pub passes: usize,
    pub w2: f64,
    pub need_kl_metric: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoopEvalMetrics {
    pub ce_p1: f64,
    pub ce_p2: f64,
    pub ce_p3: f64,
    pub kl_p1: f64,
    pub kl_p2: f64,
    pub kl_p3: f64,
    pub ce_delta_3_minus_2: f64,
    pub n_sup: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoopUnfrozenStepMetrics {
    pub ce_p2: f64,
    pub ce_p3: f64,
    pub weighted_ce: f64,
    pub kl_p2: f64,
    pub kl_p3: f64,
    pub weighted_kl: f64,
    pub n_sup: usize,
    pub mean_body_grad_rms: f64,
    pub mean_body_clip_scale: f64,
    pub loop_grad_norm: f64,
}

fn eval_head_ce_kl_from_coda_entry(
    tail: &GlimmerTail,
    x_coda_entry: &[f64],
    tokens: &[u32],
    sup_positions: &[usize],
    cached_ref_sup_in: Option<&[f32]>,
    backend: GlimmerBackend<'_>,
) -> Result<(f64, f64)> {
    let cfg = &tail.cfg;
    let t = tokens.len();
    let n_sup = sup_positions.len();
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;

    let mut x = x_coda_entry.to_vec();
    let coda_start = tail.cfg.num_hidden_layers.min(
        // caller passes coda_entry after loop_end
        tail.start_layer,
    );
    let _ = coda_start;
    let out_normed = rms_norm_forward(&x, Some(&tail.output_norm), cfg.rms_norm_eps, t, h);
    let _ = &mut x;
    let mut cand_sup_in = Vec::with_capacity(n_sup * h);
    for &pos in sup_positions {
        cand_sup_in.extend_from_slice(&out_normed[pos * h..(pos + 1) * h]);
    }

    let mut total_ce = 0.0f64;
    let mut total_kl = 0.0f64;
    if let GlimmerBackend::Vulkan(vk) = backend {
        let mut chunk_targets = Vec::with_capacity(HEAD_CHUNK);
        for c0 in (0..n_sup).step_by(HEAD_CHUNK) {
            let c1 = (c0 + HEAD_CHUNK).min(n_sup);
            chunk_targets.clear();
            chunk_targets.extend(sup_positions[c0..c1].iter().map(|&pos| tokens[pos + 1]));
            let ref_arg = cached_ref_sup_in.map(|rsi| VkHeadRef::F32(&rsi[c0 * h..c1 * h]));
            let (ce_c, kl_c) = vk.head_ce_kl_chunk(
                &cand_sup_in[c0 * h..c1 * h],
                ref_arg,
                &chunk_targets,
                &tail.lm_head.data,
                v,
                h,
                cfg.output_multiplier,
                cfg.final_logit_softcapping,
                0.0,
                0.0,
                None,
            )?;
            total_ce += ce_c;
            total_kl += kl_c;
        }
        return Ok((total_ce / n_sup as f64, total_kl / n_sup as f64));
    }

    let mut p_cand = vec![0.0f64; v];
    let mut p_ref = vec![0.0f64; v];
    let mut f64_scratch = Vec::<f64>::new();
    for c0 in (0..n_sup).step_by(HEAD_CHUNK) {
        let c1 = (c0 + HEAD_CHUNK).min(n_sup);
        let c_len = c1 - c0;
        let cand_logits =
            head_chunk_logits_on(cfg, &tail.lm_head, &cand_sup_in[c0 * h..c1 * h], c_len, backend)?;
        let ref_logits_opt = if let Some(rsi) = cached_ref_sup_in {
            f64_scratch.clear();
            f64_scratch.extend(rsi[c0 * h..c1 * h].iter().map(|&val| val as f64));
            Some(head_chunk_logits_on(cfg, &tail.lm_head, &f64_scratch, c_len, backend)?)
        } else {
            None
        };
        for ci in 0..c_len {
            let pos = sup_positions[c0 + ci];
            let target = tokens[pos + 1] as usize;
            let c_row = &cand_logits[ci * v..(ci + 1) * v];
            let lse_c = softmax_logsumexp_row(c_row, &mut p_cand);
            total_ce += (lse_c - c_row[target]).max(0.0);
            if let Some(ref rl) = ref_logits_opt {
                let r_row = &rl[ci * v..(ci + 1) * v];
                let lse_r = softmax_logsumexp_row(r_row, &mut p_ref);
                let lse_diff = lse_c - lse_r;
                let mut k = 0.0f64;
                for j in 0..v {
                    if p_ref[j] > 0.0 {
                        k += p_ref[j] * ((r_row[j] - c_row[j]) + lse_diff);
                    }
                }
                total_kl += k.max(0.0);
            }
        }
    }
    Ok((total_ce / n_sup as f64, total_kl / n_sup as f64))
}

/// Evaluate pass 1 (bare), pass 2, and pass `passes` (`>= 2`, typically `3`) CE and KL against
/// vanilla 1-pass reference hidden states.
pub fn eval_loop_unfrozen_passes_on(
    tail: &GlimmerTail,
    ctrls: &GlimmerLoopCtrls,
    row: &CachedHiddenRow,
    passes: usize,
    cached_ref_sup_in: Option<&[f32]>,
    backend: GlimmerBackend<'_>,
) -> Result<LoopEvalMetrics> {
    if passes < 2 {
        bail!("eval_loop_unfrozen_passes_on requires passes >= 2 (got {passes})");
    }
    if ctrls.start < tail.start_layer || ctrls.end > tail.cfg.num_hidden_layers {
        bail!(
            "loop range [{}..{}) outside loaded tail [{}..{})",
            ctrls.start,
            ctrls.end,
            tail.start_layer,
            tail.cfg.num_hidden_layers
        );
    }
    let cfg = &tail.cfg;
    let tokens = &row.ids;
    let t = tokens.len();
    if t < 2 {
        bail!("need at least 2 tokens for causal LM eval");
    }
    let sup_positions: Vec<usize> = (0..t - 1).filter(|&p| row.loss_mask[p]).collect();
    let n_sup = sup_positions.len();
    if n_sup == 0 {
        return Ok(LoopEvalMetrics {
            ce_p1: 0.0,
            ce_p2: 0.0,
            ce_p3: 0.0,
            kl_p1: 0.0,
            kl_p2: 0.0,
            kl_p3: 0.0,
            ce_delta_3_minus_2: 0.0,
            n_sup: 0,
        });
    }
    let h = cfg.hidden_size;
    let s_len = ctrls.num_loop_layers();
    let mut x_pre = decode_bf16_vec(&row.h_bf16);
    for l in tail.start_layer..ctrls.start {
        let (nx, _) =
            forward_layer_inner(cfg, &tail.layers[l - tail.start_layer], l, t, &x_pre, None, None, backend)?;
        x_pre = nx;
    }

    let run_coda = |x_loop_exit: &[f64]| -> Result<Vec<f64>> {
        let mut y = x_loop_exit.to_vec();
        for l in ctrls.end..cfg.num_hidden_layers {
            let (ny, _) = forward_layer_inner(
                cfg,
                &tail.layers[l - tail.start_layer],
                l,
                t,
                &y,
                None,
                None,
                backend,
            )?;
            y = ny;
        }
        Ok(y)
    };

    let mut prev_outs: Vec<Vec<f64>> = Vec::with_capacity(s_len);
    let mut ce_p1 = 0.0;
    let mut kl_p1 = 0.0;
    let mut ce_p2 = 0.0;
    let mut kl_p2 = 0.0;
    let mut ce_p3 = 0.0;
    let mut kl_p3 = 0.0;

    for p in 1..=passes {
        let states_opt = if p >= 2 {
            Some(stack_norm_states_f64(&prev_outs, t, h).0)
        } else {
            None
        };
        let mut x = x_pre.clone();
        let mut cur_outs = Vec::with_capacity(s_len);
        for l in ctrls.start..ctrls.end {
            let cs = states_opt
                .as_deref()
                .map(|st| (&ctrls.layers[&l], st, s_len, ctrls.rank));
            let (nx, _) = forward_loop_layer_inner(
                cfg,
                &tail.layers[l - tail.start_layer],
                l,
                t,
                &x,
                cs,
                backend,
            )?;
            x = nx;
            cur_outs.push(x.clone());
        }
        prev_outs = cur_outs;

        if p == 1 || p == 2 || p == passes {
            let pre_out = run_coda(&x)?;
            let (ce, kl) = eval_head_ce_kl_from_coda_entry(
                tail,
                &pre_out,
                tokens,
                &sup_positions,
                cached_ref_sup_in,
                backend,
            )?;
            if p == 1 {
                ce_p1 = ce;
                kl_p1 = kl;
            }
            if p == 2 {
                ce_p2 = ce;
                kl_p2 = kl;
                if passes == 2 {
                    ce_p3 = ce;
                    kl_p3 = kl;
                }
            }
            if p == passes && passes >= 3 {
                ce_p3 = ce;
                kl_p3 = kl;
            }
        }
    }

    Ok(LoopEvalMetrics {
        ce_p1,
        ce_p2,
        ce_p3,
        kl_p1,
        kl_p2,
        kl_p3,
        ce_delta_3_minus_2: ce_p3 - ce_p2,
        n_sup,
    })
}

/// Compute supervised head CE + KL loss (`weight * (CE + kl_beta * KL) / total_sup`) and backprop
/// through `lm_head` + `output_norm` into `d_pre_out_norm [T, H]`.
#[allow(clippy::too_many_arguments)]
fn head_ce_kl_loss_and_d_pre_out(
    tail: &GlimmerTail,
    pre_out_norm: &[f64],
    tokens: &[u32],
    sup_positions: &[usize],
    cached_ref_sup_in: Option<&[f32]>,
    fallback_ref_sup_in: Option<&[f64]>,
    kl_beta: f64,
    compute_ref: bool,
    pass_weight: f64,
    inv_total_sup: f64,
    backend: GlimmerBackend<'_>,
) -> Result<(f64, f64, Vec<f64>)> {
    let cfg = &tail.cfg;
    let t = tokens.len();
    let n_sup = sup_positions.len();
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let om = cfg.output_multiplier;
    let cap = cfg.final_logit_softcapping;
    let eff_scale = pass_weight * inv_total_sup;

    let out_normed = rms_norm_forward(pre_out_norm, Some(&tail.output_norm), cfg.rms_norm_eps, t, h);
    let mut cand_sup_in = Vec::with_capacity(n_sup * h);
    for &pos in sup_positions {
        cand_sup_in.extend_from_slice(&out_normed[pos * h..(pos + 1) * h]);
    }
    drop(out_normed);

    let mut d_sup_h = vec![0.0f64; n_sup * h];
    let (sum_ce, sum_kl) = if let GlimmerBackend::Vulkan(vk) = backend {
        let mut total_ce = 0.0f64;
        let mut total_kl = 0.0f64;
        let mut chunk_targets = Vec::with_capacity(HEAD_CHUNK);
        for c0 in (0..n_sup).step_by(HEAD_CHUNK) {
            let c1 = (c0 + HEAD_CHUNK).min(n_sup);
            chunk_targets.clear();
            chunk_targets.extend(sup_positions[c0..c1].iter().map(|&pos| tokens[pos + 1]));
            let ref_arg = if compute_ref {
                if let Some(rsi) = cached_ref_sup_in {
                    Some(VkHeadRef::F32(&rsi[c0 * h..c1 * h]))
                } else {
                    fallback_ref_sup_in.map(|rsi| VkHeadRef::F64(&rsi[c0 * h..c1 * h]))
                }
            } else {
                None
            };
            let (ce_c, kl_c) = vk.head_ce_kl_chunk(
                &cand_sup_in[c0 * h..c1 * h],
                ref_arg,
                &chunk_targets,
                &tail.lm_head.data,
                v,
                h,
                om,
                cap,
                kl_beta,
                eff_scale,
                Some(&mut d_sup_h[c0 * h..c1 * h]),
            )?;
            total_ce += ce_c;
            total_kl += kl_c;
        }
        (total_ce, total_kl)
    } else {
        let mut ce_slots = vec![0.0f64; n_sup];
        let mut kl_slots = vec![0.0f64; n_sup];
        let chunk_cap = HEAD_CHUNK.min(n_sup);
        let mut d_chunk_logits = vec![0.0f64; chunk_cap * v];
        let mut p_ref_chunk = if compute_ref {
            vec![0.0f64; chunk_cap * v]
        } else {
            Vec::new()
        };
        let mut f64_scratch = Vec::<f64>::new();

        for c0 in (0..n_sup).step_by(HEAD_CHUNK) {
            let c1 = (c0 + HEAD_CHUNK).min(n_sup);
            let c_len = c1 - c0;
            let sup_logits =
                head_chunk_logits_on(cfg, &tail.lm_head, &cand_sup_in[c0 * h..c1 * h], c_len, backend)?;
            let ref_logits_opt = if compute_ref {
                if let Some(rsi) = cached_ref_sup_in {
                    f64_scratch.clear();
                    f64_scratch.extend(rsi[c0 * h..c1 * h].iter().map(|&x| x as f64));
                    Some(head_chunk_logits_on(cfg, &tail.lm_head, &f64_scratch, c_len, backend)?)
                } else if let Some(rsi) = fallback_ref_sup_in {
                    Some(head_chunk_logits_on(
                        cfg,
                        &tail.lm_head,
                        &rsi[c0 * h..c1 * h],
                        c_len,
                        backend,
                    )?)
                } else {
                    None
                }
            } else {
                None
            };
            let ce_ptr = unsafe { ce_slots.as_mut_ptr().add(c0) } as usize;
            let kl_ptr = unsafe { kl_slots.as_mut_ptr().add(c0) } as usize;
            let d_ptr = d_chunk_logits.as_mut_ptr() as usize;
            let pr_ptr = p_ref_chunk.as_mut_ptr() as usize;
            par_for(c_len, |ci| {
                let pos = sup_positions[c0 + ci];
                let target = tokens[pos + 1] as usize;
                let row_l = &sup_logits[ci * v..(ci + 1) * v];
                let d_row =
                    unsafe { std::slice::from_raw_parts_mut((d_ptr as *mut f64).add(ci * v), v) };
                let lse_c = softmax_logsumexp_row(row_l, d_row);
                let ce_si = (lse_c - row_l[target]).max(0.0);
                let kl_si = if let Some(ref rl) = ref_logits_opt {
                    let r_row = &rl[ci * v..(ci + 1) * v];
                    let p_ref =
                        unsafe { std::slice::from_raw_parts_mut((pr_ptr as *mut f64).add(ci * v), v) };
                    let lse_r = softmax_logsumexp_row(r_row, p_ref);
                    let lse_diff = lse_c - lse_r;
                    let mut k = 0.0f64;
                    for j in 0..v {
                        let pc = d_row[j];
                        let pr = p_ref[j];
                        if pr > 0.0 {
                            k += pr * ((r_row[j] - row_l[j]) + lse_diff);
                        }
                        let one_hot = if j == target { 1.0 } else { 0.0 };
                        let mut g = ((1.0 + kl_beta) * pc - one_hot - kl_beta * pr) * eff_scale;
                        if cap > 0.0 {
                            let s = row_l[j] / cap;
                            g *= 1.0 - s * s;
                        }
                        d_row[j] = g * om;
                    }
                    k.max(0.0)
                } else {
                    d_row[target] -= 1.0;
                    for j in 0..v {
                        let mut g = d_row[j] * eff_scale;
                        if cap > 0.0 {
                            let s = row_l[j] / cap;
                            g *= 1.0 - s * s;
                        }
                        d_row[j] = g * om;
                    }
                    0.0
                };
                unsafe {
                    *(ce_ptr as *mut f64).add(ci) = ce_si;
                    *(kl_ptr as *mut f64).add(ci) = kl_si;
                }
            });
            tail.lm_head.matmul_add_dx_on(
                &d_chunk_logits[..c_len * v],
                c_len,
                &mut d_sup_h[c0 * h..c1 * h],
                backend,
            )?;
        }
        drop(d_chunk_logits);
        (ce_slots.iter().sum(), kl_slots.iter().sum())
    };
    let mut d_h = vec![0.0f64; t * h];
    for (si, &pos) in sup_positions.iter().enumerate() {
        d_h[pos * h..(pos + 1) * h].copy_from_slice(&d_sup_h[si * h..(si + 1) * h]);
    }
    let mut d_pre = vec![0.0f64; t * h];
    rms_norm_backward(
        pre_out_norm,
        Some(&tail.output_norm),
        cfg.rms_norm_eps,
        t,
        h,
        &d_h,
        &mut d_pre,
    );
    Ok((sum_ce, sum_kl, d_pre))
}

/// Run one micro-batched (`--grad-accum K`) joint Whole-Unfrozen + Weight-Shared Gated Loop
/// Transformer forward/backward/update step across `rows`.
#[allow(clippy::too_many_arguments)]
pub fn run_glimmer_loop_unfrozen_batch_step_on(
    tail: &mut GlimmerTail,
    ctrls: &mut GlimmerLoopCtrls,
    rows: &[&CachedHiddenRow],
    body_opt: &mut GlimmerUnfrozenAdaFactor,
    loop_opt: &mut GlimmerLoopOpt,
    cfg_step: &LoopUnfrozenStepConfig,
    cached_refs: &[Option<&[f32]>],
    backend: GlimmerBackend<'_>,
    mut disk_lo: Option<&mut DiskMasterLo>,
    cpu_dw_scratch: &mut Vec<f32>,
) -> Result<LoopUnfrozenStepMetrics> {
    if rows.is_empty() {
        bail!("run_glimmer_loop_unfrozen_batch_step_on requires >= 1 row");
    }
    if cached_refs.len() != rows.len() {
        bail!(
            "cached_refs len ({}) != rows len ({})",
            cached_refs.len(),
            rows.len()
        );
    }
    let passes = cfg_step.passes;
    if !(2..=4).contains(&passes) {
        bail!("--loop-passes must be in 2..=4 (got {passes})");
    }
    let loop_start = ctrls.start;
    let loop_end = ctrls.end;
    if loop_start < tail.start_layer || loop_end > tail.cfg.num_hidden_layers {
        bail!(
            "loop block [{}..{}) outside tail [{}..{})",
            loop_start,
            loop_end,
            tail.start_layer,
            tail.cfg.num_hidden_layers
        );
    }

    let (w2, w3) = if passes == 2 {
        (1.0, 0.0)
    } else {
        let w2_clamped = cfg_step.w2.clamp(0.0, 1.0);
        (w2_clamped, 1.0 - w2_clamped)
    };
    let use_p2_branch = w2 > 0.0;

    let cfg = &tail.cfg;
    let v = cfg.vocab_size;
    let h = cfg.hidden_size;
    let s_len = ctrls.num_loop_layers();
    let num_layers = cfg.num_hidden_layers;
    let coda_len = num_layers - loop_end;
    let update_body = cfg_step.lr_body > 0.0;
    let prelude_bwd_start = body_opt.l_start.min(loop_start);
    let need_prelude_bwd = update_body && body_opt.l_start < loop_start;

    let mut active_rows: Vec<(&CachedHiddenRow, Option<&[f32]>, Vec<usize>)> =
        Vec::with_capacity(rows.len());
    let mut total_sup = 0usize;
    for (&row, &cref) in rows.iter().zip(cached_refs.iter()) {
        let t = row.ids.len();
        if t < 2 {
            bail!("need at least 2 tokens for causal LM loss");
        }
        if row.loss_mask.len() != t {
            bail!("loss_mask len ({}) != tokens len ({t})", row.loss_mask.len());
        }
        let sup_pos: Vec<usize> = (0..t - 1).filter(|&p| row.loss_mask[p]).collect();
        for &pos in &sup_pos {
            let target = row.ids[pos + 1] as usize;
            if target >= v {
                bail!("target token {target} out of vocab {v}");
            }
        }
        if !sup_pos.is_empty() {
            if let Some(rsi) = cref {
                if rsi.len() != sup_pos.len() * h {
                    bail!(
                        "cached_ref_sup_in len ({}) != n_sup*h ({})",
                        rsi.len(),
                        sup_pos.len() * h
                    );
                }
            }
            total_sup += sup_pos.len();
            active_rows.push((row, cref, sup_pos));
        }
    }

    if total_sup == 0 {
        return Ok(LoopUnfrozenStepMetrics {
            ce_p2: 0.0,
            ce_p3: 0.0,
            weighted_ce: 0.0,
            kl_p2: 0.0,
            kl_p3: 0.0,
            weighted_kl: 0.0,
            n_sup: 0,
            mean_body_grad_rms: 0.0,
            mean_body_clip_scale: 1.0,
            loop_grad_norm: 0.0,
        });
    }

    let k_batch = active_rows.len();
    let inv_total_sup = 1.0 / (total_sup as f64);
    let compute_ref = cfg_step.kl_beta > 0.0 || cfg_step.need_kl_metric;

    let mut batch_t: Vec<usize> = Vec::with_capacity(k_batch);
    // Prelude ScaledI16Rows inputs (2.0006 B/elem, 15-bit linear) for layers `prelude_bwd_start .. loop_start`
    let mut prelude_ckpts: Vec<Vec<ScaledI16Rows>> = Vec::with_capacity(k_batch);
    // Loop ScaledI16Rows inputs: `loop_ckpts[p_idx][bi][l - loop_start]` for `p_idx in 0..passes`
    let mut loop_ckpts: Vec<Vec<Vec<ScaledI16Rows>>> = (0..passes)
        .map(|_| Vec::with_capacity(k_batch))
        .collect();
    // Saved FP32 outputs of passes `1 .. passes` (`pass_outs_f32[p_idx][bi][s_idx]`, `p_idx in 0..passes-1`)
    let mut pass_outs_f32: Vec<Vec<Vec<Vec<f32>>>> = (0..passes - 1)
        .map(|_| Vec::with_capacity(k_batch))
        .collect();
    // Coda ScaledI16Rows inputs + head top d_x for active branches (`p == 2` if `use_p2_branch`, and `p == passes` if `passes >= 3`)
    let mut p2_coda_ckpts: Vec<Vec<ScaledI16Rows>> = Vec::new();
    let mut p2_coda_dx: Vec<Vec<f64>> = Vec::new();
    let mut plast_coda_ckpts: Vec<Vec<ScaledI16Rows>> = Vec::new();
    let mut plast_coda_dx: Vec<Vec<f64>> = Vec::new();

    let mut sum_ce_p2 = 0.0f64;
    let mut sum_kl_p2 = 0.0f64;
    let mut sum_ce_p3 = 0.0f64;
    let mut sum_kl_p3 = 0.0f64;

    // -------------------------------------------------------------------------
    // Phase A: Forward pass (Prelude -> P-pass Loop -> Coda + Head on p=2 & p=P)
    // -------------------------------------------------------------------------
    let t_phase_a = Instant::now();
    let mut head_sec = 0.0f64;
    for &(row, cached_ref_sup_in, ref sup_positions) in &active_rows {
        let tokens = &row.ids;
        let t = tokens.len();
        let h0 = decode_bf16_vec(&row.h_bf16);

        let fallback_ref = if compute_ref && cached_ref_sup_in.is_none() {
            Some(crate::glimmer::body::tail_sup_hidden_no_cache_on(
                &tail.cfg,
                tail.start_layer,
                &tail.layers,
                &tail.output_norm,
                t,
                &h0,
                sup_positions,
                None,
                None,
                backend,
            )?)
        } else {
            None
        };

        // 1. Prelude `tail.start_layer .. loop_start`
        let mut x_pre = h0;
        let mut pre_ck: Vec<ScaledI16Rows> = if need_prelude_bwd {
            Vec::with_capacity(loop_start - prelude_bwd_start)
        } else {
            Vec::new()
        };
        for l in tail.start_layer..loop_start {
            if need_prelude_bwd && l >= prelude_bwd_start {
                pre_ck.push(ScaledI16Rows::encode(&x_pre, t, h));
            }
            let (nx, _) = forward_layer_inner(
                &tail.cfg,
                &tail.layers[l - tail.start_layer],
                l,
                t,
                &x_pre,
                None,
                None,
                backend,
            )?;
            x_pre = nx;
        }
        prelude_ckpts.push(pre_ck);

        // 2. Multi-pass Loop `loop_start .. loop_end`
        let mut prev_outs_cur: Vec<Vec<f32>> = Vec::new();
        let mut exit_p2: Option<Vec<f64>> = None;
        let mut exit_plast: Option<Vec<f64>> = None;

        for p in 1..=passes {
            let states_opt = if p >= 2 {
                Some(stack_norm_states_from_f32(&prev_outs_cur, t, h).0)
            } else {
                None
            };
            let mut x = x_pre.clone();
            let mut p_ckpts = Vec::with_capacity(s_len);
            let mut cur_outs_f32 = if p < passes {
                Vec::with_capacity(s_len)
            } else {
                Vec::new()
            };
            for l in loop_start..loop_end {
                p_ckpts.push(ScaledI16Rows::encode(&x, t, h));
                let cs = states_opt
                    .as_deref()
                    .map(|st| (&ctrls.layers[&l], st, s_len, ctrls.rank));
                let (nx, _) = forward_loop_layer_inner(
                    &tail.cfg,
                    &tail.layers[l - tail.start_layer],
                    l,
                    t,
                    &x,
                    cs,
                    backend,
                )?;
                x = nx;
                if p < passes {
                    cur_outs_f32.push(encode_f32_vec(&x));
                }
            }
            loop_ckpts[p - 1].push(p_ckpts);
            if p < passes {
                pass_outs_f32[p - 1].push(cur_outs_f32.clone());
                prev_outs_cur = cur_outs_f32;
            }
            if p == 2 && use_p2_branch {
                exit_p2 = Some(x.clone());
            }
            if p == passes && passes >= 3 {
                exit_plast = Some(x);
            }
        }
        drop(x_pre);

        // 3. Coda + Head on active supervised passes (`p == 2` with `w2`, `p == passes` with `w3`)
        if let Some(mut x_coda) = exit_p2 {
            let mut c_ck = Vec::with_capacity(coda_len);
            for l in loop_end..num_layers {
                c_ck.push(ScaledI16Rows::encode(&x_coda, t, h));
                let (nx, _) = forward_layer_inner(
                    &tail.cfg,
                    &tail.layers[l - tail.start_layer],
                    l,
                    t,
                    &x_coda,
                    None,
                    None,
                    backend,
                )?;
                x_coda = nx;
            }
            let t_h = Instant::now();
            let (ce2, kl2, d_pre2) = head_ce_kl_loss_and_d_pre_out(
                tail,
                &x_coda,
                tokens,
                sup_positions,
                cached_ref_sup_in,
                fallback_ref.as_deref(),
                cfg_step.kl_beta,
                compute_ref,
                w2,
                inv_total_sup,
                backend,
            )?;
            head_sec += t_h.elapsed().as_secs_f64();
            sum_ce_p2 += ce2;
            sum_kl_p2 += kl2;
            if passes == 2 {
                sum_ce_p3 += ce2;
                sum_kl_p3 += kl2;
            }
            p2_coda_ckpts.push(c_ck);
            p2_coda_dx.push(d_pre2);
        }

        if let Some(mut x_coda) = exit_plast {
            let mut c_ck = Vec::with_capacity(coda_len);
            for l in loop_end..num_layers {
                c_ck.push(ScaledI16Rows::encode(&x_coda, t, h));
                let (nx, _) = forward_layer_inner(
                    &tail.cfg,
                    &tail.layers[l - tail.start_layer],
                    l,
                    t,
                    &x_coda,
                    None,
                    None,
                    backend,
                )?;
                x_coda = nx;
            }
            let t_h = Instant::now();
            let (ce3, kl3, d_pre3) = head_ce_kl_loss_and_d_pre_out(
                tail,
                &x_coda,
                tokens,
                sup_positions,
                cached_ref_sup_in,
                fallback_ref.as_deref(),
                cfg_step.kl_beta,
                compute_ref,
                w3,
                inv_total_sup,
                backend,
            )?;
            head_sec += t_h.elapsed().as_secs_f64();
            sum_ce_p3 += ce3;
            sum_kl_p3 += kl3;
            if !use_p2_branch {
                sum_ce_p2 += ce3;
                sum_kl_p2 += kl3;
            }
            plast_coda_ckpts.push(c_ck);
            plast_coda_dx.push(d_pre3);
        }

        batch_t.push(t);
    }

    let fwd_body_sec = (t_phase_a.elapsed().as_secs_f64() - head_sec).max(0.0);
    let t_phase_b1 = Instant::now();

    // Advance body AdaFactor step counter once for this micro-batch.
    body_opt.step += 1;
    let step = body_opt.step;
    let beta2 = body_opt.current_beta2();
    let eps1 = body_opt.eps1;
    let clip_th = body_opt.clip_threshold;
    let wd = body_opt.weight_decay;
    let seed = body_opt.seed;
    let use_master_lo = body_opt.use_master_lo;
    let lr_body = cfg_step.lr_body;
    let opt_run_id = body_opt.opt_run_id;
    let total_v_elems = body_opt.total_v_elems;
    let l_start = body_opt.l_start;
    let l_end = body_opt.l_end;
    let need_o_target = body_opt.targets.o;
    let need_pre_o_targets = body_opt.targets.any_pre_o();

    let mut sum_body_grms = 0.0f64;
    let mut sum_body_clip = 0.0f64;
    let mut n_body_updated = 0usize;

    // -------------------------------------------------------------------------
    // Phase B1: Coda backward (`num_layers - 1` down to `loop_end`)
    // Propagates both `p == 2` and `p == passes` branches through PRE-UPDATE coda weights,
    // then applies ONE AdaFactor + Split-FP32 update per coda matrix.
    // -------------------------------------------------------------------------
    for l in (loop_end..num_layers).rev() {
        let c_idx = l - loop_end;
        let t_idx = l - tail.start_layer;
        let in_band = update_body && l >= l_start && l <= l_end;

        let n_branches = usize::from(use_p2_branch) + usize::from(passes >= 3);
        let mut vcs = Vec::with_capacity(if in_band { n_branches * k_batch } else { 0 });
        let mut lgrads = Vec::with_capacity(if in_band { n_branches * k_batch } else { 0 });
        let mut visit_t = Vec::with_capacity(if in_band { n_branches * k_batch } else { 0 });

        if use_p2_branch {
            for bi in 0..k_batch {
                let t = batch_t[bi];
                let x_in = std::mem::take(&mut p2_coda_ckpts[bi][c_idx]).decode();
                let (_, vc) = forward_loop_layer_inner(
                    &tail.cfg,
                    &tail.layers[t_idx],
                    l,
                    t,
                    &x_in,
                    None,
                    backend,
                )?;
                let mut lg = backward_loop_layer_visit(
                    &tail.cfg,
                    &tail.layers[t_idx],
                    l,
                    t,
                    &vc,
                    &p2_coda_dx[bi],
                    true,
                    in_band && need_o_target,
                    in_band && need_pre_o_targets,
                    None,
                    backend,
                )?;
                p2_coda_dx[bi] = lg.d_x_in.take().unwrap();
                if in_band {
                    vcs.push(vc);
                    lgrads.push(lg);
                    visit_t.push(t);
                }
            }
        }
        if passes >= 3 {
            for bi in 0..k_batch {
                let t = batch_t[bi];
                let x_in = std::mem::take(&mut plast_coda_ckpts[bi][c_idx]).decode();
                let (_, vc) = forward_loop_layer_inner(
                    &tail.cfg,
                    &tail.layers[t_idx],
                    l,
                    t,
                    &x_in,
                    None,
                    backend,
                )?;
                let mut lg = backward_loop_layer_visit(
                    &tail.cfg,
                    &tail.layers[t_idx],
                    l,
                    t,
                    &vc,
                    &plast_coda_dx[bi],
                    true,
                    in_band && need_o_target,
                    in_band && need_pre_o_targets,
                    None,
                    backend,
                )?;
                plast_coda_dx[bi] = lg.d_x_in.take().unwrap();
                if in_band {
                    vcs.push(vc);
                    lgrads.push(lg);
                    visit_t.push(t);
                }
            }
        }

        if in_band {
            let (g, c, n) = apply_layer_adafactor_updates(
                &mut tail.layers[t_idx],
                &mut body_opt.layers[t_idx],
                &vcs,
                &lgrads,
                &visit_t,
                opt_run_id,
                total_v_elems,
                lr_body,
                beta2,
                eps1,
                clip_th,
                wd,
                step,
                seed,
                use_master_lo,
                disk_lo.as_deref_mut(),
                backend,
                cpu_dw_scratch,
            )?;
            sum_body_grms += g;
            sum_body_clip += c;
            n_body_updated += n;
        }
    }
    drop(p2_coda_ckpts);
    drop(plast_coda_ckpts);

    let coda_bwd_sec = t_phase_b1.elapsed().as_secs_f64();
    let t_phase_b2 = Instant::now();

    // -------------------------------------------------------------------------
    // Phase B2: Loop Sweep 1 (`p = passes` down to `1`, ZERO mutation on `loop_start..loop_end`)
    // Computes exact `GlimmerLoopGrads`, exact `d_x_prelude[bi]`, and compact `d_out_loop`
    // (`ScaledI16Rows`) for any loop layers in `l_start..=l_end`.
    // -------------------------------------------------------------------------
    let any_loop_body_unfrozen = update_body && l_start < loop_end && l_end >= loop_start;
    let mut d_out_loop: Vec<Vec<Vec<ScaledI16Rows>>> = (0..passes)
        .map(|_| {
            (0..k_batch)
                .map(|_| (0..s_len).map(|_| ScaledI16Rows::empty()).collect())
                .collect()
        })
        .collect();
    let mut loop_grads = GlimmerLoopGrads::zeros_like(ctrls);
    let mut d_x_prelude: Vec<Vec<f64>> = (0..k_batch)
        .map(|bi| vec![0.0f64; batch_t[bi] * h])
        .collect();
    // Upstream gradients wrt the `S` layer outputs of pass `p - 1` (propagated from pass `p`'s `states`).
    let mut d_next_pass_outs: Option<Vec<Vec<Vec<f64>>>> = None;

    for p in (1..=passes).rev() {
        let mut d_x_cur: Vec<Vec<f64>> = (0..k_batch)
            .map(|bi| {
                if p == passes && passes >= 3 {
                    std::mem::take(&mut plast_coda_dx[bi])
                } else if p == 2 && use_p2_branch {
                    std::mem::take(&mut p2_coda_dx[bi])
                } else {
                    vec![0.0f64; batch_t[bi] * h]
                }
            })
            .collect();

        // Precompute `(states, raw_stacked)` per batch item for `p >= 2`.
        let states_and_raw: Vec<Option<(Vec<f64>, Vec<f64>)>> = (0..k_batch)
            .map(|bi| {
                if p >= 2 {
                    Some(stack_norm_states_from_f32(
                        &pass_outs_f32[p - 2][bi],
                        batch_t[bi],
                        h,
                    ))
                } else {
                    None
                }
            })
            .collect();
        let mut d_states_acc: Vec<Vec<f64>> = (0..k_batch)
            .map(|bi| {
                if p >= 2 {
                    vec![0.0f64; s_len * batch_t[bi] * h]
                } else {
                    Vec::new()
                }
            })
            .collect();

        for l in (loop_start..loop_end).rev() {
            let s_idx = l - loop_start;
            let t_idx = l - tail.start_layer;
            let in_band = any_loop_body_unfrozen && l >= l_start && l <= l_end;

            for bi in 0..k_batch {
                let t = batch_t[bi];
                if let Some(ref d_outs) = d_next_pass_outs {
                    axpy_f64_f64(&mut d_x_cur[bi], &d_outs[bi][s_idx], 1.0);
                }
                if in_band {
                    d_out_loop[p - 1][bi][s_idx] = ScaledI16Rows::encode(&d_x_cur[bi], t, h);
                }
                let x_in = loop_ckpts[p - 1][bi][s_idx].decode();
                let cs = states_and_raw[bi]
                    .as_ref()
                    .map(|(st, _)| (&ctrls.layers[&l], st.as_slice(), s_len, ctrls.rank));
                let (_, vc) = forward_loop_layer_inner(
                    &tail.cfg,
                    &tail.layers[t_idx],
                    l,
                    t,
                    &x_in,
                    cs,
                    backend,
                )?;
                let ctrl_bwd_ctx = states_and_raw[bi].as_ref().map(|(st, _)| {
                    (
                        &ctrls.layers[&l],
                        st.as_slice(),
                        s_len,
                        ctrls.rank,
                        d_states_acc[bi].as_mut_slice(),
                        loop_grads.layers.get_mut(&l).unwrap(),
                    )
                });
                let mut lg = backward_loop_layer_visit(
                    &tail.cfg,
                    &tail.layers[t_idx],
                    l,
                    t,
                    &vc,
                    &d_x_cur[bi],
                    true,
                    false,
                    false,
                    ctrl_bwd_ctx,
                    backend,
                )?;
                d_x_cur[bi] = lg.d_x_in.take().unwrap();
            }
        }

        if need_prelude_bwd {
            for bi in 0..k_batch {
                axpy_f64_f64(&mut d_x_prelude[bi], &d_x_cur[bi], 1.0);
            }
        }

        if p >= 2 {
            let mut d_prev: Vec<Vec<Vec<f64>>> = (0..k_batch)
                .map(|bi| (0..s_len).map(|_| vec![0.0f64; batch_t[bi] * h]).collect())
                .collect();
            for bi in 0..k_batch {
                let (_, ref raw_st) = states_and_raw[bi].as_ref().unwrap();
                stack_norm_states_bwd(
                    raw_st,
                    &d_states_acc[bi],
                    s_len,
                    batch_t[bi],
                    h,
                    &mut d_prev[bi],
                );
            }
            d_next_pass_outs = Some(d_prev);
        } else {
            d_next_pass_outs = None;
        }
    }
    drop(d_next_pass_outs);

    // -------------------------------------------------------------------------
    // Phase B3: Loop Sweep 2 — Per-Layer Base Weight Update across all `P * K` visits
    // Runs using pre-update `ctrls` (each layer `l` is independent in Sweep 2!).
    // -------------------------------------------------------------------------
    if any_loop_body_unfrozen {
        // Precompute `states` per `(p >= 2, bi)` once for Sweep 2.
        let sweep2_states: Vec<Vec<Vec<f64>>> = (0..passes - 1)
            .map(|p_prev| {
                (0..k_batch)
                    .map(|bi| {
                        stack_norm_states_from_f32(&pass_outs_f32[p_prev][bi], batch_t[bi], h).0
                    })
                    .collect()
            })
            .collect();
        drop(pass_outs_f32);

        let loop_upd_lo = loop_start.max(l_start);
        let loop_upd_hi = loop_end.min(l_end + 1);
        for l in (loop_upd_lo..loop_upd_hi).rev() {
            let s_idx = l - loop_start;
            let t_idx = l - tail.start_layer;
            let mut vcs = Vec::with_capacity(passes * k_batch);
            let mut lgrads = Vec::with_capacity(passes * k_batch);
            let mut visit_t = Vec::with_capacity(passes * k_batch);

            for p in 1..=passes {
                for bi in 0..k_batch {
                    let t = batch_t[bi];
                    let x_in = std::mem::take(&mut loop_ckpts[p - 1][bi][s_idx]).decode();
                    let d_out = std::mem::replace(
                        &mut d_out_loop[p - 1][bi][s_idx],
                        ScaledI16Rows::empty(),
                    )
                    .decode();
                    let cs = if p >= 2 {
                        Some((
                            &ctrls.layers[&l],
                            sweep2_states[p - 2][bi].as_slice(),
                            s_len,
                            ctrls.rank,
                        ))
                    } else {
                        None
                    };
                    let (_, vc) = forward_loop_layer_inner(
                        &tail.cfg,
                        &tail.layers[t_idx],
                        l,
                        t,
                        &x_in,
                        cs,
                        backend,
                    )?;
                    let lg = backward_loop_layer_visit(
                        &tail.cfg,
                        &tail.layers[t_idx],
                        l,
                        t,
                        &vc,
                        &d_out,
                        false,
                        need_o_target,
                        need_pre_o_targets,
                        None,
                        backend,
                    )?;
                    vcs.push(vc);
                    lgrads.push(lg);
                    visit_t.push(t);
                }
            }

            let (g, c, n) = apply_layer_adafactor_updates(
                &mut tail.layers[t_idx],
                &mut body_opt.layers[t_idx],
                &vcs,
                &lgrads,
                &visit_t,
                opt_run_id,
                total_v_elems,
                lr_body,
                beta2,
                eps1,
                clip_th,
                wd,
                step,
                seed,
                use_master_lo,
                disk_lo.as_deref_mut(),
                backend,
                cpu_dw_scratch,
            )?;
            sum_body_grms += g;
            sum_body_clip += c;
            n_body_updated += n;
        }
    }
    drop(loop_ckpts);
    drop(d_out_loop);

    // Step LoopCtrls via AdamW AFTER Sweep 2 finishes reading pre-update `ctrls`!
    let loop_grad_norm = loop_opt.step(ctrls, &loop_grads, cfg_step.lr_loop, cfg_step.lr_loop);

    // -------------------------------------------------------------------------
    // Phase B4: Prelude backward (`loop_start - 1` down to `l_start`)
    // -------------------------------------------------------------------------
    if need_prelude_bwd {
        for l in (prelude_bwd_start..loop_start).rev() {
            let p_idx = l - prelude_bwd_start;
            let t_idx = l - tail.start_layer;
            let in_band = l >= l_start && l <= l_end;
            let need_dx_further = l > prelude_bwd_start;

            let mut vcs = Vec::with_capacity(k_batch);
            let mut lgrads = Vec::with_capacity(k_batch);
            let mut visit_t = Vec::with_capacity(k_batch);

            for bi in 0..k_batch {
                let t = batch_t[bi];
                let x_in = std::mem::take(&mut prelude_ckpts[bi][p_idx]).decode();
                let (_, vc) = forward_loop_layer_inner(
                    &tail.cfg,
                    &tail.layers[t_idx],
                    l,
                    t,
                    &x_in,
                    None,
                    backend,
                )?;
                let mut lg = backward_loop_layer_visit(
                    &tail.cfg,
                    &tail.layers[t_idx],
                    l,
                    t,
                    &vc,
                    &d_x_prelude[bi],
                    need_dx_further,
                    in_band && need_o_target,
                    in_band && need_pre_o_targets,
                    None,
                    backend,
                )?;
                if need_dx_further {
                    d_x_prelude[bi] = lg.d_x_in.take().unwrap();
                }
                vcs.push(vc);
                lgrads.push(lg);
                visit_t.push(t);
            }

            if in_band {
                let (g, c, n) = apply_layer_adafactor_updates(
                    &mut tail.layers[t_idx],
                    &mut body_opt.layers[t_idx],
                    &vcs,
                    &lgrads,
                    &visit_t,
                    opt_run_id,
                    total_v_elems,
                    lr_body,
                    beta2,
                    eps1,
                    clip_th,
                    wd,
                    step,
                    seed,
                    use_master_lo,
                    disk_lo.as_deref_mut(),
                    backend,
                    cpu_dw_scratch,
                )?;
                sum_body_grms += g;
                sum_body_clip += c;
                n_body_updated += n;
            }
        }
    }

    let loop_bwd_sec = t_phase_b2.elapsed().as_secs_f64();
    if step == 1 {
        eprintln!(
            "glimmer-full-sft(prof) step=1 fwd_body={fwd_body_sec:.2}s head={head_sec:.2}s coda_bwd={coda_bwd_sec:.2}s loop_bwd={loop_bwd_sec:.2}s"
        );
    }

    let ce_p2 = sum_ce_p2 * inv_total_sup;
    let ce_p3 = sum_ce_p3 * inv_total_sup;
    let kl_p2 = sum_kl_p2 * inv_total_sup;
    let kl_p3 = sum_kl_p3 * inv_total_sup;
    let weighted_ce = w2 * ce_p2 + w3 * ce_p3;
    let weighted_kl = w2 * kl_p2 + w3 * kl_p3;

    Ok(LoopUnfrozenStepMetrics {
        ce_p2,
        ce_p3,
        weighted_ce,
        kl_p2,
        kl_p3,
        weighted_kl,
        n_sup: total_sup,
        mean_body_grad_rms: if n_body_updated > 0 {
            sum_body_grms / (n_body_updated as f64)
        } else {
            0.0
        },
        mean_body_clip_scale: if n_body_updated > 0 {
            sum_body_clip / (n_body_updated as f64)
        } else {
            1.0
        },
        loop_grad_norm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::body::{tail_compute_ref_sup_in_on, GlimmerBody};
    use crate::glimmer::unfrozen::UnfrozenTargets;
    use rand_chacha::ChaCha8Rng;

    fn make_row(cfg: &GlimmerConfig, seed: u64) -> CachedHiddenRow {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let ids = vec![1u32, 5, 9, 12, 3, 7, 15, 2];
        let loss_mask = vec![false, false, true, true, true, true, true, false];
        let mut h_bf16 = Vec::with_capacity(ids.len() * cfg.hidden_size);
        for _ in 0..ids.len() * cfg.hidden_size {
            let v = ((rng.next_u32() as f64 / u32::MAX as f64) - 0.5) * 0.4;
            h_bf16.push(bf16::from_f32(v as f32).to_bits());
        }
        CachedHiddenRow {
            ids,
            loss_mask,
            h_bf16,
        }
    }

    #[test]
    fn closed_init_is_bit_identical_across_passes_and_exports_gguf_and_safetensors() {
        let cfg = GlimmerConfig::tiny(); // 4 layers: L0 prelude, L1..3 loop, L3 coda
        let body = GlimmerBody::random_seeded(cfg.clone(), 101);
        let tail = GlimmerTail::from_body(&body, 0);
        let ctrls = GlimmerLoopCtrls::init_closed(1, 3, 4, cfg.hidden_size, 77).unwrap();
        let row = make_row(&cfg, 11);
        let h0 = decode_bf16_vec(&row.h_bf16);
        let ref_sup = tail_compute_ref_sup_in_on(
            &tail.cfg,
            0,
            &tail.layers,
            &tail.output_norm,
            &row.ids,
            &row.loss_mask,
            &h0,
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();

        let ev = eval_loop_unfrozen_passes_on(
            &tail,
            &ctrls,
            &row,
            3,
            Some(&ref_sup),
            GlimmerBackend::Cpu,
        )
        .unwrap();
        assert_eq!(
            ev.ce_p1.to_bits(),
            ev.ce_p2.to_bits(),
            "closed init pass 2 must equal pass 1 bit-for-bit: {} vs {}",
            ev.ce_p1,
            ev.ce_p2
        );
        assert_eq!(
            ev.ce_p1.to_bits(),
            ev.ce_p3.to_bits(),
            "closed init pass 3 must equal pass 1 bit-for-bit: {} vs {}",
            ev.ce_p1,
            ev.ce_p3
        );
        assert!(ev.kl_p3 < 1e-12, "closed init KL must be 0, got {}", ev.kl_p3);

        // Roundtrip both GGUF sidecar and safetensors
        let tmp = tempfile::tempdir().unwrap();
        let gguf_p = tmp.path().join("loop.gguf");
        let st_p = tmp.path().join("loop_ctrls.safetensors");
        let sha = ctrls.export_sidecar_gguf(&gguf_p, "muse_glimmer", 3).unwrap();
        assert_eq!(sha.len(), 64);
        ctrls.save_safetensors(&st_p).unwrap();

        let mut c2 = GlimmerLoopCtrls::init_closed(1, 3, 4, cfg.hidden_size, 999).unwrap();
        c2.load_from_sidecar_gguf(&gguf_p).unwrap();
        assert_eq!(c2.layers[&1].down[0], ctrls.layers[&1].down[0]);

        let mut c3 = GlimmerLoopCtrls::init_closed(1, 3, 4, cfg.hidden_size, 888).unwrap();
        c3.load_safetensors(&st_p).unwrap();
        assert_eq!(c3.layers[&2].down[3], ctrls.layers[&2].down[3]);
    }

    #[test]
    fn loop_ctrl_and_whole_unfrozen_gradients_match_finite_differences_and_disk_master_lo() {
        let cfg = GlimmerConfig::tiny(); // 4 layers: L0 prelude, [L1, L2) loop, L3 coda
        let body = GlimmerBody::random_seeded(cfg.clone(), 2026);
        let row = make_row(&cfg, 55);
        let h0 = decode_bf16_vec(&row.h_bf16);
        let ref_sup = tail_compute_ref_sup_in_on(
            &cfg,
            0,
            &body.layers,
            &body.output_norm,
            &row.ids,
            &row.loss_mask,
            &h0,
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();

        // Seed non-zero gain/forget/query so ALL 4 controller parameter families (query, down, gain, forget)
        // AND all 4 transformer zones (prelude L0, shared loop L1..3, coda L3) have active gradients!
        let mut ctrls = GlimmerLoopCtrls::init_closed(1, 3, 4, cfg.hidden_size, 42).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(314);
        for lc in ctrls.layers.values_mut() {
            for q in &mut lc.query {
                *q = ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 0.3;
            }
            for c in 0..N_CTRL {
                for g in &mut lc.gain[c] {
                    *g = ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 0.25;
                }
                for f in &mut lc.forget[c] {
                    *f = ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 0.25;
                }
            }
        }

        let w2 = 0.35;
        let w3 = 0.65;
        let kl_beta = 0.08;
        let eval_obj = |t: &GlimmerTail, c: &GlimmerLoopCtrls| -> f64 {
            let ev = eval_loop_unfrozen_passes_on(
                t,
                c,
                &row,
                3,
                Some(&ref_sup),
                GlimmerBackend::Cpu,
            )
            .unwrap();
            w2 * (ev.ce_p2 + kl_beta * ev.kl_p2) + w3 * (ev.ce_p3 + kl_beta * ev.kl_p3)
        };

        // 1. Check exact controller gradients by running with lr_body = 0.0 and tiny SGD-probe via finite diff:
        //    even better, test messages_bwd + control_bwd + stack_norm_states_bwd end-to-end by comparing
        //    directional derivative <g, delta> vs (L(c + eps) - L(c - eps)) / (2 * eps)!
        {
            let mut tail_probe = GlimmerTail::from_body(&body, 0);
            let mut bopt = GlimmerUnfrozenAdaFactor::new(
                &tail_probe,
                0,
                3,
                UnfrozenTargets::all(),
                0.0,
                1.0,
                7,
            )
            .unwrap();
            // Capture exact pre-clip loop_grads by stepping with max_grad_norm = 1e9 and reading AdamW's first moment `m / (1 - b1)`!
            let mut lopt = GlimmerLoopOpt::new(&ctrls, 0.0, 1e9);
            let mut ctrls_stepped = ctrls.clone();
            let mut scratch = Vec::new();
            run_glimmer_loop_unfrozen_batch_step_on(
                &mut tail_probe,
                &mut ctrls_stepped,
                &[&row],
                &mut bopt,
                &mut lopt,
                &LoopUnfrozenStepConfig {
                    lr_body: 0.0,
                    lr_loop: 0.0,
                    kl_beta,
                    passes: 3,
                    w2,
                    need_kl_metric: true,
                },
                &[Some(&ref_sup)],
                GlimmerBackend::Cpu,
                None,
                &mut scratch,
            )
            .unwrap();

            let tail_clean = GlimmerTail::from_body(&body, 0);
            let eps = 1e-3f32;
            // Query gradient on L1 (state index 0 in opt_query, m = 0.1 * g)
            for q_idx in [0usize, 5, cfg.hidden_size + 2] {
                let an_g = (lopt.opt_query.state[0].m[q_idx] as f64) / 0.1;
                let mut cp = ctrls.clone();
                let mut cm = ctrls.clone();
                cp.layers.get_mut(&1).unwrap().query[q_idx] += eps;
                cm.layers.get_mut(&1).unwrap().query[q_idx] -= eps;
                let fd = (eval_obj(&tail_clean, &cp) - eval_obj(&tail_clean, &cm)) / (2.0 * eps as f64);
                let denom = an_g.abs().max(fd.abs()).max(3e-4);
                assert!(
                    (an_g - fd).abs() / denom < 3e-2,
                    "query[{q_idx}] grad mismatch: an={an_g:.6e} fd={fd:.6e}"
                );
            }
            // Down / Gain / Forget gradients on L1 site 0 ("q") and L2 site 3 ("ffn")
            // Layout in opt_ctrl: per layer 4 sites * (down, gain, forget) = 12 entries/layer.
            for (layer_id, site, kind, state_slot, elem_idx) in [
                (1usize, 0usize, "down", 0usize, 3usize),
                (1usize, 0usize, "gain", 1usize, 2usize),
                (1usize, 0usize, "forget", 2usize, 4usize),
                (2usize, 3usize, "down", 12 + 3 * 3, 5usize),
                (2usize, 3usize, "gain", 12 + 3 * 3 + 1, 1usize),
                (2usize, 3usize, "forget", 12 + 3 * 3 + 2, 3usize),
            ] {
                let an_g = (lopt.opt_ctrl.state[state_slot].m[elem_idx] as f64) / 0.1;
                let mut cp = ctrls.clone();
                let mut cm = ctrls.clone();
                let mutate = |c_obj: &mut GlimmerLoopCtrls, delta: f32| {
                    let lc = c_obj.layers.get_mut(&layer_id).unwrap();
                    match kind {
                        "down" => lc.down[site][elem_idx] += delta,
                        "gain" => lc.gain[site][elem_idx] += delta,
                        "forget" => lc.forget[site][elem_idx] += delta,
                        _ => unreachable!(),
                    }
                };
                mutate(&mut cp, eps);
                mutate(&mut cm, -eps);
                let fd = (eval_obj(&tail_clean, &cp) - eval_obj(&tail_clean, &cm)) / (2.0 * eps as f64);
                let denom = an_g.abs().max(fd.abs()).max(3e-4);
                assert!(
                    (an_g - fd).abs() / denom < 3e-2,
                    "L{layer_id} site={site} {kind}[{elem_idx}] grad mismatch: an={an_g:.6e} fd={fd:.6e}"
                );
            }
        }

        // 2. Verify joint whole-52L-style unfrozen (`L0..=3`, `--targets all` = all 8 projections across
        //    prelude L0, shared loop L1..3, and coda L3) + closed-init LoopCtrls with DiskMasterLo
        //    matches in-RAM Split-FP32 bit-for-bit, opens gates off zero, and drops multi-pass objective!
        let tmp = tempfile::tempdir().unwrap();
        let mut tail_ram = GlimmerTail::from_body(&body, 0);
        let mut tail_disk = GlimmerTail::from_body(&body, 0);
        let mut ctrls_ram = GlimmerLoopCtrls::init_closed(1, 3, 4, cfg.hidden_size, 77).unwrap();
        let mut ctrls_disk = ctrls_ram.clone();
        let mut bopt_ram = GlimmerUnfrozenAdaFactor::new(
            &tail_ram,
            0,
            3,
            UnfrozenTargets::all(),
            0.0,
            1.0,
            42,
        )
        .unwrap();
        let mut bopt_disk = GlimmerUnfrozenAdaFactor::new(
            &tail_disk,
            0,
            3,
            UnfrozenTargets::all(),
            0.0,
            1.0,
            42,
        )
        .unwrap();
        let mut dlo =
            DiskMasterLo::new(&tmp.path().join("master_lo.bin"), &tail_disk, &bopt_disk, true)
                .unwrap();
        let mut lopt_ram = GlimmerLoopOpt::new(&ctrls_ram, 0.0, 1.0);
        let mut lopt_disk = GlimmerLoopOpt::new(&ctrls_disk, 0.0, 1.0);

        let obj0 = eval_obj(&tail_ram, &ctrls_ram);
        let r2 = make_row(&cfg, 66);
        let scfg = LoopUnfrozenStepConfig {
            lr_body: 3e-3,
            lr_loop: 1e-2,
            kl_beta,
            passes: 3,
            w2,
            need_kl_metric: true,
        };
        let mut scratch = Vec::new();
        for _ in 0..6 {
            let m_ram = run_glimmer_loop_unfrozen_batch_step_on(
                &mut tail_ram,
                &mut ctrls_ram,
                &[&row, &r2],
                &mut bopt_ram,
                &mut lopt_ram,
                &scfg,
                &[Some(&ref_sup), None],
                GlimmerBackend::Cpu,
                None,
                &mut scratch,
            )
            .unwrap();
            let m_disk = run_glimmer_loop_unfrozen_batch_step_on(
                &mut tail_disk,
                &mut ctrls_disk,
                &[&row, &r2],
                &mut bopt_disk,
                &mut lopt_disk,
                &scfg,
                &[Some(&ref_sup), None],
                GlimmerBackend::Cpu,
                Some(&mut dlo),
                &mut scratch,
            )
            .unwrap();
            assert_eq!(
                m_ram.weighted_ce.to_bits(),
                m_disk.weighted_ce.to_bits(),
                "DiskMasterLo must match in-RAM Split-FP32 bit-for-bit"
            );
        }
        // Every single layer's BF16 weights must match bit-for-bit between RAM and DiskMasterLo!
        for l in 0..4 {
            assert_eq!(&*tail_ram.layers[l].q_proj.data, &*tail_disk.layers[l].q_proj.data);
            assert_eq!(&*tail_ram.layers[l].ff_down_proj.data, &*tail_disk.layers[l].ff_down_proj.data);
        }
        let obj1 = eval_obj(&tail_disk, &ctrls_disk);
        assert!(obj1 < obj0 - 0.1, "expected multi-pass obj drop: {obj0:.4} -> {obj1:.4}");
        let gstats = ctrls_disk.stats();
        assert!(
            gstats.iter().all(|g| g.gain_rms > 0.0 && g.forget_rms > 0.0 && g.query_frob > 0.0),
            "expected gain, forget, and query to all open off zero: {gstats:?}"
        );
    }

    #[test]
    fn loop_only_lr_zero_and_o_proj_only_targets_succeed_cleanly() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 91);
        let row = make_row(&cfg, 92);
        let o_only = UnfrozenTargets::o_proj_only();

        // 1. Pure loop-only (`lr_body == 0.0`) with `--targets o_proj` must not touch base weights
        //    or crash on empty `d_ao`, while still updating LoopCtrls.
        let mut tail0 = GlimmerTail::from_body(&body, 0);
        let orig_o = tail0.layers[1].o_proj.data.to_vec();
        let mut ctrls0 = GlimmerLoopCtrls::init_closed(1, 3, 4, cfg.hidden_size, 93).unwrap();
        let mut bopt0 =
            GlimmerUnfrozenAdaFactor::new(&tail0, 1, 2, o_only.clone(), 0.0, 1.0, 42).unwrap();
        let mut lopt0 = GlimmerLoopOpt::new(&ctrls0, 0.0, 1.0);
        let mut scratch = Vec::new();
        let m0 = run_glimmer_loop_unfrozen_batch_step_on(
            &mut tail0,
            &mut ctrls0,
            &[&row],
            &mut bopt0,
            &mut lopt0,
            &LoopUnfrozenStepConfig {
                lr_body: 0.0,
                lr_loop: 1e-2,
                kl_beta: 0.1,
                passes: 4,
                w2: 0.5,
                need_kl_metric: true,
            },
            &[None],
            GlimmerBackend::Cpu,
            None,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(&*tail0.layers[1].o_proj.data, &orig_o[..]);
        assert!(m0.loop_grad_norm > 0.0, "loop_grad_norm should be > 0");

        // 2. Joint `lr_body > 0.0` with `--targets o_proj` only must compute `d_ao` cleanly in
        //    Sweep 2 without crashing on empty `d_ao`.
        let mut tail1 = GlimmerTail::from_body(&body, 0);
        let mut ctrls1 = GlimmerLoopCtrls::init_closed(1, 3, 4, cfg.hidden_size, 94).unwrap();
        let mut bopt1 =
            GlimmerUnfrozenAdaFactor::new(&tail1, 1, 2, o_only, 0.0, 1.0, 42).unwrap();
        let mut lopt1 = GlimmerLoopOpt::new(&ctrls1, 0.0, 1.0);
        let m1 = run_glimmer_loop_unfrozen_batch_step_on(
            &mut tail1,
            &mut ctrls1,
            &[&row],
            &mut bopt1,
            &mut lopt1,
            &LoopUnfrozenStepConfig {
                lr_body: 1e-2,
                lr_loop: 1e-2,
                kl_beta: 0.1,
                passes: 3,
                w2: 0.5,
                need_kl_metric: true,
            },
            &[None],
            GlimmerBackend::Cpu,
            None,
            &mut scratch,
        )
        .unwrap();
        assert!(m1.mean_body_grad_rms > 0.0, "o_proj grad_rms should be > 0");
        assert_ne!(&*tail1.layers[1].o_proj.data, &orig_o[..]);
    }
}
