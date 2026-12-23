// SPDX-License-Identifier: Apache-2.0
//! Clean-room weight-shared loop engine for Nano v3 (training + zero-grad inference).
//!
//! Architecture (defined once, composed across both `Tape<D>` training and `InferScope<D>` serving):
//! ```text
//!   prelude   : layers 0..prelude_layers run ONCE per sequence -> cached `p` [T, h]
//!   pass 1    : layers prelude_layers..loop_end_layer (bare trunk, zero loop LoRA) -> h_1
//!   pass k>=2 : h_in = p + tanh(g_res) * h_{k-1}
//!                      + (1 + tanh(g_glob)) * (W_glob_up @ (W_glob_down @ [mean(h_{k-1}), last(h_{k-1})]))
//!               layers prelude_layers..loop_end_layer (with tied B=0 loop LoRA) -> h_k
//!   coda      : layers loop_end_layer..n_layers + final_norm -> [T, h]
//! ```
//!
//! Zero-init guarantees:
//! - Pass 1 (`passes = 1`, `control_single_pass = false`) never executes loop ops -> bit-exact
//!   identical (`max |delta| == 0.0`) to a non-looped Nano v2 trunk both before and after training.
//! - At initialization (`g_res = 0`, `g_glob = 0`, `W_glob_up = 0`, `loop LoRA B = 0`), passes
//!   `K = 2, 3` and `control_single_pass = true` are bit-exact identical (`max |delta| == 0.0`)
//!   to pass 1, while `g_res`, `W_glob_up`, and `loop LoRA B` receive live gradients on step 1
//!   (avoiding the `0 * 0` saddle point via `1 + tanh(g_glob)` around `1.0`).
//! - `control_single_pass = true` applies the exact same parameter set and count in a single pass
//!   without recurrence, enabling apples-to-apples falsifier comparisons against `K = 2, 3`.

use std::collections::BTreeMap;
use std::rc::Rc;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::core::{DType, Device, Life, Op, Tape, Tensor};
use crate::lora::linear::LoraLinear;

use super::body::{Body, Cfg, Ckpt};
use super::infer::bundle::{MmapArchive, TrunkConfig};
use super::infer::{InferCtx, InferScope};
use super::lora;
use super::rope::Tables;
use super::tensors::T64;

/// Linear modules inside each looped transformer block receiving tied loop LoRA adapters.
pub const LOOP_MODULES: [&str; 5] = ["qkv", "o", "gate", "up", "down"];

/// Serializable Nano v3 loop configuration (`config.json["loop"]`).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct LoopConfig {
    /// Prelude layer count (`0..prelude_layers`), executed once and cached.
    #[serde(default = "default_prelude_layers")]
    pub prelude_layers: usize,
    /// Exclusive end layer of the looped core (`prelude_layers..loop_end_layer`).
    /// Coda runs `loop_end_layer..n_layers`.
    #[serde(default = "default_loop_end_layer")]
    pub loop_end_layer: usize,
    /// Maximum supported loop passes (`K in 1..=max_passes`).
    #[serde(default = "default_max_passes")]
    pub max_passes: usize,
    /// Default pass count used at serve time when `--loop-passes` is not passed.
    #[serde(default = "default_default_passes")]
    pub default_passes: usize,
    /// Rank of tied `B = 0` loop LoRA adapters across `prelude_layers..loop_end_layer`.
    #[serde(default = "default_rank")]
    pub rank: usize,
    /// Scaling `alpha` for tied loop LoRA (`delta = (x @ A^T @ B^T) * alpha / rank`).
    #[serde(default = "default_alpha")]
    pub alpha: f64,
    /// Enable low-rank global `[mean_pool, last_pool]` broadcast bridge on passes `k >= 2`.
    #[serde(default = "default_true")]
    pub global_bridge: bool,
    /// Bottleneck rank `r_g` of the global bridge (`W_glob_down [r_g, 2h]`, `W_glob_up [h, r_g]`).
    #[serde(default = "default_bridge_rank")]
    pub bridge_rank: usize,
    /// Exact same-parameter-count 1-pass falsifier mode (applies loop LoRA + bridge once without looping).
    #[serde(default)]
    pub control_single_pass: bool,
}

fn default_prelude_layers() -> usize { 4 }
fn default_loop_end_layer() -> usize { 12 }
fn default_max_passes() -> usize { 6 }
fn default_default_passes() -> usize { 1 }
fn default_rank() -> usize { 16 }
fn default_alpha() -> f64 { 32.0 }
fn default_true() -> bool { true }
fn default_bridge_rank() -> usize { 64 }

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            prelude_layers: default_prelude_layers(),
            loop_end_layer: default_loop_end_layer(),
            max_passes: default_max_passes(),
            default_passes: default_default_passes(),
            rank: default_rank(),
            alpha: default_alpha(),
            global_bridge: true,
            bridge_rank: default_bridge_rank(),
            control_single_pass: false,
        }
    }
}

impl LoopConfig {
    /// Validate loop geometry against a trunk with `n_layers` transformer blocks.
    pub fn validate(&self, n_layers: usize) -> Result<()> {
        if self.prelude_layers >= self.loop_end_layer {
            bail!(
                "loop config prelude_layers ({}) must be < loop_end_layer ({})",
                self.prelude_layers,
                self.loop_end_layer
            );
        }
        if self.loop_end_layer > n_layers {
            bail!(
                "loop config loop_end_layer ({}) exceeds trunk n_layers ({n_layers})",
                self.loop_end_layer
            );
        }
        if self.max_passes == 0 {
            bail!("loop config max_passes must be >= 1");
        }
        if self.default_passes == 0 || self.default_passes > self.max_passes {
            bail!(
                "loop config default_passes ({}) must be in 1..={}",
                self.default_passes,
                self.max_passes
            );
        }
        if self.control_single_pass && self.default_passes != 1 {
            bail!(
                "loop config default_passes ({}) must be 1 when control_single_pass is true",
                self.default_passes
            );
        }
        if self.rank == 0 {
            bail!("loop config rank must be >= 1");
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            bail!("loop config alpha must be finite > 0, got {}", self.alpha);
        }
        if self.global_bridge && self.bridge_rank == 0 {
            bail!("loop config bridge_rank must be >= 1 when global_bridge is enabled");
        }
        Ok(())
    }

    /// Resolve an optional runtime `--loop-passes` request against this config.
    pub fn resolve_passes(&self, requested: Option<usize>) -> Result<usize> {
        let p = requested.unwrap_or(self.default_passes);
        if p == 0 || p > self.max_passes {
            bail!("requested loop_passes ({p}) must be in 1..={}", self.max_passes);
        }
        if self.control_single_pass && p > 1 {
            bail!("loop_passes ({p}) > 1 is invalid when control_single_pass is true");
        }
        Ok(p)
    }

    /// LoRA scale factor `alpha / rank`.
    pub fn lora_scale(&self) -> f64 {
        self.alpha / self.rank as f64
    }

    /// Expected parameter count for a given trunk geometry (identical for looped vs `control_single_pass`).
    pub fn expected_param_count(&self, cfg: &Cfg) -> Result<usize> {
        self.validate(cfg.layers)?;
        let h = cfg.hidden;
        let mut total = 1usize; // loop.g_res
        if self.global_bridge {
            let two_h = h.checked_mul(2).context("loop param count overflow (2*h)")?;
            let down_n = self.bridge_rank.checked_mul(two_h).context("loop param count overflow (glob_down)")?;
            let up_n = h.checked_mul(self.bridge_rank).context("loop param count overflow (glob_up)")?;
            total = total
                .checked_add(1)
                .and_then(|v| v.checked_add(down_n))
                .and_then(|v| v.checked_add(up_n))
                .context("loop param count overflow (global_bridge)")?;
        }
        for _i in self.prelude_layers..self.loop_end_layer {
            for m in LOOP_MODULES {
                let (fin, fout) = lora::shape(cfg, m)?;
                let a_n = self.rank.checked_mul(fin).context("loop param count overflow (lora A)")?;
                let b_n = fout.checked_mul(self.rank).context("loop param count overflow (lora B)")?;
                total = total
                    .checked_add(a_n)
                    .and_then(|v| v.checked_add(b_n))
                    .context("loop param count overflow (lora)")?;
            }
        }
        Ok(total)
    }
}

/// Global `[mean_pool, last_pool]` broadcast bridge parameters on a `Tape<D>`.
#[derive(Clone)]
pub struct GlobalBridgeParams {
    /// `[1]` scalar gate (init `0.0`; effective scale `1 + tanh(g_glob)`).
    pub g_glob: Tensor,
    /// `[bridge_rank, 2 * h]` down-projection (Kaiming uniform init).
    pub down: Tensor,
    /// `[h, bridge_rank]` up-projection (zero init so step 0 is exact identity).
    pub up: Tensor,
}

/// Trainable Nano v3 loop parameters held as persistent leaves on a `Tape<D>`.
#[derive(Clone)]
pub struct LoopParams {
    pub cfg: LoopConfig,
    pub hidden: usize,
    /// `[1]` scalar residual anchor gate (`p + tanh(g_res) * h_prev`, init `0.0`).
    pub g_res: Tensor,
    /// Optional global context bridge (`[mean, last]` -> `[h]` broadcast across tokens).
    pub glob: Option<GlobalBridgeParams>,
    /// Tied loop LoRA tensors keyed `"b{i}_{m}_A"` / `"b{i}_{m}_B"` for `i in prelude..loop_end`.
    pub lora: BTreeMap<String, Tensor>,
    /// Frozen constant `[h, 1]` filled with `1.0` for parallel `[h]` scalar broadcast.
    ones_h1: Tensor,
    /// Frozen constant `[1]` filled with `1.0` for `1.0 + tanh(g_glob)`.
    ones_1: Tensor,
}

impl LoopParams {
    /// Initialize zero-init loop parameters (`g_res = 0`, `g_glob = 0`, `glob_up = 0`, `B = 0`).
    pub fn birth<D: Device + 'static>(
        tape: &mut Tape<D>,
        body_cfg: &Cfg,
        loop_cfg: LoopConfig,
        seed: u64,
    ) -> Result<Self> {
        loop_cfg.validate(body_cfg.layers)?;
        let h = body_cfg.hidden;
        let mut weights = BTreeMap::new();
        weights.insert("loop.g_res".to_string(), T64 { shape: vec![1], data: vec![0.0] });
        if loop_cfg.global_bridge {
            weights.insert("loop.g_glob".to_string(), T64 { shape: vec![1], data: vec![0.0] });
            let ldown = LoraLinear::new(
                "loop.glob_down",
                2 * h,
                h,
                loop_cfg.bridge_rank,
                1.0,
                seed.wrapping_add(1337),
            )
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
            weights.insert(
                "loop.glob_down.weight".to_string(),
                T64 {
                    shape: vec![loop_cfg.bridge_rank, 2 * h],
                    data: ldown.a().data.iter().map(|&v| v as f64).collect(),
                },
            );
            weights.insert(
                "loop.glob_up.weight".to_string(),
                T64 {
                    shape: vec![h, loop_cfg.bridge_rank],
                    data: vec![0.0; h * loop_cfg.bridge_rank],
                },
            );
        }
        let mut idx = 0u64;
        for i in loop_cfg.prelude_layers..loop_cfg.loop_end_layer {
            for m in LOOP_MODULES {
                let (fin, fout) = lora::shape(body_cfg, m)?;
                let ll = LoraLinear::new(
                    format!("loop.b{i}_{m}"),
                    fin,
                    fout,
                    loop_cfg.rank,
                    loop_cfg.alpha as f32,
                    seed.wrapping_add(idx.wrapping_mul(31) + 7),
                )
                .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                weights.insert(
                    format!("loop.b{i}_{m}_A"),
                    T64 {
                        shape: vec![loop_cfg.rank, fin],
                        data: ll.a().data.iter().map(|&v| v as f64).collect(),
                    },
                );
                weights.insert(
                    format!("loop.b{i}_{m}_B"),
                    T64 {
                        shape: vec![fout, loop_cfg.rank],
                        data: vec![0.0; fout * loop_cfg.rank],
                    },
                );
                idx += 1;
            }
        }
        Self::load(tape, body_cfg, loop_cfg, &weights, "", true)
    }

    /// Load loop parameters from a `T64` weight map (keys `{prefix}loop.*`) onto `tape`.
    pub fn load<D: Device + 'static>(
        tape: &mut Tape<D>,
        body_cfg: &Cfg,
        loop_cfg: LoopConfig,
        weights: &BTreeMap<String, T64>,
        prefix: &str,
        trainable: bool,
    ) -> Result<Self> {
        loop_cfg.validate(body_cfg.layers)?;
        let h = body_cfg.hidden;
        let get = |name: &str, want: &[usize]| -> Result<&T64> {
            let full = format!("{prefix}{name}");
            let t = weights
                .get(&full)
                .with_context(|| format!("missing loop tensor {full}"))?;
            if t.shape != want {
                bail!("loop tensor {full}: shape {:?} != expected {want:?}", t.shape);
            }
            Ok(t)
        };

        let g_res_w = get("loop.g_res", &[1])?;
        let g_res = tape.leaf("loop.g_res", &[1], DType::F32, &g_res_w.data, Life::Persistent, trainable)?;

        let glob = if loop_cfg.global_bridge {
            let g_glob_w = get("loop.g_glob", &[1])?;
            let down_w = get("loop.glob_down.weight", &[loop_cfg.bridge_rank, 2 * h])?;
            let up_w = get("loop.glob_up.weight", &[h, loop_cfg.bridge_rank])?;
            Some(GlobalBridgeParams {
                g_glob: tape.leaf("loop.g_glob", &[1], DType::F32, &g_glob_w.data, Life::Persistent, trainable)?,
                down: tape.leaf(
                    "loop.glob_down.weight",
                    &[loop_cfg.bridge_rank, 2 * h],
                    DType::F32,
                    &down_w.data,
                    Life::Persistent,
                    trainable,
                )?,
                up: tape.leaf(
                    "loop.glob_up.weight",
                    &[h, loop_cfg.bridge_rank],
                    DType::F32,
                    &up_w.data,
                    Life::Persistent,
                    trainable,
                )?,
            })
        } else {
            None
        };

        let mut lora_map = BTreeMap::new();
        for i in loop_cfg.prelude_layers..loop_cfg.loop_end_layer {
            for m in LOOP_MODULES {
                let (fin, fout) = lora::shape(body_cfg, m)?;
                for (side, want) in [("A", vec![loop_cfg.rank, fin]), ("B", vec![fout, loop_cfg.rank])] {
                    let short = format!("b{i}_{m}_{side}");
                    let key = format!("loop.{short}");
                    let w = get(&key, &want)?;
                    let t = tape.leaf(&key, &want, DType::F32, &w.data, Life::Persistent, trainable)?;
                    lora_map.insert(short, t);
                }
            }
        }

        let ones_h1 = tape.leaf("loop.ones_h1", &[h, 1], DType::F32, &vec![1.0; h], Life::Persistent, false)?;
        let ones_1 = tape.leaf("loop.ones_1", &[1], DType::F32, &[1.0], Life::Persistent, false)?;

        Ok(Self {
            cfg: loop_cfg,
            hidden: h,
            g_res,
            glob,
            lora: lora_map,
            ones_h1,
            ones_1,
        })
    }

    /// Canonical ordered list of `(name, tensor)` pairs for optimizer registration and saving.
    pub fn named_params(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        out.push(("loop.g_res".to_string(), self.g_res.clone()));
        if let Some(ref gb) = self.glob {
            out.push(("loop.g_glob".to_string(), gb.g_glob.clone()));
            out.push(("loop.glob_down.weight".to_string(), gb.down.clone()));
            out.push(("loop.glob_up.weight".to_string(), gb.up.clone()));
        }
        for i in self.cfg.prelude_layers..self.cfg.loop_end_layer {
            for m in LOOP_MODULES {
                for side in ["A", "B"] {
                    let short = format!("b{i}_{m}_{side}");
                    out.push((format!("loop.{short}"), self.lora[&short].clone()));
                }
            }
        }
        out
    }

    /// Total number of scalar trainable parameters in this loop module.
    pub fn param_count(&self) -> usize {
        self.named_params()
            .iter()
            .map(|(_, t)| t.shape.iter().product::<usize>())
            .sum()
    }
}

/// Output of `encode_looped` on a training `Tape<D>`.
pub struct LoopEncodeOut {
    /// Bare pass-1 output `[T, h]` (after coda + `final_norm`), populated when `need_bare_out` or `passes == 1`.
    pub bare_out: Option<Tensor>,
    /// Requested pass outputs `(pass_idx_1based, [T, h])` (after coda + `final_norm`).
    pub pass_outs: Vec<(usize, Tensor)>,
}

/// Compute the looped pass input on `tape`:
/// `h_in = prelude + tanh(g_res) * h_prev + (1 + tanh(g_glob)) * bridge([mean(h_prev), last(h_prev)])`.
pub fn mix_pass_input<D: Device + 'static>(
    tape: &mut Tape<D>,
    lp: &LoopParams,
    prelude: &Tensor,
    h_prev: &Tensor,
) -> Result<Tensor> {
    let (t, h) = match h_prev.shape[..] {
        [t, h] if t >= 1 && h == lp.hidden => (t, h),
        _ => bail!("mix_pass_input expects h_prev [T>=1, {}], got {:?}", lp.hidden, h_prev.shape),
    };
    if prelude.shape != h_prev.shape {
        bail!(
            "mix_pass_input prelude {:?} != h_prev {:?}",
            prelude.shape,
            h_prev.shape
        );
    }

    // Broadcast scalar tanh(g_res) via [h, 1] * [1] -> [h], then [T, h] * [h] (parallel across h in backward)
    let g_res_t = tape.op(Op::Softcap { cap: 1.0 }, &[&lp.g_res])?;
    let g_res_h1 = tape.op(Op::Mul, &[&lp.ones_h1, &g_res_t])?;
    let g_res_h = tape.op(Op::Reshape { shape: Rc::from(vec![h]) }, &[&g_res_h1])?;
    let res_part = tape.op(Op::Mul, &[h_prev, &g_res_h])?;
    let mut h_in = tape.op(Op::Add, &[prelude, &res_part])?;

    if let Some(ref gb) = lp.glob {
        let mean_h = tape.op(Op::MeanRows, &[h_prev])?; // [h]
        let mean_1h = tape.op(Op::Reshape { shape: Rc::from(vec![1, h]) }, &[&mean_h])?;
        let last_1h = tape.op(Op::GetRows { ids: Rc::from(vec![(t - 1) as u32]) }, &[h_prev])?;
        let s_prev = tape.op(Op::Concat, &[&mean_1h, &last_1h])?; // [1, 2h]
        let z = tape.op(Op::Matmul { ta: false, tb: true }, &[&s_prev, &gb.down])?; // [1, r_g]
        let b_1h = tape.op(Op::Matmul { ta: false, tb: true }, &[&z, &gb.up])?; // [1, h]
        let b_h1 = tape.op(Op::Reshape { shape: Rc::from(vec![h, 1]) }, &[&b_1h])?;
        let g_glob_t = tape.op(Op::Softcap { cap: 1.0 }, &[&gb.g_glob])?; // tanh(g_glob) in (-1, 1)
        let scale_g = tape.op(Op::Add, &[&lp.ones_1, &g_glob_t])?; // 1 + tanh(g_glob) in (0, 2)
        let b_scaled_h1 = tape.op(Op::Mul, &[&b_h1, &scale_g])?;
        let b_scaled_h = tape.op(Op::Reshape { shape: Rc::from(vec![h]) }, &[&b_scaled_h1])?;
        h_in = tape.op(Op::Add, &[&h_in, &b_scaled_h])?;
    }
    Ok(h_in)
}

/// Multi-pass looped forward over `Body` on `Tape<D>` with prelude caching and optional per-pass coda outputs.
///
/// - When `passes == 1 && !lp.cfg.control_single_pass`, executes the exact single-pass Nano v2 trunk
///   (zero loop ops, bit-exact identity).
/// - When `lp.cfg.control_single_pass`, runs prelude once, applies `mix_pass_input(p, p)` + tied loop LoRA
///   in a single pass over `prelude..loop_end`, then coda + `final_norm` (`pass_outs = [(1, out)]`).
/// - When `passes >= 2` (looped mode), runs prelude once, pass 1 bare core (`h_core_1`), then passes
///   `2..=passes` with `mix_pass_input(p, h_prev)` + tied loop LoRA, emitting coda + `final_norm` outputs
///   for every pass index in `read_passes`.
#[allow(clippy::too_many_arguments)]
pub fn encode_looped<D: Device + 'static>(
    tape: &mut Tape<D>,
    body: &Body,
    lp: &LoopParams,
    ids: &[u32],
    tables: &Tables,
    tag: &str,
    passes: usize,
    read_passes: &[usize],
    need_bare_out: bool,
    ckpt: Ckpt,
) -> Result<LoopEncodeOut> {
    lp.cfg.validate(body.cfg.layers)?;
    if passes == 0 || passes > lp.cfg.max_passes {
        bail!("encode_looped passes ({passes}) must be in 1..={}", lp.cfg.max_passes);
    }
    if lp.cfg.control_single_pass && passes > 1 {
        bail!("encode_looped passes ({passes}) > 1 is invalid in control_single_pass mode");
    }

    let (x0, cos, sin, rot) = body.embed_and_rope(tape, ids, tables, tag)?;
    let pre_end = lp.cfg.prelude_layers;
    let loop_end = lp.cfg.loop_end_layer;
    let n_layers = body.cfg.layers;

    // Fast path: standard 1-pass bare trunk (bit-identical to Nano v2.0)
    if passes == 1 && !lp.cfg.control_single_pass {
        let h_all = body.encode_range(tape, x0, 0..n_layers, &cos, &sin, &rot, None, 0.0, ckpt)?;
        let out = body.apply_final_norm(tape, &h_all)?;
        let mut pass_outs = Vec::new();
        if read_passes.contains(&1) {
            pass_outs.push((1, out.clone()));
        }
        return Ok(LoopEncodeOut {
            bare_out: Some(out),
            pass_outs,
        });
    }

    // 1) Prelude runs ONCE and is cached across passes
    let prelude = body.encode_range(tape, x0, 0..pre_end, &cos, &sin, &rot, None, 0.0, ckpt)?;

    // 2) Control 1-pass falsifier mode: exact same parameter budget without recurrence
    if lp.cfg.control_single_pass {
        let bare_out = if need_bare_out {
            let h_bare = body.encode_range(tape, prelude.clone(), pre_end..n_layers, &cos, &sin, &rot, None, 0.0, ckpt)?;
            Some(body.apply_final_norm(tape, &h_bare)?)
        } else {
            None
        };
        let h_in = mix_pass_input(tape, lp, &prelude, &prelude)?;
        let h_core = body.encode_range(
            tape,
            h_in,
            pre_end..loop_end,
            &cos,
            &sin,
            &rot,
            Some(&lp.lora),
            lp.cfg.lora_scale(),
            ckpt,
        )?;
        let h_coda = body.encode_range(tape, h_core, loop_end..n_layers, &cos, &sin, &rot, None, 0.0, ckpt)?;
        let out = body.apply_final_norm(tape, &h_coda)?;
        let pass_outs = if read_passes.is_empty() || read_passes.contains(&1) {
            vec![(1, out)]
        } else {
            Vec::new()
        };
        return Ok(LoopEncodeOut { bare_out, pass_outs });
    }

    // 3) Looped mode (passes >= 2): pass 1 bare core
    let h_core_1 = body.encode_range(tape, prelude.clone(), pre_end..loop_end, &cos, &sin, &rot, None, 0.0, ckpt)?;
    let mut pass_outs = Vec::new();
    let bare_out = if need_bare_out || read_passes.contains(&1) {
        let h_coda_1 = body.encode_range(tape, h_core_1.clone(), loop_end..n_layers, &cos, &sin, &rot, None, 0.0, ckpt)?;
        let out_1 = body.apply_final_norm(tape, &h_coda_1)?;
        if read_passes.contains(&1) {
            pass_outs.push((1, out_1.clone()));
        }
        Some(out_1)
    } else {
        None
    };

    // 4) Passes 2..=passes with prelude anchor, global context bridge, and tied loop LoRA
    let ar = lp.cfg.lora_scale();
    let mut h_prev = h_core_1;
    for pass_idx in 2..=passes {
        let h_in = mix_pass_input(tape, lp, &prelude, &h_prev)?;
        let h_core = body.encode_range(
            tape,
            h_in,
            pre_end..loop_end,
            &cos,
            &sin,
            &rot,
            Some(&lp.lora),
            ar,
            ckpt,
        )?;
        h_prev = h_core;
        if read_passes.contains(&pass_idx) {
            let h_coda = body.encode_range(tape, h_prev.clone(), loop_end..n_layers, &cos, &sin, &rot, None, 0.0, ckpt)?;
            let out = body.apply_final_norm(tape, &h_coda)?;
            pass_outs.push((pass_idx, out));
        }
    }

    Ok(LoopEncodeOut { bare_out, pass_outs })
}

// ---------------------------------------------------------------------------
// Zero-grad inference weights & pass-mix helper (shared with infer::trunk)
// ---------------------------------------------------------------------------

/// Inference-only global bridge weights uploaded persistently onto `InferCtx<D>`.
pub struct GlobalBridgeInfer {
    pub g_glob: Tensor,
    pub down: Tensor,
    pub up: Tensor,
}

/// Inference-only Nano v3 loop weights uploaded persistently onto `InferCtx<D>`.
pub struct LoopInferWeights {
    pub cfg: LoopConfig,
    pub hidden: usize,
    pub g_res: Tensor,
    pub glob: Option<GlobalBridgeInfer>,
    pub lora: BTreeMap<(usize, &'static str), (Tensor, Tensor)>,
    ones_h1: Tensor,
    ones_1: Tensor,
}

impl LoopInferWeights {
    /// Load `loop.*` tensors from a memory-mapped safetensors archive onto `ctx.dev`.
    pub fn load<D: Device>(
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        trunk_cfg: &TrunkConfig,
        loop_cfg: &LoopConfig,
    ) -> Result<Self> {
        loop_cfg.validate(trunk_cfg.n_layers)?;
        let h = trunk_cfg.hidden_size;
        let body_cfg = trunk_cfg.to_body_cfg();

        let (_, g_res_data) = archive.read_f32("loop.g_res", Some(&[1]))?;
        let g_res = ctx.upload_persist("loop.g_res", &[1], &g_res_data)?;

        let glob = if loop_cfg.global_bridge {
            let (_, gg_data) = archive.read_f32("loop.g_glob", Some(&[1]))?;
            let (_, gd_data) = archive.read_f32("loop.glob_down.weight", Some(&[loop_cfg.bridge_rank, 2 * h]))?;
            let (_, gu_data) = archive.read_f32("loop.glob_up.weight", Some(&[h, loop_cfg.bridge_rank]))?;
            Some(GlobalBridgeInfer {
                g_glob: ctx.upload_persist("loop.g_glob", &[1], &gg_data)?,
                down: ctx.upload_persist("loop.glob_down.weight", &[loop_cfg.bridge_rank, 2 * h], &gd_data)?,
                up: ctx.upload_persist("loop.glob_up.weight", &[h, loop_cfg.bridge_rank], &gu_data)?,
            })
        } else {
            None
        };

        let mut lora_map = BTreeMap::new();
        for i in loop_cfg.prelude_layers..loop_cfg.loop_end_layer {
            for m in LOOP_MODULES {
                let (fin, fout) = lora::shape(&body_cfg, m)?;
                let a_name = format!("loop.b{i}_{m}_A");
                let b_name = format!("loop.b{i}_{m}_B");
                let (_, a_data) = archive.read_f32(&a_name, Some(&[loop_cfg.rank, fin]))?;
                let (_, b_data) = archive.read_f32(&b_name, Some(&[fout, loop_cfg.rank]))?;
                let a_t = ctx.upload_persist(&a_name, &[loop_cfg.rank, fin], &a_data)?;
                let b_t = ctx.upload_persist(&b_name, &[fout, loop_cfg.rank], &b_data)?;
                lora_map.insert((i, m), (a_t, b_t));
            }
        }

        let ones_h1 = ctx.upload_persist("loop.ones_h1", &[h, 1], &vec![1.0f32; h])?;
        let ones_1 = ctx.upload_persist("loop.ones_1", &[1], &[1.0f32])?;

        Ok(Self {
            cfg: loop_cfg.clone(),
            hidden: h,
            g_res,
            glob,
            lora: lora_map,
            ones_h1,
            ones_1,
        })
    }

    /// Zero-grad mirror of `mix_pass_input` on `InferScope<D>` (exact same ops & ordering).
    pub fn mix_pass_input<D: Device>(
        &self,
        scope: &mut InferScope<'_, D>,
        prelude: &Tensor,
        h_prev: &Tensor,
    ) -> Result<Tensor> {
        let (t, h) = match h_prev.shape[..] {
            [t, h] if t >= 1 && h == self.hidden => (t, h),
            _ => bail!("loop infer mix_pass_input expects [T>=1, {}], got {:?}", self.hidden, h_prev.shape),
        };
        if prelude.shape != h_prev.shape {
            bail!("loop infer prelude {:?} != h_prev {:?}", prelude.shape, h_prev.shape);
        }

        let g_res_t = scope.op(Op::Softcap { cap: 1.0 }, &[&self.g_res])?;
        let g_res_h1 = scope.op(Op::Mul, &[&self.ones_h1, &g_res_t])?;
        let g_res_h = scope.op(Op::Reshape { shape: Rc::from(vec![h]) }, &[&g_res_h1])?;
        let res_part = scope.op(Op::Mul, &[h_prev, &g_res_h])?;
        let mut h_in = scope.op(Op::Add, &[prelude, &res_part])?;

        if let Some(ref gb) = self.glob {
            let mean_h = scope.op(Op::MeanRows, &[h_prev])?;
            let mean_1h = scope.op(Op::Reshape { shape: Rc::from(vec![1, h]) }, &[&mean_h])?;
            let last_1h = scope.op(Op::GetRows { ids: Rc::from(vec![(t - 1) as u32]) }, &[h_prev])?;
            let s_prev = scope.op(Op::Concat, &[&mean_1h, &last_1h])?;
            let z = scope.op(Op::Matmul { ta: false, tb: true }, &[&s_prev, &gb.down])?;
            let b_1h = scope.op(Op::Matmul { ta: false, tb: true }, &[&z, &gb.up])?;
            let b_h1 = scope.op(Op::Reshape { shape: Rc::from(vec![h, 1]) }, &[&b_1h])?;
            let g_glob_t = scope.op(Op::Softcap { cap: 1.0 }, &[&gb.g_glob])?;
            let scale_g = scope.op(Op::Add, &[&self.ones_1, &g_glob_t])?;
            let b_scaled_h1 = scope.op(Op::Mul, &[&b_h1, &scale_g])?;
            let b_scaled_h = scope.op(Op::Reshape { shape: Rc::from(vec![h]) }, &[&b_scaled_h1])?;
            h_in = scope.op(Op::Add, &[&h_in, &b_scaled_h])?;
        }
        Ok(h_in)
    }

    /// Look up tied loop LoRA `(A, B)` for `(layer_idx, module_name)`.
    pub fn lora_pair(&self, layer_idx: usize, module: &'static str) -> Option<(&Tensor, &Tensor)> {
        self.lora.get(&(layer_idx, module)).map(|(a, b)| (a, b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuDevice;
    use crate::nano::blocks::sum_all;
    use crate::nano::rope::Dtype as RopeDtype;
    use rand_chacha::rand_core::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    fn tiny_cfg() -> Cfg {
        Cfg {
            vocab: 32,
            hidden: 16,
            layers: 4,
            heads: 2,
            kv_heads: 2,
            head_dim: 8,
            ffn: 32,
            eps: 1e-5,
            theta: 10000.0,
            qk_norm: false,
        }
    }

    fn tiny_loop_cfg(control_single_pass: bool) -> LoopConfig {
        LoopConfig {
            prelude_layers: 1,
            loop_end_layer: 3,
            max_passes: 6,
            default_passes: 1,
            rank: 4,
            alpha: 8.0,
            global_bridge: true,
            bridge_rank: 6,
            control_single_pass,
        }
    }

    fn tiny_body_weights(cfg: &Cfg, seed: u64) -> BTreeMap<String, T64> {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let mut w = BTreeMap::new();
        for name in cfg.names() {
            let shape = cfg.shape(&name).unwrap();
            let n: usize = shape.iter().product();
            let is_norm = name.contains("norm");
            let data: Vec<f64> = (0..n)
                .map(|_| {
                    let u = (rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
                    if is_norm {
                        0.9 + 0.2 * u
                    } else {
                        (u - 0.5) * 0.25
                    }
                })
                .collect();
            w.insert(name, T64 { shape, data });
        }
        w
    }

    #[test]
    fn loop_config_validation_and_param_count_parity() {
        let cfg = tiny_cfg();
        let lc_loop = tiny_loop_cfg(false);
        let lc_ctrl = tiny_loop_cfg(true);
        assert!(lc_loop.validate(cfg.layers).is_ok());
        assert!(lc_ctrl.validate(cfg.layers).is_ok());
        assert_eq!(
            lc_loop.expected_param_count(&cfg).unwrap(),
            lc_ctrl.expected_param_count(&cfg).unwrap()
        );
        assert!(lc_ctrl.resolve_passes(Some(2)).is_err());
        assert_eq!(lc_ctrl.resolve_passes(Some(1)).unwrap(), 1);
        assert_eq!(lc_loop.resolve_passes(Some(3)).unwrap(), 3);
        assert_eq!(lc_loop.resolve_passes(Some(6)).unwrap(), 6);
        assert!(lc_loop.resolve_passes(Some(0)).is_err());
        assert!(lc_loop.resolve_passes(Some(7)).is_err());

        let mut bad = lc_loop.clone();
        bad.prelude_layers = 3;
        bad.loop_end_layer = 3;
        assert!(bad.validate(cfg.layers).is_err());

        let mut bad2 = lc_loop.clone();
        bad2.loop_end_layer = 5;
        assert!(bad2.validate(cfg.layers).is_err());

        let mut bad3 = lc_loop;
        bad3.rank = 0;
        assert!(bad3.validate(cfg.layers).is_err());

        // HIGH-2: control_single_pass with default_passes != 1 must be refused
        let mut bad_ctrl = lc_ctrl;
        bad_ctrl.default_passes = 2;
        assert!(bad_ctrl.validate(cfg.layers).is_err());
    }

    #[test]
    fn pass1_and_zero_init_k2_k3_control_are_bit_identical() {
        let cfg = tiny_cfg();
        let weights = tiny_body_weights(&cfg, 101);
        let tables = Tables::new(16, cfg.head_dim, cfg.theta, RopeDtype::F32);
        let ids = [3u32, 7, 1, 14, 9, 2];

        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = Body::load(&mut tape, cfg.clone(), &weights, "", DType::F32, false).unwrap();

        let ref_t = body.encode(&mut tape, &ids, &tables, "ref").unwrap();
        let ref_v = tape.read(&ref_t).unwrap();
        tape.end_step().unwrap();

        let lp = LoopParams::birth(&mut tape, &cfg, tiny_loop_cfg(false), 42).unwrap();
        assert_eq!(lp.param_count(), lp.cfg.expected_param_count(&cfg).unwrap());

        for passes in [1usize, 2, 3, 4, 5, 6] {
            let out = encode_looped(&mut tape, &body, &lp, &ids, &tables, "lp", passes, &[passes], true, Ckpt::OFF).unwrap();
            let got = tape.read(&out.pass_outs[0].1).unwrap();
            let max_d = ref_v.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            assert_eq!(max_d, 0.0, "zero-init passes={passes} drifted by {max_d:e}");
            tape.end_step().unwrap();
        }

        // Control single-pass zero-init must also be bit-identical to pass 1 and hold exact same param count
        let mut tape_ctrl = Tape::new(CpuDevice::<f32>::new());
        let body_ctrl = Body::load(&mut tape_ctrl, cfg.clone(), &weights, "", DType::F32, false).unwrap();
        let lp_ctrl = LoopParams::birth(&mut tape_ctrl, &cfg, tiny_loop_cfg(true), 42).unwrap();
        assert_eq!(lp_ctrl.param_count(), lp.param_count());
        let out_ctrl = encode_looped(&mut tape_ctrl, &body_ctrl, &lp_ctrl, &ids, &tables, "ctrl", 1, &[1], true, Ckpt::OFF).unwrap();
        let got_ctrl = tape_ctrl.read(&out_ctrl.pass_outs[0].1).unwrap();
        let max_dc = ref_v.iter().zip(&got_ctrl).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert_eq!(max_dc, 0.0, "zero-init control_single_pass drifted by {max_dc:e}");
        tape_ctrl.end_step().unwrap();
    }

    #[test]
    fn step0_zero_init_receives_live_gradients() {
        let cfg = tiny_cfg();
        let weights = tiny_body_weights(&cfg, 202);
        let tables = Tables::new(16, cfg.head_dim, cfg.theta, RopeDtype::F32);
        let ids = [2u32, 5, 11, 8, 4];

        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = Body::load(&mut tape, cfg.clone(), &weights, "", DType::F32, false).unwrap();
        let lp = LoopParams::birth(&mut tape, &cfg, tiny_loop_cfg(false), 7).unwrap();

        let out = encode_looped(&mut tape, &body, &lp, &ids, &tables, "g0", 2, &[2], false, Ckpt::OFF).unwrap();
        let h_out = &out.pass_outs[0].1;
        let coeff: Vec<f64> = (0..ids.len() * cfg.hidden).map(|i| ((i % 7) as f64 - 3.0) * 0.1).collect();
        let ct = tape.input("coeff", &h_out.shape, DType::F32, &coeff).unwrap();
        let prod = tape.op(Op::Mul, &[h_out, &ct]).unwrap();
        let loss = sum_all(&mut tape, &prod).unwrap();
        tape.backward(&loss, None).unwrap();

        let g_res = tape.read(&tape.grad(&lp.g_res).expect("g_res grad")).unwrap();
        assert!(g_res[0].abs() > 1e-5, "g_res grad must be live at step 0, got {g_res:?}");
        let gb = lp.glob.as_ref().unwrap();
        let g_up = tape.read(&tape.grad(&gb.up).expect("glob_up grad")).unwrap();
        let max_up = g_up.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        assert!(max_up > 1e-5, "glob_up grad must be live at step 0, got max {max_up:e}");
        let g_b = tape.read(&tape.grad(&lp.lora["b1_qkv_B"]).expect("b1_qkv_B grad")).unwrap();
        let max_b = g_b.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        assert!(max_b > 1e-5, "loop LoRA B grad must be live at step 0, got max {max_b:e}");
        tape.end_step().unwrap();
    }

    #[test]
    fn finite_diff_gradcheck_k2_k3_and_control() {
        let cfg = tiny_cfg();
        let weights = tiny_body_weights(&cfg, 303);
        let tables = Tables::new(16, cfg.head_dim, cfg.theta, RopeDtype::F32);
        let ids = [4u32, 12, 3, 19, 6];
        let coeff: Vec<f64> = (0..ids.len() * cfg.hidden)
            .map(|i| (((i * 17 + 5) % 13) as f64 - 6.0) * 0.05)
            .collect();

        // Check K=2, K=3, K=6, and control_single_pass=true in f64 precision via CpuDevice<f64>
        for (label, passes, ctrl) in [("K=2", 2usize, false), ("K=3", 3usize, false), ("K=6", 6usize, false), ("control", 1usize, true)] {
            let mut tape = Tape::new(CpuDevice::<f64>::new());
            let body = Body::load(&mut tape, cfg.clone(), &weights, "", DType::F32, false).unwrap();
            let lc = tiny_loop_cfg(ctrl);
            // Build non-zero perturbed weights for EVERY loop param so all gradients (including g_glob, down, A) are active
            let mut rng = ChaCha20Rng::seed_from_u64(999);
            let mut draw_vec = |n: usize, scale: f64| -> Vec<f64> {
                (0..n)
                    .map(|_| {
                        let u = (rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
                        (u - 0.5) * 2.0 * scale
                    })
                    .collect()
            };
            let mut lw = BTreeMap::new();
            lw.insert("loop.g_res".to_string(), T64 { shape: vec![1], data: vec![0.18] });
            lw.insert("loop.g_glob".to_string(), T64 { shape: vec![1], data: vec![-0.22] });
            lw.insert(
                "loop.glob_down.weight".to_string(),
                T64 { shape: vec![lc.bridge_rank, 2 * cfg.hidden], data: draw_vec(lc.bridge_rank * 2 * cfg.hidden, 0.2) },
            );
            lw.insert(
                "loop.glob_up.weight".to_string(),
                T64 { shape: vec![cfg.hidden, lc.bridge_rank], data: draw_vec(cfg.hidden * lc.bridge_rank, 0.2) },
            );
            for i in lc.prelude_layers..lc.loop_end_layer {
                for m in LOOP_MODULES {
                    let (fin, fout) = lora::shape(&cfg, m).unwrap();
                    lw.insert(format!("loop.b{i}_{m}_A"), T64 { shape: vec![lc.rank, fin], data: draw_vec(lc.rank * fin, 0.15) });
                    lw.insert(format!("loop.b{i}_{m}_B"), T64 { shape: vec![fout, lc.rank], data: draw_vec(fout * lc.rank, 0.15) });
                }
            }
            let lp = LoopParams::load(&mut tape, &cfg, lc.clone(), &lw, "", true).unwrap();

            let eval = |tape: &mut Tape<CpuDevice<f64>>, lp: &LoopParams| -> f64 {
                let out = encode_looped(tape, &body, lp, &ids, &tables, "fd", passes, &[passes], false, Ckpt::OFF).unwrap();
                let h_out = &out.pass_outs[0].1;
                let ct = tape.input("coeff", &h_out.shape, DType::F32, &coeff).unwrap();
                let prod = tape.op(Op::Mul, &[h_out, &ct]).unwrap();
                let loss = sum_all(tape, &prod).unwrap();
                let v = tape.read(&loss).unwrap()[0];
                tape.end_step().unwrap();
                v
            };

            // Analytical backward
            let out = encode_looped(&mut tape, &body, &lp, &ids, &tables, "an", passes, &[passes], false, Ckpt::OFF).unwrap();
            let h_out = &out.pass_outs[0].1;
            let ct = tape.input("coeff", &h_out.shape, DType::F32, &coeff).unwrap();
            let prod = tape.op(Op::Mul, &[h_out, &ct]).unwrap();
            let loss = sum_all(&mut tape, &prod).unwrap();
            tape.backward(&loss, None).unwrap();

            let check_params: Vec<(&str, Tensor)> = vec![
                ("g_res", lp.g_res.clone()),
                ("g_glob", lp.glob.as_ref().unwrap().g_glob.clone()),
                ("glob_down", lp.glob.as_ref().unwrap().down.clone()),
                ("glob_up", lp.glob.as_ref().unwrap().up.clone()),
                ("b1_qkv_A", lp.lora["b1_qkv_A"].clone()),
                ("b1_qkv_B", lp.lora["b1_qkv_B"].clone()),
                ("b2_down_A", lp.lora["b2_down_A"].clone()),
                ("b2_down_B", lp.lora["b2_down_B"].clone()),
            ];
            let mut grads = Vec::new();
            for (name, t) in &check_params {
                let g = tape.read(&tape.grad(t).unwrap_or_else(|| panic!("{label}: missing grad for {name}"))).unwrap();
                grads.push(g);
            }
            tape.end_step().unwrap();

            let eps = 1e-6;
            let mut max_err = 0.0f64;
            for ((name, t), an_g) in check_params.iter().zip(&grads) {
                let orig = tape.read(t).unwrap();
                let probe_indices: Vec<usize> = if orig.len() <= 4 {
                    (0..orig.len()).collect()
                } else {
                    vec![0, orig.len() / 3, orig.len() * 2 / 3, orig.len() - 1]
                };
                for idx in probe_indices {
                    let mut p = orig.clone();
                    p[idx] += eps;
                    tape.dev.upload(t, &p).unwrap();
                    let lp_val = eval(&mut tape, &lp);

                    p[idx] = orig[idx] - eps;
                    tape.dev.upload(t, &p).unwrap();
                    let lm_val = eval(&mut tape, &lp);

                    tape.dev.upload(t, &orig).unwrap();
                    let num = (lp_val - lm_val) / (2.0 * eps);
                    let err = (an_g[idx] - num).abs();
                    if err > max_err {
                        max_err = err;
                    }
                    assert!(
                        err < 1e-4,
                        "{label} gradcheck failed on {name}[{idx}]: analytic={:.8e} numeric={:.8e} err={:.3e}",
                        an_g[idx],
                        num,
                        err
                    );
                }
            }
            assert!(max_err < 1e-4, "{label} max_err={max_err:e}");
        }
    }
}
