// SPDX-License-Identifier: Apache-2.0
//! Dual Final Layer exit (`Reasoning` vs `Deterministic`) over a 100% shared prefix trunk (`0 .. L - k - 1`).
//! Each branch owns its F32 parameters; its MXFP4 expert weights are its own only when raw expert bytes are supplied
//! ([`RawExpertBytes`]), else both branches share the trunk's expert buffers.
//!
//! Canonical tensor contract:
//! - Shared trunk: `blk.{0 .. L-k-1}.*` (100% shared prefix KV cache across modes)
//! - Final 1 (`reasoning`): `blk.{L-k .. L-1}.reasoning.*` + `output_norm.reasoning.weight`
//! - Final 2 (`deterministic`): `blk.{L-k .. L-1}.deterministic.*` + `output_norm.deterministic.weight`
//! - Shared output head: `output.weight`

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::{CoreError, DType, Device, Life, Op, Result, Tape, Tensor};
use crate::gpt_oss::body::{GptOssBody, GptOssLayer};
use crate::gpt_oss::config::yarn_cos_sin;

use super::config::FinalBranch;

static COS_SIN_SEQ: AtomicU64 = AtomicU64::new(0);

/// Optional raw packed MXFP4 expert weight bytes for allocating separate
/// `DType::U8` expert buffers per exit branch (e.g. when loading from GGUF or `mxfp4_pack`).
#[derive(Clone, Debug)]
pub struct RawExpertBytes {
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
}

/// `k`-layer final exit (`L-k .. L-1`) + branch-specific final RMSNorm: disjoint F32 parameters per branch.
#[derive(Clone)]
pub struct DualFinalExit {
    pub k_layers: usize,
    pub start_layer: usize,
    pub reasoning_layers: Vec<GptOssLayer>,
    pub deterministic_layers: Vec<GptOssLayer>,
    pub reasoning_out_norm: Tensor,
    pub deterministic_out_norm: Tensor,
    pub lm_head: Tensor,
}

impl DualFinalExit {
    pub fn layers_for(&self, branch: FinalBranch) -> &[GptOssLayer] {
        match branch {
            FinalBranch::Reasoning => &self.reasoning_layers,
            FinalBranch::Deterministic => &self.deterministic_layers,
        }
    }

    pub fn out_norm_for(&self, branch: FinalBranch) -> &Tensor {
        match branch {
            FinalBranch::Reasoning => &self.reasoning_out_norm,
            FinalBranch::Deterministic => &self.deterministic_out_norm,
        }
    }

    /// All trainable F32 parameter tensors owned exclusively by `branch` (`16 * k_layers + 1`).
    /// Disjoint by `BufId` between `FinalBranch::Reasoning` and `FinalBranch::Deterministic`.
    pub fn branch_params(&self, branch: FinalBranch) -> Vec<&Tensor> {
        let layers = self.layers_for(branch);
        let mut out = Vec::with_capacity(layers.len() * 16 + 1);
        for l in layers {
            out.push(&l.attn_norm);
            out.push(&l.post_norm);
            out.push(&l.wq);
            out.push(&l.wk);
            out.push(&l.wv);
            out.push(&l.wo);
            out.push(&l.bq);
            out.push(&l.bk);
            out.push(&l.bv);
            out.push(&l.bo);
            out.push(&l.sinks);
            out.push(&l.router);
            out.push(&l.router_b);
            out.push(&l.exp_b_gate);
            out.push(&l.exp_b_up);
            out.push(&l.exp_b_down);
        }
        out.push(self.out_norm_for(branch));
        out
    }
}

/// Shared prefix trunk (`0 .. L-k-1`) paired with a `DualFinalExit` (`L-k .. L-1`).
#[derive(Clone)]
pub struct DualFinalBody {
    pub trunk: GptOssBody,
    pub exit: DualFinalExit,
}

fn clone_f32_leaf<D: Device + 'static>(
    tape: &mut Tape<D>,
    src: &Tensor,
    name: &str,
    trainable: bool,
) -> Result<Tensor> {
    let vals = tape.read(src)?;
    tape.leaf(name, &src.shape, DType::F32, &vals, Life::Persistent, trainable)
}

fn clone_layer_for_branch<D: Device + 'static>(
    tape: &mut Tape<D>,
    src: &GptOssLayer,
    branch: FinalBranch,
    raw_exps: Option<&RawExpertBytes>,
    trainable: bool,
) -> Result<GptOssLayer> {
    let pref = branch.block_prefix(src.il);
    let n = |suffix: &str| format!("{pref}.{suffix}");
    let (exp_gate, exp_up, exp_down) = match raw_exps {
        Some(raw) => (
            tape.leaf_bytes(&n("ffn_gate_exps.weight"), &raw.gate, Life::Persistent)?,
            tape.leaf_bytes(&n("ffn_up_exps.weight"), &raw.up, Life::Persistent)?,
            tape.leaf_bytes(&n("ffn_down_exps.weight"), &raw.down, Life::Persistent)?,
        ),
        None => (src.exp_gate.clone(), src.exp_up.clone(), src.exp_down.clone()),
    };
    Ok(GptOssLayer {
        il: src.il,
        swa: src.swa,
        attn_norm: clone_f32_leaf(tape, &src.attn_norm, &n("attn_norm.weight"), trainable)?,
        post_norm: clone_f32_leaf(tape, &src.post_norm, &n("post_attention_norm.weight"), trainable)?,
        wq: clone_f32_leaf(tape, &src.wq, &n("attn_q.weight"), trainable)?,
        wk: clone_f32_leaf(tape, &src.wk, &n("attn_k.weight"), trainable)?,
        wv: clone_f32_leaf(tape, &src.wv, &n("attn_v.weight"), trainable)?,
        wo: clone_f32_leaf(tape, &src.wo, &n("attn_output.weight"), trainable)?,
        bq: clone_f32_leaf(tape, &src.bq, &n("attn_q.bias"), trainable)?,
        bk: clone_f32_leaf(tape, &src.bk, &n("attn_k.bias"), trainable)?,
        bv: clone_f32_leaf(tape, &src.bv, &n("attn_v.bias"), trainable)?,
        bo: clone_f32_leaf(tape, &src.bo, &n("attn_output.bias"), trainable)?,
        sinks: clone_f32_leaf(tape, &src.sinks, &n("attn_sinks.weight"), trainable)?,
        router: clone_f32_leaf(tape, &src.router, &n("ffn_gate_inp.weight"), trainable)?,
        router_b: clone_f32_leaf(tape, &src.router_b, &n("ffn_gate_inp.bias"), trainable)?,
        exp_gate,
        exp_up,
        exp_down,
        exp_b_gate: clone_f32_leaf(tape, &src.exp_b_gate, &n("ffn_gate_exps.bias"), trainable)?,
        exp_b_up: clone_f32_leaf(tape, &src.exp_b_up, &n("ffn_up_exps.bias"), trainable)?,
        exp_b_down: clone_f32_leaf(tape, &src.exp_b_down, &n("ffn_down_exps.bias"), trainable)?,
    })
}

/// Clone the last `k_layers` (`L-k .. L-1`) and `output_norm` of `body` into two branches (`FinalBranch::Reasoning`
/// and `FinalBranch::Deterministic`) with disjoint F32 parameters; with `raw_exps` `None` they share the trunk's experts.
/// Guarantees bit-identical logits across both branches at step 0.
pub fn clone_dual_final_from_trunk<D: Device + 'static>(
    tape: &mut Tape<D>,
    body: &GptOssBody,
    k_layers: usize,
    raw_exps_by_layer: Option<&HashMap<usize, RawExpertBytes>>,
    trainable: bool,
) -> Result<DualFinalExit> {
    let n_layers = body.cfg.n_layers;
    if k_layers == 0 || k_layers >= n_layers {
        return Err(CoreError::Device(format!(
            "dual_final: k_layers ({k_layers}) must satisfy 1 <= k_layers < n_layers ({n_layers})"
        )));
    }
    let start_layer = n_layers - k_layers;
    let out_norm_src = body
        .out_norm
        .as_ref()
        .ok_or_else(|| CoreError::Device("dual_final: body missing out_norm".into()))?;
    let lm_head = body
        .lm_head
        .as_ref()
        .ok_or_else(|| CoreError::Device("dual_final: body missing lm_head".into()))?
        .clone();

    let mut reasoning_layers = Vec::with_capacity(k_layers);
    let mut deterministic_layers = Vec::with_capacity(k_layers);
    for il in start_layer..n_layers {
        let src = body
            .layers
            .get(&il)
            .ok_or_else(|| CoreError::Device(format!("dual_final: body missing layer {il}")))?;
        let raw = match raw_exps_by_layer {
            Some(m) => Some(m.get(&il).ok_or_else(|| {
                CoreError::Device(format!(
                    "dual_final: raw_exps_by_layer missing tail layer {il}"
                ))
            })?),
            None => None,
        };
        reasoning_layers.push(clone_layer_for_branch(tape, src, FinalBranch::Reasoning, raw, trainable)?);
        deterministic_layers.push(clone_layer_for_branch(tape, src, FinalBranch::Deterministic, raw, trainable)?);
    }

    let reasoning_out_norm = clone_f32_leaf(
        tape,
        out_norm_src,
        &FinalBranch::Reasoning.output_norm_name(),
        trainable,
    )?;
    let deterministic_out_norm = clone_f32_leaf(
        tape,
        out_norm_src,
        &FinalBranch::Deterministic.output_norm_name(),
        trainable,
    )?;

    Ok(DualFinalExit {
        k_layers,
        start_layer,
        reasoning_layers,
        deterministic_layers,
        reasoning_out_norm,
        deterministic_out_norm,
        lm_head,
    })
}

impl DualFinalBody {
    /// Construct a `DualFinalBody` by cloning the tail `k_layers` from `trunk`.
    pub fn from_trunk<D: Device + 'static>(
        tape: &mut Tape<D>,
        trunk: GptOssBody,
        k_layers: usize,
        raw_exps_by_layer: Option<&HashMap<usize, RawExpertBytes>>,
        trainable: bool,
    ) -> Result<Self> {
        let exit = clone_dual_final_from_trunk(tape, &trunk, k_layers, raw_exps_by_layer, trainable)?;
        Ok(Self { trunk, exit })
    }

    /// Run the 100% shared trunk prefix (`embed` + layers `0 .. L - k - 1`, frozen / no grad).
    /// Both `FinalBranch::Reasoning` and `FinalBranch::Deterministic` consume this exact output.
    pub fn forward_shared_prefix<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        token_ids: &[u32],
    ) -> Result<Vec<f32>> {
        self.trunk.forward_prelude(tape, token_ids, self.exit.start_layer)
    }

    /// Run ONLY `branch`'s `k_layers` final blocks + `output_norm.{branch}.weight` over `prefix_hidden [T, H]`.
    /// Never touches the inactive branch's tensors on `tape`, guaranteeing exact zero gradient on it.
    pub fn forward_branch<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        prefix_hidden: &Tensor,
        branch: FinalBranch,
        checkpoint: bool,
    ) -> Result<Tensor> {
        if prefix_hidden.shape.len() != 2 || prefix_hidden.shape[1] != self.trunk.cfg.hidden {
            return Err(CoreError::Device(format!(
                "dual_final: prefix_hidden must have shape [T, {}], got {:?}",
                self.trunk.cfg.hidden, prefix_hidden.shape
            )));
        }
        let t_len = prefix_hidden.shape[0];
        let cs_vals = yarn_cos_sin(t_len, &self.trunk.cfg);
        let seq = COS_SIN_SEQ.fetch_add(1, Ordering::Relaxed);
        let cs_name = format!("dual_final_cos_sin_{}_{seq}", branch.as_str());
        let cs = tape.input(&cs_name, &[t_len, self.trunk.cfg.head_dim], DType::F32, &cs_vals)?;

        let mut y = prefix_hidden.clone();
        for lay in self.exit.layers_for(branch) {
            let cfg = self.trunk.cfg.clone();
            y = if checkpoint {
                let il = lay.il;
                let swa = lay.swa;
                let exp_gate = lay.exp_gate.clone();
                let exp_up = lay.exp_up.clone();
                let exp_down = lay.exp_down.clone();
                let ins = vec![
                    y.clone(),
                    cs.clone(),
                    lay.attn_norm.clone(),
                    lay.post_norm.clone(),
                    lay.wq.clone(),
                    lay.wk.clone(),
                    lay.wv.clone(),
                    lay.wo.clone(),
                    lay.bq.clone(),
                    lay.bk.clone(),
                    lay.bv.clone(),
                    lay.bo.clone(),
                    lay.sinks.clone(),
                    lay.router.clone(),
                    lay.router_b.clone(),
                    lay.exp_b_gate.clone(),
                    lay.exp_b_up.clone(),
                    lay.exp_b_down.clone(),
                ];
                let out = tape.checkpoint(&ins, move |tp, i| {
                    let lc = GptOssLayer {
                        il,
                        swa,
                        attn_norm: i[2].clone(),
                        post_norm: i[3].clone(),
                        wq: i[4].clone(),
                        wk: i[5].clone(),
                        wv: i[6].clone(),
                        wo: i[7].clone(),
                        bq: i[8].clone(),
                        bk: i[9].clone(),
                        bv: i[10].clone(),
                        bo: i[11].clone(),
                        sinks: i[12].clone(),
                        router: i[13].clone(),
                        router_b: i[14].clone(),
                        exp_gate: exp_gate.clone(),
                        exp_up: exp_up.clone(),
                        exp_down: exp_down.clone(),
                        exp_b_gate: i[15].clone(),
                        exp_b_up: i[16].clone(),
                        exp_b_down: i[17].clone(),
                    };
                    Ok(vec![lc.forward(tp, &i[0], &i[1], &cfg, None, None)?])
                })?;
                out[0].clone()
            } else {
                lay.forward(tape, &y, &cs, &cfg, None, None)?
            };
        }
        let xn = tape.op(Op::RmsNorm { eps: self.trunk.cfg.rms_eps }, &[&y])?;
        tape.op(Op::Mul, &[&xn, self.exit.out_norm_for(branch)])
    }

    /// Project normalized branch hidden states `[T, H]` through shared `output.weight [V, H]` -> `[T, V]`.
    pub fn forward_branch_logits<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        prefix_hidden: &Tensor,
        branch: FinalBranch,
        checkpoint: bool,
    ) -> Result<Tensor> {
        let h_norm = self.forward_branch(tape, prefix_hidden, branch, checkpoint)?;
        tape.op(Op::Matmul { ta: false, tb: true }, &[&h_norm, &self.exit.lm_head])
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::rc::Rc;

    use super::*;
    use crate::cpu::CpuDevice;
    use crate::gpt_oss::body::synthetic_tiny;
    use crate::gpt_oss::config::GptOssConfig;

    fn tiny_wide_cfg() -> GptOssConfig {
        let mut cfg = GptOssConfig::tiny();
        cfg.moe_intermediate_size = 64;
        cfg
    }

    #[test]
    fn step0_branches_bit_identical() {
        for k_layers in [1usize, 2usize] {
            let cfg = tiny_wide_cfg();
            let mut tape = Tape::new(CpuDevice::<f32>::new());
            let base = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 42 + k_layers as u64).unwrap();
            let dual = DualFinalBody::from_trunk(&mut tape, base, k_layers, None, true).unwrap();

            // Verify physically disjoint BufIds between Reasoning and Deterministic params
            let r_ids: HashSet<_> = dual.exit.branch_params(FinalBranch::Reasoning).iter().map(|t| t.id).collect();
            let d_ids: HashSet<_> = dual.exit.branch_params(FinalBranch::Deterministic).iter().map(|t| t.id).collect();
            assert_eq!(r_ids.len(), k_layers * 16 + 1);
            assert_eq!(d_ids.len(), k_layers * 16 + 1);
            assert!(r_ids.is_disjoint(&d_ids), "reasoning and deterministic params must be physically disjoint");

            // Verify canonical naming in arena accounts
            assert_eq!(
                tape.dev.arena().name(dual.exit.reasoning_out_norm.id),
                Some("output_norm.reasoning.weight")
            );
            assert_eq!(
                tape.dev.arena().name(dual.exit.deterministic_out_norm.id),
                Some("output_norm.deterministic.weight")
            );

            let ids = vec![1u32, 5, 11, 23, 7, 19];
            let prefix_v = dual.forward_shared_prefix(&mut tape, &ids).unwrap();
            let pf64: Vec<f64> = prefix_v.iter().map(|&v| v as f64).collect();
            let p_in = tape.input("prefix_in", &[ids.len(), cfg.hidden], DType::F32, &pf64).unwrap();

            let zr = dual.forward_branch_logits(&mut tape, &p_in, FinalBranch::Reasoning, false).unwrap();
            let zd = dual.forward_branch_logits(&mut tape, &p_in, FinalBranch::Deterministic, false).unwrap();
            let vr = tape.read(&zr).unwrap();
            let vd = tape.read(&zd).unwrap();
            assert_eq!(vr.len(), ids.len() * cfg.vocab);
            for (i, (a, b)) in vr.iter().zip(&vd).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "step-0 branch mismatch (k={k_layers}) at {i}: {a} vs {b}");
            }
            tape.end_step().unwrap();
        }
    }

    #[test]
    fn shared_prefix_kv_identical_across_modes() {
        let cfg = tiny_wide_cfg();
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let base = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 77).unwrap();
        let dual = DualFinalBody::from_trunk(&mut tape, base, 1, None, true).unwrap();

        let ids = vec![3u32, 8, 12, 4, 21, 9];
        let p_before = dual.forward_shared_prefix(&mut tape, &ids).unwrap();

        // Perturb FinalBranch::Deterministic out_norm; shared prefix 0..L-k-1 must stay bit-identical!
        let mut det_norm = tape.read(&dual.exit.deterministic_out_norm).unwrap();
        for v in &mut det_norm {
            *v *= 1.75;
        }
        tape.dev.upload(&dual.exit.deterministic_out_norm, &det_norm).unwrap();

        let p_after = dual.forward_shared_prefix(&mut tape, &ids).unwrap();
        assert_eq!(p_before, p_after, "shared prefix 0..L-k-1 must stay bit-identical across mode divergence");

        let pf64: Vec<f64> = p_after.iter().map(|&v| v as f64).collect();
        let p_in = tape.input("prefix_in", &[ids.len(), cfg.hidden], DType::F32, &pf64).unwrap();
        let zr_t = dual.forward_branch_logits(&mut tape, &p_in, FinalBranch::Reasoning, false).unwrap();
        let zd_t = dual.forward_branch_logits(&mut tape, &p_in, FinalBranch::Deterministic, false).unwrap();
        let zr = tape.read(&zr_t).unwrap();
        let zd = tape.read(&zd_t).unwrap();
        let max_diff = zr.iter().zip(&zd).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_diff > 1e-2, "diverged deterministic branch must differ from untouched reasoning branch");
        tape.end_step().unwrap();
    }

    #[test]
    fn backward_isolates_inactive_branch_zero_grad() {
        let cfg = tiny_wide_cfg();
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let base = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 101).unwrap();
        let dual = DualFinalBody::from_trunk(&mut tape, base, 2, None, true).unwrap();

        let ids = vec![2u32, 14, 6, 31, 9, 17];
        let targets = vec![14u32, 6, 31, 9, 17, 4];
        let prefix_v = dual.forward_shared_prefix(&mut tape, &ids).unwrap();
        let pf64: Vec<f64> = prefix_v.iter().map(|&v| v as f64).collect();

        // Pass A: train ONLY FinalBranch::Deterministic -> Reasoning must have ZERO grad
        let p_in = tape.input("prefix_a", &[ids.len(), cfg.hidden], DType::F32, &pf64).unwrap();
        let hd = dual.forward_branch(&mut tape, &p_in, FinalBranch::Deterministic, true).unwrap();
        let lp_d = tape.op(
            Op::LeanHead { targets: Rc::from(targets.clone()), chunk: 4, cap: None },
            &[&hd, &dual.exit.lm_head],
        ).unwrap();
        let seed_d = vec![-1.0 / targets.len() as f64; targets.len()];
        tape.backward(&lp_d, Some(&seed_d)).unwrap();

        let det_grad_sum: f64 = dual
            .exit
            .branch_params(FinalBranch::Deterministic)
            .iter()
            .filter_map(|t| tape.grad(t))
            .map(|g| tape.read(&g).unwrap().iter().map(|v| v.abs()).sum::<f64>())
            .sum();
        assert!(det_grad_sum > 1e-5, "active deterministic branch must receive non-zero grads");
        for t in dual.exit.branch_params(FinalBranch::Reasoning) {
            assert!(tape.grad(t).is_none(), "inactive reasoning tensor {} must have zero grad", t.id);
        }
        tape.end_step().unwrap();

        // Pass B: train ONLY FinalBranch::Reasoning -> Deterministic must have ZERO grad
        let p_in = tape.input("prefix_b", &[ids.len(), cfg.hidden], DType::F32, &pf64).unwrap();
        let hr = dual.forward_branch(&mut tape, &p_in, FinalBranch::Reasoning, true).unwrap();
        let lp = tape.op(
            Op::LeanHead { targets: Rc::from(targets.clone()), chunk: 4, cap: None },
            &[&hr, &dual.exit.lm_head],
        ).unwrap();
        let seed = vec![-1.0 / targets.len() as f64; targets.len()];
        tape.backward(&lp, Some(&seed)).unwrap();

        let rea_grad_sum: f64 = dual
            .exit
            .branch_params(FinalBranch::Reasoning)
            .iter()
            .filter_map(|t| tape.grad(t))
            .map(|g| tape.read(&g).unwrap().iter().map(|v| v.abs()).sum::<f64>())
            .sum();
        assert!(rea_grad_sum > 1e-5, "active reasoning branch must receive non-zero grads");
        for t in dual.exit.branch_params(FinalBranch::Deterministic) {
            assert!(tape.grad(t).is_none(), "inactive deterministic tensor {} must have zero grad", t.id);
        }
        tape.end_step().unwrap();
    }

    #[test]
    fn shape_and_raw_exps_guards_fail_closed() {
        let cfg = tiny_wide_cfg();
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let trunk = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 77).unwrap();

        // Missing tail layer in explicit Some(raw_exps_by_layer) fails closed
        let empty_raw: HashMap<usize, RawExpertBytes> = HashMap::new();
        assert!(clone_dual_final_from_trunk(&mut tape, &trunk, 1, Some(&empty_raw), false).is_err());

        let dual = DualFinalBody::from_trunk(&mut tape, trunk, 1, None, false).unwrap();

        // 1D / mismatched hidden shape checks fail closed
        let bad_1d = tape.input("bad_1d", &[cfg.hidden], DType::F32, &vec![0.0; cfg.hidden]).unwrap();
        assert!(dual.forward_branch(&mut tape, &bad_1d, FinalBranch::Deterministic, false).is_err());
        let bad_h = tape.input("bad_h", &[2, cfg.hidden + 2], DType::F32, &vec![0.0; 2 * (cfg.hidden + 2)]).unwrap();
        assert!(dual.forward_branch(&mut tape, &bad_h, FinalBranch::Reasoning, false).is_err());
        tape.end_step().unwrap();
    }
}
