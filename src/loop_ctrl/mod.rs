//! Reusable trainable weight-shared loop controllers (Inkling-2-Mini and gpt-oss-120b, the gated form).
//!
//! Architecture-agnostic: composed purely from `core::Op` primitives (`RmsNorm`, `Concat`, `Matmul`,
//! `Softcap(1.0)` for exact `tanh`, `Mul`, `Add`, `SoftmaxSink`, `Bmm`), so forward, reverse-mode
//! autodiff, and checkpointed recompute work identically on `CpuDevice` and `VkDevice`.
//!
//! Controller form per looped layer (4 sites: `q`, `k`, `v`, `ffn`):
//!   - `messages`: `scores = softmax((query . states^T) / sqrt(H))`, `m[c] = sum_s scores[c, s] * states[s]`
//!   - `control`:  `z = [rms(x); rms(m)] . down[c]^T`, `gain = tanh(z . gain[c]^T)`, `forget = tanh(z . forget[c]^T)`
//!                 `out = x - forget * x + gain * m`
//!   - Closed init: `query = 0`, `gain = 0`, `forget = 0`, `down ~ N(0, 1 / sqrt(2H))` -> pass >= 2 is bit-identical
//!     to pass 1 at step 0, while gradients reach `gain` and `forget` from step 1.

use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;

use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};

use crate::lora::gguf::{self, TypedTensor, Value, TYPE_F16, TYPE_F32};
use crate::core::{DType, Device, Op, Result, Tape, Tensor};

/// The four controller sites per looped layer, matching Annul's `openai-moe.cpp` and the Python reference.
pub const CTRLS: [&str; 4] = ["q", "k", "v", "ffn"];
pub const N_CTRL: usize = 4;

/// Trainable controller parameters for one looped layer, held as persistent leaves on a `Tape`.
#[derive(Clone)]
pub struct LayerCtrl {
    pub layer: usize,
    /// `[4, H]` message-mixing query per site
    pub query: Tensor,
    /// `[4, R, 2*H]` bottleneck down-projection per site (live random init)
    pub down: [Tensor; N_CTRL],
    /// `[4, H, R]` gain projection per site (zero init)
    pub gain: [Tensor; N_CTRL],
    /// `[4, H, R]` forget projection per site (zero init)
    pub forget: [Tensor; N_CTRL],
}

/// All trainable controllers across a looped block `[start, end)`.
#[derive(Clone)]
pub struct LoopCtrls {
    pub start: usize,
    pub end: usize,
    pub rank: usize,
    pub hidden: usize,
    pub layers: BTreeMap<usize, LayerCtrl>,
}

/// Per-layer gate diagnostics: Frobenius norms AND true elementwise RMS + max |weight| so tiny openings are never masked.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerGateStats {
    pub layer: usize,
    pub gain_frob: f64,
    pub gain_rms: f64,
    pub gain_max: f64,
    pub forget_frob: f64,
    pub forget_rms: f64,
    pub forget_max: f64,
    pub query_frob: f64,
    pub down_frob: f64,
}

/// Box-Muller Gaussian samples from deterministic ChaCha20Rng.
fn normal_vec(n: usize, std: f64, rng: &mut ChaCha20Rng) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = ((rng.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        let u2 = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt() * std;
        let th = 2.0 * std::f64::consts::PI * u2;
        out.push(r * th.cos());
        if out.len() < n {
            out.push(r * th.sin());
        }
    }
    out
}

fn stats_of(vals: &[f64]) -> (f64, f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut ss = 0.0f64;
    let mut mx = 0.0f64;
    for &v in vals {
        ss += v * v;
        let a = v.abs();
        if a > mx {
            mx = a;
        }
    }
    (ss.sqrt(), (ss / vals.len() as f64).sqrt(), mx)
}

impl LoopCtrls {
    /// Allocate closed-init controllers (`gain = forget = query = 0`, `down ~ N(0, 1/sqrt(2H))`) on `tape`.
    pub fn init_closed<D: Device + 'static>(
        tape: &mut Tape<D>,
        start: usize,
        end: usize,
        rank: usize,
        hidden: usize,
        seed: u64,
    ) -> Result<Self> {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let down_std = 1.0 / ((2 * hidden) as f64).sqrt();
        let zeros_q = vec![0.0f64; N_CTRL * hidden];
        let zeros_hr = vec![0.0f64; hidden * rank];
        let mut layers = BTreeMap::new();
        for il in start..end {
            let query = tape.param(&format!("blk.{il}.loop_msg_query.weight"), &[N_CTRL, hidden], DType::F32, &zeros_q)?;
            let mut down = Vec::with_capacity(N_CTRL);
            let mut gain = Vec::with_capacity(N_CTRL);
            let mut forget = Vec::with_capacity(N_CTRL);
            for c_name in CTRLS {
                let d_init = normal_vec(rank * 2 * hidden, down_std, &mut rng);
                down.push(tape.param(&format!("blk.{il}.loop_{c_name}_ctrl_down.weight"), &[rank, 2 * hidden], DType::F32, &d_init)?);
                gain.push(tape.param(&format!("blk.{il}.loop_{c_name}_ctrl_gain.weight"), &[hidden, rank], DType::F32, &zeros_hr)?);
                forget.push(tape.param(&format!("blk.{il}.loop_{c_name}_ctrl_forget.weight"), &[hidden, rank], DType::F32, &zeros_hr)?);
            }
            layers.insert(
                il,
                LayerCtrl {
                    layer: il,
                    query,
                    down: down.try_into().ok().unwrap(),
                    gain: gain.try_into().ok().unwrap(),
                    forget: forget.try_into().ok().unwrap(),
                },
            );
        }
        Ok(LoopCtrls { start, end, rank, hidden, layers })
    }

    /// All trainable controller parameter tensors split into two optimizer groups:
    /// `(ctrl_params [down, gain, forget], query_params [msg_query])`.
    pub fn param_groups(&self) -> (Vec<Tensor>, Vec<Tensor>) {
        let mut ctrl = Vec::new();
        let mut query = Vec::new();
        for lc in self.layers.values() {
            query.push(lc.query.clone());
            for c in 0..N_CTRL {
                ctrl.push(lc.down[c].clone());
                ctrl.push(lc.gain[c].clone());
                ctrl.push(lc.forget[c].clone());
            }
        }
        (ctrl, query)
    }

    /// Mix previous-pass normed block states `[S, T, H]` into one `[T, H]` message per controller site (`q, k, v, ffn`).
    pub fn messages<D: Device + 'static>(&self, tape: &mut Tape<D>, layer: usize, states: &Tensor) -> Result<[Tensor; N_CTRL]> {
        Self::messages_layer(tape, &self.layers[&layer], states)
    }

    /// Mix previous-pass normed block states `[S, T, H]` using one `LayerCtrl` (callable inside `Tape::checkpoint`).
    pub fn messages_layer<D: Device + 'static>(tape: &mut Tape<D>, lc: &LayerCtrl, states: &Tensor) -> Result<[Tensor; N_CTRL]> {
        let (s_len, t_len, h) = (states.shape[0], states.shape[1], states.shape[2]);
        let st_flat = tape.op(Op::Reshape { shape: Rc::from(vec![s_len * t_len, h]) }, &[states])?;
        // [S*T, H] @ [4, H]^T -> [S*T, 4] -> [S, T, 4] -> [4, T, S]
        let raw = tape.op(Op::Matmul { ta: false, tb: true }, &[&st_flat, &lc.query])?;
        let r3 = tape.op(Op::Reshape { shape: Rc::from(vec![s_len, t_len, N_CTRL]) }, &[&raw])?;
        let scores_4ts = tape.op(Op::Permute { perm: Rc::from(vec![2, 1, 0]) }, &[&r3])?;
        let scaled = tape.op(Op::Scale(1.0 / (h as f64).sqrt()), &[&scores_4ts])?;
        let weights = tape.op(Op::SoftmaxSink, &[&scaled])?; // [4, T, S]
        // states [S, T, H] -> [T, S, H]
        let st_tsh = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[states])?;
        // Slice per site c in 0..4 using GetRows on reshaped [4*T, S]
        let w_flat = tape.op(Op::Reshape { shape: Rc::from(vec![N_CTRL * t_len, s_len]) }, &[&weights])?;
        let mut out = Vec::with_capacity(N_CTRL);
        for c in 0..N_CTRL {
            let row_ids: Rc<[u32]> = Rc::from(((c * t_len) as u32..((c + 1) * t_len) as u32).collect::<Vec<_>>());
            let wc = tape.op(Op::GetRows { ids: row_ids }, &[&w_flat])?; // [T, S]
            let wc3 = tape.op(Op::Reshape { shape: Rc::from(vec![t_len, 1, s_len]) }, &[&wc])?;
            let mc3 = tape.op(Op::Bmm { ta: false, tb: false }, &[&wc3, &st_tsh])?; // [T, 1, H]
            let mc = tape.op(Op::Reshape { shape: Rc::from(vec![t_len, h]) }, &[&mc3])?;
            out.push(mc);
        }
        Ok(out.try_into().ok().unwrap())
    }

    /// Apply site `c` controller to `x [T, H]` with message `m [T, H]`:
    /// `out = x - tanh(z . forget^T) * x + tanh(z . gain^T) * m`.
    pub fn control<D: Device + 'static>(&self, tape: &mut Tape<D>, layer: usize, x: &Tensor, m: &Tensor, c: usize) -> Result<Tensor> {
        Self::control_layer(tape, &self.layers[&layer], x, m, c)
    }

    /// Apply site `c` controller using one `LayerCtrl` (callable inside `Tape::checkpoint`).
    pub fn control_layer<D: Device + 'static>(tape: &mut Tape<D>, lc: &LayerCtrl, x: &Tensor, m: &Tensor, c: usize) -> Result<Tensor> {
        let nx = tape.op(Op::RmsNorm { eps: 1e-6 }, &[x])?;
        let nm = tape.op(Op::RmsNorm { eps: 1e-6 }, &[m])?;
        let cat = tape.op(Op::Concat, &[&nx, &nm])?; // [T, 2H]
        let z = tape.op(Op::Matmul { ta: false, tb: true }, &[&cat, &lc.down[c]])?; // [T, R]
        let g_lin = tape.op(Op::Matmul { ta: false, tb: true }, &[&z, &lc.gain[c]])?;
        let f_lin = tape.op(Op::Matmul { ta: false, tb: true }, &[&z, &lc.forget[c]])?;
        let gain = tape.op(Op::Softcap { cap: 1.0 }, &[&g_lin])?; // exact tanh
        let forget = tape.op(Op::Softcap { cap: 1.0 }, &[&f_lin])?;
        let fx = tape.op(Op::Mul, &[&forget, x])?;
        let neg_fx = tape.op(Op::Scale(-1.0), &[&fx])?;
        let kept = tape.op(Op::Add, &[x, &neg_fx])?;
        let gm = tape.op(Op::Mul, &[&gain, m])?;
        tape.op(Op::Add, &[&kept, &gm])
    }

    /// Pack this layer's 13 grad-carrying controller tensors into a flat slice for `Tape::checkpoint` inputs.
    pub fn layer_inputs(&self, layer: usize) -> [Tensor; 1 + 3 * N_CTRL] {
        let lc = &self.layers[&layer];
        [
            lc.query.clone(),
            lc.down[0].clone(),
            lc.down[1].clone(),
            lc.down[2].clone(),
            lc.down[3].clone(),
            lc.gain[0].clone(),
            lc.gain[1].clone(),
            lc.gain[2].clone(),
            lc.gain[3].clone(),
            lc.forget[0].clone(),
            lc.forget[1].clone(),
            lc.forget[2].clone(),
            lc.forget[3].clone(),
        ]
    }

    /// Reconstruct a `LayerCtrl` from the 13 tensors unpacked inside a `Tape::checkpoint` closure.
    pub fn layer_from_inputs(layer: usize, ins: &[Tensor]) -> LayerCtrl {
        LayerCtrl {
            layer,
            query: ins[0].clone(),
            down: [ins[1].clone(), ins[2].clone(), ins[3].clone(), ins[4].clone()],
            gain: [ins[5].clone(), ins[6].clone(), ins[7].clone(), ins[8].clone()],
            forget: [ins[9].clone(), ins[10].clone(), ins[11].clone(), ins[12].clone()],
        }
    }

    /// Read gate diagnostics across every looped layer.
    pub fn stats<D: Device + 'static>(&self, tape: &Tape<D>) -> Result<Vec<LayerGateStats>> {
        let mut out = Vec::with_capacity(self.layers.len());
        for (&il, lc) in &self.layers {
            let mut g_all = Vec::new();
            let mut f_all = Vec::new();
            let mut d_all = Vec::new();
            for c in 0..N_CTRL {
                g_all.extend(tape.read(&lc.gain[c])?);
                f_all.extend(tape.read(&lc.forget[c])?);
                d_all.extend(tape.read(&lc.down[c])?);
            }
            let q_all = tape.read(&lc.query)?;
            let (gain_frob, gain_rms, gain_max) = stats_of(&g_all);
            let (forget_frob, forget_rms, forget_max) = stats_of(&f_all);
            let (query_frob, _, _) = stats_of(&q_all);
            let (down_frob, _, _) = stats_of(&d_all);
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
        Ok(out)
    }

    /// Export controllers (and optional dense LoRA deltas) to an Annul GGUF loop sidecar (the Python reference schema).
    /// Returns the SHA-256 hex digest of the written file.
    pub fn export_sidecar<D: Device + 'static>(
        &self,
        tape: &Tape<D>,
        out_path: &Path,
        arch: &str,
        passes: u32,
        deltas: Option<&[(String, Vec<usize>, Vec<f32>)]>,
        mode: Option<&str>,
    ) -> std::result::Result<String, String> {
        let mut kv = vec![
            ("general.architecture".to_string(), Value::Str(arch.to_string())),
            ("general.type".to_string(), Value::Str("loop".to_string())),
            (format!("{arch}.loop.start"), Value::U32(self.start as u32)),
            (format!("{arch}.loop.end"), Value::U32(self.end as u32)),
            (format!("{arch}.loop.count"), Value::U32(passes)),
            (format!("{arch}.loop.gate_rank"), Value::U32(self.rank as u32)),
        ];
        if let Some(m) = mode {
            kv.push((format!("{arch}.loop.mode"), Value::Str(m.to_string())));
        }
        let mut tensors = Vec::new();
        for (&il, lc) in &self.layers {
            let q: Vec<f32> = tape.read(&lc.query).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
            tensors.push(
                TypedTensor::from_shape(format!("blk.{il}.loop_msg_query.weight"), &[N_CTRL, self.hidden], TYPE_F32, q)
                    .map_err(|e| e.to_string())?,
            );
            for (c, c_name) in CTRLS.iter().enumerate() {
                let d: Vec<f32> = tape.read(&lc.down[c]).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
                let g: Vec<f32> = tape.read(&lc.gain[c]).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
                let f: Vec<f32> = tape.read(&lc.forget[c]).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
                tensors.push(
                    TypedTensor::from_shape(format!("blk.{il}.loop_{c_name}_ctrl_down.weight"), &[self.rank, 2 * self.hidden], TYPE_F32, d)
                        .map_err(|e| e.to_string())?,
                );
                tensors.push(
                    TypedTensor::from_shape(format!("blk.{il}.loop_{c_name}_ctrl_gain.weight"), &[self.hidden, self.rank], TYPE_F32, g)
                        .map_err(|e| e.to_string())?,
                );
                tensors.push(
                    TypedTensor::from_shape(format!("blk.{il}.loop_{c_name}_ctrl_forget.weight"), &[self.hidden, self.rank], TYPE_F32, f)
                        .map_err(|e| e.to_string())?,
                );
            }
        }
        if let Some(ds) = deltas {
            for (name, shape, data) in ds {
                tensors.push(TypedTensor::from_shape(name.clone(), shape, TYPE_F16, data.clone()).map_err(|e| e.to_string())?);
            }
        }
        let bytes = gguf::encode_typed(&kv, &tensors);
        gguf::write_file_atomic(out_path, &bytes).map_err(|e| e.to_string())
    }

    /// Load saved controller weights from a GGUF sidecar back into `tape` (exact checkpoint resume).
    pub fn load_from_sidecar<D: Device + 'static>(&self, tape: &mut Tape<D>, path: &Path) -> std::result::Result<(), String> {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let info = gguf::decode_any(&bytes).map_err(|e| e.to_string())?;
        for (&il, lc) in &self.layers {
            let load = |tape: &mut Tape<D>, t: &Tensor, name: &str| -> std::result::Result<(), String> {
                let vals: Vec<f64> = info.dequant_f32(&bytes, name).map_err(|e| e.to_string())?.into_iter().map(|v| v as f64).collect();
                tape.dev.upload(t, &vals).map_err(|e| e.to_string())
            };
            load(tape, &lc.query, &format!("blk.{il}.loop_msg_query.weight"))?;
            for (c, c_name) in CTRLS.iter().enumerate() {
                load(tape, &lc.down[c], &format!("blk.{il}.loop_{c_name}_ctrl_down.weight"))?;
                load(tape, &lc.gain[c], &format!("blk.{il}.loop_{c_name}_ctrl_gain.weight"))?;
                load(tape, &lc.forget[c], &format!("blk.{il}.loop_{c_name}_ctrl_forget.weight"))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuDevice;

    #[test]
    fn closed_init_is_exact_identity_and_receives_gradients_and_exports_gguf() {
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let ctrls = LoopCtrls::init_closed(&mut tape, 2, 4, 8, 16, 42).unwrap();
        let xdata: Vec<f64> = (0..3 * 16).map(|i| ((i as f64) * 0.13).sin()).collect();
        let sdata: Vec<f64> = (0..2 * 3 * 16).map(|i| ((i as f64) * 0.29).cos()).collect();
        let x = tape.input("x", &[3, 16], DType::F32, &xdata).unwrap();
        let states = tape.input("states", &[2, 3, 16], DType::F32, &sdata).unwrap();
        let msgs = ctrls.messages(&mut tape, 2, &states).unwrap();
        let y = ctrls.control(&mut tape, 2, &x, &msgs[0], 0).unwrap();
        let yv = tape.read(&y).unwrap();
        for (a, b) in xdata.iter().zip(&yv) {
            assert!((a - b).abs() < 1e-6, "closed init must equal x: {a} vs {b}");
        }
        let seed: Vec<f64> = (0..3 * 16).map(|i| ((i as f64) * 0.7).sin()).collect();
        tape.backward(&y, Some(&seed)).unwrap();
        let dg = tape.read(&tape.grad(&ctrls.layers[&2].gain[0]).unwrap()).unwrap();
        let df = tape.read(&tape.grad(&ctrls.layers[&2].forget[0]).unwrap()).unwrap();
        assert!(dg.iter().map(|v| v.abs()).sum::<f64>() > 1e-3, "gain must get gradient at step 1");
        assert!(df.iter().map(|v| v.abs()).sum::<f64>() > 1e-3, "forget must get gradient at step 1");

        // Export sidecar and reload round-trip
        let tmp = std::env::temp_dir().join(format!("incubator-loop-ctrl-{}.gguf", std::process::id()));
        let sha = ctrls.export_sidecar(&tape, &tmp, "gpt-oss", 3, None, None).unwrap();
        assert_eq!(sha.len(), 64);
        let raw = std::fs::read(&tmp).unwrap();
        let info = gguf::decode_any(&raw).unwrap();
        assert_eq!(info.get_str("general.architecture"), Some("gpt-oss"));
        assert_eq!(info.get_str("general.type"), Some("loop"));
        assert_eq!(info.get("gpt-oss.loop.start"), Some(&Value::U32(2)));
        assert_eq!(info.get("gpt-oss.loop.end"), Some(&Value::U32(4)));
        assert_eq!(info.get("gpt-oss.loop.count"), Some(&Value::U32(3)));
        assert_eq!(info.get("gpt-oss.loop.gate_rank"), Some(&Value::U32(8)));
        assert_eq!(info.tensor("blk.2.loop_msg_query.weight").unwrap().ne, vec![16, 4]);
        assert_eq!(info.tensor("blk.2.loop_q_ctrl_down.weight").unwrap().ne, vec![32, 8]);
        assert_eq!(info.tensor("blk.2.loop_q_ctrl_gain.weight").unwrap().ne, vec![8, 16]);
        ctrls.load_from_sidecar(&mut tape, &tmp).unwrap();
        std::fs::remove_file(&tmp).ok();
    }
}
