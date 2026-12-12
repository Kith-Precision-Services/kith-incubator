//! Model weights on the tape: `NanoModel.encode` (the Python reference), op for op.
//!
//! ```text
//!   x = embed[ids]                                                       [T, h]
//!   each block: a = attn_norm.w * rms(x); q, k, v = a @ qkv^T viewed [T, 3, n, d]
//!               q, k = q cos + rotate_half(q) sin                        its tables (rope.rs)
//!               att = softmax(causal(q k^T * d^-0.5)); x += (att v) @ o^T
//!               m = mlp_norm.w * rms(x); x += (silu(m @ gate^T) * (m @ up^T)) @ down^T
//!   final_norm.w * rms(x)
//! ```
//!
//! Causal, as its torch body is, though its heads read it as an encoder (pooled last token or mean). Only the body's own
//! tensors are here; its heads read its pools.

use std::collections::BTreeMap;
use std::rc::Rc;

use anyhow::{bail, Context, Result};

use crate::core::{DType, Device, Life, MaskKind, Op, Tape, Tensor};

use super::lora::WellLora;
use super::rope::{rotate_half_matrix, Tables};
use super::tensors::T64;

/// Its shape (NanoModelConfig's body fields).
#[derive(Clone, Debug, PartialEq)]
pub struct Cfg {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub eps: f64,
    pub theta: f64,
}

impl Cfg {
    /// From a checkpoint's `cfg` (NanoModelConfig.__dict__); its RoPE base is 10000, fixed in its code.
    pub fn from_json(v: &serde_json::Value) -> Result<Cfg> {
        let u = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).with_context(|| format!("cfg.{k}"));
        Ok(Cfg {
            vocab: u("vocab_size")?,
            hidden: u("hidden_size")?,
            layers: u("n_layers")?,
            heads: u("n_heads")?,
            head_dim: u("head_dim")?,
            ffn: u("intermediate_size")?,
            eps: v.get("rms_eps").and_then(|x| x.as_f64()).unwrap_or(1e-5),
            theta: 10000.0,
        })
    }

    /// The body's parameter names, in torch's named_parameters order.
    pub fn names(&self) -> Vec<String> {
        let mut out = vec!["embed.weight".to_string()];
        for i in 0..self.layers {
            for m in ["attn_norm", "qkv", "o", "mlp_norm", "gate", "up", "down"] {
                out.push(format!("blocks.{i}.{m}.weight"));
            }
        }
        out.push("final_norm.weight".into());
        out
    }

    /// The torch shape of a body parameter.
    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        let (h, nd, f) = (self.hidden, self.heads * self.head_dim, self.ffn);
        let m = name.trim_end_matches(".weight").rsplit('.').next().unwrap_or("");
        Ok(match (name, m) {
            ("embed.weight", _) => vec![self.vocab, h],
            ("final_norm.weight", _) => vec![h],
            (_, "attn_norm" | "mlp_norm") => vec![h],
            (_, "qkv") => vec![3 * nd, h],
            (_, "o") => vec![h, nd],
            (_, "gate" | "up") => vec![f, h],
            (_, "down") => vec![h, f],
            _ => bail!("not a body parameter: {name}"),
        })
    }
}

/// The row length from which L3's tiles take its attention (Body::attn_tiles). Read on the discrete GPU (its 12 x 128
/// heads, the op forward and backward): the coopmat tiles 7.55 ms against composed 7.06 at T 1008, 20.5 against 21.7 at T 2048, and
/// its short rows pay each tile kernel's fixed walk (12 workgroups at T 35: rows like for like 19.0 ms against L4's 18.6); the step's
/// footprint is the tiles' at any length (T 2048: 2.33 GB against 3.89).
pub const ATTN_TILES_FROM_T: usize = 1024;

/// Model weights's tensors on a tape, by torch name.
pub struct Body {
    pub cfg: Cfg,
    pub params: BTreeMap<String, Tensor>,
    /// E3's L3 (INCUBATOR_LIFT_ATTN_TILES, read once at load): a row of at least this many tokens takes each block's attention as
    /// one `Op::Attention` (a device runs it by tiles, never [n, T, T]); a shorter row, or None (the lift off), the composed Bmm,
    /// Scale, Mask, SoftmaxSink, Bmm. On the CPU the two read bit for bit. NANO_ATTN_TILES_FROM_T names the length (default
    /// ATTN_TILES_FROM_T; 1 is every row).
    pub attn_tiles: Option<usize>,
}

impl Body {
    /// Every body tensor from `weights` (torch names, `prefix` before each), held Persistent in `dtype`; `trainable`
    /// lets grads flow to them (a body sit), else they are its frozen body.
    pub fn load<D: Device + 'static>(
        tape: &mut Tape<D>,
        cfg: Cfg,
        weights: &BTreeMap<String, T64>,
        prefix: &str,
        dtype: DType,
        trainable: bool,
    ) -> Result<Body> {
        let mut params = BTreeMap::new();
        for n in cfg.names() {
            let w = weights.get(&format!("{prefix}{n}")).with_context(|| format!("no body tensor {prefix}{n}"))?;
            let want = cfg.shape(&n)?;
            if w.shape != want {
                bail!("{n}: shape {:?}, its cfg says {want:?}", w.shape);
            }
            let t = tape.leaf(&format!("nano.{n}"), &want, dtype, &w.data, Life::Persistent, trainable)?;
            params.insert(n, t);
        }
        let attn_tiles = if crate::lift::on(crate::lift::Lift::AttnTiles).map_err(|e| anyhow::anyhow!("{e}"))? {
            Some(match std::env::var("NANO_ATTN_TILES_FROM_T") {
                Ok(v) => v.parse::<usize>().ok().filter(|&n| n >= 1).with_context(|| format!("NANO_ATTN_TILES_FROM_T={v} is not a length of 1 or more"))?,
                Err(_) => ATTN_TILES_FROM_T,
            })
        } else {
            None
        };
        Ok(Body { cfg, params, attn_tiles })
    }

    fn p(&self, name: &str) -> &Tensor {
        &self.params[name]
    }

    /// `[T, h]` hidden states of `ids` (its `encode`, the final norm in it). `tag` names this call's step inputs (the
    /// tables), unique within the step.
    pub fn encode<D: Device + 'static>(&self, tape: &mut Tape<D>, ids: &[u32], tables: &Tables, tag: &str) -> Result<Tensor> {
        self.encode_well(tape, ids, tables, tag, None)
    }

    /// `encode(well=True)`: each block's Linear takes lora_well's delta where the adapter has a room there (lora.rs); None is
    /// the keep body, op for op as `encode`.
    pub fn encode_well<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        ids: &[u32],
        tables: &Tables,
        tag: &str,
        well: Option<&WellLora>,
    ) -> Result<Tensor> {
        self.encode_ckpt(tape, ids, tables, tag, well, Ckpt::OFF)
    }

    /// Embed `ids` and stage RoPE `(cos, sin, rot)` inputs on `tape`, returning `(x0, cos, sin, rot)`.
    pub fn embed_and_rope<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        ids: &[u32],
        tables: &Tables,
        tag: &str,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let c = &self.cfg;
        let (t, d) = (ids.len(), c.head_dim);
        if t == 0 {
            bail!("an empty run");
        }
        if let Some(&bad) = ids.iter().find(|&&i| i as usize >= c.vocab) {
            bail!("id {bad} past vocab {}", c.vocab);
        }
        let dt = self.p("embed.weight").dtype;
        let (cos, sin) = tables.head(t);
        let cos = tape.input(&format!("nano.cos.{tag}"), &[t, d], dt, &cos)?;
        let sin = tape.input(&format!("nano.sin.{tag}"), &[t, d], dt, &sin)?;
        let rot = tape.input(&format!("nano.rot.{tag}"), &[d, d], dt, &rotate_half_matrix(d))?;
        let x = tape.op(Op::GetRows { ids: Rc::from(ids.to_vec()) }, &[self.p("embed.weight")])?;
        Ok((x, cos, sin, rot))
    }

    /// Run transformer blocks in `range` over `x`, with optional LoRA parameter map (`b{i}_{m}_{A,B}`) and scale `lora_ar`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_range<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        mut x: Tensor,
        range: std::ops::Range<usize>,
        cos: &Tensor,
        sin: &Tensor,
        rot: &Tensor,
        lora_params: Option<&BTreeMap<String, Tensor>>,
        lora_ar: f64,
        ckpt: Ckpt,
    ) -> Result<Tensor> {
        let t = x.shape[0];
        for i in range {
            let bw = self.block_w_from_map(i, lora_params, lora_ar);
            let x_needs_grad = tape.needs_grad(&x);
            let held = if bw.lora.is_empty() && !x_needs_grad {
                ckpt.frozen
            } else {
                t >= ckpt.upper_from_t
            };
            if !held {
                x = block(tape, &bw, &x, cos, sin, rot)?;
                continue;
            }
            let mut ins = vec![x.clone(), cos.clone(), sin.clone(), rot.clone()];
            ins.extend(bw.lora.values().flat_map(|(a, b)| [a.clone(), b.clone()]));
            let outs = tape.checkpoint(&ins, move |tape, ins| {
                block(tape, &bw, &ins[0], &ins[1], &ins[2], &ins[3])
                    .map(|y| vec![y])
                    .map_err(|e| crate::core::CoreError::Tape(format!("{e:#}")))
            })?;
            x = outs.into_iter().next().context("a block region returned nothing")?;
        }
        Ok(x)
    }

    /// Apply `final_norm.weight` RMSNorm to hidden states `[T, h]`.
    pub fn apply_final_norm<D: Device + 'static>(&self, tape: &mut Tape<D>, x: &Tensor) -> Result<Tensor> {
        rms(tape, x, self.p("final_norm.weight"), self.cfg.eps)
    }

    /// `encode_well` with blocks held as the tape's checkpoint regions (`Ckpt`): the same ops in the same order, so the same
    /// sums; what the step keeps between them is what changes (a long row's step fits).
    pub fn encode_ckpt<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        ids: &[u32],
        tables: &Tables,
        tag: &str,
        well: Option<&WellLora>,
        ckpt: Ckpt,
    ) -> Result<Tensor> {
        let (x, cos, sin, rot) = self.embed_and_rope(tape, ids, tables, tag)?;
        let (lmap, ar) = match well {
            Some(l) => (Some(&l.params), l.alpha / l.r as f64),
            None => (None, 0.0),
        };
        let x = self.encode_range(tape, x, 0..self.cfg.layers, &cos, &sin, &rot, lmap, ar, ckpt)?;
        self.apply_final_norm(tape, &x)
    }

    /// Block `i`'s weights and its adapter rooms, owned, so a checkpoint region can hold them
    fn block_w_from_map(&self, i: usize, lora_params: Option<&BTreeMap<String, Tensor>>, ar: f64) -> BlockW {
        let mut w = BTreeMap::new();
        let mut lora = BTreeMap::new();
        for m in ["attn_norm", "qkv", "o", "mlp_norm", "gate", "up", "down"] {
            w.insert(m, self.p(&format!("blocks.{i}.{m}.weight")).clone());
        }
        if let Some(params) = lora_params {
            for m in ["qkv", "o", "gate", "up", "down"] {
                if let (Some(a), Some(b)) = (params.get(&format!("b{i}_{m}_A")), params.get(&format!("b{i}_{m}_B"))) {
                    lora.insert(m, (a.clone(), b.clone()));
                }
            }
        }
        BlockW { cfg: self.cfg.clone(), w, lora, ar, tiles: self.attn_tiles }
    }
}

impl Body {
    /// E3's L4 on the device: a bf16 shadow of every block's frozen matmul weight (qkv, o, gate, up, down), so model weights's
    /// matmuls run on bf16 cooperative matrices (its torch body's own dtype; vk::devtape::VkDevice::shadow_bf16). Refused by name
    /// on a trainable body (a shadow would go stale at the first step). Returns the weights shadowed.
    pub fn shadow_bf16(&self, tape: &mut Tape<crate::vk::devtape::VkDevice>) -> Result<usize> {
        let mut n = 0;
        for i in 0..self.cfg.layers {
            for m in ["qkv", "o", "gate", "up", "down"] {
                let w = self.p(&format!("blocks.{i}.{m}.weight"));
                if tape.needs_grad(w) {
                    bail!("shadow_bf16: blocks.{i}.{m}.weight takes a grad (a body sit); a bf16 shadow is for its frozen body only");
                }
                tape.dev.shadow_bf16(w).map_err(|e| anyhow::anyhow!("{e}"))?;
                n += 1;
            }
        }
        Ok(n)
    }
}

/// What `encode_ckpt` keeps between blocks. A frozen block (no adapter room) held as a region keeps only its output: no grad
/// flows through it, so its backward never recomputes it. An adapter block held as a region keeps its input and recomputes
/// its inside in the backward (one more forward of that block), so only one block's inside lives at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ckpt {
    pub frozen: bool,
    /// adapter blocks are held as regions when the row has at least this many tokens
    pub upper_from_t: usize,
}

impl Ckpt {
    pub const OFF: Ckpt = Ckpt { frozen: false, upper_from_t: usize::MAX };

    /// Frozen blocks always held; adapter blocks held from `t` tokens.
    pub fn long_rows(t: usize) -> Ckpt {
        Ckpt { frozen: true, upper_from_t: t }
    }
}

/// One block's weights and its adapter's rooms (module -> (A, B)), with alpha / r.
#[derive(Clone)]
struct BlockW {
    cfg: Cfg,
    w: BTreeMap<&'static str, Tensor>,
    lora: BTreeMap<&'static str, (Tensor, Tensor)>,
    ar: f64,
    tiles: Option<usize>,
}

/// One block of model weights (and lora_well's delta where `bw` has a room), op for op as its torch block.
fn block<D: Device + 'static>(tape: &mut Tape<D>, bw: &BlockW, x: &Tensor, cos: &Tensor, sin: &Tensor, rot: &Tensor) -> Result<Tensor> {
    let c = &bw.cfg;
    let (t, n, d) = (x.shape[0], c.heads, c.head_dim);
    let lin = |tape: &mut Tape<D>, x: &Tensor, m: &str| -> Result<Tensor> {
        let y = lin(tape, x, &bw.w[m])?;
        match bw.lora.get(m) {
            Some((a, b)) => {
                // WellLora::delta, op for op
                let xa = tape.op(Op::Matmul { ta: false, tb: true }, &[x, a])?;
                let xab = tape.op(Op::Matmul { ta: false, tb: true }, &[&xa, b])?;
                let dl = tape.op(Op::Scale(bw.ar), &[&xab])?;
                Ok(tape.op(Op::Add, &[&y, &dl])?)
            }
            None => Ok(y),
        }
    };
    let scale = (d as f64).powf(-0.5);
    let a = rms(tape, x, &bw.w["attn_norm"], c.eps)?;
    let qkv = lin(tape, &a, "qkv")?;
    let qkv = tape.op(Op::Reshape { shape: Rc::from(vec![t, 3, n, d]) }, &[&qkv])?;
    let qkv = tape.op(Op::Permute { perm: Rc::from(vec![1usize, 2, 0, 3]) }, &[&qkv])?;
    let qkv = tape.op(Op::Reshape { shape: Rc::from(vec![3, n * t * d]) }, &[&qkv])?;
    let part = |tape: &mut Tape<D>, j: u32| -> Result<Tensor> {
        let p = tape.op(Op::GetRows { ids: Rc::from(vec![j]) }, &[&qkv])?;
        Ok(tape.op(Op::Reshape { shape: Rc::from(vec![n, t, d]) }, &[&p])?)
    };
    let (q, k, v) = (part(tape, 0)?, part(tape, 1)?, part(tape, 2)?);
    let q = rope(tape, &q, cos, sin, rot, n, t, d)?;
    let k = rope(tape, &k, cos, sin, rot, n, t, d)?;
    let y = if bw.tiles.is_some_and(|from| t >= from) {
        tape.op(Op::Attention { scale }, &[&q, &k, &v])?
    } else {
        let s = tape.op(Op::Bmm { ta: false, tb: true }, &[&q, &k])?;
        let s = tape.op(Op::Scale(scale), &[&s])?;
        let s = tape.op(Op::Mask { kind: MaskKind::Causal { offset: 0 } }, &[&s])?;
        let att = tape.op(Op::SoftmaxSink, &[&s])?;
        tape.op(Op::Bmm { ta: false, tb: false }, &[&att, &v])?
    };
    let y = tape.op(Op::Permute { perm: Rc::from(vec![1usize, 0, 2]) }, &[&y])?;
    let y = tape.op(Op::Reshape { shape: Rc::from(vec![t, n * d]) }, &[&y])?;
    let o = lin(tape, &y, "o")?;
    let x = tape.op(Op::Add, &[x, &o])?;
    let m = rms(tape, &x, &bw.w["mlp_norm"], c.eps)?;
    let g = lin(tape, &m, "gate")?;
    let g = tape.op(Op::Silu, &[&g])?;
    let u = lin(tape, &m, "up")?;
    let gu = tape.op(Op::Mul, &[&g, &u])?;
    let dn = lin(tape, &gu, "down")?;
    Ok(tape.op(Op::Add, &[&x, &dn])?)
}

/// `x @ w^T`, torch's bias-free Linear (w stored `[out, in]`).
fn lin<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, w: &Tensor) -> Result<Tensor> {
    Ok(tape.op(Op::Matmul { ta: false, tb: true }, &[x, w])?)
}

/// Its RMSNorm: `w * x * rsqrt(mean(x^2) + eps)`.
fn rms<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let y = tape.op(Op::RmsNorm { eps }, &[x])?;
    Ok(tape.op(Op::Mul, &[&y, w])?)
}

/// `x cos + rotate_half(x) sin` on `[n, T, d]`, its tables `[T, d]`.
#[allow(clippy::too_many_arguments)]
fn rope<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rot: &Tensor,
    n: usize,
    t: usize,
    d: usize,
) -> Result<Tensor> {
    let xc = tape.op(Op::Mul, &[x, cos])?;
    let flat = tape.op(Op::Reshape { shape: Rc::from(vec![n * t, d]) }, &[x])?;
    let r = tape.op(Op::Matmul { ta: false, tb: false }, &[&flat, rot])?;
    let r = tape.op(Op::Reshape { shape: Rc::from(vec![n, t, d]) }, &[&r])?;
    let rs = tape.op(Op::Mul, &[&r, sin])?;
    Ok(tape.op(Op::Add, &[&xc, &rs])?)
}

/// Its pools of `[T, h]` hidden states, read on the host: the last token and the mean (`hseq.mean(dim=1)`).
pub fn pools(hidden: &[f64], t: usize, h: usize) -> (Vec<f64>, Vec<f64>) {
    let last = hidden[(t - 1) * h..t * h].to_vec();
    let mut mean = vec![0.0; h];
    for r in 0..t {
        for j in 0..h {
            mean[j] += hidden[r * h + j];
        }
    }
    mean.iter_mut().for_each(|v| *v /= t as f64);
    (last, mean)
}
