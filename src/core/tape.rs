//! The reverse tape over the fixed op set, with activation-checkpoint regions.
//!
//! Every op output, step input and grad the tape makes is a `Step` buffer it owns; [`Tape::end_step`] frees them
//! all, so the arena reads zero step-lived bytes after a step. Params are `Persistent` and freed by name only.
//!
//! A checkpoint region runs a closure over the tensors it is handed, keeps only its outputs, and frees every
//! activation inside it. In the backward the closure runs again on the same inputs, the region's ops are walked
//! in reverse at the region's place on the tape, and the recomputed activations are freed. The CPU reference is
//! deterministic and the accumulation order is the same, so a region gives the same loss and grads bit for bit.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use super::arena::{BufId, Life};
use super::device::Device;
use super::dtype::DType;
use super::error::{CoreError, Result};
use super::op::Op;
use super::tensor::Tensor;

/// A region's body: reads only the tensors it is handed (and constants), returns its outputs.
pub type RegionFn<D> = dyn Fn(&mut Tape<D>, &[Tensor]) -> Result<Vec<Tensor>>;

enum Node<D: Device> {
    Op {
        op: Op,
        ins: Vec<Tensor>,
        out: Tensor,
    },
    Region {
        ins: Vec<Tensor>,
        outs: Vec<Tensor>,
        f: Rc<RegionFn<D>>,
    },
}

impl<D: Device> Node<D> {
    fn inputs(&self) -> &[Tensor] {
        match self {
            Node::Op { ins, .. } | Node::Region { ins, .. } => ins,
        }
    }

    fn output_ids(&self) -> Vec<BufId> {
        match self {
            Node::Op { out, .. } => vec![out.id],
            Node::Region { outs, .. } => outs.iter().map(|t| t.id).collect(),
        }
    }
}

pub struct Tape<D: Device> {
    pub dev: D,
    nodes: Vec<Node<D>>,
    needs_grad: HashSet<BufId>,
    params: HashSet<BufId>,
    grads: HashMap<BufId, Tensor>,
    step: HashMap<BufId, Tensor>,
    seq: u64,
    /// Every name this tape issued this step, and its live params' names: a name is one buffer's, never reused.
    names: HashSet<String>,
    /// A backward ran this step; a second one is refused until [`Tape::end_step`].
    backed: bool,
}

impl<D: Device + 'static> Tape<D> {
    pub fn new(dev: D) -> Self {
        Tape {
            dev,
            nodes: Vec::new(),
            needs_grad: HashSet::new(),
            params: HashSet::new(),
            grads: HashMap::new(),
            step: HashMap::new(),
            seq: 0,
            names: HashSet::new(),
            backed: false,
        }
    }

    /// Claim `name` for one buffer; a name this tape already issued (this step, or a live param's) is refused.
    fn claim(&mut self, name: &str) -> Result<()> {
        if !self.names.insert(name.to_string()) {
            return Err(CoreError::Tape(format!("name collision: {name}")));
        }
        Ok(())
    }

    /// A leaf tensor under `name`, holding `data`.
    pub fn leaf(
        &mut self,
        name: &str,
        shape: &[usize],
        dtype: DType,
        data: &[f64],
        life: Life,
        needs_grad: bool,
    ) -> Result<Tensor> {
        // `op#n` and `grad:..` are the tape's own names; a leaf never wears one
        if name.contains('#') || name.starts_with("grad:") || name.starts_with("scratch:") {
            return Err(CoreError::Tape(format!("reserved name: {name}")));
        }
        self.claim(name)?;
        let t = match self.dev.alloc(name, shape, dtype, life) {
            Ok(t) => t,
            Err(e) => {
                self.names.remove(name);
                return Err(e);
            }
        };
        if let Err(e) = self.dev.upload(&t, data) {
            self.names.remove(name);
            self.dev.free(t.id)?;
            return Err(e);
        }
        match life {
            Life::Step => {
                self.step.insert(t.id, t.clone());
            }
            Life::Persistent => {
                self.params.insert(t.id);
            }
        }
        if needs_grad {
            self.needs_grad.insert(t.id);
        }
        Ok(t)
    }

    /// A persistent or step `DType::F32` leaf uploaded directly from `&[f32]` (no `Vec<f64>` staging buffer).
    pub fn leaf_f32(
        &mut self,
        name: &str,
        shape: &[usize],
        data: &[f32],
        life: Life,
        needs_grad: bool,
    ) -> Result<Tensor> {
        if name.contains('#') || name.starts_with("grad:") || name.starts_with("scratch:") {
            return Err(CoreError::Tape(format!("reserved name: {name}")));
        }
        self.claim(name)?;
        let t = match self.dev.alloc(name, shape, DType::F32, life) {
            Ok(t) => t,
            Err(e) => {
                self.names.remove(name);
                return Err(e);
            }
        };
        if let Err(e) = self.dev.upload_f32(&t, data) {
            self.names.remove(name);
            self.dev.free(t.id)?;
            return Err(e);
        }
        match life {
            Life::Step => {
                self.step.insert(t.id, t.clone());
            }
            Life::Persistent => {
                self.params.insert(t.id);
            }
        }
        if needs_grad {
            self.needs_grad.insert(t.id);
        }
        Ok(t)
    }

    /// A persistent trained tensor (an adapter weight): grads flow to it, it outlives the step.
    pub fn param(
        &mut self,
        name: &str,
        shape: &[usize],
        dtype: DType,
        data: &[f64],
    ) -> Result<Tensor> {
        self.leaf(name, shape, dtype, data, Life::Persistent, true)
    }

    /// A step input with no grad.
    pub fn input(
        &mut self,
        name: &str,
        shape: &[usize],
        dtype: DType,
        data: &[f64],
    ) -> Result<Tensor> {
        self.leaf(name, shape, dtype, data, Life::Step, false)
    }

    /// A raw byte buffer leaf (`DType::U8`, no grad), e.g. frozen MXFP4 expert blocks kept packed on device.
    pub fn leaf_bytes(&mut self, name: &str, data: &[u8], life: Life) -> Result<Tensor> {
        self.claim(name)?;
        let t = self.dev.alloc(name, &[data.len()], DType::U8, life)?;
        if let Err(e) = self.dev.upload_bytes(&t, data) {
            self.dev.free(t.id).ok();
            self.names.remove(name);
            return Err(e);
        }
        match life {
            Life::Step => {
                self.step.insert(t.id, t.clone());
            }
            Life::Persistent => {
                self.params.insert(t.id);
            }
        }
        Ok(t)
    }

    pub fn free_param(&mut self, t: &Tensor) -> Result<()> {
        if !self.params.remove(&t.id) {
            return Err(CoreError::Arena(format!(
                "not a param of this tape: {}",
                t.id
            )));
        }
        self.needs_grad.remove(&t.id);
        if let Some(name) = self.dev.arena().name(t.id) {
            let name = name.to_string();
            self.names.remove(&name);
        }
        self.dev.free(t.id)
    }

    pub fn needs_grad(&self, t: &Tensor) -> bool {
        self.needs_grad.contains(&t.id)
    }

    /// Run one op of the fixed set and write it to the tape. The output keeps the first input's dtype.
    pub fn op(&mut self, op: Op, ins: &[&Tensor]) -> Result<Tensor> {
        let shapes: Vec<&[usize]> = ins.iter().map(|t| t.shape.as_slice()).collect();
        let shape = op.out_shape(&shapes)?;
        self.seq += 1;
        let name = format!("{}#{}", op.name(), self.seq);
        self.claim(&name)?;
        let out = self.dev.alloc(&name, &shape, ins[0].dtype, Life::Step)?;
        self.step.insert(out.id, out.clone());
        self.dev.forward(&op, ins, &out)?;
        if ins.iter().any(|t| self.needs_grad.contains(&t.id)) {
            self.needs_grad.insert(out.id);
        }
        self.nodes.push(Node::Op {
            op,
            ins: ins.iter().map(|t| (*t).clone()).collect(),
            out: out.clone(),
        });
        Ok(out)
    }

    /// `op` recorded with its forward value handed in (`y`, the op's output kept from an earlier run of the same inputs)
    /// instead of computed; its backward is the op's own, a function of its inputs alone, so gradients flow as through
    /// `op`. L6: a checkpoint region's replay reads its base expert outputs kept from its forward.
    /// A `y` of another length than the op's output is refused by name.
    pub fn op_kept(&mut self, op: Op, ins: &[&Tensor], y: &[f64]) -> Result<Tensor> {
        let shapes: Vec<&[usize]> = ins.iter().map(|t| t.shape.as_slice()).collect();
        let shape = op.out_shape(&shapes)?;
        let n: usize = shape.iter().product();
        if y.len() != n {
            return Err(CoreError::Shape(format!("{}: a kept forward of {} values for an output of {n}", op.name(), y.len())));
        }
        self.seq += 1;
        let name = format!("{}#{}", op.name(), self.seq);
        self.claim(&name)?;
        let out = self.dev.alloc(&name, &shape, ins[0].dtype, Life::Step)?;
        self.step.insert(out.id, out.clone());
        self.dev.upload(&out, y)?;
        if ins.iter().any(|t| self.needs_grad.contains(&t.id)) {
            self.needs_grad.insert(out.id);
        }
        self.nodes.push(Node::Op {
            op,
            ins: ins.iter().map(|t| (*t).clone()).collect(),
            out: out.clone(),
        });
        Ok(out)
    }

    /// An activation-checkpoint region: `f` runs on `ins`, its outputs are kept and every activation inside is
    /// freed; the backward recomputes them. A grad-carrying tensor `f` reads without being handed it is refused,
    /// as is an output that is one of `ins`.
    pub fn checkpoint<F>(&mut self, ins: &[Tensor], f: F) -> Result<Vec<Tensor>>
    where
        F: Fn(&mut Tape<D>, &[Tensor]) -> Result<Vec<Tensor>> + 'static,
    {
        let base = self.nodes.len();
        let outs = match f(self, ins) {
            Ok(o) => o,
            Err(e) => {
                self.drop_nodes(base, &HashSet::new())?;
                return Err(e);
            }
        };
        let in_ids: HashSet<BufId> = ins.iter().map(|t| t.id).collect();
        let mut produced: HashSet<BufId> = HashSet::new();
        let mut fault = None;
        for node in &self.nodes[base..] {
            for t in node.inputs() {
                if !in_ids.contains(&t.id)
                    && !produced.contains(&t.id)
                    && self.needs_grad.contains(&t.id)
                {
                    let name = self.dev.arena().name(t.id).unwrap_or("?").to_string();
                    fault = Some(format!("reads {name} without being handed it"));
                }
            }
            produced.extend(node.output_ids());
        }
        if let Some(o) = outs.iter().find(|o| in_ids.contains(&o.id)) {
            fault = Some(format!("returns its own input {}", o.id));
        }
        let keep: HashSet<BufId> = outs.iter().map(|t| t.id).collect();
        if let Some(msg) = fault {
            // leave the tape as it was before the region
            self.drop_nodes(base, &HashSet::new())?;
            return Err(CoreError::Region(msg));
        }
        self.drop_nodes(base, &keep)?;
        self.nodes.push(Node::Region {
            ins: ins.to_vec(),
            outs: outs.clone(),
            f: Rc::new(f),
        });
        Ok(outs)
    }

    /// Reverse over the whole tape from `out`, seeded with `seed` (ones when `None`). Called once per step.
    pub fn backward(&mut self, out: &Tensor, seed: Option<&[f64]>) -> Result<()> {
        if self.backed {
            return Err(CoreError::Tape(
                "a second backward in one step (grads would double); end_step first".into(),
            ));
        }
        // the seed is read before the tape is marked backed, so a refused seed leaves it reusable
        let ones;
        let s = match seed {
            Some(s) => s,
            None => {
                ones = vec![1.0; out.numel()];
                &ones
            }
        };
        if s.len() != out.numel() {
            return Err(CoreError::Tape(format!(
                "a seed of {} values for an output of {}",
                s.len(),
                out.numel()
            )));
        }
        if let Some(v) = s.iter().find(|v| !v.is_finite()) {
            return Err(CoreError::Tape(format!("a seed value {v} is not finite")));
        }
        self.backed = true;
        let g = self.grad_buf(out)?;
        self.dev.upload(&g, s)?;
        let hi = self.nodes.len();
        self.run_backward(0, hi)
    }

    pub fn grad(&self, t: &Tensor) -> Option<Tensor> {
        self.grads.get(&t.id).cloned()
    }

    pub fn read(&self, t: &Tensor) -> Result<Vec<f64>> {
        self.dev.download(t)
    }

    /// Free every step-lived buffer the tape made (inputs, activations, grads) and clear the tape.
    pub fn end_step(&mut self) -> Result<()> {
        self.nodes.clear();
        self.grads.clear();
        let mut ids: Vec<BufId> = self.step.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            self.release(id)?;
        }
        let params = &self.params;
        self.needs_grad.retain(|id| params.contains(id));
        let arena = self.dev.arena();
        self.names = params
            .iter()
            .filter_map(|id| arena.name(*id).map(str::to_string))
            .collect();
        self.backed = false;
        Ok(())
    }

    fn grad_buf(&mut self, t: &Tensor) -> Result<Tensor> {
        if let Some(g) = self.grads.get(&t.id) {
            return Ok(g.clone());
        }
        let of = self
            .dev
            .arena()
            .name(t.id)
            .ok_or_else(|| CoreError::Tape(format!("grad of a buffer not live: {}", t.id)))?;
        let name = format!("grad:{of}");
        self.claim(&name)?;
        let g = self.dev.alloc(&name, &t.shape, DType::F32, Life::Step)?;
        self.step.insert(g.id, g.clone());
        self.grads.insert(t.id, g.clone());
        Ok(g)
    }

    fn release(&mut self, id: BufId) -> Result<()> {
        self.needs_grad.remove(&id);
        match self.step.remove(&id) {
            Some(_) => self.dev.free(id),
            None => Ok(()),
        }
    }

    /// Take nodes `base..` off the tape, freeing their outputs (and those outputs' grads) not in `keep`.
    fn drop_nodes(&mut self, base: usize, keep: &HashSet<BufId>) -> Result<()> {
        let drained: Vec<Node<D>> = self.nodes.drain(base..).collect();
        for node in drained {
            for id in node.output_ids() {
                if keep.contains(&id) {
                    continue;
                }
                if let Some(g) = self.grads.remove(&id) {
                    self.release(g.id)?;
                }
                self.release(id)?;
            }
        }
        Ok(())
    }

    fn run_backward(&mut self, lo: usize, hi: usize) -> Result<()> {
        for i in (lo..hi).rev() {
            match &self.nodes[i] {
                Node::Op { op, ins, out } => {
                    let gout = match self.grads.get(&out.id) {
                        Some(g) => g.clone(),
                        None => continue,
                    };
                    let (op, ins) = (op.clone(), ins.clone());
                    let mut gins = Vec::with_capacity(ins.len());
                    for t in &ins {
                        gins.push(if self.needs_grad.contains(&t.id) {
                            Some(self.grad_buf(t)?)
                        } else {
                            None
                        });
                    }
                    let in_refs: Vec<&Tensor> = ins.iter().collect();
                    let g_refs: Vec<Option<&Tensor>> = gins.iter().map(|g| g.as_ref()).collect();
                    self.dev.backward(&op, &in_refs, &gout, &g_refs)?;
                }
                Node::Region { ins, outs, f } => {
                    if !outs.iter().any(|o| self.grads.contains_key(&o.id)) {
                        continue;
                    }
                    let (ins, outs, f) = (ins.clone(), outs.clone(), Rc::clone(f));
                    let base = self.nodes.len();
                    let fresh = f(self, &ins)?;
                    let mut aliased = Vec::new();
                    for (old, new) in outs.iter().zip(&fresh) {
                        if let Some(g) = self.grads.get(&old.id).cloned() {
                            self.grads.insert(new.id, g);
                            aliased.push(new.id);
                        }
                    }
                    let top = self.nodes.len();
                    self.run_backward(base, top)?;
                    for id in aliased {
                        self.grads.remove(&id);
                    }
                    self.drop_nodes(base, &HashSet::new())?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuDevice;

    fn vals(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s % 2001) as f64 / 1000.0 - 1.0
            })
            .collect()
    }

    /// A small layer: norm, up, silu, down, residual. Params arrive as region inputs.
    fn layer(t: &mut Tape<CpuDevice>, ins: &[Tensor]) -> Result<Vec<Tensor>> {
        let (x, w1, w2, g) = (&ins[0], &ins[1], &ins[2], &ins[3]);
        let h = t.op(Op::RmsNorm { eps: 1e-6 }, &[x])?;
        let h = t.op(Op::Mul, &[&h, g])?;
        let a = t.op(
            Op::Matmul {
                ta: false,
                tb: false,
            },
            &[&h, w1],
        )?;
        let s = t.op(Op::Silu, &[&a])?;
        let o = t.op(
            Op::Matmul {
                ta: false,
                tb: true,
            },
            &[&s, w2],
        )?;
        let y = t.op(Op::Add, &[&o, x])?;
        Ok(vec![y])
    }

    struct Run {
        loss: Vec<f64>,
        grads: Vec<Vec<f64>>,
        live_after_forward: usize,
        step_live_after: usize,
        live_after_free: usize,
    }

    fn run(ckpt: bool) -> Result<Run> {
        let (tn, d, f, v) = (5usize, 4usize, 6usize, 7usize);
        let mut t = Tape::new(CpuDevice::<f32>::new());
        let w1 = t.param("w1", &[d, f], DType::BF16, &vals(d * f, 1))?;
        let w2 = t.param("w2", &[d, f], DType::BF16, &vals(d * f, 2))?;
        let g = t.param("g", &[d], DType::F32, &vals(d, 3))?;
        let wo = t.param("wo", &[d, v], DType::F32, &vals(d * v, 4))?;
        let x0 = t.input("x", &[tn, d], DType::F32, &vals(tn * d, 5))?;
        let mut x = x0;
        for _ in 0..2 {
            let ins = vec![x.clone(), w1.clone(), w2.clone(), g.clone()];
            x = if ckpt {
                t.checkpoint(&ins, layer)?.remove(0)
            } else {
                layer(&mut t, &ins)?.remove(0)
            };
        }
        let logits = t.op(
            Op::Matmul {
                ta: false,
                tb: false,
            },
            &[&x, &wo],
        )?;
        let capped = t.op(Op::Softcap { cap: 3.0 }, &[&logits])?;
        let lp = t.op(Op::LogSoftmax { chunk: 2 }, &[&capped])?;
        let live_after_forward = t.dev.arena().live_bytes();
        let seed = vals(tn * v, 6);
        let loss = t.read(&lp)?;
        t.backward(&lp, Some(&seed))?;
        let params = [&w1, &w2, &g, &wo];
        let grads = params
            .iter()
            .map(|p| t.read(&t.grad(p).unwrap()))
            .collect::<Result<Vec<_>>>()?;
        t.end_step()?;
        let step_live_after = t.dev.arena().step_live_bytes();
        for p in params {
            t.free_param(p)?;
        }
        let live_after_free = t.dev.arena().live_bytes();
        Ok(Run {
            loss,
            grads,
            live_after_forward,
            step_live_after,
            live_after_free,
        })
    }

    #[test]
    fn checkpoint_region_same_grads() {
        let plain = run(false).unwrap();
        let ckpt = run(true).unwrap();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&plain.loss), bits(&ckpt.loss), "loss differs");
        // one grad for each of the four params, on both walks: a zip over a short list proves nothing
        assert_eq!(plain.grads.len(), 4, "plain walk grads");
        assert_eq!(ckpt.grads.len(), 4, "checkpointed walk grads");
        for (a, b) in plain.grads.iter().zip(&ckpt.grads) {
            assert_eq!(a.len(), b.len());
            assert!(a.iter().any(|x| *x != 0.0));
            assert_eq!(bits(a), bits(b), "grads differ");
        }
        assert!(
            ckpt.live_after_forward < plain.live_after_forward,
            "a region frees its activations: {} vs {}",
            ckpt.live_after_forward,
            plain.live_after_forward
        );
    }

    #[test]
    fn arena_zero_live_after_step() {
        for ckpt in [false, true] {
            let r = run(ckpt).unwrap();
            assert_eq!(r.step_live_after, 0);
            assert_eq!(r.live_after_free, 0);
        }
    }

    #[test]
    fn region_refuses_a_captured_param() {
        let mut t = Tape::new(CpuDevice::<f32>::new());
        let w = t
            .param("w", &[2, 2], DType::F32, &[1.0, 0.0, 0.0, 1.0])
            .unwrap();
        let x = t.input("x", &[1, 2], DType::F32, &[1.0, 2.0]).unwrap();
        let wc = w.clone();
        let live_before = t.dev.arena().live_bytes();
        let r = t.checkpoint(std::slice::from_ref(&x), move |t, ins| {
            Ok(vec![t.op(
                Op::Matmul {
                    ta: false,
                    tb: false,
                },
                &[&ins[0], &wc],
            )?])
        });
        assert!(matches!(r, Err(CoreError::Region(_))));
        assert_eq!(t.dev.arena().live_bytes(), live_before);
        t.end_step().unwrap();
        t.free_param(&w).unwrap();
        assert_eq!(t.dev.arena().live_bytes(), 0);
    }

    #[test]
    fn second_backward_refused() {
        let mut t = Tape::new(CpuDevice::<f32>::new());
        let w = t.param("w", &[2], DType::F32, &[1.0, 2.0]).unwrap();
        let x = t.input("x", &[2], DType::F32, &[3.0, 4.0]).unwrap();
        let y = t.op(Op::Mul, &[&x, &w]).unwrap();
        t.backward(&y, None).unwrap();
        let g1 = t.read(&t.grad(&w).unwrap()).unwrap();
        assert!(matches!(t.backward(&y, None), Err(CoreError::Tape(_))));
        // the refusal left the grads as they were, never doubled
        assert_eq!(t.read(&t.grad(&w).unwrap()).unwrap(), g1);
        t.end_step().unwrap();
        // a new step takes a backward again
        let x = t.input("x", &[2], DType::F32, &[1.0, 1.0]).unwrap();
        let y = t.op(Op::Mul, &[&x, &w]).unwrap();
        t.backward(&y, None).unwrap();
        assert_eq!(t.read(&t.grad(&w).unwrap()).unwrap(), vec![1.0, 1.0]);
        t.end_step().unwrap();
        t.free_param(&w).unwrap();
        assert_eq!(t.dev.arena().live_bytes(), 0);
    }

    #[test]
    fn bad_seed_refused_and_the_tape_stays_reusable() {
        let mut t = Tape::new(CpuDevice::<f32>::new());
        let w = t.param("w", &[2], DType::F32, &[1.0, 2.0]).unwrap();
        let x = t.input("x", &[2], DType::F32, &[3.0, 4.0]).unwrap();
        let y = t.op(Op::Mul, &[&x, &w]).unwrap();
        for bad in [vec![1.0], vec![1.0, 1.0, 1.0], vec![1.0, f64::NAN], vec![f64::INFINITY, 1.0]] {
            assert!(matches!(t.backward(&y, Some(&bad)), Err(CoreError::Tape(_))), "{bad:?}");
            // nothing was seeded: no grad was made, and the tape is not marked backed
            assert!(t.grad(&w).is_none());
            assert!(!t.backed);
        }
        // the same tape takes a good seed in the same step, and its grads are the seed's alone
        t.backward(&y, Some(&[2.0, 0.5])).unwrap();
        assert_eq!(t.read(&t.grad(&w).unwrap()).unwrap(), vec![6.0, 2.0]);
        t.end_step().unwrap();
        t.free_param(&w).unwrap();
        assert_eq!(t.dev.arena().live_bytes(), 0);
    }

    #[test]
    fn tape_names_unique() {
        let mut t = Tape::new(CpuDevice::<f32>::new());
        let w = t.param("w", &[2], DType::F32, &[1.0, 2.0]).unwrap();
        let x = t.input("x", &[2], DType::F32, &[3.0, 4.0]).unwrap();
        // a live name, a param's name, and a name issued earlier this step are each refused
        assert!(t.input("x", &[2], DType::F32, &[0.0, 0.0]).is_err());
        assert!(t.input("w", &[2], DType::F32, &[0.0, 0.0]).is_err());
        let y = t.op(Op::Mul, &[&x, &w]).unwrap();
        let yname = t.dev.arena().name(y.id).unwrap().to_string();
        for reserved in [yname.as_str(), "mul#99", "grad:x", "scratch:fwd:1"] {
            assert!(
                matches!(
                    t.input(reserved, &[1], DType::F32, &[0.0]),
                    Err(CoreError::Tape(_))
                ),
                "{reserved}"
            );
        }
        t.backward(&y, None).unwrap();
        let mut names = t.dev.arena().live_names();
        let n = names.len();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), n, "every live name is one buffer's");
        t.end_step().unwrap();
        // the step's names are free again; the param's is not
        t.input("x", &[2], DType::F32, &[0.0, 0.0]).unwrap();
        assert!(t.input("w", &[2], DType::F32, &[0.0, 0.0]).is_err());
        t.end_step().unwrap();
        t.free_param(&w).unwrap();
        t.input("w", &[1], DType::F32, &[0.0]).unwrap();
        t.end_step().unwrap();
        assert_eq!(t.dev.arena().live_bytes(), 0);
    }

    #[test]
    fn fully_masked_row_reads_finite_zeros() {
        // row 1 sees no key and has no sink: it reads zeros, its grads zero, nothing NaN anywhere
        let bits: Rc<[bool]> = Rc::from((0..9).map(|i| !(3..6).contains(&i)).collect::<Vec<_>>());
        let mut t = Tape::new(CpuDevice::<f32>::new());
        let x = t
            .leaf("x", &[3, 3], DType::F32, &vals(9, 4), Life::Step, true)
            .unwrap();
        let m = t
            .op(
                Op::Mask {
                    kind: crate::core::MaskKind::Keep(bits),
                },
                &[&x],
            )
            .unwrap();
        let p = t.op(Op::SoftmaxSink, &[&m]).unwrap();
        let pv = t.read(&p).unwrap();
        assert!(pv.iter().all(|v| v.is_finite()), "{pv:?}");
        assert_eq!(&pv[3..6], &[0.0, 0.0, 0.0]);
        for r in [0, 2] {
            let s: f64 = pv[r * 3..r * 3 + 3].iter().sum();
            assert!((s - 1.0).abs() < 1e-6);
        }
        t.backward(&p, Some(&vals(9, 5))).unwrap();
        let g = t.read(&t.grad(&x).unwrap()).unwrap();
        assert!(g.iter().all(|v| v.is_finite()), "{g:?}");
        assert_eq!(&g[3..6], &[0.0, 0.0, 0.0]);
        t.end_step().unwrap();
        assert_eq!(t.dev.arena().live_bytes(), 0);
    }

    /// The lean head holds one `[chunk,V]` and never `[T,V]`: the arena's peak over the forward is exactly its
    /// output plus one chunk of logits, and over the backward exactly the grads plus one chunk.
    #[test]
    fn lean_head_peak_bytes() {
        let (tn, d, v, chunk) = (64usize, 8usize, 4096usize, 8usize);
        let mut t = Tape::new(CpuDevice::<f32>::new());
        let w = t
            .param("lm_head", &[v, d], DType::F32, &vals(v * d, 1))
            .unwrap();
        let h = t
            .leaf(
                "h",
                &[tn, d],
                DType::F32,
                &vals(tn * d, 2),
                Life::Step,
                true,
            )
            .unwrap();
        let targets: Rc<[u32]> = Rc::from(
            (0..tn as u32)
                .map(|i| (i * 37) % v as u32)
                .collect::<Vec<_>>(),
        );
        let op = Op::LeanHead {
            targets,
            chunk,
            cap: Some(30.0),
        };
        let f32b = 4usize;
        let chunk_bytes = chunk * v * f32b;
        let whole = tn * v * f32b;

        let base = t.dev.arena().live_bytes();
        t.dev.arena_mut().reset_peak();
        let lp = t.op(op, &[&h, &w]).unwrap();
        let fwd_peak = t.dev.arena().peak_bytes() - base;
        assert_eq!(fwd_peak, tn * f32b + chunk_bytes, "forward peak");
        assert!(
            fwd_peak < whole / 4,
            "forward never near [T,V]: {fwd_peak} vs {whole}"
        );
        assert_eq!(
            t.dev.arena().live_bytes(),
            base + tn * f32b,
            "the chunk is freed"
        );

        let base = t.dev.arena().live_bytes();
        t.dev.arena_mut().reset_peak();
        t.backward(&lp, None).unwrap();
        let bwd_peak = t.dev.arena().peak_bytes() - base;
        let grads = tn * f32b + tn * d * f32b + v * d * f32b;
        assert_eq!(bwd_peak, grads + chunk_bytes, "backward peak");
        assert_eq!(
            t.dev.arena().live_bytes(),
            base + grads,
            "the chunk is freed"
        );

        let gw = t.read(&t.grad(&w).unwrap()).unwrap();
        let gh = t.read(&t.grad(&h).unwrap()).unwrap();
        assert!(gw.iter().all(|x| x.is_finite()) && gw.iter().any(|x| *x != 0.0));
        assert!(gh.iter().all(|x| x.is_finite()) && gh.iter().any(|x| *x != 0.0));
        t.end_step().unwrap();
        t.free_param(&w).unwrap();
        assert_eq!(t.dev.arena().live_bytes(), 0);
    }

    #[test]
    fn nested_regions_same_grads() {
        let go = |nested: bool| -> Vec<u64> {
            let mut t = Tape::new(CpuDevice::<f32>::new());
            let w = t.param("w", &[3, 3], DType::F32, &vals(9, 7)).unwrap();
            let x = t.input("x", &[2, 3], DType::F32, &vals(6, 8)).unwrap();
            let body = |t: &mut Tape<CpuDevice>, ins: &[Tensor]| -> Result<Vec<Tensor>> {
                let a = t.op(
                    Op::Matmul {
                        ta: false,
                        tb: false,
                    },
                    &[&ins[0], &ins[1]],
                )?;
                Ok(vec![t.op(Op::Silu, &[&a])?])
            };
            let y = if nested {
                t.checkpoint(&[x.clone(), w.clone()], move |t, ins| {
                    let inner = t.checkpoint(ins, body)?.remove(0);
                    Ok(vec![t.op(
                        Op::Matmul {
                            ta: false,
                            tb: false,
                        },
                        &[&inner, &ins[1]],
                    )?])
                })
                .unwrap()
                .remove(0)
            } else {
                let inner = body(&mut t, &[x.clone(), w.clone()]).unwrap().remove(0);
                t.op(
                    Op::Matmul {
                        ta: false,
                        tb: false,
                    },
                    &[&inner, &w],
                )
                .unwrap()
            };
            t.backward(&y, None).unwrap();
            let g = t.read(&t.grad(&w).unwrap()).unwrap();
            t.end_step().unwrap();
            assert_eq!(t.dev.arena().step_live_bytes(), 0);
            g.iter().map(|v| v.to_bits()).collect()
        };
        assert_eq!(go(false), go(true));
    }
}
