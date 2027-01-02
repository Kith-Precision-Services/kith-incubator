// SPDX-License-Identifier: Apache-2.0
//! The one transformer under the voice. The talker, the code predictor, the codec's two small ones and the ear's two are
//! the same pre-norm stack; they differ in width, in which norm and which feed-forward they use, in whether their
//! positions turn, and in what each step may see.

use anyhow::Result;

use super::kern::{add_bias, add_scaled_rows, gelu, layer_norm, par_rows, rms_norm, rows_by, silu, softmax, Mat};
use super::pool::{pool, Out};
use super::store::Store;

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub layers: usize,
    pub hidden: usize,
    pub inner: usize,
    pub heads: usize,
    /// Key and value heads, each shared by `heads / kv_heads` query heads.
    pub kv_heads: usize,
    pub head_dim: usize,
    pub theta: f64,
    pub eps: f32,
    /// How many steps a query sees, its own included; `None` is all of them.
    pub window: Option<usize>,
    pub kin: Kin,
}

/// Which published family the blocks are written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kin {
    /// RMSNorm, a gated SiLU feed-forward, queries and keys normed per head: the talker, the predictor, the ear.
    Qwen3,
    /// As Qwen3 without the query and key norms, each residual scaled per channel: the codec's decoder.
    CodecOut,
    /// LayerNorm, a plain GELU feed-forward, each residual scaled per channel: the codec's encoder.
    CodecIn,
    /// LayerNorm, a plain GELU feed-forward, a shift on every layer, no turning positions, and every step sees the whole
    /// block: the ear's encoder.
    Ear,
}

impl Kin {
    /// The names its files use: norms before attention and before the feed-forward, attention's way out, the
    /// feed-forward's layers in and out.
    fn names(self) -> [&'static str; 5] {
        match self {
            Kin::Qwen3 | Kin::CodecOut => {
                ["input_layernorm", "post_attention_layernorm", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj"]
            }
            Kin::CodecIn => ["input_layernorm", "post_attention_layernorm", "self_attn.o_proj", "mlp.fc1", "mlp.fc2"],
            Kin::Ear => ["self_attn_layer_norm", "final_layer_norm", "self_attn.out_proj", "fc1", "fc2"],
        }
    }

    fn gated(self) -> bool {
        matches!(self, Kin::Qwen3 | Kin::CodecOut)
    }

    fn scaled(self) -> bool {
        matches!(self, Kin::CodecOut | Kin::CodecIn)
    }
}

struct Norm {
    w: Vec<f32>,
    /// A LayerNorm's shift; empty for an RMSNorm.
    b: Vec<f32>,
    eps: f32,
}

impl Norm {
    fn load(s: &Store, name: &str, d: usize, eps: f32) -> Result<Norm> {
        let b = format!("{name}.bias");
        let b = if s.has(&b) { s.f32s(&b, &[d])? } else { Vec::new() };
        Ok(Norm { w: s.f32s(&format!("{name}.weight"), &[d])?, b, eps })
    }

    fn apply(&self, x: &mut [f32]) {
        if self.b.is_empty() {
            rms_norm(x, &self.w, self.eps)
        } else {
            layer_norm(x, &self.w, &self.b, self.eps)
        }
    }
}

/// A matrix and its shift, empty where the family has none.
struct Linear(Mat, Vec<f32>);

impl Linear {
    fn load(s: &Store, name: &str, out: usize, inp: usize) -> Result<Linear> {
        let b = format!("{name}.bias");
        let b = if s.has(&b) { s.f32s(&b, &[out])? } else { Vec::new() };
        Ok(Linear(s.mat(&format!("{name}.weight"), out, inp)?, b))
    }

    fn mul(&self, x: &[f32], y: &mut Vec<f32>) {
        self.0.mul(x, y);
        add_bias(y, &self.1);
    }
}

struct Block {
    norm_in: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    /// Query and key norms, one head wide.
    qk: Option<(Norm, Norm)>,
    norm_mid: Norm,
    /// A gated feed-forward's gate; `None` for the plain one.
    gate: Option<Linear>,
    up: Linear,
    down: Linear,
    /// What each residual is scaled by, attention's then the feed-forward's; empty for none.
    scale: [Vec<f32>; 2],
}

pub struct Lm {
    pub shape: Shape,
    blocks: Vec<Block>,
    /// Absent in the codec's encoder.
    norm: Option<Norm>,
    inv_freq: Vec<f32>,
}

/// What the stack has already seen: each layer's keys and values, a head at a time.
#[derive(Clone)]
pub struct Cache {
    layers: Vec<(Vec<f32>, Vec<f32>)>,
    /// Steps held, room for them, and the position of the next.
    len: usize,
    cap: usize,
    pub pos: usize,
}

impl Lm {
    /// `<at>.layers.N...`, and `<at>.norm` where the file has one.
    pub fn load(s: &Store, at: &str, shape: Shape) -> Result<Lm> {
        let Shape { hidden: h, inner, heads, kv_heads, head_dim: d, eps, kin, .. } = shape;
        let [norm_in, norm_mid, o, up, down] = kin.names();
        let blocks = (0..shape.layers)
            .map(|i| {
                let at = format!("{at}.layers.{i}");
                let m = |n: &str, r, c| Linear::load(s, &format!("{at}.{n}"), r, c);
                let norm = |n: &str, d| Norm::load(s, &format!("{at}.{n}"), d, eps);
                let scale = |n: &str| if kin.scaled() { s.f32s(&format!("{at}.{n}.scale"), &[h]) } else { Ok(Vec::new()) };
                Ok(Block {
                    norm_in: norm(norm_in, h)?,
                    q: m("self_attn.q_proj", heads * d, h)?,
                    k: m("self_attn.k_proj", kv_heads * d, h)?,
                    v: m("self_attn.v_proj", kv_heads * d, h)?,
                    o: m(o, h, heads * d)?,
                    qk: if kin == Kin::Qwen3 { Some((norm("self_attn.q_norm", d)?, norm("self_attn.k_norm", d)?)) } else { None },
                    norm_mid: norm(norm_mid, h)?,
                    gate: if kin.gated() { Some(m("mlp.gate_proj", inner, h)?) } else { None },
                    up: m(up, inner, h)?,
                    down: m(down, h, inner)?,
                    scale: [scale("self_attn_layer_scale")?, scale("mlp_layer_scale")?],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let last = format!("{at}.norm");
        let norm = if s.has(&format!("{last}.weight")) { Some(Norm::load(s, &last, h, eps)?) } else { None };
        let inv_freq = (0..d / 2).map(|i| shape.theta.powf(-2.0 * i as f64 / d as f64) as f32).collect();
        Ok(Lm { shape, blocks, norm, inv_freq })
    }

    pub fn cache(&self) -> Cache {
        Cache { layers: vec![(Vec::new(), Vec::new()); self.blocks.len()], len: 0, cap: 0, pos: 0 }
    }

    /// Walks the steps of `x` (`hidden` values each) after what the cache holds; `x` comes back as the last layer's
    /// output, normed.
    pub fn forward(&self, cache: &mut Cache, x: &mut [f32]) {
        let t = x.len() / self.shape.hidden;
        self.walk(&mut [cache], &[t], x);
    }

    /// The same for many at once, each with a past of its own: `x` holds `steps[0]` steps for the first cache, then
    /// `steps[1]` for the second, and so on. The weights are read once for all of them, which is most of the cost, and
    /// each comes out as it would alone.
    pub fn walk(&self, caches: &mut [&mut Cache], steps: &[usize], x: &mut [f32]) {
        let (h, kvh, d) = (self.shape.hidden, self.shape.kv_heads, self.shape.head_dim);
        assert!(caches.len() == steps.len() && x.len() == steps.iter().sum::<usize>() * h, "voice: a walk's steps");
        if x.is_empty() {
            return;
        }
        // Each row's cache, and its place among that cache's new steps.
        let row: Vec<(usize, usize)> = steps.iter().enumerate().flat_map(|(c, &t)| (0..t).map(move |s| (c, s))).collect();
        for (c, &t) in caches.iter_mut().zip(steps) {
            c.make_room(t, kvh, d, self.shape.window);
        }
        let turn: Vec<(f32, f32)> = row
            .iter()
            .flat_map(|&(c, s)| {
                let p = (caches[c].pos + s) as f32;
                self.inv_freq.iter().map(move |f| (p * f).sin_cos()).map(|(s, c)| (c, s))
            })
            .collect();
        let (mut a, mut q, mut k, mut v, mut g, mut u) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (l, b) in self.blocks.iter().enumerate() {
            a.clear();
            a.extend_from_slice(x);
            b.norm_in.apply(&mut a);
            b.q.mul(&a, &mut q);
            b.k.mul(&a, &mut k);
            b.v.mul(&a, &mut v);
            if let Some((qn, kn)) = &b.qk {
                qn.apply(&mut q);
                kn.apply(&mut k);
            }
            if self.shape.kin != Kin::Ear {
                rotate(&mut q, self.shape.heads * d, d, &turn);
                rotate(&mut k, kvh * d, d, &turn);
            }
            for (r, &(c, s)) in row.iter().enumerate() {
                let (len, cap) = (caches[c].len, caches[c].cap);
                let (keys, vals) = &mut caches[c].layers[l];
                for head in 0..kvh {
                    let (to, from) = ((head * cap + len + s) * d, (r * kvh + head) * d);
                    keys[to..to + d].copy_from_slice(&k[from..from + d]);
                    vals[to..to + d].copy_from_slice(&v[from..from + d]);
                }
            }
            self.attend(&mut q, l, caches, steps, &row);
            b.o.mul(&q, &mut a);
            add(x, &a, &b.scale[0]);

            a.clear();
            a.extend_from_slice(x);
            b.norm_mid.apply(&mut a);
            b.up.mul(&a, &mut u);
            match &b.gate {
                Some(gate) => {
                    gate.mul(&a, &mut g);
                    u.iter_mut().zip(&g).for_each(|(u, &g)| *u *= silu(g));
                }
                None => par_rows(&mut u, self.shape.inner, |r| r.iter_mut().for_each(|v| *v = gelu(*v))),
            }
            b.down.mul(&u, &mut a);
            add(x, &a, &b.scale[1]);
        }
        if let Some(n) = &self.norm {
            n.apply(x);
        }
        for (c, &t) in caches.iter_mut().zip(steps) {
            c.len += t;
            c.pos += t;
        }
    }

    /// Each query replaced by what it gathers from the keys it may see, in its own past.
    fn attend(&self, q: &mut [f32], layer: usize, caches: &[&mut Cache], steps: &[usize], row: &[(usize, usize)]) {
        let Shape { heads, kv_heads, head_dim: d, window, .. } = self.shape;
        let scale = (d as f32).powf(-0.5);
        let out = Out::new(q);
        pool().run(q.len() / d, &|i| {
            let ((c, s), head) = (row[i / heads], i % heads);
            let (cache, (keys, vals)) = (&caches[c], &caches[c].layers[layer]);
            let seen = cache.len + if self.shape.kin == Kin::Ear { steps[c] } else { s + 1 };
            let first = window.map_or(0, |w| seen.saturating_sub(w));
            let at = (head / (heads / kv_heads) * cache.cap + first) * d;
            // SAFETY: each task holds one query of one head.
            let q = unsafe { out.span(i * d, d) };
            P.with_borrow_mut(|p| {
                p.clear();
                p.resize(seen - first, 0.0);
                rows_by(&keys[at..], q, p);
                p.iter_mut().for_each(|v| *v *= scale);
                softmax(p);
                q.fill(0.0);
                add_scaled_rows(&vals[at..], p, q);
            });
        });
    }
}

/// What a forward pass keeps so it can be walked back: each layer's input. The rest is worked out again on the way.
pub struct Kept {
    inputs: Vec<Vec<f32>>,
    last: Vec<f32>,
    /// Steps of each sequence; none sees another.
    steps: Vec<usize>,
}

/// One layer's own workings, for its way back.
struct Inside {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    /// Queries and keys as attention saw them, normed and turned.
    qt: Vec<f32>,
    kt: Vec<f32>,
    /// After attention, and that normed for the feed-forward.
    mid: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
}

impl Lm {
    /// Every sequence of `x` from its own beginning, kept for [`Lm::back`]. Only the Qwen3 stacks learn.
    pub fn forward_kept(&self, x: &mut [f32], steps: &[usize]) -> Kept {
        // The way back gives each query head of a shared group its own turn at their key head: that is only true of whole
        // groups, and only of stacks that see all their past.
        let Shape { heads, kv_heads, window, kin, .. } = self.shape;
        assert!(kin == Kin::Qwen3 && window.is_none() && kv_heads > 0 && heads.is_multiple_of(kv_heads), "voice: this stack does not learn");
        let mut inputs = Vec::new();
        for b in &self.blocks {
            inputs.push(x.to_vec());
            self.inside(b, x, steps);
        }
        let last = x.to_vec();
        if let Some(n) = &self.norm {
            n.apply(x);
        }
        Kept { inputs, last, steps: steps.to_vec() }
    }

    fn turns(&self, steps: &[usize]) -> Vec<(f32, f32)> {
        let all = steps.iter().flat_map(|&t| 0..t);
        all.flat_map(|p| self.inv_freq.iter().map(move |f| (p as f32 * f).sin_cos()).map(|(s, c)| (c, s))).collect()
    }

    /// One layer over whole sequences; `x` comes back as its output.
    fn inside(&self, b: &Block, x: &mut [f32], steps: &[usize]) -> Inside {
        let Shape { heads, kv_heads, head_dim: d, .. } = self.shape;
        let turn = self.turns(steps);
        let mut a = x.to_vec();
        b.norm_in.apply(&mut a);
        let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
        b.q.mul(&a, &mut q);
        b.k.mul(&a, &mut k);
        b.v.mul(&a, &mut v);
        let (mut qt, mut kt) = (q.clone(), k.clone());
        if let Some((qn, kn)) = &b.qk {
            qn.apply(&mut qt);
            kn.apply(&mut kt);
        }
        rotate(&mut qt, heads * d, d, &turn);
        rotate(&mut kt, kv_heads * d, d, &turn);
        let mut z = vec![0.0; qt.len()];
        let out = Out::new(&mut z);
        self.each_head(steps, &|h| {
            let (mut keys, mut p) = (Vec::new(), Vec::new());
            h.column(&kt, kv_heads, h.kv, d, &mut keys);
            for s in 0..h.steps {
                h.see(&keys, &qt[h.at(s, heads, h.head, d)..][..d], s, &mut p);
                // SAFETY: each head writes its own span of each of its own steps.
                let z = unsafe { out.span(h.at(s, heads, h.head, d), d) };
                for (j, p) in p.iter().enumerate() {
                    z.iter_mut().zip(&v[h.at(j, kv_heads, h.kv, d)..][..d]).for_each(|(z, v)| *z += p * v);
                }
            }
        });
        b.o.mul(&z, &mut a);
        add(x, &a, &[]);
        let mid = x.to_vec();
        a.copy_from_slice(x);
        b.norm_mid.apply(&mut a);
        let (mut gate, mut up) = (Vec::new(), Vec::new());
        b.gate.as_ref().expect("voice: a gated layer").mul(&a, &mut gate);
        b.up.mul(&a, &mut up);
        let both: Vec<f32> = up.iter().zip(&gate).map(|(u, &g)| u * silu(g)).collect();
        b.down.mul(&both, &mut a);
        add(x, &a, &[]);
        Inside { q, k, v, qt, kt, mid, gate, up }
    }

    /// From what each output should change by to what each input should: the gradient of the walk kept.
    pub fn back(&self, kept: &Kept, dy: &mut Vec<f32>) {
        let Shape { heads, kv_heads, head_dim: d, .. } = self.shape;
        let turn = self.turns(&kept.steps);
        if let Some(n) = &self.norm {
            n.back(&kept.last, dy);
        }
        let (mut a, mut b2, mut c) = (Vec::new(), Vec::new(), Vec::new());
        for (b, input) in self.blocks.iter().zip(&kept.inputs).rev() {
            let w = self.inside(b, &mut input.clone(), &kept.steps);
            // The feed-forward.
            b.down.0.back(dy, &mut a);
            let du: Vec<f32> = a.iter().zip(&w.gate).map(|(m, &g)| m * silu(g)).collect();
            let dg: Vec<f32> = a
                .iter()
                .zip(w.up.iter().zip(&w.gate))
                .map(|(m, (u, &g))| {
                    let s = 1.0 / (1.0 + (-g).exp());
                    m * u * s * (1.0 + g * (1.0 - s))
                })
                .collect();
            b.up.0.back(&du, &mut b2);
            b.gate.as_ref().expect("voice: a gated layer").0.back(&dg, &mut c);
            b2.iter_mut().zip(&c).for_each(|(b, c)| *b += c);
            b.norm_mid.back(&w.mid, &mut b2);
            add(dy, &b2, &[]);
            // Attention: each head's answers asked of its values, its scores, and through them its queries and keys.
            b.o.0.back(dy, &mut a);
            let (mut dq, mut dk, mut dv) = (vec![0.0; w.q.len()], vec![0.0; w.k.len()], vec![0.0; w.v.len()]);
            let (oq, ok, ov) = (Out::new(&mut dq), Out::new(&mut dk), Out::new(&mut dv));
            // Query heads that share a key head write to it in turn.
            let share = heads / kv_heads;
            for turn in 0..share {
                self.each_head(&kept.steps, &|h| {
                    if h.head % share != turn {
                        return;
                    }
                    let (mut keys, mut p) = (Vec::new(), Vec::new());
                    h.column(&w.kt, kv_heads, h.kv, d, &mut keys);
                    for s in 0..h.steps {
                        let at = h.at(s, heads, h.head, d);
                        let (q, dz) = (&w.qt[at..][..d], &a[at..][..d]);
                        h.see(&keys, q, s, &mut p);
                        let asked: Vec<f32> = (0..=s)
                            .map(|j| dz.iter().zip(&w.v[h.at(j, kv_heads, h.kv, d)..][..d]).map(|(a, b)| a * b).sum())
                            .collect();
                        let mean: f32 = asked.iter().zip(&p).map(|(a, p)| a * p).sum();
                        for j in 0..=s {
                            let ds = p[j] * (asked[j] - mean) * h.scale;
                            let kv = h.at(j, kv_heads, h.kv, d);
                            // SAFETY: one head of each shared group runs at a time, each over its own sequence's steps.
                            let (dq, dk, dv) = unsafe { (oq.span(at, d), ok.span(kv, d), ov.span(kv, d)) };
                            dv.iter_mut().zip(dz).for_each(|(v, z)| *v += p[j] * z);
                            dq.iter_mut().zip(&keys[j * d..]).for_each(|(g, k)| *g += ds * k);
                            dk.iter_mut().zip(q).for_each(|(g, q)| *g += ds * q);
                        }
                    }
                });
            }
            rotate_back(&mut dq, heads * d, d, &turn);
            rotate_back(&mut dk, kv_heads * d, d, &turn);
            if let Some((qn, kn)) = &b.qk {
                qn.back(&w.q, &mut dq);
                kn.back(&w.k, &mut dk);
            }
            b.q.0.back(&dq, &mut a);
            for (m, g) in [(&b.k, &dk), (&b.v, &dv)] {
                m.0.back(g, &mut c);
                a.iter_mut().zip(&c).for_each(|(a, c)| *a += c);
            }
            b.norm_in.back(input, &mut a);
            add(dy, &a, &[]);
        }
    }

    /// Runs `f` for every head of every sequence across the pool.
    fn each_head(&self, steps: &[usize], f: &(dyn Fn(Head) + Sync)) {
        let Shape { heads, kv_heads, head_dim, .. } = self.shape;
        let first: Vec<usize> = steps.iter().scan(0, |at, &t| Some(std::mem::replace(at, *at + t))).collect();
        pool().run(steps.len() * heads, &|i| {
            let (seq, head) = (i / heads, i % heads);
            let kv = head / (heads / kv_heads);
            f(Head { first: first[seq], steps: steps[seq], head, kv, scale: (head_dim as f32).powf(-0.5) });
        });
    }
}

/// One head over one sequence.
struct Head {
    first: usize,
    steps: usize,
    head: usize,
    kv: usize,
    scale: f32,
}

impl Head {
    fn at(&self, s: usize, heads: usize, head: usize, d: usize) -> usize {
        ((self.first + s) * heads + head) * d
    }

    /// One head's keys, a row a step.
    fn column(&self, k: &[f32], heads: usize, head: usize, d: usize, out: &mut Vec<f32>) {
        out.clear();
        (0..self.steps).for_each(|s| out.extend_from_slice(&k[self.at(s, heads, head, d)..][..d]));
    }

    /// How step `s` weighs itself and every step before it.
    fn see(&self, keys: &[f32], q: &[f32], s: usize, p: &mut Vec<f32>) {
        p.clear();
        p.resize(s + 1, 0.0);
        rows_by(keys, q, p);
        p.iter_mut().for_each(|v| *v *= self.scale);
        softmax(p);
    }
}

impl Norm {
    /// An RMSNorm's way back, `x` its input.
    fn back(&self, x: &[f32], dy: &mut [f32]) {
        debug_assert!(self.b.is_empty());
        let n = self.w.len();
        for (x, dy) in x.chunks_exact(n).zip(dy.chunks_exact_mut(n)) {
            let r = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / n as f32 + self.eps).sqrt();
            dy.iter_mut().zip(&self.w).for_each(|(d, w)| *d *= w);
            let along = x.iter().zip(dy.iter()).map(|(x, d)| x * d).sum::<f32>() * r * r * r / n as f32;
            dy.iter_mut().zip(x).for_each(|(d, x)| *d = *d * r - x * along);
        }
    }
}

thread_local! {
    static P: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Cache {
    /// Room for `t` more steps. A windowed stack first lets go of what no later step can see.
    fn make_room(&mut self, t: usize, heads: usize, d: usize, window: Option<usize>) {
        if self.len + t <= self.cap {
            return;
        }
        let drop = window.map_or(0, |w| (self.len + 1).saturating_sub(w));
        let keep = self.len - drop;
        let cap = if keep + t <= self.cap { self.cap } else { (2 * (keep + t)).max(64) };
        for (k, v) in &mut self.layers {
            for m in [k, v] {
                let mut next = vec![0.0; heads * cap * d];
                for h in 0..heads {
                    let from = (h * self.cap + drop) * d;
                    next[h * cap * d..][..keep * d].copy_from_slice(&m[from..from + keep * d]);
                }
                *m = next;
            }
        }
        (self.len, self.cap) = (keep, cap);
    }

    /// Forgets everything, keeping the room.
    pub fn clear(&mut self) {
        (self.len, self.pos) = (0, 0);
    }
}

/// Turns each head's pairs (one from its lower half, one from its upper) by its step's angles.
fn rotate(x: &mut [f32], row: usize, d: usize, turn: &[(f32, f32)]) {
    for (step, turn) in x.chunks_exact_mut(row).zip(turn.chunks_exact(d / 2)) {
        for head in step.chunks_exact_mut(d) {
            let (lo, hi) = head.split_at_mut(d / 2);
            for ((a, b), (c, s)) in lo.iter_mut().zip(hi).zip(turn) {
                (*a, *b) = (*a * c - *b * s, *b * c + *a * s);
            }
        }
    }
}

/// The turn undone, which is also its way back.
fn rotate_back(x: &mut [f32], row: usize, d: usize, turn: &[(f32, f32)]) {
    let undo: Vec<(f32, f32)> = turn.iter().map(|(c, s)| (*c, -s)).collect();
    rotate(x, row, d, &undo);
}

fn add(x: &mut [f32], y: &[f32], scale: &[f32]) {
    if scale.is_empty() {
        x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
    } else {
        for (x, y) in x.chunks_exact_mut(scale.len()).zip(y.chunks_exact(scale.len())) {
            x.iter_mut().zip(y).zip(scale).for_each(|((x, y), s)| *x += y * s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voice::conv::tests::{store, vals};

    const TINY: Shape = Shape {
        layers: 2,
        hidden: 12,
        inner: 20,
        heads: 4,
        kv_heads: 2,
        head_dim: 6,
        theta: 10_000.0,
        eps: 1e-6,
        window: None,
        kin: Kin::Qwen3,
    };

    fn tiny(dir: &std::path::Path) -> Lm {
        let (h, n, d) = (TINY.hidden, TINY.inner, TINY.head_dim);
        let mut ts: Vec<(String, Vec<usize>)> = vec![("m.norm.weight".into(), vec![h])];
        for l in 0..TINY.layers {
            let at = |n: &str| format!("m.layers.{l}.{n}.weight");
            ts.extend([
                (at("input_layernorm"), vec![h]),
                (at("post_attention_layernorm"), vec![h]),
                (at("self_attn.q_norm"), vec![d]),
                (at("self_attn.k_norm"), vec![d]),
                (at("self_attn.q_proj"), vec![4 * d, h]),
                (at("self_attn.k_proj"), vec![2 * d, h]),
                (at("self_attn.v_proj"), vec![2 * d, h]),
                (at("self_attn.o_proj"), vec![h, 4 * d]),
                (at("mlp.gate_proj"), vec![n, h]),
                (at("mlp.up_proj"), vec![n, h]),
                (at("mlp.down_proj"), vec![h, n]),
            ]);
        }
        let ts: Vec<(&str, &[usize], Vec<f32>)> = ts
            .iter()
            .enumerate()
            .map(|(i, (n, s))| {
                let len = s.iter().product::<usize>();
                (n.as_str(), s.as_slice(), vals(len, i as u32 * 77).iter().map(|v| if s.len() == 1 { 1.0 + 0.2 * v } else { 0.5 * v }).collect())
            })
            .collect();
        Lm::load(&store(dir, &ts), "m", TINY).unwrap()
    }

    #[test]
    fn many_walked_together_each_come_out_as_they_would_alone() {
        let dir = tempfile::tempdir().unwrap();
        let lm = tiny(dir.path());
        let h = TINY.hidden;
        let x = [vals(7 * h, 1), vals(4 * h, 2), vals(9 * h, 3)];
        let alone: Vec<Vec<f32>> = x
            .iter()
            .map(|x| {
                let mut x = x.clone();
                lm.forward(&mut lm.cache(), &mut x);
                x
            })
            .collect();
        // The first takes two steps then five, beside the others at paces of their own.
        let mut caches = [lm.cache(), lm.cache(), lm.cache()];
        let mut got = [Vec::new(), Vec::new(), Vec::new()];
        for steps in [[2, 1, 4], [5, 0, 1], [0, 3, 4]] {
            let mut row: Vec<f32> = Vec::new();
            (0..3).for_each(|i| row.extend_from_slice(&x[i][got[i].len()..][..steps[i] * h]));
            lm.walk(&mut caches.iter_mut().collect::<Vec<_>>(), &steps, &mut row);
            let mut row = row.as_slice();
            for i in 0..3 {
                let (mine, rest) = row.split_at(steps[i] * h);
                got[i].extend_from_slice(mine);
                row = rest;
            }
        }
        assert_eq!(got.to_vec(), alone);
        let mut kept: Vec<f32> = x.concat();
        lm.forward_kept(&mut kept, &[7, 4, 9]);
        assert!(kept.iter().zip(alone.concat()).all(|(a, b)| (a - b).abs() < 1e-4), "the kept walk is the same walk");
    }

    #[test]
    fn the_way_back_is_the_slope_of_the_walk() {
        let dir = tempfile::tempdir().unwrap();
        let lm = tiny(dir.path());
        let steps = [5, 3];
        let (x, want) = (vals(8 * TINY.hidden, 21), vals(8 * TINY.hidden, 5));
        let value = |x: &[f32]| {
            let mut y = x.to_vec();
            lm.forward_kept(&mut y, &steps);
            y.iter().zip(&want).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>()
        };
        let mut y = x.clone();
        let kept = lm.forward_kept(&mut y, &steps);
        let mut slope = want.clone();
        lm.back(&kept, &mut slope);
        for i in (0..x.len()).step_by(7) {
            let (mut up, mut down) = (x.clone(), x.clone());
            up[i] += 2e-3;
            down[i] -= 2e-3;
            let rise = (value(&up) - value(&down)) / 4e-3;
            assert!((rise - slope[i] as f64).abs() < 2e-2 * (1.0 + rise.abs()), "{i}: {rise} against {}", slope[i]);
        }
    }
}
