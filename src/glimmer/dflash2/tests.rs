// SPDX-License-Identifier: Apache-2.0
//! The card against the CPU: plain f64 drafter verification, LoRA & full-weight finite differences,
//! Nano 5L SWA init-config parsing, and compact `d2t` hot-vocabulary remapping tests.

use std::collections::HashMap;

use anyhow::{anyhow, Result};
use half::bf16;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::data::{nested, nucleus, remap_window_d2t, Lot};
use super::model::{product_in, reach_weights, Drafter, DrafterOpts, LossMix, Mm, Shape, Source, Tile, Window, EDGE_DRAWS};
use super::rt::Rt;
use crate::nemochonk::D2tMap;

fn tiny() -> Shape {
    Shape {
        d: 32,
        h: 48,
        nq: 4,
        nkv: 2,
        hd: 16,
        layers: 2,
        taps: vec![1, 3, 5],
        b: 4,
        group: 16,
        sel_rank: 8,
        sel_k: 4,
        v: 80,
        window: 9,
        mask_id: 79,
        eps: 1e-5,
        theta: 500000.0,
        is_causal: false,
    }
}

struct Made {
    t: HashMap<String, Vec<f32>>,
    rng: ChaCha8Rng,
}

fn unit(rng: &mut ChaCha8Rng) -> f32 {
    (rng.next_u32() >> 8) as f32 / (1u32 << 23) as f32 - 1.0
}

impl Made {
    fn new(seed: u64) -> Made {
        Made { t: HashMap::new(), rng: ChaCha8Rng::seed_from_u64(seed) }
    }
    fn get(&mut self, name: &str, shape: &[usize]) -> Vec<f32> {
        let n: usize = shape.iter().product();
        let near_one = name.contains("norm") || name.contains("base_kernel");
        let std = if name.contains("codebook") { 0.8 } else { 1.7 / (shape[shape.len() - 1] as f32).sqrt() };
        let rng = &mut self.rng;
        self.t
            .entry(name.to_string())
            .or_insert_with(|| (0..n).map(|_| bf16::from_f32(if near_one { 1.0 + 0.3 * unit(rng) } else { std * unit(rng) }).to_f32()).collect())
            .clone()
    }
}

impl Source for Made {
    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
        Ok(self.get(name, shape).into_iter().map(|x| bf16::from_f32(x).to_bits()).collect())
    }
    fn f32(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(self.get(name, shape))
    }
    fn head(&mut self, lo: usize, hi: usize) -> Result<Vec<u16>> {
        let v = self.get("head", &[80, 32]);
        Ok(v[lo * 32..hi * 32].iter().map(|x| bf16::from_f32(*x).to_bits()).collect())
    }
}

/// The shader's noise.
fn noise(seed: u32, row: u32, draw: u32, tok: u32) -> f64 {
    let mix = |x: u32| {
        let x = x.wrapping_mul(747796405).wrapping_add(2891336453);
        let x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277803737);
        (x >> 22) ^ x
    };
    let h = mix(mix(mix(seed ^ mix(row)) ^ draw) ^ tok);
    -(-((f64::from(h >> 9) + 0.5) / 8388608.0).ln()).ln()
}

type M = Vec<Vec<f64>>;

struct Cpu<'a> {
    shape: &'a Shape,
    m: &'a Made,
    p: HashMap<String, Vec<f64>>,
    r: usize,
    train_full: bool,
    d2t: Option<&'a D2tMap>,
}

impl Cpu<'_> {
    fn w(&self, n: &str) -> Vec<f64> {
        if self.train_full {
            if let Some(v) = self.p.get(n) {
                return v.clone();
            }
        }
        self.m.t[n].iter().map(|x| f64::from(*x)).collect()
    }
    fn mat(&self, x: &M, w: &[f64], o: usize) -> M {
        let i = x[0].len();
        x.iter().map(|r| (0..o).map(|j| (0..i).map(|k| r[k] * w[j * i + k]).sum()).collect()).collect()
    }
    fn lin(&self, x: &M, name: &str, o: usize) -> M {
        if self.train_full {
            return self.mat(x, &self.p[&format!("{name}.weight")], o);
        }
        let w = if let Some(s) = name.strip_suffix("mlp.gate_up_proj") {
            let mut w = self.w(&format!("{s}mlp.gate_proj.weight"));
            w.extend(self.w(&format!("{s}mlp.up_proj.weight")));
            w
        } else {
            self.w(&format!("{name}.weight"))
        };
        let mut y = self.mat(x, &w, o);
        if self.r > 0 {
            let u = self.mat(x, &self.p[&format!("{name}.lora_A")], self.r);
            let z = self.mat(&u, &self.p[&format!("{name}.lora_B")], o);
            y.iter_mut().flatten().zip(z.iter().flatten()).for_each(|(a, b)| *a += b);
        }
        y
    }
    fn rms(&self, x: &[f64], w: &[f64]) -> Vec<f64> {
        let r = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + f64::from(self.shape.eps)).powf(-0.5);
        x.iter().zip(w).map(|(v, w)| v * w * r).collect()
    }
    fn rope(&self, x: Vec<f64>, pos: usize) -> Vec<f64> {
        let h = x.len() / 2;
        let mut y = x.clone();
        for j in 0..h {
            let a = pos as f64 * self.shape.theta.powf(-((2 * j) as f64) / (2 * h) as f64);
            y[j] = x[j] * a.cos() - x[j + h] * a.sin();
            y[j + h] = x[j + h] * a.cos() + x[j] * a.sin();
        }
        y
    }
    fn conv(&self, x: &M, base: &[f64], dynk: &M, side: usize) -> M {
        let (d, g) = (self.shape.d, self.shape.group);
        let ng = d / g;
        (0..x.len())
            .map(|t| {
                (0..d)
                    .map(|c| {
                        let w = |tap: usize| base[(side * 2 + tap) * d + c] + dynk[t][(side * 2 + tap) * ng + c / g];
                        w(0) * x[t][c] + if t % self.shape.b > 0 { w(1) * x[t - 1][c] } else { 0.0 }
                    })
                    .collect()
            })
            .collect()
    }

    /// `(total loss, top candidates' target IDs, their logits, the gates)`
    fn run(&self, w_in: &Window, mix: LossMix) -> (f64, Vec<u32>, Vec<f64>, Vec<f64>) {
        let remapped = self.d2t.map(|m| remap_window_d2t(w_in, m));
        let w = remapped.as_ref().unwrap_or(w_in);
        let s = self.shape;
        let (t, d) = (w.m * s.b, s.d);
        let cut = |v: Vec<f64>, n: usize| -> M { v.chunks(n).map(|c| c.to_vec()).collect() };
        let taps = cut(w.taps.iter().map(|x| f64::from(bf16::from_bits(*x).to_f32())).collect(), s.taps.len() * d);
        let hn = self.w("hidden_norm.weight");
        let ctx: M = self.lin(&taps, "fc", d).iter().map(|r| self.rms(r, &hn)).collect();
        let mut x = cut(w.x0.iter().map(|x| f64::from(*x)).collect(), d);
        let bpos = |r: usize| w.pos0 + w.anchors[r / s.b] as usize + r % s.b;
        for l in 0..s.layers {
            let n = |q: &str| format!("layers.{l}.{q}");
            let norm = |x: &M, q: &str| -> M {
                let w = self.w(&n(q));
                x.iter().map(|r| self.rms(r, &w)).collect()
            };
            let head = |m: &M, q: &str, pos: &dyn Fn(usize) -> usize| -> Vec<M> {
                let w = self.w(&n(q));
                m.iter().enumerate().map(|(r, v)| v.chunks(s.hd).map(|h| self.rope(self.rms(h, &w), pos(r))).collect()).collect()
            };
            let kc = head(&self.lin(&ctx, &n("self_attn.k_proj"), s.kvdim()), "self_attn.k_norm.weight", &|r| w.pos0 + r);
            let vc: Vec<M> = self.lin(&ctx, &n("self_attn.v_proj"), s.kvdim()).into_iter().map(|v| cut(v, s.hd)).collect();
            let n1 = norm(&x, "input_layernorm.weight");
            let dy = self.lin(&n1, &n("attention_conv.kernel_projection"), 4 * d / s.group);
            let base = self.w(&n("attention_conv.base_kernel"));
            let c = self.conv(&n1, &base, &dy, 0);
            let q = head(&self.lin(&c, &n("self_attn.q_proj"), s.qdim()), "self_attn.q_norm.weight", &bpos);
            let k = head(&self.lin(&c, &n("self_attn.k_proj"), s.kvdim()), "self_attn.k_norm.weight", &bpos);
            let v: Vec<M> = self.lin(&c, &n("self_attn.v_proj"), s.kvdim()).into_iter().map(|v| cut(v, s.hd)).collect();
            let a: M = (0..t)
                .map(|r| {
                    let (m, i) = (r / s.b, r % s.b);
                    let anc = w.anchors[m] as usize;
                    let lo = (anc + i + 1).saturating_sub(s.window);
                    (0..s.nq)
                        .flat_map(|h| {
                            let g = h / s.hpg();
                            let blk_lim = if s.is_causal { i + 1 } else { s.b };
                            let keys: Vec<(&Vec<f64>, &Vec<f64>)> =
                                (lo..anc).map(|p| (&kc[p][g], &vc[p][g])).chain((0..blk_lim).map(|j| (&k[m * s.b + j][g], &v[m * s.b + j][g]))).collect();
                            let sc: Vec<f64> = keys.iter().map(|(k, _)| k.iter().zip(&q[r][h]).map(|(a, b)| a * b).sum::<f64>() / (s.hd as f64).sqrt()).collect();
                            let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let e: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
                            let z: f64 = e.iter().sum();
                            (0..s.hd).map(|j| e.iter().zip(&keys).map(|(p, (_, v))| p / z * v[j]).sum::<f64>()).collect::<Vec<_>>()
                        })
                        .collect()
                })
                .collect();
            let o = self.conv(&self.lin(&a, &n("self_attn.o_proj"), d), &base, &dy, 1);
            x.iter_mut().flatten().zip(o.iter().flatten()).for_each(|(a, b)| *a += b);
            let n2 = norm(&x, "post_attention_layernorm.weight");
            let dy = self.lin(&n2, &n("mlp_conv.kernel_projection"), 4 * d / s.group);
            let base = self.w(&n("mlp_conv.base_kernel"));
            let gu = self.lin(&self.conv(&n2, &base, &dy, 0), &n("mlp.gate_up_proj"), 2 * s.h);
            let h: M = gu.iter().map(|r| (0..s.h).map(|c| r[c] / (1.0 + (-r[c]).exp()) * r[s.h + c]).collect()).collect();
            let o = self.conv(&self.lin(&h, &n("mlp.down_proj"), d), &base, &dy, 1);
            x.iter_mut().flatten().zip(o.iter().flatten()).for_each(|(a, b)| *a += b);
        }
        let fnw = self.w("norm.weight");
        let hf: M = x.iter().map(|r| self.rms(r, &fnw)).collect();
        let full_head = self.w("head");
        let (head_w, head_v) = if let Some(map) = self.d2t {
            let mut sliced = Vec::with_capacity(map.draft_vocab() * d);
            for &tid in &map.d2t {
                let r = tid as usize;
                sliced.extend_from_slice(&full_head[r * d..(r + 1) * d]);
            }
            (sliced, map.draft_vocab())
        } else {
            (full_head, s.v)
        };
        let z = self.mat(&hf, &head_w, head_v);
        let has_sel = s.sel_rank > 0;
        let hp = if has_sel {
            self.mat(&hf, &self.p["candidate_selector.hidden_projection.weight"], s.sel_rank)
        } else {
            Vec::new()
        };
        let (pred, succ) = if has_sel {
            let pr = self
                .p
                .get("candidate_selector.predecessor_codebook")
                .cloned()
                .unwrap_or_else(|| self.w("candidate_selector.predecessor_codebook"));
            let su = if let Some(v) = self.p.get("candidate_selector.successor_codebook") {
                v.clone()
            } else {
                let su_full = self.w("candidate_selector.successor_codebook");
                if let Some(map) = self.d2t {
                    let mut gathered = Vec::with_capacity(head_v * s.sel_rank);
                    for &tid in &map.d2t {
                        let r = tid as usize;
                        gathered.extend_from_slice(&su_full[r * s.sel_rank..(r + 1) * s.sel_rank]);
                    }
                    gathered
                } else {
                    su_full
                }
            };
            (pr, su)
        } else {
            (Vec::new(), Vec::new())
        };
        let k = w.ti.len() / t;
        let (mut loss, mut ids, mut vals) = (0.0, vec![], vec![]);
        for r in 0..t {
            let mut ord: Vec<usize> = (0..head_v).collect();
            ord.sort_by(|a, b| z[r][*b].total_cmp(&z[r][*a]));
            ids.extend(ord[..s.sel_k].iter().map(|i| {
                self.d2t.and_then(|m| m.draft_to_target(*i as u32)).unwrap_or(*i as u32)
            }));
            vals.extend(ord[..s.sel_k].iter().map(|i| z[r][*i]));
            let wt = f64::from(w.wt[r]);
            if wt == 0.0 {
                continue;
            }
            let mut p = vec![0.0; head_v];
            (0..k).for_each(|j| {
                if w.tp[r * k + j] > 0.0 {
                    p[w.ti[r * k + j] as usize] += f64::from(w.tp[r * k + j]);
                }
            });
            let lse = z[r].iter().map(|x| x.exp()).sum::<f64>().ln();
            let ce: f64 = p.iter().zip(&z[r]).filter(|(p, _)| **p > 0.0).map(|(p, z)| -p * (z - lse)).sum();
            let tv: f64 = 0.5 * p.iter().zip(&z[r]).map(|(p, z)| (p - (z - lse).exp()).abs()).sum::<f64>();
            loss += wt * (f64::from(mix.ce) * ce + f64::from(mix.tv) * tv);
            if has_sel {
                let pa = w.pairs[r * 2] as usize;
                let sc: Vec<f64> = ord[..s.sel_k]
                    .iter()
                    .map(|c| z[r][*c] + (0..s.sel_rank).map(|i| hp[r][i] * pred[pa * s.sel_rank + i] * succ[c * s.sel_rank + i]).sum::<f64>())
                    .collect();
                let lse = sc.iter().map(|x| x.exp()).sum::<f64>().ln();
                let mass: f64 = ord[..s.sel_k].iter().map(|c| p[*c]).sum();
                if mass > 1e-4 {
                    let ce: f64 = ord[..s.sel_k].iter().zip(&sc).map(|(c, x)| -p[*c] / mass * (x - lse)).sum();
                    let tv: f64 = 0.5 * ord[..s.sel_k].iter().zip(&sc).map(|(c, x)| (p[*c] - (x - lse).exp()).abs()).sum::<f64>();
                    loss += wt * (f64::from(mix.sel_ce) * ce + f64::from(mix.sel_tv) * tv);
                }
                for n in 0..EDGE_DRAWS {
                    let y = (0..k)
                        .filter(|j| w.tp[r * k + j] > 0.0)
                        .map(|j| (f64::from(w.tp[r * k + j]).ln() + noise(21, r as u32, n, w.ti[r * k + j]), w.ti[r * k + j]))
                        .max_by(|a, b| a.0.total_cmp(&b.0));
                    let e: Vec<f64> = ord[..s.sel_k].iter().zip(&sc).map(|(c, x)| (x + noise(21, r as u32, n, *c as u32)) / f64::from(mix.sigma)).collect();
                    let Some(at) = y.and_then(|y| ord[..s.sel_k].iter().position(|c| *c as u32 == y.1)) else { continue };
                    loss -= wt * f64::from(mix.edge) / f64::from(EDGE_DRAWS) * (e[at] - e.iter().map(|x| x.exp()).sum::<f64>().ln());
                }
            }
        }
        (loss, ids, vals, hp.concat())
    }
}

fn made_window(s: &Shape, seed: u64) -> Window {
    let mut r = ChaCha8Rng::seed_from_u64(seed);
    let (l, m, k) = (24, 3, 6);
    let t = m * s.b;
    let mut w = Window {
        l,
        m,
        b: s.b,
        pos0: 4001,
        taps: (0..l * s.taps.len() * s.d).map(|_| bf16::from_f32(2.0 * unit(&mut r)).to_bits()).collect(),
        ctx: Vec::new(),
        anchors: vec![5, 14, 24],
        x0: (0..t * s.d).map(|_| unit(&mut r)).collect(),
        pairs: (0..2 * t).map(|_| r.next_u32() % s.v as u32).collect(),
        ti: (0..t).flat_map(|i| (0..k).map(move |j| ((i * 7 + j * 11) % 80) as u32)).collect(),
        tp: vec![0.0; t * k],
        wt: vec![0.0; t],
    };
    for i in 0..t {
        let row = &mut w.tp[i * k..(i + 1) * k];
        row.iter_mut().enumerate().for_each(|(j, p)| *p = 0.5f32.powi(j as i32));
        nucleus(row, 0.95);
        if i % s.b != 0 && i != 7 {
            w.wt[i] = 0.05 * (1 + i % 3) as f32;
        }
    }
    w
}

const TILES: [Tile; 5] = [Tile(2, 2, 2, 2), Tile(4, 2, 2, 4), Tile(4, 2, 2, 2), Tile(4, 4, 2, 2), Tile(2, 2, 4, 4)];

#[test]
fn nano_5l_init_config_parses_and_roundtrips_hf_json() -> Result<()> {
    let compact = r#"{
        "n_layers": 5,
        "dim": 3072,
        "intermediate_size": 8192,
        "n_heads": 24,
        "n_kv_heads": 4,
        "head_dim": 128,
        "sliding_window": 2048,
        "block_size": 12,
        "target_layer_ids": [3, 12, 22, 32, 39]
    }"#;
    let parsed = Shape::from_json_str(compact)?;
    assert_eq!(parsed, Shape::nano_5l_default());
    assert_eq!(parsed.qdim(), 3072);
    assert_eq!(parsed.kvdim(), 512);
    assert_eq!(parsed.hpg(), 6);
    assert_eq!(parsed.dyn_dim(), 192);

    let hf = parsed.to_hf_config_json();
    let roundtrip = Shape::from_json_str(&serde_json::to_string(&hf)?)?;
    assert_eq!(roundtrip, parsed);
    Ok(())
}

#[test]
fn d2t_window_remap_masks_oov_and_preserves_in_vocab_distribution() -> Result<()> {
    let s = tiny();
    // 20 hot tokens (every 4th ID in 0..80).
    let hot: Vec<u32> = (0..20).map(|i| (i * 4) as u32).collect();
    let d2t = D2tMap::from_table(hot, s.v)?;

    // Build a 1-block window (4 slots):
    // slot 0: anchor (wt=0)
    // slot 1: all in-vocab (0 -> 0, 8 -> 2)
    // slot 2: partial OOV (4 -> 1 with 0.6, 5 OOV with 0.4)
    // slot 3: all OOV (1, 2) -> masked out (wt -> 0)
    let w = Window {
        l: 6,
        m: 1,
        b: 4,
        pos0: 0,
        taps: vec![],
        ctx: vec![],
        anchors: vec![3],
        x0: vec![],
        pairs: vec![0; 8],
        ti: vec![0, 0, 0, 8, 4, 5, 1, 2],
        tp: vec![0.0, 0.0, 0.7, 0.3, 0.6, 0.4, 0.8, 0.2],
        wt: vec![0.0, 0.5, 0.3, 0.2],
    };
    let r = remap_window_d2t(&w, &d2t);
    assert_eq!(r.wt[0], 0.0);
    assert!((r.wt[1] - 0.5).abs() < 1e-6);
    assert_eq!(&r.ti[2..4], &[0, 2]);
    assert!((r.tp[2] - 0.7).abs() < 1e-6 && (r.tp[3] - 0.3).abs() < 1e-6);

    // Partial OOV: mass=0.6 -> wt scaled by 0.6, surviving prob renormalized to 1.0, OOV zeroed.
    assert!((r.wt[2] - 0.3 * 0.6).abs() < 1e-6);
    assert_eq!(r.ti[4], 1);
    assert!((r.tp[4] - 1.0).abs() < 1e-6);
    assert_eq!(r.tp[5], 0.0);

    // Fully OOV: masked cleanly.
    assert_eq!(r.wt[3], 0.0);
    assert_eq!(&r.tp[6..8], &[0.0, 0.0]);
    Ok(())
}

#[test]
fn cpu_reference_train_full_with_d2t_and_no_selector() -> Result<()> {
    let mut s = tiny();
    s.sel_rank = 0;
    let hot: Vec<u32> = (0..40).map(|i| (i * 2) as u32).collect();
    let d2t = D2tMap::from_table(hot, s.v)?;
    let mut src = Made::new(31);
    let mut params = HashMap::new();
    for (name, o, i) in s.matrices() {
        let vals = if let Some(stem) = name.strip_suffix("mlp.gate_up_proj") {
            let mut v = src.f32(&format!("{stem}mlp.gate_proj.weight"), &[o / 2, i])?;
            v.extend(src.f32(&format!("{stem}mlp.up_proj.weight"), &[o / 2, i])?);
            v
        } else {
            src.f32(&format!("{name}.weight"), &[o, i])?
        };
        params.insert(format!("{name}.weight"), vals.into_iter().map(f64::from).collect());
    }
    for n in ["hidden_norm.weight", "norm.weight"] {
        params.insert(n.into(), src.f32(n, &[s.d])?.into_iter().map(f64::from).collect());
    }
    for l in 0..s.layers {
        for q in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
            let k = format!("layers.{l}.{q}");
            params.insert(k.clone(), src.f32(&k, &[s.d])?.into_iter().map(f64::from).collect());
        }
        for q in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
            let _ = src.f32(&format!("layers.{l}.{q}"), &[s.hd])?;
        }
        for q in ["attention_conv.base_kernel", "mlp_conv.base_kernel"] {
            let _ = src.f32(&format!("layers.{l}.{q}"), &[2, 2, s.d])?;
        }
    }
    let _ = src.head(0, s.v)?;
    let w = made_window(&s, 33);
    let mix = LossMix { ce: 1.0, tv: 0.5, sel_ce: 0.0, sel_tv: 0.0, edge: 0.0, sigma: 1.0, reach: 0.0 };
    let cpu = Cpu { shape: &s, m: &src, p: params, r: 0, train_full: true, d2t: Some(&d2t) };
    let (loss, ids, vals, gates) = cpu.run(&w, mix);
    assert!(loss.is_finite() && loss > 0.0);
    assert_eq!(ids.len(), w.m * s.b * s.sel_k);
    assert_eq!(vals.len(), ids.len());
    assert!(gates.is_empty());
    // Every returned candidate ID must belong to the hot `d2t` table.
    assert!(ids.iter().all(|id| d2t.target_to_draft(*id).is_some()));
    Ok(())
}

#[test]
#[ignore = "SKIPPED (not run): times the product on the card; run with --include-ignored"]
fn the_product_against_the_clock() -> Result<()> {
    let i = std::env::var("INCUBATOR_VK_DEVICE").ok().and_then(|v| v.parse().ok());
    let rt = Rt::open(i, true)?;
    let (t, l, d, h2, r) = (1024usize, 3072usize, 6656usize, 39936usize, 128usize);
    let w = rt.alloc((d * h2 * 2) as u64)?;
    let (x, y, taps) = (rt.zeros(t * d)?, rt.zeros(t * h2)?, rt.alloc((l * 5 * d * 2) as u64)?);
    let (c, u) = (rt.zeros(l * d)?, rt.zeros(l * r)?);
    for b in [&w, &taps] {
        rt.fill_zero(b)?;
    }
    let one = (1, 0, 0, 0);
    for tile in TILES {
        for (name, macs) in [("up", t * d * h2), ("back", t * d * h2), ("taps", l * d * 5 * d), ("lora a", t * d * r), ("lora b", t * h2 * r)] {
            for _ in 0..6 {
                let mm = match name {
                    "up" => Mm { a: (&x, false), b: (&w, true), c: &y, ta: false, tb: false, acc: false, m: t, n: h2, k: d, lda: d, ldb: d, ldc: h2, alpha: 1.0, batch: one },
                    "back" => Mm { a: (&y, false), b: (&w, true), c: &x, ta: false, tb: true, acc: true, m: t, n: d, k: h2, lda: h2, ldb: d, ldc: d, alpha: 1.0, batch: one },
                    "taps" => Mm { a: (&taps, true), b: (&w, true), c: &c, ta: false, tb: false, acc: false, m: l, n: d, k: 5 * d, lda: 5 * d, ldb: 5 * d, ldc: d, alpha: 1.0, batch: one },
                    "lora a" => Mm { a: (&u, false), b: (&x, false), c: &c, ta: true, tb: true, acc: true, m: r, n: d, k: t, lda: r, ldb: d, ldc: d, alpha: 1.0, batch: one },
                    _ => Mm { a: (&y, false), b: (&u, false), c: &y, ta: true, tb: true, acc: true, m: h2, n: r, k: t, lda: h2, ldb: r, ldc: r, alpha: 1.0, batch: one },
                };
                product_in(&rt, mm, tile)?;
            }
            rt.wait()?;
            let ms = rt.take_profile().iter().map(|p| p.2).sum::<f64>() / 6.0;
            eprintln!("{tile:?} {name:<7} {ms:8.2} ms {:6.1} TMAC/s", macs as f64 / ms / 1e9);
        }
    }
    Ok(())
}

#[test]
fn every_form_of_the_product_is_exact() -> Result<()> {
    let Some(rt) = device() else { return Ok(()) };
    let (m, n, k, nb) = (131usize, 197usize, 103usize, 2usize);
    let mut r = ChaCha8Rng::seed_from_u64(8);
    let shapes = if rt.cm { &TILES[..] } else { &TILES[..1] };
    for (form, tile) in (0..32u32).flat_map(|f| shapes.iter().map(move |t| (f, *t))) {
        let on = |b: u32| form >> b & 1 == 1;
        let (fa, fb, ta, tb, acc) = (on(0), on(1), on(2), on(3), on(4));
        let (lda, ldb, ldc) = (if ta { m } else { k } + 5, if tb { n } else { k } + 3, n + 7);
        let (sa, sb, sc) = (lda * if ta { k } else { m }, ldb * if tb { k } else { n }, ldc * m);
        let mut some = |len: usize| -> Vec<f32> { (0..len).map(|_| bf16::from_f32(unit(&mut r)).to_f32()).collect() };
        let (a, b, c) = (some(sa * nb + 64), some(sb * nb + 64), some(sc * nb));
        let up = |v: &[f32], half: bool| -> Result<super::rt::T> {
            if half { rt.from_slice(&v.iter().map(|x| bf16::from_f32(*x).to_bits()).collect::<Vec<_>>()) } else { rt.from_slice(v) }
        };
        let (ga, gb, gc) = (up(&a, fa)?, up(&b, fb)?, up(&c, false)?);
        product_in(&rt, Mm { a: (&ga, fa), b: (&gb, fb), c: &gc, ta, tb, acc, m, n, k, lda, ldb, ldc, alpha: 0.75, batch: (nb, sa, sb, sc) }, tile)?;
        let got: Vec<f32> = rt.download(&gc, sc * nb)?;
        for z in 0..nb {
            for i in 0..m {
                for j in 0..ldc {
                    let ix = z * sc + i * ldc + j;
                    let want = if j >= n {
                        f64::from(c[ix])
                    } else {
                        let s: f64 = (0..k)
                            .map(|q| f64::from(a[z * sa + if ta { q * lda + i } else { i * lda + q }]) * f64::from(b[z * sb + if tb { q * ldb + j } else { j * ldb + q }]))
                            .sum();
                        0.75 * s + if acc { f64::from(c[ix]) } else { 0.0 }
                    };
                    assert!((f64::from(got[ix]) - want).abs() < 2e-5, "form {form:05b} {tile:?} at [{z}, {i}, {j}]: {} against {want}", got[ix]);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn reach_weights_are_the_slope_of_the_landed_length() {
    let (b, reach) = (5, 0.6f32);
    let a = [0.0, 0.9, 0.5, 0.7, 0.3, 0.0, 0.8, 0.6, 0.4, 0.2];
    let live = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0];
    let w = reach_weights(&a, &live, b, reach);
    let len = |x: &[f64]| -> f64 {
        x.chunks(b).zip(live.chunks(b)).map(|(x, l)| (1..b).scan(1.0, |p, k| { *p *= if l[k] > 0.0 { x[k] } else { 0.0 }; Some(*p) }).sum::<f64>()).sum()
    };
    let x: Vec<f64> = a.iter().map(|v| f64::from(*v).powf(f64::from(reach))).collect();
    let slope: Vec<f64> = (0..10)
        .map(|k| {
            let mut y = x.clone();
            y[k] += 1e-6;
            (len(&y) - len(&x)) / 1e-6
        })
        .collect();
    let z: f64 = slope.iter().sum();
    for (w, s) in w.iter().zip(&slope) {
        assert!((f64::from(*w) - s / z).abs() < 1e-4, "{w} against {}", s / z);
    }
}

fn device() -> Option<Rt> {
    let i = std::env::var("INCUBATOR_VK_DEVICE").ok().and_then(|v| v.parse().ok());
    Rt::open(i, false).map_err(|e| eprintln!("SKIPPED (not run): {e}")).ok()
}

#[test]
fn nucleus_keeps_the_smallest_set_that_holds_top_p() {
    let mut p = [0.5, 0.3, 0.16, 0.03, 0.01];
    nucleus(&mut p, 0.95);
    assert!(p[2] > 0.0 && p[3] == 0.0 && (p.iter().sum::<f32>() - 1.0).abs() < 1e-6, "{p:?}");
}

#[test]
fn the_card_computes_the_drafter_and_its_gradient() -> Result<()> {
    gradient_with_blocks_of(tiny().b)
}

#[test]
fn a_short_block_is_computed_as_a_drafter_of_that_block_would() -> Result<()> {
    gradient_with_blocks_of(tiny().b - 1)
}

/// The card's forward and gradient against plain arithmetic, on windows whose blocks have `b` rows.
fn gradient_with_blocks_of(b: usize) -> Result<()> {
    let Some(mut rt) = device() else { return Ok(()) };
    let fast = std::mem::replace(&mut rt.cm, false);
    let shape = tiny();
    let mut src = Made::new(11);
    let rank = 5;
    let m = Drafter::new(&rt, shape.clone(), &mut src, rank, 32, 4, 6, false)?;
    let mut r = ChaCha8Rng::seed_from_u64(3);
    let mut flat = m.get_params(&rt)?;
    for p in m.params.iter().filter(|p| p.name.contains("lora")) {
        flat[p.off..p.off + p.rows * p.cols].iter_mut().for_each(|x| *x = 0.15 * unit(&mut r));
    }
    m.set_params(&rt, &flat)?;
    let short = Shape { b, ..shape.clone() };
    let w = made_window(&short, 5);
    let mix = LossMix { ce: 0.7, tv: 1.3, sel_ce: 0.9, sel_tv: 0.6, edge: 0.8, sigma: 1.3, reach: 0.0 };
    m.zero_grad(&rt)?;
    m.learn(&rt, &w, mix, 21)?;
    let g = m.get_grads(&rt)?;
    let (_, draft) = m.read(&rt, &w)?;

    let split = |flat: &[f32]| -> HashMap<String, Vec<f64>> {
        m.params.iter().map(|p| (p.name.clone(), flat[p.off..p.off + p.rows * p.cols].iter().map(|x| f64::from(*x)).collect())).collect()
    };
    let mut cpu = Cpu { shape: &short, m: &src, p: split(&flat), r: rank, train_full: false, d2t: None };
    let (_, ids, vals, gates) = cpu.run(&w, mix);
    let tol = 2e-3;
    assert_eq!(draft.ids, ids, "candidates");
    for (a, b) in draft.vals.iter().zip(&vals).chain(draft.gates.iter().zip(&gates)) {
        assert!((f64::from(*a) - b).abs() < tol * 5.0, "{a} against {b}");
    }
    let mut worst = 0.0f64;
    for p in &m.params {
        let dir: Vec<f64> = (0..p.rows * p.cols).map(|_| f64::from(unit(&mut r))).collect();
        let keep = cpu.p[&p.name].clone();
        let mut at = |e: f64| {
            *cpu.p.get_mut(&p.name).unwrap() = keep.iter().zip(&dir).map(|(x, d)| x + e * d).collect();
            cpu.run(&w, mix).0
        };
        let e = 1e-5;
        let fd = (at(e) - at(-e)) / (2.0 * e);
        at(0.0);
        let gp = &g[p.off..p.off + p.rows * p.cols];
        let ours: f64 = gp.iter().zip(&dir).map(|(g, d)| f64::from(*g) * d).sum();
        let size = gp.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt() * (dir.iter().map(|d| d * d).sum::<f64>() / dir.len() as f64).sqrt();
        let off = (ours - fd).abs() / size.max(1e-9);
        worst = worst.max(off);
        eprintln!("{:<52} card {ours:+.6} differences {fd:+.6} off {off:.1e}", p.name);
        if off > tol {
            return Err(anyhow!("{}: the card's gradient {ours} against {fd}", p.name));
        }
    }
    eprintln!("worst {worst:.1e} over {} tensors on {}", m.params.len(), rt.device_name());
    if fast {
        rt.cm = true;
        m.zero_grad(&rt)?;
        m.learn(&rt, &w, mix, 21)?;
        let h = m.get_grads(&rt)?;
        for p in &m.params {
            let at = p.off..p.off + p.rows * p.cols;
            let dot = |x: &[f32], y: &[f32]| -> f64 { x.iter().zip(y).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum() };
            let (x, y) = (&g[at.clone()], &h[at]);
            let cos = dot(x, y) / (dot(x, x) * dot(y, y)).sqrt();
            eprintln!("{:<52} BF16 cosine {cos:.6} size {:.4}", p.name, (dot(y, y) / dot(x, x)).sqrt());
            assert!(cos > 0.98, "{}: cosine {cos}", p.name);
        }
    }
    Ok(())
}

#[test]
fn train_full_with_d2t_and_norms_matches_finite_diff_and_lowers_loss() -> Result<()> {
    let Some(mut rt) = device() else { return Ok(()) };
    rt.cm = false;
    let mut shape = tiny();
    shape.sel_rank = 0;
    let hot: Vec<u32> = (0..40).map(|i| (i * 2) as u32).collect();
    let d2t = D2tMap::from_table(hot, shape.v)?;
    let mut src = Made::new(19);
    let m = Drafter::new_with_opts(
        &rt,
        shape.clone(),
        &mut src,
        DrafterOpts {
            rank: 0,
            train_full: true,
            train_selector_only: false,
            freeze_codebooks: false,
            orig_config_json: None,
            max_l: 32,
            max_m: 4,
            max_k: 6,
            projected: false,
            d2t: Some(d2t.clone()),
        },
    )?;
    assert_eq!(m.head_vocab, 40);
    assert!(!m.has_selector());

    let flat = m.get_params(&rt)?;
    let w = made_window(&shape, 23);
    let mix = LossMix { ce: 1.0, tv: 0.7, sel_ce: 0.0, sel_tv: 0.0, edge: 0.0, sigma: 1.0, reach: 0.0 };
    m.zero_grad(&rt)?;
    m.learn(&rt, &w, mix, 21)?;
    let g = m.get_grads(&rt)?;
    let (_, draft) = m.read(&rt, &w)?;

    let split = |flat: &[f32]| -> HashMap<String, Vec<f64>> {
        m.params.iter().map(|p| (p.name.clone(), flat[p.off..p.off + p.rows * p.cols].iter().map(|x| f64::from(*x)).collect())).collect()
    };
    let mut cpu = Cpu { shape: &shape, m: &src, p: split(&flat), r: 0, train_full: true, d2t: Some(&d2t) };
    let (_, ids, vals, _) = cpu.run(&w, mix);
    assert_eq!(draft.ids, ids, "d2t top-k target IDs");
    for (a, b) in draft.vals.iter().zip(&vals) {
        assert!((f64::from(*a) - b).abs() < 1e-2, "{a} against {b}");
    }

    let mut r = ChaCha8Rng::seed_from_u64(29);
    for p in &m.params {
        let dir: Vec<f64> = (0..p.rows * p.cols).map(|_| f64::from(unit(&mut r))).collect();
        let keep = cpu.p[&p.name].clone();
        let mut at = |e: f64| {
            *cpu.p.get_mut(&p.name).unwrap() = keep.iter().zip(&dir).map(|(x, d)| x + e * d).collect();
            cpu.run(&w, mix).0
        };
        let e = 1e-5;
        let fd = (at(e) - at(-e)) / (2.0 * e);
        at(0.0);
        let gp = &g[p.off..p.off + p.rows * p.cols];
        let ours: f64 = gp.iter().zip(&dir).map(|(g, d)| f64::from(*g) * d).sum();
        let size = gp.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt() * (dir.iter().map(|d| d * d).sum::<f64>() / dir.len() as f64).sqrt();
        let off = (ours - fd).abs() / size.max(1e-9);
        assert!(off < 2e-3, "train-full {}: card {ours} vs fd {fd} (off {off:.1e})", p.name);
    }

    // Verify AdamW lowers loss and BF16 export produces a valid model directory.
    let mean = |s: &super::model::Stats| -> f64 {
        w.wt.iter().zip(&s.head).map(|(w, h)| f64::from(w * h[0])).sum::<f64>() / w.wt.iter().map(|x| f64::from(*x)).sum::<f64>()
    };
    let first = mean(&m.read(&rt, &w)?.0);
    for step in 0..30 {
        m.zero_grad(&rt)?;
        m.learn(&rt, &w, mix, step as u32)?;
        assert!(m.grad_norm(&rt)?.is_finite());
        m.adamw(&rt, step, 5e-3, 0.01, 1.0)?;
    }
    let last = mean(&m.read(&rt, &w)?.0);
    assert!(last < 0.7 * first, "train-full CE did not drop: {first} -> {last}");

    let dir = tempfile::tempdir()?;
    m.export_bf16_model_dir(&rt, dir.path())?;
    assert!(dir.path().join("config.json").is_file());
    assert!(dir.path().join("model.safetensors").is_file());
    let reloaded_shape = Shape::read(dir.path())?;
    assert_eq!(reloaded_shape, shape);
    Ok(())
}

#[test]
fn teaching_sets_nest_and_keep_every_kinds_share() -> Result<()> {
    let mut r = ChaCha8Rng::seed_from_u64(4);
    let made: Vec<(&str, String, usize)> =
        (0..3000).map(|i| if i % 10 == 0 { ("teach-talk", format!("t{i}"), 2000 + (r.next_u32() % 3000) as usize) } else { ("teach-plain", format!("p{i}"), 200 + (r.next_u32() % 1600) as usize) }).collect();
    let lots: Vec<Lot> = made.iter().enumerate().map(|(row, m)| Lot { row, kind: m.0, walk: &m.1, tokens: m.2, batch: row / 1500 }).collect();
    let tokens = |v: &[usize]| v.iter().map(|i| made[*i].2).sum::<usize>();
    let share = |v: &[usize]| v.iter().filter(|i| made[**i].0 == "teach-talk").map(|i| made[*i].2).sum::<usize>() as f64 / tokens(v) as f64;
    let mix = [("talk".to_string(), 20.0), ("plain".to_string(), 80.0)];
    assert_eq!(nested(&lots, 0, &mix)?.len(), lots.len());
    for (shares, want) in [(&mix[..], 0.2), (&[][..], share(&nested(&lots, 0, &[])?))] {
        let mut inside: Vec<usize> = Vec::new();
        for budget in [250_000, 1_000_000, 2_500_000] {
            let v = nested(&lots, budget, shares)?;
            assert!(tokens(&v) >= budget && tokens(&v) < budget + 7000, "{} tokens for {budget}", tokens(&v));
            assert!((share(&v) - want).abs() < 0.02, "{} of {want}", share(&v));
            assert!(inside.iter().all(|i| v.contains(i)), "{budget} does not hold the smaller set");
            inside = v;
        }
    }
    assert_eq!(nested(&lots[..1500], 1_000_000, &mix)?, nested(&lots, 1_000_000, &mix)?);
    assert!(nested(&lots, 6_000_000, &mix).is_err(), "too few talks for that must be said");
    Ok(())
}

#[test]
fn a_projected_context_teaches_the_layers_exactly_as_taps_do() -> Result<()> {
    let Some(mut rt) = device() else { return Ok(()) };
    rt.cm = false;
    let shape = tiny();
    let (mut a, mut b) = (Made::new(13), Made::new(13));
    let whole = Drafter::new(&rt, shape.clone(), &mut a, 4, 32, 4, 6, false)?;
    b.t = a.t.clone();
    let after = Drafter::new(&rt, shape.clone(), &mut b, 4, 32, 4, 6, true)?;
    let mut r = ChaCha8Rng::seed_from_u64(9);
    let (mut f, mut g) = (whole.get_params(&rt)?, after.get_params(&rt)?);
    for p in &after.params {
        let q = whole.params.iter().find(|q| q.name == p.name).unwrap();
        for i in 0..p.rows * p.cols {
            let x = if p.name.contains("lora") { 0.1 * unit(&mut r) } else { f[q.off + i] };
            (f[q.off + i], g[p.off + i]) = (x, x);
        }
    }
    whole.set_params(&rt, &f)?;
    after.set_params(&rt, &g)?;
    let w = made_window(&shape, 7);
    let mix = LossMix { ce: 0.0, tv: 0.2, sel_ce: 0.0, sel_tv: 0.0, edge: 1.0, sigma: 1.0, reach: 0.5 };
    whole.zero_grad(&rt)?;
    whole.learn(&rt, &w, mix, 3)?;
    let ctx = whole.context(&rt, w.l)?;
    let v = Window { taps: Vec::new(), ctx, ..w };
    after.zero_grad(&rt)?;
    after.learn(&rt, &v, mix, 3)?;
    let (x, y) = (whole.get_grads(&rt)?, after.get_grads(&rt)?);
    assert_eq!(after.params.len() + 2, whole.params.len(), "only fc's two are gone");
    for p in &after.params {
        let q = whole.params.iter().find(|q| q.name == p.name).unwrap();
        for i in 0..p.rows * p.cols {
            let (a, b) = (x[q.off + i], y[p.off + i]);
            assert!((a - b).abs() < 1e-5, "{}[{i}]: {a} against {b}", p.name);
        }
    }
    Ok(())
}

#[test]
fn a_few_steps_lower_the_loss_on_one_window() -> Result<()> {
    let Some(rt) = device() else { return Ok(()) };
    let shape = tiny();
    let mut src = Made::new(12);
    let m = Drafter::new(&rt, shape.clone(), &mut src, 8, 32, 4, 6, false)?;
    let mut r = ChaCha8Rng::seed_from_u64(4);
    let mut flat = m.get_params(&rt)?;
    for p in m.params.iter().filter(|p| p.name.ends_with("lora_A")) {
        flat[p.off..p.off + p.rows * p.cols].iter_mut().for_each(|x| *x = 0.2 * unit(&mut r));
    }
    m.set_params(&rt, &flat)?;
    let w = made_window(&shape, 6);
    let mix = LossMix { ce: 1.0, tv: 1.0, sel_ce: 1.0, sel_tv: 1.0, edge: 1.0, sigma: 1.0, reach: 0.0 };
    let mean = |s: &super::model::Stats| -> f64 {
        w.wt.iter().zip(&s.head).map(|(w, h)| f64::from(w * h[0])).sum::<f64>() / w.wt.iter().map(|x| f64::from(*x)).sum::<f64>()
    };
    let first = mean(&m.read(&rt, &w)?.0);
    for step in 0..60 {
        m.zero_grad(&rt)?;
        m.learn(&rt, &w, mix, step as u32)?;
        assert!(m.grad_norm(&rt)?.is_finite());
        m.adamw(&rt, step, 1e-2, 0.0, 1.0)?;
    }
    let last = mean(&m.read(&rt, &w)?.0);
    eprintln!("ce {first:.3} -> {last:.3}");
    assert!(last < 0.6 * first, "{first} -> {last}");
    Ok(())
}

#[test]
fn train_full_excludes_1d_rmsnorms_from_weight_decay_and_caps_max_k() -> Result<()> {
    let Some(rt) = device() else { return Ok(()) };
    let shape = tiny();
    let mut src = Made::new(77);

    assert!(Drafter::new_with_opts(
        &rt,
        shape.clone(),
        &mut src,
        DrafterOpts {
            rank: 0,
            train_full: true,
            train_selector_only: false,
            freeze_codebooks: false,
            orig_config_json: None,
            max_l: 16,
            max_m: 2,
            max_k: 0,
            projected: false,
            d2t: None,
        },
    )
    .is_err());
    assert!(Drafter::new_with_opts(
        &rt,
        shape.clone(),
        &mut src,
        DrafterOpts {
            rank: 0,
            train_full: true,
            train_selector_only: false,
            freeze_codebooks: false,
            orig_config_json: None,
            max_l: 16,
            max_m: 2,
            max_k: 257,
            projected: false,
            d2t: None,
        },
    )
    .is_err());

    let m = Drafter::new_with_opts(
        &rt,
        shape,
        &mut src,
        DrafterOpts {
            rank: 0,
            train_full: true,
            train_selector_only: false,
            freeze_codebooks: false,
            orig_config_json: None,
            max_l: 16,
            max_m: 2,
            max_k: 6,
            projected: false,
            d2t: None,
        },
    )?;
    assert!(m.n_wd_params > 0 && m.n_wd_params < m.n_params);
    for p in &m.params {
        if p.rows == 1 {
            assert!(p.off >= m.n_wd_params, "1D norm {} landed inside weight-decay region", p.name);
        } else {
            assert!(p.off + p.rows * p.cols <= m.n_wd_params, "2D matrix {} landed outside weight-decay region", p.name);
        }
    }

    let before = m.get_params(&rt)?;
    m.zero_grad(&rt)?;
    m.adamw(&rt, 0, 0.05, 0.2, 1.0)?;
    let after = m.get_params(&rt)?;
    for p in &m.params {
        let b_slice = &before[p.off..p.off + p.rows * p.cols];
        let a_slice = &after[p.off..p.off + p.rows * p.cols];
        if p.rows == 1 {
            assert_eq!(a_slice, b_slice, "1D RMSNorm {} decayed under zero grad!", p.name);
        } else {
            assert!(
                a_slice.iter().zip(b_slice).any(|(a, b)| a.abs() < b.abs()),
                "2D matrix {} did not receive decoupled weight decay",
                p.name
            );
        }
    }
    Ok(())
}

#[test]
fn cache_row_file_rejects_path_traversal_and_absolute_paths() {
    use super::data::validate_rel_cache_file;
    assert!(validate_rel_cache_file("row_000.safetensors").is_ok());
    assert!(validate_rel_cache_file("sub/row_000.safetensors").is_ok());
    assert!(validate_rel_cache_file("").is_err());
    assert!(validate_rel_cache_file("/etc/passwd").is_err());
    assert!(validate_rel_cache_file("../escape.safetensors").is_err());
    assert!(validate_rel_cache_file("sub/../../escape.safetensors").is_err());
    assert!(validate_rel_cache_file("./row.safetensors").is_err());
    assert!(validate_rel_cache_file("row\0.safetensors").is_err());
}

#[test]
fn mouth_rejects_bad_alignment_overflow_and_oob_token_ids() -> Result<()> {
    use super::data::Mouth;
    use crate::lora::gguf::{self, RawTensor, Value as Gv, TYPE_BF16, TYPE_Q8_0};

    let dir = tempfile::tempdir()?;
    let mut sh = tiny();
    sh.d = 32;
    sh.v = 16;

    // 1. Valid minimal GGUF -> embed(vocab) must return Err (bounds check, no panic).
    let emb_bytes = vec![0u8; sh.v * sh.d * 2];
    let ok_path = dir.path().join("ok.gguf");
    std::fs::write(
        &ok_path,
        gguf::encode_raw(
            &[("general.alignment".into(), Gv::U32(32))],
            &[RawTensor {
                name: "token_embd.weight".into(),
                ne: vec![sh.d as u64, sh.v as u64],
                dtype: TYPE_BF16,
                bytes: emb_bytes.clone(),
            }],
        ),
    )?;
    let mouth = Mouth::open(&ok_path, &sh)?;
    assert!(mouth.embed(0).is_ok());
    assert!(mouth.embed(sh.v as u32).is_err(), "OOB embed token must error");
    assert!(mouth.head_bf16_indexed(&[0, sh.v as u32]).is_err(), "OOB indexed head row must error");

    // 2. Non-power-of-two / zero alignment must fail cleanly.
    for bad_align in [0u32, 3u32, 24u32] {
        let p = dir.path().join(format!("align_{bad_align}.gguf"));
        std::fs::write(
            &p,
            gguf::encode_raw(
                &[("general.alignment".into(), Gv::U32(bad_align))],
                &[RawTensor {
                    name: "token_embd.weight".into(),
                    ne: vec![sh.d as u64, sh.v as u64],
                    dtype: TYPE_BF16,
                    bytes: emb_bytes.clone(),
                }],
            ),
        )?;
        assert!(Mouth::open(&p, &sh).is_err(), "alignment={bad_align} must be rejected");
    }

    // 3. Q8_0 with d not divisible by 32 must fail cleanly.
    let mut sh_bad_d = sh.clone();
    sh_bad_d.d = 24;
    let q8_path = dir.path().join("bad_q8.gguf");
    std::fs::write(
        &q8_path,
        gguf::encode_raw(
            &[],
            &[RawTensor {
                name: "token_embd.weight".into(),
                ne: vec![24u64, sh.v as u64],
                dtype: TYPE_Q8_0,
                bytes: vec![0u8; sh.v * 34],
            }],
        ),
    )?;
    assert!(Mouth::open(&q8_path, &sh_bad_d).is_err(), "Q8_0 with d=24 must be rejected");
    Ok(())
}

#[test]
fn shape_and_cache_reject_oob_sel_rank_and_oob_token_ids() -> Result<()> {
    use super::data::Cache;
    use safetensors::tensor::{Dtype as StDtype, TensorView};

    let mut bad_sh = tiny();
    bad_sh.sel_rank = 257;
    assert!(bad_sh.validate().is_err(), "sel_rank > 256 must be rejected");

    // Cache with an OOB token ID in `ids` must be rejected at load time.
    let sh = tiny();
    let dir = tempfile::tempdir()?;
    let n_pos = 4usize;
    let k = 2usize;
    let ids: Vec<u32> = vec![0, 1, sh.v as u32, 3]; // OOB at index 2
    let mask: Vec<u8> = vec![1; n_pos];
    let topk_ids: Vec<u32> = vec![0; n_pos * k];
    let topk_probs: Vec<f32> = vec![0.5; n_pos * k];
    let tap_bytes = vec![0u8; n_pos * sh.d * 2];
    let ids_b: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ti_b: Vec<u8> = topk_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tp_b: Vec<u8> = topk_probs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut views = vec![
        ("ids".to_string(), TensorView::new(StDtype::U32, vec![n_pos], &ids_b)?),
        ("loss_mask".to_string(), TensorView::new(StDtype::U8, vec![n_pos], &mask)?),
        ("topk_ids".to_string(), TensorView::new(StDtype::U32, vec![n_pos, k], &ti_b)?),
        ("topk_probs".to_string(), TensorView::new(StDtype::F32, vec![n_pos, k], &tp_b)?),
    ];
    for &l in &sh.taps {
        views.push((format!("htap.{l}"), TensorView::new(StDtype::BF16, vec![n_pos, sh.d], &tap_bytes)?));
    }
    let ref_views: Vec<(&str, TensorView<'_>)> = views.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
    std::fs::write(dir.path().join("row0.safetensors"), safetensors::serialize(ref_views, None)?)?;
    std::fs::write(
        dir.path().join("meta.json"),
        serde_json::json!({
            "tap_layer_ids": sh.taps,
            "hidden_size": sh.d,
            "top_k": k,
            "rows": [{"file": "row0.safetensors", "p0": 0, "n_pos": n_pos, "tap_start": 0, "split": "train"}]
        })
        .to_string(),
    )?;
    assert!(Cache::open(&[dir.path().to_path_buf()], &sh).is_err(), "OOB ids must be rejected");
    Ok(())
}

#[test]
fn fp16_loss_scale_eliminates_32k_vocab_backward_underflow_and_preserves_nan() -> Result<()> {
    use super::model::LOSS_SCALE_F16;
    use half::f16;

    // 1. CPU exact FP16 staging simulation at V=32768, wt=1/176 (typical 16-anchor x 11-slot block):
    //    negative-class softmax gradient q_j * wt ~ (1/32768) * (1/176) = 1.73e-7 << FP16 min normal (6.1e-5).
    let (v, d) = (32_768usize, 64usize);
    let wt = 1.0f32 / 176.0;
    let mut rng = ChaCha8Rng::seed_from_u64(0xF16_5CA1);
    let mut head = vec![0.0f32; v * d];
    for x in &mut head {
        *x = 0.05 * unit(&mut rng);
    }
    let mut dz = vec![0.0f32; v];
    let q_neg = 1.0f32 / v as f32;
    for j in 0..v {
        dz[j] = wt * q_neg;
    }
    // Single target token at index 17.
    dz[17] -= wt;

    const F16_MIN_NORMAL: f32 = 6.103_515_6e-5; // 2^-14
    let to_f16_safe = |x: f32, ftz: bool| -> f32 {
        if x.is_nan() {
            f32::NAN
        } else {
            let v = f16::from_f32(x.clamp(-65504.0, 65504.0)).to_f32();
            if ftz && v.abs() < F16_MIN_NORMAL { 0.0 } else { v }
        }
    };
    assert!(to_f16_safe(f32::NAN, true).is_nan(), "to_f16 must preserve NaN");

    let mut dh_f32 = vec![0.0f64; d];
    let mut dh_f16_ftz_unscaled = vec![0.0f64; d];
    let mut dh_f16_ftz_scaled = vec![0.0f64; d];
    for j in 0..v {
        let g32 = dz[j];
        let g16_raw = to_f16_safe(g32, true);
        let g16_ls = to_f16_safe(g32 * LOSS_SCALE_F16, true);
        let row = &head[j * d..(j + 1) * d];
        for c in 0..d {
            let w16 = to_f16_safe(row[c], false);
            dh_f32[c] += f64::from(g32) * f64::from(row[c]);
            dh_f16_ftz_unscaled[c] += f64::from(g16_raw) * f64::from(w16);
            dh_f16_ftz_scaled[c] += f64::from(g16_ls) * f64::from(w16) / f64::from(LOSS_SCALE_F16);
        }
    }
    let cos = |a: &[f64], b: &[f64]| -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        dot / (na * nb)
    };
    let cos_scaled = cos(&dh_f32, &dh_f16_ftz_scaled);
    assert!(cos_scaled > 0.9999, "LOSS_SCALE_F16={LOSS_SCALE_F16} backward cosine too low: {cos_scaled}");
    // Under GPU F16 FTZ, unscaled 1.73e-7 is subnormal (< 2^-14) and flushes to 0.0, whereas
    // LOSS_SCALE_F16 * 1.73e-7 = 7.09e-4 is >11x above F16_MIN_NORMAL with full 10-bit mantissa!
    assert_eq!(to_f16_safe(dz[0], true), 0.0, "expected unscaled 1.73e-7 grad to flush under F16 FTZ");
    assert!(dz[0] * LOSS_SCALE_F16 > 10.0 * F16_MIN_NORMAL);
    assert!(
        (to_f16_safe(dz[0] * LOSS_SCALE_F16, true) / LOSS_SCALE_F16 - dz[0]).abs() / dz[0] < 1e-3,
        "loss-scaled negative-class grad must survive F16 FTZ staging accurately"
    );
    let _ = dh_f16_ftz_unscaled;

    // 2. If a Vulkan FP16-coopmat device is present, verify live GPU backward gradient parity under small wt=1e-4.
    if let Some(rt) = device() {
        if rt.cm_f16 {
            let mut sh = tiny();
            sh.sel_rank = 0;
            let mut src = Made::new(99);
            let m = Drafter::new_with_opts(
                &rt,
                sh.clone(),
                &mut src,
                DrafterOpts { rank: 0, train_full: true, train_selector_only: false, freeze_codebooks: false, orig_config_json: None, max_l: 32, max_m: 4, max_k: 6, projected: false, d2t: None },
            )?;
            let mut w = made_window(&sh, 101);
            for x in &mut w.wt {
                *x *= 1e-3;
            }
            let mix = LossMix { ce: 1.0, tv: 0.0, sel_ce: 0.0, sel_tv: 0.0, edge: 0.0, sigma: 1.0, reach: 0.0 };
            m.zero_grad(&rt)?;
            m.learn(&rt, &w, mix, 7)?;
            let g_f16 = m.get_grads(&rt)?;
            let mut rt_ref = rt;
            rt_ref.cm = false;
            rt_ref.cm_f16 = false;
            m.zero_grad(&rt_ref)?;
            m.learn(&rt_ref, &w, mix, 7)?;
            let g_f32 = m.get_grads(&rt_ref)?;
            let g64_a: Vec<f64> = g_f32.iter().map(|&x| f64::from(x)).collect();
            let g64_b: Vec<f64> = g_f16.iter().map(|&x| f64::from(x)).collect();
            let c = cos(&g64_a, &g64_b);
            assert!(c > 0.999, "live GPU df2_mm_cm_f16 + LOSS_SCALE_F16 cosine {c} < 0.999");
        }
    }
    Ok(())
}

#[test]
fn config_json_parses_nested_is_causal() -> Result<()> {
    let mut s = tiny();
    s.is_causal = true;
    let hf = s.to_hf_config_json();
    let parsed = Shape::from_json_str(&serde_json::to_string(&hf)?)?;
    assert!(parsed.is_causal);

    let mut nested_only = hf.clone();
    nested_only.as_object_mut().unwrap().remove("is_causal");
    let parsed_nested = Shape::from_json_str(&serde_json::to_string(&nested_only)?)?;
    assert!(parsed_nested.is_causal);
    Ok(())
}

#[test]
fn gpu_matches_cpu_and_finite_diff_causal() -> Result<()> {
    let Some(mut rt) = device() else { return Ok(()) };
    rt.cm = false;
    rt.cm_f16 = false;
    let mut shape = tiny();
    shape.is_causal = true;
    shape.sel_rank = 0;
    let mut src = Made::new(73);
    let m = Drafter::new_with_opts(
        &rt,
        shape.clone(),
        &mut src,
        DrafterOpts {
            rank: 0,
            train_full: true,
            train_selector_only: false,
            freeze_codebooks: false,
            orig_config_json: None,
            max_l: 32,
            max_m: 4,
            max_k: 6,
            projected: false,
            d2t: None,
        },
    )?;
    let flat = m.get_params(&rt)?;
    let w = made_window(&shape, 79);
    let mix = LossMix { ce: 1.0, tv: 0.5, sel_ce: 0.0, sel_tv: 0.0, edge: 0.0, sigma: 1.0, reach: 0.0 };
    m.zero_grad(&rt)?;
    m.learn(&rt, &w, mix, 21)?;
    let g = m.get_grads(&rt)?;
    let (_, draft) = m.read(&rt, &w)?;

    let split = |flat: &[f32]| -> HashMap<String, Vec<f64>> {
        m.params.iter().map(|p| (p.name.clone(), flat[p.off..p.off + p.rows * p.cols].iter().map(|x| f64::from(*x)).collect())).collect()
    };
    let mut cpu = Cpu { shape: &shape, m: &src, p: split(&flat), r: 0, train_full: true, d2t: None };
    let (_, ids, vals, _) = cpu.run(&w, mix);
    assert_eq!(draft.ids, ids, "causal top-k IDs mismatch");
    for (a, b) in draft.vals.iter().zip(&vals) {
        assert!((f64::from(*a) - b).abs() < 1e-2, "causal logit {a} vs {b}");
    }

    let mut r = ChaCha8Rng::seed_from_u64(83);
    let eps = 1e-5f64;
    for p in &m.params {
        let dir: Vec<f64> = (0..p.rows * p.cols).map(|_| f64::from(unit(&mut r))).collect();
        let keep = cpu.p[&p.name].clone();
        let mut at = |e: f64| {
            *cpu.p.get_mut(&p.name).unwrap() = keep.iter().zip(&dir).map(|(x, d)| x + e * d).collect();
            cpu.run(&w, mix).0
        };
        let fd = (at(eps) - at(-eps)) / (2.0 * eps);
        *cpu.p.get_mut(&p.name).unwrap() = keep;
        let gd: f64 = g[p.off..p.off + p.rows * p.cols].iter().zip(&dir).map(|(x, d)| f64::from(*x) * d).sum();
        let rel = (fd - gd).abs() / fd.abs().max(gd.abs()).max(1e-3);
        assert!(rel < 2e-2, "causal grad mismatch on {}: fd={fd:.6} gd={gd:.6} rel={rel:.4}", p.name);
    }
    Ok(())
}

#[test]
fn gpu_matches_cpu_and_finite_diff_selector_only() -> Result<()> {
    let Some(mut rt) = device() else { return Ok(()) };
    let fast = rt.cm;
    let fast_f16 = rt.cm_f16;

    // Test both full-vocab (d2t = None) and compact d2t (40 hot tokens out of 80),
    // with causal-within-block attention (matching the 5L SWA architecture).
    let hot: Vec<u32> = (0..40).map(|i| (i * 2) as u32).collect();
    let d2t_map = D2tMap::from_table(hot, tiny().v)?;

    for use_d2t in [false, true] {
        rt.cm = false;
        rt.cm_f16 = false;
        let mut shape = tiny();
        shape.is_causal = true;
        let d2t = use_d2t.then(|| d2t_map.clone());
        let mut src = Made::new(if use_d2t { 137 } else { 131 });
        let custom_cfg = serde_json::to_string_pretty(&shape.to_hf_config_json())?;
        let m = Drafter::new_with_opts(
            &rt,
            shape.clone(),
            &mut src,
            DrafterOpts {
                rank: 0,
                train_full: false,
                train_selector_only: true,
                freeze_codebooks: false,
                orig_config_json: Some(custom_cfg.clone()),
                max_l: 32,
                max_m: 4,
                max_k: 6,
                projected: false,
                d2t: d2t.clone(),
            },
        )?;

        // Exactly 3 trainable tensors: hidden_projection, predecessor_codebook, successor_codebook.
        let names: Vec<&str> = m.params.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "candidate_selector.hidden_projection.weight",
                "candidate_selector.predecessor_codebook",
                "candidate_selector.successor_codebook",
            ]
        );
        // Only hidden_projection is in the weight-decay region; sparse codebooks are excluded.
        assert!(m.params[0].off + m.params[0].rows * m.params[0].cols <= m.n_wd_params);
        assert!(m.params[1].off >= m.n_wd_params);
        assert!(m.params[2].off >= m.n_wd_params);

        let flat = m.get_params(&rt)?;
        let w = made_window(&shape, if use_d2t { 149 } else { 139 });
        // Note: ce/tv are non-zero in mix to confirm selector-only ignores head loss gradients cleanly.
        let mix = LossMix { ce: 0.0, tv: 0.0, sel_ce: 0.8, sel_tv: 0.5, edge: 1.0, sigma: 1.5, reach: 0.0 };

        m.zero_grad(&rt)?;
        m.learn(&rt, &w, mix, 21)?;
        let g = m.get_grads(&rt)?;
        let (st_before, draft_before) = m.read(&rt, &w)?;

        let split = |flat: &[f32]| -> HashMap<String, Vec<f64>> {
            m.params
                .iter()
                .map(|p| (p.name.clone(), flat[p.off..p.off + p.rows * p.cols].iter().map(|x| f64::from(*x)).collect()))
                .collect()
        };
        let mut cpu = Cpu {
            shape: &shape,
            m: &src,
            p: split(&flat),
            r: 0,
            train_full: false,
            d2t: d2t.as_ref(),
        };
        let (_, ids, vals, gates) = cpu.run(&w, mix);
        assert_eq!(draft_before.ids, ids, "selector-only top-k IDs mismatch (d2t={use_d2t})");
        for (a, b) in draft_before.vals.iter().zip(&vals).chain(draft_before.gates.iter().zip(&gates)) {
            assert!((f64::from(*a) - b).abs() < 1e-2, "selector-only fwd mismatch (d2t={use_d2t}): {a} vs {b}");
        }

        // Central finite-difference check across all 3 trainable selector tensors.
        let mut r = ChaCha8Rng::seed_from_u64(if use_d2t { 163 } else { 157 });
        let eps = 1e-5f64;
        for p in &m.params {
            let dir: Vec<f64> = (0..p.rows * p.cols).map(|_| f64::from(unit(&mut r))).collect();
            let keep = cpu.p[&p.name].clone();
            let mut at = |e: f64| {
                *cpu.p.get_mut(&p.name).unwrap() = keep.iter().zip(&dir).map(|(x, d)| x + e * d).collect();
                cpu.run(&w, mix).0
            };
            let fd = (at(eps) - at(-eps)) / (2.0 * eps);
            *cpu.p.get_mut(&p.name).unwrap() = keep;
            let gp = &g[p.off..p.off + p.rows * p.cols];
            let ours: f64 = gp.iter().zip(&dir).map(|(g, d)| f64::from(*g) * d).sum();
            let size = gp.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt()
                * (dir.iter().map(|d| d * d).sum::<f64>() / dir.len() as f64).sqrt();
            let off = (ours - fd).abs() / size.max(1e-9);
            eprintln!("selector-only (d2t={use_d2t}) {:<46} card {ours:+.6} fd {fd:+.6} off {off:.1e}", p.name);
            assert!(off < 2e-3, "selector-only (d2t={use_d2t}) {}: card {ours} vs fd {fd} (off {off:.1e})", p.name);
        }

        // Verify cooperative-matrix path (including FP16 + LOSS_SCALE_F16 on GFX1151) matches F32 grads.
        if fast {
            rt.cm = fast;
            rt.cm_f16 = fast_f16;
            m.zero_grad(&rt)?;
            m.learn(&rt, &w, mix, 21)?;
            let g_cm = m.get_grads(&rt)?;
            for p in &m.params {
                let at = p.off..p.off + p.rows * p.cols;
                let dot = |x: &[f32], y: &[f32]| -> f64 { x.iter().zip(y).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum() };
                let (x, y) = (&g[at.clone()], &g_cm[at]);
                let nx = dot(x, x);
                let ny = dot(y, y);
                if nx > 1e-12 {
                    let cos = dot(x, y) / (nx * ny).sqrt();
                    eprintln!("selector-only cm (d2t={use_d2t}) {:<42} cosine {cos:.6}", p.name);
                    assert!(cos > 0.99, "selector-only cm {} cosine {cos}", p.name);
                }
            }
            rt.cm = false;
            rt.cm_f16 = false;
        }

        // Verify decoupled WD touches only hidden_projection, never sparse codebooks.
        let pre_wd = m.get_params(&rt)?;
        m.zero_grad(&rt)?;
        m.adamw(&rt, 0, 0.05, 0.2, 1.0)?;
        let post_wd = m.get_params(&rt)?;
        for (idx, p) in m.params.iter().enumerate() {
            let b_slice = &pre_wd[p.off..p.off + p.rows * p.cols];
            let a_slice = &post_wd[p.off..p.off + p.rows * p.cols];
            if idx == 0 {
                assert!(a_slice.iter().zip(b_slice).any(|(a, b)| a.abs() < b.abs()), "hidden_projection did not decay");
            } else {
                assert_eq!(a_slice, b_slice, "sparse codebook {} decayed under zero grad!", p.name);
            }
        }
        m.set_params(&rt, &pre_wd)?;
        m.set_moments(&rt, &vec![0.0; m.n_params], &vec![0.0; m.n_params])?;

        // Verify AdamW training improves selector CE while keeping frozen trunk outputs bit-identical.
        let sel_ce_of = |st: &super::model::Stats| -> f64 {
            w.wt.iter().zip(&st.sel).map(|(wt, s)| f64::from(wt * s[0])).sum::<f64>()
                / w.wt.iter().map(|x| f64::from(*x)).sum::<f64>()
        };
        let ce0 = sel_ce_of(&st_before);
        for step in 0..25 {
            m.zero_grad(&rt)?;
            m.learn(&rt, &w, mix, 21)?;
            assert!(m.grad_norm(&rt)?.is_finite());
            m.adamw(&rt, step, 2e-2, 0.0, 1.0)?;
        }
        let (st_after, draft_after) = m.read(&rt, &w)?;
        let ce1 = sel_ce_of(&st_after);
        assert!(ce1 < 0.7 * ce0, "selector-only CE did not drop (d2t={use_d2t}): {ce0} -> {ce1}");
        assert_eq!(draft_before.ids, draft_after.ids, "frozen trunk top-k IDs drifted!");
        assert_eq!(draft_before.vals, draft_after.vals, "frozen trunk logits drifted!");

        // Verify BF16 export writes untouched frozen trunk bit-identically + updated selector tensors
        // and preserves live_codebooks parity.
        let live_cb = m.live_codebooks(&rt)?;
        let dir = tempfile::tempdir()?;
        m.export_bf16_model_dir(&rt, dir.path())?;
        assert_eq!(std::fs::read_to_string(dir.path().join("config.json"))?, custom_cfg);
        let raw_st = std::fs::read(dir.path().join("model.safetensors"))?;
        let st = safetensors::SafeTensors::deserialize(&raw_st)?;
        // Check a frozen trunk tensor is bit-for-bit identical to source.
        let orig_q = src.bf16("layers.0.self_attn.q_proj.weight", &[shape.qdim(), shape.d])?;
        let exp_q = st.tensor("layers.0.self_attn.q_proj.weight")?;
        let exp_q_u16: Vec<u16> = exp_q.data().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(exp_q_u16, orig_q, "frozen trunk tensor altered in export!");
        // Check exported codebooks match live_codebooks bit-for-bit.
        let exp_pred: Vec<u16> = st
            .tensor("candidate_selector.predecessor_codebook")?
            .data()
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let exp_succ: Vec<u16> = st
            .tensor("candidate_selector.successor_codebook")?
            .data()
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(exp_pred, live_cb.pred, "exported pred codebook != live_codebooks");
        assert_eq!(exp_succ, live_cb.succ, "exported succ codebook != live_codebooks");
    }
    Ok(())
}

#[test]
fn selector_only_freeze_codebooks_and_l2_sp_anchor() -> Result<()> {
    let Some(mut rt) = device() else { return Ok(()) };
    rt.cm = false;
    rt.cm_f16 = false;
    let mut shape = tiny();
    shape.is_causal = true;
    let mut src = Made::new(173);
    let m = Drafter::new_with_opts(
        &rt,
        shape.clone(),
        &mut src,
        DrafterOpts {
            rank: 0,
            train_full: false,
            train_selector_only: true,
            freeze_codebooks: true,
            orig_config_json: None,
            max_l: 32,
            max_m: 4,
            max_k: 6,
            projected: false,
            d2t: None,
        },
    )?;
    assert_eq!(
        m.params.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(),
        vec!["candidate_selector.hidden_projection.weight"]
    );
    let w0 = m.get_params(&rt)?;
    // Zero gradient with l2_sp > 0 and wd == 0 keeps w == w0 bit-identically (unlike zero-origin wd).
    m.zero_grad(&rt)?;
    m.adamw_anchored(&rt, 0, 1e-2, 0.0, 0.5, 0.1, 1.0)?;
    assert_eq!(m.get_params(&rt)?, w0);

    // Perturb w away from w0; with zero gradient and l2_sp > 0, AdamW pulls w strictly back toward w0.
    let perturbed: Vec<f32> = w0.iter().map(|x| x + 0.25).collect();
    m.set_params(&rt, &perturbed)?;
    m.zero_grad(&rt)?;
    m.adamw_anchored(&rt, 1, 1e-2, 0.0, 0.5, 0.1, 1.0)?;
    let pulled = m.get_params(&rt)?;
    let n_hp = m.params[0].rows * m.params[0].cols;
    for i in 0..n_hp {
        assert!(pulled[i] < perturbed[i] && pulled[i] > w0[i]);
    }

    // One supervised step lowers selector loss while keeping frozen BF16 codebooks bit-identical on export.
    let w = made_window(&shape, 179);
    let mix = LossMix { ce: 0.0, tv: 0.0, sel_ce: 1.0, sel_tv: 0.0, edge: 0.5, sigma: 1.25, reach: 0.0 };
    m.set_params(&rt, &w0)?;
    m.zero_grad(&rt)?;
    let st0 = m.learn(&rt, &w, mix, 31)?;
    m.adamw_anchored(&rt, 2, 5e-3, 0.0, 0.05, 1.0, 1.0)?;
    let st1 = m.learn(&rt, &w, mix, 31)?;
    let ce0: f32 = st0.sel.iter().zip(&w.wt).map(|(s, wt)| s[0] * wt).sum();
    let ce1: f32 = st1.sel.iter().zip(&w.wt).map(|(s, wt)| s[0] * wt).sum();
    assert!(ce1 < ce0, "freeze_codebooks selector CE did not drop: {ce0} -> {ce1}");
    Ok(())
}
