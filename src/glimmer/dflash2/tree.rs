// SPDX-License-Identifier: Apache-2.0
//! Annul's draft tree and its walk, for counting what a drafter would land on text the target already sampled.
//!
//! A port of `build_muse_tree_host` (muse_tree_spec.hpp), the reference of the GPU builder: best-first growth to
//! `nodes` under a reserved deep spine, edges scored by the selector and shifted by the same keyed Gumbel field the
//! target's sampler uses, so a drafter that matches the target's distribution lands its tokens at temperature 1.

use half::bf16;

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// `muse_keyed_gumbel_noise_f64`: the noise of token `tok` at position `pos` under `seed`.
pub fn gumbel(seed: u64, pos: u32, tok: u32) -> f64 {
    let mut h = seed ^ 0x517c_c1b7_2722_0a95;
    h = splitmix(h ^ u64::from(pos).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    h = splitmix(h ^ u64::from(tok));
    let u = ((h >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    -(-u.ln()).ln()
}

#[derive(Clone, Copy, Debug)]
pub struct TreeOpts {
    pub nodes: usize,
    pub top_p: f64,
    pub min_p: f64,
    /// Multiplies the head's logits before the selector adds to them (1.0 is what Annul serves).
    pub scale: f32,
    /// Nodes kept for one deep path: 0 the builder's own rule (all 15 at 32 nodes), -1 none, above 0 at most so many.
    pub spine: i32,
    /// Divides the noisy edge scores before they are normalised (`kMuseDefaultGumbelEdgeSigma`, 1.0).
    pub sigma: f64,
    /// Added to sigma for every slot after the first (0 is what Annul can do).
    pub deeper: f64,
    /// Rows of the block it is drafted from; 0: what a serve with `--dflash-draft-block 6` takes for this many nodes.
    pub block: usize,
}

impl TreeOpts {
    /// `dflash2_effective_draft_block`: the whole block from 16 nodes up, at most 6 rows below, and never more than nodes.
    pub fn block_of(&self, full: usize) -> usize {
        match (self.block, self.nodes) {
            (0, n) if n >= 16 => full,
            (0, n) => n.min(6).clamp(2, full),
            (b, _) => b.clamp(2, full),
        }
    }
}

impl Default for TreeOpts {
    /// `--dflash-tree-nodes 32` at default sampling; the builder floors min_p at 0.01.
    fn default() -> Self {
        TreeOpts { nodes: 32, top_p: 0.95, min_p: 0.01, scale: 1.0, spine: 0, sigma: 1.0, deeper: 0.0, block: 0 }
    }
}

/// The selector's codebooks, [v, rank] BF16.
pub struct Codebooks {
    pub pred: Vec<u16>,
    pub succ: Vec<u16>,
    pub rank: usize,
}

/// One block's draft: `k` candidates a depth and the selector's gates.
pub struct BlockDraft<'a> {
    pub ids: &'a [u32],
    pub vals: &'a [f32],
    pub gates: &'a [f32],
    pub k: usize,
}

struct Node {
    tok: u32,
    parent: usize,
    depth: usize,
    cum: f64,
}

struct Cand {
    cum: f64,
    parent: usize,
    depth: usize,
    tok: u32,
}

/// Edges out of a node: (token, log-score), nucleus-cut, Gumbel-shifted and renormalised.
fn edges(b: &BlockDraft, cb: &Codebooks, o: &TreeOpts, seed: Option<u64>, base: u32, depth: usize, parent: u32) -> Vec<(u32, f32)> {
    let r = cb.rank;
    let g = &b.gates[depth * r..(depth + 1) * r];
    let pr = &cb.pred[parent as usize * r..(parent as usize + 1) * r];
    let gate: Vec<f32> = g.iter().zip(pr).map(|(a, p)| a * bf16::from_bits(*p).to_f32()).collect();
    let mut e: Vec<(u32, f32)> = (0..b.k)
        .map(|j| {
            let tok = b.ids[depth * b.k + j];
            let su = &cb.succ[tok as usize * r..(tok as usize + 1) * r];
            let s: f32 = gate.iter().zip(su).map(|(a, x)| a * bf16::from_bits(*x).to_f32()).sum();
            (tok, o.scale * b.vals[depth * b.k + j] + s)
        })
        .collect();
    e.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mx = f64::from(e[0].1);
    let ex: Vec<f64> = e.iter().map(|x| (f64::from(x.1) - mx).exp()).collect();
    let mut keep = e.len();
    if seed.is_some() {
        keep = ex.iter().take_while(|x| **x >= o.min_p).count().max(1);
        let tot: f64 = ex[..keep].iter().sum();
        let mut cum = 0.0;
        for (i, x) in ex[..keep].iter().enumerate() {
            cum += x / tot;
            if cum >= o.top_p {
                keep = i + 1;
                break;
            }
        }
    }
    e.truncate(keep);
    let lse = mx + ex[..keep].iter().sum::<f64>().ln();
    let mut z: Vec<f64> = e.iter().map(|x| f64::from(x.1) - lse).collect();
    if let Some(s) = seed {
        for (z, x) in z.iter_mut().zip(&e) {
            *z = f64::from((*z + gumbel(s, base + depth as u32 + 1, x.0)) as f32);
        }
        let sigma = o.sigma + o.deeper * depth as f64;
        z.iter_mut().for_each(|x| *x /= sigma);
        let mz = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let l = mz + z.iter().map(|x| (x - mz).exp()).sum::<f64>().ln();
        z.iter_mut().for_each(|x| *x -= l);
    }
    e.iter().zip(z).map(|(x, z)| (x.0, z as f32)).collect()
}

/// Tokens a step lands on `truth` (the tokens after the anchor): the tree's path that agrees, and the target's own next one.
/// `base` is the anchor's position. A `seed` of None drafts without noise, for text whose seed is not known.
pub fn landed(b: &BlockDraft, cb: &Codebooks, o: &TreeOpts, seed: Option<u64>, base: u32, anchor: u32, truth: &[u32]) -> usize {
    let max_depth = b.ids.len() / b.k;
    let mut nodes = vec![Node { tok: anchor, parent: usize::MAX, depth: 0, cum: 0.0 }];
    let mut pool: Vec<Cand> = Vec::new();
    let want = if o.nodes >= 32 { max_depth } else { o.nodes / 2 };
    let mut spine = if o.nodes <= 1 || o.spine < 0 { 0 } else { (if o.spine > 0 { want.min(o.spine as usize) } else { want }).min(o.nodes - 1) };
    let mut at = 0usize;
    while nodes.len() < o.nodes {
        let (u, d) = (at, nodes[at].depth);
        let mut next: Option<Cand> = None;
        if d < max_depth {
            let es = edges(b, cb, o, seed, base, d, nodes[u].tok);
            let best = es.iter().enumerate().fold(None::<usize>, |m, (i, e)| match m {
                Some(j) if es[j].1 > e.1 || (es[j].1 == e.1 && es[j].0 < e.0) => Some(j),
                _ => Some(i),
            });
            for (i, e) in es.iter().enumerate() {
                let c = Cand { cum: nodes[u].cum + f64::from(e.1), parent: u, depth: d + 1, tok: e.0 };
                if spine > 0 && Some(i) == best {
                    next = Some(c);
                } else {
                    pool.push(c);
                }
            }
        }
        let c = match next {
            Some(c) => {
                spine -= 1;
                c
            }
            None => {
                spine = 0;
                let Some(i) = (0..pool.len()).reduce(|a, b| {
                    let (x, y) = (&pool[a], &pool[b]);
                    let y_wins = y.cum.total_cmp(&x.cum).then(x.depth.cmp(&y.depth)).then(x.parent.cmp(&y.parent)).then(x.tok.cmp(&y.tok)).is_gt();
                    if y_wins { b } else { a }
                }) else { break };
                pool.swap_remove(i)
            }
        };
        nodes.push(Node { tok: c.tok, parent: c.parent, depth: c.depth, cum: c.cum });
        at = nodes.len() - 1;
    }
    let mut cur = 0usize;
    let mut n = 0usize;
    for want in truth {
        n += 1;
        match nodes.iter().position(|x| x.parent == cur && x.tok == *want) {
            Some(i) => cur = i,
            None => break,
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(rank: usize, v: usize) -> Codebooks {
        Codebooks { pred: vec![0; v * rank], succ: vec![0; v * rank], rank }
    }

    #[test]
    fn a_sure_draft_lands_the_whole_block_and_the_bonus_token() {
        let (k, depth) = (4, 15);
        let ids: Vec<u32> = (0..depth).flat_map(|d| (0..k as u32).map(move |j| d as u32 * 8 + j)).collect();
        let vals: Vec<f32> = (0..depth).flat_map(|_| [30.0, 0.0, 0.0, 0.0]).collect();
        let gates = vec![0.0; depth * 2];
        let b = BlockDraft { ids: &ids, vals: &vals, gates: &gates, k };
        let truth: Vec<u32> = (0..depth as u32).map(|d| d * 8).chain([7]).collect();
        assert_eq!(landed(&b, &flat(2, 256), &TreeOpts::default(), Some(9), 100, 1, &truth), 16);
        let mut miss = truth.clone();
        miss[2] = 250;
        assert_eq!(landed(&b, &flat(2, 256), &TreeOpts::default(), Some(9), 100, 1, &miss), 3);
    }

    #[test]
    fn shared_noise_lands_a_matching_drafter_and_no_noise_does_not() {
        let p = [0.4f32, 0.3, 0.2, 0.1];
        let (k, depth, seed) = (4usize, 15usize, 77u64);
        let ids: Vec<u32> = (0..depth).flat_map(|_| 0..k as u32).collect();
        let vals: Vec<f32> = (0..depth).flat_map(|_| p.map(f32::ln)).collect();
        let gates = vec![0.0; depth * 2];
        let b = BlockDraft { ids: &ids, vals: &vals, gates: &gates, k };
        let o = TreeOpts { top_p: 1.0, min_p: 0.0, ..TreeOpts::default() };
        let (mut with, mut without) = (0, 0);
        for s in 0..40u32 {
            let base = s * 50;
            let truth: Vec<u32> = (0..16)
                .map(|i| {
                    let z = |t: usize| f64::from(p[t].ln()) + gumbel(seed, base + i + 1, t as u32);
                    (0..k).max_by(|a, b| z(*a).total_cmp(&z(*b))).unwrap() as u32
                })
                .collect();
            with += landed(&b, &flat(2, 8), &o, Some(seed), base, 0, &truth);
            without += landed(&b, &flat(2, 8), &o, None, base, 0, &truth);
        }
        assert_eq!(with, 40 * 16, "shared noise makes an exact drafter land everything");
        assert!(without < with / 3, "{without} of {with}");
    }
}
