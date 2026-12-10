//! The witnesses (the Python door's hand references, the Python reference, and the full head the lean one must equal).
//!
//! Everything here is whole-vocabulary f64, one position at a time, and makes the [T, V] the lean head never makes. It is
//! slow and exact on purpose: a witness reads against it, the trainer never calls it.

use super::head::LmHead;

/// its logits as the full head makes them: [n, vocab] in f64, lm_head then its softcap
pub fn full_logits(head: &LmHead, h: &[f64]) -> Vec<f64> {
    let (d, v) = (head.d(), head.vocab());
    let n = h.len() / d;
    let w = head.weight();
    let mut z = vec![0.0f64; n * v];
    for i in 0..n {
        for j in 0..v {
            let mut s = 0.0f64;
            for k in 0..d {
                s += h[i * d + k] * w[j * d + k] as f64;
            }
            z[i * v + j] = match head.softcap() {
                Some(c) => c as f64 * (s / c as f64).tanh(),
                None => s,
            };
        }
    }
    z
}

fn log_softmax(z: &[f64]) -> Vec<f64> {
    let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let lse = m + z.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
    z.iter().map(|x| x - lse).collect()
}

/// log p, the bare KL and its entropy, read whole
#[derive(Debug, Clone)]
pub struct FullTerms {
    pub lp: Vec<f64>,
    pub kl_sum: Option<f64>,
    pub entropy_sum: f64,
}

pub fn full_head_terms(head: &LmHead, h: &[f64], ids: &[u32], bare_h: Option<&[f64]>) -> FullTerms {
    let v = head.vocab();
    let z = full_logits(head, h);
    let zb = bare_h.map(|b| full_logits(head, b));
    let mut out = FullTerms { lp: vec![], kl_sum: zb.as_ref().map(|_| 0.0), entropy_sum: 0.0 };
    for (i, &y) in ids.iter().enumerate() {
        let s = log_softmax(&z[i * v..(i + 1) * v]);
        out.lp.push(s[y as usize]);
        out.entropy_sum -= s.iter().map(|x| x.exp() * x).sum::<f64>();
        if let (Some(zb), Some(k)) = (&zb, out.kl_sum.as_mut()) {
            let b = log_softmax(&zb[i * v..(i + 1) * v]);
            *k += s.iter().zip(&b).map(|(x, y)| x.exp() * (x - y)).sum::<f64>();
        }
    }
    out
}

/// The clamped sampled loss by hand, one position at a time: -(sum max(lp_t - lp_s, 0) * lp_s) / N over the masked positions
pub fn reference_sampled(lp_s: &[f64], lp_t: &[f64], mask: &[bool]) -> f64 {
    let (mut num, mut n) = (0.0f64, 0usize);
    for ((&s, &t), &m) in lp_s.iter().zip(lp_t).zip(mask) {
        if m {
            num += -((t - s).max(0.0)) * s;
            n += 1;
        }
    }
    num / n.max(1) as f64
}

/// The success-only loss by hand: rows of (w, its log p of each token); sum w * sum(-lp) / sum w * tokens. A row at w = 0
/// is skipped. Returns 0 for a still step.
pub fn reference_success_ce(rows: &[(f64, Vec<f64>)]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (w, lps) in rows {
        if *w == 0.0 {
            continue;
        }
        num += w * lps.iter().map(|x| -x).sum::<f64>();
        den += w * lps.len() as f64;
    }
    if den == 0.0 {
        0.0
    } else {
        num / den
    }
}
