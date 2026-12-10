//! The lean list (design note): log p, the bare
//! KL and its entropy read and back-propagate exactly as the full head reads them while no [T, V] is ever kept.
//! Named after the Python reference, the Python door's lean suite (architecture spec §5).

use super::fixtures::{head, hidden, widen, Rng, Seq};
use super::head::{head_backward, head_terms, LmHead};
use super::reference::{full_head_terms, full_logits};
use super::success_ce::{success_ce_step, SuccessRow};
use super::witness::peak_during;

const T: usize = 1300;
const V: usize = 997;
const D: usize = 8;

fn big() -> (LmHead, Vec<f32>, Vec<f32>, Vec<u32>) {
    let hd = head(D, V, 11, Some(4.0));
    let s = Seq::new(&hd, 1, T, 3);
    let ids = s.ids[1..].to_vec();
    (hd, s.h[..T * D].to_vec(), s.bare[..T * D].to_vec(), ids)
}

fn comp_h(s: &Seq) -> &[f32] {
    &s.h[(s.ctx - 1) * D..(s.ids.len() - 1) * D]
}

fn comp_bare(s: &Seq) -> &[f32] {
    &s.bare[(s.ctx - 1) * D..(s.ids.len() - 1) * D]
}

#[test]
fn test_lean_log_p_reads_and_grads_as_the_full_one() {
    let (hd, h, _, ids) = big();
    let lean = head_terms(&hd, &h, &ids, None, 256).unwrap();
    let full = full_head_terms(&hd, &widen(&h), &ids, None);
    for (a, b) in lean.lp.iter().zip(&full.lp) {
        assert!((*a as f64 - b).abs() < 1e-4, "{a} vs {b}");
    }
    // the gradient of sum log p: the lean chunks against the whole head in one chunk, tensor for tensor
    let ones = vec![1.0f32; T];
    let zero = vec![0.0f32; T];
    let mut dw_a = vec![0.0f32; V * D];
    let mut dw_b = vec![0.0f32; V * D];
    let a = head_backward(&hd, &h, &ids, None, &ones, &zero, 256, Some(&mut dw_a)).unwrap();
    let b = head_backward(&hd, &h, &ids, None, &ones, &zero, T, Some(&mut dw_b)).unwrap();
    assert_eq!(a, b);
    assert_eq!(dw_a, dw_b);
}

#[test]
fn test_lean_bare_kl_reads_and_grads_as_the_full_one() {
    let (hd, h, bare, ids) = big();
    let lean = head_terms(&hd, &h, &ids, Some(&bare), 256).unwrap();
    let full = full_head_terms(&hd, &widen(&h), &ids, Some(&widen(&bare)));
    let (a, b) = (lean.kl_sum.unwrap(), full.kl_sum.unwrap());
    assert!((a - b).abs() <= 1e-4 * b.abs(), "{a} vs {b}");
    let zero = vec![0.0f32; T];
    let ones = vec![1.0f32; T];
    let ga = head_backward(&hd, &h, &ids, Some(&bare), &zero, &ones, 256, None).unwrap();
    let gb = head_backward(&hd, &h, &ids, Some(&bare), &zero, &ones, T, None).unwrap();
    assert_eq!(ga, gb);
    assert!(ga.iter().any(|&x| x != 0.0));
}

#[test]
fn test_entropy_in_chunks_is_the_whole_one() {
    let (hd, h, _, ids) = big();
    let z = full_logits(&hd, &widen(&h));
    let whole: f64 = (0..T)
        .map(|i| {
            let row = &z[i * V..(i + 1) * V];
            let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
            -row.iter().map(|x| (x - lse).exp() * (x - lse)).sum::<f64>()
        })
        .sum::<f64>()
        / T as f64;
    for chunk in [1, 7, 100, 512, T] {
        let e = head_terms(&hd, &h, &ids, None, chunk).unwrap().entropy_mean();
        assert!((e - whole).abs() <= 1e-5 * whole, "chunk {chunk}: {e} vs {whole}");
    }
}

#[test]
fn test_one_backward_a_segment_is_the_rollouts_gradient() {
    // a rollout of two segments (its two turns): each segment backward alone, its graph gone before the next, gives the
    // gradient the rollout's one backward gives, on its hidden states and on a parameter the segments share (the head)
    let hd = head(D, 61, 5, Some(4.0));
    let (s1, s2) = (Seq::new(&hd, 4, 9, 21), Seq::new(&hd, 6, 5, 22));
    let scale = (s1.comp() + s2.comp()) as f32;
    let (c1, c2) = (comp_h, comp_bare);
    let (i1, i2) = (&s1.ids[s1.ctx..], &s2.ids[s2.ctx..]);
    let (lp_c, kl_c) = (vec![-1.0 / scale; i1.len() + i2.len()], vec![0.02 / scale; i1.len() + i2.len()]);

    let mut dw_seg = vec![0.0f32; 61 * D];
    let g1 = head_backward(&hd, c1(&s1), i1, Some(c2(&s1)), &lp_c[..i1.len()], &kl_c[..i1.len()], 4, Some(&mut dw_seg)).unwrap();
    let g2 = head_backward(&hd, c1(&s2), i2, Some(c2(&s2)), &lp_c[i1.len()..], &kl_c[i1.len()..], 4, Some(&mut dw_seg)).unwrap();

    let h: Vec<f32> = [c1(&s1), c1(&s2)].concat();
    let b: Vec<f32> = [c2(&s1), c2(&s2)].concat();
    let ids: Vec<u32> = [i1, i2].concat();
    let mut dw_all = vec![0.0f32; 61 * D];
    let g = head_backward(&hd, &h, &ids, Some(&b), &lp_c, &kl_c, 4, Some(&mut dw_all)).unwrap();
    assert_eq!([g1, g2].concat(), g);
    for (x, y) in dw_seg.iter().zip(&dw_all) {
        assert!((x - y).abs() <= 1e-6 + 1e-5 * y.abs(), "{x} vs {y}");
    }

    // and the step's door hands each segment its own seed: the sunk rows are the one-call rows
    let rows = [SuccessRow { w: 1.0, turns: &[s1.turn(), s2.turn()] }];
    let mut sunk = Vec::new();
    success_ce_step(&hd, &rows, 0.02, 4, &mut |r, t, dh| sunk.push((r, t, dh))).unwrap();
    assert_eq!(sunk.len(), 2);
    let comp = |s: &Seq, dh: &[f32]| dh[(s.ctx - 1) * D..(s.ids.len() - 1) * D].to_vec();
    let both = [comp(&s1, &sunk[0].2), comp(&s2, &sunk[1].2)].concat();
    for (x, y) in both.iter().zip(&g) {
        assert!((x - y).abs() <= 1e-6 + 1e-5 * y.abs(), "{x} vs {y}");
    }
}

#[test]
fn test_the_chunked_head_is_the_full_head() {
    let hd = head(D, 211, 8, Some(4.0));
    let s = Seq::new(&hd, 1, 37, 9);
    let (h, b, ids) = (&s.h[..37 * D], &s.bare[..37 * D], &s.ids[1..]);
    let full = head_terms(&hd, h, ids, Some(b), 37).unwrap();
    let wide = full_head_terms(&hd, &widen(h), ids, Some(&widen(b)));
    let (a, w) = (full.kl_sum.unwrap(), wide.kl_sum.unwrap());
    assert!((a - w).abs() <= 1e-4 * w && (full.entropy_sum - wide.entropy_sum).abs() <= 1e-5 * wide.entropy_sum);
    let coef: Vec<f32> = (0..37).map(|i| 0.1 + i as f32 * 0.01).collect();
    let g_full = head_backward(&hd, h, ids, Some(b), &coef, &coef, 37, None).unwrap();
    for chunk in [1, 3, 16] {
        let c = head_terms(&hd, h, ids, Some(b), chunk).unwrap();
        assert_eq!(c.lp, full.lp, "log p, chunk {chunk}");
        assert!((c.entropy_sum - full.entropy_sum).abs() <= 1e-12 * full.entropy_sum);
        assert!((c.kl_sum.unwrap() - a).abs() <= 1e-9 * a);
        assert_eq!(head_backward(&hd, h, ids, Some(b), &coef, &coef, chunk, None).unwrap(), g_full, "grads, chunk {chunk}");
    }
}

#[test]
fn test_lean_gradient_equals_finite_differences() {
    // the analytic backward against the whole head's numbers, differenced: lp and KL terms, softcap and none
    for cap in [Some(3.0f32), None] {
        let hd = head(4, 11, 2, cap);
        let (n, mut r) = (5usize, Rng(7));
        let h = hidden(n, 4, 3, 2.0);
        let bare = hidden(n, 4, 4, 2.0);
        let ids: Vec<u32> = (0..n).map(|_| r.below(11)).collect();
        let ca: Vec<f32> = (0..n).map(|_| r.sym(1.0)).collect();
        let ck: Vec<f32> = (0..n).map(|_| r.unit()).collect();
        let f = |h64: &[f64]| -> f64 {
            (0..n)
                .map(|i| {
                    let t = full_head_terms(&hd, &h64[i * 4..(i + 1) * 4], &ids[i..i + 1], Some(&widen(&bare[i * 4..(i + 1) * 4])));
                    ca[i] as f64 * t.lp[0] + ck[i] as f64 * t.kl_sum.unwrap()
                })
                .sum()
        };
        let g = head_backward(&hd, &h, &ids, Some(&bare), &ca, &ck, 2, None).unwrap();
        let h0 = widen(&h);
        for k in 0..n * 4 {
            let eps = 1e-6;
            let (mut up, mut dn) = (h0.clone(), h0.clone());
            up[k] += eps;
            dn[k] -= eps;
            let fd = (f(&up) - f(&dn)) / (2.0 * eps);
            assert!((fd - g[k] as f64).abs() < 2e-4 * (1.0 + fd.abs()), "cap {cap:?} element {k}: fd {fd} vs {}", g[k]);
        }
    }
}

#[test]
fn test_loss_head_and_the_lean_head_kernel_are_one_head() {
    // one head: loss::head reads it through the kernel the tape's LeanHead op runs, so on a chunked case (chunk 7 over
    // 45 positions, a ragged last chunk, its softcap on) the terms and the grads are the same bits, not merely close
    use crate::core::Op;
    use crate::cpu::kernels::{self, lean_head_backward, lean_head_forward, Bare, KlCoef};
    use std::rc::Rc;
    let (n, v, chunk) = (45usize, 131usize, 7usize);
    let hd = head(D, v, 13, Some(4.0));
    let s = Seq::new(&hd, 1, n, 17);
    let (h, b, ids) = (&s.h[..n * D], &s.bare[..n * D], &s.ids[1..]);
    let (hs, ws) = ([n, D], [v, D]);
    let op = Op::LeanHead { targets: Rc::from(ids.to_vec()), chunk, cap: Some(4.0) };
    let ins = [(h, &hs[..]), (hd.weight(), &ws[..])];

    // log p: the loss's read and the op's forward
    let terms = head_terms(&hd, h, ids, Some(b), chunk).unwrap();
    let op_lp: Vec<f32> = kernels::forward(&op, &ins, &[n], None);
    assert_eq!(terms.lp.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), op_lp.iter().map(|x| x.to_bits()).collect::<Vec<_>>());

    // entropy and KL: the loss's sums are the kernel's per-position reads, summed in order
    let (mut z, mut zb) = (vec![0.0f32; chunk * v], vec![0.0f32; chunk * v]);
    let read = lean_head_forward(h, &hs, hd.weight(), &ws, ids, chunk, Some(4.0), &mut z, true, Some(Bare { h: b, z: &mut zb }));
    assert_eq!(terms.entropy_sum.to_bits(), read.entropy.iter().sum::<f64>().to_bits());
    assert_eq!(terms.kl_sum.unwrap().to_bits(), read.kl.iter().sum::<f64>().to_bits());

    // grads of sum g * log p on h and on w: the loss's backward and the op's backward
    let g: Vec<f32> = (0..n).map(|i| 0.3 - i as f32 * 0.013).collect();
    let mut dw = vec![0.0f32; v * D];
    let dh = head_backward(&hd, h, ids, None, &g, &vec![0.0; n], chunk, Some(&mut dw)).unwrap();
    let op_g = kernels::backward(&op, &ins, &g, &[true, true], None);
    assert_eq!(Some(dh), op_g[0]);
    assert_eq!(Some(dw), op_g[1]);

    // and with the bare KL live: the loss's backward is the kernel's, bit for bit
    let ck: Vec<f32> = (0..n).map(|i| if i % 5 == 0 { 0.0 } else { 0.02 }).collect();
    let mut dw_loss = vec![0.0f32; v * D];
    let dh_loss = head_backward(&hd, h, ids, Some(b), &g, &ck, chunk, Some(&mut dw_loss)).unwrap();
    let (mut dh_k, mut dw_k) = (vec![0.0f32; n * D], vec![0.0f32; v * D]);
    let kl = KlCoef { coef: &ck, bare: Bare { h: b, z: &mut zb } };
    lean_head_backward(h, &hs, hd.weight(), &ws, ids, chunk, Some(4.0), &g, Some(kl), Some(&mut dh_k), Some(&mut dw_k), &mut z);
    assert_eq!(dh_loss, dh_k);
    assert_eq!(dw_loss, dw_k);
    assert!(dh_loss.iter().any(|&x| x != 0.0));
}

#[test]
fn test_lean_head_makes_no_t_by_v() {
    // the allocator's own witness: the lean head's peak is a chunk, the full head's is [T, V]
    let (hd, h, bare, ids) = big();
    let whole_f32 = T * V * 4;
    let ones = vec![1.0f32; T];
    let (_, lean) = peak_during(|| {
        let t = head_terms(&hd, &h, &ids, Some(&bare), 128).unwrap();
        let g = head_backward(&hd, &h, &ids, Some(&bare), &ones, &ones, 128, None).unwrap();
        (t.lp.len(), g.len())
    });
    assert!(lean < whole_f32 / 3, "lean peak {lean} bytes against a whole [T, V] of {whole_f32}");
    let (h64, b64) = (widen(&h), widen(&bare));
    let (_, full) = peak_during(|| full_head_terms(&hd, &h64, &ids, Some(&b64)).lp.len());
    assert!(full >= T * V * 8, "the witness reads the whole head's [T, V] f64: {full}");
}
