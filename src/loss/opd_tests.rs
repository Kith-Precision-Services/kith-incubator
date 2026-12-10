//! The on-policy door's loss (R9), clamped at zero (ruled (c)). The first five are the Python door's own tests, named for
//! them (architecture spec §5), in their clamped variants; `clamped_opd_never_pushes_down` holds the ruling.

use super::fixtures::{head, widen, Rng, Seq};
use super::head::{head_backward, head_terms, LmHead};
use super::opd::{clamped_advantage, opd_sampled_step, segment_advantage, OpdTurn, Teacher};
use super::reference::{full_head_terms, reference_sampled};
use super::turn::Turn;

const D: usize = 6;
const V: usize = 53;

fn teacher(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n).map(|_| -r.unit() * 4.0).collect()
}

fn comp(s: &Seq) -> (Vec<f32>, Vec<f32>, &[u32]) {
    let (a, b) = ((s.ctx - 1) * D, (s.ids.len() - 1) * D);
    (s.h[a..b].to_vec(), s.bare[a..b].to_vec(), &s.ids[s.ctx..])
}

fn step(hd: &LmHead, turns: &[OpdTurn], beta: f32) -> (super::OpdStats, Vec<(usize, Vec<f32>)>) {
    let mut sunk = Vec::new();
    let st = opd_sampled_step(hd, turns, beta, 4, &mut |i, dh| sunk.push((i, dh))).unwrap();
    (st, sunk)
}

#[test]
fn test_sampled_loss_equals_hand_reference() {
    // the clamped variant: -(sum max(lp_t - lp_s, 0) * lp_s) / N over the masked tokens, one position at a time
    let hd = head(D, V, 3, Some(6.0));
    let s = Seq::new(&hd, 3, 17, 4);
    let lt = teacher(17, 5);
    let mut r = Rng(6);
    let mask: Vec<bool> = (0..17).map(|_| r.unit() > 0.3).collect();
    let t = [OpdTurn { turn: s.turn(), teacher: Teacher::Tokens(&lt), mask: Some(&mask) }];
    let (st, _) = step(&hd, &t, 0.0);
    let (h, _, ids) = comp(&s);
    let lp_s = head_terms(&hd, &h, ids, None, 4).unwrap().lp;
    let hand = reference_sampled(&widen(&lp_s), &widen(&lt), &mask);
    assert!((st.distill - hand).abs() < 1e-6, "{} vs {hand}", st.distill);
    assert_eq!(st.scored, mask.iter().filter(|&&m| m).count());
    // and by plain arithmetic: advantages [0.5, 0, 0], N = 3
    assert_eq!(clamped_advantage(-0.5, -1.0), 0.5);
    assert_eq!(clamped_advantage(-3.0, -2.0), 0.0);
    assert!((reference_sampled(&[-1.0, -2.0, -0.5], &[-0.5, -3.0, -0.5], &[true; 3]) - 0.5 / 3.0).abs() < 1e-12);
}

#[test]
fn test_sampled_gradient_is_the_clamped_reverse_kl_policy_gradient() {
    // an identity head makes hidden states the logits: the gradient on the sampled token's row is -adv * (onehot - p) / N
    let n = 5;
    let mut w = vec![0.0f32; 11 * 11];
    (0..11).for_each(|i| w[i * 11 + i] = 1.0);
    let hd = LmHead::new(11, 11, w, None).unwrap();
    let mut r = Rng(9);
    let ids: Vec<u32> = (0..n).map(|_| r.below(11)).collect();
    let all: Vec<u32> = std::iter::once(0).chain(ids.iter().cloned()).collect();
    let h: Vec<f32> = (0..(n + 1) * 11).map(|_| r.sym(2.0)).collect();
    let lt = teacher(n, 10);
    let turn = Turn { ids: &all, ctx_len: 1, h: &h, bare_h: None, whole: true };
    let (st, sunk) = step(&hd, &[OpdTurn { turn, teacher: Teacher::Tokens(&lt), mask: None }], 0.0);
    let lp = head_terms(&hd, &h[..n * 11], &ids, None, 2).unwrap().lp;
    for i in 0..n {
        let adv = clamped_advantage(lt[i], lp[i]) as f64;
        let z = &h[i * 11..(i + 1) * 11];
        let lse = z.iter().map(|&x| (x as f64).exp()).sum::<f64>().ln();
        for (j, &zj) in z.iter().enumerate() {
            let p = (zj as f64 - lse).exp();
            let want = -adv / n as f64 * ((j as u32 == ids[i]) as u8 as f64 - p);
            assert!((sunk[0].1[i * 11 + j] as f64 - want).abs() < 1e-6, "row {i} col {j}");
        }
    }
    assert!(st.lifted <= n);
}

#[test]
fn test_bare_kl_zero_on_her_bare_self_and_positive_off_it() {
    let hd = head(D, V, 3, Some(6.0));
    let s = Seq::new(&hd, 2, 6, 4);
    let (h, bare, ids) = comp(&s);
    let on_self = head_terms(&hd, &h, ids, Some(&h), 4).unwrap();
    assert!(on_self.kl_sum.unwrap() < 1e-9);
    assert!(head_terms(&hd, &h, ids, Some(&bare), 4).unwrap().kl_sum.unwrap() > 0.0);
}

#[test]
fn test_loss_on_a_fixed_rollout_equals_the_reference() {
    // the whole step on a fixed turn, against the whole-vocabulary f64 head read position by position
    let hd = head(D, V, 12, Some(6.0));
    let s = Seq::new(&hd, 5, 7, 13);
    let lt = teacher(7, 14);
    let beta = 0.02f32;
    let (st, _) = step(&hd, &[OpdTurn { turn: s.turn(), teacher: Teacher::Tokens(&lt), mask: None }], beta);
    let (h, bare, ids) = comp(&s);
    let full = full_head_terms(&hd, &widen(&h), ids, Some(&widen(&bare)));
    let hand = reference_sampled(&full.lp, &widen(&lt), &[true; 7]);
    assert!((st.distill - hand).abs() < 1e-5, "{} vs {hand}", st.distill);
    assert!((st.loss - (hand + beta as f64 * full.kl_sum.unwrap() / 7.0)).abs() < 1e-5);
}

#[test]
fn test_the_prompt_is_never_in_the_loss() {
    let hd = head(D, V, 3, Some(6.0));
    let a = Seq::new(&hd, 5, 9, 4);
    let mut b = Seq::new(&hd, 5, 9, 4);
    for i in 0..4 {
        b.ids[i] = u32::MAX;
        for k in 0..D {
            b.h[i * D + k] = f32::NAN;
            b.bare[i * D + k] = f32::NAN;
        }
    }
    let lt = teacher(9, 5);
    let ta = [OpdTurn { turn: a.turn(), teacher: Teacher::Tokens(&lt), mask: None }];
    let tb = [OpdTurn { turn: b.turn(), teacher: Teacher::Tokens(&lt), mask: None }];
    let ((sa, ga), (sb, gb)) = (step(&hd, &ta, 0.02), step(&hd, &tb, 0.02));
    assert_eq!(sa, sb);
    assert_eq!(ga[0].1, gb[0].1);
    assert!(gb[0].1[..4 * D].iter().all(|&x| x == 0.0));
    // a teacher whose every score is the model's (adv 0) and no anchor leaves nothing at all, whatever the prompt holds
    let lp = head_terms(&hd, &comp(&b).0, &b.ids[5..], None, 4).unwrap().lp;
    let tied = OpdTurn { turn: b.turn(), teacher: Teacher::Tokens(&lp), mask: None };
    let (st, g) = step(&hd, &[tied], 0.0);
    assert!(st.distill == 0.0 && g[0].1.iter().all(|&x| x == 0.0));
}

#[test]
fn test_segments_carry_the_clamped_log_ratio_on_every_token() {
    let lp_s = [-1.0f32, -2.0, -0.5, -1.5, -0.2];
    // segment 0 = tokens 0,1 (its -3.0 against the teacher's -2.0: lifts 1.0); segment 1 = token 3 (teacher worse: 0)
    let adv = segment_advantage(&lp_s, &[(vec![0, 1], -2.0), (vec![3], -2.5)]);
    assert_eq!(adv, vec![1.0, 1.0, 0.0, 0.0, 0.0]);
}

mod clamped_opd_never_pushes_down {
    use super::*;

    #[test]
    fn clamped_opd_never_pushes_down() {
        // across many draws: the gradient never lowers a token it wrote. On an identity head the hidden state IS the
        // logit row, so a descent step z - eta * dh moves its sampled token's log p up or not at all, at every position.
        let n = 12;
        let mut w = vec![0.0f32; 23 * 23];
        (0..23).for_each(|i| w[i * 23 + i] = 1.0);
        let hd = LmHead::new(23, 23, w, None).unwrap();
        for seed in 0..40u64 {
            let mut r = Rng(seed);
            let ids: Vec<u32> = (0..n).map(|_| r.below(23)).collect();
            let all: Vec<u32> = std::iter::once(0).chain(ids.iter().cloned()).collect();
            let h: Vec<f32> = (0..(n + 1) * 23).map(|_| r.sym(2.5)).collect();
            let lt: Vec<f32> = (0..n).map(|_| -r.unit() * 6.0).collect();
            let turn = Turn { ids: &all, ctx_len: 1, h: &h, bare_h: None, whole: true };
            let (_, sunk) = step(&hd, &[OpdTurn { turn, teacher: Teacher::Tokens(&lt), mask: None }], 0.0);
            let dh = &sunk[0].1;
            let before = head_terms(&hd, &h[..n * 23], &ids, None, 5).unwrap().lp;
            let eta = 0.5f32;
            let moved: Vec<f32> = h[..n * 23].iter().zip(&dh[..n * 23]).map(|(x, g)| x - eta * g * n as f32).collect();
            let after = head_terms(&hd, &moved, &ids, None, 5).unwrap().lp;
            for i in 0..n {
                let g_tok = dh[i * 23 + ids[i] as usize];
                assert!(g_tok <= 0.0, "seed {seed} position {i}: the loss rises with its token's logit ({g_tok})");
                assert!(after[i] >= before[i] - 1e-6, "seed {seed} position {i}: log p fell {} -> {}", before[i], after[i]);
                if clamped_advantage(lt[i], before[i]) == 0.0 {
                    assert!(dh[i * 23..(i + 1) * 23].iter().all(|&x| x == 0.0), "a token the teacher likes less took a gradient");
                }
            }
        }
    }

    #[test]
    fn clamped_opd_never_pushes_down_when_the_teacher_is_worse_everywhere() {
        // every teacher score below the model's: the distill term is exactly nothing, and the only gradient left is the anchor's
        let hd = head(D, V, 3, Some(6.0));
        let s = Seq::new(&hd, 3, 10, 4);
        let (h, bare, ids) = comp(&s);
        let lp = head_terms(&hd, &h, ids, None, 4).unwrap().lp;
        let worse: Vec<f32> = lp.iter().map(|&x| x - 0.5).collect();
        let t = [OpdTurn { turn: s.turn(), teacher: Teacher::Tokens(&worse), mask: None }];
        let (st, sunk) = step(&hd, &t, 0.0);
        assert_eq!((st.distill, st.lifted, st.adv_mean), (0.0, 0, 0.0));
        assert!(sunk[0].1.iter().all(|&x| x == 0.0));
        let (st, sunk) = step(&hd, &t, 0.05);
        assert_eq!(st.distill, 0.0);
        let anchor = head_backward(&hd, &h, ids, Some(&bare), &[0.0; 10], &[0.05 / 10.0; 10], 4, None).unwrap();
        assert_eq!(&sunk[0].1[(s.ctx - 1) * D..(s.ids.len() - 1) * D], &anchor[..]);
    }

    #[test]
    fn clamped_opd_never_pushes_down_an_advantage_below_zero_for_any_scores() {
        let mut r = Rng(77);
        for _ in 0..10_000 {
            let (t, s) = (-r.unit() * 30.0, -r.unit() * 30.0);
            assert!(clamped_advantage(t, s) >= 0.0);
        }
        assert_eq!(clamped_advantage(-2.0, -1.0), 0.0);
        let adv = segment_advantage(&[-1.0, -1.0, -1.0], &[(vec![0, 1], -9.0), (vec![2], 4.0)]);
        assert!(adv.iter().all(|&a| a >= 0.0));
    }
}
