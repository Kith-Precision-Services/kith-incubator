//! The success-only loss (R7a): the weighted-CE test the spec owes "on both sides before the sit" (architecture spec §5):
//! w in [0, 1], a w = 0 row dropped, a negative weight refused, a prompt or help token never in the loss.

use super::fixtures::{head, widen, Seq};
use super::reference::{full_head_terms, reference_success_ce};
use super::success_ce::{plan_success_step, success_ce_step, Admit, SuccessRow};
use super::turn::Turn;
use super::LossError;

const D: usize = 6;
const V: usize = 53;

fn comp_lps(hd: &super::LmHead, s: &Seq) -> Vec<f64> {
    let (a, b) = ((s.ctx - 1) * D, (s.ids.len() - 1) * D);
    full_head_terms(hd, &widen(&s.h[a..b]), &s.ids[s.ctx..], None).lp
}

/// what a step sank: (row, token, dh) per call of the sink
type Sunk = Vec<(usize, usize, Vec<f32>)>;

fn run(hd: &super::LmHead, rows: &[SuccessRow], beta: f32) -> (Result<super::SuccessStats, LossError>, Sunk) {
    let mut sunk = Vec::new();
    let r = success_ce_step(hd, rows, beta, 5, &mut |r, t, dh| sunk.push((r, t, dh)));
    (r, sunk)
}

#[test]
fn success_ce_equals_the_hand_reference() {
    let hd = head(D, V, 1, Some(5.0));
    let seqs = [Seq::new(&hd, 5, 9, 1), Seq::new(&hd, 3, 4, 2), Seq::new(&hd, 8, 12, 3)];
    let ws = [1.0f32, 0.7, 0.5];
    let turns: Vec<[Turn; 1]> = seqs.iter().map(|s| [s.turn()]).collect();
    let rows: Vec<SuccessRow> = turns.iter().zip(ws).map(|(t, w)| SuccessRow { w, turns: t }).collect();
    let (st, _) = run(&hd, &rows, 0.0);
    let hand = reference_success_ce(&seqs.iter().zip(ws).map(|(s, w)| (w as f64, comp_lps(&hd, s))).collect::<Vec<_>>());
    let st = st.unwrap();
    assert!((st.ce - hand).abs() < 1e-5 && (st.loss - hand).abs() < 1e-5, "{} vs {hand}", st.ce);
}

#[test]
fn success_ce_is_one_mean_over_the_weighted_tokens() {
    let hd = head(D, V, 1, Some(5.0));
    let (a, b) = (Seq::new(&hd, 4, 3, 7), Seq::new(&hd, 4, 10, 8));
    let (ta, tb) = ([a.turn()], [b.turn()]);
    let rows = [SuccessRow { w: 1.0, turns: &ta }, SuccessRow { w: 0.5, turns: &tb }];
    let plan = plan_success_step(&rows).unwrap();
    assert_eq!(plan.weighted_tokens, 1.0 * 3.0 + 0.5 * 10.0);
    assert_eq!(plan.tokens, 13);
    let (st, _) = run(&hd, &rows, 0.0);
    let (la, lb) = (comp_lps(&hd, &a), comp_lps(&hd, &b));
    let want = (-la.iter().sum::<f64>() + 0.5 * -lb.iter().sum::<f64>()) / 8.0;
    assert!((st.unwrap().ce - want).abs() < 1e-5);
}

#[test]
fn success_ce_a_w_zero_row_is_dropped_and_never_trained() {
    let hd = head(D, V, 1, Some(5.0));
    let (a, b) = (Seq::new(&hd, 4, 6, 7), Seq::new(&hd, 4, 6, 8));
    let (ta, tb) = ([a.turn()], [b.turn()]);
    let both = [SuccessRow { w: 1.0, turns: &ta }, SuccessRow { w: 0.0, turns: &tb }];
    let (st, sunk) = run(&hd, &both, 0.02);
    let st = st.unwrap();
    assert_eq!(st.plan.admit, vec![Admit::Weighted(1.0), Admit::Dropped]);
    assert_eq!(st.plan.dropped_rows, 1);
    assert!(sunk.iter().all(|(r, _, _)| *r == 0), "the dropped row sank a gradient");
    let alone = [SuccessRow { w: 1.0, turns: &ta }];
    let (st1, sunk1) = run(&hd, &alone, 0.02);
    assert_eq!(st.loss, st1.unwrap().loss);
    assert_eq!(sunk[0].2, sunk1[0].2);
}

#[test]
fn success_ce_a_weight_outside_zero_to_one_is_refused() {
    let hd = head(D, V, 1, Some(5.0));
    let (a, b) = (Seq::new(&hd, 4, 6, 7), Seq::new(&hd, 4, 6, 8));
    let (ta, tb) = ([a.turn()], [b.turn()]);
    for bad in [-0.1f32, -1e-9, 1.0001, 2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let rows = [SuccessRow { w: 1.0, turns: &ta }, SuccessRow { w: bad, turns: &tb }];
        let (r, sunk) = run(&hd, &rows, 0.0);
        assert!(matches!(r, Err(LossError::Weight { row: 1, .. })), "{bad} was not refused: {r:?}");
        assert!(sunk.is_empty(), "a refused step trained the good row");
        assert!(plan_success_step(&rows).is_err());
    }
    // the edges stand: 0 is dropped, 1 is trained
    for ok in [0.0f32, 1e-6, 0.5, 1.0] {
        let rows = [SuccessRow { w: ok, turns: &tb }];
        assert!(run(&hd, &rows, 0.0).0.is_ok());
    }
}

#[test]
fn success_ce_all_rows_dropped_is_a_still_step() {
    let hd = head(D, V, 1, Some(5.0));
    let a = Seq::new(&hd, 4, 6, 7);
    let ta = [a.turn()];
    let (st, sunk) = run(&hd, &[SuccessRow { w: 0.0, turns: &ta }], 0.02);
    let st = st.unwrap();
    assert!(st.plan.still() && st.loss == 0.0 && sunk.is_empty());
    let (st, sunk) = run(&hd, &[], 0.02);
    assert!(st.unwrap().plan.still() && sunk.is_empty());
}

#[test]
fn success_ce_the_prompt_and_the_help_are_never_in_the_loss() {
    // the same completion drawn under a bare context and under a context with help: the context's ids and hidden states
    // are set to NaN and to other values, and the loss and its completion's gradient do not move by one bit
    let hd = head(D, V, 1, Some(5.0));
    let a = Seq::new(&hd, 4, 8, 7);
    let mut b = Seq::new(&hd, 4, 8, 7);
    for i in 0..3 {
        for k in 0..D {
            b.h[i * D + k] = f32::NAN;
            b.bare[i * D + k] = f32::NAN;
        }
        b.ids[i] = u32::MAX;
    }
    // position ctx - 1 is the context's last row: the one row that predicts its first token, so it is the model's to read
    let (ta, tb) = ([a.turn()], [b.turn()]);
    let (sa, ga) = run(&hd, &[SuccessRow { w: 0.8, turns: &ta }], 0.02);
    let (sb, gb) = run(&hd, &[SuccessRow { w: 0.8, turns: &tb }], 0.02);
    assert_eq!(sa.unwrap().loss, sb.unwrap().loss);
    assert_eq!(ga[0].2, gb[0].2);
    let dh = &gb[0].2;
    let ctx_rows = &dh[..(b.ctx - 1) * D];
    assert!(ctx_rows.iter().all(|&x| x == 0.0), "a context row took a gradient");
    assert!(dh[dh.len() - D..].iter().all(|&x| x == 0.0), "the row past its last token took a gradient");
    assert!(dh[(b.ctx - 1) * D..(b.ids.len() - 1) * D].iter().any(|&x| x != 0.0));

    // a longer context (the help prepended) with its completion unchanged: the same completion rows train the same way
    // only when its hidden states are the same, so what is held here is that the help's rows take exactly 0
    let helped = Seq::new(&hd, 11, 8, 9);
    let th = [helped.turn()];
    let (_, gh) = run(&hd, &[SuccessRow { w: 1.0, turns: &th }], 0.0);
    assert!(gh[0].2[..(helped.ctx - 1) * D].iter().all(|&x| x == 0.0));
}

#[test]
fn success_ce_a_turn_that_did_not_end_whole_is_masked_whole() {
    let hd = head(D, V, 1, Some(5.0));
    let (a, b) = (Seq::new(&hd, 4, 6, 7), Seq::new(&hd, 4, 9, 8));
    let ta = [a.turn()];
    let cut = [Turn { whole: false, ..b.turn() }];
    let mixed = [a.turn(), Turn { whole: false, ..b.turn() }];
    let (s_mixed, sunk) = run(&hd, &[SuccessRow { w: 1.0, turns: &mixed }], 0.02);
    let (s_alone, _) = run(&hd, &[SuccessRow { w: 1.0, turns: &ta }], 0.02);
    let s_mixed = s_mixed.unwrap();
    assert_eq!(s_mixed.plan.masked_turns, 1);
    assert_eq!(s_mixed.loss, s_alone.unwrap().loss);
    assert_eq!(sunk.len(), 1);
    let (s_cut, sunk) = run(&hd, &[SuccessRow { w: 1.0, turns: &cut }], 0.02);
    assert!(s_cut.unwrap().plan.still() && sunk.is_empty());
}

#[test]
fn success_ce_a_half_weight_row_teaches_half_as_hard() {
    let hd = head(D, V, 1, Some(5.0));
    let a = Seq::new(&hd, 4, 6, 7);
    let (t1, t2) = ([a.turn()], [a.turn()]);
    let (_, sunk) = run(&hd, &[SuccessRow { w: 1.0, turns: &t1 }, SuccessRow { w: 0.5, turns: &t2 }], 0.0);
    for (x, y) in sunk[0].2.iter().zip(&sunk[1].2) {
        assert!((x - 2.0 * y).abs() <= 1e-6 * (1.0 + x.abs()), "{x} vs 2 * {y}");
    }
}

#[test]
fn success_ce_beta_anchors_to_her_bare_self_per_token() {
    let hd = head(D, V, 1, Some(5.0));
    let a = Seq::new(&hd, 4, 9, 7);
    let ta = [a.turn()];
    let (s0, _) = run(&hd, &[SuccessRow { w: 0.6, turns: &ta }], 0.0);
    let (s1, _) = run(&hd, &[SuccessRow { w: 0.6, turns: &ta }], 0.1);
    let (s0, s1) = (s0.unwrap(), s1.unwrap());
    let (c0, c1) = ((a.ctx - 1) * D, (a.ids.len() - 1) * D);
    let kl = full_head_terms(&hd, &widen(&a.h[c0..c1]), &a.ids[a.ctx..], Some(&widen(&a.bare[c0..c1]))).kl_sum.unwrap();
    assert!((s1.kl_mean - kl / 9.0).abs() < 1e-5 * kl && s1.kl_mean > 0.0);
    assert!((s1.loss - (s0.ce + 0.1 * s1.kl_mean)).abs() < 1e-9);
    // no bare self and beta asked: refused, nothing trained
    let no_bare = [Turn { bare_h: None, ..a.turn() }];
    let (r, sunk) = run(&hd, &[SuccessRow { w: 1.0, turns: &no_bare }], 0.1);
    assert_eq!(r, Err(LossError::BareMissing));
    assert!(sunk.is_empty());
}

#[test]
fn success_ce_gradient_equals_finite_differences_of_the_whole_loss() {
    // the composition (weights, one mean, the anchor, the context slice) differenced against the whole head in f64
    let hd = head(4, 17, 4, Some(3.0));
    let (a, b) = (Seq::new(&hd, 3, 5, 31), Seq::new(&hd, 2, 4, 32));
    let (beta, ws) = (0.05f32, [0.7f32, 0.4]);
    let d = 4;
    let loss = |ha: &[f64], hb: &[f64]| -> f64 {
        let sl = |s: &Seq, h: &[f64]| (h[(s.ctx - 1) * d..(s.ids.len() - 1) * d].to_vec(), widen(&s.bare[(s.ctx - 1) * d..(s.ids.len() - 1) * d]));
        let ((xa, ba), (xb, bb)) = (sl(&a, ha), sl(&b, hb));
        let (ta, tb) = (full_head_terms(&hd, &xa, &a.ids[a.ctx..], Some(&ba)), full_head_terms(&hd, &xb, &b.ids[b.ctx..], Some(&bb)));
        let den = ws[0] as f64 * 5.0 + ws[1] as f64 * 4.0;
        let ce = (ws[0] as f64 * -ta.lp.iter().sum::<f64>() + ws[1] as f64 * -tb.lp.iter().sum::<f64>()) / den;
        ce + beta as f64 * (ta.kl_sum.unwrap() + tb.kl_sum.unwrap()) / 9.0
    };
    let (t1, t2) = ([a.turn()], [b.turn()]);
    let (st, sunk) = run(&hd, &[SuccessRow { w: ws[0], turns: &t1 }, SuccessRow { w: ws[1], turns: &t2 }], beta);
    assert!((st.unwrap().loss - loss(&widen(&a.h), &widen(&b.h))).abs() < 1e-5);
    for (which, s) in [(0usize, &a), (1, &b)] {
        let g = &sunk[which].2;
        for k in 0..s.ids.len() * d {
            let eps = 1e-6;
            let (mut ua, mut da, mut ub, mut db) = (widen(&a.h), widen(&a.h), widen(&b.h), widen(&b.h));
            if which == 0 {
                ua[k] += eps;
                da[k] -= eps;
            } else {
                ub[k] += eps;
                db[k] -= eps;
            }
            let fd = (loss(&ua, &ub) - loss(&da, &db)) / (2.0 * eps);
            assert!((fd - g[k] as f64).abs() < 2e-5 * (1.0 + fd.abs()), "segment {which} element {k}: fd {fd} vs {}", g[k]);
        }
    }
}

#[test]
fn success_ce_a_token_past_her_vocabulary_is_refused_before_anything_trains() {
    let hd = head(D, V, 1, Some(5.0));
    let (a, mut b) = (Seq::new(&hd, 4, 6, 7), Seq::new(&hd, 4, 6, 8));
    *b.ids.last_mut().unwrap() = V as u32;
    let (ta, tb) = ([a.turn()], [b.turn()]);
    let (r, sunk) = run(&hd, &[SuccessRow { w: 1.0, turns: &ta }, SuccessRow { w: 1.0, turns: &tb }], 0.0);
    assert_eq!(r, Err(LossError::Id { id: V as u32, vocab: V }));
    assert!(sunk.is_empty());
}
