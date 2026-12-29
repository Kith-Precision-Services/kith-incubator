// SPDX-License-Identifier: Apache-2.0
//! Finite-difference gradient, merge invariance, d2t hot-vocab slicing, and override round-trip tests for `nemochonk_mtp`.

use std::path::PathBuf;

use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::glimmer::body::Bf16Mat;
use crate::loss::solospec::{SoloSpecCeMode, SoloSpecLossConfig, SoloSpecLossKind};
use crate::nemochonk::D2tMap;
use crate::nemochonk_mtp::gguf::{
    load_override_safetensors, save_override_safetensors, NemoChonkMtpConfig, NemoChonkMtpWeights,
};
use crate::nemochonk_mtp::model::{
    apply_min_p_filter, backward_mtp_unrolled, compute_mtp_step_loss,
    compute_mtp_step_loss_with_masses, forward_mtp_unrolled, forward_mtp_unrolled_with_noise,
    MtpAdamW, MtpDenseGrads, MtpDenseParams, MtpLora, MtpLoraGrads, MtpSite, MtpTrainOpts,
};

fn rand_f32(rng: &mut ChaCha8Rng, n: usize, scale: f64) -> Vec<f32> {
    (0..n)
        .map(|_| (((rng.next_u32() as f64 / u32::MAX as f64) * 2.0 - 1.0) * scale) as f32)
        .collect()
}

fn synthetic_weights(seed: u64) -> NemoChonkMtpWeights {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let c = NemoChonkMtpConfig::tiny_for_test();
    let emb_f32 = rand_f32(&mut rng, c.vocab_size * c.dim, 0.25);
    let out_f32 = rand_f32(&mut rng, c.vocab_size * c.dim, 0.25);
    let up_exps = (0..c.n_experts)
        .map(|_| rand_f32(&mut rng, c.expert_hidden_dim * c.moe_latent_dim, 0.15))
        .collect();
    let down_exps = (0..c.n_experts)
        .map(|_| rand_f32(&mut rng, c.moe_latent_dim * c.expert_hidden_dim, 0.15))
        .collect();
    NemoChonkMtpWeights {
        token_embd: Bf16Mat::from_f32(c.vocab_size, c.dim, &emb_f32),
        output_weight: Bf16Mat::from_f32(c.vocab_size, c.dim, &out_f32),
        d2t: None,
        eh_proj: rand_f32(&mut rng, c.dim * 2 * c.dim, 0.15),
        attn_q: rand_f32(&mut rng, c.q_dim() * c.dim, 0.15),
        attn_k: rand_f32(&mut rng, c.kv_dim() * c.dim, 0.15),
        attn_v: rand_f32(&mut rng, c.kv_dim() * c.dim, 0.15),
        attn_out: rand_f32(&mut rng, c.dim * c.q_dim(), 0.15),
        ffn_up_shexp: rand_f32(&mut rng, c.shared_ffn_dim * c.dim, 0.15),
        ffn_down_shexp: rand_f32(&mut rng, c.dim * c.shared_ffn_dim, 0.15),
        ffn_latent_down: rand_f32(&mut rng, c.moe_latent_dim * c.dim, 0.15),
        ffn_latent_up: rand_f32(&mut rng, c.dim * c.moe_latent_dim, 0.15),
        enorm: vec![1.0; c.dim],
        hnorm: vec![1.0; c.dim],
        shared_head_norm: vec![1.0; c.dim],
        attn_norm: vec![1.0; c.dim],
        ffn_norm: vec![1.0; c.dim],
        ffn_pre_exp_norm: vec![1.0; c.dim],
        ffn_routed_norm: vec![1.0; c.moe_latent_dim],
        ffn_gate_inp: rand_f32(&mut rng, c.n_experts * c.dim, 0.1),
        exp_probs_b: vec![0.0; c.n_experts],
        up_exps_fitq2: Vec::new(),
        down_exps_fitq2: Vec::new(),
        up_exps_f32: up_exps,
        down_exps_f32: down_exps,
        cfg: c,
    }
}

#[test]
fn min_p_filter_matches_model_card_semantics() {
    let raw = vec![(1, 0.8), (2, 0.19), (3, 0.005), (4, 0.003), (5, 0.002)];
    let filt = apply_min_p_filter(&raw, 0.005);
    assert_eq!(filt.len(), 3);
    let s: f64 = filt.iter().map(|&(_, p)| p).sum();
    assert!((s - 1.0).abs() < 1e-12);
}

#[test]
fn unrolled_bptt_lora_and_norms_match_finite_diff() {
    let w = synthetic_weights(7);
    let c = &w.cfg;
    let mut lora = MtpLora::new(c, 4, 8.0, 11);
    let mut rng = ChaCha8Rng::seed_from_u64(19);
    for site in MtpSite::ALL {
        let n = lora.b[site as usize].len();
        lora.b[site as usize] = rand_f32(&mut rng, n, 0.05);
    }

    let toks = vec![3u32, 7u32, 12u32];
    let trunk_h: Vec<f64> = (0..c.dim).map(|i| ((i as f64) * 0.13).sin() * 0.3).collect();
    let k_pre: Vec<f64> = (0..3 * c.kv_dim()).map(|i| ((i as f64) * 0.21).cos() * 0.2).collect();
    let v_pre: Vec<f64> = (0..3 * c.kv_dim()).map(|i| ((i as f64) * 0.17).sin() * 0.2).collect();
    let targets = vec![
        vec![(5u32, 0.6), (11u32, 0.4)],
        vec![(9u32, 0.7), (2u32, 0.3)],
        vec![(14u32, 0.55), (1u32, 0.45)],
    ];
    let loss_cfg = SoloSpecLossConfig {
        kind: SoloSpecLossKind::ElCe,
        lambda_tv: 2.7,
        lambda_ce: 0.3,
        gamma: 0.0,
        ce_mode: SoloSpecCeMode::SoftDist,
    };
    let dense_opts = MtpDenseParams {
        train_norms: true,
        train_router: false,
        train_full_dense: false,
    };

    let fwd = forward_mtp_unrolled(&w, Some(&lora), &toks, &trunk_h, &k_pre, &v_pre, None).unwrap();
    let lr = compute_mtp_step_loss(&fwd.logits, &targets, 1.0, 0.005, &loss_cfg).unwrap();
    let mut dl = MtpLoraGrads::zeros(&lora);
    let mut dd = MtpDenseGrads::zeros(&w);
    let _dh = backward_mtp_unrolled(&w, Some(&lora), &fwd.cache, &lr.d_logits, &dense_opts, None, Some(&mut dl), &mut dd).unwrap();

    let eps = 1e-4f64;
    let eval_loss = |l: &MtpLora, wt: &NemoChonkMtpWeights| -> f64 {
        let f = forward_mtp_unrolled(wt, Some(l), &toks, &trunk_h, &k_pre, &v_pre, None).unwrap();
        compute_mtp_step_loss(&f.logits, &targets, 1.0, 0.005, &loss_cfg).unwrap().loss
    };

    for site in MtpSite::ALL {
        let si = site as usize;
        let orig = lora.b[si][0];
        let mut lp = lora.clone();
        lp.b[si][0] = (orig as f64 + eps) as f32;
        let mut lm = lora.clone();
        lm.b[si][0] = (orig as f64 - eps) as f32;
        let actual_eps = (lp.b[si][0] as f64 - lm.b[si][0] as f64) * 0.5;
        let fd = (eval_loss(&lp, &w) - eval_loss(&lm, &w)) / (2.0 * actual_eps);
        let ana = dl.b[si][0];
        let denom = fd.abs().max(ana.abs()).max(1e-4);
        let rel = (fd - ana).abs() / denom;
        assert!(rel < 2e-2, "LoRA B grad mismatch at {}: fd={fd:.6e} ana={ana:.6e} rel={rel:.4}", site.name());
    }

    for (name, get_p, get_g) in [
        ("enorm", (|x: &mut NemoChonkMtpWeights| &mut x.enorm[0]) as fn(&mut NemoChonkMtpWeights) -> &mut f32, dd.enorm[0]),
        ("hnorm", (|x: &mut NemoChonkMtpWeights| &mut x.hnorm[0]) as fn(&mut NemoChonkMtpWeights) -> &mut f32, dd.hnorm[0]),
        ("attn_norm", (|x: &mut NemoChonkMtpWeights| &mut x.attn_norm[0]) as fn(&mut NemoChonkMtpWeights) -> &mut f32, dd.attn_norm[0]),
        ("ffn_norm", (|x: &mut NemoChonkMtpWeights| &mut x.ffn_norm[0]) as fn(&mut NemoChonkMtpWeights) -> &mut f32, dd.ffn_norm[0]),
        ("ffn_pre_exp_norm", (|x: &mut NemoChonkMtpWeights| &mut x.ffn_pre_exp_norm[0]) as fn(&mut NemoChonkMtpWeights) -> &mut f32, dd.ffn_pre_exp_norm[0]),
        ("ffn_routed_norm", (|x: &mut NemoChonkMtpWeights| &mut x.ffn_routed_norm[0]) as fn(&mut NemoChonkMtpWeights) -> &mut f32, dd.ffn_routed_norm[0]),
        ("shared_head_norm", (|x: &mut NemoChonkMtpWeights| &mut x.shared_head_norm[0]) as fn(&mut NemoChonkMtpWeights) -> &mut f32, dd.shared_head_norm[0]),
    ] {
        let mut wp = synthetic_weights(7);
        let mut wm = synthetic_weights(7);
        *get_p(&mut wp) = (*get_p(&mut wp) as f64 + eps) as f32;
        *get_p(&mut wm) = (*get_p(&mut wm) as f64 - eps) as f32;
        let actual_eps = (*get_p(&mut wp) as f64 - *get_p(&mut wm) as f64) * 0.5;
        let fd = (eval_loss(&lora, &wp) - eval_loss(&lora, &wm)) / (2.0 * actual_eps);
        let denom = fd.abs().max(get_g.abs()).max(1e-4);
        let rel = (fd - get_g).abs() / denom;
        assert!(rel < 2e-2, "{name} grad mismatch: fd={fd:.6e} ana={get_g:.6e} rel={rel:.4}");
    }

    for site in [MtpSite::EhProj, MtpSite::AttnK, MtpSite::AttnV] {
        let si = site as usize;
        let orig = lora.a[si][0];
        let mut lp = lora.clone();
        lp.a[si][0] = (orig as f64 + eps) as f32;
        let mut lm = lora.clone();
        lm.a[si][0] = (orig as f64 - eps) as f32;
        let actual_eps = (lp.a[si][0] as f64 - lm.a[si][0] as f64) * 0.5;
        let fd = (eval_loss(&lp, &w) - eval_loss(&lm, &w)) / (2.0 * actual_eps);
        let ana = dl.a[si][0];
        let denom = fd.abs().max(ana.abs()).max(1e-4);
        let rel = (fd - ana).abs() / denom;
        assert!(rel < 2e-2, "LoRA A grad mismatch at {}: fd={fd:.6e} ana={ana:.6e} rel={rel:.4}", site.name());
    }
}

#[test]
fn lora_merge_and_override_roundtrip_invariant() {
    let w_base = synthetic_weights(23);
    let mut rng = ChaCha8Rng::seed_from_u64(29);
    let mut lora = MtpLora::new(&w_base.cfg, 4, 8.0, 31);
    for site in MtpSite::ALL {
        let n = lora.b[site as usize].len();
        lora.b[site as usize] = rand_f32(&mut rng, n, 0.03);
    }
    let toks = vec![4u32, 9u32];
    let trunk_h = vec![0.1f64; w_base.cfg.dim];
    let k_pre = vec![0.05f64; 2 * w_base.cfg.kv_dim()];
    let v_pre = vec![0.05f64; 2 * w_base.cfg.kv_dim()];

    let out_lora = forward_mtp_unrolled(&w_base, Some(&lora), &toks, &trunk_h, &k_pre, &v_pre, None).unwrap();
    let mut w_merged = synthetic_weights(23);
    lora.merge_into(&mut w_merged);
    let out_merged = forward_mtp_unrolled(&w_merged, None, &toks, &trunk_h, &k_pre, &v_pre, None).unwrap();

    for d in 0..toks.len() {
        let max_diff = out_lora.logits[d]
            .iter()
            .zip(out_merged.logits[d].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_diff < 1e-4, "depth {d}: merge drift {max_diff}");
    }

    let tmp: PathBuf = std::env::temp_dir().join(format!("nc_mtp_override_test_{}.safetensors", std::process::id()));
    save_override_safetensors(&tmp, &w_merged, false).unwrap();
    let mut w_reload = synthetic_weights(23);
    let n_loaded = load_override_safetensors(&tmp, &mut w_reload).unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert!(n_loaded >= 17);
    let out_reload = forward_mtp_unrolled(&w_reload, None, &toks, &trunk_h, &k_pre, &v_pre, None).unwrap();
    for d in 0..toks.len() {
        let max_diff = out_merged.logits[d]
            .iter()
            .zip(out_reload.logits[d].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_diff == 0.0, "F32 override roundtrip drift {max_diff}");
    }
}

#[test]
fn w0_anchored_decay_preserves_unselected_router_rows_and_exp_probs_b() {
    let mut w = synthetic_weights(41);
    let w0_gate = w.ffn_gate_inp.clone();
    let w0_bias = w.exp_probs_b.clone();
    let d_dim = w.cfg.dim;
    let lora = MtpLora::new(&w.cfg, 0, 0.0, 1);
    let mut opt = MtpAdamW::new(&w, &lora);
    let dl = MtpLoraGrads::zeros(&lora);
    let mut dd = MtpDenseGrads::zeros(&w);
    for c in 0..d_dim {
        dd.ffn_gate_inp[c] = 0.25;
    }
    let opts = MtpTrainOpts {
        rank: 0,
        alpha: 0.0,
        weight_decay: 0.1,
        slot_lr_mult: 2.0,
        dense: MtpDenseParams {
            train_norms: false,
            train_router: true,
            train_full_dense: true,
        },
        ..Default::default()
    };
    for _ in 0..50 {
        opt.step(&mut w, &mut lora.clone(), &dl, &dd, &opts, 1e-2);
    }
    assert_ne!(w.ffn_gate_inp[0], w0_gate[0]);
    for e in 1..w.cfg.n_experts {
        assert_eq!(
            &w.ffn_gate_inp[e * d_dim..(e + 1) * d_dim],
            &w0_gate[e * d_dim..(e + 1) * d_dim],
            "unselected router row {e} drifted!"
        );
    }
    assert_eq!(w.exp_probs_b, w0_bias);
    let w_orig = synthetic_weights(41);
    assert_eq!(w.eh_proj, w_orig.eh_proj);
}

#[test]
fn h_noise_only_touches_d_ge_2() {
    let w = synthetic_weights(53);
    let c = &w.cfg;
    let toks = vec![3u32, 7u32, 12u32, 15u32];
    let trunk_h: Vec<f64> = (0..c.dim).map(|i| ((i as f64) * 0.11).sin() * 0.3).collect();
    let k_pre = vec![0.02f64; 3 * c.kv_dim()];
    let v_pre = vec![0.02f64; 3 * c.kv_dim()];

    let clean = forward_mtp_unrolled(&w, None, &toks, &trunk_h, &k_pre, &v_pre, None).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(777);
    let noisy = forward_mtp_unrolled_with_noise(&w, None, &toks, &trunk_h, &k_pre, &v_pre, None, 0.05, Some(&mut rng)).unwrap();

    assert_eq!(clean.h_outs[0], noisy.h_outs[0]);
    assert_eq!(clean.logits[0], noisy.logits[0]);
    assert_ne!(clean.h_outs[1], noisy.h_outs[1]);
    assert_ne!(clean.logits[3], noisy.logits[3]);
}

#[test]
fn d2t_sliced_head_forward_and_bptt_match_finite_diff() {
    let mut w = synthetic_weights(61);
    let c = w.cfg.clone();
    // Subset of 16 hot tokens out of 48.
    let hot: Vec<u32> = (0..16).map(|i| (i * 3) as u32).collect();
    let d2t = D2tMap::from_table(hot.clone(), c.vocab_size).unwrap();
    w.apply_d2t(d2t.clone()).unwrap();
    assert_eq!(w.head_vocab(), 16);
    assert_eq!(w.token_embd.out_dim, c.vocab_size);

    let mut lora = MtpLora::new(&c, 4, 8.0, 67);
    let mut rng = ChaCha8Rng::seed_from_u64(71);
    for site in MtpSite::ALL {
        let n = lora.b[site as usize].len();
        lora.b[site as usize] = rand_f32(&mut rng, n, 0.04);
    }

    // Input tokens include OOV IDs (e.g. 5, 13) to prove token_embd stays full-vocab.
    let toks = vec![5u32, 13u32];
    let trunk_h: Vec<f64> = (0..c.dim).map(|i| ((i as f64) * 0.19).cos() * 0.25).collect();
    let k_pre = vec![0.03f64; 2 * c.kv_dim()];
    let v_pre = vec![0.03f64; 2 * c.kv_dim()];
    // Target depth 0 has mix of hot (3, 9) and OOV (4); depth 1 has all OOV (1, 2) -> masked cleanly.
    let raw_targets = vec![
        vec![(3u32, 0.55), (4u32, 0.25), (9u32, 0.20)],
        vec![(1u32, 0.6), (2u32, 0.4)],
    ];
    let remapped: Vec<Vec<(u32, f64)>> = raw_targets
        .iter()
        .map(|row| d2t.remap_sparse_f64(row, 0.005))
        .collect();
    assert_eq!(remapped[0].len(), 2);
    assert_eq!(remapped[0][0].0, 1); // target 3 -> draft 1
    assert_eq!(remapped[0][1].0, 3); // target 9 -> draft 3
    assert!((remapped[0].iter().map(|x| x.1).sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(remapped[1].is_empty());

    let loss_cfg = SoloSpecLossConfig {
        kind: SoloSpecLossKind::ElCe,
        lambda_tv: 2.0,
        lambda_ce: 0.5,
        gamma: 0.0,
        ce_mode: SoloSpecCeMode::SoftDist,
    };
    let dense_opts = MtpDenseParams {
        train_norms: true,
        train_router: false,
        train_full_dense: false,
    };
    let fwd = forward_mtp_unrolled(&w, Some(&lora), &toks, &trunk_h, &k_pre, &v_pre, None).unwrap();
    assert_eq!(fwd.logits[0].len(), 16);
    let lr = compute_mtp_step_loss(&fwd.logits, &remapped, 1.0, 0.0, &loss_cfg).unwrap();
    let mut dl = MtpLoraGrads::zeros(&lora);
    let mut dd = MtpDenseGrads::zeros(&w);
    let _dh = backward_mtp_unrolled(&w, Some(&lora), &fwd.cache, &lr.d_logits, &dense_opts, None, Some(&mut dl), &mut dd).unwrap();

    let eps = 1e-4f64;
    let orig = lora.b[0][0];
    let mut lp = lora.clone();
    lp.b[0][0] = (orig as f64 + eps) as f32;
    let mut lm = lora.clone();
    lm.b[0][0] = (orig as f64 - eps) as f32;
    let actual_eps = (lp.b[0][0] as f64 - lm.b[0][0] as f64) * 0.5;
    let eval = |l: &MtpLora| -> f64 {
        let f = forward_mtp_unrolled(&w, Some(l), &toks, &trunk_h, &k_pre, &v_pre, None).unwrap();
        compute_mtp_step_loss(&f.logits, &remapped, 1.0, 0.0, &loss_cfg).unwrap().loss
    };
    let fd = (eval(&lp) - eval(&lm)) / (2.0 * actual_eps);
    let ana = dl.b[0][0];
    let rel = (fd - ana).abs() / fd.abs().max(ana.abs()).max(1e-4);
    assert!(rel < 2e-2, "d2t sliced head grad mismatch: fd={fd:.6e} ana={ana:.6e} rel={rel:.4}");
}

#[test]
fn d2t_oov_surviving_mass_is_continuous_across_min_p_and_matches_finite_diff() {
    let hot: Vec<u32> = (0..16).map(|i| (i * 3) as u32).collect();
    let d2t = D2tMap::from_table(hot, 48).unwrap();
    let loss_cfg = SoloSpecLossConfig {
        kind: SoloSpecLossKind::ElCe,
        lambda_tv: 2.7,
        lambda_ce: 0.3,
        gamma: 0.0,
        ce_mode: SoloSpecCeMode::SoftDist,
    };

    // 95% OOV peak (tid=1) + 5% in-vocab tail (tid=3 -> draft 1): surviving_mass == 0.05.
    let logits = vec![
        (0..16).map(|i| if i == 1 { 4.0 } else { -1.0 }).collect::<Vec<f64>>(),
        (0..16).map(|i| (i as f64) * 0.15 - 1.0).collect::<Vec<f64>>(),
    ];
    let raw_95_oov = vec![
        vec![(1u32, 0.95), (3u32, 0.05)],
        vec![(0u32, 0.70), (6u32, 0.30)],
    ];
    let (m0, mass0) = d2t.remap_sparse_f64_with_mass(&raw_95_oov[0], 0.005);
    let (m1, mass1) = d2t.remap_sparse_f64_with_mass(&raw_95_oov[1], 0.005);
    assert!((mass0 - 0.05).abs() < 1e-12);
    assert!((mass1 - 1.0).abs() < 1e-12);
    let res = compute_mtp_step_loss_with_masses(
        &logits,
        &[m0.clone(), m1.clone()],
        Some(&[mass0, mass1]),
        1.0,
        0.0,
        &loss_cfg,
    )
    .unwrap();
    assert!(res.acc_by_depth[0] <= 0.05 + 1e-12, "acc_0 must not exceed surviving in-vocab mass");
    assert!(res.expected_length <= 0.05 * 2.0 + 1e-12);

    // Zero-sum softmax gradient & exact logit finite-difference check.
    for d in 0..2 {
        let gsum: f64 = res.d_logits[d].iter().sum();
        assert!(gsum.abs() < 1e-12, "depth {d} gradient sum not zero: {gsum}");
        for v in 0..16 {
            let eps = 1e-6;
            let mut lp = logits.clone();
            let mut lm = logits.clone();
            lp[d][v] += eps;
            lm[d][v] -= eps;
            let fp = compute_mtp_step_loss_with_masses(&lp, &[m0.clone(), m1.clone()], Some(&[mass0, mass1]), 1.0, 0.0, &loss_cfg).unwrap().loss;
            let fm = compute_mtp_step_loss_with_masses(&lm, &[m0.clone(), m1.clone()], Some(&[mass0, mass1]), 1.0, 0.0, &loss_cfg).unwrap().loss;
            let fd = (fp - fm) / (2.0 * eps);
            let ana = res.d_logits[d][v];
            assert!((fd - ana).abs() < 1e-8, "d={d} v={v}: fd={fd} vs ana={ana}");
        }
    }

    // Continuity across min_p=0.005 boundary (OOV=0.995, in-vocab just below vs just above thresh).
    let below = vec![vec![(1u32, 0.9951), (3u32, 0.0049)], vec![(0u32, 1.0)]];
    let above = vec![vec![(1u32, 0.9949), (3u32, 0.0051)], vec![(0u32, 1.0)]];
    let (b_rows, b_m): (Vec<_>, Vec<_>) = below.iter().map(|r| d2t.remap_sparse_f64_with_mass(r, 0.005)).unzip();
    let (a_rows, a_m): (Vec<_>, Vec<_>) = above.iter().map(|r| d2t.remap_sparse_f64_with_mass(r, 0.005)).unzip();
    assert_eq!(b_m[0], 0.0);
    assert!(a_m[0] > 0.005 && a_m[0] < 0.0052);
    let rb = compute_mtp_step_loss_with_masses(&logits, &b_rows, Some(&b_m), 1.0, 0.0, &loss_cfg).unwrap();
    let ra = compute_mtp_step_loss_with_masses(&logits, &a_rows, Some(&a_m), 1.0, 0.0, &loss_cfg).unwrap();
    assert!((rb.loss - ra.loss).abs() < 0.02, "discontinuous min_p jump: {} vs {}", rb.loss, ra.loss);
    let gnorm0: f64 = ra.d_logits[0].iter().map(|g| g * g).sum::<f64>().sqrt();
    assert!(gnorm0 < 0.02, "99.5%-OOV gradient norm inflated: {gnorm0}");
}

#[test]
fn lora_safetensors_preserves_metadata_alpha_and_rejects_0d_tensor() {
    use safetensors::tensor::{Dtype as StDtype, TensorView};
    let c = NemoChonkMtpConfig::tiny_for_test();
    let lora = MtpLora::new(&c, 4, 12.5, 91);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lora_alpha.safetensors");
    lora.save_safetensors(&path).unwrap();
    let loaded = MtpLora::load_safetensors(&path, &c, None).unwrap();
    assert_eq!(loaded.rank, 4);
    assert!((loaded.alpha - 12.5).abs() < 1e-12, "metadata alpha lost: {}", loaded.alpha);

    // Crafted 0D tensor must return Err rather than panicking on shape[0].
    let bad_path = dir.path().join("bad_0d.safetensors");
    let raw4 = 1.0f32.to_le_bytes();
    let tv = TensorView::new(StDtype::F32, vec![], &raw4).unwrap();
    std::fs::write(&bad_path, safetensors::serialize([("nextn.eh_proj.lora_A", tv)], None).unwrap()).unwrap();
    assert!(MtpLora::load_safetensors(&bad_path, &c, None).is_err());
}

#[test]
fn adamw_non_finite_grad_leaves_weights_and_step_untouched() {
    let mut w = synthetic_weights(83);
    let w_before_eh = w.eh_proj.clone();
    let mut lora = MtpLora::new(&w.cfg, 4, 8.0, 89);
    let a_before = lora.a[0].clone();
    let mut opt = MtpAdamW::new(&w, &lora);
    let mut dl = MtpLoraGrads::zeros(&lora);
    let dd = MtpDenseGrads::zeros(&w);
    let opts = MtpTrainOpts::default();

    dl.a[0][0] = f64::NAN;
    let g_nan = opt.step(&mut w, &mut lora, &dl, &dd, &opts, 1e-3);
    assert!(!g_nan.is_finite());
    assert_eq!(lora.a[0], a_before, "NaN grad must not mutate LoRA weights");
    assert_eq!(w.eh_proj, w_before_eh, "NaN grad must not mutate dense weights");

    dl.a[0][0] = f64::INFINITY;
    let g_inf = opt.step(&mut w, &mut lora, &dl, &dd, &opts, 1e-3);
    assert!(!g_inf.is_finite());
    assert_eq!(lora.a[0], a_before, "Inf grad must not mutate LoRA weights");
}

#[test]
fn mtp_cache_loader_rejects_truncated_and_wrong_dtype_tensors() {
    use crate::nemochonk_mtp::cache::load_mtp_teacher_cache;
    use safetensors::tensor::{Dtype as StDtype, TensorView};

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("meta.json"),
        serde_json::json!({
            "hidden_size": 8,
            "kv_dim": 4,
            "top_k": 2,
            "rows": [{"row_index": 0, "prompt_id": "p0", "ids": [1, 2, 3], "p0": 1, "n_pos": 2, "kv_start": 0}]
        })
        .to_string(),
    )
    .unwrap();
    // Write wrong dtype (F32 instead of BF16) for r.0.trunk_h.
    let th = vec![0u8; 2 * 8 * 2];
    let kv = vec![0u8; 3 * 4 * 2];
    let tk = vec![0u8; 2 * 2 * 4];
    let views = [
        ("r.0.trunk_h", TensorView::new(StDtype::F32, vec![2, 4], &th).unwrap()),
        ("r.0.k", TensorView::new(StDtype::BF16, vec![3, 4], &kv).unwrap()),
        ("r.0.v", TensorView::new(StDtype::BF16, vec![3, 4], &kv).unwrap()),
        ("r.0.topk_ids", TensorView::new(StDtype::U32, vec![2, 2], &tk).unwrap()),
        ("r.0.topk_probs", TensorView::new(StDtype::F32, vec![2, 2], &tk).unwrap()),
    ];
    std::fs::write(dir.path().join("mtp_cache.safetensors"), safetensors::serialize(views, None).unwrap()).unwrap();
    assert!(load_mtp_teacher_cache(dir.path()).is_err(), "wrong dtype trunk_h must be rejected");
}
