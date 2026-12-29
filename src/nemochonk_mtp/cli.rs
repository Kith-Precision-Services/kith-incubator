// SPDX-License-Identifier: Apache-2.0
//! CLI subcommands for NemoChonk-Nano native 1-layer MTP (`blk.40`) alignment and LiteTree training.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Result};
use clap::Args;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};

use crate::glimmer::litetree::{train_litetree_samples, LiteTreeTrainOpts};
use crate::glimmer::vk_mm::GlimmerVulkan;
use crate::loss::solospec::{SoloSpecCeMode, SoloSpecLossConfig, SoloSpecLossKind};
use crate::nemochonk::D2tMap;
use crate::nemochonk_mtp::cache::{load_mtp_teacher_cache, MtpTeacherCache};
use crate::nemochonk_mtp::gguf::{
    load_mtp_weights_from_gguf, save_override_safetensors, NemoChonkMtpWeights,
};
use crate::nemochonk_mtp::litetree::collect_mtp_litetree_samples;
use crate::nemochonk_mtp::model::{
    backward_mtp_unrolled, compute_mtp_step_loss, compute_mtp_step_loss_with_masses,
    forward_mtp_unrolled, forward_mtp_unrolled_with_noise, MtpAdamW, MtpDenseGrads,
    MtpDenseParams, MtpEvalMetrics, MtpLora, MtpLoraGrads, MtpTrainOpts,
};
use crate::round::adamw::lr_at;

#[derive(Args, Debug, Clone)]
pub struct NemochonkMtpSmokeCli {
    /// Path to production `NemoChonk-Nano-...-FITQ2-*.gguf` (omit for synthetic tiny check).
    #[arg(long)]
    pub gguf: Option<PathBuf>,
    /// Optional compact hot-vocabulary `d2t` table (`.safetensors` or `.bin`) to slice the LM head.
    #[arg(long)]
    pub d2t_safetensors: Option<PathBuf>,
    /// Use Vulkan GPU for LM head matmul during smoke check.
    #[arg(long, default_value_t = false)]
    pub vulkan: bool,
    /// Unrolled MTP depth for smoke step (`1..=6`).
    #[arg(long, default_value_t = 3)]
    pub depth: usize,
}

#[derive(Args, Debug, Clone)]
pub struct NemochonkMtpSitCli {
    #[arg(long)]
    pub gguf: PathBuf,
    #[arg(long)]
    pub teacher_cache: PathBuf,
    /// Optional separate fixed held-out validation cache (`--val-frac` ignored when set).
    #[arg(long)]
    pub val_cache: Option<PathBuf>,
    /// Optional `blk40_mtp_override.safetensors` to warm-start base weights before adding LoRA.
    #[arg(long)]
    pub init_override: Option<PathBuf>,
    /// Optional compact hot-vocabulary `d2t` table (`.safetensors` or `.bin`) to slice the LM head.
    #[arg(long)]
    pub d2t_safetensors: Option<PathBuf>,
    #[arg(long)]
    pub out_dir: PathBuf,
    #[arg(long, default_value_t = 3)]
    pub depth: usize,
    #[arg(long, default_value_t = 64)]
    pub rank: usize,
    #[arg(long, default_value_t = 64.0)]
    pub alpha: f64,
    #[arg(long, default_value_t = 2.0e-4)]
    pub lr: f64,
    #[arg(long, default_value_t = 3.0)]
    pub slot_lr_mult: f64,
    #[arg(long, default_value_t = 0.01)]
    pub weight_decay: f64,
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f64,
    #[arg(long, default_value_t = 1.0)]
    pub temperature: f64,
    #[arg(long, default_value_t = 0.005)]
    pub min_p: f64,
    /// Continuous Gaussian noise std (`sigma * rms(h)`) injected into self-rolled `h_prev` for `d >= 2`.
    #[arg(long, default_value_t = 0.0)]
    pub h_noise_sigma: f64,
    #[arg(long, default_value_t = 2.7)]
    pub lambda_tv: f64,
    #[arg(long, default_value_t = 0.3)]
    pub lambda_ce: f64,
    #[arg(long, default_value = "soft")]
    pub ce_mode: String,
    #[arg(long, default_value_t = 3000)]
    pub total_steps: usize,
    #[arg(long, default_value_t = 4)]
    pub grad_accum: usize,
    #[arg(long, default_value_t = 500)]
    pub eval_every: usize,
    #[arg(long, default_value_t = 128)]
    pub eval_windows: usize,
    #[arg(long, default_value_t = 0.1)]
    pub val_frac: f64,
    #[arg(long, default_value_t = true)]
    pub train_norms: bool,
    #[arg(long, default_value_t = false)]
    pub train_router: bool,
    #[arg(long, default_value_t = false)]
    pub train_full_dense: bool,
    #[arg(long, default_value_t = false)]
    pub vulkan: bool,
    #[arg(long, default_value_t = true)]
    pub export_bf16: bool,
    #[arg(long, default_value_t = 20261224)]
    pub seed: u64,
}

#[derive(Args, Debug, Clone)]
pub struct NemochonkMtpLitetreeCli {
    #[arg(long)]
    pub gguf: PathBuf,
    #[arg(long)]
    pub teacher_cache: PathBuf,
    #[arg(long)]
    pub out_path: PathBuf,
    #[arg(long)]
    pub lora: Option<PathBuf>,
    /// Optional `blk40_mtp_override.safetensors` to load merged weights + norms before collecting samples.
    #[arg(long)]
    pub init_override: Option<PathBuf>,
    /// Optional compact hot-vocabulary `d2t` table (`.safetensors` or `.bin`) to slice the LM head.
    #[arg(long)]
    pub d2t_safetensors: Option<PathBuf>,
    #[arg(long, default_value_t = 6)]
    pub max_depth: usize,
    #[arg(long, default_value_t = 16)]
    pub top_k_cands: usize,
    #[arg(long, default_value_t = 4)]
    pub stride: usize,
    #[arg(long, default_value_t = 0.005)]
    pub min_p: f64,
    #[arg(long, default_value_t = 128)]
    pub proj_dim: usize,
    #[arg(long, default_value_t = 32)]
    pub mlp_hidden: usize,
    #[arg(long, default_value_t = 2000)]
    pub steps: usize,
    #[arg(long, default_value_t = 32)]
    pub batch_size: usize,
    #[arg(long, default_value_t = 2.0e-3)]
    pub lr: f64,
    #[arg(long, default_value_t = 0.1)]
    pub val_frac: f64,
    #[arg(long, default_value_t = false)]
    pub vulkan: bool,
    #[arg(long, default_value_t = 20261224)]
    pub seed: u64,
}

fn remap_targets_for_head(
    w: &NemoChonkMtpWeights,
    raw_t: Vec<Vec<(u32, f64)>>,
    min_p: f64,
) -> (Vec<Vec<(u32, f64)>>, Option<Vec<f64>>, f64) {
    if let Some(d2t) = w.d2t.as_ref() {
        let mut mapped = Vec::with_capacity(raw_t.len());
        let mut masses = Vec::with_capacity(raw_t.len());
        for row in &raw_t {
            let (m_row, mass) = d2t.remap_sparse_f64_with_mass(row, min_p);
            mapped.push(m_row);
            masses.push(mass);
        }
        (mapped, Some(masses), 0.0)
    } else {
        (raw_t, None, min_p)
    }
}

fn eval_subset(
    w: &NemoChonkMtpWeights,
    lora: Option<&MtpLora>,
    cache: &MtpTeacherCache,
    indices: &[usize],
    opts: &MtpTrainOpts,
    max_windows: usize,
    vk: Option<&GlimmerVulkan>,
) -> Result<MtpEvalMetrics> {
    let mut m = MtpEvalMetrics {
        acc_by_depth: vec![0.0; opts.depth],
        top1_by_depth: vec![0.0; opts.depth],
        ..Default::default()
    };
    let d_dim = w.cfg.dim;
    let kv_dim = w.cfg.kv_dim();
    let dsa_topk = w.cfg.dsa_topk;
    let mut trunk_h = vec![0.0f64; d_dim];

    for &ri in indices {
        let row = &cache.rows[ri];
        if row.n_pos < opts.depth {
            continue;
        }
        let max_start = row.n_pos - opts.depth + 1;
        let stride = (max_start / 4).max(1);
        let mut local = 0usize;
        while local < max_start {
            if max_windows > 0 && m.steps >= max_windows {
                break;
            }
            let abs_pos = row.p0 + local;
            let m_pos0 = abs_pos.saturating_sub(1);
            let win_start = abs_pos.saturating_sub(dsa_topk).max(row.kv_start);
            let (k_pre, v_pre) = row.kv_prefix_slice_f64(win_start, m_pos0, kv_dim);
            row.trunk_h_f64(local, d_dim, &mut trunk_h);
            let step_toks: Vec<u32> = (0..opts.depth).map(|d| row.ids[abs_pos + d]).collect();
            let raw_t: Vec<Vec<(u32, f64)>> = (0..opts.depth)
                .map(|d| row.sparse_target_row(local + d, cache.top_k))
                .collect();
            let (eff_t, eff_masses, eff_min_p) = remap_targets_for_head(w, raw_t, opts.min_p);
            let fwd = forward_mtp_unrolled(w, lora, &step_toks, &trunk_h, &k_pre, &v_pre, vk)?;
            let lr = compute_mtp_step_loss_with_masses(
                &fwd.logits,
                &eff_t,
                eff_masses.as_deref(),
                opts.temperature,
                eff_min_p,
                &opts.loss_cfg,
            )?;
            m.steps += 1;
            m.loss += lr.loss;
            m.tv_component += lr.tv_component;
            m.ce_component += lr.ce_component;
            m.expected_length += lr.expected_length;
            for d in 0..opts.depth {
                m.acc_by_depth[d] += lr.acc_by_depth[d];
                m.top1_by_depth[d] += lr.top1_by_depth[d];
            }
            local += stride;
        }
        if max_windows > 0 && m.steps >= max_windows {
            break;
        }
    }
    if m.steps > 0 {
        let inv = 1.0 / m.steps as f64;
        m.loss *= inv;
        m.tv_component *= inv;
        m.ce_component *= inv;
        m.expected_length *= inv;
        for d in 0..opts.depth {
            m.acc_by_depth[d] *= inv;
            m.top1_by_depth[d] *= inv;
        }
    }
    Ok(m)
}

pub fn run_smoke_cli(a: NemochonkMtpSmokeCli) -> Result<Value> {
    let t0 = Instant::now();
    let vk = if a.vulkan { Some(GlimmerVulkan::new()?) } else { None };
    let (mut w, mode) = if let Some(path) = &a.gguf {
        (load_mtp_weights_from_gguf(path)?, "gguf")
    } else {
        return Ok(json!({"ok": true, "mode": "synthetic_noop", "note": "pass --gguf for real blk.40 FITQ2 smoke"}));
    };
    if let Some(d2t_path) = &a.d2t_safetensors {
        let d2t = D2tMap::load(d2t_path, w.cfg.vocab_size)?;
        w.apply_d2t(d2t)?;
    }
    if let Some(vk_dev) = vk.as_ref() {
        vk_dev.adopt_mat_slab(&mut w.output_weight)?;
    }
    let c = &w.cfg;
    let d_dim = c.dim;
    let kv_dim = c.kv_dim();
    let head_v = w.head_vocab();
    let trunk_h = vec![0.01f64; d_dim];
    let k_pre = vec![0.005f64; 8 * kv_dim];
    let v_pre = vec![0.005f64; 8 * kv_dim];
    let toks: Vec<u32> = (0..a.depth).map(|i| ((i + 10) % c.vocab_size) as u32).collect();
    let lora = MtpLora::new(c, 16, 16.0, 42);
    let fwd = forward_mtp_unrolled(&w, Some(&lora), &toks, &trunk_h, &k_pre, &v_pre, vk.as_ref())?;
    let targets: Vec<Vec<(u32, f64)>> = (0..a.depth)
        .map(|i| vec![((i + 11) % head_v) as u32])
        .map(|ids| vec![(ids[0], 1.0)])
        .collect();
    let opts = MtpTrainOpts {
        depth: a.depth,
        rank: 16,
        alpha: 16.0,
        ..Default::default()
    };
    let lres = compute_mtp_step_loss(&fwd.logits, &targets, opts.temperature, opts.min_p, &opts.loss_cfg)?;
    let mut dl = MtpLoraGrads::zeros(&lora);
    let mut dd = MtpDenseGrads::zeros(&w);
    let dh = backward_mtp_unrolled(
        &w,
        Some(&lora),
        &fwd.cache,
        &lres.d_logits,
        &opts.dense,
        vk.as_ref(),
        Some(&mut dl),
        &mut dd,
    )?;
    let dh_norm: f64 = dh.iter().map(|v| v * v).sum::<f64>().sqrt();
    let g_eh_b: f64 = dl.b[0].iter().map(|v| v * v).sum::<f64>().sqrt();
    Ok(json!({
        "ok": true,
        "mode": mode,
        "mtp_block_idx": c.mtp_block_idx,
        "dim": c.dim,
        "vocab": c.vocab_size,
        "head_vocab": head_v,
        "n_experts": c.n_experts,
        "top_k": c.top_k,
        "moe_latent_dim": c.moe_latent_dim,
        "expert_hidden_dim": c.expert_hidden_dim,
        "vulkan": a.vulkan,
        "loss": lres.loss,
        "expected_length": lres.expected_length,
        "acc_by_depth": lres.acc_by_depth,
        "dh_norm": dh_norm,
        "grad_eh_proj_b_norm": g_eh_b,
        "elapsed_s": t0.elapsed().as_secs_f64(),
    }))
}

pub fn run_sit_cli(a: NemochonkMtpSitCli) -> Result<Value> {
    if a.depth == 0 || a.grad_accum == 0 {
        bail!("--depth and --grad-accum must be >= 1");
    }
    let t0 = Instant::now();
    let vk = if a.vulkan { Some(GlimmerVulkan::new()?) } else { None };
    let mut w = load_mtp_weights_from_gguf(&a.gguf)?;
    if let Some(p) = &a.init_override {
        let n = crate::nemochonk_mtp::gguf::load_override_safetensors(p, &mut w)?;
        eprintln!("[nemochonk-mtp] loaded {n} override tensors from {}", p.display());
    }
    if let Some(d2t_path) = &a.d2t_safetensors {
        let d2t = D2tMap::load(d2t_path, w.cfg.vocab_size)?;
        let kv = d2t.draft_vocab();
        w.apply_d2t(d2t)?;
        eprintln!(
            "[nemochonk-mtp] loaded d2t hot vocab {kv}/{} from {}",
            w.cfg.vocab_size,
            d2t_path.display()
        );
    }
    if let Some(vk_dev) = vk.as_ref() {
        vk_dev.adopt_mat_slab(&mut w.output_weight)?;
    }
    let cache = load_mtp_teacher_cache(&a.teacher_cache)?;
    if cache.hidden_size != w.cfg.dim || cache.kv_dim != w.cfg.kv_dim() {
        bail!(
            "teacher_cache dims (hidden_size={}, kv_dim={}) != model (dim={}, kv_dim={})",
            cache.hidden_size,
            cache.kv_dim,
            w.cfg.dim,
            w.cfg.kv_dim()
        );
    }
    let val_cache_ext = match &a.val_cache {
        Some(p) => {
            let vc = load_mtp_teacher_cache(p)?;
            if vc.hidden_size != w.cfg.dim || vc.kv_dim != w.cfg.kv_dim() {
                bail!(
                    "val_cache dims (hidden_size={}, kv_dim={}) != model (dim={}, kv_dim={})",
                    vc.hidden_size,
                    vc.kv_dim,
                    w.cfg.dim,
                    w.cfg.kv_dim()
                );
            }
            Some(vc)
        }
        None => None,
    };
    let (train_idx, val_idx_local) = if val_cache_ext.is_some() {
        ((0..cache.rows.len()).collect::<Vec<_>>(), Vec::new())
    } else {
        cache.split_by_prompt_id(a.val_frac)
    };
    let val_cache_ref: &MtpTeacherCache = val_cache_ext.as_ref().unwrap_or(&cache);
    let val_idx: Vec<usize> = if let Some(vc) = val_cache_ext.as_ref() {
        (0..vc.rows.len()).collect()
    } else {
        val_idx_local
    };
    if train_idx.is_empty() {
        bail!("empty train split after prompt_id split");
    }

    // When --train-full-dense is set, disable LoRA so full weights and LoRA are never double-trained.
    let eff_rank = if a.train_full_dense {
        if a.rank > 0 {
            eprintln!("[nemochonk-mtp] train_full_dense=true -> disabling LoRA (rank=0)");
        }
        0
    } else {
        a.rank
    };
    let opts = MtpTrainOpts {
        depth: a.depth,
        rank: eff_rank,
        alpha: if eff_rank == 0 { 0.0 } else { a.alpha },
        lr: a.lr,
        slot_lr_mult: a.slot_lr_mult,
        weight_decay: a.weight_decay,
        grad_clip: a.grad_clip,
        min_p: a.min_p,
        temperature: a.temperature,
        loss_cfg: SoloSpecLossConfig {
            kind: SoloSpecLossKind::ElCe,
            lambda_tv: a.lambda_tv,
            lambda_ce: a.lambda_ce,
            gamma: 0.0,
            ce_mode: if a.ce_mode == "hard" {
                SoloSpecCeMode::HardArgmax
            } else {
                SoloSpecCeMode::SoftDist
            },
        },
        dense: MtpDenseParams {
            train_norms: a.train_norms,
            train_router: a.train_router,
            train_full_dense: a.train_full_dense,
        },
    };
    let mut lora = MtpLora::new(&w.cfg, eff_rank, opts.alpha, a.seed);
    let mut opt = MtpAdamW::new(&w, &lora);
    let mut dl = MtpLoraGrads::zeros(&lora);
    let mut dd = MtpDenseGrads::zeros(&w);
    let mut rng = ChaCha8Rng::seed_from_u64(a.seed.wrapping_add(17));
    let mut noise_rng = ChaCha8Rng::seed_from_u64(a.seed.wrapping_add(991));

    let lora_opt_eval = (lora.rank > 0).then_some(&lora);
    let eval_before = if !val_idx.is_empty() {
        eval_subset(&w, lora_opt_eval, val_cache_ref, &val_idx, &opts, a.eval_windows, vk.as_ref())?
    } else {
        MtpEvalMetrics::default()
    };

    let d_dim = w.cfg.dim;
    let kv_dim = w.cfg.kv_dim();
    let dsa_topk = w.cfg.dsa_topk;
    let mut trunk_h = vec![0.0f64; d_dim];
    let mut last_eval = eval_before.clone();
    std::fs::create_dir_all(&a.out_dir)?;

    let warmup = (a.total_steps / 20).clamp(1, 100);
    for step in 1..=a.total_steps {
        dl.zero_out();
        dd.zero_out();
        let mut step_loss = 0.0f64;
        let mut step_el = 0.0f64;
        let mut used = 0usize;
        for _ in 0..a.grad_accum {
            let ri = train_idx[(rng.next_u32() as usize) % train_idx.len()];
            let row = &cache.rows[ri];
            if row.n_pos < a.depth {
                continue;
            }
            let local = (rng.next_u32() as usize) % (row.n_pos - a.depth + 1);
            let abs_pos = row.p0 + local;
            let m_pos0 = abs_pos.saturating_sub(1);
            let win_start = abs_pos.saturating_sub(dsa_topk).max(row.kv_start);
            let (k_pre, v_pre) = row.kv_prefix_slice_f64(win_start, m_pos0, kv_dim);
            row.trunk_h_f64(local, d_dim, &mut trunk_h);
            let step_toks: Vec<u32> = (0..a.depth).map(|d| row.ids[abs_pos + d]).collect();
            let raw_t: Vec<Vec<(u32, f64)>> = (0..a.depth)
                .map(|d| row.sparse_target_row(local + d, cache.top_k))
                .collect();
            let (eff_t, eff_masses, eff_min_p) = remap_targets_for_head(&w, raw_t, opts.min_p);

            let lora_ref = (lora.rank > 0).then_some(&lora);
            let fwd = forward_mtp_unrolled_with_noise(
                &w,
                lora_ref,
                &step_toks,
                &trunk_h,
                &k_pre,
                &v_pre,
                vk.as_ref(),
                a.h_noise_sigma,
                (a.h_noise_sigma > 0.0).then_some(&mut noise_rng),
            )?;
            let lr_out = compute_mtp_step_loss_with_masses(
                &fwd.logits,
                &eff_t,
                eff_masses.as_deref(),
                opts.temperature,
                eff_min_p,
                &opts.loss_cfg,
            )?;
            backward_mtp_unrolled(
                &w,
                lora_ref,
                &fwd.cache,
                &lr_out.d_logits,
                &opts.dense,
                vk.as_ref(),
                (lora.rank > 0).then_some(&mut dl),
                &mut dd,
            )?;
            step_loss += lr_out.loss;
            step_el += lr_out.expected_length;
            used += 1;
        }
        if used == 0 {
            continue;
        }
        let inv = 1.0 / used as f64;
        for i in 0..dl.a.len() {
            for x in &mut dl.a[i] { *x *= inv; }
            for x in &mut dl.b[i] { *x *= inv; }
            for x in &mut dd.full_dense[i] { *x *= inv; }
        }
        for s in [&mut dd.enorm, &mut dd.hnorm, &mut dd.shared_head_norm, &mut dd.attn_norm, &mut dd.ffn_norm, &mut dd.ffn_pre_exp_norm, &mut dd.ffn_routed_norm, &mut dd.ffn_gate_inp] {
            for x in s.iter_mut() { *x *= inv; }
        }
        let cur_lr = lr_at(step as u64, a.lr, warmup as u64, a.total_steps as u64);
        let gnorm = opt.step(&mut w, &mut lora, &dl, &dd, &opts, cur_lr);
        if !gnorm.is_finite() {
            bail!("step {step}: non-finite gradient norm ({gnorm})");
        }

        if step == 1 || step % 50 == 0 || (a.eval_every > 0 && step % a.eval_every == 0) || step == a.total_steps {
            eprintln!(
                "[nemochonk-mtp] step={step}/{} lr={cur_lr:.2e} loss={:.4} el={:.4} gnorm={gnorm:.3}",
                a.total_steps,
                step_loss * inv,
                step_el * inv
            );
        }
        let do_eval = step == a.total_steps || (a.eval_every > 0 && step % a.eval_every == 0);
        if do_eval {
            if !val_idx.is_empty() {
                let lora_ref = (lora.rank > 0).then_some(&lora);
                last_eval = eval_subset(&w, lora_ref, val_cache_ref, &val_idx, &opts, a.eval_windows, vk.as_ref())?;
                eprintln!(
                    "[nemochonk-mtp] EVAL step={step} loss={:.4} el={:.4} acc={:?} top1={:?}",
                    last_eval.loss, last_eval.expected_length, last_eval.acc_by_depth, last_eval.top1_by_depth
                );
            }
            if lora.rank > 0 {
                let lora_path = a.out_dir.join(format!("blk40_mtp_lora_s{step}.safetensors"));
                lora.save_safetensors(&lora_path)?;
            }
            let mut w_snap = NemoChonkMtpWeights {
                cfg: w.cfg.clone(),
                token_embd: crate::glimmer::body::Bf16Mat::from_bf16(0, 0, Vec::new()),
                output_weight: crate::glimmer::body::Bf16Mat::from_bf16(0, 0, Vec::new()),
                d2t: None,
                eh_proj: w.eh_proj.clone(),
                attn_q: w.attn_q.clone(),
                attn_k: w.attn_k.clone(),
                attn_v: w.attn_v.clone(),
                attn_out: w.attn_out.clone(),
                ffn_up_shexp: w.ffn_up_shexp.clone(),
                ffn_down_shexp: w.ffn_down_shexp.clone(),
                ffn_latent_down: w.ffn_latent_down.clone(),
                ffn_latent_up: w.ffn_latent_up.clone(),
                enorm: w.enorm.clone(),
                hnorm: w.hnorm.clone(),
                shared_head_norm: w.shared_head_norm.clone(),
                attn_norm: w.attn_norm.clone(),
                ffn_norm: w.ffn_norm.clone(),
                ffn_pre_exp_norm: w.ffn_pre_exp_norm.clone(),
                ffn_routed_norm: w.ffn_routed_norm.clone(),
                ffn_gate_inp: w.ffn_gate_inp.clone(),
                exp_probs_b: w.exp_probs_b.clone(),
                up_exps_fitq2: Vec::new(),
                down_exps_fitq2: Vec::new(),
                up_exps_f32: Vec::new(),
                down_exps_f32: Vec::new(),
            };
            lora.merge_into(&mut w_snap);
            save_override_safetensors(
                &a.out_dir.join(format!("blk40_mtp_override_s{step}.safetensors")),
                &w_snap,
                a.export_bf16,
            )?;
        }
    }

    lora.save_safetensors(&a.out_dir.join("blk40_mtp_lora.safetensors"))?;
    lora.merge_into(&mut w);
    let override_path = a.out_dir.join("blk40_mtp_override.safetensors");
    save_override_safetensors(&override_path, &w, a.export_bf16)?;

    Ok(json!({
        "ok": true,
        "train_rows": train_idx.len(),
        "val_rows": val_idx.len(),
        "head_vocab": w.head_vocab(),
        "steps": a.total_steps,
        "override_path": override_path,
        "before_val_loss": eval_before.loss,
        "before_val_el": eval_before.expected_length,
        "before_val_acc": eval_before.acc_by_depth,
        "after_val_loss": last_eval.loss,
        "after_val_el": last_eval.expected_length,
        "after_val_acc": last_eval.acc_by_depth,
        "after_val_top1": last_eval.top1_by_depth,
        "elapsed_s": t0.elapsed().as_secs_f64(),
    }))
}

pub fn run_litetree_cli(a: NemochonkMtpLitetreeCli) -> Result<Value> {
    let t0 = Instant::now();
    let vk = if a.vulkan { Some(GlimmerVulkan::new()?) } else { None };
    let mut w = load_mtp_weights_from_gguf(&a.gguf)?;
    if let Some(p) = &a.init_override {
        let n = crate::nemochonk_mtp::gguf::load_override_safetensors(p, &mut w)?;
        eprintln!("[nemochonk-mtp-litetree] loaded {n} override tensors from {}", p.display());
    }
    if let Some(d2t_path) = &a.d2t_safetensors {
        let d2t = D2tMap::load(d2t_path, w.cfg.vocab_size)?;
        w.apply_d2t(d2t)?;
    }
    if let Some(vk_dev) = vk.as_ref() {
        vk_dev.adopt_mat_slab(&mut w.output_weight)?;
    }
    let cache = load_mtp_teacher_cache(&a.teacher_cache)?;
    if cache.hidden_size != w.cfg.dim || cache.kv_dim != w.cfg.kv_dim() {
        bail!(
            "teacher_cache dims (hidden_size={}, kv_dim={}) != model (dim={}, kv_dim={})",
            cache.hidden_size,
            cache.kv_dim,
            w.cfg.dim,
            w.cfg.kv_dim()
        );
    }
    let lora = match &a.lora {
        Some(p) => Some(MtpLora::load_safetensors(p, &w.cfg, None)?),
        None => None,
    };
    let samples = collect_mtp_litetree_samples(
        &w,
        lora.as_ref(),
        &cache,
        a.max_depth,
        a.top_k_cands,
        a.min_p,
        a.stride,
        vk.as_ref(),
    )?;
    if samples.is_empty() {
        bail!("no LiteTree samples collected");
    }
    let (_train_rows, val_rows) = cache.split_by_prompt_id(a.val_frac);
    let val_row_set: std::collections::HashSet<usize> = val_rows.into_iter().collect();
    let mut train_s = Vec::new();
    let mut val_s = Vec::new();
    for (row_idx, s) in samples {
        if val_row_set.contains(&row_idx) {
            val_s.push(s);
        } else {
            train_s.push(s);
        }
    }
    let opts = LiteTreeTrainOpts {
        proj_dim: a.proj_dim,
        mlp_hidden: a.mlp_hidden,
        steps: a.steps,
        batch_size: a.batch_size,
        lr: a.lr,
        bilinear_lr_scale: 1.0,
        eval_every: (a.steps / 5).max(1),
        warmup_steps: (a.steps / 20).clamp(1, 50) as u64,
        grad_clip: 1.0,
        weight_decay: 0.01,
        seed: a.seed,
    };
    let (_head, report) = train_litetree_samples(
        &train_s,
        &val_s,
        Some(&w.token_embd),
        w.cfg.dim,
        &opts,
        &a.out_path,
        None,
    )?;
    Ok(json!({
        "ok": true,
        "train_samples": train_s.len(),
        "val_samples": val_s.len(),
        "out_path": a.out_path,
        "report": report,
        "elapsed_s": t0.elapsed().as_secs_f64(),
    }))
}
