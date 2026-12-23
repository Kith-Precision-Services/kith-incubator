//! F1 proper: the route's body sit (Incubator v2). Nano's route reads model weights through lora_route, the route's own layered LoRA
//! (lora_well's rooms: attention on the upper half, the MLP on the top four; r 16, alpha 32; B = 0 at birth, so its first sit
//! is free, magnitude-mask), beside route_attr re-sat from the keep's own head under keep_unless_new (magnitude-mask). The loss is attr::'s:
//! each taught group's CE over 8 plus route_w * -log p(route) / 8, on the tape, so its gradient flows through route_attr, the
//! z-score and its pool into lora_route on its frozen f32 body (nano::lora, Body::encode_well).
//!
//! ```text
//!   row ....... ids (bare or with kind, our coin) -> Body::encode_well(.., lora_route) [T, h] -> pool (its choice_pair_pool) [h]
//!               -> (x - mu) / sd.clamp_min(1e-4) -> dropout (our mask) -> route_attr [20] -> attr::batch_loss
//!   step ...... every 8 rows (a row is its own tape step: model weights's activations are ~15 MB a token): the summed grads of
//!               route_attr (masked keep_unless_new from the keep's head) and lora_route (free), AdamW on the device
//!   pick ...... the mean of both over epochs > E/2
//! ```
//!
//! Its features are read from our own f32 body on the tape, never the export's cached torch (bf16) features: the two part ~4e-3
//! on the pool (lora.rs). The serve reads the sat adapter in torch (the Python reference, bf16 body, fp32 adapter).

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::rc::Rc;

use anyhow::{bail, Context, Result};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;
use serde_json::{json, Value};

use super::attr::{self, argmax_combo, as_vk, as_vk_tape, batch_loss, draw, init_head, DevAdam, Export, LossTape, PickState, Sat, Walk, COMBOS, OUT};
use super::body::{Body, Cfg, Ckpt};
use super::lora::{self, pool, Pool, WellLora};
use super::pair::{self, NAMES, SD_CLAMP};
use super::rope::{Dtype, Tables};
use super::sit_mask;
use super::tensors;
use crate::core::{DType, Device, Life, Op, Tape, Tensor};
use crate::round::adamw::AdamW;

/// Model weights from the export (body.safetensors, its cfg and pool in export.json).
pub struct BodyExport {
    pub cfg: Cfg,
    pub weights: BTreeMap<String, tensors::T64>,
    pub pool: Pool,
}

impl BodyExport {
    pub fn read(dir: &Path, meta: &Value) -> Result<BodyExport> {
        let b = &meta["body"];
        if b.is_null() {
            bail!("the export carries no body (the Python reference --body)");
        }
        let cfg = Cfg::from_json(&b["cfg"])?;
        let weights = tensors::read(&dir.join(b["file"].as_str().unwrap_or("body.safetensors")))?;
        let pool = if b["choice_pair_pool"].as_f64().unwrap_or(0.0) >= 0.5 { Pool::Mean } else { Pool::Last };
        Ok(BodyExport { cfg, weights, pool })
    }
}

/// The export's frozen features made by OUR body on the device instead of torch's (feature parity diagnostics: "the frozen features
/// computed by OUR Rust body on the discrete GPU (L4 off f32, and L4 on bf16) instead of torch's"): every row's ids_bare and ids_kind
/// through its frozen body (frozen blocks held as regions, so a long brief fits), its pool (the body export's choice_pair_pool).
/// L4 is on when the device was opened with the lift and has bf16 cooperative matrices. Returns (feat_bare, feat_kind), [n][h].
pub fn rust_features(dev: crate::vk::devtape::VkDevice, ex: &Export, be: &BodyExport, log: &mut dyn FnMut(&str)) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
    let mut tape = Tape::new(dev);
    tape.dev.record = true;
    let t0 = std::time::Instant::now();
    let body = Body::load(&mut tape, be.cfg.clone(), &be.weights, "", DType::F32, false)?;
    if tape.dev.gpu.coopmat_bf16 {
        log(&format!("L4: {} frozen weights of model weights in bf16 shadows", body.shadow_bf16(&mut tape)?));
    }
    let longest = ex.ids_bare.iter().chain(&ex.ids_kind).map(Vec::len).max().unwrap_or(1);
    let tables = Tables::new(longest, be.cfg.head_dim, be.cfg.theta, Dtype::F32);
    let held = Ckpt { frozen: true, upper_from_t: usize::MAX };
    let (mut bare, mut kind) = (Vec::new(), Vec::new());
    for i in 0..ex.rows.len() {
        for (ids, dst) in [(&ex.ids_bare[i], &mut bare), (&ex.ids_kind[i], &mut kind)] {
            if ids.is_empty() {
                bail!("row {} carries no token ids", ex.rows[i].id);
            }
            let h = body.encode_ckpt(&mut tape, ids, &tables, "f", None, held)?;
            let p = pool(&mut tape, &h, be.pool)?;
            dst.push(tape.read(&p)?.iter().map(|&v| v as f32).collect::<Vec<f32>>());
            tape.end_step()?;
            tape.dev.settle()?;
        }
        if (i + 1) % 100 == 0 {
            log(&format!("  features: rows {}/{} ({:.1} s)", i + 1, ex.rows.len(), t0.elapsed().as_secs_f64()));
        }
    }
    log(&format!("features: {} rows, bare and kind, in {:.1} s", ex.rows.len(), t0.elapsed().as_secs_f64()));
    Ok((bare, kind))
}

/// What the body keeps between its blocks in this sit (Body::encode_ckpt): frozen blocks keep only their output, and the adapter
/// blocks of a row of NANO_F1_CKPT_T tokens or more (256) recompute in the backward, so a long row's step fits the device's
/// step block. The sums are the open walk's, bit for bit (nano::speed_tests).
fn ckpt() -> Ckpt {
    Ckpt::long_rows(std::env::var("NANO_F1_CKPT_T").ok().and_then(|v| v.parse().ok()).unwrap_or(256))
}

/// One request through the body and the head on the tape: z [1, 20].
#[allow(clippy::too_many_arguments)]
fn row_z<D: Device + 'static>(
    tape: &mut Tape<D>,
    body: &Body,
    lr: &WellLora,
    tables: &Tables,
    how: Pool,
    ids: &[u32],
    norm: (&Tensor, &Tensor),
    drop: Option<&[f64]>,
    head: &[Tensor],
) -> Result<Tensor> {
    let h = body.encode_ckpt(tape, ids, tables, "r", Some(lr), ckpt())?;
    let d = body.cfg.hidden;
    let p = pool(tape, &h, how)?;
    let p = tape.op(Op::Reshape { shape: Rc::from(vec![1, d]) }, &[&p])?;
    let x = tape.op(Op::Add, &[&p, norm.0])?;
    let mut x = tape.op(Op::Mul, &[&x, norm.1])?;
    if let Some(m) = drop {
        let mt = tape.input("attr.drop", &[1, d], DType::F32, m)?;
        x = tape.op(Op::Mul, &[&x, &mt])?;
    }
    pair::logits(tape, head, &x)
}

/// The route's body sit (the module's head).
pub fn sit_body<D: Device + 'static>(dev: D, ex: &Export, be: &BodyExport, cfg: &Walk, log: &mut dyn FnMut(&str)) -> Result<Sat> {
    let h = ex.h;
    if be.cfg.hidden != h {
        bail!("the body's hidden {} and the head's {h} part", be.cfg.hidden);
    }
    if ex.ids_bare.len() != ex.rows.len() || ex.ids_kind.len() != ex.rows.len() || ex.ids_bare.iter().any(|v| v.is_empty()) {
        bail!("the export carries no token ids for every row");
    }
    let mut tape = Tape::new(dev);
    if let Some(vk) = as_vk(&mut tape.dev) {
        vk.record = std::env::var("INCUBATOR_VK_RECORD").as_deref() != Ok("0");
    }
    let t0 = std::time::Instant::now();
    let body = Body::load(&mut tape, be.cfg.clone(), &be.weights, "", DType::F32, false)?;
    // E3's L4: a device opened with the lift (and bf16 cooperative matrices) runs its frozen matmuls on bf16 shadows
    let l4 = match as_vk(&mut tape.dev) {
        Some(vk) if vk.gpu.coopmat_bf16 => true,
        _ => false,
    };
    if l4 {
        let vt = as_vk_tape(&mut tape).context("L4 on a device that is not Vulkan")?;
        log(&format!("L4: {} frozen weights of model weights in bf16 shadows (bf16 cooperative matrices)", body.shadow_bf16(vt)?));
    }
    let lr = WellLora::birth(&mut tape, &be.cfg, cfg.seed as u64 * 7919 + 1)?;
    log(&format!("model weights f32 on the tape ({} tensors) and lora_route born (B = 0, {} tensors) in {:.1} s", body.params.len(), lr.params.len(), t0.elapsed().as_secs_f64()));
    let longest = ex.ids_bare.iter().chain(&ex.ids_kind).map(Vec::len).max().unwrap_or(1);
    let tables = Tables::new(longest, be.cfg.head_dim, be.cfg.theta, Dtype::F32);
    // the trained tensors, route_attr first (its six, torch's names) then lora_route's (torch's ParameterDict order)
    let sh_attr = attr::shapes(h);
    let head0 = init_head(ex, cfg)?;
    let mut names: Vec<String> = NAMES.iter().map(|n| format!("route_attr.{n}")).collect();
    let mut p: Vec<Tensor> = Vec::new();
    for (i, s) in sh_attr.iter().enumerate() {
        p.push(tape.leaf(&format!("attr.{}", NAMES[i]), s, DType::F32, &head0[i].iter().map(|&v| v as f64).collect::<Vec<_>>(), Life::Persistent, true)?);
    }
    for n in lora::names(be.cfg.layers) {
        p.push(lr.params[&n].clone());
        names.push(format!("lora_route.{n}"));
    }
    let shapes: Vec<Vec<usize>> = p.iter().map(|t| t.shape.to_vec()).collect();
    let mut acc = Vec::new();
    for (i, s) in shapes.iter().enumerate() {
        acc.push(tape.dev.alloc(&format!("f1.grad-sum.{i}"), s, DType::F32, Life::Persistent)?);
        tape.dev.upload(&acc[i], &vec![0.0; s.iter().product()])?;
    }
    let lacc = tape.dev.alloc("f1.loss-sum", &[1], DType::F32, Life::Persistent)?;
    tape.dev.upload(&lacc, &[0.0])?;
    let negmu: Vec<f64> = ex.mu.iter().map(|&m| -(m as f64)).collect();
    let inv_sd: Vec<f64> = ex.sd.iter().map(|&s| 1.0 / (if s < SD_CLAMP { SD_CLAMP } else { s }) as f64).collect();
    let nm = tape.leaf("f1.negmu", &[h], DType::F32, &negmu, Life::Persistent, false)?;
    let isd = tape.leaf("f1.inv_sd", &[h], DType::F32, &inv_sd, Life::Persistent, false)?;
    let lt = LossTape::new(&mut tape, &ex.route_table, ex.n_house)?;
    // magnitude-mask: route_attr claims from the keep's own head (keep_unless_new); lora_route's first sit is free (no claim)
    let params: Vec<sit_mask::Param> = (0..6).map(|i| sit_mask::Param { name: &names[i], shape: &sh_attr[i], data: &ex.keep[i], trainable: true }).collect();
    let loaded: HashSet<String> = names[..6].iter().cloned().collect();
    let claims = sit_mask::build(&cfg.mode, &params, &loaded);
    let claimed: usize = claims.values().map(|c| c.iter().filter(|&&b| b).count()).sum();
    let n_attr: usize = sh_attr.iter().map(|s| s.iter().product::<usize>()).sum();
    let n_lora: usize = shapes[6..].iter().map(|s| s.iter().product::<usize>()).sum();
    log(&format!("sit_mask={:?} route_attr keep_claim={claimed}/{n_attr} · lora_route {} tensors {n_lora} params free (first sit, B = 0)", cfg.mode, shapes.len() - 6));
    let mut opt = AdamW::with_weight_decay(&shapes.iter().map(|s| s.iter().product()).collect::<Vec<usize>>(), cfg.wd);
    opt.form = cfg.adam_form;
    let mut dstep = match as_vk(&mut tape.dev) {
        Some(vk) => Some(DevAdam::new(vk, &shapes, &claims, &names)?),
        None => None,
    };
    // a long row sits whole: the step block reuses freed space and the body's blocks are held as regions (ckpt), so a row to
    // 2048 tokens fits (nano::speed_tests::nano_long_rows_fit_the_step_block). A row past NANO_F1_MAX_T (2048) is held out, by
    // name, in the sheet; never silently
    let max_t: usize = std::env::var("NANO_F1_MAX_T").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    let long = |i: usize| ex.ids_bare[i].len().max(ex.ids_kind[i].len()) > max_t;
    if cfg.pick == attr::AttrPick::BestVal && !ex.rows.iter().enumerate().any(|(i, r)| !r.fit && !long(i)) {
        bail!("--pick best-val requires at least one validation row within max_t ({max_t})");
    }
    let held_out: Vec<String> = (0..ex.rows.len()).filter(|&i| long(i)).map(|i| ex.rows[i].id.clone()).collect();
    let fit: Vec<usize> = (0..ex.rows.len()).filter(|&i| ex.rows[i].fit && !long(i)).collect();
    log(&format!("rows past {max_t} tokens held out (the step block): {} ({} fit, {} val)", held_out.len(),
                 (0..ex.rows.len()).filter(|&i| long(i) && ex.rows[i].fit).count(), (0..ex.rows.len()).filter(|&i| long(i) && !ex.rows[i].fit).count()));
    let mut rng = ChaCha20Rng::seed_from_u64(cfg.seed.rem_euclid(1 << 62) as u64 * 1_000_003 + 7);
    let keep_p = 1.0 - cfg.drop;
    let scale = 1.0 / keep_p;
    let mut picker = PickState::new(cfg.pick, cfg.epochs);
    let mut epochs = Vec::new();
    let mut steps = 0usize;
    let mut host_w: Vec<Vec<f32>> = Vec::new();
    let every = std::env::var("NANO_F1_PROGRESS_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(500usize);
    let (t0_sit, mut rows_done) = (std::time::Instant::now(), 0usize);
    for ep in 1..=cfg.epochs {
        let order = crate::keep::order::shuffled(fit.len(), cfg.seed, ep as u64);
        let mut pending = 0usize;
        for (k, &oi) in order.iter().enumerate() {
            let i = fit[oi];
            let r = &ex.rows[i];
            let ids = if draw(&mut rng) < 0.5 { &ex.ids_kind[i] } else { &ex.ids_bare[i] };
            let m: Option<Vec<f64>> = (cfg.drop > 0.0).then(|| (0..h).map(|_| if draw(&mut rng) < keep_p { scale } else { 0.0 }).collect());
            let z = row_z(&mut tape, &body, &lr, &tables, be.pool, ids, (&nm, &isd), m.as_deref(), &p[..6])?;
            let l = batch_loss(&mut tape, &z, &[r], &lt, cfg.route_w)?;
            tape.dev.backward(&Op::Add, &[&lacc, &l], &l, &[Some(&lacc), None])?;
            tape.backward(&l, None)?;
            for (j, t) in p.iter().enumerate() {
                if let Some(g) = tape.grad(t) {
                    tape.dev.backward(&Op::Add, &[&acc[j], &g], &g, &[Some(&acc[j]), None])?;
                }
            }
            tape.end_step()?;
            if let Some(vk) = as_vk(&mut tape.dev) {
                vk.settle()?;
            }
            pending += 1;
            if pending == cfg.accumulate || k + 1 == order.len() {
                step_all(&mut tape, &p, &acc, &mut opt, dstep.as_mut(), cfg, &claims, &names, &mut host_w)?;
                pending = 0;
                steps += 1;
            }
            rows_done += 1;
            if every > 0 && (k + 1) % every == 0 {
                let el = t0_sit.elapsed().as_secs_f64();
                let left = (cfg.epochs * order.len()).saturating_sub(rows_done) as f64 * el / rows_done as f64;
                log(&format!("  epoch {ep}/{} rows {}/{} steps {steps} · {:.1} ms a row · {:.1} s in, ~{left:.0} s to the last row", cfg.epochs, k + 1, order.len(), el * 1e3 / rows_done as f64, t0.elapsed().as_secs_f64()));
            }
        }
        let loss_sum = tape.read(&lacc)?[0];
        tape.dev.upload(&lacc, &[0.0])?;
        let (acc_v, bal) = val_read(&mut tape, &body, &lr, &tables, be.pool, (&nm, &isd), &p[..6], ex, max_t)?;
        let loss = loss_sum * 8.0 / fit.len().max(1) as f64;
        log(&format!("attr epoch {ep} loss {loss:.4} val_route_acc {acc_v:.3} val_route_bal {bal:.3} ({:.1} s)", t0.elapsed().as_secs_f64()));
        epochs.push(json!({"epoch": ep, "loss": loss, "val_route_acc": acc_v, "val_route_bal": bal}));
        picker.observe(ep, acc_v, bal, || p.iter().map(|t| Ok(tape.read(t)?)).collect())?;
    }
    let (head, pick) = picker.finish(|| p.iter().map(|t| Ok(tape.read(t)?.iter().map(|&v| v as f32).collect())).collect())?;
    for (t, w) in p.iter().zip(&head) {
        tape.dev.upload(t, &w.iter().map(|&v| v as f64).collect::<Vec<_>>())?;
    }
    let (acc_v, bal) = val_read(&mut tape, &body, &lr, &tables, be.pool, (&nm, &isd), &p[..6], ex, max_t)?;
    let wall = t0.elapsed().as_secs_f64();
    let b_max = head[6..].iter().zip(&names[6..]).filter(|(_, n)| n.ends_with("_B")).flat_map(|(w, _)| w.iter()).fold(0.0f32, |m, v| m.max(v.abs()));
    log(&format!("f1 pick {pick} val_route_acc {acc_v:.3} val_route_bal {bal:.3} steps {steps} wall {wall:.1} s · lora_route |B| max {b_max:.3e}"));
    let sheet = json!({
        "schema": "nano.route_attr.rust-body-sit.v1", "seed": cfg.seed, "epochs": cfg.epochs, "lr": cfg.lr, "wd": cfg.wd, "drop": cfg.drop,
        "route_w": cfg.route_w, "accumulate": cfg.accumulate, "mask": format!("{:?}", cfg.mode), "fresh_head": cfg.fresh_head, "route_attr_keep_claim": [claimed, n_attr],
        "lora_route": {"tensors": shapes.len() - 6, "params": n_lora, "r": lora::R, "alpha": lora::ALPHA, "first_sit_free": true, "b_abs_max": b_max},
        "pool": format!("{:?}", be.pool), "body": "f32 on the tape (our own; never the export's bf16 features)",
        "fit": fit.len(), "max_t": max_t, "ckpt": format!("{:?}", ckpt()), "held_out_long": held_out, "pick": pick,
        "val_route_acc": acc_v, "val_route_bal": bal, "steps": steps, "wall_s": wall, "per_epoch": epochs, "step": if dstep.is_some() { "device" } else { "host" },
        "export_keep": ex.meta["keep"], "export_profile": ex.meta["profile"], "rng": "ChaCha20 (the sit's own; never torch's draws)",
    });
    let names_out = names;
    Ok(Sat { head: head.clone(), sheet: json!({"sheet": sheet, "names": names_out, "shapes": shapes}) })
}

#[allow(clippy::too_many_arguments)]
fn step_all<D: Device + 'static>(
    tape: &mut Tape<D>,
    p: &[Tensor],
    acc: &[Tensor],
    opt: &mut AdamW,
    ds: Option<&mut DevAdam>,
    cfg: &Walk,
    claims: &BTreeMap<String, Vec<bool>>,
    names: &[String],
    host_w: &mut Vec<Vec<f32>>,
) -> Result<()> {
    if let (Some(ds), Some(vk)) = (ds, as_vk(&mut tape.dev)) {
        let c = opt.next_consts(cfg.lr);
        ds.step(vk, p, acc, &cfg.mode, c)?;
        vk.settle()?;
        return Ok(());
    }
    if host_w.is_empty() {
        *host_w = p.iter().map(|t| Ok(tape.read(t)?.iter().map(|&v| v as f32).collect())).collect::<Result<_>>()?;
    }
    let mut grads: Vec<Vec<f32>> = acc.iter().map(|a| Ok(tape.read(a)?.iter().map(|&v| v as f32).collect())).collect::<Result<_>>()?;
    for (g, n) in grads.iter_mut().zip(names) {
        if let Some(c) = claims.get(n) {
            sit_mask::apply(&cfg.mode, c, g);
        }
    }
    {
        let mut ws: Vec<&mut [f32]> = host_w.iter_mut().map(|v| v.as_mut_slice()).collect();
        let gs: Vec<&[f32]> = grads.iter().map(|g| g.as_slice()).collect();
        opt.step(&mut ws, &gs, cfg.lr);
    }
    for (t, w) in p.iter().zip(host_w.iter()) {
        tape.dev.upload(t, &w.iter().map(|&v| v as f64).collect::<Vec<_>>())?;
    }
    for a in acc {
        tape.dev.upload(a, &vec![0.0; a.numel()])?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn val_read<D: Device + 'static>(
    tape: &mut Tape<D>,
    body: &Body,
    lr: &WellLora,
    tables: &Tables,
    how: Pool,
    norm: (&Tensor, &Tensor),
    head: &[Tensor],
    ex: &Export,
    max_t: usize,
) -> Result<(f64, f64)> {
    let (mut hit, mut n) = (0usize, 0usize);
    let mut rec: BTreeMap<i64, (usize, usize)> = BTreeMap::new();
    for (i, r) in ex.rows.iter().enumerate() {
        if r.fit || ex.ids_bare[i].len().max(ex.ids_kind[i].len()) > max_t {
            continue;
        }
        let z = row_z(tape, body, lr, tables, how, &ex.ids_bare[i], norm, None, head)?;
        let zv = tape.read(&z)?;
        tape.end_step()?;
        if let Some(vk) = as_vk(&mut tape.dev) {
            vk.settle()?;
        }
        let ok = ex.argmax_table[argmax_combo(&zv[..OUT])] == r.label;
        hit += ok as usize;
        n += 1;
        let e = rec.entry(r.label).or_default();
        e.0 += ok as usize;
        e.1 += 1;
    }
    let bal = rec.values().map(|(a, b)| *a as f64 / *b as f64).sum::<f64>() / rec.len().max(1) as f64;
    Ok((hit as f64 / n.max(1) as f64, bal))
}

/// The sat route_attr and lora_route as safetensors (the Python reference lays them on the keep): route_attr.* f32, route_attr_on 1,
/// lora_route.<name> f32, lora_route_on 1.
pub fn write_body_head(path: &Path, names: &[String], shapes: &[Vec<usize>], head: &[Vec<f32>], sheet: &Value) -> Result<()> {
    let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = names.iter().zip(shapes).zip(head).map(|((n, s), w)| (n.clone(), s.clone(), w.clone())).collect();
    entries.push(("route_attr_on".into(), vec![1], vec![1.0]));
    entries.push(("lora_route_on".into(), vec![1], vec![1.0]));
    attr::write_entries(path, &entries, sheet)
}

const _: usize = COMBOS;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuDevice;

    fn tiny_cfg() -> Cfg {
        Cfg { vocab: 40, hidden: 16, layers: 4, heads: 2, kv_heads: 2, head_dim: 8, ffn: 24, eps: 1e-5, theta: 10000.0, qk_norm: false }
    }

    fn tiny_body(cfg: &Cfg) -> BTreeMap<String, tensors::T64> {
        let mut s = 9u64;
        let mut w = BTreeMap::new();
        for n in cfg.names() {
            let shape = cfg.shape(&n).unwrap();
            let k: usize = shape.iter().product();
            let data = (0..k)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    if n.ends_with("norm.weight") { 1.0 } else { ((s >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 0.2 }
                })
                .collect();
            w.insert(n, tensors::T64 { shape, data });
        }
        w
    }

    fn tiny() -> (Export, BodyExport) {
        let mut ex = attr::tests::tiny_export(40, 16);
        ex.ids_bare = (0..40).map(|i| (0..(5 + i % 4)).map(|j| ((i * 7 + j * 3) % 39 + 1) as u32).collect()).collect();
        ex.ids_kind = ex.ids_bare.iter().map(|v| v.iter().map(|x| (x + 1) % 39 + 1).chain([2]).collect()).collect();
        let cfg = tiny_cfg();
        let be = BodyExport { weights: tiny_body(&cfg), cfg, pool: Pool::Mean };
        (ex, be)
    }

    /// the body sit on the CPU tape: route_attr's claim held under a plain mask, lora_route moves off B = 0, the loss falls, one
    /// seed repeats, and the body itself never moves (it has no grad)
    #[test]
    fn the_body_sit_moves_only_its_own() {
        let (ex, be) = tiny();
        let cfg = Walk { epochs: 4, lr: 3e-3, route_w: 0.25, drop: 0.1, mode: sit_mask::Mode::Plain { density: 0.5 }, pick: attr::AttrPick::Last, ..Walk::default() };
        let a = sit_body(CpuDevice::<f32>::new(), &ex, &be, &cfg, &mut |_| {}).unwrap();
        let b = sit_body(CpuDevice::<f32>::new(), &ex, &be, &cfg, &mut |_| {}).unwrap();
        assert_eq!(a.head, b.head, "one seed, one sit");
        let names: Vec<String> = serde_json::from_value(a.sheet["names"].clone()).unwrap();
        let bmax = a.head[6..].iter().zip(&names[6..]).filter(|(_, n)| n.ends_with("_B")).flat_map(|(w, _)| w.iter()).fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(bmax > 0.0, "lora_route learns off B = 0");
        let l: Vec<f64> = a.sheet["sheet"]["per_epoch"].as_array().unwrap().iter().map(|e| e["loss"].as_f64().unwrap()).collect();
        assert!(l.last().unwrap() < &l[0], "loss falls: {l:?}");
        // the plain mask holds route_attr's claim byte for byte
        let sh = attr::shapes(16);
        let ps: Vec<sit_mask::Param> = (0..6).map(|i| sit_mask::Param { name: &names[i], shape: &sh[i], data: &ex.keep[i], trainable: true }).collect();
        let claims = sit_mask::build(&cfg.mode, &ps, &names[..6].iter().cloned().collect());
        for (i, n) in names[..6].iter().enumerate() {
            if let Some(c) = claims.get(n) {
                for j in 0..c.len() {
                    if c[j] {
                        assert_eq!(a.head[i][j].to_bits(), ex.keep[i][j].to_bits(), "{n}[{j}] claimed and moved");
                    }
                }
            }
        }
    }

    /// at B = 0 the route's first forward is the keep body's: the adapter adds nothing until it learns
    #[test]
    fn b0_reads_the_keep_body() {
        let (ex, be) = tiny();
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = Body::load(&mut tape, be.cfg.clone(), &be.weights, "", DType::F32, false).unwrap();
        let lr = WellLora::birth(&mut tape, &be.cfg, 3).unwrap();
        let tables = Tables::new(16, be.cfg.head_dim, be.cfg.theta, Dtype::F32);
        let a = body.encode_well(&mut tape, &ex.ids_bare[0], &tables, "a", Some(&lr)).unwrap();
        let k = body.encode(&mut tape, &ex.ids_bare[0], &tables, "k").unwrap();
        assert_eq!(tape.read(&a).unwrap(), tape.read(&k).unwrap());
    }

    #[test]
    fn the_body_head_file_carries_both_and_their_switches() {
        let (ex, be) = tiny();
        let cfg = Walk { epochs: 1, ..Walk::default() };
        let s = sit_body(CpuDevice::<f32>::new(), &ex, &be, &cfg, &mut |_| {}).unwrap();
        let names: Vec<String> = serde_json::from_value(s.sheet["names"].clone()).unwrap();
        let shapes: Vec<Vec<usize>> = serde_json::from_value(s.sheet["shapes"].clone()).unwrap();
        let d = std::env::temp_dir().join(format!("f1-body-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("h.safetensors");
        write_body_head(&p, &names, &shapes, &s.head, &s.sheet["sheet"]).unwrap();
        let t = tensors::read(&p).unwrap();
        assert_eq!(tensors::get(&t, "lora_route_on").unwrap().data, vec![1.0]);
        assert_eq!(tensors::get(&t, "route_attr_on").unwrap().data, vec![1.0]);
        assert!(t.keys().any(|k| k.starts_with("lora_route.b2_qkv_A")));
        std::fs::remove_dir_all(d).ok();
    }
}
