//! One generic sit runner (`run_sit`) for all Nano legs (`NanoLeg`).
//!
//! Composes seeded ordering, batching/accumulation, `Stepper` (AdamW + magnitude-mask sit_mask + protect_linear +
//! clip_grad_norm), checkpoint selection (`AvgSecondHalf`, `BestMetric`, `BestGoodWithHalt`, `Last`),
//! post-pick calibration/buffers, and safetensors + JSON sheet emission.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use anyhow::{bail, Context, Result};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;
use serde_json::{json, Value};

use super::attr::{as_vk, write_entries};
use super::sit_mask;
use super::stepper::{ProtectSpace, StepCfg, Stepper};
use crate::core::{DType, Device, Life, Tape, Tensor};

/// Declaration of one trainable parameter owned by a `NanoLeg`.
#[derive(Clone, Debug)]
pub struct ParamSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub init: Vec<f32>,
    /// Name of the keep tensor this parameter claims from under magnitude-mask (None => first-sit free, no claim).
    pub claim_src: Option<String>,
}

/// How the runner chooses the final head across epochs.
#[derive(Clone, Debug)]
pub enum PickPolicy {
    /// Mean of weights over epochs `> epochs / 2` (route_attr).
    AvgSecondHalf,
    /// Lexicographically highest `EvalReport::score` (patience = 0 disables early stop).
    BestMetric { patience: usize, min_delta: f64 },
    /// Highest `score` among epochs with `halt_why.is_empty()`; halts on first non-empty `halt_why` (lora_well).
    BestGoodWithHalt,
    /// Last epoch's weights.
    Last,
}

/// Result of one epoch's validation read.
#[derive(Clone, Debug)]
pub struct EvalReport {
    /// Lexicographic comparison key (higher is better; negate losses).
    pub score: Vec<f64>,
    /// Non-empty reasons halt `BestGoodWithHalt`.
    pub halt_why: Vec<String>,
    /// Per-epoch JSON metrics logged and recorded in the sit sheet.
    pub metrics: Value,
}

/// Runner configuration shared across all legs.
#[derive(Clone, Debug)]
pub struct SitCfg {
    pub epochs: usize,
    /// 0 = full batch (every train row in one step); > 0 = mini-batch size.
    pub batch_size: usize,
    /// Number of batches per optimizer step (default 1).
    pub accumulate: usize,
    pub seed: i64,
    pub log_every: usize,
    pub step: StepCfg,
    pub pick: PickPolicy,
}

impl Default for SitCfg {
    fn default() -> Self {
        Self {
            epochs: 100,
            batch_size: 0,
            accumulate: 1,
            seed: 0,
            log_every: 25,
            step: StepCfg::default(),
            pick: PickPolicy::BestMetric { patience: 0, min_delta: 0.0 },
        }
    }
}

/// A Nano leg plugs into `run_sit` by implementing this trait — no leg writes its own sit loop.
pub trait NanoLeg {
    fn leg_name(&self) -> &'static str;
    fn schema(&self) -> &'static str;
    fn param_specs(&self) -> Vec<ParamSpec>;
    fn protect_spaces(&self) -> Vec<ProtectSpace> {
        Vec::new()
    }
    /// True for urgency legs matching the Python reference (`round(d * numel) == 0` => unclaimed).
    fn exact_round_claims(&self) -> bool {
        false
    }
    /// Optional whole-tensor parameter indices to freeze bit-for-bit at init across all steps
    /// (e.g. `PROTECT_NORMS` LayerNorms when `protect_spaces()` is non-empty).
    fn frozen_param_indices(&self) -> Vec<usize> {
        Vec::new()
    }
    /// Optional custom mini-batch partitioning for epoch `ep` (e.g. ask-grouped batches for within-ask ranking).
    fn train_batches(&self, _cfg: &SitCfg, _ep: usize) -> Option<Vec<Vec<usize>>> {
        None
    }
    fn n_train(&self) -> usize;
    /// Forward + backward + grad accumulation into `stepper.acc` for one batch; returns scalar batch loss.
    fn step_batch<D: Device + 'static>(
        &mut self,
        tape: &mut Tape<D>,
        params: &[Tensor],
        stepper: &Stepper,
        batch: &[usize],
        rng: &mut ChaCha20Rng,
    ) -> Result<f64>;
    /// Validation read at the end of an epoch (no dropout, no grad).
    fn eval<D: Device + 'static>(&mut self, tape: &mut Tape<D>, params: &[Tensor]) -> Result<EvalReport>;
    /// Post-pick buffers, calibration scalars (e.g. `*_temp`, `score_trim_tilt`), switches (`*_on`), and extra sheet fields.
    fn finalize<D: Device + 'static>(
        &mut self,
        tape: &mut Tape<D>,
        params: &[Tensor],
    ) -> Result<(Vec<(String, Vec<usize>, Vec<f32>)>, Value)>;
}

/// Final output of `run_sit`: all safetensors entries (trained params + switches/buffers) and the JSON sheet.
pub struct SatOut {
    pub params: Vec<Vec<f32>>,
    pub entries: Vec<(String, Vec<usize>, Vec<f32>)>,
    pub sheet: Value,
}

impl SatOut {
    pub fn write(&self, out_safetensors: &Path) -> Result<()> {
        write_entries(out_safetensors, &self.entries, &self.sheet)?;
        let json_path = out_safetensors.with_extension("json");
        std::fs::write(&json_path, serde_json::to_string_pretty(&self.sheet)?)
            .with_context(|| format!("write {}", json_path.display()))?;
        Ok(())
    }
}

/// Lexicographic comparison: is `cand` strictly better than `best`?
/// Rejects any `cand` containing `NaN` even when `best` is empty. When `min_delta > 0`, an unmet improvement
/// at coordinate 0 immediately returns `false` (never falling through to tie-breakers).
pub(crate) fn beats(cand: &[f64], best: &[f64], min_delta: f64) -> bool {
    if cand.is_empty() || cand.iter().any(|v| v.is_nan()) {
        return false;
    }
    if best.is_empty() {
        return true;
    }
    for (i, (&c, &b)) in cand.iter().zip(best).enumerate() {
        if b.is_nan() {
            return true;
        }
        if i == 0 && min_delta > 0.0 {
            return c > b + min_delta;
        }
        if c > b + 1e-12 {
            return true;
        }
        if c < b - 1e-12 {
            return false;
        }
    }
    false
}

/// Pack training row indices `0..groups.len()` into shuffled mini-batches of up to `batch_size`
/// while keeping every non-empty ask group intact in the same batch. Ungrouped rows (`""`) form
/// independent singleton buckets so they are never clumped together.
pub fn grouped_train_batches(groups: &[&str], batch_size: usize, seed: i64, ep: usize) -> Option<Vec<Vec<usize>>> {
    if batch_size == 0 || batch_size >= groups.len() {
        return None;
    }
    let mut by_group: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    for (bi, &g) in groups.iter().enumerate() {
        if g.is_empty() {
            buckets.push(vec![bi]);
        } else {
            by_group.entry(g).or_default().push(bi);
        }
    }
    buckets.extend(by_group.into_values());
    let g_order = crate::keep::order::shuffled(buckets.len(), seed, ep as u64);
    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    for gi in g_order {
        let g = &buckets[gi];
        if !cur.is_empty() && cur.len() + g.len() > batch_size {
            batches.push(std::mem::take(&mut cur));
        }
        cur.extend_from_slice(g);
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    Some(batches)
}

/// Execute one complete Nano sit on `dev` (CPU or Vulkan) for any `NanoLeg`.
pub fn run_sit<D: Device + 'static, L: NanoLeg>(
    dev: D,
    leg: &mut L,
    cfg: &SitCfg,
    log: &mut dyn FnMut(&str),
) -> Result<SatOut> {
    let mut tape = Tape::new(dev);
    if let Some(vk) = as_vk(&mut tape.dev) {
        vk.record = std::env::var("INCUBATOR_VK_RECORD").as_deref() != Ok("0");
    }
    let specs = leg.param_specs();
    let names: Vec<String> = specs.iter().map(|s| s.name.clone()).collect();
    let shapes: Vec<Vec<usize>> = specs.iter().map(|s| s.shape.clone()).collect();
    let inits: Vec<Vec<f32>> = specs.iter().map(|s| s.init.clone()).collect();
    let mut params = Vec::with_capacity(specs.len());
    for (i, s) in specs.iter().enumerate() {
        let data: Vec<f64> = s.init.iter().map(|&v| v as f64).collect();
        params.push(tape.leaf(&format!("nano.p.{i}.{}", s.name), &s.shape, DType::F32, &data, Life::Persistent, true)?);
    }

    // magnitude-mask claims: only parameters whose `claim_src` is Some(..) are claimed from their init weights.
    let mask_params: Vec<sit_mask::Param> = specs
        .iter()
        .map(|s| sit_mask::Param { name: &s.name, shape: &s.shape, data: &s.init, trainable: s.claim_src.is_some() })
        .collect();
    let loaded: HashSet<String> = specs.iter().filter_map(|s| s.claim_src.clone()).collect();
    let claims = if leg.exact_round_claims() {
        sit_mask::build_exact_round(&cfg.step.mode, &mask_params, &loaded)
    } else {
        sit_mask::build(&cfg.step.mode, &mask_params, &loaded)
    };
    let claimed: usize = claims.values().map(|c| c.iter().filter(|&&b| b).count()).sum();
    let total_params: usize = shapes.iter().map(|s| s.iter().product::<usize>()).sum();
    let protect = leg.protect_spaces();
    log(&format!(
        "{}: params={} tensors={} sit_mask={:?} keep_claim={claimed}/{total_params} protect={}",
        leg.leg_name(),
        total_params,
        specs.len(),
        cfg.step.mode,
        protect.len()
    ));

    let mut stepper = Stepper::new(&mut tape, &params, names.clone(), &inits, claims, protect, &cfg.step)?;
    stepper.freeze_params(&leg.frozen_param_indices(), &inits)?;
    let n_train = leg.n_train();
    let mut rng = ChaCha20Rng::seed_from_u64(cfg.seed.rem_euclid(1 << 62) as u64 * 1_000_003 + 7);
    let avg_from = cfg.epochs / 2 + 1;
    let mut avg_sum: Option<Vec<Vec<f64>>> = None;
    let mut avg_n = 0usize;
    let mut best_score: Vec<f64> = Vec::new();
    let mut best_weights: Option<Vec<Vec<f32>>> = match cfg.pick {
        PickPolicy::BestMetric { .. } => Some(inits.clone()),
        _ => None,
    };
    let mut best_ep = 0usize;
    let mut bad_epochs = 0usize;
    let mut halted_at: Option<usize> = None;
    let mut per_epoch = Vec::new();
    let t0 = std::time::Instant::now();
    let accum = cfg.accumulate.max(1);

    for ep in 1..=cfg.epochs {
        let mut loss_tot = 0.0f64;
        let mut n_batches = 0usize;
        if let Some(custom_batches) = leg.train_batches(cfg, ep) {
            let mut pending = 0usize;
            for chunk in &custom_batches {
                if chunk.is_empty() {
                    continue;
                }
                loss_tot += leg.step_batch(&mut tape, &params, &stepper, chunk, &mut rng)?;
                n_batches += 1;
                pending += 1;
                if pending == accum {
                    stepper.step(&mut tape, &params, &cfg.step)?;
                    pending = 0;
                }
            }
            if pending > 0 {
                stepper.step(&mut tape, &params, &cfg.step)?;
            }
        } else if cfg.batch_size == 0 || cfg.batch_size >= n_train {
            let all: Vec<usize> = (0..n_train).collect();
            loss_tot += leg.step_batch(&mut tape, &params, &stepper, &all, &mut rng)?;
            n_batches = 1;
            stepper.step(&mut tape, &params, &cfg.step)?;
        } else {
            let order = crate::keep::order::shuffled(n_train, cfg.seed, ep as u64);
            let mut pending = 0usize;
            for chunk in order.chunks(cfg.batch_size) {
                loss_tot += leg.step_batch(&mut tape, &params, &stepper, chunk, &mut rng)?;
                n_batches += 1;
                pending += 1;
                if pending == accum {
                    stepper.step(&mut tape, &params, &cfg.step)?;
                    pending = 0;
                }
            }
            if pending > 0 {
                stepper.step(&mut tape, &params, &cfg.step)?;
            }
        }
        let mean_loss = loss_tot / n_batches.max(1) as f64;
        let ev = leg.eval(&mut tape, &params)?;
        per_epoch.push(json!({ "epoch": ep, "loss": mean_loss, "eval": ev.metrics }));

        if cfg.log_every > 0 && (ep == 1 || ep == cfg.epochs || ep % cfg.log_every == 0) {
            log(&format!("{} ep {ep}/{} loss={mean_loss:.4} eval={} ({:.1}s)", leg.leg_name(), cfg.epochs, ev.metrics, t0.elapsed().as_secs_f64()));
        }

        match cfg.pick {
            PickPolicy::AvgSecondHalf => {
                if ep >= avg_from {
                    let w = stepper.read_weights(&mut tape, &params)?;
                    let w64: Vec<Vec<f64>> = w.into_iter().map(|v| v.into_iter().map(|x| x as f64).collect()).collect();
                    avg_sum = Some(match avg_sum {
                        None => w64,
                        Some(a) => a.into_iter().zip(w64).map(|(x, y)| x.into_iter().zip(y).map(|(u, v)| u + v).collect()).collect(),
                    });
                    avg_n += 1;
                }
            }
            PickPolicy::BestMetric { patience, min_delta } => {
                if beats(&ev.score, &best_score, min_delta) {
                    best_score = ev.score.clone();
                    best_weights = Some(stepper.read_weights(&mut tape, &params)?);
                    best_ep = ep;
                    bad_epochs = 0;
                } else {
                    bad_epochs += 1;
                    if patience > 0 && bad_epochs >= patience {
                        log(&format!("{} early stop patience={patience} best@{best_ep}", leg.leg_name()));
                        break;
                    }
                }
            }
            PickPolicy::BestGoodWithHalt => {
                if ev.halt_why.is_empty() {
                    if beats(&ev.score, &best_score, 0.0) {
                        best_score = ev.score.clone();
                        best_weights = Some(stepper.read_weights(&mut tape, &params)?);
                        best_ep = ep;
                    }
                } else {
                    log(&format!("{} HALT ep={ep}: {:?}", leg.leg_name(), ev.halt_why));
                    halted_at = Some(ep);
                    break;
                }
            }
            PickPolicy::Last => {}
        }
    }

    let picked_weights: Vec<Vec<f32>> = match cfg.pick {
        PickPolicy::AvgSecondHalf => {
            let a = avg_sum.context("AvgSecondHalf collected no epochs")?;
            a.into_iter().map(|w| w.into_iter().map(|v| (v / avg_n as f64) as f32).collect()).collect()
        }
        PickPolicy::BestMetric { .. } => best_weights.unwrap_or_else(|| inits.clone()),
        PickPolicy::BestGoodWithHalt => match best_weights {
            Some(w) => w,
            None => bail!("{}: BestGoodWithHalt had zero good epochs (halted_at={halted_at:?})", leg.leg_name()),
        },
        PickPolicy::Last => stepper.read_weights(&mut tape, &params)?,
    };
    stepper.load_weights(&mut tape, &params, &picked_weights)?;
    let final_eval = leg.eval(&mut tape, &params)?;
    let (extra_entries, extra_sheet) = leg.finalize(&mut tape, &params)?;

    let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = names
        .iter()
        .zip(&shapes)
        .zip(&picked_weights)
        .map(|((n, s), w)| (n.clone(), s.clone(), w.clone()))
        .collect();
    entries.extend(extra_entries);

    let wall_s = t0.elapsed().as_secs_f64();
    let sheet = json!({
        "schema": leg.schema(),
        "leg": leg.leg_name(),
        "seed": cfg.seed,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "accumulate": accum,
        "lr": cfg.step.lr,
        "wd": cfg.step.wd,
        "max_grad_norm": cfg.step.max_grad_norm,
        "mask": format!("{:?}", cfg.step.mode),
        "keep_claim": [claimed, total_params],
        "restore_masked": cfg.step.restore_masked,
        "best_epoch": best_ep,
        "halted_at": halted_at,
        "steps": stepper.steps_taken,
        "step_on": if stepper.is_device_step() { "device" } else { "host" },
        "wall_s": wall_s,
        "final_eval": final_eval.metrics,
        "extra": extra_sheet,
        "per_epoch": per_epoch,
    });
    log(&format!(
        "{} DONE best@{best_ep} steps={} eval={} wall={wall_s:.2}s",
        leg.leg_name(),
        stepper.steps_taken,
        final_eval.metrics
    ));
    Ok(SatOut { params: picked_weights, entries, sheet })
}
