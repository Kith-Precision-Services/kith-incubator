//! The trainer's sit mask (magnitude-mask), as the Python reference / `apply_sit_mask` make it.
//!
//! ```text
//!   OFF ........ NANO_SIT_FIRST=1 (a head's first sit is free) or NANO_SIT_MASK=0
//!   BUILD ...... once, at sit start, for every trainable tensor of rank > 0 whose source (itself; choice_pair for a
//!                choice_pair_tie or route_pair_tie tensor) is in the keep and not all ~0 (max |w| >= 1e-8): claim = |src| >= the k-th
//!                largest |src|, k = max(1, round(d n)) by Python's round (half to even); d is the keep density
//!   PLAIN ...... NANO_SIT_MASK=1 (the default), density NANO_SIT_MASK_DENSITY (0.5): every step zeroes the
//!                claimed grad
//!   KEEP_UNLESS_NEW  NANO_SIT_MASK in (keep_unless_new, kun, 2), keep density NANO_SIT_KEEP_DENSITY (the
//!                mask density), new density NANO_SIT_NEW_DENSITY (0.5): every step zeroes the claim except where this
//!                step's |grad| is in its own top new_d; a grad whose max is under 1e-12 has its whole claim zeroed
//! ```

use std::collections::{BTreeMap, HashSet};

/// The mask's mode, read from the sit's environment.
#[derive(Clone, Debug, PartialEq)]
pub enum Mode {
    Off,
    Plain { density: f64 },
    KeepUnlessNew { keep: f64, new: f64 },
}

/// Python's `float(os.environ.get(key, default) or default)`: unset or empty reads the default; any other text is
/// parsed (an explicit "0" is 0.0), and text float() would refuse is refused by name.
fn num(get: &dyn Fn(&str) -> Option<String>, key: &str, default: f64) -> Result<f64, String> {
    match get(key) {
        Some(s) if !s.is_empty() => s.trim().parse().map_err(|_| format!("{key}={s:?} is not a number")),
        _ => Ok(default),
    }
}

impl Mode {
    /// The mode as the door reads its environment (`get` is the environment's lookup).
    pub fn from_env(get: &dyn Fn(&str) -> Option<String>) -> Result<Mode, String> {
        let mask = get("NANO_SIT_MASK").unwrap_or_else(|| "1".into());
        if get("NANO_SIT_FIRST").as_deref() == Some("1") || mask == "0" {
            return Ok(Mode::Off);
        }
        let density = num(get, "NANO_SIT_MASK_DENSITY", 0.5)?;
        Ok(if matches!(mask.trim().to_lowercase().as_str(), "keep_unless_new" | "kun" | "2") {
            Mode::KeepUnlessNew {
                keep: num(get, "NANO_SIT_KEEP_DENSITY", density)?,
                new: num(get, "NANO_SIT_NEW_DENSITY", 0.5)?,
            }
        } else {
            Mode::Plain { density }
        })
    }

    pub fn from_process_env() -> Result<Mode, String> {
        Mode::from_env(&|k| std::env::var(k).ok())
    }
}

/// The tensor a sit's claim is read from: a tie claims from the frozen keep head beside it (choice_pair_tie from choice_pair,
/// route_pair_tie from route_pair: the Python reference, regression).
pub fn keep_src_name(name: &str) -> String {
    for (tie, keep) in [("choice_pair_tie.", "choice_pair."), ("route_pair_tie.", "route_pair.")] {
        if let Some(rest) = name.strip_prefix(tie) {
            return format!("{keep}{rest}");
        }
    }
    name.to_string()
}

/// `max(1, round(d n))`, Python's round (half to even).
pub fn top_k(d: f64, n: usize) -> usize {
    ((d * n as f64).round_ties_even() as usize).max(1)
}

/// Exact `round(d n)` (half to even) without the `.max(1)` floor (the Python reference).
pub fn exact_round_k(d: f64, n: usize) -> usize {
    (d.max(0.0) * n as f64).round_ties_even() as usize
}

/// Where `|v| >= ` the k-th largest `|v|` (ties at the threshold all claimed, as torch's `mag >= thresh`), and that cut.
fn strongest_cut_k(v: &[f32], k: usize) -> (Vec<bool>, f32) {
    let mag: Vec<f32> = v.iter().map(|x| x.abs()).collect();
    let k = k.clamp(1, mag.len());
    // the k-th largest by selection, never a whole sort: its tie head is 7M grads a step, and a sort of each step's grads was most
    // of a real sit's replay (1560 steps). The value is the same either way: the k-th largest is one value whatever its ties.
    let mut sel = mag.clone();
    let (_, &mut thresh, _) = sel.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    (mag.iter().map(|&m| m >= thresh).collect(), thresh)
}

fn strongest_cut(v: &[f32], d: f64) -> (Vec<bool>, f32) {
    strongest_cut_k(v, top_k(d, v.len()))
}

/// A parameter as the sit sees it: its name, shape, values and whether it trains.
pub struct Param<'a> {
    pub name: &'a str,
    pub shape: &'a [usize],
    pub data: &'a [f32],
    pub trainable: bool,
}

/// The claims at sit start (build_sit_masks): name -> claim per element. `loaded` are the keep's tensor names.
pub fn build(mode: &Mode, params: &[Param], loaded: &HashSet<String>) -> BTreeMap<String, Vec<bool>> {
    build_with_floor(mode, params, loaded, true)
}

/// Claims matching the Python reference: skips any tensor where `round(d * numel) == 0`
/// (e.g. a 1-element bias at `d <= 0.5`, or any tensor at `d == 0.0`).
pub fn build_exact_round(mode: &Mode, params: &[Param], loaded: &HashSet<String>) -> BTreeMap<String, Vec<bool>> {
    build_with_floor(mode, params, loaded, false)
}

fn build_with_floor(mode: &Mode, params: &[Param], loaded: &HashSet<String>, min_one: bool) -> BTreeMap<String, Vec<bool>> {
    let d = match mode {
        Mode::Off => return BTreeMap::new(),
        Mode::Plain { density } => *density,
        Mode::KeepUnlessNew { keep, .. } => *keep,
    };
    let by: BTreeMap<&str, &Param> = params.iter().map(|p| (p.name, p)).collect();
    let mut out = BTreeMap::new();
    for p in params {
        if !p.trainable || p.shape.is_empty() {
            continue;
        }
        let src_name = keep_src_name(p.name);
        let Some(src) = by.get(src_name.as_str()) else { continue };
        if !loaded.contains(&src_name) && !loaded.contains(p.name) {
            continue;
        }
        if src.data.iter().fold(0.0f32, |m, x| m.max(x.abs())) < 1e-8 {
            continue;
        }
        if src.shape != p.shape {
            continue;
        }
        let k = if min_one { top_k(d, src.data.len()) } else { exact_round_k(d, src.data.len()) };
        if k == 0 {
            continue;
        }
        out.insert(p.name.to_string(), strongest_cut_k(src.data, k).0);
    }
    out
}

/// One step's mask on one tensor's grad (apply_sit_mask): plain zeroes the claim; keep_unless_new spares where this grad
/// is strong. Returns keep_unless_new's cut (the k-th largest |grad|) when it made one.
pub fn apply(mode: &Mode, claim: &[bool], grad: &mut [f32]) -> Option<f32> {
    assert_eq!(claim.len(), grad.len());
    match mode {
        Mode::Off => None,
        Mode::Plain { .. } => {
            grad.iter_mut().zip(claim).filter(|(_, &c)| c).for_each(|(g, _)| *g = 0.0);
            None
        }
        Mode::KeepUnlessNew { new, .. } => {
            if grad.iter().fold(0.0f32, |m, x| m.max(x.abs())) < 1e-12 {
                grad.iter_mut().zip(claim).filter(|(_, &c)| c).for_each(|(g, _)| *g = 0.0);
                return None;
            }
            let (strong, cut) = strongest_cut(grad, *new);
            for i in 0..grad.len() {
                if claim[i] && !strong[i] {
                    grad[i] = 0.0;
                }
            }
            Some(cut)
        }
    }
}
