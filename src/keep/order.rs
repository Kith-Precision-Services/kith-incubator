//! The order: which tasks a step takes, and every draw a step or its checkpoint read makes, a function of (seed, step)
//! alone, so a resumed run takes and draws what the unbroken one would have (the Python reference, seed_step).

use std::collections::HashMap;

use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

/// what draws: 0 a step's rollouts, 1 its checkpoint read (the Python door's `what`)
pub const DRAW_ROLLOUTS: u64 = 0;
pub const DRAW_CKPT_READ: u64 = 1;

fn seed_u64(v: i128) -> u64 {
    v.rem_euclid(1i128 << 63) as u64
}

/// the generator for what `what` draws at `step`, seeded from the run's seed and the step alone: no draw depends on how
/// the run got here. The same formula as the Python reference; the stream is ChaCha20 (the Python door's was a twister)
pub fn seed_step(seed: i64, step: u64, what: u64) -> ChaCha20Rng {
    ChaCha20Rng::seed_from_u64(seed_u64(
        seed as i128 * 1_000_003 + step as i128 * 17 + what as i128,
    ))
}

/// an unbiased draw in [0, n), by rejection, so the stream is the same on every build
fn below(rng: &mut ChaCha20Rng, n: u64) -> u64 {
    let zone = u64::MAX - (u64::MAX % n + 1) % n;
    loop {
        let v = rng.next_u64();
        if v <= zone {
            return v % n;
        }
    }
}

/// the tasks 0..n dealt in a seeded order for an epoch (Fisher-Yates over ChaCha20, seeded seed*1000 + epoch)
pub fn shuffled(n: usize, seed: i64, epoch: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = ChaCha20Rng::seed_from_u64(seed_u64(seed as i128 * 1000 + epoch as i128));
    for i in (1..n).rev() {
        let j = below(&mut rng, i as u64 + 1) as usize;
        order.swap(i, j);
    }
    order
}

/// A family cap on a step: at most `cap` tasks of one family. `family[i]` is task i's family; an empty slice or a cap of 0
/// is no cap.
pub struct FamilyCap<'a> {
    pub family: &'a [String],
    pub cap: usize,
}

impl<'a> FamilyCap<'a> {
    pub const NONE: FamilyCap<'static> = FamilyCap {
        family: &[],
        cap: 0,
    };
}

/// the cap a step carries: ceil(prompts * share) (0 share is no cap)
pub fn cap_of(prompts: usize, share: f64) -> usize {
    if share > 0.0 {
        (prompts as f64 * share).ceil() as usize
    } else {
        0
    }
}

/// The task indices step `step` (1-based) takes, a function of the step alone: epochs dealt in `order_of(epoch)` (a seeded
/// shuffle by default), read straight through. With a cap, a step takes at most `cap` tasks of one family; one passed
/// over waits at the front for the next step. Walked from step 1, so a resumed run takes what the unbroken one would have.
pub fn picked_for(
    n: usize,
    step: u64,
    prompts: usize,
    seed: i64,
    order_of: Option<&dyn Fn(u64) -> Vec<usize>>,
    cap: &FamilyCap,
) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    let deal = |e: u64| {
        order_of
            .map(|f| f(e))
            .unwrap_or_else(|| shuffled(n, seed, e))
    };
    let capped = cap.cap > 0 && !cap.family.is_empty();
    let (mut epoch, mut pos, mut cur) = (0u64, 0usize, deal(0));
    let mut waiting: Vec<usize> = Vec::new();
    let mut picked: Vec<usize> = Vec::new();
    for _ in 0..step {
        picked = Vec::new();
        let mut held: Vec<usize> = Vec::new();
        let mut count: HashMap<&str, usize> = HashMap::new();
        let mut passed = 0usize;
        // never starve a step: once everything has been passed over, a task fits regardless
        let fits = |i: usize, count: &HashMap<&str, usize>, passed: usize| {
            !capped
                || count.get(cap.family[i].as_str()).copied().unwrap_or(0) < cap.cap
                || passed > n
        };
        for i in waiting.drain(..) {
            if picked.len() < prompts && fits(i, &count, passed) {
                picked.push(i);
                if capped {
                    *count.entry(cap.family[i].as_str()).or_insert(0) += 1;
                }
            } else {
                held.push(i);
            }
        }
        while picked.len() < prompts {
            if pos >= cur.len() {
                epoch += 1;
                pos = 0;
                cur = deal(epoch);
            }
            let i = cur[pos];
            pos += 1;
            if fits(i, &count, passed) {
                picked.push(i);
                if capped {
                    *count.entry(cap.family[i].as_str()).or_insert(0) += 1;
                }
            } else {
                held.push(i);
                passed += 1;
            }
        }
        waiting = held;
    }
    picked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_order_is_a_function_of_the_step_alone() {
        let a: Vec<_> = (1..=8)
            .map(|s| picked_for(5, s, 3, 7, None, &FamilyCap::NONE))
            .collect();
        let b: Vec<_> = (1..=8)
            .map(|s| picked_for(5, s, 3, 7, None, &FamilyCap::NONE))
            .collect();
        assert_eq!(a, b);
        let flat: Vec<usize> = a[..5].iter().flatten().copied().collect();
        for e in 0..3 {
            let mut ep = flat[e * 5..(e + 1) * 5].to_vec();
            ep.sort();
            assert_eq!(ep, vec![0, 1, 2, 3, 4], "every epoch takes each task once");
        }
    }

    #[test]
    fn no_family_takes_more_than_its_cap_of_a_step_and_the_order_is_still_the_steps() {
        let mut fam: Vec<String> = Vec::new();
        for (name, k) in [("cedar", 12), ("fga", 3), ("fin", 2), ("board", 3)] {
            fam.extend(std::iter::repeat_n(name.to_string(), k));
        }
        let cap = FamilyCap {
            family: &fam,
            cap: 3,
        }; // ceil(8 / 3)
        let mut seen = std::collections::BTreeSet::new();
        for step in 1..=12 {
            let got = picked_for(fam.len(), step, 8, 5, None, &cap);
            assert_eq!(got.len(), 8);
            for f in ["cedar", "fga", "fin", "board"] {
                assert!(
                    got.iter().filter(|&&i| fam[i] == f).count() <= 3,
                    "step {step} family {f}"
                );
            }
            assert_eq!(got, picked_for(fam.len(), step, 8, 5, None, &cap));
            seen.extend(got);
        }
        assert_eq!(
            seen.len(),
            fam.len(),
            "every task still taken; Cedar's wait their turn"
        );
    }

    #[test]
    fn a_shuffle_is_a_permutation_that_a_seed_and_an_epoch_fix() {
        let a = shuffled(50, 3, 0);
        let mut s = a.clone();
        s.sort();
        assert_eq!(s, (0..50).collect::<Vec<_>>());
        assert_eq!(a, shuffled(50, 3, 0));
        assert_ne!(a, shuffled(50, 3, 1));
        assert_ne!(a, shuffled(50, 4, 0));
    }

    #[test]
    fn seed_step_is_the_steps_and_what_alone() {
        let draw = |seed, step, what| seed_step(seed, step, what).next_u64();
        assert_eq!(draw(7, 3, 0), draw(7, 3, 0));
        assert_ne!(draw(7, 3, 0), draw(7, 4, 0));
        assert_ne!(draw(7, 3, DRAW_ROLLOUTS), draw(7, 3, DRAW_CKPT_READ));
        assert_ne!(draw(7, 3, 0), draw(8, 3, 0));
    }

    #[test]
    fn an_empty_deal_is_empty_and_a_cap_with_no_family_is_none() {
        assert!(picked_for(0, 3, 4, 1, None, &FamilyCap::NONE).is_empty());
        assert_eq!(cap_of(8, 1.0 / 3.0), 3);
        assert_eq!(cap_of(8, 0.0), 0);
    }
}
