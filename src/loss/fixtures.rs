//! Deterministic fixtures for the loss tests: plain data, uniform draws only (no libm), so the very same numbers can be made
//! in Python (the Python reference reproduces `Rng` integer for integer) and read against the Python door.
//!
//! P2's row fixtures are not on any branch this package can see; these are the stand-in, shaped as plain slices so a P2
//! fixture drops in where `Seq` stands.

use super::head::LmHead;
use super::turn::Turn;

/// splitmix64
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// uniform in [0, 1), exact in f32
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / 16_777_216.0
    }

    /// uniform in [-scale, scale)
    pub fn sym(&mut self, scale: f32) -> f32 {
        (self.unit() * 2.0 - 1.0) * scale
    }

    pub fn below(&mut self, n: u32) -> u32 {
        ((self.next_u64() >> 33) % n as u64) as u32
    }
}

pub fn head(d: usize, v: usize, seed: u64, cap: Option<f32>) -> LmHead {
    let mut r = Rng(seed);
    LmHead::new(d, v, (0..d * v).map(|_| r.sym(0.5)).collect(), cap).unwrap()
}

pub fn hidden(rows: usize, d: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..rows * d).map(|_| r.sym(scale)).collect()
}

/// one turn's data: a context of `ctx` tokens, its `comp` tokens, its hidden states and its bare self's
pub struct Seq {
    pub ids: Vec<u32>,
    pub ctx: usize,
    pub h: Vec<f32>,
    pub bare: Vec<f32>,
}

impl Seq {
    pub fn new(head: &LmHead, ctx: usize, comp: usize, seed: u64) -> Seq {
        let (d, v) = (head.d(), head.vocab() as u32);
        let mut r = Rng(seed);
        let ids = (0..ctx + comp).map(|_| r.below(v)).collect();
        let h = hidden(ctx + comp, d, seed ^ 0xA5A5, 3.0);
        let mut rb = Rng(seed ^ 0x5A5A);
        let bare = h.iter().map(|x| x + rb.sym(0.4)).collect();
        Seq { ids, ctx, h, bare }
    }

    pub fn turn(&self) -> Turn<'_> {
        Turn { ids: &self.ids, ctx_len: self.ctx, h: &self.h, bare_h: Some(&self.bare), whole: true }
    }

    pub fn comp(&self) -> usize {
        self.ids.len() - self.ctx
    }
}

pub fn widen(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&v| v as f64).collect()
}

#[cfg(test)]
mod tests {
    use super::Rng;

    /// golden values read from the Python reference's Rng: the two sides draw the same fixtures
    #[test]
    fn the_rng_is_the_python_doors_rng() {
        let mut r = Rng(4);
        assert_eq!((r.next_u64(), r.next_u64()), (7958955049054603978, 16462000697783136304));
        let mut r = Rng(4);
        assert_eq!((r.unit() as f64, r.unit() as f64), (0.4314557909965515, 0.8924068212509155));
        assert_eq!(Rng(4).below(53), 9);
        assert_eq!(Rng(3).sym(0.5) as f64, -0.386549711227417);
    }
}
