//! The step's update (architecture spec 4b "update"): grad-norm clip, then AdamW at lr_at(step), on the CPU in f32.
//!
//! Today's Python: the Python reference (warm to the peak over `warmup` steps, then a cosine down to a tenth of it),
//! `torch.nn.utils.clip_grad_norm_` and `torch.optim.AdamW(params, lr, weight_decay=0.0)` with torch's defaults
//! (betas 0.9 / 0.999, eps 1e-8). The update below is torch's single-tensor AdamW in its own order of operations:
//!
//! ```text
//!   m = m + (1 - b1) (g - m)          (lerp)
//!   v = b2 v + (1 - b2) g g
//!   denom = sqrt(v) / sqrt(1 - b2^t) + eps
//!   p = p - (lr / (1 - b1^t)) m / denom
//! ```
//!
//! The optimiser package (P2) owns the device kernel and its parity trace against
//! torch; this is the CPU reference the composed round steps with, and its state (m, v, t) is what a resume restores.

/// warm to `lr` over `warmup` steps, then a cosine down to `lr / 10` at `steps` (the Python reference)
pub fn lr_at(step: u64, lr: f64, warmup: u64, steps: u64) -> f64 {
    if step <= warmup {
        return lr * step as f64 / warmup.max(1) as f64;
    }
    let f = (step - warmup) as f64 / steps.saturating_sub(warmup).max(1) as f64;
    lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * f.min(1.0)).cos()))
}

/// clip_grad_norm_: the global L2 norm over every gradient (f64 sum), scaled down to `max_norm` when over it. Returns the
/// norm before the clip, as torch does.
pub fn clip_grad_norm(grads: &mut [&mut [f32]], max_norm: f64) -> f64 {
    let total: f64 = grads.iter().flat_map(|g| g.iter()).map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    if max_norm > 0.0 {
        let coef = max_norm / (total + 1e-6);
        if coef < 1.0 {
            let c = coef as f32;
            for g in grads.iter_mut() {
                g.iter_mut().for_each(|x| *x *= c);
            }
        }
    }
    total
}

/// AdamW's state for one parameter
#[derive(Clone, Debug, PartialEq)]
pub struct Moments {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl Moments {
    pub fn zeros(n: usize) -> Moments {
        Moments { m: vec![0.0; n], v: vec![0.0; n] }
    }
}

/// AdamW over a fixed list of parameters: weight decay 0 as the on-policy door runs it; Nano's sits set it (the Python reference's
/// AdamW(lr, weight_decay=wd)), and torch's single-tensor AdamW then scales each parameter by `1 - lr wd` before the moments
/// Which of torch's AdamW kernels an update is written as (read against torch 2.14/2.15). Both lerp m fused
/// (`exp_avg.lerp_(g, 1 - b1)`: one rounding) and read every scalar as torch hands it (the betas Python floats, `1 - b`, the
/// bias corrections and the step size taken in f64, then cast to f32). They part on two lines:
///   Cpu ... v = b2 v + (1 - b2) g g, then p + ((-step) m) / denom: torch's CPU kernels, bit for bit (loop and foreach)
///   Rocm .. v = fma(1 - b2, g g, b2 v), then p = fma(-step, m / denom, p): the GPU's contraction of addcmul and addcdiv
///           (gpu-host's discrete GPU, torch 2.14.1+rocm7.2: m and v bit for bit; p within an ulp on ~2% of elements, the GPU's own sqrt
///           and divide)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Form {
    #[default]
    Cpu,
    Rocm,
}

/// One update's scalars, as torch hands them to its kernel (f32, each computed in f64 first): what the host loop and a
/// device kernel both read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepConsts {
    /// `1 - lr wd` (None: no decay)
    pub decay: Option<f32>,
    /// `1 - b1`, the lerp's weight
    pub om1: f32,
    pub b2: f32,
    /// `1 - b2`, addcmul's value
    pub om2: f32,
    pub eps: f32,
    pub bc2_sqrt: f32,
    pub step_size: f32,
    pub form: Form,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdamW {
    /// the betas as torch holds them: Python floats (f64)
    pub b1: f64,
    pub b2: f64,
    pub eps: f32,
    pub form: Form,
    /// the update count (torch's `step` state); a resume restores it
    pub t: u64,
    /// the decoupled weight decay (`p *= 1 - lr * wd`, the product in f64 and the factor applied in f32, as torch's scalar is)
    pub wd: f64,
    pub state: Vec<Moments>,
}

impl AdamW {
    pub fn new(sizes: &[usize]) -> AdamW {
        AdamW { b1: 0.9, b2: 0.999, eps: 1e-8, form: Form::Cpu, t: 0, wd: 0.0, state: sizes.iter().map(|&n| Moments::zeros(n)).collect() }
    }

    /// the same AdamW with decoupled weight decay `wd`
    pub fn with_weight_decay(sizes: &[usize], wd: f64) -> AdamW {
        AdamW { wd, ..AdamW::new(sizes) }
    }

    /// the next update's scalars at `lr` (the update count moves): torch's Python-float arithmetic, cast to f32 last
    pub fn next_consts(&mut self, lr: f64) -> StepConsts {
        self.t += 1;
        let t = self.t as f64;
        StepConsts {
            decay: (self.wd != 0.0).then(|| (1.0 - lr * self.wd) as f32),
            om1: (1.0 - self.b1) as f32,
            b2: self.b2 as f32,
            om2: (1.0 - self.b2) as f32,
            eps: self.eps,
            bc2_sqrt: (1.0 - self.b2.powf(t)).sqrt() as f32,
            step_size: (lr / (1.0 - self.b1.powf(t))) as f32,
            form: self.form,
        }
    }

    /// one update of every parameter at `lr`
    pub fn step(&mut self, params: &mut [&mut [f32]], grads: &[&[f32]], lr: f64) {
        assert_eq!(params.len(), self.state.len(), "AdamW holds {} parameters", self.state.len());
        assert_eq!(grads.len(), self.state.len());
        let c = self.next_consts(lr);
        for ((p, g), s) in params.iter_mut().zip(grads).zip(self.state.iter_mut()) {
            assert_eq!(p.len(), g.len());
            if let Some(d) = c.decay {
                p.iter_mut().for_each(|x| *x *= d);
            }
            for i in 0..p.len() {
                let gi = g[i];
                s.m[i] = c.om1.mul_add(gi - s.m[i], s.m[i]);
                let denom;
                match c.form {
                    Form::Cpu => {
                        s.v[i] = s.v[i] * c.b2 + c.om2 * gi * gi;
                        denom = s.v[i].sqrt() / c.bc2_sqrt + c.eps;
                        p[i] += (-c.step_size * s.m[i]) / denom;
                    }
                    Form::Rocm => {
                        s.v[i] = c.om2.mul_add(gi * gi, s.v[i] * c.b2);
                        denom = s.v[i].sqrt() / c.bc2_sqrt + c.eps;
                        p[i] = (-c.step_size).mul_add(s.m[i] / denom, p[i]);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// torch 2.15's own CPU AdamW (lr 3e-4, wd 1e-2, betas 0.9/0.999, eps 1e-8, foreach=False), five steps over eight
    /// elements with a zero grad among them, drawn as f32 bits: the Cpu form holds p, m and v bit for bit
    #[test]
    fn the_cpu_form_is_torchs_cpu_adamw_bit_for_bit() {
        let f = |w: &[u32]| -> Vec<f32> { w.iter().map(|&b| f32::from_bits(b)).collect() };
        let mut p = f(&[0x3c839bd7, 0x3b652859, 0x3ae94030, 0xbc491a66, 0x3a722109, 0xbce02cf3, 0x3bdd2e47, 0x3ca5a946]);
        let gs: [Vec<f32>; 5] = [f(&[0xbabc1ca1, 0x3a801d2b, 0x3a08da2f, 0x3aa24198, 0xba62a8b7, 0x399cbdd9, 0x39dbca94, 0xb8a77777]), f(&[0x3a29ff44, 0x3a15ad70, 0x39b5bc34, 0xb8f137e9, 0xb9f8d02f, 0xba4258d9, 0x3a0933f4, 0x392f5dbc]), f(&[0xba05a3c9, 0x394f1526, 0xbac9b358, 0x3a361a71, 0xbaf73eb8, 0xba567b8d, 0x39527da2, 0xb9a90614]), f(&[0x38be3652, 0x362248ad, 0x00000000, 0x39994d5e, 0x38b6f06f, 0x39554880, 0xb9e5e732, 0x38321dab]), f(&[0xba764891, 0xb9a9a5f1, 0xba8a3e3a, 0x3a57f274, 0xba0a29be, 0x3a5486e5, 0xba52eb4c, 0xba89a24f])];
        let mut opt = AdamW::with_weight_decay(&[8], 1e-2);
        for g in &gs {
            opt.step(&mut [p.as_mut_slice()], &[g.as_slice()], 3e-4);
        }
        let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
        assert_eq!(bits(&p), bits(&f(&[0x3c89d65c, 0x3b18bd22, 0x3ac48335, 0xbc5bb092, 0x3b10cabc, 0xbcdeb41b, 0x3bbef1fc, 0x3caa4592])), "p");
        assert_eq!(bits(&opt.state[0].m), bits(&f(&[0xb9366b09, 0x38bbece3, 0xb932e249, 0x397958eb, 0xb997812a, 0xb5b1ee34, 0xb81f677e, 0xb8fc61cc])), "m");
        assert_eq!(bits(&opt.state[0].v), bits(&f(&[0x3178d5e6, 0x30c331b6, 0x3184de6c, 0x313f6466, 0x31a51f13, 0x3109b19f, 0x30b67f13, 0x30aac10c])), "v");
    }

    #[test]
    fn the_first_update_moves_each_parameter_by_lr_against_its_sign() {
        let mut p = vec![1.0f32, -2.0, 0.5];
        let g = vec![0.3f32, -4.0, 0.0];
        let mut opt = AdamW::new(&[3]);
        opt.step(&mut [p.as_mut_slice()], &[g.as_slice()], 0.01);
        assert!((p[0] - 0.99).abs() < 1e-6, "{p:?}");
        assert!((p[1] + 1.99).abs() < 1e-6, "{p:?}");
        assert_eq!(p[2], 0.5);
        assert_eq!(opt.t, 1);
    }

    #[test]
    fn the_clip_scales_to_the_bound_and_says_the_norm_before_it() {
        let (mut a, mut b) = (vec![3.0f32], vec![4.0f32]);
        let n = clip_grad_norm(&mut [a.as_mut_slice(), b.as_mut_slice()], 1.0);
        assert!((n - 5.0).abs() < 1e-12);
        assert!(((a[0] * a[0] + b[0] * b[0]).sqrt() - 1.0).abs() < 1e-5);
        let mut c = vec![0.1f32];
        clip_grad_norm(&mut [c.as_mut_slice()], 1.0);
        assert_eq!(c[0], 0.1);
    }
}
