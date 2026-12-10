//! LoRALinear, R3: a new adapter starts with B = 0 and A kaiming-uniform (a = sqrt 5), scale alpha / r, the LoRA path in
//! F32 and cast back to the base dtype:  y = base(x) + cast((x.f32 @ A^T @ B^T) * s).  Bare (its bare self) is scale 0.
//! Python today: the Python reference's LoRALinear.

use super::{InitRng, LoraError, Mat, Result};
use half::bf16;

/// The dtype the base path runs in. The LoRA path is always F32; its output is cast to this before the add.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    Bf16,
}

impl Dtype {
    pub fn cast(self, v: f32) -> f32 {
        match self {
            Dtype::F32 => v,
            Dtype::Bf16 => bf16::from_f32(v).to_f32(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoraLinear {
    /// the module's name on TML keys, e.g. model.llm.layers.20.attn.wo_ud
    pub name: String,
    /// [r, in]: crate-private, read by `a()`; a worn (masked) adapter's factors are written only through MaskedLora's doors
    pub(crate) a: Mat,
    /// [out, r]: crate-private, read by `b()`
    pub(crate) b: Mat,
    pub r: usize,
    pub alpha: f32,
    bare: bool,
}

/// Gradients of a LoRALinear for one (x, dy): dA [r, in], dB [out, r], and the LoRA path's share of dx [T, in].
#[derive(Clone, Debug)]
pub struct LoraGrads {
    pub da: Mat,
    pub db: Mat,
    pub dx: Mat,
}

impl LoraLinear {
    /// A first sit's adapter: B = 0, A ~ U(-bound, bound) with torch's kaiming_uniform_(a = sqrt 5) bound on fan_in = in:
    /// gain = sqrt(2 / (1 + a^2)) = sqrt(1/3), bound = gain * sqrt(3 / fan_in) = 1 / sqrt(fan_in).
    pub fn new(name: impl Into<String>, in_f: usize, out_f: usize, r: usize, alpha: f32, seed: u64) -> Result<Self> {
        if r == 0 || in_f == 0 || out_f == 0 {
            return Err(LoraError::Spec(format!("LoRALinear r={r} in={in_f} out={out_f}")));
        }
        let a5 = 5f32.sqrt();
        let gain = (2.0 / (1.0 + a5 * a5)).sqrt();
        let bound = gain * (3.0 / in_f as f32).sqrt();
        let mut rng = InitRng::new(seed);
        let a = Mat { rows: r, cols: in_f, data: (0..r * in_f).map(|_| rng.uniform(-bound, bound)).collect() };
        Ok(LoraLinear { name: name.into(), a, b: Mat::zeros(out_f, r), r, alpha, bare: false })
    }

    /// An adapter from factors already held (a PEFT read): A [r, in], B [out, r].
    pub fn from_factors(name: impl Into<String>, a: Mat, b: Mat, alpha: f32) -> Result<Self> {
        if a.rows == 0 || a.cols == 0 || b.rows == 0 {
            return Err(LoraError::Refused(format!("an adapter of r={} in={} out={}", a.rows, a.cols, b.rows)));
        }
        if a.rows != b.cols {
            return Err(LoraError::Shape(format!("A [{}, {}] with B [{}, {}]", a.rows, a.cols, b.rows, b.cols)));
        }
        Ok(LoraLinear { name: name.into(), r: a.rows, a, b, alpha, bare: false })
    }

    /// A [r, in], read only
    pub fn a(&self) -> &Mat {
        &self.a
    }

    /// B [out, r], read only
    pub fn b(&self) -> &Mat {
        &self.b
    }

    pub fn in_features(&self) -> usize {
        self.a.cols
    }

    pub fn out_features(&self) -> usize {
        self.b.rows
    }

    /// alpha / r, or 0 while bare
    pub fn scale(&self) -> f32 {
        if self.bare {
            0.0
        } else {
            self.alpha / self.r as f32
        }
    }

    /// its bare self: the adapter's scale is 0 until set back
    pub fn set_bare(&mut self, bare: bool) {
        self.bare = bare;
    }

    pub fn is_bare(&self) -> bool {
        self.bare
    }

    /// (x @ A^T @ B^T) * s in F32, [T, out]
    pub fn lora_out(&self, x: &Mat) -> Mat {
        x.mm_t(&self.a).mm_t(&self.b).scale(self.scale())
    }

    /// y = base_out + cast(lora_out(x)), each sum cast to the base dtype; base_out is base(x) already in that dtype
    pub fn forward(&self, base_out: &Mat, x: &Mat, dtype: Dtype) -> Mat {
        let d = self.lora_out(x);
        assert!(d.same_shape(base_out));
        Mat {
            rows: d.rows,
            cols: d.cols,
            data: base_out.data.iter().zip(&d.data).map(|(b, l)| dtype.cast(b + dtype.cast(*l))).collect(),
        }
    }

    /// The dense delta this adapter adds to the weight: s * B @ A, [out, in]
    pub fn dense_delta(&self) -> Mat {
        self.b.mm(&self.a).scale(self.scale())
    }

    /// Backward of the LoRA path for dy [T, out] at x [T, in]: h = x A^T; dB = s dy^T h; dh = s dy B; dA = dh^T x;
    /// dx = dh A.
    pub fn backward(&self, x: &Mat, dy: &Mat) -> LoraGrads {
        let s = self.scale();
        let h = x.mm_t(&self.a);
        let db = dy.t_mm(&h).scale(s);
        let dh = dy.mm(&self.b).scale(s);
        let da = dh.t_mm(x);
        let dx = dh.mm(&self.a);
        LoraGrads { da, db, dx }
    }
}

#[cfg(test)]
#[allow(dead_code)]
mod tests {
    use super::*;

    fn x(t: usize, n: usize) -> Mat {
        Mat { rows: t, cols: n, data: (0..t * n).map(|i| ((i * 7 % 11) as f32 - 5.0) / 8.0).collect() }
    }

    #[test]
    fn b_zero_first_sit_adds_nothing() {
        let l = LoraLinear::new("m", 16, 6, 8, 16.0, 1).unwrap();
        assert!(l.b.data.iter().all(|v| *v == 0.0));
        assert!(l.a.data.iter().any(|v| *v != 0.0));
        let base = x(3, 6);
        assert_eq!(l.forward(&base, &x(3, 16), Dtype::F32), base);
        assert!(l.dense_delta().data.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn kaiming_uniform_bound_is_one_over_sqrt_fan_in() {
        let l = LoraLinear::new("m", 2304, 4, 8, 16.0, 7).unwrap();
        let bound = 1.0 / (2304f32).sqrt();
        let max = l.a.data.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(max <= bound * (1.0 + 1e-6), "max {max} bound {bound}");
        assert!(max > bound * 0.99, "a draw near the bound is expected over 18k draws");
        let mean: f32 = l.a.data.iter().sum::<f32>() / l.a.numel() as f32;
        assert!(mean.abs() < bound * 0.05);
    }

    #[test]
    fn scale_is_alpha_over_r_and_bare_is_zero() {
        let mut l = LoraLinear::new("m", 4, 4, 8, 16.0, 1).unwrap();
        assert_eq!(l.scale(), 2.0);
        l.b.data.iter_mut().for_each(|v| *v = 0.25);
        let base = Mat::zeros(2, 4);
        assert!(l.forward(&base, &x(2, 4), Dtype::F32).data.iter().any(|v| *v != 0.0));
        l.set_bare(true);
        assert_eq!(l.scale(), 0.0);
        assert_eq!(l.forward(&base, &x(2, 4), Dtype::F32), base);
        l.set_bare(false);
        assert_eq!(l.scale(), 2.0);
    }

    #[test]
    fn lora_path_is_f32_then_cast_to_bf16() {
        let mut l = LoraLinear::new("m", 4, 3, 2, 4.0, 3).unwrap();
        l.b.data = vec![0.3, -0.7, 0.11, 0.5, 1.3, -0.2];
        let xx = x(2, 4);
        let base = Mat { rows: 2, cols: 3, data: vec![1.0, 2.0, 3.0, -1.0, 0.5, 0.25] };
        let y = l.forward(&base, &xx, Dtype::Bf16);
        let d = l.lora_out(&xx);
        for i in 0..6 {
            let want = bf16::from_f32(base.data[i] + bf16::from_f32(d.data[i]).to_f32()).to_f32();
            assert_eq!(y.data[i], want);
            assert_eq!(bf16::from_f32(y.data[i]).to_f32(), y.data[i], "the output is bf16-representable");
        }
    }

    #[test]
    fn backward_matches_finite_differences() {
        let mut l = LoraLinear::new("m", 5, 4, 3, 6.0, 9).unwrap();
        l.b.data = (0..12).map(|i| (i as f32 - 6.0) / 10.0).collect();
        let xx = x(3, 5);
        let dy = Mat { rows: 3, cols: 4, data: (0..12).map(|i| ((i * 5 % 7) as f32 - 3.0) / 4.0).collect() };
        let loss = |l: &LoraLinear| -> f64 {
            let o = l.lora_out(&xx);
            o.data.iter().zip(&dy.data).map(|(a, b)| (*a as f64) * (*b as f64)).sum()
        };
        let g = l.backward(&xx, &dy);
        let eps = 1e-2f32;
        for i in 0..l.a.numel() {
            let mut p = l.clone();
            p.a.data[i] += eps;
            let mut m = l.clone();
            m.a.data[i] -= eps;
            let fd = (loss(&p) - loss(&m)) / (2.0 * eps as f64);
            assert!((fd - g.da.data[i] as f64).abs() < 1e-3, "dA[{i}] fd {fd} got {}", g.da.data[i]);
        }
        for i in 0..l.b.numel() {
            let mut p = l.clone();
            p.b.data[i] += eps;
            let mut m = l.clone();
            m.b.data[i] -= eps;
            let fd = (loss(&p) - loss(&m)) / (2.0 * eps as f64);
            assert!((fd - g.db.data[i] as f64).abs() < 1e-3, "dB[{i}] fd {fd} got {}", g.db.data[i]);
        }
    }
}
