//! A tensor as its door holds it: BF16 where its loader casts to bf16, F32 where transformers keeps float32
//! (`_keep_in_fp32_modules_strict`) and where model weights stores an attention weight in F32 (the Python reference: the
//! base-claim fold at `model.llm.layers.20-23.attn.wo_ud`). Holding at the door's precision is what makes the CPU
//! reference read its weights as the door does; an F32 tensor is never narrowed.

use half::bf16;

#[derive(Clone, Debug, PartialEq)]
pub enum Held {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Held,
}

impl Tensor {
    pub fn f32(shape: Vec<usize>, v: Vec<f32>) -> Tensor {
        debug_assert_eq!(shape.iter().product::<usize>(), v.len());
        Tensor { shape, data: Held::F32(v) }
    }

    /// Narrowed to bf16 the way torch's `.to(torch.bfloat16)` does (round to nearest, ties to even).
    pub fn bf16_from(shape: Vec<usize>, v: &[f32]) -> Tensor {
        Tensor { shape, data: Held::Bf16(v.iter().map(|&x| bf16::from_f32(x).to_bits()).collect()) }
    }

    pub fn len(&self) -> usize {
        match &self.data {
            Held::F32(v) => v.len(),
            Held::Bf16(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dtype(&self) -> &'static str {
        match self.data {
            Held::F32(_) => "float32",
            Held::Bf16(_) => "bfloat16",
        }
    }

    #[inline]
    pub fn at(&self, i: usize) -> f32 {
        match &self.data {
            Held::F32(v) => v[i],
            Held::Bf16(v) => bf16::from_bits(v[i]).to_f32(),
        }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        (0..self.len()).map(|i| self.at(i)).collect()
    }

    /// (sum, sum of squares) in f64, the fingerprint the fixture records for every held parameter.
    pub fn fingerprint(&self) -> (f64, f64) {
        let mut s = 0.0f64;
        let mut q = 0.0f64;
        for i in 0..self.len() {
            let x = self.at(i) as f64;
            s += x;
            q += x * x;
        }
        (s, q)
    }

    pub fn rows(&self) -> usize {
        self.shape[0]
    }

    pub fn cols(&self) -> usize {
        self.shape[1..].iter().product()
    }
}
