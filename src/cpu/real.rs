//! The compute scalar of the CPU reference: f32 (the reference) or f64 (the gradient checks).

use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

use crate::core::DType;

pub trait Real:
    Copy
    + Debug
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + 'static
{
    fn zero() -> Self;
    fn one() -> Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn tanh(self) -> Self;
    fn sqrt(self) -> Self;
    fn neg_inf() -> Self;
    /// The value as it reads back from storage of `dtype`. F32 storage keeps the compute precision (exact on
    /// the f32 reference; the f64 gradient checks keep f64 so a finite difference reads true).
    fn round_to(self, dtype: DType) -> Self;
    fn max(self, o: Self) -> Self {
        if o > self {
            o
        } else {
            self
        }
    }
}

macro_rules! real {
    ($t:ty) => {
        impl Real for $t {
            fn zero() -> Self {
                0.0
            }
            fn one() -> Self {
                1.0
            }
            fn from_f64(v: f64) -> Self {
                v as $t
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
            fn exp(self) -> Self {
                <$t>::exp(self)
            }
            fn ln(self) -> Self {
                <$t>::ln(self)
            }
            fn tanh(self) -> Self {
                <$t>::tanh(self)
            }
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            fn neg_inf() -> Self {
                <$t>::NEG_INFINITY
            }
            fn round_to(self, dtype: DType) -> Self {
                // f32 -> f64 is exact, so this is one rounding of the same value on either scalar
                match dtype {
                    DType::F32 | DType::U8 => self,
                    DType::BF16 => half::bf16::from_f64(self as f64).to_f64() as $t,
                    DType::F16 => half::f16::from_f64(self as f64).to_f64() as $t,
                }
            }
        }
    };
}

real!(f32);
real!(f64);
