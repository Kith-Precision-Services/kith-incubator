//! The same op set on CPU in f32: the reference every kernel test reads against (tiny bodies).
//!
//! Spec: architecture spec 4a (trainer-cpu), section 5 parity gates (design-docs).
//!
//! The CPU reference: every op of the fixed set, stored in its dtype (bf16/f16 rounded on every write), computed
//! in `R` (f32 for the reference every device kernel reads against; f64 for the gradient checks).

pub mod device;
pub mod kernels;
pub mod mutant;
pub mod real;

#[cfg(test)]
pub(crate) mod gradcheck;
#[cfg(test)]
mod mutation;
#[cfg(test)]
mod oracle;
#[cfg(test)]
#[rustfmt::skip]
mod oracle_fixtures;

pub use device::CpuDevice;
pub use real::Real;
