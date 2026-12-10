//! Tensor handle (device buffer + shape + dtype), the op set, a reverse-mode tape over the fixed ops, activation checkpoint regions, the arena allocator (every buffer's life explicit).
//!
//! Spec: architecture spec 4a (trainer-core), R10 (design-docs).
//!
//! The core: a tensor handle, an explicit arena, the fixed op set and a reverse-mode tape over it.
//!
//! Its forward is a known graph, not a general one, so the autodiff is a small tape over a fixed op set
//! (architecture spec §3, §4a). Every buffer is allocated and freed by name through the [`arena::Arena`], peak
//! tracked (I1: the trainer owns every buffer's life). A [`device::Device`] runs the ops; [`crate::cpu`] is the
//! reference device.

pub mod arena;
pub mod device;
pub mod dtype;
pub mod error;
pub mod op;
pub mod tape;
pub mod tensor;

pub use arena::{Arena, BufId, BufInfo, Life};
pub use device::Device;
pub use dtype::DType;
pub use error::{CoreError, Result};
pub use op::{MaskKind, Op};
pub use tape::Tape;
pub use tensor::{numel, Tensor};
