//! A device runs the fixed op set on buffers it holds; the arena it carries is the accounting of record.

use super::arena::{Arena, BufId, Life};
use super::dtype::DType;
use super::error::{CoreError, Result};
use super::op::Op;
use super::tensor::Tensor;

pub trait Device {
    fn arena(&self) -> &Arena;

    fn arena_mut(&mut self) -> &mut Arena;

    /// Allocate a zeroed buffer under `name`.
    fn alloc(&mut self, name: &str, shape: &[usize], dtype: DType, life: Life) -> Result<Tensor>;

    fn free(&mut self, id: BufId) -> Result<()>;

    fn free_named(&mut self, name: &str) -> Result<()> {
        let id = self
            .arena()
            .id_of(name)
            .ok_or_else(|| CoreError::Arena(format!("no live buffer named {name}")))?;
        self.free(id)
    }

    /// Write host values into a buffer, rounded to its storage dtype.
    fn upload(&mut self, t: &Tensor, data: &[f64]) -> Result<()>;

    /// Write raw bytes into a `DType::U8` buffer (e.g. packed MXFP4 expert blocks).
    fn upload_bytes(&mut self, t: &Tensor, _data: &[u8]) -> Result<()> {
        Err(CoreError::Device(format!("upload_bytes not supported for buffer {} ({:?})", t.id, t.dtype)))
    }

    fn download(&self, t: &Tensor) -> Result<Vec<f64>>;

    /// `out = op(ins)`; `out` is already allocated at `op.out_shape`.
    fn forward(&mut self, op: &Op, ins: &[&Tensor], out: &Tensor) -> Result<()>;

    /// Accumulate the input grads: `gins[i] += dL/d ins[i]` for every `Some`, given `gout = dL/d out`.
    /// Backward is a function of the inputs alone (never of the stored output), so a recompute reads the same.
    fn backward(
        &mut self,
        op: &Op,
        ins: &[&Tensor],
        gout: &Tensor,
        gins: &[Option<&Tensor>],
    ) -> Result<()>;
}
