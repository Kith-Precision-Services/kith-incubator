//! The tensor handle: a buffer in the arena, its shape (row-major, contiguous) and its storage dtype.

use super::arena::BufId;
use super::dtype::DType;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub id: BufId,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl Tensor {
    pub fn numel(&self) -> usize {
        numel(&self.shape)
    }

    pub fn nbytes(&self) -> usize {
        self.numel() * self.dtype.size()
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }
}

pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}
