//! The CPU device: buffers held as `Vec<R>`, every write rounded to the buffer's storage dtype.

use std::collections::HashMap;

use crate::core::{Arena, BufId, CoreError, DType, Device, Life, Op, Result, Tensor};

use super::kernels;
use super::real::Real;

struct Buf<R> {
    dtype: DType,
    data: Vec<R>,
    raw: Vec<u8>,
}

pub struct CpuDevice<R: Real = f32> {
    arena: Arena,
    bufs: HashMap<BufId, Buf<R>>,
}

impl<R: Real> Default for CpuDevice<R> {
    fn default() -> Self {
        CpuDevice {
            arena: Arena::new(),
            bufs: HashMap::new(),
        }
    }
}

impl<R: Real> CpuDevice<R> {
    pub fn new() -> Self {
        Self::default()
    }

    fn data(&self, t: &Tensor) -> Result<&[R]> {
        self.bufs
            .get(&t.id)
            .map(|b| b.data.as_slice())
            .ok_or_else(|| CoreError::Device(format!("no buffer {}", t.id)))
    }

    fn raw_bytes(&self, t: &Tensor) -> Result<&[u8]> {
        self.bufs
            .get(&t.id)
            .map(|b| b.raw.as_slice())
            .ok_or_else(|| CoreError::Device(format!("no buffer {}", t.id)))
    }

    /// The inputs borrowed in place (never copied: the head's `[V,D]` is read where it lies).
    fn inputs<'a>(&'a self, ins: &'a [&Tensor]) -> Result<Vec<kernels::In<'a, R>>> {
        ins.iter()
            .map(|t| self.data(t).map(|d| (d, t.shape.as_slice())))
            .collect()
    }

    /// An op's scratch (the lean head's `[chunk,V]`), allocated through the arena so its bytes count in the peak,
    /// taken out of the buffer map for the kernel to write; `None` for an op that walks in none.
    fn take_scratch(
        &mut self,
        op: &Op,
        ins: &[&Tensor],
        tag: &str,
    ) -> Result<Option<(BufId, Vec<R>)>> {
        let shapes: Vec<&[usize]> = ins.iter().map(|t| t.shape.as_slice()).collect();
        let n = kernels::scratch_len(op, &shapes);
        if n == 0 {
            return Ok(None);
        }
        let s = self.alloc(&format!("scratch:{tag}"), &[n], DType::F32, Life::Step)?;
        let buf = self.bufs.remove(&s.id).map(|b| b.data).unwrap_or_default();
        Ok(Some((s.id, buf)))
    }

    fn put_scratch(&mut self, scratch: Option<(BufId, Vec<R>)>) -> Result<()> {
        match scratch {
            Some((id, data)) => {
                self.bufs.insert(
                    id,
                    Buf {
                        dtype: DType::F32,
                        data,
                        raw: Vec::new(),
                    },
                );
                self.free(id)
            }
            None => Ok(()),
        }
    }
}

impl<R: Real> Device for CpuDevice<R> {
    fn arena(&self) -> &Arena {
        &self.arena
    }

    fn arena_mut(&mut self) -> &mut Arena {
        &mut self.arena
    }

    fn alloc(&mut self, name: &str, shape: &[usize], dtype: DType, life: Life) -> Result<Tensor> {
        let n = crate::core::numel(shape);
        let id = self.arena.alloc(name, n * dtype.size(), life)?;
        self.bufs.insert(
            id,
            Buf {
                dtype,
                data: if dtype == DType::U8 { Vec::new() } else { vec![R::zero(); n] },
                raw: if dtype == DType::U8 { vec![0u8; n] } else { Vec::new() },
            },
        );
        Ok(Tensor {
            id,
            shape: shape.to_vec(),
            dtype,
        })
    }

    fn free(&mut self, id: BufId) -> Result<()> {
        self.arena.free(id)?;
        self.bufs.remove(&id);
        Ok(())
    }

    fn upload(&mut self, t: &Tensor, data: &[f64]) -> Result<()> {
        let buf = self
            .bufs
            .get_mut(&t.id)
            .ok_or_else(|| CoreError::Device(format!("no buffer {}", t.id)))?;
        if data.len() != buf.data.len() {
            return Err(CoreError::Device(format!(
                "upload of {} values into {}",
                data.len(),
                buf.data.len()
            )));
        }
        for (d, &v) in buf.data.iter_mut().zip(data) {
            *d = R::from_f64(v).round_to(buf.dtype);
        }
        Ok(())
    }

    fn upload_f32(&mut self, t: &Tensor, data: &[f32]) -> Result<()> {
        let buf = self
            .bufs
            .get_mut(&t.id)
            .ok_or_else(|| CoreError::Device(format!("no buffer {}", t.id)))?;
        if buf.dtype != DType::F32 {
            return Err(CoreError::Device(format!(
                "upload_f32 requires F32 buffer, got {:?}",
                buf.dtype
            )));
        }
        if data.len() != buf.data.len() {
            return Err(CoreError::Device(format!(
                "upload_f32 of {} values into {}",
                data.len(),
                buf.data.len()
            )));
        }
        for (d, &v) in buf.data.iter_mut().zip(data) {
            *d = R::from_f64(v as f64).round_to(DType::F32);
        }
        Ok(())
    }

    fn upload_bytes(&mut self, t: &Tensor, data: &[u8]) -> Result<()> {
        let buf = self
            .bufs
            .get_mut(&t.id)
            .ok_or_else(|| CoreError::Device(format!("no buffer {}", t.id)))?;
        if buf.dtype != DType::U8 {
            return Err(CoreError::Device(format!("upload_bytes requires U8 buffer, got {:?}", buf.dtype)));
        }
        if data.len() != buf.raw.len() {
            return Err(CoreError::Device(format!("upload_bytes of {} bytes into {}", data.len(), buf.raw.len())));
        }
        buf.raw.copy_from_slice(data);
        Ok(())
    }

    fn download(&self, t: &Tensor) -> Result<Vec<f64>> {
        Ok(self.data(t)?.iter().map(|v| v.to_f64()).collect())
    }

    fn forward(&mut self, op: &Op, ins: &[&Tensor], out: &Tensor) -> Result<()> {
        match op {
            Op::GroupedMatmulMxfp4 { ids, e, n, k }
            | Op::GroupedMatmulIq2Xxs { ids, e, n, k }
            | Op::GroupedMatmulIq2S { ids, e, n, k } => {
                let x = self.data(ins[0])?;
                let blocks = self.raw_bytes(ins[1])?;
                let y = match op {
                    Op::GroupedMatmulMxfp4 { .. } => kernels::grouped_mxfp4_fwd(x, blocks, ids, *e, *n, *k),
                    Op::GroupedMatmulIq2Xxs { .. } => kernels::grouped_iq2_xxs_fwd(x, blocks, ids, *e, *n, *k),
                    Op::GroupedMatmulIq2S { .. } => kernels::grouped_iq2_s_fwd(x, blocks, ids, *e, *n, *k),
                    _ => unreachable!(),
                }
                .map_err(CoreError::Device)?;
                let buf = self
                    .bufs
                    .get_mut(&out.id)
                    .ok_or_else(|| CoreError::Device(format!("no buffer {}", out.id)))?;
                for (d, v) in buf.data.iter_mut().zip(y) {
                    *d = v.round_to(buf.dtype);
                }
                return Ok(());
            }
            _ => {}
        }
        let mut scratch = self.take_scratch(op, ins, &format!("fwd:{}", out.id))?;
        let y = self.inputs(ins).and_then(|args| {
            kernels::check_inputs(op, &args).map_err(CoreError::Device)?;
            Ok(kernels::forward(
                op,
                &args,
                &out.shape,
                scratch.as_mut().map(|s| s.1.as_mut_slice()),
            ))
        });
        self.put_scratch(scratch)?;
        let y = y?;
        let buf = self
            .bufs
            .get_mut(&out.id)
            .ok_or_else(|| CoreError::Device(format!("no buffer {}", out.id)))?;
        for (d, v) in buf.data.iter_mut().zip(y) {
            *d = v.round_to(buf.dtype);
        }
        Ok(())
    }

    fn backward(
        &mut self,
        op: &Op,
        ins: &[&Tensor],
        gout: &Tensor,
        gins: &[Option<&Tensor>],
    ) -> Result<()> {
        match op {
            Op::GroupedMatmulMxfp4 { ids, e, n, k }
            | Op::GroupedMatmulIq2Xxs { ids, e, n, k }
            | Op::GroupedMatmulIq2S { ids, e, n, k } => {
                if gins.get(1).and_then(|x| *x).is_some() {
                    return Err(CoreError::Device(format!("{}: packed quantized experts are frozen (no dW)", op.name())));
                }
                if let Some(t) = gins[0] {
                    let g = self.data(gout)?;
                    let blocks = self.raw_bytes(ins[1])?;
                    let dx = match op {
                        Op::GroupedMatmulMxfp4 { .. } => kernels::grouped_mxfp4_dx(g, blocks, ids, *e, *n, *k),
                        Op::GroupedMatmulIq2Xxs { .. } => kernels::grouped_iq2_xxs_dx(g, blocks, ids, *e, *n, *k),
                        Op::GroupedMatmulIq2S { .. } => kernels::grouped_iq2_s_dx(g, blocks, ids, *e, *n, *k),
                        _ => unreachable!(),
                    }
                    .map_err(CoreError::Device)?;
                    let buf = self
                        .bufs
                        .get_mut(&t.id)
                        .ok_or_else(|| CoreError::Device(format!("no grad {}", t.id)))?;
                    for (d, v) in buf.data.iter_mut().zip(dx) {
                        *d = (*d + v).round_to(buf.dtype);
                    }
                }
                return Ok(());
            }
            _ => {}
        }
        let want: Vec<bool> = gins.iter().map(|g| g.is_some()).collect();
        let mut scratch = self.take_scratch(op, ins, &format!("bwd:{}", gout.id))?;
        let contribs = self.inputs(ins).and_then(|args| {
            let g = self.data(gout)?;
            kernels::check_inputs(op, &args).map_err(CoreError::Device)?;
            Ok(kernels::backward(
                op,
                &args,
                g,
                &want,
                scratch.as_mut().map(|s| s.1.as_mut_slice()),
            ))
        });
        self.put_scratch(scratch)?;
        let contribs = contribs?;
        for (gi, c) in gins.iter().zip(contribs) {
            if let (Some(t), Some(c)) = (gi, c) {
                let buf = self
                    .bufs
                    .get_mut(&t.id)
                    .ok_or_else(|| CoreError::Device(format!("no grad {}", t.id)))?;
                for (d, v) in buf.data.iter_mut().zip(c) {
                    *d = (*d + v).round_to(buf.dtype);
                }
            }
        }
        Ok(())
    }
}
