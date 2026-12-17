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
        let b = self
            .bufs
            .get(&t.id)
            .ok_or_else(|| CoreError::Device(format!("no buffer {}", t.id)))?;
        if matches!(b.dtype, DType::U8 | DType::F16) {
            return Err(CoreError::Device(format!(
                "buffer {} is {:?} (packed raw storage; not accessible as dense slice)",
                t.id, b.dtype
            )));
        }
        Ok(b.data.as_slice())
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
        let is_raw = matches!(dtype, DType::U8 | DType::F16);
        self.bufs.insert(
            id,
            Buf {
                dtype,
                data: if is_raw { Vec::new() } else { vec![R::zero(); n] },
                raw: if is_raw { vec![0u8; n * dtype.size()] } else { Vec::new() },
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
        if buf.dtype == DType::F16 {
            let n = buf.raw.len() / 2;
            if data.len() != n {
                return Err(CoreError::Device(format!(
                    "upload of {} values into {} f16 elements",
                    data.len(),
                    n
                )));
            }
            for (dst, &v) in buf.raw.chunks_exact_mut(2).zip(data) {
                dst.copy_from_slice(&half::f16::from_f64(v).to_le_bytes());
            }
            return Ok(());
        }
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
        if !matches!(buf.dtype, DType::U8 | DType::F16) {
            return Err(CoreError::Device(format!(
                "upload_bytes requires U8 or F16 buffer, got {:?}",
                buf.dtype
            )));
        }
        if data.len() != buf.raw.len() {
            return Err(CoreError::Device(format!("upload_bytes of {} bytes into {}", data.len(), buf.raw.len())));
        }
        buf.raw.copy_from_slice(data);
        Ok(())
    }

    fn download(&self, t: &Tensor) -> Result<Vec<f64>> {
        let buf = self
            .bufs
            .get(&t.id)
            .ok_or_else(|| CoreError::Device(format!("no buffer {}", t.id)))?;
        if buf.dtype == DType::F16 {
            return Ok(buf
                .raw
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f64())
                .collect());
        }
        Ok(self.data(t)?.iter().map(|v| v.to_f64()).collect())
    }

    fn forward(&mut self, op: &Op, ins: &[&Tensor], out: &Tensor) -> Result<()> {
        match op {
            Op::Matmul { ta: false, tb: true } if ins[1].dtype == DType::F16 => {
                if ins[0].shape.len() != 2 || ins[1].shape.len() != 2 {
                    return Err(CoreError::Device(format!(
                        "matmul f16 requires 2D inputs, got {:?} and {:?}",
                        ins[0].shape, ins[1].shape
                    )));
                }
                let (m, k) = (ins[0].shape[0], ins[0].shape[1]);
                let (n, k2) = (ins[1].shape[0], ins[1].shape[1]);
                if k != k2 || out.shape != [m, n] {
                    return Err(CoreError::Device(format!(
                        "matmul f16 shape mismatch: [{m}, {k}] x [{n}, {k2}]^T -> {:?}",
                        out.shape
                    )));
                }
                if m == 0 || n == 0 || k == 0 {
                    let buf = self
                        .bufs
                        .get_mut(&out.id)
                        .ok_or_else(|| CoreError::Device(format!("no buffer {}", out.id)))?;
                    buf.data.fill(R::zero());
                    return Ok(());
                }
                let a = self.data(ins[0])?;
                let b_raw = self.raw_bytes(ins[1])?;
                let expect_bytes = n
                    .checked_mul(k)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(|| CoreError::Device(format!("matmul f16 size overflow: [{n}, {k}]")))?;
                if b_raw.len() != expect_bytes {
                    return Err(CoreError::Device(format!(
                        "matmul f16 raw weight length {} != {expect_bytes}",
                        b_raw.len()
                    )));
                }
                let mut y = vec![0.0f32; m * n];
                let a_f32: Vec<f32> = a.iter().map(|v| v.to_f64() as f32).collect();
                let n_threads = if m.saturating_mul(n).saturating_mul(k) >= 65_536 {
                    std::thread::available_parallelism()
                        .map(|p| p.get())
                        .unwrap_or(1)
                        .clamp(1, 16)
                } else {
                    1
                };
                if n_threads <= 1 {
                    for mi in 0..m {
                        let arow = &a_f32[mi * k..(mi + 1) * k];
                        for ni in 0..n {
                            let brow = &b_raw[ni * k * 2..(ni + 1) * k * 2];
                            let mut acc = 0.0f32;
                            for ki in 0..k {
                                let w = half::f16::from_le_bytes([brow[ki * 2], brow[ki * 2 + 1]]).to_f32();
                                acc += arow[ki] * w;
                            }
                            y[mi * n + ni] = acc;
                        }
                    }
                } else if m >= n_threads {
                    let rows_per = m.div_ceil(n_threads);
                    std::thread::scope(|s| {
                        for (ci, y_chunk) in y.chunks_mut(rows_per * n).enumerate() {
                            let r0 = ci * rows_per;
                            let r_cnt = y_chunk.len() / n;
                            let a_ref = &a_f32[r0 * k..(r0 + r_cnt) * k];
                            s.spawn(move || {
                                for lr in 0..r_cnt {
                                    let arow = &a_ref[lr * k..(lr + 1) * k];
                                    let yrow = &mut y_chunk[lr * n..(lr + 1) * n];
                                    for ni in 0..n {
                                        let brow = &b_raw[ni * k * 2..(ni + 1) * k * 2];
                                        let mut acc = 0.0f32;
                                        for ki in 0..k {
                                            let w = half::f16::from_le_bytes([brow[ki * 2], brow[ki * 2 + 1]]).to_f32();
                                            acc += arow[ki] * w;
                                        }
                                        yrow[ni] = acc;
                                    }
                                }
                            });
                        }
                    });
                } else {
                    // Small M (including M = 1): parallelize across N columns!
                    let cols_per = n.div_ceil(n_threads);
                    let mut partials: Vec<(usize, Vec<f32>)> = Vec::new();
                    std::thread::scope(|s| {
                        let mut handles = Vec::new();
                        let mut c0 = 0usize;
                        while c0 < n {
                            let c1 = (c0 + cols_per).min(n);
                            let a_ref = a_f32.as_slice();
                            handles.push(s.spawn(move || {
                                let nc = c1 - c0;
                                let mut out_c = vec![0.0f32; m * nc];
                                for mi in 0..m {
                                    let arow = &a_ref[mi * k..(mi + 1) * k];
                                    for (li, ni) in (c0..c1).enumerate() {
                                        let brow = &b_raw[ni * k * 2..(ni + 1) * k * 2];
                                        let mut acc = 0.0f32;
                                        for ki in 0..k {
                                            let w = half::f16::from_le_bytes([brow[ki * 2], brow[ki * 2 + 1]]).to_f32();
                                            acc += arow[ki] * w;
                                        }
                                        out_c[mi * nc + li] = acc;
                                    }
                                }
                                (c0, out_c)
                            }));
                            c0 = c1;
                        }
                        for h in handles {
                            partials.push(h.join().expect("cpu f16 matmul worker panicked"));
                        }
                    });
                    for (c0, out_c) in partials {
                        let nc = out_c.len() / m;
                        for mi in 0..m {
                            y[mi * n + c0..mi * n + c0 + nc]
                                .copy_from_slice(&out_c[mi * nc..(mi + 1) * nc]);
                        }
                    }
                }
                let buf = self
                    .bufs
                    .get_mut(&out.id)
                    .ok_or_else(|| CoreError::Device(format!("no buffer {}", out.id)))?;
                for (d, v) in buf.data.iter_mut().zip(y) {
                    *d = R::from_f64(v as f64).round_to(buf.dtype);
                }
                return Ok(());
            }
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
