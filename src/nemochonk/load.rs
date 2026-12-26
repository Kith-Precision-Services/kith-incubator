// SPDX-License-Identifier: Apache-2.0
//! Streaming sharded safetensors reader & clean-room MXFP4/BF16/F32 dequantizer for NemoChonk-Nano.
//! Composes directly with `crate::inkling2::dequant::{e8m0_half, MXFP4_KVALUES}`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(target_os = "macos")]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use half::bf16;
use safetensors::Dtype;
use serde::Deserialize;

use crate::inkling2::dequant::{e8m0_half, MXFP4_KVALUES};

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn fcntl(fd: std::ffi::c_int, cmd: std::ffi::c_int, ...) -> std::ffi::c_int;
}

#[cfg(target_os = "macos")]
const F_NOCACHE: std::ffi::c_int = 48;

/// Nibble order inside packed OCP MXFP4 (`U8 [rows, cols/2]`) bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mxfp4Order {
    /// Interleaved adjacent elements: byte `j` holds `(col = 2*j)` in low nibble, `(col = 2*j+1)` in high nibble
    /// (standard OCP MX / Mistral `PackMxfp4RoutedExperts`).
    InterleavedLoHi,
    /// Split-half 32-block order: within each 16-byte / 32-element block, byte `j` holds `(j)` in low nibble
    /// and `(j + 16)` in high nibble.
    Block32SplitHalf,
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

#[derive(Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

struct TensorMeta {
    dtype: Dtype,
    shape: Vec<usize>,
    file_offset: u64,
    nbytes: usize,
}

struct OpenedShard {
    file: File,
    tensors: HashMap<String, TensorMeta>,
}

fn parse_st_dtype(s: &str) -> Result<Dtype> {
    match s {
        "F32" => Ok(Dtype::F32),
        "BF16" => Ok(Dtype::BF16),
        "F16" => Ok(Dtype::F16),
        "U8" => Ok(Dtype::U8),
        "I8" => Ok(Dtype::I8),
        "I32" => Ok(Dtype::I32),
        "I64" => Ok(Dtype::I64),
        "U16" => Ok(Dtype::U16),
        "U32" => Ok(Dtype::U32),
        "U64" => Ok(Dtype::U64),
        "F64" => Ok(Dtype::F64),
        "F8_E4M3" => Ok(Dtype::F8_E4M3),
        "F8_E5M2" => Ok(Dtype::F8_E5M2),
        other => bail!("unsupported safetensors dtype `{other}`"),
    }
}

/// Zero-mmap, `F_NOCACHE` pread sharded safetensors loader for Mistral `consolidated.safetensors.index.json`.
/// Parses each shard's JSON header ONCE and streams only the exact requested tensor bytes via `pread`
/// with `F_NOCACHE` on macOS (zero 59 GiB page-cache bloat when sharing UMA with live Metal serves!).
pub struct NemoChonkSafetensors {
    dir: PathBuf,
    weight_map: HashMap<String, String>,
    shards: HashMap<String, OpenedShard>,
}

impl NemoChonkSafetensors {
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let idx_path = dir.join("consolidated.safetensors.index.json");
        let text = std::fs::read_to_string(&idx_path)
            .with_context(|| format!("read {}", idx_path.display()))?;
        let idx: SafetensorsIndex =
            serde_json::from_str(&text).with_context(|| format!("parse {}", idx_path.display()))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            weight_map: idx.weight_map,
            shards: HashMap::new(),
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    fn ensure_shard(&mut self, fname: &str) -> Result<&OpenedShard> {
        if !self.shards.contains_key(fname) {
            let p = self.dir.join(fname);
            let mut f = File::open(&p).with_context(|| format!("open shard {}", p.display()))?;
            let mut hdr_len_b = [0u8; 8];
            f.read_exact(&mut hdr_len_b)
                .with_context(|| format!("read header len of {fname}"))?;
            let hdr_len = u64::from_le_bytes(hdr_len_b);
            let mut hdr_buf = vec![0u8; hdr_len as usize];
            f.read_exact(&mut hdr_buf)
                .with_context(|| format!("read header json of {fname}"))?;
            let data_base = 8u64 + hdr_len;
            let raw_map: HashMap<String, serde_json::Value> = serde_json::from_slice(&hdr_buf)
                .with_context(|| format!("parse safetensors header json of {fname}"))?;
            let mut tensors = HashMap::with_capacity(raw_map.len());
            for (k, v) in raw_map {
                if k == "__metadata__" {
                    continue;
                }
                let ent: RawTensorEntry = serde_json::from_value(v)
                    .with_context(|| format!("parse tensor meta `{k}` in {fname}"))?;
                let start = ent.data_offsets[0];
                let end = ent.data_offsets[1];
                if end < start {
                    bail!("invalid offsets [{start}, {end}] for `{k}` in {fname}");
                }
                tensors.insert(
                    k,
                    TensorMeta {
                        dtype: parse_st_dtype(&ent.dtype)?,
                        shape: ent.shape,
                        file_offset: data_base + start,
                        nbytes: (end - start) as usize,
                    },
                );
            }
            #[cfg(target_os = "macos")]
            unsafe {
                let _ = fcntl(f.as_raw_fd(), F_NOCACHE, 1);
            }
            let _ = f.seek(SeekFrom::Start(0));
            self.shards.insert(fname.to_string(), OpenedShard { file: f, tensors });
        }
        Ok(self.shards.get(fname).unwrap())
    }

    pub fn with_tensor<T, F>(&mut self, name: &str, f: F) -> Result<T>
    where
        F: FnOnce(Dtype, &[usize], &[u8]) -> Result<T>,
    {
        let fname = self
            .weight_map
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing tensor `{name}` in safetensors index"))?
            .clone();
        let shard = self.ensure_shard(&fname)?;
        let meta = shard
            .tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing tensor `{name}` in shard {fname}"))?;
        let mut buf = vec![0u8; meta.nbytes];
        #[cfg(unix)]
        shard
            .file
            .read_exact_at(&mut buf, meta.file_offset)
            .with_context(|| format!("pread `{name}` ({} B) from {fname}", meta.nbytes))?;
        #[cfg(not(unix))]
        {
            let mut cf = shard.file.try_clone()?;
            cf.seek(SeekFrom::Start(meta.file_offset))?;
            cf.read_exact(&mut buf)?;
        }
        f(meta.dtype, &meta.shape, &buf)
    }

    /// Read a BF16 or F32 tensor directly as `Vec<f32>`.
    pub fn read_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.with_tensor(name, |dt, shape, data| {
            let n: usize = shape.iter().product();
            let mut out = Vec::with_capacity(n);
            match dt {
                Dtype::BF16 => {
                    for c in data.chunks_exact(2) {
                        out.push(bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32());
                    }
                }
                Dtype::F32 => {
                    for c in data.chunks_exact(4) {
                        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
                other => bail!("read_f32({name}): unsupported dtype {other:?}"),
            }
            Ok((shape.to_vec(), out))
        })
    }

    /// Read raw packed MXFP4 (`U8 [rows, cols/2]`) and UE8M0 scales (`U8 [rows, cols/32]`) for one routed expert matrix.
    pub fn read_expert_mxfp4_raw(
        &mut self,
        weight_name: &str,
        scale_name: &str,
    ) -> Result<(usize, usize, Vec<u8>, Vec<u8>)> {
        let (rows, half_cols, w_bytes) = self.with_tensor(weight_name, |dt, shape, data| {
            if dt != Dtype::U8 || shape.len() != 2 {
                bail!("expected U8 2D MXFP4 weight for {weight_name}, got {dt:?} {shape:?}");
            }
            Ok((shape[0], shape[1], data.to_vec()))
        })?;
        let cols = half_cols * 2;
        if !cols.is_multiple_of(32) {
            bail!("{weight_name}: cols={cols} not divisible by 32");
        }
        let (s_rows, s_cols, s_bytes) = self.with_tensor(scale_name, |dt, shape, data| {
            if dt != Dtype::U8 || shape.len() != 2 {
                bail!("expected U8 2D MXFP4 scale for {scale_name}, got {dt:?} {shape:?}");
            }
            Ok((shape[0], shape[1], data.to_vec()))
        })?;
        if s_rows != rows || s_cols != cols / 32 {
            bail!(
                "{scale_name}: scale shape [{s_rows}, {s_cols}] mismatches weight [{rows}, {cols}]"
            );
        }
        Ok((rows, cols, w_bytes, s_bytes))
    }

    /// Dequantize a Mistral `PackMxfp4RoutedExperts` matrix directly to row-major `[rows, cols]` `Vec<f32>`.
    pub fn read_expert_mxfp4_f32(
        &mut self,
        weight_name: &str,
        scale_name: &str,
        order: Mxfp4Order,
    ) -> Result<(usize, usize, Vec<f32>)> {
        let (rows, cols, w_bytes, s_bytes) =
            self.read_expert_mxfp4_raw(weight_name, scale_name)?;
        let out = dequant_mxfp4_matrix(&w_bytes, &s_bytes, rows, cols, order)?;
        Ok((rows, cols, out))
    }
}

/// Dequantize packed MXFP4 `[rows, cols/2]` U8 + `[rows, cols/32]` U8 UE8M0 scales to `[rows, cols]` FP32.
pub fn dequant_mxfp4_matrix(
    w_bytes: &[u8],
    s_bytes: &[u8],
    rows: usize,
    cols: usize,
    order: Mxfp4Order,
) -> Result<Vec<f32>> {
    if !cols.is_multiple_of(32) {
        bail!("dequant_mxfp4_matrix: cols={cols} not divisible by 32");
    }
    let nblk = cols / 32;
    let half_cols = cols / 2;
    if w_bytes.len() != rows * half_cols || s_bytes.len() != rows * nblk {
        bail!("dequant_mxfp4_matrix: byte length mismatch");
    }
    let mut out = vec![0.0f32; rows * cols];
    let err_flag = std::sync::atomic::AtomicUsize::new(usize::MAX);
    let out_ptr = out.as_mut_ptr() as usize;
    let decode_row = |r: usize| {
        let wr = &w_bytes[r * half_cols..(r + 1) * half_cols];
        let sr = &s_bytes[r * nblk..(r + 1) * nblk];
        let dr = unsafe {
            std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(r * cols), cols)
        };
        for b in 0..nblk {
            let e = sr[b];
            if e == 0xFF {
                let _ = err_flag.compare_exchange(
                    usize::MAX,
                    r * nblk + b,
                    std::sync::atomic::Ordering::Relaxed,
                    std::sync::atomic::Ordering::Relaxed,
                );
                return;
            }
            let d = e8m0_half(e);
            let wb = &wr[b * 16..(b + 1) * 16];
            let db = &mut dr[b * 32..(b + 1) * 32];
            match order {
                Mxfp4Order::InterleavedLoHi => {
                    for j in 0..16 {
                        let byte = wb[j];
                        let lo = (byte & 0x0F) as usize;
                        let hi = ((byte >> 4) & 0x0F) as usize;
                        db[2 * j] = (MXFP4_KVALUES[lo] as f32) * d;
                        db[2 * j + 1] = (MXFP4_KVALUES[hi] as f32) * d;
                    }
                }
                Mxfp4Order::Block32SplitHalf => {
                    for j in 0..16 {
                        let byte = wb[j];
                        let lo = (byte & 0x0F) as usize;
                        let hi = ((byte >> 4) & 0x0F) as usize;
                        db[j] = (MXFP4_KVALUES[lo] as f32) * d;
                        db[16 + j] = (MXFP4_KVALUES[hi] as f32) * d;
                    }
                }
            }
        }
    };
    if rows >= 32 {
        crate::nemochonk::par_for(rows, decode_row);
    } else {
        for r in 0..rows {
            decode_row(r);
        }
    }
    let bad = err_flag.load(std::sync::atomic::Ordering::Relaxed);
    if bad != usize::MAX {
        bail!(
            "dequant_mxfp4_matrix: NaN UE8M0 scale 0xFF at row {} blk {}",
            bad / nblk,
            bad % nblk
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxfp4_interleaved_and_split_half_exact_zero_and_scale() {
        // e = 127 => e8m0_half(127) = 0.5; MXFP4_KVALUES = [0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12]
        // nibble 0x2 -> 2 * 0.5 = 1.0, nibble 0xF -> -12 * 0.5 = -6.0, nibble 0x8 -> -0.0 == 0.0
        let mut w = vec![0u8; 16];
        w[0] = 0xF2; // lo=2 (+1.0), hi=15 (-6.0)
        w[1] = 0x80; // lo=0 (0.0), hi=8 (0.0)
        let s = vec![127u8; 1];
        let a = dequant_mxfp4_matrix(&w, &s, 1, 32, Mxfp4Order::InterleavedLoHi).unwrap();
        assert_eq!(a[0], 1.0);
        assert_eq!(a[1], -6.0);
        assert_eq!(a[2], 0.0);
        assert_eq!(a[3], 0.0);

        let b = dequant_mxfp4_matrix(&w, &s, 1, 32, Mxfp4Order::Block32SplitHalf).unwrap();
        assert_eq!(b[0], 1.0);
        assert_eq!(b[16], -6.0);
        assert_eq!(b[1], 0.0);
        assert_eq!(b[17], 0.0);
    }
}
