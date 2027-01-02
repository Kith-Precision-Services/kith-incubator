// SPDX-License-Identifier: Apache-2.0
//! A weight file, mapped and read by name: upstream's safetensors or our own GGUF, the same tensors either way.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;

use crate::lora::gguf;

use super::kern::{bf, Mat};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    F16,
    Bf16,
    /// Blocks of 32 signed bytes under one F16 scale.
    Q8,
}

#[derive(Clone, Debug)]
pub struct Entry {
    /// Which of the store's files holds it.
    file: usize,
    pub kind: Kind,
    /// Slowest axis first, as upstream writes it.
    pub shape: Vec<usize>,
    pub start: usize,
    pub bytes: usize,
}

pub struct Store {
    pub path: PathBuf,
    maps: Vec<Arc<Mmap>>,
    entries: HashMap<String, Entry>,
}

impl Store {
    pub fn open(path: &Path) -> Result<Store> {
        Store::open_all(&[path])
    }

    /// A model cut into several files, read as one.
    pub fn open_all(paths: &[&Path]) -> Result<Store> {
        let mut s = Store { path: paths.first().context("voice: no weight file")?.to_path_buf(), maps: Vec::new(), entries: HashMap::new() };
        for path in paths {
            let f = File::open(path).with_context(|| format!("voice: opening {}", path.display()))?;
            // SAFETY: a weight file is read-only to us, and nothing of ours rewrites one in place.
            let map = Arc::new(unsafe { Mmap::map(&f) }.with_context(|| format!("voice: mapping {}", path.display()))?);
            let found = if map.starts_with(b"GGUF") { from_gguf(&map) } else { from_safetensors(&map) }
                .with_context(|| format!("voice: reading {}", path.display()))?;
            for (name, mut e) in found {
                ensure!(e.start.checked_add(e.bytes).is_some_and(|end| end <= map.len()), "voice: {name} runs past the file");
                e.file = s.maps.len();
                ensure!(s.entries.insert(name.clone(), e).is_none(), "voice: {name} is in two files");
            }
            s.maps.push(map);
        }
        Ok(s)
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = (&String, &Entry)> {
        self.entries.iter()
    }

    pub fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries.get(name).with_context(|| format!("voice: no tensor {name} in {}", self.path.display()))
    }

    /// The tensor's own bytes, as the file holds them.
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let e = self.entry(name)?;
        Ok(&self.maps[e.file][e.start..e.start + e.bytes])
    }

    /// A tensor in F32, its shape checked.
    pub fn f32s(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let e = self.entry(name)?;
        ensure!(e.shape == shape, "voice: {name} is {:?}, not {shape:?}", e.shape);
        let raw = self.bytes(name)?;
        let pair = |c: &[u8]| u16::from_le_bytes([c[0], c[1]]);
        Ok(match e.kind {
            Kind::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            Kind::F16 => raw.chunks_exact(2).map(|c| half::f16::from_bits(pair(c)).to_f32()).collect(),
            Kind::Bf16 => raw.chunks_exact(2).map(|c| bf(pair(c))).collect(),
            Kind::Q8 => gguf::dequant_q8_0(raw, shape.iter().product())?,
        })
    }

    /// A matrix, read where it lies when the file holds BF16 or Q8_0 and in F32 otherwise.
    pub fn mat(&self, name: &str, rows: usize, cols: usize) -> Result<Mat> {
        let e = self.entry(name)?;
        ensure!(e.shape == [rows, cols], "voice: {name} is {:?}, not [{rows}, {cols}]", e.shape);
        let map = || self.maps[e.file].clone();
        let lies = match e.kind {
            Kind::Bf16 => Mat::from_bf16(rows, cols, map(), e.start),
            Kind::Q8 => Mat::from_q8(rows, cols, map(), e.start),
            _ => None,
        };
        if let Some(m) = lies {
            return Ok(m);
        }
        Ok(Mat::from_f32(rows, cols, self.f32s(name, &[rows, cols])?))
    }
}

fn from_safetensors(map: &[u8]) -> Result<HashMap<String, Entry>> {
    use safetensors::Dtype;
    let (head, meta) = safetensors::SafeTensors::read_metadata(map)?;
    let data = head + 8;
    let mut out = HashMap::new();
    for (name, t) in meta.tensors() {
        let kind = match t.dtype {
            Dtype::F32 => Kind::F32,
            Dtype::F16 => Kind::F16,
            Dtype::BF16 => Kind::Bf16,
            d => bail!("voice: {name} is {d:?}"),
        };
        let (a, b) = t.data_offsets;
        out.insert(name, Entry { file: 0, kind, shape: t.shape.clone(), start: data + a, bytes: b - a });
    }
    Ok(out)
}

fn from_gguf(map: &[u8]) -> Result<HashMap<String, Entry>> {
    let mut out = HashMap::new();
    for t in gguf::decode_raw_header(map)?.info.tensors {
        let kind = match t.dtype {
            gguf::TYPE_F32 => Kind::F32,
            gguf::TYPE_F16 => Kind::F16,
            gguf::TYPE_BF16 => Kind::Bf16,
            gguf::TYPE_Q8_0 => Kind::Q8,
            d => bail!("voice: {} is {}", t.name, gguf::dtype_name(d)),
        };
        let shape = t.ne.iter().rev().map(|&d| d as usize).collect();
        out.insert(t.name, Entry { file: 0, kind, shape, start: t.start, bytes: t.nbytes });
    }
    Ok(out)
}
