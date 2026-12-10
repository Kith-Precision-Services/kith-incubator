//! A safetensors file read whole into f64, by name: its checkpoints exported for Rust and the parity set alike.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use safetensors::tensor::Dtype;
use safetensors::SafeTensors;

/// One tensor: its shape and its values in f64 (every source dtype widens exactly).
#[derive(Clone, Debug, PartialEq)]
pub struct T64 {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

impl T64 {
    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn f32(&self) -> Vec<f32> {
        self.data.iter().map(|&v| v as f32).collect()
    }
}

/// Every tensor of `path`, by name.
pub fn read(path: &Path) -> Result<BTreeMap<String, T64>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let st = SafeTensors::deserialize(&bytes).with_context(|| format!("safetensors {}", path.display()))?;
    let mut out = BTreeMap::new();
    for name in st.names() {
        let v = st.tensor(name)?;
        let b = v.data();
        let data: Vec<f64> = match v.dtype() {
            Dtype::F64 => b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(),
            Dtype::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
            Dtype::BF16 => b.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f64()).collect(),
            Dtype::F16 => b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f64()).collect(),
            Dtype::U8 | Dtype::BOOL => b.iter().map(|&x| x as f64).collect(),
            Dtype::I64 => b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
            d => bail!("{}: tensor {name} is {d:?}, which this reader does not widen", path.display()),
        };
        out.insert(name.to_string(), T64 { shape: v.shape().to_vec(), data });
    }
    Ok(out)
}

/// The named tensor, or a refusal that names it.
pub fn get<'a>(set: &'a BTreeMap<String, T64>, name: &str) -> Result<&'a T64> {
    set.get(name).with_context(|| format!("no tensor {name}"))
}
