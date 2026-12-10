//! GGUF v3, the part a LoRA adapter needs: string, u32 and f32 values, F32 tensors, alignment 32.
//!
//! The layout is GGUF v3 (the writer convert_lora_to_gguf drives): magic, version 3, tensor count, kv count; each kv a
//! string key, a u32 type and the value; each tensor a name, its dims in GGUF order (the fastest axis first, so a numpy
//! `[rows, cols]` is `ne = [cols, rows]`), its type and an offset into the data; then the data, every tensor padded to
//! the alignment. A file is written whole to a temp name, fsynced and renamed in (R15's way), never in place.
//!
//! The crate's own (`pub(crate) mod gguf`): a GGUF is written only at a [`StepAdapterPath`], which only a `StepAdapters`
//! mints, so no outside caller writes one anywhere.

use std::fs::File;
use std::io::Write;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum LinkError {
    #[error("gguf: {0}")]
    Gguf(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, LinkError>;


pub const MAGIC: &[u8; 4] = b"GGUF";
pub const VERSION: u32 = 3;
pub const ALIGNMENT: usize = 32;
/// GGUF's value type ids (GGUF v3 value type).
const T_U8: u32 = 0;
const T_I8: u32 = 1;
const T_U16: u32 = 2;
const T_I16: u32 = 3;
const T_U32: u32 = 4;
const T_I32: u32 = 5;
const T_F32: u32 = 6;
const T_BOOL: u32 = 7;
const T_STRING: u32 = 8;
const T_ARRAY: u32 = 9;
const T_U64: u32 = 10;
const T_I64: u32 = 11;
const T_F64: u32 = 12;
/// GGUF tensor type ids (gguf_tensor_type).
pub const TYPE_F32: u32 = 0;
pub const TYPE_F16: u32 = 1;
pub const TYPE_Q8_0: u32 = 8;
pub const TYPE_IQ2_XXS: u32 = 16;
pub const TYPE_IQ2_S: u32 = 22;
pub const TYPE_BF16: u32 = 30;
pub const TYPE_MXFP4: u32 = 39;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Str(String),
    U32(u32),
    U64(u64),
    F32(f32),
}

/// One F32 tensor, its data row-major in the numpy shape; `ne` is that shape reversed, as GGUF stores it.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub name: String,
    /// GGUF order: `ne[0]` is the fastest axis.
    pub ne: Vec<u64>,
    pub data: Vec<f32>,
}

impl Tensor {
    /// A tensor from its numpy shape (`[rows, cols]`) and row-major data.
    pub fn from_shape(name: impl Into<String>, shape: &[usize], data: Vec<f32>) -> Result<Tensor> {
        let name = name.into();
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(LinkError::Gguf(format!("tensor {name}: shape {shape:?} holds {n} values, given {}", data.len())));
        }
        Ok(Tensor { name, ne: shape.iter().rev().map(|&d| d as u64).collect(), data })
    }
}

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    while !buf.len().is_multiple_of(align) {
        buf.push(0);
    }
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

/// A tensor with explicit storage dtype (`TYPE_F32` or `TYPE_F16`) for sidecar export.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedTensor {
    pub name: String,
    /// GGUF order: `ne[0]` is the fastest axis.
    pub ne: Vec<u64>,
    pub dtype: u32,
    pub data: Vec<f32>,
}

impl TypedTensor {
    pub fn from_shape(name: impl Into<String>, shape: &[usize], dtype: u32, data: Vec<f32>) -> Result<TypedTensor> {
        let name = name.into();
        if dtype != TYPE_F32 && dtype != TYPE_F16 {
            return Err(LinkError::Gguf(format!("tensor {name}: unsupported export dtype {dtype} (F32 or F16 only)")));
        }
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(LinkError::Gguf(format!("tensor {name}: shape {shape:?} holds {n} values, given {}", data.len())));
        }
        Ok(TypedTensor { name, ne: shape.iter().rev().map(|&d| d as u64).collect(), dtype, data })
    }
}

/// Encode a GGUF v3 file with F32 and/or F16 tensors.
pub fn encode_typed(kv: &[(String, Value)], tensors: &[TypedTensor]) -> Vec<u8> {
    let raw: Vec<RawTensor> = tensors
        .iter()
        .map(|t| RawTensor {
            name: t.name.clone(),
            ne: t.ne.clone(),
            dtype: t.dtype,
            bytes: if t.dtype == TYPE_F16 {
                t.data.iter().flat_map(|&x| half::f16::from_f32(x).to_le_bytes()).collect()
            } else {
                t.data.iter().flat_map(|&x| x.to_le_bytes()).collect()
            },
        })
        .collect();
    encode_raw(kv, &raw)
}

/// A tensor already in its GGUF bytes (any type: an MXFP4 block run, Q8_0, ...), `ne` in GGUF order.
#[derive(Debug, Clone, PartialEq)]
pub struct RawTensor {
    pub name: String,
    pub ne: Vec<u64>,
    pub dtype: u32,
    pub bytes: Vec<u8>,
}

/// Encode a GGUF v3 file from tensors given as their bytes (the one writer `encode_typed` composes).
pub fn encode_raw(kv: &[(String, Value)], tensors: &[RawTensor]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&VERSION.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for (k, v) in kv {
        put_str(&mut b, k);
        match v {
            Value::Str(s) => {
                b.extend_from_slice(&T_STRING.to_le_bytes());
                put_str(&mut b, s);
            }
            Value::U32(x) => {
                b.extend_from_slice(&T_U32.to_le_bytes());
                b.extend_from_slice(&x.to_le_bytes());
            }
            Value::U64(x) => {
                b.extend_from_slice(&T_U64.to_le_bytes());
                b.extend_from_slice(&x.to_le_bytes());
            }
            Value::F32(x) => {
                b.extend_from_slice(&T_F32.to_le_bytes());
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    let mut offset = 0usize;
    for t in tensors {
        put_str(&mut b, &t.name);
        b.extend_from_slice(&(t.ne.len() as u32).to_le_bytes());
        for d in &t.ne {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&t.dtype.to_le_bytes());
        b.extend_from_slice(&(offset as u64).to_le_bytes());
        offset += t.bytes.len() + (ALIGNMENT - t.bytes.len() % ALIGNMENT) % ALIGNMENT;
    }
    pad_to(&mut b, ALIGNMENT);
    for t in tensors {
        b.extend_from_slice(&t.bytes);
        pad_to(&mut b, ALIGNMENT);
    }
    b
}

/// Write bytes atomically to any standalone path (temp file beside target, fsync, rename) and return lowercase hex SHA-256.
pub fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<String> {
    use sha2::{Digest, Sha256};
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let name = path.file_name().ok_or_else(|| LinkError::Gguf(format!("no file name in {}", path.display())))?;
    let tmp = parent.join(format!(".{}.{}.tmp", name.to_string_lossy(), std::process::id()));
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    let mut h = Sha256::new();
    h.update(bytes);
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// The file's bytes: `kv` in the order given, `tensors` in the order given.
#[allow(dead_code)]
pub(crate) fn encode(kv: &[(String, Value)], tensors: &[Tensor]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&VERSION.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for (k, v) in kv {
        put_str(&mut b, k);
        match v {
            Value::Str(s) => {
                b.extend_from_slice(&T_STRING.to_le_bytes());
                put_str(&mut b, s);
            }
            Value::U32(x) => {
                b.extend_from_slice(&T_U32.to_le_bytes());
                b.extend_from_slice(&x.to_le_bytes());
            }
            Value::U64(x) => {
                b.extend_from_slice(&T_U64.to_le_bytes());
                b.extend_from_slice(&x.to_le_bytes());
            }
            Value::F32(x) => {
                b.extend_from_slice(&T_F32.to_le_bytes());
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    let mut offset = 0usize;
    for t in tensors {
        put_str(&mut b, &t.name);
        b.extend_from_slice(&(t.ne.len() as u32).to_le_bytes());
        for d in &t.ne {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&TYPE_F32.to_le_bytes());
        b.extend_from_slice(&(offset as u64).to_le_bytes());
        let nbytes = t.data.len() * 4;
        offset += nbytes + (ALIGNMENT - nbytes % ALIGNMENT) % ALIGNMENT;
    }
    pad_to(&mut b, ALIGNMENT);
    for t in tensors {
        for x in &t.data {
            b.extend_from_slice(&x.to_le_bytes());
        }
        pad_to(&mut b, ALIGNMENT);
    }
    b
}



/// What a read of a GGUF holds: the keys in file order, each tensor's header and where its data starts.
#[derive(Debug, Clone, PartialEq)]
pub struct Info {
    pub kv: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub ne: Vec<u64>,
    pub dtype: u32,
    /// Absolute offset of its data in the file.
    pub start: usize,
    pub nbytes: usize,
}

impl Info {
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kv.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key) {
            Some(Value::Str(s)) => Some(s),
            _ => None,
        }
    }

    /// A tensor's header by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// An F32 tensor's values out of the file's `bytes`.
    pub fn f32s(&self, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
        let t = self.tensor(name).ok_or_else(|| LinkError::Gguf(format!("no tensor {name}")))?;
        if t.dtype != TYPE_F32 {
            return Err(LinkError::Gguf(format!("tensor {name} is type {}, not F32", t.dtype)));
        }
        Ok(bytes[t.start..t.start + t.nbytes].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Raw bytes slice of a tensor inside `bytes`.
    pub fn raw<'a>(&self, bytes: &'a [u8], name: &str) -> Result<(&'a [u8], &TensorInfo)> {
        let t = self.tensor(name).ok_or_else(|| LinkError::Gguf(format!("no tensor {name}")))?;
        Ok((&bytes[t.start..t.start + t.nbytes], t))
    }

    /// Dequantize a tensor (`F32`, `F16`, `BF16`, `Q8_0`, `MXFP4`) into `Vec<f32>`.
    pub fn dequant_f32(&self, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
        let (raw, t) = self.raw(bytes, name)?;
        let n = t.ne.iter().product::<u64>() as usize;
        match t.dtype {
            TYPE_F32 => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            TYPE_F16 => Ok(raw.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()),
            TYPE_BF16 => Ok(raw.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()),
            TYPE_Q8_0 => dequant_q8_0(raw, n),
            TYPE_IQ2_XXS => crate::loop_moe::iq2::dequant_iq2_xxs(raw, n).map_err(LinkError::Gguf),
            TYPE_IQ2_S => crate::loop_moe::iq2::dequant_iq2_s(raw, n).map_err(LinkError::Gguf),
            TYPE_MXFP4 => crate::loop_moe::dequant::mxfp4(raw, n).map_err(|e| LinkError::Gguf(e.to_string())),
            d => Err(LinkError::Gguf(format!("tensor {name}: unsupported dtype {d} for f32 dequant"))),
        }
    }
}

/// reference Q8_0 block (34 bytes per 32 values: 2-byte f16 scale + 32 signed int8 weights) -> f32.
pub fn dequant_q8_0(raw: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(32) || raw.len() != (n / 32) * 34 {
        return Err(LinkError::Gguf(format!("Q8_0: {} bytes for {n} values (want 34 per 32)", raw.len())));
    }
    let mut out = vec![0f32; n];
    for (b, blk) in raw.chunks_exact(34).enumerate() {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        for j in 0..32 {
            out[b * 32 + j] = (blk[2 + j] as i8) as f32 * d;
        }
    }
    Ok(out)
}

fn tensor_nbytes(dtype: u32, ne: &[u64]) -> Result<usize> {
    let n = ne.iter().product::<u64>() as usize;
    match dtype {
        TYPE_F32 => Ok(n * 4),
        TYPE_F16 | TYPE_BF16 => Ok(n * 2),
        TYPE_Q8_0 => {
            if !n.is_multiple_of(32) {
                return Err(LinkError::Gguf(format!("Q8_0 element count {n} not a multiple of 32")));
            }
            Ok((n / 32) * 34)
        }
        TYPE_MXFP4 => {
            if !n.is_multiple_of(32) {
                return Err(LinkError::Gguf(format!("MXFP4 element count {n} not a multiple of 32")));
            }
            Ok((n / 32) * crate::loop_moe::dequant::MXFP4_BLOCK_BYTES)
        }
        TYPE_IQ2_XXS => {
            if !n.is_multiple_of(crate::loop_moe::iq2::IQ2_XXS_BLOCK_ELEMS) {
                return Err(LinkError::Gguf(format!("IQ2_XXS element count {n} not a multiple of 256")));
            }
            Ok((n / crate::loop_moe::iq2::IQ2_XXS_BLOCK_ELEMS) * crate::loop_moe::iq2::IQ2_XXS_BLOCK_BYTES)
        }
        TYPE_IQ2_S => {
            if !n.is_multiple_of(crate::loop_moe::iq2::IQ2_S_BLOCK_ELEMS) {
                return Err(LinkError::Gguf(format!("IQ2_S element count {n} not a multiple of 256")));
            }
            Ok((n / crate::loop_moe::iq2::IQ2_S_BLOCK_ELEMS) * crate::loop_moe::iq2::IQ2_S_BLOCK_BYTES)
        }
        d => Err(LinkError::Gguf(format!("unsupported GGUF tensor dtype {d}"))),
    }
}

fn skip_value(c: &mut Cur<'_>, vtype: u32) -> Result<Option<Value>> {
    match vtype {
        T_U8 | T_I8 | T_BOOL => { c.take(1)?; Ok(None) }
        T_U16 | T_I16 => { c.take(2)?; Ok(None) }
        T_U32 => Ok(Some(Value::U32(c.u32()?))),
        T_I32 => { c.take(4)?; Ok(None) }
        T_F32 => Ok(Some(Value::F32(f32::from_le_bytes(c.take(4)?.try_into().unwrap())))),
        T_U64 => Ok(Some(Value::U64(c.u64()?))),
        T_I64 | T_F64 => { c.take(8)?; Ok(None) }
        T_STRING => Ok(Some(Value::Str(c.string()?))),
        T_ARRAY => {
            let elem = c.u32()?;
            let len = c.u64()? as usize;
            for _ in 0..len {
                skip_value(c, elem)?;
            }
            Ok(None)
        }
        t => Err(LinkError::Gguf(format!("unknown GGUF metadata value type {t}"))),
    }
}

/// Read any GGUF v3 file's headers (supporting full metadata types, custom `general.alignment`, and F32/F16/BF16/Q8_0/MXFP4 tensors).
pub fn decode_any(bytes: &[u8]) -> Result<Info> {
    let mut c = Cur { b: bytes, i: 0 };
    if c.take(4)? != MAGIC {
        return Err(LinkError::Gguf("not a GGUF (magic)".into()));
    }
    let ver = c.u32()?;
    if ver != VERSION {
        return Err(LinkError::Gguf(format!("GGUF version {ver}, this reads {VERSION}")));
    }
    let (nt, nkv) = (c.u64()? as usize, c.u64()? as usize);
    let mut kv = Vec::new();
    let mut align = ALIGNMENT;
    for _ in 0..nkv {
        let key = c.string()?;
        let vt = c.u32()?;
        if let Some(v) = skip_value(&mut c, vt)? {
            if key == "general.alignment" {
                if let Value::U32(a) = v {
                    align = (a as usize).max(1);
                }
            }
            kv.push((key, v));
        }
    }
    let mut heads = Vec::with_capacity(nt);
    for _ in 0..nt {
        let name = c.string()?;
        let nd = c.u32()? as usize;
        let mut ne = Vec::with_capacity(nd);
        for _ in 0..nd {
            ne.push(c.u64()?);
        }
        let dtype = c.u32()?;
        let off = c.u64()? as usize;
        heads.push((name, ne, dtype, off));
    }
    let data_start = c.i.div_ceil(align) * align;
    let mut tensors = Vec::with_capacity(nt);
    for (name, ne, dtype, off) in heads {
        let nbytes = tensor_nbytes(dtype, &ne)?;
        let start = data_start + off;
        if start + nbytes > bytes.len() {
            return Err(LinkError::Gguf(format!("tensor {name} runs past the end of the file")));
        }
        tensors.push(TensorInfo { name, ne, dtype, start, nbytes });
    }
    Ok(Info { kv, tensors })
}

struct Cur<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.i.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| LinkError::Gguf("file ends inside a header".into()))?;
        let s = &self.b[self.i..end];
        self.i = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|e| LinkError::Gguf(format!("a string is not utf-8: {e}")))
    }
}

/// Read a GGUF's headers. Value types beyond string, u32, u64 and f32 are refused by name: this reader proves what the
/// writer writes, it is not a general GGUF reader.
pub fn decode(bytes: &[u8]) -> Result<Info> {
    let mut c = Cur { b: bytes, i: 0 };
    if c.take(4)? != MAGIC {
        return Err(LinkError::Gguf("not a GGUF (magic)".into()));
    }
    let ver = c.u32()?;
    if ver != VERSION {
        return Err(LinkError::Gguf(format!("GGUF version {ver}, this reads {VERSION}")));
    }
    let (nt, nkv) = (c.u64()? as usize, c.u64()? as usize);
    let mut kv = Vec::with_capacity(nkv);
    for _ in 0..nkv {
        let key = c.string()?;
        let v = match c.u32()? {
            T_STRING => Value::Str(c.string()?),
            T_U32 => Value::U32(c.u32()?),
            T_U64 => Value::U64(c.u64()?),
            T_F32 => Value::F32(f32::from_le_bytes(c.take(4)?.try_into().unwrap())),
            t => return Err(LinkError::Gguf(format!("key {key}: value type {t} is not one this reader speaks"))),
        };
        kv.push((key, v));
    }
    let mut heads = Vec::with_capacity(nt);
    for _ in 0..nt {
        let name = c.string()?;
        let nd = c.u32()? as usize;
        let mut ne = Vec::with_capacity(nd);
        for _ in 0..nd {
            ne.push(c.u64()?);
        }
        let dtype = c.u32()?;
        let off = c.u64()? as usize;
        heads.push((name, ne, dtype, off));
    }
    let data_start = c.i.div_ceil(ALIGNMENT) * ALIGNMENT;
    let mut tensors = Vec::with_capacity(nt);
    for (name, ne, dtype, off) in heads {
        if dtype != TYPE_F32 {
            return Err(LinkError::Gguf(format!("tensor {name}: type {dtype}, this reads F32")));
        }
        let nbytes = ne.iter().product::<u64>() as usize * 4;
        let start = data_start + off;
        if start + nbytes > bytes.len() {
            return Err(LinkError::Gguf(format!("tensor {name} runs past the end of the file")));
        }
        tensors.push(TensorInfo { name, ne, dtype, start, nbytes });
    }
    Ok(Info { kv, tensors })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> (Vec<(String, Value)>, Vec<Tensor>) {
        let kv = vec![
            ("general.type".to_string(), Value::Str("adapter".into())),
            ("x.count".to_string(), Value::U32(7)),
            ("adapter.lora.alpha".to_string(), Value::F32(4.0)),
            ("x.big".to_string(), Value::U64(1 << 40)),
        ];
        let t = vec![
            Tensor::from_shape("a", &[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
            Tensor::from_shape("b", &[1, 1], vec![-0.5]).unwrap(),
        ];
        (kv, t)
    }

    #[test]
    fn annul_link_gguf_round_trips_keys_and_tensors() {
        let (kv, t) = sample();
        let bytes = encode(&kv, &t);
        assert_eq!(bytes.len() % ALIGNMENT, 0, "the file ends on the alignment, as gguf-py pads it");
        let info = decode(&bytes).unwrap();
        assert_eq!(info.kv, kv);
        assert_eq!(info.tensor("a").unwrap().ne, vec![3, 2], "numpy [2, 3] is GGUF ne [3, 2]");
        assert_eq!(info.f32s(&bytes, "a").unwrap(), t[0].data);
        assert_eq!(info.f32s(&bytes, "b").unwrap(), vec![-0.5]);
        assert_eq!(info.tensor("b").unwrap().start % ALIGNMENT, 0, "every tensor starts aligned");
    }

    #[test]
    fn annul_link_gguf_refuses_a_file_that_is_not_whole() {
        let (kv, t) = sample();
        let bytes = encode(&kv, &t);
        assert!(decode(&bytes[..10]).is_err());
        assert!(decode(&bytes[..bytes.len() - 40]).is_err());
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(decode(&bad).is_err());
    }

    #[test]
    fn annul_link_gguf_tensor_shape_must_match_its_data() {
        assert!(Tensor::from_shape("a", &[2, 3], vec![0.0; 5]).is_err());
    }


    #[test]
    fn annul_link_gguf_encode_typed_f16_and_q8_0_dequant() {
        let kv = vec![
            ("general.architecture".to_string(), Value::Str("gpt-oss".into())),
            ("gpt-oss.loop.start".to_string(), Value::U32(20)),
        ];
        let ts = vec![
            TypedTensor::from_shape("f32_w", &[2, 2], TYPE_F32, vec![1.0, -2.5, 0.25, 4.0]).unwrap(),
            TypedTensor::from_shape("f16_w", &[2, 2], TYPE_F16, vec![0.5, -1.5, 2.0, 0.0]).unwrap(),
        ];
        let bytes = encode_typed(&kv, &ts);
        let info = decode_any(&bytes).unwrap();
        assert_eq!(info.dequant_f32(&bytes, "f32_w").unwrap(), vec![1.0, -2.5, 0.25, 4.0]);
        assert_eq!(info.dequant_f32(&bytes, "f16_w").unwrap(), vec![0.5, -1.5, 2.0, 0.0]);

        // Exact Q8_0 block: scale = 0.5 (f16), 32 signed int8 weights 0..31 -> 0.0, 0.5, 1.0, ...
        let mut blk = vec![0u8; 34];
        blk[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        for j in 0..32 {
            blk[2 + j] = (j as i8 - 16) as u8;
        }
        let dq = dequant_q8_0(&blk, 32).unwrap();
        for j in 0..32 {
            assert_eq!(dq[j], (j as i8 - 16) as f32 * 0.5);
        }
    }
}
