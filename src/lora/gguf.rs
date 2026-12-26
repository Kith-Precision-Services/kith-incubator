//! GGUF v3, the part a LoRA adapter needs: string, u32 and f32 values, F32 tensors, alignment 32.
//!
//! The layout is GGUF v3 (the writer convert_lora_to_gguf drives): magic, version 3, tensor count, kv count; each kv a
//! string key, a u32 type and the value; each tensor a name, its dims in GGUF order (the fastest axis first, so a numpy
//! `[rows, cols]` is `ne = [cols, rows]`), its type and an offset into the data; then the data, every tensor padded to
//! the alignment. A file is written whole to a temp name, fsynced and renamed in, never in place.
//!
//! The crate's own (`pub(crate) mod gguf`): a GGUF is written only at a [`StepAdapterPath`], which only a `StepAdapters`
//! mints, so no outside caller writes one anywhere.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use sha2::{Digest, Sha256};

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
pub const TYPE_Q4_0: u32 = 2;
pub const TYPE_Q4_1: u32 = 3;
pub const TYPE_Q5_0: u32 = 6;
pub const TYPE_Q5_1: u32 = 7;
pub const TYPE_Q8_0: u32 = 8;
pub const TYPE_Q8_1: u32 = 9;
pub const TYPE_Q2_K: u32 = 10;
pub const TYPE_Q3_K: u32 = 11;
pub const TYPE_Q4_K: u32 = 12;
pub const TYPE_Q5_K: u32 = 13;
pub const TYPE_Q6_K: u32 = 14;
pub const TYPE_Q8_K: u32 = 15;
pub const TYPE_IQ2_XXS: u32 = 16;
pub const TYPE_IQ2_XS: u32 = 17;
pub const TYPE_IQ3_XXS: u32 = 18;
pub const TYPE_IQ1_S: u32 = 19;
pub const TYPE_IQ4_NL: u32 = 20;
pub const TYPE_IQ3_S: u32 = 21;
pub const TYPE_IQ2_S: u32 = 22;
pub const TYPE_IQ4_XS: u32 = 23;
pub const TYPE_I8: u32 = 24;
pub const TYPE_I16: u32 = 25;
pub const TYPE_I32: u32 = 26;
pub const TYPE_I64: u32 = 27;
pub const TYPE_F64: u32 = 28;
pub const TYPE_IQ1_M: u32 = 29;
pub const TYPE_BF16: u32 = 30;
pub const TYPE_TQ1_0: u32 = 34;
pub const TYPE_TQ2_0: u32 = 35;
pub const TYPE_MXFP4: u32 = 39;

/// GGUF v3 tensor type layout table: `(block_elems, block_bytes, display_name)`.
pub fn dtype_block_info(dtype: u32) -> Option<(usize, usize, &'static str)> {
    Some(match dtype {
        TYPE_F32 => (1, 4, "F32"),
        TYPE_F16 => (1, 2, "F16"),
        TYPE_Q4_0 => (32, 18, "Q4_0"),
        TYPE_Q4_1 => (32, 20, "Q4_1"),
        TYPE_Q5_0 => (32, 22, "Q5_0"),
        TYPE_Q5_1 => (32, 24, "Q5_1"),
        TYPE_Q8_0 => (32, 34, "Q8_0"),
        TYPE_Q8_1 => (32, 36, "Q8_1"),
        TYPE_Q2_K => (256, 84, "Q2_K"),
        TYPE_Q3_K => (256, 110, "Q3_K"),
        TYPE_Q4_K => (256, 144, "Q4_K"),
        TYPE_Q5_K => (256, 176, "Q5_K"),
        TYPE_Q6_K => (256, 210, "Q6_K"),
        TYPE_Q8_K => (256, 292, "Q8_K"),
        TYPE_IQ2_XXS => (crate::inkling2::iq2::IQ2_XXS_BLOCK_ELEMS, crate::inkling2::iq2::IQ2_XXS_BLOCK_BYTES, "IQ2_XXS"),
        TYPE_IQ2_XS => (256, 74, "IQ2_XS"),
        TYPE_IQ3_XXS => (256, 98, "IQ3_XXS"),
        TYPE_IQ1_S => (256, 50, "IQ1_S"),
        TYPE_IQ4_NL => (32, 18, "IQ4_NL"),
        TYPE_IQ3_S => (256, 110, "IQ3_S"),
        TYPE_IQ2_S => (crate::inkling2::iq2::IQ2_S_BLOCK_ELEMS, crate::inkling2::iq2::IQ2_S_BLOCK_BYTES, "IQ2_S"),
        TYPE_IQ4_XS => (256, 136, "IQ4_XS"),
        TYPE_I8 => (1, 1, "I8"),
        TYPE_I16 => (1, 2, "I16"),
        TYPE_I32 => (1, 4, "I32"),
        TYPE_I64 => (1, 8, "I64"),
        TYPE_F64 => (1, 8, "F64"),
        TYPE_IQ1_M => (256, 56, "IQ1_M"),
        TYPE_BF16 => (1, 2, "BF16"),
        TYPE_TQ1_0 => (256, 54, "TQ1_0"),
        TYPE_TQ2_0 => (256, 66, "TQ2_0"),
        TYPE_MXFP4 => (32, crate::inkling2::dequant::MXFP4_BLOCK_BYTES, "MXFP4"),
        _ => return None,
    })
}

/// Human-readable GGUF tensor type name (e.g. `"BF16"`, `"MXFP4"`, `"F32"`).
pub fn dtype_name(dtype: u32) -> String {
    match dtype_block_info(dtype) {
        Some((_, _, name)) => name.to_string(),
        None => format!("TYPE_{dtype}"),
    }
}

/// Whether `Info::dequant_f32` supports dequantizing `dtype` to exact F32.
pub fn can_dequant_f32(dtype: u32) -> bool {
    matches!(dtype, TYPE_F32 | TYPE_F16 | TYPE_BF16 | TYPE_Q8_0 | TYPE_IQ2_XXS | TYPE_IQ2_S | TYPE_MXFP4)
}

/// Round `n` up to the next multiple of `align` (with `align >= 1`).
pub fn aligned_len(n: usize, align: usize) -> usize {
    let rem = n % align;
    if rem == 0 { n } else { n + (align - rem) }
}

/// Checked version of `aligned_len`, returning `Err` when `align == 0` or alignment overflows `usize`.
pub fn checked_aligned_len(n: usize, align: usize) -> Result<usize> {
    if align == 0 {
        return Err(LinkError::Gguf("GGUF alignment must be non-zero".into()));
    }
    let rem = n % align;
    if rem == 0 {
        Ok(n)
    } else {
        n.checked_add(align - rem)
            .ok_or_else(|| LinkError::Gguf(format!("GGUF aligned length overflow (n={n}, align={align})")))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Str(String),
    U32(u32),
    U64(u64),
    F32(f32),
    Bool(bool),
    U32Array(Vec<u32>),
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

/// Encode GGUF v3 key-value pairs into raw wire bytes (shared by in-memory and streaming writers).
pub fn encode_kv_pairs(kv: &[(String, Value)]) -> Vec<u8> {
    let mut b = Vec::new();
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
            Value::Bool(v) => {
                b.extend_from_slice(&T_BOOL.to_le_bytes());
                b.push(u8::from(*v));
            }
            Value::U32Array(xs) => {
                b.extend_from_slice(&T_ARRAY.to_le_bytes());
                b.extend_from_slice(&T_U32.to_le_bytes());
                b.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }
    b
}

/// Encode a GGUF v3 file from tensors given as their bytes (the one writer `encode_typed` composes).
pub fn encode_raw(kv: &[(String, Value)], tensors: &[RawTensor]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&VERSION.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    b.extend_from_slice(&encode_kv_pairs(kv));
    let mut offset = 0usize;
    for t in tensors {
        put_str(&mut b, &t.name);
        b.extend_from_slice(&(t.ne.len() as u32).to_le_bytes());
        for d in &t.ne {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&t.dtype.to_le_bytes());
        b.extend_from_slice(&(offset as u64).to_le_bytes());
        offset += aligned_len(t.bytes.len(), ALIGNMENT);
    }
    pad_to(&mut b, ALIGNMENT);
    for t in tensors {
        b.extend_from_slice(&t.bytes);
        pad_to(&mut b, ALIGNMENT);
    }
    b
}

/// Write a GGUF v3 length-prefixed UTF-8 string to any `Write` sink.
pub fn write_str<W: Write>(w: &mut W, s: &str) -> std::io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())
}

/// Write a GGUF v3 string KV entry `(key, value)` to any `Write` sink.
pub fn write_string_kv<W: Write>(w: &mut W, key: &str, val: &str) -> std::io::Result<()> {
    write_str(w, key)?;
    w.write_all(&T_STRING.to_le_bytes())?;
    write_str(w, val)
}

/// Write a GGUF v3 `u32` KV entry `(key, value)` to any `Write` sink.
pub fn write_u32_kv<W: Write>(w: &mut W, key: &str, val: u32) -> std::io::Result<()> {
    write_str(w, key)?;
    w.write_all(&T_U32.to_le_bytes())?;
    w.write_all(&val.to_le_bytes())
}

/// Write zero padding bytes to align `written` to a multiple of `align`.
pub fn write_pad<W: Write>(w: &mut W, written: usize, align: usize) -> std::io::Result<usize> {
    let pad = aligned_len(written, align) - written;
    if pad > 0 {
        const ZEROS: [u8; 64] = [0u8; 64];
        let mut left = pad;
        while left > 0 {
            let chunk = left.min(ZEROS.len());
            w.write_all(&ZEROS[..chunk])?;
            left -= chunk;
        }
    }
    Ok(pad)
}

/// Streaming writer that simultaneously hashes every written byte with SHA-256 and counts total bytes.
pub struct HashingWriter<W: Write> {
    inner: W,
    hasher: Sha256,
    written: u64,
}

impl<W: Write> HashingWriter<W> {
    pub fn new(inner: W) -> Self {
        Self { inner, hasher: Sha256::new(), written: 0 }
    }

    pub fn bytes_written(&self) -> u64 {
        self.written
    }

    pub fn finish(mut self) -> std::io::Result<(W, String, u64)> {
        self.inner.flush()?;
        let hex = self.hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
        Ok((self.inner, hex, self.written))
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Compute lowercase hex SHA-256 of an in-memory byte slice (streaming in 16 MiB chunks).
pub fn sha256_slice(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    for chunk in bytes.chunks(16 << 20) {
        h.update(chunk);
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Compute lowercase hex SHA-256 of a file on disk using streaming reads.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Write bytes atomically to any standalone path (temp file beside target, fsync, rename) and return lowercase hex SHA-256.
pub fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<String> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let name = path.file_name().ok_or_else(|| LinkError::Gguf(format!("no file name in {}", path.display())))?;
    let tmp = parent.join(format!(".{}.{}.tmp", name.to_string_lossy(), std::process::id()));
    let write_res: std::io::Result<()> = (|| {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.flush()?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(sha256_slice(bytes))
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
            Value::Bool(v) => {
                b.extend_from_slice(&T_BOOL.to_le_bytes());
                b.push(u8::from(*v));
            }
            Value::U32Array(xs) => {
                b.extend_from_slice(&T_ARRAY.to_le_bytes());
                b.extend_from_slice(&T_U32.to_le_bytes());
                b.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    b.extend_from_slice(&x.to_le_bytes());
                }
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
        let (raw, t) = self.raw(bytes, name)?;
        if t.dtype != TYPE_F32 {
            return Err(LinkError::Gguf(format!("tensor {name} is type {}, not F32", t.dtype)));
        }
        Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Raw bytes slice of a tensor inside `bytes`.
    pub fn raw<'a>(&self, bytes: &'a [u8], name: &str) -> Result<(&'a [u8], &TensorInfo)> {
        let t = self.tensor(name).ok_or_else(|| LinkError::Gguf(format!("no tensor {name}")))?;
        let end = t
            .start
            .checked_add(t.nbytes)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| LinkError::Gguf(format!("tensor {name} runs past the end of the file")))?;
        Ok((&bytes[t.start..end], t))
    }

    /// Dequantize a tensor (`F32`, `F16`, `BF16`, `Q8_0`, `MXFP4`) into `Vec<f32>`.
    pub fn dequant_f32(&self, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
        let (raw, t) = self.raw(bytes, name)?;
        let n_u64 = tensor_elem_count(&t.ne)?;
        let n = usize::try_from(n_u64)
            .map_err(|_| LinkError::Gguf(format!("tensor {name}: element count {n_u64} overflows usize")))?;
        match t.dtype {
            TYPE_F32 => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            TYPE_F16 => Ok(raw.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()),
            TYPE_BF16 => Ok(raw.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()),
            TYPE_Q8_0 => dequant_q8_0(raw, n),
            TYPE_Q4_0 => dequant_q4_0(raw, n),
            TYPE_IQ2_XXS => crate::inkling2::iq2::dequant_iq2_xxs(raw, n).map_err(LinkError::Gguf),
            TYPE_IQ2_S => crate::inkling2::iq2::dequant_iq2_s(raw, n).map_err(LinkError::Gguf),
            TYPE_MXFP4 => crate::inkling2::dequant::mxfp4(raw, n).map_err(|e| LinkError::Gguf(e.to_string())),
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

/// Standard Q8_0 quantization: 32-element blocks with `d = f16(max_abs / 127.0)` and `q_i = round(x_i / d).clamp(-127, 127)`.
pub fn quant_q8_0(vals: &[f32]) -> Result<Vec<u8>> {
    if !vals.len().is_multiple_of(32) {
        return Err(LinkError::Gguf(format!(
            "Q8_0 quant: {} values not a multiple of 32",
            vals.len()
        )));
    }
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for (bi, blk) in vals.chunks_exact(32).enumerate() {
        let mut max_abs = 0.0f32;
        for &x in blk {
            if !x.is_finite() {
                return Err(LinkError::Gguf(format!("Q8_0 quant: non-finite value {x} in block {bi}")));
            }
            max_abs = max_abs.max(x.abs());
        }
        let d_f16 = half::f16::from_f32(max_abs / 127.0);
        let d = d_f16.to_f32();
        if !d.is_finite() {
            return Err(LinkError::Gguf(format!("Q8_0 quant: scale overflow in block {bi} (max_abs={max_abs})")));
        }
        if d == 0.0 {
            out.extend_from_slice(&half::f16::ZERO.to_le_bytes());
            out.extend_from_slice(&[0u8; 32]);
        } else {
            out.extend_from_slice(&d_f16.to_le_bytes());
            let inv_d = 1.0 / d;
            for &x in blk {
                let q = (x * inv_d).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
    Ok(out)
}

/// Standard Q4_0 dequantization (18 bytes per 32 values: 2-byte f16 scale + 16 packed bytes).
/// Low nibble of byte `j` holds element `j` (`0..16`), high nibble holds element `j + 16` (`16..32`),
/// each biased by `+8` so signed values span `[-8, +7]`.
pub fn dequant_q4_0(raw: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(32) || raw.len() != (n / 32) * 18 {
        return Err(LinkError::Gguf(format!(
            "Q4_0: {} bytes for {n} values (want 18 per 32)",
            raw.len()
        )));
    }
    let mut out = vec![0f32; n];
    for (b, blk) in raw.chunks_exact(18).enumerate() {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let base = b * 32;
        for j in 0..16 {
            let byte = blk[2 + j];
            let lo = (byte & 0x0F) as i32 - 8;
            let hi = ((byte >> 4) & 0x0F) as i32 - 8;
            out[base + j] = lo as f32 * d;
            out[base + j + 16] = hi as f32 * d;
        }
    }
    Ok(out)
}

/// Standard Q4_0 quantization: 32-element blocks with `d = f16(max_abs / 7.5)` and
/// `q_i = round(x_i / d).clamp(-8, 7)` packed into 18 bytes (`f16 d` + 16 split-half nibbles).
pub fn quant_q4_0(vals: &[f32]) -> Result<Vec<u8>> {
    if !vals.len().is_multiple_of(32) {
        return Err(LinkError::Gguf(format!(
            "Q4_0 quant: {} values not a multiple of 32",
            vals.len()
        )));
    }
    let mut out = Vec::with_capacity((vals.len() / 32) * 18);
    for (bi, blk) in vals.chunks_exact(32).enumerate() {
        let mut max_abs = 0.0f32;
        for &x in blk {
            if !x.is_finite() {
                return Err(LinkError::Gguf(format!(
                    "Q4_0 quant: non-finite value {x} in block {bi}"
                )));
            }
            max_abs = max_abs.max(x.abs());
        }
        let d_f16 = half::f16::from_f32(max_abs / 7.5);
        let d = d_f16.to_f32();
        if !d.is_finite() {
            return Err(LinkError::Gguf(format!(
                "Q4_0 quant: scale overflow in block {bi} (max_abs={max_abs})"
            )));
        }
        if d == 0.0 {
            out.extend_from_slice(&half::f16::ZERO.to_le_bytes());
            out.extend_from_slice(&[0x88u8; 16]);
        } else {
            out.extend_from_slice(&d_f16.to_le_bytes());
            let inv_d = 1.0 / d;
            for j in 0..16 {
                let q_lo = ((blk[j] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                let q_hi = ((blk[j + 16] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                out.push((q_lo & 0x0F) | ((q_hi & 0x0F) << 4));
            }
        }
    }
    Ok(out)
}

const MAX_ARRAY_DEPTH: usize = 32;
const MAX_TENSOR_DIMS: usize = 16;

/// Checked element count product of GGUF tensor dimensions `ne`.
pub fn tensor_elem_count(ne: &[u64]) -> Result<u64> {
    ne.iter().try_fold(1u64, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| LinkError::Gguf(format!("tensor shape {ne:?} overflows u64")))
    })
}

fn tensor_nbytes(dtype: u32, ne: &[u64]) -> Result<usize> {
    let n_u64 = tensor_elem_count(ne)?;
    let Some((blk_elems, blk_bytes, name)) = dtype_block_info(dtype) else {
        return Err(LinkError::Gguf(format!("unsupported GGUF tensor dtype {dtype}")));
    };
    let blk_elems_u64 = blk_elems as u64;
    let blk_bytes_u64 = blk_bytes as u64;
    if n_u64 % blk_elems_u64 != 0 {
        return Err(LinkError::Gguf(format!("{name} element count {n_u64} not a multiple of {blk_elems}")));
    }
    let nbytes_u64 = (n_u64 / blk_elems_u64)
        .checked_mul(blk_bytes_u64)
        .ok_or_else(|| LinkError::Gguf(format!("{name} tensor byte size overflows u64 for shape {ne:?}")))?;
    usize::try_from(nbytes_u64)
        .map_err(|_| LinkError::Gguf(format!("{name} tensor byte size {nbytes_u64} overflows usize")))
}

/// One GGUF metadata entry with its exact encoded value byte range in the source GGUF bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct RawKv {
    pub key: String,
    pub vtype: u32,
    pub val_start: usize,
    pub val_end: usize,
    pub value: Option<Value>,
}

/// Full GGUF v3 header layout preserving every metadata entry's exact bytes alongside decoded `Info`.
#[derive(Debug, Clone, PartialEq)]
pub struct RawInfo {
    pub alignment: usize,
    pub raw_kv: Vec<RawKv>,
    pub info: Info,
}

fn skip_value(c: &mut Cur<'_>, vtype: u32, depth: usize) -> Result<Option<Value>> {
    if depth > MAX_ARRAY_DEPTH {
        return Err(LinkError::Gguf(format!("GGUF array nesting exceeds max depth {MAX_ARRAY_DEPTH}")));
    }
    match vtype {
        T_U8 | T_I8 => { c.take(1)?; Ok(None) }
        T_BOOL => {
            let b = c.take(1)?[0];
            Ok(Some(Value::Bool(b != 0)))
        }
        T_U16 | T_I16 => { c.take(2)?; Ok(None) }
        T_U32 => Ok(Some(Value::U32(c.u32()?))),
        T_I32 => { c.take(4)?; Ok(None) }
        T_F32 => Ok(Some(Value::F32(f32::from_le_bytes(c.take(4)?.try_into().unwrap())))),
        T_U64 => Ok(Some(Value::U64(c.u64()?))),
        T_I64 | T_F64 => { c.take(8)?; Ok(None) }
        T_STRING => Ok(Some(Value::Str(c.string()?))),
        T_ARRAY => {
            let elem = c.u32()?;
            let len_u64 = c.u64()?;
            let len = usize::try_from(len_u64)
                .map_err(|_| LinkError::Gguf(format!("GGUF array length {len_u64} overflows usize")))?;
            let remaining = c.b.len().saturating_sub(c.i);
            if len > remaining {
                return Err(LinkError::Gguf(format!("GGUF array length {len} exceeds remaining {remaining} bytes")));
            }
            if elem == T_U32 && depth == 0 {
                let mut arr = Vec::with_capacity(len);
                for _ in 0..len {
                    arr.push(c.u32()?);
                }
                Ok(Some(Value::U32Array(arr)))
            } else {
                for _ in 0..len {
                    skip_value(c, elem, depth + 1)?;
                }
                Ok(None)
            }
        }
        t => Err(LinkError::Gguf(format!("unknown GGUF metadata value type {t}"))),
    }
}

/// Read any GGUF v3 file's full header without requiring tensor payload bytes to be present in `bytes`.
/// Preserves raw byte spans for all metadata value types (including arrays/bools/ints).
pub fn decode_raw_header(bytes: &[u8]) -> Result<RawInfo> {
    let mut c = Cur { b: bytes, i: 0 };
    if c.take(4)? != MAGIC {
        return Err(LinkError::Gguf("not a GGUF (magic)".into()));
    }
    let ver = c.u32()?;
    if ver != VERSION {
        return Err(LinkError::Gguf(format!("GGUF version {ver}, this reads {VERSION}")));
    }
    let nt_u64 = c.u64()?;
    let nkv_u64 = c.u64()?;
    let nt = usize::try_from(nt_u64)
        .map_err(|_| LinkError::Gguf(format!("GGUF tensor count {nt_u64} overflows usize")))?;
    let nkv = usize::try_from(nkv_u64)
        .map_err(|_| LinkError::Gguf(format!("GGUF kv count {nkv_u64} overflows usize")))?;
    let max_kv = bytes.len() / 12;
    if nkv > max_kv {
        return Err(LinkError::Gguf(format!("GGUF kv count {nkv} exceeds header byte bound ({max_kv})")));
    }
    let max_t = bytes.len() / 16;
    if nt > max_t {
        return Err(LinkError::Gguf(format!("GGUF tensor count {nt} exceeds header byte bound ({max_t})")));
    }
    let mut raw_kv = Vec::with_capacity(nkv.min(max_kv));
    let mut kv = Vec::new();
    let mut align = ALIGNMENT;
    for _ in 0..nkv {
        let key = c.string()?;
        let vt = c.u32()?;
        let val_start = c.i;
        let value = skip_value(&mut c, vt, 0)?;
        let val_end = c.i;
        if let Some(ref v) = value {
            if key == "general.alignment" {
                match v {
                    Value::U32(0) | Value::U64(0) => {
                        return Err(LinkError::Gguf("general.alignment must be non-zero".into()));
                    }
                    Value::U32(a) => align = *a as usize,
                    Value::U64(a) => {
                        align = usize::try_from(*a)
                            .map_err(|_| LinkError::Gguf(format!("general.alignment {a} overflows usize")))?;
                    }
                    _ => {}
                }
            }
            kv.push((key.clone(), v.clone()));
        }
        raw_kv.push(RawKv { key, vtype: vt, val_start, val_end, value });
    }
    let mut heads = Vec::with_capacity(nt.min(max_t));
    for _ in 0..nt {
        let name = c.string()?;
        let nd = c.u32()? as usize;
        if nd > MAX_TENSOR_DIMS {
            return Err(LinkError::Gguf(format!("tensor {name}: nd={nd} exceeds max {MAX_TENSOR_DIMS}")));
        }
        let mut ne = Vec::with_capacity(nd.min(MAX_TENSOR_DIMS));
        for _ in 0..nd {
            ne.push(c.u64()?);
        }
        let dtype = c.u32()?;
        let off_u64 = c.u64()?;
        let off = usize::try_from(off_u64)
            .map_err(|_| LinkError::Gguf(format!("tensor {name}: offset {off_u64} overflows usize")))?;
        heads.push((name, ne, dtype, off));
    }
    if align == 0 {
        return Err(LinkError::Gguf("general.alignment must be non-zero".into()));
    }
    let data_start = c
        .i
        .div_ceil(align)
        .checked_mul(align)
        .ok_or_else(|| LinkError::Gguf(format!("GGUF data_start alignment overflow (pos={}, align={align})", c.i)))?;
    let mut tensors = Vec::with_capacity(heads.len());
    for (name, ne, dtype, off) in heads {
        let nbytes = tensor_nbytes(dtype, &ne)?;
        let start = data_start.checked_add(off).ok_or_else(|| {
            LinkError::Gguf(format!("tensor {name}: offset overflow (data_start={data_start}, off={off})"))
        })?;
        tensors.push(TensorInfo { name, ne, dtype, start, nbytes });
    }
    Ok(RawInfo { alignment: align, raw_kv, info: Info { kv, tensors } })
}

/// Read any GGUF v3 file's full header and validate that every tensor payload fits inside `bytes`.
pub fn decode_raw(bytes: &[u8]) -> Result<RawInfo> {
    let raw = decode_raw_header(bytes)?;
    for t in &raw.info.tensors {
        if t.start.checked_add(t.nbytes).map_or(true, |end| end > bytes.len()) {
            return Err(LinkError::Gguf(format!("tensor {} runs past the end of the file", t.name)));
        }
    }
    Ok(raw)
}

/// Read any GGUF v3 file's headers (supporting full metadata types, custom `general.alignment`, and all standard GGUF tensor dtypes).
pub fn decode_any(bytes: &[u8]) -> Result<Info> {
    Ok(decode_raw(bytes)?.info)
}

/// Accumulate `mult * (B @ A)` in exact F32 into `dst` (`[out_d, in_d]` row-major), where `a` is `[rank, in_d]` and `b` is `[out_d, rank]`.
pub fn accumulate_lora_matmul(
    a_vals: &[f32],
    b_vals: &[f32],
    in_d: usize,
    rank: usize,
    out_d: usize,
    mult: f32,
    dst: &mut [f32],
) {
    for o in 0..out_d {
        let row = &mut dst[o * in_d..(o + 1) * in_d];
        for r in 0..rank {
            let bv = b_vals[o * rank + r] * mult;
            let a_row = &a_vals[r * in_d..(r + 1) * in_d];
            for (d, &av) in row.iter_mut().zip(a_row) {
                *d += bv * av;
            }
        }
    }
}

fn ensure_all_finite(vals: &[f32], label: &str) -> Result<()> {
    if let Some((i, v)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(LinkError::Gguf(format!("{label}: non-finite value {v} at index {i}")));
    }
    Ok(())
}

/// Load a GGUF LoRA adapter (`*.lora_a` + `*.lora_b` with `adapter.lora.alpha`) as exact F32 deltas
/// keyed by base tensor name, keeping only base tensors for which `keep(base_name)` returns `true`.
/// Returns `(base_name -> (gguf_ne [in_d, out_d], f32_delta), n_tensors)`.
pub fn load_lora_deltas_f32_filtered<F>(
    path: &Path,
    scale: f32,
    mut keep: F,
) -> Result<(BTreeMap<String, (Vec<u64>, Vec<f32>)>, usize)>
where
    F: FnMut(&str) -> bool,
{
    if !scale.is_finite() {
        return Err(LinkError::Gguf(format!("non-finite LoRA scale {scale}")));
    }
    let bytes = std::fs::read(path)?;
    let info = decode_any(&bytes)?;
    let alpha = match info.get("adapter.lora.alpha") {
        Some(Value::F32(v)) if v.is_finite() => *v,
        _ => return Err(LinkError::Gguf(format!("lora {} missing finite f32 adapter.lora.alpha", path.display()))),
    };
    let mut out: BTreeMap<String, (Vec<u64>, Vec<f32>)> = BTreeMap::new();
    for t in &info.tensors {
        let Some(base_name) = t.name.strip_suffix(".lora_a") else { continue };
        if !keep(base_name) {
            continue;
        }
        let b_name = format!("{base_name}.lora_b");
        let b_info = info.tensor(&b_name).ok_or_else(|| LinkError::Gguf(format!("lora {}: missing {b_name}", path.display())))?;
        if t.ne.len() != 2 || b_info.ne.len() != 2 {
            return Err(LinkError::Gguf(format!("lora {base_name}: expected 2D tensors, got {:?} and {:?}", t.ne, b_info.ne)));
        }
        let in_d = usize::try_from(t.ne[0])
            .map_err(|_| LinkError::Gguf(format!("lora {base_name}: in_d {} overflows usize", t.ne[0])))?;
        let rank_a = usize::try_from(t.ne[1])
            .map_err(|_| LinkError::Gguf(format!("lora {base_name}: rank_a {} overflows usize", t.ne[1])))?;
        let rank_b = usize::try_from(b_info.ne[0])
            .map_err(|_| LinkError::Gguf(format!("lora {base_name}: rank_b {} overflows usize", b_info.ne[0])))?;
        let out_d = usize::try_from(b_info.ne[1])
            .map_err(|_| LinkError::Gguf(format!("lora {base_name}: out_d {} overflows usize", b_info.ne[1])))?;
        if rank_a == 0 || in_d == 0 || out_d == 0 || rank_a != rank_b {
            return Err(LinkError::Gguf(format!(
                "lora {base_name}: invalid dims A={:?} B={:?}",
                t.ne, b_info.ne
            )));
        }
        let delta_elems = out_d
            .checked_mul(in_d)
            .ok_or_else(|| LinkError::Gguf(format!("lora {base_name}: delta shape [{out_d}, {in_d}] overflows usize")))?;
        let a_vals = info.dequant_f32(&bytes, &t.name)?;
        let b_vals = info.dequant_f32(&bytes, &b_name)?;
        ensure_all_finite(&a_vals, &format!("lora {} {}", path.display(), t.name))?;
        ensure_all_finite(&b_vals, &format!("lora {} {b_name}", path.display()))?;
        let mult = ((scale as f64) * (alpha as f64) / (rank_a as f64)) as f32;
        if !mult.is_finite() {
            return Err(LinkError::Gguf(format!("lora {base_name}: non-finite multiplier {mult}")));
        }
        let ne = vec![in_d as u64, out_d as u64];
        let mut delta = vec![0.0f32; delta_elems];
        accumulate_lora_matmul(&a_vals, &b_vals, in_d, rank_a, out_d, mult, &mut delta);
        ensure_all_finite(&delta, &format!("lora {} delta {base_name}", path.display()))?;
        if out.insert(base_name.to_string(), (ne, delta)).is_some() {
            return Err(LinkError::Gguf(format!("lora {}: duplicate base tensor {base_name}", path.display())));
        }
    }
    let n = out.len();
    Ok((out, n))
}

/// Load a GGUF LoRA adapter (`*.lora_a` + `*.lora_b` with `adapter.lora.alpha`) as exact F32 deltas keyed by base tensor name.
/// Returns `(base_name -> (gguf_ne [in_d, out_d], f32_delta), n_tensors)`.
pub fn load_lora_deltas_f32(path: &Path, scale: f32) -> Result<(BTreeMap<String, (Vec<u64>, Vec<f32>)>, usize)> {
    load_lora_deltas_f32_filtered(path, scale, |_| true)
}

/// Load a direct F32 delta GGUF (`*.delta`) scaled by `scale`, keyed by base tensor name.
pub fn load_direct_deltas_f32(path: &Path, scale: f32) -> Result<(BTreeMap<String, (Vec<u64>, Vec<f32>)>, usize)> {
    if !scale.is_finite() {
        return Err(LinkError::Gguf(format!("non-finite delta scale {scale}")));
    }
    let bytes = std::fs::read(path)?;
    let info = decode_any(&bytes)?;
    let mut out: BTreeMap<String, (Vec<u64>, Vec<f32>)> = BTreeMap::new();
    for t in &info.tensors {
        let Some(base_name) = t.name.strip_suffix(".delta") else { continue };
        let raw_vals = info.dequant_f32(&bytes, &t.name)?;
        ensure_all_finite(&raw_vals, &format!("deltas {} {}", path.display(), t.name))?;
        let vals: Vec<f32> = raw_vals.into_iter().map(|v| v * scale).collect();
        ensure_all_finite(&vals, &format!("deltas {} scaled {base_name}", path.display()))?;
        if out.insert(base_name.to_string(), (t.ne.clone(), vals)).is_some() {
            return Err(LinkError::Gguf(format!("deltas {}: duplicate base tensor {base_name}", path.display())));
        }
    }
    let n = out.len();
    Ok((out, n))
}

pub const SPECIAL_HEAD_TENSOR_NAME: &str = "output.weight.special_delta";
pub const SPECIAL_HEAD_KV_START: &str = "kps.special_head.start";
pub const SPECIAL_HEAD_KV_END: &str = "kps.special_head.end";

/// Loaded special-token `lm_head` row-slice delta (`[end - start, d_model]` row-major F32).
#[derive(Debug, Clone)]
pub struct SpecialHeadDeltaData {
    pub start: usize,
    pub end: usize,
    pub d_model: usize,
    pub delta: Vec<f32>,
}

/// Load a `special_head_deltas.gguf` sidecar (`kps.special_head.{start,end}` + `output.weight.special_delta`)
/// scaled by `scale`.
pub fn load_special_head_delta_f32(path: &Path, scale: f32) -> Result<SpecialHeadDeltaData> {
    if !scale.is_finite() {
        return Err(LinkError::Gguf(format!("non-finite special-head scale {scale}")));
    }
    let bytes = std::fs::read(path)?;
    let info = decode_any(&bytes)?;
    let start = match info.get(SPECIAL_HEAD_KV_START) {
        Some(Value::U32(v)) => *v as usize,
        Some(Value::U64(v)) => *v as usize,
        _ => return Err(LinkError::Gguf(format!("special_head {} missing u32 {SPECIAL_HEAD_KV_START}", path.display()))),
    };
    let end = match info.get(SPECIAL_HEAD_KV_END) {
        Some(Value::U32(v)) => *v as usize,
        Some(Value::U64(v)) => *v as usize,
        _ => return Err(LinkError::Gguf(format!("special_head {} missing u32 {SPECIAL_HEAD_KV_END}", path.display()))),
    };
    if start >= end {
        return Err(LinkError::Gguf(format!(
            "special_head {}: invalid row range start={start} >= end={end}",
            path.display()
        )));
    }
    let n_special = end - start;
    let ti = info
        .tensor(SPECIAL_HEAD_TENSOR_NAME)
        .ok_or_else(|| LinkError::Gguf(format!("special_head {}: missing tensor {SPECIAL_HEAD_TENSOR_NAME}", path.display())))?;
    if ti.ne.len() != 2 {
        return Err(LinkError::Gguf(format!(
            "special_head {}: expected 2D {SPECIAL_HEAD_TENSOR_NAME}, got {:?}",
            path.display(),
            ti.ne
        )));
    }
    let (d_model, rows) = (ti.ne[0] as usize, ti.ne[1] as usize);
    if d_model == 0 || rows != n_special {
        return Err(LinkError::Gguf(format!(
            "special_head {}: tensor ne={:?} disagrees with range {start}..{end} (n_special={n_special})",
            path.display(),
            ti.ne
        )));
    }
    let raw_vals = info.dequant_f32(&bytes, SPECIAL_HEAD_TENSOR_NAME)?;
    ensure_all_finite(&raw_vals, &format!("special_head {} {SPECIAL_HEAD_TENSOR_NAME}", path.display()))?;
    let mut delta = Vec::with_capacity(raw_vals.len());
    for (i, v) in raw_vals.into_iter().enumerate() {
        let sv = v * scale;
        if !sv.is_finite() {
            return Err(LinkError::Gguf(format!(
                "special_head {}: non-finite scaled value at index {i}",
                path.display()
            )));
        }
        delta.push(sv);
    }
    Ok(SpecialHeadDeltaData { start, end, d_model, delta })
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
        let n_u64 = self.u64()?;
        let n = usize::try_from(n_u64)
            .map_err(|_| LinkError::Gguf(format!("string length {n_u64} overflows usize")))?;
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
    let nt_u64 = c.u64()?;
    let nkv_u64 = c.u64()?;
    let nt = usize::try_from(nt_u64)
        .map_err(|_| LinkError::Gguf(format!("GGUF tensor count {nt_u64} overflows usize")))?;
    let nkv = usize::try_from(nkv_u64)
        .map_err(|_| LinkError::Gguf(format!("GGUF kv count {nkv_u64} overflows usize")))?;
    let max_kv = bytes.len() / 12;
    if nkv > max_kv {
        return Err(LinkError::Gguf(format!("GGUF kv count {nkv} exceeds header byte bound ({max_kv})")));
    }
    let max_t = bytes.len() / 16;
    if nt > max_t {
        return Err(LinkError::Gguf(format!("GGUF tensor count {nt} exceeds header byte bound ({max_t})")));
    }
    let mut kv = Vec::with_capacity(nkv.min(max_kv));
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
    let mut heads = Vec::with_capacity(nt.min(max_t));
    for _ in 0..nt {
        let name = c.string()?;
        let nd = c.u32()? as usize;
        if nd > MAX_TENSOR_DIMS {
            return Err(LinkError::Gguf(format!("tensor {name}: nd={nd} exceeds max {MAX_TENSOR_DIMS}")));
        }
        let mut ne = Vec::with_capacity(nd.min(MAX_TENSOR_DIMS));
        for _ in 0..nd {
            ne.push(c.u64()?);
        }
        let dtype = c.u32()?;
        let off_u64 = c.u64()?;
        let off = usize::try_from(off_u64)
            .map_err(|_| LinkError::Gguf(format!("tensor {name}: offset {off_u64} overflows usize")))?;
        heads.push((name, ne, dtype, off));
    }
    let data_start = c
        .i
        .div_ceil(ALIGNMENT)
        .checked_mul(ALIGNMENT)
        .ok_or_else(|| LinkError::Gguf(format!("GGUF data_start alignment overflow (pos={})", c.i)))?;
    let mut tensors = Vec::with_capacity(heads.len());
    for (name, ne, dtype, off) in heads {
        if dtype != TYPE_F32 {
            return Err(LinkError::Gguf(format!("tensor {name}: type {dtype}, this reads F32")));
        }
        let nbytes = tensor_nbytes(TYPE_F32, &ne)?;
        let start = data_start.checked_add(off).ok_or_else(|| {
            LinkError::Gguf(format!("tensor {name}: offset overflow (data_start={data_start}, off={off})"))
        })?;
        if start.checked_add(nbytes).map_or(true, |end| end > bytes.len()) {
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

    #[test]
    fn gguf_refuses_crafted_offset_shape_alignment_and_nested_array_overflows() {
        // 1. Offset overflow: data_start + off overflows usize
        {
            let mut b = Vec::new();
            b.extend_from_slice(MAGIC);
            b.extend_from_slice(&VERSION.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes()); // nt = 1
            b.extend_from_slice(&0u64.to_le_bytes()); // nkv = 0
            put_str(&mut b, "t0");
            b.extend_from_slice(&1u32.to_le_bytes()); // nd = 1
            b.extend_from_slice(&4u64.to_le_bytes()); // ne = [4]
            b.extend_from_slice(&TYPE_F32.to_le_bytes());
            b.extend_from_slice(&u64::MAX.to_le_bytes()); // off = u64::MAX
            b.resize(256, 0);
            assert!(decode_raw(&b).is_err(), "decode_raw must refuse offset overflow");
            assert!(decode(&b).is_err(), "decode must refuse offset overflow");
        }

        // 2. start + nbytes overflow: off = u64::MAX - 64 so data_start + off succeeds but start + nbytes wraps
        {
            let mut b = Vec::new();
            b.extend_from_slice(MAGIC);
            b.extend_from_slice(&VERSION.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            put_str(&mut b, "t0");
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&32u64.to_le_bytes()); // 128 bytes
            b.extend_from_slice(&TYPE_F32.to_le_bytes());
            b.extend_from_slice(&(u64::MAX - 100).to_le_bytes());
            b.resize(256, 0);
            assert!(decode_raw(&b).is_err(), "decode_raw must refuse start + nbytes overflow");
            assert!(decode(&b).is_err(), "decode must refuse start + nbytes overflow");
        }

        // 3. Tensor shape product overflow
        {
            let mut b = Vec::new();
            b.extend_from_slice(MAGIC);
            b.extend_from_slice(&VERSION.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            put_str(&mut b, "big");
            b.extend_from_slice(&2u32.to_le_bytes());
            b.extend_from_slice(&u64::MAX.to_le_bytes());
            b.extend_from_slice(&2u64.to_le_bytes());
            b.extend_from_slice(&TYPE_F32.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            assert!(decode_raw_header(&b).is_err(), "must refuse shape product overflow");
            assert!(decode(&b).is_err(), "decode must refuse shape product overflow");
        }

        // 4. Excessive header counts (nkv / nt / nd) refused without OOM panic
        {
            let mut b = Vec::new();
            b.extend_from_slice(MAGIC);
            b.extend_from_slice(&VERSION.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
            assert!(decode_raw_header(&b).is_err());
            assert!(decode(&b).is_err());
        }
        {
            let mut b = Vec::new();
            b.extend_from_slice(MAGIC);
            b.extend_from_slice(&VERSION.to_le_bytes());
            b.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            assert!(decode_raw_header(&b).is_err());
            assert!(decode(&b).is_err());
        }

        // 5. Zero general.alignment refused
        {
            let bytes = encode_raw(&[("general.alignment".into(), Value::U32(0))], &[]);
            let err = decode_raw_header(&bytes).unwrap_err().to_string();
            assert!(err.contains("non-zero"), "{err}");
        }

        // 6. Deeply nested T_ARRAY (depth > MAX_ARRAY_DEPTH) refused without stack overflow
        {
            let mut b = Vec::new();
            b.extend_from_slice(MAGIC);
            b.extend_from_slice(&VERSION.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes()); // nt = 0
            b.extend_from_slice(&1u64.to_le_bytes()); // nkv = 1
            put_str(&mut b, "nested");
            b.extend_from_slice(&T_ARRAY.to_le_bytes());
            for _ in 0..40 {
                b.extend_from_slice(&T_ARRAY.to_le_bytes()); // elem type = T_ARRAY
                b.extend_from_slice(&1u64.to_le_bytes()); // len = 1
            }
            b.extend_from_slice(&T_U8.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
            b.push(0u8);
            let err = decode_raw_header(&b).unwrap_err().to_string();
            assert!(err.contains("nesting"), "{err}");
        }
    }

    #[test]
    fn gguf_delta_loaders_refuse_non_finite_values() {
        let dir = tempfile::tempdir().unwrap();
        let lora_path = dir.path().join("nan_lora.gguf");
        let lora_kv = vec![("adapter.lora.alpha".into(), Value::F32(2.0))];
        let lora_ts = vec![
            TypedTensor::from_shape("blk.0.attn_q.weight.lora_a", &[1, 2], TYPE_F32, vec![1.0, f32::NAN]).unwrap(),
            TypedTensor::from_shape("blk.0.attn_q.weight.lora_b", &[2, 1], TYPE_F32, vec![1.0, 1.0]).unwrap(),
        ];
        std::fs::write(&lora_path, encode_typed(&lora_kv, &lora_ts)).unwrap();
        let err = load_lora_deltas_f32(&lora_path, 1.0).unwrap_err().to_string();
        assert!(err.contains("non-finite"), "{err}");

        let direct_path = dir.path().join("inf_direct.gguf");
        let direct_ts = vec![
            TypedTensor::from_shape("blk.0.attn_q.weight.delta", &[2, 2], TYPE_F32, vec![0.0, f32::INFINITY, 0.0, 0.0]).unwrap(),
        ];
        std::fs::write(&direct_path, encode_typed(&[], &direct_ts)).unwrap();
        let err = load_direct_deltas_f32(&direct_path, 1.0).unwrap_err().to_string();
        assert!(err.contains("non-finite"), "{err}");
    }

    #[test]
    fn quant_q4_0_roundtrip_and_nibble_layout() {
        let mut vals = vec![0.0f32; 64];
        for (i, v) in vals.iter_mut().enumerate() {
            *v = ((i as f32) - 31.5) * 0.1;
        }
        let raw = quant_q4_0(&vals).unwrap();
        assert_eq!(raw.len(), 36);
        let dq = dequant_q4_0(&raw, 64).unwrap();
        for (a, b) in vals.iter().zip(dq.iter()) {
            assert!((a - b).abs() < 0.25, "q4_0 roundtrip diff too big: {a} vs {b}");
        }
        // Zero block decodes identically to zeros (nibble 8 - 8 == 0).
        let zeros = vec![0.0f32; 32];
        let zraw = quant_q4_0(&zeros).unwrap();
        assert_eq!(dequant_q4_0(&zraw, 32).unwrap(), zeros);
    }
}
