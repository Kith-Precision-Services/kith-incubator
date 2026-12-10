//! Storage dtypes. Compute is f32 (f64 on the reference the gradient checks read); bf16 and f16 are storage.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    BF16,
    F16,
    /// Raw packed bytes (e.g. MXFP4 quantized expert blocks stored directly on the device).
    U8,
}

impl DType {
    /// Bytes per element as stored on the device; the arena counts these.
    pub fn size(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::BF16 | DType::F16 => 2,
            DType::U8 => 1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::BF16 => "bf16",
            DType::F16 => "f16",
            DType::U8 => "u8",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(DType::F32.size(), 4);
        assert_eq!(DType::BF16.size(), 2);
        assert_eq!(DType::F16.size(), 2);
        assert_eq!(DType::BF16.name(), "bf16");
    }
}
