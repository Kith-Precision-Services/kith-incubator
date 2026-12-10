//! The device the experts are brought to for a module's call.
//!
//! The slide owns where its experts live between calls (a memory map of its own loaded bytes); the device owns what a
//! "copy on the device" is. The Vulkan device (ash) implements this trait; `CpuDevice` is the reference every slide test
//! reads against, and counts what it holds so a test can say "never more than one module out".

use super::SlideError;

pub trait Device {
    /// a device copy of one expert tensor's bytes
    type Buf;

    /// copy `bytes` to the device; the copy is complete when this returns
    fn upload(&mut self, bytes: &[u8]) -> Result<Self::Buf, SlideError>;

    /// give the copy's memory back: the trainer owns every buffer's life
    fn release(&mut self, buf: Self::Buf);

    /// bytes of device copies alive now
    fn live_bytes(&self) -> u64;
}

/// A device copy on the host: one owned byte vector, counted.
pub struct CpuBuf(Vec<u8>);

impl CpuBuf {
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

#[derive(Default)]
pub struct CpuDevice {
    live: u64,
    pub most_live: u64,
    pub uploads: u64,
}

impl CpuDevice {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Device for CpuDevice {
    type Buf = CpuBuf;

    fn upload(&mut self, bytes: &[u8]) -> Result<CpuBuf, SlideError> {
        self.live += bytes.len() as u64;
        self.most_live = self.most_live.max(self.live);
        self.uploads += 1;
        Ok(CpuBuf(bytes.to_vec()))
    }

    fn release(&mut self, buf: CpuBuf) {
        self.live -= buf.0.len() as u64;
    }

    fn live_bytes(&self) -> u64 {
        self.live
    }
}
