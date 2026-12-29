// SPDX-License-Identifier: Apache-2.0

//! GPU timestamps around one dispatch: `vkCmdWriteTimestamp` before and after it, the tick difference times
//! `timestampPeriod`. The microbenchmark bench reads every shape by the device's own clock, so a sub-ms shape is not read through
//! the host's submit and fence wait; the host wall is kept and printed beside it.
//!
//! The device must advertise `timestampComputeAndGraphics`, and the queue family the bench submits on must carry timestamp
//! bits; otherwise the timer is refused by name. Nothing falls back to host wall time without saying so.

use super::device::{vkerr, Gpu, VkRes};
use ash::vk;

/// Why this device cannot time a dispatch by its own clock, or None when it can. Pure, so every case is a test.
pub fn timestamp_refusal(device: &str, compute_and_graphics: bool, valid_bits: u32, period_ns: f32) -> Option<String> {
    if !compute_and_graphics {
        return Some(format!(
            "GPU timestamps refused: {device} does not advertise timestampComputeAndGraphics; a sub-ms shape is not read by host wall time alone"
        ));
    }
    if valid_bits == 0 {
        return Some(format!("GPU timestamps refused: {device}'s compute queue family has timestampValidBits 0"));
    }
    if !(period_ns.is_finite() && period_ns > 0.0) {
        return Some(format!("GPU timestamps refused: {device}'s timestampPeriod is {period_ns} ns, not a positive number"));
    }
    None
}

/// Milliseconds between two timestamps: only the valid bits are read, a wrap between them is counted once.
pub fn ticks_ms(t0: u64, t1: u64, valid_bits: u32, period_ns: f32) -> f64 {
    let mask = if valid_bits >= 64 { u64::MAX } else { (1u64 << valid_bits) - 1 };
    let ticks = (t1 & mask).wrapping_sub(t0 & mask) & mask;
    ticks as f64 * period_ns as f64 * 1e-6
}

/// One query pool of two timestamps, reset in each command buffer it records into.
pub struct GpuTimer<'g> {
    gpu: &'g Gpu,
    pool: vk::QueryPool,
    pub period_ns: f32,
    pub valid_bits: u32,
}

impl<'g> GpuTimer<'g> {
    pub fn new(gpu: &'g Gpu) -> VkRes<Self> {
        if let Some(why) = gpu.timestamp_refusal() {
            return Err(why);
        }
        let ci = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2);
        let pool = unsafe { gpu.device.create_query_pool(&ci, None) }.map_err(vkerr("timestamp query pool"))?;
        Ok(GpuTimer { gpu, pool, period_ns: gpu.limits().timestamp_period, valid_bits: gpu.timestamp_valid_bits })
    }

    /// Recorded before the dispatch: reset both queries, write the first once the queue reaches this point.
    pub fn record_start(&self, cb: vk::CommandBuffer) {
        let d = &self.gpu.device;
        unsafe {
            d.cmd_reset_query_pool(cb, self.pool, 0, 2);
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, self.pool, 0);
        }
    }

    /// Recorded after the dispatch: the second timestamp, written once every command before it has finished.
    pub fn record_end(&self, cb: vk::CommandBuffer) {
        unsafe { self.gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.pool, 1) };
    }

    /// The milliseconds between the two, read after the submit's fence (WAIT: never a stale or missing pair).
    pub fn read_ms(&self) -> VkRes<f64> {
        let mut t = [0u64; 2];
        unsafe { self.gpu.device.get_query_pool_results(self.pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }
            .map_err(vkerr("timestamp results"))?;
        Ok(ticks_ms(t[0], t[1], self.valid_bits, self.period_ns))
    }
}

impl Drop for GpuTimer<'_> {
    fn drop(&mut self) {
        unsafe { self.gpu.device.destroy_query_pool(self.pool, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_timestamp_refused_by_name_without_compute_and_graphics() {
        let why = timestamp_refusal("gfx1151", false, 64, 10.0).expect("refused");
        assert!(why.contains("timestampComputeAndGraphics") && why.contains("gfx1151"), "{why}");
        assert!(timestamp_refusal("gfx1151", true, 0, 10.0).unwrap().contains("timestampValidBits 0"));
        assert!(timestamp_refusal("gfx1151", true, 64, 0.0).unwrap().contains("timestampPeriod"));
        assert!(timestamp_refusal("gfx1151", true, 64, f32::NAN).is_some());
        assert!(timestamp_refusal("gfx1151", true, 64, 10.0).is_none());
    }

    #[test]
    fn gpu_timestamp_ticks_are_period_scaled_and_masked() {
        // 100,000 ticks of 10 ns = 1 ms
        let near = |a: f64, b: f64| (a - b).abs() < 1e-12;
        assert!(near(ticks_ms(5, 100_005, 64, 10.0), 1.0));
        // a 36-bit counter that wrapped between the two reads: 100 ticks, not 2^36 - 100
        let top = (1u64 << 36) - 10;
        assert!(near(ticks_ms(top, 90, 36, 1.0), 100e-6));
        // bits above the valid ones are not read
        assert!(near(ticks_ms(1 << 40, (1 << 40) + 1000, 36, 1.0), 1000e-6));
        assert!(near(ticks_ms(u64::MAX - 4, 5, 64, 1.0), 10e-6), "a full 64-bit wrap");
    }
}
