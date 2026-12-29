// SPDX-License-Identifier: Apache-2.0

//! microbenchmark inside the recorder (INCUBATOR_VK_PROFILE=1, or `VkDevice::profile_on`): every recorded dispatch read on the
//! device's own clock in the command buffer it runs in, a timestamp after each (the recorder puts a full compute barrier between
//! dispatches, so the gap between two timestamps is one dispatch and its barrier), bucketed by a label the device names from
//! the kernel and its push (a matmul by its shape, an elementwise op by its mode) and by the phase the walk names.
//!
//! By process, never by flag: `process_gpu_ns` reads this process's own engine time from the kernel's DRM fdinfo
//! (`drm-engine-*`, amdgpu and every DRM driver that follows the fdinfo spec), so a timing says the work ran on the card.

use std::collections::BTreeMap;

use ash::vk;

use super::device::{vkerr, Gpu, VkRes};
use super::timestamp::ticks_ms;

/// One bucket: dispatches and their device milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bucket {
    pub count: u64,
    pub ms: f64,
}

/// The recorder's profiler: one timestamp query pool, grown to the largest flush, and the buckets it fills.
pub struct Profiler {
    gpu: &'static Gpu,
    pool: vk::QueryPool,
    cap: u32,
    pub phase: String,
    pub buckets: BTreeMap<(String, String), Bucket>,
}

impl Profiler {
    pub fn new(gpu: &'static Gpu) -> VkRes<Profiler> {
        if let Some(why) = gpu.timestamp_refusal() {
            return Err(why);
        }
        let mut p = Profiler { gpu, pool: vk::QueryPool::null(), cap: 0, phase: "-".into(), buckets: BTreeMap::new() };
        p.grow(1024)?;
        Ok(p)
    }

    fn grow(&mut self, want: u32) -> VkRes<()> {
        if want <= self.cap {
            return Ok(());
        }
        let cap = want.next_power_of_two();
        let ci = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(cap);
        let pool = unsafe { self.gpu.device.create_query_pool(&ci, None) }.map_err(vkerr("profile query pool"))?;
        if self.pool != vk::QueryPool::null() {
            unsafe { self.gpu.device.destroy_query_pool(self.pool, None) };
        }
        self.pool = pool;
        self.cap = cap;
        Ok(())
    }

    /// Before a flush of `n` dispatches is recorded: room for n + 1 timestamps.
    pub fn prepare(&mut self, n: usize) -> VkRes<()> {
        self.grow(n as u32 + 1)
    }

    /// Recorded first in the command buffer: reset the n + 1 queries, write the zeroth.
    pub fn record_begin(&self, cb: vk::CommandBuffer, n: usize) {
        let d = &self.gpu.device;
        unsafe {
            d.cmd_reset_query_pool(cb, self.pool, 0, n as u32 + 1);
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, self.pool, 0);
        }
    }

    /// Recorded after dispatch `i`: its end.
    pub fn record_after(&self, cb: vk::CommandBuffer, i: usize) {
        unsafe { self.gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.pool, i as u32 + 1) };
    }

    /// After the flush's fence: each dispatch's milliseconds into its label's bucket under the current phase.
    pub fn harvest(&mut self, labels: &[String]) -> VkRes<()> {
        let n = labels.len();
        let mut t = vec![0u64; n + 1];
        unsafe { self.gpu.device.get_query_pool_results(self.pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }
            .map_err(vkerr("profile results"))?;
        let (bits, period) = (self.gpu.timestamp_valid_bits, self.gpu.limits().timestamp_period);
        for (i, l) in labels.iter().enumerate() {
            let b = self.buckets.entry((self.phase.clone(), l.clone())).or_default();
            b.count += 1;
            b.ms += ticks_ms(t[i], t[i + 1], bits, period);
        }
        Ok(())
    }

    /// The buckets, heaviest first: (phase, label, bucket).
    pub fn report(&self) -> Vec<(String, String, Bucket)> {
        let mut v: Vec<_> = self.buckets.iter().map(|((p, l), b)| (p.clone(), l.clone(), *b)).collect();
        v.sort_by(|a, b| b.2.ms.total_cmp(&a.2.ms));
        v
    }

    /// The buckets rolled up by `key` of the label (e.g. its first word, the kernel), heaviest first.
    pub fn rollup(&self, key: impl Fn(&str, &str) -> String) -> Vec<(String, Bucket)> {
        let mut m: BTreeMap<String, Bucket> = BTreeMap::new();
        for ((p, l), b) in &self.buckets {
            let e = m.entry(key(p, l)).or_default();
            e.count += b.count;
            e.ms += b.ms;
        }
        let mut v: Vec<_> = m.into_iter().collect();
        v.sort_by(|a, b| b.1.ms.total_cmp(&a.1.ms));
        v
    }

    pub fn clear(&mut self) {
        self.buckets.clear();
    }
}

impl Drop for Profiler {
    fn drop(&mut self) {
        if self.pool != vk::QueryPool::null() {
            unsafe { self.gpu.device.destroy_query_pool(self.pool, None) };
        }
    }
}

/// The `drm-engine-<name>: <ns> ns` lines of one fdinfo text, summed per client id: (client id, ns). Pure, so it is a test.
pub fn fdinfo_engine_ns(text: &str) -> Option<(String, u64)> {
    let mut client = None;
    let mut ns = 0u64;
    let mut any = false;
    for line in text.lines() {
        let Some((k, v)) = line.split_once(':') else { continue };
        let (k, v) = (k.trim(), v.trim());
        if k == "drm-client-id" {
            client = Some(v.to_string());
        } else if let Some(_engine) = k.strip_prefix("drm-engine-") {
            if let Some(n) = v.strip_suffix("ns").and_then(|x| x.trim().parse::<u64>().ok()) {
                ns += n;
                any = true;
            }
        }
    }
    if any {
        Some((client.unwrap_or_default(), ns))
    } else {
        None
    }
}

/// This process's own GPU engine time in ns, summed over its DRM clients (each client counted once: two fds of one client
/// carry the same numbers), or None where the kernel exposes none (no /proc, no DRM fdinfo).
pub fn process_gpu_ns() -> Option<u64> {
    let dir = std::fs::read_dir("/proc/self/fdinfo").ok()?;
    let mut seen: BTreeMap<String, u64> = BTreeMap::new();
    for e in dir.flatten() {
        if let Ok(text) = std::fs::read_to_string(e.path()) {
            if let Some((client, ns)) = fdinfo_engine_ns(&text) {
                seen.insert(client, ns);
            }
        }
    }
    if seen.is_empty() {
        None
    } else {
        Some(seen.values().sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fdinfo_engine_time_is_read_per_client() {
        let t = "pos:\t0\nflags:\t02100002\ndrm-driver:\tamdgpu\ndrm-client-id:\t42\ndrm-engine-gfx:\t1000 ns\ndrm-engine-compute:\t250000 ns\ndrm-memory-vram:\t1024 KiB\n";
        assert_eq!(fdinfo_engine_ns(t), Some(("42".into(), 251_000)));
        assert_eq!(fdinfo_engine_ns("pos:\t0\nflags:\t0\n"), None, "a non-DRM fd carries no engine time");
        assert_eq!(fdinfo_engine_ns("drm-engine-compute:\t7 ns\n"), Some((String::new(), 7)));
    }

    #[test]
    fn a_dispatch_is_labelled_by_its_kernel_and_push() {
        use crate::vk::devtape::{label, Shader};
        let words = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        assert_eq!(label(Shader::Mm, &words(&[64, 1536, 4608, 1, 0, 0]), [24, 1, 1]), "mm 64x1536x4608 b1 t00 grid 24");
        assert_eq!(label(Shader::Elt, &words(&[1, 99]), [2, 1, 1]), "elt add");
        assert_eq!(label(Shader::Rows, &words(&[3]), [1, 1, 1]), "rows softmax_back");
        assert_eq!(label(Shader::Acc, &words(&[1, 8]), [1, 1, 1]), "acc zero");
        assert_eq!(label(Shader::Acc, &words(&[0, 8]), [1, 1, 1]), "acc +=");
        assert_eq!(label(Shader::Thin, &words(&[64, 16, 1536, 1, 1]), [64, 1, 1]), "thin 64x16x1536 tb1");
        assert_eq!(label(Shader::Thin, &words(&[64, 16, 4608, 0, 4]), [64, 1, 4]), "thin 64x16x4608 tb0 ks4");
    }
}
