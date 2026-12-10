//! Prefetch: the next layer's experts read from the memory map while this one computes (I5).
//!
//! The map is clean file pages. A prefetch asks the kernel for the next module's pages (madvise WILLNEED) and touches one
//! byte of each page on a worker thread, so the NVMe read lands in the page cache while the device computes the current
//! layer; the bring that follows then copies from memory. One prefetch is in flight at a time.
//!
//! Overlap is proven from timestamps, never from a "hit": the worker stamps when its read began and ended, the slide stamps
//! the compute that ran while it was in flight, and the overlap is the length of the two windows' intersection. A prefetch
//! that was joined (a hit) but whose read finished before any compute began overlapped nothing, and is counted so.

use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use memmap2::Mmap;

const PAGE: usize = 4096;

/// what the worker did: bytes touched, and when its read began and ended
struct Warmed {
    touched: u64,
    began: Instant,
    ended: Instant,
}

struct Pending {
    module: usize,
    handle: JoinHandle<Warmed>,
    /// the compute that ran while this prefetch was in flight (the call that issued it)
    compute: Option<(Instant, Instant)>,
}

pub struct Prefetcher {
    pending: Option<Pending>,
    pub issued: u64,
    pub hits: u64,
    pub bytes: u64,
    /// prefetches whose read window intersected the compute window that ran beside them
    pub overlapped: u64,
    /// the summed length of those intersections
    pub overlap_s: f64,
    /// a pause in the worker after its read (tests: an NVMe read that takes time on a box whose page cache is warm)
    pub(crate) pace: Option<Duration>,
}

fn warm(maps: Vec<Arc<Mmap>>, pace: Option<Duration>) -> Warmed {
    let began = Instant::now();
    let mut touched = 0u64;
    let mut sink = 0u8;
    for m in &maps {
        #[cfg(unix)]
        {
            let _ = m.advise(memmap2::Advice::WillNeed);
        }
        let mut at = 0;
        while at < m.len() {
            sink = sink.wrapping_add(m[at]);
            at += PAGE;
        }
        touched += m.len() as u64;
    }
    std::hint::black_box(sink);
    if let Some(p) = pace {
        thread::sleep(p);
    }
    Warmed { touched, began, ended: Instant::now() }
}

/// the length of the intersection of two windows, zero when they do not meet
pub fn intersect(a: (Instant, Instant), b: (Instant, Instant)) -> Duration {
    let lo = a.0.max(b.0);
    let hi = a.1.min(b.1);
    hi.saturating_duration_since(lo)
}

impl Prefetcher {
    pub fn new() -> Self {
        Prefetcher { pending: None, issued: 0, hits: 0, bytes: 0, overlapped: 0, overlap_s: 0.0, pace: None }
    }

    /// start warming module `m`'s maps; a prefetch already in flight is finished first
    pub fn start(&mut self, m: usize, maps: Vec<Arc<Mmap>>) {
        self.finish();
        self.issued += 1;
        let pace = self.pace;
        self.pending = Some(Pending { module: m, handle: thread::spawn(move || warm(maps, pace)), compute: None });
    }

    /// the compute window that ran while module `m`'s prefetch was in flight
    pub fn note_compute(&mut self, m: usize, began: Instant, ended: Instant) {
        if let Some(p) = self.pending.as_mut() {
            if p.module == m {
                p.compute = Some((began, ended));
            }
        }
    }

    fn join(&mut self, p: Pending) {
        // a worker that panicked read nothing we can stand on: no bytes, no overlap
        if let Ok(w) = p.handle.join() {
            self.bytes += w.touched;
            if let Some(c) = p.compute {
                let o = intersect((w.began, w.ended), c);
                if !o.is_zero() {
                    self.overlapped += 1;
                    self.overlap_s += o.as_secs_f64();
                }
            }
        }
    }

    /// the in-flight prefetch if it is for `m`: joined, and counted a hit. One for another module stays in flight.
    pub fn take(&mut self, m: usize) -> bool {
        if self.pending.as_ref().map(|p| p.module) != Some(m) {
            return false;
        }
        let p = self.pending.take().expect("checked above");
        self.join(p);
        self.hits += 1;
        true
    }

    pub fn finish(&mut self) {
        if let Some(p) = self.pending.take() {
            self.join(p);
        }
    }

    pub fn in_flight(&self) -> Option<usize> {
        self.pending.as_ref().map(|p| p.module)
    }
}

impl Default for Prefetcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Prefetcher {
    fn drop(&mut self) {
        self.finish();
    }
}
