//! Sliding experts (R17, I5): its experts held only while they are used.
//!
//! Its BF16 body is ~53 GB on gpu-host's 124 GiB pool and ~49 GB of it is its
//! experts. The slide keeps them as its own loaded bytes in a cache of memory-mapped files, proven equal before they are
//! worn (`cache`), and the device holds a module's experts only for the call that reads them:
//!
//!   released ... the map only. `call` brings one module's experts to the device, runs, and frees them. A backward walks the
//!                layers last to first and brings each module again for its recompute: slid layer by layer
//!   held ....... every module brought for a block (its own sampling, a backward that fits held); freed whole when it ends
//!   prefetch ... the next layer's pages are read from the map while this one computes (`prefetch`)
//!   the plan ... every buffer sized before the step and a plan over its limit refused (`plan`); the step itself refuses a
//!                plan that does not hold, a plan in another mode than the slide, a plan that counts fewer bytes than the
//!                cache's modules need, and a segment under the 8 GiB floor (R19, §4c)
//!   the index .. module `l` is the module whose name says `layers.l`, parsed, never the order the loader handed them in
//!
//! The expert math is the caller's; only where its bytes live changes, so every number is the same bits held or slid.

pub mod cache;
pub mod device;
pub mod plan;
pub mod prefetch;

use std::sync::Arc;
#[cfg(test)]
use std::time::Duration;
use std::time::Instant;

use serde::Serialize;

pub use cache::{is_expert, layer_of, select_experts, BuildReport, Dtype, ExpertCache, LoadedTensor, MappedTensor, ModuleMaps, EXPERT_NAMES};
pub use device::{CpuBuf, CpuDevice, Device};
pub use plan::{ExpertMode, Plan, PlanError, StepShape};

#[derive(Debug, thiserror::Error)]
pub enum SlideError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("no expert module with a 3-D parameter named {0}")]
    NoExperts(String),
    #[error("a name the cache cannot file: {0}")]
    BadName(String),
    #[error("a tensor that is not its shape: {0}")]
    BadTensor(String),
    #[error("cache: {0}")]
    CacheMismatch(String),
    #[error("{0}")]
    Plan(PlanError),
    #[error("module {0} is not in the slide ({1} modules)")]
    NoModule(usize, usize),
    #[error("module {0} is half a module: it has no {1}")]
    HalfModule(String, String),
    #[error("the body has {body} layers and the cache {cache} expert modules: refused before the step")]
    LayerCount { body: usize, cache: usize },
    #[error("the plan is for experts {plan:?} and the slide is {}: refused before the step", if *.held { "held" } else { "released" })]
    ModeMismatch { plan: ExpertMode, held: bool },
    #[error("the plan counts {counted} bytes of experts and the step needs {need} ({why}): refused before the step")]
    PlanUndercounts { need: u64, counted: u64, why: String },
}

/// One module's experts on the device, for one call: the tensors by name, in the order the cache holds them.
pub struct Experts<'a, B> {
    pub module: &'a str,
    meta: &'a [MappedTensor],
    bufs: &'a [B],
}

impl<'a, B> Experts<'a, B> {
    pub fn get(&self, name: &str) -> Option<(&'a B, &'a [usize], Dtype)> {
        self.meta.iter().position(|t| t.name == name).map(|i| (&self.bufs[i], &self.meta[i].shape[..], self.meta[i].dtype))
    }

    pub fn len(&self) -> usize {
        self.bufs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bufs.is_empty()
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SlideStats {
    pub held: bool,
    pub fetches: u64,
    pub most_out: usize,
    pub fetch_s: f64,
    pub fetch_gib: f64,
    pub fetch_gib_s: Option<f64>,
    pub prefetch_issued: u64,
    pub prefetch_hits: u64,
    /// prefetches whose read window met the compute window beside them, read from timestamps
    pub prefetch_overlapped: u64,
    pub prefetch_overlap_s: f64,
}

/// A segment's mark (R19): where the step stood and what the box had free there, written before the floor is read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Mark {
    pub at: &'static str,
    pub free: Option<u64>,
}

/// What a step stands on (R19, §4c): the plan sized before it, and the box's free bytes, read fresh at every segment.
pub struct Step<'a> {
    pub plan: &'a Plan,
    pub free: &'a dyn Fn() -> Option<u64>,
}

/// A module's device copies, released to the device the moment this drops, a panic in the call included; the count of
/// modules out comes down with them.
struct Out<'a, D: Device> {
    dev: &'a mut D,
    out_now: &'a mut usize,
    bufs: Vec<D::Buf>,
}

impl<D: Device> Drop for Out<'_, D> {
    fn drop(&mut self) {
        for b in self.bufs.drain(..) {
            self.dev.release(b);
        }
        *self.out_now -= 1;
    }
}

pub struct Slide<D: Device> {
    dev: D,
    cache: ExpertCache,
    held: Option<Vec<Vec<D::Buf>>>,
    out_now: usize,
    most_out: usize,
    fetches: u64,
    fetch_bytes: u64,
    fetch_s: f64,
    pre: prefetch::Prefetcher,
    marks: Vec<Mark>,
}

impl<D: Device> Slide<D> {
    /// The cache written or proven from its loaded experts (each freed as it is proven), its experts released to it.
    pub fn build(dev: D, dir: &std::path::Path, loaded: impl IntoIterator<Item = LoadedTensor>) -> Result<(Self, BuildReport), SlideError> {
        let (cache, rep) = ExpertCache::build(dir, loaded)?;
        let s = Slide { dev, cache, held: None, out_now: 0, most_out: 0, fetches: 0, fetch_bytes: 0, fetch_s: 0.0, pre: prefetch::Prefetcher::new(), marks: Vec::new() };
        Ok((s, rep))
    }

    pub fn device(&self) -> &D {
        &self.dev
    }

    pub fn modules(&self) -> usize {
        self.cache.modules.len()
    }

    pub fn module_bytes(&self, m: usize) -> Option<u64> {
        self.cache.modules.get(m).map(|x| x.bytes())
    }

    /// module `m`'s name (`layers.m.…`): index and layer number are one
    pub fn module_name(&self, m: usize) -> Option<&str> {
        self.cache.modules.get(m).map(|x| x.name.as_str())
    }

    /// modules' copies out now (0 between calls, a panicked call included)
    pub fn out_now(&self) -> usize {
        self.out_now
    }

    /// the segment marks since the last take, for the tape
    pub fn take_marks(&mut self) -> Vec<Mark> {
        std::mem::take(&mut self.marks)
    }

    #[cfg(test)]
    pub(crate) fn pace_prefetch(&mut self, pace: Option<Duration>) {
        self.pre.pace = pace;
    }

    pub fn is_held(&self) -> bool {
        self.held.is_some()
    }

    fn upload_module(dev: &mut D, mm: &ModuleMaps) -> Result<Vec<D::Buf>, SlideError> {
        let mut bufs = Vec::with_capacity(mm.tensors.len());
        for t in &mm.tensors {
            match dev.upload(t.bytes()) {
                Ok(b) => bufs.push(b),
                Err(e) => {
                    for b in bufs {
                        dev.release(b);
                    }
                    return Err(e);
                }
            }
        }
        Ok(bufs)
    }

    /// One call: module `m`'s experts brought, `f` run, the copies freed. Held: no bring, `f` reads the held copies.
    pub fn call<R>(&mut self, m: usize, f: impl FnOnce(&Experts<'_, D::Buf>) -> R) -> Result<R, SlideError> {
        self.call_ahead(m, None, f)
    }

    /// `call`, and once `m`'s copies are on the device and before `f` computes, module `ahead`'s pages are asked for: the
    /// next layer's read from the map overlaps this layer's compute (I5).
    pub fn call_ahead<R>(&mut self, m: usize, ahead: Option<usize>, f: impl FnOnce(&Experts<'_, D::Buf>) -> R) -> Result<R, SlideError> {
        let n = self.cache.modules.len();
        if m >= n {
            return Err(SlideError::NoModule(m, n));
        }
        if let Some(held) = &self.held {
            let mm = &self.cache.modules[m];
            return Ok(f(&Experts { module: &mm.name, meta: &mm.tensors, bufs: &held[m] }));
        }
        let t0 = Instant::now();
        self.pre.take(m);
        let bufs = Self::upload_module(&mut self.dev, &self.cache.modules[m])?;
        self.fetches += 1;
        self.fetch_bytes += self.cache.modules[m].bytes();
        self.fetch_s += t0.elapsed().as_secs_f64();
        self.out_now += 1;
        self.most_out = self.most_out.max(self.out_now);
        if let Some(a) = ahead {
            self.prefetch(a);
        }
        let out = Out { dev: &mut self.dev, out_now: &mut self.out_now, bufs };
        let mm = &self.cache.modules[m];
        let began = Instant::now();
        let r = f(&Experts { module: &mm.name, meta: &mm.tensors, bufs: &out.bufs });
        let ended = Instant::now();
        drop(out);
        if let Some(a) = ahead {
            self.pre.note_compute(a, began, ended);
        }
        Ok(r)
    }

    /// Ask the kernel for module `m`'s pages while the device computes something else (a module out of range is a no-op).
    pub fn prefetch(&mut self, m: usize) {
        if self.held.is_some() {
            return;
        }
        if let Some(mm) = self.cache.modules.get(m) {
            let maps: Vec<Arc<memmap2::Mmap>> = mm.tensors.iter().map(|t| t.map.clone()).collect();
            self.pre.start(m, maps);
        }
    }

    /// No device copy left but the held ones. Calls free their own copies, so this is the proof, not a repair.
    pub fn settle(&mut self) {
        self.pre.finish();
        debug_assert_eq!(self.out_now, 0);
    }

    /// Every module's experts brought to the device for a block. A plan that does not fit is refused by the caller before
    /// this (`StepShape::choose_mode`); `free` is the box's free bytes where they can be read, and under the segment floor the
    /// hold is refused (R19).
    pub fn hold(&mut self, free: Option<u64>) -> Result<(), SlideError> {
        if self.held.is_some() {
            return Ok(());
        }
        plan::segment_guard("hold", free)?;
        self.pre.finish();
        let mut all: Vec<Vec<D::Buf>> = Vec::with_capacity(self.cache.modules.len());
        for mm in &self.cache.modules {
            match Self::upload_module(&mut self.dev, mm) {
                Ok(b) => all.push(b),
                Err(e) => {
                    for bufs in all {
                        for b in bufs {
                            self.dev.release(b);
                        }
                    }
                    return Err(e);
                }
            }
        }
        self.held = Some(all);
        Ok(())
    }

    /// The held copies freed: the map is all that is left (an Annul seat may hold the box).
    pub fn release(&mut self) {
        if let Some(all) = self.held.take() {
            for bufs in all {
                for b in bufs {
                    self.dev.release(b);
                }
            }
        }
    }

    /// A block that holds, and lets go when it ends, an error in it included. `free` is read as the hold is made.
    pub fn held<R>(&mut self, free: impl Fn() -> Option<u64>, f: impl FnOnce(&mut Self) -> Result<R, SlideError>) -> Result<R, SlideError> {
        let was = self.is_held();
        self.hold(free())?;
        let r = f(self);
        if !was {
            self.release();
        }
        r
    }

    /// A block that lets go, and holds again when it ends if it was held (the Annul seat's phase). `free` is read when the
    /// hold is made again, after the block: what the box had before the seat ran says nothing of what it has after.
    pub fn released<R>(&mut self, free: impl Fn() -> Option<u64>, f: impl FnOnce(&mut Self) -> Result<R, SlideError>) -> Result<R, SlideError> {
        let was = self.is_held();
        self.release();
        let r = f(self);
        if was {
            self.hold(free())?;
        }
        r
    }

    pub fn stats(&self) -> SlideStats {
        let gib = self.fetch_bytes as f64 / (1u64 << 30) as f64;
        SlideStats {
            held: self.is_held(),
            fetches: self.fetches,
            most_out: self.most_out,
            fetch_s: (self.fetch_s * 100.0).round() / 100.0,
            fetch_gib: (gib * 100.0).round() / 100.0,
            fetch_gib_s: if self.fetch_s > 0.0 { Some((gib / self.fetch_s * 100.0).round() / 100.0) } else { None },
            prefetch_issued: self.pre.issued,
            prefetch_hits: self.pre.hits,
            prefetch_overlapped: self.pre.overlapped,
            prefetch_overlap_s: (self.pre.overlap_s * 1e6).round() / 1e6,
        }
    }

    /// The step's refusals, all before any bring: the plan over its limit or ceiling, a plan for the other mode, a plan
    /// that counts fewer expert bytes than the cache's modules need (every module held; released, the largest module in
    /// its call and, with prefetch, the largest beside it).
    pub fn admit(&self, plan: &Plan) -> Result<(), SlideError> {
        plan.check()?;
        let held = self.is_held();
        if (plan.mode == ExpertMode::Held) != held {
            return Err(SlideError::ModeMismatch { plan: plan.mode, held });
        }
        let (need, why) = if held {
            (self.cache.modules.iter().map(|m| m.bytes()).sum::<u64>(), "every module held".to_string())
        } else {
            let largest = self.cache.modules.iter().map(|m| m.bytes()).max().unwrap_or(0);
            let resident = plan.resident_modules.max(1);
            let n = (resident + plan.prefetched_modules) as u64;
            (largest * n, format!("{resident} resident + {} prefetched modules of {largest} bytes", plan.prefetched_modules))
        };
        if need > plan.experts_bytes {
            return Err(SlideError::PlanUndercounts { need, counted: plan.experts_bytes, why });
        }
        Ok(())
    }

    /// a segment's mark written, then its floor read (R19)
    fn segment(&mut self, at: &'static str, free: &dyn Fn() -> Option<u64>) -> Result<(), SlideError> {
        let f = free();
        self.marks.push(Mark { at, free: f });
        plan::segment_guard(at, f)?;
        Ok(())
    }

    /// A forward then a backward slid layer by layer: the forward walks layers 0..n and keeps only each layer's input (the
    /// activation checkpoint); the backward walks n-1..0 and brings each module again for its recompute. When the plan
    /// counts a prefetched module, the next layer's pages are read while each layer computes. `seed` turns the output into
    /// its gradient.
    ///
    /// Refused before any bring: a body whose layer count is not the cache's module count, and every refusal of `admit`.
    /// Each segment (the forward, the backward) writes its mark and is refused under the 8 GiB floor (R19).
    pub fn forward_backward<L: Layered<D::Buf>>(
        &mut self,
        body: &mut L,
        x: L::Act,
        seed: impl FnOnce(&L::Act) -> L::Act,
        step: &Step<'_>,
    ) -> Result<(L::Act, L::Act), SlideError> {
        let n = self.modules();
        if body.layers() != n {
            return Err(SlideError::LayerCount { body: body.layers(), cache: n });
        }
        self.admit(step.plan)?;
        let ahead = step.plan.prefetched_modules > 0;
        self.segment("forward", step.free)?;
        let mut inputs: Vec<L::Act> = Vec::with_capacity(n);
        let mut h = x;
        for l in 0..n {
            let next = self.call_ahead(l, if ahead { Some(l + 1) } else { None }, |e| body.forward(l, &h, e))?;
            inputs.push(h);
            h = next;
        }
        self.segment("backward", step.free)?;
        let mut dy = seed(&h);
        for l in (0..n).rev() {
            let x_in = &inputs[l];
            let nxt = if ahead { l.checked_sub(1) } else { None };
            dy = self.call_ahead(l, nxt, |e| body.backward(l, x_in, &dy, e))?;
        }
        self.settle();
        Ok((h, dy))
    }
}

/// A body of layers whose experts the slide brings: the trainer's model implements this; the activations are its own type
/// (a device tensor in the trainer, a vector on the CPU reference).
pub trait Layered<B> {
    type Act;

    fn layers(&self) -> usize;

    fn forward(&mut self, layer: usize, x: &Self::Act, experts: &Experts<'_, B>) -> Self::Act;

    /// the layer's backward from its saved input: it recomputes its forward from `x`, accumulates the gradients of what it
    /// trains, and returns the gradient of its input
    fn backward(&mut self, layer: usize, x: &Self::Act, dy: &Self::Act, experts: &Experts<'_, B>) -> Self::Act;
}

#[cfg(test)]
mod tests;

