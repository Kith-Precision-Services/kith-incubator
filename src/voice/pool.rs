// SPDX-License-Identifier: Apache-2.0
//! A small pool of standing threads. Speech is one short matrix walk after another (hundreds a frame), so a worker
//! waits a moment on its feet before it sleeps, and a quiet service holds no core.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

/// Turns a worker waits on its feet before it sleeps.
const SPINS: u32 = 4_000;

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    /// Counts the jobs handed out; a worker that sees it move has work.
    epoch: AtomicUsize,
    job: UnsafeCell<Option<Job>>,
    tasks: AtomicUsize,
    next: AtomicUsize,
    /// Workers still inside the current job.
    busy: AtomicUsize,
    sleepers: AtomicUsize,
    stop: AtomicBool,
    panicked: AtomicBool,
    bed: Mutex<()>,
    bell: Condvar,
}

// The job pointer is written by `run` before the epoch moves and read after it is seen to move; `run` returns only once
// every worker has left the job, so the pointer never outlives the closure it names.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Pool {
    shared: Arc<Shared>,
    workers: usize,
    /// One job at a time: a second caller waits its turn.
    turn: Mutex<()>,
}

impl Pool {
    pub fn new(threads: usize) -> Pool {
        let workers = threads.max(1) - 1;
        let shared = Arc::new(Shared {
            epoch: AtomicUsize::new(0),
            job: UnsafeCell::new(None),
            tasks: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            busy: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            bed: Mutex::new(()),
            bell: Condvar::new(),
        });
        for i in 0..workers {
            let s = shared.clone();
            thread::Builder::new().name(format!("voice-{i}")).spawn(move || worker(&s)).expect("voice: a pool thread");
        }
        Pool { shared, workers, turn: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.workers + 1
    }

    /// Runs `f(0..tasks)` across the pool and the caller; returns when every task is done.
    pub fn run(&self, tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        if self.workers == 0 || tasks <= 1 {
            (0..tasks).for_each(f);
            return;
        }
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        let s = &*self.shared;
        // SAFETY: no worker is inside a job here (busy is zero), and the closure outlives this call.
        unsafe { *s.job.get() = Some(std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(f)) };
        s.tasks.store(tasks, Ordering::Relaxed);
        s.next.store(0, Ordering::Relaxed);
        s.busy.store(self.workers, Ordering::Relaxed);
        s.epoch.fetch_add(1, Ordering::SeqCst);
        if s.sleepers.load(Ordering::SeqCst) > 0 {
            let _bed = s.bed.lock().unwrap_or_else(|e| e.into_inner());
            s.bell.notify_all();
        }
        let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drain(s, f)));
        while s.busy.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        // SAFETY: every worker has left the job.
        unsafe { *s.job.get() = None };
        // Taken before the caller's own panic goes on, so the next run never hears this one's.
        let worker_panicked = s.panicked.swap(false, Ordering::AcqRel);
        if let Err(p) = mine {
            std::panic::resume_unwind(p);
        }
        assert!(!worker_panicked, "voice: a pool task panicked");
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        let _bed = self.shared.bed.lock().unwrap_or_else(|e| e.into_inner());
        self.shared.bell.notify_all();
    }
}

fn drain(s: &Shared, f: &(dyn Fn(usize) + Sync)) {
    let tasks = s.tasks.load(Ordering::Relaxed);
    loop {
        let i = s.next.fetch_add(1, Ordering::Relaxed);
        if i >= tasks {
            return;
        }
        f(i);
    }
}

fn worker(s: &Shared) {
    let mut seen = 0;
    loop {
        let mut spins = 0;
        while s.epoch.load(Ordering::Acquire) == seen {
            spins += 1;
            if spins < SPINS {
                std::hint::spin_loop();
                continue;
            }
            let bed = s.bed.lock().unwrap_or_else(|e| e.into_inner());
            s.sleepers.fetch_add(1, Ordering::SeqCst);
            let _up = s.bell.wait_while(bed, |_| s.epoch.load(Ordering::SeqCst) == seen);
            s.sleepers.fetch_sub(1, Ordering::SeqCst);
        }
        seen = seen.wrapping_add(1);
        if s.stop.load(Ordering::SeqCst) {
            return;
        }
        // SAFETY: the epoch moved, so `run` has written the job and waits for `busy` to fall before it returns.
        let f = unsafe { &*(*s.job.get()).expect("voice: a job") };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drain(s, f))).is_err() {
            s.panicked.store(true, Ordering::Release);
        }
        s.busy.fetch_sub(1, Ordering::AcqRel);
    }
}

static POOL: OnceLock<Pool> = OnceLock::new();

/// Threads the voice takes when nobody says: under half the cores, so the machine it speaks from stays its owner's.
pub fn default_threads() -> usize {
    (thread::available_parallelism().map_or(4, |n| n.get()) * 2 / 5).clamp(1, 8)
}

/// Sets the pool's size once, before the first use; later calls change nothing.
pub fn init(threads: usize) -> &'static Pool {
    POOL.get_or_init(|| Pool::new(threads))
}

pub fn pool() -> &'static Pool {
    POOL.get_or_init(|| Pool::new(default_threads()))
}

/// A base pointer the pool's tasks write through, each to its own span.
#[derive(Clone, Copy)]
pub struct Out(*mut f32);
unsafe impl Sync for Out {}
unsafe impl Send for Out {}

impl Out {
    pub fn new(s: &mut [f32]) -> Out {
        Out(s.as_mut_ptr())
    }

    /// # Safety
    /// `off` must lie inside the slice this was made from, and no two tasks may touch the same value.
    pub unsafe fn at(self, off: usize) -> *mut f32 {
        unsafe { self.0.add(off) }
    }

    /// # Safety
    /// As [`Out::at`], for the whole span.
    pub unsafe fn span<'a>(self, off: usize, len: usize) -> &'a mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(off), len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn every_task_runs_once_and_the_pool_outlives_a_sleep() {
        let p = Pool::new(4);
        for round in 0..200 {
            let hits: Vec<AtomicU32> = (0..97).map(|_| AtomicU32::new(0)).collect();
            p.run(97, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "round {round}");
            if round % 50 == 0 {
                thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }

    #[test]
    fn a_task_that_panics_is_heard_and_the_pool_goes_on() {
        let p = Pool::new(3);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.run(8, &|i| assert!(i != 5, "five"))));
        assert!(r.is_err());
        let n = AtomicUsize::new(0);
        p.run(8, &|_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.load(Ordering::Relaxed), 8);
    }

    #[test]
    fn a_panic_in_the_caller_and_in_the_workers_at_once_leaves_the_next_run_clean() {
        let p = Pool::new(3);
        // Nobody falls until all three hold a task, so the caller and both workers fall in the same run.
        let all = std::sync::Barrier::new(3);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            p.run(3, &|_| {
                all.wait();
                panic!("all three");
            })
        }));
        assert!(r.is_err());
        p.run(8, &|_| {});
    }
}
