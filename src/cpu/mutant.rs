//! Seeded faults in the reference kernels, so a test can prove its check kills them. Off in every build but the
//! tests; on, only on the thread that turned one on, and only inside [`with`].

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mutant {
    /// M6: the mask's backward passes the grad through at unseen positions.
    MaskGradPassThrough,
    /// Rope's frequency read as `theta^(-i/D)` (the 2 dropped), in forward and backward alike.
    RopeTheta,
    /// RmsNorm's eps dropped, in forward and backward alike.
    RmsEps,
    /// The lean head's backward without the softcap's derivative.
    LeanHeadCapGrad,
    /// GatherTarget's backward lands on the next column.
    GatherTargetGrad,
    /// L2Clip's eps dropped, in forward and backward alike.
    L2ClipEps,
    /// L2Clip's threshold read with its sign flipped, in forward and backward alike.
    L2ClipThrSign,
    /// SumNorm's eps dropped, in forward and backward alike.
    SumNormEps,
}

#[cfg(not(test))]
#[inline(always)]
pub fn on(_m: Mutant) -> bool {
    false
}

#[cfg(test)]
pub use seeded::{on, with};

#[cfg(test)]
mod seeded {
    use super::Mutant;
    use std::cell::Cell;

    thread_local!(static ON: Cell<Option<Mutant>> = const { Cell::new(None) });

    pub fn on(m: Mutant) -> bool {
        ON.with(|c| c.get() == Some(m))
    }

    /// Run `f` with `m` seeded on this thread; it is cleared after, even on a panic.
    pub fn with<T>(m: Mutant, f: impl FnOnce() -> T) -> T {
        struct Clear;
        impl Drop for Clear {
            fn drop(&mut self) {
                ON.with(|c| c.set(None));
            }
        }
        ON.with(|c| c.set(Some(m)));
        let _clear = Clear;
        f()
    }
}
