//! The arena: every buffer allocated and freed by name, its bytes counted, the peak tracked (I1).
//!
//! The arena is the accounting of record; a device holds the bytes and asks the arena before it allocates or
//! frees. A buffer is `Persistent` (its weights, the adapter, the optimiser) or `Step` (activations, grads, the
//! inputs of one step); after a step the step-lived bytes are zero.

use std::collections::{BTreeMap, HashMap};

use super::error::{CoreError, Result};

pub type BufId = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Life {
    Persistent,
    Step,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufInfo {
    pub name: String,
    pub bytes: usize,
    pub life: Life,
}

#[derive(Debug, Default)]
pub struct Arena {
    next: BufId,
    live: BTreeMap<BufId, BufInfo>,
    by_name: HashMap<String, BufId>,
    live_bytes: usize,
    step_bytes: usize,
    peak_bytes: usize,
    allocs: u64,
    frees: u64,
}

impl Arena {
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocate a named buffer. A name already live is refused: a buffer has one name for its whole life.
    pub fn alloc(&mut self, name: &str, bytes: usize, life: Life) -> Result<BufId> {
        if self.by_name.contains_key(name) {
            return Err(CoreError::Arena(format!("name already live: {name}")));
        }
        let id = self.next;
        self.next += 1;
        self.live.insert(
            id,
            BufInfo {
                name: name.to_string(),
                bytes,
                life,
            },
        );
        self.by_name.insert(name.to_string(), id);
        self.live_bytes += bytes;
        if life == Life::Step {
            self.step_bytes += bytes;
        }
        self.peak_bytes = self.peak_bytes.max(self.live_bytes);
        self.allocs += 1;
        Ok(id)
    }

    pub fn free(&mut self, id: BufId) -> Result<BufInfo> {
        let info = self
            .live
            .remove(&id)
            .ok_or_else(|| CoreError::Arena(format!("free of a buffer not live: {id}")))?;
        self.by_name.remove(&info.name);
        self.live_bytes -= info.bytes;
        if info.life == Life::Step {
            self.step_bytes -= info.bytes;
        }
        self.frees += 1;
        Ok(info)
    }

    pub fn id_of(&self, name: &str) -> Option<BufId> {
        self.by_name.get(name).copied()
    }

    pub fn info(&self, id: BufId) -> Option<&BufInfo> {
        self.live.get(&id)
    }

    pub fn name(&self, id: BufId) -> Option<&str> {
        self.live.get(&id).map(|i| i.name.as_str())
    }

    pub fn live_bytes(&self) -> usize {
        self.live_bytes
    }

    pub fn step_live_bytes(&self) -> usize {
        self.step_bytes
    }

    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Start a new peak window from what is live now (a mark at forward, bare, head, backward; R19).
    pub fn reset_peak(&mut self) {
        self.peak_bytes = self.live_bytes;
    }

    pub fn live_count(&self) -> usize {
        self.live.len()
    }

    pub fn live_names(&self) -> Vec<String> {
        self.live.values().map(|i| i.name.clone()).collect()
    }

    pub fn alloc_count(&self) -> u64 {
        self.allocs
    }

    pub fn free_count(&self) -> u64 {
        self.frees
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_free_by_name_tracks_peak() {
        let mut a = Arena::new();
        let x = a.alloc("x", 100, Life::Persistent).unwrap();
        let y = a.alloc("y", 50, Life::Step).unwrap();
        assert_eq!(a.live_bytes(), 150);
        assert_eq!(a.step_live_bytes(), 50);
        assert_eq!(a.id_of("y"), Some(y));
        a.free(a.id_of("y").unwrap()).unwrap();
        assert_eq!(a.live_bytes(), 100);
        assert_eq!(a.step_live_bytes(), 0);
        assert_eq!(a.peak_bytes(), 150);
        a.reset_peak();
        assert_eq!(a.peak_bytes(), 100);
        a.free(x).unwrap();
        assert_eq!(a.live_bytes(), 0);
        assert_eq!(a.live_count(), 0);
        assert_eq!((a.alloc_count(), a.free_count()), (2, 2));
    }

    #[test]
    fn duplicate_name_and_double_free_refused() {
        let mut a = Arena::new();
        let x = a.alloc("x", 4, Life::Step).unwrap();
        assert!(matches!(
            a.alloc("x", 4, Life::Step),
            Err(CoreError::Arena(_))
        ));
        a.free(x).unwrap();
        assert!(matches!(a.free(x), Err(CoreError::Arena(_))));
        // the name is free again once its buffer is
        a.alloc("x", 4, Life::Step).unwrap();
    }
}
