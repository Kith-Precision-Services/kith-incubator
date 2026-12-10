//! The memory plan on gpu-host (§4c): every buffer sized before the step, never discovered by an OOM.
//!
//!   LIMIT = the pool (124 GiB) less the Annul seat's peak less a margin; a plan over it is refused before the step (R19),
//!   and a segment is refused when the box has under 8 GiB free.
//!
//! The seat's peak is read at the seat (bench step 3) and the margin is the caller's to name: neither has a default here.
//! A step is planned in phases because the KV arena is freed before the backward and the backward's activations do not
//! exist while sampling: the plan's peak is its fullest phase.

use std::fmt;
use std::fs;
use std::path::Path;

use super::cache::Dtype;
use super::SlideError;

pub const GIB: u64 = 1 << 30;
/// gpu-host's UMA pool
pub const POOL_BYTES: u64 = 124 * GIB;
/// R19: a segment is refused under this much free
pub const SEGMENT_FLOOR_BYTES: u64 = 8 * GIB;

fn gib(b: u64) -> String {
    format!("{:.2} GiB", b as f64 / GIB as f64)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Buffer {
    pub name: String,
    pub bytes: u64,
    /// the largest one device buffer the bytes are cut into (a layer's KV, one expert tensor): the ceiling reads this
    pub largest: u64,
}

impl Buffer {
    pub fn new(name: &str, bytes: u64) -> Self {
        Buffer { name: name.to_string(), bytes, largest: bytes }
    }

    /// bytes cut evenly into `parts` buffers
    pub fn split(name: &str, bytes: u64, parts: usize) -> Self {
        Buffer { name: name.to_string(), bytes, largest: bytes.div_ceil(parts.max(1) as u64) }
    }

    /// bytes whose largest single buffer is known
    pub fn largest(name: &str, bytes: u64, largest: u64) -> Self {
        Buffer { name: name.to_string(), bytes, largest }
    }

    pub fn part_bytes(&self) -> u64 {
        self.largest
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Phase {
    pub name: String,
    pub items: Vec<Buffer>,
}

impl Phase {
    pub fn total(&self) -> u64 {
        self.items.iter().map(|b| b.bytes).sum()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    OverLimit { phase: String, need: u64, limit: u64, seat_peak: u64, margin: u64, biggest: Vec<Buffer> },
    OverCeiling { phase: String, name: String, bytes: u64, ceiling: u64 },
    UnderFloor { at: String, free: u64, floor: u64 },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlanError::OverLimit { phase, need, limit, seat_peak, margin, biggest } => {
                let top: Vec<String> = biggest.iter().map(|b| format!("{} {}", b.name, gib(b.bytes))).collect();
                write!(
                    f,
                    "plan refused before the step: phase {phase} needs {} over the limit {} (pool {} less the seat's peak {} less margin {}); biggest: {}",
                    gib(*need),
                    gib(*limit),
                    gib(POOL_BYTES),
                    gib(*seat_peak),
                    gib(*margin),
                    top.join(", ")
                )
            }
            PlanError::OverCeiling { phase, name, bytes, ceiling } => {
                write!(f, "plan refused before the step: phase {phase} buffer {name} is {} over one buffer's ceiling {}", gib(*bytes), gib(*ceiling))
            }
            PlanError::UnderFloor { at, free, floor } => {
                write!(f, "{at}: {} free, under the floor {}: the step stops whole", gib(*free), gib(*floor))
            }
        }
    }
}

impl std::error::Error for PlanError {}

/// The plan: phases of named buffers against one limit.
#[derive(Debug, Clone)]
pub struct Plan {
    /// how the step holds its experts; the step refuses a slide that is not in this mode (`Slide::forward_backward`)
    pub mode: ExpertMode,
    /// the bytes of its experts this plan counted: every module held, or the resident and prefetched modules released
    pub experts_bytes: u64,
    /// the modules a released step counts at once: the one in its call, and the one whose pages are read ahead
    pub resident_modules: usize,
    pub prefetched_modules: usize,
    pub seat_peak: u64,
    pub margin: u64,
    /// RADV's single-buffer ceiling, where one is read on the box (4 GiB a global-layer buffer)
    pub buffer_ceiling: Option<u64>,
    pub phases: Vec<Phase>,
}

impl Plan {
    pub fn limit(&self) -> u64 {
        POOL_BYTES.saturating_sub(self.seat_peak).saturating_sub(self.margin)
    }

    /// the fullest phase
    pub fn peak(&self) -> u64 {
        self.phases.iter().map(Phase::total).max().unwrap_or(0)
    }

    /// Refused before the step when any phase is over the limit or any one buffer is over the ceiling.
    pub fn check(&self) -> Result<(), PlanError> {
        let limit = self.limit();
        for p in &self.phases {
            if let Some(c) = self.buffer_ceiling {
                if let Some(b) = p.items.iter().find(|b| b.part_bytes() > c) {
                    return Err(PlanError::OverCeiling { phase: p.name.clone(), name: b.name.clone(), bytes: b.part_bytes(), ceiling: c });
                }
            }
            let need = p.total();
            if need > limit {
                let mut biggest = p.items.clone();
                biggest.sort_by(|a, b| b.bytes.cmp(&a.bytes));
                biggest.truncate(3);
                return Err(PlanError::OverLimit { phase: p.name.clone(), need, limit, seat_peak: self.seat_peak, margin: self.margin, biggest });
            }
        }
        Ok(())
    }
}

/// Its fused experts' shape: per layer gate_up [E, 2f, d] and down [E, d, f].
#[derive(Debug, Clone, Copy)]
pub struct ExpertsShape {
    pub layers: usize,
    pub experts: usize,
    pub hidden: usize,
    pub inter: usize,
    pub dtype: Dtype,
}

impl ExpertsShape {
    /// LoopMoe v1 BF16 (reference spec: gate_up [128, 2304, 2304], down [128, 2304, 1152], 24 layers)
    pub fn loop_moe() -> Self {
        ExpertsShape { layers: 24, experts: 128, hidden: 2304, inter: 1152, dtype: Dtype::Bf16 }
    }

    pub fn gate_up_bytes(&self) -> u64 {
        (self.experts * 2 * self.inter * self.hidden * self.dtype.size()) as u64
    }

    pub fn down_bytes(&self) -> u64 {
        (self.experts * self.hidden * self.inter * self.dtype.size()) as u64
    }

    /// one module (one layer): what a call brings and frees
    pub fn layer_bytes(&self) -> u64 {
        self.gate_up_bytes() + self.down_bytes()
    }

    pub fn total_bytes(&self) -> u64 {
        self.layer_bytes() * self.layers as u64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertMode {
    /// every expert on the device for the block
    Held,
    /// the map only; a module's copy for its call (plus any staged ahead)
    Released,
}

/// Every size a step needs, in bytes, named by the caller who read it (the seat, the bench, the config).
#[derive(Debug, Clone)]
pub struct StepShape {
    pub experts: ExpertsShape,
    /// non-expert weights on the device (embeddings, attention, router, gates, head; wo_ud 20-23 in F32)
    pub resident_bytes: u64,
    /// trainable parameters: the plan counts weights, gradients, and AdamW m and v, all F32
    pub adapter_params: u64,
    /// the KV arena a sampling group holds (freed before the backward)
    pub kv_bytes: u64,
    /// the per-layer checkpoint inputs and the attn_res slabs the backward holds
    pub activation_bytes: u64,
    /// the head's chunk: positions x vocab x f32 (see `head_chunk_bytes`)
    pub head_chunk_bytes: u64,
    /// modules' device copies a released step keeps at once (1: the one in its call)
    pub resident_modules: usize,
    /// modules whose pages are read ahead while the resident one computes (1 with prefetch on). On a UMA box the page cache
    /// is the same pool the device draws from, so a prefetched module counts as surely as a resident one
    pub prefetched_modules: usize,
}

pub fn head_chunk_bytes(positions: u64, vocab: u64) -> u64 {
    positions * vocab * 4
}

pub fn kv_arena_bytes(tokens: u64, rows: u64, bytes_per_token: u64) -> u64 {
    tokens * rows * bytes_per_token
}

impl StepShape {
    pub fn experts_bytes(&self, mode: ExpertMode) -> u64 {
        match mode {
            ExpertMode::Held => self.experts.total_bytes(),
            ExpertMode::Released => self.experts.layer_bytes() * (self.resident_modules.max(1) + self.prefetched_modules) as u64,
        }
    }

    fn adapter_bytes(&self) -> u64 {
        self.adapter_params * 4 * 4
    }

    /// the step's phases for one expert mode
    pub fn plan(&self, mode: ExpertMode, seat_peak: u64, margin: u64, buffer_ceiling: Option<u64>) -> Plan {
        // the cut the allocator makes: an expert tensor is one buffer (gate_up the larger), a layer each for the rest. The
        // Vulkan allocator's own sizes replace these where it reports them
        let layers = self.experts.layers;
        let base = |extra: Vec<Buffer>| {
            let mut v = vec![
                Buffer::split("resident weights", self.resident_bytes, layers),
                Buffer::largest(
                    if mode == ExpertMode::Held { "experts (held)" } else { "experts (resident + prefetched modules)" },
                    self.experts_bytes(mode),
                    self.experts.gate_up_bytes(),
                ),
                Buffer::split("adapter + grads + AdamW m, v", self.adapter_bytes(), layers),
            ];
            v.extend(extra);
            v
        };
        Plan {
            mode,
            experts_bytes: self.experts_bytes(mode),
            resident_modules: self.resident_modules.max(1),
            prefetched_modules: self.prefetched_modules,
            seat_peak,
            margin,
            buffer_ceiling,
            phases: vec![
                Phase { name: "sample".into(), items: base(vec![Buffer::split("KV arena", self.kv_bytes, layers)]) },
                Phase {
                    name: "backward".into(),
                    items: base(vec![Buffer::split("activations", self.activation_bytes, layers), Buffer::new("head chunk", self.head_chunk_bytes)]),
                },
            ],
        }
    }

    /// Held where it fits (no per-call cost); Released where only that fits; refused, with the released plan's reason, where
    /// neither does.
    pub fn choose_mode(&self, seat_peak: u64, margin: u64, buffer_ceiling: Option<u64>) -> Result<(ExpertMode, Plan), PlanError> {
        let held = self.plan(ExpertMode::Held, seat_peak, margin, buffer_ceiling);
        if held.check().is_ok() {
            return Ok((ExpertMode::Held, held));
        }
        let released = self.plan(ExpertMode::Released, seat_peak, margin, buffer_ceiling);
        released.check()?;
        Ok((ExpertMode::Released, released))
    }
}

/// R19: a segment (forward, bare, head, backward, a hold) is refused under 8 GiB free. `None` is a box with nothing to read.
pub fn segment_guard(at: &str, free: Option<u64>) -> Result<(), PlanError> {
    match free {
        Some(f) if f < SEGMENT_FLOOR_BYTES => Err(PlanError::UnderFloor { at: at.to_string(), free: f, floor: SEGMENT_FLOOR_BYTES }),
        _ => Ok(()),
    }
}

/// Bytes free in the GPU's GTT pool on a UMA box: amdgpu's sysfs (`<root>/card*/device/mem_info_gtt_{total,used}`), the first
/// card that reads. `root` is `/sys/class/drm` on the box.
pub fn gtt_free(root: &Path) -> Option<u64> {
    let mut cards: Vec<_> = fs::read_dir(root).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    cards.sort();
    for c in cards {
        let is_card = c.file_name().and_then(|n| n.to_str()).map(|n| n.starts_with("card")).unwrap_or(false);
        if !is_card {
            continue;
        }
        let read = |n: &str| fs::read_to_string(c.join("device").join(n)).ok().and_then(|s| s.trim().parse::<u64>().ok());
        if let (Some(total), Some(used)) = (read("mem_info_gtt_total"), read("mem_info_gtt_used")) {
            return Some(total.saturating_sub(used));
        }
    }
    None
}

impl From<PlanError> for SlideError {
    fn from(e: PlanError) -> Self {
        SlideError::Plan(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loop_moe_step() -> StepShape {
        StepShape {
            experts: ExpertsShape::loop_moe(),
            resident_bytes: 5 * GIB,
            adapter_params: 26_738_688,
            kv_bytes: kv_arena_bytes(30_000, 8, 32 * 1024),
            activation_bytes: 3 * GIB,
            head_chunk_bytes: head_chunk_bytes(512, 200_058),
            resident_modules: 1,
            prefetched_modules: 1,
        }
    }

    #[test]
    fn her_experts_are_about_49_gb_and_a_layer_is_two_gib() {
        let e = ExpertsShape::loop_moe();
        assert_eq!(e.gate_up_bytes(), 128 * 2304 * 2304 * 2);
        assert_eq!(e.down_bytes(), 128 * 2304 * 1152 * 2);
        assert_eq!(e.layer_bytes(), 2_038_431_744);
        assert_eq!(e.total_bytes(), 48_922_361_856); // "~49 GB of ~53 GB" (reference spec)
    }

    #[test]
    fn plan_over_limit_refused_before_step() {
        let s = loop_moe_step();
        // the seat holds 80 GiB: LIMIT = 124 - 80 - 8 = 36 GiB. Held experts (45.6 GiB) cannot sit beside it.
        let held = s.plan(ExpertMode::Held, 80 * GIB, 8 * GIB, None);
        assert_eq!(held.limit(), 36 * GIB);
        match held.check() {
            Err(PlanError::OverLimit { phase, need, limit, biggest, .. }) => {
                assert_eq!(phase, "sample");
                assert!(need > limit);
                assert_eq!(biggest[0].name, "experts (held)");
            }
            other => panic!("a held plan beside an 80 GiB seat must be refused, got {other:?}"),
        }
        // the same step with its experts released fits the same limit
        let released = s.plan(ExpertMode::Released, 80 * GIB, 8 * GIB, None);
        released.check().expect("one module's copy fits beside the seat");
        assert!(released.peak() < 36 * GIB);

        // choose_mode: held while it fits, released while a seat holds the box, refused when neither fits
        assert_eq!(s.choose_mode(10 * GIB, 8 * GIB, None).unwrap().0, ExpertMode::Held);
        assert_eq!(s.choose_mode(80 * GIB, 8 * GIB, None).unwrap().0, ExpertMode::Released);
        let e = s.choose_mode(118 * GIB, 8 * GIB, None).unwrap_err();
        assert!(matches!(e, PlanError::OverLimit { .. }), "{e}");
        assert!(e.to_string().contains("refused before the step"));
    }

    #[test]
    fn the_limit_is_the_pool_less_the_seat_less_the_margin_and_never_wraps() {
        let p = loop_moe_step().plan(ExpertMode::Held, 100 * GIB, 30 * GIB, None);
        assert_eq!(p.limit(), 0);
        assert!(p.check().is_err());
    }

    #[test]
    fn the_kv_arena_is_freed_before_the_backward_so_the_phases_do_not_add() {
        let s = loop_moe_step();
        let p = s.plan(ExpertMode::Held, 0, 0, None);
        let sample = p.phases[0].total();
        let back = p.phases[1].total();
        assert_eq!(p.peak(), sample.max(back));
        assert!(p.peak() < sample + back);
    }

    #[test]
    fn a_buffer_over_the_ceiling_is_refused_even_when_the_pool_has_room() {
        let s = loop_moe_step();
        let p = s.plan(ExpertMode::Released, 0, 0, Some(GIB));
        assert!(matches!(p.check(), Err(PlanError::OverCeiling { .. })));
        assert!(s.plan(ExpertMode::Released, 0, 0, Some(4 * GIB)).check().is_ok());
    }

    #[test]
    fn a_released_plan_counts_the_prefetched_module_beside_the_resident_one() {
        let mut s = loop_moe_step();
        let layer = s.experts.layer_bytes();
        let p = s.plan(ExpertMode::Released, 0, 0, None);
        assert_eq!((p.mode, p.resident_modules, p.prefetched_modules), (ExpertMode::Released, 1, 1));
        assert_eq!(p.experts_bytes, 2 * layer, "the module in its call and the one read ahead");
        assert_eq!(p.phases[0].items[1].bytes, 2 * layer);
        s.prefetched_modules = 0;
        assert_eq!(s.plan(ExpertMode::Released, 0, 0, None).experts_bytes, layer);
        // held counts every module once; the read-ahead is idle while held
        let h = s.plan(ExpertMode::Held, 0, 0, None);
        assert_eq!((h.mode, h.experts_bytes), (ExpertMode::Held, s.experts.total_bytes()));
        // a limit that holds one module but not the prefetched second refuses the released plan
        let mut t = loop_moe_step();
        t.resident_bytes = 0;
        t.adapter_params = 0;
        t.kv_bytes = 0;
        t.activation_bytes = 0;
        t.head_chunk_bytes = 0;
        let margin = POOL_BYTES - layer - layer / 2;
        assert!(t.plan(ExpertMode::Released, 0, margin, None).check().is_err());
        t.prefetched_modules = 0;
        assert!(t.plan(ExpertMode::Released, 0, margin, None).check().is_ok());
    }

    #[test]
    fn a_segment_is_refused_under_8_gib_free() {
        assert!(segment_guard("forward", Some(8 * GIB - 1)).is_err());
        assert!(segment_guard("forward", Some(8 * GIB)).is_ok());
        assert!(segment_guard("forward", None).is_ok());
        let e = segment_guard("backward", Some(2 * GIB)).unwrap_err().to_string();
        assert!(e.starts_with("backward: 2.00 GiB free"), "{e}");
    }

    #[test]
    fn gtt_free_reads_total_less_used_from_the_first_card_that_reads() {
        let d = tempfile::tempdir().unwrap();
        let w = |card: &str, total: &str, used: &str| {
            let p = d.path().join(card).join("device");
            fs::create_dir_all(&p).unwrap();
            fs::write(p.join("mem_info_gtt_total"), total).unwrap();
            fs::write(p.join("mem_info_gtt_used"), used).unwrap();
        };
        assert_eq!(gtt_free(d.path()), None);
        w("card0", "not a number\n", "1\n");
        w("card1", &format!("{}\n", 124 * GIB), &format!("{}\n", 70 * GIB));
        fs::create_dir_all(d.path().join("renderD128")).unwrap();
        assert_eq!(gtt_free(d.path()), Some(54 * GIB));
    }
}
