//! The box's memory as the kernel driver tells it: the amdgpu GTT pool (sysfs) and the host's MemAvailable.
//!
//! Ported from the Python door (the Python reference): `gtt_free` reads the first
//! `/sys/class/drm/card*/device` whose `mem_info_gtt_used` and `mem_info_gtt_total` both read; `GttPeak` samples that
//! card's `mem_info_gtt_used` every 0.5 s over a block; `mem_guard` refuses a segment when free memory is under the floor
//! (R19). On a UMA box (gpu-host, UMA APU) the GTT pool is the memory the trainer and the host share, so it is the number
//! that says whether a step fits beside the seat.

use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

pub const GIB: f64 = (1u64 << 30) as f64;
pub const DRM_ROOT: &str = "/sys/class/drm";
pub const MEMINFO: &str = "/proc/meminfo";

/// One card's GTT pool, in bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GttRead {
    pub card: String,
    pub used: u64,
    pub total: u64,
}

impl GttRead {
    pub fn free(&self) -> u64 {
        self.total.saturating_sub(self.used)
    }
}

fn read_u64(p: &Path) -> Option<u64> {
    std::fs::read_to_string(p).ok()?.trim().parse().ok()
}

/// The `card*/device` directories under a drm root, sorted as the Python's `sorted(glob(...))` sorts them.
fn card_devices(drm_root: &Path) -> Vec<(String, PathBuf)> {
    let mut out: Vec<(String, PathBuf)> = std::fs::read_dir(drm_root)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let is_card = name.strip_prefix("card").is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()));
            let dev = e.path().join("device");
            (is_card && dev.is_dir()).then_some((name, dev))
        })
        .collect();
    out.sort_by(|a, b| a.1.cmp(&b.1));
    out
}

/// The first card whose GTT used and total both read (the Python reference's walk).
pub fn gtt_read_at(drm_root: &Path) -> Option<GttRead> {
    card_devices(drm_root).into_iter().find_map(|(card, d)| {
        let used = read_u64(&d.join("mem_info_gtt_used"))?;
        let total = read_u64(&d.join("mem_info_gtt_total"))?;
        Some(GttRead { card, used, total })
    })
}

pub fn gtt_read() -> Option<GttRead> {
    gtt_read_at(Path::new(DRM_ROOT))
}

/// Bytes free in the GTT pool, or None where the box has no amdgpu sysfs (the Mac).
pub fn gtt_free() -> Option<u64> {
    gtt_read().map(|g| g.free())
}

/// MemAvailable from a meminfo file, in bytes.
pub fn mem_available_at(meminfo: &Path) -> Option<u64> {
    let text = std::fs::read_to_string(meminfo).ok()?;
    text.lines().find_map(|l| {
        let rest = l.strip_prefix("MemAvailable:")?;
        let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
        Some(kib * 1024)
    })
}

pub fn mem_available() -> Option<u64> {
    mem_available_at(Path::new(MEMINFO))
}

/// A segment refused before it could take the box (the Python reference).
#[derive(Debug, Clone, PartialEq)]
pub struct MemGuardRefused {
    pub at: String,
    pub free: u64,
    pub floor_gib: f64,
}

impl std::fmt::Display for MemGuardRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {:.1} GiB free, under the floor {} GiB", self.at, self.free as f64 / GIB, self.floor_gib)
    }
}

impl std::error::Error for MemGuardRefused {}

/// the Python reference: free = min(device free, GTT free); refuse under `floor_gib`. A floor of 0 or less turns it off.
/// Returns the free bytes it judged by, or None when neither read exists (nothing to guard by; the caller says so).
pub fn mem_guard_with(at: &str, floor_gib: f64, device_free: Option<u64>, gtt_free: Option<u64>) -> Result<Option<u64>, MemGuardRefused> {
    if !floor_gib.is_finite() {
        // A floor that is not a number guards nothing; refused, never passed silently.
        return Err(MemGuardRefused { at: format!("{at}: the floor is not a finite number"), free: 0, floor_gib });
    }
    if floor_gib <= 0.0 {
        return Ok(None);
    }
    let free = match (device_free, gtt_free) {
        (Some(d), Some(g)) => d.min(g),
        (Some(d), None) => d,
        (None, Some(g)) => g,
        (None, None) => return Ok(None),
    };
    if (free as f64) < floor_gib * GIB {
        return Err(MemGuardRefused { at: at.to_string(), free, floor_gib });
    }
    Ok(Some(free))
}

pub fn mem_guard(at: &str, floor_gib: f64, device_free: Option<u64>) -> Result<Option<u64>, MemGuardRefused> {
    mem_guard_with(at, floor_gib, device_free, gtt_free())
}

/// A margin in GiB as the probe takes it: a finite number, zero or more. Negative or NaN is refused (a negative margin
/// would raise LIMIT past what is free).
pub fn parse_margin(raw: &str) -> Result<f64, String> {
    let m: f64 = raw.trim().parse().map_err(|_| format!("--margin-gib {raw}: not a number"))?;
    check_margin(m)
}

pub fn check_margin(m: f64) -> Result<f64, String> {
    if !m.is_finite() || m < 0.0 {
        return Err(format!("--margin-gib {m}: a margin is a finite number of GiB, zero or more"));
    }
    Ok(m)
}

/// What the box has beside the seat: the GTT pool and the host, and the limit a plan must fit under
/// (architecture spec 4c: LIMIT = what is free beside the seat, less a margin). On a UMA box the GTT pool and the host's
/// MemAvailable are the same memory read two ways, so LIMIT is the smaller of the two that read, less the margin.
/// Read only.
#[derive(Debug, Clone, Serialize)]
pub struct Budget {
    pub gtt: Option<GttRead>,
    pub gtt_used_gib: Option<f64>,
    pub gtt_total_gib: Option<f64>,
    pub gtt_free_gib: Option<f64>,
    pub mem_available_gib: Option<f64>,
    pub margin_gib: f64,
    /// min(GTT free, MemAvailable) less the margin, floored at 0; None where neither reads (never a guess).
    pub limit_gib: Option<f64>,
    /// Which reads LIMIT was taken over.
    pub limit_from: Vec<&'static str>,
    pub source: &'static str,
}

fn gib(b: u64) -> f64 {
    (b as f64 / GIB * 100.0).round() / 100.0
}

pub fn budget_with(gtt: Option<GttRead>, mem_available: Option<u64>, margin_gib: f64) -> Budget {
    let reads: Vec<(&'static str, u64)> =
        [gtt.as_ref().map(|g| ("gtt_free", g.free())), mem_available.map(|m| ("mem_available", m))].into_iter().flatten().collect();
    let free = reads.iter().map(|(_, b)| *b).min();
    let limit = free.map(|f| ((f as f64 / GIB - margin_gib).max(0.0) * 100.0).round() / 100.0);
    Budget {
        limit_from: reads.iter().map(|(n, _)| *n).collect(),
        gtt_used_gib: gtt.as_ref().map(|g| gib(g.used)),
        gtt_total_gib: gtt.as_ref().map(|g| gib(g.total)),
        gtt_free_gib: gtt.as_ref().map(|g| gib(g.free())),
        mem_available_gib: mem_available.map(gib),
        margin_gib,
        limit_gib: limit,
        source: if gtt.is_some() { "sysfs card*/device/mem_info_gtt_{used,total}" } else { "no amdgpu GTT pool on this host" },
        gtt,
    }
}

pub fn budget(margin_gib: f64) -> Result<Budget, String> {
    Ok(budget_with(gtt_read(), mem_available(), check_margin(margin_gib)?))
}

/// the Python reference: the GTT pool's highest use over a block, sampled from the first card's mem_info_gtt_used.
pub struct GttPeak {
    peak: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl GttPeak {
    pub fn start() -> Self {
        Self::start_at(Path::new(DRM_ROOT), Duration::from_millis(500))
    }

    pub fn start_at(drm_root: &Path, every: Duration) -> Self {
        let peak = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let file = card_devices(drm_root).into_iter().map(|(_, d)| d.join("mem_info_gtt_used")).find(|f| f.exists());
        let handle = file.map(|f| {
            let (peak, stop) = (peak.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    if let Some(v) = read_u64(&f) {
                        peak.fetch_max(v, Ordering::Relaxed);
                    }
                    let mut slept = Duration::ZERO;
                    while slept < every && !stop.load(Ordering::Relaxed) {
                        let d = every.min(Duration::from_millis(20));
                        std::thread::sleep(d);
                        slept += d;
                    }
                }
            })
        });
        GttPeak { peak, stop, handle }
    }

    /// Stop sampling; the peak stays readable.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }

    pub fn peak_bytes(&self) -> u64 {
        self.peak.load(Ordering::Relaxed)
    }

    /// The peak in GiB to one place, None when nothing was read (as the Python's gib()).
    pub fn gib(&self) -> Option<f64> {
        let p = self.peak_bytes();
        (p > 0).then(|| (p as f64 / GIB * 10.0).round() / 10.0)
    }
}

impl Drop for GttPeak {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn fixture(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("incubator-gtt-{}-{}", name, std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn card(root: &Path, n: &str, used: Option<&str>, total: Option<&str>) {
        let d = root.join(n).join("device");
        fs::create_dir_all(&d).unwrap();
        if let Some(u) = used {
            fs::write(d.join("mem_info_gtt_used"), u).unwrap();
        }
        if let Some(t) = total {
            fs::write(d.join("mem_info_gtt_total"), t).unwrap();
        }
    }

    #[test]
    fn first_card_with_both_reads_wins() {
        let r = fixture("first");
        card(&r, "card0", Some("10\n"), None); // half a read is skipped, as the Python's except/continue
        card(&r, "card1", Some("1073741824\n"), Some("4294967296\n"));
        card(&r, "card2", Some("5\n"), Some("6\n"));
        fs::create_dir_all(r.join("card1-DP-1")).unwrap(); // connectors are not cards
        let g = gtt_read_at(&r).unwrap();
        assert_eq!(g.card, "card1");
        assert_eq!(g.free(), 3 << 30);
    }

    #[test]
    fn no_sysfs_is_none_not_zero() {
        let r = fixture("none");
        assert_eq!(gtt_read_at(&r), None);
        assert_eq!(gtt_read_at(&r.join("missing")), None);
        let b = budget_with(None, None, 8.0);
        assert_eq!(b.limit_gib, None);
        assert!(b.limit_from.is_empty());
    }

    #[test]
    fn meminfo_parses_available() {
        let r = fixture("meminfo");
        let p = r.join("meminfo");
        fs::write(&p, "MemTotal:       131072000 kB\nMemFree:  1 kB\nMemAvailable:    3145728 kB\n").unwrap();
        assert_eq!(mem_available_at(&p), Some(3145728 * 1024));
    }

    #[test]
    fn mem_guard_takes_the_smaller_and_refuses_under_floor() {
        let g = 1u64 << 30;
        assert_eq!(mem_guard_with("forward", 8.0, Some(20 * g), Some(10 * g)), Ok(Some(10 * g)));
        let e = mem_guard_with("backward", 8.0, Some(20 * g), Some(7 * g)).unwrap_err();
        assert_eq!(e.to_string(), "backward: 7.0 GiB free, under the floor 8 GiB");
        assert_eq!(mem_guard_with("x", 0.0, Some(1), Some(1)), Ok(None));
        assert_eq!(mem_guard_with("x", 8.0, None, None), Ok(None));
        assert!(mem_guard_with("x", f64::NAN, Some(1), Some(1)).is_err(), "a NaN floor is refused, never a pass");
    }

    #[test]
    fn margin_refuses_negative_and_nan() {
        assert_eq!(parse_margin("8"), Ok(8.0));
        assert_eq!(parse_margin("0"), Ok(0.0));
        for bad in ["-1", "NaN", "nan", "inf", "-0.5", "eight", ""] {
            assert!(parse_margin(bad).is_err(), "{bad} must be refused");
        }
        assert!(budget(-1.0).is_err());
        assert!(budget(f64::NAN).is_err());
    }

    #[test]
    fn limit_reads_mem_available() {
        let g = 1u64 << 30;
        // MemAvailable under the GTT free: LIMIT is the smaller, less the margin
        let b = budget_with(Some(GttRead { card: "card0".into(), used: 70 * g, total: 124 * g }), Some(30 * g), 8.0);
        assert_eq!(b.limit_gib, Some(22.0));
        assert_eq!(b.limit_from, vec!["gtt_free", "mem_available"]);
        // no GTT pool (a host without amdgpu): LIMIT still reads MemAvailable
        let b = budget_with(None, Some(40 * g), 8.0);
        assert_eq!(b.limit_gib, Some(32.0));
        assert_eq!(b.limit_from, vec!["mem_available"]);
        // under the margin: zero, never negative
        assert_eq!(budget_with(None, Some(2 * g), 8.0).limit_gib, Some(0.0));
    }

    #[test]
    fn budget_limit_is_free_less_margin() {
        let g = 1u64 << 30;
        let b = budget_with(Some(GttRead { card: "card0".into(), used: 70 * g, total: 124 * g }), Some(40 * g), 8.0);
        assert_eq!(b.gtt_free_gib, Some(54.0));
        assert_eq!(b.limit_gib, Some(32.0), "MemAvailable (40) is under GTT free (54): LIMIT reads it");
        assert_eq!(b.mem_available_gib, Some(40.0));
    }

    #[test]
    fn peak_samples_the_highest_use() {
        let r = fixture("peak");
        card(&r, "card0", Some("100"), Some("1000"));
        let mut p = GttPeak::start_at(&r, Duration::from_millis(10));
        std::thread::sleep(Duration::from_millis(60));
        fs::write(r.join("card0/device/mem_info_gtt_used"), "900").unwrap();
        std::thread::sleep(Duration::from_millis(60));
        fs::write(r.join("card0/device/mem_info_gtt_used"), "200").unwrap();
        std::thread::sleep(Duration::from_millis(60));
        p.stop();
        assert_eq!(p.peak_bytes(), 900);
        let none = GttPeak::start_at(&r.join("missing"), Duration::from_millis(10));
        assert_eq!(none.gib(), None);
    }
}
