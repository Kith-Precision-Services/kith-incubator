//! The expert cache: its own loaded bytes, written once to a file each, proven equal before they are worn, memory-mapped.
//!
//! The cache is the answer's floor: each expert tensor as
//! its loader made it (BF16, dequantized on load) lives in its own file under the cache directory with a manifest beside
//! them. An existing cache is read against its loaded bytes before it is used, so what it wears is always its own. The
//! mapping is of clean pages: the kernel may drop them under pressure and read them again from NVMe, never to swap.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use super::SlideError;

/// its fused experts' parameter names (the 3-D tensors in each layer)
pub const EXPERT_NAMES: [&str; 2] = ["gate_up_proj", "down_proj"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    F32,
    Bf16,
    F16,
}

impl Dtype {
    pub fn size(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::Bf16 | Dtype::F16 => 2,
        }
    }
}

/// One tensor as its loader made it, bytes in the order they sit in model weights.
pub struct LoadedTensor {
    pub module: String,
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    pub bytes: Vec<u8>,
}

impl LoadedTensor {
    fn key(&self) -> String {
        format!("{}.{}", self.module, self.name)
    }
}

/// a tensor is one of its experts when its name is one of `EXPERT_NAMES` and it is 3-D
pub fn is_expert(name: &str, shape: &[usize]) -> bool {
    shape.len() == 3 && EXPERT_NAMES.contains(&name)
}

/// its expert tensors out of everything model weights loaded; none found is a refusal, never an empty slide
pub fn select_experts(all: impl IntoIterator<Item = LoadedTensor>) -> Result<Vec<LoadedTensor>, SlideError> {
    let out: Vec<LoadedTensor> = all.into_iter().filter(|t| is_expert(&t.name, &t.shape)).collect();
    if out.is_empty() {
        return Err(SlideError::NoExperts(EXPERT_NAMES.join(", ")));
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Record {
    shape: Vec<usize>,
    dtype: Dtype,
    bytes: u64,
}

/// One cached tensor, mapped. Cloning shares the map.
#[derive(Clone)]
pub struct MappedTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    pub map: Arc<Mmap>,
}

impl MappedTensor {
    pub fn bytes(&self) -> &[u8] {
        &self.map
    }
}

/// One expert module (a layer's gate_up_proj and down_proj): the unit a call brings and frees.
pub struct ModuleMaps {
    pub name: String,
    /// the layer number parsed from the name (`layers.<N>.`): the module index is this, never the order of arrival
    pub layer: usize,
    /// in `EXPERT_NAMES` order, both present: a half module is refused
    pub tensors: Vec<MappedTensor>,
}

impl ModuleMaps {
    pub fn bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.map.len() as u64).sum()
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct BuildReport {
    pub modules: usize,
    pub tensors: usize,
    pub gib: f64,
    pub wrote: usize,
    pub proven: usize,
    pub s: f64,
    pub dir: String,
}

pub struct ExpertCache {
    pub dir: PathBuf,
    pub modules: Vec<ModuleMaps>,
}

/// The layer number in a module name: the number after its `layers` segment (`layers.10.experts`,
/// `model.layers.10.mlp.experts`). A name without one cannot be placed and is refused by the cache.
pub fn layer_of(module: &str) -> Option<usize> {
    let parts: Vec<&str> = module.split('.').collect();
    parts.windows(2).find(|w| w[0] == "layers").and_then(|w| {
        let n = w[1];
        // digits only, no sign and no leading zero ("01" is not a layer the loader writes)
        if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) || (n.len() > 1 && n.starts_with('0')) {
            return None;
        }
        n.parse().ok()
    })
}

/// The modules keyed by layer number: each whole (every one of `EXPERT_NAMES`, nothing else), one per layer, the layers
/// 0..n with none missing. Sorted by number, so `layers.10` lands at index 10 whatever order the loader handed them in.
fn by_layer(modules: Vec<ModuleMaps>) -> Result<Vec<ModuleMaps>, SlideError> {
    let mut keyed: BTreeMap<usize, ModuleMaps> = BTreeMap::new();
    for mut m in modules {
        let mut whole = Vec::with_capacity(EXPERT_NAMES.len());
        for want in EXPERT_NAMES {
            match m.tensors.iter().position(|t| t.name == want) {
                Some(i) => whole.push(m.tensors.swap_remove(i)),
                None => return Err(SlideError::HalfModule(m.name.clone(), want.to_string())),
            }
        }
        m.tensors = whole;
        if let Some(prev) = keyed.insert(m.layer, m) {
            return Err(SlideError::BadName(format!("{} and another module both claim layer {}", prev.name, prev.layer)));
        }
    }
    for (i, (&l, m)) in keyed.iter().enumerate() {
        if l != i {
            return Err(SlideError::BadName(format!("layer {i} has no expert module (the next is {} at layer {l})", m.name)));
        }
    }
    Ok(keyed.into_values().collect())
}

fn file_for(dir: &Path, module: &str, name: &str) -> PathBuf {
    dir.join(format!("{module}.{name}.bin"))
}

fn plain(s: &str) -> bool {
    !s.is_empty() && !s.contains(['/', '\\', '\0'])
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), SlideError> {
    let tmp = path.with_extension("tmp");
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.flush()?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    if let Some(parent) = path.parent() {
        if let Ok(d) = File::open(parent) {
            let _ = d.sync_all();
        }
    }
    Ok(())
}

fn map_file(path: &Path, want: u64) -> Result<Mmap, SlideError> {
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    if len != want {
        return Err(SlideError::CacheMismatch(format!("{}: {len} bytes on disk, {want} wanted", path.display())));
    }
    // SAFETY: the cache files are ours, written whole and renamed in; nothing truncates a file while it is mapped
    // (a rewrite goes to a tmp file and a rename, which leaves the old inode and its map intact).
    Ok(unsafe { Mmap::map(&f)? })
}

impl ExpertCache {
    /// The cache written or proven. `loaded` is consumed tensor by tensor: each is compared with its mapped file, and its
    /// own bytes are freed the moment it is proven, so its loaded copy never sits beside the cache.
    pub fn build(dir: &Path, loaded: impl IntoIterator<Item = LoadedTensor>) -> Result<(ExpertCache, BuildReport), SlideError> {
        fs::create_dir_all(dir)?;
        let man_p = dir.join("manifest.json");
        let mut man: BTreeMap<String, Record> = match fs::read(&man_p) {
            Ok(b) => serde_json::from_slice(&b).unwrap_or_default(),
            Err(_) => BTreeMap::new(),
        };
        let t0 = Instant::now();
        let (mut wrote, mut proven, mut tensors, mut total) = (0usize, 0usize, 0usize, 0u64);
        let mut modules: Vec<ModuleMaps> = Vec::new();
        let mut seen = std::collections::HashSet::new();

        for t in loaded {
            if !plain(&t.module) || !plain(&t.name) {
                return Err(SlideError::BadName(t.key()));
            }
            if !EXPERT_NAMES.contains(&t.name.as_str()) {
                return Err(SlideError::BadName(format!("{}: not one of its experts ({})", t.key(), EXPERT_NAMES.join(", "))));
            }
            let Some(layer) = layer_of(&t.module) else {
                return Err(SlideError::BadName(format!("{}: no layer number (layers.<N>) in the module name", t.key())));
            };
            let want: u64 = t.shape.iter().map(|&s| s as u64).product::<u64>() * t.dtype.size() as u64;
            if want == 0 || want != t.bytes.len() as u64 {
                return Err(SlideError::BadTensor(format!("{}: shape {:?} {:?} is {want} bytes, {} given", t.key(), t.shape, t.dtype, t.bytes.len())));
            }
            let key = t.key();
            if !seen.insert(key.clone()) {
                return Err(SlideError::BadName(format!("{key} given twice")));
            }
            let path = file_for(dir, &t.module, &t.name);
            let rec = Record { shape: t.shape.clone(), dtype: t.dtype, bytes: want };

            let mut mm: Option<Mmap> = None;
            if man.get(&key) == Some(&rec) && path.exists() {
                if let Ok(m) = map_file(&path, want) {
                    if m[..] == t.bytes[..] {
                        proven += 1;
                        mm = Some(m);
                    }
                }
            }
            let mm = match mm {
                Some(m) => m,
                None => {
                    write_atomic(&path, &t.bytes)?;
                    man.insert(key.clone(), rec);
                    wrote += 1;
                    let m = map_file(&path, want)?;
                    if m[..] != t.bytes[..] {
                        return Err(SlideError::CacheMismatch(format!("{key}: the cache does not read back as its loaded bytes")));
                    }
                    m
                }
            };
            total += want;
            tensors += 1;
            let mapped = MappedTensor { name: t.name.clone(), shape: t.shape.clone(), dtype: t.dtype, map: Arc::new(mm) };
            match modules.iter_mut().find(|m| m.name == t.module) {
                Some(m) => m.tensors.push(mapped),
                None => modules.push(ModuleMaps { name: t.module.clone(), layer, tensors: vec![mapped] }),
            }
            // `t` drops here: its loaded copy of this tensor is gone, the map is what it wears
        }
        if modules.is_empty() {
            return Err(SlideError::NoExperts(EXPERT_NAMES.join(", ")));
        }
        let modules = by_layer(modules)?;
        write_atomic(&man_p, serde_json::to_string_pretty(&man).map_err(|e| SlideError::Io(e.into()))?.as_bytes())?;
        let rep = BuildReport {
            modules: modules.len(),
            tensors,
            gib: (total as f64 / (1u64 << 30) as f64 * 100.0).round() / 100.0,
            wrote,
            proven,
            s: (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            dir: dir.display().to_string(),
        };
        Ok((ExpertCache { dir: dir.to_path_buf(), modules }, rep))
    }
}
