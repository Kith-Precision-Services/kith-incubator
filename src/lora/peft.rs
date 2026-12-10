//! PEFT safetensors IO, §4d: the adapter in PEFT's layout on its TML names, exactly as the Python door writes it, so a Rust
//! checkpoint loads in the Python door and the reverse. Keys: base_model.model.<name>.lora_A.weight [r, in] and
//! .lora_B.weight [out, r], F32; adapter_config.json as json.dumps(indent=1) + "\n".
//! Python today: the Python reference (the hf branch) and the Python reference (what
//! the Mini branch calls: the same layout plus layers_to_transform). STATE.json and the optimiser are the keep's (§4d).
//! A module written at a rank other than `r` is named in `rank_pattern` (PEFT's own per-module rank, by its full module
//! name); none is written when it is empty. A step adapter's claimed module names its keep mask by sha in
//! `incubator_masks` (`round::sit_c1::write_masked_peft`).

use super::{io_err, LoraError, LoraLinear, Mat, Result};
use half::{bf16, f16};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const PREFIX: &str = "base_model.model.";
pub const MODEL_FILE: &str = "adapter_model.safetensors";
pub const CONFIG_FILE: &str = "adapter_config.json";
/// its base, as the Python reference names it
pub const MINI_BASE: &str = "thinkingmachines/Inkling-2-Mini@c9d028302cd0f035fdf8e7e91f089a4ce94d2195";

/// adapter_config.json, its fields in the order the Python writes them
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeftConfig {
    pub peft_type: String,
    pub task_type: String,
    pub r: usize,
    pub lora_alpha: u32,
    pub lora_dropout: f64,
    pub bias: String,
    pub fan_in_fan_out: bool,
    pub target_modules: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers_to_transform: Option<Vec<usize>>,
    pub base_model_name_or_path: String,
    /// a module's rank where it is not `r`, by its module name (PEFT's rank_pattern); omitted when empty
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rank_pattern: BTreeMap<String, usize>,
    /// a module an earlier teaching claims: the sha256 that names its keep mask (`round::sit_c1::keep_mask_sha`); the
    /// pair beside it is the raw trained pair, worn only through that mask; omitted when empty
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub incubator_masks: BTreeMap<String, String>,
}

impl PeftConfig {
    pub fn lora(r: usize, alpha: u32, target_modules: Vec<String>, layers: Option<Vec<usize>>, base: &str) -> Self {
        PeftConfig {
            peft_type: "LORA".into(),
            task_type: "CAUSAL_LM".into(),
            r,
            lora_alpha: alpha,
            lora_dropout: 0.0,
            bias: "none".into(),
            fan_in_fan_out: false,
            target_modules,
            layers_to_transform: layers,
            base_model_name_or_path: base.into(),
            rank_pattern: BTreeMap::new(),
            incubator_masks: BTreeMap::new(),
        }
    }

    /// the rank `module` is written at: its rank_pattern entry, else `r`
    pub fn rank_of(&self, module: &str) -> usize {
        self.rank_pattern.get(module).copied().unwrap_or(self.r)
    }

    /// json.dumps(cfg, indent=1) + "\n"
    pub fn to_json(&self) -> Result<String> {
        let mut buf = Vec::new();
        let fmt = serde_json::ser::PrettyFormatter::with_indent(b" ");
        let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
        self.serialize(&mut ser).map_err(|e| LoraError::Json(e.to_string()))?;
        buf.push(b'\n');
        String::from_utf8(buf).map_err(|e| LoraError::Json(e.to_string()))
    }
}

/// An adapter as PEFT holds it: per module (TML name, no prefix) its A [r, in] and B [out, r].
#[derive(Clone, Debug, PartialEq)]
pub struct PeftAdapter {
    pub config: PeftConfig,
    pub modules: BTreeMap<String, (Mat, Mat)>,
}

impl PeftAdapter {
    /// An adapter from LoRALinears' factors, as they are held.
    ///
    /// OWED to the PEFT/serve package: a MaskedLora's factors (`MaskedLora::lora`, written by `write_factors` and
    /// `sgd_step`) are raw and unmasked, so exporting them here writes the unmasked s B A, base-claim's claimed
    /// coordinates included. The serve export must carry the masked delta, or the mask beside the factors, before an
    /// Incubator adapter is written for a seat.
    pub fn from_linears(config: PeftConfig, linears: &[&LoraLinear]) -> Result<Self> {
        let mut modules = BTreeMap::new();
        for l in linears {
            if l.r != config.rank_of(&l.name) {
                return Err(LoraError::Spec(format!("{} has r {} but the config says {}", l.name, l.r, config.rank_of(&l.name))));
            }
            if modules.insert(l.name.clone(), (l.a.clone(), l.b.clone())).is_some() {
                return Err(LoraError::Refused(format!("{} is named twice", l.name)));
            }
        }
        let ad = PeftAdapter { config, modules };
        ad.check_names()?;
        Ok(ad)
    }

    /// Every module name agrees with the config, or the adapter is refused (never a module skipped):
    ///   - each name's leaf (after its last '.') is in target_modules, and every target_modules leaf is worn;
    ///   - with layers_to_transform, each name's layer (after `layers.`) is in it, and every listed layer is worn;
    ///   - on its base (MINI_BASE) each name is its TML name, read through the one HF/TML table (targets::NAME_TABLE),
    ///     exactly as the Python reference writes it.
    pub fn check_names(&self) -> Result<()> {
        let c = &self.config;
        if self.modules.is_empty() {
            return Err(LoraError::Refused("an adapter of no module".into()));
        }
        if let Some((n, k)) = c.rank_pattern.iter().find(|(n, k)| **k == 0 || !self.modules.contains_key(*n)) {
            return Err(LoraError::Refused(format!("rank_pattern names {n} at rank {k}: not a module of this adapter at a rank")));
        }
        let mut leaves = std::collections::BTreeSet::new();
        let mut layers = std::collections::BTreeSet::new();
        for n in self.modules.keys() {
            let leaf = n.rsplit('.').next().unwrap_or("");
            if !c.target_modules.iter().any(|t| t == leaf) {
                return Err(LoraError::Refused(format!("{n}: leaf {leaf:?} is not in target_modules {:?}", c.target_modules)));
            }
            leaves.insert(leaf.to_string());
            if let Some(ls) = &c.layers_to_transform {
                let layer = n
                    .split_once("layers.")
                    .and_then(|(_, r)| r.split('.').next())
                    .and_then(|l| l.parse::<usize>().ok())
                    .ok_or_else(|| LoraError::Refused(format!("{n}: no layer index, under layers_to_transform {ls:?}")))?;
                if !ls.contains(&layer) {
                    return Err(LoraError::Refused(format!("{n}: layer {layer} is not in layers_to_transform {ls:?}")));
                }
                layers.insert(layer);
            }
            if c.base_model_name_or_path == MINI_BASE {
                let tml = super::targets::canonical_tml(n)?;
                if &tml != n {
                    return Err(LoraError::Refused(format!("{n}: its adapters are written on its TML names ({tml})")));
                }
            }
        }
        let want: std::collections::BTreeSet<String> = c.target_modules.iter().cloned().collect();
        if leaves != want {
            return Err(LoraError::Refused(format!("target_modules {want:?}, the adapter wears {leaves:?}")));
        }
        if let Some(ls) = &c.layers_to_transform {
            let want: std::collections::BTreeSet<usize> = ls.iter().copied().collect();
            if layers != want {
                return Err(LoraError::Refused(format!("layers_to_transform {want:?}, the adapter wears {layers:?}")));
            }
        }
        Ok(())
    }

    /// The modules worn as LoRALinear at the config's alpha
    pub fn to_linears(&self) -> Result<Vec<LoraLinear>> {
        self.modules
            .iter()
            .map(|(n, (a, b))| LoraLinear::from_factors(n.clone(), a.clone(), b.clone(), self.config.lora_alpha as f32))
            .collect()
    }

    /// alpha / r: the scale the adapter is worn at
    pub fn scale(&self) -> f32 {
        self.config.lora_alpha as f32 / self.config.r as f32
    }

    /// alpha / the module's own rank: the scale `module` is worn at
    pub fn scale_of(&self, module: &str) -> f32 {
        self.config.lora_alpha as f32 / self.config.rank_of(module) as f32
    }

    pub fn read(dir: &Path) -> Result<Self> {
        let cp = dir.join(CONFIG_FILE);
        let text = std::fs::read_to_string(&cp).map_err(io_err(&cp))?;
        let config: PeftConfig = serde_json::from_str(&text).map_err(|e| LoraError::Json(format!("{}: {e}", cp.display())))?;
        if config.r == 0 {
            return Err(LoraError::Refused(format!("{}: r = 0 (alpha / r has no scale)", cp.display())));
        }
        let tensors = read_safetensors_f32(&dir.join(MODEL_FILE))?;
        let mut a_of = BTreeMap::new();
        let mut b_of = BTreeMap::new();
        for (k, m) in tensors {
            let name = k.strip_prefix(PREFIX).ok_or_else(|| LoraError::Spec(format!("key without {PREFIX}: {k}")))?;
            if let Some(n) = name.strip_suffix(".lora_A.weight") {
                a_of.insert(n.to_string(), m);
            } else if let Some(n) = name.strip_suffix(".lora_B.weight") {
                b_of.insert(n.to_string(), m);
            } else {
                return Err(LoraError::Spec(format!("not a LoRA key: {k}")));
            }
        }
        let mut modules = BTreeMap::new();
        for (n, a) in a_of {
            let b = b_of.remove(&n).ok_or_else(|| LoraError::Spec(format!("{n} has lora_A and no lora_B")))?;
            let r = config.rank_of(&n);
            if a.rows != r || b.cols != r {
                return Err(LoraError::Shape(format!("{n}: A {:?} B {:?} at r {r}", (a.rows, a.cols), (b.rows, b.cols))));
            }
            modules.insert(n, (a, b));
        }
        if let Some(n) = b_of.keys().next() {
            return Err(LoraError::Spec(format!("{n} has lora_B and no lora_A")));
        }
        let ad = PeftAdapter { config, modules };
        ad.check_names().map_err(|e| LoraError::Refused(format!("{}: {e}", dir.display())))?;
        Ok(ad)
    }

    /// adapter_model.safetensors (F32) and adapter_config.json; the directory is made if absent. Names are checked
    /// against the config first: a mismatch writes nothing.
    pub fn write(&self, dir: &Path) -> Result<()> {
        self.check_names()?;
        std::fs::create_dir_all(dir).map_err(io_err(dir))?;
        let mut t: BTreeMap<String, &Mat> = BTreeMap::new();
        for (n, (a, b)) in &self.modules {
            t.insert(format!("{PREFIX}{n}.lora_A.weight"), a);
            t.insert(format!("{PREFIX}{n}.lora_B.weight"), b);
        }
        write_safetensors(&dir.join(MODEL_FILE), &t)?;
        let cp = dir.join(CONFIG_FILE);
        std::fs::write(&cp, self.config.to_json()?).map_err(io_err(&cp))
    }
}

/// Every 2-D (or 1-D, as one row) tensor of a safetensors file as F32: F32, BF16, F16 and U8 are read.
pub fn read_safetensors(path: &Path) -> Result<BTreeMap<String, Mat>> {
    read_tensors(path, false)
}

/// An adapter's factors as written: every tensor F32 or the file is refused, naming the tensor and its dtype. A BF16, F16
/// or U8 lora_A / lora_B is not the door's checkpoint (write_ckpt saves F32), and a cast would hide that.
pub fn read_safetensors_f32(path: &Path) -> Result<BTreeMap<String, Mat>> {
    read_tensors(path, true)
}

fn read_tensors(path: &Path, f32_only: bool) -> Result<BTreeMap<String, Mat>> {
    let bytes = std::fs::read(path).map_err(io_err(path))?;
    let st = SafeTensors::deserialize(&bytes).map_err(|e| LoraError::Safetensors(format!("{}: {e}", path.display())))?;
    let mut out = BTreeMap::new();
    for (name, view) in st.tensors() {
        let (rows, cols) = match view.shape() {
            [r, c] => (*r, *c),
            [c] => (1, *c),
            s => return Err(LoraError::Shape(format!("{name}: shape {s:?} is not 1-D or 2-D"))),
        };
        let d = view.data();
        if f32_only && view.dtype() != StDtype::F32 {
            return Err(LoraError::Refused(format!(
                "{}: {name} is {:?}; an adapter's factors are read only as F32, never cast",
                path.display(),
                view.dtype()
            )));
        }
        let data: Vec<f32> = match view.dtype() {
            StDtype::F32 => d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            StDtype::BF16 => d.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            StDtype::F16 => d.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            StDtype::U8 => d.iter().map(|v| *v as f32).collect(),
            other => return Err(LoraError::Safetensors(format!("{name}: dtype {other:?} not read"))),
        };
        out.insert(name.to_string(), Mat::from_vec(rows, cols, data)?);
    }
    Ok(out)
}

/// F32 tensors, no metadata, as safetensors.torch.save_file writes them
pub fn write_safetensors(path: &Path, tensors: &BTreeMap<String, &Mat>) -> Result<()> {
    let bytes: BTreeMap<&String, Vec<u8>> =
        tensors.iter().map(|(k, m)| (k, m.data.iter().flat_map(|v| v.to_le_bytes()).collect())).collect();
    let mut views = Vec::new();
    for (k, m) in tensors {
        let v = TensorView::new(StDtype::F32, vec![m.rows, m.cols], &bytes[k])
            .map_err(|e| LoraError::Safetensors(format!("{k}: {e}")))?;
        views.push((k.clone(), v));
    }
    let buf = safetensors::serialize(views, None).map_err(|e| LoraError::Safetensors(e.to_string()))?;
    std::fs::write(path, buf).map_err(io_err(path))
}
