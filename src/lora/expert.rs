//! The expert LoRA, R5 C3 and ruled (f): "o_proj first, experts by witness". A pair (A_e, B_e) on gate_up[e] and on
//! down[e] for each expert its own domains light, read from it and handed in as a witness JSON. It is built, and it wears
//! only by witness: with no witness, an empty one, or one that does not say where it was read from, it refuses. It is OFF
//! by default: each form's `wear` is its only door, and it opens only on a witness of its own domains lighting in the
//! experts, read from it and checked against the worn weight manifest (model_forms.json, as the Python reference reads it). Both forms
//! are built only from a `CheckedWitness`, which only that check makes, so no caller can skip it. No default, env door,
//! sit-config field or target word wears it.
//!
//! RULING OWED §6.5 (architecture spec §6 item 5, "C3's FORM"): the form and the rank are design's to rule. Until then, two
//! forms stand here, both witness-gated and neither deleted: `ExpertLoraSet` is a pair (A_e, B_e) per lit expert;
//! `SharedAExpertLora` is the recommended form, one shared A per fused tensor and a B_e per lit expert, at the golden shape
//! (r8, alpha 16). That pair is `EXPERT_R` / `EXPERT_ALPHA`, defined once below and fixed at construction (private, no
//! setter); nothing here takes another rank, so the ruling moves two constants.
//!
//! The shared-A form stores bf16 and computes in F32 until a read of VK_KHR_shader_bfloat16 on gpu-host (not yet read: the
//! no-bfloat16 claim is the spec's input). Bare = scale 0.
//! It is OFF by default (`Default` wears nothing) and turns on only through `SharedAExpertLora::wear`, which takes P7's
//! witness read from it and checked against the worn weight manifest: never a field in a sit config, never an env flag, never a
//! target word (`parse_targets` refuses them). Off, bare, or on a row whose expert it did not light, `apply_routed` hands
//! the base output back untouched, bit for bit, so the model forward is the forward without it (`expert_off_is_unchanged`).
//!
//! Its fused experts per layer (the Python reference): gate_up [128, 2304, 2304] and down [128, 2304, 1152],
//! read here as [E, out, in] (down maps its 1152-wide expert hidden back to 2304). Python has no C3 (reference spec:
//! "C3's fused-expert LoRA does not exist"), so the module names below are Incubator's own:
//! model.llm.layers.<l>.mlp.experts.<e>.gate_up / .down.
//!
//! The witness (kind incubator.expert-witness.v1):
//!   {"kind": "incubator.expert-witness.v1", "read_from": "<the read of its that lit them>", "body": "loop_moe-v1-bf16",
//!    "layers": {"20": [3, 17], "21": [5]}}

use super::{io_err, LoraError, LoraLinear, Mat, Result};
use half::bf16;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const WITNESS_KIND: &str = "incubator.expert-witness.v1";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExpertWitness {
    pub kind: String,
    /// where its lit experts were read: the board, the routing read, its file
    pub read_from: String,
    /// the weight manifest read (model_forms.json)
    pub body: String,
    /// layer -> the experts lit in it
    pub layers: BTreeMap<String, Vec<usize>>,
}

/// Its experts' shapes: count, and (out, in) of gate_up[e] and down[e]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertShape {
    pub n_layers: usize,
    pub n_experts: usize,
    pub gate_up: (usize, usize),
    pub down: (usize, usize),
}

impl ExpertShape {
    /// Loop-MoE Mini: 24 layers, 128 routed experts, gate_up [2304, 2304], down [2304, 1152]
    pub const MINI: ExpertShape = ExpertShape {
        n_layers: 24,
        n_experts: 128,
        gate_up: (2304, 2304),
        down: (2304, 1152),
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExpertProj {
    GateUp,
    Down,
}

impl ExpertWitness {
    /// The witness, read from it: absent (no path, no file), unread (no read_from), or empty is refused.
    pub fn read(path: Option<&Path>) -> Result<Self> {
        let path = path.ok_or_else(|| {
            LoraError::Refused(
                "expert LoRA without a witness (ruled (f): experts by witness)".into(),
            )
        })?;
        if !path.is_file() {
            return Err(LoraError::Refused(format!(
                "expert LoRA: no witness at {}",
                path.display()
            )));
        }
        let text = std::fs::read_to_string(path).map_err(io_err(path))?;
        let w: ExpertWitness = serde_json::from_str(&text)
            .map_err(|e| LoraError::Refused(format!("witness {}: {e}", path.display())))?;
        Ok(w)
    }

    /// (layer, expert) pairs it lights, checked against its shape
    pub fn lit(&self, shape: &ExpertShape) -> Result<Vec<(usize, usize)>> {
        if self.kind != WITNESS_KIND {
            return Err(LoraError::Refused(format!(
                "witness kind {:?}, not {WITNESS_KIND}",
                self.kind
            )));
        }
        if self.read_from.trim().is_empty() {
            return Err(LoraError::Refused(
                "witness does not say where it was read from it".into(),
            ));
        }
        let mut out = Vec::new();
        for (l, es) in &self.layers {
            // a layer key is its canonical decimal: "+20" and "020" parse to 20 but are not the witness's word for it, so
            // they are refused rather than read as 20
            let l: usize = l
                .parse()
                .ok()
                .filter(|n: &usize| n.to_string() == *l)
                .ok_or_else(|| {
                    LoraError::Refused(format!("witness layer {l:?} is not a plain layer number"))
                })?;
            if l >= shape.n_layers {
                return Err(LoraError::Refused(format!(
                    "witness layer {l} past its {} layers",
                    shape.n_layers
                )));
            }
            for e in es {
                if *e >= shape.n_experts {
                    return Err(LoraError::Refused(format!(
                        "witness expert {e} past its {} experts",
                        shape.n_experts
                    )));
                }
                out.push((l, *e));
            }
        }
        out.sort_unstable();
        out.dedup();
        if out.is_empty() {
            return Err(LoraError::Refused("witness lights no expert".into()));
        }
        Ok(out)
    }

    /// The witness is read against the body the trainer wears, as the Python reference names it: the witness's `body` must be
    /// the worn form, the form must stand in model_forms.json with its body shards named by sha256, and a release form
    /// may hold no lab_only sha (skill trainer 2c). Returns the shards, to prove on the box (`FormBody::verify`).
    pub fn check_body(&self, forms_json: &Path, worn_form: &str) -> Result<FormBody> {
        if self.body != worn_form {
            return Err(LoraError::Refused(format!(
                "witness read on {:?}, the trainer wears {worn_form:?}",
                self.body
            )));
        }
        let text = std::fs::read_to_string(forms_json).map_err(io_err(forms_json))?;
        let reg: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| LoraError::Refused(format!("{}: {e}", forms_json.display())))?;
        let form = reg["forms"].get(worn_form).ok_or_else(|| {
            LoraError::Refused(format!(
                "{worn_form} is not a form in {}",
                forms_json.display()
            ))
        })?;
        let shards: Vec<(String, String)> = form["body"]["shards"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|s| {
                        (
                            s["file"].as_str().unwrap_or("").to_string(),
                            s["sha256"].as_str().unwrap_or("").to_string(),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let hex64 = |s: &str| s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit());
        if shards.is_empty() || shards.iter().any(|(f, s)| f.is_empty() || !hex64(s)) {
            return Err(LoraError::Refused(format!(
                "{worn_form}: its body shards are not each named by file and sha256"
            )));
        }
        let release = form["tags"]
            .as_array()
            .is_some_and(|t| t.iter().any(|x| x == "release"));
        if release {
            let mut lab = Vec::new();
            collect_shas(&reg["lab_only"], &mut lab);
            if let Some((f, _)) = shards.iter().find(|(_, s)| lab.contains(s)) {
                return Err(LoraError::Refused(format!(
                    "RELEASE refused: {worn_form}'s {f} is lab_only"
                )));
            }
        }
        Ok(FormBody {
            form: worn_form.to_string(),
            shards,
        })
    }
}

fn collect_shas(v: &serde_json::Value, out: &mut Vec<String>) {
    match v {
        serde_json::Value::String(s)
            if s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit()) =>
        {
            out.push(s.clone())
        }
        serde_json::Value::Array(a) => a.iter().for_each(|x| collect_shas(x, out)),
        serde_json::Value::Object(o) => o.values().for_each(|x| collect_shas(x, out)),
        _ => {}
    }
}


/// A weight manifest's body as the registry names it: (file, sha256) per shard.
#[derive(Clone, Debug, PartialEq)]
pub struct FormBody {
    pub form: String,
    pub shards: Vec<(String, String)>,
}

impl FormBody {
    /// Prove the body on disk is the form's, shard by shard (run on the box that holds it; never on a live seat's files
    /// while it serves). A missing shard or another sha is refused.
    pub fn verify(&self, dir: &Path) -> Result<()> {
        use sha2::{Digest, Sha256};
        use std::io::Read;
        for (f, want) in &self.shards {
            let p = dir.join(f);
            let mut file = std::fs::File::open(&p).map_err(io_err(&p))?;
            let mut h = Sha256::new();
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = file.read(&mut buf).map_err(io_err(&p))?;
                if n == 0 {
                    break;
                }
                h.update(&buf[..n]);
            }
            let got: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
            if &got != want {
                return Err(LoraError::Refused(format!(
                    "{}: {} is {got}, the form names {want}",
                    self.form,
                    p.display()
                )));
            }
        }
        Ok(())
    }
}

/// A witness read from it, lighting at least one expert in its shape, and checked against the worn weight manifest: the only
/// thing either expert form is built from. Its fields are private and `CheckedWitness::check` is its only maker, so a
/// build cannot skip the body check.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckedWitness {
    witness: ExpertWitness,
    shape: ExpertShape,
    lit: Vec<(usize, usize)>,
    body: FormBody,
}

impl CheckedWitness {
    /// Read the witness at `path`, light it against its shape (none, an empty, an unread or an out-of-shape one refuses),
    /// and check it against the worn weight manifest.
    pub(crate) fn check(
        path: Option<&Path>,
        forms_json: &Path,
        worn_form: &str,
        shape: ExpertShape,
    ) -> Result<Self> {
        let witness = ExpertWitness::read(path)?;
        let lit = witness.lit(&shape)?;
        let body = witness.check_body(forms_json, worn_form)?;
        Ok(CheckedWitness {
            witness,
            shape,
            lit,
            body,
        })
    }

    pub fn witness(&self) -> &ExpertWitness {
        &self.witness
    }

    pub fn shape(&self) -> &ExpertShape {
        &self.shape
    }

    /// (layer, expert) pairs lit, sorted, never empty
    pub fn lit(&self) -> &[(usize, usize)] {
        &self.lit
    }

    /// the worn form's shards, to prove on the box (`FormBody::verify`)
    pub fn body(&self) -> &FormBody {
        &self.body
    }
}

/// The expert adapters worn by witness: per lit (layer, expert), gate_up and down LoRALinear, each a first sit (B = 0).
/// Fields private: the lit set is the witness's, never widened after `wear`.
#[derive(Clone, Debug)]
pub struct ExpertLoraSet {
    witness: CheckedWitness,
    adapters: BTreeMap<(usize, usize), (LoraLinear, LoraLinear)>,
}

impl ExpertProj {
    /// the tensor's name leaf on Incubator's expert module names
    pub fn leaf(self) -> &'static str {
        match self {
            ExpertProj::GateUp => "gate_up",
            ExpertProj::Down => "down",
        }
    }
}

pub fn expert_name(layer: usize, e: usize, p: ExpertProj) -> String {
    format!("model.llm.layers.{layer}.mlp.experts.{e}.{}", p.leaf())
}

impl ExpertLoraSet {
    /// Wear the expert LoRA by its witness, read against the worn weight manifest; with no witness, or one read on another
    /// body, refuse. The rank and alpha are the one pair the shared-A form is built at (`EXPERT_R`, `EXPERT_ALPHA`, ruling
    /// owed 6.5): a different `r` or `alpha` is refused, so the two forms never wear different adapters.
    pub fn wear(
        witness: Option<&Path>,
        forms_json: &Path,
        worn_form: &str,
        shape: ExpertShape,
        r: usize,
        alpha: f32,
        seed: u64,
    ) -> Result<Self> {
        if r != EXPERT_R || alpha.to_bits() != EXPERT_ALPHA.to_bits() {
            return Err(LoraError::Refused(format!(
                "expert LoRA r {r} alpha {alpha} differs from the built adapter's r {EXPERT_R} alpha {EXPERT_ALPHA}"
            )));
        }
        let w = CheckedWitness::check(witness, forms_json, worn_form, shape)?;
        Self::from_witness(w, r, alpha, seed)
    }

    /// Built only from a `CheckedWitness` (read, lit, checked against the worn weight manifest), so the check cannot be skipped.
    fn from_witness(w: CheckedWitness, r: usize, alpha: f32, seed: u64) -> Result<Self> {
        let shape = w.shape;
        let mut adapters = BTreeMap::new();
        for (i, &(l, e)) in w.lit.iter().enumerate() {
            let s = seed.wrapping_add(2 * i as u64);
            let gu = LoraLinear::new(
                expert_name(l, e, ExpertProj::GateUp),
                shape.gate_up.1,
                shape.gate_up.0,
                r,
                alpha,
                s,
            )?;
            let dn = LoraLinear::new(
                expert_name(l, e, ExpertProj::Down),
                shape.down.1,
                shape.down.0,
                r,
                alpha,
                s.wrapping_add(1),
            )?;
            adapters.insert((l, e), (gu, dn));
        }
        Ok(ExpertLoraSet {
            witness: w,
            adapters,
        })
    }

    pub fn witness(&self) -> &ExpertWitness {
        &self.witness.witness
    }

    pub fn shape(&self) -> &ExpertShape {
        &self.witness.shape
    }

    pub fn adapters(&self) -> &BTreeMap<(usize, usize), (LoraLinear, LoraLinear)> {
        &self.adapters
    }

    pub fn wears(&self, layer: usize, e: usize) -> bool {
        self.adapters.contains_key(&(layer, e))
    }

    /// The LoRA path for the rows routed to expert e of a layer, or None where the witness did not light it (that expert
    /// runs bare).
    pub fn lora_out(&self, layer: usize, e: usize, p: ExpertProj, x: &Mat) -> Option<Mat> {
        self.adapters.get(&(layer, e)).map(|(gu, dn)| match p {
            ExpertProj::GateUp => gu.lora_out(x),
            ExpertProj::Down => dn.lora_out(x),
        })
    }

    pub fn linears(&self) -> Vec<&LoraLinear> {
        self.adapters.values().flat_map(|(a, b)| [a, b]).collect()
    }

    pub fn trainable(&self) -> usize {
        self.linears()
            .iter()
            .map(|l| l.a().numel() + l.b().numel())
            .sum()
    }
}

// ---- the shared-A form (§6.5, the recommended form): one A per fused tensor, a B per lit expert --------------------------

/// RULING OWED §6.5: the rank and alpha of the shared-A form, the golden shape (ruled (f)) o_proj wears: r8, alpha 16.
/// design's to rule; this pair is the one place the code names them.
pub const EXPERT_R: usize = 8;
pub const EXPERT_ALPHA: f32 = 16.0;

/// A factor in bf16 storage. Compute reads it as F32 (`to_mat`) until M0's read of VK_KHR_shader_bfloat16 on gpu-host (not yet read); storing
/// bf16 is the device layout, the optimiser's F32 master copy is its own and is written back through `set_a` / `set_b`.
#[derive(Clone, Debug, PartialEq)]
pub struct Bf16Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<bf16>,
}

impl Bf16Mat {
    pub fn from_mat(m: &Mat) -> Self {
        Bf16Mat {
            rows: m.rows,
            cols: m.cols,
            data: m.data.iter().map(|v| bf16::from_f32(*v)).collect(),
        }
    }

    pub fn to_mat(&self) -> Mat {
        Mat {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|v| v.to_f32()).collect(),
        }
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }
}

/// `m` rounded to bf16 storage, refusing any value that is not finite as F32 or after the rounding (a finite F32 past
/// bf16's largest rounds to infinity).
fn finite_bf16(name: &str, m: &Mat) -> Result<Bf16Mat> {
    let out = Bf16Mat::from_mat(m);
    match m
        .data
        .iter()
        .zip(&out.data)
        .position(|(f, h)| !f.is_finite() || !h.to_f32().is_finite())
    {
        Some(i) => Err(LoraError::Refused(format!(
            "{name}: value {} at {i} is not finite in bf16 storage",
            m.data[i]
        ))),
        None => Ok(out),
    }
}

/// `model.llm.layers.<l>.mlp.experts.gate_up`: the name of a fused tensor's shared A (its B_e are `expert_name`).
pub fn shared_name(layer: usize, p: ExpertProj) -> String {
    format!("model.llm.layers.{layer}.mlp.experts.{}", p.leaf())
}

/// Parameter gradients of one fused tensor's adapter: dA [r, in] (the sum over every lit expert's rows) and dB_e
/// [out, r] per lit expert.
#[derive(Clone, Debug, PartialEq)]
pub struct SharedAGrads {
    pub da: Mat,
    pub db: BTreeMap<usize, Mat>,
}

impl SharedAGrads {
    pub fn zeros(p: &SharedAProj) -> Self {
        SharedAGrads {
            da: Mat::zeros(p.r, p.in_features()),
            db: p
                .bs
                .keys()
                .map(|e| (*e, Mat::zeros(p.out_features(), p.r)))
                .collect(),
        }
    }

    /// Sum another backward into this one: a looped layer's three passes wear one adapter, so its gradient is the sum
    /// over the passes.
    pub fn add(&mut self, o: &SharedAGrads) {
        assert!(
            self.da.same_shape(&o.da) && self.db.keys().eq(o.db.keys()),
            "grads of one adapter"
        );
        self.da
            .data
            .iter_mut()
            .zip(&o.da.data)
            .for_each(|(a, b)| *a += b);
        for (e, g) in self.db.iter_mut() {
            g.data
                .iter_mut()
                .zip(&o.db[e].data)
                .for_each(|(a, b)| *a += b);
        }
    }
}

/// One fused tensor's (layer, gate_up or down) adapter: A [r, in] shared by every lit expert, B_e [out, r] per lit expert
/// (B = 0 at a first sit), scale alpha / r. An expert the witness did not light has no B and runs bare. Every field is
/// private: it is built only inside this module from a checked witness, its lit set and its rank and alpha are fixed at
/// construction, and the factors are written back only through `set_a` / `set_b` (which refuse an unlit expert and a
/// non-finite value). It is not `Clone` and is never handed out by `&mut`: the only copy of a set is `SharedAExpertLora`'s
/// own, which copies the whole set with its witness, so one layer's adapter can never be placed into another's.
///
/// That it is not `Clone` is proven here, not only read (this fails to compile):
///
/// ```compile_fail
/// fn needs_clone<T: Clone>() {}
/// needs_clone::<incubator::lora::expert::SharedAProj>();
/// ```
///
/// and the same bound on a type that is `Clone` compiles, so the line above fails for `Clone` and for no other reason:
///
/// ```
/// fn needs_clone<T: Clone>() {}
/// needs_clone::<incubator::lora::expert::SharedAExpertLora>();
/// ```
#[derive(Debug)]
pub struct SharedAProj {
    layer: usize,
    proj: ExpertProj,
    a: Bf16Mat,
    bs: BTreeMap<usize, Bf16Mat>,
    r: usize,
    alpha: f32,
    bare: bool,
}

impl SharedAProj {
    /// A first sit at (EXPERT_R, EXPERT_ALPHA): B_e = 0 for each of `experts`, A kaiming-uniform (a = sqrt 5) as LoRALinear draws it (one definition),
    /// rounded to bf16. `(out, in)` is the expert tensor's per-expert shape. Private to this module:
    /// `SharedAExpertLora::wear` is the door, and an empty lit set is refused.
    fn new(
        layer: usize,
        proj: ExpertProj,
        (out_f, in_f): (usize, usize),
        experts: impl IntoIterator<Item = usize>,
        seed: u64,
    ) -> Result<Self> {
        let (r, alpha) = (EXPERT_R, EXPERT_ALPHA);
        let bs: BTreeMap<usize, Bf16Mat> = experts
            .into_iter()
            .map(|e| (e, Bf16Mat::from_mat(&Mat::zeros(out_f, r))))
            .collect();
        if bs.is_empty() {
            return Err(LoraError::Refused(format!(
                "{}: no lit expert",
                shared_name(layer, proj)
            )));
        }
        let init = LoraLinear::new(shared_name(layer, proj), in_f, out_f, r, alpha, seed)?;
        Ok(SharedAProj {
            layer,
            proj,
            a: Bf16Mat::from_mat(init.a()),
            bs,
            r,
            alpha,
            bare: false,
        })
    }

    /// The whole-set copy's way to copy one tensor: private to this module, so no caller can copy a tensor out of its set.
    fn duplicate(&self) -> SharedAProj {
        SharedAProj {
            layer: self.layer,
            proj: self.proj,
            a: self.a.clone(),
            bs: self.bs.clone(),
            r: self.r,
            alpha: self.alpha,
            bare: self.bare,
        }
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn proj(&self) -> ExpertProj {
        self.proj
    }

    /// the shared A [r, in], bf16 storage
    pub fn a(&self) -> &Bf16Mat {
        &self.a
    }

    /// B_e [out, r] of a lit expert; None for one the witness did not light
    pub fn b(&self, e: usize) -> Option<&Bf16Mat> {
        self.bs.get(&e)
    }

    /// the lit experts, ascending
    pub fn experts(&self) -> impl Iterator<Item = usize> + '_ {
        self.bs.keys().copied()
    }

    pub fn r(&self) -> usize {
        self.r
    }

    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    pub fn in_features(&self) -> usize {
        self.a.cols
    }

    pub fn out_features(&self) -> usize {
        self.bs.values().next().map_or(0, |b| b.rows)
    }

    pub fn wears(&self, e: usize) -> bool {
        self.bs.contains_key(&e)
    }

    /// alpha / r, or 0 while bare
    pub fn scale(&self) -> f32 {
        if self.bare {
            0.0
        } else {
            self.alpha / self.r as f32
        }
    }

    pub fn set_bare(&mut self, bare: bool) {
        self.bare = bare;
    }

    pub fn is_bare(&self) -> bool {
        self.bare
    }

    pub fn trainable(&self) -> usize {
        self.a.numel() + self.bs.values().map(Bf16Mat::numel).sum::<usize>()
    }

    /// Write A back from the optimiser's F32 master, rounded to bf16 storage. A value that is not finite (or that rounds to
    /// an infinity in bf16) is refused and nothing is written.
    pub fn set_a(&mut self, a: &Mat) -> Result<()> {
        if a.rows != self.a.rows || a.cols != self.a.cols {
            return Err(LoraError::Shape(format!(
                "A [{}, {}] for [{}, {}]",
                a.rows, a.cols, self.a.rows, self.a.cols
            )));
        }
        self.a = finite_bf16(&shared_name(self.layer, self.proj), a)?;
        Ok(())
    }

    pub fn set_b(&mut self, e: usize, b: &Mat) -> Result<()> {
        let cur = self
            .bs
            .get(&e)
            .ok_or_else(|| LoraError::Spec(format!("expert {e} is not lit in this tensor")))?;
        if b.rows != cur.rows || b.cols != cur.cols {
            return Err(LoraError::Shape(format!(
                "B_{e} [{}, {}] for [{}, {}]",
                b.rows, b.cols, cur.rows, cur.cols
            )));
        }
        let new = finite_bf16(&expert_name(self.layer, e, self.proj), b)?;
        self.bs.insert(e, new);
        Ok(())
    }

    fn check_rows(&self, x: &Mat, experts: &[usize]) -> Result<()> {
        if x.cols != self.in_features() {
            return Err(LoraError::Shape(format!(
                "x [{}, {}] into in = {}",
                x.rows,
                x.cols,
                self.in_features()
            )));
        }
        if experts.len() != x.rows {
            return Err(LoraError::Shape(format!(
                "{} expert ids for {} rows",
                experts.len(),
                x.rows
            )));
        }
        Ok(())
    }

    /// The LoRA path for routed rows: row i went to expert `experts[i]`. out_i = s * (x_i A^T) B_e^T in F32; a row whose
    /// expert has no B (not lit) is zero. [T, out]. h = x A^T is computed once for every row: that is what the shared A buys.
    pub fn lora_out_routed(&self, x: &Mat, experts: &[usize]) -> Result<Mat> {
        self.check_rows(x, experts)?;
        let (r, out_f) = (self.r, self.out_features());
        let mut out = Mat::zeros(x.rows, out_f);
        if self.is_bare() {
            return Ok(out);
        }
        let s = self.scale();
        let h = x.mm_t(&self.a.to_mat());
        let bf: BTreeMap<usize, Mat> = self.bs.iter().map(|(e, b)| (*e, b.to_mat())).collect();
        for (i, e) in experts.iter().enumerate() {
            let Some(b) = bf.get(e) else { continue };
            for o in 0..out_f {
                let acc: f32 = (0..r).map(|k| h.data[i * r + k] * b.data[o * r + k]).sum();
                out.data[i * out_f + o] = acc * s;
            }
        }
        Ok(out)
    }

    /// Every row to one expert; None where that expert is not lit.
    pub fn lora_out(&self, e: usize, x: &Mat) -> Option<Result<Mat>> {
        self.wears(e)
            .then(|| self.lora_out_routed(x, &vec![e; x.rows]))
    }

    /// Backward of `lora_out_routed` for dy [T, out]: h = x A^T; dB_e = s dy_e^T h_e; dh = s dy B_e; dA = dh^T x; dx = dh A.
    /// Rows of an unlit expert give nothing. Bare gives zeros.
    pub fn backward_routed(
        &self,
        x: &Mat,
        dy: &Mat,
        experts: &[usize],
    ) -> Result<(SharedAGrads, Mat)> {
        self.check_rows(x, experts)?;
        let (r, out_f) = (self.r, self.out_features());
        if dy.rows != x.rows || dy.cols != out_f {
            return Err(LoraError::Shape(format!(
                "dy [{}, {}] for [{}, {out_f}]",
                dy.rows, dy.cols, x.rows
            )));
        }
        let mut g = SharedAGrads::zeros(self);
        if self.is_bare() {
            return Ok((g, Mat::zeros(x.rows, x.cols)));
        }
        let s = self.scale();
        let a = self.a.to_mat();
        let h = x.mm_t(&a);
        let mut dh = Mat::zeros(x.rows, r);
        for (i, e) in experts.iter().enumerate() {
            let Some(b) = self.bs.get(e).map(Bf16Mat::to_mat) else {
                continue;
            };
            let db = g.db.get_mut(e).expect("a lit expert has a grad");
            for o in 0..out_f {
                let dyv = dy.data[i * out_f + o];
                for k in 0..r {
                    dh.data[i * r + k] += s * dyv * b.data[o * r + k];
                    db.data[o * r + k] += s * dyv * h.data[i * r + k];
                }
            }
        }
        g.da = dh.t_mm(x);
        let dx = dh.mm(&a);
        Ok((g, dx))
    }

    /// The dense delta expert e adds to its weight: s * B_e @ A, [out, in]
    pub fn dense_delta(&self, e: usize) -> Option<Mat> {
        self.bs
            .get(&e)
            .map(|b| b.to_mat().mm(&self.a.to_mat()).scale(self.scale()))
    }

    /// The factors under PEFT-style names: the shared A once (`<tensor>.lora_A.weight`), each B_e under its expert's name.
    pub fn named_factors(&self) -> Vec<(String, Mat)> {
        let mut v = vec![(
            format!("{}.lora_A.weight", shared_name(self.layer, self.proj)),
            self.a.to_mat(),
        )];
        for (e, b) in &self.bs {
            v.push((
                format!("{}.lora_B.weight", expert_name(self.layer, *e, self.proj)),
                b.to_mat(),
            ));
        }
        v
    }
}

/// The expert LoRA, shared-A form, worn by witness: per layer and per fused tensor the lit experts of that layer share one
/// A and each carries a B_e. It is OFF by default (`Default` wears nothing, every query answers None) and turns on only
/// through `wear`, which takes a witness read from it and checked against the worn form; there is no flag, no sit-config field and no target
/// word (`parse_targets` refuses "experts") that wears it. A lit expert's rows are the only rows it changes.
#[derive(Debug, Default)]
pub struct SharedAExpertLora {
    witness: Option<CheckedWitness>,
    projs: BTreeMap<(usize, ExpertProj), SharedAProj>,
}

/// The whole set, its witness and every tensor together: the one copy there is.
impl Clone for SharedAExpertLora {
    fn clone(&self) -> Self {
        SharedAExpertLora {
            witness: self.witness.clone(),
            projs: self
                .projs
                .iter()
                .map(|(k, p)| (*k, p.duplicate()))
                .collect(),
        }
    }
}

/// The write handle `proj_mut` gives: one fused tensor of one set, and the one thing it can do is write A and the B_e of
/// an expert that set's own witness lit, as finite values of the shape built. It cannot replace the tensor, copy it out,
/// change the lit set, the rank or alpha, or take a tensor from another layer or another set: it holds no `SharedAProj`
/// by value and offers no way to assign one.
///
/// A tensor cannot be moved between layers or sets (this fails to compile):
///
/// ```compile_fail
/// use incubator::lora::expert::{ExpertProj, SharedAExpertLora};
/// let mut layer20 = SharedAExpertLora::default();
/// let layer23 = SharedAExpertLora::default();
/// *layer20.proj_mut(20, ExpertProj::GateUp).unwrap() = layer23.proj(23, ExpertProj::GateUp).unwrap().clone();
/// ```
///
/// and the handle is the same one door when it is used as it is meant (this compiles and runs):
///
/// ```
/// use incubator::lora::expert::{ExpertProj, SharedAExpertLora};
/// let mut set = SharedAExpertLora::default();
/// assert!(set.proj_mut(20, ExpertProj::GateUp).is_none()); // off: nothing to write into
/// ```
#[derive(Debug)]
pub struct ProjWriter<'a> {
    p: &'a mut SharedAProj,
}

impl ProjWriter<'_> {
    /// what it is writing into, read only
    pub fn read(&self) -> &SharedAProj {
        self.p
    }

    pub fn set_a(&mut self, a: &Mat) -> Result<()> {
        self.p.set_a(a)
    }

    /// B_e of an expert this set's witness lit in this layer; any other expert is refused.
    pub fn set_b(&mut self, e: usize, b: &Mat) -> Result<()> {
        self.p.set_b(e, b)
    }
}

impl SharedAExpertLora {
    /// Wear by the witness at `witness`, read against the worn weight manifest exactly as `ExpertLoraSet::wear` does: with none,
    /// an empty or unread one, one read on anotmodel weights, or a form the registry does not name, refuse. The one door.
    pub fn wear(
        witness: Option<&Path>,
        forms_json: &Path,
        worn_form: &str,
        shape: ExpertShape,
        seed: u64,
    ) -> Result<Self> {
        let w = CheckedWitness::check(witness, forms_json, worn_form, shape)?;
        Self::from_witness(w, seed)
    }

    /// Built only from a `CheckedWitness` (read, lit, checked against the worn weight manifest), so the check cannot be skipped.
    fn from_witness(w: CheckedWitness, seed: u64) -> Result<Self> {
        let shape = w.shape;
        let mut by_layer: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(l, e) in &w.lit {
            by_layer.entry(l).or_default().push(e);
        }
        let mut projs = BTreeMap::new();
        for (l, experts) in by_layer {
            for (i, p) in [ExpertProj::GateUp, ExpertProj::Down]
                .into_iter()
                .enumerate()
            {
                let dims = if p == ExpertProj::GateUp {
                    shape.gate_up
                } else {
                    shape.down
                };
                let s = seed.wrapping_add(2 * l as u64 + i as u64);
                projs.insert(
                    (l, p),
                    SharedAProj::new(l, p, dims, experts.iter().copied(), s)?,
                );
            }
        }
        Ok(SharedAExpertLora {
            witness: Some(w),
            projs,
        })
    }

    /// True only when a witness lit it.
    pub fn is_on(&self) -> bool {
        self.witness.is_some()
    }

    pub fn witness(&self) -> Option<&ExpertWitness> {
        self.witness.as_ref().map(CheckedWitness::witness)
    }

    pub fn shape(&self) -> Option<&ExpertShape> {
        self.witness.as_ref().map(CheckedWitness::shape)
    }

    pub fn wears(&self, layer: usize, e: usize) -> bool {
        self.projs
            .get(&(layer, ExpertProj::GateUp))
            .is_some_and(|p| p.wears(e))
    }

    pub fn proj(&self, layer: usize, p: ExpertProj) -> Option<&SharedAProj> {
        self.projs.get(&(layer, p))
    }

    /// The write handle for one fused tensor of this set: `set_a` and `set_b` (a lit expert only, finite values only) and
    /// nothing else, so the lit set, the rank and alpha stay the witness's and the construction's.
    pub fn proj_mut(&mut self, layer: usize, p: ExpertProj) -> Option<ProjWriter<'_>> {
        self.projs.get_mut(&(layer, p)).map(|p| ProjWriter { p })
    }

    pub fn projs(&self) -> impl Iterator<Item = &SharedAProj> {
        self.projs.values()
    }

    /// Its bare self: every adapter's scale 0 (and back).
    pub fn set_bare(&mut self, bare: bool) {
        self.projs.values_mut().for_each(|p| p.set_bare(bare));
    }

    /// The LoRA path for the routed rows of a layer's fused tensor; Ok(None) where nothing is worn there (off, or a layer
    /// the witness did not light): those experts run bare.
    pub fn lora_out_routed(
        &self,
        layer: usize,
        p: ExpertProj,
        x: &Mat,
        experts: &[usize],
    ) -> Result<Option<Mat>> {
        self.proj(layer, p)
            .map(|a| a.lora_out_routed(x, experts))
            .transpose()
    }

    /// The one seam a model forward calls on a fused expert tensor's output: `base` is the bare tensor's output for the
    /// routed rows. Where nothing is worn (off, or a layer the witness did not light) it is handed back untouched, the same
    /// bytes. Worn, the F32 LoRA path is added only where it is non-zero: a bare adapter, a first sit (B = 0) and a row
    /// routed to an unlit expert add nothing, so even a -0.0 in the base keeps its bits.
    pub fn apply_routed(
        &self,
        layer: usize,
        p: ExpertProj,
        x: &Mat,
        experts: &[usize],
        mut base: Mat,
    ) -> Result<Mat> {
        let Some(d) = self.lora_out_routed(layer, p, x, experts)? else {
            return Ok(base);
        };
        if !d.same_shape(&base) {
            return Err(LoraError::Shape(format!(
                "base [{}, {}] for a LoRA path [{}, {}]",
                base.rows, base.cols, d.rows, d.cols
            )));
        }
        base.data
            .iter_mut()
            .zip(&d.data)
            .filter(|(_, v)| **v != 0.0)
            .for_each(|(b, v)| *b += v);
        Ok(base)
    }

    pub fn trainable(&self) -> usize {
        self.projs.values().map(SharedAProj::trainable).sum()
    }

    pub fn named_factors(&self) -> Vec<(String, Mat)> {
        self.projs
            .values()
            .flat_map(SharedAProj::named_factors)
            .collect()
    }
}

#[cfg(test)]
#[allow(dead_code)]
mod tests {
    use super::*;

    const BF16: &str = "loop_moe-v1-bf16";
    const TINY: ExpertShape = ExpertShape {
        n_layers: 24,
        n_experts: 8,
        gate_up: (6, 4),
        down: (4, 3),
    };

    fn witness(dir: &Path, body: &str) -> std::path::PathBuf {
        let p = dir.join("witness.json");
        std::fs::write(&p, body).unwrap();
        p
    }

    const GOOD: &str = r#"{"kind": "incubator.expert-witness.v1", "read_from": "fixture: routing read of it",
        "body": "loop_moe-v1-bf16", "layers": {"20": [3, 1], "23": [5]}}"#;





    #[test]
    fn mini_shape_is_her_fused_experts() {
        assert_eq!(ExpertShape::MINI.n_experts, 128);
        assert_eq!(ExpertShape::MINI.gate_up, (2304, 2304));
        assert_eq!(ExpertShape::MINI.down, (2304, 1152));
    }

    // ---- the shared-A form -------------------------------------------------------------------------------------------

    use crate::core::{DType, Life, Op, Tape, Tensor};
    use crate::cpu::{gradcheck, CpuDevice};
    use crate::lora::LoraLinear;
    use std::rc::Rc;

    const R: usize = EXPERT_R;

    fn rows(t: usize, n: usize, k: usize) -> Mat {
        Mat {
            rows: t,
            cols: n,
            data: (0..t * n)
                .map(|i| (((i * 7 + k) % 13) as f32 - 6.0) / 8.0)
                .collect(),
        }
    }

    /// B_e values, bf16-exact, non-zero
    fn b_vals(out_f: usize, j: usize) -> Mat {
        Mat {
            rows: out_f,
            cols: R,
            data: (0..out_f * R)
                .map(|i| ((i + j * 3) % 7) as f32 / 8.0 - 0.25)
                .collect(),
        }
    }

    /// shared-A adapter on a tiny gate_up [6, 4] tensor at (EXPERT_R, EXPERT_ALPHA), experts 1, 3 and 5 lit, B_e non-zero
    fn worn() -> SharedAProj {
        let mut p = SharedAProj::new(20, ExpertProj::GateUp, (6, 4), [1, 3, 5], 11).unwrap();
        for (j, e) in [1usize, 3, 5].into_iter().enumerate() {
            p.set_b(e, &b_vals(6, j)).unwrap();
        }
        p
    }



    // The tiny body: the real MoE layer's structure at tiny sizes. Router top-2 -> per expert gate_up (out 6 = 2 x hidden 3)
    // -> silu(gate) * up -> down (in 3, out 4) -> weighted sum -> residual. `seam` None is the forward without the expert
    // LoRA; Some goes through `apply_routed` at both fused tensors.
    struct TinyLayer {
        id: usize,
        router: Mat,
        gu: Vec<Mat>,
        dn: Vec<Mat>,
    }

    fn tiny_body(ids: &[usize]) -> Vec<TinyLayer> {
        ids.iter()
            .map(|&id| TinyLayer {
                id,
                router: rows(8, 4, id),
                gu: (0..8).map(|e| rows(6, 4, id + e + 1)).collect(),
                dn: (0..8).map(|e| rows(4, 3, id + e + 2)).collect(),
            })
            .collect()
    }

    fn tiny_forward(body: &[TinyLayer], seam: Option<&SharedAExpertLora>, x0: &Mat) -> Mat {
        let mut x = x0.clone();
        for l in body {
            let scores = x.mm_t(&l.router);
            let t = x.rows;
            let mut out = Mat::zeros(t, 4);
            // top-2 per token (ties to the lower index), softmax weights
            let picks: Vec<[(usize, f32); 2]> = (0..t)
                .map(|i| {
                    let mut idx: Vec<usize> = (0..8).collect();
                    idx.sort_by(|a, b| {
                        scores
                            .at(i, *b)
                            .partial_cmp(&scores.at(i, *a))
                            .unwrap()
                            .then(a.cmp(b))
                    });
                    let (a, b) = (idx[0], idx[1]);
                    let (ea, eb) = (scores.at(i, a).exp(), scores.at(i, b).exp());
                    [(a, ea / (ea + eb)), (b, eb / (ea + eb))]
                })
                .collect();
            for k in 0..2 {
                let experts: Vec<usize> = picks.iter().map(|p| p[k].0).collect();
                let mut gu = Mat::zeros(t, 6);
                for (i, &e) in experts.iter().enumerate() {
                    let xi = Mat {
                        rows: 1,
                        cols: 4,
                        data: x.data[i * 4..(i + 1) * 4].to_vec(),
                    };
                    gu.data[i * 6..(i + 1) * 6].copy_from_slice(&xi.mm_t(&l.gu[e]).data);
                }
                if let Some(s) = seam {
                    gu = s
                        .apply_routed(l.id, ExpertProj::GateUp, &x, &experts, gu)
                        .unwrap();
                }
                let mut hid = Mat::zeros(t, 3);
                for i in 0..t {
                    for j in 0..3 {
                        let g = gu.at(i, j);
                        hid.data[i * 3 + j] = g / (1.0 + (-g).exp()) * gu.at(i, 3 + j);
                    }
                }
                let mut dn = Mat::zeros(t, 4);
                for (i, &e) in experts.iter().enumerate() {
                    let hi = Mat {
                        rows: 1,
                        cols: 3,
                        data: hid.data[i * 3..(i + 1) * 3].to_vec(),
                    };
                    dn.data[i * 4..(i + 1) * 4].copy_from_slice(&hi.mm_t(&l.dn[e]).data);
                }
                if let Some(s) = seam {
                    dn = s
                        .apply_routed(l.id, ExpertProj::Down, &hid, &experts, dn)
                        .unwrap();
                }
                for (i, pick) in picks.iter().enumerate() {
                    for c in 0..4 {
                        out.data[i * 4 + c] += pick[k].1 * dn.at(i, c);
                    }
                }
            }
            x = x.add(&out);
        }
        x
    }

    fn bits(m: &Mat) -> Vec<u32> {
        m.data.iter().map(|v| v.to_bits()).collect()
    }

    /// every factor a set wears, by name and bits
    fn factor_bits(s: &SharedAExpertLora) -> Vec<(String, Vec<u32>)> {
        s.named_factors()
            .into_iter()
            .map(|(n, m)| (n, bits(&m)))
            .collect()
    }

    /// A base output holding both zeros: a value compare reads -0.0 == +0.0, so only bits show a sign flip.
    fn signed_zero_base() -> Mat {
        let mut b = rows(3, 6, 2);
        b.data[0] = -0.0;
        b.data[7] = 0.0;
        b.data[13] = -0.0;
        b
    }




    const CHILD_MARK: &str = "INCUBATOR_EXPERT_TEST_DOORS_OPEN";




    /// witness text lighting `layers` on the worn body
    fn lighting(layers: &str) -> String {
        format!(
            r#"{{"kind": "incubator.expert-witness.v1", "read_from": "fixture", "body": "{BF16}", "layers": {layers}}}"#
        )
    }








    #[test]
    fn storage_is_bf16_and_compute_is_f32() {
        let mut p = worn();
        assert!(p.a.data.iter().all(|v| bf16::from_f32(v.to_f32()) == *v));
        // set_b rounds an F32 master to bf16; reading it back is the rounded value, not the master
        let master = Mat {
            rows: 6,
            cols: R,
            data: vec![0.3333333; 6 * R],
        };
        p.set_b(3, &master).unwrap();
        let back = p.bs[&3].to_mat();
        assert!(back
            .data
            .iter()
            .all(|v| *v == bf16::from_f32(0.3333333).to_f32() && *v != 0.3333333));
        // the LoRA path is F32 over the bf16 values: the output is not bf16-rounded
        let x = rows(2, 4, 2);
        let y = p.lora_out_routed(&x, &[3, 3]).unwrap();
        let a = p.a.to_mat();
        let want = x.mm_t(&a).mm_t(&back).scale(2.0);
        assert_eq!(y, want);
        assert!(
            y.data.iter().any(|v| bf16::from_f32(*v).to_f32() != *v),
            "F32 compute, no bf16 cast on the delta"
        );
        // a wrong-shape master is refused, and so is an expert that was not lit
        assert!(p.set_b(3, &Mat::zeros(5, R)).is_err());
        assert!(p.set_b(2, &master).is_err());
        assert!(p.set_a(&Mat::zeros(R, 5)).is_err());
    }


    #[test]
    fn routed_rows_match_a_lora_linear_per_expert() {
        let p = worn();
        let x = rows(6, 4, 4);
        let routed = [1usize, 3, 3, 0, 5, 1]; // expert 0 is not lit: its row is zero
        let y = p.lora_out_routed(&x, &routed).unwrap();
        let a = p.a.to_mat();
        for (i, e) in routed.iter().enumerate() {
            let row = &y.data[i * 6..(i + 1) * 6];
            match p.bs.get(e) {
                None => assert!(
                    row.iter().all(|v| *v == 0.0),
                    "row {i} went to an unlit expert"
                ),
                Some(b) => {
                    let lin =
                        LoraLinear::from_factors("m", a.clone(), b.to_mat(), EXPERT_ALPHA).unwrap();
                    let xi = Mat {
                        rows: 1,
                        cols: 4,
                        data: x.data[i * 4..(i + 1) * 4].to_vec(),
                    };
                    assert_eq!(
                        row,
                        &lin.lora_out(&xi).data[..],
                        "row {i} through expert {e}"
                    );
                    assert_eq!(p.lora_out(*e, &xi).unwrap().unwrap().data, row);
                }
            }
        }
        assert!(p.lora_out(0, &x).is_none());
        // the dense delta is s * B_e A
        let dd = p.dense_delta(3).unwrap();
        let lin = LoraLinear::from_factors("m", a, p.bs[&3].to_mat(), EXPERT_ALPHA).unwrap();
        assert_eq!(dd, lin.dense_delta());
        assert!(p.dense_delta(0).is_none());
        // shapes are checked
        assert!(p.lora_out_routed(&x, &[1, 3]).is_err());
        assert!(p.lora_out_routed(&Mat::zeros(1, 5), &[1]).is_err());
    }

    /// The expert LoRA path laid out in P3's fixed op set on the F64 tape: h = x A^T (Matmul, A read transposed), the
    /// routed rows through their B_e (GroupedMatmul over a B stack, B_e [out, r] read transposed; a row routed to an unlit
    /// expert reads a zero slot), then the scale. Returns the forward, dx, dA, the B stack's grad, each op's inputs as the
    /// tape held them (x, A, the stack, h, the unscaled y) and the routed slot per row.
    #[allow(clippy::type_complexity)]
    fn on_the_tape(
        p: &SharedAProj,
        x: &Mat,
        dy: &Mat,
        routed: &[usize],
    ) -> (
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<Vec<f64>>,
        Rc<[u32]>,
    ) {
        let wide = |v: &[f32]| -> Vec<f64> { v.iter().map(|f| *f as f64).collect() };
        let lit: Vec<usize> = p.experts().collect();
        let (out_f, in_f, r) = (p.out_features(), p.in_features(), p.r());
        let mut stack = Vec::with_capacity((lit.len() + 1) * out_f * r);
        for e in &lit {
            stack.extend(wide(&p.b(*e).unwrap().to_mat().data));
        }
        stack.extend(vec![0.0; out_f * r]);
        let ids: Rc<[u32]> = routed
            .iter()
            .map(|e| lit.iter().position(|l| l == e).unwrap_or(lit.len()) as u32)
            .collect();
        let mut t = Tape::new(CpuDevice::<f64>::new());
        let xt = t
            .leaf(
                "x",
                &[x.rows, in_f],
                DType::F32,
                &wide(&x.data),
                Life::Step,
                true,
            )
            .unwrap();
        let at = t
            .leaf(
                "a",
                &[r, in_f],
                DType::F32,
                &wide(&p.a().to_mat().data),
                Life::Step,
                true,
            )
            .unwrap();
        let bt = t
            .leaf(
                "b",
                &[lit.len() + 1, out_f, r],
                DType::F32,
                &stack,
                Life::Step,
                true,
            )
            .unwrap();
        let h = t
            .op(
                Op::Matmul {
                    ta: false,
                    tb: true,
                },
                &[&xt, &at],
            )
            .unwrap();
        let hv = t.read(&h).unwrap();
        let yb = t
            .op(
                Op::GroupedMatmul {
                    ids: ids.clone(),
                    tw: true,
                },
                &[&h, &bt],
            )
            .unwrap();
        let ybv = t.read(&yb).unwrap();
        let y = t.op(Op::Scale(p.scale() as f64), &[&yb]).unwrap();
        let yv = t.read(&y).unwrap();
        t.backward(&y, Some(&wide(&dy.data))).unwrap();
        let g = |t: &Tape<CpuDevice<f64>>, v: &Tensor| t.read(&t.grad(v).unwrap()).unwrap();
        let (dx, da, db) = (g(&t, &xt), g(&t, &at), g(&t, &bt));
        t.end_step().unwrap();
        (
            yv,
            dx,
            da,
            db,
            vec![wide(&x.data), wide(&p.a().to_mat().data), stack, hv, ybv],
            ids,
        )
    }

    #[test]
    fn backward_matches_p3_gradcheck_per_element() {
        let p = worn();
        let x = rows(6, 4, 5);
        let dy = Mat {
            rows: 6,
            cols: 6,
            data: (0..36).map(|i| ((i * 5 % 7) as f32 - 3.0) / 4.0).collect(),
        };
        let routed = [1usize, 3, 3, 0, 5, 1]; // expert 0 is not lit
        let (yt, dxt, dat, dbt, held, ids) = on_the_tape(&p, &x, &dy, &routed);
        let [x64, a64, stack, h64, yb64] = <[Vec<f64>; 5]>::try_from(held).unwrap();
        // P3's gradcheck reads each op of the path at these shapes and these very values, every element by central
        // differences in F64: the tape's grads are proven before they judge ours
        let (lit, out_f) = (p.experts().count(), p.out_features());
        gradcheck::try_check(
            &Op::Matmul {
                ta: false,
                tb: true,
            },
            &[vec![6, 4], vec![R, 4]],
            &[true, true],
            Some(vec![x64, a64]),
        )
        .unwrap();
        gradcheck::try_check(
            &Op::GroupedMatmul { ids, tw: true },
            &[vec![6, R], vec![lit + 1, out_f, R]],
            &[true, true],
            Some(vec![h64, stack]),
        )
        .unwrap();
        gradcheck::try_check(
            &Op::Scale(p.scale() as f64),
            &[vec![6, out_f]],
            &[true],
            Some(vec![yb64]),
        )
        .unwrap();
        // ours, element by element against the proven tape: the forward, dA, every lit dB_e, dx
        let near = |what: &str, ours: &[f32], tape: &[f64]| {
            assert_eq!(ours.len(), tape.len(), "{what}");
            for (i, (o, t)) in ours.iter().zip(tape).enumerate() {
                assert!(
                    (*o as f64 - t).abs() <= 1e-5 * t.abs().max(1.0),
                    "{what}[{i}]: ours {o} tape {t}"
                );
            }
        };
        near("y", &p.lora_out_routed(&x, &routed).unwrap().data, &yt);
        let (g, dx) = p.backward_routed(&x, &dy, &routed).unwrap();
        near("dA", &g.da.data, &dat);
        near("dx", &dx.data, &dxt);
        let per = out_f * R;
        for (slot, e) in p.experts().enumerate() {
            near(
                &format!("dB_{e}"),
                &g.db[&e].data,
                &dbt[slot * per..(slot + 1) * per],
            );
        }
        assert!(
            g.da.data.iter().any(|v| *v != 0.0)
                && g.db.values().all(|m| m.data.iter().any(|v| *v != 0.0)),
            "every grad read is live"
        );
        // the unlit expert's row gets no dx, by bits
        assert!(dx.data[3 * 4..4 * 4].iter().all(|v| v.to_bits() == 0));
        // one lit expert: the same numbers as LoRALinear's backward from the same factors
        let (g1, dx1) = p.backward_routed(&x, &dy, &[3; 6]).unwrap();
        let lin =
            LoraLinear::from_factors("m", p.a.to_mat(), p.bs[&3].to_mat(), EXPERT_ALPHA).unwrap();
        let lg = lin.backward(&x, &dy);
        for (a, b) in g1.da.data.iter().zip(&lg.da.data) {
            assert!((a - b).abs() < 1e-5);
        }
        for (a, b) in g1.db[&3].data.iter().zip(&lg.db.data) {
            assert!((a - b).abs() < 1e-5);
        }
        for (a, b) in dx1.data.iter().zip(&lg.dx.data) {
            assert!((a - b).abs() < 1e-5);
        }
        assert!(
            g1.db[&1].data.iter().all(|v| *v == 0.0) && g1.db[&5].data.iter().all(|v| *v == 0.0),
            "experts given no rows get no grad"
        );
    }

    #[test]
    fn a_looped_layers_three_passes_sum_into_one_gradient() {
        // layers 6-17 walk 3 passes over shared weights: one adapter, its gradient the sum over the passes
        let p = worn();
        type Pass = (Mat, Mat, Vec<usize>);
        let passes: Vec<Pass> = (0..3)
            .map(|k| {
                (
                    rows(4, 4, k),
                    Mat {
                        rows: 4,
                        cols: 6,
                        data: (0..24).map(|i| ((i + k) % 5) as f32 / 4.0 - 0.5).collect(),
                    },
                    vec![1, 3, 5, 3],
                )
            })
            .collect();
        let mut sum = SharedAGrads::zeros(&p);
        for (x, dy, e) in &passes {
            sum.add(&p.backward_routed(x, dy, e).unwrap().0);
        }
        // the same three passes as one stacked batch
        let stack = |f: &dyn Fn(&Pass) -> &[f32]| {
            passes
                .iter()
                .flat_map(|q| f(q).to_vec())
                .collect::<Vec<f32>>()
        };
        let x = Mat {
            rows: 12,
            cols: 4,
            data: stack(&|q| &q.0.data),
        };
        let dy = Mat {
            rows: 12,
            cols: 6,
            data: stack(&|q| &q.1.data),
        };
        let e: Vec<usize> = passes.iter().flat_map(|q| q.2.clone()).collect();
        let (whole, _) = p.backward_routed(&x, &dy, &e).unwrap();
        for (a, b) in sum.da.data.iter().zip(&whole.da.data) {
            assert!((a - b).abs() < 1e-5, "dA {a} vs {b}");
        }
        for (k, g) in &sum.db {
            for (a, b) in g.data.iter().zip(&whole.db[k].data) {
                assert!((a - b).abs() < 1e-5, "dB_{k} {a} vs {b}");
            }
        }
    }

    #[test]
    fn a_sit_on_bf16_storage_with_an_f32_master_learns() {
        // y_target = a fixed LoRA path of expert 3; B starts at 0, the master is F32, storage rounds to bf16 each step
        let mut p = SharedAProj::new(20, ExpertProj::GateUp, (6, 4), [3], 17).unwrap();
        let mut goal = SharedAProj::new(20, ExpertProj::GateUp, (6, 4), [3], 17).unwrap();
        goal.set_b(
            3,
            &Mat {
                rows: 6,
                cols: R,
                data: (0..6 * R).map(|i| (i % 5) as f32 / 4.0 - 0.5).collect(),
            },
        )
        .unwrap();
        let x = rows(8, 4, 6);
        let e = [3usize; 8];
        let target = goal.lora_out_routed(&x, &e).unwrap();
        let mse = |p: &SharedAProj| -> f32 {
            let y = p.lora_out_routed(&x, &e).unwrap();
            y.data
                .iter()
                .zip(&target.data)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / y.numel() as f32
        };
        let first = mse(&p);
        assert!(first > 0.0);
        let (mut ma, mut mb) = (p.a.to_mat(), p.bs[&3].to_mat());
        for _ in 0..300 {
            let y = p.lora_out_routed(&x, &e).unwrap();
            let dy = Mat {
                rows: y.rows,
                cols: y.cols,
                data: y
                    .data
                    .iter()
                    .zip(&target.data)
                    .map(|(a, b)| 2.0 * (a - b) / y.numel() as f32)
                    .collect(),
            };
            let (g, _) = p.backward_routed(&x, &dy, &e).unwrap();
            ma.data
                .iter_mut()
                .zip(&g.da.data)
                .for_each(|(w, d)| *w -= 2.0 * d);
            mb.data
                .iter_mut()
                .zip(&g.db[&3].data)
                .for_each(|(w, d)| *w -= 2.0 * d);
            p.set_a(&ma).unwrap();
            p.set_b(3, &mb).unwrap();
        }
        assert!(mse(&p) < first * 0.1, "loss {first} -> {}", mse(&p));
    }
}
