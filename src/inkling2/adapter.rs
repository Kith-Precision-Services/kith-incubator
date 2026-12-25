//! What its walk wears on top of the body: attention LoRA at C1's sites (q, k, v and o of any layer: wq_du, wk_dv, wv_dv,
//! wo_ud; its golden shape is o_proj of 20-23, layered over the base-claim fold), and the 3-D expert LoRA built but off,
//! worn only where a witness read of its own domains names it. The
//! adapters' init, targets, TIE/mask and merge are the lora module's (P7, P5a); this is only how the body wears them.
//!
//! An adapter on a looped module (layers 6-17) is ONE adapter worn on each of the three passes; its gradient sums over
//! the passes. `passes` narrows a site to some passes only, which is how the summing is proven.
//!
//! Names fail closed: an adapter comes in by its module's name, read through the lora module's one HF/TML table
//! (`lora::resolve_module`). A name that does not resolve, a name given twice, or a shape its config does not have is
//! refused before a walk begins. A site's out and in are its projection's at its layer (`Adapter::dims`, read from its
//! config): q [nh hd, hidden], k and v [nkv hd, hidden], o [hidden, nh hd].

use crate::lora::expert::ExpertProj;
use crate::lora::{resolve_module, resolve_module_for_layers, LoraLinear, MaskedLora, Proj, SharedAExpertLora};

use super::config::Config;
use super::BodyError;

/// One attention LoRA site (named for o_proj, the first one worn); `proj` is which of q, k, v, o it adds to:
/// its path is added to that projection's linear output before anything after it reads it.
#[derive(Clone, Debug)]
pub struct OprojLora {
    pub proj: Proj,
    pub layer: usize,
    pub r: usize,
    pub alpha: f64,
    /// `[r, in]`
    pub a: Vec<f64>,
    /// `[out, r]`
    pub b: Vec<f64>,
    /// the masked delta `(1 - M) . (s B A)` `[out, in]`, already scaled (P7's TIE/mask over base-claim): when present the
    /// walk wears this dense delta and the factors are the record of what made it
    pub masked: Option<Vec<f64>>,
    /// 1 - M over `[out, in]`, beside `masked`: where the delta may write. The tape walks the masked form as
    /// `free . (s B A)`, so the gradient reaches A and B only through these coordinates (P7, magnitude-mask)
    pub free: Option<Vec<bool>>,
    /// loop passes (1-based) that wear it; empty = every pass (and the one visit of an unlooped layer)
    pub passes: Vec<usize>,
}

impl OprojLora {
    /// an o_proj site
    pub fn new(layer: usize, r: usize, alpha: f64, a: Vec<f64>, b: Vec<f64>) -> OprojLora {
        OprojLora::at(Proj::O, layer, r, alpha, a, b)
    }

    /// a site on `proj` at `layer`
    pub fn at(proj: Proj, layer: usize, r: usize, alpha: f64, a: Vec<f64>, b: Vec<f64>) -> OprojLora {
        OprojLora { proj, layer, r, alpha, a, b, masked: None, free: None, passes: Vec::new() }
    }

    pub fn scale(&self) -> f64 {
        self.alpha / self.r as f64
    }

    pub fn worn_on(&self, layer: usize, pass: usize) -> bool {
        self.layer == layer && (self.passes.is_empty() || self.passes.contains(&pass))
    }
}

/// The site a lora-module adapter names: its layer and projection, or a refusal naming why.
fn site_of(name: &str) -> Result<(usize, Proj), BodyError> {
    resolve_module(name).map_err(|e| BodyError::Adapter(format!("{name}: {e}")))
}

fn site_of_for_layers(name: &str, max_layers: usize) -> Result<(usize, Proj), BodyError> {
    resolve_module_for_layers(name, max_layers).map_err(|e| BodyError::Adapter(format!("{name}: {e}")))
}

fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}

#[derive(Clone, Debug, Default)]
pub struct Adapter {
    pub o_proj: Vec<OprojLora>,
    /// P5a's shared-A expert LoRA: built off; on only when `SharedAExpertLora::wear` read a witness of its own domains
    pub experts: Option<SharedAExpertLora>,
}

impl Adapter {
    /// Attention LoRA from the lora module's LoRALinear, each by its module's name (TML or HF). A bare adapter (scale
    /// 0) is worn at scale 0.
    pub fn from_lora(linears: &[LoraLinear]) -> Result<Adapter, BodyError> {
        let mut ad = Adapter::default();
        for l in linears {
            let (layer, proj) = site_of(&l.name)?;
            let alpha = if l.is_bare() { 0.0 } else { l.alpha as f64 };
            ad.push(OprojLora::at(proj, layer, l.r, alpha, f64s(&l.a.data), f64s(&l.b.data)), &l.name)?;
        }
        Ok(ad)
    }

    /// Attention LoRA from `LoraLinear`s against an explicit decoder depth `n_layers` (supports deeper models such as
    /// non-looped Inkling-2-Small in addition to 24-layer Inkling-2-Mini).
    pub fn from_lora_for_layers(linears: &[LoraLinear], n_layers: usize) -> Result<Adapter, BodyError> {
        let mut ad = Adapter::default();
        for l in linears {
            let (layer, proj) = site_of_for_layers(&l.name, n_layers)?;
            let alpha = if l.is_bare() { 0.0 } else { l.alpha as f64 };
            ad.push(OprojLora::at(proj, layer, l.r, alpha, f64s(&l.a.data), f64s(&l.b.data)), &l.name)?;
        }
        Ok(ad)
    }

    /// Attention LoRA in P7's masked-delta form over base-claim (TIE/mask, magnitude-mask): each worn as its effective delta,
    /// so a coordinate an earlier teaching claims is never moved, and its gradient on the tape reaches only its free
    /// coordinates. Its claim stack was read when the MaskedLora was made; a module the stack did not hold was refused
    /// there.
    pub fn from_masked<'m>(masked: impl IntoIterator<Item = &'m MaskedLora>) -> Result<Adapter, BodyError> {
        let mut ad = Adapter::default();
        for m in masked {
            let l = m.lora();
            let (layer, proj) = site_of(&l.name)?;
            let mut s = OprojLora::at(proj, layer, l.r, l.alpha as f64, f64s(&l.a.data), f64s(&l.b.data));
            s.masked = Some(f64s(&m.effective_delta().data));
            s.free = Some(m.free().to_vec());
            ad.push(s, &l.name)?;
        }
        Ok(ad)
    }

    fn push(&mut self, s: OprojLora, name: &str) -> Result<(), BodyError> {
        if self.o_proj.iter().any(|o| o.proj == s.proj && o.layer == s.layer && o.passes == s.passes) {
            return Err(BodyError::Adapter(format!("{name}: layer {} is named twice", s.layer)));
        }
        self.o_proj.push(s);
        Ok(())
    }

    /// Every site read against its config before a walk: a layer it has, `a [r, in]`, `b [out, r]`, a masked delta
    /// `[out, in]`, passes a loop it walks; an expert LoRA read for its experts' shape.
    pub fn check(&self, c: &Config) -> Result<(), BodyError> {
        for s in &self.o_proj {
            if s.layer >= c.num_hidden_layers {
                return Err(BodyError::Adapter(format!("o_proj LoRA at layer {}: model has {}", s.layer, c.num_hidden_layers)));
            }
            let (out, inn) = Adapter::dims(c, s.proj, s.layer);
            let what = s.proj.tml();
            if s.r == 0 || s.a.len() != s.r * inn || s.b.len() != out * s.r {
                return Err(BodyError::Adapter(format!(
                    "{what} LoRA at layer {}: a {} b {} for r {} over [{out}, {inn}]",
                    s.layer,
                    s.a.len(),
                    s.b.len(),
                    s.r
                )));
            }
            let wrong = |n: Option<usize>| n.is_some_and(|n| n != out * inn);
            if wrong(s.masked.as_ref().map(Vec::len)) || wrong(s.free.as_ref().map(Vec::len)) {
                return Err(BodyError::Adapter(format!("{what} masked delta at layer {} is not [{out}, {inn}]", s.layer)));
            }
            let looped = c.is_looped(s.layer);
            if s.passes.iter().any(|&p| !looped || p == 0 || p > c.loop_num_passes) {
                return Err(BodyError::Adapter(format!("o_proj LoRA at layer {}: passes {:?}", s.layer, s.passes)));
            }
        }
        if let Some(x) = self.experts.as_ref().filter(|x| x.is_on()) {
            let want = c.expert_shape();
            if x.shape() != Some(&want) {
                return Err(BodyError::Adapter(format!("expert LoRA read for {:?}, its experts are {want:?}", x.shape())));
            }
        }
        Ok(())
    }

    /// `(out, in)` of `proj` at `layer` in its config
    pub fn dims(c: &Config, proj: Proj, layer: usize) -> (usize, usize) {
        let (nh, nkv, hd) = c.attn_shape(layer);
        match proj {
            Proj::Q => (nh * hd, c.hidden_size),
            Proj::K | Proj::V => (nkv * hd, c.hidden_size),
            Proj::O => (c.hidden_size, nh * hd),
            Proj::Rel => (nh * c.d_rel, c.hidden_size),
            Proj::Gate => (nh * hd, c.hidden_size),
            Proj::Sink => (nh, c.hidden_size),
        }
    }

    /// the sites worn on `proj` at this visit
    pub fn on(&self, proj: Proj, layer: usize, pass: usize) -> impl Iterator<Item = &OprojLora> {
        self.o_proj.iter().filter(move |s| s.proj == proj && s.worn_on(layer, pass))
    }

    pub fn o_proj_on(&self, layer: usize, pass: usize) -> impl Iterator<Item = &OprojLora> {
        self.on(Proj::O, layer, pass)
    }

    /// The expert LoRA where a witness lit this layer; None when off (no witness) or the layer is unlit.
    pub fn experts_on(&self, layer: usize) -> Option<&SharedAExpertLora> {
        self.experts.as_ref().filter(|x| x.is_on() && x.proj(layer, ExpertProj::GateUp).is_some())
    }

    /// Whether anything is worn at this visit (the first such visit is where the bare walk forks from the policy's).
    pub fn acts_at(&self, layer: usize, pass: usize) -> bool {
        self.o_proj.iter().any(|s| s.worn_on(layer, pass)) || self.experts_on(layer).is_some()
    }
}
