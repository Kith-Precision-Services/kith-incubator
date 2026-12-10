//! Its fused experts slid (P13's slide, R17, I5): each layer's gate_up and down written to the slide's memory-mapped
//! cache, proven equal to its loaded bytes, and brought to the device only for the call of the layer that reads them,
//! the next layer's pages asked for while this one computes. The expert math is the walk's; only where the bytes live
//! changes, so a slid walk is the held walk bit for bit.

use std::cell::RefCell;
use std::path::Path;

use crate::slide::{BuildReport, CpuDevice, Device, Dtype, LoadedTensor, Slide, SlideStats};

use super::body::Body;
use super::held::{Held, Tensor};
use super::load::{stream_experts, stream_experts_gguf};
use super::prove::Proof;
use super::BodyError;

/// The module and parameter names the slide files its experts under (`model.layers.<l>.mlp.experts` . `gate_up_proj`).
fn module(layer: usize) -> String {
    format!("model.layers.{layer}.mlp.experts")
}

pub(super) fn loaded(layer: usize, name: &str, t: &Tensor) -> LoadedTensor {
    let (dtype, bytes) = match &t.data {
        Held::F32(v) => (Dtype::F32, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        Held::Bf16(v) => (Dtype::Bf16, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
    };
    LoadedTensor { module: module(layer), name: name.to_string(), shape: t.shape.clone(), dtype, bytes }
}

pub(super) fn held(shape: &[usize], dtype: Dtype, bytes: &[u8]) -> Result<Tensor, String> {
    let data = match dtype {
        Dtype::F32 => Held::F32(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        Dtype::Bf16 => Held::Bf16(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()),
        Dtype::F16 => return Err("an f16 expert: its experts are held bf16 (or f32)".into()),
    };
    let t = Tensor { shape: shape.to_vec(), data };
    if t.len() != shape.iter().product::<usize>() {
        return Err(format!("{} values for {shape:?}", t.len()));
    }
    Ok(t)
}

pub struct SlidExperts {
    slide: RefCell<Slide<CpuDevice>>,
    layers: usize,
    pub report: BuildReport,
}

impl SlidExperts {
    /// Its experts written to (or proven against) the cache at `dir`, released to it. Every layer is one module.
    pub fn build(body: &Body, dir: &Path) -> Result<SlidExperts, BodyError> {
        let all = body.layers.iter().flat_map(|l| [loaded(l.idx, "gate_up_proj", &l.gate_up), loaded(l.idx, "down_proj", &l.down)]);
        let (slide, report) = Slide::build(CpuDevice::new(), dir, all).map_err(|e| BodyError::Load(format!("the slide: {e}")))?;
        let layers = body.layers.len();
        if slide.modules() != layers {
            return Err(BodyError::Load(format!("the slide holds {} expert modules, model weights {layers} layers", slide.modules())));
        }
        Ok(SlidExperts { slide: RefCell::new(slide), layers, report })
    }

    /// Its experts written to (or proven against) the cache at `dir` straight from its proven files, a layer at a time
    /// (`load::stream_experts`), for a body opened with its experts slid (`open_body_slid`): only the layer in hand is
    /// ever held, never its ~49 GiB of experts at once. Each tensor's shape must be the one model weights names.
    pub fn build_streamed(body: &Body, proof: &Proof, dir: &Path) -> Result<SlidExperts, BodyError> {
        Self::build_from(body, stream_experts(proof, body.layers.len())?, dir)
    }

    /// Its experts from its seat's GGUF (`bytes`, LoopMoe-v1.gguf's MXFP4, `load::stream_experts_gguf`, dequantized exact),
    /// written to (or proven against) the cache at `dir` a layer at a time: L7's arm, beside the BF16 arm's own cache.
    pub fn build_streamed_gguf(body: &Body, bytes: &[u8], dir: &Path) -> Result<SlidExperts, BodyError> {
        Self::build_from(body, stream_experts_gguf(bytes, body.layers.len())?, dir)
    }

    /// The one streamed build: each `(layer, name, tensor)` held to the shape model weights names, the first fault returned.
    fn build_from(body: &Body, stream: impl Iterator<Item = Result<(usize, &'static str, Tensor), BodyError>>, dir: &Path) -> Result<SlidExperts, BodyError> {
        let layers = body.layers.len();
        let fault: RefCell<Option<BodyError>> = RefCell::new(None);
        let all = stream.map_while(|item| {
            let got = item.and_then(|(l, name, t)| {
                let want = if name == "gate_up_proj" { &body.layers[l].gate_up.shape } else { &body.layers[l].down.shape };
                if &t.shape != want {
                    return Err(BodyError::Load(format!("layer {l} {name}: streamed {:?}, model weights names {want:?}", t.shape)));
                }
                Ok(loaded(l, name, &t))
            });
            match got {
                Ok(x) => Some(x),
                Err(e) => {
                    *fault.borrow_mut() = Some(e);
                    None
                }
            }
        });
        let built = Slide::build(CpuDevice::new(), dir, all);
        if let Some(e) = fault.into_inner() {
            return Err(e);
        }
        let (slide, report) = built.map_err(|e| BodyError::Load(format!("the slide: {e}")))?;
        if slide.modules() != layers {
            return Err(BodyError::Load(format!("the slide holds {} expert modules, model weights {layers} layers", slide.modules())));
        }
        Ok(SlidExperts { slide: RefCell::new(slide), layers, report })
    }

    /// Layer `layer`'s experts brought for `f` and freed when it returns; the next layer's pages asked for meanwhile.
    pub(crate) fn with<R>(&self, layer: usize, f: impl FnOnce(&Tensor, &Tensor) -> R) -> Result<R, BodyError> {
        let ahead = (layer + 1 < self.layers).then_some(layer + 1);
        let mut s = self.slide.borrow_mut();
        let got = s.call_ahead(layer, ahead, |e| {
            let take = |n: &str| -> Result<Tensor, String> {
                let (b, shape, dtype) = e.get(n).ok_or_else(|| format!("{}: no {n}", e.module))?;
                held(shape, dtype, b.as_bytes())
            };
            match (take("gate_up_proj"), take("down_proj")) {
                (Ok(gu), Ok(dn)) => Ok(f(&gu, &dn)),
                (Err(x), _) | (_, Err(x)) => Err(x),
            }
        });
        got.map_err(|e| BodyError::Walk(format!("the slide, layer {layer}: {e}")))?.map_err(BodyError::Walk)
    }

    pub fn stats(&self) -> SlideStats {
        self.slide.borrow().stats()
    }

    /// modules' copies on the device now (0 between calls)
    pub fn out_now(&self) -> usize {
        self.slide.borrow().out_now()
    }

    /// bytes of device copies alive now, and the most ever alive at once
    pub fn device_bytes(&self) -> (u64, u64) {
        let s = self.slide.borrow();
        (s.device().live_bytes(), s.device().most_live)
    }
}
