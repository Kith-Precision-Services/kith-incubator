//! Its safetensors read by TML names and held as its door holds them, each name converted exactly as transformers
//! 5.24.1 converts it (the Python reference, `inkling2_loop_text`): the result is a registry keyed by the names
//! transformers gives its parameters (`model.layers.N.self_attn.o_proj.linear.weight`, `lm_head.weight`, ...), so
//! every held tensor is read against the door's own by name.
//!
//! A key this loader does not know is refused: a checkpoint revision that adds a tensor fails here, never runs a layer
//! without it. Keys the trainer does not wear (the vision tower, the MTP heads) are named and counted, never dropped
//! silently; their files stay proven.

use std::collections::BTreeMap;

use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

use super::dequant;
use super::f32_map;
use super::held::{Held, Tensor};
use super::prove::Proof;
use super::BodyError;

/// Its registry: HF parameter name -> held tensor, plus what was read and not worn.
pub struct Registry {
    pub tensors: BTreeMap<String, Tensor>,
    pub not_worn: Vec<String>,
    /// TML names held F32 because the file stores an attention weight in F32 (the Python reference)
    pub restored_f32: Vec<String>,
}

/// the Python reference (the map's `f32_layer_restore.restore_key`, read against this by f32_map's tests): `^model\.llm\.layers\.(\d+)\.attn\.(w[qkvo]_[a-z]{2})\.weight$` stored F32 is worn F32.
pub(super) fn restore_f32_key(tml: &str) -> bool {
    let Some(rest) = tml.strip_prefix("model.llm.layers.") else { return false };
    let Some((n, rest)) = rest.split_once('.') else { return false };
    if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let Some(w) = rest.strip_prefix("attn.").and_then(|r| r.strip_suffix(".weight")) else { return false };
    let b = w.as_bytes();
    b.len() == 5 && b[0] == b'w' && b"qkvo".contains(&b[1]) && b[2] == b'_' && b[3..].iter().all(u8::is_ascii_lowercase)
}

fn floats(view: &TensorView<'_>, name: &str) -> Result<Vec<f32>, BodyError> {
    let d = view.data();
    Ok(match view.dtype() {
        Dtype::F32 => d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        Dtype::BF16 => d.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        Dtype::F16 => d.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        other => return Err(BodyError::Load(format!("{name}: {other:?} is not a float tensor its door reads as one"))),
    })
}

/// Held as the door holds it: F32 where its F32 map keeps it or restored, else bf16 (a BF16 file tensor keeps its exact
/// bits).
fn hold(view: &TensorView<'_>, tml: &str, hf: &str, shape: Vec<usize>, keep_f32: &[&str], restored: &mut Vec<String>) -> Result<Tensor, BodyError> {
    let keep = f32_map::kept_by(keep_f32, hf).is_some();
    let restore = view.dtype() == Dtype::F32 && restore_f32_key(tml);
    if restore {
        restored.push(tml.to_string());
    }
    if view.dtype() == Dtype::BF16 && !keep && !restore {
        let bits = view.data().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        return Ok(Tensor { shape, data: Held::Bf16(bits) });
    }
    let v = floats(view, tml)?;
    Ok(if keep || restore { Tensor::f32(shape, v) } else { Tensor::bf16_from(shape, &v) })
}

/// One TML key under `model.llm.layers.N.` -> its HF suffix under `model.layers.N.`, or None when not a plain rename.
fn layer_rename(rest: &str) -> Option<String> {
    const PLAIN: [(&str, &str); 24] = [
        ("attn.wq_du.weight", "self_attn.q_proj.linear.weight"),
        ("attn.wk_dv.weight", "self_attn.k_proj.linear.weight"),
        ("attn.wv_dv.weight", "self_attn.v_proj.linear.weight"),
        ("attn.k_sconv.weight", "self_attn.k_proj.sconv.conv1d.weight"),
        ("attn.v_sconv.weight", "self_attn.v_proj.sconv.conv1d.weight"),
        ("attn.k_sconv.static_w", "self_attn.k_proj.sconv.static_weight"),
        ("attn.v_sconv.static_w", "self_attn.v_proj.sconv.static_weight"),
        ("attn.k_sconv.weight_proj", "self_attn.k_proj.sconv.weight_proj.weight"),
        ("attn.v_sconv.weight_proj", "self_attn.v_proj.sconv.weight_proj.weight"),
        ("attn.rel_logits_proj.proj", "self_attn.relative_position_bias.proj"),
        ("attn.wr_du.weight", "self_attn.relative_position_bias.linear.weight"),
        ("attn.q_l2_clip.scale", "self_attn.q_proj.norm.scale"),
        ("attn.rel_l2_clip.scale", "self_attn.relative_position_bias.norm.scale"),
        ("attn.wo_ud.weight", "self_attn.o_proj.linear.weight"),
        ("attn.gate_attn.weight", "self_attn.o_proj.gate_proj.weight"),
        ("attn.attn_sink_proj.weight", "self_attn.sink_proj.weight"),
        ("attn_sconv.weight", "post_attention_convolution.conv1d.weight"),
        ("mlp_sconv.weight", "post_mlp_convolution.conv1d.weight"),
        ("attn_norm.weight", "input_layernorm.weight"),
        ("mlp_norm.weight", "post_attention_layernorm.weight"),
        ("q_input_norm.weight", "q_input_layernorm.weight"),
        ("k_input_norm.weight", "k_input_layernorm.weight"),
        ("v_input_norm.weight", "v_input_layernorm.weight"),
        ("mlp.gate.weight", "mlp.gate.weight"),
    ];
    if rest == "mlp.gate.bias" {
        return Some("mlp.gate.e_score_correction_bias".into());
    }
    if let Some((_, hf)) = PLAIN.iter().find(|(t, _)| *t == rest) {
        return Some((*hf).to_string());
    }
    let c = rest.strip_prefix("controllers.")?;
    let (who, field) = c.split_once('.')?;
    let gate = match who {
        "attn" => "q_message_gate",
        "k" => "k_message_gate",
        "v" => "v_message_gate",
        "mlp" => "mlp_message_gate",
        _ => return None,
    };
    let proj = match field {
        "down_weight" => "down_proj.weight",
        "gain_weight" => "message_gate_proj.weight",
        "forget_weight" => "forget_gate_proj.weight",
        _ => return None,
    };
    Some(format!("{gate}.{proj}"))
}

fn not_worn(name: &str) -> bool {
    name.starts_with("model.visual.") || name.starts_with("mtp.") || name.starts_with("model.mtp.") || name.contains(".mtp.")
}

struct Views<'a> {
    by_name: BTreeMap<String, TensorView<'a>>,
}

impl<'a> Views<'a> {
    fn take(&mut self, name: &str) -> Option<TensorView<'a>> {
        self.by_name.remove(name)
    }
}

/// Its experts (`w13` gate_up, interleaved; `w2` down) dequantized and held in bf16, by their companions' presence.
fn experts(views: &mut Views<'_>, base: &str, interleave: bool) -> Result<Option<Tensor>, BodyError> {
    let Some(w) = views.take(&format!("{base}_weight")) else { return Ok(None) };
    let scale = views.take(&format!("{base}_weight_scale"));
    let amax = views.take(&format!("{base}_weight_amax"));
    let denom = views.take(&format!("{base}_weight_outer_scale_denominator"));
    let s = w.shape().to_vec();
    if s.len() != 3 {
        return Err(BodyError::Load(format!("{base}_weight: shape {s:?} is not [experts, rows, cols]")));
    }
    let (e, rows) = (s[0], s[1]);
    let (cols, bits) = match (scale, amax, denom) {
        (Some(sc), Some(am), Some(de)) => {
            let cols = s[2] * 2;
            let bits = dequant::nvfp4(
                w.data(),
                sc.data(),
                &floats(&am, &format!("{base}_weight_amax"))?,
                &floats(&de, &format!("{base}_weight_outer_scale_denominator"))?,
                e,
                rows,
                cols,
            )?;
            (cols, bits)
        }
        (Some(sc), None, None) => (s[2], dequant::mxfp8(w.data(), sc.data(), e, rows, s[2])?),
        (None, None, None) => {
            let v = floats(&w, &format!("{base}_weight"))?;
            (s[2], v.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect())
        }
        _ => return Err(BodyError::Load(format!("{base}: a partial set of quantization companions"))),
    };
    let bits = if interleave { dequant::deinterleave_rows(&bits, e, rows, cols) } else { bits };
    Ok(Some(Tensor { shape: vec![e, rows, cols], data: Held::Bf16(bits) }))
}

/// Read every proven safetensors file of `proof` into its registry. `golden_f32` names the TML tensors its form stores
/// in F32 (the base-claim fold); each must be F32 in the file, or the load is refused rather than wear a narrowed fold.
pub fn read_registry(proof: &Proof, golden_f32: &[String], unpadded_vocab: usize) -> Result<Registry, BodyError> {
    read_registry_keeping(proof, golden_f32, unpadded_vocab, &f32_map::PATTERNS)
}

/// `read_registry` with the F32 patterns named: its map in the trainer, a map with one pattern dropped in the mutant
/// test that proves each pattern is load-bearing.
pub(super) fn read_registry_keeping(proof: &Proof, golden_f32: &[String], unpadded_vocab: usize, keep: &[&str]) -> Result<Registry, BodyError> {
    read_registry_as(proof, golden_f32, unpadded_vocab, keep, Experts::Held)
}

/// Where its routed experts go when its registry is read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Experts {
    /// dequantized and held bf16 in the registry (~49 GiB for the v1 fine-tune): `walk` reads them
    Held,
    /// named in the registry by their shape alone, no value held (`Body::experts_held` is false): only `walk_slid`
    /// walks such a body, its experts read a layer at a time by `stream_experts` into the slide
    Slid,
}

/// Its registry with its experts held or slid (`Experts`); every other tensor as `read_registry` holds it.
pub fn read_registry_slid(proof: &Proof, golden_f32: &[String], unpadded_vocab: usize) -> Result<Registry, BodyError> {
    read_registry_as(proof, golden_f32, unpadded_vocab, &f32_map::PATTERNS, Experts::Slid)
}

fn parse(proof: &Proof) -> Result<Vec<(String, SafeTensors<'_>)>, BodyError> {
    let mut parsed = Vec::new();
    for f in &proof.files {
        if !f.name.ends_with(".safetensors") {
            continue;
        }
        let st = SafeTensors::deserialize(&f.map).map_err(|e| BodyError::Load(format!("{}: {e}", f.name)))?;
        parsed.push((f.name.clone(), st));
    }
    Ok(parsed)
}

/// The shape `experts` gives `base` once dequantized, read from its weight and companions alone (no value decoded):
/// `[experts, rows, cols]`, cols doubled for NVFP4's packed pairs. The companions are taken from `views` as `experts`
/// takes them.
fn expert_shape(views: &mut Views<'_>, base: &str) -> Result<Option<Vec<usize>>, BodyError> {
    let Some(w) = views.take(&format!("{base}_weight")) else { return Ok(None) };
    let companions = ["_weight_scale", "_weight_amax", "_weight_outer_scale_denominator"].map(|c| views.take(&format!("{base}{c}")).is_some());
    let s = w.shape().to_vec();
    if s.len() != 3 {
        return Err(BodyError::Load(format!("{base}_weight: shape {s:?} is not [experts, rows, cols]")));
    }
    let cols = match companions {
        [true, true, true] => s[2] * 2,
        [true, false, false] | [false, false, false] => s[2],
        _ => return Err(BodyError::Load(format!("{base}: a partial set of quantization companions"))),
    };
    Ok(Some(vec![s[0], s[1], cols]))
}

/// Its experts read a layer at a time, in layer order, `gate_up_proj` then `down_proj`, each dequantized exactly as
/// `read_registry` holds it (the one `experts`), for the slide to write or prove. Each item is `(layer, name, tensor)`;
/// only the item in hand is held.
pub fn stream_experts<'p>(proof: &'p Proof, layers: usize) -> Result<impl Iterator<Item = Result<(usize, &'static str, Tensor), BodyError>> + 'p, BodyError> {
    let parsed = parse(proof)?;
    let names: Vec<(String, usize)> = parsed.iter().enumerate().flat_map(|(i, (_, st))| st.names().into_iter().map(move |n| (n.to_string(), i))).collect();
    let parsed = std::rc::Rc::new(parsed);
    let names = std::rc::Rc::new(names);
    Ok((0..layers).flat_map(|l| [(l, "w13", "gate_up_proj", true), (l, "w2", "down_proj", false)]).map(move |(l, base, hf, inter)| {
        let base = format!("model.llm.layers.{l}.mlp.experts.{base}");
        let mut views = Views { by_name: BTreeMap::new() };
        for suffix in ["_weight", "_weight_scale", "_weight_amax", "_weight_outer_scale_denominator"] {
            let n = format!("{base}{suffix}");
            if let Some((_, i)) = names.iter().find(|(m, _)| *m == n) {
                let view = parsed[*i].1.tensor(&n).map_err(|e| BodyError::Load(format!("{n}: {e}")))?;
                views.by_name.insert(n, view);
            }
        }
        let t = experts(&mut views, &base, inter)?.ok_or_else(|| BodyError::Load(format!("{base}_weight: not in model weights")))?;
        Ok((l, hf, t))
    }))
}

/// Its experts read from its seat's GGUF (mini-v1.gguf: `blk.<l>.ffn_gate_up_exps.weight` and
/// `blk.<l>.ffn_down_exps.weight`, reference's MXFP4), a layer at a time in layer order, each dequantized by the one
/// `dequant::mxfp4` and held bf16. Exact: every finite MXFP4 value is a 4-bit code times a power of two, which bf16 holds
/// whole (the guard below stands so the claim is checked, not assumed); a non-finite value (an E8M0 scale past f32's range)
/// is refused by name, and a row whose length is not whole blocks of 32 (reference's own rule) is refused. The GGUF's gate_up rows are [gate; up] as its held
/// gate_up is (the Python reference, cos 0.992 against TML's), down `[experts, hidden, inter]`.
pub fn stream_experts_gguf<'m>(bytes: &'m [u8], layers: usize) -> Result<impl Iterator<Item = Result<(usize, &'static str, Tensor), BodyError>> + 'm, BodyError> {
    use crate::lora::gguf;
    let info = gguf::decode_any(bytes).map_err(|e| BodyError::Load(format!("its GGUF: {e}")))?;
    Ok((0..layers).flat_map(|l| [(l, "ffn_gate_up_exps", "gate_up_proj"), (l, "ffn_down_exps", "down_proj")]).map(move |(l, g, hf)| {
        let name = format!("blk.{l}.{g}.weight");
        let (raw, t) = info.raw(bytes, &name).map_err(|e| BodyError::Load(format!("its GGUF: {e}")))?;
        if t.dtype != gguf::TYPE_MXFP4 || t.ne.len() != 3 {
            return Err(BodyError::Load(format!("{name}: type {} with {} dims, not MXFP4 [cols, rows, experts]", t.dtype, t.ne.len())));
        }
        if t.ne[0] % 32 != 0 {
            return Err(BodyError::Load(format!("{name}: rows of {} values are not whole MXFP4 blocks of 32", t.ne[0])));
        }
        let shape: Vec<usize> = t.ne.iter().rev().map(|&d| d as usize).collect();
        let v = dequant::mxfp4(raw, shape.iter().product())?;
        let mut bits = Vec::with_capacity(v.len());
        for (i, &x) in v.iter().enumerate() {
            if !x.is_finite() {
                return Err(BodyError::Load(format!("{name}: value {i} is not finite (an E8M0 scale past f32), refused")));
            }
            let b = half::bf16::from_f32(x);
            if b.to_f32().to_bits() != x.to_bits() {
                return Err(BodyError::Load(format!("{name}: value {i} ({x:e}) is not exact in bf16, refused")));
            }
            bits.push(b.to_bits());
        }
        Ok((l, hf, Tensor { shape, data: Held::Bf16(bits) }))
    }))
}

fn read_registry_as(proof: &Proof, golden_f32: &[String], unpadded_vocab: usize, keep: &[&str], mode: Experts) -> Result<Registry, BodyError> {
    let parsed = parse(proof)?;
    let mut not_worn_keys = Vec::new();
    let mut views = Views { by_name: BTreeMap::new() };
    for (file, st) in &parsed {
        for (name, view) in st.tensors() {
            if file == "mtp.safetensors" || not_worn(&name) {
                not_worn_keys.push(name);
                continue;
            }
            if views.by_name.insert(name.clone(), view).is_some() {
                return Err(BodyError::Load(format!("{name}: stands in two files")));
            }
        }
    }
    for g in golden_f32 {
        match views.by_name.get(g) {
            None => return Err(BodyError::Load(format!("{g}: its base-claim fold is not in the body"))),
            Some(v) if v.dtype() != Dtype::F32 => {
                return Err(BodyError::Load(format!(
                    "{g}: stored {:?}; the base-claim fold is F32 end to end and is never worn narrowed",
                    v.dtype()
                )))
            }
            Some(_) => {}
        }
    }
    let mut out = BTreeMap::new();
    let mut restored = Vec::new();
    let names: Vec<String> = views.by_name.keys().cloned().collect();
    for tml in names {
        let Some(view) = views.take(&tml) else { continue }; // taken as an expert companion
        let shape = view.shape().to_vec();
        let Some(rest) = tml.strip_prefix("model.llm.") else {
            return Err(BodyError::Load(format!("{tml}: not a key of its text model (model.llm.*), refused")));
        };
        let (hf, tensor) = if rest == "unembed.weight" {
            let v = floats(&view, &tml)?;
            let cols = shape[1];
            if shape[0] < unpadded_vocab {
                return Err(BodyError::Load(format!("{tml}: {} rows, fewer than the unpadded vocab {unpadded_vocab}", shape[0])));
            }
            // Inkling2UnpadVocab: the first unpadded_vocab rows, in the head's parameter dtype (bf16)
            ("lm_head.weight".to_string(), Tensor::bf16_from(vec![unpadded_vocab, cols], &v[..unpadded_vocab * cols]))
        } else if rest == "embed.weight" {
            let hf = "model.embed_tokens.weight".to_string();
            let t = hold(&view, &tml, &hf, shape, keep, &mut restored)?;
            (hf, t)
        } else if rest == "embed_norm.weight" || rest == "norm.weight" {
            let hf = if rest == "norm.weight" { "model.norm.weight" } else { "model.embed_tokens.embed_norm.weight" };
            (hf.to_string(), hold(&view, &tml, hf, shape, keep, &mut restored)?)
        } else if rest == "attn_res.output_query" {
            let hf = "model.final_input.query";
            (hf.to_string(), hold(&view, &tml, hf, shape, keep, &mut restored)?)
        } else if let Some(i) = rest.strip_prefix("attn_res.attn_queries.") {
            let i: usize = i.parse().map_err(|_| BodyError::Load(format!("{tml}: not an index")))?;
            let hf = format!("model.layers.{}.attention_input.query", i + 1);
            let t = hold(&view, &tml, &hf, shape, keep, &mut restored)?;
            (hf, t)
        } else if let Some(i) = rest.strip_prefix("attn_res.mlp_queries.") {
            let i: usize = i.parse().map_err(|_| BodyError::Load(format!("{tml}: not an index")))?;
            let hf = format!("model.layers.{i}.mlp_input.query");
            let t = hold(&view, &tml, &hf, shape, keep, &mut restored)?;
            (hf, t)
        } else if rest == "middle_cycle_cross_pass_queries" || rest == "middle_cycle_cross_pass_kv_queries" {
            let other = if rest.contains("_kv_") { "queries" } else { "kv_queries" };
            let partner = views
                .take(&format!("model.llm.middle_cycle_cross_pass_{other}"))
                .ok_or_else(|| BodyError::Load(format!("{tml}: its partner middle_cycle_cross_pass_{other} is missing")))?;
            let (view, kv) = if rest.contains("_kv_") { (partner, view) } else { (view, partner) };
            let (q, kvq) = (floats(&view, &tml)?, floats(&kv, "middle_cycle_cross_pass_kv_queries")?);
            let (l2, h) = (shape[0], shape[1]);
            if kv.shape() != shape.as_slice() || l2 % 2 != 0 {
                return Err(BodyError::Load("middle_cycle_cross_pass queries: shapes disagree".into()));
            }
            // Inkling2LoopMergeMessageQueries: [query, mlp] and [key, value] of each loop layer -> [q, k, v, mlp]
            let mut m = Vec::with_capacity(q.len() * 2);
            for l in 0..l2 / 2 {
                for (src, row) in [(&q, 2 * l), (&kvq, 2 * l), (&kvq, 2 * l + 1), (&q, 2 * l + 1)] {
                    m.extend_from_slice(&src[row * h..(row + 1) * h]);
                }
            }
            let hf = "model.message_input.query";
            let shape = vec![l2 / 2, 4, h];
            let t = if f32_map::kept_by(keep, hf).is_some() { Tensor::f32(shape, m) } else { Tensor::bf16_from(shape, &m) };
            (hf.to_string(), t)
        } else if let Some(r) = rest.strip_prefix("layers.") {
            let (n, field) = r.split_once('.').ok_or_else(|| BodyError::Load(format!("{tml}: refused")))?;
            let n: usize = n.parse().map_err(|_| BodyError::Load(format!("{tml}: not a layer index")))?;
            if field == "mlp.experts.w13_weight" || field == "mlp.experts.w2_weight" {
                let (base, hf, inter) = if field.ends_with("w13_weight") {
                    ("w13", "gate_up_proj", true)
                } else {
                    ("w2", "down_proj", false)
                };
                views.by_name.insert(tml.clone(), view);
                let base = format!("model.llm.layers.{n}.mlp.experts.{base}");
                let t = match mode {
                    Experts::Held => experts(&mut views, &base, inter)?,
                    Experts::Slid => expert_shape(&mut views, &base)?.map(|shape| Tensor { shape, data: Held::Bf16(Vec::new()) }),
                }
                .ok_or_else(|| BodyError::Load(format!("{tml}: vanished")))?;
                (format!("model.layers.{n}.mlp.experts.{hf}"), t)
            } else if let Some(suffix) = layer_rename(field) {
                let hf = format!("model.layers.{n}.{suffix}");
                let t = hold(&view, &tml, &hf, shape, keep, &mut restored)?;
                (hf, t)
            } else {
                return Err(BodyError::Load(format!("{tml}: a key its loader does not know, refused")));
            }
        } else {
            return Err(BodyError::Load(format!("{tml}: a key its loader does not know, refused")));
        };
        if out.insert(hf.clone(), tensor).is_some() {
            return Err(BodyError::Load(format!("{hf}: two keys convert to it")));
        }
    }
    for g in golden_f32 {
        if !restored.contains(g) {
            return Err(BodyError::Load(format!("{g}: not held F32")));
        }
    }
    Ok(Registry { tensors: out, not_worn: not_worn_keys, restored_f32: restored })
}
