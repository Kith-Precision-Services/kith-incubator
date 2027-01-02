// SPDX-License-Identifier: Apache-2.0
//! The codec packed as one GGUF beside the rest of Biweave Full: both halves, every tensor, under upstream's own names.

use std::path::Path;

use anyhow::{bail, ensure, Result};
use serde_json::{json, Value};

use crate::lora::gguf::{self, RawTensor};

use super::codec::{Decoder, Encoder, BOOKS, CODES, HOP, RATE};
use super::store::{Kind, Store};
use super::wav::Clip;

/// What a pack keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    /// Upstream's own F32, byte for byte.
    Whole,
    /// Layer weights in F16; codebooks, norms, shifts and scales stay F32.
    Half,
}

/// Writes the pack, then reads it back and holds it to upstream's: every tensor's bytes (or its rounding), and a clip
/// taken through both.
pub fn codec(from: &Path, to: &Path, keep: Keep, clip: &Clip) -> Result<Value> {
    let up = Store::open(from)?;
    let source = gguf::sha256_file(from)?;
    let mut names: Vec<_> = up.names().collect();
    names.sort_by_key(|(_, e)| e.start);
    let halved = |name: &str, shape: &[usize]| keep == Keep::Half && shape.len() > 1 && !name.contains("codebook");
    let tensors = names
        .iter()
        .map(|(name, e)| {
            ensure!(e.kind == Kind::F32, "voice: {name} is {:?}, where upstream's codec is F32", e.kind);
            let ne = e.shape.iter().rev().map(|&d| d as u64).collect();
            let (dtype, bytes) = if halved(name, &e.shape) {
                let v = up.f32s(name, &e.shape)?;
                let h: Vec<half::f16> = v.into_iter().map(half::f16::from_f32).collect();
                ensure!(h.iter().all(|h| h.is_finite()), "voice: {name} does not fit F16");
                (gguf::TYPE_F16, h.iter().flat_map(|h| h.to_le_bytes()).collect())
            } else {
                (gguf::TYPE_F32, up.bytes(name)?.to_vec())
            };
            Ok(RawTensor { name: name.to_string(), ne, dtype, bytes })
        })
        .collect::<Result<Vec<_>>>()?;
    let text = |s: &str| gguf::Value::Str(s.into());
    let num = |n: usize| gguf::Value::U32(n as u32);
    let at = "qwen3_tts_codec";
    let kv: Vec<(String, gguf::Value)> = [
        ("general.architecture".into(), text(at)),
        ("general.name".into(), text("Qwen3-TTS-Tokenizer-12Hz")),
        ("general.license".into(), text("apache-2.0")),
        ("general.source.huggingface.repository".into(), text("Qwen/Qwen3-TTS-12Hz-1.7B-Base")),
        ("kps.biweave.format".into(), text("qwen3_tts_codec_v1")),
        ("kps.biweave.target".into(), text(if keep == Keep::Whole { "f32" } else { "f16" })),
        ("kps.biweave.source.file".into(), text("speech_tokenizer/model.safetensors")),
        ("kps.biweave.source.sha256".into(), text(&source)),
        (format!("{at}.sample_rate"), num(RATE as usize)),
        (format!("{at}.samples_per_frame"), num(HOP)),
        (format!("{at}.codebooks"), num(BOOKS)),
        (format!("{at}.codebook_size"), num(CODES)),
    ]
    .into();
    let sha = gguf::write_file_atomic(to, &gguf::encode_raw(&kv, &tensors))?;
    drop(tensors);

    let ours = Store::open(to)?;
    ensure!(ours.names().count() == names.len(), "voice: the pack lost a tensor");
    let mut same = 0;
    for (name, e) in &names {
        let p = ours.entry(name)?;
        ensure!(p.shape == e.shape, "voice: {name} came back as {:?}", p.shape);
        if p.kind == e.kind {
            ensure!(ours.bytes(name)? == up.bytes(name)?, "voice: {name} came back changed");
            same += 1;
        }
    }
    ensure!(keep == Keep::Half || same == names.len(), "voice: {same} of {} tensors came back", names.len());

    let clip = clip.at_rate(RATE);
    let codes = |s: &Store| Encoder::load(s, "encoder")?.encode(&clip.samples);
    let (a, b) = (codes(&up)?, codes(&ours)?);
    let agree = a.iter().flatten().zip(b.iter().flatten()).filter(|(a, b)| a == b).count();
    let sound = |s: &Store| Decoder::load(s, "decoder")?.decode(&a);
    let (sa, sb) = (sound(&up)?, sound(&ours)?);
    let power: f64 = sa.iter().map(|v| (*v as f64).powi(2)).sum();
    let apart: f64 = sa.iter().zip(&sb).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum();
    if keep == Keep::Whole && (agree != a.len() * BOOKS || sa != sb) {
        bail!("voice: the pack does not speak as upstream's file does");
    }
    Ok(json!({
        "file": to, "bytes": std::fs::metadata(to)?.len(), "sha256": sha, "keep": format!("{keep:?}"),
        "from": { "file": from, "sha256": source },
        "tensors": names.len(), "tensors_byte_for_byte": same,
        "clip_seconds": clip.seconds(), "codes_the_same": agree, "codes": a.len() * BOOKS,
        "samples_the_same": sa == sb, "signal_over_difference_db": if apart > 0.0 { Some(10.0 * (power / apart).log10()) } else { None },
    }))
}
