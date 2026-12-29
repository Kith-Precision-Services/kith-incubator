// SPDX-License-Identifier: Apache-2.0
//! What the drafter learns from: the target's own embeddings and head, and walks captured by
//! `annul_muse_solospec_cache --per-row` (taps, tokens, and the target's distribution at every supervised position).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use rand_chacha::rand_core::Rng;
use rand_chacha::ChaCha8Rng;
use safetensors::SafeTensors;
use serde::Deserialize;

use super::model::{Shape, Window};
use crate::glimmer::exl3::dequant_q6_k;
use crate::lora::gguf::{TYPE_BF16, TYPE_F16, TYPE_F32, TYPE_Q6_K, TYPE_Q8_0};
use crate::nemochonk::D2tMap;

/// The served target's token embeddings and lm_head, read row by row from its GGUF.
pub struct Mouth {
    map: Mmap,
    embd: (usize, u32),
    head: (usize, u32),
    d: usize,
    vocab: usize,
}

fn row_bytes(ty: u32, d: usize) -> Result<usize> {
    Ok(match ty {
        TYPE_Q6_K => {
            if !d.is_multiple_of(256) {
                bail!("Q6_K row width {d} is not a multiple of 256");
            }
            (d / 256).checked_mul(210).ok_or_else(|| anyhow!("Q6_K row_bytes overflow"))?
        }
        TYPE_Q8_0 => {
            if !d.is_multiple_of(32) {
                bail!("Q8_0 row width {d} is not a multiple of 32");
            }
            (d / 32).checked_mul(34).ok_or_else(|| anyhow!("Q8_0 row_bytes overflow"))?
        }
        TYPE_BF16 | TYPE_F16 => d.checked_mul(2).ok_or_else(|| anyhow!("16-bit row_bytes overflow"))?,
        TYPE_F32 => d.checked_mul(4).ok_or_else(|| anyhow!("F32 row_bytes overflow"))?,
        _ => bail!("embedding of GGUF type {ty}: Q6_K, Q8_0, BF16, F16, or F32"),
    })
}

fn decode_row(ty: u32, raw: &[u8], d: usize) -> Result<Vec<f32>> {
    Ok(match ty {
        TYPE_Q6_K => dequant_q6_k(raw, d)?,
        TYPE_Q8_0 => raw
            .chunks_exact(34)
            .flat_map(|b| {
                let s = f16::from_le_bytes([b[0], b[1]]).to_f32();
                b[2..].iter().map(move |q| s * f32::from(*q as i8)).collect::<Vec<_>>()
            })
            .collect(),
        TYPE_F16 => raw.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        TYPE_F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        _ => raw.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
    })
}

impl Mouth {
    pub fn open(path: &Path, shape: &Shape) -> Result<Mouth> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let map = unsafe { Mmap::map(&file) }?;
        let mut c = Cursor { b: &map, at: 0 };
        if c.take(4)? != b"GGUF" {
            bail!("{} is not GGUF", path.display());
        }
        c.u32()?;
        let (nt, nk) = (c.u64()?, c.u64()?);
        let mut align = 32usize;
        for _ in 0..nk {
            let key = c.string()?;
            let ty = c.u32()?;
            let v = c.value(ty)?;
            if key == "general.alignment" {
                align = usize::try_from(v).context("general.alignment overflow")?;
            }
        }
        if align == 0 || !align.is_power_of_two() {
            bail!("invalid general.alignment={align} in {}", path.display());
        }
        let mut found = HashMap::new();
        for _ in 0..nt {
            let name = c.string()?;
            let nd = c.u32()?;
            let dims = (0..nd).map(|_| c.u64()).collect::<Result<Vec<_>>>()?;
            let (ty, off) = (c.u32()?, c.u64()?);
            if name == "token_embd.weight" || name == "output.weight" {
                if dims.first() != Some(&(shape.d as u64)) || dims.get(1).is_none_or(|v| (*v as usize) < shape.v) {
                    bail!("{name} is {dims:?}; the drafter wants [{}, at least {}]", shape.d, shape.v);
                }
                let off_usize = usize::try_from(off).with_context(|| format!("{name} offset overflow"))?;
                found.insert(name, (off_usize, ty));
            }
        }
        let rem = c.at & (align - 1);
        let base = if rem == 0 {
            c.at
        } else {
            c.at.checked_add(align - rem)
                .ok_or_else(|| anyhow!("GGUF data base alignment overflow"))?
        };
        let get = |n: &str| -> Result<(usize, u32)> {
            let (off, ty) = *found.get(n).ok_or_else(|| anyhow!("{} has no {n}", path.display()))?;
            let rb = row_bytes(ty, shape.d)?;
            let span = shape.v.checked_mul(rb).ok_or_else(|| anyhow!("{n} byte span overflow"))?;
            let start = base.checked_add(off).ok_or_else(|| anyhow!("{n} start offset overflow"))?;
            let end = start.checked_add(span).ok_or_else(|| anyhow!("{n} end offset overflow"))?;
            if end > map.len() {
                bail!("{n} runs past the end of {}", path.display());
            }
            Ok((start, ty))
        };
        let embd = get("token_embd.weight")?;
        let head = if found.contains_key("output.weight") {
            get("output.weight")?
        } else {
            embd
        };
        Ok(Mouth { embd, head, d: shape.d, vocab: shape.v, map })
    }

    fn row(&self, t: (usize, u32), i: usize) -> Result<Vec<f32>> {
        if i >= self.vocab {
            bail!("token id {i} out of bounds for vocab {}", self.vocab);
        }
        let n = row_bytes(t.1, self.d)?;
        let off = i.checked_mul(n).ok_or_else(|| anyhow!("row offset overflow"))?;
        let start = t.0.checked_add(off).ok_or_else(|| anyhow!("row start overflow"))?;
        let end = start.checked_add(n).ok_or_else(|| anyhow!("row end overflow"))?;
        let slice = self.map.get(start..end).ok_or_else(|| anyhow!("row {i} past EOF"))?;
        decode_row(t.1, slice, self.d)
    }

    pub fn embed(&self, tok: u32) -> Result<Vec<f32>> {
        self.row(self.embd, tok as usize)
    }

    pub fn head_bf16(&self, lo: usize, hi: usize) -> Result<Vec<u16>> {
        let n = std::thread::available_parallelism().map_or(4, |n| n.get());
        let step = (hi - lo).div_ceil(n);
        std::thread::scope(|s| {
            let hs: Vec<_> = (lo..hi)
                .step_by(step.max(1))
                .map(|a| {
                    s.spawn(move || -> Result<Vec<u16>> {
                        let mut v = Vec::with_capacity(step * self.d);
                        for i in a..(a + step).min(hi) {
                            v.extend(self.row(self.head, i)?.into_iter().map(|x| bf16::from_f32(x).to_bits()));
                        }
                        Ok(v)
                    })
                })
                .collect();
            let mut out = Vec::with_capacity((hi - lo) * self.d);
            for h in hs {
                out.extend(h.join().map_err(|_| anyhow!("head decode thread fell"))??);
            }
            Ok(out)
        })
    }

    /// Decode only the specified target row IDs from `output.weight` into BF16 (`[ids.len(), d]`).
    pub fn head_bf16_indexed(&self, ids: &[u32]) -> Result<Vec<u16>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let n = std::thread::available_parallelism().map_or(4, |n| n.get());
        let step = ids.len().div_ceil(n).max(1);
        std::thread::scope(|s| {
            let hs: Vec<_> = ids
                .chunks(step)
                .map(|chunk| {
                    s.spawn(move || -> Result<Vec<u16>> {
                        let mut v = Vec::with_capacity(chunk.len() * self.d);
                        for &id in chunk {
                            v.extend(
                                self.row(self.head, id as usize)?
                                    .into_iter()
                                    .map(|x| bf16::from_f32(x).to_bits()),
                            );
                        }
                        Ok(v)
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(ids.len() * self.d);
            for h in hs {
                out.extend(h.join().map_err(|_| anyhow!("indexed head decode thread fell"))??);
            }
            Ok(out)
        })
    }
}

struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self.b.get(self.at..self.at + n).ok_or_else(|| anyhow!("GGUF header ends early"))?;
        self.at += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    /// A metadata value; integers come back, everything else is stepped over as 0.
    fn value(&mut self, ty: u32) -> Result<u64> {
        Ok(match ty {
            0 | 1 | 7 => u64::from(self.take(1)?[0]),
            2 | 3 => u64::from(u16::from_le_bytes(self.take(2)?.try_into()?)),
            4 | 5 | 6 => u64::from(self.u32()?),
            10..=12 => self.u64()?,
            8 => {
                self.string()?;
                0
            }
            9 => {
                let (et, n) = (self.u32()?, self.u64()?);
                for _ in 0..n {
                    self.value(et)?;
                }
                0
            }
            _ => bail!("GGUF metadata type {ty}"),
        })
    }
}

/// One generated turn: its tokens are `ids[start..end]`, sampled under `seed`.
#[derive(Clone, Debug, Deserialize)]
pub struct Turn {
    pub start: usize,
    pub end: usize,
    #[serde(default)]
    pub seed: Option<u64>,
}

#[derive(Deserialize)]
struct RowMeta {
    file: String,
    p0: usize,
    n_pos: usize,
    tap_start: usize,
    #[serde(default)]
    turns: Vec<Turn>,
    #[serde(default)]
    walk: String,
    #[serde(default)]
    split: String,
}

#[derive(Deserialize)]
struct CacheMeta {
    tap_layer_ids: Vec<usize>,
    hidden_size: usize,
    top_k: usize,
    rows: Vec<RowMeta>,
}

/// Top-k mass in descending order, cut to the smallest set holding `top_p` of it and renormalised, as the target samples.
pub fn nucleus(ps: &mut [f32], top_p: f32) {
    let all: f32 = ps.iter().sum();
    if all <= 0.0 {
        return;
    }
    let mut cum = 0.0;
    for p in ps.iter_mut() {
        let q = *p / all;
        *p = if cum < top_p { q } else { 0.0 };
        cum += q;
    }
    let z: f32 = ps.iter().sum();
    if z > 0.0 {
        ps.iter_mut().for_each(|p| *p /= z);
    }
}

/// Remap a `Window`'s teacher top-k target IDs from full target vocabulary into compact `d2t`
/// draft indices `[0..K)`. Out-of-vocabulary entries are masked (`tp = 0`), surviving in-vocab
/// probabilities are renormalized to sum to `1.0` (exact for CE/TV loss gradients), and each
/// slot's row weight `wt[r]` is scaled by its surviving in-vocab mass (masking fully-OOV slots).
pub fn remap_window_d2t(w: &Window, d2t: &D2tMap) -> Window {
    let t = w.wt.len();
    let k = if t > 0 { w.ti.len() / t } else { 0 };
    let mut ti = vec![0u32; w.ti.len()];
    let mut tp = vec![0.0f32; w.tp.len()];
    let mut wt = vec![0.0f32; t];
    for r in 0..t {
        if w.wt[r] <= 0.0 {
            continue;
        }
        let mut mass = 0.0f64;
        for j in 0..k {
            let idx = r * k + j;
            let p = w.tp[idx];
            if p <= 0.0 {
                continue;
            }
            if let Some(did) = d2t.target_to_draft(w.ti[idx]) {
                ti[idx] = did;
                tp[idx] = p;
                mass += f64::from(p);
            }
        }
        if mass > 1e-7 {
            let inv = (1.0 / mass) as f32;
            for j in 0..k {
                tp[r * k + j] *= inv;
            }
            wt[r] = w.wt[r] * (mass as f32).min(1.0);
        }
    }
    Window {
        ti,
        tp,
        wt,
        ..w.clone()
    }
}

/// A captured walk. Positions are the walk's own; taps are held for `tap_start..cap`, target distributions for `p0..cap`.
pub struct Row {
    map: Mmap,
    /// Where each tap layer's rows begin; empty when the row holds the projected context instead.
    taps: Vec<usize>,
    /// The drafter's own `hidden_norm(fc(taps))` in 8 bits, and its scale per 32 values.
    ctx: Option<(usize, usize)>,
    pub ids: Vec<u32>,
    pub mask: Vec<bool>,
    top_ids: usize,
    top_p: usize,
    pub p0: usize,
    pub cap: usize,
    pub tap_start: usize,
    pub turns: Vec<Turn>,
    pub walk: String,
    pub split: String,
    /// The cache directory it came from, in the order given.
    pub batch: usize,
    k: usize,
}

/// Reject absolute paths, parent-directory (`..`), current-dir (`.`), or Windows prefixes in cache row paths.
pub(crate) fn validate_rel_cache_file(rel: &str) -> Result<()> {
    if rel.is_empty() || rel.contains('\0') {
        bail!("cache row file path must be non-empty and contain no NUL bytes");
    }
    let p = Path::new(rel);
    let mut count = 0usize;
    for comp in p.components() {
        match comp {
            std::path::Component::Normal(_) => count += 1,
            _ => bail!("cache row file path {rel:?} must be a relative path with normal components only"),
        }
    }
    if count == 0 {
        bail!("cache row file path {rel:?} has no filename component");
    }
    Ok(())
}

impl Row {
    fn open(dir: &Path, m: RowMeta, layers: &[usize], d: usize, k: usize, vocab: usize, batch: usize) -> Result<Row> {
        validate_rel_cache_file(&m.file)?;
        let p = dir.join(&m.file);
        let file = File::open(&p).with_context(|| format!("open {}", p.display()))?;
        let map = unsafe { Mmap::map(&file) }?;
        let st = SafeTensors::deserialize(&map).with_context(|| format!("parse {}", p.display()))?;
        let at = |n: &str, bytes: usize| -> Result<usize> {
            let v = st.tensor(n).with_context(|| format!("{n} in {}", p.display()))?;
            if v.data().len() != bytes {
                bail!("{n} in {} holds {} bytes, expected {bytes}", p.display(), v.data().len());
            }
            Ok(v.data().as_ptr() as usize - map.as_ptr() as usize)
        };
        let cap = m.p0.checked_add(m.n_pos).ok_or_else(|| anyhow!("{}: p0 + n_pos overflow", p.display()))?;
        if m.tap_start > cap {
            bail!("{}: tap_start {} > cap {cap}", p.display(), m.tap_start);
        }
        let rows = cap - m.tap_start;
        let ctx_bytes = rows.checked_mul(d).ok_or_else(|| anyhow!("{}: ctx_q8 size overflow", p.display()))?;
        let scale_bytes = rows
            .checked_mul(d / 32)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow!("{}: ctx_scale size overflow", p.display()))?;
        let tap_bytes = rows
            .checked_mul(d)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow!("{}: htap size overflow", p.display()))?;
        let topk_bytes = m
            .n_pos
            .checked_mul(k)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("{}: topk size overflow", p.display()))?;
        let ctx = if st.tensor("ctx_q8").is_ok() {
            if !d.is_multiple_of(32) {
                bail!("{}: ctx_q8 requires hidden_size {d} divisible by 32", p.display());
            }
            Some((at("ctx_q8", ctx_bytes)?, at("ctx_scale", scale_bytes)?))
        } else {
            None
        };
        let taps = if ctx.is_some() {
            Vec::new()
        } else {
            layers.iter().map(|l| at(&format!("htap.{l}"), tap_bytes)).collect::<Result<Vec<_>>>()?
        };
        let (top_ids, top_p) = (at("topk_ids", topk_bytes)?, at("topk_probs", topk_bytes)?);
        let ids_raw = st.tensor("ids")?.data();
        if ids_raw.len() % 4 != 0 {
            bail!("{}: ids byte len {} not divisible by 4", p.display(), ids_raw.len());
        }
        let ids: Vec<u32> = ids_raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mask: Vec<bool> = st.tensor("loss_mask")?.data().iter().map(|b| *b != 0).collect();
        if mask.len() != ids.len() || cap > ids.len() {
            bail!("{}: {} ids, {} mask, capture to {cap}", p.display(), ids.len(), mask.len());
        }
        if let Some((idx, &tok)) = ids.iter().enumerate().find(|(_, &t)| (t as usize) >= vocab) {
            bail!("{}: ids[{idx}] = {tok} >= vocab {vocab}", p.display());
        }
        let top_ids_slice = &map[top_ids..top_ids + topk_bytes];
        for (idx, c) in top_ids_slice.chunks_exact(4).enumerate() {
            let tid = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if (tid as usize) >= vocab {
                bail!("{}: topk_ids[{idx}] = {tid} >= vocab {vocab}", p.display());
            }
        }
        let mut turns = m.turns;
        if turns.is_empty() {
            let scan_end = ids.len().min(cap + 1);
            let mut idx = m.p0.min(scan_end);
            while idx < scan_end {
                while idx < scan_end && !mask[idx] {
                    idx += 1;
                }
                if idx >= cap {
                    break;
                }
                let start = idx;
                while idx < scan_end && mask[idx] {
                    idx += 1;
                }
                if idx > start + 1 {
                    turns.push(Turn { start, end: idx, seed: None });
                }
            }
        }
        for (ti, t) in turns.iter().enumerate() {
            if t.start > t.end {
                bail!("{}: turn[{ti}] has start {} > end {}", p.display(), t.start, t.end);
            }
        }
        Ok(Row { taps, ctx, ids, mask, top_ids, top_p, p0: m.p0, cap, tap_start: m.tap_start, turns, walk: m.walk, split: m.split, batch, k, map })
    }

    /// Target distribution for the token at `pos` (after `pos - 1`): top-k ids and nucleus-cut, renormalised mass.
    fn teacher(&self, pos: usize, top_p: f32, ids: &mut [u32], ps: &mut [f32]) {
        let r = pos - 1 - self.p0;
        let word = |base: usize, j: usize| {
            let o = base + (r * self.k + j) * 4;
            [self.map[o], self.map[o + 1], self.map[o + 2], self.map[o + 3]]
        };
        for j in 0..self.k {
            ids[j] = u32::from_le_bytes(word(self.top_ids, j));
            ps[j] = f32::from_le_bytes(word(self.top_p, j));
        }
        nucleus(ps, top_p);
    }

    /// Target surprise at `pos`: `1 - p(token)` after `pos - 1` (1 where not captured).
    fn surprise(&self, pos: usize) -> f32 {
        if pos <= self.p0 {
            return 1.0;
        }
        let r = pos - 1 - self.p0;
        let word = |base: usize, j: usize| {
            let o = base + (r * self.k + j) * 4;
            [self.map[o], self.map[o + 1], self.map[o + 2], self.map[o + 3]]
        };
        let hit = (0..self.k).find(|j| u32::from_le_bytes(word(self.top_ids, *j)) == self.ids[pos]);
        1.0 - hit.map_or(0.0, |j| f32::from_le_bytes(word(self.top_p, j)))
    }

    /// Whether a block may start at `a`: a supervised target token, context captured, with at least one token after it.
    pub fn anchors(&self, a: usize) -> bool {
        a >= self.p0 && a + 1 < self.ids.len() && a < self.cap && self.mask[a] && self.mask[a + 1]
    }

    /// Supervised tokens from `a` on, to the end of the turn or `n` of them.
    pub fn run(&self, a: usize, n: usize) -> &[u32] {
        let e = (a..self.ids.len().min(a + n)).take_while(|i| self.mask[*i]).count();
        &self.ids[a..a + e]
    }
}

pub struct Cache {
    pub rows: Vec<Row>,
    pub k: usize,
    /// Every row holds the projected context: the first projection is then the served one, and stays as it is.
    pub projected: bool,
}

impl Cache {
    pub fn open(dirs: &[PathBuf], shape: &Shape) -> Result<Cache> {
        let mut rows = Vec::new();
        let mut k = 0;
        for (batch, dir) in dirs.iter().enumerate() {
            let p = dir.join("meta.json");
            let m: CacheMeta = serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?)
                .with_context(|| format!("parse {}", p.display()))?;
            if m.tap_layer_ids != shape.taps || m.hidden_size != shape.d || (k != 0 && m.top_k != k) {
                bail!(
                    "{}: taps {:?} width {} top-{}; the drafter reads {:?} at {}",
                    p.display(),
                    m.tap_layer_ids,
                    m.hidden_size,
                    m.top_k,
                    shape.taps,
                    shape.d
                );
            }
            k = m.top_k;
            for r in m.rows {
                rows.push(Row::open(dir, r, &m.tap_layer_ids, m.hidden_size, k, shape.v, batch)?);
            }
        }
        if rows.is_empty() {
            bail!("no rows in {dirs:?}");
        }
        let projected = rows[0].ctx.is_some();
        if rows.iter().any(|r| r.ctx.is_some() != projected) {
            bail!("some rows hold taps and some the projected context; teach on one or the other");
        }
        Ok(Cache { rows, k, projected })
    }
}

/// Slot weights and the nucleus the target samples with.
#[derive(Clone, Copy, Debug)]
pub struct Target {
    pub gamma: f32,
    pub top_p: f32,
    /// Rows of a block (see Window::b).
    pub block: usize,
}

/// The crop holding `anchors` (ascending, all inside one row), each with its whole window of context.
pub fn window(row: &Row, anchors: &[usize], shape: &Shape, mouth: &Mouth, tg: Target) -> Result<Window> {
    let (first, last) = (anchors[0], anchors[anchors.len() - 1]);
    let lo = (first + 1).saturating_sub(shape.window).max(row.tap_start);
    let l = last - lo;
    let (m, t, k, d) = (anchors.len(), anchors.len() * tg.block, row.k, shape.d);
    if l == 0 {
        bail!("an anchor at {first} has no context");
    }
    let n = shape.taps.len();
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    let part = l.div_ceil(workers);
    let (mut taps, mut ctx) = (Vec::new(), Vec::new());
    if let Some((q8, scale)) = row.ctx {
        ctx = vec![0.0f32; l * d];
        std::thread::scope(|s| {
            for (c, chunk) in ctx.chunks_mut(part * d).enumerate() {
                s.spawn(move || {
                    for (r, out) in chunk.chunks_exact_mut(d).enumerate() {
                        let src = lo + c * part + r - row.tap_start;
                        for (b, o) in out.chunks_exact_mut(32).enumerate() {
                            let at = scale + (src * (d / 32) + b) * 2;
                            let k = bf16::from_le_bytes([row.map[at], row.map[at + 1]]).to_f32();
                            let q = &row.map[q8 + src * d + b * 32..q8 + src * d + b * 32 + 32];
                            o.iter_mut().zip(q).for_each(|(x, v)| *x = k * f32::from(*v as i8));
                        }
                    }
                });
            }
        });
    } else {
        taps = vec![0u16; l * n * d];
        std::thread::scope(|s| {
            for (c, chunk) in taps.chunks_mut(part * n * d).enumerate() {
                s.spawn(move || {
                    for (r, out) in chunk.chunks_exact_mut(n * d).enumerate() {
                        let src = (lo + c * part + r - row.tap_start) * d * 2;
                        for (o, base) in out.chunks_exact_mut(d).zip(&row.taps) {
                            for (x, b) in o.iter_mut().zip(row.map[base + src..base + src + d * 2].chunks_exact(2)) {
                                *x = u16::from_le_bytes([b[0], b[1]]);
                            }
                        }
                    }
                });
            }
        });
    }
    let mask = mouth.embed(shape.mask_id)?;
    let mut w = Window {
        l,
        m,
        b: tg.block,
        pos0: lo,
        taps,
        ctx,
        anchors: anchors.iter().map(|a| (a - lo) as u32).collect(),
        x0: Vec::with_capacity(t * d),
        pairs: Vec::with_capacity(t * 2),
        ti: vec![0; t * k],
        tp: vec![0.0; t * k],
        wt: vec![0.0; t],
    };
    let mut total = 0.0;
    for (j, a) in anchors.iter().enumerate() {
        w.x0.extend(mouth.embed(row.ids[*a])?);
        w.pairs.extend([row.ids[*a], row.ids[*a]]);
        let mut live = true;
        for i in 1..tg.block {
            w.x0.extend_from_slice(&mask);
            let p = a + i;
            live = live && p < row.ids.len() && p <= row.cap && row.mask[p];
            if !live {
                w.pairs.extend([0, 0]);
                continue;
            }
            let r = j * tg.block + i;
            w.pairs.extend([row.ids[p - 1], row.ids[p]]);
            row.teacher(p, tg.top_p, &mut w.ti[r * k..(r + 1) * k], &mut w.tp[r * k..(r + 1) * k]);
            w.wt[r] = (-(i as f32 - 1.0) / tg.gamma).exp();
            total += w.wt[r];
        }
    }
    if total > 0.0 {
        w.wt.iter_mut().for_each(|x| *x /= total);
    }
    Ok(w)
}

/// Endless random crops: a place among supervised tokens, and up to `m` anchors within `span` positions after it.
///
/// Decode starts a block where the last one missed, so it stands on surprising tokens far more often than a fair draw
/// would. A `hard` share of a crop's anchors is drawn by surprise instead of evenly.
pub struct Sampler {
    pub rows: Vec<usize>,
    starts: Vec<(usize, usize, f32)>,
    pub m: usize,
    pub span: usize,
    pub hard: f32,
}

fn below(rng: &mut ChaCha8Rng, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}

fn unit(rng: &mut ChaCha8Rng) -> f32 {
    (rng.next_u32() >> 8) as f32 / (1u32 << 24) as f32
}

/// A row as `nested` sees it.
#[derive(Clone, Copy, Debug)]
pub struct Lot<'a> {
    pub row: usize,
    pub kind: &'a str,
    pub walk: &'a str,
    pub tokens: usize,
    /// Which cache directory it came from: earlier ones are used up first, so sets stay nested while later ones are still being read.
    pub batch: usize,
}

/// About `budget` tokens of `lots`, each kind with its share (`teach-talk` is kind `talk`); without shares, with the share it has
/// in the whole. A smaller budget's rows are always among a larger one's. 0: every row.
pub fn nested(lots: &[Lot], budget: usize, shares: &[(String, f64)]) -> Result<Vec<usize>> {
    if budget == 0 {
        return Ok(lots.iter().map(|l| l.row).collect());
    }
    let hash = |s: &str| s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
    let name = |k: &str| k.split_once('-').map_or(k, |x| x.1).to_string();
    let mut kinds: std::collections::BTreeMap<String, Vec<&Lot>> = Default::default();
    for l in lots {
        kinds.entry(name(l.kind)).or_default().push(l);
    }
    let whole: usize = lots.iter().map(|l| l.tokens).sum();
    let sum = |v: &[&Lot]| v.iter().map(|l| l.tokens).sum::<usize>();
    let wanted: Vec<(String, f64)> = if shares.is_empty() {
        kinds.iter().map(|(k, v)| (k.clone(), sum(v) as f64 / whole.max(1) as f64)).collect()
    } else {
        let all: f64 = shares.iter().map(|s| s.1).sum();
        shares.iter().map(|(k, s)| (k.clone(), s / all)).collect()
    };
    let mut out = Vec::new();
    for (k, share) in wanted {
        let v = kinds.get_mut(&k).ok_or_else(|| anyhow!("no rows of kind {k}"))?;
        let want = (share * budget as f64).round() as usize;
        if (sum(v) as f64) < want as f64 * 0.98 {
            bail!("{k}: {want} tokens wanted of {budget}, {} there", sum(v));
        }
        v.sort_by_key(|l| (l.batch, hash(l.walk), l.walk, l.row));
        let mut n = 0;
        for l in v.iter() {
            if n >= want {
                break;
            }
            n += l.tokens;
            out.push(l.row);
        }
    }
    out.sort_unstable();
    Ok(out)
}

impl Sampler {
    /// `budget`: teach on about so many tokens of the split, a fair and nested part of it (0: all).
    pub fn new(c: &Cache, split: impl Fn(&Row) -> bool, budget: usize, shares: &[(String, f64)], m: usize, span: usize, hard: f32) -> Result<Sampler> {
        let lots: Vec<Lot> = c
            .rows
            .iter()
            .enumerate()
            .filter(|(_, r)| split(r))
            .map(|(row, r)| Lot { row, kind: &r.split, walk: &r.walk, tokens: (r.p0..r.cap).filter(|a| r.anchors(*a)).count(), batch: r.batch })
            .collect();
        let rows = nested(&lots, budget, shares)?;
        let starts: Vec<_> = rows
            .iter()
            .flat_map(|i| {
                let r = &c.rows[*i];
                (r.p0..r.cap).filter(|a| r.anchors(*a)).map(|a| (*i, a, r.surprise(a) + 0.02))
            })
            .collect();
        if starts.is_empty() {
            bail!("no anchors in this split");
        }
        Ok(Sampler { rows, starts, m, span, hard })
    }

    pub fn len(&self) -> usize {
        self.starts.len()
    }

    /// Anchors by kind.
    pub fn kinds(&self, c: &Cache) -> std::collections::BTreeMap<String, usize> {
        self.starts.iter().fold(Default::default(), |mut m: std::collections::BTreeMap<String, usize>, s| {
            *m.entry(c.rows[s.0].split.clone()).or_default() += 1;
            m
        })
    }
    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    pub fn draw(&self, rng: &mut ChaCha8Rng) -> (usize, Vec<usize>) {
        let at = below(rng, self.starts.len());
        let (r, a, _) = self.starts[at];
        let mut crop: Vec<(usize, f32)> = self.starts[at..].iter().take_while(|s| s.0 == r && s.1 < a + self.span).map(|s| (s.1, s.2)).collect();
        if crop.len() < self.m {
            let lo = self.starts[..at].iter().rev().take_while(|s| s.0 == r && s.1 + self.span > crop[crop.len() - 1].0).count();
            crop = self.starts[at - lo..at].iter().map(|s| (s.1, s.2)).chain(crop).collect();
        }
        let hard = (self.hard * self.m as f32).round() as usize;
        let mut v = Vec::with_capacity(self.m);
        for (n, weigh) in [(hard, true), (self.m, false)] {
            let mut key: Vec<(f32, usize)> =
                crop.iter().filter(|c| !v.contains(&c.0)).map(|c| (unit(rng).max(1e-9).ln() / if weigh { c.1 } else { 1.0 }, c.0)).collect();
            key.sort_by(|a, b| b.0.total_cmp(&a.0));
            v.extend(key.into_iter().take(n.saturating_sub(v.len())).map(|k| k.1));
        }
        v.sort_unstable();
        (r, v)
    }
}
