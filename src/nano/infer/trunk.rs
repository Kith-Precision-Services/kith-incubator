// SPDX-License-Identifier: Apache-2.0
//! Zero-grad Nano trunk inference over any `core::Device` (CPU, Metal, Vulkan),
//! exact IDF-weighted `maxsim4` token similarity, pooling, and bounded encode LRU cache.

use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;

use anyhow::{bail, Result};

use super::bundle::{MmapArchive, NanoBundle, TrunkConfig};
use super::{InferCtx, InferScope};
use crate::core::{Device, MaskKind, Op, Tensor};
use crate::nano::loop_block::LoopInferWeights;
use crate::nano::rope::{rotate_half_matrix, Dtype as RopeDtype, Tables};

/// Adapter bank active during a trunk encode call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AdapterMode {
    None,
    Well,
    Route,
}

/// Pooled hidden-state outputs of a single trunk encode call.
#[derive(Clone, Debug)]
pub struct PooledEncode {
    pub ids: Vec<u32>,
    pub mean: Vec<f32>,
    pub last: Vec<f32>,
}

struct BlockWeights {
    attn_norm: Tensor,
    qkv: Tensor,
    o: Tensor,
    mlp_norm: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

struct LoraBank {
    /// `(layer_idx, module_name)` -> `(A [r, fin], B [fout, r])`
    pairs: BTreeMap<(usize, &'static str), (Tensor, Tensor)>,
    scale: f64,
    active: bool,
}

const LORA_MODULES: [&str; 5] = ["qkv", "o", "gate", "up", "down"];
const WELL_LORA_ALPHA: f64 = 32.0;
const WELL_LORA_R: f64 = 16.0;

/// Inference-only Nano trunk engine running without backward graph or gradient buffers.
pub struct TrunkInfer<D: Device> {
    cfg: TrunkConfig,
    blocks: Vec<BlockWeights>,
    final_norm: Tensor,
    lora_well: Option<LoraBank>,
    lora_route: Option<LoraBank>,
    loop_weights: Option<LoopInferWeights>,
    tables: Tables,
    rot_mat: Tensor,
    pub choice_pair_mean_pool: bool,
    _marker: std::marker::PhantomData<D>,
}

impl<D: Device> TrunkInfer<D> {
    /// Load all trunk block weights, `final_norm`, and active LoRA banks onto `ctx.dev`.
    /// `embed.weight` remains memory-mapped in `bundle.model` so only active token rows are uploaded.
    pub fn load(ctx: &mut InferCtx<D>, bundle: &NanoBundle) -> Result<Self> {
        let cfg = bundle.config.trunk.clone();
        cfg.validate()?;
        let (h, nd, f) = (cfg.hidden_size, cfg.n_heads * cfg.head_dim, cfg.intermediate_size);

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let load_w = |ctx: &mut InferCtx<D>, m: &str, shape: &[usize]| -> Result<Tensor> {
                let name = format!("blocks.{i}.{m}.weight");
                let (_, data) = bundle.model.read_f32(&name, Some(shape))?;
                ctx.upload_persist(&format!("trunk.{name}"), shape, &data)
            };
            blocks.push(BlockWeights {
                attn_norm: load_w(ctx, "attn_norm", &[h])?,
                qkv: load_w(ctx, "qkv", &[3 * nd, h])?,
                o: load_w(ctx, "o", &[h, nd])?,
                mlp_norm: load_w(ctx, "mlp_norm", &[h])?,
                gate: load_w(ctx, "gate", &[f, h])?,
                up: load_w(ctx, "up", &[f, h])?,
                down: load_w(ctx, "down", &[h, f])?,
            });
        }
        let (_, fn_data) = bundle.model.read_f32("final_norm.weight", Some(&[h]))?;
        let final_norm = ctx.upload_persist("trunk.final_norm.weight", &[h], &fn_data)?;

        // Respect config.json["active_heads"]: skip disabled LoRA banks and force inactive.
        let lora_well = if bundle.config.has_active_head("lora_well") {
            load_optional_lora(ctx, &bundle.model, "lora_well", "lora_well_on", &cfg)?
        } else {
            None
        };
        let lora_route = if bundle.config.has_active_head("lora_route") {
            load_optional_lora(ctx, &bundle.model, "lora_route", "lora_route_on", &cfg)?
        } else {
            None
        };
        let loop_weights = match &bundle.config.loop_cfg {
            Some(lc) => Some(LoopInferWeights::load(ctx, &bundle.model, &cfg, lc)?),
            None => None,
        };

        let tables = Tables::new(cfg.max_seq, cfg.head_dim, cfg.rope_theta, RopeDtype::F32);
        let rot_f32: Vec<f32> = rotate_half_matrix(cfg.head_dim).into_iter().map(|v| v as f32).collect();
        let rot_mat = ctx.upload_persist("trunk.rot_mat", &[cfg.head_dim, cfg.head_dim], &rot_f32)?;

        // Apply `default_temps.choice_pool` override (matching the Python reference).
        let choice_pair_mean_pool = bundle.config.default_temps.choice_pair_mean_pool();

        Ok(Self {
            cfg,
            blocks,
            final_norm,
            lora_well,
            lora_route,
            loop_weights,
            tables,
            rot_mat,
            choice_pair_mean_pool,
            _marker: std::marker::PhantomData,
        })
    }

    pub fn cfg(&self) -> &TrunkConfig {
        &self.cfg
    }

    pub fn well_lora_open(&self) -> bool {
        self.lora_well.as_ref().is_some_and(|l| l.active)
    }

    pub fn route_lora_open(&self) -> bool {
        self.lora_route.as_ref().is_some_and(|l| l.active)
    }

    pub fn has_loop(&self) -> bool {
        self.loop_weights.is_some()
    }

    /// Encode token IDs `[T]` -> `[T, hidden]` hidden states (f32) using 1 pass (v2.0 compatibility).
    pub fn encode_ids(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        adapter: AdapterMode,
    ) -> Result<Vec<f32>> {
        self.encode_ids_with_passes(ctx, archive, ids, adapter, 1)
    }

    /// Encode token IDs `[T]` -> `[T, hidden]` hidden states (f32) with `passes` loop iterations.
    ///
    /// - When `passes == 1` and not `control_single_pass`, executes the exact single-pass v2.0 trunk
    ///   (bit-identical, zero loop ops).
    /// - When `passes >= 2` (or `control_single_pass`), caches prelude `0..prelude_layers` once,
    ///   iterates `prelude_layers..loop_end_layer` with prelude anchor + global context bridge + tied
    ///   loop LoRA on passes `k >= 2`, then runs coda `loop_end_layer..n_layers` + `final_norm` once.
    pub fn encode_ids_with_passes(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        adapter: AdapterMode,
        passes: usize,
    ) -> Result<Vec<f32>> {
        let t = ids.len();
        if t == 0 {
            bail!("trunk encode_ids: empty token sequence");
        }
        if t > self.cfg.max_seq {
            bail!("trunk encode_ids: sequence length {t} exceeds max_seq {}", self.cfg.max_seq);
        }
        if passes == 0 {
            bail!("trunk encode_ids: passes must be >= 1");
        }
        let lw_active = match &self.loop_weights {
            Some(lw) => {
                lw.cfg.resolve_passes(Some(passes))?;
                if passes >= 2 || lw.cfg.control_single_pass {
                    Some(lw)
                } else {
                    None
                }
            }
            None => {
                if passes > 1 {
                    bail!("trunk encode_ids: passes={passes} requested on a bundle with no loop weights");
                }
                None
            }
        };

        let (h, n, d) = (self.cfg.hidden_size, self.cfg.n_heads, self.cfg.head_dim);
        let (cols, emb_rows) = archive.gather_rows_f32("embed.weight", ids)?;
        if cols != h {
            bail!("embed.weight hidden dim {cols} != cfg.hidden_size {h}");
        }

        let bank = match adapter {
            AdapterMode::None => None,
            AdapterMode::Well => self.lora_well.as_ref().filter(|l| l.active),
            AdapterMode::Route => self.lora_route.as_ref().filter(|l| l.active),
        };

        let (cos_f64, sin_f64) = self.tables.head(t);
        let cos_f32: Vec<f32> = cos_f64.into_iter().map(|v| v as f32).collect();
        let sin_f32: Vec<f32> = sin_f64.into_iter().map(|v| v as f32).collect();

        let mut scope = ctx.scope();
        let cos = scope.input(&[t, d], &cos_f32)?;
        let sin = scope.input(&[t, d], &sin_f32)?;
        let mut x = scope.input(&[t, h], &emb_rows)?;
        let scale = (d as f64).powf(-0.5);

        let run_range = |scope: &mut InferScope<'_, D>,
                         mut x: Tensor,
                         range: std::ops::Range<usize>,
                         loop_lora: Option<&LoopInferWeights>|
         -> Result<Tensor> {
            for layer_idx in range {
                let blk = &self.blocks[layer_idx];
                let a = scope.rms_norm(&x, &blk.attn_norm, self.cfg.rms_eps)?;
                let qkv = apply_lin(scope, &a, &blk.qkv, bank, loop_lora, layer_idx, "qkv")?;
                let qkv = scope.op(Op::Reshape { shape: Rc::from(vec![t, 3, n, d]) }, &[&qkv])?;
                let qkv = scope.op(Op::Permute { perm: Rc::from(vec![1usize, 2, 0, 3]) }, &[&qkv])?;
                let qkv = scope.op(Op::Reshape { shape: Rc::from(vec![3, n * t * d]) }, &[&qkv])?;

                let q = {
                    let p = scope.op(Op::GetRows { ids: Rc::from(vec![0u32]) }, &[&qkv])?;
                    scope.op(Op::Reshape { shape: Rc::from(vec![n, t, d]) }, &[&p])?
                };
                let k = {
                    let p = scope.op(Op::GetRows { ids: Rc::from(vec![1u32]) }, &[&qkv])?;
                    scope.op(Op::Reshape { shape: Rc::from(vec![n, t, d]) }, &[&p])?
                };
                let v = {
                    let p = scope.op(Op::GetRows { ids: Rc::from(vec![2u32]) }, &[&qkv])?;
                    scope.op(Op::Reshape { shape: Rc::from(vec![n, t, d]) }, &[&p])?
                };

                let q = apply_rope(scope, &q, &cos, &sin, &self.rot_mat, n, t, d)?;
                let k = apply_rope(scope, &k, &cos, &sin, &self.rot_mat, n, t, d)?;

                let scores = scope.op(Op::Bmm { ta: false, tb: true }, &[&q, &k])?;
                let scores = scope.op(Op::Scale(scale), &[&scores])?;
                let scores = scope.op(Op::Mask { kind: MaskKind::Causal { offset: 0 } }, &[&scores])?;
                let att = scope.op(Op::SoftmaxSink, &[&scores])?;
                let y = scope.op(Op::Bmm { ta: false, tb: false }, &[&att, &v])?;
                let y = scope.op(Op::Permute { perm: Rc::from(vec![1usize, 0, 2]) }, &[&y])?;
                let y = scope.op(Op::Reshape { shape: Rc::from(vec![t, n * d]) }, &[&y])?;
                let o = apply_lin(scope, &y, &blk.o, bank, loop_lora, layer_idx, "o")?;
                x = scope.op(Op::Add, &[&x, &o])?;

                let m = scope.rms_norm(&x, &blk.mlp_norm, self.cfg.rms_eps)?;
                let g = apply_lin(scope, &m, &blk.gate, bank, loop_lora, layer_idx, "gate")?;
                let g = scope.op(Op::Silu, &[&g])?;
                let u = apply_lin(scope, &m, &blk.up, bank, loop_lora, layer_idx, "up")?;
                let gu = scope.op(Op::Mul, &[&g, &u])?;
                let dn = apply_lin(scope, &gu, &blk.down, bank, loop_lora, layer_idx, "down")?;
                x = scope.op(Op::Add, &[&x, &dn])?;
            }
            Ok(x)
        };

        x = match lw_active {
            None => run_range(&mut scope, x, 0..self.blocks.len(), None)?,
            Some(lw) => {
                let pre_end = lw.cfg.prelude_layers;
                let loop_end = lw.cfg.loop_end_layer;
                // Prelude runs ONCE and is cached across passes
                let prelude = run_range(&mut scope, x, 0..pre_end, None)?;
                let h_core = if lw.cfg.control_single_pass {
                    let h_in = lw.mix_pass_input(&mut scope, &prelude, &prelude)?;
                    run_range(&mut scope, h_in, pre_end..loop_end, Some(lw))?
                } else {
                    let mut h_prev = run_range(&mut scope, prelude.clone(), pre_end..loop_end, None)?;
                    for _pass in 2..=passes {
                        let h_in = lw.mix_pass_input(&mut scope, &prelude, &h_prev)?;
                        h_prev = run_range(&mut scope, h_in, pre_end..loop_end, Some(lw))?;
                    }
                    h_prev
                };
                run_range(&mut scope, h_core, loop_end..self.blocks.len(), None)?
            }
        };

        let out = scope.rms_norm(&x, &self.final_norm, self.cfg.rms_eps)?;
        scope.download_f32(&out)
    }

    /// Encode `ids` and return `(mean_pool, last_pool)` using 1 pass.
    pub fn encode_pooled(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        adapter: AdapterMode,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.encode_pooled_with_passes(ctx, archive, ids, adapter, 1)
    }

    /// Encode `ids` with `passes` loop iterations and return `(mean_pool, last_pool)`.
    pub fn encode_pooled_with_passes(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        adapter: AdapterMode,
        passes: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let hidden = self.encode_ids_with_passes(ctx, archive, ids, adapter, passes)?;
        Ok((
            mean_pool(&hidden, ids.len(), self.cfg.hidden_size)?,
            last_pool(&hidden, ids.len(), self.cfg.hidden_size)?,
        ))
    }

    /// Pool hidden sequence according to `choice_pair_pool` (`mean` when `true`, else `last`).
    pub fn choice_pair_feat(&self, hidden: &[f32], t: usize) -> Result<Vec<f32>> {
        if self.choice_pair_mean_pool {
            mean_pool(hidden, t, self.cfg.hidden_size)
        } else {
            last_pool(hidden, t, self.cfg.hidden_size)
        }
    }
}

fn lora_module_dims(cfg: &TrunkConfig, module: &str) -> (usize, usize) {
    let (h, nd, f) = (cfg.hidden_size, cfg.n_heads * cfg.head_dim, cfg.intermediate_size);
    match module {
        "qkv" => (h, 3 * nd),
        "o" => (nd, h),
        "gate" | "up" => (h, f),
        "down" => (f, h),
        _ => (0, 0),
    }
}

fn load_optional_lora<D: Device>(
    ctx: &mut InferCtx<D>,
    archive: &MmapArchive,
    prefix: &str,
    flag_name: &str,
    cfg: &TrunkConfig,
) -> Result<Option<LoraBank>> {
    let names = archive.names();
    let pref = format!("{prefix}.");
    if !names.iter().any(|n| n.starts_with(&pref)) {
        return Ok(None);
    }
    let active = archive.read_flag(flag_name)?;
    let mut pairs = BTreeMap::new();
    let mut r_seen: Option<usize> = None;
    for i in 0..cfg.n_layers {
        for &m in &LORA_MODULES {
            let ka = format!("{prefix}.b{i}_{m}_A");
            let kb = format!("{prefix}.b{i}_{m}_B");
            let has_a = archive.contains(&ka);
            let has_b = archive.contains(&kb);
            if has_a != has_b {
                bail!("half-present LoRA adapter pair in {prefix}: {ka}={has_a}, {kb}={has_b}");
            }
            if has_a && has_b {
                let (want_in, want_out) = lora_module_dims(cfg, m);
                let (sa, da) = archive.read_f32(&ka, None)?;
                let (sb, db) = archive.read_f32(&kb, None)?;
                if sa.len() != 2 || sb.len() != 2 || sa[0] == 0 || sa[0] != sb[1] {
                    bail!("invalid LoRA shapes for {ka} {sa:?} / {kb} {sb:?}");
                }
                if sa[1] != want_in || sb[0] != want_out {
                    bail!(
                        "LoRA {prefix}.b{i}_{m} dims mismatch: A={sa:?} B={sb:?}, expected A=[r,{want_in}] B=[{want_out},r]"
                    );
                }
                if let Some(prev_r) = r_seen {
                    if prev_r != sa[0] {
                        bail!("inconsistent LoRA rank in {prefix}: {prev_r} vs {}", sa[0]);
                    }
                } else {
                    r_seen = Some(sa[0]);
                }
                let ta = ctx.upload_persist(&format!("trunk.{ka}"), &sa, &da)?;
                let tb = ctx.upload_persist(&format!("trunk.{kb}"), &sb, &db)?;
                pairs.insert((i, m), (ta, tb));
            }
        }
    }
    let r = r_seen.unwrap_or(WELL_LORA_R as usize) as f64;
    Ok(Some(LoraBank { pairs, scale: WELL_LORA_ALPHA / r, active }))
}

#[allow(clippy::too_many_arguments)]
fn apply_lin<D: Device>(
    scope: &mut InferScope<'_, D>,
    x: &Tensor,
    w: &Tensor,
    bank: Option<&LoraBank>,
    loop_lora: Option<&LoopInferWeights>,
    layer: usize,
    module: &'static str,
) -> Result<Tensor> {
    let mut y = scope.op(Op::Matmul { ta: false, tb: true }, &[x, w])?;
    if let Some(b) = bank {
        if let Some((la, lb)) = b.pairs.get(&(layer, module)) {
            let xa = scope.op(Op::Matmul { ta: false, tb: true }, &[x, la])?;
            let xab = scope.op(Op::Matmul { ta: false, tb: true }, &[&xa, lb])?;
            let dl = scope.op(Op::Scale(b.scale), &[&xab])?;
            y = scope.op(Op::Add, &[&y, &dl])?;
        }
    }
    if let Some(lw) = loop_lora {
        if let Some((la, lb)) = lw.lora_pair(layer, module) {
            let xa = scope.op(Op::Matmul { ta: false, tb: true }, &[x, la])?;
            let xab = scope.op(Op::Matmul { ta: false, tb: true }, &[&xa, lb])?;
            let dl = scope.op(Op::Scale(lw.cfg.lora_scale()), &[&xab])?;
            y = scope.op(Op::Add, &[&y, &dl])?;
        }
    }
    Ok(y)
}

#[allow(clippy::too_many_arguments)]
fn apply_rope<D: Device>(
    scope: &mut InferScope<'_, D>,
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rot: &Tensor,
    n: usize,
    t: usize,
    d: usize,
) -> Result<Tensor> {
    let xc = scope.op(Op::Mul, &[x, cos])?;
    let flat = scope.op(Op::Reshape { shape: Rc::from(vec![n * t, d]) }, &[x])?;
    let r = scope.op(Op::Matmul { ta: false, tb: false }, &[&flat, rot])?;
    let r = scope.op(Op::Reshape { shape: Rc::from(vec![n, t, d]) }, &[&r])?;
    let rs = scope.op(Op::Mul, &[&r, sin])?;
    scope.op(Op::Add, &[&xc, &rs])
}

/// Mean pool `[T, h]` -> `[h]` in f64 accumulation (cast to f32), validating slice shape.
pub fn mean_pool(hidden: &[f32], t: usize, h: usize) -> Result<Vec<f32>> {
    if t == 0 || h == 0 {
        bail!("mean_pool: expected t > 0 and h > 0, got t={t}, h={h}");
    }
    let want = t.checked_mul(h).ok_or_else(|| anyhow::anyhow!("mean_pool: t*h overflow"))?;
    if hidden.len() != want {
        bail!("mean_pool: hidden len {} != t*h ({want})", hidden.len());
    }
    let mut out = vec![0.0f64; h];
    for r in 0..t {
        let row = &hidden[r * h..(r + 1) * h];
        for j in 0..h {
            out[j] += row[j] as f64;
        }
    }
    let inv = 1.0 / (t as f64);
    Ok(out.into_iter().map(|v| (v * inv) as f32).collect())
}

/// Last-token pool `[T, h]` -> `[h]`, validating slice shape.
pub fn last_pool(hidden: &[f32], t: usize, h: usize) -> Result<Vec<f32>> {
    if t == 0 || h == 0 {
        bail!("last_pool: expected t > 0 and h > 0, got t={t}, h={h}");
    }
    let want = t.checked_mul(h).ok_or_else(|| anyhow::anyhow!("last_pool: t*h overflow"))?;
    if hidden.len() != want {
        bail!("last_pool: hidden len {} != t*h ({want})", hidden.len());
    }
    Ok(hidden[(t - 1) * h..t * h].to_vec())
}

/// Exact IDF-weighted token cosine max-similarity `[wf, wb, mean(fwd), mean(bwd)]`,
/// matching `NanoModel.maxsim4` over memory-mapped `embed.weight` and `[V]` IDF table.
pub fn maxsim4(archive: &MmapArchive, ids_a: &[u32], ids_b: &[u32], idf_tensor: &str) -> Result<[f32; 4]> {
    if ids_a.is_empty() || ids_b.is_empty() {
        return Ok([0.0; 4]);
    }
    let (h, emb_a) = archive.gather_rows_f32("embed.weight", ids_a)?;
    let (hb, emb_b) = archive.gather_rows_f32("embed.weight", ids_b)?;
    if h != hb {
        bail!("maxsim4: embed hidden dim mismatch {h} vs {hb}");
    }
    let wa = archive.gather_1d_f32(idf_tensor, ids_a)?;
    let wr = archive.gather_1d_f32(idf_tensor, ids_b)?;
    Ok(maxsim4_from_rows(&emb_a, ids_a.len(), &emb_b, ids_b.len(), h, &wa, &wr))
}

/// Pure in-memory `maxsim4` core (shared by archive loader and unit tests).
pub fn maxsim4_from_rows(
    emb_a: &[f32],
    na: usize,
    emb_b: &[f32],
    nb: usize,
    h: usize,
    wa: &[f32],
    wr: &[f32],
) -> [f32; 4] {
    if na == 0 || nb == 0 || h == 0
        || emb_a.len() < na.saturating_mul(h)
        || emb_b.len() < nb.saturating_mul(h)
        || wa.len() < na
        || wr.len() < nb
    {
        return [0.0; 4];
    }
    let norm_rows = |src: &[f32], n: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; n * h];
        for i in 0..n {
            let row = &src[i * h..(i + 1) * h];
            let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
            let dst = &mut out[i * h..(i + 1) * h];
            for j in 0..h {
                dst[j] = row[j] / norm;
            }
        }
        out
    };
    let a = norm_rows(emb_a, na);
    let b = norm_rows(emb_b, nb);

    let mut fwd = vec![f32::NEG_INFINITY; na];
    let mut bwd = vec![f32::NEG_INFINITY; nb];
    for i in 0..na {
        let ra = &a[i * h..(i + 1) * h];
        for j in 0..nb {
            let rb = &b[j * h..(j + 1) * h];
            let mut dot = 0.0f32;
            for k in 0..h {
                dot += ra[k] * rb[k];
            }
            if dot > fwd[i] {
                fwd[i] = dot;
            }
            if dot > bwd[j] {
                bwd[j] = dot;
            }
        }
    }

    let wa_sum: f64 = wa[..na].iter().map(|&w| w as f64).sum();
    let wr_sum: f64 = wr[..nb].iter().map(|&w| w as f64).sum();
    let wf = if wa_sum > 0.0 {
        (fwd.iter().zip(&wa[..na]).map(|(&f, &w)| f as f64 * w as f64).sum::<f64>() / wa_sum) as f32
    } else {
        0.0
    };
    let wb = if wr_sum > 0.0 {
        (bwd.iter().zip(&wr[..nb]).map(|(&f, &w)| f as f64 * w as f64).sum::<f64>() / wr_sum) as f32
    } else {
        0.0
    };
    let mean_fwd = (fwd.iter().map(|&v| v as f64).sum::<f64>() / na as f64) as f32;
    let mean_bwd = (bwd.iter().map(|&v| v as f64).sum::<f64>() / nb as f64) as f32;
    [wf, wb, mean_fwd, mean_bwd]
}

/// Bounded deterministic LRU cache for trunk pooled encodings `(AdapterMode, text) -> PooledEncode`.
pub struct EncodeCache {
    cap: usize,
    entries: BTreeMap<(u8, String), PooledEncode>,
    order: VecDeque<(u8, String)>,
}

impl EncodeCache {
    pub fn new(cap: usize) -> Self {
        Self { cap: cap.max(1), entries: BTreeMap::new(), order: VecDeque::new() }
    }

    fn key(mode: AdapterMode, text: &str) -> (u8, String) {
        let tag = match mode {
            AdapterMode::None => 0,
            AdapterMode::Well => 1,
            AdapterMode::Route => 2,
        };
        (tag, text.to_string())
    }

    pub fn get(&mut self, mode: AdapterMode, text: &str) -> Option<&PooledEncode> {
        let k = Self::key(mode, text);
        if self.entries.contains_key(&k) {
            if let Some(pos) = self.order.iter().position(|x| x == &k) {
                self.order.remove(pos);
            }
            self.order.push_back(k.clone());
            return self.entries.get(&k);
        }
        None
    }

    pub fn insert(&mut self, mode: AdapterMode, text: &str, val: PooledEncode) {
        let k = Self::key(mode, text);
        if self.entries.contains_key(&k) {
            if let Some(pos) = self.order.iter().position(|x| x == &k) {
                self.order.remove(pos);
            }
        } else if self.entries.len() >= self.cap {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
        self.order.push_back(k.clone());
        self.entries.insert(k, val);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Encode with cache hit reuse via `bundle` + `trunk` (1 pass).
    pub fn get_or_encode<D: Device>(
        &mut self,
        ctx: &mut InferCtx<D>,
        bundle: &NanoBundle,
        trunk: &TrunkInfer<D>,
        text: &str,
        mode: AdapterMode,
    ) -> Result<PooledEncode> {
        self.get_or_encode_with_passes(ctx, bundle, trunk, text, mode, 1)
    }

    /// Encode with cache hit reuse via `bundle` + `trunk` at `passes` loop iterations.
    pub fn get_or_encode_with_passes<D: Device>(
        &mut self,
        ctx: &mut InferCtx<D>,
        bundle: &NanoBundle,
        trunk: &TrunkInfer<D>,
        text: &str,
        mode: AdapterMode,
        passes: usize,
    ) -> Result<PooledEncode> {
        let cache_text = if passes == 1 {
            text.to_string()
        } else {
            format!("\0p{passes}\0{text}")
        };
        if let Some(hit) = self.get(mode, &cache_text) {
            return Ok(hit.clone());
        }
        let ids = bundle.encode_trunk_ids(text)?;
        let (mean, last) = trunk.encode_pooled_with_passes(ctx, &bundle.model, &ids, mode, passes)?;
        let val = PooledEncode { ids, mean, last };
        self.insert(mode, &cache_text, val.clone());
        Ok(val)
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }
}
