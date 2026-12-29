// SPDX-License-Identifier: Apache-2.0
//! `glimmer-dflash2-sit`, `glimmer-dflash2-eval`, `glimmer-dflash2-merge`.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use clap::Args;
use half::bf16;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use serde_json::{json, Value};

use super::data::{window, Cache, Mouth, Row, Sampler, Target};
use super::model::{DirSource, Drafter, DrafterOpts, InitSource, LossMix, Shape, Source, Stats, Window};
use super::rt::Rt;
use super::tree::{landed, BlockDraft, Codebooks, TreeOpts};
use crate::glimmer::load::ShardedSafetensors;
use crate::nemochonk::D2tMap;

#[derive(Args, Clone, Debug)]
pub struct Common {
    /// Existing drafter directory: `config.json` and `model.safetensors` (BF16). Omit with `--init-config` for from-scratch `--train-full`.
    #[arg(long)]
    pub assistant: Option<PathBuf>,
    /// Architecture JSON for from-scratch `--train-full` initialization (supports compact Nano JSON or HuggingFace `config.json`).
    #[arg(long)]
    pub init_config: Option<PathBuf>,
    /// The served target GGUF; its `token_embd` and `output` are the drafter's mouth
    #[arg(long)]
    pub target_gguf: PathBuf,
    /// Optional hot-vocabulary `d2t` table (`.safetensors` or `.bin`) to project only the `K` hot LM head rows
    #[arg(long)]
    pub d2t_path: Option<PathBuf>,
    /// Captured walks (`annul_muse_solospec_cache --per-row`), one or more directories
    #[arg(long, required = true, num_args = 1..)]
    pub cache: Vec<PathBuf>,
    /// An adapter or full-weight checkpoint written by `glimmer-dflash2-sit`
    #[arg(long)]
    pub adapter: Option<PathBuf>,
    /// Vulkan device index
    #[arg(long)]
    pub device: Option<usize>,
    /// Print the card's time by kernel
    #[arg(long)]
    pub profile: bool,
}

#[derive(Args, Clone, Debug)]
pub struct EvalOpts {
    /// Which rows: a split's name, or `all`
    #[arg(long, default_value = "test")]
    pub split: String,
    /// Turns at most (0: every one)
    #[arg(long, default_value_t = 0)]
    pub max_turns: usize,
    /// Tokens of a turn at most, from a place in it that its seed chooses (0: all)
    #[arg(long, default_value_t = 0)]
    pub max_turn_tokens: usize,
    /// Tree nodes with the root, as `--dflash-tree-nodes`
    #[arg(long, default_value_t = 32)]
    pub nodes: usize,
}

#[derive(Args, Clone, Debug)]
pub struct Dflash2EvalCli {
    #[command(flatten)]
    pub common: Common,
    #[command(flatten)]
    pub eval: EvalOpts,
    /// Trees to try beside the served one, each `key=value` pairs joined by `:` over scale, top_p, min_p, spine, sigma, deeper, nodes, block
    #[arg(long, value_delimiter = ',', default_value = "scale=1")]
    pub trees: Vec<String>,
    /// Write what a block from every position would land, by turn and tree, for a replay of whole serving steps
    #[arg(long)]
    pub landed: Option<PathBuf>,
    /// Write the first anchors' candidates, logits and gates here, to hold against the engine's
    #[arg(long)]
    pub dump: Option<PathBuf>,
    /// Optional directory to export a loaded `--train-full` or `--train-selector-only` checkpoint as BF16 `model.safetensors` + `config.json`
    #[arg(long)]
    pub export_out: Option<PathBuf>,
}

#[derive(Args, Clone, Debug)]
pub struct Dflash2SitCli {
    #[command(flatten)]
    pub common: Common,
    #[command(flatten)]
    pub eval: EvalOpts,
    #[arg(long)]
    pub out: PathBuf,
    /// Train all drafter linear matrices and RMSNorms directly in the F32 AdamW buffer (no frozen base + LoRA)
    #[arg(long, default_value_t = false)]
    pub train_full: bool,
    /// Freeze the entire transformer trunk bit-identically and train only CandidateSelector (hidden_projection + pred/succ codebooks)
    #[arg(long, default_value_t = false)]
    pub train_selector_only: bool,
    /// With `--train-selector-only`, keep both 262K codebooks frozen in BF16 and train only `hidden_projection.weight` (zero OOV basis drift)
    #[arg(long, default_value_t = false)]
    pub freeze_codebooks: bool,
    /// The rows to learn from
    #[arg(long, default_value = "train")]
    pub train_split: String,
    /// Teach on about so many of their tokens: a fair part, and each smaller part lies inside every larger one (0: all)
    #[arg(long, default_value_t = 0)]
    pub train_tokens: usize,
    /// The mix of kinds in that part, as `talk=20,plain=40,...`; without it, the mix the rows have
    #[arg(long, value_delimiter = ',')]
    pub shares: Vec<String>,
    #[arg(long, default_value_t = 128)]
    pub rank: usize,
    #[arg(long, default_value_t = 1000)]
    pub steps: usize,
    /// Windows a step
    #[arg(long, default_value_t = 8)]
    pub accum: usize,
    /// Blocks a window; few of them in many windows let a step hear many answers
    #[arg(long, default_value_t = 16)]
    pub anchors: usize,
    /// Positions the blocks of a window are spread over
    #[arg(long, default_value_t = 512)]
    pub span: usize,
    /// The share of a window's blocks that start on high-surprise target tokens, as decode does
    #[arg(long, default_value_t = 0.5)]
    pub hard: f32,
    /// The share of windows drafted in short blocks, half of 6 rows and half of 4, as a serve with several callers drafts
    #[arg(long, default_value_t = 0.4)]
    pub crowd: f32,
    #[arg(long, default_value_t = 2e-4)]
    pub lr: f32,
    /// AdamW weight decay toward 0 on dense matrices (default 0.0 for LoRA; e.g. 0.01 for `--train-full`)
    #[arg(long, default_value_t = 0.0)]
    pub weight_decay: f32,
    /// L2-SP prior anchor `l2_sp * (w - w0)` toward initial pretrained weights (prevents basis drift vs cold codebook rows)
    #[arg(long, default_value_t = 0.0)]
    pub l2_sp: f32,
    /// Relative learning-rate scale `(0..=1]` applied to sparse codebooks when unfrozen under `--train-selector-only`
    #[arg(long, default_value_t = 1.0)]
    pub cb_lr_scale: f32,
    #[arg(long, default_value_t = 50)]
    pub warmup: usize,
    #[arg(long, default_value_t = 1.0)]
    pub clip: f64,
    /// Slot k weighs exp(-(k - 1) / gamma)
    #[arg(long, default_value_t = 7.0)]
    pub gamma: f32,
    /// The draft tree's own edge score, on tokens drawn with the noise shared with the target
    #[arg(long, default_value_t = 1.0)]
    pub edge: f32,
    /// The softness of that score (`--dflash-tree-sigma`)
    #[arg(long, default_value_t = 1.0)]
    pub sigma: f32,
    /// Above 0, weigh slots by what they add to the landed length instead of by gamma (see LossMix::reach)
    #[arg(long, default_value_t = 0.5)]
    pub reach: f32,
    /// Cross-entropy of the head: brings more target tokens among the candidates
    #[arg(long, default_value_t = 0.0)]
    pub ce: f32,
    /// Total variation of the head
    #[arg(long, default_value_t = 0.0)]
    pub tv: f32,
    /// Cross-entropy, then total variation, of the selector's distribution without the noise
    #[arg(long, default_value_t = 0.0)]
    pub sel_ce: f32,
    #[arg(long, default_value_t = 0.0)]
    pub sel_tv: f32,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    #[arg(long, default_value_t = 10)]
    pub log_every: usize,
    /// Replay the eval split this often (0: only before and after)
    #[arg(long, default_value_t = 100)]
    pub eval_every: usize,
    #[arg(long, default_value_t = 250)]
    pub save_every: usize,
    /// Keep a running average of the weights over about 1 / (1 - this) steps; it is what is evaluated and saved (0: off)
    #[arg(long, default_value_t = 0.98)]
    pub average: f32,
    /// Learn from the very rows it is evaluated on: a ceiling for what learning can give, never a result
    #[arg(long)]
    pub ceiling: bool,
    /// Go on from `out`'s last save
    #[arg(long)]
    pub resume: bool,
}

#[derive(Args, Clone, Debug)]
pub struct Dflash2MergeCli {
    #[arg(long)]
    pub assistant: PathBuf,
    #[arg(long)]
    pub adapter: PathBuf,
    /// Directory for the merged BF16 model.safetensors and its config.json
    #[arg(long)]
    pub out: PathBuf,
}

fn tree_of(spec: &str, nodes: usize) -> Result<TreeOpts> {
    let mut o = TreeOpts { nodes, ..TreeOpts::default() };
    for kv in spec.split(':') {
        let (k, v) = kv.split_once('=').ok_or_else(|| anyhow!("tree {spec}: {kv} is not key=value"))?;
        match k {
            "scale" => o.scale = v.parse()?,
            "top_p" => o.top_p = v.parse()?,
            "min_p" => o.min_p = v.parse()?,
            "spine" => o.spine = v.parse()?,
            "sigma" => o.sigma = v.parse()?,
            "deeper" => o.deeper = v.parse()?,
            "nodes" => o.nodes = v.parse()?,
            "block" => o.block = v.parse()?,
            _ => bail!("tree {spec}: no option {k}"),
        }
    }
    Ok(o)
}

const TOP_P: f32 = 0.95;
/// `--tree-spine-depth -1 --dflash-tree-sigma 1.5 --dflash-tree-top-p 1 --dflash-tree-min-p 0.003`
const WIDE: &str = "spine=-1:sigma=1.5:top_p=1:min_p=0.003";
const EVAL_BLOCKS: usize = 64;

/// `test` takes every row whose split is `test` or begins `test-`: held-out kinds are counted apart under one name.
fn picks(split: &str) -> impl Fn(&Row) -> bool + '_ {
    move |r| split == "all" || r.split.strip_prefix(split).is_some_and(|rest| rest.is_empty() || rest.starts_with('-'))
}

struct Bench {
    rt: Rt,
    shape: Shape,
    mouth: Mouth,
    cache: Cache,
    model: Drafter,
    books: Codebooks,
}

fn rank_of(adapter: &Path) -> Result<usize> {
    let raw = std::fs::read(adapter)?;
    let st = SafeTensors::deserialize(&raw)?;
    Ok(st.names().into_iter().find(|n| n.ends_with(".lora_A")).and_then(|n| st.tensor(n).ok()).map_or(0, |t| t.shape()[0]))
}

fn is_train_full_checkpoint(path: &Path) -> Result<bool> {
    let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let (_, md) = SafeTensors::read_metadata(&raw)?;
    if let Some(meta) = md.metadata() {
        if let Some(v) = meta.get("train_full") {
            return Ok(v == "true");
        }
    }
    let st = SafeTensors::deserialize(&raw)?;
    let has_lora = st.names().iter().any(|n| n.ends_with(".lora_A"));
    let has_full = st.names().iter().any(|n| n.ends_with(".self_attn.q_proj.weight"));
    Ok(!has_lora && has_full)
}

fn selector_only_checkpoint_flags(path: &Path) -> Result<(bool, bool)> {
    let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let (_, md) = SafeTensors::read_metadata(&raw)?;
    let st = SafeTensors::deserialize(&raw)?;
    let has_lora = st.names().iter().any(|n| n.ends_with(".lora_A"));
    let has_full = st.names().iter().any(|n| n.ends_with(".self_attn.q_proj.weight"));
    let has_hp = st.names().iter().any(|n| *n == "candidate_selector.hidden_projection.weight");
    let has_cb = st.names().iter().any(|n| *n == "candidate_selector.predecessor_codebook");
    if let Some(meta) = md.metadata() {
        if let Some(v) = meta.get("train_selector_only") {
            let sel = v == "true";
            let freeze_cb = meta
                .get("freeze_codebooks")
                .map(|f| f == "true")
                .unwrap_or(sel && !has_cb);
            return Ok((sel, freeze_cb));
        }
    }
    if !has_lora && !has_full && (has_cb || has_hp) {
        return Ok((true, !has_cb));
    }
    Ok((false, false))
}

fn open(
    c: &Common,
    rank: usize,
    train_full: bool,
    train_selector_only: bool,
    freeze_codebooks: bool,
    seed: u64,
    span: usize,
    blocks: usize,
) -> Result<Bench> {
    if train_full && train_selector_only {
        bail!("--train-full and --train-selector-only are mutually exclusive");
    }
    let (shape, orig_config_json) = match (&c.assistant, &c.init_config) {
        (Some(dir), None) => {
            let cfg_path = dir.join("config.json");
            let raw = std::fs::read_to_string(&cfg_path)
                .with_context(|| format!("read {}", cfg_path.display()))?;
            (Shape::from_json_str(&raw).with_context(|| format!("parse {}", cfg_path.display()))?, Some(raw))
        }
        (None, Some(cfg_path)) => {
            if !train_full {
                bail!("--init-config requires --train-full (from-scratch initialization has no frozen base)");
            }
            (Shape::from_json_file(cfg_path)?, None)
        }
        (Some(_), Some(_)) => bail!("pass either --assistant <dir> or --init-config <json>, not both"),
        (None, None) => bail!("pass --assistant <dir> or --init-config <json> (with --train-full)"),
    };
    let d2t = match &c.d2t_path {
        Some(p) => Some(D2tMap::load(p, shape.v)?),
        None => None,
    };
    let mouth = Mouth::open(&c.target_gguf, &shape)?;
    let cache = Cache::open(&c.cache, &shape)?;
    if train_full && cache.projected && c.init_config.is_some() {
        bail!("--train-full with --init-config cannot train on a projected (ctx_q8) cache: fc and hidden_norm would remain uninitialized; capture raw taps (htap.*) or pass --assistant");
    }
    let rt = Rt::open(c.device, c.profile)?;
    let t0 = Instant::now();
    let max_l = (shape.window + span.max(EVAL_BLOCKS)).next_multiple_of(64);
    let opts = DrafterOpts {
        rank: if train_full || train_selector_only { 0 } else { rank },
        train_full,
        train_selector_only,
        freeze_codebooks,
        orig_config_json,
        max_l,
        max_m: blocks.max(EVAL_BLOCKS),
        max_k: cache.k,
        projected: cache.projected,
        d2t,
    };
    let (model, books) = if let Some(dir) = &c.assistant {
        let mut src = DirSource { st: ShardedSafetensors::open_dir(dir)?, mouth: &mouth };
        let books = if shape.sel_rank > 0 {
            Codebooks {
                pred: src.bf16("candidate_selector.predecessor_codebook", &[shape.v, shape.sel_rank])?,
                succ: src.bf16("candidate_selector.successor_codebook", &[shape.v, shape.sel_rank])?,
                rank: shape.sel_rank,
            }
        } else {
            Codebooks { pred: Vec::new(), succ: Vec::new(), rank: 0 }
        };
        let model = Drafter::new_with_opts(&rt, shape.clone(), &mut src, opts)?;
        (model, books)
    } else {
        let mut src = InitSource::new(shape.clone(), &mouth, seed);
        let books = if shape.sel_rank > 0 {
            Codebooks {
                pred: src.bf16("candidate_selector.predecessor_codebook", &[shape.v, shape.sel_rank])?,
                succ: src.bf16("candidate_selector.successor_codebook", &[shape.v, shape.sel_rank])?,
                rank: shape.sel_rank,
            }
        } else {
            Codebooks { pred: Vec::new(), succ: Vec::new(), rank: 0 }
        };
        let model = Drafter::new_with_opts(&rt, shape.clone(), &mut src, opts)?;
        (model, books)
    };
    eprintln!(
        "dflash2: {} | mode {} | head_vocab {}/{} | cooperative matrices {} | {:.1} GiB held | loaded in {:.0}s | {} rows",
        rt.device_name(),
        if train_selector_only && freeze_codebooks {
            "train-selector-only(freeze-cb)"
        } else if train_selector_only {
            "train-selector-only"
        } else if train_full {
            "train-full"
        } else {
            "lora"
        },
        model.head_vocab,
        shape.v,
        if rt.cm_f16 { "on (f16->f32)" } else if rt.cm { "on (bf16->f32)" } else { "OFF (numerics only)" },
        rt.allocated_bytes() as f64 / (1u64 << 30) as f64,
        t0.elapsed().as_secs_f64(),
        cache.rows.len()
    );
    Ok(Bench { rt, shape, mouth, cache, model, books })
}

fn tensors(m: &Drafter, flat: &[f32]) -> Vec<(String, Vec<usize>, Vec<u8>)> {
    m.params
        .iter()
        .map(|p| (p.name.clone(), vec![p.rows, p.cols], flat[p.off..p.off + p.rows * p.cols].iter().flat_map(|x| x.to_le_bytes()).collect()))
        .collect()
}

fn write_tensors(path: &Path, ts: &[(String, Vec<usize>, Vec<u8>)], meta: HashMap<String, String>) -> Result<()> {
    let views = ts.iter().map(|(n, s, b)| Ok((n.as_str(), TensorView::new(Dtype::F32, s.clone(), b)?))).collect::<Result<Vec<_>>>()?;
    let tmp = path.with_extension("part");
    std::fs::write(&tmp, safetensors::serialize(views, Some(meta))?)?;
    std::fs::rename(tmp, path)?;
    Ok(())
}

fn flat_from(m: &Drafter, path: &Path) -> Result<(Vec<f32>, HashMap<String, String>)> {
    let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let (_, md) = SafeTensors::read_metadata(&raw)?;
    let st = SafeTensors::deserialize(&raw)?;
    let mut flat = vec![0.0f32; m.n_params];
    for p in &m.params {
        let t = st.tensor(&p.name).with_context(|| format!("{} in {}", p.name, path.display()))?;
        if t.shape() != [p.rows, p.cols] {
            bail!("{} is {:?}, expected [{}, {}]", p.name, t.shape(), p.rows, p.cols);
        }
        for (x, c) in flat[p.off..].iter_mut().zip(t.data().chunks_exact(4)) {
            *x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
    }
    Ok((flat, md.metadata().clone().unwrap_or_default()))
}

/// What a replay of recorded turns counted.
#[derive(Clone, Default)]
struct Replay {
    tokens: usize,
    steps: usize,
    /// Sum and count of what a step from every position lands.
    any: (usize, usize),
}

/// `replay_one` for each held-out kind in the split, and for all of them together when there are several.
fn replay(b: &Bench, o: &EvalOpts, trees: &[(String, TreeOpts)], dump: Option<&Path>, every: Option<&Path>) -> Result<Value> {
    let mut kinds: Vec<String> = b.cache.rows.iter().filter(|r| picks(&o.split)(r)).map(|r| r.split.clone()).collect();
    kinds.sort();
    kinds.dedup();
    if kinds.len() < 2 {
        return replay_one(b, o, trees, dump, every);
    }
    let mut out = serde_json::Map::new();
    let (mut tokens, mut steps) = (vec![0.0; trees.len()], vec![0.0; trees.len()]);
    for k in kinds {
        let v = replay_one(b, &EvalOpts { split: k.clone(), ..o.clone() }, trees, None, None)?;
        for (i, r) in v["replay"].as_array().into_iter().flatten().enumerate() {
            tokens[i] += r["tokens"].as_f64().unwrap_or(0.0);
            steps[i] += r["steps"].as_f64().unwrap_or(0.0);
        }
        out.insert(k, v);
    }
    let all: Vec<Value> = trees.iter().enumerate().map(|(i, t)| json!({"tree": t.0, "tokens_a_step": tokens[i] / steps[i], "tokens": tokens[i], "steps": steps[i]})).collect();
    Ok(json!({"split": o.split, "kinds": out, "replay": all}))
}

/// Draft from every position of the split's turns, then walk each turn as decode does: anchor, land, move on.
fn replay_one(b: &Bench, o: &EvalOpts, trees: &[(String, TreeOpts)], dump: Option<&Path>, every: Option<&Path>) -> Result<Value> {
    let live_books = if b.model.train_selector_only && !b.model.freeze_codebooks {
        Some(b.model.live_codebooks(&b.rt)?)
    } else {
        None
    };
    let (shape, books, k, r) = (&b.shape, live_books.as_ref().unwrap_or(&b.books), b.shape.sel_k, b.shape.sel_rank);
    let mut turns = Vec::new();
    for (i, row) in b.cache.rows.iter().enumerate().filter(|(_, r)| picks(&o.split)(r)) {
        for t in &row.turns {
            let end = t.end.min(row.cap + 1).min(row.ids.len());
            let (mut from, mut to) = (t.start, end);
            if o.max_turn_tokens > 0 && end - t.start > o.max_turn_tokens {
                from += (t.seed.unwrap_or(t.start as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 33) as usize % (end - t.start - o.max_turn_tokens + 1);
                to = from + o.max_turn_tokens;
            }
            if to > from + 1 {
                turns.push((i, from, to, t.seed));
            }
        }
    }
    if o.max_turns > 0 && turns.len() > o.max_turns {
        let n = turns.len();
        turns = (0..o.max_turns).map(|j| turns[j * n / o.max_turns]).collect();
    }
    if turns.is_empty() {
        bail!("no turns in split {}", o.split);
    }
    let mut blocks: Vec<usize> = trees.iter().map(|t| t.1.block_of(shape.b)).collect();
    blocks.sort_unstable_by(|a, b| b.cmp(a));
    blocks.dedup();
    let mut slots = vec![[0.0f64; 8]; blocks[0]];
    let mut out = vec![Replay::default(); trees.len()];
    let (mut dumped, mut places) = (Vec::new(), Vec::new());
    for (ti, &(ri, start, end, seed)) in turns.iter().enumerate() {
        let row = &b.cache.rows[ri];
        let mut land = vec![Vec::with_capacity(end - start); trees.len()];
        for lo in (start..end - 1).step_by(EVAL_BLOCKS) {
            let anchors: Vec<usize> = (lo..(lo + EVAL_BLOCKS).min(end - 1)).collect();
            for (bi, &blk) in blocks.iter().enumerate() {
                let w = window(row, &anchors, shape, &b.mouth, Target { gamma: 1e9, top_p: TOP_P, block: blk })?;
                let (st, d) = b.model.read(&b.rt, &w)?;
                if bi == 0 {
                    tally(&w, &st, &mut slots);
                }
                if dump.is_some() && dumped.is_empty() && ti == 0 {
                    for (j, a) in anchors.iter().enumerate() {
                        let (x, y) = ((j * blk + 1) * k, (j + 1) * blk * k);
                        let gates_slice = if r > 0 {
                            &d.gates[(j * blk + 1) * r..(j + 1) * blk * r]
                        } else {
                            &[]
                        };
                        dumped.push(json!({"walk": row.walk, "anchor": a, "ids": d.ids[x..y], "vals": d.vals[x..y], "gates": gates_slice}));
                    }
                }
                for ((_, opt), land) in trees.iter().zip(&mut land).filter(|((_, o), _)| o.block_of(shape.b) == blk) {
                    let (anchors, d) = (&anchors, &d);
                    let one = move |j: usize| {
                        let a = anchors[j];
                        let (x, y) = (j * blk + 1, (j + 1) * blk);
                        let gates_slice: &[f32] = if r > 0 { &d.gates[x * r..y * r] } else { &[] };
                        let bd = BlockDraft { ids: &d.ids[x * k..y * k], vals: &d.vals[x * k..y * k], gates: gates_slice, k };
                        landed(&bd, books, opt, seed, a as u32, row.ids[a], &row.ids[a + 1..end.min(a + 1 + blk)])
                    };
                    let n = anchors.len();
                    let part = n.div_ceil(8);
                    let got: Vec<usize> = std::thread::scope(|sc| {
                        let hs: Vec<_> = (0..n).step_by(part).map(|p| sc.spawn(move || (p..(p + part).min(n)).map(one).collect::<Vec<_>>())).collect();
                        hs.into_iter().flat_map(|h| h.join().expect("tree thread")).collect()
                    });
                    land.extend(got);
                }
            }
        }
        if every.is_some() {
            let by: serde_json::Map<String, Value> = trees.iter().zip(&land).map(|((n, _), l)| (n.clone(), json!(l))).collect();
            places.push(json!({"walk": row.walk, "start": start, "end": end, "ids": row.ids[..end], "landed": by}));
        }
        for (rp, land) in out.iter_mut().zip(&land) {
            let mut a = 0;
            while a < land.len() {
                a += land[a];
                rp.steps += 1;
            }
            rp.tokens += land.len();
            let whole = &land[..land.len().saturating_sub(shape.b)];
            rp.any.0 += whole.iter().sum::<usize>();
            rp.any.1 += whole.len();
        }
    }
    if let Some(p) = dump {
        std::fs::write(p, serde_json::to_string(&dumped)?)?;
    }
    if let Some(p) = every {
        std::fs::write(p, places.iter().map(|x| format!("{x}\n")).collect::<String>())?;
    }
    let depth: Vec<Value> = slots[1..]
        .iter()
        .map(|s| json!({"ce": s[1] / s[0], "accept": s[3] / s[0], "sel_ce": s[7] / s[0], "sel_accept": s[4] / s[0], "sel_mass": s[5] / s[0], "edge": s[6] / s[0]}))
        .collect();
    let by_tree: Vec<Value> = trees
        .iter()
        .zip(&out)
        .map(|((s, _), r)| {
            json!({"tree": s, "tokens_a_step": r.tokens as f64 / r.steps.max(1) as f64,
                "from_any_position": r.any.0 as f64 / r.any.1.max(1) as f64, "tokens": r.tokens, "steps": r.steps})
        })
        .collect();
    Ok(json!({"split": o.split, "turns": turns.len(), "nodes": o.nodes, "replay": by_tree, "depth": depth}))
}

/// Adds a window's rows to per-slot sums: `[weight, ce, tv, accept, selector accept, selector mass, edge odds, selector ce]`.
fn tally(w: &Window, st: &Stats, slots: &mut [[f64; 8]]) {
    for r in (0..w.wt.len()).filter(|r| w.wt[*r] > 0.0) {
        let s = &mut slots[r % w.b];
        let v = [1.0, st.head[r][0], st.head[r][1], st.head[r][2], st.sel[r][1], st.sel[r][2], st.sel[r][3], st.sel[r][0]];
        s.iter_mut().zip(v).for_each(|(a, x)| *a += f64::from(x));
    }
}

pub fn run_dflash2_eval_cli(a: Dflash2EvalCli) -> Result<Value> {
    let train_full = a.common.adapter.as_deref().map(is_train_full_checkpoint).transpose()?.unwrap_or(false);
    let (train_selector_only, freeze_codebooks) = if train_full {
        (false, false)
    } else {
        a.common
            .adapter
            .as_deref()
            .map(selector_only_checkpoint_flags)
            .transpose()?
            .unwrap_or((false, false))
    };
    let rank = if train_full || train_selector_only {
        0
    } else {
        a.common.adapter.as_deref().map(rank_of).transpose()?.unwrap_or(0)
    };
    let b = open(&a.common, rank, train_full, train_selector_only, freeze_codebooks, 1, EVAL_BLOCKS, EVAL_BLOCKS)?;
    if let Some(p) = &a.common.adapter {
        b.model.set_params(&b.rt, &flat_from(&b.model, p)?.0)?;
    }
    if let Some(out_dir) = &a.export_out {
        b.model.export_bf16_model_dir(&b.rt, out_dir)?;
    }
    let trees = a.trees.iter().map(|t| Ok((t.clone(), tree_of(t, a.eval.nodes)?))).collect::<Result<Vec<_>>>()?;
    let t0 = Instant::now();
    let mut v = replay(&b, &a.eval, &trees, a.dump.as_deref(), a.landed.as_deref())?;
    v["seconds"] = json!(t0.elapsed().as_secs_f64());
    show_profile(&b.rt);
    Ok(v)
}

fn show_profile(rt: &Rt) {
    let p = rt.take_profile();
    let tot: f64 = p.iter().map(|x| x.2).sum();
    for (l, n, ms) in p.iter().take(24) {
        eprintln!("  {ms:9.1} ms {:5.1}%  x{n:<5} {l}", 100.0 * ms / tot);
    }
}

fn start_params(m: &Drafter, rt: &Rt, seed: u64) -> Result<()> {
    if m.train_full || m.train_selector_only {
        return Ok(());
    }
    let mut flat = m.get_params(rt)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xDF2A);
    for p in m.params.iter().filter(|p| p.name.ends_with("lora_A")) {
        let bound = 1.0 / (p.cols as f32).sqrt();
        for x in &mut flat[p.off..p.off + p.rows * p.cols] {
            *x = ((rng.next_u32() >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * bound;
        }
    }
    m.set_params(rt, &flat)
}

fn lr_at(a: &Dflash2SitCli, step: usize) -> f32 {
    if step < a.warmup {
        return a.lr * (step + 1) as f32 / a.warmup as f32;
    }
    let p = (step - a.warmup) as f32 / (a.steps - a.warmup).max(1) as f32;
    a.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p.min(1.0)).cos()))
}

fn save(b: &Bench, dir: &Path, step: usize) -> Result<PathBuf> {
    let meta = HashMap::from([
        ("step".to_string(), step.to_string()),
        ("rank".to_string(), b.model.rank.to_string()),
        ("train_full".to_string(), b.model.train_full.to_string()),
        ("train_selector_only".to_string(), b.model.train_selector_only.to_string()),
        ("freeze_codebooks".to_string(), b.model.freeze_codebooks.to_string()),
    ]);
    let prefix = if b.model.train_selector_only {
        "selector"
    } else if b.model.train_full {
        "checkpoint"
    } else {
        "adapter"
    };
    let p = dir.join(format!("{prefix}-{step:06}.safetensors"));
    write_tensors(&dir.join("raw.safetensors"), &tensors(&b.model, &b.model.get_params(&b.rt)?), meta.clone())?;
    b.model.swap_average(&b.rt)?;
    write_tensors(&p, &tensors(&b.model, &b.model.get_params(&b.rt)?), meta.clone())?;
    if b.model.train_full || b.model.train_selector_only {
        b.model.export_bf16_model_dir(&b.rt, &dir.join("export"))?;
    }
    b.model.swap_average(&b.rt)?;
    let (m, v) = b.model.get_moments(&b.rt)?;
    write_tensors(&dir.join("moment1.safetensors"), &tensors(&b.model, &m), meta.clone())?;
    write_tensors(&dir.join("moment2.safetensors"), &tensors(&b.model, &v), meta)?;
    std::fs::write(
        dir.join("last.json"),
        json!({
            "step": step,
            "adapter": p.file_name().unwrap().to_string_lossy(),
            "train_full": b.model.train_full,
            "train_selector_only": b.model.train_selector_only,
            "freeze_codebooks": b.model.freeze_codebooks,
        })
        .to_string(),
    )?;
    Ok(p)
}

pub fn run_dflash2_sit_cli(a: Dflash2SitCli) -> Result<Value> {
    if a.accum == 0 || a.anchors == 0 || a.span == 0 {
        bail!("--accum, --anchors, and --span must all be >= 1");
    }
    if a.train_full && a.train_selector_only {
        bail!("--train-full and --train-selector-only are mutually exclusive");
    }
    if a.freeze_codebooks && !a.train_selector_only {
        bail!("--freeze-codebooks requires --train-selector-only");
    }
    if !(0.0..).contains(&a.l2_sp) || !a.l2_sp.is_finite() {
        bail!("--l2-sp must be finite and >= 0.0");
    }
    if !(a.cb_lr_scale > 0.0 && a.cb_lr_scale <= 1.0 && a.cb_lr_scale.is_finite()) {
        bail!("--cb-lr-scale must be in (0.0, 1.0]");
    }
    if a.train_selector_only && a.sel_ce == 0.0 && a.sel_tv == 0.0 && a.edge == 0.0 {
        bail!("--train-selector-only requires at least one of --sel-ce, --sel-tv, or --edge > 0");
    }
    std::fs::create_dir_all(&a.out)?;
    let eff_rank = if a.train_full || a.train_selector_only { 0 } else { a.rank };
    let b = open(&a.common, eff_rank, a.train_full, a.train_selector_only, a.freeze_codebooks, a.seed, a.span, a.anchors)?;
    let mut first = 0;
    if a.resume {
        let last: Value = serde_json::from_str(&std::fs::read_to_string(a.out.join("last.json"))?)?;
        first = last["step"].as_u64().ok_or_else(|| anyhow!("last.json has no step"))? as usize;
        if a.steps < first {
            bail!("--steps {} is less than resumed step {first}", a.steps);
        }
        let name = last["adapter"].as_str().ok_or_else(|| anyhow!("last.json has no adapter"))?;
        b.model.set_params(&b.rt, &flat_from(&b.model, &a.out.join(name))?.0)?;
        b.model.average_from_here(&b.rt)?;
        b.model.set_params(&b.rt, &flat_from(&b.model, &a.out.join("raw.safetensors"))?.0)?;
        b.model.set_moments(&b.rt, &flat_from(&b.model, &a.out.join("moment1.safetensors"))?.0, &flat_from(&b.model, &a.out.join("moment2.safetensors"))?.0)?;
    } else if let Some(p) = &a.common.adapter {
        b.model.set_params(&b.rt, &flat_from(&b.model, p)?.0)?;
    } else {
        start_params(&b.model, &b.rt, a.seed)?;
    }
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(a.out.join("log.jsonl"))?;
    let mut note = |v: Value| -> Result<()> {
        eprintln!("{v}");
        writeln!(log, "{v}")?;
        Ok(())
    };
    let shares = a
        .shares
        .iter()
        .map(|s| {
            let (k, v) = s.split_once('=').ok_or_else(|| anyhow!("--shares: {s} is not kind=share"))?;
            Ok((k.to_string(), v.parse::<f64>()?))
        })
        .collect::<Result<Vec<_>>>()?;
    let sampler = Sampler::new(&b.cache, picks(&a.train_split), a.train_tokens, &shares, a.anchors, a.span, a.hard)?;
    if !a.ceiling && b.cache.rows.iter().any(|r| picks(&a.train_split)(r) && picks(&a.eval.split)(r)) {
        bail!("the eval split {} shares rows with the train split {}", a.eval.split, a.train_split);
    }

    // If selector is disabled (`selector_rank == 0`) and head weights are both 0, default to head CE=1.0.
    let (eff_ce, eff_tv, eff_edge) = if !b.model.has_selector() && a.ce == 0.0 && a.tv == 0.0 {
        eprintln!("dflash2: selector_rank=0 with ce=0,tv=0 -> defaulting head loss to ce=1.0");
        (1.0, 0.0, 0.0)
    } else {
        (a.ce, a.tv, a.edge)
    };

    note(json!({
        "event": "start",
        "step": first,
        "train_full": a.train_full,
        "train_selector_only": a.train_selector_only,
        "freeze_codebooks": a.freeze_codebooks,
        "l2_sp": a.l2_sp,
        "cb_lr_scale": a.cb_lr_scale,
        "head_vocab": b.model.head_vocab,
        "train_rows": sampler.rows.len(),
        "train_tokens": sampler.len(),
        "mix_of_kinds": sampler.kinds(&b.cache),
        "rank": eff_rank,
        "ceiling": a.ceiling,
        "trainable": b.model.n_params,
        "steps": a.steps,
        "blocks_a_step": a.accum * a.anchors,
        "hard": a.hard,
        "crowd": a.crowd,
        "lr": a.lr,
        "weight_decay": a.weight_decay,
        "gamma": a.gamma,
        "reach": a.reach,
        "mix": [eff_ce, eff_tv, a.sel_ce, a.sel_tv, eff_edge, a.sigma],
    }))?;
    // Evaluated tree widths: single-caller max nodes, mid-concurrency, and high-concurrency budgets.
    let served = [a.eval.nodes, 16, 8, 4].iter().map(|n| Ok((format!("{n} nodes"), tree_of(WIDE, *n)?))).collect::<Result<Vec<_>>>()?;
    let before = if a.resume { Value::Null } else { replay(&b, &a.eval, &served, None, None)? };
    if !a.resume {
        b.model.average_from_here(&b.rt)?;
        note(json!({"event": "eval", "step": first, "result": before}))?;
    }

    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    for sig in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
        signal_hook::flag::register(sig, stop.clone())?;
    }
    let mix = LossMix { ce: eff_ce, tv: eff_tv, sel_ce: a.sel_ce, sel_tv: a.sel_tv, edge: eff_edge, sigma: a.sigma, reach: a.reach };
    let tg = Target { gamma: a.gamma, top_p: TOP_P, block: b.shape.b };
    let mut last_eval = before.clone();
    std::thread::scope(|sc| -> Result<()> {
        let (tx, rx) = sync_channel::<Result<Window>>(2);
        let (cache, mouth, shape, sampler) = (&b.cache, &b.mouth, &b.shape, &sampler);
        let crowd = a.crowd;
        let (seed, total) = (a.seed.wrapping_add(first as u64 * 7919), (a.steps - first) * a.accum);
        sc.spawn(move || {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for _ in 0..total {
                let (r, v) = sampler.draw(&mut rng);
                let u = (rng.next_u32() >> 8) as f32 / (1u32 << 24) as f32;
                let block = if u < crowd * 0.5 { 4 } else if u < crowd { 6 } else { tg.block };
                if tx.send(window(&cache.rows[r], &v, shape, mouth, Target { block: block.min(tg.block), ..tg })).is_err() {
                    return;
                }
            }
        });
        let mut slots = vec![[0.0f64; 8]; b.shape.b];
        let acc_col = if b.model.has_selector() { 4 } else { 3 };
        let (mut t0, mut waited, mut gn_sum, mut logged_steps) = (Instant::now(), 0.0, 0.0, 0usize);
        for step in first..a.steps {
            b.model.zero_grad(&b.rt)?;
            for part in 0..a.accum {
                let tw = Instant::now();
                let w = rx.recv().map_err(|_| anyhow!("the window thread stopped"))??;
                waited += tw.elapsed().as_secs_f64();
                let st = b.model.learn(&b.rt, &w, mix, (seed as u32) ^ ((step * a.accum + part) as u32).wrapping_mul(0x9e37_79b9))?;
                tally(&w, &st, &mut slots);
            }
            let gn = b.model.grad_norm(&b.rt)? / a.accum as f64;
            if !gn.is_finite() {
                bail!("step {}: the gradient is not finite", step + 1);
            }
            gn_sum += gn;
            logged_steps += 1;
            let scale = (a.clip / gn.max(1e-12)).min(1.0) / a.accum as f64;
            b.model.adamw_anchored(
                &b.rt,
                step,
                lr_at(&a, step),
                a.weight_decay,
                a.l2_sp,
                a.cb_lr_scale,
                scale as f32,
            )?;
            let n = step + 1;
            b.model.average(&b.rt, a.average.min((n - first) as f32 / ((n - first) as f32 + 10.0)))?;
            if (a.log_every > 0 && n % a.log_every == 0) || n == a.steps {
                b.rt.wait()?;
                let s = slots.iter().fold([0.0; 8], |mut m, s| {
                    m.iter_mut().zip(s).for_each(|(a, x)| *a += x);
                    m
                });
                let e = logged_steps.max(1) as f64;
                let slot_acc = |idx: usize| -> f64 {
                    slots.get(idx).map_or(0.0, |row| if row[0] > 0.0 { row[acc_col] / row[0] } else { 0.0 })
                };
                note(json!({"event": "step", "step": n, "lr": lr_at(&a, step), "ce": s[1] / s[0], "tv": s[2] / s[0], "accept": s[3] / s[0],
                    "sel_ce": s[7] / s[0], "sel_accept": s[4] / s[0], "edge": s[6] / s[0], "slot1": slot_acc(1), "slot4": slot_acc(4), "slot8": slot_acc(8),
                    "grad_norm": gn_sum / e, "s_a_step": t0.elapsed().as_secs_f64() / e, "waiting_for_data": waited / e}))?;
                slots.iter_mut().for_each(|s| *s = [0.0; 8]);
                (waited, gn_sum, logged_steps, t0) = (0.0, 0.0, 0, Instant::now());
                show_profile(&b.rt);
            }
            let halt = stop.load(std::sync::atomic::Ordering::Relaxed);
            if halt || n == a.steps || (a.save_every > 0 && n % a.save_every == 0) {
                save(&b, &a.out, n)?;
            }
            if halt {
                note(json!({"event": "stopped", "step": n, "go_on_with": "--resume"}))?;
                return Ok(());
            }
            if n == a.steps || (a.eval_every > 0 && n % a.eval_every == 0) {
                b.model.swap_average(&b.rt)?;
                last_eval = replay(&b, &a.eval, &served, None, None)?;
                b.model.swap_average(&b.rt)?;
                note(json!({"event": "eval", "step": n, "result": last_eval}))?;
                t0 = Instant::now();
            }
        }
        Ok(())
    })?;
    Ok(json!({"out": a.out, "train_full": a.train_full, "train_selector_only": a.train_selector_only, "steps": a.steps, "before": before["replay"], "after": last_eval["replay"]}))
}

/// `W + B A` in BF16, one matrix at a time, into a drafter directory Annul loads.
pub fn run_dflash2_merge_cli(a: Dflash2MergeCli) -> Result<Value> {
    let shape = Shape::read(&a.assistant)?;
    let src = std::fs::File::open(a.assistant.join("model.safetensors"))?;
    let map = unsafe { memmap2::Mmap::map(&src) }?;
    let st = SafeTensors::deserialize(&map)?;
    let raw = std::fs::read(&a.adapter)?;
    let ad = SafeTensors::deserialize(&raw)?;
    let f32s = |n: &str| -> Result<Vec<f32>> {
        let t = ad.tensor(n).with_context(|| format!("{n} in the adapter"))?;
        Ok(t.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    };
    let rank = rank_of(&a.adapter)?;
    std::fs::create_dir_all(&a.out)?;
    let mut names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
    names.sort();
    let mut head = serde_json::Map::new();
    let mut off = 0usize;
    for n in &names {
        let t = st.tensor(n)?;
        if t.dtype() != Dtype::BF16 {
            bail!("{n} is {:?}; the drafter is BF16", t.dtype());
        }
        head.insert(n.clone(), json!({"dtype": "BF16", "shape": t.shape(), "data_offsets": [off, off + t.data().len()]}));
        off += t.data().len();
    }
    let mut h = serde_json::to_vec(&head)?;
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let tmp = a.out.join("model.safetensors.part");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    f.write_all(&(h.len() as u64).to_le_bytes())?;
    f.write_all(&h)?;
    let mats: HashMap<String, (usize, usize)> = shape.matrices().into_iter().map(|(n, o, i)| (n, (o, i))).collect();
    let mut moved = Vec::new();
    for n in &names {
        let t = st.tensor(n)?;
        let stem = n.trim_end_matches(".weight");
        let (key, row0) = match stem.rsplit_once('.') {
            Some((p, "gate_proj")) => (format!("{p}.gate_up_proj"), 0),
            Some((p, "up_proj")) => (format!("{p}.gate_up_proj"), shape.h),
            _ => (stem.to_string(), 0),
        };
        if n == "candidate_selector.hidden_projection.weight" {
            let v = f32s(n)?;
            f.write_all(&v.iter().flat_map(|x| bf16::from_f32(*x).to_le_bytes()).collect::<Vec<_>>())?;
            continue;
        }
        let Some((_, i)) = mats.get(&key).copied().filter(|_| ad.tensor(&format!("{key}.lora_A")).is_ok()) else {
            f.write_all(t.data())?;
            continue;
        };
        let (la, lb) = (f32s(&format!("{key}.lora_A"))?, f32s(&format!("{key}.lora_B"))?);
        let rows = t.shape()[0];
        let mut out = vec![0u8; rows * i * 2];
        let part = rows.div_ceil(std::thread::available_parallelism().map_or(4, |n| n.get()));
        let sums: Vec<(f64, f64)> = std::thread::scope(|sc| {
            let hs: Vec<_> = out
                .chunks_mut(part * i * 2)
                .enumerate()
                .map(|(c, chunk)| {
                    let (la, lb, w) = (&la, &lb, t.data());
                    sc.spawn(move || {
                        let (mut dd, mut ww) = (0.0f64, 0.0f64);
                        let mut d = vec![0.0f32; i];
                        for (r, o) in chunk.chunks_exact_mut(i * 2).enumerate() {
                            let row = c * part + r;
                            d.fill(0.0);
                            for q in 0..rank {
                                let s = lb[(row0 + row) * rank + q];
                                d.iter_mut().zip(&la[q * i..(q + 1) * i]).for_each(|(d, a)| *d += s * a);
                            }
                            for ((o, d), w) in o.chunks_exact_mut(2).zip(&d).zip(w[row * i * 2..].chunks_exact(2)) {
                                let w = bf16::from_le_bytes([w[0], w[1]]).to_f32();
                                o.copy_from_slice(&bf16::from_f32(w + d).to_le_bytes());
                                dd += f64::from(d * d);
                                ww += f64::from(w * w);
                            }
                        }
                        (dd, ww)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("merge thread")).collect()
        });
        let (dd, ww) = sums.into_iter().fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        moved.push(json!({"name": n, "moved": (dd / ww).sqrt()}));
        f.write_all(&out)?;
    }
    f.into_inner().map_err(|e| anyhow!("{e}"))?.sync_all()?;
    std::fs::rename(&tmp, a.out.join("model.safetensors"))?;
    std::fs::copy(a.assistant.join("config.json"), a.out.join("config.json"))?;
    Ok(json!({"out": a.out, "rank": rank, "moved": moved}))
}
