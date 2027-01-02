// SPDX-License-Identifier: Apache-2.0
//! `biweave_train`: standalone pure-Rust CLI to initialize, train, and inspect Biweave v0.2.0
//! modality connectors (`vision_proj` and `audio_proj`) for Annul.

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use incubator::biweave::{
    inspect_projector, train_connector, BiweaveModality, BiweaveProjector, FeaturePairDataset,
    LossKind, NormMode, TargetSpec, TrainConfig,
};
use incubator::biweave::pairs::{run_pairs, PairsOptions};

#[derive(Parser)]
#[command(
    name = "biweave_train",
    version = incubator::VERSION_LINE,
    about = "Train, initialize, and inspect Biweave v0.2.0 connectors in pure Rust (Apache-2.0 code, OpenMDW-1.1 weights)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Initialize a deterministic Biweave connector safetensors checkpoint for a target model.
    Init {
        /// Modality trunk: `vision` (4608) or `audio` (1024).
        #[arg(long, default_value = "vision")]
        modality: String,
        /// Target preset (`dory2`, `muse`, `gpt-oss-120b`, `mistral-nano`, or `custom`).
        #[arg(long, default_value = "dory2")]
        target: String,
        /// Override input dimension (optional).
        #[arg(long)]
        in_dim: Option<usize>,
        /// Override output hidden dimension (required when `--target custom`).
        #[arg(long)]
        out_dim: Option<usize>,
        /// Force weightless RMSNorm (omit `norm.gamma`).
        #[arg(long)]
        weightless_norm: bool,
        /// Override initial `norm.gamma` value when using learned-gamma RMSNorm.
        #[arg(long)]
        gamma_init: Option<f32>,
        /// Random seed for Xavier initialization.
        #[arg(long, default_value_t = 20270101)]
        seed: u64,
        /// Save weights in F32 instead of BF16.
        #[arg(long)]
        f32_weights: bool,
        /// Output `.safetensors` path.
        #[arg(long)]
        out: PathBuf,
    },
    /// Train a Biweave connector from paired `(trunk_feats, target_hidden)` safetensors datasets.
    Train {
        #[arg(long, default_value = "vision")]
        modality: String,
        #[arg(long, default_value = "dory2")]
        target: String,
        #[arg(long)]
        in_dim: Option<usize>,
        #[arg(long)]
        out_dim: Option<usize>,
        #[arg(long)]
        weightless_norm: bool,
        #[arg(long)]
        gamma_init: Option<f32>,
        #[arg(long)]
        train_data: PathBuf,
        #[arg(long)]
        val_data: PathBuf,
        #[arg(long)]
        init_from: Option<PathBuf>,
        #[arg(long, default_value_t = 1000)]
        steps: usize,
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
        #[arg(long, default_value_t = 3e-4)]
        lr: f32,
        #[arg(long, default_value_t = 3e-5)]
        min_lr: f32,
        #[arg(long, default_value_t = 50)]
        warmup_steps: usize,
        #[arg(long, default_value_t = 0.01)]
        weight_decay: f32,
        #[arg(long, default_value_t = 1.0)]
        grad_clip: f32,
        #[arg(long, default_value_t = 1.0)]
        mse_weight: f32,
        #[arg(long, default_value_t = 100)]
        eval_every: usize,
        #[arg(long, default_value_t = 20270101)]
        seed: u64,
        #[arg(long)]
        f32_weights: bool,
        #[arg(long, default_value = "stage1a_feature_align")]
        stage: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Inspect and validate any Annul-compatible Biweave connector safetensors file.
    Inspect {
        /// Path to the `.safetensors` connector file.
        path: PathBuf,
    },
    /// Build paired `(trunk_feats, target_hidden)` feature-pair datasets for training.
    ///
    /// Three modes: `--demo` (deterministic synthetic pairs), `--annul-url` (fetch
    /// target hidden states from a live Annul `/v1/embeddings` server), or offline
    /// (`--manifest` + `--trunk-feats` + `--target-embd` + `--tokenizer`: tokenize
    /// manifest texts and mean-pool embedding rows).
    Pairs {
        /// Self-contained demo mode (no external files needed).
        #[arg(long)]
        demo: bool,
        /// Modality trunk: `vision` (4608) or `audio` (1024).
        #[arg(long, default_value = "vision")]
        modality: String,
        /// Target preset (`dory2`, `muse`, `gpt-oss-120b`, `mistral-nano`, or `custom`).
        #[arg(long, default_value = "dory2")]
        target: String,
        /// Override input dimension (demo / custom targets).
        #[arg(long)]
        in_dim: Option<usize>,
        /// Override output hidden dimension (demo / custom targets).
        #[arg(long)]
        out_dim: Option<usize>,
        /// Number of samples to generate in demo mode.
        #[arg(long, default_value_t = 256)]
        samples: usize,
        /// Fraction of samples held out for validation.
        #[arg(long, default_value_t = 0.15)]
        val_ratio: f64,
        /// Seed for the deterministic train/val split (and demo generation).
        #[arg(long, default_value_t = 20270101)]
        seed: u64,
        /// Output directory for `train_pairs.safetensors`, `val_pairs.safetensors`,
        /// and (demo mode) `manifest.json`.
        #[arg(long, default_value = "biweave_pairs")]
        out_dir: PathBuf,
        /// JSONL manifest of `{"index": i, "text": "..."}` rows (offline / HTTP modes).
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Frozen trunk features safetensors (`trunk_feats` tensor).
        #[arg(long)]
        trunk_feats: Option<PathBuf>,
        /// Target token embedding safetensors (`token_embd.weight` or
        /// `model.embed_tokens.weight`, F32 or BF16) — offline mode.
        #[arg(long)]
        target_embd: Option<PathBuf>,
        /// `tokenizer.json` for manifest tokenization — offline mode.
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Live Annul server base URL (`http://host:port`) for `/v1/embeddings` — HTTP mode.
        #[arg(long)]
        annul_url: Option<String>,
    },
}

fn build_spec(
    modality_s: &str,
    target_s: &str,
    in_dim: Option<usize>,
    out_dim: Option<usize>,
    weightless_norm: bool,
    gamma_init: Option<f32>,
) -> Result<TargetSpec> {
    let modality = BiweaveModality::parse(modality_s)?;
    let mut spec = if target_s.eq_ignore_ascii_case("custom") {
        TargetSpec {
            name: "custom".to_string(),
            modality,
            in_dim: in_dim.unwrap_or_else(|| modality.default_in_dim()),
            out_dim: out_dim.unwrap_or(3072),
            norm_mode: if weightless_norm {
                NormMode::WeightlessRmsNorm
            } else {
                NormMode::LearnedGammaRmsNorm
            },
            norm_eps: 1e-5,
            gamma_init: gamma_init.unwrap_or(0.05),
            backbone: None,
        }
    } else {
        TargetSpec::from_preset(target_s, modality)?
    };
    if let Some(id) = in_dim {
        spec.in_dim = id;
    }
    if let Some(od) = out_dim {
        spec.out_dim = od;
    }
    if weightless_norm {
        spec.norm_mode = NormMode::WeightlessRmsNorm;
    }
    if let Some(g) = gamma_init {
        spec.gamma_init = g;
    }
    spec.validate()?;
    Ok(spec)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Init {
            modality,
            target,
            in_dim,
            out_dim,
            weightless_norm,
            gamma_init,
            seed,
            f32_weights,
            out,
        } => {
            let spec = build_spec(&modality, &target, in_dim, out_dim, weightless_norm, gamma_init)?;
            let proj = BiweaveProjector::init(spec, seed)?;
            let sha = proj.save_safetensors(&out, !f32_weights, "init", "openmdw-1.1")?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "action": "init",
                    "out": out.display().to_string(),
                    "sha256": sha,
                    "params": proj.param_count(),
                    "license": "openmdw-1.1",
                }))?
            );
        }
        Cmd::Train {
            modality,
            target,
            in_dim,
            out_dim,
            weightless_norm,
            gamma_init,
            train_data,
            val_data,
            init_from,
            steps,
            batch_size,
            lr,
            min_lr,
            warmup_steps,
            weight_decay,
            grad_clip,
            mse_weight,
            eval_every,
            seed,
            f32_weights,
            stage,
            out,
        } => {
            let spec = build_spec(&modality, &target, in_dim, out_dim, weightless_norm, gamma_init)?;
            let mut cfg = TrainConfig::default_for(spec);
            cfg.steps = steps;
            cfg.batch_size = batch_size;
            cfg.lr = lr;
            cfg.min_lr = min_lr;
            cfg.warmup_steps = warmup_steps;
            cfg.weight_decay = weight_decay;
            cfg.grad_clip = grad_clip;
            cfg.loss = LossKind::CosineMse { mse_weight };
            cfg.eval_every = eval_every;
            cfg.seed = seed;
            cfg.export_bf16 = !f32_weights;
            cfg.stage = stage;

            let tr = FeaturePairDataset::load_safetensors(&train_data)?;
            let va = FeaturePairDataset::load_safetensors(&val_data)?;
            let (_, receipt) = train_connector(&cfg, &tr, &va, init_from.as_deref(), &out)?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
        }
        Cmd::Inspect { path } => {
            let insp = inspect_projector(&path)?;
            println!("{}", serde_json::to_string_pretty(&insp)?);
        }
        Cmd::Pairs {
            demo,
            modality,
            target,
            in_dim,
            out_dim,
            samples,
            val_ratio,
            seed,
            out_dir,
            manifest,
            trunk_feats,
            target_embd,
            tokenizer,
            annul_url,
        } => {
            let result = run_pairs(&PairsOptions {
                demo,
                modality,
                target,
                in_dim,
                out_dim,
                samples,
                val_ratio,
                seed,
                out_dir,
                manifest,
                trunk_feats,
                target_embd,
                tokenizer,
                annul_url,
            })?;
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
    }
    Ok(())
}
