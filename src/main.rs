// SPDX-License-Identifier: Apache-2.0
//! The `incubator` CLI: Vulkan/Metal/CPU probe, Nano head-sit, GPT-OSS, and Inkling recut tools.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use incubator::vk;

#[derive(Parser)]
#[command(
    name = "incubator",
    version = incubator::VERSION_LINE,
    about = "Kith Incubator: Rust Vulkan (ash) + Apple Metal + CPU training engine"
)]
struct Cli {
    #[command(subcommand)]
    verb: Verb,
}

#[derive(Subcommand)]
enum Verb {
    /// Inspect Vulkan physical devices, extensions, memory limits, and host memory budget as JSON
    Probe {
        /// GiB held back from host memory limit (finite, >= 0)
        #[arg(long, default_value = "8", allow_hyphen_values = true)]
        margin_gib: String,
        /// Print the probe plan and host memory without opening the Vulkan loader
        #[arg(long)]
        dry_run: bool,
        /// Accept non-RADV Vulkan drivers (e.g. MoltenVK on macOS) for shape/numerics verification
        #[arg(long)]
        local_shape: bool,
    },
    /// Composable Nano head sit (`urgency-read`, `urgency-ns`, `score-trim`, `score-pairm`, `noul-flips`, `noul-well`, `which-tool`)
    NanoSit(NanoSitCli),
    /// Nano v3 weight-shared loop sit (`route-attr`, `binary`, `ladder`) on CPU or Vulkan
    NanoLoopSit(NanoLoopSitCli),
    /// Standalone pure-Rust HTTP/1.1 server for a Nano v2/v3 safetensors bundle (Metal / Vulkan / CPU, zero PyTorch)
    ServeNano(ServeNanoCli),
    /// Nano route_attr head/LoRA sit over exported features (CPU or Vulkan)
    NanoAttrSit(NanoAttrSitCli),
    /// Extract frozen Nano body features on Vulkan/CPU into an existing export directory
    NanoFeats(NanoFeatsCli),
    /// Build a GPT-OSS front cache (`0..start`) from GGUF shards
    GptOssCache(GptOssCacheCli),
    /// Score GPT-OSS turn log-probs from a teacher front cache (`start..n_layers` + `lm_head`)
    GptOssScoreTeacher(GptOssScoreTeacherCli),
    /// Run a GPT-OSS controllers-first loop sit with clamped-at-zero OPD and GGUF LoRA output
    GptOssLoopSit(GptOssLoopSitCli),
    /// Layer-by-layer parity forward on a quantized Inkling GGUF
    #[command(alias = "recut-parity")]
    MoeRecutParity(RecutParityCli),
    /// Build an Inkling boundary hidden-state cache from GGUF
    #[command(alias = "recut-cache")]
    MoeRecutCache(RecutCacheCli),
    /// Tokenize rendered text rows into prompt_ids and turn_ids using tokenizer.json
    #[command(alias = "recut-tokenize")]
    MoeRecutTokenize(RecutTokenizeCli),
    /// Score exact per-token teacher log-probs layer-by-layer for clamped-at-zero OPD
    #[command(alias = "recut-score-teacher")]
    MoeRecutScoreTeacher(RecutScoreTeacherCli),
    /// Run an Inkling tail LoRA + native loop-controller + OPD sit over a boundary cache (Metal or CPU)
    #[command(alias = "recut-sit")]
    MoeRecutSit(RecutSitCli),
    /// Held-out validation CE and OPD advantage scale sweep for saved LoRA, loop-delta, and special-head sidecars
    #[command(alias = "recut-eval")]
    MoeRecutEval(RecutEvalCli),
    /// Stream-bake LoRA adapters, direct F32 loop deltas, and/or special-token `lm_head` row-slice deltas into a base GGUF
    #[command(alias = "moe-recut-bake")]
    RecutBake(RecutBakeCli),
    /// Pure-Rust multi-threaded Inkling-2 safetensors -> BF16/F32 GGUF packer
    #[command(alias = "moe-recut-pack-bf16")]
    RecutPackBf16(RecutPackBf16Cli),
}

fn probe_cmd(margin_gib: String, dry_run: bool, local_shape: bool) -> u8 {
    let margin: f64 = match margin_gib.parse::<f64>() {
        Ok(v) if v.is_finite() && v >= 0.0 => v,
        _ => {
            eprintln!("probe: --margin-gib must be a finite number >= 0, got {margin_gib:?}");
            return 2;
        }
    };
    let (ok, val) = if dry_run { vk::probe::probe_dry_run(margin) } else { vk::probe::probe(margin, local_shape) };
    println!("{}", serde_json::to_string_pretty(&val).unwrap());
    if ok { 0 } else { 1 }
}

#[derive(Args)]
struct NanoAttrSitCli {
    /// the Python reference's dir (export.json, export.safetensors)
    #[arg(long)]
    export: PathBuf,
    /// The head written here (safetensors); its sheet beside it (.json)
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 0)]
    seed: i64,
    #[arg(long, default_value_t = 30)]
    epochs: usize,
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,
    /// The route loss's weight beside the attributes (the Python reference); 0 is the attributes alone
    #[arg(long, default_value_t = 0.0)]
    route_w: f64,
    #[arg(long, default_value_t = 0.1)]
    drop: f64,
    /// Sit mask mode: kun (keep_unless_new, default), plain (uses --keep-density), or off
    #[arg(long, default_value = "kun")]
    mask: String,
    /// Zero-init route_attr.3.{weight,bias} for a clean first-sit (requires --mask off)
    #[arg(long)]
    fresh_head: bool,
    /// keep_unless_new's keep density (NANO_SIT_KEEP_DENSITY) and new density (NANO_SIT_NEW_DENSITY)
    #[arg(long, default_value_t = 0.25)]
    keep_density: f64,
    #[arg(long, default_value_t = 0.5)]
    new_density: f64,
    /// avg (mean over second half of epochs), best-val (peak val_route_acc epoch), or last
    #[arg(long, default_value = "avg")]
    pick: String,
    /// cpu (the f32 reference tape) or vk (the Vulkan device, INCUBATOR_VK_DEVICE)
    #[arg(long, default_value = "cpu")]
    device: String,
    /// AdamW's arithmetic: cpu or rocm (round::adamw::Form)
    #[arg(long, default_value = "cpu")]
    adam_form: String,
    /// own (the sit's own loop: 8-row batches, the loss on the tape, the step on the device) or reference (a row at a time, the
    /// loss and the step on the host)
    #[arg(long = "loop", default_value = "own")]
    walk: String,
    /// F1's body sit: lora_route (B = 0, first sit free) on the f32 model body beside route_attr; the export must carry model weights
    /// (the Python reference --body). Writes route_attr.*, lora_route.* and both switches
    #[arg(long)]
    body: bool,
}

#[derive(clap::Args, Debug)]
struct NanoFeatsCli {
    /// the export whose rows are read (export.json, export.safetensors); never written
    #[arg(long)]
    export: PathBuf,
    /// an export carrying model weights (the Python reference --body) of the same keep
    #[arg(long)]
    body: PathBuf,
    /// a new dir: export.json (with a "features" record) and export.safetensors with our features
    #[arg(long)]
    out: PathBuf,
}

fn nano_feats(a: NanoFeatsCli) -> u8 {
    use incubator::nano::{attr, attr_body, tensors};
    let run = || -> anyhow::Result<()> {
        anyhow::ensure!(!a.out.exists(), "{} stands (kept by name)", a.out.display());
        let ex = attr::Export::read(&a.export)?;
        let bmeta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(a.body.join("export.json"))?)?;
        anyhow::ensure!(bmeta["keep"]["sha256"] == ex.meta["keep"]["sha256"], "the body export's keep {} is not the export's {}", bmeta["keep"]["sha256"], ex.meta["keep"]["sha256"]);
        let be = attr_body::BodyExport::read(&a.body, &bmeta)?;
        let l4 = std::env::var("INCUBATOR_LIFT_F16_COOPMAT").as_deref() == Ok("1");
        let dev = vk::devtape::VkDevice::open(if l4 { 6_300_000_000 } else { 4_200_000_000 }, 8_000_000_000).map_err(|e| anyhow::anyhow!("vk: {e}"))?;
        let on = dev.gpu.coopmat_bf16;
        let mut log = |s: &str| eprintln!("{s}");
        let (bare, kind) = attr_body::rust_features(dev, &ex, &be, &mut log)?;
        // against torch's features in the export: cosine per row, its worst and its mean, and the largest |difference|
        let cmp = |ours: &[Vec<f32>], torch: &[Vec<f32>]| {
            let (mut worst, mut sum, mut maxd) = (1.0f64, 0.0f64, 0.0f64);
            for (o, t) in ours.iter().zip(torch) {
                let (mut d, mut no, mut nt) = (0f64, 0f64, 0f64);
                for (x, y) in o.iter().zip(t) {
                    d += *x as f64 * *y as f64;
                    no += (*x as f64).powi(2);
                    nt += (*y as f64).powi(2);
                    maxd = maxd.max((x - y).abs() as f64);
                }
                let c = d / (no.sqrt() * nt.sqrt()).max(1e-300);
                worst = worst.min(c);
                sum += c;
            }
            (worst, sum / ours.len().max(1) as f64, maxd)
        };
        let (wb, mb, db) = cmp(&bare, &ex.feat_bare);
        let (wk, mk, dk) = cmp(&kind, &ex.feat_kind);
        let l3 = std::env::var("INCUBATOR_LIFT_ATTN_TILES").as_deref() == Ok("1");
        eprintln!(
            "nano-feats: ours ({}{}) vs torch's export: bare cos worst {wb:.6} mean {mb:.6} max-abs {db:.3e} · kind cos worst {wk:.6} mean {mk:.6} max-abs {dk:.3e}",
            if on { "L4 bf16 coopmat" } else { "f32" },
            if l3 { ", L3 attention tiles" } else { "" }
        );
        std::fs::create_dir_all(&a.out)?;
        let t = tensors::read(&a.export.join("export.safetensors"))?;
        let (n, h) = (ex.rows.len(), ex.h);
        let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        for (name, v) in &t {
            let data = match name.as_str() {
                "feat_bare" => bare.iter().flatten().copied().collect(),
                "feat_kind" => kind.iter().flatten().copied().collect(),
                _ => v.f32(),
            };
            entries.push((name.clone(), v.shape.clone(), data));
        }
        anyhow::ensure!(entries.iter().any(|e| e.0 == "feat_bare" && e.2.len() == n * h), "feat_bare is not [{n}, {h}]");
        let mut meta = ex.meta.clone();
        meta["features"] = serde_json::json!({"by": "incubator nano-feats (our body on the device)", "l4": on, "l3": l3, "from": a.export.display().to_string(),
            "body": a.body.display().to_string(), "vs_torch": {"bare": {"cos_worst": wb, "cos_mean": mb, "max_abs": db}, "kind": {"cos_worst": wk, "cos_mean": mk, "max_abs": dk}}});
        attr::write_entries(&a.out.join("export.safetensors"), &entries, &meta["features"])?;
        std::fs::write(a.out.join("export.json"), serde_json::to_string(&meta)?)?;
        eprintln!("nano-feats: wrote {}", a.out.display());
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("nano-feats: FAILED: {e:#}");
            1
        }
    }
}

fn nano_attr_sit(a: NanoAttrSitCli) -> u8 {
    use incubator::nano::{attr, sit_mask};
    let run = || -> anyhow::Result<()> {
        anyhow::ensure!(a.lr.is_finite() && a.lr > 0.0, "--lr {} must be finite and > 0", a.lr);
        anyhow::ensure!(a.drop.is_finite() && (0.0..1.0).contains(&a.drop), "--drop {} must be finite and in [0, 1)", a.drop);
        anyhow::ensure!(a.route_w.is_finite() && a.route_w >= 0.0, "--route-w {} must be finite and >= 0", a.route_w);
        anyhow::ensure!(a.keep_density.is_finite() && (0.0..=1.0).contains(&a.keep_density), "--keep-density {} must be finite and in [0, 1]", a.keep_density);
        anyhow::ensure!(a.new_density.is_finite() && (0.0..=1.0).contains(&a.new_density), "--new-density {} must be finite and in [0, 1]", a.new_density);
        let mode = match a.mask.as_str() {
            "kun" | "keep_unless_new" => sit_mask::Mode::KeepUnlessNew { keep: a.keep_density, new: a.new_density },
            "plain" => sit_mask::Mode::Plain { density: a.keep_density },
            "off" => sit_mask::Mode::Off,
            m => anyhow::bail!("mask {m:?}: kun, plain, or off"),
        };
        if a.fresh_head && mode != sit_mask::Mode::Off {
            anyhow::bail!("--fresh-head requires --mask off (zero-initing route_attr.3 is only for a clean first sit)");
        }
        let ex = attr::Export::read(&a.export)?;
        let cfg = attr::Walk {
            epochs: a.epochs,
            lr: a.lr,
            wd: 0.0,
            drop: a.drop,
            route_w: a.route_w,
            seed: a.seed,
            accumulate: 8,
            pick: match a.pick.as_str() {
                "avg" => attr::AttrPick::Avg,
                "best-val" => attr::AttrPick::BestVal,
                "last" => attr::AttrPick::Last,
                p => anyhow::bail!("pick {p:?}: avg, best-val, or last"),
            },
            mode,
            fresh_head: a.fresh_head,
            adam_form: match a.adam_form.as_str() {
                "cpu" => incubator::round::adamw::Form::Cpu,
                "rocm" => incubator::round::adamw::Form::Rocm,
                f => anyhow::bail!("adam-form {f:?}: cpu or rocm"),
            },
        };
        eprintln!("nano-attr-sit: rows {} (fit {}) h {} seed {} route_w {} device {}", ex.rows.len(), ex.rows.iter().filter(|r| r.fit).count(), ex.h, a.seed, a.route_w, a.device);
        let mut log = |s: &str| eprintln!("{s}");
        if a.body {
            use incubator::nano::attr_body;
            let be = attr_body::BodyExport::read(&a.export, &ex.meta)?;
            let sat = match a.device.as_str() {
                "cpu" => attr_body::sit_body(incubator::cpu::CpuDevice::<f32>::new(), &ex, &be, &cfg, &mut log)?,
                "vk" => {
                    // the step block past one allocation (vk::arena's blocks): a row to 2048 tokens (NANO_F1_STEP_GB, 8)
                    let step_gb: f64 = std::env::var("NANO_F1_STEP_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(8.0);
                    // the f32 model body is 3.42 GB; L4's bf16 shadows (W and W^T) add 1.8 GB under the lift (the params past one allocation
                    // are blocks too)
                    let persist = if std::env::var("INCUBATOR_LIFT_F16_COOPMAT").as_deref() == Ok("1") { 6_300_000_000 } else { 4_200_000_000 };
                    let dev = vk::devtape::VkDevice::open(persist, (step_gb * 1e9) as u64).map_err(|e| anyhow::anyhow!("vk: {e}"))?;
                    attr_body::sit_body(dev, &ex, &be, &cfg, &mut log)?
                }
                d => anyhow::bail!("device {d:?}: cpu or vk"),
            };
            let names: Vec<String> = serde_json::from_value(sat.sheet["names"].clone())?;
            let shapes: Vec<Vec<usize>> = serde_json::from_value(sat.sheet["shapes"].clone())?;
            let mut sheet = sat.sheet["sheet"].clone();
            sheet["device"] = serde_json::json!(a.device);
            attr_body::write_body_head(&a.out, &names, &shapes, &sat.head, &sheet)?;
            std::fs::write(a.out.with_extension("json"), serde_json::to_string_pretty(&sheet)?)?;
            eprintln!("nano-attr-sit: wrote {} (route_attr + lora_route)", a.out.display());
            return Ok(());
        }
        let own = match a.walk.as_str() {
            "own" => true,
            "reference" => false,
            w => anyhow::bail!("loop {w:?}: own or reference"),
        };
        let sat = match (a.device.as_str(), own) {
            ("cpu", true) => attr::sit_dev(incubator::cpu::CpuDevice::<f32>::new(), &ex, &cfg, &mut log)?,
            ("cpu", false) => attr::sit(incubator::cpu::CpuDevice::<f32>::new(), &ex, &cfg, &mut log)?,
            ("vk", _) => {
                let dev = vk::devtape::VkDevice::open(1 << 28, 1 << 27).map_err(|e| anyhow::anyhow!("vk: {e}"))?;
                if own { attr::sit_dev(dev, &ex, &cfg, &mut log)? } else { attr::sit(dev, &ex, &cfg, &mut log)? }
            }
            (d, _) => anyhow::bail!("device {d:?}: cpu or vk"),
        };
        let mut sheet = sat.sheet;
        sheet["device"] = serde_json::json!(a.device);
        sheet["loop"] = serde_json::json!(a.walk);
        attr::write_head(&a.out, ex.h, &sat.head, &sheet)?;
        std::fs::write(a.out.with_extension("json"), serde_json::to_string_pretty(&sheet)?)?;
        eprintln!("nano-attr-sit: wrote {}", a.out.display());
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("nano-attr-sit: FAILED: {e:#}");
            1
        }
    }
}

#[derive(Args)]
struct NanoSitCli {
    /// Leg to sit: urgency-read | urgency-ns | score-trim | score-pairm | noul-flips | noul-well | which-tool
    #[arg(long)]
    leg: String,
    /// Export directory holding export.json and export.safetensors
    #[arg(long)]
    export: PathBuf,
    /// Output head safetensors (JSON sheet written beside it as .json)
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 0)]
    seed: i64,
    #[arg(long)]
    epochs: Option<usize>,
    /// Mini-batch size (0 = full batch; default depends on leg)
    #[arg(long)]
    batch_size: Option<usize>,
    #[arg(long)]
    lr: Option<f64>,
    #[arg(long)]
    wd: Option<f64>,
    /// Optional global L2 gradient norm bound (0 disables)
    #[arg(long)]
    max_grad_norm: Option<f64>,
    /// magnitude-mask sit mask mode: off | plain | kun (default: plain for later sits, off for first sits)
    #[arg(long)]
    mask: Option<String>,
    #[arg(long, default_value_t = 0.5)]
    mask_density: f64,
    #[arg(long, default_value_t = 0.5)]
    new_density: f64,
    /// Restore claimed coordinates after each step so decoupled weight decay cannot move them
    #[arg(long)]
    restore_masked: bool,
    /// Explicitly allow an unmasked later sit on a keep head (overrides magnitude-mask default guard)
    #[arg(long)]
    allow_unmasked_later_sit: bool,
    /// For urgency-read: sure | acc | loss (default sure)
    #[arg(long, default_value = "sure")]
    read_pick: String,
    /// For urgency-read: optional explicit positive-class weight in BCE (default: auto class-balanced)
    #[arg(long)]
    pos_weight: Option<f32>,
    /// Early-stop patience in epochs (0 disables; score-trim defaults to 25, noul-well to 8)
    #[arg(long)]
    patience: Option<usize>,
    /// Label smoothing for score-pairm / noul-flips / noul-well (default 0.1)
    #[arg(long, default_value_t = 0.1)]
    smooth: f64,
    /// For score-trim / noul-well: L2 pull on the residual (default 1e-2 for score-trim, 0.0 for noul-well)
    #[arg(long)]
    l2: Option<f64>,
    /// For noul-well: L2 anchor pull on exact-ask anchor rows (default 0.0)
    #[arg(long, default_value_t = 0.0)]
    l2_anchor: f64,
    /// For score-trim: optional within-ask pairwise ranking BCE weight (default 0.0)
    #[arg(long, default_value_t = 0.0)]
    rank_w: f64,
    #[arg(long, default_value_t = 0.5)]
    rank_tau: f64,
    /// For score-pairm: temperature lock during training (default 1.0)
    #[arg(long, default_value_t = 1.0)]
    lock_t: f64,
    /// For score-pairm: optional Spearman expected-rung loss weight (default 0.0)
    #[arg(long, default_value_t = 0.0)]
    spearman_w: f64,
    /// For noul-flips: enable negation gate z = r * (1 - 2 * sigmoid(nl))
    #[arg(long)]
    neg_gate: bool,
    /// For noul-flips: negation gate supervision weight (default 1.0)
    #[arg(long, default_value_t = 1.0)]
    neg_w: f64,
    /// For noul-flips: freeze base noul_pairm (room_gate=1) and train only noul_pairm_x
    #[arg(long)]
    room_gate: bool,
    /// For noul-flips: use mean over domains instead of minimax for early stop
    #[arg(long)]
    stop_mean: bool,
    /// Disable held-out temperature calibration (score-pairm / noul-flips)
    #[arg(long)]
    no_calibrate: bool,
    /// Device: cpu or vk
    #[arg(long, default_value = "cpu")]
    device: String,
    /// AdamW arithmetic: cpu or rocm
    #[arg(long, default_value = "cpu")]
    adam_form: String,
}

fn nano_sit(a: NanoSitCli) -> u8 {
    use incubator::nano::legs::{noul, score_pairm, score_trim, urgency, which_tool};
    use incubator::nano::runner::{run_sit, NanoLeg, PickPolicy, SitCfg};
    use incubator::nano::sit_mask::Mode;
    use incubator::nano::stepper::StepCfg;
    use incubator::round::adamw::Form;

    fn run_on<L: NanoLeg>(dev_name: &str, leg: &mut L, cfg: &SitCfg, out: &std::path::Path) -> anyhow::Result<()> {
        let mut log = |s: &str| eprintln!("{s}");
        let sat = match dev_name {
            "cpu" => run_sit(incubator::cpu::CpuDevice::<f32>::new(), leg, cfg, &mut log)?,
            "vk" => {
                let dev = vk::devtape::VkDevice::open(1 << 28, 1 << 27).map_err(|e| anyhow::anyhow!("vk: {e}"))?;
                run_sit(dev, leg, cfg, &mut log)?
            }
            other => anyhow::bail!("device {other:?}: expected cpu or vk"),
        };
        sat.write(out)?;
        eprintln!("nano-sit ({}): wrote {}", leg.leg_name(), out.display());
        Ok(())
    }

    fn parse_mask(raw: Option<&str>, density: f64, new_density: f64, is_later_keep: bool, allow_unmasked: bool) -> anyhow::Result<(Mode, bool)> {
        match raw {
            None if is_later_keep => Ok((Mode::Plain { density }, true)),
            None => Ok((Mode::Off, false)),
            Some("off") | Some("0") => {
                if is_later_keep && !allow_unmasked {
                    anyhow::bail!("later sit on keep head requires a sit mask (default plain 0.5 + restore_masked); pass --allow-unmasked-later-sit to override");
                }
                Ok((Mode::Off, false))
            }
            Some("plain") | Some("1") => Ok((Mode::Plain { density }, is_later_keep)),
            Some("kun") | Some("keep_unless_new") | Some("2") => Ok((Mode::KeepUnlessNew { keep: density, new: new_density }, false)),
            Some(other) => anyhow::bail!("mask {other:?}: expected off|plain|kun"),
        }
    }

    let run = || -> anyhow::Result<()> {
        anyhow::ensure!(a.mask_density.is_finite() && (0.0..=1.0).contains(&a.mask_density), "--mask-density {} must be finite in [0, 1]", a.mask_density);
        anyhow::ensure!(a.new_density.is_finite() && (0.0..=1.0).contains(&a.new_density), "--new-density {} must be finite in [0, 1]", a.new_density);
        anyhow::ensure!(a.smooth.is_finite() && (0.0..=1.0).contains(&a.smooth), "--smooth {} must be finite in [0, 1]", a.smooth);
        if let Some(l2) = a.l2 {
            anyhow::ensure!(l2.is_finite() && l2 >= 0.0, "--l2 {l2} must be finite and >= 0");
        }
        anyhow::ensure!(a.l2_anchor.is_finite() && a.l2_anchor >= 0.0, "--l2-anchor {} must be finite and >= 0", a.l2_anchor);
        anyhow::ensure!(a.rank_w.is_finite() && a.rank_w >= 0.0, "--rank-w {} must be finite and >= 0", a.rank_w);
        anyhow::ensure!(a.rank_tau.is_finite() && a.rank_tau > 0.0, "--rank-tau {} must be finite and > 0", a.rank_tau);
        anyhow::ensure!(a.lock_t.is_finite() && a.lock_t > 0.0, "--lock-t {} must be finite and > 0", a.lock_t);
        anyhow::ensure!(a.spearman_w.is_finite() && a.spearman_w >= 0.0, "--spearman-w {} must be finite and >= 0", a.spearman_w);
        anyhow::ensure!(a.neg_w.is_finite() && a.neg_w >= 0.0, "--neg-w {} must be finite and >= 0", a.neg_w);
        if let Some(lr) = a.lr {
            anyhow::ensure!(lr.is_finite() && lr > 0.0, "--lr {lr} must be finite and > 0");
        }
        if let Some(wd) = a.wd {
            anyhow::ensure!(wd.is_finite() && wd >= 0.0, "--wd {wd} must be finite and >= 0");
        }
        if let Some(gn) = a.max_grad_norm {
            anyhow::ensure!(gn.is_finite() && gn >= 0.0, "--max-grad-norm {gn} must be finite and >= 0");
        }
        if let Some(pw) = a.pos_weight {
            anyhow::ensure!(pw.is_finite() && pw > 0.0, "--pos-weight {pw} must be finite and > 0");
        }
        let adam_form = match a.adam_form.as_str() {
            "cpu" => Form::Cpu,
            "rocm" => Form::Rocm,
            other => anyhow::bail!("adam-form {other:?}: expected cpu|rocm"),
        };
        let mut cfg = SitCfg {
            seed: a.seed,
            step: StepCfg { adam_form, ..StepCfg::default() },
            ..SitCfg::default()
        };
        match a.leg.as_str() {
            "urgency-read" => {
                let ex = urgency::ReadHeadExport::read(&a.export)?;
                let is_later = ex.keep.is_some();
                let (mode, auto_restore) = parse_mask(a.mask.as_deref(), a.mask_density, a.new_density, is_later, a.allow_unmasked_later_sit)?;
                let pick = urgency::ReadPick::parse(&a.read_pick)?;
                let mut leg = urgency::ReadHeadLeg::with_cfg(
                    ex,
                    urgency::ReadHeadCfg { pick, pos_weight: a.pos_weight },
                    a.seed,
                )?;
                cfg.epochs = a.epochs.unwrap_or(300);
                cfg.batch_size = a.batch_size.unwrap_or(0);
                cfg.step.lr = a.lr.unwrap_or(3e-3);
                cfg.step.wd = a.wd.unwrap_or(1e-2);
                cfg.step.mode = mode;
                cfg.step.restore_masked = a.restore_masked || auto_restore;
                cfg.step.max_grad_norm = a.max_grad_norm.filter(|&v| v > 0.0);
                cfg.pick = PickPolicy::BestMetric { patience: a.patience.unwrap_or(0), min_delta: 0.0 };
                run_on(&a.device, &mut leg, &cfg, &a.out)
            }
            "urgency-ns" => {
                let ex = urgency::UrgencyNsExport::read(&a.export)?;
                let is_later = ex.keep.is_some();
                let (mode, auto_restore) = parse_mask(a.mask.as_deref(), a.mask_density, a.new_density, is_later, a.allow_unmasked_later_sit)?;
                let mut leg = urgency::UrgencyNsLeg::new(ex, a.seed);
                cfg.epochs = a.epochs.unwrap_or(400);
                cfg.batch_size = a.batch_size.unwrap_or(0);
                cfg.step.lr = a.lr.unwrap_or(3e-3);
                cfg.step.wd = a.wd.unwrap_or(1e-2);
                cfg.step.mode = mode;
                cfg.step.restore_masked = a.restore_masked || auto_restore;
                cfg.step.max_grad_norm = a.max_grad_norm.filter(|&v| v > 0.0);
                cfg.pick = PickPolicy::BestMetric { patience: a.patience.unwrap_or(0), min_delta: 0.0 };
                run_on(&a.device, &mut leg, &cfg, &a.out)
            }
            "score-trim" => {
                let (mode, _) = parse_mask(a.mask.as_deref(), a.mask_density, a.new_density, false, true)?;
                let ex = score_trim::ScoreTrimExport::read(&a.export)?;
                let st_cfg = score_trim::ScoreTrimCfg { l2: a.l2.unwrap_or(1e-2), rank_w: a.rank_w, rank_tau: a.rank_tau };
                let mut leg = score_trim::ScoreTrimLeg::new(ex, st_cfg, a.seed);
                cfg.epochs = a.epochs.unwrap_or(200);
                cfg.batch_size = a.batch_size.unwrap_or(64);
                cfg.step.lr = a.lr.unwrap_or(1e-3);
                cfg.step.wd = a.wd.unwrap_or(1e-2);
                cfg.step.mode = mode;
                cfg.step.restore_masked = a.restore_masked;
                cfg.step.max_grad_norm = Some(a.max_grad_norm.unwrap_or(1.0)).filter(|&v| v > 0.0);
                cfg.pick = PickPolicy::BestMetric { patience: a.patience.unwrap_or(25), min_delta: 1e-4 };
                run_on(&a.device, &mut leg, &cfg, &a.out)
            }
            "score-pairm" => {
                let ex = score_pairm::ScorePairmExport::read(&a.export)?;
                let is_later = ex.keep.is_some();
                let (mode, auto_restore) = parse_mask(a.mask.as_deref(), a.mask_density, a.new_density, is_later, a.allow_unmasked_later_sit)?;
                let sp_cfg = score_pairm::ScorePairmCfg {
                    smooth: a.smooth,
                    lock_t: a.lock_t,
                    spearman_w: a.spearman_w,
                    rank_tau: a.rank_tau,
                    calibrate: !a.no_calibrate,
                };
                let mut leg = score_pairm::ScorePairmLeg::new(ex, sp_cfg, a.seed)?;
                cfg.epochs = a.epochs.unwrap_or(60);
                cfg.batch_size = a.batch_size.unwrap_or(32);
                cfg.step.lr = a.lr.unwrap_or(1e-3);
                cfg.step.wd = a.wd.unwrap_or(1e-2);
                cfg.step.mode = mode;
                cfg.step.restore_masked = a.restore_masked || auto_restore;
                cfg.step.max_grad_norm = a.max_grad_norm.filter(|&v| v > 0.0);
                cfg.pick = PickPolicy::BestMetric { patience: a.patience.unwrap_or(0), min_delta: 0.0 };
                run_on(&a.device, &mut leg, &cfg, &a.out)
            }
            "noul-flips" => {
                let ex = noul::NoulFlipsExport::read(&a.export)?;
                let is_later = ex.keep_x.is_some()
                    || (!a.room_gate && ex.keep_base.is_some())
                    || (a.neg_gate && ex.keep_neg.is_some());
                let (mode, auto_restore) = parse_mask(a.mask.as_deref(), a.mask_density, a.new_density, is_later, a.allow_unmasked_later_sit)?;
                let nf_cfg = noul::NoulFlipsCfg {
                    smooth: a.smooth,
                    gate: a.neg_gate,
                    neg_w: a.neg_w,
                    room_gate: a.room_gate,
                    stop_minimax: !a.stop_mean,
                    calibrate: !a.no_calibrate,
                };
                let mut leg = noul::NoulFlipsLeg::new(ex, nf_cfg, a.seed)?;
                cfg.epochs = a.epochs.unwrap_or(40);
                cfg.batch_size = a.batch_size.unwrap_or(64);
                cfg.step.lr = a.lr.unwrap_or(1e-3);
                cfg.step.wd = a.wd.unwrap_or(1e-2);
                cfg.step.mode = mode;
                cfg.step.restore_masked = a.restore_masked || auto_restore;
                cfg.step.max_grad_norm = a.max_grad_norm.filter(|&v| v > 0.0);
                cfg.pick = PickPolicy::BestMetric { patience: a.patience.unwrap_or(0), min_delta: 0.0 };
                run_on(&a.device, &mut leg, &cfg, &a.out)
            }
            "noul-well" => {
                let ex = noul::NoulWellExport::read(&a.export)?;
                let is_later = ex.keep.is_some();
                let (mode, auto_restore) = parse_mask(a.mask.as_deref(), a.mask_density, a.new_density, is_later, a.allow_unmasked_later_sit)?;
                let nw_cfg = noul::NoulWellCfg { smooth: a.smooth, l2_keep: a.l2.unwrap_or(0.0), l2_anchor: a.l2_anchor };
                let mut leg = noul::NoulWellLeg::new(ex, nw_cfg, a.seed)?;
                cfg.epochs = a.epochs.unwrap_or(60);
                cfg.batch_size = a.batch_size.unwrap_or(32);
                cfg.step.lr = a.lr.unwrap_or(1e-3);
                cfg.step.wd = a.wd.unwrap_or(1e-2);
                cfg.step.mode = mode;
                cfg.step.restore_masked = a.restore_masked || auto_restore;
                cfg.step.max_grad_norm = a.max_grad_norm.filter(|&v| v > 0.0);
                cfg.pick = PickPolicy::BestMetric { patience: a.patience.unwrap_or(8), min_delta: 1e-4 };
                run_on(&a.device, &mut leg, &cfg, &a.out)
            }
            "which-tool" => {
                let (mode, _) = parse_mask(a.mask.as_deref(), a.mask_density, a.new_density, false, true)?;
                let ex = which_tool::WhichToolExport::read(&a.export)?;
                let mut leg = which_tool::WhichToolLeg::new(ex);
                cfg.epochs = a.epochs.unwrap_or(400);
                cfg.batch_size = a.batch_size.unwrap_or(0);
                cfg.step.lr = a.lr.unwrap_or(3e-3);
                cfg.step.wd = a.wd.unwrap_or(1e-1);
                cfg.step.mode = mode;
                cfg.step.restore_masked = a.restore_masked;
                cfg.step.max_grad_norm = a.max_grad_norm.filter(|&v| v > 0.0);
                cfg.pick = PickPolicy::BestMetric { patience: a.patience.unwrap_or(0), min_delta: 0.0 };
                run_on(&a.device, &mut leg, &cfg, &a.out)
            }
            other => anyhow::bail!("unknown --leg {other:?}: expected urgency-read|urgency-ns|score-trim|score-pairm|noul-flips|noul-well|which-tool"),
        }
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("nano-sit: FAILED: {e:#}");
            1
        }
    }
}

#[derive(clap::Args)]
struct GptOssCacheCli {
    /// GGUF shard files (pass multiple --shard flags in order)
    #[arg(long = "shard", required = true)]
    shards: Vec<PathBuf>,
    /// Optional static worn GGUF LoRA adapters as PATH:SCALE
    #[arg(long = "dress")]
    dress: Vec<String>,
    /// First looped layer (prelude runs layers 0..start)
    #[arg(long)]
    start: usize,
    /// Rows JSONL (`prompt_ids`+`turn_ids` or `ids`+`lo`)
    #[arg(long)]
    rows: PathBuf,
    /// Output directory for `row-XXXXXX.f32` prelude caches
    #[arg(long)]
    cache: PathBuf,
    /// Optional Harmony `Reasoning:` effort override (`low`, `medium`, `high`) — must match student rollout tier (never score `low` rollouts with a `high` teacher)
    #[arg(long)]
    force_effort: Option<String>,
    /// Device backend: `vk` or `cpu`
    #[arg(long, default_value = "vk")]
    device: String,
    /// Persistent device arena budget in GiB
    #[arg(long, default_value_t = 36)]
    persist_gib: u64,
    /// Step device arena budget in GiB
    #[arg(long, default_value_t = 12)]
    step_gib: u64,
}

#[derive(clap::Args)]
struct GptOssScoreTeacherCli {
    /// GGUF shard files (pass multiple --shard flags in order)
    #[arg(long = "shard", required = true)]
    shards: Vec<PathBuf>,
    /// Optional static worn GGUF LoRA adapters as PATH:SCALE
    #[arg(long = "dress")]
    dress: Vec<String>,
    /// Prelude cut layer (loads layers `start..n_layers` + `lm_head`)
    #[arg(long)]
    start: usize,
    /// Input rows JSONL (`prompt_ids`+`turn_ids` or `ids`+`lo`, whole true turns)
    #[arg(long)]
    rows: PathBuf,
    /// Teacher prelude cache directory (built at matched tier: `high→high`, `medium→medium`, `low→low`)
    #[arg(long)]
    teacher_cache: PathBuf,
    /// Optional student prelude cache directory to measure exact `clamped_advantage(lp_T, lp_S)` diagnostics
    #[arg(long)]
    student_cache: Option<PathBuf>,
    /// Output JSONL with `teacher_lp` populated on every row
    #[arg(long)]
    out: PathBuf,
    /// Device backend: `vk` or `cpu`
    #[arg(long, default_value = "vk")]
    device: String,
    /// Persistent device arena budget in GiB
    #[arg(long, default_value_t = 48)]
    persist_gib: u64,
    /// Step device arena budget in GiB
    #[arg(long, default_value_t = 16)]
    step_gib: u64,
}

#[derive(clap::Args)]
struct GptOssLoopSitCli {
    /// GGUF shard files (pass multiple --shard flags in order)
    #[arg(long = "shard", required = true)]
    shards: Vec<PathBuf>,
    /// Optional static worn GGUF LoRA adapters as PATH:SCALE
    #[arg(long = "dress")]
    dress: Vec<String>,
    /// Loop block start layer (inclusive)
    #[arg(long)]
    start: usize,
    /// Loop block end layer (exclusive)
    #[arg(long)]
    end: usize,
    /// Controller bottleneck rank (Mini default: 64)
    #[arg(long, default_value_t = 64)]
    gate_rank: usize,
    /// Rows JSONL (last `--n-val` rows held out for validation)
    #[arg(long)]
    rows: PathBuf,
    /// Number of trailing rows reserved for validation
    #[arg(long, default_value_t = 40)]
    n_val: usize,
    /// Front cache directory built by `gpt-oss-cache`
    #[arg(long)]
    cache: PathBuf,
    /// Run output directory (checkpoints, GGUF sidecars, train.jsonl)
    #[arg(long)]
    out: PathBuf,
    /// Gradient accumulation rows per AdamW step
    #[arg(long, default_value_t = 8)]
    grad_accum: usize,
    /// Controller peak learning rate (`down`, `gain`, `forget`)
    #[arg(long, default_value_t = 3e-4)]
    lr_ctrl: f64,
    /// Message query peak learning rate
    #[arg(long, default_value_t = 3e-4)]
    lr_query: f64,
    /// Linear warmup steps
    #[arg(long, default_value_t = 5)]
    warmup_steps: u64,
    /// Cosine schedule total steps (0 = auto from train_rows / grad_accum)
    #[arg(long, default_value_t = 0)]
    total_steps: u64,
    /// Pass-2 loss weight
    #[arg(long, default_value_t = 0.35)]
    p2_weight: f64,
    /// Pass-3 loss weight
    #[arg(long, default_value_t = 0.65)]
    p3_weight: f64,
    /// Checkpoint cadence in rows
    #[arg(long, default_value_t = 25)]
    checkpoint_every: usize,
    /// Halt-on-worse check cadence in rows
    #[arg(long, default_value_t = 100)]
    halt_every: usize,
    /// Optional GGUF loop sidecar to resume controller weights from
    #[arg(long)]
    resume_sidecar: Option<PathBuf>,
    /// Random seed
    #[arg(long, default_value_t = 20261208)]
    seed: u64,
    /// Device backend: `vk` or `cpu`
    #[arg(long, default_value = "vk")]
    device: String,
    /// Persistent device arena budget in GiB
    #[arg(long, default_value_t = 28)]
    persist_gib: u64,
    /// Step device arena budget in GiB
    #[arg(long, default_value_t = 16)]
    step_gib: u64,
}

fn parse_dress_specs(raw: &[String]) -> Result<Vec<incubator::gpt_oss::load::DressSpec>, String> {
    let mut out = Vec::with_capacity(raw.len());
    for s in raw {
        let (p, sc) = s.rsplit_once(':').ok_or_else(|| format!("--dress expects PATH:SCALE, got {s:?}"))?;
        let scale: f32 = sc.parse().map_err(|e| format!("bad scale in --dress {s:?}: {e}"))?;
        out.push(incubator::gpt_oss::load::DressSpec { path: PathBuf::from(p), scale });
    }
    Ok(out)
}

fn gpt_oss_cache(a: GptOssCacheCli) -> u8 {
    use incubator::gpt_oss::{config::GptOssConfig, load, sit};
    let run = || -> Result<(), String> {
        let cfg = GptOssConfig::gpt_oss_120b();
        let shards = load::resolve_shards(&a.shards)?;
        let dress = parse_dress_specs(&a.dress)?;
        let rows = sit::load_rows_jsonl(&a.rows)?;
        let effort_id = match a.force_effort.as_deref() {
            Some(e) => Some(sit::parse_harmony_effort(e)?),
            None => None,
        };
        let built = match a.device.as_str() {
            "cpu" => {
                let mut tape = incubator::core::Tape::new(incubator::cpu::CpuDevice::<f32>::new());
                let body = load::load_body(&shards, &dress, &cfg, 0, a.start, true, false, &mut tape)?;
                sit::build_front_cache_with_effort(&body, &mut tape, &rows, a.start, &a.cache, effort_id)?
            }
            "vk" => {
                let mut dev = vk::devtape::VkDevice::open_with(
                    a.persist_gib << 30,
                    a.step_gib << 30,
                    vk::devtape::DeviceLifts::ALL_ON,
                )
                .map_err(|e| format!("vk: {e}"))?;
                dev.record = true;
                let mut tape = incubator::core::Tape::new(dev);
                let body = load::load_body(&shards, &dress, &cfg, 0, a.start, true, false, &mut tape)?;
                sit::build_front_cache_with_effort(&body, &mut tape, &rows, a.start, &a.cache, effort_id)?
            }
            d => return Err(format!("device {d:?}: vk or cpu")),
        };
        eprintln!("gpt-oss-cache: built {built} of {} rows into {}", rows.len(), a.cache.display());
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("gpt-oss-cache: FAILED: {e}");
            1
        }
    }
}

fn gpt_oss_score_teacher(a: GptOssScoreTeacherCli) -> u8 {
    use incubator::gpt_oss::{config::GptOssConfig, load, sit};
    let run = || -> Result<(), String> {
        let cfg = GptOssConfig::gpt_oss_120b();
        let shards = load::resolve_shards(&a.shards)?;
        let dress = parse_dress_specs(&a.dress)?;
        let rows = sit::load_rows_jsonl(&a.rows)?;
        let summary = match a.device.as_str() {
            "cpu" => {
                let mut tape = incubator::core::Tape::new(incubator::cpu::CpuDevice::<f32>::new());
                let body = load::load_body(&shards, &dress, &cfg, a.start, cfg.n_layers, false, true, &mut tape)?;
                sit::score_teacher_logprobs(&body, &mut tape, &rows, a.start, &a.teacher_cache, a.student_cache.as_deref(), &a.out, 64)?
            }
            "vk" => {
                let mut dev = vk::devtape::VkDevice::open_with(
                    a.persist_gib << 30,
                    a.step_gib << 30,
                    vk::devtape::DeviceLifts::ALL_ON,
                )
                .map_err(|e| format!("vk: {e}"))?;
                dev.record = true;
                let mut tape = incubator::core::Tape::new(dev);
                let body = load::load_body(&shards, &dress, &cfg, a.start, cfg.n_layers, false, true, &mut tape)?;
                sit::score_teacher_logprobs(&body, &mut tape, &rows, a.start, &a.teacher_cache, a.student_cache.as_deref(), &a.out, 64)?
            }
            d => return Err(format!("device {d:?}: vk or cpu")),
        };
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("gpt-oss-score-teacher: FAILED: {e}");
            1
        }
    }
}

fn gpt_oss_loop_sit(a: GptOssLoopSitCli) -> u8 {
    use incubator::gpt_oss::{config::GptOssConfig, load, sit};
    use incubator::loop_ctrl::LoopCtrls;
    let run = || -> Result<(), String> {
        let cfg = GptOssConfig::gpt_oss_120b();
        let shards = load::resolve_shards(&a.shards)?;
        let dress = parse_dress_specs(&a.dress)?;
        let rows = sit::load_rows_jsonl(&a.rows)?;
        if a.n_val == 0 || a.n_val >= rows.len() {
            return Err(format!("--n-val {} must be in 1..{}", a.n_val, rows.len()));
        }
        let split = rows.len() - a.n_val;
        let (train_rows, val_rows) = (&rows[..split], &rows[split..]);
        let auto_steps = train_rows.len().div_ceil(a.grad_accum.max(1)) as u64;
        let scfg = sit::SitConfig {
            start: a.start,
            end: a.end,
            gate_rank: a.gate_rank,
            passes_max: 3,
            grad_accum: a.grad_accum,
            lr_ctrl: a.lr_ctrl,
            lr_query: a.lr_query,
            warmup_steps: a.warmup_steps,
            total_steps: if a.total_steps > 0 { a.total_steps } else { auto_steps.max(1) },
            max_grad_norm: 1.0,
            p2_weight: a.p2_weight,
            p3_weight: a.p3_weight,
            lean_head_chunk: 64,
            checkpoint_every: a.checkpoint_every,
            halt_every: a.halt_every,
            seed: a.seed,
            checkpoint_layers: true,
        };
        let cks = match a.device.as_str() {
            "cpu" => {
                let mut tape = incubator::core::Tape::new(incubator::cpu::CpuDevice::<f32>::new());
                let body = load::load_body(&shards, &dress, &cfg, a.start, cfg.n_layers, false, true, &mut tape)?;
                let ctrls = LoopCtrls::init_closed(&mut tape, a.start, a.end, a.gate_rank, cfg.hidden, a.seed).map_err(|e| e.to_string())?;
                if let Some(p) = a.resume_sidecar.as_ref() {
                    ctrls.load_from_sidecar(&mut tape, p)?;
                }
                sit::run_sit(&body, &ctrls, &mut tape, train_rows, val_rows, &a.cache, &a.out, &scfg)?
            }
            "vk" => {
                let mut dev = vk::devtape::VkDevice::open_with(
                    a.persist_gib << 30,
                    a.step_gib << 30,
                    vk::devtape::DeviceLifts::ALL_ON,
                )
                .map_err(|e| format!("vk: {e}"))?;
                dev.record = true;
                let mut tape = incubator::core::Tape::new(dev);
                let body = load::load_body(&shards, &dress, &cfg, a.start, cfg.n_layers, false, true, &mut tape)?;
                let ctrls = LoopCtrls::init_closed(&mut tape, a.start, a.end, a.gate_rank, cfg.hidden, a.seed).map_err(|e| e.to_string())?;
                if let Some(p) = a.resume_sidecar.as_ref() {
                    ctrls.load_from_sidecar(&mut tape, p)?;
                }
                sit::run_sit(&body, &ctrls, &mut tape, train_rows, val_rows, &a.cache, &a.out, &scfg)?
            }
            d => return Err(format!("device {d:?}: vk or cpu")),
        };
        if let Some(last) = cks.last() {
            println!("{}", serde_json::to_string_pretty(last).unwrap());
        }
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("gpt-oss-loop-sit: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct RecutParityCli {
    /// Path to ragged Inkling-2 GGUF (e.g. small2-recut-t2d-xxs2s-f14.gguf)
    #[arg(long)]
    gguf: PathBuf,
    /// Comma-separated token IDs to evaluate
    #[arg(long, value_delimiter = ',', required = true)]
    ids: Vec<u32>,
    /// Optional LoRA GGUF sidecar to fold for parity check (e.g. prove B=0 == bare)
    #[arg(long)]
    lora: Option<PathBuf>,
    #[arg(long, default_value_t = 1.0)]
    lora_scale: f32,
    #[arg(long, default_value_t = 10)]
    top_k: usize,
    /// Backend: `metal` (macOS default) or `cpu`
    #[arg(long, default_value = "metal")]
    device: String,
}

fn recut_parity(a: RecutParityCli) -> u8 {
    use incubator::cpu::CpuDevice;
    use incubator::inkling2::recut;
    let res = match a.device.as_str() {
        "cpu" => recut::forward_layerwise_parity(&a.gguf, &a.ids, a.lora.as_deref(), a.lora_scale, a.top_k, || Ok(CpuDevice::<f32>::new())),
        #[cfg(target_os = "macos")]
        "metal" => recut::forward_layerwise_parity(&a.gguf, &a.ids, a.lora.as_deref(), a.lora_scale, a.top_k, || {
            incubator::metal::MetalDevice::new().map_err(|e| e.to_string())
        }),
        d => Err(format!("device {d:?}: unsupported on this platform (use metal on macOS or cpu)")),
    };
    match res {
        Ok(r) => {
            println!("{}", serde_json::to_string_pretty(&r).unwrap());
            0
        }
        Err(e) => {
            eprintln!("recut-parity: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct RecutCacheCli {
    /// Path to ragged Inkling-2 GGUF
    #[arg(long)]
    gguf: PathBuf,
    /// Rows JSONL (`prompt_ids`+`turn_ids` or `ids`+`lo`)
    #[arg(long)]
    rows: PathBuf,
    /// First trainable/tail layer (caches `0..start`, default 36 = exact attn_res block boundary)
    #[arg(long, default_value_t = 36)]
    start: usize,
    /// Output directory for `row-XXXXXX.f32` boundary caches
    #[arg(long)]
    cache: PathBuf,
    /// Backend: `metal` (macOS default) or `cpu`
    #[arg(long, default_value = "metal")]
    device: String,
}

fn recut_cache(a: RecutCacheCli) -> u8 {
    use incubator::cpu::CpuDevice;
    use incubator::gpt_oss::sit::load_rows_jsonl;
    use incubator::inkling2::recut;
    let run = || -> Result<usize, String> {
        let rows = load_rows_jsonl(&a.rows)?;
        match a.device.as_str() {
            "cpu" => recut::build_boundary_cache(&a.gguf, &rows, a.start, &a.cache, || Ok(CpuDevice::<f32>::new())),
            #[cfg(target_os = "macos")]
            "metal" => recut::build_boundary_cache(&a.gguf, &rows, a.start, &a.cache, || {
                incubator::metal::MetalDevice::new().map_err(|e| e.to_string())
            }),
            d => Err(format!("device {d:?}: unsupported on this platform")),
        }
    };
    match run() {
        Ok(n) => {
            println!("{}", serde_json::json!({"ok": true, "cached_rows": n, "start": a.start, "cache": a.cache}));
            0
        }
        Err(e) => {
            eprintln!("recut-cache: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct RecutTokenizeCli {
    /// Path to HuggingFace `tokenizer.json` (Inkling-2 200K BPE tokenizer)
    #[arg(long)]
    tokenizer: PathBuf,
    /// Input JSONL with `row`, `id`, `prompt_text`, `turn_text`, optional `weight`
    #[arg(long = "in")]
    input: PathBuf,
    /// Output JSONL with verified `prompt_ids` + `turn_ids`
    #[arg(long)]
    out: PathBuf,
}

fn recut_tokenize(a: RecutTokenizeCli) -> u8 {
    use std::io::Write;
    let run = || -> Result<serde_json::Value, String> {
        let tok = tokenizers::Tokenizer::from_file(&a.tokenizer).map_err(|e| format!("load tokenizer: {e}"))?;
        let text = std::fs::read_to_string(&a.input).map_err(|e| format!("read {}: {e}", a.input.display()))?;
        if let Some(p) = a.out.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        let tmp = a.out.with_extension("jsonl.tmp");
        let mut out_f = std::io::BufWriter::new(std::fs::File::create(&tmp).map_err(|e| e.to_string())?);
        let (mut n_rows, mut tot_p, mut tot_t) = (0usize, 0usize, 0usize);
        for (idx, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let v: serde_json::Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
            let row_num = v.get("row").and_then(|x| x.as_u64()).unwrap_or(idx as u64);
            let row_id = v.get("id").and_then(|x| x.as_str()).ok_or_else(|| format!("row {row_num}: missing string id"))?;
            let pt = v["prompt_text"].as_str().ok_or("missing prompt_text")?;
            let tt = v["turn_text"].as_str().ok_or("missing turn_text")?;
            let p_ids: Vec<u32> = tok.encode(pt, false).map_err(|e| e.to_string())?.get_ids().to_vec();
            if p_ids.is_empty() {
                return Err(format!("row {row_num}: empty prompt_ids"));
            }
            let full = format!("{pt}{tt}");
            let f_ids: Vec<u32> = tok.encode(full, false).map_err(|e| e.to_string())?.get_ids().to_vec();
            if f_ids.len() <= p_ids.len() || f_ids[..p_ids.len()] != p_ids[..] {
                return Err(format!("row {row_num}: prompt/turn token boundary split"));
            }
            let t_ids = f_ids[p_ids.len()..].to_vec();
            tot_p += p_ids.len();
            tot_t += t_ids.len();
            n_rows += 1;
            let row = serde_json::json!({
                "row": row_num,
                "id": row_id,
                "split": v.get("split"),
                "facet": v.get("facet"),
                "prompt_ids": p_ids,
                "turn_ids": t_ids,
                "weight": v.get("weight").and_then(|x| x.as_f64()).unwrap_or(1.0),
            });
            writeln!(out_f, "{row}").map_err(|e| e.to_string())?;
        }
        out_f.flush().map_err(|e| e.to_string())?;
        drop(out_f);
        std::fs::rename(&tmp, &a.out).map_err(|e| e.to_string())?;
        Ok(serde_json::json!({"ok": true, "rows": n_rows, "prompt_tokens": tot_p, "turn_tokens": tot_t, "out": a.out}))
    };
    match run() {
        Ok(v) => {
            println!("{}", serde_json::to_string_pretty(&v).unwrap());
            0
        }
        Err(e) => {
            eprintln!("recut-tokenize: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct RecutScoreTeacherCli {
    /// Path to frozen same-tokenizer Inkling-2 teacher GGUF
    #[arg(long)]
    gguf: PathBuf,
    /// Input rows JSONL (`prompt_ids`+`turn_ids` or `ids`+`lo`)
    #[arg(long)]
    rows: PathBuf,
    /// Output rows JSONL with exact per-token `teacher_lp` populated
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 64)]
    lean_head_chunk: usize,
    /// Backend: `metal` (macOS default) or `cpu`
    #[arg(long, default_value = "metal")]
    device: String,
}

fn recut_score_teacher(a: RecutScoreTeacherCli) -> u8 {
    use incubator::cpu::CpuDevice;
    use incubator::gpt_oss::sit::load_rows_jsonl;
    use incubator::inkling2::recut;
    let run = || -> Result<recut::TeacherScoreSummary, String> {
        let rows = load_rows_jsonl(&a.rows)?;
        match a.device.as_str() {
            "cpu" => recut::score_teacher_logprobs_layerwise(&a.gguf, &rows, &a.out, a.lean_head_chunk, || Ok(CpuDevice::<f32>::new())),
            #[cfg(target_os = "macos")]
            "metal" => recut::score_teacher_logprobs_layerwise(&a.gguf, &rows, &a.out, a.lean_head_chunk, || {
                incubator::metal::MetalDevice::new().map_err(|e| e.to_string())
            }),
            d => Err(format!("device {d:?}: unsupported on this platform")),
        }
    };
    match run() {
        Ok(s) => {
            println!("{}", serde_json::to_string_pretty(&s).unwrap());
            0
        }
        Err(e) => {
            eprintln!("recut-score-teacher: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct RecutEvalCli {
    #[arg(long)]
    gguf: PathBuf,
    #[arg(long)]
    rows: PathBuf,
    #[arg(long)]
    cache: PathBuf,
    #[arg(long, default_value_t = 6)]
    tail_start: usize,
    #[arg(long, default_value_t = 23)]
    val_rows: usize,
    #[arg(long)]
    lora: Option<PathBuf>,
    #[arg(long)]
    loop_deltas: Option<PathBuf>,
    /// Optional special-token `lm_head` row-slice delta GGUF (`special_head_deltas.gguf`)
    #[arg(long)]
    special_head: Option<PathBuf>,
    /// Scale multiplier applied to `--special-head` (when `--scales` uses 2-part `lora:loop` pairs)
    #[arg(long, default_value_t = 1.0)]
    special_head_scale: f32,
    /// Comma-separated `lora:loop` or `lora:loop:special` scale tuples (e.g. `0:0,1:0,0:1,1:1`)
    #[arg(long, default_value = "0:0,1:0,0:1,0:0.25,0.5:0.25,1:0.25,1:1")]
    scales: String,
    #[arg(long, default_value_t = 64)]
    lean_head_chunk: usize,
    #[arg(long, default_value = "metal")]
    device: String,
}

fn recut_eval(a: RecutEvalCli) -> u8 {
    use incubator::core::Tape;
    use incubator::cpu::CpuDevice;
    use incubator::gpt_oss::sit::load_rows_jsonl;
    use incubator::inkling2::recut::{self, RecutTail};
    let run = || -> Result<Vec<recut::ScaleEvalPoint>, String> {
        if !a.special_head_scale.is_finite() {
            return Err(format!("--special-head-scale must be finite, got {}", a.special_head_scale));
        }
        let rows = load_rows_jsonl(&a.rows)?;
        let n_val = a.val_rows.min(rows.len());
        let eval_rows = &rows[rows.len() - n_val..];
        let default_spec = if a.special_head.is_some() { a.special_head_scale as f64 } else { 0.0 };
        let mut triples = Vec::new();
        for tok in a.scales.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
            let parts: Vec<&str> = tok.split(':').collect();
            match parts.as_slice() {
                [ls, lps] => triples.push((
                    ls.parse::<f64>().map_err(|e| e.to_string())?,
                    lps.parse::<f64>().map_err(|e| e.to_string())?,
                    default_spec,
                )),
                [ls, lps, sps] => triples.push((
                    ls.parse::<f64>().map_err(|e| e.to_string())?,
                    lps.parse::<f64>().map_err(|e| e.to_string())?,
                    sps.parse::<f64>().map_err(|e| e.to_string())?,
                )),
                _ => return Err(format!("bad scale tuple {tok:?} (expected lora:loop or lora:loop:special)")),
            }
        }
        macro_rules! go {
            ($dev:expr) => {{
                let mut tape = Tape::new($dev);
                let tail = RecutTail::load(&a.gguf, a.tail_start, None, &mut tape)?;
                recut::eval_scale_sweep_with_special(
                    &tail,
                    &mut tape,
                    eval_rows,
                    &a.cache,
                    a.lora.as_deref(),
                    a.loop_deltas.as_deref(),
                    a.special_head.as_deref(),
                    &triples,
                    a.lean_head_chunk,
                )
            }};
        }
        match a.device.as_str() {
            "cpu" => go!(CpuDevice::<f32>::new()),
            #[cfg(target_os = "macos")]
            "metal" => go!(incubator::metal::MetalDevice::new().map_err(|e| e.to_string())?),
            d => Err(format!("device {d:?}: unsupported on this platform")),
        }
    };
    match run() {
        Ok(pts) => {
            println!("{}", serde_json::to_string_pretty(&pts).unwrap());
            0
        }
        Err(e) => {
            eprintln!("recut-eval: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct RecutSitCli {
    /// Path to ragged Inkling-2 GGUF
    #[arg(long)]
    gguf: PathBuf,
    /// Rows JSONL (`prompt_ids`+`turn_ids` or `ids`+`lo`)
    #[arg(long)]
    rows: PathBuf,
    /// Boundary cache directory created by `recut-cache`
    #[arg(long)]
    cache: PathBuf,
    /// Output directory for epoch checkpoints, `best.gguf`, `latest.gguf`, and `train.jsonl`
    #[arg(long)]
    out: PathBuf,
    /// First loaded tail layer (must match `recut-cache --start`, default 36)
    #[arg(long, default_value_t = 36)]
    tail_start: usize,
    /// First LoRA layer (inclusive, default 36)
    #[arg(long, default_value_t = 36)]
    lora_start: usize,
    /// Last LoRA layer (exclusive, default 40 => L36-L39)
    #[arg(long, default_value_t = 40)]
    lora_end: usize,
    /// Comma-separated attention targets (`q,k,v,o` or `o`)
    #[arg(long, default_value = "q,k,v,o")]
    targets: String,
    #[arg(long, default_value_t = 64)]
    rank: usize,
    #[arg(long, default_value_t = 32.0)]
    alpha: f64,
    #[arg(long, default_value_t = 8)]
    epochs: usize,
    #[arg(long, default_value_t = 16)]
    grad_accum: usize,
    #[arg(long, default_value_t = 1e-4)]
    lr: f64,
    #[arg(long, default_value_t = 0.999)]
    beta2: f64,
    #[arg(long, default_value_t = false)]
    constant_lr: bool,
    #[arg(long, default_value_t = false)]
    no_shuffle: bool,
    #[arg(long = "clamp", default_value_t = 0.0)]
    weight_clip: f32,
    #[arg(long, default_value_t = 10)]
    warmup_steps: u64,
    #[arg(long, default_value_t = 1.0)]
    max_grad_norm: f64,
    /// Held-out tail rows for per-epoch validation CE (0 = evaluate on first 8 train rows)
    #[arg(long, default_value_t = 32)]
    val_rows: usize,
    #[arg(long, default_value_t = 64)]
    lean_head_chunk: usize,
    #[arg(long, default_value_t = 20261208)]
    seed: u64,
    #[arg(long, default_value_t = true)]
    checkpoint_layers: bool,
    /// Clamped-at-zero OPD weight (`adv_t = max(lp_T - lp_S, 0)`) when `teacher_lp` is present
    #[arg(long, default_value_t = 0.0)]
    opd_weight: f64,
    /// Direct CE anchor weight beside OPD (default 1.0)
    #[arg(long, default_value_t = 1.0)]
    ce_weight: f64,
    /// Optional first looped layer for trainable native LoopCtrlDeltas (`d_msg_query`, `d_forget`, `d_gain`)
    #[arg(long, default_value_t = 0)]
    loop_ctrl_start: usize,
    /// Optional exclusive end layer for trainable native LoopCtrlDeltas (`0` = disabled)
    #[arg(long, default_value_t = 0)]
    loop_ctrl_end: usize,
    /// Optional separate peak LR for LoopCtrlDeltas (`0.0` = same as `--lr`)
    #[arg(long, default_value_t = 0.0)]
    loop_lr: f64,
    /// Optional inclusive start vocab row index for trainable `output.weight` special-token delta (disabled when `start >= end`)
    #[arg(long, default_value_t = 0)]
    special_head_start: usize,
    /// Optional exclusive end vocab row index for trainable `output.weight` special-token delta (`0` = disabled)
    #[arg(long, default_value_t = 0)]
    special_head_end: usize,
    /// Optional separate peak LR for trainable special-token `lm_head` rows (`0.0` = same as `--lr`)
    #[arg(long, default_value_t = 0.0)]
    special_head_lr: f32,
    /// Backend: `metal` (macOS default) or `cpu`
    #[arg(long, default_value = "metal")]
    device: String,
}

fn recut_sit(a: RecutSitCli) -> u8 {
    use incubator::core::Tape;
    use incubator::cpu::CpuDevice;
    use incubator::gpt_oss::sit::load_rows_jsonl;
    use incubator::inkling2::recut::{self, LoopCtrlDeltas, LoraProj, RecutLora, RecutSitConfig, RecutTail, SpecialHeadDelta};

    let run = || -> Result<(), String> {
        if !a.special_head_lr.is_finite() || a.special_head_lr < 0.0 {
            return Err(format!("--special-head-lr must be finite and >= 0, got {}", a.special_head_lr));
        }
        let all_rows = load_rows_jsonl(&a.rows)?;
        if a.val_rows >= all_rows.len() {
            return Err(format!("val_rows ({}) must be < total rows ({})", a.val_rows, all_rows.len()));
        }
        if a.lora_start < a.lora_end && a.rank == 0 {
            return Err("rank must be > 0 when LoRA layers are enabled".into());
        }
        if a.lora_start < a.lora_end && a.lora_start < a.tail_start {
            return Err(format!("lora_start ({}) must be >= tail_start ({})", a.lora_start, a.tail_start));
        }
        if a.loop_ctrl_start < a.loop_ctrl_end && a.loop_ctrl_start < a.tail_start {
            return Err(format!("loop_ctrl_start ({}) must be >= tail_start ({})", a.loop_ctrl_start, a.tail_start));
        }
        let n_val = a.val_rows;
        let split = all_rows.len().saturating_sub(n_val);
        let (train_rows, val_rows) = all_rows.split_at(split);
        let projs = if a.lora_start < a.lora_end { LoraProj::parse_list(&a.targets)? } else { Vec::new() };
        let scfg = RecutSitConfig {
            tail_start: a.tail_start,
            lora_start: a.lora_start,
            lora_end: a.lora_end,
            targets: a.targets.clone(),
            rank: a.rank,
            alpha: a.alpha,
            epochs: a.epochs,
            grad_accum: a.grad_accum,
            lr: a.lr,
            beta2: a.beta2,
            constant_lr: a.constant_lr,
            no_shuffle: a.no_shuffle,
            weight_clip: a.weight_clip,
            warmup_steps: a.warmup_steps,
            max_grad_norm: a.max_grad_norm,
            lean_head_chunk: a.lean_head_chunk,
            seed: a.seed,
            checkpoint_layers: a.checkpoint_layers,
            opd_weight: a.opd_weight,
            ce_weight: a.ce_weight,
            loop_ctrl_start: a.loop_ctrl_start,
            loop_ctrl_end: a.loop_ctrl_end,
            loop_lr: a.loop_lr,
            special_head_start: a.special_head_start,
            special_head_end: a.special_head_end,
            special_head_lr: a.special_head_lr as f64,
        };
        macro_rules! go {
            ($dev:expr) => {{
                let mut tape = Tape::new($dev);
                let tail = RecutTail::load(&a.gguf, a.tail_start, None, &mut tape)?;
                if a.lora_start < a.lora_end && a.lora_end > tail.cfg.n_layers {
                    return Err(format!("lora_end ({}) exceeds model n_layers ({})", a.lora_end, tail.cfg.n_layers));
                }
                if a.loop_ctrl_start < a.loop_ctrl_end && !tail.cfg.is_looped() {
                    return Err("loop_ctrl range enabled on a non-looped model (pass --loop-ctrl-start 0 --loop-ctrl-end 0)".into());
                }
                let lora = RecutLora::init_zero(&mut tape, &tail.cfg, a.lora_start, a.lora_end, &projs, a.rank, a.alpha, a.seed)
                    .map_err(|e| e.to_string())?;
                let loop_deltas = LoopCtrlDeltas::init_zero(&mut tape, &tail.cfg, a.loop_ctrl_start, a.loop_ctrl_end)
                    .map_err(|e| e.to_string())?;
                let special_head = SpecialHeadDelta::init_zero(&mut tape, &tail.cfg, a.special_head_start, a.special_head_end)?;
                recut::run_sit_all(&tail, &lora, &loop_deltas, &special_head, &mut tape, train_rows, val_rows, &a.cache, &a.out, &scfg)?
            }};
        }
        let recs = match a.device.as_str() {
            "cpu" => go!(CpuDevice::<f32>::new()),
            #[cfg(target_os = "macos")]
            "metal" => go!(incubator::metal::MetalDevice::new().map_err(|e| e.to_string())?),
            d => return Err(format!("device {d:?}: unsupported on this platform")),
        };
        println!("{}", serde_json::to_string_pretty(&recs).unwrap());
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("recut-sit: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct RecutBakeCli {
    /// Base GGUF file (untouched tensors are copied byte-for-byte verbatim with 32-byte alignment)
    #[arg(long)]
    base: PathBuf,
    /// Optional LoRA adapter GGUF (`*.lora_a` / `*.lora_b` with `adapter.lora.alpha`)
    #[arg(long, alias = "lora")]
    adapter: Option<PathBuf>,
    /// Scale multiplier applied to `--adapter` LoRA deltas
    #[arg(long, default_value_t = 1.0)]
    scale: f32,
    /// Optional direct F32 loop-controller delta GGUF (`*.delta`)
    #[arg(long)]
    loop_deltas: Option<PathBuf>,
    /// Scale multiplier applied to `--loop-deltas`
    #[arg(long, default_value_t = 1.0)]
    loop_scale: f32,
    /// Optional special-token `lm_head` row-slice delta GGUF (`special_head_deltas.gguf`)
    #[arg(long)]
    special_head: Option<PathBuf>,
    /// Scale multiplier applied to `--special-head`
    #[arg(long, default_value_t = 1.0)]
    special_head_scale: f32,
    /// Output baked GGUF path (written atomically; must differ from `--base`)
    #[arg(long)]
    out: PathBuf,
    /// Optional MERGE.json provenance manifest path (base/adapter/out SHA-256, folded tensors, max abs delta, scale)
    #[arg(long)]
    merge_json: Option<PathBuf>,
    /// Optional release name metadata string (`kps.release.name`)
    #[arg(long)]
    name: Option<String>,
    /// Optional bake note metadata string (`kps.bake.note`)
    #[arg(long)]
    note: Option<String>,
}

fn recut_bake(a: RecutBakeCli) -> u8 {
    use incubator::inkling2::bake::{bake_gguf, BakeOptions};
    let opts = BakeOptions {
        base: a.base,
        adapter: a.adapter,
        scale: a.scale,
        loop_deltas: a.loop_deltas,
        loop_scale: a.loop_scale,
        special_head: a.special_head,
        special_head_scale: a.special_head_scale,
        out: a.out,
        merge_json: a.merge_json.clone(),
        name: a.name,
        note: a.note,
    };
    match bake_gguf(&opts) {
        Ok(m) => {
            println!(
                "{}",
                serde_json::json!({
                    "status": "BAKED_OK",
                    "out": m.out.path,
                    "out_sha256": m.out.sha256,
                    "out_bytes": m.out.bytes,
                    "touched": m.touched_count,
                    "max_abs_delta": m.max_abs_delta,
                    "merge_json": a.merge_json.map(|p| p.display().to_string()),
                })
            );
            0
        }
        Err(e) => {
            eprintln!("recut-bake: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct RecutPackBf16Cli {
    /// Input `.safetensors` file(s) (repeatable; optional when `--model-dir` is given)
    #[arg(long)]
    safetensors: Vec<PathBuf>,
    /// Model directory containing `model*.safetensors` and optional `config.json`
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Template GGUF v3 file whose metadata and tokenizer KVs are copied verbatim
    #[arg(long)]
    template_gguf: PathBuf,
    /// Output BF16/F32 GGUF path (written atomically via temp file + fsync + rename)
    #[arg(long)]
    out: PathBuf,
    /// Optional `general.name` override string
    #[arg(long)]
    name: Option<String>,
    /// Number of worker threads (default: available CPU parallelism)
    #[arg(long)]
    threads: Option<usize>,
}

fn recut_pack_bf16(a: RecutPackBf16Cli) -> u8 {
    use incubator::inkling2::pack_bf16::{pack_bf16_gguf, PackBf16Options};
    let opts = PackBf16Options {
        safetensors: a.safetensors,
        model_dir: a.model_dir,
        template_gguf: a.template_gguf,
        out: a.out,
        name: a.name,
        threads: a.threads,
    };
    match pack_bf16_gguf(&opts) {
        Ok(m) => {
            println!(
                "{}",
                serde_json::json!({
                    "status": "PACKED_OK",
                    "out": m.out,
                    "out_sha256": m.out_sha256,
                    "out_bytes": m.out_bytes,
                    "tensor_count": m.tensor_count,
                    "bf16_tensors": m.bf16_tensors,
                    "f32_tensors": m.f32_tensors,
                    "nvfp4_expert_tensors": m.nvfp4_expert_tensors,
                    "mxfp8_expert_tensors": m.mxfp8_expert_tensors,
                    "skipped_non_text": m.skipped_non_text,
                    "threads": m.threads,
                    "elapsed_secs": m.elapsed_secs,
                    "throughput_mb_s": m.throughput_mb_s,
                })
            );
            0
        }
        Err(e) => {
            eprintln!("recut-pack-bf16: FAILED: {e}");
            1
        }
    }
}

#[derive(Args)]
struct ServeNanoCli {
    /// Path to a Nano v2 safetensors bundle directory (config.json, model.safetensors, tokenizers/)
    #[arg(long)]
    bundle: PathBuf,
    /// Bind host address
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Bind TCP port
    #[arg(long, default_value_t = 8095)]
    port: u16,
    /// Compute device backend: auto | vk | metal | cpu
    #[arg(long, default_value = "auto")]
    device: String,
    /// Explicit Vulkan physical device index (optional; overrides INCUBATOR_VK_DEVICE)
    #[arg(long)]
    vk_device: Option<usize>,
    /// Optional custom route_profile.json overriding the bundle profile
    #[arg(long)]
    route_profile: Option<PathBuf>,
    /// Optional houses.<variant> selector inside route_profile.json
    #[arg(long)]
    route_profile_variant: Option<String>,
    /// Route dispatch mode: profile | direct
    #[arg(long, default_value = "profile")]
    route_path: String,
    /// Disable route profile substitutes
    #[arg(long)]
    no_route_substitutes: bool,
    /// Optional custom triggers.json overriding the bundle triggers
    #[arg(long)]
    triggers: Option<PathBuf>,
    /// Skip loading the optional DeBERTa NLI encoder (ns_enc) and urgency/read heads
    #[arg(long)]
    no_ns_organ: bool,
    /// Pre-serve loop pass count (`1..=6`) for Nano v3 looped bundles
    #[arg(long)]
    loop_passes: Option<usize>,
    /// Maximum accepted HTTP request body size in bytes
    #[arg(long, default_value_t = 1_048_576)]
    max_body_bytes: usize,
    /// Maximum bounded inference queue depth before returning HTTP 503
    #[arg(long, default_value_t = 64)]
    max_queue: usize,
    /// Per-request socket and inference timeout in milliseconds
    #[arg(long, default_value_t = 30_000)]
    timeout_ms: u64,
}

fn serve_nano(a: ServeNanoCli) -> u8 {
    use incubator::nano::infer::engine::EngineOptions;
    use incubator::nano::infer::serve::{run_serve_nano, DeviceChoice, ServeConfig};

    let run = || -> anyhow::Result<()> {
        let device = DeviceChoice::parse(&a.device)?;
        if a.route_path != "profile" && a.route_path != "direct" {
            anyhow::bail!("--route-path must be 'profile' or 'direct', got {:?}", a.route_path);
        }
        let route_profile_override = match &a.route_profile {
            Some(p) => {
                let txt = std::fs::read_to_string(p)
                    .map_err(|e| anyhow::anyhow!("read --route-profile {}: {e}", p.display()))?;
                Some(serde_json::from_str(&txt)
                    .map_err(|e| anyhow::anyhow!("parse --route-profile {}: {e}", p.display()))?)
            }
            None => None,
        };
        let triggers_override = match &a.triggers {
            Some(p) => {
                let txt = std::fs::read_to_string(p)
                    .map_err(|e| anyhow::anyhow!("read --triggers {}: {e}", p.display()))?;
                Some(serde_json::from_str(&txt)
                    .map_err(|e| anyhow::anyhow!("parse --triggers {}: {e}", p.display()))?)
            }
            None => None,
        };
        let mut opts = EngineOptions::default();
        opts.load_ns_organ = !a.no_ns_organ;
        opts.route_profile_override = route_profile_override;
        opts.triggers_override = triggers_override;
        opts.route_path = a.route_path;
        opts.route_profile_variant = a.route_profile_variant;
        opts.loop_passes = a.loop_passes;
        if a.no_route_substitutes {
            opts.route_substitutes = Some("off".to_string());
        }
        let cfg = ServeConfig {
            host: a.host,
            port: a.port,
            device_label: String::new(),
            max_body_bytes: a.max_body_bytes,
            max_queue: a.max_queue,
            timeout_ms: a.timeout_ms,
        };
        run_serve_nano(&a.bundle, device, a.vk_device, opts, cfg)
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("serve-nano: FAILED: {e}");
            1
        }
    }
}

#[derive(Args)]
struct NanoLoopSitCli {
    /// Task head family: `route-attr` | `binary` | `ladder`
    #[arg(long, default_value = "route-attr")]
    head: String,
    /// Export directory (`export.json` + `body.safetensors`)
    #[arg(long)]
    export: PathBuf,
    /// Output sidecar safetensors path (writes matching `.json` run sheet beside it)
    #[arg(long)]
    out: PathBuf,
    /// Prelude layer count (`0..prelude_layers`, cached once per sequence)
    #[arg(long, default_value_t = 4)]
    prelude_layers: usize,
    /// Exclusive end layer of looped core (`prelude_layers..loop_end_layer`)
    #[arg(long, default_value_t = 12)]
    loop_end_layer: usize,
    /// Maximum supported loop passes stored in `config.json["loop"]` (default 6 for K=1..=6 Pareto sweep)
    #[arg(long, default_value_t = 6)]
    max_passes: usize,
    /// Default serve-time loop passes stored in `config.json["loop"]`
    #[arg(long, default_value_t = 2)]
    default_passes: usize,
    /// Number of loop passes executed during training (`1` for control mode, else `2..=max_passes`)
    #[arg(long, default_value_t = 3)]
    train_passes: usize,
    /// Sample per-row pass count `k in 2..=train_passes` during training (enables K=1..=6 Pareto generalization)
    #[arg(long)]
    sample_passes: bool,
    /// Tied loop LoRA rank (`B=0` init)
    #[arg(long, default_value_t = 16)]
    rank: usize,
    /// Tied loop LoRA alpha
    #[arg(long, default_value_t = 32.0)]
    alpha: f64,
    /// Disable global `[mean, last]` broadcast bridge
    #[arg(long)]
    no_global_bridge: bool,
    /// Bottleneck rank of the global broadcast bridge
    #[arg(long, default_value_t = 64)]
    bridge_rank: usize,
    /// Exact same-parameter-count 1-pass falsifier mode (no recurrence)
    #[arg(long)]
    control_single_pass: bool,
    /// Pass-2 supervision weight when `train_passes >= 3`
    #[arg(long, default_value_t = 0.35)]
    p2_weight: f64,
    /// Final-pass supervision weight when `train_passes >= 3`
    #[arg(long, default_value_t = 0.65)]
    p3_weight: f64,
    /// KL anchor weight against bare pass-1 predictions
    #[arg(long, default_value_t = 0.10)]
    kl_w: f64,
    /// Route profile loss weight (`route-attr` only)
    #[arg(long, default_value_t = 0.25)]
    route_w: f64,
    /// Label smoothing (`ladder` only)
    #[arg(long, default_value_t = 0.0)]
    smooth: f64,
    /// Explicit positive-class weight (`binary` only; omitted = auto class-balanced)
    #[arg(long)]
    pos_weight: Option<f64>,
    /// Hidden width for `binary` / `ladder` MLP heads
    #[arg(long, default_value_t = 64)]
    head_hidden: usize,
    /// Tensor name prefix for `binary` / `ladder` heads
    #[arg(long, default_value = "loop_head")]
    head_prefix: String,
    /// Training epochs
    #[arg(long, default_value_t = 10)]
    epochs: usize,
    /// Rows accumulated per optimizer step
    #[arg(long, default_value_t = 8)]
    accumulate: usize,
    /// Learning rate
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,
    /// Weight decay
    #[arg(long, default_value_t = 1e-2)]
    wd: f64,
    /// Dropout probability
    #[arg(long, default_value_t = 0.1)]
    drop: f64,
    /// Global L2 grad norm clip (0 disables)
    #[arg(long, default_value_t = 1.0)]
    max_grad_norm: f64,
    /// Magnitude mask mode: `off` | `plain` | `kun`
    #[arg(long, default_value = "off")]
    mask: String,
    /// Magnitude mask claim density
    #[arg(long, default_value_t = 0.5)]
    mask_density: f32,
    /// Keep-unless-new release density
    #[arg(long, default_value_t = 0.25)]
    new_density: f32,
    /// Restore claimed coordinates after every step (`plain` mode only)
    #[arg(long)]
    restore_masked: bool,
    /// Checkpoint pick policy: `best-val` | `best-sure` | `avg` | `last`
    #[arg(long, default_value = "best-val")]
    pick: String,
    /// Zero-init head weights instead of loading keep head
    #[arg(long)]
    fresh_head: bool,
    /// Deterministic RNG seed
    #[arg(long, default_value_t = 0)]
    seed: i64,
    /// Maximum sequence length included in sit
    #[arg(long, default_value_t = 2048)]
    max_t: usize,
    /// Sequence length threshold for activation checkpointing
    #[arg(long, default_value_t = 256)]
    ckpt_t: usize,
    /// Optional existing `loop_v3.safetensors` sidecar to resume `loop.*` weights from
    #[arg(long)]
    resume_loop: Option<PathBuf>,
    /// Optional base `model.safetensors` to merge trained `loop.*` and head weights into
    #[arg(long)]
    merge_model: Option<PathBuf>,
    /// Output path for merged `model.safetensors` (requires `--merge-model`)
    #[arg(long)]
    merge_out: Option<PathBuf>,
    /// Compute device: `vk` | `cpu`
    #[arg(long, default_value = "vk")]
    device: String,
    /// Vulkan persistent arena GiB
    #[arg(long, default_value_t = 8)]
    persist_gib: u64,
    /// Vulkan step arena GiB
    #[arg(long, default_value_t = 4)]
    step_gib: u64,
}

fn nano_loop_sit(a: NanoLoopSitCli) -> u8 {
    use incubator::nano::attr::Export as AttrExport;
    use incubator::nano::attr_body::BodyExport;
    use incubator::nano::loop_block::LoopConfig;
    use incubator::nano::loop_sit::{
        load_resume_loop, merge_into_model_safetensors, sit_loop_route_attr, sit_loop_seq,
        LoopHeadKind, LoopPick, LoopSeqExport, LoopSitCfg,
    };
    use incubator::nano::sit_mask::Mode;

    let run = || -> anyhow::Result<()> {
        let head = LoopHeadKind::parse(&a.head)?;
        let pick = LoopPick::parse(&a.pick)?;
        if !a.mask_density.is_finite() || !(0.0..=1.0).contains(&a.mask_density) {
            anyhow::bail!("--mask-density must be finite in [0, 1], got {}", a.mask_density);
        }
        if !a.new_density.is_finite() || !(0.0..=1.0).contains(&a.new_density) {
            anyhow::bail!("--new-density must be finite in [0, 1], got {}", a.new_density);
        }
        if !a.max_grad_norm.is_finite() || a.max_grad_norm < 0.0 {
            anyhow::bail!("--max-grad-norm must be finite >= 0, got {}", a.max_grad_norm);
        }
        let mode = match a.mask.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Mode::Off,
            "plain" => Mode::Plain { density: a.mask_density as f64 },
            "kun" | "keep_unless_new" => Mode::KeepUnlessNew { keep: a.mask_density as f64, new: a.new_density as f64 },
            other => anyhow::bail!("unknown --mask {other:?}; expected off|plain|kun"),
        };
        if a.merge_model.is_some() != a.merge_out.is_some() {
            anyhow::bail!("--merge-model and --merge-out must be supplied together");
        }
        if a.device == "vk" && (a.persist_gib == 0 || a.step_gib == 0) {
            anyhow::bail!("--persist-gib and --step-gib must both be >= 1 for --device vk");
        }
        let persist_bytes = a
            .persist_gib
            .checked_shl(30)
            .ok_or_else(|| anyhow::anyhow!("--persist-gib {} overflows u64 bytes", a.persist_gib))?;
        let step_bytes = a
            .step_gib
            .checked_shl(30)
            .ok_or_else(|| anyhow::anyhow!("--step-gib {} overflows u64 bytes", a.step_gib))?;
        let train_passes = if a.control_single_pass { 1 } else { a.train_passes };
        let default_passes = if a.control_single_pass { 1 } else { a.default_passes };
        let loop_cfg = LoopConfig {
            prelude_layers: a.prelude_layers,
            loop_end_layer: a.loop_end_layer,
            max_passes: a.max_passes,
            default_passes,
            rank: a.rank,
            alpha: a.alpha,
            global_bridge: !a.no_global_bridge,
            bridge_rank: a.bridge_rank,
            control_single_pass: a.control_single_pass,
        };
        let mut cfg = LoopSitCfg {
            head,
            loop_cfg,
            train_passes,
            sample_passes: a.sample_passes,
            p2_weight: a.p2_weight,
            p3_weight: a.p3_weight,
            kl_w: a.kl_w,
            route_w: a.route_w,
            smooth: a.smooth,
            pos_weight: a.pos_weight,
            head_hidden: a.head_hidden,
            head_prefix: a.head_prefix,
            epochs: a.epochs,
            accumulate: a.accumulate,
            drop: a.drop,
            seed: a.seed,
            max_t: a.max_t,
            ckpt_t: a.ckpt_t,
            pick,
            fresh_head: a.fresh_head,
            ..LoopSitCfg::default()
        };
        cfg.step.lr = a.lr;
        cfg.step.wd = a.wd;
        cfg.step.max_grad_norm = if a.max_grad_norm > 0.0 { Some(a.max_grad_norm) } else { None };
        cfg.step.mode = mode;
        cfg.step.restore_masked = a.restore_masked;

        let resume = match &a.resume_loop {
            Some(p) => Some(load_resume_loop(p)?),
            None => None,
        };
        let mut log = |s: &str| eprintln!("{s}");

        let sat = match head {
            LoopHeadKind::RouteAttr => {
                let ex = AttrExport::read(&a.export)?;
                let be = BodyExport::read(&a.export, &ex.meta)?;
                match a.device.as_str() {
                    "cpu" => sit_loop_route_attr(incubator::cpu::CpuDevice::<f32>::new(), &ex, &be, &cfg, resume.as_ref(), &mut log)?,
                    "vk" => {
                        let dev = vk::devtape::VkDevice::open_with(
                            persist_bytes,
                            step_bytes,
                            vk::devtape::DeviceLifts::ALL_ON,
                        )
                        .map_err(|e| anyhow::anyhow!("vk: {e}"))?;
                        sit_loop_route_attr(dev, &ex, &be, &cfg, resume.as_ref(), &mut log)?
                    }
                    d => anyhow::bail!("device {d:?}: expected vk or cpu"),
                }
            }
            LoopHeadKind::Binary | LoopHeadKind::Ladder => {
                let ex = LoopSeqExport::read(&a.export)?;
                match a.device.as_str() {
                    "cpu" => sit_loop_seq(incubator::cpu::CpuDevice::<f32>::new(), &ex, &cfg, resume.as_ref(), &mut log)?,
                    "vk" => {
                        let dev = vk::devtape::VkDevice::open_with(
                            persist_bytes,
                            step_bytes,
                            vk::devtape::DeviceLifts::ALL_ON,
                        )
                        .map_err(|e| anyhow::anyhow!("vk: {e}"))?;
                        sit_loop_seq(dev, &ex, &cfg, resume.as_ref(), &mut log)?
                    }
                    d => anyhow::bail!("device {d:?}: expected vk or cpu"),
                }
            }
        };

        sat.write(&a.out)?;
        eprintln!("nano-loop-sit: wrote {} ({} tensors)", a.out.display(), sat.entries.len());
        if let (Some(base_m), Some(out_m)) = (&a.merge_model, &a.merge_out) {
            let n = merge_into_model_safetensors(base_m, &sat, out_m)?;
            eprintln!("nano-loop-sit: merged {n} tensors into {}", out_m.display());
        }
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("nano-loop-sit: FAILED: {e:#}");
            1
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let code = match cli.verb {
        Verb::Probe { margin_gib, dry_run, local_shape } => probe_cmd(margin_gib, dry_run, local_shape),
        Verb::NanoSit(a) => nano_sit(a),
        Verb::NanoLoopSit(a) => nano_loop_sit(a),
        Verb::ServeNano(a) => serve_nano(a),
        Verb::NanoAttrSit(a) => nano_attr_sit(a),
        Verb::NanoFeats(a) => nano_feats(a),
        Verb::GptOssCache(a) => gpt_oss_cache(a),
        Verb::GptOssScoreTeacher(a) => gpt_oss_score_teacher(a),
        Verb::GptOssLoopSit(a) => gpt_oss_loop_sit(a),
        Verb::MoeRecutParity(a) => recut_parity(a),
        Verb::MoeRecutCache(a) => recut_cache(a),
        Verb::MoeRecutTokenize(a) => recut_tokenize(a),
        Verb::MoeRecutScoreTeacher(a) => recut_score_teacher(a),
        Verb::MoeRecutSit(a) => recut_sit(a),
        Verb::MoeRecutEval(a) => recut_eval(a),
        Verb::RecutBake(a) => recut_bake(a),
        Verb::RecutPackBf16(a) => recut_pack_bf16(a),
    };
    ExitCode::from(code)
}
