// SPDX-License-Identifier: Apache-2.0
//! The `incubator` CLI: Vulkan/Metal/CPU probe, Nano head-sit, GPT-OSS, Inkling recut, and contract gates.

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
    /// Pure-Rust set-centered calibrated `choice_v2` MLP + task-scoped `lora_choice` sit (Vulkan / Metal / CPU)
    NanoChoiceSit(NanoChoiceSitCli),
    /// Standalone pure-Rust HTTP/1.1 server for a Nano v2/v3 safetensors bundle (Metal / Vulkan / CPU, zero PyTorch)
    ServeNano(ServeNanoCli),
    /// Mathematically fold `lora_choice` adapters into base weights of a Gemma-4 Nano bundle (streaming zero-PyTorch)
    FoldNanoLora(FoldNanoLoraCli),
    /// Standalone pure-Rust HTTP/1.1 server for the Small Harmony Engine (dual-final + declarative graph pack, zero PyTorch)
    ServeSmall(ServeSmallCli),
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
    /// Rung-0 pure-Rust HF MXFP4 GPT-OSS evaluation (vanilla 24L or depth-folded 12L: NLL/PPL + KV-cached greedy generation)
    SmallRung0Eval(SmallRung0EvalCli),
    /// Rung-0 pure-Rust bounded healing sit on depth-folded 12L GPT-OSS (10x LR LoopCtrls + attn_output LoRA + optional wide experts)
    SmallRung0Sit(SmallRung0SitCli),
    /// Stage 2 pure-Rust Dual-Final divergence sit (`k in {1, 2}`, disjoint Reasoning/Deterministic branches)
    SmallDualSit(SmallDualSitCli),
    /// Pure-Rust Dual-Final evaluation on an Inkling-2 looped Zero-RoPE MoE body (`reasoning` or `deterministic` branch)
    SmallInklingEval(SmallInklingEvalCli),
    /// Live autoregressive Dual-Final board evaluator on an Inkling-2 checkpoint (emits grader-ready JSONL)
    SmallInklingEvalGen(SmallInklingEvalGenCli),
    /// Zero-re-prefill shared-prefix Final 1 <-> Final 2 switch benchmark with bounded SWA ring & Q8_0/TQ4 KV
    SmallInklingBenchSwitch(SmallInklingBenchSwitchCli),
    /// Stage-3 frozen-Nano SmallChord decision-head & probability-space fusion gate fitter (`small_chord.safetensors`)
    SmallChordSit(SmallChordSitCli),
    /// Stage-3 Dual-Depth decision board evaluator (standalone vs after long history; Nano vs Small vs Chord)
    SmallDecideEval(SmallDecideEvalCli),
    /// Stage 2 pure-Rust Dual-Final divergence sit on an Inkling-2 looped Zero-RoPE MoE body (`k in {1, 2}`)
    SmallInklingDualSit(SmallInklingDualSitCli),
    /// Pure-Rust Inkling-2 MoE adaptation (REAP expert pruning & clustered fatter-expert merging + canary eval)
    SmallInklingAdapt(SmallInklingAdaptCli),
    /// Cache exact same-vocab Inkling-2 teacher per-token log-probs (+ optional top-K) in O(1) per-visit step VRAM
    SmallInklingTeacherCache(SmallInklingTeacherCacheCli),
    /// Stage-1 pure-Rust same-vocab OPD + router calibration + attention LoRA healing sit on adapted Inkling-2
    SmallInklingHealSit(SmallInklingHealSitCli),
    /// Fold healed router deltas, calibrated router biases, and attention LoRA into an adapted Inkling-2 checkpoint
    SmallInklingMergeHeal(SmallInklingMergeHealCli),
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
    /// Run mechanical `appropriate_use` contract gates (admission, witness screening, resume immutability, mass skew)
    ContractCheck(ContractCheckCli),
    /// Clean-room SoloSpec block-diffusion draft LoRA sit & export (all 7 attention projections, TV+CE / EL+CE)
    #[command(alias = "small-inkling-solospec-sit")]
    SolospecSit(SolospecSitCli),
    /// SVD rank compression (`r_train -> r_deploy`) and PEFT <-> Annul GGUF conversion for SoloSpec draft LoRAs
    SolospecCompress(SolospecCompressCli),
    /// Deterministically translate OpenAI-style `messages` JSONL into Muse Glimmer 1.5 tokens and loss masks
    GlimmerTranslate(incubator::glimmer::GlimmerTranslateCli),
    /// Run pure-Rust BF16 LoRA SFT on Muse Glimmer 1.5 and export PEFT `adapter_model.safetensors`
    GlimmerSft(incubator::glimmer::GlimmerSftCli),
    /// Run pure-Rust GPU-accelerated unfrozen Split-FP32 (`32.00 bpw` master / `16.00 bpw` BF16) tail SFT (`CARE_STOP` exit 5)
    GlimmerFullSft(incubator::glimmer::GlimmerFullSftCli),
    /// Upcycle Shared-Core Loop trunk + N FFN domain expert branches into a BTX MoE HF checkpoint (`16.00 bpw` BF16 -> `2.610 bpw` Mix-A)
    GlimmerBtxUpcycle(incubator::glimmer::GlimmerBtxUpcycleCli),
    /// Stream two-sided `phi-e` (`k=192`) fresh+broad per-layer activation Hessians `H = X^T X` on GPU for sub-3 Blended Mix-A
    GlimmerExl3Hessian(incubator::glimmer::GlimmerExl3HessianCli),
    /// Quantize & witness Muse Glimmer 1.5 dense (`2.780 bpw`) or BTX MoE (`2.610 bpw`) Blended + EXL3/QTIP Mix-A
    GlimmerExl3Quant(incubator::glimmer::GlimmerExl3QuantCli),
    /// Pack a canonical `"FTQ2"` (FITQ 2.0) Muse Glimmer 1.5 GGUF from safetensors layers + BF16 mouth/norms
    GlimmerFitq2Pack(incubator::glimmer::GlimmerFitq2PackCli),
    /// Cut multi-rate (`t2/t2p5/t3/t3p5`) Metal FITQ2 bank + two-sided `H_in x H_out` error metrics for Muse Glimmer 1.5
    #[cfg(target_os = "macos")]
    GlimmerFitq2Bank(incubator::glimmer::GlimmerFitq2BankCli),
    /// Auto-plan Blended-Trunk + Squiggly Muse Glimmer 1.5 from two-sided `H_in x H_out` error bars (`<= 0.001` -> Q8_0 pin)
    GlimmerFitq2Plan(incubator::glimmer::GlimmerFitq2PlanCli),
    /// Streaming BF16-teacher vs Blended-Trunk/Squiggly FITQ2 KLD/Top-1/PPL + reply-ref + refusal-slice witness for Muse 1.5
    GlimmerFitq2Witness(incubator::glimmer::GlimmerFitq2WitnessCli),
    /// Pack a declarative Blended-Trunk + Squiggly `MuseFitq2Plan` JSON + bank into a canonical `"FTQ2"` GGUF v3
    GlimmerFitq2PackPlan(incubator::glimmer::GlimmerFitq2PackPlanCli),
    /// Lossless `w2 == 0` dead-neuron probe & exact 0.000000 verifier for Mistral 5 NemoChonk-Nano
    NemochonkPruneProbe(incubator::nemochonk::NemoChonkPruneProbeCli),
    /// Streaming two-sided `phi_e` 512-expert Hessian collector, mandatory counts audit, & Metal FITQ2 cutter
    #[cfg(target_os = "macos")]
    NemochonkHessianCut(incubator::nemochonk::NemoChonkHessianCutCli),
    /// Exact full-vocab (`262,144`) teacher-vs-student KLD / Top-1 / PPL witness for NemoChonk-Nano FITQ2
    #[cfg(target_os = "macos")]
    NemochonkWitness(incubator::nemochonk::NemoChonkWitnessCli),
    /// Streaming GGUF v3 packer for NemoChonk-Nano FITQ2 (`FM2E` MoE + pinned BF16/F32/Q8_0 layout)
    NemochonkPackGguf(incubator::nemochonk::NemoChonkPackGgufCli),
    /// Export 3x completion-weighted 128-aligned `d2t` (`262,144 -> 32,768`) MTP vocabulary LUT
    NemochonkD2tExport(incubator::nemochonk::NemoChonkD2tExportCli),
    /// Collect or export 2,600 stratified NemoChonk-Nano rollouts with polite `/health` + `/slots` gating
    NemochonkCollectRollouts(incubator::nemochonk::NemoChonkCollectRolloutsCli),
    /// Measure true wall-clock aggregate prefill tok/s and mixed reader+writer decode floor over SSE
    NemochonkPrefillProbe(incubator::nemochonk::NemoChonkPrefillProbeCli),
    /// Stream frozen Muse Glimmer 1.5 prefix layers `0..split_layer` into a BF16 hidden cache for fast tail sits
    GlimmerCache(incubator::glimmer::GlimmerCacheCli),
    /// Stream Muse Glimmer 1.5 layers once to cache draft-layer KV and teacher top-K probabilities for SoloSpec
    GlimmerSolospecCache(incubator::glimmer::GlimmerSolospecCacheCli),
    /// Train a SoloSpec block-diffusion draft LoRA adapter on Muse Glimmer 1.5 and export PEFT + Annul GGUF
    GlimmerSolospecSit(incubator::glimmer::GlimmerSolospecSitCli),
    /// Evaluate per-depth CE/TV/top-1/top-8 acceptance on a Muse Glimmer 1.5 SoloSpec teacher cache
    GlimmerSolospecProbe(incubator::glimmer::GlimmerSolospecProbeCli),
    /// Compress a trained Muse Glimmer 1.5 SoloSpec PEFT adapter via exact QR-SVD (`r_train -> r_deploy`)
    GlimmerSolospecCompress(incubator::glimmer::GlimmerSolospecCompressCli),
    /// Train a clean-room SoloSpec LiteTree 2-gram candidate rescoring head and export safetensors
    GlimmerLitetreeTrain(incubator::glimmer::GlimmerLitetreeTrainCli),
    /// Train a DFlash-2 drafter (LoRA or `--train-full` with `--init-config` and optional `--d2t-path`) on captured walks
    GlimmerDflash2Sit(incubator::glimmer::Dflash2SitCli),
    /// Evaluate tokens landed per step of a DFlash-2 drafter on captured walks with Annul's tree
    GlimmerDflash2Eval(incubator::glimmer::Dflash2EvalCli),
    /// Merge a DFlash-2 LoRA adapter into a BF16 drafter directory Annul loads
    GlimmerDflash2Merge(incubator::glimmer::Dflash2MergeCli),
    /// Smoke-test Mistral 5 NemoChonk-Nano native 1-layer MTP (`blk.40`) FITQ2 loader and unrolled BPTT
    NemochonkMtpSmoke(incubator::nemochonk_mtp::NemochonkMtpSmokeCli),
    /// Train on-policy LoRA/norm/router/full-dense alignment for NemoChonk-Nano native 1-layer MTP (`blk.40`)
    NemochonkMtpSit(incubator::nemochonk_mtp::NemochonkMtpSitCli),
    /// Train LiteTree 2-gram candidate rescorer on unrolled NemoChonk-Nano MTP hidden states
    NemochonkMtpLitetree(incubator::nemochonk_mtp::NemochonkMtpLitetreeCli),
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

#[derive(Args)]
struct SmallRung0EvalCli {
    /// HuggingFace MXFP4 GPT-OSS model directory (`config.json`, `model.safetensors.index.json`, `tokenizer.json`)
    #[arg(long)]
    model_dir: PathBuf,
    /// Board JSONL file (`{id, category, prompt, reference_solution}` per line)
    #[arg(long)]
    board: PathBuf,
    /// Optional JSON output path for the evaluation summary report
    #[arg(long)]
    out: Option<PathBuf>,
    /// Optional JSONL output path for greedy completions (`{"id", "response"}` for board grading)
    #[arg(long)]
    gen_out: Option<PathBuf>,
    /// Maximum new tokens per prompt when `--gen-out` is set
    #[arg(long, default_value_t = 768)]
    max_new_tokens: usize,
    /// Open `<|channel|>final<|message|>` directly during generation (skip analysis channel)
    #[arg(long, default_value_t = false)]
    direct_final: bool,
    /// Apply `24L -> 12L` depth-fold surgery (`[0,1,2,3,6,7,10,11,14,15,22,23]`) instead of full 24L
    #[arg(long, default_value_t = false)]
    depth_fold: bool,
    /// Target MoE intermediate width when `--depth-fold` is enabled (0 = keep source width; 3328 = +448 wide)
    #[arg(long, default_value_t = 3328)]
    wide_inter: usize,
    /// Loop start layer (inclusive, used when `--depth-fold` is enabled)
    #[arg(long, default_value_t = 3)]
    loop_start: usize,
    /// Loop end layer (exclusive, used when `--depth-fold` is enabled)
    #[arg(long, default_value_t = 9)]
    loop_end: usize,
    /// Number of loop passes to evaluate (`1..=6`; forced to 1 when not `--depth-fold`)
    #[arg(long, default_value_t = 3)]
    passes: usize,
    /// Loop controller rank (used when loading `--sidecar` or zero-init loop)
    #[arg(long, default_value_t = 64)]
    gate_rank: usize,
    /// Optional GGUF loop controller sidecar to load
    #[arg(long)]
    sidecar: Option<PathBuf>,
    /// Optional `adapters.safetensors` (`AttnOutputLora` / `WideExpertBranch`) to load
    #[arg(long)]
    adapters: Option<PathBuf>,
    /// LoRA rank for `attn_output` when loading `--adapters` (0 = none)
    #[arg(long, default_value_t = 0)]
    lora_rank: usize,
    /// LoRA alpha for `attn_output` when loading `--adapters`
    #[arg(long, default_value_t = 32.0)]
    lora_alpha: f64,
    /// Wide expert delta intermediate width in `--adapters` (0 = none)
    #[arg(long, default_value_t = 0)]
    wide_delta: usize,
    /// Harmony reasoning effort string in prompt header
    #[arg(long, default_value = "low")]
    effort: String,
    /// Maximum sequence length for teacher-forced PPL rows (0 = unlimited)
    #[arg(long, default_value_t = 1024)]
    max_seq: usize,
    /// Optional row cap for quick smoke checks (0 = all rows)
    #[arg(long, default_value_t = 0)]
    max_rows: usize,
    /// Optional SWA window override (e.g. 4096 or 8192; 0 = keep model config)
    #[arg(long, default_value_t = 0)]
    swa_window: usize,
    /// Drop RoPE on Full global layers (`DroPE` NoPE; keeps local RoPE on SWA layers)
    #[arg(long, default_value_t = false)]
    nope_full_layers: bool,
    /// Optional global attention `log_scaling` length floor `n_floor` (0 = keep model config)
    #[arg(long, default_value_t = 0)]
    log_scaling_n_floor: usize,
    /// Optional global attention `log_scaling` slope `alpha` (<= 0 = keep model config)
    #[arg(long, default_value_t = 0.0)]
    log_scaling_alpha: f64,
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

#[derive(Args)]
struct SmallRung0SitCli {
    /// HuggingFace MXFP4 GPT-OSS model directory (`24L`)
    #[arg(long)]
    model_dir: PathBuf,
    /// Training corpus JSONL (text `{prompt, response}` or pre-tokenized `{prompt_ids, turn_ids}`)
    #[arg(long)]
    train: PathBuf,
    /// Held-out validation board JSONL (`{id, category, prompt, reference_solution}` per line)
    #[arg(long)]
    val: PathBuf,
    /// Output directory for checkpoints, `best/`, `train.jsonl`, and `sit-summary.json`
    #[arg(long)]
    out: PathBuf,
    /// Target MoE intermediate width (0 = keep source 2880; 3328 = +448 zero-init wide)
    #[arg(long, default_value_t = 3328)]
    wide_inter: usize,
    /// Loop start layer (inclusive)
    #[arg(long, default_value_t = 3)]
    loop_start: usize,
    /// Loop end layer (exclusive)
    #[arg(long, default_value_t = 9)]
    loop_end: usize,
    /// Number of loop passes (`1..=6`)
    #[arg(long, default_value_t = 3)]
    passes: usize,
    /// Loop controller rank
    #[arg(long, default_value_t = 64)]
    gate_rank: usize,
    /// `attn_output` LoRA rank across all 12 layers (0 = disabled)
    #[arg(long, default_value_t = 32)]
    lora_rank: usize,
    /// `attn_output` LoRA alpha
    #[arg(long, default_value_t = 32.0)]
    lora_alpha: f64,
    /// Trainable F32 wide expert channels per expert on looped layers `loop_start..loop_end` (0 = disabled)
    #[arg(long, default_value_t = 0)]
    wide_train_delta: usize,
    /// Base learning rate (`AttnOutputLora` + optional wide experts)
    #[arg(long, default_value_t = 5e-5)]
    lr_base: f64,
    /// Learning-rate multiplier on `LoopCtrls` (default `10.0`)
    #[arg(long, default_value_t = 10.0)]
    loop_lr_mult: f64,
    /// AdamW weight decay
    #[arg(long, default_value_t = 0.01)]
    wd: f64,
    /// Gradient accumulation rows per optimizer step
    #[arg(long, default_value_t = 4)]
    grad_accum: usize,
    /// Warmup optimizer steps
    #[arg(long, default_value_t = 4)]
    warmup_steps: u64,
    /// Max optimizer steps (0 = auto from epochs * train_rows / grad_accum)
    #[arg(long, default_value_t = 0)]
    total_steps: u64,
    /// Number of training epochs
    #[arg(long, default_value_t = 1)]
    epochs: usize,
    /// Maximum sequence length per training row
    #[arg(long, default_value_t = 1024)]
    max_seq: usize,
    /// Eval & checkpoint cadence in optimizer steps
    #[arg(long, default_value_t = 10)]
    eval_every: u64,
    /// Harmony reasoning effort string
    #[arg(long, default_value = "low")]
    effort: String,
    /// Random seed
    #[arg(long, default_value_t = 20261212)]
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
    /// Optional SWA window override (e.g. 4096 or 8192; 0 = keep model config)
    #[arg(long, default_value_t = 0)]
    swa_window: usize,
    /// Drop RoPE on Full global layers (`DroPE` NoPE; keeps local RoPE on SWA layers)
    #[arg(long, default_value_t = false)]
    nope_full_layers: bool,
    /// Optional global attention `log_scaling` length floor `n_floor` (0 = keep model config)
    #[arg(long, default_value_t = 0)]
    log_scaling_n_floor: usize,
    /// Optional global attention `log_scaling` slope `alpha` (<= 0 = keep model config)
    #[arg(long, default_value_t = 0.0)]
    log_scaling_alpha: f64,
}

fn apply_long_context_overrides(
    cfg: &mut incubator::gpt_oss::config::GptOssConfig,
    swa_window: usize,
    nope_full_layers: bool,
    log_scaling_n_floor: usize,
    log_scaling_alpha: f64,
) -> Result<(), String> {
    if !log_scaling_alpha.is_finite() || log_scaling_alpha < 0.0 {
        return Err(format!("--log-scaling-alpha must be finite >= 0.0, got {log_scaling_alpha}"));
    }
    if swa_window > 0 {
        cfg.swa_window = swa_window;
    }
    if nope_full_layers {
        cfg.nope_full_layers = true;
    }
    if log_scaling_n_floor > 0 {
        cfg.log_scaling_n_floor = log_scaling_n_floor;
    }
    if log_scaling_alpha > 0.0 {
        cfg.log_scaling_alpha = log_scaling_alpha;
    }
    cfg.validate_long_context()
}

fn checked_gib(gib: u64, label: &str) -> Result<u64, String> {
    if gib == 0 {
        return Err(format!("{label} must be >= 1 GiB"));
    }
    gib.checked_shl(30)
        .ok_or_else(|| format!("{label} ({gib} GiB) overflows u64 bytes"))
}

fn small_rung0_eval(a: SmallRung0EvalCli) -> u8 {
    use incubator::small::{depth_fold, hf_mxfp4, sit};
    let run = || -> Result<(), String> {
        if a.adapters.is_some() && a.lora_rank == 0 && a.wide_delta == 0 {
            return Err(
                "--adapters requires --lora-rank > 0 and/or --wide-delta > 0 (refusing silent no-op load)".into(),
            );
        }
        let mut rows = sit::load_rung0_rows(&a.board).map_err(|e| format!("{e:#}"))?;
        if a.max_rows > 0 && rows.len() > a.max_rows {
            rows.truncate(a.max_rows);
        }
        let tok_path = a.model_dir.join("tokenizer.json");
        let tok = if tok_path.is_file() {
            Some(tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| format!("load {}: {e}", tok_path.display()))?)
        } else {
            None
        };
        let mut src_cfg = hf_mxfp4::config_from_hf_dir(&a.model_dir).map_err(|e| format!("{e:#}"))?;
        apply_long_context_overrides(
            &mut src_cfg,
            a.swa_window,
            a.nope_full_layers,
            a.log_scaling_n_floor,
            a.log_scaling_alpha,
        )?;
        let eval_on = |tape_kind: &str| -> Result<sit::Rung0EvalReport, String> {
            macro_rules! go {
                ($tape:expr) => {{
                    let (mut body, ctrls, l_start, l_end, passes) = if a.depth_fold {
                        let inter = if a.wide_inter == 0 { src_cfg.moe_inter() } else { a.wide_inter };
                        let (b, c) = depth_fold::depth_fold_24l_to_12l(
                            &a.model_dir,
                            inter,
                            a.loop_start,
                            a.loop_end,
                            a.gate_rank,
                            20261212,
                            &mut $tape,
                        )
                        .map_err(|e| e.to_string())?;
                        if let Some(sp) = a.sidecar.as_ref() {
                            c.load_from_sidecar(&mut $tape, sp)?;
                        }
                        (b, Some(c), a.loop_start, a.loop_end, a.passes.max(1))
                    } else {
                        let map: Vec<usize> = (0..src_cfg.n_layers).collect();
                        let b = hf_mxfp4::load_hf_gpt_oss(&a.model_dir, &src_cfg, &map, None, true, true, &mut $tape)
                            .map_err(|e| e.to_string())?;
                        (b, None, 0, 0, 1)
                    };
                    apply_long_context_overrides(
                        &mut body.cfg,
                        a.swa_window,
                        a.nope_full_layers,
                        a.log_scaling_n_floor,
                        a.log_scaling_alpha,
                    )?;
                    let lora = if a.lora_rank > 0 {
                        let ids: Vec<usize> = (0..body.cfg.n_layers).collect();
                        Some(
                            depth_fold::AttnOutputLora::init_zero(
                                &mut $tape,
                                &ids,
                                body.cfg.hidden,
                                body.cfg.n_heads * body.cfg.head_dim,
                                a.lora_rank,
                                a.lora_alpha,
                                20261212,
                            )
                            .map_err(|e| e.to_string())?,
                        )
                    } else {
                        None
                    };
                    let wide = if a.wide_delta > 0 && l_end > l_start {
                        let ids: Vec<usize> = (l_start..l_end).collect();
                        Some(
                            depth_fold::WideExpertBranch::init_zero(
                                &mut $tape,
                                &ids,
                                body.cfg.n_experts,
                                body.cfg.hidden,
                                a.wide_delta,
                                20261213,
                            )
                            .map_err(|e| e.to_string())?,
                        )
                    } else {
                        None
                    };
                    if let Some(ap) = a.adapters.as_ref() {
                        depth_fold::load_adapters_safetensors(&mut $tape, lora.as_ref(), wide.as_ref(), ap)
                            .map_err(|e| e.to_string())?;
                    }
                    sit::eval_rung0_board(
                        &body,
                        &mut $tape,
                        &rows,
                        tok.as_ref(),
                        &a.effort,
                        a.max_seq,
                        l_start,
                        l_end,
                        passes,
                        64,
                        ctrls.as_ref(),
                        lora.as_ref(),
                        wide.as_ref(),
                        a.gen_out.as_deref(),
                        a.max_new_tokens,
                        a.direct_final,
                    )
                    .map_err(|e| e.to_string())
                }};
            }
            let eff_layers = if a.depth_fold { depth_fold::DEPTH_FOLD_12L_KEEP.len() } else { src_cfg.n_layers };
            let eff_inter = if a.depth_fold && a.wide_inter > 0 { a.wide_inter } else { src_cfg.moe_inter() };
            let cpu_est = sit::estimate_model_cpu_gib(&src_cfg, eff_layers, eff_inter);
            match tape_kind {
                "cpu" => {
                    let pre = sit::preflight_memory_guard("small-rung0-eval", a.persist_gib, a.step_gib, false, cpu_est)
                        .map_err(|e| format!("{e:#}"))?;
                    eprintln!("small-rung0-eval preflight OK: {}", serde_json::to_string(&pre).unwrap());
                    let mut tape = incubator::core::Tape::new(incubator::cpu::CpuDevice::<f32>::new());
                    go!(tape)
                }
                "vk" => {
                    let pb = checked_gib(a.persist_gib, "--persist-gib")?;
                    let sb = checked_gib(a.step_gib, "--step-gib")?;
                    let pre = sit::preflight_memory_guard("small-rung0-eval", a.persist_gib, a.step_gib, true, cpu_est)
                        .map_err(|e| format!("{e:#}"))?;
                    eprintln!("small-rung0-eval preflight OK: {}", serde_json::to_string(&pre).unwrap());
                    let mut dev = vk::devtape::VkDevice::open_with(pb, sb, vk::devtape::DeviceLifts::ALL_ON)
                        .map_err(|e| format!("vk: {e}"))?;
                    dev.record = true;
                    let mut tape = incubator::core::Tape::new(dev);
                    go!(tape)
                }
                d => Err(format!("device {d:?}: vk or cpu")),
            }
        };
        let report = eval_on(&a.device)?;
        let js = serde_json::to_string_pretty(&report).unwrap();
        if let Some(op) = a.out.as_ref() {
            if let Some(p) = op.parent() {
                std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            std::fs::write(op, &js).map_err(|e| e.to_string())?;
        }
        println!("{js}");
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("small-rung0-eval: FAILED: {e}");
            1
        }
    }
}

fn small_rung0_sit(a: SmallRung0SitCli) -> u8 {
    use incubator::small::{depth_fold, hf_mxfp4, sit};
    let run = || -> Result<(), String> {
        let train_rows = sit::load_rung0_rows(&a.train).map_err(|e| format!("{e:#}"))?;
        let val_rows = sit::load_rung0_rows(&a.val).map_err(|e| format!("{e:#}"))?;
        let tok_path = a.model_dir.join("tokenizer.json");
        let tok = if tok_path.is_file() {
            Some(tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| format!("load {}: {e}", tok_path.display()))?)
        } else {
            None
        };
        let mut src_cfg = hf_mxfp4::config_from_hf_dir(&a.model_dir).map_err(|e| format!("{e:#}"))?;
        apply_long_context_overrides(
            &mut src_cfg,
            a.swa_window,
            a.nope_full_layers,
            a.log_scaling_n_floor,
            a.log_scaling_alpha,
        )?;
        let inter = if a.wide_inter == 0 { src_cfg.moe_inter() } else { a.wide_inter };
        if a.wide_train_delta > 0 && inter > src_cfg.moe_inter() {
            return Err(format!(
                "refusing double-widening: --wide-train-delta ({}) cannot be combined with --wide-inter ({inter}) > source intermediate ({}); pass --wide-inter 0 when training a WideExpertBranch",
                a.wide_train_delta,
                src_cfg.moe_inter()
            ));
        }
        let scfg = sit::Rung0SitConfig {
            loop_start: a.loop_start,
            loop_end: a.loop_end,
            passes_max: a.passes,
            gate_rank: a.gate_rank,
            lr_base: a.lr_base,
            loop_lr_mult: a.loop_lr_mult,
            wd: a.wd,
            grad_accum: a.grad_accum,
            warmup_steps: a.warmup_steps,
            total_steps: a.total_steps,
            epochs: a.epochs,
            max_grad_norm: 1.0,
            max_seq: a.max_seq,
            p1_weight: 0.20,
            p2_weight: 0.30,
            p3_weight: 0.50,
            lean_head_chunk: 64,
            eval_every_steps: a.eval_every,
            effort: a.effort.clone(),
            checkpoint_layers: true,
        };
        scfg.validate().map_err(|e| e.to_string())?;

        macro_rules! run_sit_with {
            ($tape:expr) => {{
                let (mut body, ctrls) = depth_fold::depth_fold_24l_to_12l(
                    &a.model_dir,
                    inter,
                    a.loop_start,
                    a.loop_end,
                    a.gate_rank,
                    a.seed,
                    &mut $tape,
                )
                .map_err(|e| e.to_string())?;
                apply_long_context_overrides(
                    &mut body.cfg,
                    a.swa_window,
                    a.nope_full_layers,
                    a.log_scaling_n_floor,
                    a.log_scaling_alpha,
                )?;
                let lora = if a.lora_rank > 0 {
                    let ids: Vec<usize> = (0..body.cfg.n_layers).collect();
                    Some(
                        depth_fold::AttnOutputLora::init_zero(
                            &mut $tape,
                            &ids,
                            body.cfg.hidden,
                            body.cfg.n_heads * body.cfg.head_dim,
                            a.lora_rank,
                            a.lora_alpha,
                            a.seed + 1,
                        )
                        .map_err(|e| e.to_string())?,
                    )
                } else {
                    None
                };
                let wide = if a.wide_train_delta > 0 {
                    let ids: Vec<usize> = (a.loop_start..a.loop_end).collect();
                    Some(
                        depth_fold::WideExpertBranch::init_zero(
                            &mut $tape,
                            &ids,
                            body.cfg.n_experts,
                            body.cfg.hidden,
                            a.wide_train_delta,
                            a.seed + 2,
                        )
                        .map_err(|e| e.to_string())?,
                    )
                } else {
                    None
                };
                sit::run_rung0_sit(
                    &body,
                    &ctrls,
                    lora.as_ref(),
                    wide.as_ref(),
                    &mut $tape,
                    &train_rows,
                    &val_rows,
                    tok.as_ref(),
                    &a.out,
                    &scfg,
                )
                .map_err(|e| e.to_string())
            }};
        }

        let cpu_est = sit::estimate_model_cpu_gib(&src_cfg, depth_fold::DEPTH_FOLD_12L_KEEP.len(), inter);
        let summary = match a.device.as_str() {
            "cpu" => {
                let pre = sit::preflight_memory_guard("small-rung0-sit", a.persist_gib, a.step_gib, false, cpu_est)
                    .map_err(|e| format!("{e:#}"))?;
                eprintln!("small-rung0-sit preflight OK: {}", serde_json::to_string(&pre).unwrap());
                let mut tape = incubator::core::Tape::new(incubator::cpu::CpuDevice::<f32>::new());
                run_sit_with!(tape)?
            }
            "vk" => {
                let pb = checked_gib(a.persist_gib, "--persist-gib")?;
                let sb = checked_gib(a.step_gib, "--step-gib")?;
                let pre = sit::preflight_memory_guard("small-rung0-sit", a.persist_gib, a.step_gib, true, cpu_est)
                    .map_err(|e| format!("{e:#}"))?;
                eprintln!("small-rung0-sit preflight OK: {}", serde_json::to_string(&pre).unwrap());
                let mut dev = vk::devtape::VkDevice::open_with(pb, sb, vk::devtape::DeviceLifts::ALL_ON)
                    .map_err(|e| format!("vk: {e}"))?;
                dev.record = true;
                let mut tape = incubator::core::Tape::new(dev);
                run_sit_with!(tape)?
            }
            d => return Err(format!("device {d:?}: vk or cpu")),
        };
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("small-rung0-sit: FAILED: {e}");
            1
        }
    }
}

#[derive(Args)]
struct SmallInklingAdaptCli {
    /// Mode: `eval`, `calibrate`, `adapt-reap`, or `adapt-merge`
    #[arg(long)]
    mode: String,
    /// Source Inkling-2 safetensors directory (`config.json` + `model-*.safetensors`)
    #[arg(long)]
    model_dir: PathBuf,
    /// Calibration JSONL path (required for `calibrate`, or when `--saliency-in` is omitted in adapt modes)
    #[arg(long)]
    train: Option<PathBuf>,
    /// Evaluation board JSONL path (required for `eval`, optional for post-adapt eval)
    #[arg(long)]
    board: Option<PathBuf>,
    /// Output JSON path for collected saliency (`calibrate`)
    #[arg(long)]
    saliency_out: Option<PathBuf>,
    /// Existing saliency JSON path to reuse (`adapt-reap` / `adapt-merge`)
    #[arg(long)]
    saliency_in: Option<PathBuf>,
    /// Output directory for adapted checkpoint (`adapt-reap` / `adapt-merge`)
    #[arg(long)]
    out_dir: Option<PathBuf>,
    /// Optional JSON output path for eval / adapt report
    #[arg(long)]
    report_out: Option<PathBuf>,
    /// Target routed expert count (`adapt-reap`: e.g. 48; `adapt-merge`: e.g. 32)
    #[arg(long, default_value_t = 48)]
    target_experts: usize,
    /// Target active experts per token (`adapt-reap`: e.g. 6; `adapt-merge`: e.g. 4)
    #[arg(long, default_value_t = 6)]
    target_top_k: usize,
    /// Target SwiGLU intermediate width for `adapt-merge` (multiple of 32, e.g. 1728)
    #[arg(long, default_value_t = 1728)]
    target_inter: usize,
    /// Weighted spherical k-means iterations for `adapt-merge`
    #[arg(long, default_value_t = 20)]
    kmeans_iters: usize,
    /// Max calibration / eval rows (0 = all)
    #[arg(long, default_value_t = 0)]
    max_rows: usize,
    /// Max token sequence length per row
    #[arg(long, default_value_t = 512)]
    max_seq: usize,
    /// Inkling reasoning effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`)
    #[arg(long, default_value = "low")]
    effort: String,
    /// Pack loaded experts as MXFP4 on device (`true` saves ~3.5x VRAM)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    experts_mxfp4: bool,
    /// Device backend: `vk` or `cpu`
    #[arg(long, default_value = "vk")]
    device: String,
    /// Persistent device arena budget in GiB
    #[arg(long, default_value_t = 24)]
    persist_gib: u64,
    /// Step device arena budget in GiB
    #[arg(long, default_value_t = 12)]
    step_gib: u64,
}

fn small_inkling_adapt(a: SmallInklingAdaptCli) -> u8 {
    use incubator::small::{inkling_adapt, sit};
    let run = || -> Result<(), String> {
        let tok_path = a.model_dir.join("tokenizer.json");
        let tok = if tok_path.is_file() {
            Some(
                tokenizers::Tokenizer::from_file(&tok_path)
                    .map_err(|e| format!("load {}: {e}", tok_path.display()))?,
            )
        } else {
            None
        };
        let load_rows_capped = |p: &std::path::Path| -> Result<Vec<sit::Rung0Row>, String> {
            let mut rows = sit::load_rung0_rows(p).map_err(|e| format!("{e:#}"))?;
            if a.max_rows > 0 && rows.len() > a.max_rows {
                rows.truncate(a.max_rows);
            }
            Ok(rows)
        };
        let write_json = |p: &std::path::Path, val: &serde_json::Value| -> Result<(), String> {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
                }
            }
            std::fs::write(p, serde_json::to_string_pretty(val).unwrap() + "\n")
                .map_err(|e| format!("write {}: {e}", p.display()))
        };

        macro_rules! with_device_tape {
            ($ctx:expr, $body:expr) => {{
                match a.device.as_str() {
                    "cpu" => {
                        let pre = sit::preflight_memory_guard($ctx, a.persist_gib, a.step_gib, false, 4.0)
                            .map_err(|e| format!("{e:#}"))?;
                        eprintln!("{} preflight OK: {}", $ctx, serde_json::to_string(&pre).unwrap());
                        let mut tape = incubator::core::Tape::new(incubator::cpu::CpuDevice::<f32>::new());
                        $body(&mut tape)
                    }
                    "vk" => {
                        let pb = checked_gib(a.persist_gib, "--persist-gib")?;
                        let sb = checked_gib(a.step_gib, "--step-gib")?;
                        let pre = sit::preflight_memory_guard($ctx, a.persist_gib, a.step_gib, true, 4.0)
                            .map_err(|e| format!("{e:#}"))?;
                        eprintln!("{} preflight OK: {}", $ctx, serde_json::to_string(&pre).unwrap());
                        let mut dev = vk::devtape::VkDevice::open_with(pb, sb, vk::devtape::DeviceLifts::ALL_ON)
                            .map_err(|e| format!("vk: {e}"))?;
                        dev.record = true;
                        let mut tape = incubator::core::Tape::new(dev);
                        $body(&mut tape)
                    }
                    d => Err(format!("device {d:?}: vk or cpu")),
                }
            }};
        }

        match a.mode.as_str() {
            "eval" => {
                let board_path = a.board.as_deref().ok_or("--mode eval requires --board")?;
                let rows = load_rows_capped(board_path)?;
                let report = with_device_tape!("small-inkling-adapt:eval", |tape: &mut _| {
                    let loaded = inkling_adapt::load_inkling_for_recut(&a.model_dir, a.experts_mxfp4, tape)
                        .map_err(|e| format!("{e:#}"))?;
                    inkling_adapt::eval_inkling_board(
                        &a.model_dir,
                        &loaded,
                        &rows,
                        tok.as_ref(),
                        &a.effort,
                        a.max_seq,
                        tape,
                    )
                    .map_err(|e| format!("{e:#}"))
                })?;
                let val = serde_json::to_value(&report).unwrap();
                if let Some(rp) = a.report_out.as_deref() {
                    write_json(rp, &val)?;
                }
                println!("{}", serde_json::to_string_pretty(&val).unwrap());
                Ok(())
            }
            "calibrate" => {
                let train_path = a.train.as_deref().ok_or("--mode calibrate requires --train")?;
                let sal_out = a.saliency_out.as_deref().ok_or("--mode calibrate requires --saliency-out")?;
                let rows = load_rows_capped(train_path)?;
                let sal = with_device_tape!("small-inkling-adapt:calibrate", |tape: &mut _| {
                    let loaded = inkling_adapt::load_inkling_for_recut(&a.model_dir, a.experts_mxfp4, tape)
                        .map_err(|e| format!("{e:#}"))?;
                    inkling_adapt::collect_expert_channel_saliency(
                        &a.model_dir,
                        &loaded,
                        &rows,
                        tok.as_ref(),
                        &a.effort,
                        a.max_seq,
                        tape,
                    )
                    .map_err(|e| format!("{e:#}"))
                })?;
                let val = serde_json::to_value(&sal).unwrap();
                write_json(sal_out, &val)?;
                let summary = serde_json::json!({
                    "model_dir": sal.model_dir,
                    "rows_used": sal.rows_used,
                    "tokens_seen": sal.tokens_seen,
                    "n_layers": sal.n_layers,
                    "n_experts": sal.n_experts,
                    "moe_inter": sal.moe_inter,
                    "saliency_out": sal_out.display().to_string(),
                });
                println!("{}", serde_json::to_string_pretty(&summary).unwrap());
                Ok(())
            }
            "adapt-reap" | "adapt-merge" => {
                let out_dir = a.out_dir.as_deref().ok_or("--mode adapt-* requires --out-dir")?;
                let sal = if let Some(sp) = a.saliency_in.as_deref() {
                    let text = std::fs::read_to_string(sp)
                        .map_err(|e| format!("read {}: {e}", sp.display()))?;
                    serde_json::from_str::<inkling_adapt::SaliencyDump>(&text)
                        .map_err(|e| format!("parse {}: {e}", sp.display()))?
                } else {
                    let train_path = a.train.as_deref().ok_or("adapt-* requires --saliency-in or --train")?;
                    let rows = load_rows_capped(train_path)?;
                    let s = with_device_tape!("small-inkling-adapt:calibrate", |tape: &mut _| {
                        let loaded = inkling_adapt::load_inkling_for_recut(&a.model_dir, a.experts_mxfp4, tape)
                            .map_err(|e| format!("{e:#}"))?;
                        inkling_adapt::collect_expert_channel_saliency(
                            &a.model_dir,
                            &loaded,
                            &rows,
                            tok.as_ref(),
                            &a.effort,
                            a.max_seq,
                            tape,
                        )
                        .map_err(|e| format!("{e:#}"))
                    })?;
                    if let Some(so) = a.saliency_out.as_deref() {
                        write_json(so, &serde_json::to_value(&s).unwrap())?;
                    }
                    s
                };
                let arm = if a.mode == "adapt-reap" {
                    inkling_adapt::AdaptArm::ReapPrune {
                        target_experts: a.target_experts,
                        target_top_k: a.target_top_k,
                    }
                } else {
                    inkling_adapt::AdaptArm::ClusterMerge {
                        target_experts: a.target_experts,
                        target_top_k: a.target_top_k,
                        target_inter: a.target_inter,
                        kmeans_iters: a.kmeans_iters,
                    }
                };
                let write_est = inkling_adapt::estimate_adapt_write_gib(&a.model_dir, &arm)
                    .map_err(|e| format!("{e:#}"))?;
                let pre = sit::preflight_memory_guard("small-inkling-adapt:write", 0, 0, false, write_est)
                    .map_err(|e| format!("{e:#}"))?;
                eprintln!(
                    "small-inkling-adapt:write preflight OK: {}",
                    serde_json::to_string(&pre).unwrap()
                );
                let adapt_rep = inkling_adapt::write_adapted_checkpoint(&a.model_dir, out_dir, &sal, &arm)
                    .map_err(|e| format!("{e:#}"))?;
                let eval_rep = if let Some(board_path) = a.board.as_deref() {
                    let rows = load_rows_capped(board_path)?;
                    let out_tok_path = out_dir.join("tokenizer.json");
                    let out_tok = if out_tok_path.is_file() {
                        Some(
                            tokenizers::Tokenizer::from_file(&out_tok_path)
                                .map_err(|e| format!("load {}: {e}", out_tok_path.display()))?,
                        )
                    } else {
                        tok.clone()
                    };
                    Some(with_device_tape!("small-inkling-adapt:eval-adapted", |tape: &mut _| {
                        let loaded = inkling_adapt::load_inkling_for_recut(out_dir, a.experts_mxfp4, tape)
                            .map_err(|e| format!("{e:#}"))?;
                        inkling_adapt::eval_inkling_board(
                            out_dir,
                            &loaded,
                            &rows,
                            out_tok.as_ref(),
                            &a.effort,
                            a.max_seq,
                            tape,
                        )
                        .map_err(|e| format!("{e:#}"))
                    })?)
                } else {
                    None
                };
                let val = serde_json::json!({
                    "adapt": adapt_rep,
                    "eval": eval_rep,
                });
                if let Some(rp) = a.report_out.as_deref() {
                    write_json(rp, &val)?;
                }
                println!("{}", serde_json::to_string_pretty(&val).unwrap());
                Ok(())
            }
            other => Err(format!("unknown --mode {other:?} (want eval|calibrate|adapt-reap|adapt-merge)")),
        }
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("small-inkling-adapt: FAILED: {e}");
            1
        }
    }
}

#[derive(Args)]
struct SmallDualSitCli {
    /// HuggingFace MXFP4 GPT-OSS model directory
    #[arg(long)]
    model_dir: PathBuf,
    /// Optional Track R (`with_traces`) JSONL for FinalBranch::Reasoning
    #[arg(long)]
    track_r: Option<PathBuf>,
    /// Optional Track D (`no_traces`) JSONL for FinalBranch::Deterministic
    #[arg(long)]
    track_d: Option<PathBuf>,
    /// Output directory for `dual-final.safetensors` and `dual-sit-summary.json`
    #[arg(long)]
    out: PathBuf,
    /// Number of cloned final layers (`1` or `2`)
    #[arg(long, default_value_t = 1)]
    k_layers: usize,
    /// Peak learning rate for `FinalBranch::Reasoning`
    #[arg(long, default_value_t = 5e-5)]
    lr_reasoning: f64,
    /// Peak learning rate for `FinalBranch::Deterministic`
    #[arg(long, default_value_t = 5e-5)]
    lr_deterministic: f64,
    /// AdamW weight decay
    #[arg(long, default_value_t = 0.01)]
    wd: f64,
    /// Microbatches accumulated per optimizer step per branch
    #[arg(long, default_value_t = 4)]
    grad_accum: usize,
    /// Global L2 gradient clipping threshold
    #[arg(long, default_value_t = 1.0)]
    max_grad_norm: f64,
    /// Linear warmup steps per branch
    #[arg(long, default_value_t = 4)]
    warmup_steps: u64,
    /// Optimizer steps per branch (`0` = one pass over each track)
    #[arg(long, default_value_t = 0)]
    total_steps: u64,
    /// Maximum sequence length
    #[arg(long, default_value_t = 1024)]
    max_seq: usize,
    /// Disable `Tape::checkpoint` across exit blocks
    #[arg(long)]
    no_checkpoint: bool,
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

fn small_dual_sit(a: SmallDualSitCli) -> u8 {
    use incubator::small::dual_sit::{run_small_dual_sit_cli, DualFinalSitConfig};
    let run = || -> anyhow::Result<()> {
        if a.track_r.is_none() && a.track_d.is_none() {
            anyhow::bail!("at least one of --track-r or --track-d is required");
        }
        let cfg = DualFinalSitConfig {
            k_layers: a.k_layers,
            lr_reasoning: a.lr_reasoning,
            lr_deterministic: a.lr_deterministic,
            wd: a.wd,
            grad_accum: a.grad_accum,
            max_grad_norm: a.max_grad_norm,
            warmup_steps: a.warmup_steps,
            total_steps: a.total_steps,
            max_seq: a.max_seq,
            checkpoint: !a.no_checkpoint,
        };
        let summary = run_small_dual_sit_cli(
            &a.model_dir,
            a.track_r.as_deref(),
            a.track_d.as_deref(),
            &a.out,
            &cfg,
            &a.device,
            a.persist_gib,
            a.step_gib,
        )?;
        println!("{}", serde_json::to_string_pretty(&summary)?);
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("small-dual-sit: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct SmallInklingEvalCli {
    /// Path to Inkling-2 model directory (`config.json` + `*.safetensors` + optional `tokenizer.json`)
    #[arg(long)]
    model_dir: PathBuf,
    /// Optional form manifest JSON (paired with `--form`)
    #[arg(long)]
    forms_json: Option<PathBuf>,
    /// Optional form name in `--forms-json`
    #[arg(long)]
    form: Option<String>,
    /// Optional saved `dual_final_inkling.safetensors` checkpoint
    #[arg(long)]
    dual_ckpt: Option<PathBuf>,
    /// Board JSONL file (`{prompt, reasoning?, response}` or `{prompt_ids, turn_ids}`)
    #[arg(long)]
    board: PathBuf,
    /// Branch to evaluate: `reasoning` or `deterministic`
    #[arg(long, default_value = "deterministic")]
    branch: String,
    /// Number of duplicated tail exit layers (`1` or `2`)
    #[arg(long, default_value_t = 2)]
    k_layers: usize,
    /// Native middle loop passes (`>= 1`, default 3)
    #[arg(long, default_value_t = 3)]
    loop_passes: usize,
    /// Max sequence length per row
    #[arg(long, default_value_t = 2048)]
    max_seq: usize,
    /// Device: `cpu` or `vk`
    #[arg(long, default_value = "cpu")]
    device: String,
    /// Persistent device arena budget in GiB
    #[arg(long, default_value_t = 24)]
    persist_gib: u64,
    /// Step device arena budget in GiB
    #[arg(long, default_value_t = 12)]
    step_gib: u64,
    /// Optional directory to spill precomputed Phase-1 prefixes to NVMe (cuts host RAM to < 4 GiB)
    #[arg(long)]
    prefix_spill_dir: Option<PathBuf>,
    /// Retain spilled Phase-1 prefix files under `--prefix-spill-dir` instead of cleaning up on exit
    #[arg(long)]
    keep_prefix_spill: bool,
}

fn small_inkling_eval(a: SmallInklingEvalCli) -> u8 {
    use incubator::small::config::FinalBranch;
    use incubator::small::inkling_dual::run_small_inkling_eval_cli;
    let run = || -> anyhow::Result<()> {
        let branch = match a.branch.trim().to_ascii_lowercase().as_str() {
            "reasoning" | "r" | "1" => FinalBranch::Reasoning,
            "deterministic" | "d" | "2" => FinalBranch::Deterministic,
            other => anyhow::bail!("--branch must be reasoning or deterministic, got {other:?}"),
        };
        let rep = run_small_inkling_eval_cli(
            &a.model_dir,
            a.forms_json.as_deref(),
            a.form.as_deref(),
            a.dual_ckpt.as_deref(),
            &a.board,
            branch,
            a.k_layers,
            a.loop_passes,
            a.max_seq,
            &a.device,
            a.persist_gib,
            a.step_gib,
            a.prefix_spill_dir.as_deref(),
            a.keep_prefix_spill,
        )?;
        println!("{}", serde_json::to_string_pretty(&rep)?);
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("small-inkling-eval: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct SmallInklingEvalGenCli {
    /// Path to Inkling-2 model directory (`config.json` + `*.safetensors` + `tokenizer.json`)
    #[arg(long, alias = "model-dir")]
    model: PathBuf,
    /// Optional form manifest JSON (paired with `--form`)
    #[arg(long)]
    forms_json: Option<PathBuf>,
    /// Optional form name in `--forms-json`
    #[arg(long)]
    form: Option<String>,
    /// Optional saved `dual_final_inkling.safetensors` checkpoint
    #[arg(long)]
    dual_ckpt: Option<PathBuf>,
    /// Frozen board JSONL file (`{id, prompt, category?, system?, explicit_mode?, expected_mode?}`)
    #[arg(long)]
    board: PathBuf,
    /// Output JSONL path directly consumable by board graders
    #[arg(long)]
    out: PathBuf,
    /// Mode policy: `auto` | `reasoning` | `deterministic` | `expected`
    #[arg(long, default_value = "auto")]
    mode: String,
    /// Number of duplicated tail exit layers (`1` or `2`)
    #[arg(long, default_value_t = 2)]
    k_layers: usize,
    /// Optional explicit pre-serve override for middle loop passes (`>= 1`); when omitted, pins
    /// to the model's native `loop_num_passes` (e.g. `K = 3`) across both Final 1 and Final 2
    #[arg(long, alias = "loop-passes")]
    override_loop_passes: Option<usize>,
    /// Default maximum generated tokens per prompt (1..=4096)
    #[arg(long, default_value_t = 512)]
    max_tokens: usize,
    /// Optional maximum generated tokens for Final 1 (`reasoning`) turns (1..=4096; defaults to `--max-tokens`)
    #[arg(long)]
    max_tokens_reasoning: Option<usize>,
    /// Optional maximum generated tokens for Final 2 (`deterministic`) turns (1..=4096; defaults to `--max-tokens`)
    #[arg(long)]
    max_tokens_deterministic: Option<usize>,
    /// KV cache precision: `f32` | `q8_0` | `tq4`
    #[arg(long, default_value = "q8_0")]
    kv_quant: String,
    /// Streaming prefix prefill chunk size in tokens
    #[arg(long, default_value_t = 512)]
    chunk_size: usize,
    /// Compute device: `auto` | `cpu` | `vk` | `metal`
    #[arg(long, default_value = "auto")]
    device: String,
    /// Optional max row limit for smoke runs
    #[arg(long)]
    limit: Option<usize>,
}

fn small_inkling_eval_gen(a: SmallInklingEvalGenCli) -> u8 {
    use incubator::small::inkling_dual::KvQuantMode;
    use incubator::small::inkling_eval::{run_small_inkling_eval_gen_cli, EvalGenModePolicy};
    let run = || -> anyhow::Result<()> {
        let mode = EvalGenModePolicy::parse(&a.mode)?;
        let kv_quant = KvQuantMode::parse(&a.kv_quant)?;
        let summary = run_small_inkling_eval_gen_cli(
            &a.model,
            a.forms_json.as_deref(),
            a.form.as_deref(),
            a.dual_ckpt.as_deref(),
            &a.board,
            &a.out,
            mode,
            a.k_layers,
            a.override_loop_passes,
            a.max_tokens,
            a.max_tokens_reasoning,
            a.max_tokens_deterministic,
            kv_quant,
            a.chunk_size,
            &a.device,
            a.limit,
        )?;
        println!("{}", serde_json::to_string_pretty(&summary)?);
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("small-inkling-eval-gen: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct SmallInklingBenchSwitchCli {
    /// Path to Inkling-2 model directory (`config.json` + `*.safetensors`)
    #[arg(long, alias = "model-dir")]
    model: PathBuf,
    /// Optional form manifest JSON (paired with `--form`)
    #[arg(long)]
    forms_json: Option<PathBuf>,
    /// Optional form name in `--forms-json`
    #[arg(long)]
    form: Option<String>,
    /// Optional saved `dual_final_inkling.safetensors` checkpoint
    #[arg(long)]
    dual_ckpt: Option<PathBuf>,
    /// Number of duplicated tail exit layers (`1` or `2`)
    #[arg(long, default_value_t = 2)]
    k_layers: usize,
    /// Shared prefix length in tokens (supports long contexts via chunked prefill & Q8_0/TQ4 KV)
    #[arg(long, default_value_t = 1024)]
    prefix_tokens: usize,
    /// Streaming prefix prefill chunk size in tokens
    #[arg(long, default_value_t = 512)]
    chunk_size: usize,
    /// Generated tokens per branch switch check
    #[arg(long, default_value_t = 4)]
    gen_tokens: usize,
    /// Native middle loop passes (`>= 1`)
    #[arg(long, default_value_t = 3)]
    loop_passes: usize,
    /// KV cache precision: `f32` | `q8_0` | `tq4`
    #[arg(long, default_value = "q8_0")]
    kv_quant: String,
    /// Also verify warm-switched Final 2 first-token logits against a cold prefill
    #[arg(long)]
    verify_cold_parity: bool,
    /// Compute device: `auto` | `cpu` | `vk` | `metal`
    #[arg(long, default_value = "auto")]
    device: String,
}

fn small_inkling_bench_switch(a: SmallInklingBenchSwitchCli) -> u8 {
    use incubator::small::inkling_dual::KvQuantMode;
    use incubator::small::inkling_eval::{run_small_inkling_bench_switch_cli, SwitchBenchConfig};
    let run = || -> anyhow::Result<()> {
        let kv_quant = KvQuantMode::parse(&a.kv_quant)?;
        let cfg = SwitchBenchConfig {
            prefix_tokens: a.prefix_tokens,
            gen_tokens: a.gen_tokens,
            loop_passes: a.loop_passes,
            kv_quant,
            chunk_size: a.chunk_size,
            verify_cold_parity: a.verify_cold_parity,
        };
        let rep = run_small_inkling_bench_switch_cli(
            &a.model,
            a.forms_json.as_deref(),
            a.form.as_deref(),
            a.dual_ckpt.as_deref(),
            a.k_layers,
            &cfg,
            &a.device,
        )?;
        println!("{}", serde_json::to_string_pretty(&rep)?);
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("small-inkling-bench-switch: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct SmallChordSitCli {
    /// Training decision board JSONL (`{id, state, ask?, label, nano_probs?, small_hidden?}`)
    #[arg(long)]
    train: PathBuf,
    /// Output safetensors path (`small_chord.safetensors`)
    #[arg(long)]
    out: PathBuf,
    /// Optional Inkling-2 model directory to extract live Small hidden vectors (omitted if `small_hidden` pre-extracted)
    #[arg(long, alias = "model-dir")]
    model: Option<PathBuf>,
    /// Optional saved Dual-Final checkpoint (`dual_final_inkling.safetensors`)
    #[arg(long)]
    dual_ckpt: Option<PathBuf>,
    /// Optional frozen Nano bundle directory (read-only; used when rows lack `nano_probs`)
    #[arg(long)]
    nano_bundle: Option<PathBuf>,
    /// Frozen Nano head route when scoring live (`noul` | `ns_noul` | `urgency` | `choice`)
    #[arg(long, default_value = "noul")]
    nano_use: String,
    /// Head name stored inside `SmallChord::decide_heads`
    #[arg(long, default_value = "default")]
    head_name: String,
    /// Optional comma-separated ordered class labels (inferred sorted from `--train` when omitted)
    #[arg(long)]
    labels: Option<String>,
    /// Small projection dimension for the Chord gate
    #[arg(long, default_value_t = 16)]
    small_proj_dim: usize,
    /// Nano projection dimension for the Chord gate
    #[arg(long, default_value_t = 16)]
    nano_proj_dim: usize,
    /// Initial fusion gate bias `b_g` (default `-6.0`)
    #[arg(long, default_value_t = -6.0, allow_hyphen_values = true)]
    bias_init: f64,
    /// Epochs for linear decision head fit
    #[arg(long, default_value_t = 120)]
    head_epochs: usize,
    /// Epochs for probability-space fusion gate fit
    #[arg(long, default_value_t = 120)]
    gate_epochs: usize,
    /// Learning rate for decision head fit
    #[arg(long, default_value_t = 5e-2)]
    lr_head: f64,
    /// Learning rate for fusion gate fit
    #[arg(long, default_value_t = 5e-2)]
    lr_gate: f64,
    /// L2 regularization weight
    #[arg(long, default_value_t = 1e-3)]
    l2_reg: f64,
    /// Duplicated tail exit layer count (`1` or `2`) when `--model` is supplied
    #[arg(long, default_value_t = 2)]
    k_layers: usize,
    /// Optional explicit pre-serve override for middle loop passes (`>= 1`) when `--model` is supplied;
    /// when omitted, pins to the model's native `loop_num_passes` (e.g. `K = 3`)
    #[arg(long, alias = "loop-passes")]
    override_loop_passes: Option<usize>,
    /// Exit branch (`deterministic` | `reasoning`) for hidden-state extraction
    #[arg(long, default_value = "deterministic")]
    branch: String,
    /// KV cache precision (`f32` | `q8_0` | `tq4`)
    #[arg(long, default_value = "q8_0")]
    kv_quant: String,
    /// Compute device (`auto` | `cpu` | `vk` | `metal`)
    #[arg(long, default_value = "auto")]
    device: String,
    /// Optional row limit
    #[arg(long)]
    limit: Option<usize>,
}

fn small_chord_sit(a: SmallChordSitCli) -> u8 {
    use incubator::small::chord_sit::{run_small_chord_sit_cli, ChordSitConfig};
    use incubator::small::config::FinalBranch;
    use incubator::small::inkling_dual::KvQuantMode;
    let run = || -> anyhow::Result<()> {
        let kv_quant = KvQuantMode::parse(&a.kv_quant)?;
        let branch = match a.branch.trim().to_ascii_lowercase().as_str() {
            "deterministic" | "d" | "2" => FinalBranch::Deterministic,
            "reasoning" | "r" | "1" => FinalBranch::Reasoning,
            other => anyhow::bail!("--branch must be deterministic or reasoning, got {other:?}"),
        };
        let labels: Vec<String> = match a.labels.as_deref() {
            Some(s) => s
                .split(',')
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect(),
            None => Vec::new(),
        };
        let cfg = ChordSitConfig {
            head_name: a.head_name,
            labels,
            small_proj_dim: a.small_proj_dim,
            nano_proj_dim: a.nano_proj_dim,
            bias_init: a.bias_init,
            head_epochs: a.head_epochs,
            gate_epochs: a.gate_epochs,
            lr_head: a.lr_head,
            lr_gate: a.lr_gate,
            l2_reg: a.l2_reg,
            loop_passes: a.override_loop_passes,
            branch,
        };
        let summary = run_small_chord_sit_cli(
            &a.train,
            &a.out,
            a.model.as_deref(),
            a.dual_ckpt.as_deref(),
            a.nano_bundle.as_deref(),
            &a.nano_use,
            a.k_layers,
            kv_quant,
            &a.device,
            a.limit,
            &cfg,
        )?;
        println!("{}", serde_json::to_string_pretty(&summary)?);
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("small-chord-sit: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct SmallDecideEvalCli {
    /// Path to Inkling-2 model directory (`config.json` + `*.safetensors`)
    #[arg(long, alias = "model-dir")]
    model: PathBuf,
    /// Optional saved Dual-Final checkpoint (`dual_final_inkling.safetensors`)
    #[arg(long)]
    dual_ckpt: Option<PathBuf>,
    /// Saved `small-chord-v1` checkpoint (`small_chord.safetensors`)
    #[arg(long)]
    chord_ckpt: PathBuf,
    /// Evaluation decision board JSONL (`{id, state, ask?, label, nano_probs?, is_calm?}`)
    #[arg(long)]
    board: PathBuf,
    /// Optional frozen Nano bundle directory (read-only; used when rows lack `nano_probs`)
    #[arg(long)]
    nano_bundle: Option<PathBuf>,
    /// Frozen Nano head route when scoring live (`noul` | `ns_noul` | `urgency` | `choice`)
    #[arg(long, default_value = "noul")]
    nano_use: String,
    /// Optional text file containing shared long history for the deep evaluation pass
    #[arg(long)]
    history_file: Option<PathBuf>,
    /// Synthetic shared history length in tokens when `--history-file` is omitted (default 65536)
    #[arg(long, default_value_t = 65_536)]
    history_tokens: usize,
    /// Head name inside `--chord-ckpt` to evaluate
    #[arg(long, default_value = "default")]
    head_name: String,
    /// Calm / negative class label for false-alarm-rate (FAR) accounting
    #[arg(long, default_value = "no")]
    calm_label: String,
    /// Duplicated tail exit layer count (`1` or `2`)
    #[arg(long, default_value_t = 2)]
    k_layers: usize,
    /// Optional explicit pre-serve override for middle loop passes (`>= 1`);
    /// when omitted, pins to the model's native `loop_num_passes` (e.g. `K = 3`)
    #[arg(long, alias = "loop-passes")]
    override_loop_passes: Option<usize>,
    /// Exit branch (`deterministic` | `reasoning`)
    #[arg(long, default_value = "deterministic")]
    branch: String,
    /// KV cache precision (`f32` | `q8_0` | `tq4`)
    #[arg(long, default_value = "q8_0")]
    kv_quant: String,
    /// Streaming prefix prefill chunk size in tokens
    #[arg(long, default_value_t = 512)]
    chunk_size: usize,
    /// Compute device (`auto` | `cpu` | `vk` | `metal`)
    #[arg(long, default_value = "auto")]
    device: String,
    /// Optional row limit for smoke runs
    #[arg(long)]
    limit: Option<usize>,
}

fn small_decide_eval(a: SmallDecideEvalCli) -> u8 {
    use incubator::small::chord_sit::run_small_decide_eval_cli;
    use incubator::small::config::FinalBranch;
    use incubator::small::inkling_dual::KvQuantMode;
    let run = || -> anyhow::Result<()> {
        let kv_quant = KvQuantMode::parse(&a.kv_quant)?;
        let branch = match a.branch.trim().to_ascii_lowercase().as_str() {
            "deterministic" | "d" | "2" => FinalBranch::Deterministic,
            "reasoning" | "r" | "1" => FinalBranch::Reasoning,
            other => anyhow::bail!("--branch must be deterministic or reasoning, got {other:?}"),
        };
        let rep = run_small_decide_eval_cli(
            &a.model,
            a.dual_ckpt.as_deref(),
            &a.chord_ckpt,
            &a.board,
            a.nano_bundle.as_deref(),
            &a.nano_use,
            a.history_file.as_deref(),
            a.history_tokens,
            a.k_layers,
            kv_quant,
            a.chunk_size,
            &a.device,
            a.limit,
            &a.head_name,
            &a.calm_label,
            a.override_loop_passes,
            branch,
        )?;
        println!("{}", serde_json::to_string_pretty(&rep)?);
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("small-decide-eval: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct SmallInklingDualSitCli {
    /// Path to Inkling-2 model directory (`config.json` + `*.safetensors` + optional `tokenizer.json`)
    #[arg(long)]
    model_dir: PathBuf,
    /// Optional form manifest JSON (paired with `--form`)
    #[arg(long)]
    forms_json: Option<PathBuf>,
    /// Optional form name in `--forms-json`
    #[arg(long)]
    form: Option<String>,
    /// Track R JSONL (reasoning traces -> FinalBranch::Reasoning)
    #[arg(long)]
    track_r: Option<PathBuf>,
    /// Track D JSONL (plain direct targets -> FinalBranch::Deterministic, zero penalty)
    #[arg(long)]
    track_d: Option<PathBuf>,
    /// Output directory (`dual_final_inkling.safetensors` + `dual-sit-summary.json`)
    #[arg(long)]
    out: PathBuf,
    /// Number of duplicated tail exit layers (`1` or `2`)
    #[arg(long, default_value_t = 2)]
    k_layers: usize,
    /// Native middle loop passes (`>= 1`, default 3)
    #[arg(long, default_value_t = 3)]
    loop_passes: usize,
    /// Learning rate for FinalBranch::Reasoning (`0` freezes Final 1 bit-identical to base)
    #[arg(long, default_value_t = 1e-4)]
    lr_reasoning: f64,
    /// Freeze Final 1 (`Reasoning`) bit-identical to the base checkpoint (sets `lr_reasoning = 0`,
    /// skipping Track R load, Phase-1 prefix precompute, and Phase-2 Reasoning optimizer)
    #[arg(long)]
    freeze_reasoning: bool,
    /// Learning rate for FinalBranch::Deterministic (`0` freezes Final 2 bit-identical to base)
    #[arg(long, default_value_t = 1e-4)]
    lr_deterministic: f64,
    /// AdamW weight decay
    #[arg(long, default_value_t = 0.01)]
    wd: f64,
    /// Microbatches per optimizer step
    #[arg(long, default_value_t = 4)]
    grad_accum: usize,
    /// Global L2 gradient clip norm per branch
    #[arg(long, default_value_t = 1.0)]
    max_grad_norm: f64,
    /// Linear warmup steps per branch
    #[arg(long, default_value_t = 20)]
    warmup_steps: u64,
    /// Total optimizer steps per branch (`0` = 1 pass over dataset)
    #[arg(long, default_value_t = 0)]
    total_steps: u64,
    /// Max sequence length per row
    #[arg(long, default_value_t = 2048)]
    max_seq: usize,
    /// Disable gradient checkpointing on tail blocks
    #[arg(long)]
    no_checkpoint: bool,
    /// Device: `cpu` or `vk`
    #[arg(long, default_value = "vk")]
    device: String,
    /// Persistent device arena budget in GiB
    #[arg(long, default_value_t = 28)]
    persist_gib: u64,
    /// Step device arena budget in GiB
    #[arg(long, default_value_t = 16)]
    step_gib: u64,
    /// Optional directory to spill precomputed Phase-1 prefixes to NVMe (cuts host RAM to < 4 GiB)
    #[arg(long)]
    prefix_spill_dir: Option<PathBuf>,
    /// Retain spilled Phase-1 prefix files under `--prefix-spill-dir` instead of cleaning up on exit
    #[arg(long)]
    keep_prefix_spill: bool,
}

fn small_inkling_dual_sit(a: SmallInklingDualSitCli) -> u8 {
    use incubator::small::inkling_dual::{run_small_inkling_dual_sit_cli, InklingDualSitConfig};
    let run = || -> anyhow::Result<()> {
        let lr_reasoning = if a.freeze_reasoning { 0.0 } else { a.lr_reasoning };
        if lr_reasoning == 0.0 && a.track_d.is_none() {
            anyhow::bail!("--freeze-reasoning / --lr-reasoning 0 requires --track-d");
        }
        if a.track_r.is_none() && a.track_d.is_none() {
            anyhow::bail!("at least one of --track-r or --track-d is required");
        }
        let cfg = InklingDualSitConfig {
            k_layers: a.k_layers,
            loop_passes: a.loop_passes,
            lr_reasoning,
            lr_deterministic: a.lr_deterministic,
            wd: a.wd,
            grad_accum: a.grad_accum,
            max_grad_norm: a.max_grad_norm,
            warmup_steps: a.warmup_steps,
            total_steps: a.total_steps,
            max_seq: a.max_seq,
            checkpoint: !a.no_checkpoint,
        };
        let summary = run_small_inkling_dual_sit_cli(
            &a.model_dir,
            a.forms_json.as_deref(),
            a.form.as_deref(),
            a.track_r.as_deref(),
            a.track_d.as_deref(),
            &a.out,
            &cfg,
            &a.device,
            a.persist_gib,
            a.step_gib,
            a.prefix_spill_dir.as_deref(),
            a.keep_prefix_spill,
        )?;
        println!("{}", serde_json::to_string_pretty(&summary)?);
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("small-inkling-dual-sit: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct SmallInklingTeacherCacheCli {
    /// Path to same-vocab Inkling-2 teacher directory (`config.json` + safetensors + `tokenizer.json`)
    #[arg(long)]
    teacher_dir: PathBuf,
    /// Audited JSONL corpus (`{prompt, reference_solution|response}` or `{ids, lo}`)
    #[arg(long)]
    corpus: PathBuf,
    /// Output JSONL teacher log-prob cache path (written atomically)
    #[arg(long)]
    out: PathBuf,
    /// Inkling chat effort level (`low` | `medium` | `high` | numeric)
    #[arg(long, default_value = "medium")]
    effort: String,
    /// Max sequence length per row (overlong prompts skipped cleanly)
    #[arg(long, default_value_t = 2048)]
    max_seq: usize,
    /// Optional sparse top-K teacher log-probs per target position (`0` = exact target log-probs only)
    #[arg(long, default_value_t = 0)]
    top_k: usize,
    /// Keep experts in F32 instead of packing block-32 MXFP4
    #[arg(long)]
    no_mxfp4: bool,
    /// Device: `vk` (default) or `cpu`
    #[arg(long, default_value = "vk")]
    device: String,
    /// Persistent device arena budget in GiB
    #[arg(long, default_value_t = 28)]
    persist_gib: u64,
    /// Step device arena budget in GiB
    #[arg(long, default_value_t = 12)]
    step_gib: u64,
}

fn small_inkling_teacher_cache(a: SmallInklingTeacherCacheCli) -> u8 {
    use incubator::small::inkling_heal::run_small_inkling_teacher_cache_cli;
    match run_small_inkling_teacher_cache_cli(
        &a.teacher_dir,
        &a.corpus,
        &a.out,
        &a.effort,
        a.max_seq,
        a.top_k,
        !a.no_mxfp4,
        &a.device,
        a.persist_gib,
        a.step_gib,
    ) {
        Ok(summary) => {
            println!("{}", serde_json::to_string_pretty(&summary).unwrap_or_default());
            0
        }
        Err(e) => {
            eprintln!("small-inkling-teacher-cache: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct SmallInklingHealSitCli {
    /// Path to adapted Inkling-2 student directory (e.g. `10b_b` REAP-48)
    #[arg(long)]
    model_dir: PathBuf,
    /// Teacher log-prob cache JSONL produced by `small-inkling-teacher-cache`
    #[arg(long)]
    teacher_cache: PathBuf,
    /// Optional held-out evaluation board JSONL
    #[arg(long)]
    eval_board: Option<PathBuf>,
    /// Output directory (`heal_adapter.safetensors` + `heal-summary.json`)
    #[arg(long)]
    out: PathBuf,
    /// Inkling chat effort level for `--eval-board`
    #[arg(long, default_value = "medium")]
    effort: String,
    /// Attention LoRA rank (`16..32` recommended)
    #[arg(long, default_value_t = 16)]
    rank: usize,
    /// Attention LoRA alpha
    #[arg(long, default_value_t = 32.0)]
    alpha: f64,
    /// Comma-separated attention projections (`q,k,v,o`; empty disables LoRA)
    #[arg(long, default_value = "q,k,v,o")]
    projs: String,
    /// Freeze router weights (`d_router`) instead of calibrating them
    #[arg(long)]
    no_router: bool,
    /// Freeze router score-correction bias instead of aux-loss-free balancing
    #[arg(long)]
    no_router_bias: bool,
    /// Unlock native recurrent loop-controller deltas (`msg_query`, `forget`, `gain` across `loop_start..loop_end`)
    #[arg(long)]
    train_loop_ctrl: bool,
    /// Peak AdamW learning rate for native loop-controller deltas
    #[arg(long, default_value_t = 2e-4)]
    lr_loop_ctrl: f64,
    /// Grouped Expert FFN LoRA rank (`0` disables expert LoRA; `8` or `16` recommended for Stage 1b)
    #[arg(long, default_value_t = 0)]
    expert_rank: usize,
    /// Grouped Expert FFN LoRA alpha
    #[arg(long, default_value_t = 16.0)]
    expert_alpha: f64,
    /// Peak AdamW learning rate for grouped Expert FFN LoRA
    #[arg(long, default_value_t = 1e-4)]
    lr_expert_lora: f64,
    /// Peak AdamW learning rate for attention LoRA
    #[arg(long, default_value_t = 1e-4)]
    lr_lora: f64,
    /// Peak AdamW learning rate for router calibration (`d_router`)
    #[arg(long, default_value_t = 5e-4)]
    lr_router: f64,
    /// Aux-loss-free load-balancing update rate for router `score_correction_bias`
    #[arg(long, default_value_t = 1e-3)]
    bias_lr: f64,
    /// AdamW weight decay
    #[arg(long, default_value_t = 0.01)]
    wd: f64,
    /// Next-token cross-entropy loss weight
    #[arg(long, default_value_t = 0.5)]
    ce_weight: f64,
    /// Clamped-at-zero same-vocab teacher OPD weight
    #[arg(long, default_value_t = 0.5)]
    opd_weight: f64,
    /// Sparse top-K teacher forward-KL weight (requires `--top-k > 0` in teacher cache)
    #[arg(long, default_value_t = 0.0)]
    kl_weight: f64,
    /// Max clip on positive same-vocab OPD advantage (`teacher_lp - student_lp`)
    #[arg(long, default_value_t = 4.0)]
    opd_adv_clip: f64,
    /// Microbatches per optimizer step
    #[arg(long, default_value_t = 4)]
    grad_accum: usize,
    /// Global L2 gradient clip norm per parameter group
    #[arg(long, default_value_t = 1.0)]
    max_grad_norm: f64,
    /// Linear warmup steps
    #[arg(long, default_value_t = 20)]
    warmup_steps: u64,
    /// Total optimizer steps (`0` = 1 pass over teacher cache)
    #[arg(long, default_value_t = 0)]
    total_steps: u64,
    /// Max sequence length per row (overlong prompts skipped cleanly)
    #[arg(long, default_value_t = 2048)]
    max_seq: usize,
    /// Evaluate `--eval-board` every N optimizer steps (`0` = start & end only)
    #[arg(long, default_value_t = 0)]
    eval_every: u64,
    /// RNG seed for LoRA A initialization
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Disable per-visit gradient checkpointing
    #[arg(long)]
    no_checkpoint: bool,
    /// Keep experts in F32 instead of packing block-32 MXFP4
    #[arg(long)]
    no_mxfp4: bool,
    /// Device: `vk` (default) or `cpu`
    #[arg(long, default_value = "vk")]
    device: String,
    /// Persistent device arena budget in GiB
    #[arg(long, default_value_t = 24)]
    persist_gib: u64,
    /// Step device arena budget in GiB
    #[arg(long, default_value_t = 16)]
    step_gib: u64,
}

fn small_inkling_heal_sit(a: SmallInklingHealSitCli) -> u8 {
    use incubator::small::inkling_heal::{run_small_inkling_heal_sit_cli, InklingHealConfig};
    let projs: Vec<String> = a
        .projs
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let cfg = InklingHealConfig {
        rank: a.rank,
        alpha: a.alpha,
        projs,
        train_router: !a.no_router,
        train_router_bias: !a.no_router_bias,
        train_loop_ctrl: a.train_loop_ctrl,
        lr_loop_ctrl: a.lr_loop_ctrl,
        expert_rank: a.expert_rank,
        expert_alpha: a.expert_alpha,
        lr_expert_lora: a.lr_expert_lora,
        lr_lora: a.lr_lora,
        lr_router: a.lr_router,
        bias_lr: a.bias_lr,
        wd: a.wd,
        ce_weight: a.ce_weight,
        opd_weight: a.opd_weight,
        kl_weight: a.kl_weight,
        opd_adv_clip: a.opd_adv_clip,
        grad_accum: a.grad_accum,
        max_grad_norm: a.max_grad_norm,
        warmup_steps: a.warmup_steps,
        total_steps: a.total_steps,
        max_seq: a.max_seq,
        checkpoint: !a.no_checkpoint,
        eval_every: a.eval_every,
        seed: a.seed,
    };
    match run_small_inkling_heal_sit_cli(
        &a.model_dir,
        &a.teacher_cache,
        a.eval_board.as_deref(),
        &a.out,
        &a.effort,
        !a.no_mxfp4,
        &cfg,
        &a.device,
        a.persist_gib,
        a.step_gib,
    ) {
        Ok(summary) => {
            println!("{}", serde_json::to_string_pretty(&summary).unwrap_or_default());
            0
        }
        Err(e) => {
            eprintln!("small-inkling-heal-sit: FAILED: {e}");
            1
        }
    }
}

#[derive(clap::Args)]
struct SmallInklingMergeHealCli {
    /// Source adapted Inkling-2 checkpoint directory
    #[arg(long)]
    src_dir: PathBuf,
    /// Trained `heal_adapter.safetensors` produced by `small-inkling-heal-sit`
    #[arg(long)]
    adapter: PathBuf,
    /// Fresh output directory for the healed standalone Inkling-2 checkpoint (must differ from `--src-dir`)
    #[arg(long)]
    out: PathBuf,
    /// Storage dtype for merged attention projections: `f32` (default, restored F32 on load) or `bf16`
    #[arg(long, default_value = "f32")]
    attn_dtype: String,
}

fn small_inkling_merge_heal(a: SmallInklingMergeHealCli) -> u8 {
    use incubator::small::inkling_heal::run_small_inkling_merge_heal_cli;
    match run_small_inkling_merge_heal_cli(&a.src_dir, &a.adapter, &a.out, &a.attn_dtype) {
        Ok(rep) => {
            println!("{}", serde_json::to_string_pretty(&rep).unwrap_or_default());
            0
        }
        Err(e) => {
            eprintln!("small-inkling-merge-heal: FAILED: {e}");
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
    #[arg(long, default_value_t = 33_554_432)]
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
struct FoldNanoLoraCli {
    /// Source Nano bundle directory (either already merged with `lora_choice.*` or base bundle paired with `--adapter`)
    #[arg(long)]
    bundle: PathBuf,
    /// Optional separate LoRA adapter safetensors file (if not already merged into `--bundle`)
    #[arg(long)]
    adapter: Option<PathBuf>,
    /// Output directory for the folded Nano bundle (zero `lora_choice` overhead at serving time)
    #[arg(long)]
    out_bundle: PathBuf,
}

fn fold_nano_lora(a: FoldNanoLoraCli) -> u8 {
    match incubator::nano::gemma4::fold_gemma4_choice_lora(&a.bundle, a.adapter.as_deref(), &a.out_bundle) {
        Ok(summary) => {
            println!("{}", serde_json::to_string_pretty(&summary).unwrap_or_default());
            0
        }
        Err(e) => {
            eprintln!("fold-nano-lora: FAILED: {e}");
            1
        }
    }
}

#[derive(Args)]
struct ServeSmallCli {
    /// Directory containing declarative Harmony JSON charts (decide-switch.json, waking.graph.json, loop_dance.graph.json, ...)
    #[arg(long, alias = "graphs")]
    graph_pack: PathBuf,
    /// Served model identifier reported by GET /health and POST /v1/chat/completions
    #[arg(long, default_value = "small-harmony-v1")]
    model: String,
    /// Served form label reported by GET /health (`small` | `chord`)
    #[arg(long, default_value = "chord")]
    form: String,
    /// Bind host address
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Bind TCP port
    #[arg(long, default_value_t = 8096)]
    port: u16,
    /// Compute device backend (`auto` | `vk` | `metal` | `cpu`)
    #[arg(long, default_value = "auto")]
    device: String,
    /// Explicit Vulkan physical device index (optional; overrides INCUBATOR_VK_DEVICE)
    #[arg(long)]
    vk_device: Option<usize>,
    /// Optional embedded Nano safetensors bundle directory (mounts live `EmbeddedNanoBackend` when supplied)
    #[arg(long)]
    nano_bundle: Option<PathBuf>,
    /// Optional Small generative model directory (`config.json` + `*.safetensors` + `tokenizer.json`)
    #[arg(long)]
    small_model: Option<PathBuf>,
    /// Optional saved Dual-Final checkpoint (`dual_final_inkling.safetensors`) paired with `--small-model`
    #[arg(long)]
    dual_ckpt: Option<PathBuf>,
    /// Optional saved Stage-3 `small-chord-v1` safetensors checkpoint (`SmallChord` gate + deep-decision heads)
    #[arg(long)]
    chord_ckpt: Option<PathBuf>,
    /// Small model architecture (`auto` | `inkling2`; auto-detects from `config.json`)
    #[arg(long, default_value = "auto")]
    arch: String,
    /// Number of duplicated tail exit layers (`1` or `2`) for `--small-model`
    #[arg(long, default_value_t = 2)]
    k_layers: usize,
    /// KV cache precision for `--small-model` (`f32` | `q8_0` | `tq4`)
    #[arg(long, default_value = "q8_0")]
    kv_quant: String,
    /// Default max generated tokens when omitted in `/v1/chat/completions`
    #[arg(long, default_value_t = 512)]
    default_max_tokens: usize,
    /// Optional explicit pre-serve override for `--small-model` middle loop passes (`>= 1`);
    /// when omitted, pins to the model's native `loop_num_passes` (e.g. `K = 3`) across both branches
    #[arg(long)]
    override_loop_passes: Option<usize>,
    /// Skip loading the optional DeBERTa NLI encoder (`ns_enc`) inside the embedded Nano bundle
    #[arg(long)]
    no_ns_organ: bool,
    /// Pre-serve loop pass count (`1..=6`) for looped embedded Nano bundles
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

fn serve_small(a: ServeSmallCli) -> u8 {
    use std::sync::Arc;
    use incubator::nano::infer::engine::EngineOptions;
    use incubator::nano::infer::serve::{DeviceChoice, ServeConfig};
    use incubator::small::chord::{ChordGateConfig, SmallChord};
    use incubator::small::graph::ChartPack;
    use incubator::small::inkling_dual::KvQuantMode;
    use incubator::small::inkling_eval::{
        build_inkling_generator_for_serve, ensure_kv_decode_device, StandaloneInklingBackend,
    };
    use incubator::small::nano_bridge::{run_serve_small_with_nano_and_gen, SmallGenerator};
    use incubator::small::serve::{run_serve_small, PackOnlySmallBackend};

    let run = || -> anyhow::Result<()> {
        let device = DeviceChoice::parse(&a.device)?;
        if a.form != "small" && a.form != "chord" {
            anyhow::bail!("serve-small: --form must be 'small' or 'chord', got {:?}", a.form);
        }
        if a.dual_ckpt.is_some() && a.small_model.is_none() {
            anyhow::bail!("serve-small: --dual-ckpt requires --small-model");
        }
        if a.override_loop_passes.is_some() && a.small_model.is_none() {
            anyhow::bail!("serve-small: --override-loop-passes requires --small-model");
        }
        if a.override_loop_passes == Some(0) {
            anyhow::bail!("serve-small: --override-loop-passes must be >= 1");
        }
        let kv_quant = KvQuantMode::parse(&a.kv_quant)?;
        let pack = ChartPack::load_dir(&a.graph_pack)?;
        let mut chord = match &a.chord_ckpt {
            Some(p) => SmallChord::load_safetensors(p)?,
            None => SmallChord::zero_init(ChordGateConfig::default(), 16, &[])?,
        };
        let mut cfg = ServeConfig {
            host: a.host,
            port: a.port,
            device_label: a.device,
            max_body_bytes: a.max_body_bytes,
            max_queue: a.max_queue,
            timeout_ms: a.timeout_ms,
        };

        let small_gen = match &a.small_model {
            Some(mdir) => {
                if !mdir.is_dir() {
                    anyhow::bail!(
                        "serve-small: --small-model {} is not an existing directory",
                        mdir.display()
                    );
                }
                let gen = build_inkling_generator_for_serve(
                    mdir,
                    &a.arch,
                    a.dual_ckpt.as_deref(),
                    a.k_layers,
                    kv_quant,
                    a.default_max_tokens,
                    a.override_loop_passes,
                )?;
                chord.mode_router.fixed_loop_passes = Some(gen.effective_loop_passes());
                Some(gen)
            }
            None => None,
        };

        if let Some(nano_dir) = &a.nano_bundle {
            if !nano_dir.is_dir() {
                anyhow::bail!(
                    "serve-small: --nano-bundle {} is not an existing directory",
                    nano_dir.display()
                );
            }
            let mut opts = EngineOptions::default();
            opts.load_ns_organ = !a.no_ns_organ;
            opts.loop_passes = a.loop_passes;
            let gen_trait = small_gen.map(|g| g as Arc<dyn SmallGenerator>);
            return run_serve_small_with_nano_and_gen(
                pack,
                chord,
                nano_dir,
                device,
                a.vk_device,
                opts,
                Some(a.model),
                a.form,
                gen_trait,
                cfg,
            );
        }

        if let Some(gen) = small_gen {
            let dev = ensure_kv_decode_device("serve-small", &cfg.device_label)?;
            let form = if a.form == "chord" { "small".to_string() } else { a.form };
            cfg.device_label = dev.to_string();
            let backend = Arc::new(
                StandaloneInklingBackend::new(a.model, form, dev, gen)
                    .with_decide_heads(chord.decide_heads.clone()),
            );
            return run_serve_small(pack, chord, backend, cfg);
        }

        let backend = Arc::new(PackOnlySmallBackend::new(a.model, a.form, false));
        run_serve_small(pack, chord, backend, cfg)
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("serve-small: FAILED: {e}");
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

#[derive(Args)]
struct NanoChoiceSitCli {
    /// Nano safetensors bundle directory (`config.json`, `model.safetensors`, `tokenizers/trunk/`)
    #[arg(long)]
    bundle: PathBuf,
    /// Training multi-choice JSONL (`state`, `ask`, `options`, `label`, optional `contrast_group`)
    #[arg(long)]
    train: PathBuf,
    /// Held-out validation multi-choice JSONL (for `val_acc`, `val_pair_acc`, `val_brier_mc`, `val_decision_score_mc`)
    #[arg(long)]
    val: Option<PathBuf>,
    /// Optional held-out calibration JSONL for post-sit scalar `log_tau` temperature fitting
    #[arg(long)]
    val_cal: Option<PathBuf>,
    /// Output `.safetensors` path (saved atomically with `0o600` permissions + companion `.sheet.json`)
    #[arg(long)]
    out: PathBuf,
    /// Optional base `model.safetensors` to merge `choice_v2` (+ `lora_choice`) into without touching other tensors
    #[arg(long)]
    merge_into: Option<PathBuf>,
    /// Output path for merged `model.safetensors` (requires `--merge-into`)
    #[arg(long)]
    merged_out: Option<PathBuf>,
    /// Device: `vk`, `metal`, or `cpu`
    #[arg(long, default_value = "vk")]
    device: String,
    /// Vulkan persistent VRAM budget in GiB (`--device vk` only)
    #[arg(long, default_value_t = 8)]
    persist_gib: u64,
    /// Vulkan per-step VRAM budget in GiB (`--device vk` only)
    #[arg(long, default_value_t = 6)]
    step_gib: u64,
    /// Choice head architecture: `span` (`choice_v2` MLP/bilinear) or `lm` (tied `lm_head` letter-logit `A..Z`)
    #[arg(long, default_value = "span")]
    head_mode: String,
    /// Hidden width of the 2-layer `choice_v2` MLP
    #[arg(long, default_value_t = 256)]
    hidden_mlp: usize,
    /// Bilinear query-key pointer width `d_qk` for single-pass `4*h` head (`0` disables bilinear -> `3*h`)
    #[arg(long, default_value_t = 256)]
    qk_dim: usize,
    /// Disable `lora_choice` adapter training (train `choice_v2` MLP head only)
    #[arg(long)]
    no_lora: bool,
    /// LoRA rank `r` for `lora_choice` (`alpha = 2 * r`, default 16 -> alpha 32)
    #[arg(long, default_value_t = 16)]
    lora_r: usize,
    /// LoRA layer/module scope: `upper-attn`, `upper-mlp`, `full-kv`, `all-attn`, or `all-mlp`
    #[arg(long, default_value = "upper-attn")]
    lora_scope: String,
    /// Disable joint all-options shared prefix (revert to isolated per-option framing)
    #[arg(long)]
    no_joint_options: bool,
    /// Disable single-pass span-pointer mode (revert to multi-pass per-option `CHOOSE: {k}` forwards)
    #[arg(long)]
    no_single_pass: bool,
    /// Training epochs
    #[arg(long, default_value_t = 4)]
    epochs: usize,
    /// Learning rate for `choice_v2` MLP head
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,
    /// Learning rate for `lora_choice` adapter
    #[arg(long, default_value_t = 1e-4)]
    lr_lora: f64,
    /// AdamW decoupled weight decay
    #[arg(long, default_value_t = 0.01)]
    wd: f64,
    /// Brier calibration loss weight (`CE + w_brier * Brier_mc`)
    #[arg(long, default_value_t = 1.0)]
    w_brier: f64,
    /// Linear warmup steps (1-based cosine schedule)
    #[arg(long, default_value_t = 20)]
    warmup_steps: usize,
    /// Global L2 gradient-norm clip
    #[arg(long, default_value_t = 1.0)]
    max_grad_norm: f64,
    /// Questions accumulated per optimizer step
    #[arg(long, default_value_t = 8)]
    accumulate: usize,
    /// Co-locate minimal-edit `contrast_group` pairs inside the same `accumulate` optimizer step
    #[arg(long)]
    pair_batch: bool,
    /// Maximum token length per option (longer rows skipped with count logged)
    #[arg(long, default_value_t = 1024)]
    max_seq: usize,
    /// Activation checkpoint threshold in tokens for upper trunk blocks
    #[arg(long, default_value_t = 256)]
    ckpt_t: usize,
    /// Deterministic RNG seed
    #[arg(long, default_value_t = 42)]
    seed: i64,
    /// Checkpoint pick rule: `decision-score`, `acc`, or `last`
    #[arg(long, default_value = "decision-score")]
    pick: String,
    /// Log progress every N training rows (0 disables)
    #[arg(long, default_value_t = 100)]
    progress_every: usize,
    /// Optional explicit initial `log_tau` for `--head-mode lm` (overrides Step-0 calibration init)
    #[arg(long, allow_hyphen_values = true)]
    init_log_tau: Option<f64>,
    /// Mid-epoch validation & atomic best-checkpoint interval in training rows (0 = end-of-epoch only)
    #[arg(long, default_value_t = 0)]
    eval_every: usize,
}

fn nano_choice_sit(a: NanoChoiceSitCli) -> u8 {
    use incubator::nano::choice_body::{
        encode_choice_rows_lm, encode_choice_rows_span, encode_choice_rows_with_mode,
        merge_choice_v2_into_model_safetensors, read_choice_jsonl, save_choice_sat_atomic,
        sit_choice, validate_choice_output_paths, ChoiceHeadMode, ChoicePick, ChoiceSitConfig,
    };
    use incubator::nano::infer::bundle::NanoBundle;
    use incubator::nano::lora::LoraScope;
    use incubator::small::sit::preflight_memory_guard;

    let run = || -> anyhow::Result<()> {
        if a.merge_into.is_some() != a.merged_out.is_some() {
            anyhow::bail!("--merge-into and --merged-out must be supplied together");
        }
        validate_choice_output_paths(
            &a.bundle,
            &a.out,
            a.merge_into.as_deref(),
            a.merged_out.as_deref(),
        )?;
        let pick = ChoicePick::parse(&a.pick)?;
        let head_mode = ChoiceHeadMode::parse(&a.head_mode)?;
        let lora_scope = LoraScope::parse(&a.lora_scope)?;
        let joint_options = !a.no_joint_options;
        let single_pass = head_mode == ChoiceHeadMode::Lm || (joint_options && !a.no_single_pass);
        let cfg = ChoiceSitConfig {
            head_mode,
            hidden_mlp: a.hidden_mlp,
            qk_dim: a.qk_dim,
            train_lora: !a.no_lora,
            lora_r: a.lora_r,
            lora_scope,
            joint_options,
            single_pass,
            epochs: a.epochs,
            lr_head: a.lr,
            lr_lora: a.lr_lora,
            wd: a.wd,
            w_brier: a.w_brier,
            warmup_steps: a.warmup_steps,
            max_grad_norm: a.max_grad_norm,
            accumulate: a.accumulate,
            pair_batch: a.pair_batch,
            max_seq: a.max_seq,
            ckpt_t: a.ckpt_t,
            seed: a.seed,
            pick,
            progress_every: a.progress_every,
            init_log_tau: a.init_log_tau,
            eval_every: a.eval_every,
            ckpt_out: (a.eval_every > 0).then(|| a.out.clone()),
            ckpt_merge_into: (a.eval_every > 0).then(|| a.merge_into.clone()).flatten(),
            ckpt_merged_out: (a.eval_every > 0).then(|| a.merged_out.clone()).flatten(),
        };
        cfg.validate()?;

        let is_vk = a.device == "vk";
        if is_vk && (a.persist_gib == 0 || a.step_gib == 0) {
            anyhow::bail!("--persist-gib and --step-gib must both be >= 1 for --device vk");
        }
        let pre = preflight_memory_guard("nano-choice-sit", a.persist_gib, a.step_gib, is_vk, 2.0)?;
        eprintln!("nano-choice-sit preflight OK: {}", serde_json::to_string(&pre).unwrap());

        let bundle = NanoBundle::open_with_options(&a.bundle, false)?;
        let encode_rows = |raw: &[incubator::nano::choice_body::ChoiceRow]| {
            if cfg.head_mode == ChoiceHeadMode::Lm {
                encode_choice_rows_lm(&bundle, raw, a.max_seq)
            } else if cfg.single_pass {
                encode_choice_rows_span(&bundle, raw, a.max_seq)
            } else {
                encode_choice_rows_with_mode(&bundle, raw, a.max_seq, cfg.joint_options)
            }
        };
        let (train_enc, skip_tr) = if cfg.epochs == 0 && !a.train.exists() {
            (Vec::new(), 0)
        } else {
            let train_raw = read_choice_jsonl(&a.train)?;
            let (e, s) = encode_rows(&train_raw)?;
            if cfg.epochs > 0 && e.is_empty() {
                anyhow::bail!(
                    "--train {} yielded 0 usable rows after max_seq={} (skipped {s})",
                    a.train.display(),
                    a.max_seq
                );
            }
            (e, s)
        };
        let (val_enc, skip_va) = match &a.val {
            Some(p) => {
                let raw = read_choice_jsonl(p)?;
                let (e, s) = encode_rows(&raw)?;
                if e.is_empty() {
                    anyhow::bail!(
                        "--val {} yielded 0 usable rows after max_seq={} (skipped {s})",
                        p.display(),
                        a.max_seq
                    );
                }
                (e, s)
            }
            None => (Vec::new(), 0),
        };
        let (cal_enc, skip_cal) = match &a.val_cal {
            Some(p) => {
                let raw = read_choice_jsonl(p)?;
                let (e, s) = encode_rows(&raw)?;
                if e.is_empty() {
                    anyhow::bail!(
                        "--val-cal {} yielded 0 usable rows after max_seq={} (skipped {s})",
                        p.display(),
                        a.max_seq
                    );
                }
                (Some(e), s)
            }
            None => (None, 0),
        };
        eprintln!(
            "nano-choice-sit: mode {} · train {} (skipped {skip_tr}) · val {} (skipped {skip_va}) · val_cal {} (skipped {skip_cal}) · device {}",
            if cfg.head_mode == ChoiceHeadMode::Lm {
                "choice-lm"
            } else if cfg.single_pass {
                "single-pass-span"
            } else if cfg.joint_options {
                "joint-multipass"
            } else {
                "isolated"
            },
            train_enc.len(),
            val_enc.len(),
            cal_enc.as_ref().map_or(0, Vec::len),
            a.device
        );

        let mut log = |s: &str| eprintln!("{s}");
        let sat = match a.device.as_str() {
            "cpu" => sit_choice(
                incubator::cpu::CpuDevice::<f32>::new(),
                &bundle,
                &train_enc,
                &val_enc,
                cal_enc.as_deref(),
                &cfg,
                &mut log,
            )?,
            "vk" => {
                let persist_bytes = a
                    .persist_gib
                    .checked_shl(30)
                    .ok_or_else(|| anyhow::anyhow!("--persist-gib {} overflows u64 bytes", a.persist_gib))?;
                let step_bytes = a
                    .step_gib
                    .checked_shl(30)
                    .ok_or_else(|| anyhow::anyhow!("--step-gib {} overflows u64 bytes", a.step_gib))?;
                let dev = vk::devtape::VkDevice::open_with(
                    persist_bytes,
                    step_bytes,
                    vk::devtape::DeviceLifts::ALL_ON,
                )
                .map_err(|e| anyhow::anyhow!("vk: {e}"))?;
                sit_choice(dev, &bundle, &train_enc, &val_enc, cal_enc.as_deref(), &cfg, &mut log)?
            }
            #[cfg(target_os = "macos")]
            "metal" => {
                let dev = incubator::metal::MetalDevice::new()
                    .map_err(|e| anyhow::anyhow!("metal: {e}"))?;
                sit_choice(dev, &bundle, &train_enc, &val_enc, cal_enc.as_deref(), &cfg, &mut log)?
            }
            d => anyhow::bail!("device {d:?}: expected vk, metal (macOS), or cpu"),
        };

        let sheet_path = save_choice_sat_atomic(&a.out, &sat)?;
        eprintln!(
            "nano-choice-sit: wrote {} ({} tensors) and {}",
            a.out.display(),
            sat.entries.len(),
            sheet_path.display()
        );
        if let (Some(base_m), Some(out_m)) = (&a.merge_into, &a.merged_out) {
            let n = merge_choice_v2_into_model_safetensors(base_m, &sat, out_m)?;
            eprintln!("nano-choice-sit: merged {n} tensors into {}", out_m.display());
        }
        println!("{}", serde_json::to_string_pretty(&sat.sheet).unwrap());
        Ok(())
    };

    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("nano-choice-sit: FAILED: {e:#}");
            1
        }
    }
}

#[derive(Args)]
struct ContractCheckCli {
    /// Path to `sit.lock` JSON file
    #[arg(long)]
    sit_lock: PathBuf,
    /// Optional path to `episode.jsonl` (or JSON array) of EpisodeRecord entries
    #[arg(long)]
    episodes: Option<PathBuf>,
    /// Optional path to `verdict.jsonl` (or JSON array) of OutcomeVerdict entries
    #[arg(long)]
    verdicts: Option<PathBuf>,
    /// Optional path to retrieval snippets (JSON array of strings, JSONL of strings/{"text":...}, or plain lines)
    #[arg(long)]
    retrieval: Option<PathBuf>,
    /// Optional path to previous `sit.lock` JSON file to enforce resume immutability
    #[arg(long)]
    resume_from: Option<PathBuf>,
}

fn read_json_or_jsonl<T: serde::de::DeserializeOwned>(path: &std::path::Path) -> Result<Vec<T>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') {
        return serde_json::from_str(trimmed).map_err(|e| format!("{}: {e}", path.display()));
    }
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        let item: T = serde_json::from_str(s)
            .map_err(|e| format!("{}:{}: {e}", path.display(), idx + 1))?;
        out.push(item);
    }
    Ok(out)
}

fn read_retrieval_texts(path: &std::path::Path) -> Result<Vec<String>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') {
        let vals: Vec<serde_json::Value> =
            serde_json::from_str(trimmed).map_err(|e| format!("{}: {e}", path.display()))?;
        return Ok(vals
            .into_iter()
            .map(|v| match v {
                serde_json::Value::String(s) => s,
                serde_json::Value::Object(ref m) => m
                    .get("text")
                    .and_then(|t| t.as_str().map(|s| s.to_string()))
                    .unwrap_or_else(|| v.to_string()),
                other => other.to_string(),
            })
            .collect());
    }
    let mut out = Vec::new();
    for line in raw.lines() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(s) {
            match v {
                serde_json::Value::String(t) => out.push(t),
                serde_json::Value::Object(mut m) => {
                    if let Some(t) = m.remove("text").and_then(|x| x.as_str().map(|s| s.to_string())) {
                        out.push(t);
                    } else {
                        out.push(s.to_string());
                    }
                }
                _ => out.push(s.to_string()),
            }
        } else {
            out.push(s.to_string());
        }
    }
    Ok(out)
}

fn contract_check(a: ContractCheckCli) -> u8 {
    use incubator::contract::{
        gate_admission, gate_resume_match, CapabilityMassReport, ContractCheckReport,
        EpisodeRecord, OutcomeVerdict, SitLock,
    };

    let run = || -> Result<ContractCheckReport, String> {
        let sit_raw = std::fs::read_to_string(&a.sit_lock)
            .map_err(|e| format!("{}: {e}", a.sit_lock.display()))?;
        let sit: SitLock = serde_json::from_str(&sit_raw)
            .map_err(|e| format!("{}: {e}", a.sit_lock.display()))?;

        let episodes: Vec<EpisodeRecord> = match &a.episodes {
            Some(p) => read_json_or_jsonl(p)?,
            None => Vec::new(),
        };
        let verdicts: Vec<OutcomeVerdict> = match &a.verdicts {
            Some(p) => read_json_or_jsonl(p)?,
            None => Vec::new(),
        };
        let retrieval: Vec<String> = match &a.retrieval {
            Some(p) => read_retrieval_texts(p)?,
            None => Vec::new(),
        };

        let admission_violations = match gate_admission(&sit, &episodes, &verdicts, &retrieval) {
            Ok(()) => Vec::new(),
            Err(v) => v,
        };

        let resume_violations = match &a.resume_from {
            Some(prev_path) => {
                let prev_raw = std::fs::read_to_string(prev_path)
                    .map_err(|e| format!("{}: {e}", prev_path.display()))?;
                let prev: SitLock = serde_json::from_str(&prev_raw)
                    .map_err(|e| format!("{}: {e}", prev_path.display()))?;
                match gate_resume_match(&prev, &sit) {
                    Ok(()) => Vec::new(),
                    Err(v) => v,
                }
            }
            None => Vec::new(),
        };

        let mass_report = if !verdicts.is_empty() {
            Some(CapabilityMassReport::compute(&episodes, &verdicts))
        } else {
            None
        };

        let ok = admission_violations.is_empty() && resume_violations.is_empty();
        Ok(ContractCheckReport {
            ok,
            sit_id: sit.sit_id,
            release: sit.release,
            admission_violations,
            resume_violations,
            mass_report,
        })
    };

    match run() {
        Ok(report) => match serde_json::to_string_pretty(&report) {
            Ok(json) => {
                println!("{json}");
                if report.ok { 0 } else { 1 }
            }
            Err(e) => {
                println!(
                    "{}",
                    serde_json::json!({"ok": false, "verb": "contract-check", "error": format!("serialize report: {e}")})
                );
                1
            }
        },
        Err(e) => {
            println!(
                "{}",
                serde_json::json!({"ok": false, "verb": "contract-check", "error": e})
            );
            1
        }
    }
}

#[derive(clap::Args)]
struct SolospecSitCli {
    /// Run a self-contained synthetic looped Inkling-2 smoke sit (no external weights needed)
    #[arg(long)]
    synthetic_smoke: bool,
    /// Model directory holding proven safetensors + config.json (required unless --synthetic-smoke)
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Weight manifest JSON (required with --model-dir)
    #[arg(long)]
    forms_json: Option<PathBuf>,
    /// Manifest form name (required with --model-dir)
    #[arg(long)]
    form: Option<String>,
    /// Comma-separated token IDs for training sequence (used with --model-dir)
    #[arg(long)]
    token_ids: Option<String>,
    /// Target attention projections (`solospec`, `attn`, or comma list of `q,k,v,o,r,gate,sink`)
    #[arg(long, default_value = "solospec")]
    targets: String,
    /// Optional layer filter (e.g. `6-17`, empty = all layers)
    #[arg(long, default_value = "")]
    layers: String,
    /// Training LoRA rank `r_train`
    #[arg(long, default_value_t = 16)]
    rank: usize,
    /// Optional deployment rank `r_deploy <= r_train` via exact QR-SVD compression
    #[arg(long)]
    deploy_rank: Option<usize>,
    /// LoRA alpha
    #[arg(long, default_value_t = 32)]
    alpha: u32,
    /// Speculative draft block size `B`
    #[arg(long, default_value_t = 8)]
    block_size: usize,
    /// Loss objective: `tv-ce` or `el-ce`
    #[arg(long, default_value = "tv-ce")]
    loss: String,
    /// TV / EL loss weight (default 2.7)
    #[arg(long, default_value_t = incubator::loss::DEFAULT_LAMBDA_TV)]
    lambda_tv: f64,
    /// Cross-entropy loss weight (default 0.3)
    #[arg(long, default_value_t = incubator::loss::DEFAULT_LAMBDA_CE)]
    lambda_ce: f64,
    /// Positional discount `gamma` (0.0 or 0.043)
    #[arg(long, default_value_t = 0.0)]
    gamma: f64,
    /// Negative-distance relative bias mode inside bidirectional draft block: `zero` or `abs-dist`
    #[arg(long, default_value = "zero")]
    rel_bias_neg: String,
    /// Optional block-shared Top-Ke MoE expert pool cap
    #[arg(long)]
    moe_top_ke: Option<usize>,
    /// Early-position MoE expert reserve `delta_e`
    #[arg(long, default_value_t = incubator::inkling2::solospec::DEFAULT_MOE_EARLY_RESERVE)]
    moe_early_reserve: usize,
    /// MoE damped renormalization factor `eta` in `[0, 1]`
    #[arg(long, default_value_t = incubator::inkling2::solospec::DEFAULT_MOE_RENORM_ETA)]
    moe_renorm_eta: f64,
    /// Verifier top-K prediction carry size (0 disables carry)
    #[arg(long, default_value_t = 16)]
    carry_top_k: usize,
    /// Mask token id used for unfilled draft tail slots
    #[arg(long, default_value_t = 0)]
    mask_token_id: u32,
    /// Number of AdamW optimization steps
    #[arg(long, default_value_t = 5)]
    steps: usize,
    /// Learning rate
    #[arg(long, default_value_t = 1e-3)]
    lr: f64,
    /// Deterministic RNG seed
    #[arg(long, default_value_t = 20261214)]
    seed: u64,
    /// PEFT naming convention: `tml` or `hf`
    #[arg(long, default_value = "tml")]
    peft_naming: String,
    /// Output PEFT directory (writes adapter_model.safetensors, adapter_config.json, solospec_config.json)
    #[arg(long)]
    out_peft: Option<PathBuf>,
    /// Output Annul GGUF LoRA sidecar (`blk.<l>.attn_{q,k,v,output,rel,gate,sink_proj}.lora_{a,b}`)
    #[arg(long)]
    out_gguf: Option<PathBuf>,
}

#[derive(clap::Args)]
struct SolospecCompressCli {
    /// Input SoloSpec PEFT directory (`adapter_model.safetensors`, `adapter_config.json`, `solospec_config.json`)
    #[arg(long)]
    in_peft: PathBuf,
    /// Model `config.json` path (for exact projection dimensions & layer depth)
    #[arg(long)]
    model_config: PathBuf,
    /// Target deployment rank `r_deploy`
    #[arg(long)]
    deploy_rank: usize,
    /// Optional deployment alpha (defaults to input adapter's alpha)
    #[arg(long)]
    deploy_alpha: Option<u32>,
    /// PEFT naming convention for `--out-peft`: `tml` or `hf`
    #[arg(long, default_value = "tml")]
    peft_naming: String,
    /// Optional output compressed PEFT directory
    #[arg(long)]
    out_peft: Option<PathBuf>,
    /// Optional output Annul GGUF LoRA sidecar (`blk.<l>.attn_{q,k,v,output,rel,gate,sink_proj}.lora_{a,b}`)
    #[arg(long)]
    out_gguf: Option<PathBuf>,
}

fn parse_peft_naming(raw: &str) -> Result<incubator::inkling2::PeftNaming, String> {
    match raw {
        "tml" => Ok(incubator::inkling2::PeftNaming::Tml),
        "hf" => Ok(incubator::inkling2::PeftNaming::Hf),
        other => Err(format!("--peft-naming must be tml or hf, got {other:?}")),
    }
}

fn solospec_sit(a: SolospecSitCli) -> u8 {
    use incubator::inkling2::solospec::{
        build_synthetic_body, compress_adapter_svd, export_solospec_gguf, export_solospec_peft,
        init_solospec_adapter, BlockMaskMode, DraftSchedule, GgufLoraNaming, RelBiasNegMode,
        SoloSpecConfig,
    };
    use incubator::inkling2::open_body;
    use incubator::lora::Targets;
    use incubator::loss::{
        active_positions_from_accepted, solospec_loss_and_hidden_grad, softmax_and_log_softmax,
        SoloSpecLossKind,
    };

    let run = || -> Result<serde_json::Value, String> {
        if !a.lr.is_finite() || a.lr <= 0.0 {
            return Err(format!("--lr must be finite and > 0, got {}", a.lr));
        }
        let loss_kind = match a.loss.as_str() {
            "tv-ce" | "tv_ce" => SoloSpecLossKind::TvCe,
            "el-ce" | "el_ce" => SoloSpecLossKind::ElCe,
            other => return Err(format!("--loss must be tv-ce or el-ce, got {other:?}")),
        };
        let neg_mode = match a.rel_bias_neg.as_str() {
            "zero" => RelBiasNegMode::Zero,
            "abs-dist" | "abs_dist" => RelBiasNegMode::AbsDist,
            other => return Err(format!("--rel-bias-neg must be zero or abs-dist, got {other:?}")),
        };
        let peft_naming = parse_peft_naming(&a.peft_naming)?;
        let targets = Targets::parse_extended(&a.targets, &a.layers, a.rank, a.alpha)
            .map_err(|e| format!("targets: {e}"))?;

        let (body, seq, base_label) = if a.synthetic_smoke {
            let b = build_synthetic_body(4, 1, 3, 3, false, a.seed);
            let s: Vec<u32> = (0..a.block_size.max(4)).map(|i| ((i * 3 + 1) % 31) as u32).collect();
            (b, s, "synthetic-inkling2-loop".to_string())
        } else {
            let dir = a.model_dir.as_ref().ok_or("--model-dir required (or pass --synthetic-smoke)")?;
            let forms = a.forms_json.as_ref().ok_or("--forms-json required with --model-dir")?;
            let form = a.form.as_ref().ok_or("--form required with --model-dir")?;
            let body = open_body(dir, forms, form).map_err(|e| format!("open_body: {e}"))?;
            let raw_ids = a.token_ids.as_deref().ok_or("--token-ids required with --model-dir")?;
            let seq: Vec<u32> = raw_ids
                .split(',')
                .map(|s| s.trim().parse::<u32>().map_err(|e| format!("bad token id {s:?}: {e}")))
                .collect::<Result<_, _>>()?;
            (body, seq, form.clone())
        };

        let deploy_rank = a.deploy_rank.unwrap_or(a.rank);
        let mut spec_cfg = SoloSpecConfig::for_body(&body.cfg, a.block_size, a.mask_token_id, a.rank, a.alpha);
        spec_cfg.block_mask_mode = BlockMaskMode::BidirectionalBlock;
        spec_cfg.rel_bias_neg_mode = neg_mode;
        spec_cfg.moe.top_ke = a.moe_top_ke;
        spec_cfg.moe.early_reserve = a.moe_early_reserve;
        spec_cfg.moe.renorm_eta = a.moe_renorm_eta;
        spec_cfg.carry_top_k = a.carry_top_k;
        spec_cfg.loss_kind = loss_kind;
        spec_cfg.lambda_tv = a.lambda_tv;
        spec_cfg.lambda_ce = a.lambda_ce;
        spec_cfg.gamma = a.gamma;
        spec_cfg.lora_rank_deploy = deploy_rank;
        spec_cfg.target_projections = targets.projs.iter().map(|p| p.gguf_stem().to_string()).collect();
        spec_cfg.layers = targets.layers.clone();
        spec_cfg.validate().map_err(|e| e.to_string())?;

        // Build full-loop verifier target distributions over the training sequence.
        let v_walk = body.walk::<f64>(&seq, None).map_err(|e| e.to_string())?;
        let v_logits = body.logits(&v_walk.hidden, seq.len());
        let vocab = body.cfg.unpadded_vocab_size;
        let mut v_probs = vec![0.0f64; seq.len() * vocab];
        for j in 0..seq.len() {
            let (p, _) = softmax_and_log_softmax(&v_logits[j * vocab..(j + 1) * vocab])
                .map_err(|e| e.to_string())?;
            v_probs[j * vocab..(j + 1) * vocab].copy_from_slice(&p);
        }

        // Draft training body uses the 1-loop lossy schedule (`loop_num_passes = 1`).
        let mut draft_body = body.clone();
        draft_body.cfg.loop_num_passes = 1;
        let schedule = DraftSchedule::for_config(&body.cfg);

        let mut ad = init_solospec_adapter(&draft_body.cfg, &targets, a.seed);
        let (_, _, lm_w, cap) = draft_body.lm_head_parts();
        let loss_cfg = spec_cfg.loss_config();
        let active = active_positions_from_accepted(seq.len(), seq.len()).map_err(|e| e.to_string())?;

        // AdamW moments per site (A, B)
        let mut m_a: Vec<Vec<f64>> = ad.o_proj.iter().map(|s| vec![0.0; s.a.len()]).collect();
        let mut v_a: Vec<Vec<f64>> = ad.o_proj.iter().map(|s| vec![0.0; s.a.len()]).collect();
        let mut m_b: Vec<Vec<f64>> = ad.o_proj.iter().map(|s| vec![0.0; s.b.len()]).collect();
        let mut v_b: Vec<Vec<f64>> = ad.o_proj.iter().map(|s| vec![0.0; s.b.len()]).collect();
        let (beta1, beta2, eps) = (0.9f64, 0.999f64, 1e-8f64);

        let mut initial_loss = 0.0f64;
        let mut final_loss = 0.0f64;
        let mut final_el = 0.0f64;
        let mut final_tv = 0.0f64;

        for step in 1..=a.steps {
            let w = draft_body.walk::<f64>(&seq, Some(&ad)).map_err(|e| e.to_string())?;
            let (out, dh) = solospec_loss_and_hidden_grad(
                &w.hidden,
                &lm_w,
                Some(cap as f64),
                &v_probs,
                seq.len(),
                draft_body.cfg.hidden_size,
                vocab,
                &active,
                &loss_cfg,
            )
            .map_err(|e| e.to_string())?;
            if step == 1 {
                initial_loss = out.loss;
            }
            final_loss = out.loss;
            final_el = out.expected_length;
            final_tv = out.mean_tv;

            let grads = draft_body
                .adapter_grads_seeded::<f64>(&seq, &ad, &dh)
                .map_err(|e| e.to_string())?;
            let bc1 = 1.0 - beta1.powi(step as i32);
            let bc2 = 1.0 - beta2.powi(step as i32);
            for (si, (ga, gb)) in grads.sites.iter().enumerate() {
                let s = &mut ad.o_proj[si];
                for i in 0..s.a.len() {
                    m_a[si][i] = beta1 * m_a[si][i] + (1.0 - beta1) * ga[i];
                    v_a[si][i] = beta2 * v_a[si][i] + (1.0 - beta2) * ga[i] * ga[i];
                    s.a[i] -= a.lr * (m_a[si][i] / bc1) / ((v_a[si][i] / bc2).sqrt() + eps);
                }
                for i in 0..s.b.len() {
                    m_b[si][i] = beta1 * m_b[si][i] + (1.0 - beta1) * gb[i];
                    v_b[si][i] = beta2 * v_b[si][i] + (1.0 - beta2) * gb[i] * gb[i];
                    s.b[i] -= a.lr * (m_b[si][i] / bc1) / ((v_b[si][i] / bc2).sqrt() + eps);
                }
            }
        }

        let (export_ad, mean_energy) = if deploy_rank < a.rank {
            let (compressed, reps) = compress_adapter_svd(&ad, &draft_body.cfg, deploy_rank, a.alpha as f64)
                .map_err(|e| e.to_string())?;
            let mean_e = reps.iter().map(|(_, _, r)| r.retained_energy_ratio).sum::<f64>()
                / (reps.len().max(1) as f64);
            (compressed, Some(mean_e))
        } else {
            (ad, None)
        };

        if let Some(dir) = &a.out_peft {
            export_solospec_peft(&export_ad, &draft_body.cfg, &spec_cfg, dir, peft_naming, &base_label)
                .map_err(|e| e.to_string())?;
        }
        let gguf_sha = match &a.out_gguf {
            Some(path) => Some(
                export_solospec_gguf(&export_ad, &draft_body.cfg, &spec_cfg, path, GgufLoraNaming::SoloSpec)
                    .map_err(|e| e.to_string())?,
            ),
            None => None,
        };

        Ok(serde_json::json!({
            "ok": true,
            "verb": "solospec-sit",
            "sites": export_ad.o_proj.len(),
            "verifier_visits": schedule.verifier_visits,
            "draft_visits": schedule.draft_visits,
            "steps": a.steps,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "final_expected_length": final_el,
            "final_mean_tv": final_tv,
            "rank_train": a.rank,
            "rank_deploy": deploy_rank,
            "svd_mean_retained_energy": mean_energy,
            "out_peft": a.out_peft.map(|p| p.display().to_string()),
            "out_gguf": a.out_gguf.map(|p| p.display().to_string()),
            "out_gguf_sha256": gguf_sha,
        }))
    };

    match run() {
        Ok(val) => {
            println!("{}", serde_json::to_string_pretty(&val).unwrap());
            0
        }
        Err(e) => {
            eprintln!("solospec-sit: FAILED: {e}");
            1
        }
    }
}

fn solospec_compress(a: SolospecCompressCli) -> u8 {
    use incubator::inkling2::solospec::{
        compress_adapter_svd, export_solospec_gguf, export_solospec_peft, import_solospec_peft,
        GgufLoraNaming,
    };
    use incubator::inkling2::Config;

    let run = || -> Result<serde_json::Value, String> {
        let peft_naming = parse_peft_naming(&a.peft_naming)?;
        let cfg_raw = std::fs::read_to_string(&a.model_config)
            .map_err(|e| format!("read {}: {e}", a.model_config.display()))?;
        let body_cfg = Config::from_json(&cfg_raw).map_err(|e| e.to_string())?;
        let (ad, mut spec_cfg) =
            import_solospec_peft(&a.in_peft, body_cfg.num_hidden_layers).map_err(|e| e.to_string())?;
        let deploy_alpha = a.deploy_alpha.unwrap_or(spec_cfg.lora_alpha);
        let (compressed, reps) = compress_adapter_svd(&ad, &body_cfg, a.deploy_rank, deploy_alpha as f64)
            .map_err(|e| e.to_string())?;
        spec_cfg.lora_rank_deploy = a.deploy_rank;
        spec_cfg.lora_alpha = deploy_alpha;

        if let Some(dir) = &a.out_peft {
            export_solospec_peft(&compressed, &body_cfg, &spec_cfg, dir, peft_naming, &spec_cfg.architecture)
                .map_err(|e| e.to_string())?;
        }
        let gguf_sha = match &a.out_gguf {
            Some(path) => Some(
                export_solospec_gguf(&compressed, &body_cfg, &spec_cfg, path, GgufLoraNaming::SoloSpec)
                    .map_err(|e| e.to_string())?,
            ),
            None => None,
        };
        let mean_energy = reps.iter().map(|(_, _, r)| r.retained_energy_ratio).sum::<f64>()
            / (reps.len().max(1) as f64);
        let min_energy = reps
            .iter()
            .map(|(_, _, r)| r.retained_energy_ratio)
            .fold(1.0f64, f64::min);
        Ok(serde_json::json!({
            "ok": true,
            "verb": "solospec-compress",
            "sites": compressed.o_proj.len(),
            "rank_train": spec_cfg.lora_rank_train,
            "rank_deploy": a.deploy_rank,
            "deploy_alpha": deploy_alpha,
            "mean_retained_energy": mean_energy,
            "min_retained_energy": min_energy,
            "out_peft": a.out_peft.map(|p| p.display().to_string()),
            "out_gguf": a.out_gguf.map(|p| p.display().to_string()),
            "out_gguf_sha256": gguf_sha,
        }))
    };

    match run() {
        Ok(val) => {
            println!("{}", serde_json::to_string_pretty(&val).unwrap());
            0
        }
        Err(e) => {
            eprintln!("solospec-compress: FAILED: {e}");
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
        Verb::NanoChoiceSit(a) => nano_choice_sit(a),
        Verb::ServeNano(a) => serve_nano(a),
        Verb::FoldNanoLora(a) => fold_nano_lora(a),
        Verb::ServeSmall(a) => serve_small(a),
        Verb::NanoAttrSit(a) => nano_attr_sit(a),
        Verb::NanoFeats(a) => nano_feats(a),
        Verb::GptOssCache(a) => gpt_oss_cache(a),
        Verb::GptOssScoreTeacher(a) => gpt_oss_score_teacher(a),
        Verb::GptOssLoopSit(a) => gpt_oss_loop_sit(a),
        Verb::SmallRung0Eval(a) => small_rung0_eval(a),
        Verb::SmallRung0Sit(a) => small_rung0_sit(a),
        Verb::SmallDualSit(a) => small_dual_sit(a),
        Verb::SmallInklingEval(a) => small_inkling_eval(a),
        Verb::SmallInklingEvalGen(a) => small_inkling_eval_gen(a),
        Verb::SmallInklingBenchSwitch(a) => small_inkling_bench_switch(a),
        Verb::SmallChordSit(a) => small_chord_sit(a),
        Verb::SmallDecideEval(a) => small_decide_eval(a),
        Verb::SmallInklingDualSit(a) => small_inkling_dual_sit(a),
        Verb::SmallInklingAdapt(a) => small_inkling_adapt(a),
        Verb::SmallInklingTeacherCache(a) => small_inkling_teacher_cache(a),
        Verb::SmallInklingHealSit(a) => small_inkling_heal_sit(a),
        Verb::SmallInklingMergeHeal(a) => small_inkling_merge_heal(a),
        Verb::MoeRecutParity(a) => recut_parity(a),
        Verb::MoeRecutCache(a) => recut_cache(a),
        Verb::MoeRecutTokenize(a) => recut_tokenize(a),
        Verb::MoeRecutScoreTeacher(a) => recut_score_teacher(a),
        Verb::MoeRecutSit(a) => recut_sit(a),
        Verb::MoeRecutEval(a) => recut_eval(a),
        Verb::RecutBake(a) => recut_bake(a),
        Verb::RecutPackBf16(a) => recut_pack_bf16(a),
        Verb::ContractCheck(a) => contract_check(a),
        Verb::SolospecSit(a) => solospec_sit(a),
        Verb::SolospecCompress(a) => solospec_compress(a),
        Verb::GlimmerTranslate(a) => match incubator::glimmer::run_translate_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-translate: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerSft(a) => match incubator::glimmer::run_sft_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-sft: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerFullSft(a) => match incubator::glimmer::run_full_sft_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => {
                if let Some(stop) = e.downcast_ref::<incubator::glimmer::CareStopError>() {
                    eprintln!("glimmer-full-sft: {stop}");
                    println!("{}", serde_json::to_string_pretty(&stop.report).unwrap_or_default());
                    5
                } else {
                    eprintln!("glimmer-full-sft: FAILED: {e:#}");
                    1
                }
            }
        },
        Verb::GlimmerBtxUpcycle(a) => match incubator::glimmer::run_btx_upcycle_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-btx-upcycle: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerExl3Hessian(a) => match incubator::glimmer::run_exl3_hessian_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-exl3-hessian: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerExl3Quant(a) => match incubator::glimmer::run_exl3_quant_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-exl3-quant: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerFitq2Pack(a) => match incubator::glimmer::run_fitq2_pack_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-fitq2-pack: FAILED: {e:#}"); 1 }
        },
        #[cfg(target_os = "macos")]
        Verb::GlimmerFitq2Bank(a) => match incubator::glimmer::run_glimmer_fitq2_bank_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-fitq2-bank: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerFitq2Plan(a) => match incubator::glimmer::run_glimmer_fitq2_plan_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-fitq2-plan: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerFitq2Witness(a) => match incubator::glimmer::run_glimmer_fitq2_witness_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-fitq2-witness: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerFitq2PackPlan(a) => match incubator::glimmer::run_glimmer_fitq2_pack_plan_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-fitq2-pack-plan: FAILED: {e:#}"); 1 }
        },
        Verb::NemochonkPruneProbe(a) => match incubator::nemochonk::run_nemochonk_prune_probe_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("nemochonk-prune-probe: FAILED: {e:#}"); 1 }
        },
        #[cfg(target_os = "macos")]
        Verb::NemochonkHessianCut(a) => match incubator::nemochonk::run_nemochonk_hessian_cut_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("nemochonk-hessian-cut: FAILED: {e:#}"); 1 }
        },
        #[cfg(target_os = "macos")]
        Verb::NemochonkWitness(a) => match incubator::nemochonk::run_nemochonk_witness_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("nemochonk-witness: FAILED: {e:#}"); 1 }
        },
        Verb::NemochonkPackGguf(a) => match incubator::nemochonk::run_nemochonk_pack_gguf_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("nemochonk-pack-gguf: FAILED: {e:#}"); 1 }
        },
        Verb::NemochonkD2tExport(a) => match incubator::nemochonk::run_nemochonk_d2t_export_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("nemochonk-d2t-export: FAILED: {e:#}"); 1 }
        },
        Verb::NemochonkCollectRollouts(a) => match incubator::nemochonk::run_nemochonk_collect_rollouts_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("nemochonk-collect-rollouts: FAILED: {e:#}"); 1 }
        },
        Verb::NemochonkPrefillProbe(a) => match incubator::nemochonk::run_nemochonk_prefill_probe_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("nemochonk-prefill-probe: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerCache(a) => match incubator::glimmer::run_cache_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-cache: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerSolospecCache(a) => match incubator::glimmer::run_solospec_cache_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-solospec-cache: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerSolospecSit(a) => match incubator::glimmer::run_solospec_sit_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-solospec-sit: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerSolospecProbe(a) => match incubator::glimmer::run_solospec_probe_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-solospec-probe: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerSolospecCompress(a) => match incubator::glimmer::run_solospec_compress_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-solospec-compress: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerLitetreeTrain(a) => match incubator::glimmer::run_litetree_train_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-litetree-train: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerDflash2Sit(a) => match incubator::glimmer::run_dflash2_sit_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-dflash2-sit: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerDflash2Eval(a) => match incubator::glimmer::run_dflash2_eval_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-dflash2-eval: FAILED: {e:#}"); 1 }
        },
        Verb::GlimmerDflash2Merge(a) => match incubator::glimmer::run_dflash2_merge_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("glimmer-dflash2-merge: FAILED: {e:#}"); 1 }
        },
        Verb::NemochonkMtpSmoke(a) => match incubator::nemochonk_mtp::run_smoke_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("nemochonk-mtp-smoke: FAILED: {e:#}"); 1 }
        },
        Verb::NemochonkMtpSit(a) => match incubator::nemochonk_mtp::run_sit_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("nemochonk-mtp-sit: FAILED: {e:#}"); 1 }
        },
        Verb::NemochonkMtpLitetree(a) => match incubator::nemochonk_mtp::run_litetree_cli(a) {
            Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
            Err(e) => { eprintln!("nemochonk-mtp-litetree: FAILED: {e:#}"); 1 }
        },
    };
    ExitCode::from(code)
}
