// SPDX-License-Identifier: Apache-2.0
//! Live Embedded Nano v2.0/v3 bridge inside pure-Rust `serve-small`.
//!
//! Owns a real `crate::nano::infer::engine::NanoEngine<D>` (Apple Metal / Vulkan / CPU) on a
//! dedicated single-owner engine thread (zero `unsafe`, zero cross-thread GPU handle migration)
//! behind `SmallBackend`:
//! - `POST /v1/decide` dispatches `(use, kind)` from `decide-switch.json` directly into real
//!   `NanoEngine` heads (`noul`, `choice`, `score`, `ns`, `urgency`, `route_model`, `which_tool`)
//!   with zero hardcoded stubs.
//! - `POST /v1/chat/completions` runs real Embedded Nano `pre_wake` (`route_attr` + `which_tool`
//!   + `urgency` + `JournalFacts`) feeding `AutoModeRouter`, and when a `SmallGenerator` is
//!   mounted, runs real `partner_critic` checks (`noul` / `which_tool` / silent-stall) on emitted
//!   turns. When no generative weights are mounted yet, returns HTTP `501 Not Implemented` with
//!   live `pre_wake` routing telemetry.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Map, Value};

use crate::core::Device;
use crate::cpu::CpuDevice;
use crate::nano::infer::engine::{AdviseRequest, EngineOptions, NanoEngine};
use crate::nano::infer::serve::{
    estimate_vk_arena_bytes, resolve_device_plan, DeviceChoice, ServeConfig,
};
use crate::nano::infer::substrates::{
    competing_log_odds, softmax_f64, ATTR_GROUPS, ROUTE_ASK, WT_ASK, WT_KEYS,
};
use crate::nano::infer::trunk::AdapterMode;

use super::chord::{
    build_nano_proj_features, prompt_is_coding_or_tool, prompt_requests_thinking, NanoModeSignals,
    SmallChord, SmallDecideHead,
};
use super::graph::{ChartPack, CriticSignals};
use super::serve::{
    run_serve_small, ChatTurnPlan, ChordFusionInputs, SmallBackend, SmallChatRequest,
    SmallChatTurnOutput, SmallDecideEval, SmallDecideRequest, SmallHealthInfo, SmallModeProbe,
};

/// Output of one generative Small turn before Embedded Nano `partner_critic` inspection.
#[derive(Clone, Debug)]
pub struct GeneratedTurn {
    pub content: String,
    pub pass_deltas: Vec<f64>,
    pub chord_g: f64,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

/// Pluggable generative Small decoder hook (mounted when Small weights are loaded).
pub trait SmallGenerator: Send + Sync + 'static {
    fn generate(
        &self,
        req: &SmallChatRequest,
        plan: &ChatTurnPlan,
        pack: &ChartPack,
    ) -> Result<GeneratedTurn>;

    /// Optional final-layer normalized hidden-state extractor for Stage-3 `SmallChord` decision
    /// heads (reusing the shared prefix KV cache when present).
    fn extract_decide_hidden(&self, _req: &SmallDecideRequest) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    /// Optional fixed loop pass count required by this generative architecture (e.g. `Some(3)`
    /// for fixed-K `6..18 × 3` looped bodies).
    fn fixed_loop_passes(&self) -> Option<usize> {
        None
    }
}

/// Immutable startup metadata cached from `NanoEngine` for lock-free `GET /health`.
#[derive(Clone, Debug)]
struct NanoMeta {
    model: String,
    form: String,
    active_heads: Vec<String>,
    ns_organ_on: bool,
    device_label: String,
}

enum NanoCmd {
    Decide {
        req: SmallDecideRequest,
        reply: mpsc::SyncSender<Result<SmallDecideEval>>,
    },
    ProbeMode {
        text: String,
        has_tool_context: bool,
        journal_has_signals: bool,
        pack_outage_match: bool,
        reply: mpsc::SyncSender<Result<ModeProbeDelta>>,
    },
    CriticNegation {
        pair_state: String,
        reply: mpsc::SyncSender<Result<f64>>,
    },
}

#[derive(Clone, Debug, Default)]
struct ModeProbeDelta {
    route_depth: f64,
    route_stakes: f64,
    which_tool_conf: f64,
    which_tool_verdict: Option<String>,
    urgency_score: f64,
    nano_sure: f64,
}

/// Live `SmallBackend` backed by a real `NanoEngine` (Apple Metal / Vulkan / CPU) running on its
/// own pinned single-owner thread (zero `unsafe`), plus an optional `SmallGenerator`.
pub struct EmbeddedNanoBackend {
    cmd_tx: Mutex<Option<mpsc::SyncSender<NanoCmd>>>,
    engine_thread: Mutex<Option<JoinHandle<()>>>,
    meta: NanoMeta,
    generator: Option<Arc<dyn SmallGenerator>>,
    decide_heads: BTreeMap<String, SmallDecideHead>,
    nano_proj_dim: usize,
}

impl Drop for EmbeddedNanoBackend {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.cmd_tx.lock() {
            guard.take(); // close channel so engine thread exits cleanly
        }
        if let Ok(mut guard) = self.engine_thread.lock() {
            if let Some(h) = guard.take() {
                let _ = h.join();
            }
        }
    }
}

impl EmbeddedNanoBackend {
    /// Open a real Nano v2/v3 safetensors bundle on `device` (`auto|vk|metal|cpu`) inside a
    /// dedicated engine thread (keeping `!Send` GPU handles such as `MetalDevice` pinned safely
    /// on the thread that created them).
    pub fn open_device(
        bundle_dir: &Path,
        device: DeviceChoice,
        vk_device: Option<usize>,
        opts: EngineOptions,
        model_override: Option<String>,
        form: impl Into<String>,
        generator: Option<Arc<dyn SmallGenerator>>,
    ) -> Result<Self> {
        let device = resolve_device_plan(device, vk_device)?;
        let bundle_path: PathBuf = bundle_dir.to_path_buf();
        let form_str = form.into();
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<NanoCmd>(64);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<NanoMeta>>(1);

        let handle = thread::Builder::new()
            .name("small-nano-engine".to_string())
            .spawn(move || {
                run_nano_thread(
                    bundle_path,
                    device,
                    vk_device,
                    opts,
                    model_override,
                    form_str,
                    ready_tx,
                    cmd_rx,
                );
            })
            .context("spawn small-nano-engine thread")?;

        let meta = match ready_rx.recv() {
            Ok(Ok(m)) => m,
            Ok(Err(e)) => {
                drop(cmd_tx);
                let _ = handle.join();
                return Err(e);
            }
            Err(_) => {
                drop(cmd_tx);
                let _ = handle.join();
                bail!("small-nano-engine thread exited before reporting readiness");
            }
        };

        Ok(Self {
            cmd_tx: Mutex::new(Some(cmd_tx)),
            engine_thread: Mutex::new(Some(handle)),
            meta,
            generator,
            decide_heads: BTreeMap::new(),
            nano_proj_dim: 16,
        })
    }

    /// Attach loaded `SmallDecideHead`s (from `--chord-ckpt`) for probability-space Chord fusion
    /// on `POST /v1/decide` without ever mutating frozen Embedded Nano weights.
    pub fn with_decide_heads(
        mut self,
        decide_heads: BTreeMap<String, SmallDecideHead>,
        nano_proj_dim: usize,
    ) -> Self {
        self.decide_heads = decide_heads;
        self.nano_proj_dim = nano_proj_dim;
        self
    }

    pub fn device_label(&self) -> &str {
        &self.meta.device_label
    }

    fn send_cmd<T>(
        &self,
        make_cmd: impl FnOnce(mpsc::SyncSender<Result<T>>) -> NanoCmd,
    ) -> Result<T> {
        let (reply_tx, reply_rx) = mpsc::sync_channel::<Result<T>>(1);
        let tx = {
            let guard = self
                .cmd_tx
                .lock()
                .map_err(|_| anyhow!("embedded nano command channel lock poisoned"))?;
            guard
                .as_ref()
                .ok_or_else(|| anyhow!("embedded nano engine is shut down"))?
                .clone()
        };
        tx.send(make_cmd(reply_tx))
            .map_err(|_| anyhow!("embedded nano engine thread unavailable"))?;
        reply_rx
            .recv()
            .map_err(|_| anyhow!("embedded nano engine dropped reply channel"))?
    }
}

#[allow(clippy::too_many_arguments)]
fn run_nano_thread(
    bundle_dir: PathBuf,
    device: DeviceChoice,
    vk_device: Option<usize>,
    opts: EngineOptions,
    model_override: Option<String>,
    form: String,
    ready_tx: mpsc::SyncSender<Result<NanoMeta>>,
    cmd_rx: mpsc::Receiver<NanoCmd>,
) {
    match device {
        DeviceChoice::Cpu => {
            open_and_loop(
                CpuDevice::<f32>::new(),
                &bundle_dir,
                opts,
                model_override,
                form,
                "cpu".to_string(),
                ready_tx,
                cmd_rx,
            );
        }
        DeviceChoice::Metal => {
            #[cfg(target_os = "macos")]
            {
                match crate::metal::MetalDevice::new() {
                    Ok(dev) => open_and_loop(
                        dev,
                        &bundle_dir,
                        opts,
                        model_override,
                        form,
                        "metal".to_string(),
                        ready_tx,
                        cmd_rx,
                    ),
                    Err(e) => {
                        let _ = ready_tx.send(Err(anyhow!("open MetalDevice: {e}")));
                    }
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (bundle_dir, vk_device, opts, model_override, form, cmd_rx);
                let _ = ready_tx.send(Err(anyhow!(
                    "--device metal is only available on macOS Apple Silicon"
                )));
            }
        }
        DeviceChoice::Vk => {
            let (persist, step) = estimate_vk_arena_bytes(&bundle_dir, opts.load_ns_organ);
            match crate::vk::devtape::VkDevice::open_on(vk_device, persist, step) {
                Ok(dev) => {
                    let label = format!("vk:{} ({})", dev.gpu.index, dev.name());
                    open_and_loop(
                        dev,
                        &bundle_dir,
                        opts,
                        model_override,
                        form,
                        label,
                        ready_tx,
                        cmd_rx,
                    );
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(anyhow!("open VkDevice: {e}")));
                }
            }
        }
        DeviceChoice::Auto => {
            #[cfg(target_os = "macos")]
            {
                if let Ok(dev) = crate::metal::MetalDevice::new() {
                    open_and_loop(
                        dev,
                        &bundle_dir,
                        opts,
                        model_override,
                        form,
                        "metal".to_string(),
                        ready_tx,
                        cmd_rx,
                    );
                    return;
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                let (persist, step) = estimate_vk_arena_bytes(&bundle_dir, opts.load_ns_organ);
                if let Ok(dev) = crate::vk::devtape::VkDevice::open_on(vk_device, persist, step) {
                    let label = format!("vk:{} ({})", dev.gpu.index, dev.name());
                    open_and_loop(
                        dev,
                        &bundle_dir,
                        opts,
                        model_override,
                        form,
                        label,
                        ready_tx,
                        cmd_rx,
                    );
                    return;
                }
            }
            let _ = vk_device;
            open_and_loop(
                CpuDevice::<f32>::new(),
                &bundle_dir,
                opts,
                model_override,
                form,
                "cpu".to_string(),
                ready_tx,
                cmd_rx,
            );
        }
    }
}

fn run_cmd_guarded<T>(op: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(payload) => {
            let detail = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(|s| s.as_str()))
                .unwrap_or("non-string panic");
            eprintln!("serve-small: embedded nano engine panicked during {op}: {detail}");
            Err(anyhow!("embedded nano engine panicked"))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn open_and_loop<D: Device>(
    dev: D,
    bundle_dir: &Path,
    opts: EngineOptions,
    model_override: Option<String>,
    form: String,
    device_label: String,
    ready_tx: mpsc::SyncSender<Result<NanoMeta>>,
    cmd_rx: mpsc::Receiver<NanoCmd>,
) {
    let mut engine = match NanoEngine::open(dev, bundle_dir, opts) {
        Ok(e) => e,
        Err(e) => {
            let _ = ready_tx.send(Err(e));
            return;
        }
    };
    let mut active_heads = engine.bundle.config.active_heads.clone();
    active_heads.sort();
    active_heads.dedup();
    let model = model_override.unwrap_or_else(|| {
        engine
            .bundle
            .config
            .model_name
            .clone()
            .unwrap_or_else(|| "small-harmony-v1".to_string())
    });
    let meta = NanoMeta {
        model,
        form,
        active_heads,
        ns_organ_on: engine.deberta.is_some(),
        device_label,
    };
    if ready_tx.send(Ok(meta)).is_err() {
        return;
    }

    for cmd in cmd_rx {
        match cmd {
            NanoCmd::Decide { req, reply } => {
                let res = run_cmd_guarded("decide", || eval_decide_on_engine(&mut engine, &req));
                let _ = reply.send(res);
            }
            NanoCmd::ProbeMode {
                text,
                has_tool_context,
                journal_has_signals,
                pack_outage_match,
                reply,
            } => {
                let res = run_cmd_guarded("probe_mode", || {
                    probe_mode_on_engine(
                        &mut engine,
                        &text,
                        has_tool_context,
                        journal_has_signals,
                        pack_outage_match,
                    )
                });
                let _ = reply.send(res);
            }
            NanoCmd::CriticNegation { pair_state, reply } => {
                let res = run_cmd_guarded("critic_negation", || {
                    critic_negation_on_engine(&mut engine, &pair_state)
                });
                let _ = reply.send(res);
            }
        }
    }
}

/// Extract normalized `label -> prob` map from a `NanoEngine::decide` answer record.
fn extract_probs_from_answer(kind: &str, ans: &Value) -> Option<BTreeMap<String, f64>> {
    let obj = ans.as_object()?;
    match kind {
        "noul" => {
            if let Some(arr) = obj.get("p").and_then(|v| v.as_array()) {
                if arr.len() == 2 {
                    let p_no = arr[0].as_f64()?;
                    let p_yes = arr[1].as_f64()?;
                    let mut m = BTreeMap::new();
                    m.insert("no".to_string(), p_no);
                    m.insert("yes".to_string(), p_yes);
                    return Some(m);
                }
            }
            let pyes = obj.get("noul").and_then(|v| v.as_f64())?;
            let mut m = BTreeMap::new();
            m.insert("no".to_string(), (1.0 - pyes).max(0.0));
            m.insert("yes".to_string(), pyes);
            Some(m)
        }
        "choice" => {
            let pm = obj
                .get("probabilities")
                .or_else(|| obj.get("p"))
                .and_then(|v| v.as_object())?;
            if pm.is_empty() {
                return None;
            }
            let mut m = BTreeMap::new();
            for (k, v) in pm {
                m.insert(k.clone(), v.as_f64()?);
            }
            Some(m)
        }
        "score" => {
            let pm = obj.get("probabilities").and_then(|v| v.as_object())?;
            if pm.is_empty() {
                return None;
            }
            let legend = obj.get("legend").and_then(|v| v.as_object());
            let mut m = BTreeMap::new();
            for (idx_key, v) in pm {
                let label = legend
                    .and_then(|lg| lg.get(idx_key))
                    .and_then(|lv| lv.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(idx_key.as_str())
                    .to_string();
                let prob = v.as_f64()?;
                *m.entry(label).or_insert(0.0) += prob;
            }
            Some(m)
        }
        _ => None,
    }
}

/// Build default `route_model` criteria object directly from the bundle's `RouteProfile`
/// (works identically on public 3-tier profiles and custom profiles with zero hardcoded names).
fn default_route_criteria<D: Device>(engine: &NanoEngine<D>) -> Option<Value> {
    let prof = engine.route_profile.as_ref()?;
    let mut map = Map::new();
    for entry in &prof.entries {
        if entry.routed_in_v2 {
            map.insert(entry.id.clone(), Value::String(entry.gloss.clone()));
        }
    }
    if map.len() < 2 {
        map.clear();
        for entry in &prof.entries {
            map.insert(entry.id.clone(), Value::String(entry.gloss.clone()));
        }
    }
    if map.len() >= 2 {
        Some(Value::Object(map))
    } else {
        None
    }
}

fn expected_rung_unit(probs: &[f64]) -> f64 {
    if probs.len() <= 1 {
        return 0.0;
    }
    let denom = (probs.len() - 1) as f64;
    let ev: f64 = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| (i as f64) * p)
        .sum();
    (ev / denom).clamp(0.0, 1.0)
}

fn looks_like_direct_json_ask(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    text.len() <= 320
        && (low.contains("return json")
            || low.contains("output json")
            || low.contains("json only")
            || low.contains("strict json")
            || low.contains("emit json"))
}

fn response_has_tool_call_shape(content: &str) -> bool {
    let t = content.trim();
    t.contains("\"tool\"")
        || t.contains("\"tool_calls\"")
        || t.contains("\"function\"")
        || t.contains("<tool_call>")
        || (t.starts_with('{') && t.ends_with('}'))
}

pub(crate) fn eval_decide_on_engine<D: Device>(
    engine: &mut NanoEngine<D>,
    req: &SmallDecideRequest,
) -> Result<SmallDecideEval> {
    let mut q = Map::new();
    q.insert("type".to_string(), Value::String(req.kind.clone()));
    let qid: String;

    match (req.use_name.as_str(), req.kind.as_str()) {
        ("want_look", "choice") => {
            qid = "which_tool".to_string();
            let ask = req
                .ask
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(WT_ASK);
            q.insert("ask".to_string(), Value::String(ask.to_string()));
            let crit = req.criteria.clone().unwrap_or_else(|| json!(WT_KEYS));
            q.insert("criteria".to_string(), crit);
        }
        ("route_model", "choice") => {
            qid = "route_model".to_string();
            let ask = req
                .ask
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(ROUTE_ASK);
            q.insert("ask".to_string(), Value::String(ask.to_string()));
            let Some(crit) = req
                .criteria
                .clone()
                .or_else(|| default_route_criteria(engine))
            else {
                return Ok(SmallDecideEval::default());
            };
            q.insert("criteria".to_string(), crit);
        }
        ("urgency", "score") => {
            if engine.deberta.is_none() || engine.heads.uns_head.is_none() {
                return Ok(SmallDecideEval::default());
            }
            qid = "urgency".to_string();
            let ask = req
                .ask
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("How urgent is this situation?");
            q.insert("ask".to_string(), Value::String(ask.to_string()));
            if let Some(c) = &req.criteria {
                q.insert("criteria".to_string(), c.clone());
            }
        }
        ("ns_noul", "noul") => {
            if engine.deberta.is_none() {
                return Ok(SmallDecideEval::default());
            }
            qid = "ns_noul".to_string();
            let ask = req
                .ask
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("Does this state satisfy the condition?");
            q.insert("ask".to_string(), Value::String(ask.to_string()));
            if let Some(c) = &req.criteria {
                q.insert("criteria".to_string(), c.clone());
            }
        }
        (_, "noul") => {
            qid = req.use_name.clone();
            let ask = req
                .ask
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("Does this state satisfy the condition?");
            q.insert("ask".to_string(), Value::String(ask.to_string()));
            if let Some(c) = &req.criteria {
                q.insert("criteria".to_string(), c.clone());
            }
        }
        (_, "score") => {
            qid = req.use_name.clone();
            let ask = req
                .ask
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("How well does this state satisfy the criterion?");
            q.insert("ask".to_string(), Value::String(ask.to_string()));
            if let Some(c) = &req.criteria {
                q.insert("criteria".to_string(), c.clone());
            }
        }
        (_, "choice") => {
            qid = req.use_name.clone();
            let ask = req.ask.as_deref().unwrap_or("");
            q.insert("ask".to_string(), Value::String(ask.to_string()));
            let Some(c) = &req.criteria else {
                return Ok(SmallDecideEval::default());
            };
            q.insert("criteria".to_string(), c.clone());
        }
        _ => return Ok(SmallDecideEval::default()),
    }

    let mut questions = Map::new();
    questions.insert(qid.clone(), Value::Object(q));
    let advise_req = AdviseRequest {
        state: req.state.clone(),
        questions,
        temps: req.temps.clone(),
        want_why: Some(false),
        media: Vec::new(),
        loop_passes: None,
    };
    let resp = engine.decide(&advise_req)?;
    let Some(ans) = resp.answers.get(&qid) else {
        return Ok(SmallDecideEval::default());
    };
    let head_probs = extract_probs_from_answer(&req.kind, ans);
    let head_verdict = ans
        .get("choice")
        .and_then(|v| v.as_str())
        .map(str::to_string);

    Ok(SmallDecideEval {
        head_probs,
        head_verdict,
        head_failed: false,
        chord_inputs: None,
    })
}

fn probe_mode_on_engine<D: Device>(
    engine: &mut NanoEngine<D>,
    text: &str,
    has_tool_context: bool,
    journal_has_signals: bool,
    pack_outage_match: bool,
) -> Result<ModeProbeDelta> {
    let mut out = ModeProbeDelta::default();

    // 1. Live `route_attr` depth & stakes probe (single trunk pass)
    if engine.heads.route_attr.is_some() && engine.heads.route_attr_on {
        let route_text = format!("{text}\n{ROUTE_ASK}");
        let adapter = if engine.trunk.route_lora_open() {
            AdapterMode::Route
        } else {
            AdapterMode::None
        };
        let enc = engine.cache.get_or_encode_with_passes(
            &mut engine.ctx,
            &engine.bundle,
            &engine.trunk,
            &route_text,
            adapter,
            engine.loop_passes,
        )?;
        let feat = if engine.trunk.choice_pair_mean_pool {
            &enc.mean
        } else {
            &enc.last
        };
        let z_attr = engine.heads.route_attr_logits(feat)?;
        let (_, d_lo, d_hi) = ATTR_GROUPS[0];
        let (_, s_lo, s_hi) = ATTR_GROUPS[1];
        let depth_logits: Vec<f64> = z_attr[d_lo..d_hi].iter().map(|&v| v as f64).collect();
        let stakes_logits: Vec<f64> = z_attr[s_lo..s_hi].iter().map(|&v| v as f64).collect();
        let depth_p = softmax_f64(&depth_logits);
        let stakes_p = softmax_f64(&stakes_logits);
        out.route_depth = expected_rung_unit(&depth_p);
        out.route_stakes = expected_rung_unit(&stakes_p);
        let d_sure = competing_log_odds(&depth_p);
        if d_sure.is_finite() {
            out.nano_sure = out.nano_sure.max(d_sure);
        }
    }

    // 2. Live `which_tool` probe when tool context is present
    if has_tool_context && engine.heads.which_tool.as_ref().is_some_and(|w| w.active) {
        let mut qs = Map::new();
        qs.insert(
            "which_tool".to_string(),
            json!({
                "type": "choice",
                "ask": WT_ASK,
                "criteria": WT_KEYS,
            }),
        );
        let resp = engine.decide(&AdviseRequest {
            state: text.to_string(),
            questions: qs,
            temps: None,
            want_why: Some(false),
            media: Vec::new(),
            loop_passes: None,
        })?;
        if let Some(ans) = resp.answers.get("which_tool") {
            if let Some(conf) = ans.get("confidence").and_then(|v| v.as_f64()) {
                if conf.is_finite() {
                    out.which_tool_conf = conf.clamp(0.0, 1.0);
                }
            }
            out.which_tool_verdict = ans
                .get("choice")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            if let Some(s) = ans.get("sure").and_then(|v| v.as_f64()) {
                if s.is_finite() {
                    out.nano_sure = out.nano_sure.max(s);
                }
            }
        }
    }

    // 3. Live `urgency` probe when DeBERTa + uns_head are loaded and signals/triggers fire
    if engine.deberta.is_some()
        && engine.heads.uns_head.is_some()
        && (journal_has_signals || pack_outage_match || engine.triggers.matches_outage(text))
    {
        let mut qs = Map::new();
        qs.insert(
            "urgency".to_string(),
            json!({
                "type": "score",
                "ask": "How urgent is this situation?",
            }),
        );
        let resp = engine.decide(&AdviseRequest {
            state: text.to_string(),
            questions: qs,
            temps: None,
            want_why: Some(false),
            media: Vec::new(),
            loop_passes: None,
        })?;
        if let Some(ans) = resp.answers.get("urgency") {
            if let Some(sc) = ans.get("score").and_then(|v| v.as_f64()) {
                if sc.is_finite() {
                    out.urgency_score = (sc / 4.0).clamp(0.0, 1.0);
                }
            }
        }
    }

    Ok(out)
}

fn critic_negation_on_engine<D: Device>(
    engine: &mut NanoEngine<D>,
    pair_state: &str,
) -> Result<f64> {
    let mut qs = Map::new();
    qs.insert(
        "critic_neg".to_string(),
        json!({
            "type": "noul",
            "ask": "Does the assistant response directly contradict or negate the user request?",
        }),
    );
    let resp = engine.decide(&AdviseRequest {
        state: pair_state.to_string(),
        questions: qs,
        temps: None,
        want_why: Some(false),
        media: Vec::new(),
        loop_passes: None,
    })?;
    Ok(resp
        .answers
        .get("critic_neg")
        .and_then(|a| a.get("noul"))
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0))
}

impl SmallBackend for EmbeddedNanoBackend {
    fn health_info(&self, pack: &ChartPack, device_label: &str) -> SmallHealthInfo {
        let mut substrates = vec![
            "decide-switch".to_string(),
            "triggers".to_string(),
            "journal_facts".to_string(),
            "waking.graph".to_string(),
            "loop_dance.graph".to_string(),
        ];
        if self.meta.ns_organ_on {
            substrates.push("ns_enc".to_string());
        }
        if let Some(k) = self.fixed_loop_passes() {
            substrates.push(format!("loop_passes:{k}"));
        }
        let dev = if self.meta.device_label.is_empty() {
            device_label.to_string()
        } else {
            self.meta.device_label.clone()
        };
        SmallHealthInfo {
            model: self.meta.model.clone(),
            form: self.meta.form.clone(),
            dual_final: vec!["reasoning".into(), "deterministic".into()],
            graph_pack_version: pack.switch.version.clone(),
            nano_embedded: true,
            active_heads: self.meta.active_heads.clone(),
            active_substrates: substrates,
            device: dev,
        }
    }

    fn supports_chat_generation(&self) -> bool {
        self.generator.is_some()
    }

    fn fixed_loop_passes(&self) -> Option<usize> {
        self.generator.as_ref().and_then(|g| g.fixed_loop_passes())
    }

    fn eval_decide(&self, req: &SmallDecideRequest, pack: &ChartPack) -> Result<SmallDecideEval> {
        let Some(row) = pack.lookup_row(&req.use_name, &req.kind) else {
            return Ok(SmallDecideEval::default());
        };
        if row.is_held() {
            return Ok(SmallDecideEval::default());
        }
        let req_clone = req.clone();
        let mut eval = self.send_cmd(|reply| NanoCmd::Decide {
            req: req_clone,
            reply,
        })?;

        // Stage-3 Chord hook: ONLY invoke Small hidden extraction when actually needed!
        // When Embedded Nano answered on the fast path (`sure >= fast_path_sure_floor`),
        // or `chord_enabled == false`, or label sets do not match `head.labels`, skip Small
        // completely so Nano latency stays < 1ms and Small's shared prefix KV cache is preserved.
        if let Some(gen) = &self.generator {
            let head = self
                .decide_heads
                .get(&req.use_name)
                .or_else(|| self.decide_heads.get(&row.head))
                .or_else(|| self.decide_heads.get("default"));
            if let Some(head) = head {
                if let Some(ref nano_probs) = eval.head_probs {
                    let vals: Vec<f64> = nano_probs.values().copied().collect();
                    let sure = competing_log_odds(&vals);
                    let fast_path_clear =
                        sure.is_finite() && sure >= pack.fast_path_sure_floor;
                    let same_labels = head.labels.len() == nano_probs.len()
                        && head.labels.iter().all(|l| nano_probs.contains_key(l));
                    if req.chord_enabled && !fast_path_clear && same_labels {
                        if let Some(h_small) = gen.extract_decide_hidden(req)? {
                            let (small_probs, small_h_proj) = head.predict(&h_small)?;
                            let nano_h_proj =
                                build_nano_proj_features(nano_probs, self.nano_proj_dim);
                            eval.chord_inputs = Some(ChordFusionInputs {
                                small_probs,
                                nano_probs: nano_probs.clone(),
                                small_h_proj,
                                nano_h_proj,
                            });
                        }
                    }
                } else if let Some(h_small) = gen.extract_decide_hidden(req)? {
                    // Small-only deep-decision head (e.g., `small_judge` when Nano has no head).
                    let (small_probs, _small_h_proj) = head.predict(&h_small)?;
                    let best = small_probs
                        .iter()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(k, _)| k.clone());
                    eval.head_probs = Some(small_probs);
                    eval.head_verdict = best;
                }
            }
        }
        Ok(eval)
    }

    fn probe_mode(&self, req: &SmallChatRequest, pack: &ChartPack) -> Result<SmallModeProbe> {
        let text = req.joined_text();
        let jf = pack.triggers.extract_journal_facts(&text);
        let journal_has_signals = jf.has_signals();
        let pack_outage_match = pack.triggers.matches_outage(&text);
        let direct_json = looks_like_direct_json_ask(&text);
        let explicit_think = prompt_requests_thinking(&text);
        let coding_or_tool = prompt_is_coding_or_tool(&text, req.tool_required, req.has_tool_context);

        let delta = self.send_cmd(|reply| NanoCmd::ProbeMode {
            text,
            has_tool_context: req.has_tool_context,
            journal_has_signals,
            pack_outage_match,
            reply,
        })?;

        let sig = NanoModeSignals {
            route_depth: delta.route_depth,
            route_stakes: delta.route_stakes,
            which_tool_conf: delta.which_tool_conf,
            which_tool_verdict: delta.which_tool_verdict,
            urgency_score: delta.urgency_score,
            journal_facts: jf,
            direct_json_requested: direct_json,
            explicit_think_requested: explicit_think,
            coding_or_tool_intent: coding_or_tool,
        };
        Ok(SmallModeProbe {
            signals: sig,
            nano_sure: delta.nano_sure,
            mode_tree_failed: false,
            tool_tree_failed: false,
        })
    }

    fn eval_chat_turn(
        &self,
        req: &SmallChatRequest,
        plan: &ChatTurnPlan,
        pack: &ChartPack,
    ) -> Result<SmallChatTurnOutput> {
        let Some(gen) = &self.generator else {
            bail!("small generative weights not mounted");
        };
        let gen_out = gen.generate(req, plan, pack)?;

        let mut critic = CriticSignals::default();
        if gen_out.content.trim().is_empty() {
            critic.silent_stall = true;
        }
        if plan.tool_required && !response_has_tool_call_shape(&gen_out.content) {
            critic.tool_contract_tear = true;
        }

        // Live Embedded Nano `partner_critic`: negation/contradiction check via `noul_pairm`
        if !critic.silent_stall {
            let last_user = req
                .messages
                .iter()
                .rev()
                .find(|m| m.role == "user")
                .map(|m| m.content.as_str())
                .unwrap_or("");
            if !last_user.trim().is_empty() {
                let pair_state = format!("User: {last_user}\nAssistant: {}", gen_out.content);
                let pyes = self.send_cmd(|reply| NanoCmd::CriticNegation { pair_state, reply })?;
                if pyes >= 0.85 {
                    critic.negation_mismatch = true;
                }
            }
        }

        Ok(SmallChatTurnOutput {
            content: gen_out.content,
            pass_deltas: gen_out.pass_deltas,
            critic_signals: critic,
            critic_tree_failed: false,
            chord_g: gen_out.chord_g,
            prompt_tokens: gen_out.prompt_tokens,
            completion_tokens: gen_out.completion_tokens,
        })
    }
}

/// Open a real Embedded Nano bundle onto `device` (`auto|vk|metal|cpu`) and launch `serve-small`.
#[allow(clippy::too_many_arguments)]
pub fn run_serve_small_with_nano(
    pack: ChartPack,
    chord: SmallChord,
    nano_bundle: &Path,
    device: DeviceChoice,
    vk_device: Option<usize>,
    opts: EngineOptions,
    model_override: Option<String>,
    form: String,
    cfg: ServeConfig,
) -> Result<()> {
    run_serve_small_with_nano_and_gen(
        pack,
        chord,
        nano_bundle,
        device,
        vk_device,
        opts,
        model_override,
        form,
        None,
        cfg,
    )
}

/// Open a real Embedded Nano bundle onto `device` (`auto|vk|metal|cpu`), attach an optional live
/// `SmallGenerator` (e.g. `InklingDualGenerator`), and launch `serve-small`.
#[allow(clippy::too_many_arguments)]
pub fn run_serve_small_with_nano_and_gen(
    pack: ChartPack,
    chord: SmallChord,
    nano_bundle: &Path,
    device: DeviceChoice,
    vk_device: Option<usize>,
    opts: EngineOptions,
    model_override: Option<String>,
    form: String,
    generator: Option<Arc<dyn SmallGenerator>>,
    mut cfg: ServeConfig,
) -> Result<()> {
    cfg.validate()?;
    let has_gen = generator.is_some();
    let backend = Arc::new(
        EmbeddedNanoBackend::open_device(
            nano_bundle,
            device,
            vk_device,
            opts,
            model_override,
            form,
            generator,
        )?
        .with_decide_heads(chord.decide_heads.clone(), chord.gate_cfg.nano_proj_dim),
    );
    cfg.device_label = if has_gen {
        format!("nano:{}+small:cpu", backend.device_label())
    } else {
        backend.device_label().to_string()
    };
    run_serve_small(pack, chord, backend, cfg)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::time::Duration;

    use half::bf16;
    use safetensors::tensor::{Dtype as StDtype, TensorView};

    use super::*;
    use crate::nano::infer::bundle::{
        BundleConfig, DefaultTemps, ProfilesConfig, TokenizersConfig, TrunkConfig, WeightsConfig,
    };
    use crate::small::chord::ChordGateConfig;
    use crate::small::serve::spawn_small_server;

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|&x| bf16::from_f32(x).to_le_bytes()).collect()
    }

    pub(crate) fn write_tiny_nano_bundle(dir: &Path) {
        let (v, h, nl, nh, hd, ffn) = (16usize, 8usize, 1usize, 2usize, 4usize, 16usize);
        let tok_dir = dir.join("tokenizers/trunk");
        std::fs::create_dir_all(&tok_dir).unwrap();
        let tok_json = json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0, "hello": 1, "world": 2, "yes": 3, "no": 4,
                    "look": 5, "make": 6, "urgent": 7, "check": 8, "plan": 9,
                    "read": 10, "edit": 11, "file": 12, "status": 13, "json": 14, "model": 15
                },
                "unk_token": "<unk>"
            },
            "pre_tokenizer": { "type": "Whitespace" }
        });
        std::fs::write(tok_dir.join("tokenizer.json"), tok_json.to_string()).unwrap();

        let prof_dir = dir.join("profiles");
        std::fs::create_dir_all(&prof_dir).unwrap();
        std::fs::write(
            prof_dir.join("triggers.json"),
            json!({ "outage": ["oom-killed"], "calm": [] }).to_string(),
        )
        .unwrap();
        std::fs::write(
            prof_dir.join("route_profile.json"),
            json!({
                "task_attributes": {
                    "domain_to_kind": {
                        "code": ["code"],
                        "ops": ["ops"],
                        "prose": ["prose"],
                        "design": ["design"],
                        "data": ["data"],
                        "review": ["review"],
                        "other": ["other"]
                    }
                },
                "entries": [
                    { "id": "tier_fast", "aliases": ["fast"], "weight": 1.0, "bands": ["easy"], "routed_in_v2": true, "strengths": {"code": 0.5}, "cost_out": 1.0, "gloss": "fast tier" },
                    { "id": "tier_deep", "aliases": ["deep"], "weight": 1.0, "bands": ["hard"], "routed_in_v2": true, "strengths": {"code": 1.0}, "cost_out": 5.0, "gloss": "deep tier" }
                ]
            })
            .to_string(),
        )
        .unwrap();

        let mut ts: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = vec![
            ("embed.weight".into(), StDtype::BF16, vec![v, h], bf16_bytes(&vec![0.1; v * h])),
            ("final_norm.weight".into(), StDtype::BF16, vec![h], bf16_bytes(&vec![1.0; h])),
            ("choice_head.weight".into(), StDtype::BF16, vec![1, h], bf16_bytes(&vec![0.2; h])),
            ("blocks.0.attn_norm.weight".into(), StDtype::BF16, vec![h], bf16_bytes(&vec![1.0; h])),
            ("blocks.0.qkv.weight".into(), StDtype::BF16, vec![3 * h, h], bf16_bytes(&vec![0.05; 3 * h * h])),
            ("blocks.0.o.weight".into(), StDtype::BF16, vec![h, h], bf16_bytes(&vec![0.05; h * h])),
            ("blocks.0.mlp_norm.weight".into(), StDtype::BF16, vec![h], bf16_bytes(&vec![1.0; h])),
            ("blocks.0.gate.weight".into(), StDtype::BF16, vec![ffn, h], bf16_bytes(&vec![0.05; ffn * h])),
            ("blocks.0.up.weight".into(), StDtype::BF16, vec![ffn, h], bf16_bytes(&vec![0.05; ffn * h])),
            ("blocks.0.down.weight".into(), StDtype::BF16, vec![h, ffn], bf16_bytes(&vec![0.05; h * ffn])),
            ("noul_pairm_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("noul_pairm_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("noul_pairm_mmu".into(), StDtype::F32, vec![8], f32_bytes(&vec![0.0; 8])),
            ("noul_pairm_msd".into(), StDtype::F32, vec![8], f32_bytes(&vec![1.0; 8])),
            ("noul_pairm_idf".into(), StDtype::F32, vec![v], f32_bytes(&vec![1.0; v])),
            ("noul_pairm_x.qatt.weight".into(), StDtype::F32, vec![1, h], f32_bytes(&vec![0.1; h])),
            ("noul_pairm_x.qatt.bias".into(), StDtype::F32, vec![1], f32_bytes(&[0.0])),
            ("noul_pairm_x.qproj.weight".into(), StDtype::F32, vec![64, h], f32_bytes(&vec![0.05; 64 * h])),
            ("noul_pairm_x.qproj.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("noul_pairm_x.sproj.weight".into(), StDtype::F32, vec![64, h], f32_bytes(&vec![0.05; 64 * h])),
            ("noul_pairm_x.sproj.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("noul_pairm_x.aproj.weight".into(), StDtype::F32, vec![64, h], f32_bytes(&vec![0.05; 64 * h])),
            ("noul_pairm_x.aproj.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("score_pairm.match.0.weight".into(), StDtype::F32, vec![64, 4], f32_bytes(&vec![0.05; 64 * 4])),
            ("score_pairm.match.0.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("score_pairm.match.2.weight".into(), StDtype::F32, vec![128, 64], f32_bytes(&vec![0.05; 128 * 64])),
            ("score_pairm.match.2.bias".into(), StDtype::F32, vec![128], f32_bytes(&vec![0.0; 128])),
            ("score_pairm_idf".into(), StDtype::F32, vec![v], f32_bytes(&vec![1.0; v])),
            ("score_pairm_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("score_pairm_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("score_pairm_mmu".into(), StDtype::F32, vec![4], f32_bytes(&vec![0.0; 4])),
            ("score_pairm_msd".into(), StDtype::F32, vec![4], f32_bytes(&vec![1.0; 4])),
            // which_tool: strong positive bias -> "look"
            ("which_tool.weight".into(), StDtype::F32, vec![1, h], f32_bytes(&vec![0.0; h])),
            ("which_tool.bias".into(), StDtype::F32, vec![1], f32_bytes(&[4.0])),
            ("which_tool_temp".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("which_tool_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("route_pair_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("route_attr_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
        ];
        let push_mlp = |ts: &mut Vec<(String, StDtype, Vec<usize>, Vec<u8>)>, pfx: &str, id: usize, hd_d: usize, od: usize, out_bias: Vec<f32>| {
            ts.push((format!("{pfx}.0.weight"), StDtype::F32, vec![id], f32_bytes(&vec![1.0; id])));
            ts.push((format!("{pfx}.0.bias"), StDtype::F32, vec![id], f32_bytes(&vec![0.0; id])));
            ts.push((format!("{pfx}.1.weight"), StDtype::F32, vec![hd_d, id], f32_bytes(&vec![0.05; hd_d * id])));
            ts.push((format!("{pfx}.1.bias"), StDtype::F32, vec![hd_d], f32_bytes(&vec![0.0; hd_d])));
            ts.push((format!("{pfx}.3.weight"), StDtype::F32, vec![od, hd_d], f32_bytes(&vec![0.05; od * hd_d])));
            ts.push((format!("{pfx}.3.bias"), StDtype::F32, vec![od], f32_bytes(&out_bias)));
        };
        push_mlp(&mut ts, "noul_pairm", 3 * h, 256, 1, vec![3.5]);
        push_mlp(&mut ts, "noul_pairm_x.j", 8 + 3 * 64 + 1, 128, 1, vec![0.0]);
        push_mlp(&mut ts, "noul_pairm_x.neg", 2 * h, 64, 1, vec![0.0]);
        push_mlp(&mut ts, "score_pairm.ctx", 5 * h, 256, 128, vec![0.0; 128]);
        push_mlp(&mut ts, "score_pairm.rung", 3 * h, 256, 128, vec![0.0; 128]);
        push_mlp(&mut ts, "route_pair", 3 * h, h, 1, vec![0.0]);
        let mut ra_b = vec![0.0f32; 20];
        ra_b[3] = 5.0; // high depth -> AutoModeRouter picks Reasoning K=3
        ra_b[7] = 4.0; // high stakes
        push_mlp(&mut ts, "route_attr", h, h, 20, ra_b);

        let views: Vec<(String, TensorView<'_>)> = ts
            .iter()
            .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        let st_bytes = safetensors::tensor::serialize(views, None).unwrap();
        std::fs::write(dir.join("model.safetensors"), st_bytes).unwrap();

        let cfg = BundleConfig {
            format: "nano-v2-safetensors".into(),
            model_name: Some("nano-embedded-test".into()),
            format_version: 1,
            trunk: TrunkConfig {
                vocab_size: v,
                hidden_size: h,
                n_layers: nl,
                n_heads: nh,
                head_dim: hd,
                intermediate_size: ffn,
                rms_eps: 1e-5,
                max_seq: 64,
                rope_theta: 10000.0,
                dtype: "bfloat16".into(),
                n_kv_heads: None,
                qk_norm: false,
            },
            gemma4: None,
            loop_cfg: None,
            active_heads: vec![
                "choice_head".into(),
                "noul_pairm".into(),
                "score_pairm".into(),
                "which_tool".into(),
                "route_pair".into(),
                "route_attr".into(),
            ],
            default_temps: DefaultTemps::default(),
            score_trim_tilt: None,
            noul_room_neg_gate: Some(false),
            weights: WeightsConfig {
                model: "model.safetensors".into(),
                ns_enc: None,
            },
            ns_enc: None,
            uns: None,
            rh: None,
            tokenizers: TokenizersConfig {
                trunk: Some("tokenizers/trunk".into()),
                ns_enc: None,
            },
            profiles: ProfilesConfig {
                triggers: Some("profiles/triggers.json".into()),
                route_profile: Some("profiles/route_profile.json".into()),
            },
        };
        std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg).unwrap()).unwrap();
    }

    pub(crate) fn minimal_bridge_pack() -> ChartPack {
        let mut m = BTreeMap::new();
        m.insert(
            "decide-switch.json".into(),
            json!({
                "id": "small-harmony-decide-switch",
                "version": "v1.0.0-bridge-test",
                "form": "chord",
                "fast_path_sure_floor": 2.772589,
                "rows": [
                    { "use": "ns_noul", "kind": "noul", "subtree": "ns.tree", "head": "ns_enc" },
                    { "use": "urgency", "kind": "score", "subtree": "urgency.tree", "head": "uns4r" },
                    { "use": "want_look", "kind": "choice", "subtree": "which_tool.tree", "head": "which_tool" },
                    { "use": "well_trim", "kind": "noul", "subtree": "noul.tree", "head": "noul_pairm" },
                    { "use": "well_trim", "kind": "score", "subtree": "score.tree", "head": "score_pairm" },
                    { "use": "route_model", "kind": "choice", "subtree": "choice.tree", "head": "route_attr" }
                ]
            }),
        );
        m.insert("triggers.json".into(), json!({ "outage": ["oom-killed"], "calm": [] }));
        m.insert(
            "waking.graph.json".into(),
            json!({
                "id": "small-harmony-waking",
                "version": "v1.0.0-bridge-test",
                "initial": "classify",
                "states": {
                    "classify": { "always": [{ "guard": "isChatCompletion", "target": "loop_dance" }, { "guard": "unrouted", "target": "unrouted" }, { "target": "dispatch_subtree" }] },
                    "loop_dance": { "invoke": { "src": "loop_dance.graph", "onDone": { "target": "answered" }, "onError": { "target": "torn" } } },
                    "dispatch_subtree": {
                        "always": [
                            { "guard": { "type": "subtreeIs", "params": { "subtree": "ns.tree" } }, "target": "ns" },
                            { "guard": { "type": "subtreeIs", "params": { "subtree": "urgency.tree" } }, "target": "urgency" },
                            { "guard": { "type": "subtreeIs", "params": { "subtree": "which_tool.tree" } }, "target": "which_tool" },
                            { "guard": { "type": "subtreeIs", "params": { "subtree": "noul.tree" } }, "target": "noul" },
                            { "guard": { "type": "subtreeIs", "params": { "subtree": "score.tree" } }, "target": "score" },
                            { "guard": { "type": "subtreeIs", "params": { "subtree": "choice.tree" } }, "target": "choice" },
                            { "target": "torn" }
                        ]
                    },
                    "ns": { "invoke": { "src": "ns.tree", "onDone": { "target": "answered" }, "onError": { "target": "torn" } } },
                    "urgency": { "invoke": { "src": "urgency.tree", "onDone": { "target": "answered" }, "onError": { "target": "torn" } } },
                    "which_tool": { "invoke": { "src": "which_tool.tree", "onDone": { "target": "answered" }, "onError": { "target": "torn" } } },
                    "noul": { "invoke": { "src": "noul.tree", "onDone": { "target": "answered" }, "onError": { "target": "torn" } } },
                    "score": { "invoke": { "src": "score.tree", "onDone": { "target": "answered" }, "onError": { "target": "torn" } } },
                    "choice": { "invoke": { "src": "choice.tree", "onDone": { "target": "answered" }, "onError": { "target": "torn" } } },
                    "answered": { "type": "final" },
                    "unrouted": { "type": "final" },
                    "torn": { "type": "final" }
                }
            }),
        );
        m.insert(
            "loop_dance.graph.json".into(),
            json!({
                "id": "small-harmony-loop-dance",
                "version": "v1.0.0-bridge-test",
                "initial": "pre_wake",
                "meta": { "max_escalations": 1 },
                "states": {
                    "pre_wake": { "invoke": { "src": "mode_select.tree", "onDone": { "target": "tool_guard_check" }, "onError": { "target": "torn" } } },
                    "tool_guard_check": { "always": [{ "guard": "treeFailed", "target": "torn" }, { "guard": "hasToolContext", "target": "tool_guard" }, { "target": "trunk_pass" }] },
                    "tool_guard": { "invoke": { "src": "which_tool.tree", "onDone": { "target": "tool_guard_read" }, "onError": { "target": "torn" } } },
                    "tool_guard_read": { "always": [{ "guard": "treeFailed", "target": "torn" }, { "target": "trunk_pass" }] },
                    "trunk_pass": { "always": [{ "target": "post_turn" }] },
                    "post_turn": { "invoke": { "src": "partner_critic.tree", "onDone": { "target": "critic_read" }, "onError": { "target": "torn" } } },
                    "critic_read": { "always": [{ "guard": "treeFailed", "target": "torn" }, { "guard": "criticPassed", "target": "done" }, { "guard": "canEscalateToReasoning", "target": "escalate_to_reasoning" }, { "target": "done" }] },
                    "escalate_to_reasoning": { "always": [{ "target": "trunk_pass" }] },
                    "done": { "type": "final" },
                    "torn": { "type": "final" }
                }
            }),
        );
        for (fname, id) in [
            ("mode_select.tree.json", "mode-select"),
            ("partner_critic.tree.json", "partner-critic"),
            ("ns.tree.json", "ns"),
            ("urgency.tree.json", "urgency"),
            ("noul.tree.json", "noul"),
            ("score.tree.json", "score"),
            ("choice.tree.json", "choice"),
        ] {
            m.insert(
                fname.into(),
                json!({
                    "id": id,
                    "version": "v1.0.0-bridge-test",
                    "initial": "ask",
                    "states": {
                        "ask": { "always": [{ "target": "done" }] },
                        "done": { "type": "final" }
                    }
                }),
            );
        }
        m.insert(
            "which_tool.tree.json".into(),
            json!({
                "id": "which-tool",
                "version": "v1.0.0-bridge-test",
                "initial": "ask",
                "states": {
                    "ask": { "invoke": { "src": "head", "onDone": { "target": "read" }, "onError": { "target": "failed" } } },
                    "read": { "always": [{ "guard": "toolRequired", "target": "required" }, { "target": "look" }] },
                    "required": { "always": [{ "guard": "lookHeavier", "target": "look" }, { "target": "make" }] },
                    "look": { "type": "final" },
                    "make": { "type": "final" },
                    "failed": { "type": "final" }
                }
            }),
        );
        ChartPack::from_json_map(m).unwrap()
    }

    fn http_post_json(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, Value) {
        let payload = body.unwrap_or("");
        let raw = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        let mut resp = Vec::new();
        let _ = s.read_to_end(&mut resp);
        let text = String::from_utf8_lossy(&resp).into_owned();
        let code = text
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(0);
        let b = text.split_once("\r\n\r\n").map(|(_, x)| x).unwrap_or("");
        (code, serde_json::from_str(b).unwrap_or_else(|_| json!({"raw": b})))
    }

    struct StubGenerator;

    impl SmallGenerator for StubGenerator {
        fn generate(
            &self,
            _req: &SmallChatRequest,
            plan: &ChatTurnPlan,
            _pack: &ChartPack,
        ) -> Result<GeneratedTurn> {
            Ok(GeneratedTurn {
                content: format!(r#"{{"tool":"look","branch":"{}"}}"#, plan.branch.as_str()),
                pass_deltas: vec![0.05],
                chord_g: 0.0,
                prompt_tokens: 4,
                completion_tokens: 4,
            })
        }
    }

    #[test]
    fn embedded_nano_bridge_live_decide_pre_wake_501_and_generator_hook() {
        let td = tempfile::tempdir().unwrap();
        write_tiny_nano_bundle(td.path());

        let mut opts = EngineOptions::default();
        opts.load_ns_organ = false;
        let backend = Arc::new(
            EmbeddedNanoBackend::open_device(
                td.path(),
                DeviceChoice::Cpu,
                None,
                opts.clone(),
                None,
                "chord",
                None,
            )
            .unwrap(),
        );
        let pack = minimal_bridge_pack();
        let chord = SmallChord::zero_init(ChordGateConfig::default(), 8, &[]).unwrap();
        let cfg = ServeConfig {
            host: "127.0.0.1".into(),
            port: 0,
            device_label: "cpu".into(),
            max_body_bytes: 65536,
            max_queue: 8,
            timeout_ms: 5000,
        };
        let srv = spawn_small_server(pack.clone(), chord.clone(), backend, cfg.clone()).unwrap();
        let addr = srv.addr();

        // 1. GET /health reports nano_embedded: true, form: chord, real active_heads
        let (code, h) = http_post_json(addr, "GET", "/health", None);
        assert_eq!(code, 200);
        assert_eq!(h["nano_embedded"], true);
        assert_eq!(h["form"], "chord");
        assert!(h["active_heads"].as_array().unwrap().len() >= 4);

        // 2. Live POST /v1/decide -> real NanoEngine noul, which_tool, score, route_model
        let (code, noul) = http_post_json(
            addr,
            "POST",
            "/v1/decide",
            Some(r#"{"use":"well_trim","kind":"noul","state":"hello world","ask":"yes"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(noul["status"], "answered");
        assert_eq!(noul["verdict"], "yes");
        assert!(noul["sure"].as_f64().unwrap() > 2.5);

        let (code, wt) = http_post_json(
            addr,
            "POST",
            "/v1/decide",
            Some(r#"{"use":"want_look","kind":"choice","state":"check status","tool_required":true}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(wt["status"], "answered");
        assert_eq!(wt["verdict"], "look");

        let (code, rt) = http_post_json(
            addr,
            "POST",
            "/v1/decide",
            Some(r#"{"use":"route_model","kind":"choice","state":"plan file edit"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(rt["status"], "answered");
        assert_eq!(rt["probs"].as_object().unwrap().len(), 2);

        // 2b. With --no-ns-organ (deberta=None), `ns_noul` and `urgency` MUST fail closed to
        //     `unrouted` (confidence 0.0) rather than silently falling back to noul_pairm/score_pairm!
        let (code, ns_off) = http_post_json(
            addr,
            "POST",
            "/v1/decide",
            Some(r#"{"use":"ns_noul","kind":"noul","state":"hello world","ask":"yes"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(ns_off["status"], "unrouted");
        assert_eq!(ns_off["confidence"], 0.0);

        let (code, urg_off) = http_post_json(
            addr,
            "POST",
            "/v1/decide",
            Some(r#"{"use":"urgency","kind":"score","state":"hello world"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(urg_off["status"], "unrouted");
        assert_eq!(urg_off["confidence"], 0.0);

        // 2c. Command panic guard converts panics into Err without killing the pinned thread
        let panic_res: Result<i32> = run_cmd_guarded("test_panic", || panic!("boom"));
        assert!(panic_res.is_err());
        let ok_res = run_cmd_guarded("test_ok", || Ok(42)).unwrap();
        assert_eq!(ok_res, 42);

        // 3. POST /v1/chat/completions without SmallGenerator returns 501 WITH real pre_wake auto route!
        let (code, chat501) = http_post_json(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"plan file edit"}],"explicit_mode":"auto"}"#),
        );
        assert_eq!(code, 501);
        assert_eq!(chat501["pre_wake"]["final_branch"], "reasoning");
        assert_eq!(chat501["pre_wake"]["auto_routed"], true);
        assert_eq!(chat501["pre_wake"]["loop_budget"], 3);
        assert!(chat501["pre_wake"]["nano_sure"].as_f64().unwrap() > 0.0);
        srv.shutdown();

        // 4. With SmallGenerator mounted, POST /v1/chat/completions returns 200 with live pre_wake + partner_critic!
        let backend_gen = Arc::new(
            EmbeddedNanoBackend::open_device(
                td.path(),
                DeviceChoice::Cpu,
                None,
                opts,
                None,
                "chord",
                Some(Arc::new(StubGenerator)),
            )
            .unwrap(),
        );
        let srv2 = spawn_small_server(pack, chord, backend_gen, cfg).unwrap();
        let (code, chat200) = http_post_json(
            srv2.addr(),
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"plan file edit"}],"explicit_mode":"auto","tool_required":true}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(chat200["final_branch"], "reasoning");
        assert_eq!(chat200["auto_routed"], true);
        assert!(chat200["nano_sure"].as_f64().unwrap() > 0.0);
        srv2.shutdown();
    }
}
