// SPDX-License-Identifier: Apache-2.0
//! Standalone pure-Rust HTTP/1.1 server for the Small Harmony Engine (`incubator serve-small`).
//!
//! Composes the hardened HTTP/1.1 framing, RFC 7230 lingering close (bounded 25ms wall-clock
//! drain), and BSD/macOS `O_NONBLOCK` handling from `crate::nano::infer::serve` with zero
//! external web frameworks and zero PyTorch dependencies.
//!
//! Serves:
//! - `GET  /health` (`/v1/health`)
//! - `GET  /admission` (`/v1/admission`)
//! - `POST /v1/decide` (`/decide`, `/v1/advise`) — routed strictly through `graph::ChartPack::run_decide`
//!   (Embedded Nano fast-path + Small/Chord probability-space fusion)
//! - `POST /v1/chat/completions` — routed through `graph::ChartPack::run_loop_dance`
//!   (explicit `explicit_mode` > `reasoning_effort` > Nano `"auto"`, bounded `partner_critic` escalation)

use std::collections::BTreeMap;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::nano::infer::serve::{
    read_http_request, remaining_until, send_json, send_json_opts, HttpParseError, ServeConfig,
};
use crate::nano::infer::substrates::JournalState;

use super::chord::{
    prompt_is_coding_or_tool, prompt_requests_thinking, NanoModeSignals, SmallChord,
};
use super::config::{FinalBranch, FinalMode};
use super::graph::{
    ChartPack, CriticSignals, DecideInput, LoopDanceInput, WakeStatus,
};

const ACCEPT_POLL_MS: u64 = 10;

// ---------------------------------------------------------------------------
// Pluggable SmallBackend contract
// ---------------------------------------------------------------------------

/// Health metadata reported by `GET /health`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SmallHealthInfo {
    pub model: String,
    /// `"small"` or `"chord"`.
    pub form: String,
    pub dual_final: Vec<String>,
    pub graph_pack_version: String,
    pub nano_embedded: bool,
    pub active_heads: Vec<String>,
    pub active_substrates: Vec<String>,
    pub device: String,
}

/// Parsed inbound request for `POST /v1/decide`.
#[derive(Clone, Debug)]
pub struct SmallDecideRequest {
    pub use_name: String,
    pub kind: String,
    pub state: String,
    pub ask: Option<String>,
    pub criteria: Option<Value>,
    pub temps: Option<serde_json::Map<String, Value>>,
    pub tool_required: bool,
    pub offers_none: bool,
    pub chord_enabled: bool,
}

/// Optional probability-space Chord inputs returned by the backend when Small + Nano both score an ask.
#[derive(Clone, Debug)]
pub struct ChordFusionInputs {
    pub small_probs: BTreeMap<String, f64>,
    pub nano_probs: BTreeMap<String, f64>,
    pub small_h_proj: Vec<f64>,
    pub nano_h_proj: Vec<f64>,
}

/// Backend evaluation output for `POST /v1/decide`, fed into `ChartPack::run_decide`.
#[derive(Clone, Debug, Default)]
pub struct SmallDecideEval {
    pub head_probs: Option<BTreeMap<String, f64>>,
    pub head_verdict: Option<String>,
    pub head_failed: bool,
    pub chord_inputs: Option<ChordFusionInputs>,
}

/// Single chat message in `POST /v1/chat/completions`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Parsed inbound request for `POST /v1/chat/completions`.
#[derive(Clone, Debug)]
pub struct SmallChatRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub explicit_mode: FinalMode,
    pub reasoning_effort: Option<String>,
    pub tool_required: bool,
    pub has_tool_context: bool,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f64>,
}

impl SmallChatRequest {
    /// Concatenate message contents for deterministic `JournalFacts` / substrate inspection.
    pub fn joined_text(&self) -> String {
        let mut out = String::new();
        for (i, m) in self.messages.iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            out.push_str(&m.content);
        }
        out
    }
}

/// Execution plan passed to `SmallBackend::eval_chat_turn` for one turn attempt.
#[derive(Clone, Debug)]
pub struct ChatTurnPlan {
    pub branch: FinalBranch,
    pub loop_budget: usize,
    /// `0` for initial attempt; `1` for escalated attempt after `partner_critic`.
    pub attempt: usize,
    pub auto_routed: bool,
    pub tool_required: bool,
}

/// Output returned by `SmallBackend::eval_chat_turn` for one attempt.
#[derive(Clone, Debug)]
pub struct SmallChatTurnOutput {
    pub content: String,
    pub pass_deltas: Vec<f64>,
    pub critic_signals: CriticSignals,
    pub critic_tree_failed: bool,
    pub chord_g: f64,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

/// Mode probe returned by `SmallBackend::probe_mode` during `pre_wake`.
#[derive(Clone, Debug, Default)]
pub struct SmallModeProbe {
    pub signals: NanoModeSignals,
    pub nano_sure: f64,
    pub mode_tree_failed: bool,
    pub tool_tree_failed: bool,
}

/// Pluggable backend trait decoupling HTTP/graph orchestration from concrete GPU/CPU weights.
pub trait SmallBackend: Send + Sync + 'static {
    fn health_info(&self, pack: &ChartPack, device_label: &str) -> SmallHealthInfo;

    /// Return `false` when no generative Small weights are mounted yet (`POST /v1/chat/completions`
    /// runs real `pre_wake` routing and responds `501 Not Implemented` cleanly).
    fn supports_chat_generation(&self) -> bool {
        true
    }

    /// Optional fixed loop pass count required by the mounted generative architecture (e.g. `Some(3)`
    /// for fixed-K looped bodies). When `Some(k)` and `chord.mode_router.fixed_loop_passes` is `None`,
    /// `serve-small` pins routing and `loop_dance` telemetry to `k` automatically.
    fn fixed_loop_passes(&self) -> Option<usize> {
        None
    }

    fn eval_decide(&self, req: &SmallDecideRequest, pack: &ChartPack) -> Result<SmallDecideEval>;

    fn probe_mode(&self, req: &SmallChatRequest, pack: &ChartPack) -> Result<SmallModeProbe>;

    fn eval_chat_turn(
        &self,
        req: &SmallChatRequest,
        plan: &ChatTurnPlan,
        pack: &ChartPack,
    ) -> Result<SmallChatTurnOutput>;
}

/// Lightweight graph-pack-only backend for `serve-small` dry-run / contract checks when no
/// model weights are attached yet.
pub struct PackOnlySmallBackend {
    pub model: String,
    pub form: String,
    pub nano_embedded: bool,
}

impl PackOnlySmallBackend {
    pub fn new(model: impl Into<String>, form: impl Into<String>, nano_embedded: bool) -> Self {
        Self {
            model: model.into(),
            form: form.into(),
            nano_embedded,
        }
    }
}

impl SmallBackend for PackOnlySmallBackend {
    fn health_info(&self, pack: &ChartPack, device_label: &str) -> SmallHealthInfo {
        let mut heads: Vec<String> = pack
            .switch
            .rows
            .iter()
            .map(|r| r.head.clone())
            .collect();
        heads.sort();
        heads.dedup();
        SmallHealthInfo {
            model: self.model.clone(),
            form: self.form.clone(),
            dual_final: vec!["reasoning".into(), "deterministic".into()],
            graph_pack_version: pack.switch.version.clone(),
            nano_embedded: self.nano_embedded,
            active_heads: heads,
            active_substrates: vec![
                "decide-switch".into(),
                "triggers".into(),
                "journal_facts".into(),
                "waking.graph".into(),
                "loop_dance.graph".into(),
            ],
            device: device_label.to_string(),
        }
    }

    fn eval_decide(&self, _req: &SmallDecideRequest, _pack: &ChartPack) -> Result<SmallDecideEval> {
        Ok(SmallDecideEval::default())
    }

    fn probe_mode(&self, req: &SmallChatRequest, pack: &ChartPack) -> Result<SmallModeProbe> {
        let text = req.joined_text();
        let jf = pack.triggers.extract_journal_facts(&text);
        Ok(SmallModeProbe {
            signals: NanoModeSignals {
                journal_facts: jf,
                explicit_think_requested: prompt_requests_thinking(&text),
                coding_or_tool_intent: prompt_is_coding_or_tool(
                    &text,
                    req.tool_required,
                    req.has_tool_context,
                ),
                ..Default::default()
            },
            nano_sure: 0.0,
            mode_tree_failed: false,
            tool_tree_failed: false,
        })
    }

    fn eval_chat_turn(
        &self,
        req: &SmallChatRequest,
        plan: &ChatTurnPlan,
        _pack: &ChartPack,
    ) -> Result<SmallChatTurnOutput> {
        let last = req
            .messages
            .last()
            .map(|m| m.content.as_str())
            .unwrap_or("");
        let prompt_tokens = req.joined_text().split_whitespace().count();
        let content = format!(
            "[pack-only:branch={}:budget={}] {}",
            plan.branch.as_str(),
            plan.loop_budget,
            last
        );
        let completion_tokens = content.split_whitespace().count();
        Ok(SmallChatTurnOutput {
            content,
            pass_deltas: Vec::new(),
            critic_signals: CriticSignals::default(),
            critic_tree_failed: false,
            chord_g: 0.0,
            prompt_tokens,
            completion_tokens,
        })
    }
}

// ---------------------------------------------------------------------------
// Admission control & worker queue
// ---------------------------------------------------------------------------

struct AdmissionStats {
    in_flight: AtomicUsize,
    queue_depth: AtomicUsize,
    active_threads: AtomicUsize,
    rejected_503: AtomicUsize,
    timed_out_504: AtomicUsize,
    total_requests: AtomicUsize,
    completion_seq: AtomicU64,
}

impl AdmissionStats {
    fn new() -> Self {
        Self {
            in_flight: AtomicUsize::new(0),
            queue_depth: AtomicUsize::new(0),
            active_threads: AtomicUsize::new(0),
            rejected_503: AtomicUsize::new(0),
            timed_out_504: AtomicUsize::new(0),
            total_requests: AtomicUsize::new(0),
            completion_seq: AtomicU64::new(1),
        }
    }

    fn snapshot(&self, max_queue: usize) -> Value {
        json!({
            "in_flight": self.in_flight.load(Ordering::Relaxed),
            "queue_depth": self.queue_depth.load(Ordering::Relaxed),
            "max_queue": max_queue,
            "rejected_503": self.rejected_503.load(Ordering::Relaxed),
            "timed_out_504": self.timed_out_504.load(Ordering::Relaxed),
            "total_requests": self.total_requests.load(Ordering::Relaxed),
        })
    }
}

struct ThreadGuard {
    stats: Arc<AdmissionStats>,
}

impl Drop for ThreadGuard {
    fn drop(&mut self) {
        self.stats.active_threads.fetch_sub(1, Ordering::Relaxed);
    }
}

struct InFlightGuard {
    stats: Arc<AdmissionStats>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.stats.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

enum SmallWork {
    Decide(SmallDecideRequest),
    Chat(SmallChatRequest),
}

struct WorkItem {
    work: SmallWork,
    reply_tx: mpsc::SyncSender<(u16, Value)>,
    deadline: Instant,
}

/// Handle to a running `serve-small` HTTP server (supports ephemeral port `0` for tests).
pub struct SmallServerHandle {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
    worker_thread: Option<JoinHandle<()>>,
}

impl SmallServerHandle {
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.worker_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for SmallServerHandle {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

/// Spawn the pure-Rust `serve-small` HTTP/1.1 server on `cfg.host:cfg.port`.
pub fn spawn_small_server(
    pack: ChartPack,
    chord: SmallChord,
    backend: Arc<dyn SmallBackend>,
    cfg: ServeConfig,
) -> Result<SmallServerHandle> {
    cfg.validate()?;
    pack.validate()?;
    chord.validate()?;

    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .with_context(|| format!("serve-small: bind {bind_addr}"))?;
    let local_addr = listener.local_addr()?;
    listener
        .set_nonblocking(true)
        .context("serve-small: set_nonblocking on listener")?;

    let info = backend.health_info(&pack, &cfg.device_label);
    let health = Arc::new(json!({
        "state": "ready",
        "model": info.model,
        "form": info.form,
        "dual_final": info.dual_final,
        "graph_pack_version": info.graph_pack_version,
        "nano_embedded": info.nano_embedded,
        "active_heads": info.active_heads,
        "active_substrates": info.active_substrates,
        "device": info.device,
    }));

    let shutdown = Arc::new(AtomicBool::new(false));
    let stats = Arc::new(AdmissionStats::new());
    let (work_tx, work_rx) = mpsc::sync_channel::<WorkItem>(cfg.max_queue);

    let worker_stats = Arc::clone(&stats);
    let worker_shutdown = Arc::clone(&shutdown);
    let worker_pack = pack;
    let worker_chord = chord;
    let worker_backend = Arc::clone(&backend);
    let worker_model = info.model.clone();
    let worker_thread = thread::Builder::new()
        .name("small-serve-worker".to_string())
        .spawn(move || {
            loop {
                if worker_shutdown.load(Ordering::Acquire) {
                    break;
                }
                let item = match work_rx.recv_timeout(Duration::from_millis(ACCEPT_POLL_MS)) {
                    Ok(item) => item,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                };
                worker_stats.queue_depth.fetch_sub(1, Ordering::Relaxed);
                if Instant::now() >= item.deadline {
                    continue;
                }
                worker_stats.in_flight.fetch_add(1, Ordering::Relaxed);
                let _in_flight = InFlightGuard {
                    stats: Arc::clone(&worker_stats),
                };
                let resp = match catch_unwind(AssertUnwindSafe(|| match item.work {
                    SmallWork::Decide(req) => {
                        execute_decide(&req, &worker_pack, &worker_chord, worker_backend.as_ref())
                    }
                    SmallWork::Chat(req) => execute_chat(
                        &req,
                        &worker_pack,
                        &worker_chord,
                        worker_backend.as_ref(),
                        &worker_model,
                        worker_stats.completion_seq.fetch_add(1, Ordering::Relaxed),
                    ),
                })) {
                    Ok(r) => r,
                    Err(payload) => {
                        let detail = payload
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| payload.downcast_ref::<String>().map(|s| s.as_str()))
                            .unwrap_or("non-string panic");
                        eprintln!("serve-small: worker caught backend panic: {detail}");
                        (500, json!({"error": "internal server error"}))
                    }
                };
                let _ = item.reply_tx.try_send(resp);
            }
        })
        .context("spawn small-serve-worker thread")?;

    let accept_shutdown = Arc::clone(&shutdown);
    let accept_stats = Arc::clone(&stats);
    let accept_health = Arc::clone(&health);
    let accept_cfg = cfg.clone();
    let accept_thread = thread::Builder::new()
        .name("small-serve-accept".to_string())
        .spawn(move || {
            accept_loop(
                listener,
                work_tx,
                accept_health,
                accept_stats,
                accept_cfg,
                accept_shutdown,
            );
        })
        .context("spawn small-serve-accept thread")?;

    Ok(SmallServerHandle {
        addr: local_addr,
        shutdown,
        accept_thread: Some(accept_thread),
        worker_thread: Some(worker_thread),
    })
}

/// Blocking CLI entrypoint for `incubator serve-small` with graceful SIGINT/SIGTERM handling.
pub fn run_serve_small(
    pack: ChartPack,
    chord: SmallChord,
    backend: Arc<dyn SmallBackend>,
    cfg: ServeConfig,
) -> Result<()> {
    let handle = spawn_small_server(pack, chord, backend, cfg.clone())?;
    let term = Arc::new(AtomicBool::new(false));
    let _ = signal_hook::flag::register(signal_hook::consts::SIGINT, Arc::clone(&term));
    let _ = signal_hook::flag::register(signal_hook::consts::SIGTERM, Arc::clone(&term));

    eprintln!(
        "serve-small: READY on http://{} (device={}, max_queue={}, max_body_bytes={})",
        handle.addr(),
        cfg.device_label,
        cfg.max_queue,
        cfg.max_body_bytes
    );

    while !term.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(50));
    }
    eprintln!("serve-small: shutting down gracefully...");
    handle.shutdown();
    Ok(())
}

fn accept_loop(
    listener: TcpListener,
    work_tx: mpsc::SyncSender<WorkItem>,
    health: Arc<Value>,
    stats: Arc<AdmissionStats>,
    cfg: ServeConfig,
    shutdown: Arc<AtomicBool>,
) {
    let max_threads = cfg.max_threads();
    while !shutdown.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((mut stream, _peer)) => {
                // BSD/macOS inherits O_NONBLOCK from the non-blocking TcpListener;
                // restore blocking mode immediately so read/write timeouts behave cleanly.
                let _ = stream.set_nonblocking(false);
                let prev = stats.active_threads.fetch_add(1, Ordering::Relaxed);
                if prev >= max_threads {
                    stats.active_threads.fetch_sub(1, Ordering::Relaxed);
                    stats.rejected_503.fetch_add(1, Ordering::Relaxed);
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(50)));
                    let _ = send_json_opts(
                        &mut stream,
                        503,
                        &json!({"error": "server overloaded; retry shortly"}),
                        &[("Retry-After", "1")],
                        false,
                    );
                    continue;
                }
                let tx = work_tx.clone();
                let h = Arc::clone(&health);
                let st = Arc::clone(&stats);
                let c = cfg.clone();
                let sh = Arc::clone(&shutdown);
                if thread::Builder::new()
                    .name("small-serve-conn".to_string())
                    .spawn(move || {
                        let _guard = ThreadGuard { stats: Arc::clone(&st) };
                        handle_connection(stream, &tx, &h, &st, &c, &sh);
                    })
                    .is_err()
                {
                    stats.active_threads.fetch_sub(1, Ordering::Relaxed);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(ACCEPT_POLL_MS));
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                if shutdown.load(Ordering::Relaxed) {
                    break;
                }
                thread::sleep(Duration::from_millis(ACCEPT_POLL_MS));
            }
        }
    }
    drop(work_tx);
}

// ---------------------------------------------------------------------------
// Request dispatch & parsing
// ---------------------------------------------------------------------------

fn handle_connection(
    mut stream: TcpStream,
    work_tx: &mpsc::SyncSender<WorkItem>,
    health: &Value,
    stats: &AdmissionStats,
    cfg: &ServeConfig,
    shutdown: &AtomicBool,
) {
    let deadline = Instant::now() + Duration::from_millis(cfg.timeout_ms);
    let req = match read_http_request(&mut stream, cfg, deadline) {
        Ok(r) => r,
        Err(HttpParseError::IoClosed) => return,
        Err(HttpParseError::Status(code, msg, hdrs)) => {
            let _ = send_json(&mut stream, code, &json!({"error": msg}), &hdrs);
            return;
        }
    };

    match req.path.as_str() {
        "/health" | "/v1/health" => {
            if req.method != "GET" {
                let _ = send_json(
                    &mut stream,
                    405,
                    &json!({"error": "method not allowed; expected GET"}),
                    &[("Allow", "GET")],
                );
                return;
            }
            let _ = send_json(&mut stream, 200, health, &[]);
        }
        "/admission" | "/v1/admission" => {
            if req.method != "GET" {
                let _ = send_json(
                    &mut stream,
                    405,
                    &json!({"error": "method not allowed; expected GET"}),
                    &[("Allow", "GET")],
                );
                return;
            }
            let _ = send_json(&mut stream, 200, &stats.snapshot(cfg.max_queue), &[]);
        }
        "/v1/decide" | "/decide" | "/v1/advise" => {
            if req.method != "POST" {
                let _ = send_json(
                    &mut stream,
                    405,
                    &json!({"error": "method not allowed; expected POST"}),
                    &[("Allow", "POST")],
                );
                return;
            }
            let parsed = match parse_decide_body(&req.body) {
                Ok(r) => r,
                Err(msg) => {
                    let _ = send_json(&mut stream, 400, &json!({"error": msg}), &[]);
                    return;
                }
            };
            dispatch_work(
                &mut stream,
                SmallWork::Decide(parsed),
                work_tx,
                stats,
                deadline,
                shutdown,
            );
        }
        "/v1/chat/completions" => {
            if req.method != "POST" {
                let _ = send_json(
                    &mut stream,
                    405,
                    &json!({"error": "method not allowed; expected POST"}),
                    &[("Allow", "POST")],
                );
                return;
            }
            let parsed = match parse_chat_body(&req.body) {
                Ok(r) => r,
                Err(msg) => {
                    let _ = send_json(&mut stream, 400, &json!({"error": msg}), &[]);
                    return;
                }
            };
            dispatch_work(
                &mut stream,
                SmallWork::Chat(parsed),
                work_tx,
                stats,
                deadline,
                shutdown,
            );
        }
        _ => {
            let _ = send_json(
                &mut stream,
                404,
                &json!({"error": format!("unknown path {}", req.path)}),
                &[],
            );
        }
    }
}

fn dispatch_work(
    stream: &mut TcpStream,
    work: SmallWork,
    work_tx: &mpsc::SyncSender<WorkItem>,
    stats: &AdmissionStats,
    deadline: Instant,
    shutdown: &AtomicBool,
) {
    if shutdown.load(Ordering::Relaxed) {
        let _ = send_json(stream, 503, &json!({"error": "server shutting down"}), &[]);
        return;
    }
    stats.total_requests.fetch_add(1, Ordering::Relaxed);
    let (reply_tx, reply_rx) = mpsc::sync_channel::<(u16, Value)>(1);
    stats.queue_depth.fetch_add(1, Ordering::Relaxed);
    let item = WorkItem {
        work,
        reply_tx,
        deadline,
    };
    if let Err(e) = work_tx.try_send(item) {
        stats.queue_depth.fetch_sub(1, Ordering::Relaxed);
        stats.rejected_503.fetch_add(1, Ordering::Relaxed);
        let msg = match e {
            mpsc::TrySendError::Full(_) => "inference queue full; retry shortly",
            mpsc::TrySendError::Disconnected(_) => "inference worker unavailable",
        };
        let _ = send_json(stream, 503, &json!({"error": msg}), &[("Retry-After", "1")]);
        return;
    }

    let Some(wait) = remaining_until(deadline) else {
        stats.timed_out_504.fetch_add(1, Ordering::Relaxed);
        let _ = send_json(stream, 504, &json!({"error": "request timed out"}), &[]);
        return;
    };
    match reply_rx.recv_timeout(wait) {
        Ok((code, body)) => {
            let _ = send_json(stream, code, &body, &[]);
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            stats.timed_out_504.fetch_add(1, Ordering::Relaxed);
            let _ = send_json(stream, 504, &json!({"error": "inference timed out"}), &[]);
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            let _ = send_json(stream, 503, &json!({"error": "inference worker stopped"}), &[]);
        }
    }
}

fn parse_bool_field(obj: &serde_json::Map<String, Value>, key: &str, default: bool) -> std::result::Result<bool, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("{key} must be a boolean")),
    }
}

fn parse_decide_body(raw: &[u8]) -> std::result::Result<SmallDecideRequest, String> {
    let v: Value = serde_json::from_slice(raw).map_err(|e| format!("invalid JSON body: {e}"))?;
    let obj = v.as_object().ok_or_else(|| "JSON body must be an object".to_string())?;

    let use_name = obj
        .get("use")
        .and_then(|x| x.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "non-empty string field 'use' is required".to_string())?
        .to_string();
    let kind = obj
        .get("kind")
        .and_then(|x| x.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "non-empty string field 'kind' is required".to_string())?
        .to_string();
    let state = match obj.get("state") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err("'state' must be a string".to_string()),
    };
    let ask = match obj.get("ask").or_else(|| obj.get("instructions")) {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err("'ask' must be a string".to_string()),
    };
    let criteria = match obj.get("criteria") {
        None | Some(Value::Null) => None,
        Some(Value::Array(arr)) => {
            if kind == "choice" && arr.len() < 2 {
                return Err("choice 'criteria' must contain at least 2 options".to_string());
            }
            obj.get("criteria").cloned()
        }
        Some(Value::Object(map)) => {
            if kind == "choice" && map.len() < 2 {
                return Err("choice 'criteria' must contain at least 2 options".to_string());
            }
            obj.get("criteria").cloned()
        }
        Some(_) => return Err("'criteria' must be an array or object".to_string()),
    };
    let temps = match obj.get("temps") {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) => {
            for (k, tv) in m {
                if tv.is_null() {
                    continue;
                }
                let Some(t) = tv.as_f64() else {
                    return Err(format!("temps.{k} must be a finite number > 0"));
                };
                if !t.is_finite() || t <= 0.0 {
                    return Err(format!("temps.{k} must be a finite number > 0"));
                }
            }
            Some(m.clone())
        }
        Some(_) => return Err("'temps' must be an object".to_string()),
    };
    let tool_required = parse_bool_field(obj, "tool_required", false)?;
    let offers_none = parse_bool_field(obj, "offers_none", true)?;
    let chord_enabled = parse_bool_field(obj, "chord_enabled", true)?;

    Ok(SmallDecideRequest {
        use_name,
        kind,
        state,
        ask,
        criteria,
        temps,
        tool_required,
        offers_none,
        chord_enabled,
    })
}

fn parse_chat_body(raw: &[u8]) -> std::result::Result<SmallChatRequest, String> {
    let v: Value = serde_json::from_slice(raw).map_err(|e| format!("invalid JSON body: {e}"))?;
    let obj = v.as_object().ok_or_else(|| "JSON body must be an object".to_string())?;

    let model = match obj.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
        Some(_) => return Err("'model' must be a non-empty string".to_string()),
    };

    let msgs_val = obj
        .get("messages")
        .and_then(|x| x.as_array())
        .filter(|a| !a.is_empty())
        .ok_or_else(|| "non-empty 'messages' array is required".to_string())?;
    let mut messages = Vec::with_capacity(msgs_val.len());
    for (i, mv) in msgs_val.iter().enumerate() {
        let mo = mv
            .as_object()
            .ok_or_else(|| format!("messages[{i}] must be an object"))?;
        let role = mo
            .get("role")
            .and_then(|x| x.as_str())
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| format!("messages[{i}].role must be a non-empty string"))?
            .to_string();
        let content = mo
            .get("content")
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("messages[{i}].content must be a string"))?
            .to_string();
        messages.push(ChatMessage { role, content });
    }

    let explicit_mode = match obj.get("explicit_mode") {
        None | Some(Value::Null) => FinalMode::Auto,
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "auto" => FinalMode::Auto,
            "reasoning" => FinalMode::Reasoning,
            "deterministic" => FinalMode::Deterministic,
            other => {
                return Err(format!(
                    "invalid explicit_mode {other:?}; expected auto|reasoning|deterministic"
                ));
            }
        },
        Some(_) => return Err("'explicit_mode' must be a string".to_string()),
    };

    let reasoning_effort = match obj.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let norm = s.trim().to_ascii_lowercase();
            if norm.is_empty() {
                return Err(
                    "invalid reasoning_effort \"\"; expected none|low|medium|high".to_string(),
                );
            } else if FinalMode::branch_from_effort(&norm).is_some() {
                Some(norm)
            } else {
                return Err(format!(
                    "invalid reasoning_effort {s:?}; expected none|low|medium|high"
                ));
            }
        }
        Some(_) => return Err("'reasoning_effort' must be a string".to_string()),
    };

    let tool_required = parse_bool_field(obj, "tool_required", false)?;
    let has_tool_context = match obj.get("tools") {
        None | Some(Value::Null) => tool_required,
        Some(Value::Array(a)) => !a.is_empty() || tool_required,
        Some(_) => return Err("'tools' must be an array".to_string()),
    };

    let max_tokens = match obj.get("max_tokens") {
        None | Some(Value::Null) => None,
        Some(x) => {
            let n = x
                .as_u64()
                .filter(|&v| v > 0)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| "'max_tokens' must be a positive integer".to_string())?;
            Some(n)
        }
    };
    let temperature = match obj.get("temperature") {
        None | Some(Value::Null) => None,
        Some(x) => {
            let t = x
                .as_f64()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| "'temperature' must be a finite number >= 0".to_string())?;
            Some(t)
        }
    };

    Ok(SmallChatRequest {
        model,
        messages,
        explicit_mode,
        reasoning_effort,
        tool_required,
        has_tool_context,
        max_tokens,
        temperature,
    })
}

// ---------------------------------------------------------------------------
// Core execution: /v1/decide & /v1/chat/completions
// ---------------------------------------------------------------------------

fn wake_status_str(s: WakeStatus) -> &'static str {
    match s {
        WakeStatus::Answered => "answered",
        WakeStatus::Unrouted => "unrouted",
        WakeStatus::Torn => "torn",
    }
}

fn execute_decide(
    req: &SmallDecideRequest,
    pack: &ChartPack,
    chord: &SmallChord,
    backend: &dyn SmallBackend,
) -> (u16, Value) {
    let eval = match backend.eval_decide(req, pack) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("serve-small: decide backend error: {e:#}");
            return (500, json!({"error": "internal server error"}));
        }
    };

    let mut chord_probs: Option<BTreeMap<String, f64>> = None;
    let mut chord_g_computed = 0.0f64;
    if req.chord_enabled {
        if let Some(ci) = &eval.chord_inputs {
            match chord.fuse_probs(
                &ci.small_probs,
                &ci.nano_probs,
                &ci.small_h_proj,
                &ci.nano_h_proj,
            ) {
                Ok(fused) => {
                    chord_g_computed = fused.gate_g;
                    chord_probs = Some(fused.probs);
                }
                Err(e) => {
                    eprintln!("serve-small: chord fusion error: {e:#}");
                    return (500, json!({"error": "internal server error"}));
                }
            }
        }
    }

    let outcome = pack.run_decide(&DecideInput {
        use_name: req.use_name.clone(),
        kind: req.kind.clone(),
        state: req.state.clone(),
        tool_required: req.tool_required,
        offers_none: req.offers_none,
        head_probs: eval.head_probs,
        head_verdict: eval.head_verdict,
        head_failed: eval.head_failed,
        chord_probs,
        chord_enabled: req.chord_enabled,
    });

    let chord_g = if outcome.used_chord { chord_g_computed } else { 0.0 };
    let http_code = match outcome.status {
        WakeStatus::Answered | WakeStatus::Unrouted => 200,
        WakeStatus::Torn => 500,
    };

    let body = json!({
        "status": wake_status_str(outcome.status),
        "use": req.use_name,
        "kind": req.kind,
        "verdict": outcome.verdict,
        "probs": outcome.probs,
        "confidence": outcome.confidence,
        "sure": outcome.sure,
        "used_chord": outcome.used_chord,
        "chord_g": chord_g,
        "journal_facts": outcome.journal_facts,
        "why": outcome.why,
        "graph_trace": outcome.trace,
    });
    (http_code, body)
}

fn execute_chat(
    req: &SmallChatRequest,
    pack: &ChartPack,
    chord: &SmallChord,
    backend: &dyn SmallBackend,
    default_model: &str,
    seq: u64,
) -> (u16, Value) {
    let probe = match backend.probe_mode(req, pack) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("serve-small: pre-wake mode probe error: {e:#}");
            return (500, json!({"error": "internal server error"}));
        }
    };

    if probe.mode_tree_failed || probe.tool_tree_failed {
        let dance = pack.run_loop_dance(&LoopDanceInput {
            explicit_mode: req.explicit_mode,
            reasoning_effort: req.reasoning_effort.clone(),
            state: req.joined_text(),
            has_tool_context: req.has_tool_context,
            tool_required: req.tool_required,
            mode_tree_failed: probe.mode_tree_failed,
            tool_tree_failed: probe.tool_tree_failed,
            ..LoopDanceInput::default()
        });
        return (
            500,
            json!({
                "error": dance.why.unwrap_or_else(|| "pre-wake tree failed".into()),
                "graph_trace": dance.trace,
            }),
        );
    }

    let effective_fixed_k = backend
        .fixed_loop_passes()
        .or(chord.mode_router.fixed_loop_passes);
    let decision = match chord.mode_router.route_with_fixed_loop_passes(
        req.explicit_mode,
        req.reasoning_effort.as_deref(),
        &probe.signals,
        effective_fixed_k,
    ) {
        Ok(d) => d,
        Err(e) => {
            return (400, json!({"error": format!("mode routing error: {e}")}));
        }
    };

    if !probe.nano_sure.is_finite() {
        eprintln!("serve-small: non-finite nano_sure from pre-wake probe");
        return (500, json!({"error": "internal server error"}));
    }

    if !backend.supports_chat_generation() {
        return (
            501,
            json!({
                "error": "small generative weights not mounted",
                "pre_wake": {
                    "final_branch": decision.branch.as_str(),
                    "auto_routed": decision.auto_routed,
                    "loop_budget": decision.loop_budget,
                    "nano_sure": probe.nano_sure,
                    "journal_facts": probe.signals.journal_facts,
                },
            }),
        );
    }

    // Attempt 1 on selected (branch, loop_budget)
    let plan1 = ChatTurnPlan {
        branch: decision.branch,
        loop_budget: decision.loop_budget,
        attempt: 0,
        auto_routed: decision.auto_routed,
        tool_required: req.tool_required,
    };
    let turn1 = match backend.eval_chat_turn(req, &plan1, pack) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("serve-small: chat backend error on attempt 1: {e:#}");
            return (500, json!({"error": "internal server error"}));
        }
    };

    let mut critic_per_attempt = vec![turn1.critic_signals.clone()];
    let mut final_turn = turn1;
    let mut critic_failed = final_turn.critic_tree_failed;

    // Bounded partner_critic escalation: Deterministic -> Reasoning (max_escalations from pack)
    let journal_down = pack.triggers.extract_journal_facts(&req.joined_text()).journal_state == JournalState::Down;
    let needs_escalation = !critic_failed
        && decision.branch == FinalBranch::Deterministic
        && pack.max_escalations > 0
        && (final_turn.critic_signals.tool_contract_tear
            || final_turn.critic_signals.negation_mismatch
            || final_turn.critic_signals.silent_stall
            || journal_down);

    let mut combined_pass_deltas = final_turn.pass_deltas.clone();
    if needs_escalation {
        let plan2 = ChatTurnPlan {
            branch: FinalBranch::Reasoning,
            loop_budget: effective_fixed_k.unwrap_or(3).max(1),
            attempt: 1,
            auto_routed: decision.auto_routed,
            tool_required: req.tool_required,
        };
        match backend.eval_chat_turn(req, &plan2, pack) {
            Ok(turn2) => {
                critic_per_attempt.push(turn2.critic_signals.clone());
                critic_failed = turn2.critic_tree_failed;
                combined_pass_deltas = turn2.pass_deltas.clone();
                final_turn = turn2;
            }
            Err(e) => {
                eprintln!("serve-small: chat backend error on escalated attempt: {e:#}");
                return (500, json!({"error": "internal server error"}));
            }
        }
    }

    let dance = pack.run_loop_dance(&LoopDanceInput {
        explicit_mode: req.explicit_mode,
        reasoning_effort: req.reasoning_effort.clone(),
        state: req.joined_text(),
        has_tool_context: req.has_tool_context,
        tool_required: req.tool_required,
        mode_probe: decision.mode_probe,
        mode_tree_failed: false,
        tool_tree_failed: false,
        critic_signals_per_attempt: critic_per_attempt,
        critic_tree_failed: critic_failed,
        pass_deltas: combined_pass_deltas,
        eps_halt: 0.02,
        fixed_loop_passes: effective_fixed_k,
    });

    if dance.status != WakeStatus::Answered {
        return (
            500,
            json!({
                "error": dance.why.unwrap_or_else(|| "loop_dance ended torn".into()),
                "graph_trace": dance.trace,
            }),
        );
    }

    if !probe.nano_sure.is_finite() || !final_turn.chord_g.is_finite() {
        eprintln!(
            "serve-small: non-finite telemetry from backend (nano_sure={}, chord_g={})",
            probe.nano_sure, final_turn.chord_g
        );
        return (500, json!({"error": "internal server error"}));
    }

    let branch_str = dance
        .final_branch
        .unwrap_or(decision.branch)
        .as_str();
    let model_name = req.model.as_deref().unwrap_or(default_model);

    let body = json!({
        "id": format!("chatcmpl-small-{seq}"),
        "object": "chat.completion",
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": final_turn.content,
            },
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": final_turn.prompt_tokens,
            "completion_tokens": final_turn.completion_tokens,
            "total_tokens": final_turn.prompt_tokens.saturating_add(final_turn.completion_tokens),
        },
        "final_branch": branch_str,
        "auto_routed": dance.auto_routed,
        "loop_passes_used": dance.loop_passes_used,
        "escalations": dance.escalations,
        "escalation_capped": dance.escalation_capped,
        "nano_sure": probe.nano_sure,
        "chord_g": final_turn.chord_g,
        "graph_trace": dance.trace,
    });
    (200, body)
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};

    use super::*;
    use crate::small::chord::ChordGateConfig;

    fn test_harmony_pack() -> ChartPack {
        let mut m = BTreeMap::new();
        m.insert(
            "decide-switch.json".into(),
            json!({
                "id": "small-harmony-decide-switch",
                "version": "v1.0.0-test",
                "form": "chord",
                "fast_path_sure_floor": 2.772589,
                "rows": [
                    { "use": "want_look", "kind": "choice", "subtree": "which_tool.tree", "head": "which_tool" },
                    { "use": "well_trim", "kind": "noul", "subtree": "noul.tree", "head": "noul_pairm" }
                ]
            }),
        );
        m.insert(
            "triggers.json".into(),
            json!({ "version": "v1.0.0-test", "outage": ["oom-killed"], "calm": [] }),
        );
        m.insert(
            "waking.graph.json".into(),
            json!({
                "id": "small-harmony-waking",
                "version": "v1.0.0-test",
                "initial": "classify",
                "meta": { "fast_path_sure_floor": 2.772589 },
                "states": {
                    "classify": { "always": [{ "guard": "isChatCompletion", "target": "loop_dance" }, { "guard": "unrouted", "target": "unrouted" }, { "target": "dispatch_subtree" }] },
                    "loop_dance": { "invoke": { "src": "loop_dance.graph", "onDone": { "target": "answered" }, "onError": { "target": "torn" } } },
                    "dispatch_subtree": {
                        "always": [
                            { "guard": { "type": "subtreeIs", "params": { "subtree": "which_tool.tree" } }, "target": "which_tool" },
                            { "guard": { "type": "subtreeIs", "params": { "subtree": "noul.tree" } }, "target": "noul" },
                            { "target": "torn" }
                        ]
                    },
                    "which_tool": { "invoke": { "src": "which_tool.tree", "onDone": { "target": "answered" }, "onError": { "target": "torn" } } },
                    "noul": { "invoke": { "src": "noul.tree", "onDone": { "target": "answered" }, "onError": { "target": "torn" } } },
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
                "version": "v1.0.0-test",
                "initial": "pre_wake",
                "meta": { "max_escalations": 1 },
                "states": {
                    "pre_wake": { "invoke": { "src": "mode_select.tree", "onDone": { "target": "tool_guard_check" }, "onError": { "target": "torn" } } },
                    "tool_guard_check": {
                        "always": [
                            { "guard": "treeFailed", "target": "torn" },
                            { "guard": "hasToolContext", "target": "tool_guard" },
                            { "target": "trunk_pass" }
                        ]
                    },
                    "tool_guard": { "invoke": { "src": "which_tool.tree", "onDone": { "target": "tool_guard_read" }, "onError": { "target": "torn" } } },
                    "tool_guard_read": {
                        "always": [
                            { "guard": "treeFailed", "target": "torn" },
                            { "target": "trunk_pass" }
                        ]
                    },
                    "trunk_pass": { "always": [{ "target": "post_turn" }] },
                    "post_turn": { "invoke": { "src": "partner_critic.tree", "onDone": { "target": "critic_read" }, "onError": { "target": "torn" } } },
                    "critic_read": {
                        "always": [
                            { "guard": "treeFailed", "target": "torn" },
                            { "guard": "criticPassed", "target": "done" },
                            { "guard": "canEscalateToReasoning", "target": "escalate_to_reasoning" },
                            { "target": "done" }
                        ]
                    },
                    "escalate_to_reasoning": { "always": [{ "target": "trunk_pass" }] },
                    "done": { "type": "final" },
                    "torn": { "type": "final" }
                }
            }),
        );
        m.insert(
            "mode_select.tree.json".into(),
            json!({
                "id": "small-mode-select",
                "version": "v1.0.0-test",
                "initial": "check_explicit",
                "states": {
                    "check_explicit": { "always": [{ "target": "done" }] },
                    "done": { "type": "final" }
                }
            }),
        );
        m.insert(
            "partner_critic.tree.json".into(),
            json!({
                "id": "small-partner-critic",
                "version": "v1.0.0-test",
                "initial": "inspect_turn",
                "states": {
                    "inspect_turn": { "always": [{ "target": "clear" }] },
                    "clear": { "type": "final" }
                }
            }),
        );
        m.insert(
            "which_tool.tree.json".into(),
            json!({
                "id": "small-harmony-which-tool",
                "version": "v1.0.0-test",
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
        m.insert(
            "noul.tree.json".into(),
            json!({
                "id": "small-harmony-noul",
                "version": "v1.0.0-test",
                "initial": "ask",
                "states": {
                    "ask": { "invoke": { "src": "head", "onDone": { "target": "done" }, "onError": { "target": "failed" } } },
                    "done": { "type": "final" },
                    "failed": { "type": "final" }
                }
            }),
        );
        ChartPack::from_json_map(m).unwrap()
    }

    struct MockHarmonyBackend;

    impl SmallBackend for MockHarmonyBackend {
        fn health_info(&self, pack: &ChartPack, device_label: &str) -> SmallHealthInfo {
            SmallHealthInfo {
                model: "small-harmony-mock".into(),
                form: "chord".into(),
                dual_final: vec!["reasoning".into(), "deterministic".into()],
                graph_pack_version: pack.switch.version.clone(),
                nano_embedded: true,
                active_heads: vec!["which_tool".into(), "noul_pairm".into()],
                active_substrates: vec!["journal_facts".into(), "triggers".into()],
                device: device_label.to_string(),
            }
        }

        fn eval_decide(&self, req: &SmallDecideRequest, _pack: &ChartPack) -> Result<SmallDecideEval> {
            if req.state.contains("FAST_CLEAR") {
                let mut probs = BTreeMap::new();
                probs.insert("yes".into(), 0.98);
                probs.insert("no".into(), 0.02);
                return Ok(SmallDecideEval {
                    head_probs: Some(probs),
                    ..Default::default()
                });
            }
            if req.state.contains("CHORD_NEEDED") {
                let mut nano_unsure = BTreeMap::new();
                nano_unsure.insert("yes".into(), 0.54);
                nano_unsure.insert("no".into(), 0.46);
                let mut small_clear = BTreeMap::new();
                small_clear.insert("yes".into(), 0.96);
                small_clear.insert("no".into(), 0.04);
                return Ok(SmallDecideEval {
                    head_probs: Some(nano_unsure.clone()),
                    chord_inputs: Some(ChordFusionInputs {
                        small_probs: small_clear,
                        nano_probs: nano_unsure,
                        small_h_proj: vec![0.1; 4],
                        nano_h_proj: vec![-0.1; 4],
                    }),
                    ..Default::default()
                });
            }
            if req.use_name == "want_look" {
                let mut probs = BTreeMap::new();
                probs.insert("none".into(), 0.80);
                probs.insert("make".into(), 0.19);
                probs.insert("look".into(), 0.01);
                return Ok(SmallDecideEval {
                    head_probs: Some(probs),
                    ..Default::default()
                });
            }
            Ok(SmallDecideEval::default())
        }

        fn probe_mode(&self, req: &SmallChatRequest, pack: &ChartPack) -> Result<SmallModeProbe> {
            let txt = req.joined_text();
            let jf = pack.triggers.extract_journal_facts(&txt);
            let mut sig = NanoModeSignals {
                journal_facts: jf,
                explicit_think_requested: prompt_requests_thinking(&txt),
                coding_or_tool_intent: prompt_is_coding_or_tool(
                    &txt,
                    req.tool_required,
                    req.has_tool_context,
                ),
                ..Default::default()
            };
            if txt.contains("DEEP_PLAN") {
                sig.route_depth = 0.90;
            } else {
                sig.direct_json_requested = true;
            }
            Ok(SmallModeProbe {
                signals: sig,
                nano_sure: 3.4,
                mode_tree_failed: false,
                tool_tree_failed: false,
            })
        }

        fn eval_chat_turn(
            &self,
            req: &SmallChatRequest,
            plan: &ChatTurnPlan,
            _pack: &ChartPack,
        ) -> Result<SmallChatTurnOutput> {
            let txt = req.joined_text();
            if txt.contains("PANIC_NOW") {
                panic!("simulated backend panic with /secret/internal/path");
            }
            if txt.contains("ERR_NOW") {
                anyhow::bail!("simulated backend io error at /secret/internal/path");
            }
            let trigger_escalate = txt.contains("TRIGGER_ESCALATE") && plan.attempt == 0;
            let trigger_always_bad = txt.contains("ALWAYS_BAD_CRITIC");
            let critic = CriticSignals {
                tool_contract_tear: trigger_escalate || trigger_always_bad,
                ..Default::default()
            };
            Ok(SmallChatTurnOutput {
                content: format!(
                    "reply:branch={}:attempt={}:budget={}",
                    plan.branch.as_str(),
                    plan.attempt,
                    plan.loop_budget
                ),
                pass_deltas: vec![0.10, 0.05],
                critic_signals: critic,
                critic_tree_failed: false,
                chord_g: 0.00247,
                prompt_tokens: 12,
                completion_tokens: 6,
            })
        }
    }

    fn http_raw(addr: SocketAddr, raw: &[u8]) -> (u16, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(raw).unwrap();
        let mut resp = Vec::new();
        let _ = s.read_to_end(&mut resp);
        let text = String::from_utf8_lossy(&resp).into_owned();
        let status = text
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(0);
        let body = text
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_string())
            .unwrap_or_default();
        (status, body)
    }

    fn http_req(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, Value) {
        let payload = body.unwrap_or("");
        let raw = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        let (code, b) = http_raw(addr, raw.as_bytes());
        let val = serde_json::from_str(&b).unwrap_or_else(|_| json!({"raw": b}));
        (code, val)
    }

    #[test]
    fn serve_small_live_http_endpoints_modes_escalation_and_guards() {
        let pack = test_harmony_pack();
        let gate_cfg = ChordGateConfig {
            small_proj_dim: 4,
            nano_proj_dim: 4,
            ..Default::default()
        };
        let chord = SmallChord::zero_init(gate_cfg, 4, &["scope"]).unwrap();
        let cfg = ServeConfig {
            host: "127.0.0.1".into(),
            port: 0,
            device_label: "cpu".into(),
            max_body_bytes: 4096,
            max_queue: 8,
            timeout_ms: 5000,
        };
        let srv = spawn_small_server(pack, chord, Arc::new(MockHarmonyBackend), cfg).unwrap();
        let addr = srv.addr();

        // 1. GET /health
        let (code, h) = http_req(addr, "GET", "/health", None);
        assert_eq!(code, 200);
        assert_eq!(h["state"], "ready");
        assert_eq!(h["form"], "chord");
        assert_eq!(h["dual_final"], json!(["reasoning", "deterministic"]));
        assert_eq!(h["graph_pack_version"], "v1.0.0-test");
        assert_eq!(h["nano_embedded"], true);

        // 2. Explicit explicit_mode = "deterministic" -> K=1, auto_routed=false
        let (code, det) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"DEEP_PLAN"}],"explicit_mode":"deterministic"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(det["final_branch"], "deterministic");
        assert_eq!(det["auto_routed"], false);
        assert_eq!(det["loop_passes_used"], 1);
        assert_eq!(det["escalations"], 0);

        // 3. Explicit explicit_mode = "reasoning" -> K=3, auto_routed=false
        let (code, reas) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"simple json"}],"explicit_mode":"reasoning"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(reas["final_branch"], "reasoning");
        assert_eq!(reas["auto_routed"], false);
        assert_eq!(reas["loop_passes_used"], 3);

        // 4. OpenAI reasoning_effort = "none" -> deterministic, auto_routed=false
        let (code, eff) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"DEEP_PLAN"}],"reasoning_effort":"none"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(eff["final_branch"], "deterministic");
        assert_eq!(eff["auto_routed"], false);

        // 5. Auto mode routes DEEP_PLAN, "think step by step", coding/SWE, and tool_required -> reasoning;
        //    simple direct JSON -> deterministic
        let (code, auto_r) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"DEEP_PLAN"}],"explicit_mode":"auto"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(auto_r["final_branch"], "reasoning");
        assert_eq!(auto_r["auto_routed"], true);

        let (code, auto_think) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"Please think step by step about 17 * 23"}],"explicit_mode":"auto"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(auto_think["final_branch"], "reasoning");
        assert_eq!(auto_think["auto_routed"], true);
        assert_eq!(auto_think["loop_passes_used"], 3);

        let (code, auto_code) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"Fix the panic in src/lib.rs and add a unit test"}],"explicit_mode":"auto"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(auto_code["final_branch"], "reasoning");
        assert_eq!(auto_code["auto_routed"], true);

        let (code, auto_tool) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"emit json"}],"explicit_mode":"auto","tool_required":true}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(auto_tool["final_branch"], "reasoning");
        assert_eq!(auto_tool["auto_routed"], true);

        let (code, auto_d) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"emit json"}],"explicit_mode":"auto"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(auto_d["final_branch"], "deterministic");
        assert_eq!(auto_d["auto_routed"], true);

        // 6. partner_critic escalation from deterministic -> reasoning, capped at max_escalations=1
        let (code, esc) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"TRIGGER_ESCALATE"}],"explicit_mode":"auto"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(esc["final_branch"], "reasoning");
        assert_eq!(esc["escalations"], 1);
        assert_eq!(esc["escalation_capped"], false);
        assert!(esc["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .contains("branch=reasoning:attempt=1:budget=3"));
        let steps = esc["graph_trace"]["steps"].as_array().unwrap();
        assert!(steps.iter().any(|s| s == "escalate_to_reasoning"));

        // Even if critic flags on BOTH attempts, max_escalations=1 caps cleanly!
        let (code, cap) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"ALWAYS_BAD_CRITIC"}],"explicit_mode":"auto"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(cap["escalations"], 1);
        assert_eq!(cap["escalation_capped"], true);

        // 7. POST /v1/decide: fast-path (used_chord=false, chord_g=0) vs Chord fusion (used_chord=true, chord_g>0)
        let (code, fp) = http_req(
            addr,
            "POST",
            "/v1/decide",
            Some(r#"{"use":"well_trim","kind":"noul","state":"FAST_CLEAR"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(fp["status"], "answered");
        assert_eq!(fp["verdict"], "yes");
        assert_eq!(fp["used_chord"], false);
        assert_eq!(fp["chord_g"], 0.0);

        let (code, ch) = http_req(
            addr,
            "POST",
            "/v1/decide",
            Some(r#"{"use":"well_trim","kind":"noul","state":"CHORD_NEEDED"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(ch["status"], "answered");
        assert_eq!(ch["verdict"], "yes");
        assert_eq!(ch["used_chord"], true);
        assert!(ch["chord_g"].as_f64().unwrap() > 0.0);
        assert!(ch["sure"].as_f64().unwrap() > 2.7);

        // tool_required=true renormalizes over look/make and excludes none
        let (code, wt) = http_req(
            addr,
            "POST",
            "/v1/decide",
            Some(r#"{"use":"want_look","kind":"choice","state":"edit file","tool_required":true}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(wt["status"], "answered");
        assert_eq!(wt["verdict"], "make");

        // Unmapped (use, kind) -> unrouted with confidence 0.0
        let (code, un) = http_req(
            addr,
            "POST",
            "/v1/decide",
            Some(r#"{"use":"at_cut","kind":"noul","state":"retired"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(un["status"], "unrouted");
        assert_eq!(un["confidence"], 0.0);

        // Upfront /v1/decide validation: non-positive/non-numeric temps -> 400; choice criteria < 2 -> 400
        for bad_decide in [
            r#"{"use":"well_trim","kind":"noul","state":"hi","temps":{"noul":0}}"#,
            r#"{"use":"well_trim","kind":"noul","state":"hi","temps":{"noul":-1.5}}"#,
            r#"{"use":"well_trim","kind":"noul","state":"hi","temps":{"noul":"hot"}}"#,
            r#"{"use":"want_look","kind":"choice","state":"hi","criteria":["only_one"]}"#,
            r#"{"use":"want_look","kind":"choice","state":"hi","criteria":{}}"#,
        ] {
            let (code, _) = http_req(addr, "POST", "/v1/decide", Some(bad_decide));
            assert_eq!(code, 400, "expected 400 for {bad_decide}");
        }

        // 8. Guards: malformed JSON (400), invalid explicit_mode (400), invalid reasoning_effort (400),
        //    oversized body (413), wrong method (405), unknown path (404)
        let (code, _) = http_req(addr, "POST", "/v1/chat/completions", Some("{bad json"));
        assert_eq!(code, 400);
        let (code, _) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"hi"}],"explicit_mode":"turbo"}"#),
        );
        assert_eq!(code, 400);
        let (code, _) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"max"}"#),
        );
        assert_eq!(code, 400);
        // Whitespace-only reasoning_effort rejected with 400 (never silently ignored)
        let (code, _) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"   "}"#),
        );
        assert_eq!(code, 400);
        let huge = format!(r#"{{"messages":[{{"role":"user","content":"{}"}}]}}"#, "x".repeat(5000));
        let (code, _) = http_req(addr, "POST", "/v1/chat/completions", Some(&huge));
        assert_eq!(code, 413);
        let (code, _) = http_req(addr, "POST", "/health", Some("{}"));
        assert_eq!(code, 405);
        let (code, _) = http_req(addr, "GET", "/does-not-exist", None);
        assert_eq!(code, 404);

        // 8b. Backend Err and backend panic both return sanitized 500 (zero internal path leak),
        //     never leak in_flight, and leave worker alive for subsequent 200 requests!
        let (code, err_body) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"ERR_NOW"}],"explicit_mode":"deterministic"}"#),
        );
        assert_eq!(code, 500);
        assert_eq!(err_body["error"], "internal server error");

        let (code, panic_body) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"PANIC_NOW"}],"explicit_mode":"deterministic"}"#),
        );
        assert_eq!(code, 500);
        assert_eq!(panic_body["error"], "internal server error");

        let (code, after_panic) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"still alive"}],"explicit_mode":"deterministic"}"#),
        );
        assert_eq!(code, 200);
        assert_eq!(after_panic["final_branch"], "deterministic");

        // 9. GET /admission reports non-zero total_requests and in_flight == 0 after panic recovery
        let (code, adm) = http_req(addr, "GET", "/admission", None);
        assert_eq!(code, 200);
        assert_eq!(adm["in_flight"], 0);
        assert!(adm["total_requests"].as_u64().unwrap() >= 13);

        srv.shutdown();
    }
}
