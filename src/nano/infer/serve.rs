// SPDX-License-Identifier: Apache-2.0
//! Standalone pure-Rust HTTP/1.1 server for Nano v2 (`incubator serve-nano`).
//!
//! Zero external HTTP framework dependencies: uses `std::net::TcpListener`, bounded
//! thread & queue admission control, and `signal_hook` for graceful SIGINT/SIGTERM
//! shutdown. Serves:
//! - `GET  /health`     (`/v1/health`)
//! - `GET  /admission`  (`/v1/admission`)
//! - `POST /v1/advise`  (`/advise`) — adds `why` summary when `want_why` (default true)
//! - `POST /v1/decide`  (`/decide`) — batch decision endpoint

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};

use crate::core::Device;
use crate::cpu::CpuDevice;

use super::bundle::BundleConfig;
use super::engine::{AdviseRequest, AdviseResponse, EngineOptions, NanoEngine};
use super::substrates::{caller_temp, parse_finite_f64, ORGANS};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const ACCEPT_POLL_MS: u64 = 10;

/// HTTP server runtime configuration.
#[derive(Clone, Debug)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub device_label: String,
    pub max_body_bytes: usize,
    pub max_queue: usize,
    pub timeout_ms: u64,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8095,
            device_label: "cpu".to_string(),
            max_body_bytes: 33_554_432,
            max_queue: 64,
            timeout_ms: 30_000,
        }
    }
}

impl ServeConfig {
    pub fn validate(&self) -> Result<()> {
        if self.host.trim().is_empty() {
            bail!("serve-nano: --host must not be empty");
        }
        if self.max_body_bytes == 0 {
            bail!("serve-nano: --max-body-bytes must be > 0");
        }
        if self.max_queue == 0 {
            bail!("serve-nano: --max-queue must be >= 1");
        }
        if self.timeout_ms == 0 {
            bail!("serve-nano: --timeout-ms must be > 0");
        }
        Ok(())
    }

    pub(crate) fn max_threads(&self) -> usize {
        (self.max_queue.saturating_mul(2)).clamp(16, 256)
    }
}

/// Device backend selection for `serve-nano`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceChoice {
    Auto,
    Vk,
    Metal,
    Cpu,
}

impl DeviceChoice {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "vk" | "vulkan" => Ok(Self::Vk),
            "metal" | "mtl" => Ok(Self::Metal),
            "cpu" => Ok(Self::Cpu),
            other => bail!("unsupported --device {other:?}; expected auto|vk|metal|cpu"),
        }
    }
}

/// Validate `--device` + `--vk-device` combination (never silently ignore `--vk-device`).
pub fn resolve_device_plan(device: DeviceChoice, vk_device: Option<usize>) -> Result<DeviceChoice> {
    if vk_device.is_some() {
        match device {
            DeviceChoice::Vk | DeviceChoice::Auto => return Ok(DeviceChoice::Vk),
            DeviceChoice::Cpu => bail!("--vk-device cannot be combined with --device cpu; use --device vk or --device auto"),
            DeviceChoice::Metal => bail!("--vk-device cannot be combined with --device metal; use --device vk or --device auto"),
        }
    }
    Ok(device)
}

/// Estimate persistent and step Vulkan arena sizes from bundle `config.json`.
pub fn estimate_vk_arena_bytes(bundle_dir: &Path, load_ns_organ: bool) -> (u64, u64) {
    let fallback = (
        if load_ns_organ { 3u64 * 1024 * 1024 * 1024 } else { 2400u64 * 1024 * 1024 },
        512u64 * 1024 * 1024,
    );
    let Ok(txt) = std::fs::read_to_string(bundle_dir.join("config.json")) else {
        return fallback;
    };
    let Ok(cfg) = serde_json::from_str::<BundleConfig>(&txt) else {
        return fallback;
    };
    if let Some(ref g4) = cfg.gemma4 {
        let force_f32 = std::env::var("INCUBATOR_GEMMA4_F32_WEIGHTS")
            .ok()
            .as_deref()
            == Some("1");
        let w_bytes: u64 = if force_f32 { 4 } else { 2 };
        let h = g4.hidden_size as u64;
        let ple_d = g4.hidden_size_per_layer_input as u64;
        let first_shared = g4.first_kv_shared_layer_idx();
        let mut linear_elems: u64 = (g4.num_hidden_layers as u64)
            .saturating_mul(ple_d)
            .saturating_mul(h);
        if let Some(ref vc) = g4.vision_config {
            let vh = vc.hidden_size as u64;
            let vq = (vc.num_attention_heads as u64).saturating_mul(vc.head_dim as u64);
            let vkv = (vc.num_key_value_heads as u64).saturating_mul(vc.head_dim as u64);
            let vffn = vc.intermediate_size as u64;
            let patch_in = 3u64
                .saturating_mul(vc.patch_size as u64)
                .saturating_mul(vc.patch_size as u64);
            let per_vis_layer = 2u64
                .saturating_mul(vq)
                .saturating_mul(vh)
                .saturating_add(2u64.saturating_mul(vkv).saturating_mul(vh))
                .saturating_add(3u64.saturating_mul(vffn).saturating_mul(vh));
            linear_elems = linear_elems
                .saturating_add(vh.saturating_mul(patch_in))
                .saturating_add((vc.num_hidden_layers as u64).saturating_mul(per_vis_layer))
                .saturating_add(h.saturating_mul(vh));
        }
        if let Some(ref ac) = g4.audio_config {
            let ah = ac.hidden_size as u64;
            let aq = (ac.num_attention_heads as u64).saturating_mul(ac.head_dim as u64);
            let aout = ac.output_proj_dims as u64;
            let per_aud_layer = 16u64
                .saturating_mul(ah)
                .saturating_mul(ah)
                .saturating_add(5u64.saturating_mul(aq).saturating_mul(ah))
                .saturating_add(3u64.saturating_mul(ah).saturating_mul(ah));
            linear_elems = linear_elems
                .saturating_add(ah.saturating_mul(ah))
                .saturating_add((ac.num_hidden_layers as u64).saturating_mul(per_aud_layer))
                .saturating_add(aout.saturating_mul(ah))
                .saturating_add(h.saturating_mul(aout));
        }
        for i in 0..g4.num_hidden_layers {
            let is_full = g4.is_full_layer(i);
            let is_shared = i >= first_shared;
            let hd = if is_full { g4.global_head_dim } else { g4.head_dim } as u64;
            let q_out = (g4.num_attention_heads as u64).saturating_mul(hd);
            let kv_out = (g4.num_key_value_heads as u64).saturating_mul(hd);
            let ffn = g4.mlp_dim_for_layer(i) as u64;
            linear_elems = linear_elems
                .saturating_add(2u64.saturating_mul(q_out).saturating_mul(h))
                .saturating_add(3u64.saturating_mul(ffn).saturating_mul(h));
            if !is_shared {
                linear_elems = linear_elems.saturating_add(2u64.saturating_mul(kv_out).saturating_mul(h));
            }
            if ple_d > 0 {
                linear_elems = linear_elems.saturating_add(2u64.saturating_mul(ple_d).saturating_mul(h));
            }
        }
        let lora_headroom: u64 = if cfg.has_active_head("lora_choice") {
            160 * 1024 * 1024
        } else {
            0
        };
        let persist = linear_elems
            .saturating_mul(w_bytes)
            .saturating_add(lora_headroom)
            .saturating_add(192 * 1024 * 1024)
            .clamp(64 * 1024 * 1024, 16 * 1024 * 1024 * 1024);
        let seq = (g4.max_seq as u64).min(2048);
        let base_step: u64 = if seq >= 1536 {
            2048 * 1024 * 1024
        } else if seq > 1024 {
            1536 * 1024 * 1024
        } else {
            512 * 1024 * 1024
        };
        let has_multimodal = g4.vision_config.is_some() || g4.audio_config.is_some();
        let step: u64 = if has_multimodal {
            // Vision/Audio encoders bump-allocate multi-layer activations inside one Vulkan
            // `InferScope` before reset (`~2.8-4.5 GiB` on full-res PNGs / long WAVs).
            base_step
                .saturating_add(4096 * 1024 * 1024)
                .clamp(6 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024)
        } else {
            base_step
        };
        return (persist, step);
    }
    let h = cfg.trunk.hidden_size as u64;
    let f = cfg.trunk.intermediate_size as u64;
    let nl = cfg.trunk.n_layers as u64;
    // Per layer: qkv (3*h*h) + o (h*h) + gate/up/down (3*f*h) + norms (2*h) + optional LoRA headroom
    let hh = h.saturating_mul(h);
    let fh = f.saturating_mul(h);
    let per_layer_elems = 4u64
        .saturating_mul(hh)
        .saturating_add(3u64.saturating_mul(fh))
        .saturating_add(2u64.saturating_mul(h));
    let trunk_bytes = nl.saturating_mul(per_layer_elems).saturating_mul(4);
    let lora_headroom = trunk_bytes / 6;
    let loop_headroom = if cfg.loop_cfg.is_some() {
        128 * 1024 * 1024
    } else {
        0
    };
    let ns_bytes = if load_ns_organ && cfg.ns_enc.is_some() {
        512u64 * 1024 * 1024
    } else {
        0
    };
    let persist = trunk_bytes
        .saturating_add(lora_headroom)
        .saturating_add(loop_headroom)
        .saturating_add(ns_bytes)
        .saturating_add(128 * 1024 * 1024)
        .clamp(64 * 1024 * 1024, 16 * 1024 * 1024 * 1024);
    // Step arena: peak activations for a single sequence [max_seq, max(3*h, f)] + attention scores
    let seq = (cfg.trunk.max_seq as u64).min(2048);
    let width = f.max(3u64.saturating_mul(h));
    let step = seq
        .saturating_mul(width)
        .saturating_mul(16)
        .saturating_add(64 * 1024 * 1024)
        .clamp(64 * 1024 * 1024, 512 * 1024 * 1024);
    (persist, step)
}

/// Launch `serve-nano` on the chosen device (`auto|vk|metal|cpu`), blocking until SIGINT/SIGTERM.
pub fn run_serve_nano(
    bundle_dir: &Path,
    device: DeviceChoice,
    vk_device: Option<usize>,
    opts: EngineOptions,
    mut cfg: ServeConfig,
) -> Result<()> {
    cfg.validate()?;
    let device = resolve_device_plan(device, vk_device)?;

    let shutdown = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    {
        signal_hook::flag::register(signal_hook::consts::SIGINT, Arc::clone(&shutdown))
            .context("register SIGINT handler")?;
        signal_hook::flag::register(signal_hook::consts::SIGTERM, Arc::clone(&shutdown))
            .context("register SIGTERM handler")?;
    }

    match device {
        DeviceChoice::Cpu => {
            cfg.device_label = "cpu".to_string();
            let engine = NanoEngine::open(CpuDevice::<f32>::new(), bundle_dir, opts)?;
            serve_engine(engine, cfg, shutdown)
        }
        DeviceChoice::Metal => {
            #[cfg(target_os = "macos")]
            {
                let dev = crate::metal::MetalDevice::new()
                    .map_err(|e| anyhow::anyhow!("open MetalDevice: {e}"))?;
                cfg.device_label = "metal".to_string();
                let engine = NanoEngine::open(dev, bundle_dir, opts)?;
                serve_engine(engine, cfg, shutdown)
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (bundle_dir, vk_device, opts, shutdown);
                bail!("--device metal is only available on macOS Apple Silicon");
            }
        }
        DeviceChoice::Vk => {
            let (persist, step) = estimate_vk_arena_bytes(bundle_dir, opts.load_ns_organ);
            let dev = crate::vk::devtape::VkDevice::open_on(vk_device, persist, step)
                .map_err(|e| anyhow::anyhow!("open VkDevice: {e}"))?;
            cfg.device_label = format!("vk:{} ({})", dev.gpu.index, dev.name());
            let engine = NanoEngine::open(dev, bundle_dir, opts)?;
            serve_engine(engine, cfg, shutdown)
        }
        DeviceChoice::Auto => {
            #[cfg(target_os = "macos")]
            {
                if let Ok(dev) = crate::metal::MetalDevice::new() {
                    cfg.device_label = "metal".to_string();
                    let engine = NanoEngine::open(dev, bundle_dir, opts)?;
                    return serve_engine(engine, cfg, shutdown);
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                let (persist, step) = estimate_vk_arena_bytes(bundle_dir, opts.load_ns_organ);
                if let Ok(dev) = crate::vk::devtape::VkDevice::open_on(vk_device, persist, step) {
                    cfg.device_label = format!("vk:{} ({})", dev.gpu.index, dev.name());
                    let engine = NanoEngine::open(dev, bundle_dir, opts)?;
                    return serve_engine(engine, cfg, shutdown);
                }
            }
            let _ = vk_device;
            cfg.device_label = "cpu".to_string();
            let engine = NanoEngine::open(CpuDevice::<f32>::new(), bundle_dir, opts)?;
            serve_engine(engine, cfg, shutdown)
        }
    }
}

struct WorkItem {
    req: AdviseRequest,
    is_advise: bool,
    reply: mpsc::SyncSender<std::result::Result<AdviseResponse, (u16, String)>>,
}

struct AdmissionStats {
    max_queue: usize,
    max_threads: usize,
    active_threads: AtomicUsize,
    in_flight: AtomicUsize,
    refused_queue: AtomicUsize,
    refused_threads: AtomicUsize,
}

impl AdmissionStats {
    fn new(max_queue: usize, max_threads: usize) -> Self {
        Self {
            max_queue,
            max_threads,
            active_threads: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            refused_queue: AtomicUsize::new(0),
            refused_threads: AtomicUsize::new(0),
        }
    }

    fn try_acquire_thread(&self) -> bool {
        let mut cur = self.active_threads.load(Ordering::Relaxed);
        loop {
            if cur >= self.max_threads {
                self.refused_threads.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            match self.active_threads.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(next) => cur = next,
            }
        }
    }

    fn release_thread(&self) {
        self.active_threads.fetch_sub(1, Ordering::AcqRel);
    }

    fn snapshot(&self) -> Value {
        json!({
            "lanes": 1,
            "max_queue": self.max_queue,
            "max_threads": self.max_threads,
            "active_threads": self.active_threads.load(Ordering::Relaxed),
            "in_flight": self.in_flight.load(Ordering::Relaxed),
            "refused": {
                "queue": self.refused_queue.load(Ordering::Relaxed),
                "threads": self.refused_threads.load(Ordering::Relaxed),
            }
        })
    }
}

struct ThreadSlotGuard(Arc<AdmissionStats>);
impl Drop for ThreadSlotGuard {
    fn drop(&mut self) {
        self.0.release_thread();
    }
}

/// Handle to a background server thread (primarily for integration/unit tests).
pub struct ServerHandle {
    pub addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<Result<()>>>,
}

impl ServerHandle {
    pub fn shutdown(mut self) -> Result<()> {
        self.shutdown.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            match j.join() {
                Ok(res) => res?,
                Err(_) => bail!("server thread panicked"),
            }
        }
        Ok(())
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

/// Start a server on a background thread using a builder closure so `!Send` device engines
/// (`MetalDevice`, `VkDevice`) can live strictly on their owning thread without `unsafe`.
pub fn start_server_with<D, F>(build_engine: F, cfg: ServeConfig) -> Result<ServerHandle>
where
    D: Device,
    F: FnOnce() -> Result<NanoEngine<D>> + Send + 'static,
{
    cfg.validate()?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let shut_bg = Arc::clone(&shutdown);
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<SocketAddr>>(1);

    let join = thread::Builder::new()
        .name("nano-serve-engine".into())
        .spawn(move || -> Result<()> {
            let engine = match build_engine() {
                Ok(e) => e,
                Err(e) => {
                    let _ = ready_tx.send(Err(anyhow::anyhow!("{e}")));
                    return Err(e);
                }
            };
            let bind_addr = format!("{}:{}", cfg.host, cfg.port);
            let listener = match TcpListener::bind(&bind_addr) {
                Ok(l) => l,
                Err(e) => {
                    let err = anyhow::anyhow!("bind {bind_addr}: {e}");
                    let _ = ready_tx.send(Err(anyhow::anyhow!("{err}")));
                    return Err(err);
                }
            };
            let local_addr = listener.local_addr()?;
            let _ = ready_tx.send(Ok(local_addr));
            serve_on_listener(engine, listener, cfg, shut_bg, false)
        })
        .context("spawn nano-serve-engine thread")?;

    let addr = ready_rx
        .recv()
        .context("server engine exited before binding")??;
    Ok(ServerHandle {
        addr,
        shutdown,
        join: Some(join),
    })
}

/// Bind `cfg.host:cfg.port` and run the server on the current thread until `shutdown` is set.
pub fn serve_engine<D: Device>(
    engine: NanoEngine<D>,
    cfg: ServeConfig,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    cfg.validate()?;
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr).with_context(|| format!("bind {bind_addr}"))?;
    serve_on_listener(engine, listener, cfg, shutdown, true)
}

fn serve_on_listener<D: Device>(
    mut engine: NanoEngine<D>,
    listener: TcpListener,
    cfg: ServeConfig,
    shutdown: Arc<AtomicBool>,
    log_ready: bool,
) -> Result<()> {
    let local_addr = listener.local_addr()?;
    listener
        .set_nonblocking(true)
        .context("set listener nonblocking")?;

    let health = Arc::new(engine.health(&cfg.device_label, 1));
    let stats = Arc::new(AdmissionStats::new(cfg.max_queue, cfg.max_threads()));
    let (work_tx, work_rx) = mpsc::sync_channel::<WorkItem>(cfg.max_queue);

    if log_ready {
        eprintln!(
            "{}",
            json!({
                "status": "listening",
                "addr": local_addr.to_string(),
                "device": cfg.device_label,
                "ns_organ": health["ns_organ"],
                "max_body_bytes": cfg.max_body_bytes,
                "max_queue": cfg.max_queue,
                "timeout_ms": cfg.timeout_ms,
            })
        );
    }

    let accept_shutdown = Arc::clone(&shutdown);
    let accept_health = Arc::clone(&health);
    let accept_stats = Arc::clone(&stats);
    let accept_cfg = cfg.clone();
    let accept_handle = thread::Builder::new()
        .name("nano-serve-accept".into())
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
        .context("spawn nano-serve-accept thread")?;

    // Main engine loop: single-owner GPU/CPU execution on the calling thread.
    // Polls shutdown promptly so SIGTERM exits right after the current item without draining stalled sockets.
    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        match work_rx.recv_timeout(Duration::from_millis(ACCEPT_POLL_MS)) {
            Ok(item) => {
                stats.in_flight.fetch_add(1, Ordering::Relaxed);
                let res = if item.is_advise {
                    engine.advise(&item.req)
                } else {
                    engine.decide(&item.req)
                };
                stats.in_flight.fetch_sub(1, Ordering::Relaxed);
                let mapped = res.map_err(|e| {
                    let msg = format!("{e}");
                    if is_client_input_error(&msg) {
                        (400, msg)
                    } else {
                        eprintln!("serve-nano internal error: {msg}");
                        (500, "internal server error".to_string())
                    }
                });
                let _ = item.reply.send(mapped);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    drop(work_rx);

    let _ = accept_handle.join();
    Ok(())
}

fn is_client_input_error(msg: &str) -> bool {
    let m = msg.to_ascii_lowercase();
    m.contains("must be")
        || m.contains("criteria")
        || m.contains("facts")
        || m.contains("temperature")
        || m.contains("rerank")
        || m.contains("temps.")
        || m.contains("question ")
        || m.contains("not representable")
        || m.contains("overflowed")
        || m.contains("loop_passes")
        || m.contains("outside allowed range")
        || m.contains("unsupported media")
        || m.contains("media ")
        || m.contains("placeholder")
        || m.contains("max_seq")
        || m.contains("base64")
        || m.contains("png")
        || m.contains("wav")
        || m.contains("audio")
        || m.contains("image")
        || m.contains("rgb24")
        || m.contains("rgbf32")
        || m.contains("pcm")
        || m.contains("upper_loop")
        || m.contains("does not have vision")
        || m.contains("does not have audio")
        || m.contains("deflate")
        || m.contains("huffman")
        || m.contains("code length")
        || m.contains("data uri")
        || m.contains("invalid symbol")
        || m.contains("adler")
        || m.contains("crc")
        || m.contains("legacy score_pairm")
        || m.contains("standardize")
}

fn accept_loop(
    listener: TcpListener,
    work_tx: mpsc::SyncSender<WorkItem>,
    health: Arc<Value>,
    stats: Arc<AdmissionStats>,
    cfg: ServeConfig,
    shutdown: Arc<AtomicBool>,
) {
    while !shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((mut stream, _peer)) => {
                // BSD/macOS inherits O_NONBLOCK from the nonblocking listener; clear it so
                // blocking read/write timeouts govern the accepted connection instead of EAGAIN.
                let _ = stream.set_nonblocking(false);
                if !stats.try_acquire_thread() {
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(50)));
                    let _ = send_json_opts(
                        &mut stream,
                        503,
                        &json!({"error": "busy", "max_threads": stats.max_threads}),
                        &[("Retry-After", "1")],
                        false,
                    );
                    continue;
                }
                let guard = ThreadSlotGuard(Arc::clone(&stats));
                let tx = work_tx.clone();
                let h = Arc::clone(&health);
                let st = Arc::clone(&stats);
                let c = cfg.clone();
                let sh = Arc::clone(&shutdown);
                let spawn_res = thread::Builder::new()
                    .name("nano-serve-conn".into())
                    .spawn(move || {
                        let _guard = guard;
                        handle_connection(stream, &tx, &h, &st, &c, &sh);
                    });
                if spawn_res.is_err() {
                    // guard already dropped inside closure if moved, or never spawned
                }
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(ACCEPT_POLL_MS));
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => {
                thread::sleep(Duration::from_millis(ACCEPT_POLL_MS));
            }
        }
    }
    drop(work_tx);
}

pub(crate) struct ParsedHttp {
    pub(crate) method: String,
    pub(crate) path: String,
    pub(crate) body: Vec<u8>,
}

pub(crate) enum HttpParseError {
    Status(u16, String, Vec<(&'static str, &'static str)>),
    IoClosed,
}

#[inline]
pub(crate) fn remaining_until(deadline: Instant) -> Option<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
}

#[inline]
fn is_http_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.' | b'^' | b'_' | b'`' | b'|' | b'~'
        )
}

pub(crate) fn read_http_request(
    stream: &mut TcpStream,
    cfg: &ServeConfig,
    deadline: Instant,
) -> std::result::Result<ParsedHttp, HttpParseError> {
    let write_to = Duration::from_millis(cfg.timeout_ms);
    let _ = stream.set_write_timeout(Some(write_to));

    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let header_end;
    loop {
        if let Some(pos) = find_header_end(&buf) {
            if pos > MAX_HEADER_BYTES {
                return Err(HttpParseError::Status(
                    431,
                    "request headers too large".into(),
                    vec![],
                ));
            }
            header_end = pos;
            break;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(HttpParseError::Status(
                431,
                "request headers too large".into(),
                vec![],
            ));
        }
        let Some(rem) = remaining_until(deadline) else {
            return Err(HttpParseError::Status(
                408,
                "request header read timed out".into(),
                vec![],
            ));
        };
        let _ = stream.set_read_timeout(Some(rem));
        match stream.read(&mut chunk) {
            Ok(0) => {
                if buf.is_empty() {
                    return Err(HttpParseError::IoClosed);
                }
                return Err(HttpParseError::Status(
                    400,
                    "incomplete HTTP request headers".into(),
                    vec![],
                ));
            }
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut => {
                return Err(HttpParseError::Status(
                    408,
                    "request header read timed out".into(),
                    vec![],
                ));
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return Err(HttpParseError::IoClosed),
        }
    }

    let head_str = std::str::from_utf8(&buf[..header_end]).map_err(|_| {
        HttpParseError::Status(400, "request headers must be valid UTF-8".into(), vec![])
    })?;
    let mut lines = head_str.split("\r\n");
    let req_line = lines.next().unwrap_or("");
    if req_line.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
        return Err(HttpParseError::Status(
            400,
            "invalid control character in HTTP request line".into(),
            vec![],
        ));
    }
    let mut parts = req_line.split_whitespace();
    let Some(method) = parts.next() else {
        return Err(HttpParseError::Status(400, "empty HTTP request line".into(), vec![]));
    };
    let Some(raw_target) = parts.next() else {
        return Err(HttpParseError::Status(400, "missing HTTP request target".into(), vec![]));
    };
    let Some(version) = parts.next() else {
        return Err(HttpParseError::Status(400, "missing HTTP version".into(), vec![]));
    };
    if parts.next().is_some() || (version != "HTTP/1.1" && version != "HTTP/1.0") {
        return Err(HttpParseError::Status(400, "invalid HTTP/1.x request line".into(), vec![]));
    }
    let path = raw_target.split('?').next().unwrap_or(raw_target).to_string();

    let mut content_length: Option<usize> = None;
    for line in lines {
        if line.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            return Err(HttpParseError::Status(
                400,
                "invalid control character in HTTP header".into(),
                vec![],
            ));
        }
        if line.is_empty() {
            return Err(HttpParseError::Status(400, "unexpected empty HTTP header line".into(), vec![]));
        }
        let Some((name, val)) = line.split_once(':') else {
            return Err(HttpParseError::Status(400, "malformed HTTP header".into(), vec![]));
        };
        // RFC 9112: no whitespace between header field-name and colon; must be valid RFC token
        if name.is_empty() || !name.bytes().all(is_http_token_byte) {
            return Err(HttpParseError::Status(400, "invalid HTTP header name".into(), vec![]));
        }
        let lname = name.to_ascii_lowercase();
        let vtrim = val.trim();
        if lname == "transfer-encoding" {
            return Err(HttpParseError::Status(
                400,
                "Transfer-Encoding is not supported; send Content-Length".into(),
                vec![],
            ));
        }
        if lname == "content-length" {
            if vtrim.is_empty() || !vtrim.bytes().all(|b| b.is_ascii_digit()) {
                return Err(HttpParseError::Status(
                    400,
                    "invalid Content-Length header".into(),
                    vec![],
                ));
            }
            let parsed = vtrim.parse::<usize>().map_err(|_| {
                HttpParseError::Status(400, "invalid Content-Length header".into(), vec![])
            })?;
            if let Some(prev) = content_length {
                if prev != parsed {
                    return Err(HttpParseError::Status(
                        400,
                        "conflicting Content-Length headers".into(),
                        vec![],
                    ));
                }
            }
            content_length = Some(parsed);
        }
    }

    let body_len = content_length.unwrap_or(0);
    if body_len > cfg.max_body_bytes {
        return Err(HttpParseError::Status(
            413,
            format!("request body too large (max {} bytes)", cfg.max_body_bytes),
            vec![],
        ));
    }

    let body_start = header_end + 4;
    let already = &buf[body_start..];
    if already.len() >= body_len {
        let body = already[..body_len].to_vec();
        return Ok(ParsedHttp {
            method: method.to_string(),
            path,
            body,
        });
    }

    let mut body = vec![0u8; body_len];
    let mut filled = already.len();
    body[..filled].copy_from_slice(already);
    while filled < body_len {
        let Some(rem) = remaining_until(deadline) else {
            return Err(HttpParseError::Status(
                408,
                "request body read timed out".into(),
                vec![],
            ));
        };
        let _ = stream.set_read_timeout(Some(rem));
        match stream.read(&mut body[filled..]) {
            Ok(0) => {
                return Err(HttpParseError::Status(
                    400,
                    "incomplete request body".into(),
                    vec![],
                ));
            }
            Ok(n) => filled += n,
            Err(e) if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut => {
                return Err(HttpParseError::Status(
                    408,
                    "request body read timed out".into(),
                    vec![],
                ));
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => {
                return Err(HttpParseError::Status(
                    400,
                    "incomplete request body".into(),
                    vec![],
                ));
            }
        }
    }

    Ok(ParsedHttp {
        method: method.to_string(),
        path,
        body,
    })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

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
            return;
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
            let _ = send_json(&mut stream, 200, &stats.snapshot(), &[]);
            return;
        }
        "/v1/decide" | "/decide" | "/v1/advise" | "/advise" => {
            if req.method != "POST" {
                let _ = send_json(
                    &mut stream,
                    405,
                    &json!({"error": "method not allowed; expected POST"}),
                    &[("Allow", "POST")],
                );
                return;
            }
        }
        _ => {
            let _ = send_json(&mut stream, 404, &json!({"error": "not found"}), &[]);
            return;
        }
    }

    let is_advise = req.path == "/v1/advise" || req.path == "/advise";
    let advise_req = match parse_advise_body(&req.body, is_advise) {
        Ok(r) => r,
        Err(msg) => {
            let _ = send_json(&mut stream, 400, &json!({"error": msg}), &[]);
            return;
        }
    };

    if shutdown.load(Ordering::Acquire) {
        let _ = send_json(
            &mut stream,
            503,
            &json!({"error": "server shutting down"}),
            &[],
        );
        return;
    }

    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    let item = WorkItem {
        req: advise_req,
        is_advise,
        reply: reply_tx,
    };
    if let Err(e) = work_tx.try_send(item) {
        match e {
            mpsc::TrySendError::Full(_) => {
                stats.refused_queue.fetch_add(1, Ordering::Relaxed);
                let _ = send_json(
                    &mut stream,
                    503,
                    &json!({"error": "busy", "max_queue": cfg.max_queue}),
                    &[("Retry-After", "1")],
                );
            }
            mpsc::TrySendError::Disconnected(_) => {
                let _ = send_json(
                    &mut stream,
                    503,
                    &json!({"error": "server shutting down"}),
                    &[],
                );
            }
        }
        return;
    }

    let Some(rem) = remaining_until(deadline) else {
        let _ = send_json(
            &mut stream,
            504,
            &json!({"error": "inference timed out"}),
            &[],
        );
        return;
    };
    match reply_rx.recv_timeout(rem) {
        Ok(Ok(resp)) => match serde_json::to_value(&resp) {
            Ok(v) => {
                let _ = send_json(&mut stream, 200, &v, &[]);
            }
            Err(e) => {
                eprintln!("serve-nano response serialization error: {e}");
                let _ = send_json(
                    &mut stream,
                    500,
                    &json!({"error": "internal server error"}),
                    &[],
                );
            }
        },
        Ok(Err((code, msg))) => {
            let _ = send_json(&mut stream, code, &json!({"error": msg}), &[]);
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            let _ = send_json(
                &mut stream,
                504,
                &json!({"error": "inference timed out"}),
                &[],
            );
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            let _ = send_json(
                &mut stream,
                503,
                &json!({"error": "server shutting down"}),
                &[],
            );
        }
    }
}

fn parse_advise_body(raw: &[u8], is_advise: bool) -> std::result::Result<AdviseRequest, String> {
    let text = if raw.is_empty() {
        "{}"
    } else {
        std::str::from_utf8(raw).map_err(|e| format!("invalid utf-8 body: {e}"))?
    };
    let val: Value =
        serde_json::from_str(text).map_err(|e| format!("invalid json body: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "request body must be a JSON object".to_string())?;

    let state = match obj.get("state") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err("state must be a string".to_string()),
    };

    let mut questions: Option<Map<String, Value>> = match obj.get("questions") {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) => Some(m.clone()),
        Some(_) => return Err("questions must be a JSON object".to_string()),
    };
    if is_advise && questions.as_ref().is_none_or(|m| m.is_empty()) {
        if let Some(Value::Object(q)) = obj.get("question") {
            if !q.is_empty() {
                let mut m = Map::new();
                m.insert("q".to_string(), Value::Object(q.clone()));
                questions = Some(m);
            }
        }
    }
    let media: Vec<super::engine::MediaInput> = match obj.get("media") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => serde_json::from_value(v.clone())
            .map_err(|e| format!("invalid media attachment: {e}"))?,
    };

    let questions = match questions {
        Some(m) if !m.is_empty() && (!state.is_empty() || !media.is_empty()) => m,
        _ => return Err("state and non-empty questions object required".to_string()),
    };

    for (qid, qv) in &questions {
        if !qv.is_object() {
            return Err(format!("question {qid:?} must be a JSON object"));
        }
    }

    let temps = match obj.get("temps") {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) => Some(m.clone()),
        Some(_) => return Err("temps must be an object of organ -> temperature".to_string()),
    };

    // Fail-fast temperature validation before enqueuing onto the GPU worker
    if let Some(tm) = &temps {
        let empty_q = Map::new();
        for organ in ORGANS {
            caller_temp(Some(tm), &empty_q, organ).map_err(|e| format!("{e}"))?;
        }
        for (k, v) in tm {
            if !v.is_null() && !ORGANS.contains(&k.as_str()) {
                let t = parse_finite_f64(v, &format!("temps.{k}")).map_err(|e| format!("{e}"))?;
                if t <= 0.0 {
                    return Err(format!("temps.{k} must be > 0, got {v}"));
                }
            }
        }
    }
    for qv in questions.values() {
        let q = qv.as_object().expect("checked above");
        for organ in ORGANS {
            caller_temp(temps.as_ref(), q, organ).map_err(|e| format!("{e}"))?;
        }
    }

    let want_why = match obj.get("want_why") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => return Err("want_why must be a boolean".to_string()),
    };

    let loop_passes = match obj
        .get("loop_passes")
        .filter(|v| !v.is_null())
        .or_else(|| obj.get("upper_loop_depth").filter(|v| !v.is_null()))
    {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => {
            let u = n
                .as_u64()
                .ok_or_else(|| "loop_passes must be a non-negative integer".to_string())?;
            let v = usize::try_from(u)
                .map_err(|_| "loop_passes integer overflow".to_string())?;
            if v == 0 {
                return Err("loop_passes must be >= 1".to_string());
            }
            Some(v)
        }
        Some(_) => return Err("loop_passes must be an integer".to_string()),
    };

    Ok(AdviseRequest {
        state,
        questions,
        temps,
        want_why,
        media,
        loop_passes,
    })
}

fn reason_phrase(code: u16) -> &'static str {
    match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Error",
    }
}

pub(crate) fn send_json(
    stream: &mut TcpStream,
    code: u16,
    body: &Value,
    extra_headers: &[(&str, &str)],
) -> std::io::Result<()> {
    send_json_opts(stream, code, body, extra_headers, true)
}

pub(crate) fn send_json_opts(
    stream: &mut TcpStream,
    code: u16,
    body: &Value,
    extra_headers: &[(&str, &str)],
    linger: bool,
) -> std::io::Result<()> {
    let raw = serde_json::to_vec(body)
        .unwrap_or_else(|_| b"{\"error\":\"json encode failed\"}".to_vec());
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        code,
        reason_phrase(code),
        raw.len()
    );
    for (k, v) in extra_headers {
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    stream.write_all(&raw)?;
    stream.flush()?;
    // RFC 7230 graceful half-close: send FIN and briefly drain unread request bytes
    // so BSD/macOS close() does not emit TCP RST that clobbers early 400/413 responses.
    let _ = stream.shutdown(std::net::Shutdown::Write);
    if linger {
        let drain_deadline = Instant::now() + Duration::from_millis(25);
        let mut drain = [0u8; 1024];
        let mut drained = 0usize;
        while drained < 64 * 1024 {
            let Some(rem) = remaining_until(drain_deadline) else {
                break;
            };
            let _ = stream.set_read_timeout(Some(rem));
            match stream.read(&mut drain) {
                Ok(0) | Err(_) => break,
                Ok(n) => drained += n,
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nano::infer::bundle::{
        BundleConfig, DefaultTemps, ProfilesConfig, TokenizersConfig, TrunkConfig, WeightsConfig,
    };
    use half::bf16;
    use safetensors::tensor::{Dtype as StDtype, TensorView};
    use std::io::{Read, Write};
    use std::net::TcpStream;

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|&x| bf16::from_f32(x).to_le_bytes()).collect()
    }

    fn write_tiny_bundle(dir: &Path) {
        let (v, h, nl, nh, hd, ffn) = (16usize, 8usize, 1usize, 2usize, 4usize, 16usize);
        let tok_dir = dir.join("tokenizers/trunk");
        std::fs::create_dir_all(&tok_dir).unwrap();
        let tok_doc = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": { "[UNK]": 0, "hello": 1, "world": 2, "yes": 3, "no": 4 },
                "unk_token": "[UNK]"
            }
        });
        std::fs::write(tok_dir.join("tokenizer.json"), serde_json::to_string(&tok_doc).unwrap()).unwrap();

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
        ];
        let push_mlp = |ts: &mut Vec<(String, StDtype, Vec<usize>, Vec<u8>)>, pfx: &str, id: usize, hd_d: usize, od: usize| {
            ts.push((format!("{pfx}.0.weight"), StDtype::F32, vec![id], f32_bytes(&vec![1.0; id])));
            ts.push((format!("{pfx}.0.bias"), StDtype::F32, vec![id], f32_bytes(&vec![0.0; id])));
            ts.push((format!("{pfx}.1.weight"), StDtype::F32, vec![hd_d, id], f32_bytes(&vec![0.05; hd_d * id])));
            ts.push((format!("{pfx}.1.bias"), StDtype::F32, vec![hd_d], f32_bytes(&vec![0.0; hd_d])));
            ts.push((format!("{pfx}.3.weight"), StDtype::F32, vec![od, hd_d], f32_bytes(&vec![0.05; od * hd_d])));
            ts.push((format!("{pfx}.3.bias"), StDtype::F32, vec![od], f32_bytes(&vec![0.0; od])));
        };
        push_mlp(&mut ts, "noul_pairm", 3 * h, 256, 1);
        push_mlp(&mut ts, "noul_pairm_x.j", 8 + 3 * 64 + 1, 128, 1);
        push_mlp(&mut ts, "noul_pairm_x.neg", 2 * h, 64, 1);
        push_mlp(&mut ts, "score_pairm.ctx", 5 * h, 256, 128);
        push_mlp(&mut ts, "score_pairm.rung", 3 * h, 256, 128);

        let views: Vec<(String, TensorView<'_>)> = ts
            .iter()
            .map(|(k, dt, sh, b)| (k.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        std::fs::write(dir.join("model.safetensors"), safetensors::serialize(views, None).unwrap()).unwrap();

        let bcfg = BundleConfig {
            format: "nano-v2-safetensors".into(),
            model_name: Some("nano-v2-test".into()),
            format_version: 1,
            trunk: TrunkConfig {
                vocab_size: v,
                hidden_size: h,
                n_layers: nl,
                n_heads: nh,
                head_dim: hd,
                intermediate_size: ffn,
                rms_eps: 1e-5,
                max_seq: 32,
                rope_theta: 10000.0,
                dtype: "bfloat16".into(),
                n_kv_heads: None,
                qk_norm: false,
            },
            gemma4: None,
            loop_cfg: None,
            active_heads: vec!["choice_head".into(), "noul_pairm".into(), "score_pairm".into()],
            default_temps: DefaultTemps::default(),
            score_trim_tilt: None,
            noul_room_neg_gate: None,
            weights: WeightsConfig { model: "model.safetensors".into(), ns_enc: None },
            ns_enc: None,
            uns: None,
            rh: None,
            tokenizers: TokenizersConfig { trunk: Some("tokenizers/trunk".into()), ns_enc: None },
            profiles: ProfilesConfig::default(),
        };
        std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&bcfg).unwrap()).unwrap();
    }

    fn http_raw(addr: SocketAddr, req: &str) -> (u16, Value) {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = Vec::new();
        s.read_to_end(&mut resp).unwrap();
        let txt = String::from_utf8(resp).unwrap();
        let (head, body) = txt.split_once("\r\n\r\n").unwrap();
        let code: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (code, serde_json::from_str(body).unwrap())
    }

    fn http_post(addr: SocketAddr, path: &str, body: &str) -> (u16, Value) {
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        http_raw(addr, &req)
    }

    #[test]
    fn test_http_server_endpoints_and_error_guards() {
        let td = tempfile::tempdir().unwrap();
        write_tiny_bundle(td.path());
        let bpath = td.path().to_path_buf();

        let cfg = ServeConfig {
            host: "127.0.0.1".into(),
            port: 0, // ephemeral loopback port
            device_label: "cpu".into(),
            max_body_bytes: 2048,
            max_queue: 8,
            timeout_ms: 5000,
        };
        let handle = start_server_with(
            move || NanoEngine::open(CpuDevice::<f32>::new(), &bpath, EngineOptions::default()),
            cfg,
        )
        .unwrap();
        let addr = handle.addr;

        // 1) GET /health -> 200
        let (code, h) = http_raw(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(code, 200);
        assert_eq!(h["status"], "ok");
        assert_eq!(h["model"], "nano-v2-test");
        assert_eq!(h["ns_organ"], "off");

        // 2) GET /admission -> 200
        let (code, adm) = http_raw(addr, "GET /admission HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(code, 200);
        assert_eq!(adm["max_queue"], 8);

        // 3) POST /v1/decide -> 200 (no why)
        let body = serde_json::to_string(&json!({
            "state": "hello world",
            "questions": {
                "c": {"type": "choice", "ask": "Pick?", "criteria": {"yes": "go", "no": "stop"}},
                "n": {"type": "noul", "ask": "yes?"}
            }
        }))
        .unwrap();
        let (code, dec) = http_post(addr, "/v1/decide", &body);
        assert_eq!(code, 200);
        assert_eq!(dec["answers"]["c"]["type"], "choice");
        assert_eq!(dec["answers"]["n"]["type"], "noul");
        assert!(dec["answers"]["c"].get("why").is_none());

        // 4) POST /v1/advise -> 200 (with why + single question shorthand; no journal_facts on clean text)
        let adv_body = serde_json::to_string(&json!({
            "state": "hello world",
            "question": {"type": "noul", "ask": "yes?"}
        }))
        .unwrap();
        let (code, adv) = http_post(addr, "/v1/advise", &adv_body);
        assert_eq!(code, 200);
        assert!(adv["answers"]["q"]["why"].as_str().unwrap().contains("closed head"));
        assert!(adv.get("journal_facts").is_none());

        // 4b) POST /v1/advise with systemd failure emits optional journal_facts; /v1/decide omits it
        let j_state = "api.service: Main process exited, code=killed, status=11/SEGV";
        let j_adv_body = serde_json::to_string(&json!({
            "state": j_state,
            "question": {"type": "noul", "ask": "yes?"}
        }))
        .unwrap();
        let (code, j_adv) = http_post(addr, "/v1/advise", &j_adv_body);
        assert_eq!(code, 200);
        assert_eq!(j_adv["journal_facts"]["journal_state"], "down");
        assert_eq!(j_adv["journal_facts"]["service_exited_fail"], true);
        let j_dec_body = serde_json::to_string(&json!({
            "state": j_state,
            "questions": {"q": {"type": "noul", "ask": "yes?"}}
        }))
        .unwrap();
        let (code, j_dec) = http_post(addr, "/v1/decide", &j_dec_body);
        assert_eq!(code, 200);
        assert!(j_dec.get("journal_facts").is_none());

        // 5) 400 bad JSON, empty questions, invalid temp, chunked TE
        let (code, _) = http_post(addr, "/v1/advise", "{not json");
        assert_eq!(code, 400);
        let (code, _) = http_post(addr, "/v1/advise", r#"{"state":"hello","questions":{}}"#);
        assert_eq!(code, 400);
        let (code, _) = http_post(
            addr,
            "/v1/decide",
            r#"{"state":"hello","questions":{"n":{"type":"noul","ask":"yes?"}},"temps":{"noul":0.0}}"#,
        );
        assert_eq!(code, 400);
        let (code, _) = http_raw(
            addr,
            "POST /v1/advise HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        );
        assert_eq!(code, 400);

        // 6) 404 unknown route
        let (code, _) = http_raw(addr, "GET /nope HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(code, 404);

        // 7) 405 wrong method
        let (code, _) = http_raw(addr, "POST /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
        assert_eq!(code, 405);
        let (code, _) = http_raw(addr, "GET /v1/advise HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(code, 405);

        // 8) 413 payload too large (rejected BEFORE reading oversized body!)
        let (code, _) = http_raw(
            addr,
            "POST /v1/advise HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999999\r\n\r\n",
        );
        assert_eq!(code, 413);

        // 9) HIGH-2 & MEDIUM-3: HTTP smuggling & strict version guards
        // Bare LF in headers -> 400
        let (code, _) = http_raw(
            addr,
            "POST /v1/advise HTTP/1.1\r\nHost: localhost\nContent-Length: 2\r\n\r\n{}",
        );
        assert_eq!(code, 400);
        // Obs-whitespace before colon (RFC 9112 ) -> 400
        let (code, _) = http_raw(
            addr,
            "POST /v1/advise HTTP/1.1\r\nHost: localhost\r\nContent-Length : 2\r\n\r\n{}",
        );
        assert_eq!(code, 400);
        // Signed Content-Length (+2) -> 400
        let (code, _) = http_raw(
            addr,
            "POST /v1/advise HTTP/1.1\r\nHost: localhost\r\nContent-Length: +2\r\n\r\n{}",
        );
        assert_eq!(code, 400);
        // Invalid HTTP version -> 400
        let (code, _) = http_raw(addr, "GET /health HTTP/1.999\r\nHost: localhost\r\n\r\n");
        assert_eq!(code, 400);

        // Early 400/413 with trailing unread body + delayed client read must NOT hit BSD TCP RST
        {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            s.write_all(
                b"POST /v1/advise HTTP/1.1\r\nHost: localhost\r\nContent-Length: +2\r\n\r\n{}",
            )
            .unwrap();
            let _ = s.shutdown(std::net::Shutdown::Write);
            thread::sleep(Duration::from_millis(40));
            let mut resp = Vec::new();
            s.read_to_end(&mut resp).unwrap();
            let txt = String::from_utf8(resp).unwrap();
            assert!(txt.starts_with("HTTP/1.1 400 "), "expected 400, got: {txt:?}");
        }

        // Connect-before-write (50ms delay) must wait up to read timeout and return 200, never
        // spurious EAGAIN -> 408 from inherited O_NONBLOCK on macOS/BSD.
        {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            thread::sleep(Duration::from_millis(50));
            s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .unwrap();
            let _ = s.shutdown(std::net::Shutdown::Write);
            let mut resp = Vec::new();
            s.read_to_end(&mut resp).unwrap();
            let txt = String::from_utf8(resp).unwrap();
            assert!(
                txt.starts_with("HTTP/1.1 200 "),
                "connect-before-write must return 200, got: {txt:?}"
            );
        }

        // 10) Clean shutdown
        handle.shutdown().unwrap();

        // 11) MEDIUM-2: --vk-device plan validation (never silently falls back)
        assert_eq!(resolve_device_plan(DeviceChoice::Auto, Some(1)).unwrap(), DeviceChoice::Vk);
        assert_eq!(resolve_device_plan(DeviceChoice::Vk, Some(0)).unwrap(), DeviceChoice::Vk);
        assert!(resolve_device_plan(DeviceChoice::Cpu, Some(0)).is_err());
        assert!(resolve_device_plan(DeviceChoice::Metal, Some(0)).is_err());

        // 12) LOW-1: client vs internal error classification
        assert!(is_client_input_error("facts.held_min overflowed finite f64"));
        assert!(is_client_input_error("temperature is not representable as f64"));
        assert!(!is_client_input_error("metal command buffer failed"));
    }

    #[test]
    fn test_slowloris_total_deadline_returns_408() {
        let td = tempfile::tempdir().unwrap();
        write_tiny_bundle(td.path());
        let bpath = td.path().to_path_buf();

        let cfg = ServeConfig {
            host: "127.0.0.1".into(),
            port: 0,
            device_label: "cpu".into(),
            max_body_bytes: 2048,
            max_queue: 4,
            timeout_ms: 200,
        };
        let handle = start_server_with(
            move || NanoEngine::open(CpuDevice::<f32>::new(), &bpath, EngineOptions::default()),
            cfg,
        )
        .unwrap();

        let mut s = TcpStream::connect(handle.addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        // Drip header bytes slower than total deadline (50ms < 200ms per read, 6*50=300ms > 200ms total)
        let partial = b"GET /health HTTP/1.1\r\nX-Drip: ";
        let _ = s.write_all(partial);
        for _ in 0..8 {
            thread::sleep(Duration::from_millis(50));
            if s.write_all(b"a").is_err() {
                break;
            }
        }
        let mut resp = Vec::new();
        let _ = s.read_to_end(&mut resp);
        let txt = String::from_utf8_lossy(&resp);
        assert!(txt.starts_with("HTTP/1.1 408 "), "expected 408 Slowloris timeout, got: {txt:?}");
        handle.shutdown().unwrap();
    }

    #[test]
    fn test_serve_config_32mib_default_loop_passes_and_codec_400_refusals() {
        assert_eq!(ServeConfig::default().max_body_bytes, 33_554_432);

        let err0 = parse_advise_body(
            br#"{"state":"ok","questions":{"c":{"type":"choice","criteria":["a","b"]}},"loop_passes":0}"#,
            false,
        )
        .unwrap_err();
        assert!(err0.contains("loop_passes must be >= 1"), "got {err0}");

        let parsed_alias = parse_advise_body(
            br#"{"state":"ok","questions":{"c":{"type":"choice","criteria":["a","b"]}},"upper_loop_depth":3}"#,
            false,
        )
        .unwrap();
        assert_eq!(parsed_alias.loop_passes, Some(3));

        assert!(is_client_input_error(
            "Unsupported Media Codec: JPEG images are not supported"
        ));
        assert!(is_client_input_error(
            "requested loop_passes=9 outside allowed range 1..=4"
        ));
        assert!(is_client_input_error(
            "multimodal prompt (150 tokens) exceeds max_seq (128)"
        ));
    }

    #[test]
    fn test_estimate_vk_arena_bytes_gemma4_multimodal_step_headroom() {
        use crate::nano::infer::bundle::{
            BundleConfig, Gemma4AudioConfig, Gemma4TextConfig, Gemma4VisionConfig,
        };

        let td = tempfile::tempdir().unwrap();
        write_tiny_bundle(td.path());
        let mut cfg: BundleConfig =
            serde_json::from_slice(&std::fs::read(td.path().join("config.json")).unwrap()).unwrap();
        let layer_types: Vec<String> = (0..35)
            .map(|i| {
                if (i + 1) % 5 == 0 {
                    "full_attention".to_string()
                } else {
                    "sliding_attention".to_string()
                }
            })
            .collect();
        let mut g4: Gemma4TextConfig = serde_json::from_value(json!({
            "vocab_size": 262_144,
            "hidden_size": 1536,
            "num_hidden_layers": 35,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "global_head_dim": 512,
            "intermediate_size": 6144,
            "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262_144,
            "num_kv_shared_layers": 20,
            "use_double_wide_mlp": true,
            "sliding_window": 512,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "sliding_rope_theta": 10_000.0,
            "full_rope_theta": 1_000_000.0,
            "full_partial_rotary_factor": 0.25,
            "layer_types": layer_types,
            "max_seq": 2048,
            "bos_token_id": 2,
            "prompt_style": "base"
        }))
        .unwrap();

        let cfg_path = td.path().join("config.json");
        let eval_cfg = |c: &BundleConfig| -> (u64, u64) {
            std::fs::write(&cfg_path, serde_json::to_vec(c).unwrap()).unwrap();
            estimate_vk_arena_bytes(td.path(), false)
        };

        // Text-only Gemma-4 keeps existing step sizing unchanged (2 GiB at max_seq=2048, 512 MiB at 1024).
        cfg.gemma4 = Some(g4.clone());
        let (p_text, s_text_2048) = eval_cfg(&cfg);
        assert_eq!(s_text_2048, 2048 * 1024 * 1024);
        let mut g4_1024 = g4.clone();
        g4_1024.max_seq = 1024;
        cfg.gemma4 = Some(g4_1024);
        assert_eq!(eval_cfg(&cfg).1, 512 * 1024 * 1024);

        // Vision-enabled Gemma-4 adds multimodal step headroom (>= 6 GiB, <= 8 GiB) and increases persist.
        g4.vision_config = Some(Gemma4VisionConfig::default());
        cfg.gemma4 = Some(g4.clone());
        let (p_vis, s_vis) = eval_cfg(&cfg);
        assert!(p_vis > p_text, "vision weights must expand persist arena");
        assert!(
            s_vis >= 6 * 1024 * 1024 * 1024 && s_vis <= 8 * 1024 * 1024 * 1024,
            "vision Gemma-4 step must be 6..=8 GiB, got {s_vis}"
        );

        // Audio-only Gemma-4 also gets >= 6 GiB step headroom (even at max_seq = 1024).
        g4.vision_config = None;
        g4.max_seq = 1024;
        g4.audio_config = Some(Gemma4AudioConfig::default());
        cfg.gemma4 = Some(g4);
        let (_, s_aud) = eval_cfg(&cfg);
        assert!(
            s_aud >= 6 * 1024 * 1024 * 1024 && s_aud <= 8 * 1024 * 1024 * 1024,
            "audio Gemma-4 step must be 6..=8 GiB, got {s_aud}"
        );
    }
}
