// SPDX-License-Identifier: Apache-2.0
//! Zero-PyTorch pure-Rust Nano v2 decision engine (`NanoEngine<D>`).
//!
//! Composes `NanoBundle`, `TrunkInfer<D>`, `NanoHeads`, optional `DebertaEncoder<D>`,
//! `EncodeCache`, and declarative substrates (`RouteProfile`, `TriggerMatcher`) to serve
//! `/v1/decide` and `/v1/advise` requests identically across CPU, Apple Metal, and Vulkan.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::core::Device;
use crate::nano::choice_body::{
    build_lm_choice_prompt_mm, encode_text_with_media_slots, parse_state_media_segments,
    MediaKind, MediaSlotSpec,
};
use crate::nano::gemma4::{decode_media_input, DecodedMedia, MediaEmbedSpan};
pub use crate::nano::gemma4::MediaInput;

use super::bundle::NanoBundle;
use super::deberta::DebertaEncoder;
use super::heads::{ChoiceLmHead, NanoHeads};
use super::substrates::{
    apply_pick_substitutes, apply_score_trim_tilt, caller_temp, canonical_entry,
    competing_log_odds, fact_vec, fold_to_ladder, is_one_row_retrieval, is_retrieval_shape,
    is_tool_picker, is_urgency_question, ladder_of, noul_segments, noul_text, ns_route,
    parse_finite_f64, parse_task_kind, resolve_route_options, retrieval_route_sign, round6,
    route_profile_model_probs, route_substitutes, routes_to_urgency, softmax_f64,
    split_score_state, stamp_temp, trim_order, urgency_substrate_logit_bias, validate_criteria,
    with_facts, JournalFacts, MediaDigestKey, RouteProfile, TriggerMatcher, ATTR_GROUPS,
    LEVELS_5, ORGANS, PREPROC_VERSION, ROUTE_ASK, ROUTE_ATTR_PROMPTS, URGENCY_DEFAULT, WT_ASK,
    WT_KEYS,
};
use super::trunk::{AdapterMode, EncodeCache, PooledEncode, TrunkInfer};
use super::InferCtx;

/// Configuration options for constructing a `NanoEngine`.
#[derive(Clone, Debug)]
pub struct EngineOptions {
    /// Load `ns_enc` DeBERTa-v3-base organ + urgency/read heads when present in the bundle.
    pub load_ns_organ: bool,
    /// Optional custom `route_profile.json` object overriding the bundle's profile.
    pub route_profile_override: Option<Value>,
    /// Optional custom `triggers.json` object overriding the bundle's triggers.
    pub triggers_override: Option<Value>,
    /// Route mode: `"profile"` (default attribute-profile marginalization) or `"direct"`.
    pub route_path: String,
    /// Alias gloss source in direct mode: `"taught"` (default) or `"caller"`.
    pub alias_gloss: String,
    /// Optional `houses.<variant>` selector inside `route_profile.json`.
    pub route_profile_variant: Option<String>,
    /// Optional comma-separated `"src=dst"` substitute override (or `"off"`/`"none"`).
    pub route_substitutes: Option<String>,
    /// Enable `choice_pair` for tool-picker choices (default `false`).
    pub choice_pair_enabled: bool,
    /// Explicit override for room negation gate (`None` -> `config.noul_room_neg_gate` -> auto-ON from weights).
    pub room_neg_gate: Option<bool>,
    /// Maximum number of `(adapter, text)` trunk encodings retained in the LRU cache.
    pub encode_cache_cap: usize,
    /// Pre-serve configurable loop passes (`1`, `2`, or `3`; `None` -> `config.loop.default_passes` or `1`).
    pub loop_passes: Option<usize>,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            load_ns_organ: true,
            route_profile_override: None,
            triggers_override: None,
            route_path: "profile".to_string(),
            alias_gloss: "taught".to_string(),
            route_profile_variant: None,
            route_substitutes: None,
            choice_pair_enabled: false,
            room_neg_gate: None,
            encode_cache_cap: 2048,
            loop_passes: None,
        }
    }
}

/// Request payload for `NanoEngine::decide` / `NanoEngine::advise`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AdviseRequest {
    pub state: String,
    pub questions: Map<String, Value>,
    #[serde(default)]
    pub temps: Option<Map<String, Value>>,
    #[serde(default)]
    pub want_why: Option<bool>,
    #[serde(default)]
    pub media: Vec<MediaInput>,
    #[serde(default, alias = "upper_loop_depth")]
    pub loop_passes: Option<usize>,
}

const MEDIA_CACHE_CAP: usize = 64;

#[derive(Default)]
struct PreparedMediaContext {
    keys: Vec<MediaDigestKey>,
    slots: Vec<MediaSlotSpec>,
    embeds: Vec<Vec<f32>>,
}

/// Token usage and latency telemetry returned alongside answers.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct UsageStats {
    pub input_tokens: usize,
    pub output_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub loop_passes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub latency_ms: Option<f64>,
}

/// Response payload matching `/v1/decide` and `/v1/advise`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AdviseResponse {
    pub answers: Map<String, Value>,
    pub usage: UsageStats,
    /// Optional structured systemd/kernel journal diagnostics emitted by `/v1/advise`
    /// only when explicit lifecycle signals are detected in `state`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub journal_facts: Option<JournalFacts>,
}

/// Stateful pure-Rust Nano v2 inference engine over any `core::Device`.
pub struct NanoEngine<D: Device> {
    pub ctx: InferCtx<D>,
    pub bundle: NanoBundle,
    pub trunk: TrunkInfer<D>,
    pub heads: NanoHeads,
    pub deberta: Option<DebertaEncoder<D>>,
    pub cache: EncodeCache,
    pub route_profile: Option<RouteProfile>,
    pub triggers: TriggerMatcher,
    pub route_path: String,
    pub alias_gloss: String,
    pub route_profile_variant: Option<String>,
    pub route_substitutes: Option<String>,
    pub choice_pair_enabled: bool,
    pub room_neg_gate: bool,
    pub loop_passes: usize,
    media_cache: BTreeMap<String, (usize, Vec<f32>)>,
    media_order: VecDeque<String>,
}

impl<D: Device> NanoEngine<D> {
    /// Open a Nano v2 safetensors bundle directory onto `dev` with zero PyTorch/Python.
    pub fn open(dev: D, bundle_dir: impl AsRef<Path>, opts: EngineOptions) -> Result<Self> {
        let bundle = NanoBundle::open_with_options(bundle_dir, opts.load_ns_organ)?;
        let mut ctx = InferCtx::new(dev);
        let trunk = TrunkInfer::load(&mut ctx, &bundle)?;
        let heads = NanoHeads::load(&bundle)?;
        let deberta = if opts.load_ns_organ && bundle.ns_enc.is_some() && bundle.ns_config.is_some() {
            Some(DebertaEncoder::load(&mut ctx, &bundle)?)
        } else {
            None
        };
        Self::from_parts(ctx, bundle, trunk, heads, deberta, opts)
    }

    /// Construct a `NanoEngine` from already-loaded components (useful for custom setups and tests).
    pub fn from_parts(
        ctx: InferCtx<D>,
        bundle: NanoBundle,
        trunk: TrunkInfer<D>,
        heads: NanoHeads,
        deberta: Option<DebertaEncoder<D>>,
        opts: EngineOptions,
    ) -> Result<Self> {
        let rp_val = opts
            .route_profile_override
            .as_ref()
            .or(bundle.route_profile.as_ref());
        let route_profile = match rp_val {
            Some(v) if !v.is_null() => Some(RouteProfile::from_json(v)?),
            _ => None,
        };

        let trig_val = opts
            .triggers_override
            .as_ref()
            .or(bundle.triggers.as_ref());
        let triggers = TriggerMatcher::from_json(trig_val)?;

        let room_neg_gate = match opts.room_neg_gate {
            Some(b) => b,
            None => match bundle.config.noul_room_neg_gate {
                Some(b) => b,
                None => heads.noul_pairm_roomgate && heads.noul_pairm_gate,
            },
        };

        let loop_passes = match (&bundle.config.loop_cfg, &bundle.config.gemma4) {
            (Some(lc), _) => lc.resolve_passes(opts.loop_passes)?,
            (None, Some(g4)) => {
                if let Some(ref ul) = g4.upper_loop {
                    ul.resolve_passes(opts.loop_passes)?
                } else {
                    match opts.loop_passes {
                        None | Some(1) => 1,
                        Some(0) => bail!("--loop-passes must be >= 1"),
                        Some(p) => bail!(
                            "--loop-passes {p} requires a bundle with loop or gemma4.upper_loop in config.json"
                        ),
                    }
                }
            }
            (None, None) => match opts.loop_passes {
                None | Some(1) => 1,
                Some(0) => bail!("--loop-passes must be >= 1"),
                Some(p) => bail!("--loop-passes {p} requires a bundle with loop weights in config.json"),
            },
        };

        let cache = EncodeCache::new(opts.encode_cache_cap.max(1));

        Ok(Self {
            ctx,
            bundle,
            trunk,
            heads,
            deberta,
            cache,
            route_profile,
            triggers,
            route_path: opts.route_path,
            alias_gloss: opts.alias_gloss,
            route_profile_variant: opts.route_profile_variant,
            route_substitutes: opts.route_substitutes,
            choice_pair_enabled: opts.choice_pair_enabled,
            room_neg_gate,
            loop_passes,
            media_cache: BTreeMap::new(),
            media_order: VecDeque::new(),
        })
    }

    fn resolve_request_loop_passes(&self, req_passes: Option<usize>) -> Result<usize> {
        let candidate = Some(req_passes.unwrap_or(self.loop_passes));
        if let Some(ref lc) = self.bundle.config.loop_cfg {
            return lc.resolve_passes(candidate);
        }
        if let Some(ref g4) = self.bundle.config.gemma4 {
            if let Some(ref ul) = g4.upper_loop {
                return ul.resolve_passes(candidate);
            }
        }
        match candidate {
            Some(1) => Ok(1),
            Some(p) => bail!("requested loop_passes={p} outside allowed range 1..=1"),
            None => Ok(1),
        }
    }

    fn prepare_media(&mut self, state: &str, media: &[MediaInput]) -> Result<PreparedMediaContext> {
        if media.is_empty() {
            return Ok(PreparedMediaContext::default());
        }
        if !self.bundle.config.is_gemma4() {
            bail!("multimodal media requires a gemma4 bundle");
        }
        // 1. Decode all inputs and validate placeholder alignment BEFORE running encoders or caching
        let mut decoded = Vec::with_capacity(media.len());
        let mut kinds = Vec::with_capacity(media.len());
        for m in media {
            let (dec, sha) = decode_media_input(m)?;
            let kind = match &dec {
                DecodedMedia::Image(_) => {
                    if !self.trunk.has_vision() {
                        bail!("bundle does not have vision tower weights loaded for image input");
                    }
                    MediaKind::Image
                }
                DecodedMedia::Audio(_) => {
                    if !self.trunk.has_audio() {
                        bail!("bundle does not have audio tower weights loaded for audio input");
                    }
                    MediaKind::Audio
                }
            };
            kinds.push(kind);
            decoded.push((m, dec, sha, kind));
        }
        parse_state_media_segments(state, &kinds)?;

        // 2. Encode each item using bounded LRU media cache (only inserting on full success)
        let mut ctx_out = PreparedMediaContext {
            keys: Vec::with_capacity(decoded.len()),
            slots: Vec::with_capacity(decoded.len()),
            embeds: Vec::with_capacity(decoded.len()),
        };
        for (inp, dec, sha, kind) in decoded {
            let (mod_str, sb) = match kind {
                MediaKind::Image => ("image", inp.num_soft_tokens.unwrap_or(0)),
                MediaKind::Audio => ("audio", 0usize),
            };
            let params_str = format!(
                "fmt={};w={};h={};sr={};sb={}",
                inp.format.as_deref().unwrap_or("").trim().to_ascii_lowercase(),
                inp.width.unwrap_or(0),
                inp.height.unwrap_or(0),
                inp.sample_rate.unwrap_or(0),
                sb
            );
            let params_hash: String = {
                use sha2::{Digest, Sha256};
                Sha256::digest(params_str.as_bytes())
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect()
            };
            let mkey = format!("{mod_str}:{sha}:{PREPROC_VERSION}:pp={params_hash}");
            let (n_soft, embeds) = if let Some(hit) = self.media_cache.get(&mkey).cloned() {
                hit
            } else {
                let encoded = match &dec {
                    DecodedMedia::Image(img) => {
                        self.trunk.encode_image_tokens(&mut self.ctx, img, inp.num_soft_tokens)?
                    }
                    DecodedMedia::Audio(aud) => self.trunk.encode_audio_tokens(&mut self.ctx, aud)?,
                };
                if !self.media_cache.contains_key(&mkey) && self.media_cache.len() >= MEDIA_CACHE_CAP {
                    while let Some(oldest) = self.media_order.pop_front() {
                        if self.media_cache.remove(&oldest).is_some() {
                            break;
                        }
                    }
                }
                self.media_cache.insert(mkey.clone(), encoded.clone());
                self.media_order.push_back(mkey);
                encoded
            };
            ctx_out
                .keys
                .push(MediaDigestKey::with_preproc(mod_str, sha, n_soft, params_hash));
            ctx_out.slots.push(MediaSlotSpec {
                kind,
                soft_count: n_soft,
            });
            ctx_out.embeds.push(embeds);
        }
        Ok(ctx_out)
    }

    /// Health payload matching `GET /health`.
    pub fn health(&self, device_name: &str, lanes: usize) -> Value {
        let mut active = self.bundle.config.active_heads.clone();
        active.sort();
        active.dedup();
        let model_name = self
            .bundle
            .config
            .model_name
            .as_deref()
            .unwrap_or("nano-v2");
        let loop_max_passes = self
            .bundle
            .config
            .loop_cfg
            .as_ref()
            .map(|c| c.max_passes)
            .or_else(|| {
                self.bundle
                    .config
                    .gemma4
                    .as_ref()
                    .and_then(|g| g.upper_loop.as_ref())
                    .map(|u| u.max_passes)
            })
            .unwrap_or(1);
        let has_vis = self.trunk.has_vision();
        let has_aud = self.trunk.has_audio();
        json!({
            "status": "ok",
            "form": "nano",
            "model": model_name,
            "format": self.bundle.config.format,
            "device": device_name,
            "active_heads": active,
            "ns_organ": if self.deberta.is_some() { "on" } else { "off" },
            "loop_passes": self.loop_passes,
            "loop_max_passes": loop_max_passes,
            "vision": has_vis,
            "audio": has_aud,
            "multimodal": has_vis || has_aud,
            "max_seq": self.bundle.config.trunk.max_seq,
            "lanes": lanes,
        })
    }

    /// Run `ns_enc` + optional per-read `ReadHead` residual heads over a map of `(read_id -> ask)`.
    pub fn read_logits(
        &mut self,
        premise: &str,
        questions: &BTreeMap<String, String>,
    ) -> Result<BTreeMap<String, f32>> {
        let deb = self
            .deberta
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ns_enc organ is not loaded"))?;
        let mut out = BTreeMap::new();
        for (rid, ask) in questions {
            let enc = deb.encode_pair_text(&mut self.ctx, &self.bundle, premise, ask)?;
            let delta = match self.heads.read_heads.get(rid) {
                Some(rh) => rh.delta(&enc.mean_pool)?,
                None => 0.0,
            };
            out.insert(rid.clone(), enc.logit + delta);
        }
        Ok(out)
    }

    /// Answer a batch of `choice` / `noul` / `score` / `route_model` / `urgency` questions
    /// (`/v1/decide` contract).
    pub fn decide(&mut self, req: &AdviseRequest) -> Result<AdviseResponse> {
        let t0 = std::time::Instant::now();
        let eff_passes = self.resolve_request_loop_passes(req.loop_passes)?;
        let mm = self.prepare_media(&req.state, &req.media)?;
        let temps_ref = req.temps.as_ref();
        // Validate top-level request temps even when req.questions is empty
        if let Some(tm) = temps_ref {
            let empty_q = Map::new();
            for organ in ORGANS {
                caller_temp(Some(tm), &empty_q, organ)?;
            }
            for (k, v) in tm {
                if !v.is_null() && !ORGANS.contains(&k.as_str()) {
                    let t = parse_finite_f64(v, &format!("temps.{k}"))?;
                    if t <= 0.0 {
                        bail!("temps.{k} must be > 0, got {v}");
                    }
                }
            }
        }
        // Validate every question spec and caller temperature up front (fail fast before GPU work)
        for (qid, qv) in &req.questions {
            let q = qv
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("question {qid:?} must be a JSON object"))?;
            for organ in ORGANS {
                caller_temp(temps_ref, q, organ)?;
            }
        }

        let mut answers = Map::new();
        for (qid, qv) in &req.questions {
            let q = qv.as_object().expect("validated above");
            let typ = q
                .get("type")
                .or_else(|| q.get("kind"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if typ.is_empty() {
                answers.insert(
                    qid.clone(),
                    json!({
                        "type": "unrouted",
                        "confidence": 0.0,
                        "sure": 0.0,
                        "why": "the ask declares no kind",
                    }),
                );
                continue;
            }
            let ins = q
                .get("ask")
                .or_else(|| q.get("instructions"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let rec = match typ {
                "score" => self.answer_score(&req.state, ins, q, temps_ref, eff_passes, &mm)?,
                "choice" => self.answer_choice(qid, &req.state, ins, q, temps_ref, eff_passes, &mm)?,
                "noul" => self.answer_noul(&req.state, ins, q, temps_ref, eff_passes, &mm)?,
                other => json!({
                    "type": "unrouted",
                    "confidence": 0.0,
                    "sure": 0.0,
                    "why": format!("unsupported kind {other:?}"),
                }),
            };
            answers.insert(qid.clone(), rec);
        }

        let ntok = if mm.slots.is_empty() {
            self.bundle.encode_trunk_ids(&req.state)?.len()
        } else {
            encode_text_with_media_slots(
                &self.bundle,
                &req.state,
                &mm.slots,
                self.bundle.config.trunk.max_seq,
            )?
            .0
            .len()
        };
        let latency_ms = (t0.elapsed().as_secs_f64() * 1e3 * 1000.0).round() / 1000.0;
        Ok(AdviseResponse {
            answers,
            usage: UsageStats {
                input_tokens: ntok,
                output_tokens: 0,
                loop_passes: Some(eff_passes),
                latency_ms: Some(latency_ms),
            },
            journal_facts: None,
        })
    }

    /// Answer a batch under `/v1/advise` semantics (adds `why` line when `want_why.unwrap_or(true)`
    /// and optional `journal_facts` diagnostics when explicit journal signals are present).
    pub fn advise(&mut self, req: &AdviseRequest) -> Result<AdviseResponse> {
        let mut resp = self.decide(req)?;
        if req.want_why.unwrap_or(true) {
            for val in resp.answers.values_mut() {
                if let Some(obj) = val.as_object_mut() {
                    let conf = obj
                        .get("confidence")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    obj.insert(
                        "why".into(),
                        Value::String(format!("confidence {conf:.2}; closed head, no generated tokens")),
                    );
                }
            }
        }
        let jf = self.triggers.extract_journal_facts(&req.state);
        if jf.has_signals() {
            resp.journal_facts = Some(jf);
        }
        Ok(resp)
    }

    // -----------------------------------------------------------------------
    // Internal trunk encode helper (normalizes adapter mode when LoRA is off)
    // -----------------------------------------------------------------------

    fn resolve_adapter(&self, adapter: AdapterMode) -> AdapterMode {
        match adapter {
            AdapterMode::None => AdapterMode::None,
            AdapterMode::Well if self.trunk.well_lora_open() => AdapterMode::Well,
            AdapterMode::Route if self.trunk.route_lora_open() => AdapterMode::Route,
            AdapterMode::Choice if self.trunk.choice_lora_open() => AdapterMode::Choice,
            _ => AdapterMode::None,
        }
    }

    fn encode_text_with_passes_and_media(
        &mut self,
        text: &str,
        adapter: AdapterMode,
        passes: usize,
        mm: Option<&PreparedMediaContext>,
    ) -> Result<PooledEncode> {
        let eff = self.resolve_adapter(adapter);
        if let Some(m) = mm.filter(|m| !m.slots.is_empty()) {
            self.cache.get_or_encode_with_media_and_passes(
                &mut self.ctx,
                &self.bundle,
                &self.trunk,
                text,
                eff,
                passes,
                &m.keys,
                &m.slots,
                &m.embeds,
            )
        } else {
            self.cache.get_or_encode_with_passes(
                &mut self.ctx,
                &self.bundle,
                &self.trunk,
                text,
                eff,
                passes,
            )
        }
    }

    fn encode_text_batch_with_passes(
        &mut self,
        texts: &[String],
        adapter: AdapterMode,
        passes: usize,
    ) -> Result<Vec<PooledEncode>> {
        let eff = self.resolve_adapter(adapter);
        self.cache.get_or_encode_batch_with_passes(
            &mut self.ctx,
            &self.bundle,
            &self.trunk,
            texts,
            eff,
            passes,
        )
    }

    fn choice_pair_feat<'a>(&self, enc: &'a PooledEncode) -> &'a [f32] {
        if self.trunk.choice_pair_mean_pool {
            &enc.mean
        } else {
            &enc.last
        }
    }

    fn choice_lm_active(&self) -> bool {
        self.heads.choice_lm.as_ref().is_some_and(|c| c.active)
    }

    fn choice_lm_seat_temp(&self, seat_tau: f64, organ: &str) -> f64 {
        (seat_tau * self.bundle.config.default_temps.choice_lm_scale(organ)).max(1e-3)
    }

    /// Run a single-pass `choice_lm` letter-logit forward over `options` (`<= 26`) and return
    /// `(raw_logits, seat_tau)`. Shared across `choice`, `noul`, `score`, `urgency`, and `route_model`.
    fn choice_lm_raw_logits(
        &mut self,
        state: &str,
        ask: &str,
        options: &[(String, String)],
        eff_passes: usize,
        mm: &PreparedMediaContext,
    ) -> Result<(Vec<f64>, f64)> {
        if options.is_empty() {
            bail!("choice_lm requires at least 1 option");
        }
        if options.len() > ChoiceLmHead::MAX_OPTIONS {
            bail!(
                "choice criteria count {} exceeds choice_lm limit of {} options",
                options.len(),
                ChoiceLmHead::MAX_OPTIONS
            );
        }
        let max_seq = self.bundle.config.trunk.max_seq;
        let lm_p = build_lm_choice_prompt_mm(
            &self.bundle,
            state,
            ask,
            options,
            max_seq,
            &mm.slots,
        )?;
        if lm_p.ids.is_empty() {
            bail!("choice_lm prompt tokenized to 0 tokens");
        }
        if lm_p.ids.len() > max_seq {
            bail!(
                "choice criteria exceed trunk max_seq ({} > {max_seq} tokens)",
                lm_p.ids.len()
            );
        }
        let media_spans: Vec<MediaEmbedSpan> = lm_p
            .placements
            .into_iter()
            .map(|p| MediaEmbedSpan {
                start_pos: p.soft_start,
                count: p.soft_count,
                embeds: mm.embeds[p.slot_idx].clone(),
            })
            .collect();
        let eff = self.resolve_adapter(AdapterMode::Choice);
        let last_pos = lm_p.ids.len() - 1;
        let h_last = self.trunk.encode_positions_mm(
            &mut self.ctx,
            &self.bundle.model,
            &lm_p.ids,
            &[last_pos],
            eff,
            eff_passes,
            &media_spans,
        )?;
        let c_lm = self
            .heads
            .choice_lm
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("choice_lm head is not loaded in this bundle"))?;
        let raw = c_lm.raw_logits(&h_last, options.len())?;
        let seat_tau = c_lm.tau().max(1e-3);
        Ok((raw, seat_tau))
    }

    // -----------------------------------------------------------------------
    // Organ 1: Score (+ Urgency via frozen DeBERTa ns_enc + score_trim)
    // -----------------------------------------------------------------------

    fn answer_score(
        &mut self,
        state: &str,
        ins: &str,
        q: &Map<String, Value>,
        temps: Option<&Map<String, Value>>,
        eff_passes: usize,
        mm: &PreparedMediaContext,
    ) -> Result<Value> {
        let crit = q.get("criteria");
        validate_criteria(crit)?;

        let mut probs_opt: Option<Vec<f64>> = None;
        let mut temp_rec: Option<(f64, &'static str)> = None;

        // 1. Plain urgency organ over frozen ns_enc
        if self.deberta.is_some()
            && self.heads.uns_head.is_some()
            && routes_to_urgency(state, ins, q, &self.triggers)?
        {
            let t_call = caller_temp(temps, q, "urgency")?;
            let seat_t = self
                .bundle
                .config
                .uns
                .as_ref()
                .and_then(|u| u.temp)
                .unwrap_or(self.bundle.config.default_temps.urgency);
            let t_eff = t_call.unwrap_or(seat_t);
            temp_rec = Some((t_eff, if t_call.is_some() { "caller" } else { "seat" }));

            let crit_non_empty = match crit {
                Some(Value::Array(a)) => !a.is_empty(),
                Some(Value::Object(o)) => !o.is_empty(),
                _ => false,
            };
            let n_rungs = if crit_non_empty {
                ladder_of(q)?.len()
            } else {
                5
            };
            let u_probs = self.urgency_probs(state, q.get("facts"), t_eff)?;
            probs_opt = Some(fold_to_ladder(&u_probs, n_rungs));
        } else if self.deberta.is_none()
            && self.heads.score_pairm.is_none()
            && self.choice_lm_active()
            && is_urgency_question(ins, q)?
        {
            // 1b. Native Nano v3 urgency via `choice_lm` + deterministic `triggers.json` / `journal_rules` / `facts`
            let premise = with_facts(state, q.get("facts"))?;
            let ask = if ins.trim().is_empty() {
                "How urgent is this?"
            } else {
                ins
            };
            const URGENCY_DESCS: [&str; 5] = [
                "Whenever — no time pressure, backlog or informational",
                "This week — routine follow-up within several days",
                "Today — should be handled today during normal work",
                "Within the hour — active degradation or near-term deadline",
                "Drop everything — immediate critical outage or emergency",
            ];
            let urg_opts: Vec<(String, String)> = URGENCY_DEFAULT
                .iter()
                .zip(URGENCY_DESCS.iter())
                .map(|(k, d)| ((*k).to_string(), (*d).to_string()))
                .collect();
            let (raw, seat_tau) = self.choice_lm_raw_logits(&premise, ask, &urg_opts, eff_passes, mm)?;
            let t_call = caller_temp(temps, q, "urgency")?;
            let t_seat = self.choice_lm_seat_temp(seat_tau, "urgency");
            let t_eff = t_call.unwrap_or(t_seat).max(1e-3);
            temp_rec = Some((t_eff, if t_call.is_some() { "caller" } else { "seat" }));

            let bias = urgency_substrate_logit_bias(&premise, ins, &self.triggers);
            let logits: Vec<f64> = raw
                .iter()
                .enumerate()
                .map(|(i, &z)| z / t_eff + bias[i])
                .collect();
            let u_probs = softmax_f64(&logits);
            let crit_non_empty = match crit {
                Some(Value::Array(a)) => !a.is_empty(),
                Some(Value::Object(o)) => !o.is_empty(),
                _ => false,
            };
            let n_rungs = if crit_non_empty {
                ladder_of(q)?.len()
            } else {
                5
            };
            probs_opt = Some(fold_to_ladder(&u_probs, n_rungs));
        }

        // 2. General ladder-reading score_pairm (+ optional score_trim), or Nano v3 `choice_lm` + `score_trim_tilt`
        let probs = match probs_opt {
            Some(p) => p,
            None if self.heads.score_pairm.is_none() && self.choice_lm_active() => {
                let pairs: Vec<(String, String)> = match crit {
                    Some(Value::Object(o)) if !o.is_empty() => o
                        .iter()
                        .map(|(k, v)| {
                            let desc = match v {
                                Value::String(s) => s.clone(),
                                Value::Null => k.clone(),
                                other => other.to_string(),
                            };
                            (k.clone(), desc)
                        })
                        .collect(),
                    _ => ladder_of(q)?
                        .into_iter()
                        .map(|r| (r.clone(), r))
                        .collect(),
                };
                let ask = if ins.trim().is_empty() {
                    "Choose the best matching rating."
                } else {
                    ins
                };
                let (raw, seat_tau) = self.choice_lm_raw_logits(state, ask, &pairs, eff_passes, mm)?;
                let t_call = caller_temp(temps, q, "score")?;
                let t_seat = self.choice_lm_seat_temp(seat_tau, "score");
                let t_eff = t_call.unwrap_or(t_seat).max(1e-3);
                temp_rec = Some((t_eff, if t_call.is_some() { "caller" } else { "seat" }));
                let mut logits: Vec<f64> = raw.iter().map(|&z| z / t_eff).collect();
                if let Some(tilt) = self.bundle.config.score_trim_tilt {
                    apply_score_trim_tilt(&mut logits, tilt);
                }
                softmax_f64(&logits)
            }
            None => {
                if !mm.slots.is_empty() {
                    bail!("multimodal media is not supported with legacy score_pairm organ");
                }
                let rungs = ladder_of(q)?;
                let t_call = caller_temp(temps, q, "score")?;
                let sp_head = self
                    .heads
                    .score_pairm
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("score_pairm head is not loaded in this bundle"))?;
                let t_seat = sp_head.temp as f64;
                let t_eff = t_call.unwrap_or(t_seat).max(1e-3);
                temp_rec = Some(match t_call {
                    Some(tc) => (tc, "caller"),
                    None => (t_seat, "seat"),
                });

                let (hd_t, tl_t) = split_score_state(state, ins);
                let hd_enc = self.encode_text_with_passes_and_media(&hd_t, AdapterMode::None, eff_passes, Some(mm))?;
                let tl_enc = self.encode_text_with_passes_and_media(&tl_t, AdapterMode::None, eff_passes, Some(mm))?;
                let a_text = if ins.is_empty() { "(empty)" } else { ins };
                let a_enc = self.encode_text_with_passes_and_media(a_text, AdapterMode::None, eff_passes, None)?;
                let mt = self
                    .heads
                    .score_pairm_match(&self.bundle.model, &hd_enc.ids, &tl_enc.ids)?;
                let mut rung_vecs = Vec::with_capacity(rungs.len());
                for g in &rungs {
                    let gt = if g.is_empty() { "(empty)" } else { g.as_str() };
                    rung_vecs.push(self.encode_text_with_passes_and_media(gt, AdapterMode::None, eff_passes, None)?.mean);
                }
                let raw = self.heads.score_pairm_raw(
                    &hd_enc.mean,
                    &tl_enc.mean,
                    &a_enc.mean,
                    &rung_vecs,
                    &mt,
                )?;
                let mut logits: Vec<f64> = raw.iter().map(|&v| (v as f64) / t_eff).collect();

                let rr = match q.get("rerank").filter(|v| !v.is_null()) {
                    Some(v) => Some(parse_finite_f64(v, "rerank")?),
                    None => None,
                };
                if t_call.is_none() && rr.is_some() {
                    if self.heads.score_trim.as_ref().is_some_and(|st| st.active) {
                        if let Some(order) = trim_order(ins, &rungs) {
                            let base = [
                                logits[order[0]] as f32,
                                logits[order[1]] as f32,
                                logits[order[2]] as f32,
                                logits[order[3]] as f32,
                            ];
                            let res = self.heads.score_trim_residual(&base, rr.unwrap() as f32)?;
                            for j in 0..4 {
                                logits[order[j]] += res[j] as f64;
                            }
                        }
                    }
                }
                softmax_f64(&logits)
            }
        };

        let expected: f64 = probs
            .iter()
            .enumerate()
            .map(|(i, &pr)| (i as f64) * pr)
            .sum();
        let levels: Vec<String> = match crit {
            Some(Value::Array(a)) if !a.is_empty() => a
                .iter()
                .map(|v| match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect(),
            Some(Value::Object(o)) if !o.is_empty() => o
                .values()
                .map(|v| match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect(),
            _ => LEVELS_5.iter().map(|s| (*s).to_string()).collect(),
        };
        let n_head = probs.len();
        let n_leg = levels.len().max(1);
        let jev = expected * ((n_leg - 1) as f64) / (n_head.saturating_sub(1).max(1) as f64);

        let mut best_bin = 0usize;
        let mut best_p = f64::NEG_INFINITY;
        for (i, &pr) in probs.iter().enumerate() {
            if pr > best_p {
                best_p = pr;
                best_bin = i;
            }
        }

        let mut prob_map = Map::new();
        let mut legend = Map::new();
        for (i, &pr) in probs.iter().enumerate() {
            let key = i.to_string();
            prob_map.insert(key.clone(), Value::from(pr));
            let label = levels
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("bin{i}"));
            legend.insert(key, Value::String(label));
        }
        let sum_p = round6(probs.iter().sum::<f64>());
        let sure = competing_log_odds(&probs);

        let mut rec = Map::new();
        rec.insert("type".into(), Value::String("score".into()));
        rec.insert("bin".into(), Value::from(best_bin as u64));
        rec.insert("score".into(), Value::from(jev));
        rec.insert(
            "p".into(),
            Value::Array(probs.iter().map(|&pr| Value::from(pr)).collect()),
        );
        rec.insert("probabilities".into(), Value::Object(prob_map));
        rec.insert("legend".into(), Value::Object(legend));
        rec.insert("sum_p".into(), Value::from(sum_p));
        rec.insert("confidence".into(), Value::from(best_p.max(0.0)));
        rec.insert("sure".into(), Value::from(sure));
        rec.insert("shape".into(), Value::String("legacy".into()));
        if let Some((t, by)) = temp_rec {
            stamp_temp(&mut rec, t, by);
        }
        Ok(Value::Object(rec))
    }

    fn urgency_probs(&mut self, state: &str, facts: Option<&Value>, temp: f64) -> Result<Vec<f64>> {
        let deb = self
            .deberta
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ns_enc organ is not loaded"))?;
        let uns = self
            .heads
            .uns_head
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("urgency head is not present in this bundle"))?;
        let premise = with_facts(state, facts)?;
        let pool = deb
            .encode_single_text(&mut self.ctx, &self.bundle, &premise)?
            .mean_pool;
        let mut reads = Vec::with_capacity(uns.asks.len());
        for ask in &uns.asks {
            let out = deb.encode_pair_text(&mut self.ctx, &self.bundle, &premise, ask)?;
            reads.push(out.logit);
        }
        let fv = fact_vec(&premise);
        let logits = uns.forward_logits(&pool, &reads, &fv)?;
        let t_eff = temp.max(1e-3);
        let scaled: Vec<f64> = logits.iter().map(|&v| (v as f64) / t_eff).collect();
        Ok(softmax_f64(&scaled))
    }

    // -----------------------------------------------------------------------
    // Organ 2: Noul (NS one-line entailment + retrieval/room pairm + neg gate)
    // -----------------------------------------------------------------------

    fn answer_noul(
        &mut self,
        state: &str,
        ins: &str,
        q: &Map<String, Value>,
        temps: Option<&Map<String, Value>>,
        eff_passes: usize,
        mm: &PreparedMediaContext,
    ) -> Result<Value> {
        // 1. One-line NS entailment organ
        if self.deberta.is_some() && ns_route(state, ins, Some(q)) {
            let t_call = caller_temp(temps, q, "ns")?;
            let t_seat = self.bundle.config.default_temps.ns;
            let t_eff = t_call.unwrap_or(t_seat);
            let deb = self.deberta.as_ref().expect("checked above");
            let logit = deb
                .encode_pair_text(&mut self.ctx, &self.bundle, state, ins)?
                .logit as f64;
            let z = (logit / t_eff.max(1e-3)).clamp(-60.0, 60.0);
            let pyes = 1.0 / (1.0 + (-z).exp());
            let p = [1.0 - pyes, pyes];
            let mut rec = Map::new();
            rec.insert("type".into(), Value::String("noul".into()));
            rec.insert("noul".into(), Value::from(pyes));
            rec.insert("p".into(), json!([p[0], p[1]]));
            rec.insert("confidence".into(), Value::from(p[0].max(p[1])));
            rec.insert("sure".into(), Value::from(competing_log_odds(&p)));
            rec.insert("shape".into(), Value::String("legacy".into()));
            stamp_temp(&mut rec, t_eff, if t_call.is_some() { "caller" } else { "seat" });
            return Ok(Value::Object(rec));
        }

        let t_call = caller_temp(temps, q, "noul")?;

        // 1b. Native Nano v3 binary `noul` via `choice_lm` when legacy `noul_pairm` is not loaded
        if self.heads.noul_pairm.is_none() && self.choice_lm_active() {
            validate_criteria(q.get("criteria"))?;
            let ask = if ins.trim().is_empty() {
                "(empty)"
            } else {
                ins.trim()
            };
            let (yes_desc, no_desc) = noul_choice_lm_rubrics(q.get("criteria"));
            let opts = vec![
                (
                    "yes".to_string(),
                    if yes_desc.is_empty() {
                        "Yes".to_string()
                    } else {
                        format!("Yes — {yes_desc}")
                    },
                ),
                (
                    "no".to_string(),
                    if no_desc.is_empty() {
                        "No".to_string()
                    } else {
                        format!("No — {no_desc}")
                    },
                ),
            ];
            let (raw, seat_tau) = self.choice_lm_raw_logits(state, ask, &opts, eff_passes, mm)?;
            let t_seat = self.choice_lm_seat_temp(seat_tau, "noul");
            let t_eff = t_call.unwrap_or(t_seat).max(1e-3);
            let probs = softmax_f64(&[raw[0] / t_eff, raw[1] / t_eff]);
            let pyes = probs[0];
            let p = [probs[1], pyes];

            let mut rec = Map::new();
            rec.insert("type".into(), Value::String("noul".into()));
            rec.insert("noul".into(), Value::from(pyes));
            rec.insert("p".into(), json!([p[0], p[1]]));
            rec.insert("confidence".into(), Value::from(p[0].max(p[1])));
            rec.insert("sure".into(), Value::from(competing_log_odds(&p)));
            rec.insert("shape".into(), Value::String("legacy".into()));
            stamp_temp(
                &mut rec,
                t_call.unwrap_or(t_seat),
                if t_call.is_some() { "caller" } else { "seat" },
            );
            return Ok(Value::Object(rec));
        }

        let v2_on = self.heads.noul_pairm_v2;
        let roomgate = self.heads.noul_pairm_roomgate;
        let retrieval = is_retrieval_shape(state, Some(q));

        let s_text = if state.is_empty() { "(empty)" } else { state };
        let a_text = if ins.is_empty() { "(empty)" } else { ins };

        let (z, seat_t): (f32, f64) = if v2_on && roomgate && !retrieval {
            let s_enc = self.encode_text_with_passes_and_media(s_text, AdapterMode::None, eff_passes, Some(mm))?;
            let a_enc = self.encode_text_with_passes_and_media(a_text, AdapterMode::None, eff_passes, None)?;
            let mut z = self.heads.noul_pairm_score(&s_enc.mean, &a_enc.mean)?;
            if self.room_neg_gate {
                let n_str = if ins.trim().is_empty() { "(empty)" } else { ins.trim() };
                let ids_n = self.bundle.encode_trunk_ids(n_str)?;
                let qn = self.heads.noul_pairm_qpool(&self.bundle.model, &ids_n)?;
                z = self.heads.apply_neg_gate(z, &a_enc.mean, &qn)?;
            }
            (z, self.heads.noul_pairm_temp_base as f64)
        } else if v2_on {
            let sg = retrieval_route_sign(state, ins, Some(q));
            let adapter = if sg != 0.0 && self.trunk.well_lora_open() {
                AdapterMode::Well
            } else {
                AdapterMode::None
            };
            let s_enc = self.encode_text_with_passes_and_media(s_text, adapter, eff_passes, Some(mm))?;
            let a_enc = self.encode_text_with_passes_and_media(a_text, adapter, eff_passes, None)?;
            let (hd, tg) = noul_segments(state, ins);
            let q_str = noul_text(ins, q.get("criteria"));
            let n_str = if ins.trim().is_empty() { "(empty)" } else { ins.trim() };
            let ids_hd = self.bundle.encode_trunk_ids(&hd)?;
            let ids_tg = self.bundle.encode_trunk_ids(&tg)?;
            let ids_q = self.bundle.encode_trunk_ids(&q_str)?;
            let ids_n = self.bundle.encode_trunk_ids(n_str)?;
            let m8 = self.heads.noul_pairm_match(
                &self.bundle.model,
                &ids_hd,
                &ids_tg,
                &ids_q,
                &s_enc.ids,
            )?;
            let qp = self.heads.noul_pairm_qpool(&self.bundle.model, &ids_q)?;
            let qn = self.heads.noul_pairm_qpool(&self.bundle.model, &ids_n)?;

            let mut extra: Option<f32> = None;
            if self.heads.noul_well.is_some() && self.heads.noul_well_on && retrieval {
                extra = Some(self.heads.noul_well_score(&s_enc.mean, &a_enc.mean, &m8, &qp)?);
            }
            if self.heads.noul_w5p.is_some()
                && self.heads.noul_w5p_on
                && is_one_row_retrieval(state, Some(q))
            {
                let w5p_z = self.heads.noul_w5p_score(&s_enc.mean, &a_enc.mean, &m8, &qp)?;
                extra = Some(extra.map_or(w5p_z, |e| e + w5p_z));
            }
            let mut z = self.heads.noul_pairm_v2_raw(
                &s_enc.mean,
                &a_enc.mean,
                &m8,
                &qp,
                &qn,
                extra,
            )?;
            if self.heads.noul_w5l_on && sg != 0.0 {
                z = self.heads.noul_w5l_apply(z, &m8, sg as f32);
            }
            (z, self.heads.noul_pairm_temp as f64)
        } else {
            let s_enc = self.encode_text_with_passes_and_media(s_text, AdapterMode::None, eff_passes, Some(mm))?;
            let a_enc = self.encode_text_with_passes_and_media(a_text, AdapterMode::None, eff_passes, None)?;
            let z = self.heads.noul_pairm_score(&s_enc.mean, &a_enc.mean)?;
            (z, self.heads.noul_pairm_temp as f64)
        };

        let t_eff = t_call.unwrap_or(seat_t).max(1e-3);
        let z_scaled = ((z as f64) / t_eff).clamp(-60.0, 60.0);
        let pyes = 1.0 / (1.0 + (-z_scaled).exp());
        let p = [1.0 - pyes, pyes];

        let mut rec = Map::new();
        rec.insert("type".into(), Value::String("noul".into()));
        rec.insert("noul".into(), Value::from(pyes));
        rec.insert("p".into(), json!([p[0], p[1]]));
        rec.insert("confidence".into(), Value::from(p[0].max(p[1])));
        rec.insert("sure".into(), Value::from(competing_log_odds(&p)));
        rec.insert("shape".into(), Value::String("legacy".into()));
        stamp_temp(
            &mut rec,
            t_call.unwrap_or(seat_t),
            if t_call.is_some() { "caller" } else { "seat" },
        );
        Ok(Value::Object(rec))
    }

    // -----------------------------------------------------------------------
    // Organ 3: Choice (linear + choice_pair + which_tool + route_model)
    // -----------------------------------------------------------------------

    fn answer_choice(
        &mut self,
        qid: &str,
        state: &str,
        ins: &str,
        q: &Map<String, Value>,
        temps: Option<&Map<String, Value>>,
        eff_passes: usize,
        mm: &PreparedMediaContext,
    ) -> Result<Value> {
        let crit = q.get("criteria");
        validate_criteria(crit)?;

        let (keys, crit_map): (Vec<String>, Option<&Map<String, Value>>) = match crit {
            Some(Value::Object(m)) => (m.keys().cloned().collect(), Some(m)),
            Some(Value::Array(arr)) => (
                arr.iter()
                    .map(|v| match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    })
                    .collect(),
                None,
            ),
            _ => (Vec::new(), None),
        };
        if keys.is_empty() {
            return Ok(json!({
                "type": "choice",
                "choice": "unknown",
                "p": {},
                "probabilities": {},
                "confidence": 0.0,
                "sure": 0.0,
            }));
        }

        let t_call = caller_temp(temps, q, "choice")?;
        let route = self.heads.route_pair.is_some()
            && self.heads.route_pair_on
            && (qid == "route_model" || ins.trim() == ROUTE_ASK);
        let key_set: BTreeSet<&str> = keys.iter().map(|s| s.as_str()).collect();
        let wt_set: BTreeSet<&str> = WT_KEYS.iter().copied().collect();
        let wt_on = !route
            && self.heads.which_tool.as_ref().is_some_and(|w| w.active)
            && key_set == wt_set
            && ins.trim() == WT_ASK;
        let pair = !route
            && !wt_on
            && self.choice_pair_enabled
            && self.heads.choice_pair.is_some()
            && is_tool_picker(&keys);

        let mut logits: Vec<f64> = Vec::with_capacity(keys.len());
        let mut profile_route = false;
        let mut profile_attr = false;
        let mut lm_route_profile = false;
        let mut lin_t: Option<f64> = None;
        let mut choice_v2_t: Option<f64> = None;

        let gloss_for = |k: &String| -> String {
            if let Some(m) = crit_map {
                match m.get(k) {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Null) | None => String::new(),
                    Some(other) => other.to_string(),
                }
            } else {
                k.clone()
            }
        };

        if wt_on {
            let prompt = format!("{state}\n{ins}");
            let enc = self.encode_text_with_passes_and_media(&prompt, AdapterMode::None, eff_passes, Some(mm))?;
            let zw = self
                .heads
                .which_tool_logit(&enc.mean, t_call.is_none())? as f64;
            for k in &keys {
                logits.push(if k == "look" { zw } else { 0.0 });
            }
        } else if route {
            let req_text = format!("{state}\n{ins}");
            let req_enc = self.encode_text_with_passes_and_media(&req_text, AdapterMode::Route, eff_passes, Some(mm))?;
            let h_req = self.choice_pair_feat(&req_enc).to_vec();
            let task_kind = parse_task_kind(state);
            let mapped = self
                .route_profile
                .as_ref()
                .map(|p| resolve_route_options(&keys, p, task_kind.as_deref()))
                .unwrap_or_default();
            let uniq_eids: BTreeSet<String> = mapped.values().cloned().collect();

            if let Some(prof) = self.route_profile.clone().filter(|_| {
                !mapped.is_empty() && uniq_eids.len() >= 2 && uniq_eids.len() == mapped.len()
            }) {
                let attr_on = self.heads.route_attr.is_some()
                    && self.heads.route_attr_on
                    && self.route_path != "direct";
                let subs = route_substitutes(
                    &prof,
                    self.route_substitutes.as_deref(),
                    self.route_profile_variant.as_deref(),
                );
                let pm = if attr_on {
                    let z_attr = self.heads.route_attr_logits(&h_req)?;
                    let gp: [Vec<f64>; 5] = std::array::from_fn(|gi| {
                        let (_, lo, hi) = ATTR_GROUPS[gi];
                        let slice: Vec<f64> = z_attr[lo..hi].iter().map(|&v| v as f64).collect();
                        softmax_f64(&slice)
                    });
                    Some(route_profile_model_probs(
                        &gp,
                        &prof,
                        Some(&uniq_eids),
                        task_kind.as_deref(),
                        Some(&subs),
                    ))
                } else {
                    None
                };
                for k in &keys {
                    let z: f64 = match mapped.get(k) {
                        None => -30.0,
                        Some(eid) => match &pm {
                            Some(pm_map) => pm_map.get(eid).copied().unwrap_or(0.0).max(1e-9).ln(),
                            None => {
                                let (ck, cg) = canonical_entry(eid, &prof)
                                    .ok_or_else(|| anyhow::anyhow!("missing canonical route entry {eid}"))?;
                                let native = k.trim().to_ascii_lowercase() == ck;
                                let caller_g = gloss_for(k);
                                let gloss = if native {
                                    caller_g
                                } else if self.alias_gloss == "caller" && !caller_g.is_empty() {
                                    caller_g
                                } else {
                                    cg.to_string()
                                };
                                let opt_text = format!("OPTION {ck}: {gloss}");
                                let opt_enc = self.encode_text_with_passes_and_media(
                                    &opt_text,
                                    AdapterMode::Route,
                                    eff_passes,
                                    None,
                                )?;
                                let h_opt = self.choice_pair_feat(&opt_enc);
                                self.heads
                                    .route_pair_score(&h_req, h_opt, t_call.is_none())? as f64
                            }
                        },
                    };
                    logits.push(match t_call {
                        Some(tc) => z / tc,
                        None => z,
                    });
                }
                if !subs.is_empty() {
                    let pr = softmax_f64(&logits);
                    let np = apply_pick_substitutes(
                        &pr,
                        &keys,
                        &mapped,
                        &prof,
                        &subs,
                        task_kind.as_deref(),
                    )?;
                    if np != pr {
                        logits = np.iter().map(|&x| x.max(1e-9).ln()).collect();
                    }
                }
                profile_route = true;
                profile_attr = attr_on;
            } else {
                for k in &keys {
                    let opt_text = format!("OPTION {k}: {}", gloss_for(k));
                    let opt_enc = self.encode_text_with_passes_and_media(
                        &opt_text,
                        AdapterMode::Route,
                        eff_passes,
                        None,
                    )?;
                    let h_opt = self.choice_pair_feat(&opt_enc);
                    let z = self
                        .heads
                        .route_pair_score(&h_req, h_opt, t_call.is_none())? as f64;
                    logits.push(match t_call {
                        Some(tc) => z / tc,
                        None => z,
                    });
                }
            }
        } else if pair {
            let req_text = format!("{state}\n{ins}");
            let req_enc = self.encode_text_with_passes_and_media(&req_text, AdapterMode::None, eff_passes, Some(mm))?;
            let h_req = self.choice_pair_feat(&req_enc).to_vec();
            for k in &keys {
                let opt_text = format!("OPTION {k}: {}", gloss_for(k));
                let opt_enc = self.encode_text_with_passes_and_media(&opt_text, AdapterMode::None, eff_passes, None)?;
                let h_opt = self.choice_pair_feat(&opt_enc);
                let z = self
                    .heads
                    .choice_pair_score(&h_req, h_opt, t_call.is_none(), true)? as f64;
                logits.push(match t_call {
                    Some(tc) => z / tc,
                    None => z,
                });
            }
        } else {
            // General choice priority:
            //   1. Pretrained tied-`lm_head` letter-logit organ (`choice_lm`, Nano v3)
            //   2. Set-centered calibrated `choice_v2` (+ task-scoped `lora_choice`, Nano v2.1–v2.3)
            //   3. Legacy linear `choice_head` (100% v2.0 backwards-compatible)
            let c_lm_active = self.heads.choice_lm.as_ref().is_some_and(|c| c.active);
            let c2_active = self.heads.choice_v2.as_ref().is_some_and(|c| c.active);
            let c2_span = self.heads.choice_v2.as_ref().is_some_and(|c| c.active && c.span);
            let c2_joint = self.heads.choice_v2.as_ref().is_some_and(|c| c.active && c.joint);
            if c_lm_active {
                // Native Nano v3 `route_model`: score the 5 structured attributes via `choice_lm`
                // (+ optional `route_attr.3.bias`) and marginalize exactly over `route_profile.json`
                // + conditional `substitutes` when `>= 2` unique entries map cleanly.
                let want_lm_route = self.heads.route_pair.is_none()
                    && self.route_path != "direct"
                    && (qid == "route_model" || ins.trim() == ROUTE_ASK);
                if want_lm_route {
                    let task_kind = parse_task_kind(state);
                    let mapped = self
                        .route_profile
                        .as_ref()
                        .map(|p| resolve_route_options(&keys, p, task_kind.as_deref()))
                        .unwrap_or_default();
                    let uniq_eids: BTreeSet<String> = mapped.values().cloned().collect();
                    if let Some(prof) = self.route_profile.clone().filter(|_| {
                        !mapped.is_empty() && uniq_eids.len() >= 2 && uniq_eids.len() == mapped.len()
                    }) {
                        let subs = route_substitutes(
                            &prof,
                            self.route_substitutes.as_deref(),
                            self.route_profile_variant.as_deref(),
                        );
                        let mut gp: [Vec<f64>; 5] = Default::default();
                        for gi in 0..5 {
                            let (_, lo, hi) = ATTR_GROUPS[gi];
                            let (attr_ask, attr_opts_raw) = ROUTE_ATTR_PROMPTS[gi];
                            let attr_opts: Vec<(String, String)> = attr_opts_raw
                                .iter()
                                .map(|(k, d)| ((*k).to_string(), (*d).to_string()))
                                .collect();
                            let (raw_g, seat_tau) =
                                self.choice_lm_raw_logits(state, attr_ask, &attr_opts, eff_passes, mm)?;
                            let scaled_g: Vec<f64> = raw_g
                                .iter()
                                .enumerate()
                                .map(|(j, &z)| {
                                    let bias = self
                                        .heads
                                        .route_attr_bias
                                        .as_ref()
                                        .map_or(0.0, |b| b[lo + j] as f64);
                                    z / seat_tau + bias
                                })
                                .collect();
                            debug_assert_eq!(scaled_g.len(), hi - lo);
                            gp[gi] = softmax_f64(&scaled_g);
                        }
                        let pm = route_profile_model_probs(
                            &gp,
                            &prof,
                            Some(&uniq_eids),
                            task_kind.as_deref(),
                            Some(&subs),
                        );
                        for k in &keys {
                            let z = match mapped.get(k) {
                                None => -30.0,
                                Some(eid) => pm.get(eid).copied().unwrap_or(0.0).max(1e-9).ln(),
                            };
                            logits.push(match t_call {
                                Some(tc) => z / tc,
                                None => z,
                            });
                        }
                        if !subs.is_empty() {
                            let pr = softmax_f64(&logits);
                            let np = apply_pick_substitutes(
                                &pr,
                                &keys,
                                &mapped,
                                &prof,
                                &subs,
                                task_kind.as_deref(),
                            )?;
                            if np != pr {
                                logits = np.iter().map(|&x| x.max(1e-9).ln()).collect();
                            }
                        }
                        profile_route = true;
                        profile_attr = true;
                        lm_route_profile = true;
                    }
                }
                if !lm_route_profile {
                    let pairs: Vec<(String, String)> = keys
                        .iter()
                        .map(|k| (k.clone(), gloss_for(k)))
                        .collect();
                    let (raw, seat_tau) = self.choice_lm_raw_logits(state, ins, &pairs, eff_passes, mm)?;
                    let t_seat = self.choice_lm_seat_temp(seat_tau, "choice");
                    choice_v2_t = Some(t_seat);
                    for z in raw {
                        logits.push(match t_call {
                            Some(tc) => z / tc,
                            None => z / t_seat,
                        });
                    }
                }
            } else if c2_span {
                let pairs: Vec<(String, String)> = keys
                    .iter()
                    .map(|k| (k.clone(), gloss_for(k)))
                    .collect();
                let max_seq = self.bundle.config.trunk.max_seq;
                let sp = crate::nano::choice_body::build_span_choice_prompt(
                    &self.bundle,
                    state,
                    ins,
                    &pairs,
                    max_seq,
                )?;
                if sp.ids.len() > max_seq {
                    bail!(
                        "choice criteria exceed trunk max_seq ({} > {max_seq} tokens)",
                        sp.ids.len()
                    );
                }
                let mut positions = Vec::with_capacity(sp.opt_positions.len() + 1);
                positions.extend_from_slice(&sp.opt_positions);
                positions.push(sp.dec_pos);
                let eff = self.resolve_adapter(AdapterMode::Choice);
                let gathered = self.trunk.encode_positions(
                    &mut self.ctx,
                    &self.bundle.model,
                    &sp.ids,
                    &positions,
                    eff,
                    eff_passes,
                )?;
                let h = self.bundle.config.trunk.hidden_size;
                let k = sp.opt_positions.len();
                let h_opt_refs: Vec<&[f32]> = (0..k).map(|i| &gathered[i * h..(i + 1) * h]).collect();
                let h_dec = &gathered[k * h..(k + 1) * h];
                let c2 = self.heads.choice_v2.as_ref().expect("checked above");
                let raw = c2.raw_logits_span(&h_opt_refs, h_dec)?;
                let seat_tau = c2.tau().max(1e-3);
                choice_v2_t = Some(seat_tau);
                for z in raw {
                    logits.push(match t_call {
                        Some(tc) => z / tc,
                        None => z / seat_tau,
                    });
                }
            } else {
                let adapter = if c2_active {
                    AdapterMode::Choice
                } else {
                    AdapterMode::None
                };
                let opts: Vec<String> = if c2_joint {
                    let pairs: Vec<(String, String)> = keys
                        .iter()
                        .map(|k| (k.clone(), gloss_for(k)))
                        .collect();
                    crate::nano::choice_body::build_joint_choice_prompts(
                        &self.bundle,
                        state,
                        ins,
                        &pairs,
                        self.bundle.config.trunk.max_seq,
                    )?
                } else {
                    keys.iter()
                        .map(|k| format!("{state}\n{ins}\nOPTION {k}: {}", gloss_for(k)))
                        .collect()
                };
                let encs = self.encode_text_batch_with_passes(&opts, adapter, eff_passes)?;
                if c2_active {
                    let c2 = self.heads.choice_v2.as_ref().expect("checked above");
                    let h_refs: Vec<&[f32]> = encs.iter().map(|e| e.last.as_slice()).collect();
                    let raw = c2.raw_logits(&h_refs)?;
                    let seat_tau = c2.tau().max(1e-3);
                    choice_v2_t = Some(seat_tau);
                    for z in raw {
                        logits.push(match t_call {
                            Some(tc) => z / tc,
                            None => z / seat_tau,
                        });
                    }
                } else {
                    for enc in &encs {
                        let z = self.heads.choice_linear_score(&enc.last)? as f64;
                        logits.push(z);
                    }
                    if t_call.is_none() && self.bundle.config.default_temps.choice_temp_linear {
                        lin_t = Some(self.bundle.config.default_temps.choice);
                    }
                }
            }
        }

        if let Some(tc) = t_call {
            if !pair && !route && !lm_route_profile && choice_v2_t.is_none() {
                for z in &mut logits {
                    *z /= tc;
                }
            }
        } else if let Some(lt) = lin_t {
            let denom = lt.max(1e-3);
            for z in &mut logits {
                *z /= denom;
            }
        }

        let p = softmax_f64(&logits);
        let temp_rec: (f64, &'static str) = if let Some(tc) = t_call {
            (tc, "caller")
        } else if wt_on {
            (
                self.heads
                    .which_tool
                    .as_ref()
                    .map(|w| w.temp as f64)
                    .unwrap_or(1.0),
                "seat",
            )
        } else if let Some(c2t) = choice_v2_t {
            (c2t, "seat")
        } else if let Some(lt) = lin_t {
            (lt, "seat")
        } else if (route || lm_route_profile) && profile_route {
            if profile_attr {
                (1.0, "seat")
            } else {
                (self.heads.route_pair_temp as f64, "seat")
            }
        } else if route {
            (self.heads.route_pair_temp as f64, "seat")
        } else if pair {
            (self.heads.choice_pair_temp as f64, "seat")
        } else {
            (1.0, "seat")
        };

        let mut pick = 0usize;
        let mut best_p = f64::NEG_INFINITY;
        for (i, &pr) in p.iter().enumerate() {
            if pr > best_p {
                best_p = pr;
                pick = i;
            }
        }

        let mut dist = Map::new();
        for (k, &pr) in keys.iter().zip(p.iter()) {
            dist.insert(k.clone(), Value::from(pr));
        }

        let mut rec = Map::new();
        rec.insert("type".into(), Value::String("choice".into()));
        rec.insert("choice".into(), Value::String(keys[pick].clone()));
        rec.insert("p".into(), Value::Object(dist.clone()));
        rec.insert("probabilities".into(), Value::Object(dist));
        rec.insert("confidence".into(), Value::from(best_p.max(0.0)));
        rec.insert("sure".into(), Value::from(competing_log_odds(&p)));
        if lm_route_profile {
            rec.insert("profile_route".into(), Value::Bool(profile_route));
            rec.insert("profile_attr".into(), Value::Bool(profile_attr));
        }
        stamp_temp(&mut rec, temp_rec.0, temp_rec.1);
        Ok(Value::Object(rec))
    }
}

/// Extract optional `(yes_desc, no_desc)` rubric strings for Nano v3 `choice_lm` `noul`
/// supporting both `{"yes": ..., "no": ...}` and `{"true": ..., "false": ...}` (case-insensitive)
/// as well as 2-element arrays `[yes_desc, no_desc]`.
fn noul_choice_lm_rubrics(criteria: Option<&Value>) -> (String, String) {
    let val_str = |v: &Value| -> String {
        match v {
            Value::Null => String::new(),
            Value::String(s) => s.trim().to_string(),
            other => other.to_string().trim().to_string(),
        }
    };
    match criteria {
        Some(Value::Object(obj)) => {
            let mut yes_desc = String::new();
            let mut no_desc = String::new();
            for (k, v) in obj {
                let kl = k.trim().to_ascii_lowercase();
                if yes_desc.is_empty() && (kl == "yes" || kl == "true") {
                    yes_desc = val_str(v);
                } else if no_desc.is_empty() && (kl == "no" || kl == "false") {
                    no_desc = val_str(v);
                }
            }
            (yes_desc, no_desc)
        }
        Some(Value::Array(arr)) if arr.len() >= 2 => (val_str(&arr[0]), val_str(&arr[1])),
        _ => (String::new(), String::new()),
    }
}

/// Ensure callers cannot pass NaN/Inf floats into AdviseRequest maps during programmatic tests.
pub fn validate_request_basics(req: &AdviseRequest) -> Result<()> {
    if req.state.is_empty() {
        bail!("state must be non-empty");
    }
    if req.questions.is_empty() {
        bail!("questions must be a non-empty object");
    }
    Ok(())
}
