//! Model weights, typed: each layer's modules taken by name from the registry, every shape read against its config, and
//! every held tensor worn (a tensor left over is refused, as an unknown key is).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use super::config::Config;
use super::held::Tensor;
use super::load::{read_registry, Registry};
use super::prove::{prove_body, Proof};
use super::slid::SlidExperts;
use super::BodyError;

/// The base-claim fold: `model.llm.layers.20-23.attn.wo_ud`, stored F32 in its v1 fine-tune (BF16) and worn F32 end to end; its
/// layers and names are its F32 map's (config/inkling2_f32_map.json, `f32_layer_restore`).
pub use super::f32_map::{f32_fold_names, F32_FOLD_LAYERS as F32_FOLD_WO_UD};

pub type W = Arc<Tensor>;

#[derive(Clone)]
pub enum Sconv {
    /// sliding layers: a depthwise causal conv `[channels, 1, K]`, `(conv + x) / sqrt(K + 1)`
    Static(W),
    /// full layers: per-channel static taps `[K, channels]` plus per-token taps projected from the layer input
    /// `[kv_heads * K, hidden]`, shared within a key/value head, `(conv + x) / sqrt(2K + 1)`
    Dynamic { static_w: W, proj: W },
}

#[derive(Clone)]
pub struct Attn {
    pub wq: W,
    pub q_scale: W,
    pub wk: W,
    pub wv: W,
    pub k_sconv: Sconv,
    pub v_sconv: Sconv,
    pub wr: W,
    pub rel_scale: W,
    pub rel_proj: W,
    pub wo: W,
    pub gate: W,
    pub sink: W,
}

#[derive(Clone)]
pub struct Gate {
    pub down: W,
    pub forget: W,
    pub message: W,
}

/// The loop's message gates, one set per looped layer, worn on every pass after the first.
#[derive(Clone)]
pub struct Gates {
    pub q: Gate,
    pub k: Gate,
    pub v: Gate,
    pub mlp: Gate,
}

#[derive(Clone)]
pub enum InNorm {
    /// sliding layers: one input_layernorm for q, k and v
    One(W),
    /// full layers: q_input_layernorm, k_input_layernorm, v_input_layernorm
    Three(W, W, W),
}

#[derive(Clone)]
pub struct Layer {
    pub idx: usize,
    pub sliding: bool,
    pub looped: bool,
    pub boundary: bool,
    /// attn_res query for the attention input: `[hidden]` (sliding) or `[3, hidden]` (full); None at layer 0
    pub attention_query: Option<W>,
    pub mlp_query: W,
    pub in_norm: InNorm,
    pub post_attn_norm: W,
    pub attn: Attn,
    pub post_attn_conv: W,
    pub post_mlp_conv: W,
    pub router: W,
    pub router_bias: W,
    pub gate_up: W,
    pub down: W,
    pub gates: Option<Gates>,
}

#[derive(Clone)]
pub struct Body {
    pub cfg: Config,
    pub form: String,
    pub registry: BTreeMap<String, W>,
    pub not_worn: Vec<String>,
    pub restored_f32: Vec<String>,
    pub embed: W,
    pub embed_norm: W,
    pub norm: W,
    pub lm_head: W,
    pub final_query: W,
    pub message_query: W,
    pub layers: Vec<Layer>,
}

struct Take<'a> {
    reg: &'a BTreeMap<String, W>,
    used: BTreeSet<String>,
}

impl Take<'_> {
    fn get(&mut self, name: &str, shape: &[usize]) -> Result<W, BodyError> {
        let t = self.reg.get(name).ok_or_else(|| BodyError::Load(format!("{name}: missing from model weights")))?;
        if t.shape != shape {
            return Err(BodyError::Load(format!("{name}: shape {:?}, its config says {shape:?}", t.shape)));
        }
        self.used.insert(name.to_string());
        Ok(t.clone())
    }

    fn sconv(&mut self, p: &str, dynamic: bool, ch: usize, kv: usize, k: usize, h: usize) -> Result<Sconv, BodyError> {
        Ok(if dynamic {
            Sconv::Dynamic {
                static_w: self.get(&format!("{p}.sconv.static_weight"), &[k, ch])?,
                proj: self.get(&format!("{p}.sconv.weight_proj.weight"), &[kv * k, h])?,
            }
        } else {
            Sconv::Static(self.get(&format!("{p}.sconv.conv1d.weight"), &[ch, 1, k])?)
        })
    }

    fn gate(&mut self, p: &str, h: usize, r: usize) -> Result<Gate, BodyError> {
        Ok(Gate {
            down: self.get(&format!("{p}.down_proj.weight"), &[r, 2 * h])?,
            forget: self.get(&format!("{p}.forget_gate_proj.weight"), &[h, r])?,
            message: self.get(&format!("{p}.message_gate_proj.weight"), &[h, r])?,
        })
    }
}

impl Body {
    /// Its routed experts are held (a body from `open_body`, `load_body`), not only named by shape (`open_body_slid`).
    pub fn experts_held(&self) -> bool {
        self.layers.iter().all(|l| !l.gate_up.is_empty() && !l.down.is_empty())
    }

    pub fn from_registry(cfg: Config, form: &str, reg: Registry) -> Result<Body, BodyError> {
        let registry: BTreeMap<String, W> = reg.tensors.into_iter().map(|(k, v)| (k, Arc::new(v))).collect();
        let mut t = Take { reg: &registry, used: BTreeSet::new() };
        let (h, v) = (cfg.hidden_size, cfg.unpadded_vocab_size);
        let (k, e, inter, r) = (cfg.conv_kernel_size, cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.loop_gate_rank);
        let embed = t.get("model.embed_tokens.weight", &[cfg.vocab_size, h])?;
        let embed_norm = t.get("model.embed_tokens.embed_norm.weight", &[h])?;
        let norm = t.get("model.norm.weight", &[h])?;
        let lm_head = t.get("lm_head.weight", &[v, h])?;
        let final_query = t.get("model.final_input.query", &[h])?;
        let message_query = t.get("model.message_input.query", &[cfg.num_loop_layers(), 4, h])?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let sliding = cfg.sliding[l];
            let looped = cfg.is_looped(l);
            let (nh, nkv, hd) = cfg.attn_shape(l);
            let ext = cfg.rel_extent_of(l);
            let a = format!("{p}.self_attn");
            let attn = Attn {
                wq: t.get(&format!("{a}.q_proj.linear.weight"), &[nh * hd, h])?,
                q_scale: t.get(&format!("{a}.q_proj.norm.scale"), &[nh, hd])?,
                wk: t.get(&format!("{a}.k_proj.linear.weight"), &[nkv * hd, h])?,
                wv: t.get(&format!("{a}.v_proj.linear.weight"), &[nkv * hd, h])?,
                k_sconv: t.sconv(&format!("{a}.k_proj"), !sliding, nkv * hd, nkv, k, h)?,
                v_sconv: t.sconv(&format!("{a}.v_proj"), !sliding, nkv * hd, nkv, k, h)?,
                wr: t.get(&format!("{a}.relative_position_bias.linear.weight"), &[nh * cfg.d_rel, h])?,
                rel_scale: t.get(&format!("{a}.relative_position_bias.norm.scale"), &[nh, cfg.d_rel])?,
                rel_proj: t.get(&format!("{a}.relative_position_bias.proj"), &[cfg.d_rel, ext])?,
                wo: t.get(&format!("{a}.o_proj.linear.weight"), &[h, nh * hd])?,
                gate: t.get(&format!("{a}.o_proj.gate_proj.weight"), &[nh * hd, h])?,
                sink: t.get(&format!("{a}.sink_proj.weight"), &[nh, h])?,
            };
            let attention_query = if l == 0 {
                None
            } else if sliding {
                Some(t.get(&format!("{p}.attention_input.query"), &[h])?)
            } else {
                Some(t.get(&format!("{p}.attention_input.query"), &[3, h])?)
            };
            let in_norm = if sliding {
                InNorm::One(t.get(&format!("{p}.input_layernorm.weight"), &[h])?)
            } else {
                InNorm::Three(
                    t.get(&format!("{p}.q_input_layernorm.weight"), &[h])?,
                    t.get(&format!("{p}.k_input_layernorm.weight"), &[h])?,
                    t.get(&format!("{p}.v_input_layernorm.weight"), &[h])?,
                )
            };
            let gates = if looped {
                Some(Gates {
                    q: t.gate(&format!("{p}.q_message_gate"), h, r)?,
                    k: t.gate(&format!("{p}.k_message_gate"), h, r)?,
                    v: t.gate(&format!("{p}.v_message_gate"), h, r)?,
                    mlp: t.gate(&format!("{p}.mlp_message_gate"), h, r)?,
                })
            } else {
                None
            };
            layers.push(Layer {
                idx: l,
                sliding,
                looped,
                boundary: cfg.is_boundary(l),
                attention_query,
                mlp_query: t.get(&format!("{p}.mlp_input.query"), &[h])?,
                in_norm,
                post_attn_norm: t.get(&format!("{p}.post_attention_layernorm.weight"), &[h])?,
                attn,
                post_attn_conv: t.get(&format!("{p}.post_attention_convolution.conv1d.weight"), &[h, 1, k])?,
                post_mlp_conv: t.get(&format!("{p}.post_mlp_convolution.conv1d.weight"), &[h, 1, k])?,
                router: t.get(&format!("{p}.mlp.gate.weight"), &[e, h])?,
                router_bias: t.get(&format!("{p}.mlp.gate.e_score_correction_bias"), &[e])?,
                gate_up: t.get(&format!("{p}.mlp.experts.gate_up_proj"), &[e, 2 * inter, h])?,
                down: t.get(&format!("{p}.mlp.experts.down_proj"), &[e, h, inter])?,
                gates,
            });
        }
        if let Some(extra) = registry.keys().find(|n| !t.used.contains(*n)) {
            return Err(BodyError::Load(format!("{extra}: held but worn by no module of its config, refused")));
        }
        Ok(Body {
            cfg,
            form: form.to_string(),
            not_worn: reg.not_worn,
            restored_f32: reg.restored_f32,
            embed,
            embed_norm,
            norm,
            lm_head,
            final_query,
            message_query,
            layers,
            registry,
        })
    }
}

/// Load a proven body: its config, its tensors by TML names, held as the door holds them.
pub fn load_body(proof: &Proof, golden_f32: &[String]) -> Result<Body, BodyError> {
    let cfg_file = proof.file("config.json").ok_or_else(|| BodyError::Load("config.json: not proven".into()))?;
    let text = std::str::from_utf8(&cfg_file.map).map_err(|e| BodyError::Config(format!("config.json: {e}")))?;
    let cfg = Config::from_json(text)?;
    let reg = read_registry(proof, golden_f32, cfg.unpadded_vocab_size)?;
    Body::from_registry(cfg, &proof.form, reg)
}

/// Inkling's door with its experts slid: prove `dir` as `open_body` does, hold every tensor but its routed experts as
/// it holds them, and write (or prove) its experts into the slide's cache at `cache` a layer at a time
/// (`SlidExperts::build_streamed`). The body it returns walks only by `walk_slid` with the experts it returns: its
/// experts are named by shape and never held (`Body::experts_held` false). What the box holds is its dense body and one
/// layer of experts, not its ~49 GiB of experts at once.
pub fn open_body_slid(dir: &Path, forms_json: &Path, form: &str, cache: &Path) -> Result<(Body, SlidExperts), BodyError> {
    let proof = prove_body(dir, forms_json, form)?;
    let cfg_file = proof.file("config.json").ok_or_else(|| BodyError::Load("config.json: not proven".into()))?;
    let text = std::str::from_utf8(&cfg_file.map).map_err(|e| BodyError::Config(format!("config.json: {e}")))?;
    let cfg = Config::from_json(text)?;
    let reg = super::load::read_registry_slid(&proof, &f32_fold_names(), cfg.unpadded_vocab_size)?;
    let body = Body::from_registry(cfg, &proof.form, reg)?;
    let shards: Vec<String> = proof.files.iter().filter(|f| f.name.ends_with(".safetensors")).map(|f| format!("{} {}", f.name, f.sha256)).collect();
    cache_source(cache, &format!("{form} {}", shards.join(" ")))?;
    let slid = SlidExperts::build_streamed(&body, &proof, cache)?;
    Ok((body, slid))
}

/// A slide cache is one source's: `<cache>/SOURCE` names it (the form and its shards' shas) when the cache is first made,
/// and a cache that names another is refused by name, never rewritten (the BF16 arm's and the GGUF arm's caches hold the
/// same shapes, so the slide alone would overwrite one with the other).
fn cache_source(cache: &Path, source: &str) -> Result<(), BodyError> {
    let p = cache.join("SOURCE");
    match std::fs::read_to_string(&p) {
        Ok(s) if s.trim() == source => Ok(()),
        Ok(s) => Err(BodyError::Load(format!("{}: this cache is {}, not {source}; name its own cache", cache.display(), s.trim()))),
        Err(_) => {
            std::fs::create_dir_all(cache).map_err(|e| BodyError::Load(format!("{}: {e}", cache.display())))?;
            if std::fs::read_dir(cache).map(|mut d| d.next().is_some()).unwrap_or(false) {
                return Err(BodyError::Load(format!("{}: a cache with no SOURCE; it was made before caches named theirs: name it by hand (`{source}`) or name a new cache", cache.display())));
            }
            std::fs::write(&p, format!("{source}\n")).map_err(|e| BodyError::Load(format!("{}: {e}", p.display())))
        }
    }
}

/// L7's arm: its dense body from `dir` as `open_body_slid` holds it, its experts from its seat's own GGUF (`gguf`, the one
/// shard weight manifest `gguf_form` names, its sha read here before a byte is used), MXFP4 dequantized exact into `cache`, a
/// cache of its own beside the BF16 arm's. The body walks only by `walk_slid` with the experts it returns.
pub fn open_body_slid_gguf(dir: &Path, forms_json: &Path, form: &str, gguf: &Path, gguf_form: &str, cache: &Path) -> Result<(Body, SlidExperts), BodyError> {
    let shards = super::prove::form_shards(forms_json, gguf_form)?;
    let name = gguf.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let want = shards.get(&name).ok_or_else(|| BodyError::Sha(format!("{name}: not a valid safetensors shard in manifest {gguf_form}")))?;
    let file = std::fs::File::open(gguf).map_err(|e| BodyError::Load(format!("{}: {e}", gguf.display())))?;
    // SAFETY: a read-only map of a file we hold open; the sha is read off exactly these bytes and the experts are read from them.
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| BodyError::Sha(format!("{}: {e}", gguf.display())))?;
    let got = super::prove::sha256_hex(&map);
    if &got != want {
        return Err(BodyError::Sha(format!("{name}: sha256 {got}, manifest {gguf_form} expects {want}; refused before load")));
    }
    let proof = prove_body(dir, forms_json, form)?;
    let cfg_file = proof.file("config.json").ok_or_else(|| BodyError::Load("config.json: not proven".into()))?;
    let text = std::str::from_utf8(&cfg_file.map).map_err(|e| BodyError::Config(format!("config.json: {e}")))?;
    let cfg = Config::from_json(text)?;
    let reg = super::load::read_registry_slid(&proof, &f32_fold_names(), cfg.unpadded_vocab_size)?;
    let body = Body::from_registry(cfg, &proof.form, reg)?;
    drop(proof);
    cache_source(cache, &format!("{gguf_form} {name} {got}"))?;
    let slid = SlidExperts::build_streamed_gguf(&body, &map, cache)?;
    Ok((body, slid))
}

/// Inkling's door: prove `dir` against SHA256SUMS and its weight manifest, then load with the base-claim fold held F32.
pub fn open_body(dir: &Path, forms_json: &Path, form: &str) -> Result<Body, BodyError> {
    let proof = prove_body(dir, forms_json, form)?;
    load_body(&proof, &f32_fold_names())
}
