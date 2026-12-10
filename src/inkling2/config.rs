//! Its config, read from config.json as transformers 5.24.1 reads `Inkling2LoopTextConfig`: the text config nested
//! under `text_config` (its `Inkling2LoopConfig`) or at the top, the attribute aliases, `loop_config` over the loop
//! fields, the defaults of the class, and its `validate_architecture` refusals.

use serde_json::Value;

use super::BodyError;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub swa_num_attention_heads: usize,
    pub swa_num_key_value_heads: usize,
    pub swa_head_dim: usize,
    pub sliding_window_size: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f64,
    /// true where `layer_types[i] == "hybrid_sliding"`, false for `"hybrid"` (full attention)
    pub sliding: Vec<bool>,
    pub rms_norm_eps: f64,
    pub conv_kernel_size: usize,
    pub moe_intermediate_size: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub route_scale: f64,
    pub qk_l2_clip_threshold: f64,
    pub rel_l2_clip_threshold: f64,
    pub n_layers_per_attn_res_block: usize,
    pub mlp_gate_softcap: f64,
    pub mlp_up_softcap: f64,
    pub final_logit_softcapping: f64,
    pub loop_layer_index_start: usize,
    pub loop_layer_index_end: usize,
    pub loop_num_passes: usize,
    pub loop_gate_rank: usize,
    pub eos_token_id: Option<u64>,
}

/// transformers' `attribute_map` for the text config: an alias in the file names the field on the left.
const ALIASES: [(&str, &str); 6] = [
    ("sliding_window_size", "sliding_window"),
    ("n_routed_experts", "num_local_experts"),
    ("conv_kernel_size", "sconv_kernel_size"),
    ("max_position_embeddings", "model_max_length"),
    ("moe_intermediate_size", "intermediate_size"),
    ("route_scale", "routed_scaling_factor"),
];

struct Fields<'a>(&'a serde_json::Map<String, Value>);

impl Fields<'_> {
    fn get(&self, key: &str) -> Option<&Value> {
        if let Some(v) = self.0.get(key).filter(|v| !v.is_null()) {
            return Some(v);
        }
        ALIASES
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, alias)| self.0.get(*alias))
            .filter(|v| !v.is_null())
    }

    fn usize(&self, key: &str, default: usize) -> Result<usize, BodyError> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => v
                .as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| BodyError::Config(format!("{key}: {v} is not a non-negative integer"))),
        }
    }

    fn f64(&self, key: &str, default: f64) -> Result<f64, BodyError> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => v.as_f64().ok_or_else(|| BodyError::Config(format!("{key}: {v} is not a number"))),
        }
    }
}

impl Config {
    pub fn from_json(text: &str) -> Result<Config, BodyError> {
        let root: Value = serde_json::from_str(text).map_err(|e| BodyError::Config(format!("config.json: {e}")))?;
        let text_cfg = root.get("text_config").unwrap_or(&root);
        let map = text_cfg
            .as_object()
            .ok_or_else(|| BodyError::Config("config.json: the text config is not an object".into()))?;
        let f = Fields(map);
        if let Some(act) = f.get("hidden_act").and_then(Value::as_str) {
            if act != "silu" {
                return Err(BodyError::Config(format!("hidden_act {act}: its experts are the softcapped SwiGLU")));
            }
        }
        if let Some(s) = f.get("scoring_func").and_then(Value::as_str) {
            if s != "sigmoid" {
                return Err(BodyError::Config(format!("scoring_func {s}: its router scores by sigmoid")));
            }
        }
        let num_hidden_layers = f.usize("num_hidden_layers", 24)?;
        let mut c = Config {
            vocab_size: f.usize("vocab_size", 201_024)?,
            unpadded_vocab_size: f.usize("unpadded_vocab_size", 200_058)?,
            hidden_size: f.usize("hidden_size", 2304)?,
            num_hidden_layers,
            num_attention_heads: f.usize("num_attention_heads", 24)?,
            num_key_value_heads: f.usize("num_key_value_heads", 8)?,
            head_dim: f.usize("head_dim", 128)?,
            swa_num_attention_heads: f.usize("swa_num_attention_heads", 24)?,
            swa_num_key_value_heads: f.usize("swa_num_key_value_heads", 8)?,
            swa_head_dim: f.usize("swa_head_dim", 128)?,
            sliding_window_size: f.usize("sliding_window_size", 1024)?,
            d_rel: f.usize("d_rel", 16)?,
            rel_extent: f.usize("rel_extent", 1024)?,
            log_scaling_n_floor: f.usize("log_scaling_n_floor", 8192)?,
            log_scaling_alpha: f.f64("log_scaling_alpha", 0.1)?,
            sliding: Vec::new(),
            rms_norm_eps: f.f64("rms_norm_eps", 1e-6)?,
            conv_kernel_size: f.usize("conv_kernel_size", 4)?,
            moe_intermediate_size: f.usize("moe_intermediate_size", 1152)?,
            n_routed_experts: f.usize("n_routed_experts", 128)?,
            num_experts_per_tok: f.usize("num_experts_per_tok", 8)?,
            route_scale: f.f64("route_scale", 8.0)?,
            qk_l2_clip_threshold: f.f64("qk_l2_clip_threshold", 22.627416997969522)?,
            rel_l2_clip_threshold: f.f64("rel_l2_clip_threshold", 8.0)?,
            n_layers_per_attn_res_block: f.usize("n_layers_per_attn_res_block", 6)?,
            mlp_gate_softcap: f.f64("mlp_gate_softcap", 4.0)?,
            mlp_up_softcap: f.f64("mlp_up_softcap", 25.0)?,
            final_logit_softcapping: f.f64("final_logit_softcapping", 30.0)?,
            loop_layer_index_start: f.usize("loop_layer_index_start", 6)?,
            loop_layer_index_end: f.usize("loop_layer_index_end", 18)?,
            loop_num_passes: f.usize("loop_num_passes", 3)?,
            loop_gate_rank: f.usize("loop_gate_rank", 64)?,
            eos_token_id: f.get("eos_token_id").and_then(Value::as_u64),
        };
        if let Some(lc) = map.get("loop_config").and_then(Value::as_object) {
            let l = Fields(lc);
            c.loop_layer_index_start = l.usize("core_start", c.loop_layer_index_start)?;
            c.loop_layer_index_end = l.usize("core_end", c.loop_layer_index_end)?;
            c.loop_num_passes = l.usize("num_passes", c.loop_num_passes)?;
            c.loop_gate_rank = l.usize("gate_rank", c.loop_gate_rank)?;
        }
        c.sliding = match f.get("layer_types") {
            None => (0..num_hidden_layers).map(|i| (i + 1) % 6 != 0).collect(),
            Some(v) => {
                let a = v.as_array().ok_or_else(|| BodyError::Config("layer_types is not a list".into()))?;
                a.iter()
                    .map(|t| match t.as_str() {
                        Some("hybrid_sliding") => Ok(true),
                        Some("hybrid") => Ok(false),
                        _ => Err(BodyError::Config(format!("layer_types: {t} is not hybrid or hybrid_sliding"))),
                    })
                    .collect::<Result<_, _>>()?
            }
        };
        c.validate()?;
        Ok(c)
    }

    fn validate(&self) -> Result<(), BodyError> {
        let bad = |m: String| Err(BodyError::Config(m));
        if self.sliding.len() != self.num_hidden_layers {
            return bad(format!("layer_types has {} entries for {} layers", self.sliding.len(), self.num_hidden_layers));
        }
        if self.loop_num_passes < 1 {
            return bad(format!("loop_num_passes ({}) must be at least 1", self.loop_num_passes));
        }
        let b = self.n_layers_per_attn_res_block;
        if self.loop_layer_index_start == 0 || !self.loop_layer_index_start.is_multiple_of(b) || !self.loop_layer_index_end.is_multiple_of(b) {
            return bad(format!(
                "the loop {}..{} must start above 0 and sit on attn_res block boundaries of {b}",
                self.loop_layer_index_start, self.loop_layer_index_end
            ));
        }
        if self.loop_layer_index_end > self.num_hidden_layers || self.loop_layer_index_end <= self.loop_layer_index_start {
            return bad(format!("the loop {}..{} is not inside the body", self.loop_layer_index_start, self.loop_layer_index_end));
        }
        if !self.num_attention_heads.is_multiple_of(self.num_key_value_heads)
            || !self.swa_num_attention_heads.is_multiple_of(self.swa_num_key_value_heads)
        {
            return bad("attention heads must be a multiple of key/value heads".into());
        }
        if self.unpadded_vocab_size > self.vocab_size || self.num_experts_per_tok > self.n_routed_experts {
            return bad("unpadded_vocab_size or num_experts_per_tok is larger than what holds it".into());
        }
        Ok(())
    }

    pub fn is_looped(&self, layer: usize) -> bool {
        (self.loop_layer_index_start..self.loop_layer_index_end).contains(&layer)
    }

    pub fn is_boundary(&self, layer: usize) -> bool {
        layer.is_multiple_of(self.n_layers_per_attn_res_block)
    }

    /// (heads, key/value heads, head dim) of a layer's attention.
    pub fn attn_shape(&self, layer: usize) -> (usize, usize, usize) {
        if self.sliding[layer] {
            (self.swa_num_attention_heads, self.swa_num_key_value_heads, self.swa_head_dim)
        } else {
            (self.num_attention_heads, self.num_key_value_heads, self.head_dim)
        }
    }

    /// The relative position bias reaches the sliding window in a sliding layer and `rel_extent` in a full one.
    pub fn rel_extent_of(&self, layer: usize) -> usize {
        if self.sliding[layer] { self.sliding_window_size } else { self.rel_extent }
    }

    pub fn num_loop_layers(&self) -> usize {
        self.loop_layer_index_end - self.loop_layer_index_start
    }

    /// Its fused experts' shape as the expert LoRA (P5a) reads it: (out, in) of gate_up[e] and down[e]
    pub fn expert_shape(&self) -> crate::lora::ExpertShape {
        let (h, i) = (self.hidden_size, self.moe_intermediate_size);
        crate::lora::ExpertShape { n_layers: self.num_hidden_layers, n_experts: self.n_routed_experts, gate_up: (2 * i, h), down: (h, i) }
    }
}
