//! Its F32 map: the parameters its own class keeps in float32 whatever the file stores
//! (`_keep_in_fp32_modules_strict`), and the base-claim fold model weights stores F32. Defined once, in
//! config/inkling2_f32_map.json; build.rs reads it and writes the constants below, and
//! the Python reference reads its class against the same file. Every later lift reads
//! `keeps_f32` as its fence: a tensor on the map is held, uploaded and multiplied in f32, never narrowed.

include!(concat!(env!("OUT_DIR"), "/inkling2_f32_map.rs"));

/// Its loader's match (`core_model_loading.build_glob_alternation`): a regex search of the renamed (HF) key, where a
/// pattern's '.' is any one character and every other character is itself (build.rs refuses any other regex character).
pub fn pattern_matches(pattern: &str, hf: &str) -> bool {
    let (p, h) = (pattern.as_bytes(), hf.as_bytes());
    p.len() <= h.len() && h.windows(p.len()).any(|w| w.iter().zip(p).all(|(c, q)| *q == b'.' || c == q))
}

/// The pattern of `patterns` that keeps `hf` in f32, if any.
pub fn kept_by<'p>(patterns: &[&'p str], hf: &str) -> Option<&'p str> {
    patterns.iter().copied().find(|p| pattern_matches(p, hf))
}

/// True when its class keeps the parameter `hf` (its transformers name) in float32.
pub fn keeps_f32(hf: &str) -> bool {
    kept_by(&PATTERNS, hf).is_some()
}

/// The base-claim fold's TML tensor names (`model.llm.layers.20-23.attn.wo_ud.weight` in its v1 fine-tune (BF16)).
pub fn f32_fold_names() -> Vec<String> {
    F32_FOLD_LAYERS.iter().map(|l| F32_FOLD_TML.replace("{layer}", &l.to_string())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling2_f32_map_matches_as_its_loader_does() {
        assert_eq!(PATTERNS.len(), 11, "its class names eleven patterns");
        assert!(pattern_matches("mlp.gate.weight", "model.layers.3.mlp.gate.weight"));
        assert!(pattern_matches("mlp.gate.weight", "model.layers.3.mlp_gate_weight"), "'.' is any one character");
        assert!(!pattern_matches("mlp.gate.weight", "model.layers.3.mlp_message_gate.down_proj.weight"));
        assert!(keeps_f32("model.layers.9.v_message_gate.forget_gate_proj.weight"));
        assert!(!keeps_f32("model.layers.9.v_message_gate.down_proj.weight"), "its down_proj is not on the map");
        assert!(!keeps_f32("model.layers.20.self_attn.o_proj.linear.weight"), "the fold is its own entry, by file dtype");
    }

    #[test]
    fn inkling2_f32_map_golden_fold_is_rl_grpo_restore_key() {
        // the hand matcher in load.rs is read against the map's own copy of the Python reference's _F32_KEY, by the regex itself
        let re = regex::Regex::new(&format!("(?-u){F32_FOLD_RESTORE_KEY}")).unwrap();
        for n in f32_fold_names() {
            assert!(re.is_match(&n), "{n}");
            assert!(super::super::load::restore_f32_key(&n), "{n}");
        }
        for n in [
            "model.llm.layers.7.attn.wq_du.weight",
            "model.llm.layers.7.attn.wo_ud.bias",
            "model.llm.layers.x.attn.wo_ud.weight",
            "model.llm.layers.7.attn.wo_udx.weight",
            "model.llm.layers.7.attn.wO_ud.weight",
            "model.llm.layers.7.attn.wq_DU.weight",
            "model.llm.layers.7.mlp.wo_ud.weight",
            "model.llm.layers..attn.wo_ud.weight",
        ] {
            assert_eq!(re.is_match(n), super::super::load::restore_f32_key(n), "{n}: the hand matcher and the Python reference's regex");
        }
        assert_eq!(f32_fold_names()[0], "model.llm.layers.20.attn.wo_ud.weight");
    }
}
