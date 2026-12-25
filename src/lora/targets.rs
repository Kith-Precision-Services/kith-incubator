//! Targets and layer filters. The golden shape is the default: o_proj (TML attn.wo_ud) of
//! layers 20-23, r8 a16. C1 is q, k, v, o of all 24 layers, r64 a32.
//! Python today: the Python reference / parse_layers; the Python reference / TML.

use super::{LoraError, Result};

/// Its attention projections, by HF module leaf, TML tensor name, and GGUF stem.
///
/// The original four (`Q`, `K`, `V`, `O`) form `Proj::ALL` (C1 / golden); adding `Rel`, `Gate`,
/// and `Sink` gives all seven SoloSpec Inkling-2 attention projections (`Proj::ALL_SOLOSPEC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Proj {
    Q,
    K,
    V,
    O,
    Rel,
    Gate,
    Sink,
}

/// All seven Inkling-2 attention projections in ONE canonical table:
/// `(Proj, hf_leaf, tml_leaf, gguf_stem, peft_short_hf_leaf)`.
/// Every name in every direction is read from here and nowhere else.
pub const EXTENDED_NAME_TABLE: [(Proj, &str, &str, &str, &str); 7] = [
    (Proj::Q, "q_proj.linear", "wq_du", "attn_q", "q_proj"),
    (Proj::K, "k_proj.linear", "wk_dv", "attn_k", "k_proj"),
    (Proj::V, "v_proj.linear", "wv_dv", "attn_v", "v_proj"),
    (Proj::O, "o_proj.linear", "wo_ud", "attn_output", "o_proj"),
    (Proj::Rel, "relative_position_bias.linear", "wr_du", "attn_rel", "r_proj"),
    (Proj::Gate, "o_proj.gate_proj", "gate_attn", "attn_gate", "gate_proj"),
    (Proj::Sink, "sink_proj", "attn_sink_proj", "attn_sink_proj", "sink_proj"),
];

/// The four C1 attention projections' names, HF (Mini's transformers module) and TML (its released tensors).
pub const NAME_TABLE: [(Proj, &str, &str); 4] = [
    (EXTENDED_NAME_TABLE[0].0, EXTENDED_NAME_TABLE[0].1, EXTENDED_NAME_TABLE[0].2),
    (EXTENDED_NAME_TABLE[1].0, EXTENDED_NAME_TABLE[1].1, EXTENDED_NAME_TABLE[1].2),
    (EXTENDED_NAME_TABLE[2].0, EXTENDED_NAME_TABLE[2].1, EXTENDED_NAME_TABLE[2].2),
    (EXTENDED_NAME_TABLE[3].0, EXTENDED_NAME_TABLE[3].1, EXTENDED_NAME_TABLE[3].2),
];
/// model.language_model.layers.<i>.self_attn.<hf leaf>
pub const HF_LAYERS: &str = "model.language_model.layers.";
/// model.layers.<i>.self_attn.<short hf leaf> (standard PEFT layout)
pub const HF_SHORT_LAYERS: &str = "model.layers.";
pub const HF_ATTN: &str = "self_attn.";
/// model.llm.layers.<i>.attn.<tml leaf>
pub const TML_LAYERS: &str = "model.llm.layers.";
pub const TML_ATTN: &str = "attn.";

impl Proj {
    /// The four C1 attention projections (`q, k, v, o`).
    pub const ALL: [Proj; 4] = [Proj::Q, Proj::K, Proj::V, Proj::O];

    /// All seven SoloSpec Inkling-2 attention projections (`q, k, v, o, r, gate, sink`).
    pub const ALL_SOLOSPEC: [Proj; 7] = [
        Proj::Q,
        Proj::K,
        Proj::V,
        Proj::O,
        Proj::Rel,
        Proj::Gate,
        Proj::Sink,
    ];

    fn row(self) -> &'static (Proj, &'static str, &'static str, &'static str, &'static str) {
        EXTENDED_NAME_TABLE
            .iter()
            .find(|r| r.0 == self)
            .expect("every Proj is in EXTENDED_NAME_TABLE")
    }

    /// TML's tensor leaf: wq_du, wk_dv, wv_dv, wo_ud, wr_du, gate_attn, attn_sink_proj
    pub fn tml(self) -> &'static str {
        self.row().2
    }

    /// Mini's transformers leaf: q_proj.linear, ..., relative_position_bias.linear, o_proj.gate_proj, sink_proj
    pub fn hf(self) -> &'static str {
        self.row().1
    }

    /// GGUF tensor stem: attn_q, attn_k, attn_v, attn_output, attn_rel, attn_gate, attn_sink_proj
    pub fn gguf_stem(self) -> &'static str {
        self.row().3
    }

    /// Short PEFT HF leaf: q_proj, k_proj, v_proj, o_proj, r_proj, gate_proj, sink_proj
    pub fn hf_short(self) -> &'static str {
        self.row().4
    }

    /// Resolve a GGUF stem (`attn_q`, `attn_k`, ..., `attn_sink_proj`) back to `Proj`.
    pub fn from_gguf_stem(stem: &str) -> Option<Self> {
        let stem = stem.strip_suffix(".weight").unwrap_or(stem);
        EXTENDED_NAME_TABLE.iter().find(|r| r.3 == stem).map(|r| r.0)
    }
}

/// mini_targets: 'attn' is q, k, v, o; else a comma list of q, k, v, o (a '_proj' suffix allowed).
/// Preserves strict backwards compatibility with Mini's 4-projection target parser.
pub fn parse_targets(spec: &str) -> Result<Vec<Proj>> {
    if spec == "attn" {
        return Ok(Proj::ALL.to_vec());
    }
    let mut out = Vec::new();
    for x in spec.split(',') {
        let x = x.trim();
        let x = x.strip_suffix("_proj").unwrap_or(x);
        out.push(match x {
            "q" => Proj::Q,
            "k" => Proj::K,
            "v" => Proj::V,
            "o" => Proj::O,
            _ => return Err(LoraError::Spec(format!("targets for Mini are attn or a list of q, k, v, o (got {spec})"))),
        });
    }
    Ok(out)
}

/// Extended SoloSpec target parser supporting all 7 Inkling-2 attention projections:
/// - `"solospec"` | `"all"` | `"attn_all"` -> `[Q, K, V, O, Rel, Gate, Sink]`
/// - `"attn"` -> `[Q, K, V, O]`
/// - Comma-separated list of short names (`q,k,v,o,r,gate,sink`), HF leaves (`q_proj`, `r_proj`, `gate_proj`, `sink_proj`),
///   TML leaves (`wq_du`, `wr_du`, `gate_attn`, `attn_sink_proj`), or GGUF stems (`attn_q`, `attn_rel`, `attn_gate`, `attn_sink_proj`).
pub fn parse_targets_extended(spec: &str) -> Result<Vec<Proj>> {
    let trimmed = spec.trim();
    match trimmed {
        "solospec" | "all" | "attn_all" => return Ok(Proj::ALL_SOLOSPEC.to_vec()),
        "attn" => return Ok(Proj::ALL.to_vec()),
        "" => return Err(LoraError::Spec("empty target specification".into())),
        _ => {}
    }
    let mut out = Vec::new();
    for raw in trimmed.split(',') {
        let tok = raw.trim();
        let p = match tok {
            "q" | "q_proj" | "q_proj.linear" | "wq_du" | "attn_q" => Proj::Q,
            "k" | "k_proj" | "k_proj.linear" | "wk_dv" | "attn_k" => Proj::K,
            "v" | "v_proj" | "v_proj.linear" | "wv_dv" | "attn_v" => Proj::V,
            "o" | "o_proj" | "o_proj.linear" | "wo_ud" | "attn_output" => Proj::O,
            "r" | "rel" | "r_proj" | "rel_proj" | "relative_position_bias.linear" | "wr_du" | "attn_rel" => Proj::Rel,
            "gate" | "gate_proj" | "o_proj.gate_proj" | "gate_attn" | "attn_gate" => Proj::Gate,
            "sink" | "sink_proj" | "attn_sink_proj" => Proj::Sink,
            _ => {
                return Err(LoraError::Spec(format!(
                    "unknown attention target {tok:?} in {spec:?} (expected solospec, attn, or q,k,v,o,r,gate,sink)"
                )))
            }
        };
        if !out.contains(&p) {
            out.push(p);
        }
    }
    Ok(out)
}

/// parse_layers: '' is every layer (None); '20-23' or '6,7,8' some, sorted and unique
pub fn parse_layers(spec: &str) -> Result<Option<Vec<usize>>> {
    if spec.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::new();
    for part in spec.split(',') {
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (a, if b.is_empty() { a } else { b }),
            None => (part, part),
        };
        let p = |s: &str| s.trim().parse::<usize>().map_err(|_| LoraError::Spec(format!("layers {spec}")));
        let (a, b) = (p(a)?, p(b)?);
        out.extend(a..=b);
    }
    out.sort_unstable();
    out.dedup();
    Ok(Some(out))
}

/// What an adapter wears: which projections, on which layers, at which rank and alpha.
#[derive(Clone, Debug, PartialEq)]
pub struct Targets {
    pub projs: Vec<Proj>,
    /// None is every layer
    pub layers: Option<Vec<usize>>,
    pub r: usize,
    pub alpha: u32,
}

/// Its decoder depth
pub const MINI_LAYERS: usize = 24;

impl Default for Targets {
    fn default() -> Self {
        Targets::golden()
    }
}

impl Targets {
    /// the golden shape: o_proj of 20-23, r8 a16
    pub fn golden() -> Self {
        Targets { projs: vec![Proj::O], layers: Some(vec![20, 21, 22, 23]), r: 8, alpha: 16 }
    }

    /// C1: q, k, v, o of all 24 layers, r64 a32
    pub fn c1() -> Self {
        Targets { projs: Proj::ALL.to_vec(), layers: None, r: 64, alpha: 32 }
    }

    /// SoloSpec: all 7 attention projections (`q, k, v, o, r, gate, sink`) of every layer.
    pub fn solospec(r: usize, alpha: u32) -> Self {
        Targets { projs: Proj::ALL_SOLOSPEC.to_vec(), layers: None, r, alpha }
    }

    pub fn parse(targets: &str, layers: &str, r: usize, alpha: u32) -> Result<Self> {
        Ok(Targets { projs: parse_targets(targets)?, layers: parse_layers(layers)?, r, alpha })
    }

    /// Parse extended SoloSpec targets (`solospec`, `attn`, or comma list of `q,k,v,o,r,gate,sink`).
    pub fn parse_extended(targets: &str, layers: &str, r: usize, alpha: u32) -> Result<Self> {
        Ok(Targets { projs: parse_targets_extended(targets)?, layers: parse_layers(layers)?, r, alpha })
    }

    pub fn wears_layer(&self, layer: usize) -> bool {
        self.layers.as_ref().is_none_or(|l| l.contains(&layer))
    }

    /// The TML module names worn, layer-major: model.llm.layers.<i>.attn.<tml>
    pub fn modules(&self, n_layers: usize) -> Vec<String> {
        let mut out = Vec::new();
        for i in (0..n_layers).filter(|i| self.wears_layer(*i)) {
            for p in &self.projs {
                out.push(tml_name(i, *p));
            }
        }
        out
    }

    /// PEFT's target_modules: the TML leaves, sorted and unique (as write_ckpt writes sorted(mods))
    pub fn target_modules(&self) -> Vec<String> {
        let mut m: Vec<String> = self.projs.iter().map(|p| p.tml().to_string()).collect();
        m.sort();
        m.dedup();
        m
    }
}

pub fn tml_name(layer: usize, p: Proj) -> String {
    format!("{TML_LAYERS}{layer}.{TML_ATTN}{}", p.tml())
}

pub fn hf_name(layer: usize, p: Proj) -> String {
    format!("{HF_LAYERS}{layer}.{HF_ATTN}{}", p.hf())
}

/// Standard PEFT HF name: `model.layers.<l>.self_attn.<hf_short>` (e.g. `q_proj`, `r_proj`, `gate_proj`, `sink_proj`).
pub fn hf_short_name(layer: usize, p: Proj) -> String {
    format!("{HF_SHORT_LAYERS}{layer}.{HF_ATTN}{}", p.hf_short())
}

/// Annul SoloSpec GGUF base name: `blk.<l>.attn_{q,k,v,output,rel,gate,sink_proj}`.
pub fn gguf_name(layer: usize, p: Proj) -> String {
    format!("blk.{layer}.{}", p.gguf_stem())
}

/// `(layer, projection)` of an adapted attention Linear named by HF, short PEFT HF, or TML, bare or under PEFT's prefix
/// (`base_model.model.`), on a layer `< max_layers`. Any other name is refused, never guessed.
pub fn resolve_module_for_layers(name: &str, max_layers: usize) -> Result<(usize, Proj)> {
    let bad = || LoraError::Refused(format!("{name:?} is not one of its adapted attention modules (EXTENDED_NAME_TABLE)"));
    let bare = name.strip_prefix(super::peft::PREFIX).unwrap_or(name);
    for (layers, attn, kind) in [
        (HF_LAYERS, HF_ATTN, 0u8),
        (HF_SHORT_LAYERS, HF_ATTN, 1u8),
        (TML_LAYERS, TML_ATTN, 2u8),
    ] {
        let Some(rest) = bare.strip_prefix(layers) else { continue };
        let (layer, tail) = rest.split_once('.').ok_or_else(bad)?;
        if layer.is_empty() || !layer.bytes().all(|b| b.is_ascii_digit()) || (layer.len() > 1 && layer.starts_with('0')) {
            return Err(bad());
        }
        let layer: usize = layer.parse().map_err(|_| bad())?;
        if layer >= max_layers {
            return Err(LoraError::Refused(format!("{name:?}: layer {layer} past its {max_layers} layers")));
        }
        let leaf = tail.strip_prefix(attn).ok_or_else(bad)?;
        let row = EXTENDED_NAME_TABLE
            .iter()
            .find(|r| match kind {
                0 => r.1 == leaf,
                1 => r.4 == leaf || r.1 == leaf,
                _ => r.2 == leaf,
            })
            .ok_or_else(bad)?;
        return Ok((layer, row.0));
    }
    Err(bad())
}

/// (layer, projection) of an adapted attention Linear named either way (HF or TML), bare or under PEFT's prefix
/// (`base_model.model.`) and nothing else, on a layer it has (< MINI_LAYERS). Any other name is refused, never guessed.
pub fn resolve_module(name: &str) -> Result<(usize, Proj)> {
    resolve_module_for_layers(name, MINI_LAYERS)
}

/// The TML name of a module named either way: the one name the claim stack holds modules under.
pub fn canonical_tml(name: &str) -> Result<String> {
    let (l, p) = resolve_module(name)?;
    Ok(tml_name(l, p))
}

/// the Python reference without PEFT's prefix: model.language_model.layers.7.self_attn.q_proj.linear ->
/// model.llm.layers.7.attn.wq_du (an HF name only)
pub fn hf_to_tml(hf: &str) -> Result<String> {
    let bad = || LoraError::Spec(format!("not an adapted Linear: {hf}"));
    if !hf.contains(HF_LAYERS) {
        return Err(bad());
    }
    canonical_tml(hf).map_err(|_| bad())
}

/// model.llm.layers.7.attn.wq_du -> model.language_model.layers.7.self_attn.q_proj.linear (a TML name only)
pub fn tml_to_hf(tml: &str) -> Result<String> {
    if !tml.contains(TML_LAYERS) {
        return Err(LoraError::Spec(format!("not a TML attention name: {tml}")));
    }
    let (l, p) = resolve_module(tml)?;
    Ok(hf_name(l, p))
}

#[cfg(test)]
#[allow(dead_code)]
mod tests {
    use super::*;


    #[test]
    fn c1_is_96_modules() {
        let t = Targets::c1();
        assert_eq!(t.modules(MINI_LAYERS).len(), 96);
        assert_eq!(t.target_modules(), vec!["wk_dv", "wo_ud", "wq_du", "wv_dv"]);
    }

    #[test]
    fn layers_parse_as_python() {
        assert_eq!(parse_layers("").unwrap(), None);
        assert_eq!(parse_layers("20-23").unwrap(), Some(vec![20, 21, 22, 23]));
        assert_eq!(parse_layers("8,6,7,7").unwrap(), Some(vec![6, 7, 8]));
        assert_eq!(parse_layers("3-").unwrap(), Some(vec![3]));
        assert!(parse_layers("x").is_err());
    }

    #[test]
    fn targets_parse_as_python() {
        assert_eq!(parse_targets("attn").unwrap(), Proj::ALL.to_vec());
        assert_eq!(parse_targets("o_proj").unwrap(), vec![Proj::O]);
        assert_eq!(parse_targets("q, v").unwrap(), vec![Proj::Q, Proj::V]);
        assert!(parse_targets("gate").is_err());
    }

    #[test]
    fn hf_names_map_to_tml() {
        assert_eq!(
            hf_to_tml("model.language_model.layers.7.self_attn.q_proj.linear").unwrap(),
            "model.llm.layers.7.attn.wq_du"
        );
        assert_eq!(
            hf_to_tml("model.language_model.layers.20.self_attn.o_proj.linear").unwrap(),
            "model.llm.layers.20.attn.wo_ud"
        );
        assert!(hf_to_tml("model.language_model.layers.7.mlp.gate").is_err());
    }

    #[test]
    fn name_table_round_trips_every_module() {
        for l in 0..MINI_LAYERS {
            for p in Proj::ALL {
                let (t, h) = (tml_name(l, p), hf_name(l, p));
                assert_eq!(hf_to_tml(&h).unwrap(), t);
                assert_eq!(tml_to_hf(&t).unwrap(), h);
                assert_eq!(resolve_module(&t).unwrap(), (l, p));
                assert_eq!(resolve_module(&format!("base_model.model.{h}")).unwrap(), (l, p), "a PEFT prefix");
            }
        }
        for bad in [
            "model.llm.layers.20.attn.wo",
            "model.llm.layers.x.attn.wo_ud",
            "model.llm.layers.20.mlp.experts.3.down",
            "model.language_model.layers.20.self_attn.wo_ud",
            "model.llm.layers.24.attn.wo_ud",
            "model.llm.layers.020.attn.wo_ud",
            "model.llm.layers.+2.attn.wo_ud",
            "decoder.model.llm.layers.20.attn.wo_ud",
            "base_model.model.base_model.model.model.llm.layers.20.attn.wo_ud",
            "model.llm.layers.20.attn.wo_ud.lora_A",
            "o_proj",
            "",
        ] {
            assert!(matches!(resolve_module(bad), Err(LoraError::Refused(_))), "{bad:?} must be refused");
        }
    }

    #[test]
    fn solospec_seven_targets_parse_and_round_trip() {
        let all = parse_targets_extended("solospec").unwrap();
        assert_eq!(all, Proj::ALL_SOLOSPEC.to_vec());
        assert_eq!(
            parse_targets_extended("q,k,v,o,r,gate,sink").unwrap(),
            Proj::ALL_SOLOSPEC.to_vec()
        );
        assert_eq!(
            parse_targets_extended("attn_q,attn_k,attn_v,attn_output,attn_rel,attn_gate,attn_sink_proj").unwrap(),
            Proj::ALL_SOLOSPEC.to_vec()
        );
        assert_eq!(
            parse_targets_extended("wq_du,wk_dv,wv_dv,wo_ud,wr_du,gate_attn,attn_sink_proj").unwrap(),
            Proj::ALL_SOLOSPEC.to_vec()
        );
        for l in 0..MINI_LAYERS {
            for p in Proj::ALL_SOLOSPEC {
                let t = tml_name(l, p);
                let h = hf_name(l, p);
                let hs = hf_short_name(l, p);
                let g = gguf_name(l, p);
                assert_eq!(resolve_module(&t).unwrap(), (l, p));
                assert_eq!(resolve_module(&h).unwrap(), (l, p));
                assert_eq!(resolve_module(&hs).unwrap(), (l, p));
                assert_eq!(resolve_module(&format!("base_model.model.{hs}")).unwrap(), (l, p));
                assert_eq!(hf_to_tml(&h).unwrap(), t);
                assert_eq!(tml_to_hf(&t).unwrap(), h);
                let stem = g.rsplit('.').next().unwrap();
                assert_eq!(Proj::from_gguf_stem(stem), Some(p));
            }
        }
        // Multi-depth (non-looped >24 layer models) via resolve_module_for_layers
        assert_eq!(
            resolve_module_for_layers("model.llm.layers.31.attn.wr_du", 36).unwrap(),
            (31, Proj::Rel)
        );
        assert!(resolve_module_for_layers("model.llm.layers.36.attn.wr_du", 36).is_err());
    }

}
