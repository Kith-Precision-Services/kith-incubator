//! TIE and mask, R4 and magnitude-mask, in the masked-delta form ruled (f): o_proj first, over base-claim.
//!
//! base-claim is folded into LoopMoe v1's body (wo_ud of 20-23, F32), so its claim is read from its own adapter
//! (base-adapter-checkpoint, adapter_model.safetensors 00000000...): dW_gold = (alpha/r) B A = 16/8 B A, and its claim
//! M = claim_mask(|dW_gold|, 0.5), the top-density coordinates (the Python reference). A new adapter's effective
//! delta is dW = (1 − M) ⊙ (s B A), built dense in F32 at o_proj, and its gradient is grad ⊙ (1 − M): the earlier teaching
//! keeps every coordinate it claims, exactly. A sit over a prior Incubator round masks that round's claim too.
//!
//! Fail closed: a module the stack does not hold is refused (never "all free"), base-claim is read only under its sha,
//! an empty delta or r = 0 is refused, and golden's claim never shifts. Each round claims by the default rule, the top
//! density of its own written delta (`round_claim`), so later rounds keep room.

use super::targets::canonical_tml;
use super::ties::{check_density, claim_mask};
use super::{io_err, LoraError, LoraGrads, LoraLinear, Mat, PeftAdapter, Result};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

/// Default base adapter SHA-256 placeholder (callers bind their own 32-byte adapter SHA-256).
pub const BASE_CLAIM_SHA256_HEX: &str = "0000000000000000000000000000000000000000000000000000000000000000";
/// BASE_CLAIM_SHA256_HEX as bytes: the one sha a Golden claim must carry to open a base-claim module
pub const BASE_CLAIM_SHA256: [u8; 32] = sha256_from_hex(BASE_CLAIM_SHA256_HEX);
/// the 8 hex base-claim is named by in prose (weight manifest "00000000..."): a name, never a binding
pub const BASE_CLAIM_SHA256_PREFIX: &str = "00000000";
/// the claim density of magnitude-mask / the Python reference
pub const CLAIM_DENSITY: f64 = 0.5;
/// the shortest sha256 prefix a kept adapter is named by (weight manifest names base-claim by 8 hex)
pub const MIN_SHA_PREFIX: usize = 8;

/// 64 lowercase hex to the 32 bytes of a sha256; anything else fails the build (it is read in const context)
pub const fn sha256_from_hex(h: &str) -> [u8; 32] {
    const fn nib(c: u8) -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            _ => panic!("a sha256 is lowercase hex"),
        }
    }
    let b = h.as_bytes();
    assert!(b.len() == 64, "a sha256 is 64 hex");
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = (nib(b[2 * i]) << 4) | nib(b[2 * i + 1]);
        i += 1;
    }
    out
}

/// the 64 lowercase hex of a sha256
pub fn sha256_hex(sha: &[u8; 32]) -> String {
    sha.iter().map(|b| format!("{b:02x}")).collect()
}

/// A kept adapter's claim, read from its PEFT checkpoint: per module, its dense delta (alpha/r) B A and its claim mask.
///
/// Its sha256 is private: set only in `from_peft`, from the adapter file's own bytes, and read through `sha256()`. A
/// claim can never be stamped with base-claim's sha from outside the crate (E0616), so another keep never opens its
/// modules:
///
/// ```compile_fail,E0616
/// fn stamp(g: &mut incubator::lora::GoldenClaim) {
///     g.sha256 = incubator::lora::mask::BASE_CLAIM_SHA256;
/// }
/// ```
#[derive(Clone, Debug)]
pub struct GoldenClaim {
    /// the full sha256 of the adapter file this claim was read from
    sha256: [u8; 32],
    /// always CLAIM_DENSITY: only `from_peft` builds a GoldenClaim, and it refuses any other density; read by `density()`
    density: f64,
    /// the kept adapter's rank and alpha, from its adapter_config.json
    pub r: usize,
    pub alpha: u32,
    /// per module, the dense delta and its claim at `density`: private, so the claim can only be the one `from_peft` read
    /// and `ClaimStack::from_golden` re-proves at the fold
    modules: BTreeMap<String, (Mat, Vec<bool>)>,
}

/// magnitude-mask holds one density: every claim of the stack is made at CLAIM_DENSITY (0.5), and a caller naming another is
/// refused, never used. A golden claim read at 0.3 held 151 of golden's 480 coordinates, not its half.
fn check_house_density(who: &str, density: f64) -> Result<()> {
    if density != CLAIM_DENSITY {
        return Err(LoraError::Refused(format!("{who}: a claim is held at the default mask density {CLAIM_DENSITY}, not {density}")));
    }
    Ok(())
}

/// a kept adapter is named by MIN_SHA_PREFIX+ lowercase hex of its sha256
fn check_sha_prefix(p: &str) -> Result<()> {
    if p.len() < MIN_SHA_PREFIX || !p.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()) {
        return Err(LoraError::Refused(format!("sha prefix {p:?} is not {MIN_SHA_PREFIX}+ lowercase hex")));
    }
    Ok(())
}

/// a label names a claim: empty, or only whitespace, names nothing
fn check_label(label: &str) -> Result<()> {
    if label.trim().is_empty() {
        return Err(LoraError::Refused(format!("a claim label of no name ({label:?})")));
    }
    Ok(())
}

impl GoldenClaim {
    /// the full sha256 of the adapter file this claim was read from (set only by `from_peft`, from its bytes)
    pub fn sha256(&self) -> &[u8; 32] {
        &self.sha256
    }

    /// the density this claim was read at: CLAIM_DENSITY, by construction
    pub fn density(&self) -> f64 {
        self.density
    }

    /// the kept adapter's modules (TML names, sorted): each its dense delta and its claim mask, read only
    pub fn modules(&self) -> &BTreeMap<String, (Mat, Vec<bool>)> {
        &self.modules
    }

    /// base-claim's claim, read only from the file weight manifest names, proven by its full sha256 (BASE_CLAIM_SHA256_HEX), at
    /// the default density, and only in the golden shape.
    pub fn base_claim(dir: &Path) -> Result<Self> {
        Self::golden_recorded(dir, &BASE_CLAIM_SHA256)
    }

    /// The golden door under a recorded full sha: all 64 hex of `recorded` are the name the file is read under, never a
    /// prefix of them. base_claim is this door over BASE_CLAIM_SHA256; a test reads it over a stand-in's recorded sha.
    fn golden_recorded(dir: &Path, recorded: &[u8; 32]) -> Result<Self> {
        Self::golden_shaped(dir, Some(&sha256_hex(recorded)))
    }

    /// A kept adapter read as base-claim is read: under its sha, at the default density, and refused unless it is the golden
    /// shape (R5): o_proj (TML wo_ud) of layers 20-23 and nothing else, r8 a16.
    pub fn golden_shaped(dir: &Path, expect_sha_prefix: Option<&str>) -> Result<Self> {
        let g = Self::from_peft(dir, expect_sha_prefix, CLAIM_DENSITY)?;
        let t = super::Targets::golden();
        let want = t.modules(super::targets::MINI_LAYERS);
        let got: Vec<String> = g.modules.keys().cloned().collect();
        if got != want || g.r != t.r || g.alpha != t.alpha {
            return Err(LoraError::Refused(format!(
                "{}: not the golden shape (r{} a{} on {want:?}); it holds r{} a{} on {got:?}",
                dir.display(),
                t.r,
                t.alpha,
                g.r,
                g.alpha
            )));
        }
        Ok(g)
    }

    /// Read the claim of a kept adapter. `expect_sha_prefix` proves the file is the one named before anything is read
    /// from it: None, a prefix under MIN_SHA_PREFIX hex, or another file is refused (a keep read unproven fails open).
    /// Module names resolve through the one HF/TML table; an unknown module is refused. `density` must be CLAIM_DENSITY
    /// (0.5): any other is refused before the file is read.
    pub fn from_peft(dir: &Path, expect_sha_prefix: Option<&str>, density: f64) -> Result<Self> {
        let p = expect_sha_prefix.ok_or_else(|| {
            LoraError::Refused(format!("{}: a kept adapter is read only under its sha (base-claim: {BASE_CLAIM_SHA256_PREFIX})", dir.display()))
        })?;
        check_sha_prefix(p)?;
        check_density(density)?;
        check_house_density(&dir.display().to_string(), density)?;
        let mf = dir.join(super::peft::MODEL_FILE);
        let bytes = std::fs::read(&mf).map_err(io_err(&mf))?;
        let sha256: [u8; 32] = Sha256::digest(&bytes).into();
        let hex = sha256_hex(&sha256);
        if !hex.starts_with(p) {
            return Err(LoraError::Refused(format!("{} is sha256 {hex}, not the kept {p}", mf.display())));
        }
        let ad = PeftAdapter::read(dir)?;
        if ad.modules.is_empty() {
            return Err(LoraError::Refused(format!("{} holds no module to claim", mf.display())));
        }
        let mut modules = BTreeMap::new();
        for (n, (a, b)) in &ad.modules {
            let d = b.mm(a).scale(ad.scale_of(n));
            let c = claim_mask(&d, density)?;
            if modules.insert(canonical_tml(n)?, (d, c)).is_some() {
                return Err(LoraError::Refused(format!("{n} is named twice in {}", mf.display())));
            }
        }
        Ok(GoldenClaim { sha256, density, r: ad.config.r, alpha: ad.config.lora_alpha, modules })
    }
}

/// Who holds a claim. base-claim is folded into model weights: its claim never yields and never shifts. A round is an
/// Incubator sit's; it yields only by the keep_unless_new door, where a later sit is strong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimKind {
    Golden,
    Round,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Claim {
    pub who: String,
    pub kind: ClaimKind,
    /// M: true on the coordinates this teaching keeps
    pub mask: Vec<bool>,
    /// the full sha256 of the kept adapter a Golden claim was read from (GoldenClaim::sha256); a Round's is None. The
    /// hold guard opens a base-claim module only under a Golden claim whose 32 bytes are base-claim's.
    pub sha256: Option<[u8; 32]>,
}

/// A module the stack holds: its size and every claim on it, earliest first.
#[derive(Clone, Debug, PartialEq)]
pub struct Held {
    pub numel: usize,
    pub claims: Vec<Claim>,
}

/// A round's claim, by the default rule: claim_mask (the Python reference; k =
/// max(1, round(density x n)), half to even, ties at the threshold included) read over the round's OWN delta, the
/// coordinates it wrote (free and nonzero). A coordinate an earlier teaching claims is never the round's: it was not free,
/// so the round never wrote it, and the earlier keeps it. A round that wrote nothing claims nothing.
///
/// Room for later rounds follows from the door itself: a round that wrote f >= 2 coordinates at density 0.5 claims
/// round(f / 2) and leaves at least one free; at its real o_proj (millions of coordinates a module) six rounds leave
/// most of the module free. Only a module already down to one free coordinate is closed by a round, as the door would.
pub fn round_claim(effective_delta: &Mat, free: &[bool], density: f64) -> Result<Vec<bool>> {
    check_density(density)?;
    if effective_delta.numel() == 0 {
        return Err(LoraError::Refused("a round claim of an empty delta".into()));
    }
    if free.len() != effective_delta.numel() {
        return Err(LoraError::Shape(format!("free {} for a delta of {}", free.len(), effective_delta.numel())));
    }
    let d = &effective_delta.data;
    if let Some(v) = d.iter().find(|v| !v.is_finite()) {
        return Err(LoraError::Refused(format!("a round claim of a delta holding {v} (NaN and Inf are refused)")));
    }
    let own: Vec<usize> = (0..d.len()).filter(|&j| free[j] && d[j] != 0.0).collect();
    let mut c = vec![false; d.len()];
    if own.is_empty() {
        return Ok(c);
    }
    let written = Mat { rows: 1, cols: own.len(), data: own.iter().map(|&j| d[j]).collect() };
    for (&j, k) in own.iter().zip(claim_mask(&written, density)?) {
        c[j] = k;
    }
    Ok(c)
}

/// What the keep_unless_new door counts (the Python reference MASK-MANIFEST.json), per module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
pub struct KeepUnlessNew {
    pub keep_claim: usize,
    pub new_strong: usize,
    pub was_masking_away: usize,
    pub now_write: usize,
    pub coords: usize,
}

/// the Python reference: keep owns its unique rooms (keep_claim AND NOT new_strong); new writes its own rooms AND the
/// overlap where the sit is strong. The merged dense delta (before the door's SVD back to factors) and its counts.
pub fn keep_unless_new(keep: &Mat, new: &Mat, keep_density: f64, new_density: f64) -> Result<(Mat, KeepUnlessNew)> {
    if !keep.same_shape(new) {
        return Err(LoraError::Shape(format!("keep [{}, {}] beside new [{}, {}]", keep.rows, keep.cols, new.rows, new.cols)));
    }
    let kc = claim_mask(keep, keep_density)?;
    let ns = claim_mask(new, new_density)?;
    let keep_only: Vec<bool> = kc.iter().zip(&ns).map(|(k, n)| *k && !*n).collect();
    let data = (0..keep.numel()).map(|j| if keep_only[j] { keep.data[j] } else { new.data[j] }).collect();
    let count = |v: &mut dyn Iterator<Item = bool>| v.filter(|b| *b).count();
    let row = KeepUnlessNew {
        keep_claim: count(&mut kc.iter().copied()),
        new_strong: count(&mut ns.iter().copied()),
        was_masking_away: count(&mut kc.iter().zip(&ns).map(|(k, n)| *k && *n)),
        now_write: count(&mut keep_only.iter().map(|k| !*k)),
        coords: keep.numel(),
    };
    Ok((Mat { rows: keep.rows, cols: keep.cols, data }, row))
}

/// Every earlier claim, per module, in order: base-claim first, then each Incubator round. Earlier keeps its coordinates.
/// A module is held explicitly (by golden, or by `hold`); every question about a module it does not hold is refused.
/// There is no public Default: an empty stack is named (`ClaimStack::empty`), and even it never holds a module base-claim
/// wears without base-claim's claim (`hold`).
#[derive(Clone, Debug)]
pub struct ClaimStack {
    /// module (TML name, via the one table) -> its size and claims: private, so every claim enters by the doors below
    modules: BTreeMap<String, Held>,
    /// the full sha256 a Golden claim must carry to open a base-claim module: BASE_CLAIM_SHA256, overridden only by a test
    /// fixture standing in for base-claim (`from_golden_expecting`, cfg(test))
    golden_sha: [u8; 32],
}

impl ClaimStack {
    /// The stack over a kept adapter's claim, every module it names held. Over base-claim, `g` is GoldenClaim::base_claim.
    ///
    /// The 0.5 hold is enforced here, at the fold, and not only at the read: the label must name a claim, `g` must hold
    /// the default density, and every module's mask must be exactly claim_mask(its delta, 0.5), the half the default rule
    /// holds. A claim altered after the read (another density, a mask that is not the delta's half, a module of no
    /// coordinates) is refused, never folded.
    ///
    /// The fold respects any kept adapter's claim, but a base-claim module (o_proj of 20-23) opens only under base-claim's
    /// own claim, bound to its full sha (BASE_CLAIM_SHA256, all 32 bytes): a stack folded over any other golden-shaped keep refuses
    /// every base-claim module by name (LoraError::ClaimMismatch) at `hold`, `free` and every door behind them, so no
    /// MaskedLora is ever folded there over another keep's claim.
    pub fn from_golden(label: &str, g: &GoldenClaim) -> Result<Self> {
        Self::fold(label, g, BASE_CLAIM_SHA256)
    }

    /// `from_golden` with a test fixture standing in for base-claim, named explicitly by its own full sha. Test builds
    /// only: a running Incubator holds base-claim's sha and no other.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn from_golden_expecting(label: &str, g: &GoldenClaim, golden_sha: [u8; 32]) -> Result<Self> {
        Self::fold(label, g, golden_sha)
    }

    fn fold(label: &str, g: &GoldenClaim, golden_sha: [u8; 32]) -> Result<Self> {
        check_label(label)?;
        check_house_density(label, g.density)?;
        if g.modules.is_empty() {
            return Err(LoraError::Refused(format!("{label}: a kept adapter holding no module to claim")));
        }
        let mut s = ClaimStack { modules: BTreeMap::new(), golden_sha };
        for (n, (d, c)) in &g.modules {
            if d.numel() == 0 || c.len() != d.numel() {
                return Err(LoraError::Shape(format!("{label}: {n} holds a claim of {} for a delta of {}", c.len(), d.numel())));
            }
            if *c != claim_mask(d, CLAIM_DENSITY)? {
                return Err(LoraError::Refused(format!("{label}: the claim on {n} is not the default mask density {CLAIM_DENSITY} of its delta")));
            }
            let claim = Claim { who: label.to_string(), kind: ClaimKind::Golden, mask: c.clone(), sha256: Some(g.sha256) };
            s.modules.insert(n.clone(), Held { numel: d.numel(), claims: vec![claim] });
        }
        Ok(s)
    }

    /// A stack holding nothing, for targets no kept adapter wears (C1's q, k, v). It can never hold a base-claim module:
    /// `hold` refuses those until base-claim's claim is on the stack, so golden's coordinates never read as free.
    pub fn empty() -> Self {
        ClaimStack { modules: BTreeMap::new(), golden_sha: BASE_CLAIM_SHA256 }
    }

    /// The hold guard. A base-claim module (Targets::golden: o_proj of 20-23) is open only when the stack carries a Golden
    /// claim on it and every Golden claim on it is base-claim's own, its full sha256 the stack's golden sha (all 32 bytes,
    /// never a prefix): no
    /// Golden claim is LoraError::GoldenUnclaimed; a Golden claim of any other keep is LoraError::ClaimMismatch, named.
    /// Any other module passes.
    fn golden_guard(&self, name: &str) -> Result<()> {
        if !super::Targets::golden().modules(super::targets::MINI_LAYERS).iter().any(|m| m == name) {
            return Ok(());
        }
        let golden: Vec<&Claim> =
            self.modules.get(name).map(|h| h.claims.iter().filter(|c| c.kind == ClaimKind::Golden).collect()).unwrap_or_default();
        if golden.is_empty() {
            return Err(LoraError::GoldenUnclaimed(name.to_string()));
        }
        for c in golden {
            if c.sha256 != Some(self.golden_sha) {
                return Err(LoraError::ClaimMismatch {
                    module: name.to_string(),
                    who: c.who.clone(),
                    sha256: c.sha256.as_ref().map_or_else(|| "(none)".into(), sha256_hex),
                    golden: sha256_hex(&self.golden_sha),
                });
            }
        }
        Ok(())
    }

    /// the modules the stack holds: each its size and every claim on it, earliest first; read only
    pub fn modules(&self) -> &BTreeMap<String, Held> {
        &self.modules
    }

    /// Hold a module no earlier teaching claims (a target base-claim never wore): every coordinate free.
    ///
    /// A module base-claim wears (Targets::golden: o_proj of 20-23) is refused by the hold guard unless base-claim's own
    /// claim on it, bound to its sha, is already on the stack (`from_golden` over GoldenClaim::base_claim): with no Golden
    /// claim, LoraError::GoldenUnclaimed; under another keep's claim, LoraError::ClaimMismatch. Holding it otherwise would
    /// read its folded teaching's coordinates as free, and a new adapter would write over what came before (magnitude-mask,
    /// preserve-prior-weights).
    pub fn hold(&mut self, module: &str, numel: usize) -> Result<()> {
        let name = canonical_tml(module)?;
        if numel == 0 {
            return Err(LoraError::Refused(format!("{name}: a module of 0 coordinates")));
        }
        self.golden_guard(&name)?;
        match self.modules.get(&name) {
            Some(h) if h.numel != numel => Err(LoraError::Shape(format!("{name} is held at {} coords, not {numel}", h.numel))),
            Some(_) => Ok(()),
            None => {
                self.modules.insert(name, Held { numel, claims: Vec::new() });
                Ok(())
            }
        }
    }

    fn held(&self, module: &str) -> Result<(String, &Held)> {
        let name = canonical_tml(module)?;
        let h = self.modules.get(&name).ok_or_else(|| {
            LoraError::Refused(format!("{name}: the claim stack does not hold this module (held: {:?})", self.modules.keys().collect::<Vec<_>>()))
        })?;
        self.golden_guard(&name)?;
        Ok((name, h))
    }

    /// 1 − M: true where no earlier teaching claims the coordinate, where a new adapter may write. A module the stack
    /// does not hold is refused, naming it; so is a size other than the one held.
    pub fn free(&self, module: &str, numel: usize) -> Result<Vec<bool>> {
        let (name, h) = self.held(module)?;
        if h.numel != numel {
            return Err(LoraError::Shape(format!("{name}: held at {} coords, the adapter {numel}", h.numel)));
        }
        let mut free = vec![true; numel];
        for c in &h.claims {
            for (f, k) in free.iter_mut().zip(&c.mask) {
                *f &= !*k;
            }
        }
        Ok(free)
    }

    /// A finished round's claim on a module (`round_claim` of its effective delta at the default density), pushed after
    /// every earlier one. The stack holds magnitude-mask's density: `density` must be CLAIM_DENSITY (0.5); any other value is
    /// refused, never used. Refused too: an empty or whitespace-only label, a label already claiming on the module (a round is named once),
    /// a module not held, a delta of another size, a delta holding NaN or Inf, and a delta that wrote a claimed coordinate
    /// (the mask was broken). Returns how many coordinates the round claimed.
    pub fn push_round(&mut self, label: &str, module: &str, effective_delta: &Mat, density: f64) -> Result<usize> {
        check_house_density(label, density)?;
        check_label(label)?;
        let free = self.free(module, effective_delta.numel())?;
        let (name, h) = self.held(module)?;
        if let Some(c) = h.claims.iter().find(|c| c.who == label) {
            return Err(LoraError::Refused(format!("{name}: {label} already claims here ({:?}); a round is named once", c.kind)));
        }
        if let Some(v) = effective_delta.data.iter().find(|v| !v.is_finite()) {
            return Err(LoraError::Refused(format!("{label} on {name}: a delta holding {v} (NaN and Inf are refused)")));
        }
        for (j, v) in effective_delta.data.iter().enumerate() {
            if !free[j] && *v != 0.0 {
                let who = h.claims.iter().find(|c| c.mask[j]).map_or("?", |c| c.who.as_str());
                return Err(LoraError::Refused(format!("{label} writes {name}[{j}], claimed by {who}")));
            }
        }
        let mask = round_claim(effective_delta, &free, density)?;
        let n = mask.iter().filter(|b| **b).count();
        self.modules.get_mut(&name).expect("held").claims.push(Claim { who: label.to_string(), kind: ClaimKind::Round, mask, sha256: None });
        Ok(n)
    }

    /// keep_unless_new on the stack: round `keep_who` yields the coordinates where a later sit's delta is strong
    /// (claim_mask(new, new_density), new_density the default CLAIM_DENSITY: another is refused), keeping only its unique
    /// rooms. base-claim never yields; it is refused.
    pub fn yield_to_strong(&mut self, module: &str, keep_who: &str, new_delta: &Mat, new_density: f64) -> Result<usize> {
        check_house_density(keep_who, new_density)?;
        let (name, h) = self.held(module)?;
        if new_delta.numel() != h.numel {
            return Err(LoraError::Shape(format!("{name}: held at {} coords, the new delta {}", h.numel, new_delta.numel())));
        }
        let i = h.claims.iter().position(|c| c.who == keep_who).ok_or_else(|| LoraError::Refused(format!("{name}: no claim by {keep_who}")))?;
        if h.claims[i].kind == ClaimKind::Golden {
            return Err(LoraError::Refused(format!("{name}: {keep_who} is folded into model weights; its claim never shifts")));
        }
        let strong = claim_mask(new_delta, new_density)?;
        let c = &mut self.modules.get_mut(&name).expect("held").claims[i].mask;
        let mut yielded = 0;
        for (k, s) in c.iter_mut().zip(&strong) {
            if *k && *s {
                *k = false;
                yielded += 1;
            }
        }
        Ok(yielded)
    }

    /// How many coordinates any teaching claims on a module (refused if not held)
    pub fn claimed(&self, module: &str) -> Result<usize> {
        let (_, h) = self.held(module)?;
        Ok((0..h.numel).filter(|&i| h.claims.iter().any(|c| c.mask[i])).count())
    }

    /// The claim a teaching holds on a module, by who
    pub fn claim_of(&self, module: &str, who: &str) -> Result<&Claim> {
        let (name, h) = self.held(module)?;
        h.claims.iter().find(|c| c.who == who).ok_or_else(|| LoraError::Refused(format!("{name}: no claim by {who}")))
    }
}

/// A new adapter worn in the masked-delta form: dW = (1 − M) ⊙ (s B A), dense F32, its gradient grad ⊙ (1 − M).
///
/// Both fields are private: `free` is fixed at the fold (`new`, read from the stack) and can never be reset, and the
/// factors are written only through `write_factors` and `sgd_step`, whose every result is worn through the mask. The
/// mask is the respect for what came before (magnitude-mask, preserve-prior-weights). The run-time half of the hold guard is
/// `hold_guard_no_door_writes_golden_claim_after_fold` and `not_base_claim_keep_is_refused_by_the_hold_guard`; the
/// compile-time half is below, each field pinned on its own by its error code (E0616: a private field read or
/// written; E0451: a private field named in a struct literal), so each fails for its own reason and no other.
/// Every other name in each snippet is public, so a snippet raises only its own code (a literal snippet raises E0451
/// once for each private field it names, and no other code). Stable rustdoc proves each snippet fails to compile but
/// does not compare the code (it does with nightly features): `RUSTC_BOOTSTRAP=1 cargo test -p incubator --doc` checks
/// every code, and fails a wrong one ("Some expected error codes were not found"). On stable, `tests/compile_fail_codes.rs`
/// compiles each snippet of this file against the built crate and asserts it fails, with its code and no other.
///
/// `free`, the fold's 1 − M, cannot be reset:
///
/// ```compile_fail,E0616
/// fn reset(m: &mut incubator::lora::MaskedLora) {
///     m.free = vec![true; 1];
/// }
/// ```
///
/// `lora`, the adapter, cannot be reached past `lora()`'s shared borrow:
///
/// ```compile_fail,E0616
/// fn swap(m: &mut incubator::lora::MaskedLora, l: incubator::lora::LoraLinear) {
///     m.lora = l;
/// }
/// ```
///
/// `a`, the factor A of any LoraLinear, is crate-private (read by `a()`):
///
/// ```compile_fail,E0616
/// fn write(l: &mut incubator::lora::LoraLinear) {
///     l.a.data[0] = 1.0;
/// }
/// ```
///
/// `b`, the factor B, likewise (read by `b()`):
///
/// ```compile_fail,E0616
/// fn write(l: &mut incubator::lora::LoraLinear) {
///     l.b.data[0] = 1.0;
/// }
/// ```
///
/// A MaskedLora is never built by literal, so `free` is only ever the stack's. Both its fields, `lora` and `free`, are
/// private, so the literal raises E0451 for each:
///
/// ```compile_fail,E0451
/// fn forge(l: incubator::lora::LoraLinear) -> incubator::lora::MaskedLora {
///     incubator::lora::MaskedLora { lora: l, free: vec![true; 120] }
/// }
/// ```
///
/// A LoraLinear's factors are never set by literal either: `from_factors` and `new` are its doors. Three of its fields
/// are private to a caller, `a` and `b` (crate-private) and `bare` (private), so the literal raises E0451 for each:
///
/// ```compile_fail,E0451
/// fn forge(a: incubator::lora::Mat, b: incubator::lora::Mat) -> incubator::lora::LoraLinear {
///     incubator::lora::LoraLinear { name: "x".into(), a, b, r: 8, alpha: 16.0, bare: false }
/// }
/// ```
///
/// The stack's golden sha, which binds the hold guard to base-claim, cannot be rewritten (E0616):
///
/// ```compile_fail,E0616
/// fn rebind(s: &mut incubator::lora::ClaimStack) {
///     s.golden_sha = [0u8; 32];
/// }
/// ```
///
/// No public Default: an empty stack is `ClaimStack::empty` (E0599):
///
/// ```compile_fail,E0599
/// let _ = incubator::lora::ClaimStack::default();
/// ```
#[derive(Clone, Debug)]
pub struct MaskedLora {
    lora: LoraLinear,
    /// 1 − M over [out * in]: true where this adapter may write
    free: Vec<bool>,
}

impl MaskedLora {
    pub fn new(lora: LoraLinear, stack: &ClaimStack) -> Result<Self> {
        let numel = lora.out_features() * lora.in_features();
        let free = stack.free(&lora.name, numel)?;
        Ok(MaskedLora { lora, free })
    }

    /// the adapter, read only (its factors for a PEFT write, its name, rank and scale)
    ///
    /// OWED to the PEFT/serve package: the factors read here are RAW and UNMASKED. s B A of them writes every coordinate
    /// the fold masks away; only `effective_delta` is the masked delta. `PeftAdapter::from_linears(&[m.lora()])` exports
    /// those raw factors, so a PEFT file written that way, worn at serve, would write base-claim's claimed coordinates.
    /// The serve export must carry the masked delta (or the mask beside the factors) before any Incubator adapter is
    /// written for a seat; until then no PEFT write of a MaskedLora is a seat's adapter.
    pub fn lora(&self) -> &LoraLinear {
        &self.lora
    }

    /// 1 − M as folded, read only: true where this adapter may write
    pub fn free(&self) -> &[bool] {
        &self.free
    }

    /// Replace the factors (A [r, in], B [out, r], the shapes held). The mask fixed at the fold still governs every
    /// coordinate: the effective delta, its gradient and its fold write none an earlier teaching claims.
    ///
    /// OWED to the PEFT/serve package: the factors written here are held raw; the mask governs them only through
    /// `effective_delta`, `folded`, `forward` and `backward`. Read back through `lora()` and exported by
    /// `PeftAdapter::from_linears`, they are unmasked (see `lora`).
    pub fn write_factors(&mut self, a: Mat, b: Mat) -> Result<()> {
        let (la, lb) = (&self.lora.a, &self.lora.b);
        if (a.rows, a.cols, b.rows, b.cols) != (la.rows, la.cols, lb.rows, lb.cols) {
            return Err(LoraError::Shape(format!(
                "{}: factors A [{}, {}] B [{}, {}] for an adapter of A [{}, {}] B [{}, {}]",
                self.lora.name, a.rows, a.cols, b.rows, b.cols, la.rows, la.cols, lb.rows, lb.cols
            )));
        }
        if let Some(v) = a.data.iter().chain(&b.data).find(|v| !v.is_finite()) {
            return Err(LoraError::Refused(format!("{}: a factor holding {v} (NaN and Inf are refused)", self.lora.name)));
        }
        self.lora.a = a;
        self.lora.b = b;
        Ok(())
    }

    /// One SGD step on the factors, p -= lr g, from `backward`'s gradients (already grad ⊙ (1 − M)); the result is
    /// worn through the same mask, so no step writes a claimed coordinate.
    pub fn sgd_step(&mut self, g: &LoraGrads, lr: f32) -> Result<()> {
        let step = |p: &Mat, d: &Mat| -> Result<Mat> {
            if (p.rows, p.cols) != (d.rows, d.cols) {
                return Err(LoraError::Shape(format!("a grad [{}, {}] for a factor [{}, {}]", d.rows, d.cols, p.rows, p.cols)));
            }
            Ok(Mat { rows: p.rows, cols: p.cols, data: p.data.iter().zip(&d.data).map(|(p, d)| p - lr * d).collect() })
        };
        let (a, b) = (step(&self.lora.a, &g.da)?, step(&self.lora.b, &g.db)?);
        self.write_factors(a, b)
    }

    /// dW = (1 − M) ⊙ (s B A), [out, in]
    pub fn effective_delta(&self) -> Mat {
        self.lora.dense_delta().masked(&self.free)
    }

    /// W + dW, the module's weight as the policy wears it (W is the body's F32 wo_ud, base-claim folded)
    pub fn folded(&self, w: &Mat) -> Mat {
        w.add(&self.effective_delta())
    }

    /// y = x (W + dW)^T in F32; bare is y = x W^T (scale 0 makes dW zero)
    pub fn forward(&self, w: &Mat, x: &Mat) -> Mat {
        x.mm_t(&self.folded(w))
    }

    /// For dy [T, out] at x [T, in]: grad = dy^T x; Gm = grad ⊙ (1 − M); dB = s Gm A^T; dA = s B^T Gm; dx = dy (W + dW).
    pub fn backward(&self, w: &Mat, x: &Mat, dy: &Mat) -> LoraGrads {
        let s = self.lora.scale();
        let gm = dy.t_mm(x).masked(&self.free);
        let db = gm.mm_t(&self.lora.a).scale(s);
        let da = self.lora.b.t_mm(&gm).scale(s);
        let dx = dy.mm(&self.folded(w));
        LoraGrads { da, db, dx }
    }
}

/// R4's per-parameter gradient mask, grad ⊙ (1 − M): a frozen keep's claimed coordinates (M) get no update (after
/// backward, before the optimiser). A mask of another length is refused.
pub fn mask_grad(grad: &mut [f32], claimed: &[bool]) -> Result<()> {
    if grad.len() != claimed.len() {
        return Err(LoraError::Shape(format!("grad of {} under a claim of {}", grad.len(), claimed.len())));
    }
    for (g, m) in grad.iter_mut().zip(claimed) {
        if *m {
            *g = 0.0;
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(dead_code)]
mod tests {
    use super::*;

    fn mat(rows: usize, cols: usize, seed: u64) -> Mat {
        let mut r = crate::lora::InitRng::new(seed);
        Mat { rows, cols, data: (0..rows * cols).map(|_| r.uniform(-1.0, 1.0)).collect() }
    }

    /// the golden-shape fixture's own sha256 (peft_mini/adapter_model.safetensors dc200186...): read under it, as base-claim
    /// is read under 00000000
    const FIXTURE_SHA: &str = "dc200186";
    const GOLDEN: &str = "base-claim";


    /// the wide golden-shape fixture (peft_golden_wide/adapter_model.safetensors 0292944a..., 40 x 48 a module), read under
    /// its own sha: six rounds are read here, where the default claim has room to halve six times
    const WIDE_SHA: &str = "0292944a";




    const M20: &str = "model.llm.layers.20.attn.wo_ud";


    /// half the squared error to a target, and its dy
    fn mse(y: &Mat, t: &Mat) -> (f32, Mat) {
        let dy = Mat { rows: y.rows, cols: y.cols, data: y.data.iter().zip(&t.data).map(|(a, b)| a - b).collect() };
        (dy.data.iter().map(|v| 0.5 * v * v).sum(), dy)
    }

    /// a few SGD steps of a masked adapter toward a target that wants every coordinate moved (the step shrinks with the
    /// module, so the wide fixture walks as the narrow one does)
    fn sit(m: &mut MaskedLora, w: &Mat, steps: usize) -> (f32, f32) {
        let lr = 0.01 * (120.0 / w.numel() as f32).min(1.0);
        let x = mat(16, m.lora.in_features(), 11);
        let t = x.mm_t(&w.add(&mat(w.rows, w.cols, 12)));
        let (first, _) = mse(&m.forward(w, &x), &t);
        let mut last = first;
        for _ in 0..steps {
            let (l, dy) = mse(&m.forward(w, &x), &t);
            last = l;
            let g = m.backward(w, &x, &dy);
            m.sgd_step(&g, lr).unwrap();
        }
        (first, last)
    }





    #[test]
    fn grad_mask_zeroes_frozen_coordinates() {
        let mut g = vec![1.0, -2.0, 3.0, 4.0];
        // grad ⊙ (1 − M)
        mask_grad(&mut g, &[true, false, true, false]).unwrap();
        assert_eq!(g, vec![0.0, -2.0, 0.0, 4.0]);
        assert!(mask_grad(&mut g, &[true]).is_err(), "a claim of another length");
    }









    #[derive(serde::Deserialize)]
    struct ClaimCase {
        tag: String,
        shape: Vec<usize>,
        density: f64,
        claimed: usize,
    }

    #[derive(serde::Deserialize)]
    struct KuCase {
        tag: String,
        keep_density: f64,
        new_density: f64,
        #[serde(flatten)]
        row: KeepUnlessNew,
    }

    #[derive(serde::Deserialize)]
    struct ClaimCases {
        claims: Vec<ClaimCase>,
        keep_unless_new: Vec<KuCase>,
    }
















    #[test]
    fn refuses_empty_and_rank_zero() {
        assert!(LoraLinear::new(M20, 12, 10, 0, 16.0, 1).is_err(), "r = 0");
        let a = Mat::zeros(0, 12);
        let b = Mat::zeros(10, 0);
        assert!(matches!(LoraLinear::from_factors(M20, a, b, 16.0), Err(LoraError::Refused(_))), "r = 0 from factors");
        assert!(round_claim(&Mat::zeros(0, 0), &[], 0.5).is_err(), "an empty round");
        let m19 = "model.llm.layers.19.attn.wo_ud";
        let mut s = ClaimStack::empty();
        s.hold(m19, 4).unwrap();
        assert!(s.push_round("r1", m19, &Mat::zeros(0, 0), 0.5).is_err());
    }
}
