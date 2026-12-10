//! Arc 2's lifts (architecture spec §3): each capability behind its own env flag, off by default, read exactly as a door
//! reads (`door::state_in`): exactly `1` is on, unset is off, anything else a named refusal. One enum beside `Door`;
//! `Lift::ALL` is composed into `incubator door --list`. Off is the arc-1 path, unchanged.
//!
//! ```text
//!   INCUBATOR_LIFT_LOOP_RECOMPUTE ... L1 (T1 + T2): the loop's message read recomputed in its visit's region; the forward's
//!                                     route kept and replayed
//!   INCUBATOR_LIFT_FUSED_HEAD ....... L2 (T4): lm_head, softcap, lse and the target in one pass, never [T, V]
//!   INCUBATOR_LIFT_ATTN_TILES ....... L3 (T5): attention by tiles; Nano's form (causal, no sink, no bias) first, LoopMoe's
//!                                     (sink through the lse, bias as a table) owed
//!   INCUBATOR_LIFT_F16_COOPMAT ...... L4: f16 coopmat on the bounded operands only
//!   INCUBATOR_LIFT_EXPERT_FOLD ...... L5 (T6): the expert LoRA folded into the grouped matmul (witnessed experts only)
//!   INCUBATOR_LIFT_KEEP_BASE ........ L6 (T7): base expert outputs kept for the replay under a budget
//!   INCUBATOR_LIFT_MXFP4_EXPERTS .... L7 (T7): frozen experts as packed MXFP4 bytes (explicit weight manifest required)
//! ```

use std::ffi::OsString;

pub type Env<'a> = &'a dyn Fn(&str) -> Option<OsString>;

#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    Off,
    On,
    Invalid(String),
}

fn state_of(env: Env, var: &str) -> State {
    match env(var) {
        None => State::Off,
        Some(v) => match v.to_str() {
            Some("1") => State::On,
            Some("") => State::Off,
            Some(s) => State::Invalid(s.to_string()),
            None => State::Invalid(v.to_string_lossy().into_owned()),
        },
    }
}


#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lift {
    LoopRecompute,
    FusedHead,
    AttnTiles,
    F16Coopmat,
    ExpertFold,
    KeepBase,
    Mxfp4Experts,
}

impl Lift {
    pub const ALL: [Lift; 7] =
        [Lift::LoopRecompute, Lift::FusedHead, Lift::AttnTiles, Lift::F16Coopmat, Lift::ExpertFold, Lift::KeepBase, Lift::Mxfp4Experts];

    pub fn env(self) -> &'static str {
        match self {
            Lift::LoopRecompute => "INCUBATOR_LIFT_LOOP_RECOMPUTE",
            Lift::FusedHead => "INCUBATOR_LIFT_FUSED_HEAD",
            Lift::AttnTiles => "INCUBATOR_LIFT_ATTN_TILES",
            Lift::F16Coopmat => "INCUBATOR_LIFT_F16_COOPMAT",
            Lift::ExpertFold => "INCUBATOR_LIFT_EXPERT_FOLD",
            Lift::KeepBase => "INCUBATOR_LIFT_KEEP_BASE",
            Lift::Mxfp4Experts => "INCUBATOR_LIFT_MXFP4_EXPERTS",
        }
    }

    /// The arc's own label (architecture spec §3).
    pub fn name(self) -> &'static str {
        match self {
            Lift::LoopRecompute => "L1",
            Lift::FusedHead => "L2",
            Lift::AttnTiles => "L3",
            Lift::F16Coopmat => "L4",
            Lift::ExpertFold => "L5",
            Lift::KeepBase => "L6",
            Lift::Mxfp4Experts => "L7",
        }
    }

    pub fn what(self) -> &'static str {
        match self {
            Lift::LoopRecompute => "the loop's message read recomputed in its visit's region; the forward's route replayed",
            Lift::FusedHead => "lm_head, softcap, lse and the target in one pass, never [T, V]",
            Lift::AttnTiles => "attention by tiles: Nano's form first (causal, no sink, no bias: core::Op::Attention, never [H, T, T]); LoopMoe's sink through the lse, relative bias table and window skip owed",
            Lift::F16Coopmat => "f16 coopmat on the bounded operands only (never the F32 map, the residual or the head)",
            Lift::ExpertFold => "the expert LoRA folded into the grouped matmul, witnessed experts only",
            Lift::KeepBase => "base expert outputs kept from the no-grad pass for the replay, under a budget",
            Lift::Mxfp4Experts => "frozen experts as packed MXFP4 bytes (explicit weight manifest required)",
        }
    }
}

/// A lift's flag set to something other than exactly `1`: refused by name, never read as off.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiftError {
    pub lift: Lift,
    pub value: String,
}

impl std::fmt::Display for LiftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "lift {} refused: {}={:?} is neither unset (off) nor exactly 1 (on)", self.lift.name(), self.lift.env(), self.value)
    }
}

impl std::error::Error for LiftError {}

/// Whether `lift` is on in `env`.
pub fn on_in(env: Env, lift: Lift) -> Result<bool, LiftError> {
    match state_of(env, lift.env()) {
        State::Off => Ok(false),
        State::On => Ok(true),
        State::Invalid(value) => Err(LiftError { lift, value }),
    }
}

/// Whether `lift` is on in the process's environment, with a telem line on stderr for each read (§3: "a telem line per
/// read").
pub fn on(lift: Lift) -> Result<bool, LiftError> {
    let r = on_in(&|k: &str| std::env::var_os(k), lift);
    eprintln!(
        "{}",
        serde_json::json!({"event": "lift_read", "lift": lift.name(), "env": lift.env(), "on": r.as_ref().ok(), "refused": r.as_ref().err().map(|e| e.to_string())})
    );
    r
}

/// The rows `incubator door --list` prints beside the doors.
pub fn list_json(env: Env) -> serde_json::Value {
    serde_json::Value::Array(
        Lift::ALL
            .iter()
            .map(|&l| {
                let st = on_in(env, l);
                let mut row = serde_json::json!({"lift": l.name(), "env": l.env(), "what": l.what(), "on": st == Ok(true)});
                if let Err(e) = st {
                    row["value"] = serde_json::json!(e.value);
                    row["state"] = serde_json::json!("invalid");
                } else {
                    row["state"] = serde_json::json!(if st == Ok(true) { "on" } else { "off" });
                }
                row
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    fn env_of(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<OsString> {
        move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| OsString::from(*v))
    }

    #[test]
    fn every_lift_is_off_unset_on_at_exactly_one_and_refused_otherwise() {
        for l in Lift::ALL {
            assert_eq!(on_in(&|_: &str| None, l), Ok(false), "{} unset", l.name());
        }
        let e = env_of(&[("INCUBATOR_LIFT_LOOP_RECOMPUTE", "1"), ("INCUBATOR_LIFT_FUSED_HEAD", "true"), ("INCUBATOR_LIFT_KEEP_BASE", "0")]);
        assert_eq!(on_in(&e, Lift::LoopRecompute), Ok(true));
        let r = on_in(&e, Lift::FusedHead).unwrap_err();
        assert_eq!(r.value, "true");
        assert!(r.to_string().contains("INCUBATOR_LIFT_FUSED_HEAD") && r.to_string().contains("L2"), "{r}");
        assert!(on_in(&e, Lift::KeepBase).is_err(), "0 is not off: only unset is");
        assert_eq!(on_in(&e, Lift::AttnTiles), Ok(false));
    }

    #[test]
    fn lift_names_and_envs_are_one_each() {
        let mut envs: Vec<_> = Lift::ALL.iter().map(|l| l.env()).collect();
        let mut names: Vec<_> = Lift::ALL.iter().map(|l| l.name()).collect();
        envs.sort_unstable();
        envs.dedup();
        names.sort_unstable();
        names.dedup();
        assert_eq!((envs.len(), names.len()), (7, 7));
        assert_eq!(names, ["L1", "L2", "L3", "L4", "L5", "L6", "L7"]);
    }

    #[test]
    fn the_list_names_every_lift_and_its_state() {
        let e = env_of(&[("INCUBATOR_LIFT_MXFP4_EXPERTS", "yes")]);
        let v = list_json(&e);
        let rows = v.as_array().unwrap();
        assert_eq!(rows.len(), 7);
        let l7 = rows.iter().find(|r| r["lift"] == "L7").unwrap();
        assert_eq!((l7["state"].as_str(), l7["on"].as_bool()), (Some("invalid"), Some(false)));
        assert!(rows.iter().filter(|r| r["lift"] != "L7").all(|r| r["state"] == "off"));
    }
}
