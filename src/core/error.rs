//! One error type for the core and its devices.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    /// A buffer asked for by a name or id the arena does not hold, or a name already live.
    Arena(String),
    /// An op handed shapes or indices it cannot take.
    Shape(String),
    /// A checkpoint region that reads a grad-carrying tensor it was not handed, or returns one of its inputs.
    Region(String),
    /// A device-side refusal (a length mismatch on an upload, a buffer the device does not hold).
    Device(String),
    /// A tape refusal: a second backward in one step, a name the tape already issued or reserves.
    Tape(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::Arena(m) => write!(f, "arena: {m}"),
            CoreError::Shape(m) => write!(f, "shape: {m}"),
            CoreError::Region(m) => write!(f, "region: {m}"),
            CoreError::Device(m) => write!(f, "device: {m}"),
            CoreError::Tape(m) => write!(f, "tape: {m}"),
        }
    }
}

impl std::error::Error for CoreError {}

pub type Result<T> = std::result::Result<T, CoreError>;
