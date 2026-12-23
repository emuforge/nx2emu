//! The machine: wires the parts of nx2emu together. A front end uses this crate and no other.
#![forbid(unsafe_code)]

pub use nx2_formats::{OpenError, Title, open, verify};
