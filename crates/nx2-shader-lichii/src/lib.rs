#![forbid(unsafe_code)]
#![allow(missing_docs)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]

//! Lichii shader recompiler ported 1:1 to safe Rust.
//!
//! Covers Maxwell and Switch 2 Ampere frontends, SSA IR and optimization passes,
//! and the SPIR-V backend.

pub mod backend;
pub mod byte_addressed_image;
pub mod environment;
pub mod exception;
pub mod frontend;
pub mod host_translate_info;
pub mod ir_opt;
pub mod object_pool;
pub mod profile;
pub mod program_header;
pub mod runtime_info;
pub mod shader_info;
pub mod stage;
pub mod storage_write_extent;
pub mod typeless_read_format;
pub mod varying_state;
