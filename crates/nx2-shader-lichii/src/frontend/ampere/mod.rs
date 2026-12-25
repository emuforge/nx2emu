//! Native Ampere (SM86) shader frontend and lowering pass to canonical Maxwell instructions.

pub mod geometry_exit;
pub mod instruction;
pub mod lower_to_maxwell;
pub mod program_address_map;
pub mod program_capture;
pub mod program_override;
pub mod register_pressure;
pub mod trap_guards;

pub use geometry_exit::{
    GEOMETRY_EXIT_SETUP_INSTRUCTIONS, GeometryExit, GeometryExitEnvelope, analyze_geometry_exit,
};
pub use instruction::Instruction;
pub use lower_to_maxwell::{
    LoweredProgram, LoweringOptions, TessellationStage, lower_to_maxwell, lower_to_maxwell_with,
};
pub use program_address_map::{
    NATIVE_ADDRESS_MAP_MAGIC, append_native_address_map, has_native_address_map,
    native_program_address,
};
pub use program_capture::{CaptureResult, ProgramCaptureState};
pub use program_override::{
    decode_program_override, encode_program_override, native_program_key,
    program_override_source_size,
};
pub use register_pressure::{RegisterPressure, native_register_copy, prepare_register_pressure};
pub use trap_guards::{TrapGuardError, verify_trap_guards};
