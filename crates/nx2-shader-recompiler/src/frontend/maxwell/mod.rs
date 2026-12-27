//! Maxwell SASS shader frontend: decoder, CFG builder, structured control flow, and translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/`.

pub mod control_flow;
pub mod decode;
pub mod indirect_branch_table_track;
pub mod instruction;
pub mod location;
pub mod opcodes;
pub mod structured_control_flow;
pub mod translate;
pub mod translate_program;

pub use control_flow::{
    Block as FlowBlock, Cfg, EndClass, FlowBlockId, Function as FlowFunction, FunctionId,
    IndirectBranch, Label as FlowLabel, Stack as FlowStack, StackEntry, Token as FlowToken,
};
pub use decode::decode;
pub use indirect_branch_table_track::{IndirectBranchTableInfo, track_indirect_branch_table};
pub use instruction::{Instruction, Predicate};
pub use location::Location;
pub use opcodes::{Opcode, name_of as opcode_name};
pub use structured_control_flow::build_asl;
pub use translate::{TranslatorVisitor, translate};
pub use translate_program::{
    convert_legacy_to_generic, generate_geometry_passthrough, merge_dual_vertex_programs,
    translate_program, trim_geometry_passthrough,
};
