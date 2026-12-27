//! Maxwell memory, atomic, attribute, stage-buffer, barrier, warp, tensor, special-register,
//! geometry output, exit, and unimplemented instruction translators.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/`.

pub mod atomic_operations_global_memory;
pub mod atomic_operations_shared_memory;
pub mod attribute_memory_to_physical;
pub mod barrier_operations;
pub mod branch_indirect;
pub mod exit_program;
pub mod internal_stage_buffer_entry_read;
pub mod load_constant;
pub mod load_store_attribute;
pub mod load_store_local_shared;
pub mod load_store_memory;
pub mod move_special_register;
pub mod not_implemented;
pub mod output_geometry;
pub mod pixel_load;
pub mod tensor_mul_add;
pub mod vote;
pub mod warp_shuffle;
