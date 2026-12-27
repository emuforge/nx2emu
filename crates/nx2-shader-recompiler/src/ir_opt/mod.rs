//! SSA IR optimization and lowering passes (ported 1:1 from the upstream reference `ir_opt/`).

pub mod collect_shader_info_pass;
pub mod conditional_barrier_pass;
pub mod constant_propagation_pass;
pub mod dead_code_elimination_pass;
pub mod dual_vertex_pass;
pub mod geometry_compaction_pass;
pub mod global_memory_to_storage_buffer_pass;
pub mod identity_removal_pass;
pub mod layer_pass;
pub mod lower_fp16_to_fp32;
pub mod lower_fp64_to_fp32;
pub mod lower_int64_to_int32;
pub mod position_pass;
pub mod predicate_mask;
pub mod rescaling_pass;
pub mod shared_memory_bounds_pass;
pub mod ssa_rewrite_pass;
pub mod texture_pass;
pub mod vendor_workaround_pass;
pub mod verification_pass;
pub mod warp_shared_order_pass;

pub use collect_shader_info_pass::collect_shader_info_pass;
pub use conditional_barrier_pass::conditional_barrier_pass;
pub use constant_propagation_pass::constant_propagation_pass;
pub use dead_code_elimination_pass::dead_code_elimination_pass;
pub use dual_vertex_pass::{vertex_a_transform_pass, vertex_b_transform_pass};
pub use geometry_compaction_pass::geometry_compaction_pass;
pub use global_memory_to_storage_buffer_pass::{
    global_memory_to_storage_buffer_pass, join_storage_info, remap_storage_bindings,
    storage_buffer_limit,
};
pub use identity_removal_pass::identity_removal_pass;
pub use layer_pass::layer_pass;
pub use lower_fp16_to_fp32::lower_fp16_to_fp32;
pub use lower_fp64_to_fp32::lower_fp64_to_fp32;
pub use lower_int64_to_int32::lower_int64_to_int32;
pub use position_pass::{blit_constants_pass, position_pass};
pub use rescaling_pass::rescaling_pass;
pub use shared_memory_bounds_pass::shared_memory_bounds_pass;
pub use ssa_rewrite_pass::ssa_rewrite_pass;
pub use texture_pass::{
    JoinedDescriptors, join_texture_info, limit_pipeline_sampled_texture_arrays,
    limit_sampled_texture_arrays, limit_shared_stage_sampled_texture_arrays,
    remap_texture_descriptors, texture_pass, track_calls,
};
pub use vendor_workaround_pass::{has_broken_pattern, vendor_workaround_pass};
pub use verification_pass::verification_pass;
pub use warp_shared_order_pass::warp_shared_order_pass;
