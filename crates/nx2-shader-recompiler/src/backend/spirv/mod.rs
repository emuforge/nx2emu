//! SPIR-V backend for the the upstream reference shader recompiler.

pub mod emit_atomic;
pub mod emit_barriers;
pub mod emit_bitwise_conversion;
pub mod emit_composite;
pub mod emit_context;
pub mod emit_context_get_set;
pub mod emit_control_flow;
pub mod emit_convert;
pub mod emit_floating_point;
pub mod emit_image;
pub mod emit_image_atomic;
pub mod emit_integer;
pub mod emit_logical;
pub mod emit_memory;
pub mod emit_mesh;
pub mod emit_select;
pub mod emit_shared_memory;
pub mod emit_special;
pub mod emit_spirv;
pub mod emit_tensor;
pub mod emit_undefined;
pub mod emit_warp;
pub mod inline_control;

pub use emit_mesh::{emit_mesh_emulation_distribution, emit_mesh_emulation_vertex};
pub use emit_spirv::{
    COOPERATIVE_HMMA_TEST_LANE_WORDS, MESH_EMULATION_ARGS_BASE, MESH_EMULATION_ARGS_REQUESTED,
    MESH_EMULATION_ARGS_TASKS, MESH_EMULATION_ARGS_WORDS, MESH_EMULATION_BASE_OFFSET,
    MESH_EMULATION_DRAW_ARGS_OFFSET, MESH_EMULATION_RENDER_AREA_OFFSET,
    MESH_EMULATION_UNUSED_VERTEX, MeshEmulationDistributionConstants, NUM_IMAGE_SCALING_WORDS,
    NUM_TEXTURE_AND_IMAGE_SCALING_WORDS, NUM_TEXTURE_SCALING_WORDS, RENDERAREA_LAYOUT_OFFSET,
    RESCALING_LAYOUT_DOWN_FACTOR_OFFSET, RESCALING_LAYOUT_WORDS_OFFSET, RenderAreaLayout,
    RescalingLayout, emit_spirv, emit_spirv_default, mesh_emulation_block_words,
};
pub use emit_tensor::{emit_cooperative_hmma_test, emit_cooperative_hmma_tile_test};
pub use inline_control::mark_shared_functions_dont_inline;
