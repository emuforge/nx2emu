//! `video_core/renderer_vulkan/fast_graphics_pipeline` (.h) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

pub mod vk_pipeline_library;

use std::ffi::c_void;
use std::sync::{Arc, mpsc};
use std::time::Instant;

use ash::vk::{self, Handle as _};

use self::vk_pipeline_library::{GplKeyWriter, GplLibrary, GplPart, GraphicsPipelineLibraryCache};
use crate::common::thread_worker::ThreadWorker;
use crate::vulkan_common::vulkan_wrapper::{self as vkw, VkResult};

#[derive(Default)]
pub struct FastLinkedGraphicsPipeline {
    /// Cached libraries: `[VertexInput (None for mesh), PreRasterization, Fragment, FragmentOutput]`.
    pub libraries: [Option<Arc<GplLibrary>>; 4],
    pub pipeline: vkw::Pipeline,
}

/// The dynamic states of a pipeline.
///
/// # Safety
/// What `whole` points to is alive.
unsafe fn dynamic_states<'a>(whole: &vk::GraphicsPipelineCreateInfo<'a>) -> &'a [vk::DynamicState] {
    // SAFETY: the caller promises a live pointer, or null.
    let Some(dynamic) = (unsafe { whole.p_dynamic_state.as_ref() }) else {
        return &[];
    };
    if dynamic.p_dynamic_states.is_null() {
        return &[];
    }
    // SAFETY: the info gives the count of what it points to.
    unsafe {
        std::slice::from_raw_parts(dynamic.p_dynamic_states, dynamic.dynamic_state_count as usize)
    }
}

/// Calls `visit` for each structure of a `pNext` chain.
///
/// # Safety
/// The chain is alive.
unsafe fn for_each_next(next: *const c_void, mut visit: impl FnMut(&vk::BaseInStructure<'_>)) {
    let mut next = next.cast::<vk::BaseInStructure<'_>>();
    // SAFETY: the caller promises that the chain is alive.
    while let Some(structure) = unsafe { next.as_ref() } {
        visit(structure);
        next = structure.p_next;
    }
}

/// The structure of a chain as what its type says that it is.
///
/// # Safety
/// `structure.s_type` is that of `T`.
const unsafe fn cast<'a, T>(structure: &'a vk::BaseInStructure<'_>) -> &'a T {
    // SAFETY: the caller compared the type.
    unsafe { &*std::ptr::from_ref(structure).cast::<T>() }
}

unsafe fn hash_stage_create_info(
    writer: &mut GplKeyWriter,
    stage: &vk::PipelineShaderStageCreateInfo<'_>,
    spirv_hash: [u64; 2],
) {
    writer.add(stage.flags.as_raw());
    writer.add(stage.stage.as_raw());
    writer.add(spirv_hash);
    let mut required_subgroup_size = 0u32;
    // SAFETY: the caller promises that the chain is alive, and the type is compared.
    unsafe {
        for_each_next(stage.p_next, |next| {
            if next.s_type
                == vk::StructureType::PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
            {
                required_subgroup_size =
                    cast::<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>>(next)
                        .required_subgroup_size;
            }
        });
    }
    writer.add(required_subgroup_size);
}

unsafe fn add_common(
    writer: &mut GplKeyWriter,
    part: GplPart,
    whole: &vk::GraphicsPipelineCreateInfo<'_>,
) {
    writer.add(part as u32);
    writer.add(whole.flags.as_raw());
    writer.add(whole.layout.as_raw());
    writer.add(whole.render_pass.as_raw());
    writer.add(whole.subpass);
}

unsafe fn add_dynamic_states(
    writer: &mut GplKeyWriter,
    whole: &vk::GraphicsPipelineCreateInfo<'_>,
) {
    if whole.p_dynamic_state.is_null() {
        writer.add(0u32);
        return;
    }
    // SAFETY: the caller promises that what `whole` points to is alive.
    let states = unsafe { dynamic_states(whole) };
    writer.add(states.len() as u32);
    for state in states {
        writer.add(state.as_raw());
    }
}

/// # Safety
/// What `whole` and `input_assembly` point to is alive.
unsafe fn make_vertex_input_library_key(
    whole: &vk::GraphicsPipelineCreateInfo<'_>,
    input_assembly: &vk::PipelineInputAssemblyStateCreateInfo<'_>,
) -> Vec<u8> {
    let mut writer = GplKeyWriter::default();
    writer.add(GplPart::VertexInput as u32);
    writer.add(whole.flags.as_raw());
    // SAFETY: caller promises live pointers.
    let states = unsafe { dynamic_states(whole) };
    let dynamic_vi = states.contains(&vk::DynamicState::VERTEX_INPUT_EXT);
    let dynamic_stride = states.contains(&vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
    writer.add(u8::from(dynamic_vi));
    // SAFETY: caller promises live pointers and valid counts in `p_vertex_input_state`.
    unsafe {
        if !dynamic_vi && let Some(vi) = whole.p_vertex_input_state.as_ref() {
            writer.add(vi.vertex_binding_description_count);
            for i in 0..vi.vertex_binding_description_count as usize {
                let b = &*vi.p_vertex_binding_descriptions.add(i);
                writer.add(b.binding);
                writer.add(if dynamic_stride { 0u32 } else { b.stride });
                writer.add(b.input_rate.as_raw());
            }
            writer.add(vi.vertex_attribute_description_count);
            for i in 0..vi.vertex_attribute_description_count as usize {
                let a = &*vi.p_vertex_attribute_descriptions.add(i);
                writer.add(a.location);
                writer.add(a.binding);
                writer.add(a.format.as_raw());
                writer.add(a.offset);
            }
            for_each_next(vi.p_next, |next| {
                writer.add(next.s_type.as_raw());
                if next.s_type
                    == vk::StructureType::PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT
                {
                    let div = cast::<vk::PipelineVertexInputDivisorStateCreateInfoEXT<'_>>(next);
                    writer.add(div.vertex_binding_divisor_count);
                    for i in 0..div.vertex_binding_divisor_count as usize {
                        let d = &*div.p_vertex_binding_divisors.add(i);
                        writer.add(d.binding);
                        writer.add(d.divisor);
                    }
                }
            });
        }
    }
    writer.add(input_assembly.topology.as_raw());
    writer.add(input_assembly.primitive_restart_enable);
    // SAFETY: caller promises live pointers.
    unsafe { add_dynamic_states(&mut writer, whole) };
    writer.data()
}

/// # Safety
/// What `whole` and `raster` point to is alive, with `pre_raster_count` pre-rasterization stages.
unsafe fn make_pre_raster_library_key(
    whole: &vk::GraphicsPipelineCreateInfo<'_>,
    raster: &vk::PipelineRasterizationStateCreateInfo<'_>,
    pre_raster_count: u32,
    stage_spirv_hashes: &[[u64; 2]],
) -> Vec<u8> {
    let mut writer = GplKeyWriter::default();
    // SAFETY: for the whole function, the caller promises live pointers, and a structure is read as what its type says.
    unsafe {
        add_common(&mut writer, GplPart::PreRasterization, whole);
        writer.add(pre_raster_count);
        for i in 0..pre_raster_count as usize {
            hash_stage_create_info(&mut writer, &*whole.p_stages.add(i), stage_spirv_hashes[i]);
        }
        if let Some(viewport) = whole.p_viewport_state.as_ref() {
            writer.add(viewport.viewport_count);
            writer.add(viewport.scissor_count);
            for_each_next(viewport.p_next, |next| {
                writer.add(next.s_type.as_raw());
                if next.s_type == vk::StructureType::PIPELINE_VIEWPORT_SWIZZLE_STATE_CREATE_INFO_NV
                {
                    let swizzles = cast::<vk::PipelineViewportSwizzleStateCreateInfoNV<'_>>(next);
                    writer.add(swizzles.viewport_count);
                    for index in 0..swizzles.viewport_count as usize {
                        let swizzle = &*swizzles.p_viewport_swizzles.add(index);
                        writer.add(swizzle.x.as_raw());
                        writer.add(swizzle.y.as_raw());
                        writer.add(swizzle.z.as_raw());
                        writer.add(swizzle.w.as_raw());
                    }
                } else if next.s_type
                    == vk::StructureType::PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT
                {
                    writer.add(
                        cast::<vk::PipelineViewportDepthClipControlCreateInfoEXT<'_>>(next)
                            .negative_one_to_one,
                    );
                }
            });
        }
    }
    writer.add(raster.depth_clamp_enable);
    writer.add(raster.rasterizer_discard_enable);
    writer.add(raster.polygon_mode.as_raw());
    writer.add(raster.cull_mode.as_raw());
    writer.add(raster.front_face.as_raw());
    writer.add(raster.depth_bias_enable);
    writer.add(raster.depth_bias_constant_factor);
    writer.add(raster.depth_bias_clamp);
    writer.add(raster.depth_bias_slope_factor);
    writer.add(raster.line_width);
    // SAFETY: as above.
    let states = unsafe { dynamic_states(whole) };
    let dynamic_conservative_mode =
        states.contains(&vk::DynamicState::CONSERVATIVE_RASTERIZATION_MODE_EXT);
    let dynamic_line_rasterization_mode =
        states.contains(&vk::DynamicState::LINE_RASTERIZATION_MODE_EXT);
    let dynamic_line_stipple_enable = states.contains(&vk::DynamicState::LINE_STIPPLE_ENABLE_EXT);
    let dynamic_line_stipple = states.contains(&vk::DynamicState::LINE_STIPPLE_EXT);
    // SAFETY: as above.
    unsafe {
        for_each_next(raster.p_next, |next| {
            writer.add(next.s_type.as_raw());
            if next.s_type == vk::StructureType::PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT {
                let line = cast::<vk::PipelineRasterizationLineStateCreateInfoEXT<'_>>(next);
                writer.add(if dynamic_line_rasterization_mode {
                    vk::LineRasterizationModeEXT::DEFAULT.as_raw()
                } else {
                    line.line_rasterization_mode.as_raw()
                });
                writer.add(if dynamic_line_stipple_enable {
                    vk::FALSE
                } else {
                    line.stippled_line_enable
                });
                writer.add(if dynamic_line_stipple { 0 } else { line.line_stipple_factor });
                writer.add(if dynamic_line_stipple { 0 } else { line.line_stipple_pattern });
            } else if next.s_type
                == vk::StructureType::PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT
            {
                let conservative =
                    cast::<vk::PipelineRasterizationConservativeStateCreateInfoEXT<'_>>(next);
                writer.add(if dynamic_conservative_mode {
                    vk::ConservativeRasterizationModeEXT::DISABLED.as_raw()
                } else {
                    conservative.conservative_rasterization_mode.as_raw()
                });
                writer.add(conservative.extra_primitive_overestimation_size);
            } else if next.s_type
                == vk::StructureType::PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT
            {
                writer.add(
                    cast::<vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT<'_>>(next)
                        .provoking_vertex_mode
                        .as_raw(),
                );
            }
        });
        add_dynamic_states(&mut writer, whole);
    }
    writer.data()
}

/// # Safety
/// What `whole` points to is alive, with a fragment shader at `fragment_stage_index`.
unsafe fn make_fragment_library_key(
    whole: &vk::GraphicsPipelineCreateInfo<'_>,
    multisample: &vk::PipelineMultisampleStateCreateInfo<'_>,
    depth: &vk::PipelineDepthStencilStateCreateInfo<'_>,
    fragment_stage_index: usize,
    fs_spirv_hash: [u64; 2],
) -> Vec<u8> {
    let mut writer = GplKeyWriter::default();
    // SAFETY: the caller promises live pointers and valid `fragment_stage_index`.
    unsafe {
        add_common(&mut writer, GplPart::Fragment, whole);
        hash_stage_create_info(
            &mut writer,
            &*whole.p_stages.add(fragment_stage_index),
            fs_spirv_hash,
        );
    }
    writer.add(multisample.rasterization_samples.as_raw());
    writer.add(multisample.sample_shading_enable);
    writer.add(multisample.min_sample_shading);
    writer.add(multisample.alpha_to_coverage_enable);
    writer.add(multisample.alpha_to_one_enable);
    writer.add(depth.depth_test_enable);
    writer.add(depth.depth_write_enable);
    writer.add(depth.depth_compare_op.as_raw());
    writer.add(depth.depth_bounds_test_enable);
    writer.add(depth.stencil_test_enable);
    for face in [&depth.front, &depth.back] {
        writer.add(face.fail_op.as_raw());
        writer.add(face.pass_op.as_raw());
        writer.add(face.depth_fail_op.as_raw());
        writer.add(face.compare_op.as_raw());
        writer.add(face.compare_mask);
        writer.add(face.write_mask);
        writer.add(face.reference);
    }
    writer.add(depth.min_depth_bounds);
    writer.add(depth.max_depth_bounds);
    // SAFETY: as above.
    unsafe { add_dynamic_states(&mut writer, whole) };
    writer.data()
}

/// # Safety
/// What `whole`, `multisample`, and `color_blend` point to is alive.
unsafe fn make_fragment_output_library_key(
    whole: &vk::GraphicsPipelineCreateInfo<'_>,
    multisample: &vk::PipelineMultisampleStateCreateInfo<'_>,
    color_blend: &vk::PipelineColorBlendStateCreateInfo<'_>,
) -> Vec<u8> {
    let mut writer = GplKeyWriter::default();
    writer.add(GplPart::FragmentOutput as u32);
    writer.add(whole.flags.as_raw());
    writer.add(whole.render_pass.as_raw());
    writer.add(whole.subpass);
    writer.add(multisample.rasterization_samples.as_raw());
    writer.add(multisample.sample_shading_enable);
    writer.add(multisample.min_sample_shading);
    writer.add(multisample.alpha_to_coverage_enable);
    writer.add(multisample.alpha_to_one_enable);
    writer.add(color_blend.logic_op_enable);
    writer.add(color_blend.logic_op.as_raw());
    writer.add(color_blend.attachment_count);
    // SAFETY: caller promises live pointers.
    let states = unsafe { dynamic_states(whole) };
    let dynamic_blend_enable = states.contains(&vk::DynamicState::COLOR_BLEND_ENABLE_EXT);
    let dynamic_blend_eq = states.contains(&vk::DynamicState::COLOR_BLEND_EQUATION_EXT);
    let dynamic_write_mask = states.contains(&vk::DynamicState::COLOR_WRITE_MASK_EXT);
    for i in 0..color_blend.attachment_count as usize {
        // SAFETY: `i < color_blend.attachment_count` and caller promises live pointer.
        let att = unsafe { &*color_blend.p_attachments.add(i) };
        writer.add(if dynamic_blend_enable { vk::FALSE } else { att.blend_enable });
        writer.add(if dynamic_blend_eq {
            vk::BlendFactor::ZERO.as_raw()
        } else {
            att.src_color_blend_factor.as_raw()
        });
        writer.add(if dynamic_blend_eq {
            vk::BlendFactor::ZERO.as_raw()
        } else {
            att.dst_color_blend_factor.as_raw()
        });
        writer.add(if dynamic_blend_eq {
            vk::BlendOp::ADD.as_raw()
        } else {
            att.color_blend_op.as_raw()
        });
        writer.add(if dynamic_blend_eq {
            vk::BlendFactor::ZERO.as_raw()
        } else {
            att.src_alpha_blend_factor.as_raw()
        });
        writer.add(if dynamic_blend_eq {
            vk::BlendFactor::ZERO.as_raw()
        } else {
            att.dst_alpha_blend_factor.as_raw()
        });
        writer.add(if dynamic_blend_eq {
            vk::BlendOp::ADD.as_raw()
        } else {
            att.alpha_blend_op.as_raw()
        });
        writer.add(if dynamic_write_mask { 0u32 } else { att.color_write_mask.as_raw() });
    }
    for c in color_blend.blend_constants {
        writer.add(c);
    }
    // SAFETY: caller promises live pointers.
    unsafe { add_dynamic_states(&mut writer, whole) };
    writer.data()
}

/// The pointers of a pipeline's infos, for the worker that builds its fragment library.
struct SendInfos<'a, T>(&'a T);
// SAFETY: the infos are only read, and `build_fast_linked_graphics_pipeline` waits for the worker before it returns.
unsafe impl<T> Send for SendInfos<'_, T> {}

/// Waits for the fragment library when the function ends early (`SCOPE_EXIT`).
struct FragmentResult(Option<mpsc::Receiver<VkResult<Option<Arc<GplLibrary>>>>>);
impl FragmentResult {
    fn get(&mut self) -> Option<VkResult<Option<Arc<GplLibrary>>>> {
        // An error is a worker that ended without the result: the thread builds the library itself.
        self.0.take().and_then(|receiver| receiver.recv().ok())
    }
}
impl Drop for FragmentResult {
    fn drop(&mut self) {
        self.get();
    }
}

/// # Safety
/// What `whole` points to is alive. It has either `(Vertex, Fragment)` or native
/// `(Mesh, Fragment)` / `(Task, Mesh, Fragment)` stages in order, with matching
/// `stage_spirv_hashes` and `stage_shader_names`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn build_fast_linked_graphics_pipeline(
    device: &vkw::Device,
    cache: vk::PipelineCache,
    whole: &vk::GraphicsPipelineCreateInfo<'_>,
    fragment_workers: &ThreadWorker,
    library_cache: Option<&GraphicsPipelineLibraryCache>,
    stage_spirv_hashes: &[[u64; 2]],
    stage_shader_names: &[u64],
    is_mesh: bool,
) -> VkResult<FastLinkedGraphicsPipeline> {
    let mut result = FastLinkedGraphicsPipeline::default();
    let create = |ci: &vk::GraphicsPipelineCreateInfo<'_>| {
        let pipeline = device.create_graphics_pipeline(ci, cache)?;
        if pipeline.is_null() {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        Ok(pipeline)
    };

    let pre_raster_count = whole.stage_count - 1;
    let fragment_index = pre_raster_count as usize;

    // Normalize static values of dynamic states so pipelines differing only in dynamic state
    // share the same cached shader and interface libraries.
    // SAFETY: the caller promises that these pointers are alive.
    let (states, mut rasterization, mut multisample, mut depth_stencil, mut color_blend) = unsafe {
        (
            dynamic_states(whole),
            *whole.p_rasterization_state,
            *whole.p_multisample_state,
            *whole.p_depth_stencil_state,
            *whole.p_color_blend_state,
        )
    };
    let has_dynamic_state = |state| states.contains(&state);

    let mut input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default();
    if !is_mesh && !whole.p_input_assembly_state.is_null() {
        // SAFETY: caller promises live pointer for non-mesh pipelines.
        input_assembly = unsafe { *whole.p_input_assembly_state };
        if has_dynamic_state(vk::DynamicState::PRIMITIVE_TOPOLOGY) {
            input_assembly.topology = match input_assembly.topology {
                vk::PrimitiveTopology::POINT_LIST => vk::PrimitiveTopology::POINT_LIST,
                vk::PrimitiveTopology::LINE_LIST
                | vk::PrimitiveTopology::LINE_STRIP
                | vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY
                | vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY => {
                    vk::PrimitiveTopology::LINE_LIST
                }
                vk::PrimitiveTopology::PATCH_LIST => vk::PrimitiveTopology::PATCH_LIST,
                _ => vk::PrimitiveTopology::TRIANGLE_LIST,
            };
        }
        if has_dynamic_state(vk::DynamicState::PRIMITIVE_RESTART_ENABLE) {
            input_assembly.primitive_restart_enable = vk::FALSE;
        }
    }

    rasterization.rasterizer_discard_enable = vk::FALSE;
    if has_dynamic_state(vk::DynamicState::CULL_MODE) {
        rasterization.cull_mode = vk::CullModeFlags::NONE;
    }
    if has_dynamic_state(vk::DynamicState::FRONT_FACE) {
        rasterization.front_face = vk::FrontFace::COUNTER_CLOCKWISE;
    }
    if has_dynamic_state(vk::DynamicState::DEPTH_BIAS_ENABLE) {
        rasterization.depth_bias_enable = vk::FALSE;
    }
    if has_dynamic_state(vk::DynamicState::DEPTH_BIAS) {
        rasterization.depth_bias_constant_factor = 0.0;
        rasterization.depth_bias_clamp = 0.0;
        rasterization.depth_bias_slope_factor = 0.0;
    }
    if has_dynamic_state(vk::DynamicState::LINE_WIDTH) {
        rasterization.line_width = 1.0;
    }
    if has_dynamic_state(vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT) {
        rasterization.depth_clamp_enable = vk::FALSE;
    }
    if has_dynamic_state(vk::DynamicState::ALPHA_TO_COVERAGE_ENABLE_EXT) {
        multisample.alpha_to_coverage_enable = vk::FALSE;
    }
    if has_dynamic_state(vk::DynamicState::ALPHA_TO_ONE_ENABLE_EXT) {
        multisample.alpha_to_one_enable = vk::FALSE;
    }
    if has_dynamic_state(vk::DynamicState::DEPTH_TEST_ENABLE) {
        depth_stencil.depth_test_enable = vk::FALSE;
    }
    if has_dynamic_state(vk::DynamicState::DEPTH_WRITE_ENABLE) {
        depth_stencil.depth_write_enable = vk::FALSE;
    }
    if has_dynamic_state(vk::DynamicState::DEPTH_COMPARE_OP) {
        depth_stencil.depth_compare_op = vk::CompareOp::ALWAYS;
    }
    if has_dynamic_state(vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE) {
        depth_stencil.depth_bounds_test_enable = vk::FALSE;
    }
    if has_dynamic_state(vk::DynamicState::DEPTH_BOUNDS) {
        depth_stencil.min_depth_bounds = 0.0;
        depth_stencil.max_depth_bounds = 0.0;
    }
    if has_dynamic_state(vk::DynamicState::STENCIL_TEST_ENABLE) {
        depth_stencil.stencil_test_enable = vk::FALSE;
    }
    if has_dynamic_state(vk::DynamicState::STENCIL_OP) {
        for face in [&mut depth_stencil.front, &mut depth_stencil.back] {
            face.fail_op = vk::StencilOp::KEEP;
            face.pass_op = vk::StencilOp::KEEP;
            face.depth_fail_op = vk::StencilOp::KEEP;
            face.compare_op = vk::CompareOp::ALWAYS;
        }
    }
    if has_dynamic_state(vk::DynamicState::STENCIL_COMPARE_MASK) {
        depth_stencil.front.compare_mask = 0;
        depth_stencil.back.compare_mask = 0;
    }
    if has_dynamic_state(vk::DynamicState::STENCIL_WRITE_MASK) {
        depth_stencil.front.write_mask = 0;
        depth_stencil.back.write_mask = 0;
    }
    if has_dynamic_state(vk::DynamicState::STENCIL_REFERENCE) {
        depth_stencil.front.reference = 0;
        depth_stencil.back.reference = 0;
    }
    if has_dynamic_state(vk::DynamicState::LOGIC_OP_ENABLE_EXT) {
        color_blend.logic_op_enable = vk::FALSE;
    }
    if has_dynamic_state(vk::DynamicState::LOGIC_OP_EXT) {
        color_blend.logic_op = vk::LogicOp::COPY;
    }
    if has_dynamic_state(vk::DynamicState::BLEND_CONSTANTS) {
        color_blend.blend_constants = [0.0; 4];
    }

    let build_library = |subset: vk::GraphicsPipelineLibraryFlagsEXT| {
        let vertex_input = subset == vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE;
        let pre_raster = subset == vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS;
        let fragment = subset == vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER;
        let output = subset == vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE;
        let library_ci = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(subset);
        let mut ci = vk::GraphicsPipelineCreateInfo::default()
            .flags(whole.flags | vk::PipelineCreateFlags::LIBRARY_KHR);
        ci.p_next = (&raw const library_ci).cast();
        if pre_raster {
            ci.stage_count = pre_raster_count;
            ci.p_stages = whole.p_stages;
            ci.layout = whole.layout;
        } else if fragment {
            ci.stage_count = 1;
            // SAFETY: `fragment_index < whole.stage_count`.
            ci.p_stages = unsafe { whole.p_stages.add(fragment_index) };
            ci.layout = whole.layout;
        }
        if vertex_input {
            ci.p_vertex_input_state = whole.p_vertex_input_state;
            ci.p_input_assembly_state = &raw const input_assembly;
        } else {
            ci.render_pass = whole.render_pass;
            ci.subpass = whole.subpass;
        }
        if pre_raster {
            ci.p_viewport_state = whole.p_viewport_state;
            ci.p_rasterization_state = &raw const rasterization;
        }
        if fragment || output {
            ci.p_multisample_state = &raw const multisample;
        }
        if fragment {
            ci.p_depth_stencil_state = &raw const depth_stencil;
        }
        if output {
            ci.p_color_blend_state = &raw const color_blend;
        }
        ci.p_dynamic_state = whole.p_dynamic_state;
        create(&ci)
    };

    let get_library = |part: GplPart| -> VkResult<Option<Arc<GplLibrary>>> {
        let subset = match part {
            GplPart::VertexInput => vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE,
            GplPart::PreRasterization => {
                vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS
            }
            GplPart::Fragment => vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER,
            GplPart::FragmentOutput => {
                vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE
            }
        };
        let build = || build_library(subset).map(|pipeline| GplLibrary { pipeline });
        let Some(library_cache) = library_cache else {
            return build().map(|library| Some(Arc::new(library)));
        };
        // SAFETY: caller promises live pointers and matching stage slices.
        let (key, name) = unsafe {
            match part {
                GplPart::VertexInput => {
                    (make_vertex_input_library_key(whole, &input_assembly), 0u64)
                }
                GplPart::PreRasterization => (
                    make_pre_raster_library_key(
                        whole,
                        &rasterization,
                        pre_raster_count,
                        stage_spirv_hashes,
                    ),
                    stage_shader_names[0],
                ),
                GplPart::Fragment => (
                    make_fragment_library_key(
                        whole,
                        &multisample,
                        &depth_stencil,
                        fragment_index,
                        stage_spirv_hashes[fragment_index],
                    ),
                    stage_shader_names[fragment_index],
                ),
                GplPart::FragmentOutput => {
                    (make_fragment_output_library_key(whole, &multisample, &color_blend), 0u64)
                }
            }
        };
        library_cache.get_or_create(part, key, build, name)
    };

    let mut fragment = {
        let (sender, receiver) = mpsc::channel();
        let infos = SendInfos(&get_library);
        let task: Box<dyn FnOnce(&mut ()) + Send + '_> = Box::new(move |_| {
            let infos = infos;
            let _ = sender.send((infos.0)(GplPart::Fragment));
        });
        // SAFETY: `fragment` waits for the task before anything it borrows goes, also when this function returns early.
        // A task that is not taken is dropped at once.
        let task: Box<dyn FnOnce(&mut ()) + Send + 'static> = unsafe { std::mem::transmute(task) };
        FragmentResult(fragment_workers.try_queue_work(task).then_some(receiver))
    };

    if !is_mesh {
        result.libraries[0] = get_library(GplPart::VertexInput)?;
        if result.libraries[0].is_none() {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
    }
    result.libraries[1] = get_library(GplPart::PreRasterization)?;
    result.libraries[2] = match fragment.get() {
        Some(library) => library?,
        None => get_library(GplPart::Fragment)?,
    };
    result.libraries[3] = get_library(GplPart::FragmentOutput)?;
    let (Some(pre_raster_lib), Some(fragment_lib), Some(output_lib)) =
        (&result.libraries[1], &result.libraries[2], &result.libraries[3])
    else {
        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
    };

    let mut handles = [vk::Pipeline::null(); 4];
    let mut handle_count = 0usize;
    if let Some(vi_lib) = &result.libraries[0] {
        handles[handle_count] = *vi_lib.pipeline;
        handle_count += 1;
    }
    handles[handle_count] = *pre_raster_lib.pipeline;
    handle_count += 1;
    handles[handle_count] = *fragment_lib.pipeline;
    handle_count += 1;
    handles[handle_count] = *output_lib.pipeline;
    handle_count += 1;

    let mut link_ci =
        vk::PipelineLibraryCreateInfoKHR::default().libraries(&handles[..handle_count]);
    let link_begin = Instant::now();
    result.pipeline = create(
        &vk::GraphicsPipelineCreateInfo::default()
            .push_next(&mut link_ci)
            .flags(whole.flags)
            .layout(whole.layout)
            .render_pass(whole.render_pass)
            .subpass(whole.subpass),
    )?;
    if let Some(library_cache) = library_cache {
        library_cache.record_link(link_begin.elapsed());
    }
    Ok(result)
}
