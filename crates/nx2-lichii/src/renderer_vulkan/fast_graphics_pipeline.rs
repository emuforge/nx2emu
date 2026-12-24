//! `video_core/renderer_vulkan/fast_graphics_pipeline` (.h) of Lichii.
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
    /// Vertex-input and fragment-output interface libraries (cheap, per-pipeline).
    pub interface_libraries: [vkw::Pipeline; 2],
    /// Cached pre-rasterization and fragment shader libraries (shared across pipelines).
    pub shader_libraries: [Option<Arc<GplLibrary>>; 2],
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

/// The structure of a chain as what its type says that it is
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
/// What `whole` and `raster` point to is alive, with a vertex shader as the first stage.
unsafe fn make_pre_raster_library_key(
    whole: &vk::GraphicsPipelineCreateInfo<'_>,
    raster: &vk::PipelineRasterizationStateCreateInfo<'_>,
    vs_spirv_hash: [u64; 2],
) -> Vec<u8> {
    let mut writer = GplKeyWriter::default();
    // SAFETY: for the whole function, the caller promises live pointers, and a structure is read as what its type says.
    unsafe {
        add_common(&mut writer, GplPart::PreRasterization, whole);
        hash_stage_create_info(&mut writer, &*whole.p_stages, vs_spirv_hash);
        if let Some(viewport) = whole.p_viewport_state.as_ref() {
            writer.add(viewport.viewport_count);
            writer.add(viewport.scissor_count);
            for_each_next(viewport.p_next, |next| {
                writer.add(next.s_type.as_raw());
                if next.s_type
                    == vk::StructureType::PIPELINE_VIEWPORT_SWIZZLE_STATE_CREATE_INFO_NV
                {
                    let swizzles =
                        cast::<vk::PipelineViewportSwizzleStateCreateInfoNV<'_>>(next);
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
/// What `whole` points to is alive, with a fragment shader as the second stage.
unsafe fn make_fragment_library_key(
    whole: &vk::GraphicsPipelineCreateInfo<'_>,
    multisample: &vk::PipelineMultisampleStateCreateInfo<'_>,
    depth: &vk::PipelineDepthStencilStateCreateInfo<'_>,
    fs_spirv_hash: [u64; 2],
) -> Vec<u8> {
    let mut writer = GplKeyWriter::default();
    // SAFETY: the caller promises live pointers and two stages.
    unsafe {
        add_common(&mut writer, GplPart::Fragment, whole);
        hash_stage_create_info(&mut writer, &*whole.p_stages.add(1), fs_spirv_hash);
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

/// The pointers of a pipeline's infos, for the worker that builds its fragment library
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
/// What `whole` points to is alive. It has a vertex and a fragment shader, in this order, and all states but tessellation.
pub unsafe fn build_fast_linked_graphics_pipeline(
    device: &vkw::Device,
    cache: vk::PipelineCache,
    whole: &vk::GraphicsPipelineCreateInfo<'_>,
    fragment_workers: &ThreadWorker,
    library_cache: Option<&GraphicsPipelineLibraryCache>,
    stage_spirv_hashes: [[u64; 2]; 2],
    stage_shader_names: [u64; 2],
) -> VkResult<FastLinkedGraphicsPipeline> {
    let mut result = FastLinkedGraphicsPipeline::default();
    let create = |ci: &vk::GraphicsPipelineCreateInfo<'_>| {
        let pipeline = device.create_graphics_pipeline(ci, cache)?;
        if pipeline.is_null() {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        Ok(pipeline)
    };

    // Normalize static values of dynamic states so pipelines differing only in dynamic state
    // share the same cached shader libraries.
    // SAFETY: the caller promises that these are alive.
    let (states, mut rasterization, mut multisample, mut depth_stencil) = unsafe {
        (
            dynamic_states(whole),
            *whole.p_rasterization_state,
            *whole.p_multisample_state,
            *whole.p_depth_stencil_state,
        )
    };
    let has_dynamic_state = |state| states.contains(&state);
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
    if has_dynamic_state(vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT) {
        rasterization.depth_clamp_enable = vk::FALSE;
    }
    if has_dynamic_state(vk::DynamicState::ALPHA_TO_COVERAGE_ENABLE_EXT) {
        multisample.alpha_to_coverage_enable = vk::FALSE;
    }
    if has_dynamic_state(vk::DynamicState::ALPHA_TO_ONE_ENABLE_EXT) {
        multisample.alpha_to_one_enable = vk::FALSE;
    }
    if has_dynamic_state(vk::DynamicState::DEPTH_BOUNDS) {
        depth_stencil.min_depth_bounds = 0.0;
        depth_stencil.max_depth_bounds = 0.0;
    }

    let build_library = |subset: vk::GraphicsPipelineLibraryFlagsEXT| {
        let vertex_input =
            subset == vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE;
        let pre_raster =
            subset == vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS;
        let fragment = subset == vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER;
        let output = subset == vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE;
        let library_ci = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(subset);
        let mut ci = vk::GraphicsPipelineCreateInfo::default()
            .flags(whole.flags | vk::PipelineCreateFlags::LIBRARY_KHR);
        ci.p_next = (&raw const library_ci).cast();
        if pre_raster || fragment {
            ci.stage_count = 1;
            ci.p_stages = if pre_raster {
                whole.p_stages
            } else {
                // SAFETY: the pipeline has both stages.
                unsafe { whole.p_stages.add(1) }
            };
            ci.layout = whole.layout;
        }
        if vertex_input {
            ci.p_vertex_input_state = whole.p_vertex_input_state;
            ci.p_input_assembly_state = whole.p_input_assembly_state;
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
            ci.p_color_blend_state = whole.p_color_blend_state;
        }
        ci.p_dynamic_state = whole.p_dynamic_state;
        create(&ci)
    };

    let get_library = |part: GplPart| -> VkResult<Option<Arc<GplLibrary>>> {
        let build = || {
            build_library(match part {
                GplPart::PreRasterization => {
                    vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS
                }
                GplPart::Fragment => vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER,
            })
            .map(|pipeline| GplLibrary { pipeline })
        };
        let Some(library_cache) = library_cache else {
            return build().map(|library| Some(Arc::new(library)));
        };
        // SAFETY: the caller promises live pointers and both stages.
        let key = unsafe {
            match part {
                GplPart::PreRasterization => {
                    make_pre_raster_library_key(whole, &rasterization, stage_spirv_hashes[0])
                }
                GplPart::Fragment => make_fragment_library_key(
                    whole,
                    &multisample,
                    &depth_stencil,
                    stage_spirv_hashes[1],
                ),
            }
        };
        Ok(library_cache.get_or_create(part, key, build, stage_shader_names[part as usize]))
    };

    result.interface_libraries[0] =
        build_library(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE)?;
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
    result.shader_libraries[0] = get_library(GplPart::PreRasterization)?;
    result.shader_libraries[1] = match fragment.get() {
        Some(library) => library?,
        None => get_library(GplPart::Fragment)?,
    };
    let [Some(pre_raster_library), Some(fragment_library)] = &result.shader_libraries else {
        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
    };
    result.interface_libraries[1] =
        build_library(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE)?;

    let handles = [
        *result.interface_libraries[0],
        *pre_raster_library.pipeline,
        *fragment_library.pipeline,
        *result.interface_libraries[1],
    ];
    let mut link_ci = vk::PipelineLibraryCreateInfoKHR::default().libraries(&handles);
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
