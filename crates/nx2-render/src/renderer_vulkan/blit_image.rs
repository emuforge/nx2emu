// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

//! `video_core/renderer_vulkan/blit_image` (.h and.cpp) (upstream reference).
//!
//! The scheduler and the state tracker, which C++ stores references to, are arguments. A recorded command commits its
//! descriptor set when the scheduler's worker runs it, so the allocators are shared with the commands.
//!
//! Left out: the temporal upscaler, `TemporalUpscale` (blit_image.cpp:853), `TemporalSharpen` (897),
//! `FindOrEmplaceTemporalUpscalePipeline` (1539) and `FindOrEmplaceTemporalSharpenPipeline` (1593), with their set layout,
//! descriptor allocator, pipeline layouts and shaders.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;

use crate::common::settings;
use crate::fermi_2d;
use crate::host_shaders::*;
use crate::renderer_vulkan::maxwell_to_vk;
use crate::renderer_vulkan::vk_descriptor_pool::{
    DescriptorAllocator, DescriptorBankInfo, DescriptorPool,
};
use crate::renderer_vulkan::vk_render_pass_cache::{RenderPassCache, RenderPassKey};
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_shader_util::build_shader;
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::renderer_vulkan::vk_texture_cache::{Framebuffer, ImageView};
use crate::shader_environment::shader_info::TextureType;
use crate::surface::{
    PixelFormat, SurfaceType, get_format_type, is_pixel_format_integer,
    is_pixel_format_signed_integer,
};
use crate::texture_cache::image_view_base::ImageViewFlagBits;
use crate::texture_cache::samples_helper::samples_log2;
use crate::texture_cache::types::{Extent3D, ImageCopy, NUM_RT, Region2D};
use crate::vulkan_common::vulkan_device::{Device, FormatType};
use crate::vulkan_common::vulkan_wrapper::{
    self as vkw, PIPELINE_STAGE_GRAPHICS_COMPUTE, PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
    log_error, log_warning,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlitImagePipelineKey {
    pub renderpass: vk::RenderPass,
    pub operation: fermi_2d::Operation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClearColorPipelineKey {
    pub renderpass: vk::RenderPass,
    pub color_slot: u32,
    pub num_slots: u32,
    pub samples: vk::SampleCountFlags,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlitDepthStencilPipelineKey {
    pub renderpass: vk::RenderPass,
    pub depth_clear: bool,
    pub stencil_mask: u8,
    pub stencil_compare_mask: u32,
    pub stencil_ref: u32,
    pub samples: vk::SampleCountFlags,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MSAACopyFormatClass {
    Float,
    SignedInteger,
    UnsignedInteger,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MSAACopyPipelineKey {
    pub renderpass: vk::RenderPass,
    pub samples: vk::SampleCountFlags,
    pub msaa_to_non_msaa: bool,
    pub format_class: MSAACopyFormatClass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlitMSAAPipelineKey {
    pub renderpass: vk::RenderPass,
    pub samples: vk::SampleCountFlags,
}

#[derive(Clone, Copy)]
struct MSAACopyAspectInfo {
    src_view_aspect: vk::ImageAspectFlags,
    attachment_aspect: vk::ImageAspectFlags,
    barrier_aspect: vk::ImageAspectFlags,
    pre_src_access: vk::AccessFlags,
    pre_src_dst_access: vk::AccessFlags,
    pre_dst_dst_access: vk::AccessFlags,
    pre_src_stages: vk::PipelineStageFlags,
    pre_dst_stages: vk::PipelineStageFlags,
    post_src_access: vk::AccessFlags,
    post_dst_access: vk::AccessFlags,
    post_src_stages: vk::PipelineStageFlags,
    post_dst_stages: vk::PipelineStageFlags,
}

fn aspect_mask_from_format(format: PixelFormat) -> vk::ImageAspectFlags {
    match get_format_type(format) {
        SurfaceType::ColorTexture => vk::ImageAspectFlags::COLOR,
        SurfaceType::Depth => vk::ImageAspectFlags::DEPTH,
        SurfaceType::Stencil => vk::ImageAspectFlags::STENCIL,
        SurfaceType::DepthStencil => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

fn subresource_range_from_view(image_view: &ImageView) -> vk::ImageSubresourceRange {
    let mut range = image_view.range;
    if (image_view.flags & ImageViewFlagBits::Slice).any() {
        range.base.layer = 0;
        range.extent.layers = 1;
    }
    vk::ImageSubresourceRange {
        aspect_mask: aspect_mask_from_format(image_view.format),
        base_mip_level: range.base.level as u32,
        level_count: range.extent.levels as u32,
        base_array_layer: range.base.layer as u32,
        layer_count: range.extent.layers as u32,
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct PushConstants {
    tex_scale: [f32; 2],
    tex_offset: [f32; 2],
}

#[derive(Clone, Copy)]
#[repr(C)]
struct MSAACopyPushConstants {
    dst_offset: [i32; 2],
    src_offset: [i32; 2],
    scale: [i32; 2],
}

fn texture_descriptor_set_layout_binding(binding: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding {
        binding,
        descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        descriptor_count: 1,
        stage_flags: vk::ShaderStageFlags::FRAGMENT,
        ..Default::default()
    }
}

fn texture_descriptor_bank_info(num_textures: u32) -> DescriptorBankInfo {
    DescriptorBankInfo { textures: num_textures, score: 2, ..Default::default() }
}

fn push_constant_range<T>(stage_flags: vk::ShaderStageFlags) -> [vk::PushConstantRange; 1] {
    [vk::PushConstantRange { stage_flags, offset: 0, size: size_of::<T>() as u32 }]
}

fn get_pipeline_input_assembly_state_create_info(
    device: &Device,
) -> vk::PipelineInputAssemblyStateCreateInfo<'static> {
    vk::PipelineInputAssemblyStateCreateInfo {
        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
        primitive_restart_enable: vk::Bool32::from(device.is_molten_vk()),
        ..Default::default()
    }
}

/// `PIPELINE_VIEWPORT_STATE_CREATE_INFO`
fn pipeline_viewport_state_create_info() -> vk::PipelineViewportStateCreateInfo<'static> {
    vk::PipelineViewportStateCreateInfo {
        viewport_count: 1,
        scissor_count: 1,
        ..Default::default()
    }
}

/// `PIPELINE_RASTERIZATION_STATE_CREATE_INFO`
fn pipeline_rasterization_state_create_info() -> vk::PipelineRasterizationStateCreateInfo<'static> {
    vk::PipelineRasterizationStateCreateInfo {
        depth_clamp_enable: vk::FALSE,
        rasterizer_discard_enable: vk::FALSE,
        polygon_mode: vk::PolygonMode::FILL,
        cull_mode: vk::CullModeFlags::BACK,
        front_face: vk::FrontFace::CLOCKWISE,
        depth_bias_enable: vk::FALSE,
        depth_bias_constant_factor: 0.0,
        depth_bias_clamp: 0.0,
        depth_bias_slope_factor: 0.0,
        line_width: 1.0,
        ..Default::default()
    }
}

/// `PIPELINE_MULTISAMPLE_STATE_CREATE_INFO`, and the ones with other samples.
fn multisample_state_create_info(
    rasterization_samples: vk::SampleCountFlags,
    sample_shading: bool,
) -> vk::PipelineMultisampleStateCreateInfo<'static> {
    vk::PipelineMultisampleStateCreateInfo {
        rasterization_samples,
        sample_shading_enable: vk::Bool32::from(sample_shading),
        min_sample_shading: if sample_shading { 1.0 } else { 0.0 },
        alpha_to_coverage_enable: vk::FALSE,
        alpha_to_one_enable: vk::FALSE,
        ..Default::default()
    }
}

/// `PIPELINE_MULTISAMPLE_STATE_CREATE_INFO`
fn pipeline_multisample_state_create_info() -> vk::PipelineMultisampleStateCreateInfo<'static> {
    multisample_state_create_info(vk::SampleCountFlags::TYPE_1, false)
}

const DYNAMIC_STATES: [vk::DynamicState; 3] =
    [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR, vk::DynamicState::BLEND_CONSTANTS];

/// `PIPELINE_COLOR_BLEND_STATE_EMPTY_CREATE_INFO`, and with attachments `PIPELINE_COLOR_BLEND_STATE_GENERIC_CREATE_INFO`.
fn color_blend_state_create_info(
    attachments: &[vk::PipelineColorBlendAttachmentState],
) -> vk::PipelineColorBlendStateCreateInfo<'_> {
    vk::PipelineColorBlendStateCreateInfo {
        logic_op_enable: vk::FALSE,
        logic_op: vk::LogicOp::CLEAR,
        blend_constants: [0.0; 4],
        ..Default::default()
    }
    .attachments(attachments)
}

const PIPELINE_COLOR_BLEND_ATTACHMENT_STATE: vk::PipelineColorBlendAttachmentState =
    vk::PipelineColorBlendAttachmentState {
        blend_enable: vk::FALSE,
        src_color_blend_factor: vk::BlendFactor::ZERO,
        dst_color_blend_factor: vk::BlendFactor::ZERO,
        color_blend_op: vk::BlendOp::ADD,
        src_alpha_blend_factor: vk::BlendFactor::ZERO,
        dst_alpha_blend_factor: vk::BlendFactor::ZERO,
        alpha_blend_op: vk::BlendOp::ADD,
        color_write_mask: vk::ColorComponentFlags::RGBA,
    };

/// `PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO`
fn pipeline_depth_stencil_state_create_info() -> vk::PipelineDepthStencilStateCreateInfo<'static> {
    let stencil = vk::StencilOpState {
        fail_op: vk::StencilOp::REPLACE,
        pass_op: vk::StencilOp::REPLACE,
        depth_fail_op: vk::StencilOp::KEEP,
        compare_op: vk::CompareOp::ALWAYS,
        compare_mask: 0x0,
        write_mask: 0xffff_ffff,
        reference: 0x00,
    };
    vk::PipelineDepthStencilStateCreateInfo {
        depth_test_enable: vk::TRUE,
        depth_write_enable: vk::TRUE,
        depth_compare_op: vk::CompareOp::ALWAYS,
        depth_bounds_test_enable: vk::FALSE,
        stencil_test_enable: vk::TRUE,
        front: stencil,
        back: stencil,
        min_depth_bounds: 0.0,
        max_depth_bounds: 0.0,
        ..Default::default()
    }
}

/// `PIPELINE_NO_DEPTH_STENCIL_STATE_CREATE_INFO`
fn pipeline_no_depth_stencil_state_create_info() -> vk::PipelineDepthStencilStateCreateInfo<'static>
{
    vk::PipelineDepthStencilStateCreateInfo {
        depth_test_enable: vk::FALSE,
        depth_write_enable: vk::FALSE,
        depth_compare_op: vk::CompareOp::ALWAYS,
        depth_bounds_test_enable: vk::FALSE,
        stencil_test_enable: vk::FALSE,
        ..Default::default()
    }
}

/// `PIPELINE_DEPTH_ONLY_STATE_CREATE_INFO`
fn pipeline_depth_only_state_create_info() -> vk::PipelineDepthStencilStateCreateInfo<'static> {
    vk::PipelineDepthStencilStateCreateInfo {
        depth_test_enable: vk::TRUE,
        depth_write_enable: vk::TRUE,
        depth_compare_op: vk::CompareOp::ALWAYS,
        depth_bounds_test_enable: vk::FALSE,
        stencil_test_enable: vk::FALSE,
        ..Default::default()
    }
}

fn sampler_create_info(filter: vk::Filter) -> vk::SamplerCreateInfo<'static> {
    vk::SamplerCreateInfo {
        mag_filter: filter,
        min_filter: filter,
        mipmap_mode: vk::SamplerMipmapMode::NEAREST,
        address_mode_u: vk::SamplerAddressMode::CLAMP_TO_BORDER,
        address_mode_v: vk::SamplerAddressMode::CLAMP_TO_BORDER,
        address_mode_w: vk::SamplerAddressMode::CLAMP_TO_BORDER,
        mip_lod_bias: 0.0,
        anisotropy_enable: vk::FALSE,
        max_anisotropy: 0.0,
        compare_enable: vk::FALSE,
        compare_op: vk::CompareOp::NEVER,
        min_lod: 0.0,
        max_lod: 0.0,
        border_color: vk::BorderColor::FLOAT_OPAQUE_WHITE,
        unnormalized_coordinates: vk::TRUE,
        ..Default::default()
    }
}

fn pipeline_layout_create_info<'a>(
    set_layouts: &'a [vk::DescriptorSetLayout],
    push_constants: &'a [vk::PushConstantRange],
) -> vk::PipelineLayoutCreateInfo<'a> {
    vk::PipelineLayoutCreateInfo::default()
        .set_layouts(set_layouts)
        .push_constant_ranges(push_constants)
}

fn pipeline_shader_stage_create_info(
    stage: vk::ShaderStageFlags,
    shader: vk::ShaderModule,
) -> vk::PipelineShaderStageCreateInfo<'static> {
    vk::PipelineShaderStageCreateInfo::default().stage(stage).module(shader).name(c"main")
}

fn make_stages(
    vertex_shader: vk::ShaderModule,
    fragment_shader: vk::ShaderModule,
) -> [vk::PipelineShaderStageCreateInfo<'static>; 2] {
    [
        pipeline_shader_stage_create_info(vk::ShaderStageFlags::VERTEX, vertex_shader),
        pipeline_shader_stage_create_info(vk::ShaderStageFlags::FRAGMENT, fragment_shader),
    ]
}

fn update_one_texture_descriptor_set(
    device: &Device,
    descriptor_set: vk::DescriptorSet,
    sampler: vk::Sampler,
    image_view: vk::ImageView,
    image_layout: vk::ImageLayout,
) {
    let image_info = [vk::DescriptorImageInfo { sampler, image_view, image_layout }];
    let write_descriptor_set = vk::WriteDescriptorSet::default()
        .dst_set(descriptor_set)
        .dst_binding(0)
        .dst_array_element(0)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .image_info(&image_info);
    device.get_logical().update_descriptor_sets(&[write_descriptor_set], &[]);
}

fn update_two_textures_descriptor_set(
    device: &Device,
    descriptor_set: vk::DescriptorSet,
    sampler: vk::Sampler,
    image_view_0: vk::ImageView,
    image_view_1: vk::ImageView,
) {
    let image_info_0 = [vk::DescriptorImageInfo {
        sampler,
        image_view: image_view_0,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let image_info_1 = [vk::DescriptorImageInfo {
        sampler,
        image_view: image_view_1,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let write_descriptor_sets = [
        vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(0)
            .dst_array_element(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&image_info_0),
        vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(1)
            .dst_array_element(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&image_info_1),
    ];
    device.get_logical().update_descriptor_sets(&write_descriptor_sets, &[]);
}

fn bind_blit_state(cmdbuf: vkw::CommandBuffer, dst_region: &Region2D) {
    let offset = vk::Offset2D {
        x: dst_region.start.x.min(dst_region.end.x),
        y: dst_region.start.y.min(dst_region.end.y),
    };
    let extent = vk::Extent2D {
        width: (dst_region.end.x - dst_region.start.x).unsigned_abs(),
        height: (dst_region.end.y - dst_region.start.y).unsigned_abs(),
    };
    let viewport = vk::Viewport {
        x: offset.x as f32,
        y: offset.y as f32,
        width: extent.width as f32,
        height: extent.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    // TODO: Support scissored blits
    let scissor = vk::Rect2D { offset, extent };
    cmdbuf.set_viewport(0, &[viewport]);
    cmdbuf.set_scissor(0, &[scissor]);
}

/// `BindBlitState(cmdbuf, layout, dst_region, src_region, src_size)`
fn bind_blit_state_layout(
    cmdbuf: vkw::CommandBuffer,
    layout: vk::PipelineLayout,
    dst_region: &Region2D,
    src_region: &Region2D,
    src_size: &Extent3D,
) {
    bind_blit_state(cmdbuf, dst_region);
    let scale_x = (src_region.end.x - src_region.start.x) as f32 / src_size.width as f32;
    let scale_y = (src_region.end.y - src_region.start.y) as f32 / src_size.height as f32;
    let push_constants = PushConstants {
        tex_scale: [scale_x, scale_y],
        tex_offset: [
            src_region.start.x as f32 / src_size.width as f32,
            src_region.start.y as f32 / src_size.height as f32,
        ],
    };
    cmdbuf.push_constants(layout, vk::ShaderStageFlags::VERTEX, &push_constants);
}

fn get_conversion_extent(src_image_view: &ImageView) -> vk::Extent2D {
    let resolution = &settings::values.resolution_info;
    let is_rescaled = src_image_view.is_rescaled();
    let width = src_image_view.size.width;
    let height = src_image_view.size.height;
    vk::Extent2D {
        width: if is_rescaled { resolution.scale_up(width) } else { width },
        height: if is_rescaled { resolution.scale_up(height) } else { height },
    }
}

fn image_memory_barrier(
    src_access_mask: vk::AccessFlags,
    dst_access_mask: vk::AccessFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    image: vk::Image,
    subresource_range: vk::ImageSubresourceRange,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier {
        src_access_mask,
        dst_access_mask,
        old_layout,
        new_layout,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        image,
        subresource_range,
        ..Default::default()
    }
}

fn transition_image_layout(
    cmdbuf: vkw::CommandBuffer,
    image: vk::Image,
    target_layout: vk::ImageLayout,
    source_layout: vk::ImageLayout,
) {
    let flags = vk::AccessFlags::COLOR_ATTACHMENT_READ
        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
        | vk::AccessFlags::SHADER_READ;
    let barrier = image_memory_barrier(
        flags,
        flags,
        source_layout,
        target_layout,
        image,
        vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        },
    );
    cmdbuf.pipeline_barrier_image(
        PIPELINE_STAGE_GRAPHICS_COMPUTE,
        PIPELINE_STAGE_GRAPHICS_COMPUTE,
        vk::DependencyFlags::empty(),
        &barrier,
    );
}

fn record_shader_read_barrier(scheduler: &mut Scheduler, image_view: &ImageView) {
    let image = image_view.image_handle();
    let subresource_range = subresource_range_from_view(image_view);
    scheduler.request_outside_render_pass_operation_context();
    scheduler.record(move |cmdbuf| {
        let barrier = image_memory_barrier(
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            image,
            subresource_range,
        );
        cmdbuf.pipeline_barrier_image(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::TRANSFER
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &barrier,
        );
    });
}

/// The subpass lists colour attachments by guest slot, up to the last bound one.
fn num_color_slots(framebuffer: &Framebuffer) -> u32 {
    let mut num_slots = 0;
    for slot in 0..NUM_RT {
        if framebuffer.color_attachment(slot).is_some() {
            num_slots = slot as u32 + 1;
        }
    }
    num_slots
}

const fn sample_count_flag(num_samples: u32) -> vk::SampleCountFlags {
    match num_samples {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

fn format_class(format: PixelFormat) -> MSAACopyFormatClass {
    if !is_pixel_format_integer(format) {
        return MSAACopyFormatClass::Float;
    }
    if is_pixel_format_signed_integer(format) {
        return MSAACopyFormatClass::SignedInteger;
    }
    MSAACopyFormatClass::UnsignedInteger
}

fn make_msaa_copy_view(
    device: &vkw::Device,
    image: vk::Image,
    format: vk::Format,
    base_level: u32,
    base_layer: u32,
    aspect_mask: vk::ImageAspectFlags,
) -> vkw::ImageView {
    device
        .create_image_view(&vk::ImageViewCreateInfo {
            image,
            view_type: vk::ImageViewType::TYPE_2D,
            format,
            components: vk::ComponentMapping::default(), // identity
            subresource_range: vk::ImageSubresourceRange {
                aspect_mask,
                base_mip_level: base_level,
                level_count: 1,
                base_array_layer: base_layer,
                layer_count: 1,
            },
            ..Default::default()
        })
        .expect("vkCreateImageView")
}

fn begin_render_pass(
    cmdbuf: vkw::CommandBuffer,
    render_pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    render_area: vk::Rect2D,
) {
    let renderpass_bi =
        vk::RenderPassBeginInfo { render_pass, framebuffer, render_area, ..Default::default() };
    cmdbuf.begin_render_pass(&renderpass_bi, vk::SubpassContents::INLINE);
}

/// What differs between the graphics pipelines of this file. In C++ each function has the whole create info.
struct PipelineParts<'a> {
    stages: [vk::PipelineShaderStageCreateInfo<'static>; 2],
    multisample: vk::PipelineMultisampleStateCreateInfo<'static>,
    depth_stencil: Option<vk::PipelineDepthStencilStateCreateInfo<'static>>,
    /// The attachments of the colour blend state
    color_blend: &'a [vk::PipelineColorBlendAttachmentState],
    layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    cache: vk::PipelineCache,
}

fn create_graphics_pipeline(device: &Device, parts: &PipelineParts<'_>) -> vkw::Pipeline {
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly_ci = get_pipeline_input_assembly_state_create_info(device);
    let viewport = pipeline_viewport_state_create_info();
    let rasterization = pipeline_rasterization_state_create_info();
    let color_blend = color_blend_state_create_info(parts.color_blend);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&DYNAMIC_STATES);
    let mut ci = vk::GraphicsPipelineCreateInfo::default()
        .stages(&parts.stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly_ci)
        .viewport_state(&viewport)
        .rasterization_state(&rasterization)
        .multisample_state(&parts.multisample)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic)
        .layout(parts.layout)
        .render_pass(parts.render_pass)
        .subpass(0)
        .base_pipeline_handle(vk::Pipeline::null())
        .base_pipeline_index(0);
    if let Some(depth_stencil) = &parts.depth_stencil {
        ci = ci.depth_stencil_state(depth_stencil);
    }
    device
        .get_logical()
        .create_graphics_pipeline(&ci, parts.cache)
        .expect("vkCreateGraphicsPipelines")
}

/// The pipeline that is beside `key`.
fn find<Key: PartialEq>(
    keys: &[Key],
    pipelines: &[vkw::Pipeline],
    key: &Key,
) -> Option<vk::Pipeline> {
    keys.iter().position(|it| it == key).map(|index| *pipelines[index])
}

struct MSAACopyResources {
    tick: u64,
    // The framebuffer goes before the view that it is made from.
    framebuffer: vkw::Framebuffer,
    src_view: vkw::ImageView,
    dst_view: vkw::ImageView,
}

/// What a recorded command uses of the helper (`this` in C++).
#[derive(Clone)]
struct Descriptors {
    device: Arc<Device>,
    one_texture_descriptor_allocator: Arc<Mutex<DescriptorAllocator>>,
    two_textures_descriptor_allocator: Arc<Mutex<DescriptorAllocator>>,
}

impl Descriptors {
    fn commit_one_texture(&self) -> vk::DescriptorSet {
        self.one_texture_descriptor_allocator
            .lock()
            .expect("one_texture_descriptor_allocator")
            .commit()
    }

    fn commit_two_textures(&self) -> vk::DescriptorSet {
        self.two_textures_descriptor_allocator
            .lock()
            .expect("two_textures_descriptor_allocator")
            .commit()
    }
}

/// The fields are dropped in this order: pipelines before the modules and layouts that they are made from.
pub struct BlitImageHelper {
    device: Arc<Device>,
    descriptors: Descriptors,

    blit_color_keys: Vec<BlitImagePipelineKey>,
    blit_color_pipelines: Vec<vkw::Pipeline>,
    blit_depth_stencil_keys: Vec<BlitImagePipelineKey>,
    blit_depth_stencil_pipelines: Vec<vkw::Pipeline>,
    clear_color_keys: Vec<ClearColorPipelineKey>,
    clear_color_pipelines: Vec<vkw::Pipeline>,
    clear_stencil_keys: Vec<BlitDepthStencilPipelineKey>,
    clear_stencil_pipelines: Vec<vkw::Pipeline>,
    msaa_copy_keys: Vec<MSAACopyPipelineKey>,
    msaa_copy_pipelines: Vec<vkw::Pipeline>,
    msaa_copy_depth_keys: Vec<MSAACopyPipelineKey>,
    msaa_copy_depth_pipelines: Vec<vkw::Pipeline>,
    msaa_copy_depth_stencil_keys: Vec<MSAACopyPipelineKey>,
    msaa_copy_depth_stencil_pipelines: Vec<vkw::Pipeline>,
    blit_msaa_color_keys: Vec<BlitMSAAPipelineKey>,
    blit_msaa_color_pipelines: Vec<vkw::Pipeline>,
    blit_depth_keys: Vec<vk::RenderPass>,
    blit_depth_pipelines: Vec<vkw::Pipeline>,
    blit_msaa_depth_keys: Vec<BlitMSAAPipelineKey>,
    blit_msaa_depth_pipelines: Vec<vkw::Pipeline>,
    blit_msaa_depth_stencil_keys: Vec<BlitMSAAPipelineKey>,
    blit_msaa_depth_stencil_pipelines: Vec<vkw::Pipeline>,
    resolve_depth_keys: Vec<vk::RenderPass>,
    resolve_depth_pipelines: Vec<vkw::Pipeline>,
    resolve_depth_stencil_keys: Vec<vk::RenderPass>,
    resolve_depth_stencil_pipelines: Vec<vkw::Pipeline>,
    msaa_copy_resources: VecDeque<MSAACopyResources>,
    convert_d32_to_r32_pipeline: vkw::Pipeline,
    convert_r32_to_d32_pipeline: vkw::Pipeline,
    convert_d16_to_r16_pipeline: vkw::Pipeline,
    convert_r16_to_d16_pipeline: vkw::Pipeline,
    convert_abgr8_to_d24s8_pipeline: vkw::Pipeline,
    convert_abgr8_to_x8d24_pipeline: vkw::Pipeline,
    convert_x8d24_to_abgr8_pipeline: vkw::Pipeline,
    convert_abgr8_to_d32f_pipeline: vkw::Pipeline,
    convert_d32f_to_abgr8_pipeline: vkw::Pipeline,
    convert_d24s8_to_abgr8_pipeline: vkw::Pipeline,
    convert_s8d24_to_abgr8_pipeline: vkw::Pipeline,

    linear_sampler: vkw::Sampler,
    nearest_sampler: vkw::Sampler,

    full_screen_vert: vkw::ShaderModule,
    blit_color_to_color_frag: vkw::ShaderModule,
    blit_color_srgb_to_linear_frag: vkw::ShaderModule,
    blit_color_msaa_frag: vkw::ShaderModule,
    blit_depth_stencil_frag: vkw::ShaderModule,
    blit_depth_frag: vkw::ShaderModule,
    blit_depth_msaa_frag: vkw::ShaderModule,
    blit_depth_stencil_msaa_frag: vkw::ShaderModule,
    clear_color_vert: vkw::ShaderModule,
    clear_color_frag: vkw::ShaderModule,
    clear_stencil_frag: vkw::ShaderModule,
    convert_depth_to_float_frag: vkw::ShaderModule,
    convert_float_to_depth_frag: vkw::ShaderModule,
    convert_abgr8_to_d24s8_frag: vkw::ShaderModule,
    convert_abgr8_to_x8d24_frag: vkw::ShaderModule,
    convert_x8d24_to_abgr8_frag: vkw::ShaderModule,
    convert_abgr8_to_d32f_frag: vkw::ShaderModule,
    convert_d32f_to_abgr8_frag: vkw::ShaderModule,
    convert_d24s8_to_abgr8_frag: vkw::ShaderModule,
    convert_s8d24_to_abgr8_frag: vkw::ShaderModule,
    convert_msaa_to_non_msaa_frag: vkw::ShaderModule,
    convert_msaa_to_non_msaa_sint_frag: vkw::ShaderModule,
    convert_msaa_to_non_msaa_uint_frag: vkw::ShaderModule,
    convert_msaa_to_non_msaa_depth_frag: vkw::ShaderModule,
    convert_msaa_to_non_msaa_depth_stencil_frag: vkw::ShaderModule,
    convert_non_msaa_to_msaa_frag: vkw::ShaderModule,
    convert_non_msaa_to_msaa_sint_frag: vkw::ShaderModule,
    convert_non_msaa_to_msaa_uint_frag: vkw::ShaderModule,
    convert_non_msaa_to_msaa_depth_frag: vkw::ShaderModule,
    convert_non_msaa_to_msaa_depth_stencil_frag: vkw::ShaderModule,

    one_texture_pipeline_layout: vkw::PipelineLayout,
    two_textures_pipeline_layout: vkw::PipelineLayout,
    clear_color_pipeline_layout: vkw::PipelineLayout,
    msaa_copy_pipeline_layout: vkw::PipelineLayout,
    msaa_copy_depth_stencil_pipeline_layout: vkw::PipelineLayout,
    one_texture_set_layout: vkw::DescriptorSetLayout,
    two_textures_set_layout: vkw::DescriptorSetLayout,
}

/// Calls a function that fills a pipeline field when it is empty (`vk::Pipeline&` in C++), and gives its handle.
macro_rules! filled {
    ($self:ident.$field:ident, $function:ident($($argument:expr),*)) => {{
        let mut pipeline = std::mem::take(&mut $self.$field);
        $self.$function(&mut pipeline, $($argument),*);
        $self.$field = pipeline;
        *$self.$field
    }};
}

impl BlitImageHelper {
    pub fn new(
        device: &Arc<Device>,
        scheduler: &mut Scheduler,
        _state_tracker: &mut StateTracker,
        descriptor_pool: &mut DescriptorPool,
    ) -> Self {
        let logical = device.get_logical();
        let one_binding = [texture_descriptor_set_layout_binding(0)];
        let two_bindings =
            [texture_descriptor_set_layout_binding(0), texture_descriptor_set_layout_binding(1)];
        let one_texture_set_layout = logical
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&one_binding),
            )
            .expect("vkCreateDescriptorSetLayout");
        let two_textures_set_layout = logical
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&two_bindings),
            )
            .expect("vkCreateDescriptorSetLayout");
        let one_texture_descriptor_allocator = descriptor_pool.allocator_bank_info(
            device,
            scheduler,
            *one_texture_set_layout,
            &texture_descriptor_bank_info(1),
        );
        let two_textures_descriptor_allocator = descriptor_pool.allocator_bank_info(
            device,
            scheduler,
            *two_textures_set_layout,
            &texture_descriptor_bank_info(2),
        );
        let create_layout = |set_layouts: &[vk::DescriptorSetLayout],
                             push_constants: &[vk::PushConstantRange]| {
            logical
                .create_pipeline_layout(&pipeline_layout_create_info(set_layouts, push_constants))
                .expect("vkCreatePipelineLayout")
        };
        let vertex_constants = push_constant_range::<PushConstants>(vk::ShaderStageFlags::VERTEX);
        let color_constants = push_constant_range::<[f32; 4]>(vk::ShaderStageFlags::FRAGMENT);
        let msaa_constants =
            push_constant_range::<MSAACopyPushConstants>(vk::ShaderStageFlags::FRAGMENT);
        let one_texture_pipeline_layout =
            create_layout(&[*one_texture_set_layout], &vertex_constants);
        let two_textures_pipeline_layout =
            create_layout(&[*two_textures_set_layout], &vertex_constants);
        let clear_color_pipeline_layout = create_layout(&[], &color_constants);
        let msaa_copy_pipeline_layout = create_layout(&[*one_texture_set_layout], &msaa_constants);
        let msaa_copy_depth_stencil_pipeline_layout =
            create_layout(&[*two_textures_set_layout], &msaa_constants);

        let build = |code: &[u32]| build_shader(device, code);
        let build_stencil_export = |code: &[u32]| {
            if device.is_ext_shader_stencil_export_supported() {
                build_shader(device, code)
            } else {
                vkw::ShaderModule::default()
            }
        };
        Self {
            device: Arc::clone(device),
            descriptors: Descriptors {
                device: Arc::clone(device),
                one_texture_descriptor_allocator: Arc::new(Mutex::new(
                    one_texture_descriptor_allocator,
                )),
                two_textures_descriptor_allocator: Arc::new(Mutex::new(
                    two_textures_descriptor_allocator,
                )),
            },
            blit_color_keys: Vec::new(),
            blit_color_pipelines: Vec::new(),
            blit_depth_stencil_keys: Vec::new(),
            blit_depth_stencil_pipelines: Vec::new(),
            clear_color_keys: Vec::new(),
            clear_color_pipelines: Vec::new(),
            clear_stencil_keys: Vec::new(),
            clear_stencil_pipelines: Vec::new(),
            msaa_copy_keys: Vec::new(),
            msaa_copy_pipelines: Vec::new(),
            msaa_copy_depth_keys: Vec::new(),
            msaa_copy_depth_pipelines: Vec::new(),
            msaa_copy_depth_stencil_keys: Vec::new(),
            msaa_copy_depth_stencil_pipelines: Vec::new(),
            blit_msaa_color_keys: Vec::new(),
            blit_msaa_color_pipelines: Vec::new(),
            blit_depth_keys: Vec::new(),
            blit_depth_pipelines: Vec::new(),
            blit_msaa_depth_keys: Vec::new(),
            blit_msaa_depth_pipelines: Vec::new(),
            blit_msaa_depth_stencil_keys: Vec::new(),
            blit_msaa_depth_stencil_pipelines: Vec::new(),
            resolve_depth_keys: Vec::new(),
            resolve_depth_pipelines: Vec::new(),
            resolve_depth_stencil_keys: Vec::new(),
            resolve_depth_stencil_pipelines: Vec::new(),
            msaa_copy_resources: VecDeque::new(),
            convert_d32_to_r32_pipeline: vkw::Pipeline::default(),
            convert_r32_to_d32_pipeline: vkw::Pipeline::default(),
            convert_d16_to_r16_pipeline: vkw::Pipeline::default(),
            convert_r16_to_d16_pipeline: vkw::Pipeline::default(),
            convert_abgr8_to_d24s8_pipeline: vkw::Pipeline::default(),
            convert_abgr8_to_x8d24_pipeline: vkw::Pipeline::default(),
            convert_x8d24_to_abgr8_pipeline: vkw::Pipeline::default(),
            convert_abgr8_to_d32f_pipeline: vkw::Pipeline::default(),
            convert_d32f_to_abgr8_pipeline: vkw::Pipeline::default(),
            convert_d24s8_to_abgr8_pipeline: vkw::Pipeline::default(),
            convert_s8d24_to_abgr8_pipeline: vkw::Pipeline::default(),
            linear_sampler: logical
                .create_sampler(&sampler_create_info(vk::Filter::LINEAR))
                .expect("vkCreateSampler"),
            nearest_sampler: logical
                .create_sampler(&sampler_create_info(vk::Filter::NEAREST))
                .expect("vkCreateSampler"),
            full_screen_vert: build(FULL_SCREEN_TRIANGLE_VERT_SPV),
            blit_color_to_color_frag: build(BLIT_COLOR_FLOAT_FRAG_SPV),
            blit_color_srgb_to_linear_frag: build(BLIT_COLOR_SRGB_TO_LINEAR_FRAG_SPV),
            blit_color_msaa_frag: build(BLIT_COLOR_MSAA_FRAG_SPV),
            blit_depth_stencil_frag: build_stencil_export(VULKAN_BLIT_DEPTH_STENCIL_FRAG_SPV),
            blit_depth_frag: build(BLIT_DEPTH_FRAG_SPV),
            blit_depth_msaa_frag: build(BLIT_DEPTH_MSAA_FRAG_SPV),
            blit_depth_stencil_msaa_frag: build_stencil_export(BLIT_DEPTH_STENCIL_MSAA_FRAG_SPV),
            clear_color_vert: build(VULKAN_COLOR_CLEAR_VERT_SPV),
            clear_color_frag: build(VULKAN_COLOR_CLEAR_FRAG_SPV),
            clear_stencil_frag: build(VULKAN_DEPTHSTENCIL_CLEAR_FRAG_SPV),
            convert_depth_to_float_frag: build(CONVERT_DEPTH_TO_FLOAT_FRAG_SPV),
            convert_float_to_depth_frag: build(CONVERT_FLOAT_TO_DEPTH_FRAG_SPV),
            convert_abgr8_to_d24s8_frag: build_stencil_export(CONVERT_ABGR8_TO_D24S8_FRAG_SPV),
            convert_abgr8_to_x8d24_frag: build(CONVERT_ABGR8_TO_X8D24_FRAG_SPV),
            convert_x8d24_to_abgr8_frag: build(CONVERT_X8D24_TO_ABGR8_FRAG_SPV),
            convert_abgr8_to_d32f_frag: build(CONVERT_ABGR8_TO_D32F_FRAG_SPV),
            convert_d32f_to_abgr8_frag: build(CONVERT_D32F_TO_ABGR8_FRAG_SPV),
            convert_d24s8_to_abgr8_frag: build(CONVERT_D24S8_TO_ABGR8_FRAG_SPV),
            convert_s8d24_to_abgr8_frag: build(CONVERT_S8D24_TO_ABGR8_FRAG_SPV),
            convert_msaa_to_non_msaa_frag: build(CONVERT_MSAA_TO_NON_MSAA_FRAG_SPV),
            convert_msaa_to_non_msaa_sint_frag: build(CONVERT_MSAA_TO_NON_MSAA_SINT_FRAG_SPV),
            convert_msaa_to_non_msaa_uint_frag: build(CONVERT_MSAA_TO_NON_MSAA_UINT_FRAG_SPV),
            convert_msaa_to_non_msaa_depth_frag: build(CONVERT_MSAA_TO_NON_MSAA_DEPTH_FRAG_SPV),
            convert_msaa_to_non_msaa_depth_stencil_frag: build_stencil_export(
                CONVERT_MSAA_TO_NON_MSAA_DEPTH_STENCIL_FRAG_SPV,
            ),
            convert_non_msaa_to_msaa_frag: build(CONVERT_NON_MSAA_TO_MSAA_FRAG_SPV),
            convert_non_msaa_to_msaa_sint_frag: build(CONVERT_NON_MSAA_TO_MSAA_SINT_FRAG_SPV),
            convert_non_msaa_to_msaa_uint_frag: build(CONVERT_NON_MSAA_TO_MSAA_UINT_FRAG_SPV),
            convert_non_msaa_to_msaa_depth_frag: build(CONVERT_NON_MSAA_TO_MSAA_DEPTH_FRAG_SPV),
            convert_non_msaa_to_msaa_depth_stencil_frag: build_stencil_export(
                CONVERT_NON_MSAA_TO_MSAA_DEPTH_STENCIL_FRAG_SPV,
            ),
            one_texture_pipeline_layout,
            two_textures_pipeline_layout,
            clear_color_pipeline_layout,
            msaa_copy_pipeline_layout,
            msaa_copy_depth_stencil_pipeline_layout,
            one_texture_set_layout,
            two_textures_set_layout,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn blit_color(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
        dst_region: &Region2D,
        src_region: &Region2D,
        filter: fermi_2d::Filter,
        operation: fermi_2d::Operation,
    ) {
        let is_linear = filter == fermi_2d::Filter::Bilinear;
        let key = BlitImagePipelineKey { renderpass: dst_framebuffer.render_pass(), operation };
        let sampler = if is_linear { *self.linear_sampler } else { *self.nearest_sampler };
        let pipeline = self.find_or_emplace_color_pipeline(&key);
        self.blit_impl(
            scheduler,
            state_tracker,
            dst_framebuffer,
            src_image_view,
            dst_region,
            src_region,
            pipeline,
            sampler,
            src_image_view.handle(TextureType::Color2D),
            vk::ImageView::null(),
            false,
        );
    }

    /// `BlitColor(dst_framebuffer, VkImageView, VkImage, VkSampler, dst_region, src_region, src_size)`
    #[allow(clippy::too_many_arguments)]
    pub fn blit_color_image(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: vk::ImageView,
        src_image: vk::Image,
        src_sampler: vk::Sampler,
        dst_region: &Region2D,
        src_region: &Region2D,
        src_size: &Extent3D,
    ) {
        let key = BlitImagePipelineKey {
            renderpass: dst_framebuffer.render_pass(),
            operation: fermi_2d::Operation::SrcCopy,
        };
        let layout = *self.one_texture_pipeline_layout;
        let pipeline = self.find_or_emplace_color_pipeline(&key);
        // Read the framebuffer now: the texture cache's framebuffer slots can move before the worker records this.
        let render_pass = dst_framebuffer.render_pass();
        let framebuffer = dst_framebuffer.handle();
        let render_area = dst_framebuffer.render_area();
        let descriptors = self.descriptors.clone();
        let (dst_region, src_region, src_size) = (*dst_region, *src_region, *src_size);
        scheduler.request_outside_render_pass_operation_context();
        scheduler.record(move |cmdbuf| {
            transition_image_layout(
                cmdbuf,
                src_image,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::GENERAL,
            );
            begin_render_pass(
                cmdbuf,
                render_pass,
                framebuffer,
                vk::Rect2D { offset: vk::Offset2D::default(), extent: render_area },
            );
            let descriptor_set = descriptors.commit_one_texture();
            // The source was just transitioned: describe it in that layout.
            update_one_texture_descriptor_set(
                &descriptors.device,
                descriptor_set,
                src_sampler,
                src_image_view,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            cmdbuf.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline);
            cmdbuf.bind_descriptor_sets(
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &[descriptor_set],
                &[],
            );
            bind_blit_state_layout(cmdbuf, layout, &dst_region, &src_region, &src_size);
            cmdbuf.draw(3, 1, 0, 0);
            cmdbuf.end_render_pass();
        });
        // The blit replaced the bound pipeline and its static state, the color write mask among it.
        scheduler.invalidate_state(state_tracker);
    }

    #[allow(clippy::too_many_arguments)]
    fn blit_impl(
        &self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
        dst_region: &Region2D,
        src_region: &Region2D,
        pipeline: vk::Pipeline,
        sampler: vk::Sampler,
        src_view: vk::ImageView,
        src_stencil_view: vk::ImageView,
        blit_stencil: bool,
    ) {
        let layout = if blit_stencil {
            *self.two_textures_pipeline_layout
        } else {
            *self.one_texture_pipeline_layout
        };
        let descriptors = self.descriptors.clone();
        let (dst_region, src_region) = (*dst_region, *src_region);

        record_shader_read_barrier(scheduler, src_image_view);
        scheduler.request_renderpass(state_tracker, dst_framebuffer);
        scheduler.record(move |cmdbuf| {
            let descriptor_set;
            if blit_stencil {
                descriptor_set = descriptors.commit_two_textures();
                update_two_textures_descriptor_set(
                    &descriptors.device,
                    descriptor_set,
                    sampler,
                    src_view,
                    src_stencil_view,
                );
            } else {
                descriptor_set = descriptors.commit_one_texture();
                update_one_texture_descriptor_set(
                    &descriptors.device,
                    descriptor_set,
                    sampler,
                    src_view,
                    vk::ImageLayout::GENERAL,
                );
            }
            cmdbuf.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline);
            cmdbuf.bind_descriptor_sets(
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &[descriptor_set],
                &[],
            );
            bind_blit_state_layout(
                cmdbuf,
                layout,
                &dst_region,
                &src_region,
                &Extent3D { width: 1, height: 1, depth: 1 },
            );
            cmdbuf.draw(3, 1, 0, 0);
        });
        scheduler.invalidate_state(state_tracker);
    }

    pub fn blit_color_msaa(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
        dst_region: &Region2D,
        src_region: &Region2D,
    ) {
        let key = BlitMSAAPipelineKey {
            renderpass: dst_framebuffer.render_pass(),
            samples: dst_framebuffer.samples(),
        };
        let pipeline = self.find_or_emplace_blit_color_msaa_pipeline(&key);
        self.blit_impl(
            scheduler,
            state_tracker,
            dst_framebuffer,
            src_image_view,
            dst_region,
            src_region,
            pipeline,
            *self.nearest_sampler,
            src_image_view.handle(TextureType::Color2D),
            vk::ImageView::null(),
            false,
        );
    }

    pub fn blit_depth_stencil_msaa(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
        dst_region: &Region2D,
        src_region: &Region2D,
    ) {
        let blit_stencil = dst_framebuffer.has_aspect_stencil_bit()
            && self.device.is_ext_shader_stencil_export_supported();
        let key = BlitMSAAPipelineKey {
            renderpass: dst_framebuffer.render_pass(),
            samples: dst_framebuffer.samples(),
        };
        let src_stencil_view =
            if blit_stencil { src_image_view.stencil_view() } else { vk::ImageView::null() };
        let pipeline = self.find_or_emplace_blit_depth_stencil_msaa_pipeline(&key, blit_stencil);
        self.blit_impl(
            scheduler,
            state_tracker,
            dst_framebuffer,
            src_image_view,
            dst_region,
            src_region,
            pipeline,
            *self.nearest_sampler,
            src_image_view.depth_view(),
            src_stencil_view,
            blit_stencil,
        );
    }

    pub fn blit_depth(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
        dst_region: &Region2D,
        src_region: &Region2D,
    ) {
        let pipeline = self.find_or_emplace_blit_depth_pipeline(dst_framebuffer.render_pass());
        self.blit_impl(
            scheduler,
            state_tracker,
            dst_framebuffer,
            src_image_view,
            dst_region,
            src_region,
            pipeline,
            *self.nearest_sampler,
            src_image_view.depth_view(),
            vk::ImageView::null(),
            false,
        );
    }

    pub fn resolve_depth_stencil(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
        dst_region: &Region2D,
        src_region: &Region2D,
    ) {
        let resolve_stencil = dst_framebuffer.has_aspect_stencil_bit()
            && self.device.is_ext_shader_stencil_export_supported();
        let src_stencil_view =
            if resolve_stencil { src_image_view.stencil_view() } else { vk::ImageView::null() };
        let pipeline = self.find_or_emplace_resolve_depth_stencil_pipeline(
            dst_framebuffer.render_pass(),
            resolve_stencil,
        );
        self.blit_impl(
            scheduler,
            state_tracker,
            dst_framebuffer,
            src_image_view,
            dst_region,
            src_region,
            pipeline,
            *self.nearest_sampler,
            src_image_view.depth_view(),
            src_stencil_view,
            resolve_stencil,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn blit_depth_stencil(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
        dst_region: &Region2D,
        src_region: &Region2D,
        filter: fermi_2d::Filter,
        operation: fermi_2d::Operation,
    ) {
        debug_assert!(filter == fermi_2d::Filter::Point);
        debug_assert!(operation == fermi_2d::Operation::SrcCopy);
        let blit_stencil = self.device.is_ext_shader_stencil_export_supported();
        let key = BlitImagePipelineKey { renderpass: dst_framebuffer.render_pass(), operation };
        let pipeline;
        let mut src_stencil_view = vk::ImageView::null();
        if blit_stencil {
            pipeline = self.find_or_emplace_depth_stencil_pipeline(&key);
            src_stencil_view = src_image_view.stencil_view();
        } else {
            pipeline = self.find_or_emplace_blit_depth_pipeline(key.renderpass);
        }
        self.blit_impl(
            scheduler,
            state_tracker,
            dst_framebuffer,
            src_image_view,
            dst_region,
            src_region,
            pipeline,
            *self.nearest_sampler,
            src_image_view.depth_view(),
            src_stencil_view,
            blit_stencil,
        );
    }

    pub fn convert_d32_to_r32(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
    ) {
        let pipeline = filled!(
            self.convert_d32_to_r32_pipeline,
            convert_depth_to_color_pipeline(dst_framebuffer.render_pass())
        );
        self.convert(scheduler, state_tracker, pipeline, dst_framebuffer, src_image_view);
    }

    pub fn convert_r32_to_d32(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
    ) {
        let pipeline = filled!(
            self.convert_r32_to_d32_pipeline,
            convert_color_to_depth_pipeline(dst_framebuffer.render_pass())
        );
        self.convert(scheduler, state_tracker, pipeline, dst_framebuffer, src_image_view);
    }

    pub fn convert_d16_to_r16(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
    ) {
        let pipeline = filled!(
            self.convert_d16_to_r16_pipeline,
            convert_depth_to_color_pipeline(dst_framebuffer.render_pass())
        );
        self.convert(scheduler, state_tracker, pipeline, dst_framebuffer, src_image_view);
    }

    pub fn convert_r16_to_d16(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
    ) {
        let pipeline = filled!(
            self.convert_r16_to_d16_pipeline,
            convert_color_to_depth_pipeline(dst_framebuffer.render_pass())
        );
        self.convert(scheduler, state_tracker, pipeline, dst_framebuffer, src_image_view);
    }

    pub fn convert_abgr8_to_x8d24(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
    ) {
        let module = *self.convert_abgr8_to_x8d24_frag;
        let pipeline = filled!(
            self.convert_abgr8_to_x8d24_pipeline,
            convert_pipeline_depth_target_ex(dst_framebuffer.render_pass(), module)
        );
        self.convert(scheduler, state_tracker, pipeline, dst_framebuffer, src_image_view);
    }

    pub fn convert_x8d24_to_abgr8(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
    ) {
        let module = *self.convert_x8d24_to_abgr8_frag;
        let pipeline = filled!(
            self.convert_x8d24_to_abgr8_pipeline,
            convert_pipeline_ex(dst_framebuffer.render_pass(), module, true, false)
        );
        self.convert(scheduler, state_tracker, pipeline, dst_framebuffer, src_image_view);
    }

    pub fn convert_abgr8_to_d24s8(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
    ) {
        if !self.device.is_ext_shader_stencil_export_supported() {
            // Shader requires VK_EXT_shader_stencil_export which is not available
            log_warning!("ConvertABGR8ToD24S8 requires shader_stencil_export, skipping");
            return;
        }
        let module = *self.convert_abgr8_to_d24s8_frag;
        let pipeline = filled!(
            self.convert_abgr8_to_d24s8_pipeline,
            convert_pipeline_depth_target_ex(dst_framebuffer.render_pass(), module)
        );
        self.convert(scheduler, state_tracker, pipeline, dst_framebuffer, src_image_view);
    }

    pub fn convert_abgr8_to_d32f(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
    ) {
        let module = *self.convert_abgr8_to_d32f_frag;
        let pipeline = filled!(
            self.convert_abgr8_to_d32f_pipeline,
            convert_pipeline_depth_target_ex(dst_framebuffer.render_pass(), module)
        );
        self.convert(scheduler, state_tracker, pipeline, dst_framebuffer, src_image_view);
    }

    pub fn convert_d32f_to_abgr8(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
    ) {
        let module = *self.convert_d32f_to_abgr8_frag;
        let pipeline = filled!(
            self.convert_d32f_to_abgr8_pipeline,
            convert_pipeline_color_target_ex(dst_framebuffer.render_pass(), module)
        );
        self.convert_depth_stencil(
            scheduler,
            state_tracker,
            pipeline,
            dst_framebuffer,
            src_image_view,
        );
    }

    pub fn convert_d24s8_to_abgr8(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
    ) {
        let module = *self.convert_d24s8_to_abgr8_frag;
        let pipeline = filled!(
            self.convert_d24s8_to_abgr8_pipeline,
            convert_pipeline_color_target_ex(dst_framebuffer.render_pass(), module)
        );
        self.convert_depth_stencil(
            scheduler,
            state_tracker,
            pipeline,
            dst_framebuffer,
            src_image_view,
        );
    }

    pub fn convert_s8d24_to_abgr8(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
    ) {
        let module = *self.convert_s8d24_to_abgr8_frag;
        let pipeline = filled!(
            self.convert_s8d24_to_abgr8_pipeline,
            convert_pipeline_color_target_ex(dst_framebuffer.render_pass(), module)
        );
        self.convert_depth_stencil(
            scheduler,
            state_tracker,
            pipeline,
            dst_framebuffer,
            src_image_view,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn clear_color(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        color_slot: u32,
        color_mask: u8,
        clear_color: &[f32; 4],
        dst_region: &Region2D,
    ) {
        let key = ClearColorPipelineKey {
            renderpass: dst_framebuffer.render_pass(),
            color_slot,
            num_slots: num_color_slots(dst_framebuffer),
            samples: dst_framebuffer.samples(),
        };
        let pipeline = self.find_or_emplace_clear_color_pipeline(&key);
        if pipeline == vk::Pipeline::null() {
            // A driver that reports VK_INCOMPLETE may hand back no pipeline; binding none crashes.
            static LOGGED: AtomicBool = AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::SeqCst) {
                log_error!(
                    "The driver made no masked colour clear pipeline; skipping masked colour clears"
                );
            }
            return;
        }
        let layout = *self.clear_color_pipeline_layout;
        let (clear_color, dst_region) = (*clear_color, *dst_region);
        scheduler.request_renderpass(state_tracker, dst_framebuffer);
        scheduler.record(move |cmdbuf| {
            cmdbuf.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline);
            let channel = |bit: u8| if color_mask & bit != 0 { 1.0 } else { 0.0 };
            let blend_color = [channel(0x1), channel(0x2), channel(0x4), channel(0x8)];
            cmdbuf.set_blend_constants(&blend_color);
            bind_blit_state(cmdbuf, &dst_region);
            cmdbuf.push_constants(layout, vk::ShaderStageFlags::FRAGMENT, &clear_color);
            cmdbuf.draw(3, 1, 0, 0);
        });
        scheduler.invalidate_state(state_tracker);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn clear_depth_stencil(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        dst_framebuffer: &Framebuffer,
        depth_clear: bool,
        clear_depth: f32,
        stencil_mask: u8,
        stencil_ref: u32,
        stencil_compare_mask: u32,
        dst_region: &Region2D,
    ) {
        let key = BlitDepthStencilPipelineKey {
            renderpass: dst_framebuffer.render_pass(),
            depth_clear,
            stencil_mask,
            stencil_compare_mask,
            stencil_ref,
            samples: dst_framebuffer.samples(),
        };
        let pipeline = self.find_or_emplace_clear_stencil_pipeline(&key);
        let layout = *self.clear_color_pipeline_layout;
        let dst_region = *dst_region;
        scheduler.request_renderpass(state_tracker, dst_framebuffer);
        scheduler.record(move |cmdbuf| {
            const BLEND_CONSTANTS: [f32; 4] = [0.0; 4];
            cmdbuf.set_blend_constants(&BLEND_CONSTANTS);
            cmdbuf.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline);
            bind_blit_state(cmdbuf, &dst_region);
            cmdbuf.push_constants(layout, vk::ShaderStageFlags::FRAGMENT, &clear_depth);
            cmdbuf.draw(3, 1, 0, 0);
        });
        scheduler.invalidate_state(state_tracker);
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_msaa_impl(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        renderpass: vk::RenderPass,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        dst_image: vk::Image,
        dst_vk_format: vk::Format,
        src_image: vk::Image,
        src_vk_format: vk::Format,
        scale_x: i32,
        scale_y: i32,
        copies: &[ImageCopy],
        aspect_info: &MSAACopyAspectInfo,
        copy_stencil: bool,
    ) {
        while self
            .msaa_copy_resources
            .front()
            .is_some_and(|resources| scheduler.is_free(resources.tick))
        {
            self.msaa_copy_resources.pop_front();
        }
        let sampler = *self.nearest_sampler;
        let device = Arc::clone(&self.device);
        let logical = device.get_logical();
        for copy in copies {
            let num_layers = copy.src_subresource.num_layers.min(copy.dst_subresource.num_layers);
            for layer in 0..num_layers {
                let src_level = copy.src_subresource.base_level as u32;
                let src_layer = (copy.src_subresource.base_layer + layer) as u32;
                let src_view = make_msaa_copy_view(
                    logical,
                    src_image,
                    src_vk_format,
                    src_level,
                    src_layer,
                    aspect_info.src_view_aspect,
                );
                let src_stencil_view = if copy_stencil {
                    make_msaa_copy_view(
                        logical,
                        src_image,
                        src_vk_format,
                        src_level,
                        src_layer,
                        vk::ImageAspectFlags::STENCIL,
                    )
                } else {
                    vkw::ImageView::default()
                };
                let dst_view = make_msaa_copy_view(
                    logical,
                    dst_image,
                    dst_vk_format,
                    copy.dst_subresource.base_level as u32,
                    (copy.dst_subresource.base_layer + layer) as u32,
                    aspect_info.attachment_aspect,
                );
                let dst_offset = vk::Offset2D { x: copy.dst_offset.x, y: copy.dst_offset.y };
                let dst_extent =
                    vk::Extent2D { width: copy.extent.width, height: copy.extent.height };
                let render_area = vk::Rect2D { offset: dst_offset, extent: dst_extent };
                let attachments = [*dst_view];
                let framebuffer = logical
                    .create_framebuffer(
                        &vk::FramebufferCreateInfo {
                            render_pass: renderpass,
                            width: dst_offset.x as u32 + dst_extent.width,
                            height: dst_offset.y as u32 + dst_extent.height,
                            layers: 1,
                            ..Default::default()
                        }
                        .attachments(&attachments),
                    )
                    .expect("vkCreateFramebuffer");
                let push_constants = MSAACopyPushConstants {
                    dst_offset: [dst_offset.x, dst_offset.y],
                    src_offset: [copy.src_offset.x, copy.src_offset.y],
                    scale: [scale_x, scale_y],
                };
                let src_stencil_handle = *src_stencil_view;
                let framebuffer_handle = *framebuffer;
                let src_view_handle = *src_view;
                let (src, dst) = (src_image, dst_image);
                let aspect_info = *aspect_info;
                let descriptors = self.descriptors.clone();
                scheduler.request_outside_render_pass_operation_context();
                scheduler.record(move |cmdbuf| {
                    let barrier_range = vk::ImageSubresourceRange {
                        aspect_mask: aspect_info.barrier_aspect,
                        base_mip_level: 0,
                        level_count: vk::REMAINING_MIP_LEVELS,
                        base_array_layer: 0,
                        layer_count: vk::REMAINING_ARRAY_LAYERS,
                    };
                    let pre_barriers = [
                        image_memory_barrier(
                            aspect_info.pre_src_access,
                            aspect_info.pre_src_dst_access,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::GENERAL,
                            src,
                            barrier_range,
                        ),
                        image_memory_barrier(
                            aspect_info.pre_src_access,
                            aspect_info.pre_dst_dst_access,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::GENERAL,
                            dst,
                            barrier_range,
                        ),
                    ];
                    cmdbuf.pipeline_barrier(
                        aspect_info.pre_src_stages,
                        aspect_info.pre_dst_stages,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &pre_barriers,
                    );
                    begin_render_pass(cmdbuf, renderpass, framebuffer_handle, render_area);
                    let descriptor_set;
                    if src_stencil_handle != vk::ImageView::null() {
                        descriptor_set = descriptors.commit_two_textures();
                        update_two_textures_descriptor_set(
                            &descriptors.device,
                            descriptor_set,
                            sampler,
                            src_view_handle,
                            src_stencil_handle,
                        );
                    } else {
                        descriptor_set = descriptors.commit_one_texture();
                        update_one_texture_descriptor_set(
                            &descriptors.device,
                            descriptor_set,
                            sampler,
                            src_view_handle,
                            vk::ImageLayout::GENERAL,
                        );
                    }
                    cmdbuf.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline);
                    cmdbuf.bind_descriptor_sets(
                        vk::PipelineBindPoint::GRAPHICS,
                        layout,
                        0,
                        &[descriptor_set],
                        &[],
                    );
                    let viewport = vk::Viewport {
                        x: render_area.offset.x as f32,
                        y: render_area.offset.y as f32,
                        width: render_area.extent.width as f32,
                        height: render_area.extent.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    };
                    cmdbuf.set_viewport(0, &[viewport]);
                    cmdbuf.set_scissor(0, &[render_area]);
                    cmdbuf.push_constants(layout, vk::ShaderStageFlags::FRAGMENT, &push_constants);
                    cmdbuf.draw(3, 1, 0, 0);
                    cmdbuf.end_render_pass();
                    let post_barrier = image_memory_barrier(
                        aspect_info.post_src_access,
                        aspect_info.post_dst_access,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::GENERAL,
                        dst,
                        barrier_range,
                    );
                    cmdbuf.pipeline_barrier_image(
                        aspect_info.post_src_stages,
                        aspect_info.post_dst_stages,
                        vk::DependencyFlags::empty(),
                        &post_barrier,
                    );
                });
                self.msaa_copy_resources.push_back(MSAACopyResources {
                    tick: scheduler.current_tick(),
                    framebuffer,
                    src_view,
                    dst_view,
                });
                if copy_stencil {
                    self.msaa_copy_resources.push_back(MSAACopyResources {
                        tick: scheduler.current_tick(),
                        framebuffer: vkw::Framebuffer::default(),
                        src_view: src_stencil_view,
                        dst_view: vkw::ImageView::default(),
                    });
                }
            }
        }
        scheduler.invalidate_state(state_tracker);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_msaa(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        render_pass_cache: &mut RenderPassCache,
        dst_image: vk::Image,
        dst_format: PixelFormat,
        src_image: vk::Image,
        src_format: PixelFormat,
        num_samples: u32,
        copies: &[ImageCopy],
        msaa_to_non_msaa: bool,
    ) {
        let (samples_x, samples_y) = samples_log2(num_samples as i32);
        let scale_x = 1 << samples_x;
        let scale_y = 1 << samples_y;
        let samples = if msaa_to_non_msaa {
            vk::SampleCountFlags::TYPE_1
        } else {
            sample_count_flag(num_samples)
        };
        let mut renderpass_key = empty_render_pass_key(samples);
        renderpass_key.color_formats[0] = dst_format;
        let renderpass = render_pass_cache.get(&renderpass_key);
        let key = MSAACopyPipelineKey {
            renderpass,
            samples,
            msaa_to_non_msaa,
            format_class: format_class(dst_format),
        };
        let aspect_info = MSAACopyAspectInfo {
            src_view_aspect: vk::ImageAspectFlags::COLOR,
            attachment_aspect: vk::ImageAspectFlags::COLOR,
            barrier_aspect: vk::ImageAspectFlags::COLOR,
            pre_src_access: vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_WRITE,
            pre_src_dst_access: vk::AccessFlags::SHADER_READ,
            pre_dst_dst_access: vk::AccessFlags::COLOR_ATTACHMENT_READ
                | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            pre_src_stages: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::TRANSFER,
            pre_dst_stages: vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            post_src_access: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            post_dst_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
            post_src_stages: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            post_dst_stages: vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER,
        };
        let src_vk_format =
            maxwell_to_vk::surface_format(&self.device, FormatType::Optimal, true, src_format)
                .format;
        let dst_vk_format =
            maxwell_to_vk::surface_format(&self.device, FormatType::Optimal, true, dst_format)
                .format;
        let pipeline = self.find_or_emplace_msaa_copy_pipeline(&key);
        let layout = *self.msaa_copy_pipeline_layout;
        self.copy_msaa_impl(
            scheduler,
            state_tracker,
            renderpass,
            pipeline,
            layout,
            dst_image,
            dst_vk_format,
            src_image,
            src_vk_format,
            scale_x,
            scale_y,
            copies,
            &aspect_info,
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_msaa_depth(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        render_pass_cache: &mut RenderPassCache,
        dst_image: vk::Image,
        dst_format: PixelFormat,
        src_image: vk::Image,
        src_format: PixelFormat,
        num_samples: u32,
        copies: &[ImageCopy],
        copy_stencil: bool,
        msaa_to_non_msaa: bool,
    ) {
        let (samples_x, samples_y) = samples_log2(num_samples as i32);
        let scale_x = 1 << samples_x;
        let scale_y = 1 << samples_y;
        let samples = if msaa_to_non_msaa {
            vk::SampleCountFlags::TYPE_1
        } else {
            sample_count_flag(num_samples)
        };
        let mut renderpass_key = empty_render_pass_key(samples);
        renderpass_key.depth_format = dst_format;
        let renderpass = render_pass_cache.get(&renderpass_key);
        let key = MSAACopyPipelineKey {
            renderpass,
            samples,
            msaa_to_non_msaa,
            format_class: MSAACopyFormatClass::Float,
        };
        let mut attachment_aspect = vk::ImageAspectFlags::DEPTH;
        if get_format_type(dst_format) == SurfaceType::DepthStencil {
            attachment_aspect |= vk::ImageAspectFlags::STENCIL;
        }
        let layout = if copy_stencil {
            *self.msaa_copy_depth_stencil_pipeline_layout
        } else {
            *self.msaa_copy_pipeline_layout
        };
        let aspect_info = MSAACopyAspectInfo {
            src_view_aspect: vk::ImageAspectFlags::DEPTH,
            attachment_aspect,
            barrier_aspect: attachment_aspect,
            pre_src_access: vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags::TRANSFER_WRITE,
            pre_src_dst_access: vk::AccessFlags::SHADER_READ,
            pre_dst_dst_access: vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            pre_src_stages: vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags::TRANSFER,
            pre_dst_stages: vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            post_src_access: vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            post_dst_access: vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ,
            post_src_stages: vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            post_dst_stages: PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
        };
        let src_vk_format =
            maxwell_to_vk::surface_format(&self.device, FormatType::Optimal, true, src_format)
                .format;
        let dst_vk_format =
            maxwell_to_vk::surface_format(&self.device, FormatType::Optimal, true, dst_format)
                .format;
        let pipeline = self.find_or_emplace_msaa_copy_depth_pipeline(&key, copy_stencil);
        self.copy_msaa_impl(
            scheduler,
            state_tracker,
            renderpass,
            pipeline,
            layout,
            dst_image,
            dst_vk_format,
            src_image,
            src_vk_format,
            scale_x,
            scale_y,
            copies,
            &aspect_info,
            copy_stencil,
        );
    }

    fn convert(
        &self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        pipeline: vk::Pipeline,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
    ) {
        let layout = *self.one_texture_pipeline_layout;
        let src_view = src_image_view.handle(TextureType::Color2D);
        let sampler = *self.nearest_sampler;
        let extent = get_conversion_extent(src_image_view);
        let descriptors = self.descriptors.clone();

        record_shader_read_barrier(scheduler, src_image_view);
        scheduler.request_renderpass(state_tracker, dst_framebuffer);
        scheduler.record(move |cmdbuf| {
            let viewport = conversion_viewport(extent);
            let scissor = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent };
            let push_constants = PushConstants {
                tex_scale: [viewport.width, viewport.height],
                tex_offset: [0.0, 0.0],
            };
            let descriptor_set = descriptors.commit_one_texture();
            update_one_texture_descriptor_set(
                &descriptors.device,
                descriptor_set,
                sampler,
                src_view,
                vk::ImageLayout::GENERAL,
            );

            cmdbuf.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline);
            cmdbuf.bind_descriptor_sets(
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &[descriptor_set],
                &[],
            );
            cmdbuf.set_viewport(0, &[viewport]);
            cmdbuf.set_scissor(0, &[scissor]);
            cmdbuf.push_constants(layout, vk::ShaderStageFlags::VERTEX, &push_constants);
            cmdbuf.draw(3, 1, 0, 0);
        });
        scheduler.invalidate_state(state_tracker);
    }

    fn convert_depth_stencil(
        &self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        pipeline: vk::Pipeline,
        dst_framebuffer: &Framebuffer,
        src_image_view: &ImageView,
    ) {
        let layout = *self.two_textures_pipeline_layout;
        let src_depth_view = src_image_view.depth_view();
        let src_stencil_view = src_image_view.stencil_view();
        let sampler = *self.nearest_sampler;
        let extent = get_conversion_extent(src_image_view);
        let descriptors = self.descriptors.clone();

        record_shader_read_barrier(scheduler, src_image_view);
        scheduler.request_renderpass(state_tracker, dst_framebuffer);
        scheduler.record(move |cmdbuf| {
            let viewport = conversion_viewport(extent);
            let scissor = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent };
            let push_constants = PushConstants {
                tex_scale: [viewport.width, viewport.height],
                tex_offset: [0.0, 0.0],
            };
            let descriptor_set = descriptors.commit_two_textures();
            update_two_textures_descriptor_set(
                &descriptors.device,
                descriptor_set,
                sampler,
                src_depth_view,
                src_stencil_view,
            );
            cmdbuf.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline);
            cmdbuf.bind_descriptor_sets(
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &[descriptor_set],
                &[],
            );
            cmdbuf.set_viewport(0, &[viewport]);
            cmdbuf.set_scissor(0, &[scissor]);
            cmdbuf.push_constants(layout, vk::ShaderStageFlags::VERTEX, &push_constants);
            cmdbuf.draw(3, 1, 0, 0);
        });
        scheduler.invalidate_state(state_tracker);
    }

    fn find_or_emplace_color_pipeline(&mut self, key: &BlitImagePipelineKey) -> vk::Pipeline {
        if let Some(pipeline) = find(&self.blit_color_keys, &self.blit_color_pipelines, key) {
            return pipeline;
        }
        let srgb_to_linear = key.operation == fermi_2d::Operation::SrcCopySrgbToLinear;
        // TODO: programmable blending
        let pipeline = create_graphics_pipeline(
            &self.device,
            &PipelineParts {
                stages: make_stages(
                    *self.full_screen_vert,
                    if srgb_to_linear {
                        *self.blit_color_srgb_to_linear_frag
                    } else {
                        *self.blit_color_to_color_frag
                    },
                ),
                multisample: pipeline_multisample_state_create_info(),
                depth_stencil: None,
                color_blend: &[PIPELINE_COLOR_BLEND_ATTACHMENT_STATE],
                layout: *self.one_texture_pipeline_layout,
                render_pass: key.renderpass,
                cache: self.device.static_pipeline_cache(),
            },
        );
        let handle = *pipeline;
        self.blit_color_pipelines.push(pipeline);
        // Only once its pipeline exists: a creation that throws leaves no key without a pipeline.
        self.blit_color_keys.push(*key);
        handle
    }

    fn find_or_emplace_depth_stencil_pipeline(
        &mut self,
        key: &BlitImagePipelineKey,
    ) -> vk::Pipeline {
        if let Some(pipeline) =
            find(&self.blit_depth_stencil_keys, &self.blit_depth_stencil_pipelines, key)
        {
            return pipeline;
        }
        let pipeline = create_graphics_pipeline(
            &self.device,
            &PipelineParts {
                stages: make_stages(*self.full_screen_vert, *self.blit_depth_stencil_frag),
                multisample: pipeline_multisample_state_create_info(),
                depth_stencil: Some(pipeline_depth_stencil_state_create_info()),
                color_blend: &[],
                layout: *self.two_textures_pipeline_layout,
                render_pass: key.renderpass,
                cache: self.device.static_pipeline_cache(),
            },
        );
        let handle = *pipeline;
        self.blit_depth_stencil_pipelines.push(pipeline);
        self.blit_depth_stencil_keys.push(*key);
        handle
    }

    fn find_or_emplace_clear_color_pipeline(
        &mut self,
        key: &ClearColorPipelineKey,
    ) -> vk::Pipeline {
        if let Some(pipeline) = find(&self.clear_color_keys, &self.clear_color_pipelines, key) {
            return pipeline;
        }
        let mut color_blend_attachment_states =
            [vk::PipelineColorBlendAttachmentState::default(); NUM_RT];
        color_blend_attachment_states[key.color_slot as usize] =
            vk::PipelineColorBlendAttachmentState {
                blend_enable: vk::TRUE,
                src_color_blend_factor: vk::BlendFactor::CONSTANT_COLOR,
                dst_color_blend_factor: vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
                color_blend_op: vk::BlendOp::ADD,
                src_alpha_blend_factor: vk::BlendFactor::CONSTANT_ALPHA,
                dst_alpha_blend_factor: vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
                alpha_blend_op: vk::BlendOp::ADD,
                color_write_mask: vk::ColorComponentFlags::RGBA,
            };
        let pipeline = create_graphics_pipeline(
            &self.device,
            &PipelineParts {
                stages: make_stages(*self.clear_color_vert, *self.clear_color_frag),
                multisample: multisample_state_create_info(key.samples, false),
                depth_stencil: Some(pipeline_no_depth_stencil_state_create_info()),
                color_blend: &color_blend_attachment_states[..key.num_slots as usize],
                layout: *self.clear_color_pipeline_layout,
                render_pass: key.renderpass,
                cache: self.device.static_pipeline_cache(),
            },
        );
        let handle = *pipeline;
        self.clear_color_pipelines.push(pipeline);
        self.clear_color_keys.push(*key);
        handle
    }

    fn find_or_emplace_clear_stencil_pipeline(
        &mut self,
        key: &BlitDepthStencilPipelineKey,
    ) -> vk::Pipeline {
        if let Some(pipeline) = find(&self.clear_stencil_keys, &self.clear_stencil_pipelines, key) {
            return pipeline;
        }
        let stencil = vk::StencilOpState {
            fail_op: vk::StencilOp::KEEP,
            pass_op: vk::StencilOp::REPLACE,
            depth_fail_op: vk::StencilOp::KEEP,
            compare_op: vk::CompareOp::ALWAYS,
            compare_mask: key.stencil_compare_mask,
            write_mask: u32::from(key.stencil_mask),
            reference: key.stencil_ref,
        };
        let depth_stencil_ci = vk::PipelineDepthStencilStateCreateInfo {
            depth_test_enable: vk::Bool32::from(key.depth_clear),
            depth_write_enable: vk::Bool32::from(key.depth_clear),
            depth_compare_op: vk::CompareOp::ALWAYS,
            depth_bounds_test_enable: vk::FALSE,
            stencil_test_enable: vk::TRUE,
            front: stencil,
            back: stencil,
            min_depth_bounds: 0.0,
            max_depth_bounds: 0.0,
            ..Default::default()
        };
        let pipeline = create_graphics_pipeline(
            &self.device,
            &PipelineParts {
                stages: make_stages(*self.clear_color_vert, *self.clear_stencil_frag),
                multisample: multisample_state_create_info(key.samples, false),
                depth_stencil: Some(depth_stencil_ci),
                color_blend: &[PIPELINE_COLOR_BLEND_ATTACHMENT_STATE],
                layout: *self.clear_color_pipeline_layout,
                render_pass: key.renderpass,
                cache: self.device.static_pipeline_cache(),
            },
        );
        let handle = *pipeline;
        self.clear_stencil_pipelines.push(pipeline);
        self.clear_stencil_keys.push(*key);
        handle
    }

    fn find_or_emplace_blit_color_msaa_pipeline(
        &mut self,
        key: &BlitMSAAPipelineKey,
    ) -> vk::Pipeline {
        if let Some(pipeline) =
            find(&self.blit_msaa_color_keys, &self.blit_msaa_color_pipelines, key)
        {
            return pipeline;
        }
        let pipeline = create_graphics_pipeline(
            &self.device,
            &PipelineParts {
                stages: make_stages(*self.full_screen_vert, *self.blit_color_msaa_frag),
                multisample: multisample_state_create_info(key.samples, true),
                depth_stencil: None,
                color_blend: &[PIPELINE_COLOR_BLEND_ATTACHMENT_STATE],
                layout: *self.one_texture_pipeline_layout,
                render_pass: key.renderpass,
                cache: self.device.static_pipeline_cache(),
            },
        );
        let handle = *pipeline;
        self.blit_msaa_color_pipelines.push(pipeline);
        self.blit_msaa_color_keys.push(*key);
        handle
    }

    fn find_or_emplace_blit_depth_stencil_msaa_pipeline(
        &mut self,
        key: &BlitMSAAPipelineKey,
        blit_stencil: bool,
    ) -> vk::Pipeline {
        let (keys, pipelines) = if blit_stencil {
            (&mut self.blit_msaa_depth_stencil_keys, &mut self.blit_msaa_depth_stencil_pipelines)
        } else {
            (&mut self.blit_msaa_depth_keys, &mut self.blit_msaa_depth_pipelines)
        };
        if let Some(pipeline) = find(keys, pipelines, key) {
            return pipeline;
        }
        let pipeline = create_graphics_pipeline(
            &self.device,
            &PipelineParts {
                stages: make_stages(
                    *self.full_screen_vert,
                    if blit_stencil {
                        *self.blit_depth_stencil_msaa_frag
                    } else {
                        *self.blit_depth_msaa_frag
                    },
                ),
                multisample: multisample_state_create_info(key.samples, true),
                depth_stencil: Some(if blit_stencil {
                    pipeline_depth_stencil_state_create_info()
                } else {
                    pipeline_depth_only_state_create_info()
                }),
                color_blend: &[],
                layout: if blit_stencil {
                    *self.two_textures_pipeline_layout
                } else {
                    *self.one_texture_pipeline_layout
                },
                render_pass: key.renderpass,
                // C++ gives no cache here.
                cache: vk::PipelineCache::null(),
            },
        );
        let handle = *pipeline;
        pipelines.push(pipeline);
        keys.push(*key);
        handle
    }

    fn find_or_emplace_blit_depth_pipeline(&mut self, renderpass: vk::RenderPass) -> vk::Pipeline {
        if let Some(pipeline) = find(&self.blit_depth_keys, &self.blit_depth_pipelines, &renderpass)
        {
            return pipeline;
        }
        let pipeline = create_graphics_pipeline(
            &self.device,
            &PipelineParts {
                stages: make_stages(*self.full_screen_vert, *self.blit_depth_frag),
                multisample: pipeline_multisample_state_create_info(),
                depth_stencil: Some(pipeline_depth_only_state_create_info()),
                color_blend: &[],
                layout: *self.one_texture_pipeline_layout,
                render_pass: renderpass,
                // C++ gives no cache here.
                cache: vk::PipelineCache::null(),
            },
        );
        let handle = *pipeline;
        self.blit_depth_pipelines.push(pipeline);
        self.blit_depth_keys.push(renderpass);
        handle
    }

    fn find_or_emplace_resolve_depth_stencil_pipeline(
        &mut self,
        renderpass: vk::RenderPass,
        resolve_stencil: bool,
    ) -> vk::Pipeline {
        let (keys, pipelines) = if resolve_stencil {
            (&mut self.resolve_depth_stencil_keys, &mut self.resolve_depth_stencil_pipelines)
        } else {
            (&mut self.resolve_depth_keys, &mut self.resolve_depth_pipelines)
        };
        if let Some(pipeline) = find(keys, pipelines, &renderpass) {
            return pipeline;
        }
        let pipeline = create_graphics_pipeline(
            &self.device,
            &PipelineParts {
                stages: make_stages(
                    *self.full_screen_vert,
                    if resolve_stencil {
                        *self.blit_depth_stencil_msaa_frag
                    } else {
                        *self.blit_depth_msaa_frag
                    },
                ),
                multisample: pipeline_multisample_state_create_info(),
                depth_stencil: Some(if resolve_stencil {
                    pipeline_depth_stencil_state_create_info()
                } else {
                    pipeline_depth_only_state_create_info()
                }),
                color_blend: &[],
                layout: if resolve_stencil {
                    *self.two_textures_pipeline_layout
                } else {
                    *self.one_texture_pipeline_layout
                },
                render_pass: renderpass,
                cache: self.device.static_pipeline_cache(),
            },
        );
        let handle = *pipeline;
        pipelines.push(pipeline);
        keys.push(renderpass);
        handle
    }

    fn find_or_emplace_msaa_copy_pipeline(&mut self, key: &MSAACopyPipelineKey) -> vk::Pipeline {
        if let Some(pipeline) = find(&self.msaa_copy_keys, &self.msaa_copy_pipelines, key) {
            return pipeline;
        }
        let frag_module = match (key.format_class, key.msaa_to_non_msaa) {
            (MSAACopyFormatClass::Float, true) => *self.convert_msaa_to_non_msaa_frag,
            (MSAACopyFormatClass::Float, false) => *self.convert_non_msaa_to_msaa_frag,
            (MSAACopyFormatClass::SignedInteger, true) => *self.convert_msaa_to_non_msaa_sint_frag,
            (MSAACopyFormatClass::SignedInteger, false) => *self.convert_non_msaa_to_msaa_sint_frag,
            (MSAACopyFormatClass::UnsignedInteger, true) => {
                *self.convert_msaa_to_non_msaa_uint_frag
            }
            (MSAACopyFormatClass::UnsignedInteger, false) => {
                *self.convert_non_msaa_to_msaa_uint_frag
            }
        };
        let pipeline = create_graphics_pipeline(
            &self.device,
            &PipelineParts {
                stages: make_stages(*self.clear_color_vert, frag_module),
                multisample: multisample_state_create_info(key.samples, !key.msaa_to_non_msaa),
                depth_stencil: None,
                color_blend: &[PIPELINE_COLOR_BLEND_ATTACHMENT_STATE],
                layout: *self.msaa_copy_pipeline_layout,
                render_pass: key.renderpass,
                cache: self.device.static_pipeline_cache(),
            },
        );
        let handle = *pipeline;
        self.msaa_copy_pipelines.push(pipeline);
        self.msaa_copy_keys.push(*key);
        handle
    }

    fn find_or_emplace_msaa_copy_depth_pipeline(
        &mut self,
        key: &MSAACopyPipelineKey,
        copy_stencil: bool,
    ) -> vk::Pipeline {
        let (keys, pipelines) = if copy_stencil {
            (&mut self.msaa_copy_depth_stencil_keys, &mut self.msaa_copy_depth_stencil_pipelines)
        } else {
            (&mut self.msaa_copy_depth_keys, &mut self.msaa_copy_depth_pipelines)
        };
        if let Some(pipeline) = find(keys, pipelines, key) {
            return pipeline;
        }
        let frag_module = match (key.msaa_to_non_msaa, copy_stencil) {
            (true, true) => *self.convert_msaa_to_non_msaa_depth_stencil_frag,
            (true, false) => *self.convert_msaa_to_non_msaa_depth_frag,
            (false, true) => *self.convert_non_msaa_to_msaa_depth_stencil_frag,
            (false, false) => *self.convert_non_msaa_to_msaa_depth_frag,
        };
        const REPLACE_STENCIL_OP: vk::StencilOpState = vk::StencilOpState {
            fail_op: vk::StencilOp::REPLACE,
            pass_op: vk::StencilOp::REPLACE,
            depth_fail_op: vk::StencilOp::REPLACE,
            compare_op: vk::CompareOp::ALWAYS,
            compare_mask: 0xff,
            write_mask: 0xff,
            reference: 0,
        };
        let stencil = if copy_stencil { REPLACE_STENCIL_OP } else { vk::StencilOpState::default() };
        let depth_stencil_ci = vk::PipelineDepthStencilStateCreateInfo {
            depth_test_enable: vk::TRUE,
            depth_write_enable: vk::TRUE,
            depth_compare_op: vk::CompareOp::ALWAYS,
            depth_bounds_test_enable: vk::FALSE,
            stencil_test_enable: vk::Bool32::from(copy_stencil),
            front: stencil,
            back: stencil,
            min_depth_bounds: 0.0,
            max_depth_bounds: 0.0,
            ..Default::default()
        };
        let pipeline = create_graphics_pipeline(
            &self.device,
            &PipelineParts {
                stages: make_stages(*self.clear_color_vert, frag_module),
                multisample: multisample_state_create_info(key.samples, !key.msaa_to_non_msaa),
                depth_stencil: Some(depth_stencil_ci),
                color_blend: &[],
                layout: if copy_stencil {
                    *self.msaa_copy_depth_stencil_pipeline_layout
                } else {
                    *self.msaa_copy_pipeline_layout
                },
                render_pass: key.renderpass,
                // C++ gives no cache here.
                cache: vk::PipelineCache::null(),
            },
        );
        let handle = *pipeline;
        pipelines.push(pipeline);
        keys.push(*key);
        handle
    }

    fn convert_depth_to_color_pipeline(
        &self,
        pipeline: &mut vkw::Pipeline,
        renderpass: vk::RenderPass,
    ) {
        self.convert_pipeline(pipeline, renderpass, false);
    }

    fn convert_color_to_depth_pipeline(
        &self,
        pipeline: &mut vkw::Pipeline,
        renderpass: vk::RenderPass,
    ) {
        self.convert_pipeline(pipeline, renderpass, true);
    }

    fn convert_pipeline_ex(
        &self,
        pipeline: &mut vkw::Pipeline,
        renderpass: vk::RenderPass,
        module: vk::ShaderModule,
        single_texture: bool,
        is_target_depth: bool,
    ) {
        if pipeline.is_some() {
            return;
        }
        let layout = if single_texture {
            *self.one_texture_pipeline_layout
        } else {
            *self.two_textures_pipeline_layout
        };
        *pipeline = self.make_convert_pipeline(renderpass, module, layout, is_target_depth);
    }

    fn convert_pipeline_color_target_ex(
        &self,
        pipeline: &mut vkw::Pipeline,
        renderpass: vk::RenderPass,
        module: vk::ShaderModule,
    ) {
        self.convert_pipeline_ex(pipeline, renderpass, module, false, false);
    }

    fn convert_pipeline_depth_target_ex(
        &self,
        pipeline: &mut vkw::Pipeline,
        renderpass: vk::RenderPass,
        module: vk::ShaderModule,
    ) {
        self.convert_pipeline_ex(pipeline, renderpass, module, true, true);
    }

    fn convert_pipeline(
        &self,
        pipeline: &mut vkw::Pipeline,
        renderpass: vk::RenderPass,
        is_target_depth: bool,
    ) {
        if pipeline.is_some() {
            return;
        }
        let frag_shader = if is_target_depth {
            *self.convert_float_to_depth_frag
        } else {
            *self.convert_depth_to_float_frag
        };
        *pipeline = self.make_convert_pipeline(
            renderpass,
            frag_shader,
            *self.one_texture_pipeline_layout,
            is_target_depth,
        );
    }

    /// The create info that `ConvertPipelineEx` and `ConvertPipeline` have in common.
    fn make_convert_pipeline(
        &self,
        renderpass: vk::RenderPass,
        module: vk::ShaderModule,
        layout: vk::PipelineLayout,
        is_target_depth: bool,
    ) -> vkw::Pipeline {
        create_graphics_pipeline(
            &self.device,
            &PipelineParts {
                stages: make_stages(*self.full_screen_vert, module),
                multisample: pipeline_multisample_state_create_info(),
                depth_stencil: is_target_depth.then(pipeline_depth_stencil_state_create_info),
                color_blend: if is_target_depth {
                    &[]
                } else {
                    &[PIPELINE_COLOR_BLEND_ATTACHMENT_STATE]
                },
                layout,
                render_pass: renderpass,
                cache: self.device.static_pipeline_cache(),
            },
        )
    }
}

/// The viewport of `Convert` and `ConvertDepthStencil`; its largest depth is 0 in C++ too.
fn conversion_viewport(extent: vk::Extent2D) -> vk::Viewport {
    vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: extent.width as f32,
        height: extent.height as f32,
        min_depth: 0.0,
        max_depth: 0.0,
    }
}

/// `RenderPassKey{}` with formats that are all invalid.
fn empty_render_pass_key(samples: vk::SampleCountFlags) -> RenderPassKey {
    RenderPassKey {
        color_formats: [PixelFormat::Invalid; 8],
        depth_format: PixelFormat::Invalid,
        samples,
        resolve_color: false,
        resolve_depth_stencil: false,
        color_clear_mask: 0,
        depth_stencil_clear: false,
        color_discard_mask: 0,
        depth_stencil_discard: false,
    }
}
