//! `video_core/renderer_vulkan/present/util` (.h,.cpp) (upstream reference).
//!
//! Left out, as only anti-aliasing, the upscalers, HDR output and the other scaling filters call them: `UploadImage` (util.cpp:75),
//! `CreateWrappedFramebuffer` (253), `CreateWrappedSampler` (268), `CreateWrappedShaderModule` (291),
//! `CreateWrappedComputePipeline` (363), `CreateWrappedPipelineLayout` (385), `CreateWriteDescriptorSet` (583),
//! `CreateNearestNeighborSampler` (632), `CreateCubicSampler` (657) and `ClearColorImage` (689).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use ash::vk;

use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_memory_allocator::{MemoryAllocator, MemoryUsage};
use crate::vulkan_common::vulkan_wrapper::{
    self as vkw, CommandBuffer, PIPELINE_STAGE_GRAPHICS_COMPUTE,
    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
};

#[must_use]
pub fn create_wrapped_buffer(
    allocator: &MemoryAllocator,
    size: vk::DeviceSize,
    usage: MemoryUsage,
) -> vkw::Buffer {
    let dst_buffer_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    allocator.create_buffer(&dst_buffer_info, usage).expect("vmaCreateBuffer")
}

#[must_use]
pub fn create_wrapped_image(
    allocator: &MemoryAllocator,
    dimensions: vk::Extent2D,
    format: vk::Format,
) -> vkw::Image {
    let image_ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D { width: dimensions.width, height: dimensions.height, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(
            vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::COLOR_ATTACHMENT,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    allocator.create_image(&image_ci, false).expect("vmaCreateImage")
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

pub fn transition_image_layout(
    cmdbuf: CommandBuffer,
    image: vk::Image,
    target_layout: vk::ImageLayout,
    source_layout: vk::ImageLayout,
) {
    const FLAGS: vk::AccessFlags = vk::AccessFlags::from_raw(
        vk::AccessFlags::COLOR_ATTACHMENT_READ.as_raw()
            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE.as_raw()
            | vk::AccessFlags::SHADER_READ.as_raw(),
    );
    let barrier = vk::ImageMemoryBarrier::default()
        .src_access_mask(FLAGS)
        .dst_access_mask(FLAGS)
        .old_layout(source_layout)
        .new_layout(target_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(color_range());
    cmdbuf.pipeline_barrier_image(
        PIPELINE_STAGE_GRAPHICS_COMPUTE,
        PIPELINE_STAGE_GRAPHICS_COMPUTE,
        vk::DependencyFlags::empty(),
        &barrier,
    );
}

/// `buffer_row_length` is 0 in C++: here the rows for a window start where every driver can read them.
pub fn download_color_image(
    cmdbuf: CommandBuffer,
    image: vk::Image,
    buffer: vk::Buffer,
    extent: vk::Extent3D,
    buffer_row_length: u32,
) {
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: vk::REMAINING_MIP_LEVELS,
        base_array_layer: 0,
        layer_count: vk::REMAINING_ARRAY_LAYERS,
    };
    let read_barrier = vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range);
    let image_write_barrier = vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range);
    let memory_write_barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    let copy = vk::BufferImageCopy {
        buffer_offset: 0,
        buffer_row_length,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        image_offset: vk::Offset3D::default(),
        image_extent: extent,
    };
    cmdbuf.pipeline_barrier_image(
        PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
        vk::PipelineStageFlags::TRANSFER,
        vk::DependencyFlags::empty(),
        &read_barrier,
    );
    cmdbuf.copy_image_to_buffer(image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &[copy]);
    cmdbuf.pipeline_barrier(
        vk::PipelineStageFlags::TRANSFER,
        PIPELINE_STAGE_GRAPHICS_COMPUTE,
        vk::DependencyFlags::empty(),
        &[memory_write_barrier],
        &[],
        &[image_write_barrier],
    );
}

#[must_use]
pub fn create_wrapped_image_view(
    device: &Device,
    image: &vkw::Image,
    format: vk::Format,
) -> vkw::ImageView {
    device
        .get_logical()
        .create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(**image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(color_range()),
        )
        .expect("vkCreateImageView")
}

#[must_use]
pub fn create_wrapped_render_pass(
    device: &Device,
    format: vk::Format,
    initial_layout: vk::ImageLayout,
) -> vkw::RenderPass {
    let attachments = [vk::AttachmentDescription {
        flags: vk::AttachmentDescriptionFlags::MAY_ALIAS,
        format,
        samples: vk::SampleCountFlags::TYPE_1,
        load_op: if initial_layout == vk::ImageLayout::UNDEFINED {
            vk::AttachmentLoadOp::DONT_CARE
        } else {
            vk::AttachmentLoadOp::LOAD
        },
        store_op: vk::AttachmentStoreOp::STORE,
        stencil_load_op: vk::AttachmentLoadOp::LOAD,
        stencil_store_op: vk::AttachmentStoreOp::STORE,
        initial_layout,
        final_layout: vk::ImageLayout::GENERAL,
    }];

    let color_attachment_refs =
        [vk::AttachmentReference { attachment: 0, layout: vk::ImageLayout::GENERAL }];

    let subpass_descriptions = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_attachment_refs)];

    let dependencies = [vk::SubpassDependency {
        src_subpass: vk::SUBPASS_EXTERNAL,
        dst_subpass: 0,
        src_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        dst_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        src_access_mask: vk::AccessFlags::empty(),
        dst_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_READ
            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        dependency_flags: vk::DependencyFlags::empty(),
    }];

    device
        .get_logical()
        .create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&attachments)
                .subpasses(&subpass_descriptions)
                .dependencies(&dependencies),
        )
        .expect("vkCreateRenderPass")
}

#[must_use]
pub fn create_wrapped_descriptor_pool(
    device: &Device,
    max_descriptors: usize,
    max_sets: usize,
    types: &[vk::DescriptorType],
) -> vkw::DescriptorPool {
    let pool_sizes: Vec<_> = types
        .iter()
        .map(|&ty| vk::DescriptorPoolSize { ty, descriptor_count: max_descriptors as u32 })
        .collect();
    device
        .get_logical()
        .create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(max_sets as u32)
                .pool_sizes(&pool_sizes),
        )
        .expect("vkCreateDescriptorPool")
}

#[must_use]
pub fn create_wrapped_descriptor_set_layout(
    device: &Device,
    types: &[vk::DescriptorType],
    stages: vk::ShaderStageFlags,
) -> vkw::DescriptorSetLayout {
    let bindings: Vec<_> = types
        .iter()
        .enumerate()
        .map(|(i, &descriptor_type)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(descriptor_type)
                .descriptor_count(1)
                .stage_flags(stages)
        })
        .collect();
    device
        .get_logical()
        .create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
        )
        .expect("vkCreateDescriptorSetLayout")
}

#[must_use]
pub fn create_wrapped_descriptor_sets(
    pool: &vkw::DescriptorPool,
    layouts: &[vk::DescriptorSetLayout],
) -> vkw::DescriptorSets {
    pool.allocate(
        &vk::DescriptorSetAllocateInfo::default().descriptor_pool(**pool).set_layouts(layouts),
    )
    .expect("vkAllocateDescriptorSets")
}

fn create_wrapped_pipeline_impl(
    device: &Device,
    renderpass: &vkw::RenderPass,
    layout: &vkw::PipelineLayout,
    shaders: (&vkw::ShaderModule, &vkw::ShaderModule),
    blending: vk::PipelineColorBlendAttachmentState,
) -> vkw::Pipeline {
    let shader_stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(**shaders.0)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(**shaders.1)
            .name(c"main"),
    ];

    let vertex_input_ci = vk::PipelineVertexInputStateCreateInfo::default();

    let input_assembly_ci = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_STRIP)
        .primitive_restart_enable(device.is_molten_vk());

    let viewport_state_ci =
        vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);

    let rasterization_ci = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(false)
        .rasterizer_discard_enable(false)
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .depth_bias_enable(false)
        .depth_bias_constant_factor(0.0)
        .depth_bias_clamp(0.0)
        .depth_bias_slope_factor(0.0)
        .line_width(1.0);

    let multisampling_ci = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1)
        .sample_shading_enable(false)
        .min_sample_shading(0.0)
        .alpha_to_coverage_enable(false)
        .alpha_to_one_enable(false);

    let blendings = [blending];
    let color_blend_ci = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(false)
        .logic_op(vk::LogicOp::COPY)
        .attachments(&blendings)
        .blend_constants([0.0, 0.0, 0.0, 0.0]);

    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];

    let dynamic_state_ci =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    device
        .get_logical()
        .create_graphics_pipeline(
            &vk::GraphicsPipelineCreateInfo::default()
                .stages(&shader_stages)
                .vertex_input_state(&vertex_input_ci)
                .input_assembly_state(&input_assembly_ci)
                .viewport_state(&viewport_state_ci)
                .rasterization_state(&rasterization_ci)
                .multisample_state(&multisampling_ci)
                .color_blend_state(&color_blend_ci)
                .dynamic_state(&dynamic_state_ci)
                .layout(**layout)
                .render_pass(**renderpass)
                .subpass(0)
                .base_pipeline_index(0),
            device.static_pipeline_cache(),
        )
        .expect("vkCreateGraphicsPipelines")
}

#[must_use]
pub fn create_wrapped_pipeline(
    device: &Device,
    renderpass: &vkw::RenderPass,
    layout: &vkw::PipelineLayout,
    shaders: (&vkw::ShaderModule, &vkw::ShaderModule),
) -> vkw::Pipeline {
    let color_blend_attachment_disabled = vk::PipelineColorBlendAttachmentState {
        blend_enable: vk::FALSE,
        src_color_blend_factor: vk::BlendFactor::ZERO,
        dst_color_blend_factor: vk::BlendFactor::ZERO,
        color_blend_op: vk::BlendOp::ADD,
        src_alpha_blend_factor: vk::BlendFactor::ZERO,
        dst_alpha_blend_factor: vk::BlendFactor::ZERO,
        alpha_blend_op: vk::BlendOp::ADD,
        color_write_mask: vk::ColorComponentFlags::RGBA,
    };

    create_wrapped_pipeline_impl(
        device,
        renderpass,
        layout,
        shaders,
        color_blend_attachment_disabled,
    )
}

#[must_use]
pub fn create_wrapped_premultiplied_blending_pipeline(
    device: &Device,
    renderpass: &vkw::RenderPass,
    layout: &vkw::PipelineLayout,
    shaders: (&vkw::ShaderModule, &vkw::ShaderModule),
) -> vkw::Pipeline {
    let color_blend_attachment_premultiplied = vk::PipelineColorBlendAttachmentState {
        blend_enable: vk::TRUE,
        src_color_blend_factor: vk::BlendFactor::ONE,
        dst_color_blend_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        color_blend_op: vk::BlendOp::ADD,
        src_alpha_blend_factor: vk::BlendFactor::ONE,
        dst_alpha_blend_factor: vk::BlendFactor::ZERO,
        alpha_blend_op: vk::BlendOp::ADD,
        color_write_mask: vk::ColorComponentFlags::RGBA,
    };

    create_wrapped_pipeline_impl(
        device,
        renderpass,
        layout,
        shaders,
        color_blend_attachment_premultiplied,
    )
}

#[must_use]
pub fn create_wrapped_coverage_blending_pipeline(
    device: &Device,
    renderpass: &vkw::RenderPass,
    layout: &vkw::PipelineLayout,
    shaders: (&vkw::ShaderModule, &vkw::ShaderModule),
) -> vkw::Pipeline {
    let color_blend_attachment_coverage = vk::PipelineColorBlendAttachmentState {
        blend_enable: vk::TRUE,
        src_color_blend_factor: vk::BlendFactor::SRC_ALPHA,
        dst_color_blend_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        color_blend_op: vk::BlendOp::ADD,
        src_alpha_blend_factor: vk::BlendFactor::ONE,
        dst_alpha_blend_factor: vk::BlendFactor::ZERO,
        alpha_blend_op: vk::BlendOp::ADD,
        color_write_mask: vk::ColorComponentFlags::RGBA,
    };

    create_wrapped_pipeline_impl(
        device,
        renderpass,
        layout,
        shaders,
        color_blend_attachment_coverage,
    )
}

#[must_use]
pub fn create_bilinear_sampler(
    device: &Device,
    address_mode: vk::SamplerAddressMode,
) -> vkw::Sampler {
    let ci = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(address_mode)
        .address_mode_v(address_mode)
        .address_mode_w(address_mode)
        .mip_lod_bias(0.0)
        .anisotropy_enable(false)
        .max_anisotropy(0.0)
        .compare_enable(false)
        .compare_op(vk::CompareOp::NEVER)
        .min_lod(0.0)
        .max_lod(0.0)
        .border_color(vk::BorderColor::FLOAT_OPAQUE_BLACK)
        .unnormalized_coordinates(false);

    device.get_logical().create_sampler(&ci).expect("vkCreateSampler")
}

pub fn begin_render_pass(
    cmdbuf: CommandBuffer,
    render_pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    extent: vk::Extent2D,
) {
    let renderpass_bi = vk::RenderPassBeginInfo::default()
        .render_pass(render_pass)
        .framebuffer(framebuffer)
        .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent });
    cmdbuf.begin_render_pass(&renderpass_bi, vk::SubpassContents::INLINE);

    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: extent.width as f32,
        height: extent.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent };
    cmdbuf.set_viewport(0, &[viewport]);
    cmdbuf.set_scissor(0, &[scissor]);
}
