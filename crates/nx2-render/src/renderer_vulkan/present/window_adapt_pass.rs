//! `video_core/renderer_vulkan/present/window_adapt_pass` (.h,.cpp) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use ash::vk;

use super::FramebufferLayout;
use super::filters::words;
use super::layer::Layer;
use super::present_push_constants::PresentPushConstants;
use super::util::{
    begin_render_pass, create_wrapped_coverage_blending_pipeline,
    create_wrapped_descriptor_set_layout, create_wrapped_pipeline,
    create_wrapped_premultiplied_blending_pipeline, create_wrapped_render_pass,
};
use crate::framebuffer_config::{BlendMode, FramebufferConfig};
use crate::renderer_vulkan::vk_rasterizer::RasterizerVulkan;
use crate::renderer_vulkan::vk_shader_util::build_shader;
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_wrapper as vkw;

/// `VULKAN_PRESENT_VERT_SPV`, from `shaders/vulkan_present.vert`.
const VULKAN_PRESENT_VERT_SPV: &[u8] = include_bytes!("shaders/vulkan_present.vert.spv");

/// `Settings::values.bg_red`, `bg_green` and `bg_blue`
const BACKGROUND: [u8; 3] = [0, 0, 0];

pub struct WindowAdaptPass {
    coverage_pipeline: vkw::Pipeline,
    premultiplied_pipeline: vkw::Pipeline,
    opaque_pipeline: vkw::Pipeline,
    render_pass: vkw::RenderPass,
    fragment_shader: vkw::ShaderModule,
    vertex_shader: vkw::ShaderModule,
    sampler: vkw::Sampler,
    pipeline_layout: vkw::PipelineLayout,
    descriptor_set_layout: vkw::DescriptorSetLayout,
}

impl WindowAdaptPass {
    #[must_use]
    pub fn new(
        device: &Device,
        frame_format: vk::Format,
        sampler: vkw::Sampler,
        fragment_shader: vkw::ShaderModule,
    ) -> Self {
        let descriptor_set_layout = create_wrapped_descriptor_set_layout(
            device,
            &[vk::DescriptorType::COMBINED_IMAGE_SAMPLER],
            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
        );
        let pipeline_layout = Self::create_pipeline_layout(device, &descriptor_set_layout);
        let vertex_shader = build_shader(device, &words(VULKAN_PRESENT_VERT_SPV));
        let render_pass =
            create_wrapped_render_pass(device, frame_format, vk::ImageLayout::UNDEFINED);
        // `CreatePipelines`
        let shaders = (&vertex_shader, &fragment_shader);
        let opaque_pipeline =
            create_wrapped_pipeline(device, &render_pass, &pipeline_layout, shaders);
        let premultiplied_pipeline = create_wrapped_premultiplied_blending_pipeline(
            device,
            &render_pass,
            &pipeline_layout,
            shaders,
        );
        let coverage_pipeline = create_wrapped_coverage_blending_pipeline(
            device,
            &render_pass,
            &pipeline_layout,
            shaders,
        );
        Self {
            coverage_pipeline,
            premultiplied_pipeline,
            opaque_pipeline,
            render_pass,
            fragment_shader,
            vertex_shader,
            sampler,
            pipeline_layout,
            descriptor_set_layout,
        }
    }

    /// Draws the layers into framebuffer.
    pub fn draw(
        &self,
        device: &Device,
        rasterizer: &mut RasterizerVulkan,
        image_index: usize,
        layers: &mut [Layer],
        configs: &[FramebufferConfig],
        layout: &FramebufferLayout,
        framebuffer: vk::Framebuffer,
        extent: vk::Extent2D,
    ) {
        let host_framebuffer = framebuffer;
        let renderpass = *self.render_pass;
        let graphics_pipeline_layout = *self.pipeline_layout;
        let render_area = extent;

        let layer_count = configs.len();
        let mut push_constants = vec![PresentPushConstants::default(); layer_count];
        let mut descriptor_sets = vec![vk::DescriptorSet::null(); layer_count];
        let mut graphics_pipelines = vec![vk::Pipeline::null(); layer_count];

        for (i, (config, layer)) in configs.iter().zip(layers).enumerate() {
            graphics_pipelines[i] = match config.blending {
                BlendMode::Opaque => *self.opaque_pipeline,
                BlendMode::Premultiplied => *self.premultiplied_pipeline,
                BlendMode::Coverage => *self.coverage_pipeline,
            };

            layer.configure_draw(
                device,
                &mut push_constants[i],
                &mut descriptor_sets[i],
                rasterizer,
                *self.sampler,
                image_index,
                config,
                layout,
            );
        }

        rasterizer.scheduler.record(move |cmdbuf| {
            let [bg_red, bg_green, bg_blue] = BACKGROUND.map(|value| f32::from(value) / 255.0);
            let clear_attachment = vk::ClearAttachment {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                color_attachment: 0,
                clear_value: vk::ClearValue {
                    color: vk::ClearColorValue { float32: [bg_red, bg_green, bg_blue, 1.0] },
                },
            };
            let clear_rect = vk::ClearRect {
                rect: vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: render_area },
                base_array_layer: 0,
                layer_count: 1,
            };

            begin_render_pass(cmdbuf, renderpass, host_framebuffer, render_area);
            cmdbuf.clear_attachments(&[clear_attachment], &[clear_rect]);

            for i in 0..layer_count {
                cmdbuf.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, graphics_pipelines[i]);
                cmdbuf.push_constants(
                    graphics_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX,
                    &push_constants[i],
                );
                cmdbuf.bind_descriptor_sets(
                    vk::PipelineBindPoint::GRAPHICS,
                    graphics_pipeline_layout,
                    0,
                    &[descriptor_sets[i]],
                    &[],
                );
                cmdbuf.draw(4, 1, 0, 0);
            }

            cmdbuf.end_render_pass();
        });
        rasterizer.scheduler.invalidate_state(&mut rasterizer.state_tracker);
    }

    #[must_use]
    pub fn get_descriptor_set_layout(&self) -> vk::DescriptorSetLayout {
        *self.descriptor_set_layout
    }

    #[must_use]
    pub fn get_render_pass(&self) -> vk::RenderPass {
        *self.render_pass
    }

    fn create_pipeline_layout(
        device: &Device,
        descriptor_set_layout: &vkw::DescriptorSetLayout,
    ) -> vkw::PipelineLayout {
        let ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<PresentPushConstants>() as u32,
        }];
        let set_layouts = [**descriptor_set_layout];

        device
            .get_logical()
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&ranges),
            )
            .expect("vkCreatePipelineLayout")
    }
}
