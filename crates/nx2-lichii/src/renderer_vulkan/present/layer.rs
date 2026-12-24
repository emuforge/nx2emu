//! `video_core/renderer_vulkan/present/layer` (.h, .cpp) of Lichii.
//!
//! Left out: the upscalers (layer.cpp:74-85, 197-216), anti-aliasing (137-139, 176-185, 282-304), post-processing (141,
//! 186-196, 307-344), HDR output (`PrepareDirectSource` 91-117, 155-172), and `is_applet` (132-135), which only those read.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use ash::vk;

use super::FramebufferLayout;
use super::present_push_constants::{
    PresentPushConstants, ScreenRectVertex, make_orthographic_matrix,
};
use super::util::{
    create_wrapped_descriptor_pool, create_wrapped_descriptor_sets, create_wrapped_image,
    create_wrapped_image_view,
};
use crate::framebuffer_config::{FramebufferConfig, Rectangle, normalize_crop};
use crate::renderer_vulkan::vk_rasterizer::RasterizerVulkan;
use crate::surface::android::PixelFormat;
use crate::surface::{bytes_per_block, pixel_format_from_gpu_pixel_format};
use crate::textures::decoders::{calculate_size, unswizzle_texture};
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_memory_allocator::{MemoryAllocator, MemoryUsage};
use crate::vulkan_common::vulkan_wrapper::{self as vkw, log_warning};

fn get_bytes_per_pixel(framebuffer: &FramebufferConfig) -> u32 {
    bytes_per_block(pixel_format_from_gpu_pixel_format(framebuffer.pixel_format))
}

fn get_size_in_bytes(framebuffer: &FramebufferConfig) -> usize {
    framebuffer.stride as usize
        * framebuffer.height as usize
        * get_bytes_per_pixel(framebuffer) as usize
}

fn get_format(framebuffer: &FramebufferConfig) -> vk::Format {
    match framebuffer.pixel_format {
        PixelFormat::Rgba8888 | PixelFormat::Rgbx8888 => vk::Format::A8B8G8R8_UNORM_PACK32,
        PixelFormat::Rgb565 => vk::Format::R5G6B5_UNORM_PACK16,
        PixelFormat::Bgra8888 => vk::Format::B8G8R8A8_UNORM,
        PixelFormat::Rgba1010102 => vk::Format::A2B10G10R10_UNORM_PACK32,
        PixelFormat::RgbaFp16 => vk::Format::R16G16B16A16_SFLOAT,
        _ => {
            log_warning!("Unknown framebuffer pixel format: {}", framebuffer.pixel_format.0);
            vk::Format::A8B8G8R8_UNORM_PACK32
        }
    }
}

pub struct Layer {
    image_count: usize,
    /// They go with the pool.
    descriptor_sets: Vec<vk::DescriptorSet>,
    descriptor_pool: vkw::DescriptorPool,

    buffer: vkw::Buffer,
    raw_image_views: Vec<vkw::ImageView>,
    raw_images: Vec<vkw::Image>,
    raw_width: u32,
    raw_height: u32,
    pixel_format: PixelFormat,

    resource_ticks: Vec<u64>,
}

impl Layer {
    #[must_use]
    pub fn new(device: &Device, image_count: usize, layout: vk::DescriptorSetLayout) -> Self {
        let descriptor_pool = create_wrapped_descriptor_pool(
            device,
            image_count,
            image_count,
            &[vk::DescriptorType::COMBINED_IMAGE_SAMPLER],
        );
        let layouts = vec![layout; image_count];
        let descriptor_sets = create_wrapped_descriptor_sets(&descriptor_pool, &layouts)
            .expect("the pool was made for these sets");
        Self {
            image_count,
            descriptor_sets,
            descriptor_pool,
            buffer: vkw::Buffer::default(),
            raw_image_views: Vec::new(),
            raw_images: Vec::new(),
            raw_width: 0,
            raw_height: 0,
            pixel_format: PixelFormat::default(),
            resource_ticks: Vec::new(),
        }
    }

    /// Prepares layer descriptors and push constants.
    pub fn configure_draw(
        &mut self,
        device: &Device,
        out_push_constants: &mut PresentPushConstants,
        out_descriptor_set: &mut vk::DescriptorSet,
        rasterizer: &mut RasterizerVulkan,
        sampler: vk::Sampler,
        image_index: usize,
        framebuffer: &FramebufferConfig,
        layout: &FramebufferLayout,
    ) {
        let texture_info = rasterizer.accelerate_display(
            framebuffer,
            framebuffer.address + u64::from(framebuffer.offset),
            framebuffer.stride,
        );
        let texture_width = texture_info.map_or(framebuffer.width, |info| info.width);
        let texture_height = texture_info.map_or(framebuffer.height, |info| info.height);

        self.refresh_resources(rasterizer, framebuffer);

        // Finish any pending renderpass
        rasterizer.scheduler.request_outside_render_pass_operation_context();
        rasterizer.scheduler.wait(&mut rasterizer.state_tracker, self.resource_ticks[image_index]);

        let source_image_view = match texture_info {
            Some(info) => info.image_view,
            None => {
                self.create_raw_image(
                    device,
                    &rasterizer.memory_allocator,
                    framebuffer,
                    image_index,
                );
                self.update_raw_image(rasterizer, framebuffer, image_index);
                *self.raw_image_views[image_index]
            }
        };

        let crop_rect = normalize_crop(framebuffer, texture_width, texture_height);

        self.set_matrix_data(out_push_constants, layout);
        self.set_vertex_data(out_push_constants, layout, &crop_rect);

        self.update_descriptor_set(device, source_image_view, sampler, image_index);
        *out_descriptor_set = self.descriptor_sets[image_index];

        self.resource_ticks[image_index] = rasterizer.scheduler.current_tick();
    }

    fn create_staging_buffer(
        &mut self,
        memory_allocator: &MemoryAllocator,
        framebuffer: &FramebufferConfig,
    ) {
        let ci = vk::BufferCreateInfo::default()
            .size(self.calculate_buffer_size(framebuffer))
            .usage(
                vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::VERTEX_BUFFER
                    | vk::BufferUsageFlags::UNIFORM_BUFFER,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        self.buffer =
            memory_allocator.create_buffer(&ci, MemoryUsage::Upload).expect("vmaCreateBuffer");
    }

    fn create_raw_images(&mut self) {
        // Made on first use (create_raw_image): only framebuffers the texture cache lacks need one.
        self.resource_ticks.resize(self.image_count, 0);
        self.raw_images.resize_with(self.image_count, vkw::Image::default);
        self.raw_image_views.resize_with(self.image_count, vkw::ImageView::default);
    }

    fn create_raw_image(
        &mut self,
        device: &Device,
        memory_allocator: &MemoryAllocator,
        framebuffer: &FramebufferConfig,
        image_index: usize,
    ) {
        if self.raw_images[image_index].is_some() {
            return;
        }
        let format = get_format(framebuffer);
        let image = create_wrapped_image(
            memory_allocator,
            vk::Extent2D { width: framebuffer.width, height: framebuffer.height },
            format,
        );
        let view = create_wrapped_image_view(device, &image, format);
        self.raw_images[image_index] = image;
        self.raw_image_views[image_index] = view;
    }

    fn refresh_resources(
        &mut self,
        rasterizer: &mut RasterizerVulkan,
        framebuffer: &FramebufferConfig,
    ) {
        if framebuffer.width == self.raw_width
            && framebuffer.height == self.raw_height
            && framebuffer.pixel_format == self.pixel_format
            && !self.raw_images.is_empty()
        {
            return;
        }

        self.raw_width = framebuffer.width;
        self.raw_height = framebuffer.height;
        self.pixel_format = framebuffer.pixel_format;

        self.release_raw_images(rasterizer);
        self.create_staging_buffer(&rasterizer.memory_allocator, framebuffer);
        self.create_raw_images();
    }

    /// The destructor of C++ calls it. Here whoever drops a layer does, as it takes the scheduler.
    pub fn release_raw_images(&mut self, rasterizer: &mut RasterizerVulkan) {
        for &tick in &self.resource_ticks {
            rasterizer.scheduler.wait(&mut rasterizer.state_tracker, tick);
        }
        self.raw_image_views.clear();
        self.raw_images.clear();
        self.buffer.reset();
    }

    fn calculate_buffer_size(&self, framebuffer: &FramebufferConfig) -> u64 {
        (get_size_in_bytes(framebuffer) * self.image_count) as u64
    }

    fn get_raw_image_offset(&self, framebuffer: &FramebufferConfig, image_index: usize) -> u64 {
        (get_size_in_bytes(framebuffer) * image_index) as u64
    }

    fn set_matrix_data(&self, data: &mut PresentPushConstants, layout: &FramebufferLayout) {
        data.modelview_matrix =
            make_orthographic_matrix(layout.width as f32, layout.height as f32);
    }

    fn set_vertex_data(
        &self,
        data: &mut PresentPushConstants,
        layout: &FramebufferLayout,
        crop: &Rectangle<f32>,
    ) {
        // Map the coordinates to the screen.
        let screen = &layout.screen;
        let x = screen.left as f32;
        let y = screen.top as f32;
        let w = screen.get_width() as f32;
        let h = screen.get_height() as f32;

        data.vertices[0] = ScreenRectVertex::new(x, y, crop.left, crop.top);
        data.vertices[1] = ScreenRectVertex::new(x + w, y, crop.right, crop.top);
        data.vertices[2] = ScreenRectVertex::new(x, y + h, crop.left, crop.bottom);
        data.vertices[3] = ScreenRectVertex::new(x + w, y + h, crop.right, crop.bottom);
    }

    fn update_descriptor_set(
        &self,
        device: &Device,
        image_view: vk::ImageView,
        sampler: vk::Sampler,
        image_index: usize,
    ) {
        let image_infos = [vk::DescriptorImageInfo {
            sampler,
            image_view,
            image_layout: vk::ImageLayout::GENERAL,
        }];

        let sampler_write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_sets[image_index])
            .dst_binding(0)
            .dst_array_element(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&image_infos);

        device.get_logical().update_descriptor_sets(&[sampler_write], &[]);
    }

    fn update_raw_image(
        &mut self,
        rasterizer: &mut RasterizerVulkan,
        framebuffer: &FramebufferConfig,
        image_index: usize,
    ) {
        let image_offset = self.get_raw_image_offset(framebuffer, image_index);

        let framebuffer_addr = framebuffer.address + u64::from(framebuffer.offset);

        const BLOCK_HEIGHT_LOG2: u32 = 4;
        let bytes_per_pixel = get_bytes_per_pixel(framebuffer);
        let linear_size = get_size_in_bytes(framebuffer);
        let tiled_size = calculate_size(
            true,
            bytes_per_pixel,
            framebuffer.stride,
            framebuffer.height,
            1,
            BLOCK_HEIGHT_LOG2,
            0,
        );
        if framebuffer_addr != 0 {
            // C++ reads guest memory in place. Here nothing refers to it, so it is copied out.
            let mut tiled = vec![0; tiled_size];
            rasterizer.device_memory.read_block_unsafe(framebuffer_addr, &mut tiled);
            let begin = image_offset as usize;
            unswizzle_texture(
                &mut self.buffer.mapped_mut()[begin..begin + linear_size],
                &tiled,
                bytes_per_pixel,
                framebuffer.width,
                framebuffer.height,
                1,
                BLOCK_HEIGHT_LOG2,
                0,
                1,
                framebuffer.native_tiling,
            );
            // Ensure host writes are visible before the GPU copy.
            self.buffer.flush();
        }

        let copy = vk::BufferImageCopy {
            buffer_offset: image_offset,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D {
                width: framebuffer.width,
                height: framebuffer.height,
                depth: 1,
            },
        };
        let image = *self.raw_images[image_index];
        let buffer = *self.buffer;
        rasterizer.scheduler.record(move |cmdbuf| {
            let base_barrier = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            let read_barrier = base_barrier
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let write_barrier = base_barrier
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL);

            cmdbuf.pipeline_barrier_image(
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &read_barrier,
            );
            cmdbuf.copy_buffer_to_image(
                buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
            cmdbuf.pipeline_barrier_image(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &write_barrier,
            );
        });
    }
}
