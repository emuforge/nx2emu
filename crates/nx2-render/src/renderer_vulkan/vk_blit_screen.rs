//! `video_core/renderer_vulkan/vk_blit_screen` (.h,.cpp) (upstream reference).
//!
//! Left out: HDR output (vk_blit_screen.cpp:45-58, 176-177, 213-284), the scaling filters other than the default (60-101),
//! `PrepareFrame` for frame generation (104-120), the storage frames (145, 156-159), and `CreateFramebuffer` for captures
//! (189-207, 286-299).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: Copyright 2024 Torzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use ash::vk;

use super::present::FramebufferLayout;
use super::present::filters::make_bilinear;
use super::present::layer::Layer;
use super::present::window_adapt_pass::WindowAdaptPass;
use crate::framebuffer_config::FramebufferConfig;
use crate::renderer_vulkan::vk_present_manager::PresentManager;
use crate::renderer_vulkan::vk_rasterizer::RasterizerVulkan;
use crate::vulkan_common::vulkan_device::Device;

pub struct BlitScreen {
    image_count: usize,
    image_index: usize,
    swapchain_view_format: vk::Format,

    window_adapt: Option<Box<WindowAdaptPass>>,
    layers: Vec<Layer>,
}

impl BlitScreen {
    #[must_use]
    pub fn new() -> Self {
        Self {
            image_count: 1,
            image_index: 0,
            swapchain_view_format: vk::Format::B8G8R8A8_UNORM,
            window_adapt: None,
            layers: Vec::new(),
        }
    }

    fn wait_idle(
        &self,
        device: &Device,
        rasterizer: &mut RasterizerVulkan,
        present_manager: &PresentManager,
    ) {
        present_manager.wait_present();
        rasterizer.scheduler.finish(&mut rasterizer.state_tracker);
        let _ = device.get_logical().wait_idle();
    }

    /// `layers.clear()`, with what the destructor of a layer does.
    pub fn clear_layers(&mut self, rasterizer: &mut RasterizerVulkan) {
        for mut layer in self.layers.drain(..) {
            layer.release_raw_images(rasterizer);
        }
    }

    fn set_window_adapt_pass(&mut self, device: &Device, rasterizer: &mut RasterizerVulkan) {
        self.clear_layers(rasterizer);
        self.window_adapt = Some(make_bilinear(device, self.swapchain_view_format));
    }

    /// The render pass of the frame's framebuffer.
    fn frame_render_pass(&self) -> vk::RenderPass {
        self.window_adapt.as_ref().expect("the window adapt pass").get_render_pass()
    }

    /// Composites layers into a frame.
    pub fn draw_to_frame(
        &mut self,
        device: &Device,
        rasterizer: &mut RasterizerVulkan,
        present_manager: &mut PresentManager,
        frame: usize,
        framebuffers: &[FramebufferConfig],
        layout: &FramebufferLayout,
        current_swapchain_image_count: usize,
        current_swapchain_view_format: vk::Format,
    ) {
        let mut resource_update_required = false;
        let mut presentation_recreate_required = false;

        if self.window_adapt.is_none() {
            resource_update_required = true;
        }

        if self.image_count != current_swapchain_image_count {
            resource_update_required = true;
            self.image_count = current_swapchain_image_count;
        }

        let image_format = present_manager.get_frame_image_format(current_swapchain_view_format);
        let current = &present_manager.frames[frame];
        if self.swapchain_view_format != current_swapchain_view_format
            || current.format != current_swapchain_view_format
            || current.image_format != image_format
            || layout.width != current.width
            || layout.height != current.height
        {
            resource_update_required = true;
            presentation_recreate_required = true;
            self.swapchain_view_format = current_swapchain_view_format;
        }

        if resource_update_required {
            self.wait_idle(device, rasterizer, present_manager);
            self.set_window_adapt_pass(device, rasterizer);

            if presentation_recreate_required {
                present_manager.recreate_frame(
                    device,
                    &rasterizer.memory_allocator,
                    frame,
                    layout.width,
                    layout.height,
                    self.swapchain_view_format,
                    self.frame_render_pass(),
                );
            }

            self.image_index = 0;
        }

        if self.layers.len() != framebuffers.len() {
            self.clear_layers(rasterizer);
            let set_layout = self
                .window_adapt
                .as_ref()
                .expect("the window adapt pass")
                .get_descriptor_set_layout();
            for _ in framebuffers {
                self.layers.push(Layer::new(device, self.image_count, set_layout));
            }
        }

        let current = &present_manager.frames[frame];
        self.window_adapt.as_ref().expect("the window adapt pass").draw(
            device,
            rasterizer,
            self.image_index,
            &mut self.layers,
            framebuffers,
            layout,
            *current.framebuffer,
            vk::Extent2D { width: current.width, height: current.height },
        );

        self.image_index += 1;
        if self.image_index >= self.image_count {
            self.image_index = 0;
        }
    }
}
