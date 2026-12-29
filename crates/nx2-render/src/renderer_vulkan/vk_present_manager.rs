//! `video_core/renderer_vulkan/vk_present_manager` (.h,.cpp) (upstream reference): the frames that pictures are put together in.
//!
//! There is no swapchain: a front end takes the picture out of the frame, as pixels or through [`crate::share`]. A frame is
//! shown until the next one is presented, and is free then. What the scheduler's ticks say stands for the `present_done`
//! fences.
//!
//! Left out: the swapchain and the copy to it, the present thread, its pacing and the present waits
//! (vk_present_manager.cpp:30-151, 173-215, 218-258, 290-303, 455-1005), HDR formats (325-328) and the storage views of frame
//! generation (320-322, 341-347, 397-420).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use std::collections::VecDeque;

use ash::vk;

use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_memory_allocator::MemoryAllocator;
use crate::vulkan_common::vulkan_wrapper as vkw;

/// `Swapchain::GetImageCount()`, which is one more than the least that the surface asks for: 3 where that is 2.
const SWAPCHAIN_IMAGE_COUNT: usize = 3;

/// `Swapchain::GetImageFormat()`: red, green, blue and alpha, a byte each, as whoever takes the pictures expects them.
pub const SWAPCHAIN_IMAGE_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

#[derive(Default)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub index: u32,
    pub format: vk::Format,
    pub image_format: vk::Format,
    // The framebuffer and the view go before the image.
    pub framebuffer: vkw::Framebuffer,
    pub image_view: vkw::ImageView,
    pub image: vkw::Image,
    /// The tick of the last submission that uses the frame.
    pub present_done: u64,
}

pub struct PresentManager {
    pub frames: Vec<Frame>,
    free_queue: VecDeque<usize>,
    shown: Option<usize>,
    image_count: usize,
    swapchain_image_count: usize,
    swapchain_image_format: vk::Format,
}

impl PresentManager {
    #[must_use]
    pub fn new() -> Self {
        // We cannot have more than 7 images in flight at any given time.
        // FRAMES_IN_FLIGHT is 8, and the cache TICKS_TO_DESTROY is 8.
        // Mali drivers will give us 6.
        let image_count = SWAPCHAIN_IMAGE_COUNT.min(7);
        let frames = (0..image_count)
            .map(|index| Frame { index: index as u32, ..Frame::default() })
            .collect();
        Self {
            frames,
            free_queue: (0..image_count).collect(),
            shown: None,
            image_count,
            swapchain_image_count: SWAPCHAIN_IMAGE_COUNT,
            swapchain_image_format: SWAPCHAIN_IMAGE_FORMAT,
        }
    }

    /// Returns the last used presentation frame
    pub fn get_render_frame(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
    ) -> usize {
        // Take the frame from the queue. Only one is shown, so there is always a free one.
        let frame = self.free_queue.pop_front().expect("a free presentation frame");

        // Wait for the presentation to be finished so all frame resources are free
        let done = self.frames[frame].present_done;
        let t_wait = nx2_gpu::perf_counters::enabled().then(std::time::Instant::now);
        scheduler.wait(state_tracker, done);
        if let Some(t) = t_wait {
            nx2_gpu::perf_counters::WAITS.present_wait_cnt.inc();
            nx2_gpu::perf_counters::WAITS.present_wait_us.add(t.elapsed().as_micros() as u64);
        }
        frame
    }

    /// Pushes a frame for presentation without stalling the GPU thread on `wait_worker()`.
    pub fn present(&mut self, frame: usize) {
        if let Some(earlier) = self.shown.replace(frame) {
            self.free_queue.push_back(earlier);
        }
    }

    /// The frame that is shown.
    pub fn shown_frame(&mut self) -> Option<&mut Frame> {
        self.shown.map(|frame| &mut self.frames[frame])
    }

    #[must_use]
    pub fn get_frame_image_format(&self, _image_view_format: vk::Format) -> vk::Format {
        self.swapchain_image_format
    }

    /// Recreates the present frame to match the provided parameters
    pub fn recreate_frame(
        &mut self,
        device: &Device,
        memory_allocator: &MemoryAllocator,
        frame: usize,
        width: u32,
        height: u32,
        image_view_format: vk::Format,
        rd: vk::RenderPass,
    ) {
        let dld = device.get_logical();
        let image_format = self.get_frame_image_format(image_view_format);
        let frame = &mut self.frames[frame];

        frame.width = width;
        frame.height = height;
        frame.format = image_view_format;
        frame.image_format = image_format;

        let image = memory_allocator
            .create_image(
                &vk::ImageCreateInfo::default()
                    .flags(
                        vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE,
                    )
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(frame.image_format)
                    .extent(vk::Extent3D { width, height, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | vk::ImageUsageFlags::COLOR_ATTACHMENT
                            | vk::ImageUsageFlags::SAMPLED,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                false,
            )
            .expect("vmaCreateImage");

        let image_view = dld
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(*image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(image_view_format)
                    .components(vk::ComponentMapping {
                        r: vk::ComponentSwizzle::IDENTITY,
                        g: vk::ComponentSwizzle::IDENTITY,
                        b: vk::ComponentSwizzle::IDENTITY,
                        a: vk::ComponentSwizzle::IDENTITY,
                    })
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
            )
            .expect("vkCreateImageView");

        let attachments = [*image_view];
        let framebuffer = dld
            .create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(rd)
                    .attachments(&attachments)
                    .width(width)
                    .height(height)
                    .layers(1),
            )
            .expect("vkCreateFramebuffer");

        frame.framebuffer = framebuffer;
        frame.image_view = image_view;
        frame.image = image;
    }

    /// Waits for the present thread to finish presenting all queued frames. There is no such thread.
    pub fn wait_present(&self) {}

    #[must_use]
    pub fn swapchain_image_count(&self) -> usize {
        self.swapchain_image_count
    }

    #[must_use]
    pub fn swapchain_image_format(&self) -> vk::Format {
        self.swapchain_image_format
    }
}
