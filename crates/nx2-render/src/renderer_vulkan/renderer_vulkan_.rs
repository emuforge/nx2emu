//! `video_core/renderer_vulkan/renderer_vulkan` (.h,.cpp) (upstream reference), and the messenger of
//! `video_core/vulkan_common/vulkan_debug_callback.cpp`.
//!
//! There is no window: the pictures stay in the present manager's frames, and [`crate::renderer`] hands them on.
//!
//! Left out: the surface and HDR output (renderer_vulkan.cpp:121-146, 322-323, 415-478), turbo mode (229-232), `device_info`
//! for a user interface (238-272), captures of applets and screenshots (307-316, 526-605), frame generation, DLSS and
//! post-processing wherever they are, and the frame trace's times (392-412). Of vulkan_debug_callback.cpp the address map
//! (104-153, 174-194), the GPU logger (15-24, 80-99) and what is for Android (32-57).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use std::sync::Arc;

use ash::vk;
use nx2_gpu::SparseRegions;

use super::present::FramebufferLayout;
use super::present::util::{create_wrapped_buffer, download_color_image};
use super::vk_blit_screen::BlitScreen;
use super::vk_present_manager::PresentManager;
use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::common::settings;
use crate::framebuffer_config::{FramebufferConfig, Rectangle};
use crate::rasterizer_interface::Gpu;
use crate::renderer::{Error, Messages, Named, Options};
use crate::renderer_vulkan::vk_rasterizer::{RasterizerVulkan, render_trace};
use crate::renderer_vulkan::vk_scheduler::{FrameMark, Scheduler};
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_memory_allocator::{MemoryAllocator, MemoryUsage};
use crate::vulkan_common::vulkan_wrapper::vulkan_instance::{WindowSystemType, create_instance};
use crate::vulkan_common::vulkan_wrapper::{
    DebugUtilsMessenger, Instance, PhysicalDevice, log_error, log_info,
};

#[must_use]
pub fn get_readable_version(version: u32) -> String {
    format!(
        "{}.{}.{}",
        vk::api_version_major(version),
        vk::api_version_minor(version),
        vk::api_version_patch(version)
    )
}

#[must_use]
pub fn get_driver_version(device: &Device) -> String {
    // Extracted from
    // https://github.com/SaschaWillems/vulkan.gpuinfo.org/blob/5dddea46ea1120b0df14eef8f15ff8e318e35462/functions.php#L308-L314
    let version = device.get_driver_version();

    if device.get_driver_id() == vk::DriverId::NVIDIA_PROPRIETARY {
        let major = (version >> 22) & 0x3ff;
        let minor = (version >> 14) & 0x0ff;
        let secondary = (version >> 6) & 0x0ff;
        let tertiary = version & 0x003f;
        return format!("{major}.{minor}.{secondary}.{tertiary}");
    }
    if device.get_driver_id() == vk::DriverId::INTEL_PROPRIETARY_WINDOWS {
        let major = version >> 14;
        let minor = version & 0x3fff;
        return format!("{major}.{minor}");
    }
    get_readable_version(version)
}

/// `video_core/vulkan_common/vulkan_debug_callback.cpp`
mod vulkan_debug_callback {
    use std::ffi::{CStr, c_void};

    use super::{DebugUtilsMessenger, Error, Instance, Messages, Named, vk};
    use crate::vulkan_common::vulkan_wrapper::{log_error, log_info, log_warning};

    unsafe extern "system" fn debug_util_callback(
        severity: vk::DebugUtilsMessageSeverityFlagsEXT,
        _type: vk::DebugUtilsMessageTypeFlagsEXT,
        data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
        user_data: *mut c_void,
    ) -> vk::Bool32 {
        // SAFETY: the driver hands over a structure that is valid for this call.
        let data = unsafe { &*data };
        // Skip logging known false-positive validation errors
        match data.message_id_number.cast_unsigned() {
            0x682a_878a // VUID-vkCmdBindVertexBuffers2EXT-pBuffers-parameter
            | 0x99fb_7dfd // UNASSIGNED-RequiredParameter (vkCmdBindVertexBuffers2EXT pBuffers[0])
            | 0xe861_6bf2 // Bound VkDescriptorSet 0x0[] was destroyed. Likely push_descriptor related
            | 0x1608_dec0 // Image layout in vkUpdateDescriptorSet doesn't match descriptor use
            | 0x5536_2756 // Descriptor binding and framebuffer attachment overlap
            => return vk::FALSE,
            _ => {}
        }
        if data.p_message.is_null() {
            return vk::FALSE;
        }
        // SAFETY: a text that ends in 0, valid for this call.
        let message = unsafe { CStr::from_ptr(data.p_message) }.to_string_lossy();
        if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
            log_error!("{message}");
        } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
            log_warning!("{message}");
        } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::INFO) {
            log_info!("{message}");
        }
        // The programs for developers ask for errors and warnings themselves.
        if severity.intersects(
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
        ) {
            // SAFETY: `RendererVulkan` keeps the messages for longer than the messenger.
            unsafe { &*user_data.cast::<Messages>() }.push(message.into_owned());
        }
        vk::FALSE
    }

    /// `messages` has to live for as long as the messenger.
    pub fn create_debug_utils_callback(
        instance: &Instance,
        messages: &Messages,
    ) -> Result<DebugUtilsMessenger, Error> {
        instance
            .create_debug_utils_messenger(
                &vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(
                        vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                            | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                            | vk::DebugUtilsMessageSeverityFlagsEXT::INFO
                            | vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE,
                    )
                    .message_type(
                        vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                            | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                            | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                    )
                    .pfn_user_callback(Some(debug_util_callback))
                    .user_data(std::ptr::from_ref(messages).cast_mut().cast()),
            )
            .named("vkCreateDebugUtilsMessengerEXT")
    }
}

/// `Settings::values.vulkan_device` is a part of the card's name here. Without one it is the first device, as in C++.
pub fn create_device(instance: &Instance, card: Option<&str>) -> Result<Device, Error> {
    let dld = instance.dispatch();
    let devices = instance.enumerate_physical_devices().named("vkEnumeratePhysicalDevices")?;
    let name = |device: &vk::PhysicalDevice| {
        let properties = PhysicalDevice::new(*device, dld).get_properties();
        properties.device_name_as_c_str().unwrap_or_default().to_string_lossy().into_owned()
    };
    let is_wanted = |device: &&vk::PhysicalDevice| {
        card.is_none_or(|card| name(device).to_lowercase().contains(&card.to_lowercase()))
    };
    let Some(&device) = devices.iter().find(is_wanted) else {
        log_error!("Invalid device {card:?}!");
        let cards = devices.iter().map(|device| (name(device), Vec::new())).collect();
        return Err(Error::NoCard { wanted: card.map(str::to_owned), cards });
    };
    let physical_device = PhysicalDevice::new(device, dld);
    Device::new(instance.handle(), physical_device, vk::SurfaceKHR::null(), dld)
        .named("vkCreateDevice")
}

/// The window's `FramebufferLayout`. Without a window it is as large as what the first layer shows, and larger at a
/// resolution above the console's, so that no filter takes pixels away.
fn get_framebuffer_layout(
    framebuffers: &[FramebufferConfig],
    current: Option<(u32, u32)>,
) -> FramebufferLayout {
    let (width, height) = match framebuffers.first() {
        Some(framebuffer) if framebuffer.crop_rect.is_empty() => {
            (framebuffer.width, framebuffer.height)
        }
        Some(framebuffer) => (
            framebuffer.crop_rect.get_width().cast_unsigned(),
            framebuffer.crop_rect.get_height().cast_unsigned(),
        ),
        // `Layout::MinimumSize::Undocked`
        None => current.unwrap_or((1280, 720)),
    };
    let resolution = &settings::values.resolution_info;
    let (width, height) = if framebuffers.is_empty() || resolution.downscale {
        (width, height)
    } else {
        (resolution.scale_up(width), resolution.scale_up(height))
    };
    FramebufferLayout {
        width,
        height,
        screen: Rectangle {
            left: 0,
            top: 0,
            right: width.cast_signed(),
            bottom: height.cast_signed(),
        },
    }
}

/// The fields go in this order: the device is the last but for its instance.
pub struct RendererVulkan {
    pub blit_swapchain: BlitScreen,
    pub present_manager: PresentManager,
    pub rasterizer: Box<RasterizerVulkan>,
    pub device: Arc<Device>,
    debug_messenger: DebugUtilsMessenger,
    pub messages: Arc<Messages>,
    trace_frame: u64,
    instance: Instance,
}

impl RendererVulkan {
    pub fn new(
        options: &Options,
        gpu: Gpu,
        device_memory: Arc<MaxwellDeviceMemoryManager>,
        sparse_regions: Arc<SparseRegions>,
    ) -> Result<Self, Error> {
        // Create raw Vulkan instance first
        let instance =
            create_instance(vk::API_VERSION_1_1, WindowSystemType::Headless, options.validation)
                .map_err(|why| Error::NoVulkan(why.to_string()))?;
        if options.validation {
            // SAFETY: the instance's library is loaded.
            let layers = unsafe { instance.dispatch().entry.enumerate_instance_layer_properties() }
                .named("vkEnumerateInstanceLayerProperties")?;
            let wanted = c"VK_LAYER_KHRONOS_validation";
            if !layers.iter().any(|layer| layer.layer_name_as_c_str() == Ok(wanted)) {
                return Err(Error::NoValidation);
            }
        }
        // Create debug messenger if debug is enabled
        let messages = Arc::<Messages>::default();
        let debug_messenger = if options.validation && instance.dispatch().has_debug_utils {
            vulkan_debug_callback::create_debug_utils_callback(&instance, &messages)?
        } else {
            DebugUtilsMessenger::default()
        };
        let device = Arc::new(create_device(&instance, options.card.as_deref())?);
        let memory_allocator = Arc::new(MemoryAllocator::new(Arc::clone(&device)));
        let mut state_tracker = StateTracker::new();
        let scheduler = Scheduler::new(&device, &mut state_tracker);
        let present_manager = PresentManager::new();
        let blit_swapchain = BlitScreen::new();
        let mut rasterizer = Box::new(RasterizerVulkan::new(
            gpu,
            device_memory,
            Arc::clone(&device),
            memory_allocator,
            state_tracker,
            scheduler,
            sparse_regions,
        ));
        rasterizer.ensure_null_buffer_address();
        rasterizer.start_render_follower();
        let this = Self {
            blit_swapchain,
            present_manager,
            rasterizer,
            device,
            debug_messenger,
            messages,
            trace_frame: 0,
            instance,
        };
        this.report();
        Ok(this)
    }

    /// `GetDeviceVendor`, with the card's name.
    #[must_use]
    pub fn get_device_name(&self) -> String {
        format!(
            "{} ({} {})",
            self.device.get_model_name(),
            self.device.get_driver_name(),
            get_driver_version(&self.device)
        )
    }

    pub fn composite(&mut self, framebuffers: &[FramebufferConfig]) {
        let frame = self.composite_for_present(framebuffers);
        self.flush_composite(frame);
        self.rasterizer.tick_frame();
    }

    /// Records compositing into a presentation frame and marks it shown without flushing or
    /// running `tick_frame()` yet, so `present()` can append share/DMA-BUF staging into the same
    /// Vulkan submission and run `tick_frame()` asynchronously afterward without draining.
    pub fn composite_for_present(&mut self, framebuffers: &[FramebufferConfig]) -> usize {
        let Self { blit_swapchain, present_manager, rasterizer, device, trace_frame, .. } = self;
        rasterizer.drain_render_follower();
        let current = present_manager.shown_frame().map(|frame| (frame.width, frame.height));
        let frame = present_manager
            .get_render_frame(&mut rasterizer.scheduler, &mut rasterizer.state_tracker);

        rasterizer.scheduler.request_outside_render_pass_operation_context();
        let layout = get_framebuffer_layout(framebuffers, current);
        let image_count = present_manager.swapchain_image_count();
        let view_format = present_manager.swapchain_image_format();
        blit_swapchain.draw_to_frame(
            device,
            rasterizer,
            present_manager,
            frame,
            framebuffers,
            &layout,
            image_count,
            view_format,
        );

        let mark = rasterizer.scheduler.next_frame_mark();
        if mark != FrameMark::None {
            *trace_frame += 1;
            rasterizer.scheduler.mark_frame_end(*trace_frame, mark);
        }
        present_manager.present(frame);
        frame
    }

    /// Flushes a frame recorded by [`Self::composite_for_present`] when share/DMA-BUF staging did
    /// not already flush the command buffer.
    pub fn flush_composite(&mut self, frame: usize) {
        let tick = self.rasterizer.scheduler.flush(&mut self.rasterizer.state_tracker);
        self.present_manager.frames[frame].present_done = tick;
    }

    /// The part of `RenderToBuffer` that reads a frame back, for the frame that is shown: its width, its height and its pixels.
    pub fn read_shown_frame(&mut self) -> Option<(u32, u32, Vec<u8>)> {
        let Self { present_manager, rasterizer, .. } = self;
        rasterizer.drain_render_follower();
        let frame = present_manager.shown_frame()?;
        let (width, height, image) = (frame.width, frame.height, *frame.image);
        let size = width as usize * height as usize * 4;
        let dst_buffer = create_wrapped_buffer(
            &rasterizer.memory_allocator,
            size as vk::DeviceSize,
            MemoryUsage::Download,
        );
        let buffer = *dst_buffer;

        rasterizer.scheduler.request_outside_render_pass_operation_context();
        rasterizer.scheduler.record(move |cmdbuf| {
            download_color_image(
                cmdbuf,
                image,
                buffer,
                vk::Extent3D { width, height, depth: 1 },
                0,
            );
        });

        // Ensure the copy is fully completed before saving the capture
        rasterizer.scheduler.finish(&mut rasterizer.state_tracker);

        // Copy backing image data to the capture buffer
        dst_buffer.invalidate();
        Some((width, height, dst_buffer.mapped()[..size].to_vec()))
    }

    fn report(&self) {
        let device = &self.device;
        let api_version = get_readable_version(device.api_version());
        let available_vram = device.get_device_local_memory() as f64 / f64::from(1 << 30);

        log_info!("Driver: {} {}", device.get_vendor_name(), get_driver_version(device));
        log_info!("Device: {}", device.get_model_name());
        log_info!("Vulkan: {api_version}");
        log_info!("Available VRAM: {available_vram:.2} GiB");
        if render_trace::enabled() {
            log_info!("Render trace enabled: interval=600 frames");
        }
    }
}

impl Drop for RendererVulkan {
    fn drop(&mut self) {
        self.rasterizer.stop_render_follower();
        self.rasterizer.scheduler.register_on_submit(Box::new(|| {}));
        let _ = self.device.get_logical().wait_idle();
        self.blit_swapchain.clear_layers(&mut self.rasterizer);
    }
}
