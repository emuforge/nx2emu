//! The upstream reference: `video_core/vulkan_common/vulkan_wrapper.h`, `vulkan_wrapper.cpp`, and in [`vulkan_instance`] `vulkan_instance.h`,
//! `vulkan_instance.cpp`.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! The function tables are those of `ash`. They live as long as the program does (`&'static`), so that handles and command
//! buffers can be copied into closures as in C++, where they carry a plain reference.

use std::ffi::{CStr, CString, c_void};
use std::ops::Deref;
use std::sync::Arc;

pub use ash::prelude::VkResult;
use ash::vk::Handle as _;
use ash::{ext, khr, vk};

use super::vma;

/// `LOG_INFO(Render_Vulkan, ..)`
macro_rules! log_info {
    ($($text:tt)*) => { eprintln!("[Render.Vulkan] {}", format_args!($($text)*)) };
}
/// `LOG_WARNING(Render_Vulkan, ..)`
macro_rules! log_warning {
    ($($text:tt)*) => { eprintln!("[Render.Vulkan] warning: {}", format_args!($($text)*)) };
}
/// `LOG_ERROR(Render_Vulkan, ..)` and `LOG_CRITICAL(Render_Vulkan, ..)`
macro_rules! log_error {
    ($($text:tt)*) => { eprintln!("[Render.Vulkan] error: {}", format_args!($($text)*)) };
}
pub(crate) use {log_error, log_info, log_warning};

pub const PIPELINE_STAGE_GRAPHICS_COMPUTE: vk::PipelineStageFlags =
    vk::PipelineStageFlags::from_raw(
        vk::PipelineStageFlags::ALL_GRAPHICS.as_raw()
            | vk::PipelineStageFlags::COMPUTE_SHADER.as_raw(),
    );

pub const PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER: vk::PipelineStageFlags =
    vk::PipelineStageFlags::from_raw(
        PIPELINE_STAGE_GRAPHICS_COMPUTE.as_raw() | vk::PipelineStageFlags::TRANSFER.as_raw(),
    );

pub const PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER_HOST: vk::PipelineStageFlags =
    vk::PipelineStageFlags::from_raw(
        PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER.as_raw() | vk::PipelineStageFlags::HOST.as_raw(),
    );

pub const PIPELINE_STAGE_HOST: vk::PipelineStageFlags = vk::PipelineStageFlags::HOST;

/// Table holding Vulkan instance function pointers.
pub struct InstanceDispatch {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub debug_utils: ext::debug_utils::Instance,
    pub surface: khr::surface::Instance,
    /// Only when the instance has the extension: a loader may return entry points of extensions that it did not enable.
    pub get_surface_capabilities2: Option<khr::get_surface_capabilities2::Instance>,
    /// The version that the instance was made with.
    pub version: u32,
    pub has_debug_utils: bool,
}

/// Table holding Vulkan device function pointers.
///
/// A function of an extension that the device does not have panics when it is called. Those that the upstream reference loads under a second
/// name, or asks for before it calls them, are `Option`s.
pub struct DeviceDispatch {
    pub instance: &'static InstanceDispatch,
    pub device: ash::Device,
    pub color_write_enable: ext::color_write_enable::Device,
    pub conditional_rendering: ext::conditional_rendering::Device,
    pub depth_bias_control: ext::depth_bias_control::Device,
    pub descriptor_buffer: ext::descriptor_buffer::Device,
    pub extended_dynamic_state: ext::extended_dynamic_state::Device,
    pub extended_dynamic_state2: ext::extended_dynamic_state2::Device,
    pub extended_dynamic_state3: ext::extended_dynamic_state3::Device,
    pub external_memory_fd: khr::external_memory_fd::Device,
    pub hdr_metadata: ext::hdr_metadata::Device,
    pub line_rasterization: ext::line_rasterization::Device,
    pub mesh_shader: ext::mesh_shader::Device,
    pub pipeline_executable_properties: khr::pipeline_executable_properties::Device,
    pub push_descriptor: khr::push_descriptor::Device,
    pub swapchain: khr::swapchain::Device,
    pub transform_feedback: ext::transform_feedback::Device,
    pub vertex_input_dynamic_state: ext::vertex_input_dynamic_state::Device,
    /// Only when the instance has the extension.
    pub debug_utils: Option<ext::debug_utils::Device>,

    pub vk_get_device_fault_info_ext: Option<vk::PFN_vkGetDeviceFaultInfoEXT>,
    pub vk_wait_for_present_khr: Option<vk::PFN_vkWaitForPresentKHR>,
    pub vk_get_semaphore_counter_value: Option<vk::PFN_vkGetSemaphoreCounterValue>,
    pub vk_wait_semaphores: Option<vk::PFN_vkWaitSemaphores>,
    pub vk_reset_query_pool: Option<vk::PFN_vkResetQueryPool>,
    pub vk_cmd_draw_indirect_count: Option<vk::PFN_vkCmdDrawIndirectCount>,
    pub vk_cmd_draw_indexed_indirect_count: Option<vk::PFN_vkCmdDrawIndexedIndirectCount>,
    pub vk_cmd_pipeline_barrier2: Option<vk::PFN_vkCmdPipelineBarrier2>,
    pub vk_queue_submit2: Option<vk::PFN_vkQueueSubmit2>,
    pub vk_create_render_pass2: Option<vk::PFN_vkCreateRenderPass2>,
}

/// `Load(VkDevice, DeviceDispatch&)`
fn load(instance: &'static InstanceDispatch, device: ash::Device) -> DeviceDispatch {
    let raw = &instance.instance;
    let handle = device.handle();
    let find = |names: &[&CStr]| -> vk::PFN_vkVoidFunction {
        names.iter().find_map(|name| {
            // SAFETY: the device is alive and the name ends in 0.
            unsafe { raw.get_device_proc_addr(handle, name.as_ptr()) }
        })
    };
    /// A function pointer under its own type.
    ///
    /// # Safety
    /// `T` is the type of the function that was asked for.
    unsafe fn proc_<T: Copy>(function: vk::PFN_vkVoidFunction) -> Option<T> {
        const { assert!(size_of::<T>() == size_of::<unsafe extern "system" fn()>()) };
        // SAFETY: both are function pointers of the same size, and the caller names the right type.
        function.map(|function| unsafe { std::mem::transmute_copy(&function) })
    }
    // SAFETY: each field has the type of the function that is looked for.
    unsafe {
        DeviceDispatch {
            color_write_enable: ext::color_write_enable::Device::new(raw, &device),
            conditional_rendering: ext::conditional_rendering::Device::new(raw, &device),
            depth_bias_control: ext::depth_bias_control::Device::new(raw, &device),
            descriptor_buffer: ext::descriptor_buffer::Device::new(raw, &device),
            extended_dynamic_state: ext::extended_dynamic_state::Device::new(raw, &device),
            extended_dynamic_state2: ext::extended_dynamic_state2::Device::new(raw, &device),
            extended_dynamic_state3: ext::extended_dynamic_state3::Device::new(raw, &device),
            external_memory_fd: khr::external_memory_fd::Device::new(raw, &device),
            hdr_metadata: ext::hdr_metadata::Device::new(raw, &device),
            line_rasterization: ext::line_rasterization::Device::new(raw, &device),
            mesh_shader: ext::mesh_shader::Device::new(raw, &device),
            pipeline_executable_properties: khr::pipeline_executable_properties::Device::new(
                raw, &device,
            ),
            push_descriptor: khr::push_descriptor::Device::new(raw, &device),
            swapchain: khr::swapchain::Device::new(raw, &device),
            transform_feedback: ext::transform_feedback::Device::new(raw, &device),
            vertex_input_dynamic_state: ext::vertex_input_dynamic_state::Device::new(raw, &device),
            debug_utils: instance
                .has_debug_utils
                .then(|| ext::debug_utils::Device::new(raw, &device)),
            vk_get_device_fault_info_ext: proc_(find(&[c"vkGetDeviceFaultInfoEXT"])),
            vk_wait_for_present_khr: proc_(find(&[c"vkWaitForPresentKHR"])),
            // Support for timeline semaphores is mandatory in Vulkan 1.2
            vk_get_semaphore_counter_value: proc_(find(&[
                c"vkGetSemaphoreCounterValue",
                c"vkGetSemaphoreCounterValueKHR",
            ])),
            vk_wait_semaphores: proc_(find(&[c"vkWaitSemaphores", c"vkWaitSemaphoresKHR"])),
            // Support for host query reset is mandatory in Vulkan 1.2
            vk_reset_query_pool: proc_(find(&[c"vkResetQueryPool", c"vkResetQueryPoolEXT"])),
            // Support for draw indirect with count is optional in Vulkan 1.2
            vk_cmd_draw_indirect_count: proc_(find(&[
                c"vkCmdDrawIndirectCount",
                c"vkCmdDrawIndirectCountKHR",
            ])),
            vk_cmd_draw_indexed_indirect_count: proc_(find(&[
                c"vkCmdDrawIndexedIndirectCount",
                c"vkCmdDrawIndexedIndirectCountKHR",
            ])),
            // Synchronization2 is core in Vulkan 1.3, otherwise requires VK_KHR_synchronization2
            vk_cmd_pipeline_barrier2: proc_(find(&[
                c"vkCmdPipelineBarrier2",
                c"vkCmdPipelineBarrier2KHR",
            ])),
            vk_queue_submit2: proc_(find(&[c"vkQueueSubmit2", c"vkQueueSubmit2KHR"])),
            vk_create_render_pass2: proc_(find(&[
                c"vkCreateRenderPass2",
                c"vkCreateRenderPass2KHR",
            ])),
            instance,
            device,
        }
    }
}

/// `Destroy(owner, handle, dld)` for each kind of handle, and the table that it is in.
pub trait Destroy: vk::Handle + Copy + Default + 'static {
    type Dispatch: Sync + 'static;

    /// # Safety
    /// The handle is alive, is of `dld`'s device or instance, and nothing uses it any more.
    unsafe fn destroy(self, dld: &Self::Dispatch);
}

/// Handles that a device owns.
macro_rules! destroy {
    ($($handle:ident: $function:ident),* $(,)?) => {
        $(impl Destroy for vk::$handle {
            type Dispatch = DeviceDispatch;

            unsafe fn destroy(self, dld: &DeviceDispatch) {
                // SAFETY: the caller promises that the handle is alive and not in use.
                unsafe { dld.device.$function(self, None) };
            }
        })*
    };
}

destroy! {
    BufferView: destroy_buffer_view,
    CommandPool: destroy_command_pool,
    DescriptorPool: destroy_descriptor_pool,
    DescriptorSetLayout: destroy_descriptor_set_layout,
    DescriptorUpdateTemplate: destroy_descriptor_update_template,
    DeviceMemory: free_memory,
    Event: destroy_event,
    Fence: destroy_fence,
    Framebuffer: destroy_framebuffer,
    ImageView: destroy_image_view,
    Pipeline: destroy_pipeline,
    PipelineCache: destroy_pipeline_cache,
    PipelineLayout: destroy_pipeline_layout,
    QueryPool: destroy_query_pool,
    RenderPass: destroy_render_pass,
    Sampler: destroy_sampler,
    Semaphore: destroy_semaphore,
    ShaderModule: destroy_shader_module,
}

impl Destroy for vk::SwapchainKHR {
    type Dispatch = DeviceDispatch;

    unsafe fn destroy(self, dld: &DeviceDispatch) {
        // SAFETY: the caller promises that the handle is alive and not in use.
        unsafe { dld.swapchain.destroy_swapchain(self, None) };
    }
}

impl Destroy for vk::DebugUtilsMessengerEXT {
    type Dispatch = InstanceDispatch;

    unsafe fn destroy(self, dld: &InstanceDispatch) {
        // SAFETY: the caller promises that the handle is alive and not in use.
        unsafe { dld.debug_utils.destroy_debug_utils_messenger(self, None) };
    }
}

impl Destroy for vk::SurfaceKHR {
    type Dispatch = InstanceDispatch;

    unsafe fn destroy(self, dld: &InstanceDispatch) {
        // SAFETY: the caller promises that the handle is alive and not in use.
        unsafe { dld.surface.destroy_surface(self, None) };
    }
}

/// Handle to an object, that destroys it when it goes. `*handle` is the raw handle, as in C++.
pub struct Handle<T: Destroy> {
    handle: T,
    dld: Option<&'static T::Dispatch>,
}

impl<T: Destroy> Handle<T> {
    /// Construct a handle and hold it's ownership.
    pub fn new(handle: T, dld: &'static T::Dispatch) -> Self {
        Self { handle, dld: Some(dld) }
    }

    /// Returns the address of the held object.
    pub fn address(&self) -> &T {
        &self.handle
    }

    /// `explicit operator bool`
    pub fn is_some(&self) -> bool {
        !self.handle.is_null()
    }

    /// `!handle`
    pub fn is_null(&self) -> bool {
        self.handle.is_null()
    }

    /// Destroys the held object if it exists.
    pub fn reset(&mut self) {
        self.release();
        self.handle = T::default();
    }

    /// Destroys the held object if it exists.
    fn release(&self) {
        if let Some(dld) = self.dld
            && !self.handle.is_null()
        {
            // SAFETY: this is the only owner, and as in C++ the user keeps it until the GPU is done with it.
            unsafe { self.handle.destroy(dld) };
        }
    }
}

impl<T: Destroy> Default for Handle<T> {
    fn default() -> Self {
        Self { handle: T::default(), dld: None }
    }
}

impl<T: Destroy> Drop for Handle<T> {
    fn drop(&mut self) {
        self.release();
    }
}

impl<T: Destroy> Deref for Handle<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.handle
    }
}

impl<T: Destroy> std::fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#x}", self.handle.as_raw())
    }
}

impl<T: Destroy<Dispatch = DeviceDispatch>> Handle<T> {
    /// Set object name.
    pub fn set_object_name_ext(&self, name: &str) {
        if let Some(dld) = self.dld {
            set_object_name(dld, self.handle, name);
        }
    }

    fn dld(&self) -> &'static DeviceDispatch {
        self.dld.expect("the handle is empty")
    }
}

/// `SetObjectName`
fn set_object_name<T: vk::Handle>(dld: &DeviceDispatch, handle: T, name: &str) {
    if let Some(debug_utils) = &dld.debug_utils {
        let name = CString::new(name.replace('\0', "")).unwrap_or_default();
        let name_info =
            vk::DebugUtilsObjectNameInfoEXT::default().object_handle(handle).object_name(&name);
        // SAFETY: the handle belongs to this device and the name lives through the call.
        unsafe { debug_utils.set_debug_utils_object_name(&name_info) }
            .expect("vkSetDebugUtilsObjectNameEXT");
    }
}

pub type DebugUtilsMessenger = Handle<vk::DebugUtilsMessengerEXT>;
pub type SurfaceKHR = Handle<vk::SurfaceKHR>;
pub type BufferView = Handle<vk::BufferView>;
pub type CommandPool = Handle<vk::CommandPool>;
pub type DescriptorPool = Handle<vk::DescriptorPool>;
pub type DescriptorSetLayout = Handle<vk::DescriptorSetLayout>;
pub type DescriptorUpdateTemplate = Handle<vk::DescriptorUpdateTemplate>;
pub type DeviceMemory = Handle<vk::DeviceMemory>;
pub type Event = Handle<vk::Event>;
pub type Fence = Handle<vk::Fence>;
pub type Framebuffer = Handle<vk::Framebuffer>;
pub type ImageView = Handle<vk::ImageView>;
pub type Pipeline = Handle<vk::Pipeline>;
pub type PipelineCache = Handle<vk::PipelineCache>;
pub type PipelineLayout = Handle<vk::PipelineLayout>;
pub type QueryPool = Handle<vk::QueryPool>;
pub type RenderPass = Handle<vk::RenderPass>;
pub type Sampler = Handle<vk::Sampler>;
pub type Semaphore = Handle<vk::Semaphore>;
pub type ShaderModule = Handle<vk::ShaderModule>;
pub type SwapchainKHR = Handle<vk::SwapchainKHR>;

/// Sets or command buffers that were allocated from a pool. `None` where C++ has `IsOutOfPoolMemory`.
pub type DescriptorSets = Option<Vec<vk::DescriptorSet>>;
pub type CommandBuffers = Option<Vec<vk::CommandBuffer>>;

impl DeviceMemory {
    pub fn get_memory_fd_khr(&self) -> VkResult<std::ffi::c_int> {
        let get_fd_info = vk::MemoryGetFdInfoKHR::default()
            .memory(**self)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        // SAFETY: the memory is alive.
        unsafe { self.dld().external_memory_fd.get_memory_fd(&get_fd_info) }
    }

    pub fn map(&self, offset: vk::DeviceSize, size: vk::DeviceSize) -> VkResult<*mut u8> {
        // SAFETY: the memory is alive. That it can be mapped is up to the caller, as in C++.
        unsafe { self.dld().device.map_memory(**self, offset, size, vk::MemoryMapFlags::empty()) }
            .map(<*mut c_void>::cast)
    }

    pub fn unmap(&self) {
        // SAFETY: the memory is alive.
        unsafe { self.dld().device.unmap_memory(**self) };
    }
}

impl Fence {
    /// `Wait(timeout)`, in nanoseconds. The result can be `TIMEOUT`.
    pub fn wait(&self, timeout: u64) -> vk::Result {
        // SAFETY: the fence is alive.
        match unsafe { self.dld().device.wait_for_fences(&[**self], true, timeout) } {
            Ok(()) => vk::Result::SUCCESS,
            Err(result) => result,
        }
    }

    pub fn get_status(&self) -> vk::Result {
        // SAFETY: the fence is alive.
        match unsafe { self.dld().device.get_fence_status(**self) } {
            Ok(true) => vk::Result::SUCCESS,
            Ok(false) => vk::Result::NOT_READY,
            Err(result) => result,
        }
    }

    pub fn reset_fence(&self) -> VkResult<()> {
        // SAFETY: the fence is alive and not in use by the queue, which is up to the caller as in C++.
        unsafe { self.dld().device.reset_fences(&[**self]) }
    }
}

impl DescriptorPool {
    pub fn allocate(&self, ai: &vk::DescriptorSetAllocateInfo<'_>) -> VkResult<DescriptorSets> {
        // SAFETY: the info names this pool and layouts that are alive.
        match unsafe { self.dld().device.allocate_descriptor_sets(ai) } {
            Ok(sets) => Ok(Some(sets)),
            Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => {
                Ok(None)
            }
            Err(result) => Err(result),
        }
    }

    pub fn free(&self, set: vk::DescriptorSet) -> VkResult<()> {
        // SAFETY: the set is of this pool and not in use, which is up to the caller as in C++.
        unsafe { self.dld().device.free_descriptor_sets(**self, &[set]) }
    }
}

impl CommandPool {
    pub fn allocate(
        &self,
        num_buffers: usize,
        level: vk::CommandBufferLevel,
    ) -> VkResult<CommandBuffers> {
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(**self)
            .level(level)
            .command_buffer_count(num_buffers as u32);
        // SAFETY: the pool is alive.
        match unsafe { self.dld().device.allocate_command_buffers(&ai) } {
            Ok(buffers) => Ok(Some(buffers)),
            Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => {
                Ok(None)
            }
            Err(result) => Err(result),
        }
    }
}

impl SwapchainKHR {
    pub fn get_images(&self) -> VkResult<Vec<vk::Image>> {
        // SAFETY: the swapchain is alive.
        unsafe { self.dld().swapchain.get_swapchain_images(**self) }
    }
}

impl Event {
    /// `EVENT_SET`, `EVENT_RESET` or an error.
    pub fn get_status(&self) -> vk::Result {
        // SAFETY: the event is alive.
        match unsafe { self.dld().device.get_event_status(**self) } {
            Ok(true) => vk::Result::EVENT_SET,
            Ok(false) => vk::Result::EVENT_RESET,
            Err(result) => result,
        }
    }
}

impl PipelineCache {
    /// `Read`, with the size asked for first.
    pub fn read(&self) -> VkResult<Vec<u8>> {
        // SAFETY: the cache is alive.
        unsafe { self.dld().device.get_pipeline_cache_data(**self) }
    }
}

impl Semaphore {
    pub fn get_counter(&self) -> VkResult<u64> {
        let dld = self.dld();
        let get = dld.vk_get_semaphore_counter_value.expect("vkGetSemaphoreCounterValue");
        let mut value = 0;
        // SAFETY: this is a timeline semaphore of the device.
        unsafe { get(dld.device.handle(), **self, &mut value) }.result_with_success(value)
    }

    /// Waits for a timeline semaphore on the host.
    ///
    /// Returns true on successful wait, false on timeout. The timeout is in nanoseconds.
    pub fn wait(&self, value: u64, timeout: u64) -> VkResult<bool> {
        let dld = self.dld();
        let wait = dld.vk_wait_semaphores.expect("vkWaitSemaphores");
        let semaphores = [**self];
        let values = [value];
        let wait_info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
        // SAFETY: this is a timeline semaphore of the device, and the info lives through the call.
        match unsafe { wait(dld.device.handle(), &wait_info, timeout) } {
            vk::Result::SUCCESS => Ok(true),
            vk::Result::TIMEOUT => Ok(false),
            result => Err(result),
        }
    }
}

/// Vulkan instance owning handle.
pub struct Instance {
    dld: &'static InstanceDispatch,
}

impl Instance {
    /// Creates a Vulkan instance.
    pub fn create(
        version: u32,
        layers: &[&CStr],
        extensions: &[&CStr],
        entry: ash::Entry,
    ) -> VkResult<Self> {
        // DO NOT TOUCH, breaks RNDA3!!
        // Don't know why, but gloom + yellow line glitch appears
        let application_info = vk::ApplicationInfo::default()
            .application_name(c"nx2emu")
            .application_version(vk::make_api_version(0, 1, 3, 0))
            .engine_name(c"nx2emu")
            .engine_version(vk::make_api_version(0, 1, 3, 0))
            .api_version(vk::API_VERSION_1_3);
        let layers: Vec<_> = layers.iter().map(|name| name.as_ptr()).collect();
        let names: Vec<_> = extensions.iter().map(|name| name.as_ptr()).collect();
        let flags = if cfg!(target_vendor = "apple") {
            vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR
        } else {
            vk::InstanceCreateFlags::empty()
        };
        let ci = vk::InstanceCreateInfo::default()
            .flags(flags)
            .application_info(&application_info)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&names);
        // SAFETY: all names live through the call.
        let instance = unsafe { entry.create_instance(&ci, None) }?;
        let has = |name: &CStr| extensions.contains(&name);
        // SAFETY: the instance was made with this entry.
        let dld = InstanceDispatch {
            debug_utils: ext::debug_utils::Instance::new(&entry, &instance),
            surface: khr::surface::Instance::new(&entry, &instance),
            get_surface_capabilities2: has(khr::get_surface_capabilities2::NAME)
                .then(|| khr::get_surface_capabilities2::Instance::new(&entry, &instance)),
            version,
            has_debug_utils: has(ext::debug_utils::NAME),
            entry,
            instance,
        };
        Ok(Self { dld: Box::leak(Box::new(dld)) })
    }

    /// `*instance`
    pub fn handle(&self) -> vk::Instance {
        self.dld.instance.handle()
    }

    /// Enumerates physical devices, sorted by how well they fit.
    pub fn enumerate_physical_devices(&self) -> VkResult<Vec<vk::PhysicalDevice>> {
        // SAFETY: the instance is alive.
        let mut physical_devices = unsafe { self.dld.instance.enumerate_physical_devices() }?;
        sort_physical_devices(&mut physical_devices, self.dld);
        Ok(physical_devices)
    }

    /// Creates a debug callback messenger.
    pub fn create_debug_utils_messenger(
        &self,
        create_info: &vk::DebugUtilsMessengerCreateInfoEXT<'_>,
    ) -> VkResult<DebugUtilsMessenger> {
        // SAFETY: the instance has the extension, which is up to the caller as in C++.
        unsafe { self.dld.debug_utils.create_debug_utils_messenger(create_info, None) }
            .map(|object| Handle::new(object, self.dld))
    }

    /// Returns dispatch table.
    pub fn dispatch(&self) -> &'static InstanceDispatch {
        self.dld
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: as in C++ the instance is the last to go. The table stays, and nothing calls into it any more.
        unsafe { self.dld.instance.destroy_instance(None) };
    }
}

fn sort_physical_devices_by(
    devices: &mut [vk::PhysicalDevice],
    dld: &'static InstanceDispatch,
    is_before: impl Fn(&vk::PhysicalDeviceProperties, &vk::PhysicalDeviceProperties) -> bool,
) {
    // Calling GetProperties calls Vulkan more than needed. But they are supposed to be cheap functions.
    devices.sort_by(|lhs, rhs| {
        let lhs = PhysicalDevice::new(*lhs, dld).get_properties();
        let rhs = PhysicalDevice::new(*rhs, dld).get_properties();
        if is_before(&lhs, &rhs) {
            std::cmp::Ordering::Less
        } else if is_before(&rhs, &lhs) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
}

fn sort_physical_devices(devices: &mut [vk::PhysicalDevice], dld: &'static InstanceDispatch) {
    let name = |properties: &vk::PhysicalDeviceProperties| {
        properties.device_name_as_c_str().unwrap_or_default().to_bytes().to_vec()
    };
    let is_dozen = |properties: &vk::PhysicalDeviceProperties| {
        String::from_utf8_lossy(&name(properties)).contains("Microsoft")
    };
    // Sort by name, this will set a base and make GPUs with higher numbers appear first
    // (e.g. GTX 1650 will intentionally be listed before a GTX 1080).
    sort_physical_devices_by(devices, dld, |lhs, rhs| name(lhs) > name(rhs));
    // Prefer discrete over non-discrete
    sort_physical_devices_by(devices, dld, |lhs, rhs| {
        lhs.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
            && rhs.device_type != vk::PhysicalDeviceType::DISCRETE_GPU
    });
    // Prefer Nvidia over AMD, AMD over Intel, Intel over the rest.
    for id in [0x8086, 0x1002, 0x10DE] {
        sort_physical_devices_by(devices, dld, |lhs, rhs| {
            lhs.vendor_id == id && rhs.vendor_id != id
        });
    }
    // Demote Microsoft's Dozen devices to the bottom.
    sort_physical_devices_by(devices, dld, |lhs, rhs| is_dozen(rhs) && !is_dozen(lhs));
}

/// Where the image's memory lies: the block (0 when the image has no memory or a block of its own), the block's size and the
/// image's part of it. (`Image::MemoryBlock`)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryBlock {
    pub block: u64,
    pub block_size: u64,
    pub size: u64,
}

/// An image and its memory.
#[derive(Default)]
pub struct Image {
    handle: vk::Image,
    usage: vk::ImageUsageFlags,
    allocator: Option<Arc<vma::Allocator>>,
    allocation: Option<vma::Allocation>,
    dld: Option<&'static DeviceDispatch>,
}

impl Image {
    pub fn new(
        handle: vk::Image,
        usage: vk::ImageUsageFlags,
        allocator: Arc<vma::Allocator>,
        allocation: Option<vma::Allocation>,
        dld: &'static DeviceDispatch,
    ) -> Self {
        Self { handle, usage, allocator: Some(allocator), allocation, dld: Some(dld) }
    }

    /// True for an image created without memory (an unbacked sparse image).
    pub fn is_unbacked(&self) -> bool {
        self.is_some() && self.allocation.is_none()
    }

    /// `explicit operator bool`
    pub fn is_some(&self) -> bool {
        self.handle != vk::Image::null()
    }

    /// `!image`
    pub fn is_null(&self) -> bool {
        self.handle == vk::Image::null()
    }

    pub fn reset(&mut self) {
        self.release();
        self.handle = vk::Image::null();
    }

    pub fn set_object_name_ext(&self, name: &str) {
        if let Some(dld) = self.dld {
            set_object_name(dld, self.handle, name);
        }
    }

    pub fn usage_flags(&self) -> vk::ImageUsageFlags {
        self.usage
    }

    pub fn get_memory_block(&self) -> MemoryBlock {
        let Some(allocation) = &self.allocation else {
            return MemoryBlock::default();
        };
        if allocation.is_dedicated() {
            MemoryBlock { block: 0, block_size: allocation.block_size(), size: allocation.size() }
        } else {
            MemoryBlock {
                block: allocation.memory().as_raw(),
                block_size: allocation.block_size(),
                size: allocation.size(),
            }
        }
    }

    fn release(&mut self) {
        let (Some(dld), Some(allocator)) = (self.dld, &self.allocator) else {
            return;
        };
        if self.handle != vk::Image::null() {
            // SAFETY: this is the only owner, and as in C++ the user keeps it until the GPU is done with it.
            unsafe { dld.device.destroy_image(self.handle, None) };
            if let Some(allocation) = self.allocation.take() {
                super::vulkan_memory_allocator::note_image_freed(&allocation);
                allocator.free_memory(allocation);
            }
        }
    }
}

impl Deref for Image {
    type Target = vk::Image;

    fn deref(&self) -> &vk::Image {
        &self.handle
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        self.release();
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryLocation {
    pub memory: vk::DeviceMemory,
    pub offset: vk::DeviceSize,
    pub memory_type: u32,
}

/// A buffer and its memory.
#[derive(Default)]
pub struct Buffer {
    handle: vk::Buffer,
    allocator: Option<Arc<vma::Allocator>>,
    allocation: Option<vma::Allocation>,
    /// The mapped memory's address, 0 when it is not mapped, and its size.
    mapped: (usize, usize),
    location: MemoryLocation,
    is_coherent: bool,
    dld: Option<&'static DeviceDispatch>,
}

impl Buffer {
    #[expect(clippy::too_many_arguments, reason = "those of the C++ constructor")]
    pub fn new(
        handle: vk::Buffer,
        allocator: Arc<vma::Allocator>,
        allocation: vma::Allocation,
        mapped: *mut u8,
        mapped_size: usize,
        is_coherent: bool,
        location: MemoryLocation,
        dld: &'static DeviceDispatch,
    ) -> Self {
        Self {
            handle,
            allocator: Some(allocator),
            allocation: Some(allocation),
            mapped: if mapped.is_null() { (0, 0) } else { (mapped as usize, mapped_size) },
            location,
            is_coherent,
            dld: Some(dld),
        }
    }

    /// `explicit operator bool`
    pub fn is_some(&self) -> bool {
        self.handle != vk::Buffer::null()
    }

    /// `!buffer`
    pub fn is_null(&self) -> bool {
        self.handle == vk::Buffer::null()
    }

    pub fn reset(&mut self) {
        self.release();
        self.handle = vk::Buffer::null();
    }

    /// Returns the host mapped memory, an empty span otherwise.
    pub fn mapped(&self) -> &[u8] {
        if self.mapped.1 == 0 {
            return &[];
        }
        // SAFETY: the memory stays mapped for as long as the buffer lives. The GPU may write to it meanwhile, which the
        // user orders with fences, as in C++.
        unsafe { std::slice::from_raw_parts(self.mapped.0 as *const u8, self.mapped.1) }
    }

    /// The same to write to. In C++ a `const` buffer gives it too where a copy of the span was taken, so this does not ask
    /// for `&mut self`: use [`Buffer::mapped_ptr`] where parts are written while others are read.
    #[expect(
        clippy::mut_from_ref,
        reason = "the memory is shared with the GPU, not owned by the handle"
    )]
    pub fn mapped_mut(&self) -> &mut [u8] {
        if self.mapped.1 == 0 {
            return &mut [];
        }
        // SAFETY: as for `mapped`. The user does not hold two spans of the same bytes at a time.
        unsafe { std::slice::from_raw_parts_mut(self.mapped.0 as *mut u8, self.mapped.1) }
    }

    /// The address of the host mapped memory, null otherwise.
    pub fn mapped_ptr(&self) -> *mut u8 {
        self.mapped.0 as *mut u8
    }

    /// Returns true if the buffer is mapped to the host.
    pub fn is_host_visible(&self) -> bool {
        self.mapped.1 != 0
    }

    /// Returns true if host writes are visible to the device.
    pub fn is_host_coherent(&self) -> bool {
        self.is_coherent
    }

    pub fn flush(&self) {
        if !self.is_coherent
            && let (Some(allocator), Some(allocation)) = (&self.allocator, &self.allocation)
        {
            allocator.flush_allocation(allocation, 0, vk::WHOLE_SIZE);
        }
    }

    pub fn invalidate(&self) {
        if !self.is_coherent
            && let (Some(allocator), Some(allocation)) = (&self.allocator, &self.allocation)
        {
            allocator.invalidate_allocation(allocation, 0, vk::WHOLE_SIZE);
        }
    }

    pub fn set_object_name_ext(&self, name: &str) {
        if let Some(dld) = self.dld {
            set_object_name(dld, self.handle, name);
        }
    }

    pub fn location(&self) -> MemoryLocation {
        self.location
    }

    fn release(&mut self) {
        let (Some(dld), Some(allocator)) = (self.dld, &self.allocator) else {
            return;
        };
        if self.handle != vk::Buffer::null() {
            // SAFETY: this is the only owner, and as in C++ the user keeps it until the GPU is done with it.
            unsafe { dld.device.destroy_buffer(self.handle, None) };
            self.mapped = (0, 0);
            if let Some(allocation) = self.allocation.take() {
                allocator.free_memory(allocation);
            }
        }
    }
}

impl Deref for Buffer {
    type Target = vk::Buffer;

    fn deref(&self) -> &vk::Buffer {
        &self.handle
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.release();
    }
}

/// A queue. C++ throws nothing here: the results are looked at by the caller.
#[derive(Clone, Copy, Default)]
pub struct Queue {
    queue: vk::Queue,
    dld: Option<&'static DeviceDispatch>,
}

impl Queue {
    pub fn new(queue: vk::Queue, dld: &'static DeviceDispatch) -> Self {
        Self { queue, dld: Some(dld) }
    }

    fn dld(&self) -> &'static DeviceDispatch {
        self.dld.expect("the queue is empty")
    }

    pub fn handle(&self) -> vk::Queue {
        self.queue
    }

    pub fn submit(&self, submit_infos: &[vk::SubmitInfo<'_>], fence: vk::Fence) -> vk::Result {
        // SAFETY: the caller guards the queue and names objects that are alive.
        match unsafe { self.dld().device.queue_submit(self.queue, submit_infos, fence) } {
            Ok(()) => vk::Result::SUCCESS,
            Err(result) => result,
        }
    }

    /// Submits using VK_KHR_synchronization2 / Vulkan 1.3 vkQueueSubmit2.
    pub fn submit2(&self, submit_infos: &[vk::SubmitInfo2<'_>], fence: vk::Fence) -> vk::Result {
        let submit = self.dld().vk_queue_submit2.expect("vkQueueSubmit2");
        // SAFETY: the caller guards the queue and names objects that are alive.
        unsafe { submit(self.queue, submit_infos.len() as u32, submit_infos.as_ptr(), fence) }
    }

    pub fn bind_sparse(
        &self,
        bind_infos: &[vk::BindSparseInfo<'_>],
        fence: vk::Fence,
    ) -> vk::Result {
        // SAFETY: the caller guards the queue and names objects that are alive.
        match unsafe { self.dld().device.queue_bind_sparse(self.queue, bind_infos, fence) } {
            Ok(()) => vk::Result::SUCCESS,
            Err(result) => result,
        }
    }

    pub fn present(&self, present_info: &vk::PresentInfoKHR<'_>) -> vk::Result {
        // SAFETY: the caller guards the queue and names objects that are alive.
        unsafe { (self.dld().swapchain.fp().queue_present_khr)(self.queue, present_info) }
    }
}

/// The logical device. What the reference wrapper does not name is called on `ash`'s device, which this derefs to.
pub struct Device {
    dld: &'static DeviceDispatch,
}

/// Functions that make an object from a create info.
macro_rules! create {
    ($($name:ident($info:ty) -> $object:ident;)*) => {
        $(pub fn $name(&self, ci: &$info) -> VkResult<$object> {
            // SAFETY: the device is alive, and the info and what it names live through the call.
            unsafe { self.dld.device.$name(ci, None) }.map(|object| Handle::new(object, self.dld))
        })*
    };
}

impl Device {
    /// # Safety
    /// `next` is null or the head of a chain that may extend `vk::DeviceCreateInfo` and lives through the call.
    pub unsafe fn create(
        physical_device: vk::PhysicalDevice,
        queues_ci: &[vk::DeviceQueueCreateInfo<'_>],
        enabled_extensions: &[&CStr],
        next: *const std::ffi::c_void,
        dispatch: &'static InstanceDispatch,
    ) -> VkResult<Self> {
        let names: Vec<_> = enabled_extensions.iter().map(|name| name.as_ptr()).collect();
        let mut ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(queues_ci)
            .enabled_extension_names(&names);
        ci.p_next = next;
        // SAFETY: the names and the queues live through the call, and so does the chain.
        let device = unsafe { dispatch.instance.create_device(physical_device, &ci, None) }?;
        Ok(Self { dld: Box::leak(Box::new(load(dispatch, device))) })
    }

    pub fn dispatch(&self) -> &'static DeviceDispatch {
        self.dld
    }

    pub fn get_queue(&self, family_index: u32) -> Queue {
        // SAFETY: the device was made with a queue of this family.
        Queue::new(unsafe { self.dld.device.get_device_queue(family_index, 0) }, self.dld)
    }

    create! {
        create_buffer_view(vk::BufferViewCreateInfo<'_>) -> BufferView;
        create_image_view(vk::ImageViewCreateInfo<'_>) -> ImageView;
        create_fence(vk::FenceCreateInfo<'_>) -> Fence;
        create_descriptor_pool(vk::DescriptorPoolCreateInfo<'_>) -> DescriptorPool;
        create_render_pass(vk::RenderPassCreateInfo<'_>) -> RenderPass;
        create_descriptor_set_layout(vk::DescriptorSetLayoutCreateInfo<'_>) -> DescriptorSetLayout;
        create_pipeline_cache(vk::PipelineCacheCreateInfo<'_>) -> PipelineCache;
        create_pipeline_layout(vk::PipelineLayoutCreateInfo<'_>) -> PipelineLayout;
        create_sampler(vk::SamplerCreateInfo<'_>) -> Sampler;
        create_framebuffer(vk::FramebufferCreateInfo<'_>) -> Framebuffer;
        create_command_pool(vk::CommandPoolCreateInfo<'_>) -> CommandPool;
        create_descriptor_update_template(vk::DescriptorUpdateTemplateCreateInfo<'_>)
            -> DescriptorUpdateTemplate;
        create_query_pool(vk::QueryPoolCreateInfo<'_>) -> QueryPool;
        create_shader_module(vk::ShaderModuleCreateInfo<'_>) -> ShaderModule;
    }

    pub fn create_semaphore(&self) -> VkResult<Semaphore> {
        self.create_semaphore_ci(&vk::SemaphoreCreateInfo::default())
    }

    /// `CreateSemaphore(ci)`
    pub fn create_semaphore_ci(&self, ci: &vk::SemaphoreCreateInfo<'_>) -> VkResult<Semaphore> {
        // SAFETY: the device is alive, and the info lives through the call.
        unsafe { self.dld.device.create_semaphore(ci, None) }
            .map(|object| Handle::new(object, self.dld))
    }

    pub fn create_event(&self) -> VkResult<Event> {
        // SAFETY: the device is alive.
        unsafe { self.dld.device.create_event(&vk::EventCreateInfo::default(), None) }
            .map(|object| Handle::new(object, self.dld))
    }

    pub fn create_render_pass2(&self, ci: &vk::RenderPassCreateInfo2<'_>) -> VkResult<RenderPass> {
        let create = self.dld.vk_create_render_pass2.expect("vkCreateRenderPass2");
        let mut object = vk::RenderPass::null();
        // SAFETY: the device is alive, and the info and what it names live through the call.
        unsafe { create(self.dld.device.handle(), ci, std::ptr::null(), &mut object) }
            .result_with_success(object)
            .map(|object| Handle::new(object, self.dld))
    }

    pub fn create_graphics_pipeline(
        &self,
        ci: &vk::GraphicsPipelineCreateInfo<'_>,
        cache: vk::PipelineCache,
    ) -> VkResult<Pipeline> {
        let mut object = vk::Pipeline::null();
        // SAFETY: the device is alive, and the info and what it names live through the call.
        let result = unsafe {
            (self.dld.device.fp_v1_0().create_graphics_pipelines)(
                self.dld.device.handle(),
                cache,
                1,
                ci,
                std::ptr::null(),
                &mut object,
            )
        };
        // Adreno 5xx drivers do not properly return when a graphics pipeline fails to be created
        // Some (unkown) Mali drivers also do not properly return
        // This result code is out of spec, but should be handled as "kinda working"
        if result != vk::Result::INCOMPLETE {
            result.result()?;
        }
        Ok(Handle::new(object, self.dld))
    }

    pub fn create_compute_pipeline(
        &self,
        ci: &vk::ComputePipelineCreateInfo<'_>,
        cache: vk::PipelineCache,
    ) -> VkResult<Pipeline> {
        let mut object = vk::Pipeline::null();
        // SAFETY: the device is alive, and the info and what it names live through the call.
        unsafe {
            (self.dld.device.fp_v1_0().create_compute_pipelines)(
                self.dld.device.handle(),
                cache,
                1,
                ci,
                std::ptr::null(),
                &mut object,
            )
        }
        .result()?;
        Ok(Handle::new(object, self.dld))
    }

    pub fn create_swapchain_khr(
        &self,
        ci: &vk::SwapchainCreateInfoKHR<'_>,
    ) -> VkResult<SwapchainKHR> {
        // SAFETY: the device is alive, and the info lives through the call.
        unsafe { self.dld.swapchain.create_swapchain(ci, None) }
            .map(|object| Handle::new(object, self.dld))
    }

    pub fn try_allocate_memory(&self, ai: &vk::MemoryAllocateInfo<'_>) -> DeviceMemory {
        self.allocate_memory(ai).unwrap_or_default()
    }

    pub fn allocate_memory(&self, ai: &vk::MemoryAllocateInfo<'_>) -> VkResult<DeviceMemory> {
        // SAFETY: the device is alive, and the info lives through the call.
        unsafe { self.dld.device.allocate_memory(ai, None) }
            .map(|memory| Handle::new(memory, self.dld))
    }

    /// `GetBufferMemoryRequirements(buffer, pnext)`
    pub fn get_buffer_memory_requirements(
        &self,
        buffer: vk::Buffer,
        dedicated: Option<&mut vk::MemoryDedicatedRequirements<'_>>,
    ) -> vk::MemoryRequirements {
        let info = vk::BufferMemoryRequirementsInfo2::default().buffer(buffer);
        let mut requirements = vk::MemoryRequirements2::default();
        if let Some(dedicated) = dedicated {
            requirements.p_next = std::ptr::from_mut(dedicated).cast();
        }
        // SAFETY: the buffer is alive, and the chain lives through the call.
        unsafe { self.dld.device.get_buffer_memory_requirements2(&info, &mut requirements) };
        requirements.memory_requirements
    }

    pub fn get_image_memory_requirements(&self, image: vk::Image) -> vk::MemoryRequirements {
        // SAFETY: the image is alive.
        unsafe { self.dld.device.get_image_memory_requirements(image) }
    }

    pub fn get_image_sparse_memory_requirements(
        &self,
        image: vk::Image,
    ) -> Vec<vk::SparseImageMemoryRequirements> {
        // SAFETY: the image is alive.
        unsafe { self.dld.device.get_image_sparse_memory_requirements(image) }
    }

    pub fn get_pipeline_executable_properties_khr(
        &self,
        pipeline: vk::Pipeline,
    ) -> VkResult<Vec<vk::PipelineExecutablePropertiesKHR<'static>>> {
        let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
        // SAFETY: the pipeline is alive. The results have no pointers.
        unsafe {
            let properties = self
                .dld
                .pipeline_executable_properties
                .get_pipeline_executable_properties(&info)?;
            Ok(std::mem::transmute::<
                Vec<vk::PipelineExecutablePropertiesKHR<'_>>,
                Vec<vk::PipelineExecutablePropertiesKHR<'static>>,
            >(properties))
        }
    }

    pub fn get_pipeline_executable_statistics_khr(
        &self,
        pipeline: vk::Pipeline,
        executable_index: u32,
    ) -> VkResult<Vec<vk::PipelineExecutableStatisticKHR<'static>>> {
        let info = vk::PipelineExecutableInfoKHR::default()
            .pipeline(pipeline)
            .executable_index(executable_index);
        // SAFETY: the pipeline is alive. The results have no pointers.
        unsafe {
            let statistics = self
                .dld
                .pipeline_executable_properties
                .get_pipeline_executable_statistics(&info)?;
            Ok(std::mem::transmute::<
                Vec<vk::PipelineExecutableStatisticKHR<'_>>,
                Vec<vk::PipelineExecutableStatisticKHR<'static>>,
            >(statistics))
        }
    }

    pub fn update_descriptor_sets(
        &self,
        writes: &[vk::WriteDescriptorSet<'_>],
        copies: &[vk::CopyDescriptorSet<'_>],
    ) {
        // SAFETY: the sets are not in use, which is up to the caller as in C++.
        unsafe { self.dld.device.update_descriptor_sets(writes, copies) };
    }

    /// # Safety
    /// `data` has all that the template reads.
    pub unsafe fn update_descriptor_set(
        &self,
        set: vk::DescriptorSet,
        update_template: vk::DescriptorUpdateTemplate,
        data: *const c_void,
    ) {
        // SAFETY: the caller promises that the data fits the template.
        unsafe { self.dld.device.update_descriptor_set_with_template(set, update_template, data) };
    }

    pub fn get_buffer_device_address(&self, buffer: vk::Buffer) -> vk::DeviceAddress {
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: the buffer is alive and was made for this.
        unsafe { self.dld.device.get_buffer_device_address(&info) }
    }

    pub fn get_descriptor_set_layout_size_ext(
        &self,
        layout: vk::DescriptorSetLayout,
    ) -> vk::DeviceSize {
        // SAFETY: the layout is alive, and the device has the extension.
        unsafe { self.dld.descriptor_buffer.get_descriptor_set_layout_size(layout) }
    }

    pub fn get_descriptor_set_layout_binding_offset_ext(
        &self,
        layout: vk::DescriptorSetLayout,
        binding: u32,
    ) -> vk::DeviceSize {
        // SAFETY: the layout is alive, and the device has the extension.
        unsafe {
            self.dld.descriptor_buffer.get_descriptor_set_layout_binding_offset(layout, binding)
        }
    }

    /// The descriptor's size is that of the slice.
    pub fn get_descriptor_ext(&self, info: &vk::DescriptorGetInfoEXT<'_>, descriptor: &mut [u8]) {
        // SAFETY: what the info names is alive, and the device has the extension.
        unsafe { self.dld.descriptor_buffer.get_descriptor(info, descriptor) };
    }

    pub fn acquire_next_image_khr(
        &self,
        swapchain: vk::SwapchainKHR,
        timeout: u64,
        semaphore: vk::Semaphore,
        fence: vk::Fence,
        image_index: &mut u32,
    ) -> vk::Result {
        // SAFETY: the swapchain and what is signalled are alive.
        unsafe {
            (self.dld.swapchain.fp().acquire_next_image_khr)(
                self.dld.device.handle(),
                swapchain,
                timeout,
                semaphore,
                fence,
                image_index,
            )
        }
    }

    pub fn set_hdr_metadata_ext(
        &self,
        swapchain: vk::SwapchainKHR,
        metadata: &vk::HdrMetadataEXT<'_>,
    ) {
        // SAFETY: the swapchain is alive, and the device has the extension.
        unsafe {
            self.dld.hdr_metadata.set_hdr_metadata(&[swapchain], std::slice::from_ref(metadata));
        }
    }

    pub fn wait_idle(&self) -> vk::Result {
        // SAFETY: no other thread uses the queue, which is up to the caller as in C++.
        match unsafe { self.dld.device.device_wait_idle() } {
            Ok(()) => vk::Result::SUCCESS,
            Err(result) => result,
        }
    }

    /// VK_KHR_present_wait; ERROR_EXTENSION_NOT_PRESENT when it isn't loaded.
    pub fn wait_for_present_khr(
        &self,
        swapchain: vk::SwapchainKHR,
        present_id: u64,
        timeout: u64,
    ) -> vk::Result {
        let Some(wait) = self.dld.vk_wait_for_present_khr else {
            return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
        };
        // SAFETY: the swapchain is alive.
        unsafe { wait(self.dld.device.handle(), swapchain, present_id, timeout) }
    }

    pub fn reset_query_pool(&self, query_pool: vk::QueryPool, first: u32, count: u32) {
        let reset = self.dld.vk_reset_query_pool.expect("vkResetQueryPool");
        // SAFETY: the pool is alive and the queries are not in use, which is up to the caller as in C++.
        unsafe { reset(self.dld.device.handle(), query_pool, first, count) };
    }

    /// The size of the data is that of the slice.
    pub fn get_query_results(
        &self,
        query_pool: vk::QueryPool,
        first: u32,
        count: u32,
        data: &mut [u8],
        stride: vk::DeviceSize,
        flags: vk::QueryResultFlags,
    ) -> vk::Result {
        // SAFETY: the pool is alive, and Vulkan writes no more than the slice has.
        unsafe {
            (self.dld.device.fp_v1_0().get_query_pool_results)(
                self.dld.device.handle(),
                query_pool,
                first,
                count,
                data.len(),
                data.as_mut_ptr().cast(),
                stride,
                flags,
            )
        }
    }
}

impl Deref for Device {
    type Target = ash::Device;

    fn deref(&self) -> &ash::Device {
        &self.dld.device
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: as in C++ all that was made from the device is gone before it. The table stays, and nothing calls into it
        // any more.
        unsafe { self.dld.device.destroy_device(None) };
    }
}

#[derive(Clone, Copy)]
pub struct PhysicalDevice {
    physical_device: vk::PhysicalDevice,
    dld: &'static InstanceDispatch,
}

impl PhysicalDevice {
    pub fn new(physical_device: vk::PhysicalDevice, dld: &'static InstanceDispatch) -> Self {
        Self { physical_device, dld }
    }

    pub fn dispatch(&self) -> &'static InstanceDispatch {
        self.dld
    }

    pub fn get_properties(&self) -> vk::PhysicalDeviceProperties {
        // SAFETY: the physical device is of this instance, which is alive. The same for all below.
        unsafe { self.dld.instance.get_physical_device_properties(self.physical_device) }
    }

    pub fn get_properties2(&self, properties: &mut vk::PhysicalDeviceProperties2<'_>) {
        // SAFETY: the chain is valid.
        unsafe {
            self.dld.instance.get_physical_device_properties2(self.physical_device, properties);
        }
    }

    pub fn get_features(&self) -> vk::PhysicalDeviceFeatures {
        let mut features2 = vk::PhysicalDeviceFeatures2::default();
        self.get_features2(&mut features2);
        features2.features
    }

    pub fn get_features2(&self, features: &mut vk::PhysicalDeviceFeatures2<'_>) {
        // SAFETY: the chain is valid.
        unsafe {
            self.dld.instance.get_physical_device_features2(self.physical_device, features);
        }
    }

    pub fn get_format_properties(&self, format: vk::Format) -> vk::FormatProperties {
        // SAFETY: see `get_properties`.
        unsafe {
            self.dld.instance.get_physical_device_format_properties(self.physical_device, format)
        }
    }

    pub fn get_format_properties3(&self, format: vk::Format) -> vk::FormatProperties3<'static> {
        let mut properties3 = vk::FormatProperties3::default();
        let mut properties2 = vk::FormatProperties2::default();
        properties2.p_next = std::ptr::from_mut(&mut properties3).cast();
        // SAFETY: the chain is valid.
        unsafe {
            self.dld.instance.get_physical_device_format_properties2(
                self.physical_device,
                format,
                &mut properties2,
            );
        }
        properties3
    }

    pub fn enumerate_device_extension_properties(&self) -> Vec<vk::ExtensionProperties> {
        // SAFETY: see `get_properties`.
        unsafe { self.dld.instance.enumerate_device_extension_properties(self.physical_device) }
            .unwrap_or_default()
    }

    pub fn get_queue_family_properties(&self) -> Vec<vk::QueueFamilyProperties> {
        // SAFETY: see `get_properties`.
        unsafe {
            self.dld.instance.get_physical_device_queue_family_properties(self.physical_device)
        }
    }

    pub fn get_physical_device_tool_properties(
        &self,
    ) -> Vec<vk::PhysicalDeviceToolProperties<'static>> {
        // The function is of Vulkan 1.3, and `ash` panics where it is missing.
        if self.dld.version < vk::API_VERSION_1_3 {
            return Vec::new();
        }
        // SAFETY: the instance has the function.
        unsafe {
            let Ok(num) =
                self.dld.instance.get_physical_device_tool_properties_len(self.physical_device)
            else {
                return Vec::new();
            };
            let mut properties = vec![vk::PhysicalDeviceToolProperties::default(); num];
            if num != 0 {
                let _ = self
                    .dld
                    .instance
                    .get_physical_device_tool_properties(self.physical_device, &mut properties);
            }
            properties
        }
    }

    pub fn get_surface_support_khr(
        &self,
        queue_family_index: u32,
        surface: vk::SurfaceKHR,
    ) -> VkResult<bool> {
        // SAFETY: the surface is alive.
        unsafe {
            self.dld.surface.get_physical_device_surface_support(
                self.physical_device,
                queue_family_index,
                surface,
            )
        }
    }

    pub fn get_surface_capabilities_khr(
        &self,
        surface: vk::SurfaceKHR,
    ) -> VkResult<vk::SurfaceCapabilitiesKHR> {
        // SAFETY: the surface is alive.
        unsafe {
            self.dld.surface.get_physical_device_surface_capabilities(self.physical_device, surface)
        }
    }

    /// Fills capabilities (and its pNext chain) through VK_KHR_get_surface_capabilities2. Returns false when the instance does
    /// not have it.
    pub fn get_surface_capabilities2_khr(
        &self,
        surface: vk::SurfaceKHR,
        capabilities: &mut vk::SurfaceCapabilities2KHR<'_>,
    ) -> VkResult<bool> {
        let Some(functions) = &self.dld.get_surface_capabilities2 else {
            return Ok(false);
        };
        let info = vk::PhysicalDeviceSurfaceInfo2KHR::default().surface(surface);
        // SAFETY: the surface is alive and the chain is valid.
        unsafe {
            functions.get_physical_device_surface_capabilities2(
                self.physical_device,
                &info,
                capabilities,
            )
        }?;
        Ok(true)
    }

    pub fn get_surface_formats_khr(
        &self,
        surface: vk::SurfaceKHR,
    ) -> VkResult<Vec<vk::SurfaceFormatKHR>> {
        // SAFETY: the surface is alive.
        unsafe {
            self.dld.surface.get_physical_device_surface_formats(self.physical_device, surface)
        }
    }

    pub fn get_surface_present_modes_khr(
        &self,
        surface: vk::SurfaceKHR,
    ) -> VkResult<Vec<vk::PresentModeKHR>> {
        // SAFETY: the surface is alive.
        unsafe {
            self.dld
                .surface
                .get_physical_device_surface_present_modes(self.physical_device, surface)
        }
    }

    pub fn get_memory_properties(&self) -> vk::PhysicalDeviceMemoryProperties {
        // SAFETY: see `get_properties`.
        unsafe { self.dld.instance.get_physical_device_memory_properties(self.physical_device) }
    }

    /// `GetMemoryProperties(next_structures)`, with the budget.
    pub fn get_memory_properties_budget(
        &self,
        budget: &mut vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>,
    ) -> vk::PhysicalDeviceMemoryProperties {
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default();
        properties.p_next = std::ptr::from_mut(budget).cast();
        // SAFETY: the chain is valid.
        unsafe {
            self.dld
                .instance
                .get_physical_device_memory_properties2(self.physical_device, &mut properties);
        }
        properties.memory_properties
    }
}

impl Deref for PhysicalDevice {
    type Target = vk::PhysicalDevice;

    fn deref(&self) -> &vk::PhysicalDevice {
        &self.physical_device
    }
}

/// A command buffer that records. `*cmdbuf` is the raw handle.
///
/// None of the functions is `unsafe`: as in C++, the caller answers for what it records.
#[derive(Clone, Copy, Default)]
pub struct CommandBuffer {
    handle: vk::CommandBuffer,
    dld: Option<&'static DeviceDispatch>,
}

// SAFETY: the handle is used by one thread at a time (the scheduler's), and the table is shared by all.
unsafe impl Send for CommandBuffer {}
// SAFETY: as above.
unsafe impl Sync for CommandBuffer {}

impl Deref for CommandBuffer {
    type Target = vk::CommandBuffer;

    fn deref(&self) -> &vk::CommandBuffer {
        &self.handle
    }
}

/// A pointer to a slice that is null when it is empty.
fn or_null<T>(slice: &[T]) -> *const T {
    if slice.is_empty() { std::ptr::null() } else { slice.as_ptr() }
}

/// Commands that are passed on to a table of `ash` with the same arguments.
macro_rules! commands {
    ($($(#[$doc:meta])* $name:ident($($argument:ident: $kind:ty),*) = $($table:ident).+ => $function:ident;)*) => {
        $($(#[$doc])* pub fn $name(&self, $($argument: $kind),*) {
            // SAFETY: the buffer is recording, and what is named is alive, which is up to the caller as in C++.
            unsafe { self.dld().$($table).+.$function(self.handle, $($argument),*) };
        })*
    };
}

impl CommandBuffer {
    pub fn new(handle: vk::CommandBuffer, dld: &'static DeviceDispatch) -> Self {
        Self { handle, dld: Some(dld) }
    }

    pub fn dld(&self) -> &'static DeviceDispatch {
        self.dld.expect("the command buffer is empty")
    }

    /// `explicit operator bool` of a handle: whether there is one.
    pub fn is_some(&self) -> bool {
        self.handle != vk::CommandBuffer::null()
    }

    pub fn begin(&self, begin_info: &vk::CommandBufferBeginInfo<'_>) -> VkResult<()> {
        // SAFETY: the buffer is not in use.
        unsafe { self.dld().device.begin_command_buffer(self.handle, begin_info) }
    }

    pub fn end(&self) -> VkResult<()> {
        // SAFETY: the buffer is recording.
        unsafe { self.dld().device.end_command_buffer(self.handle) }
    }

    commands! {
        begin_render_pass(renderpass_bi: &vk::RenderPassBeginInfo<'_>, contents: vk::SubpassContents)
            = device => cmd_begin_render_pass;
        end_render_pass() = device => cmd_end_render_pass;
        begin_query(query_pool: vk::QueryPool, query: u32, flags: vk::QueryControlFlags)
            = device => cmd_begin_query;
        end_query(query_pool: vk::QueryPool, query: u32) = device => cmd_end_query;
        reset_query_pool(query_pool: vk::QueryPool, first: u32, count: u32)
            = device => cmd_reset_query_pool;
        write_timestamp(stage: vk::PipelineStageFlags, query_pool: vk::QueryPool, query: u32)
            = device => cmd_write_timestamp;
        bind_descriptor_sets(bind_point: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32,
                             sets: &[vk::DescriptorSet], dynamic_offsets: &[u32])
            = device => cmd_bind_descriptor_sets;
        bind_pipeline(bind_point: vk::PipelineBindPoint, pipeline: vk::Pipeline)
            = device => cmd_bind_pipeline;
        bind_index_buffer(buffer: vk::Buffer, offset: vk::DeviceSize, index_type: vk::IndexType)
            = device => cmd_bind_index_buffer;
        draw(vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32)
            = device => cmd_draw;
        draw_indirect(src_buffer: vk::Buffer, src_offset: vk::DeviceSize, draw_count: u32, stride: u32)
            = device => cmd_draw_indirect;
        draw_indexed_indirect(src_buffer: vk::Buffer, src_offset: vk::DeviceSize, draw_count: u32,
                              stride: u32)
            = device => cmd_draw_indexed_indirect;
        draw_mesh_tasks_ext(group_count_x: u32, group_count_y: u32, group_count_z: u32)
            = mesh_shader => cmd_draw_mesh_tasks;
        clear_attachments(attachments: &[vk::ClearAttachment], rects: &[vk::ClearRect])
            = device => cmd_clear_attachments;
        blit_image(src_image: vk::Image, src_layout: vk::ImageLayout, dst_image: vk::Image,
                   dst_layout: vk::ImageLayout, regions: &[vk::ImageBlit], filter: vk::Filter)
            = device => cmd_blit_image;
        resolve_image(src_image: vk::Image, src_layout: vk::ImageLayout, dst_image: vk::Image,
                      dst_layout: vk::ImageLayout, regions: &[vk::ImageResolve])
            = device => cmd_resolve_image;
        dispatch(x: u32, y: u32, z: u32) = device => cmd_dispatch;
        dispatch_indirect(indirect_buffer: vk::Buffer, offset: vk::DeviceSize)
            = device => cmd_dispatch_indirect;
        bind_descriptor_buffers_ext(bindings: &[vk::DescriptorBufferBindingInfoEXT<'_>])
            = descriptor_buffer => cmd_bind_descriptor_buffers;
        set_descriptor_buffer_offsets_ext(bind_point: vk::PipelineBindPoint, layout: vk::PipelineLayout,
                                          first_set: u32, buffer_indices: &[u32],
                                          offsets: &[vk::DeviceSize])
            = descriptor_buffer => cmd_set_descriptor_buffer_offsets;
        copy_buffer_to_image(src_buffer: vk::Buffer, dst_image: vk::Image,
                             dst_image_layout: vk::ImageLayout, regions: &[vk::BufferImageCopy])
            = device => cmd_copy_buffer_to_image;
        copy_buffer(src_buffer: vk::Buffer, dst_buffer: vk::Buffer, regions: &[vk::BufferCopy])
            = device => cmd_copy_buffer;
        copy_image(src_image: vk::Image, src_layout: vk::ImageLayout, dst_image: vk::Image,
                   dst_layout: vk::ImageLayout, regions: &[vk::ImageCopy])
            = device => cmd_copy_image;
        copy_image_to_buffer(src_image: vk::Image, src_layout: vk::ImageLayout, dst_buffer: vk::Buffer,
                             regions: &[vk::BufferImageCopy])
            = device => cmd_copy_image_to_buffer;
        copy_query_pool_results(query_pool: vk::QueryPool, first_query: u32, query_count: u32,
                                dst_buffer: vk::Buffer, dst_offset: vk::DeviceSize,
                                stride: vk::DeviceSize, flags: vk::QueryResultFlags)
            = device => cmd_copy_query_pool_results;
        fill_buffer(dst_buffer: vk::Buffer, dst_offset: vk::DeviceSize, size: vk::DeviceSize, data: u32)
            = device => cmd_fill_buffer;
        /// The size is that of the slice.
        update_buffer(dst_buffer: vk::Buffer, dst_offset: vk::DeviceSize, data: &[u8])
            = device => cmd_update_buffer;
        /// `PushConstants(layout, flags, offset, size, values)`. The size is that of the slice.
        push_constants_raw(layout: vk::PipelineLayout, flags: vk::ShaderStageFlags, offset: u32,
                           values: &[u8])
            = device => cmd_push_constants;
        set_viewport(first: u32, viewports: &[vk::Viewport]) = device => cmd_set_viewport;
        set_scissor(first: u32, scissors: &[vk::Rect2D]) = device => cmd_set_scissor;
        set_blend_constants(blend_constants: &[f32; 4]) = device => cmd_set_blend_constants;
        set_stencil_compare_mask(face_mask: vk::StencilFaceFlags, compare_mask: u32)
            = device => cmd_set_stencil_compare_mask;
        set_stencil_reference(face_mask: vk::StencilFaceFlags, reference: u32)
            = device => cmd_set_stencil_reference;
        set_stencil_write_mask(face_mask: vk::StencilFaceFlags, write_mask: u32)
            = device => cmd_set_stencil_write_mask;
        set_depth_bias(constant_factor: f32, clamp: f32, slope_factor: f32)
            = device => cmd_set_depth_bias;
        set_depth_bounds(min_depth_bounds: f32, max_depth_bounds: f32)
            = device => cmd_set_depth_bounds;
        set_event(event: vk::Event, stage_flags: vk::PipelineStageFlags) = device => cmd_set_event;
        wait_events(events: &[vk::Event], src_stage_mask: vk::PipelineStageFlags,
                    dst_stage_mask: vk::PipelineStageFlags, memory_barriers: &[vk::MemoryBarrier<'_>],
                    buffer_barriers: &[vk::BufferMemoryBarrier<'_>],
                    image_barriers: &[vk::ImageMemoryBarrier<'_>])
            = device => cmd_wait_events;
        set_cull_mode_ext(cull_mode: vk::CullModeFlags) = extended_dynamic_state => cmd_set_cull_mode;
        set_depth_bounds_test_enable_ext(enable: bool)
            = extended_dynamic_state => cmd_set_depth_bounds_test_enable;
        set_depth_compare_op_ext(compare_op: vk::CompareOp)
            = extended_dynamic_state => cmd_set_depth_compare_op;
        set_depth_test_enable_ext(enable: bool) = extended_dynamic_state => cmd_set_depth_test_enable;
        set_depth_write_enable_ext(enable: bool)
            = extended_dynamic_state => cmd_set_depth_write_enable;
        set_primitive_restart_enable_ext(enable: bool)
            = extended_dynamic_state2 => cmd_set_primitive_restart_enable;
        set_rasterizer_discard_enable_ext(enable: bool)
            = extended_dynamic_state2 => cmd_set_rasterizer_discard_enable;
        set_conservative_rasterization_mode_ext(mode: vk::ConservativeRasterizationModeEXT)
            = extended_dynamic_state3 => cmd_set_conservative_rasterization_mode;
        set_line_rasterization_mode_ext(mode: vk::LineRasterizationModeEXT)
            = extended_dynamic_state3 => cmd_set_line_rasterization_mode;
        set_line_stipple_enable_ext(enable: bool)
            = extended_dynamic_state3 => cmd_set_line_stipple_enable;
        set_depth_bias_enable_ext(enable: bool)
            = extended_dynamic_state2 => cmd_set_depth_bias_enable;
        set_logic_op_enable_ext(enable: bool) = extended_dynamic_state3 => cmd_set_logic_op_enable;
        set_alpha_to_coverage_enable_ext(enable: bool)
            = extended_dynamic_state3 => cmd_set_alpha_to_coverage_enable;
        set_alpha_to_one_enable_ext(enable: bool)
            = extended_dynamic_state3 => cmd_set_alpha_to_one_enable;
        set_depth_clamp_enable_ext(enable: bool)
            = extended_dynamic_state3 => cmd_set_depth_clamp_enable;
        set_front_face_ext(front_face: vk::FrontFace) = extended_dynamic_state => cmd_set_front_face;
        set_logic_op_ext(logic_op: vk::LogicOp) = extended_dynamic_state2 => cmd_set_logic_op;
        set_patch_control_points_ext(patch_control_points: u32)
            = extended_dynamic_state2 => cmd_set_patch_control_points;
        set_color_write_mask_ext(first: u32, masks: &[vk::ColorComponentFlags])
            = extended_dynamic_state3 => cmd_set_color_write_mask;
        set_color_blend_enable_ext(first: u32, enables: &[vk::Bool32])
            = extended_dynamic_state3 => cmd_set_color_blend_enable;
        set_color_blend_equation_ext(first: u32, equations: &[vk::ColorBlendEquationEXT])
            = extended_dynamic_state3 => cmd_set_color_blend_equation;
        set_line_width(line_width: f32) = device => cmd_set_line_width;
        set_primitive_topology_ext(primitive_topology: vk::PrimitiveTopology)
            = extended_dynamic_state => cmd_set_primitive_topology;
        set_stencil_op_ext(face_mask: vk::StencilFaceFlags, fail_op: vk::StencilOp, pass_op: vk::StencilOp,
                           depth_fail_op: vk::StencilOp, compare_op: vk::CompareOp)
            = extended_dynamic_state => cmd_set_stencil_op;
        set_stencil_test_enable_ext(enable: bool)
            = extended_dynamic_state => cmd_set_stencil_test_enable;
        set_vertex_input_ext(bindings: &[vk::VertexInputBindingDescription2EXT<'_>],
                             attributes: &[vk::VertexInputAttributeDescription2EXT<'_>])
            = vertex_input_dynamic_state => cmd_set_vertex_input;
    }

    /// # Safety
    /// `data` has all that the template reads.
    pub unsafe fn push_descriptor_set_with_template_khr(
        &self,
        update_template: vk::DescriptorUpdateTemplate,
        layout: vk::PipelineLayout,
        set: u32,
        data: *const c_void,
    ) {
        // SAFETY: the caller promises that the data fits the template.
        unsafe {
            self.dld().push_descriptor.cmd_push_descriptor_set_with_template(
                self.handle,
                update_template,
                layout,
                set,
                data,
            );
        }
    }

    pub fn bind_vertex_buffers(
        &self,
        first: u32,
        count: u32,
        buffers: &[vk::Buffer],
        offsets: &[vk::DeviceSize],
    ) {
        let count = count as usize;
        // SAFETY: the buffer is recording, and both slices have `count` elements.
        unsafe {
            self.dld().device.cmd_bind_vertex_buffers(
                self.handle,
                first,
                &buffers[..count],
                &offsets[..count],
            );
        }
    }

    pub fn bind_vertex_buffer(&self, binding: u32, buffer: vk::Buffer, offset: vk::DeviceSize) {
        self.bind_vertex_buffers(binding, 1, &[buffer], &[offset]);
    }

    pub fn draw_indexed(
        &self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: u32,
        first_instance: u32,
    ) {
        // SAFETY: the buffer is recording.
        unsafe {
            self.dld().device.cmd_draw_indexed(
                self.handle,
                index_count,
                instance_count,
                first_index,
                vertex_offset.cast_signed(),
                first_instance,
            );
        }
    }

    pub fn draw_indirect_count(
        &self,
        src_buffer: vk::Buffer,
        src_offset: vk::DeviceSize,
        count_buffer: vk::Buffer,
        count_offset: vk::DeviceSize,
        draw_count: u32,
        stride: u32,
    ) {
        let draw = self.dld().vk_cmd_draw_indirect_count.expect("vkCmdDrawIndirectCount");
        // SAFETY: the buffer is recording.
        unsafe {
            draw(
                self.handle,
                src_buffer,
                src_offset,
                count_buffer,
                count_offset,
                draw_count,
                stride,
            );
        }
    }

    pub fn draw_indexed_indirect_count(
        &self,
        src_buffer: vk::Buffer,
        src_offset: vk::DeviceSize,
        count_buffer: vk::Buffer,
        count_offset: vk::DeviceSize,
        draw_count: u32,
        stride: u32,
    ) {
        let draw =
            self.dld().vk_cmd_draw_indexed_indirect_count.expect("vkCmdDrawIndexedIndirectCount");
        // SAFETY: the buffer is recording.
        unsafe {
            draw(
                self.handle,
                src_buffer,
                src_offset,
                count_buffer,
                count_offset,
                draw_count,
                stride,
            );
        }
    }

    pub fn draw_indirect_byte_count_ext(
        &self,
        instance_count: u32,
        first_instance: u32,
        counter_buffer: vk::Buffer,
        counter_buffer_offset: vk::DeviceSize,
        counter_offset: u32,
        stride: u32,
    ) {
        // SAFETY: the buffer is recording, and the device has the extension.
        unsafe {
            (self.dld().transform_feedback.fp().cmd_draw_indirect_byte_count_ext)(
                self.handle,
                instance_count,
                first_instance,
                counter_buffer,
                counter_buffer_offset,
                counter_offset,
                stride,
            );
        }
    }

    pub fn clear_color_image(
        &self,
        image: vk::Image,
        layout: vk::ImageLayout,
        color: vk::ClearColorValue,
        ranges: &[vk::ImageSubresourceRange],
    ) {
        // SAFETY: the buffer is recording.
        unsafe {
            self.dld().device.cmd_clear_color_image(self.handle, image, layout, &color, ranges);
        }
    }

    pub fn clear_depth_stencil_image(
        &self,
        image: vk::Image,
        layout: vk::ImageLayout,
        value: vk::ClearDepthStencilValue,
        ranges: &[vk::ImageSubresourceRange],
    ) {
        // SAFETY: the buffer is recording.
        unsafe {
            self.dld().device.cmd_clear_depth_stencil_image(
                self.handle,
                image,
                layout,
                &value,
                ranges,
            );
        }
    }

    pub fn pipeline_barrier(
        &self,
        src_stage_mask: vk::PipelineStageFlags,
        dst_stage_mask: vk::PipelineStageFlags,
        dependency_flags: vk::DependencyFlags,
        memory_barriers: &[vk::MemoryBarrier<'_>],
        buffer_barriers: &[vk::BufferMemoryBarrier<'_>],
        image_barriers: &[vk::ImageMemoryBarrier<'_>],
    ) {
        const MAX_BARRIERS: usize = 16;
        if let Some(cmd_pipeline_barrier2) = self.dld().vk_cmd_pipeline_barrier2
            && memory_barriers.len() <= MAX_BARRIERS
            && buffer_barriers.len() <= MAX_BARRIERS
            && image_barriers.len() <= MAX_BARRIERS
        {
            // The bits of the first 32 are the same in both kinds.
            let stages = |mask: vk::PipelineStageFlags| {
                vk::PipelineStageFlags2::from_raw(u64::from(mask.as_raw()))
            };
            let access =
                |mask: vk::AccessFlags| vk::AccessFlags2::from_raw(u64::from(mask.as_raw()));
            let src_stage_mask2 = stages(src_stage_mask);
            let dst_stage_mask2 = stages(dst_stage_mask);

            let mut memory_barriers2 = [vk::MemoryBarrier2::default(); MAX_BARRIERS];
            for (barrier2, barrier) in memory_barriers2.iter_mut().zip(memory_barriers) {
                *barrier2 = vk::MemoryBarrier2::default()
                    .src_stage_mask(src_stage_mask2)
                    .src_access_mask(access(barrier.src_access_mask))
                    .dst_stage_mask(dst_stage_mask2)
                    .dst_access_mask(access(barrier.dst_access_mask));
            }
            let mut buffer_barriers2 = [vk::BufferMemoryBarrier2::default(); MAX_BARRIERS];
            for (barrier2, barrier) in buffer_barriers2.iter_mut().zip(buffer_barriers) {
                *barrier2 = vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(src_stage_mask2)
                    .src_access_mask(access(barrier.src_access_mask))
                    .dst_stage_mask(dst_stage_mask2)
                    .dst_access_mask(access(barrier.dst_access_mask))
                    .src_queue_family_index(barrier.src_queue_family_index)
                    .dst_queue_family_index(barrier.dst_queue_family_index)
                    .buffer(barrier.buffer)
                    .offset(barrier.offset)
                    .size(barrier.size);
            }
            let mut image_barriers2 = [vk::ImageMemoryBarrier2::default(); MAX_BARRIERS];
            for (barrier2, barrier) in image_barriers2.iter_mut().zip(image_barriers) {
                *barrier2 = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src_stage_mask2)
                    .src_access_mask(access(barrier.src_access_mask))
                    .dst_stage_mask(dst_stage_mask2)
                    .dst_access_mask(access(barrier.dst_access_mask))
                    .old_layout(barrier.old_layout)
                    .new_layout(barrier.new_layout)
                    .src_queue_family_index(barrier.src_queue_family_index)
                    .dst_queue_family_index(barrier.dst_queue_family_index)
                    .image(barrier.image)
                    .subresource_range(barrier.subresource_range);
            }
            let dependency_info = vk::DependencyInfo::default()
                .dependency_flags(dependency_flags)
                .memory_barriers(&memory_barriers2[..memory_barriers.len()])
                .buffer_memory_barriers(&buffer_barriers2[..buffer_barriers.len()])
                .image_memory_barriers(&image_barriers2[..image_barriers.len()]);
            // SAFETY: the buffer is recording, and the barriers live through the call.
            unsafe { cmd_pipeline_barrier2(self.handle, &dependency_info) };
            return;
        }
        // SAFETY: the buffer is recording.
        unsafe {
            self.dld().device.cmd_pipeline_barrier(
                self.handle,
                src_stage_mask,
                dst_stage_mask,
                dependency_flags,
                memory_barriers,
                buffer_barriers,
                image_barriers,
            );
        }
    }

    /// `PipelineBarrier(src, dst, flags)`
    pub fn pipeline_barrier_none(
        &self,
        src_stage_mask: vk::PipelineStageFlags,
        dst_stage_mask: vk::PipelineStageFlags,
        dependency_flags: vk::DependencyFlags,
    ) {
        self.pipeline_barrier(src_stage_mask, dst_stage_mask, dependency_flags, &[], &[], &[]);
    }

    /// `PipelineBarrier(src, dst, flags, const VkMemoryBarrier&)`
    pub fn pipeline_barrier_memory(
        &self,
        src_stage_mask: vk::PipelineStageFlags,
        dst_stage_mask: vk::PipelineStageFlags,
        dependency_flags: vk::DependencyFlags,
        memory_barrier: &vk::MemoryBarrier<'_>,
    ) {
        self.pipeline_barrier(
            src_stage_mask,
            dst_stage_mask,
            dependency_flags,
            std::slice::from_ref(memory_barrier),
            &[],
            &[],
        );
    }

    /// `PipelineBarrier(src, dst, flags, const VkBufferMemoryBarrier&)`
    pub fn pipeline_barrier_buffer(
        &self,
        src_stage_mask: vk::PipelineStageFlags,
        dst_stage_mask: vk::PipelineStageFlags,
        dependency_flags: vk::DependencyFlags,
        buffer_barrier: &vk::BufferMemoryBarrier<'_>,
    ) {
        self.pipeline_barrier(
            src_stage_mask,
            dst_stage_mask,
            dependency_flags,
            &[],
            std::slice::from_ref(buffer_barrier),
            &[],
        );
    }

    /// `PipelineBarrier(src, dst, flags, const VkImageMemoryBarrier&)`
    pub fn pipeline_barrier_image(
        &self,
        src_stage_mask: vk::PipelineStageFlags,
        dst_stage_mask: vk::PipelineStageFlags,
        dependency_flags: vk::DependencyFlags,
        image_barrier: &vk::ImageMemoryBarrier<'_>,
    ) {
        self.pipeline_barrier(
            src_stage_mask,
            dst_stage_mask,
            dependency_flags,
            &[],
            &[],
            std::slice::from_ref(image_barrier),
        );
    }

    /// `PushConstants(layout, flags, const T&)`. `T` is `repr(C)` and has no padding.
    pub fn push_constants<T: Copy>(
        &self,
        layout: vk::PipelineLayout,
        flags: vk::ShaderStageFlags,
        data: &T,
    ) {
        // SAFETY: the bytes of a plain value, of its size.
        let bytes = unsafe {
            std::slice::from_raw_parts(std::ptr::from_ref(data).cast::<u8>(), size_of::<T>())
        };
        self.push_constants_raw(layout, flags, 0, bytes);
    }

    /// `SetDepthBias(constant_factor, clamp, slope_factor, extra)`
    pub fn set_depth_bias_representation(
        &self,
        constant_factor: f32,
        clamp: f32,
        slope_factor: f32,
        extra: &mut vk::DepthBiasRepresentationInfoEXT<'_>,
    ) {
        let info = vk::DepthBiasInfoEXT::default()
            .push_next(extra)
            .depth_bias_constant_factor(constant_factor)
            .depth_bias_clamp(clamp)
            .depth_bias_slope_factor(slope_factor);
        // SAFETY: the buffer is recording, and the device has the extension.
        unsafe {
            (self.dld().depth_bias_control.fp().cmd_set_depth_bias2_ext)(self.handle, &info);
        }
    }

    /// Empty sizes or strides are null pointers.
    pub fn bind_vertex_buffers2_ext(
        &self,
        first_binding: u32,
        binding_count: u32,
        buffers: &[vk::Buffer],
        offsets: &[vk::DeviceSize],
        sizes: &[vk::DeviceSize],
        strides: &[vk::DeviceSize],
    ) {
        let count = binding_count as usize;
        assert!(buffers.len() >= count && offsets.len() >= count);
        assert!(sizes.is_empty() || sizes.len() >= count);
        assert!(strides.is_empty() || strides.len() >= count);
        // SAFETY: the buffer is recording, and the arrays have `binding_count` elements or are null.
        unsafe {
            (self.dld().extended_dynamic_state.fp().cmd_bind_vertex_buffers2_ext)(
                self.handle,
                first_binding,
                binding_count,
                buffers.as_ptr(),
                offsets.as_ptr(),
                or_null(sizes),
                or_null(strides),
            );
        }
    }

    pub fn set_line_stipple_ext(&self, factor: u32, pattern: u16) {
        // SAFETY: the buffer is recording, and the device has the extension.
        unsafe {
            (self.dld().line_rasterization.fp().cmd_set_line_stipple_ext)(
                self.handle,
                factor,
                pattern,
            );
        }
    }

    pub fn set_color_write_enable_ext(&self, enables: &[vk::Bool32]) {
        // SAFETY: the buffer is recording, and the device has the extension.
        unsafe {
            (self.dld().color_write_enable.fp().cmd_set_color_write_enable_ext)(
                self.handle,
                enables.len() as u32,
                enables.as_ptr(),
            );
        }
    }

    /// Empty sizes are a null pointer.
    pub fn bind_transform_feedback_buffers_ext(
        &self,
        first: u32,
        count: u32,
        buffers: &[vk::Buffer],
        offsets: &[vk::DeviceSize],
        sizes: &[vk::DeviceSize],
    ) {
        let length = count as usize;
        assert!(buffers.len() >= length && offsets.len() >= length);
        assert!(sizes.is_empty() || sizes.len() >= length);
        // SAFETY: the buffer is recording, and the arrays have `count` elements or are null.
        unsafe {
            (self.dld().transform_feedback.fp().cmd_bind_transform_feedback_buffers_ext)(
                self.handle,
                first,
                count,
                buffers.as_ptr(),
                offsets.as_ptr(),
                or_null(sizes),
            );
        }
    }

    /// Empty counter buffers or offsets are null pointers.
    pub fn begin_transform_feedback_ext(
        &self,
        first_counter_buffer: u32,
        counter_buffers_count: u32,
        counter_buffers: &[vk::Buffer],
        counter_buffer_offsets: &[vk::DeviceSize],
    ) {
        // SAFETY: the buffer is recording, and the arrays have as many elements as are counted or are null.
        unsafe {
            (self.dld().transform_feedback.fp().cmd_begin_transform_feedback_ext)(
                self.handle,
                first_counter_buffer,
                counter_buffers_count,
                or_null(counter_buffers),
                or_null(counter_buffer_offsets),
            );
        }
    }

    /// Empty counter buffers or offsets are null pointers.
    pub fn end_transform_feedback_ext(
        &self,
        first_counter_buffer: u32,
        counter_buffers_count: u32,
        counter_buffers: &[vk::Buffer],
        counter_buffer_offsets: &[vk::DeviceSize],
    ) {
        // SAFETY: the buffer is recording, and the arrays have as many elements as are counted or are null.
        unsafe {
            (self.dld().transform_feedback.fp().cmd_end_transform_feedback_ext)(
                self.handle,
                first_counter_buffer,
                counter_buffers_count,
                or_null(counter_buffers),
                or_null(counter_buffer_offsets),
            );
        }
    }

    pub fn begin_conditional_rendering_ext(&self, info: &vk::ConditionalRenderingBeginInfoEXT<'_>) {
        // SAFETY: the buffer is recording, and the device has the extension.
        unsafe {
            (self.dld().conditional_rendering.fp().cmd_begin_conditional_rendering_ext)(
                self.handle,
                info,
            );
        }
    }

    pub fn end_conditional_rendering_ext(&self) {
        // SAFETY: the buffer is recording, and the device has the extension.
        unsafe {
            (self.dld().conditional_rendering.fp().cmd_end_conditional_rendering_ext)(self.handle);
        }
    }

    /// Nothing without VK_EXT_debug_utils, which the callers in C++ ask for first.
    pub fn begin_debug_utils_label_ext(&self, label: &str, color: [f32; 4]) {
        if let Some(debug_utils) = &self.dld().debug_utils {
            let label = CString::new(label.replace('\0', "")).unwrap_or_default();
            let label_info = vk::DebugUtilsLabelEXT::default().label_name(&label).color(color);
            // SAFETY: the buffer is recording, and the label lives through the call.
            unsafe { debug_utils.cmd_begin_debug_utils_label(self.handle, &label_info) };
        }
    }

    pub fn end_debug_utils_label_ext(&self) {
        if let Some(debug_utils) = &self.dld().debug_utils {
            // SAFETY: the buffer is recording and a label is open.
            unsafe { debug_utils.cmd_end_debug_utils_label(self.handle) };
        }
    }
}

pub fn available_version(entry: &ash::Entry) -> u32 {
    // SAFETY: the library is loaded.
    match unsafe { entry.try_enumerate_instance_version() } {
        Ok(Some(version)) => version,
        // If the procedure is not found, Vulkan 1.0 is assumed
        Ok(None) => vk::API_VERSION_1_0,
        Err(result) => {
            log_error!("vkEnumerateInstanceVersion returned {result:?}, assuming Vulkan 1.1");
            vk::API_VERSION_1_1
        }
    }
}

pub fn enumerate_instance_extension_properties(
    entry: &ash::Entry,
) -> Option<Vec<vk::ExtensionProperties>> {
    // SAFETY: the library is loaded.
    unsafe { entry.enumerate_instance_extension_properties(None) }.ok()
}

pub fn enumerate_instance_layer_properties(entry: &ash::Entry) -> Option<Vec<vk::LayerProperties>> {
    // SAFETY: the library is loaded.
    unsafe { entry.enumerate_instance_layer_properties() }.ok()
}

pub fn get_driver_name(driver: &vk::PhysicalDeviceDriverProperties<'_>) -> String {
    match driver.driver_id {
        vk::DriverId::AMD_PROPRIETARY => "AMD",
        vk::DriverId::AMD_OPEN_SOURCE => "AMDVLK",
        vk::DriverId::MESA_RADV => "RADV",
        vk::DriverId::NVIDIA_PROPRIETARY => "Nvidia",
        vk::DriverId::INTEL_PROPRIETARY_WINDOWS => "Intel",
        vk::DriverId::INTEL_OPEN_SOURCE_MESA => "ANV",
        vk::DriverId::IMAGINATION_PROPRIETARY => "PowerVR",
        vk::DriverId::QUALCOMM_PROPRIETARY => "Qualcomm",
        vk::DriverId::ARM_PROPRIETARY => "Mali",
        vk::DriverId::SAMSUNG_PROPRIETARY => "Xclipse",
        vk::DriverId::GOOGLE_SWIFTSHADER => "SwiftShader",
        vk::DriverId::BROADCOM_PROPRIETARY => "Broadcom",
        vk::DriverId::MESA_LLVMPIPE => "llvmpipe",
        vk::DriverId::MOLTENVK => "MoltenVK",
        vk::DriverId::VERISILICON_PROPRIETARY => "Vivante",
        vk::DriverId::MESA_TURNIP => "Turnip",
        vk::DriverId::MESA_V3DV => "V3DV",
        vk::DriverId::MESA_PANVK => "PanVK",
        vk::DriverId::MESA_VENUS => "Venus",
        vk::DriverId::MESA_DOZEN => "Dozen",
        vk::DriverId::MESA_NVK => "NVK",
        vk::DriverId::IMAGINATION_OPEN_SOURCE_MESA => "PVR",
        // VK_DRIVER_ID_MESA_HONEYKRISP and VK_DRIVER_ID_MESA_KOSMICKRISP, which `ash` 0.38 does not know yet.
        id if id.as_raw() == 26 => "HoneyKrisp",
        id if id.as_raw() == 28 => "KosmicKrisp",
        _ => {
            return driver
                .driver_name_as_c_str()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
        }
    }
    .to_owned()
}

/// The upstream reference: `video_core/vulkan_common/vulkan_instance.h`, `vulkan_instance.cpp`. Left out: what Streamline asks for (DLSS), and
/// the address map (`NX2EMU_FAULT_MAP`).
pub mod vulkan_instance {
    use super::*;

    /// `Core::Frontend::WindowSystemType`
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum WindowSystemType {
        #[default]
        Headless,
        Windows,
        X11,
        Wayland,
        Cocoa,
        Android,
        Xcb,
    }

    /// Whether the driver lists an extension. Silent: an optional extension may be missing.
    fn has_extension(properties: &[vk::ExtensionProperties], extension: &CStr) -> bool {
        properties.iter().any(|property| property.extension_name_as_c_str() == Ok(extension))
    }

    fn are_extensions_supported(
        properties: &[vk::ExtensionProperties],
        extensions: &[&'static CStr],
    ) -> bool {
        for extension in extensions {
            if !has_extension(properties, extension) {
                log_error!("Required instance extension {extension:?} is not available");
                return false;
            }
        }
        true
    }

    pub fn required_extensions(
        properties: &[vk::ExtensionProperties],
        window_type: WindowSystemType,
        enable_validation: bool,
    ) -> Vec<&'static CStr> {
        let mut extensions = Vec::with_capacity(7);
        // Headless presents to VK_EXT_headless_surface where the driver has it (GPU trace replay).
        let headless_surface = window_type == WindowSystemType::Headless
            && has_extension(properties, ext::headless_surface::NAME);
        match window_type {
            WindowSystemType::Headless => {
                if headless_surface {
                    extensions.push(ext::headless_surface::NAME);
                }
            }
            WindowSystemType::Windows if cfg!(windows) => {
                extensions.push(khr::win32_surface::NAME);
            }
            WindowSystemType::Cocoa if cfg!(target_vendor = "apple") => {
                extensions.push(ext::metal_surface::NAME);
            }
            WindowSystemType::Android if cfg!(target_os = "android") => {
                extensions.push(khr::android_surface::NAME);
            }
            WindowSystemType::Xcb if cfg!(target_os = "haiku") => {
                extensions.push(khr::xcb_surface::NAME);
            }
            WindowSystemType::X11 => extensions.push(khr::xlib_surface::NAME),
            WindowSystemType::Wayland => extensions.push(khr::wayland_surface::NAME),
            _ => log_error!("Presentation not supported on this platform"),
        }
        if window_type != WindowSystemType::Headless || headless_surface {
            extensions.push(khr::surface::NAME);
            if has_extension(properties, ext::swapchain_colorspace::NAME) {
                extensions.push(ext::swapchain_colorspace::NAME);
            }
            // Surface queries for present ids and present waits (VK_KHR_present_id2/wait2).
            if has_extension(properties, khr::get_surface_capabilities2::NAME) {
                extensions.push(khr::get_surface_capabilities2::NAME);
            }
        }
        // Probe optional extensions against the same snapshot the caller verifies against, so the check here and the
        // verification in CreateInstance can never disagree (see TOCTOU note below).
        if cfg!(target_vendor = "apple")
            && has_extension(properties, khr::portability_enumeration::NAME)
        {
            extensions.push(khr::portability_enumeration::NAME);
        }
        if enable_validation && has_extension(properties, ext::debug_utils::NAME) {
            extensions.push(ext::debug_utils::NAME);
        }
        extensions
    }

    fn layers(enable_validation: bool) -> Vec<&'static CStr> {
        let mut layers = Vec::new();
        if enable_validation {
            layers.push(c"VK_LAYER_KHRONOS_validation");
        }
        layers
    }

    fn remove_unavailable_layers(entry: &ash::Entry, layers: &mut Vec<&'static CStr>) {
        let Some(layer_properties) = enumerate_instance_layer_properties(entry) else {
            log_error!("Failed to query layer properties, disabling layers");
            layers.clear();
            return;
        };
        layers.retain(|layer| {
            let is_there =
                layer_properties.iter().any(|property| property.layer_name_as_c_str() == Ok(layer));
            if !is_there {
                log_error!("Layer {layer:?} not available, removing it");
            }
            is_there
        });
    }

    /// Loads the library and makes the instance.
    pub fn create_instance(
        required_version: u32,
        window_type: WindowSystemType,
        enable_validation: bool,
    ) -> VkResult<Instance> {
        // SAFETY: the system's Vulkan loader is trusted to run its start code.
        let entry = match unsafe { ash::Entry::load() } {
            Ok(entry) => entry,
            Err(error) => {
                log_error!("Vulkan library not available: {error}");
                return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
            }
        };
        // Enumerate instance extensions exactly once. RequiredExtensions() used to enumerate a second time internally; if the
        // driver returned a different set between the two calls (a real TOCTOU seen on some AMD iGPU drivers), an extension
        // added to the list could be missing from the verification snapshot, throwing EXTENSION_NOT_PRESENT on an otherwise
        // valid launch. Sharing one snapshot for both the optional-extension probe and the final check removes that window.
        let Some(properties) = enumerate_instance_extension_properties(&entry) else {
            log_error!("Failed to query instance extension properties");
            return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
        };
        let extensions = required_extensions(&properties, window_type, enable_validation);
        if !are_extensions_supported(&properties, &extensions) {
            return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
        }
        let mut layers = layers(enable_validation);
        remove_unavailable_layers(&entry, &mut layers);

        let available_version = available_version(&entry);
        if available_version < required_version {
            log_error!(
                "Vulkan {}.{} is not supported, {}.{} is required",
                vk::api_version_major(available_version),
                vk::api_version_minor(available_version),
                vk::api_version_major(required_version),
                vk::api_version_minor(required_version)
            );
            return Err(vk::Result::ERROR_INCOMPATIBLE_DRIVER);
        }
        // Made on another thread, as C++ does with std::async.
        std::thread::scope(|scope| {
            scope
                .spawn(|| Instance::create(available_version, &layers, &extensions, entry))
                .join()
                .unwrap_or(Err(vk::Result::ERROR_INITIALIZATION_FAILED))
        })
    }
}
