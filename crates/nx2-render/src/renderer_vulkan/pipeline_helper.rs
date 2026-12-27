//! `video_core/renderer_vulkan/pipeline_helper` (.h) (upstream reference).
//!
//! What a pipeline has references to in C++ comes with each call here: [`ConfigureContext`] holds it, and the macros
//! `buffers!` and `textures!` give the caches their runtimes from it, as in the rasterizer.
//!
//! Left out: `OcarinaFsrLodBias` (pipeline_helper.h:614), an upscaler's setting for one game. Without it the samplers of a
//! large array are always stable.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

pub mod pipeline_build;
pub mod pipeline_build_failure;
pub mod pipeline_build_trace;
pub mod pipeline_statistics;
pub mod vk_descriptor_buffer;

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};

use ash::vk;

use self::vk_descriptor_buffer::DescriptorBufferRing;
use crate::memory_manager::MemoryManager;
use crate::renderer_vulkan::FastHashMap;
use crate::renderer_vulkan::blit_image::BlitImageHelper;
use crate::renderer_vulkan::vk_bindless::{BindlessHeap, BindlessRegistry};
use crate::renderer_vulkan::vk_buffer_cache::{BufferCache, BufferCacheRuntime};
use crate::renderer_vulkan::vk_descriptor_pool::{self, DescriptorPool, PipelineLayoutCache};
use crate::renderer_vulkan::vk_rasterizer::ChannelInfo;
use crate::renderer_vulkan::vk_render_pass_cache::RenderPassCache;
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_staging_buffer_pool::StagingBufferPool;
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::renderer_vulkan::vk_texture_cache::{ImageView, TextureCacheRuntime};
use crate::renderer_vulkan::vk_update_descriptor::{
    ComputePassDescriptorQueue, DescriptorUpdateEntry, GuestDescriptorQueue,
};
use crate::shader_environment::cityhash::city_hash64;
use crate::shader_environment::shader_info::spirv::{
    MESH_EMULATION_BASE_OFFSET, NUM_TEXTURE_AND_IMAGE_SCALING_WORDS, NUM_TEXTURE_SCALING_WORDS,
    RenderAreaLayout, RescalingLayout,
};
use crate::shader_environment::shader_info::{
    self, Descriptor, ImageFormat, Info, TextureDescriptor, num_descriptors,
};
use crate::surface::{self, PixelFormat};
use crate::texture_cache::texture_cache_base::ImageViewInOut;
use crate::texture_cache::texture_cache_base::TextureCache;
use crate::texture_cache::types::{ImageViewId, NULL_IMAGE_VIEW_ID, SamplerId};
use crate::vulkan_common::vulkan_device::{Device, descriptor_limits};
use crate::vulkan_common::vulkan_memory_allocator::MemoryAllocator;
use crate::vulkan_common::vulkan_wrapper as vkw;
use crate::vulkan_common::vulkan_wrapper::{CommandBuffer, VkResult};

/// Multiplier of the hashes here
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// What the classes of the pipelines store references to, in the order in which the rasterizer gives it.
/// During `GPURender` (`configure_render`), `buffer_cache` and `buffer_cache_runtime` are `None`
/// and `null_buffer_address` carries the pre-initialized null buffer BDA, so `GPURender` holds
/// zero mutable references to `GPUBack`-owned buffer cache state.
pub struct ConfigureContext<'a, 'c> {
    pub scheduler: &'a mut Scheduler,
    pub state_tracker: &'a mut StateTracker,
    pub buffer_cache: Option<&'a mut BufferCache>,
    pub buffer_cache_runtime: Option<&'a mut BufferCacheRuntime>,
    pub null_buffer_address: vk::DeviceAddress,
    pub texture_cache: &'a mut TextureCache,
    pub texture_cache_runtime: &'a mut TextureCacheRuntime,
    pub memory_allocator: &'a MemoryAllocator,
    pub staging_pool: &'a mut StagingBufferPool,
    pub blit_image: &'a mut BlitImageHelper,
    pub descriptor_pool: &'a mut DescriptorPool,
    pub guest_descriptor_queue: &'a mut GuestDescriptorQueue,
    pub compute_pass_descriptor_queue: &'a mut ComputePassDescriptorQueue,
    pub descriptor_buffer_ring: &'a mut DescriptorBufferRing,
    pub bindless_heap: Option<&'a mut BindlessHeap>,
    pub render_pass_cache: &'a mut RenderPassCache,
    pub channel: &'a mut ChannelInfo<'c>,
}

impl<'c> ConfigureContext<'_, 'c> {
    /// `gpu_memory` of the bound channel
    #[must_use]
    pub fn gpu_memory(&self) -> &'c MemoryManager {
        self.channel.gpu_memory
    }

    #[must_use]
    pub fn buffer_cache(&mut self) -> &mut BufferCache {
        self.buffer_cache.as_deref_mut().expect("buffer_cache required outside ConfigureRender")
    }

    #[must_use]
    pub fn buffer_cache_runtime(&mut self) -> &mut BufferCacheRuntime {
        self.buffer_cache_runtime
            .as_deref_mut()
            .expect("buffer_cache_runtime required outside ConfigureRender")
    }
}

/// `PushConstants(layout, flags, offset, size, values)` with the bytes of a plain value that has no padding
pub fn push_constants_at<T: Copy>(
    cmdbuf: CommandBuffer,
    layout: vk::PipelineLayout,
    flags: vk::ShaderStageFlags,
    offset: u32,
    data: &T,
) {
    // SAFETY: the bytes of a plain value, of its size.
    let bytes =
        unsafe { std::slice::from_raw_parts(std::ptr::from_ref(data).cast(), size_of::<T>()) };
    cmdbuf.push_constants_raw(layout, flags, offset, bytes);
}

/// Descriptor entries that a recorded command reads: the queue's payload, which stays until the frame's work is done.
#[derive(Clone, Copy)]
pub struct DescriptorData(pub *const DescriptorUpdateEntry);
// SAFETY: the worker thread only reads the entries, which the recording thread leaves alone until the frame comes around.
unsafe impl Send for DescriptorData {}

impl DescriptorData {
    #[must_use]
    pub const fn get(self) -> *const DescriptorUpdateEntry {
        self.0
    }
}

/// The buffer cache's runtime with what it reaches
macro_rules! buffer_runtime {
    ($context:expr) => {
        $crate::renderer_vulkan::vk_buffer_cache::Runtime {
            this: $context
                .buffer_cache_runtime
                .as_deref_mut()
                .expect("buffer_cache_runtime required outside ConfigureRender"),
            memory_allocator: $context.memory_allocator,
            scheduler: Some(&mut *$context.scheduler),
            state_tracker: Some(&mut *$context.state_tracker),
            staging_pool: Some(&mut *$context.staging_pool),
            guest_descriptor_queue: &mut *$context.guest_descriptor_queue,
            compute_pass_descriptor_queue: Some(&mut *$context.compute_pass_descriptor_queue),
            descriptor_pool: Some(&mut *$context.descriptor_pool),
        }
    };
}

/// A function of the buffer cache that reaches its runtime
macro_rules! buffers {
    ($context:expr, $function:ident($($argument:expr),* $(,)?)) => {{
        let (buffer_cache, mut runtime) = (
            $context
                .buffer_cache
                .as_deref_mut()
                .expect("buffer_cache required outside ConfigureRender"),
            $crate::renderer_vulkan::vk_buffer_cache::Runtime {
                this: $context
                    .buffer_cache_runtime
                    .as_deref_mut()
                    .expect("buffer_cache_runtime required outside ConfigureRender"),
                memory_allocator: $context.memory_allocator,
                scheduler: Some(&mut *$context.scheduler),
                state_tracker: Some(&mut *$context.state_tracker),
                staging_pool: Some(&mut *$context.staging_pool),
                guest_descriptor_queue: &mut *$context.guest_descriptor_queue,
                compute_pass_descriptor_queue: Some(&mut *$context.compute_pass_descriptor_queue),
                descriptor_pool: Some(&mut *$context.descriptor_pool),
            },
        );
        buffer_cache.$function(&mut runtime, $($argument),*)
    }};
}

/// A function of the texture cache that reaches its runtime
macro_rules! textures {
    ($context:expr, $function:ident($($argument:expr),* $(,)?)) => {{
        let mut caches_flush = match (
            $context.buffer_cache.as_deref_mut(),
            $context.buffer_cache_runtime.as_deref_mut(),
        ) {
            (Some(buffer_cache), Some(buffer_cache_runtime)) => {
                Some($crate::renderer_vulkan::vk_rasterizer::CachesFlush {
                    buffer_cache,
                    buffer_cache_runtime,
                    guest_descriptor_queue: &mut *$context.guest_descriptor_queue,
                    queries: $context.channel.queries.as_mut(),
                })
            }
            _ => None,
        };
        let mut runtime = $crate::renderer_vulkan::vk_texture_cache::Runtime {
            this: &mut *$context.texture_cache_runtime,
            scheduler: &mut *$context.scheduler,
            state_tracker: &mut *$context.state_tracker,
            memory_allocator: $context.memory_allocator,
            staging_pool: &mut *$context.staging_pool,
            blit_image: &mut *$context.blit_image,
            render_pass_cache: &mut *$context.render_pass_cache,
            descriptor_pool: &mut *$context.descriptor_pool,
            compute_pass_descriptor_queue: &mut *$context.compute_pass_descriptor_queue,
            flush: caches_flush
                .as_mut()
                .map(|c| c as &mut dyn $crate::texture_cache::texture_cache_base::RasterizerFlush),
        };
        $context.texture_cache.$function(&mut runtime, $($argument),*)
    }};
}

pub(crate) use {buffer_runtime, buffers, textures};

#[must_use]
pub fn pixel_format_from_image_format(format: ImageFormat) -> Option<PixelFormat> {
    match format {
        ImageFormat::Typeless => None,
        ImageFormat::R8_UINT => Some(PixelFormat::R8_UINT),
        ImageFormat::R8_SINT => Some(PixelFormat::R8_SINT),
        ImageFormat::R16_UINT => Some(PixelFormat::R16_UINT),
        ImageFormat::R16_SINT => Some(PixelFormat::R16_SINT),
        ImageFormat::R32_UINT => Some(PixelFormat::R32_UINT),
        ImageFormat::R32G32_UINT => Some(PixelFormat::R32G32_UINT),
        ImageFormat::R32G32B32A32_UINT => Some(PixelFormat::R32G32B32A32_UINT),
    }
}

#[must_use]
pub fn descriptor_size_for_type(device: &Device, type_: vk::DescriptorType) -> vk::DeviceSize {
    let props = device.descriptor_buffer_properties();
    let robust = device.is_robust_buffer_access_enabled();
    let choose = |robust_size: usize, size: usize| if robust { robust_size } else { size };
    let size = match type_ {
        vk::DescriptorType::UNIFORM_BUFFER => choose(
            props.robust_uniform_buffer_descriptor_size,
            props.uniform_buffer_descriptor_size,
        ),
        vk::DescriptorType::STORAGE_BUFFER => choose(
            props.robust_storage_buffer_descriptor_size,
            props.storage_buffer_descriptor_size,
        ),
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER => choose(
            props.robust_uniform_texel_buffer_descriptor_size,
            props.uniform_texel_buffer_descriptor_size,
        ),
        vk::DescriptorType::STORAGE_TEXEL_BUFFER => choose(
            props.robust_storage_texel_buffer_descriptor_size,
            props.storage_texel_buffer_descriptor_size,
        ),
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER => props.combined_image_sampler_descriptor_size,
        vk::DescriptorType::STORAGE_IMAGE => props.storage_image_descriptor_size,
        _ => 0,
    };
    size as vk::DeviceSize
}

#[derive(Clone, Copy, Debug)]
pub struct DescriptorBufferBinding {
    pub type_: vk::DescriptorType,
    pub count: u32,
    pub offset: vk::DeviceSize,
    pub stride: vk::DeviceSize,
}

#[derive(Clone, Debug, Default)]
pub struct DescriptorBufferLayout {
    pub size: vk::DeviceSize,
    pub bindings: Vec<DescriptorBufferBinding>,
}

impl DescriptorBufferLayout {
    #[must_use]
    pub fn empty(&self) -> bool {
        self.bindings.is_empty()
    }
}

/// # Safety
/// `payload` has an entry for each descriptor of `layout`, of the kind that its binding says, and `host` has the layout's
/// size.
pub unsafe fn write_descriptor_buffer(
    device: &Device,
    layout: &DescriptorBufferLayout,
    mut payload: *const DescriptorUpdateEntry,
    host: *mut u8,
) {
    let dev = device.get_logical();
    for binding in &layout.bindings {
        for index in 0..binding.count {
            // SAFETY: the caller promises an entry for each descriptor.
            let entry = unsafe { &*payload };
            // SAFETY: as above.
            payload = unsafe { payload.add(1) };
            let mut address_info = vk::DescriptorAddressInfoEXT::default();
            let mut get_info = vk::DescriptorGetInfoEXT::default().ty(binding.type_);
            let is_image = matches!(
                binding.type_,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER | vk::DescriptorType::STORAGE_IMAGE
            );
            if !is_image {
                // SAFETY: the entry of a buffer was written as an address: the queue uses a descriptor buffer.
                let address = unsafe { entry.address };
                address_info = address_info
                    .address(address.address)
                    .range(address.range)
                    .format(address.format);
            }
            let image = &raw const entry.image;
            get_info.data = match binding.type_ {
                vk::DescriptorType::UNIFORM_BUFFER => {
                    vk::DescriptorDataEXT { p_uniform_buffer: &raw const address_info }
                }
                vk::DescriptorType::STORAGE_BUFFER => {
                    vk::DescriptorDataEXT { p_storage_buffer: &raw const address_info }
                }
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER => {
                    vk::DescriptorDataEXT { p_uniform_texel_buffer: &raw const address_info }
                }
                vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                    vk::DescriptorDataEXT { p_storage_texel_buffer: &raw const address_info }
                }
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
                    vk::DescriptorDataEXT { p_combined_image_sampler: image }
                }
                vk::DescriptorType::STORAGE_IMAGE => {
                    vk::DescriptorDataEXT { p_storage_image: image }
                }
                _ => continue,
            };
            let at = binding.offset + u64::from(index) * binding.stride;
            // SAFETY: the binding lies in the layout, whose size the caller promises for `host`.
            let descriptor = unsafe {
                std::slice::from_raw_parts_mut(host.add(at as usize), binding.stride as usize)
            };
            dev.get_descriptor_ext(&get_info, descriptor);
        }
    }
}

#[must_use]
pub fn num_descriptor_entries(info: &Info) -> u32 {
    num_descriptors(&info.constant_buffer_descriptors)
        + num_descriptors(&info.storage_buffers_descriptors)
        + num_descriptors(&info.texture_buffer_descriptors)
        + num_descriptors(&info.image_buffer_descriptors)
        + num_descriptors(&info.texture_descriptors)
        + num_descriptors(&info.image_descriptors)
}

/// Whether graphics programs keep large texture arrays in descriptor set 1 ([`shader_info::is_separate_texture_array`]): the
/// shader profile and every layout follow this. NX2EMU_NO_SEPARATE_ARRAYS=1 keeps them in set 0. Not with
/// update-after-bind pools, whose limits are counted over the whole layout.
#[must_use]
pub fn uses_separate_texture_arrays(device: &Device) -> bool {
    static DISABLED: LazyLock<bool> = LazyLock::new(|| {
        std::env::var("NX2EMU_NO_SEPARATE_ARRAYS")
            .is_ok_and(|value| !value.is_empty() && !value.starts_with('0'))
    });
    !*DISABLED && device.update_after_bind_sampled_limits().is_none()
}

/// Whether a stage with these flags keeps its large texture arrays in set 1.
#[must_use]
pub fn stage_separates_texture_arrays(stage: vk::ShaderStageFlags) -> bool {
    !stage.intersects(
        vk::ShaderStageFlags::COMPUTE
            | vk::ShaderStageFlags::TASK_EXT
            | vk::ShaderStageFlags::MESH_EXT,
    )
}

/// Set 1: the large texture arrays, in binding order, with the descriptors they hold.
#[derive(Clone, Copy, Debug)]
pub struct SeparateArray {
    pub binding: u32,
    pub count: u32,
}

pub struct DescriptorLayoutBuilder {
    device: Arc<Device>,
    separate_arrays: bool,
    is_compute: bool,
    uses_mesh: bool,
    mesh_emulation: bool,
    separate_bindings: Vec<vk::DescriptorSetLayoutBinding<'static>>,
    separate_arrays_list: Vec<SeparateArray>,
    bindings: Vec<vk::DescriptorSetLayoutBinding<'static>>,
    entries: Vec<vk::DescriptorUpdateTemplateEntry>,
    binding: u32,
    num_descriptors: u32,
    offset: usize,
}

fn layout_binding(
    binding: u32,
    type_: vk::DescriptorType,
    count: u32,
    stage: vk::ShaderStageFlags,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(type_)
        .descriptor_count(count)
        .stage_flags(stage)
}

impl DescriptorLayoutBuilder {
    #[must_use]
    pub fn new(device: &Arc<Device>) -> Self {
        Self {
            device: Arc::clone(device),
            separate_arrays: uses_separate_texture_arrays(device),
            is_compute: false,
            uses_mesh: false,
            mesh_emulation: false,
            separate_bindings: Vec::new(),
            separate_arrays_list: Vec::new(),
            bindings: Vec::new(),
            entries: Vec::new(),
            binding: 0,
            num_descriptors: 0,
            offset: 0,
        }
    }

    /// Whether the layout exceeds the core descriptor limits, which only sets from an
    /// update-after-bind pool may do: they count against the larger limits of such pools.
    #[must_use]
    pub fn uses_update_after_bind_pool(&self) -> bool {
        self.device.update_after_bind_sampled_limits().is_some()
            && descriptor_limits::exceeds_sampled_descriptor_limits(
                &self.bindings,
                &self.device.core_sampled_limits(),
            )
    }

    #[must_use]
    pub fn can_use_push_descriptor(&self) -> bool {
        if !self.device.is_khr_push_descriptor_supported()
            || self.num_descriptors > self.device.max_push_descriptors()
            || self.uses_update_after_bind_pool()
        {
            return false;
        }
        !self.device.is_ext_descriptor_buffer_supported()
            || self.device.descriptor_buffer_properties().bufferless_push_descriptors != 0
    }

    #[must_use]
    pub fn can_use_descriptor_buffer(&self) -> bool {
        let props = self.device.descriptor_buffer_properties();
        if !self.device.is_ext_descriptor_buffer_supported()
            || self.bindings.is_empty()
            || props.combined_image_sampler_descriptor_single_array == 0
            || self.uses_update_after_bind_pool()
        {
            return false;
        }
        props.bufferless_push_descriptors == 0 || !self.can_use_push_descriptor()
    }

    #[must_use]
    pub fn make_descriptor_buffer_layout(
        &self,
        layout: vk::DescriptorSetLayout,
    ) -> DescriptorBufferLayout {
        if layout == vk::DescriptorSetLayout::null() {
            return DescriptorBufferLayout::default();
        }
        let dev = self.device.get_logical();
        DescriptorBufferLayout {
            size: dev.get_descriptor_set_layout_size_ext(layout),
            bindings: self
                .bindings
                .iter()
                .map(|entry| DescriptorBufferBinding {
                    type_: entry.descriptor_type,
                    count: entry.descriptor_count,
                    offset: dev.get_descriptor_set_layout_binding_offset_ext(layout, entry.binding),
                    stride: descriptor_size_for_type(&self.device, entry.descriptor_type),
                })
                .collect(),
        }
    }

    pub fn create_descriptor_set_layout(
        &self,
        use_push_descriptor: bool,
        use_descriptor_buffer: bool,
    ) -> VkResult<vkw::DescriptorSetLayout> {
        if self.bindings.is_empty() && self.separate_bindings.is_empty() {
            return Ok(vkw::DescriptorSetLayout::default());
        }
        let mut flags = vk::DescriptorSetLayoutCreateFlags::empty();
        if use_push_descriptor {
            flags |= vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR;
        }
        if use_descriptor_buffer {
            flags |= vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT;
        }
        if !use_push_descriptor && !use_descriptor_buffer && self.uses_update_after_bind_pool() {
            flags |= vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL;
        }
        let binding_flags = vec![vk::DescriptorBindingFlags::PARTIALLY_BOUND; self.bindings.len()];
        let mut binding_flags_ci =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let mut ci =
            vk::DescriptorSetLayoutCreateInfo::default().flags(flags).bindings(&self.bindings);
        if !use_push_descriptor && self.device.is_descriptor_binding_partially_bound_supported() {
            ci = ci.push_next(&mut binding_flags_ci);
        }
        self.device.get_logical().create_descriptor_set_layout(&ci)
    }

    pub fn create_template(
        &self,
        descriptor_set_layout: vk::DescriptorSetLayout,
        pipeline_layout: vk::PipelineLayout,
        use_push_descriptor: bool,
    ) -> VkResult<vkw::DescriptorUpdateTemplate> {
        if self.entries.is_empty() {
            return Ok(vkw::DescriptorUpdateTemplate::default());
        }
        let type_ = if use_push_descriptor {
            vk::DescriptorUpdateTemplateType::PUSH_DESCRIPTORS_KHR
        } else {
            vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET
        };
        let bind_point = if self.is_compute {
            vk::PipelineBindPoint::COMPUTE
        } else {
            vk::PipelineBindPoint::GRAPHICS
        };
        self.device.get_logical().create_descriptor_update_template(
            &vk::DescriptorUpdateTemplateCreateInfo::default()
                .descriptor_update_entries(&self.entries)
                .template_type(type_)
                .descriptor_set_layout(descriptor_set_layout)
                .pipeline_bind_point(bind_point)
                .pipeline_layout(pipeline_layout)
                .set(0),
        )
    }

    pub fn create_separate_set_layout(&self) -> VkResult<vkw::DescriptorSetLayout> {
        if self.separate_bindings.is_empty() {
            return Ok(vkw::DescriptorSetLayout::default());
        }
        self.device.get_logical().create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&self.separate_bindings),
        )
    }

    pub fn create_pipeline_layout(
        &self,
        descriptor_set_layout: vk::DescriptorSetLayout,
        separate_set_layout: vk::DescriptorSetLayout,
    ) -> VkResult<vkw::PipelineLayout> {
        let size_offset =
            if self.is_compute { size_of_val(&RescalingLayout::default().down_factor) } else { 0 };
        let stage_flags = if self.is_compute {
            vk::ShaderStageFlags::COMPUTE
        } else if self.mesh_emulation {
            vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE
        } else if self.uses_mesh {
            vk::ShaderStageFlags::ALL_GRAPHICS
                | vk::ShaderStageFlags::TASK_EXT
                | vk::ShaderStageFlags::MESH_EXT
        } else {
            vk::ShaderStageFlags::ALL_GRAPHICS
        };
        let size = if self.mesh_emulation {
            MESH_EMULATION_BASE_OFFSET + size_of::<u32>() as u32
        } else {
            (size_of::<RescalingLayout>() - size_offset + size_of::<RenderAreaLayout>()) as u32
        };
        let ranges =
            [vk::PushConstantRange::default().stage_flags(stage_flags).offset(0).size(size)];
        let set_layouts = [descriptor_set_layout, separate_set_layout];
        let count = if separate_set_layout != vk::DescriptorSetLayout::null() {
            2
        } else {
            usize::from(descriptor_set_layout != vk::DescriptorSetLayout::null())
        };
        self.device.get_logical().create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts[..count])
                .push_constant_ranges(&ranges),
        )
    }

    /// The set and pipeline layouts from the cache, made on the first pipeline with these
    /// bindings, set flags and push constant range.
    pub fn get_layouts(
        &self,
        cache: &PipelineLayoutCache,
        use_push_descriptor: bool,
        use_descriptor_buffer: bool,
    ) -> VkResult<Arc<vk_descriptor_pool::Entry>> {
        let mut key = PipelineLayoutCache::make_key(
            use_push_descriptor,
            use_descriptor_buffer,
            self.is_compute,
            self.uses_mesh,
            self.mesh_emulation,
            &self.bindings,
        );
        if !self.separate_bindings.is_empty() {
            key.push(!0);
            for entry in &self.separate_bindings {
                key.extend([entry.binding, entry.descriptor_count, entry.stage_flags.as_raw()]);
            }
        }
        cache.get(key, || {
            let set =
                self.create_descriptor_set_layout(use_push_descriptor, use_descriptor_buffer)?;
            let separate_set = self.create_separate_set_layout()?;
            let pipeline = self.create_pipeline_layout(*set, *separate_set)?;
            Ok(vk_descriptor_pool::Entry { set, separate_set, pipeline })
        })
    }

    /// Mesh emulation: a graphics pipeline layout whose mesh program runs as a compute shader
    /// (its bindings carry VK_SHADER_STAGE_COMPUTE_BIT and so does the push constant range).
    pub fn enable_mesh_emulation(&mut self) {
        self.mesh_emulation = true;
    }

    fn push_binding(
        &mut self,
        binding: u32,
        type_: vk::DescriptorType,
        count: u32,
        stage: vk::ShaderStageFlags,
    ) {
        self.bindings.push(layout_binding(binding, type_, count, stage));
        self.entries.push(vk::DescriptorUpdateTemplateEntry {
            dst_binding: binding,
            dst_array_element: 0,
            descriptor_count: count,
            descriptor_type: type_,
            offset: self.offset,
            stride: size_of::<DescriptorUpdateEntry>(),
        });
        self.num_descriptors += count;
        self.offset += size_of::<DescriptorUpdateEntry>() * count as usize;
    }

    /// Mesh emulation: the output storage buffer the compute shader writes and the vertex
    /// shader reads, at an explicit binding (after every program's bindings).
    pub fn add_mesh_emulation_output(&mut self, output_binding: u32) {
        self.push_binding(
            output_binding,
            vk::DescriptorType::STORAGE_BUFFER,
            1,
            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::COMPUTE,
        );
        self.binding = self.binding.max(output_binding + 1);
    }

    pub fn add(&mut self, info: &Info, stage: vk::ShaderStageFlags) {
        self.is_compute |= stage.contains(vk::ShaderStageFlags::COMPUTE) && !self.mesh_emulation;
        self.uses_mesh |=
            stage.intersects(vk::ShaderStageFlags::TASK_EXT | vk::ShaderStageFlags::MESH_EXT);

        self.add_descriptors(
            vk::DescriptorType::UNIFORM_BUFFER,
            stage,
            &info.constant_buffer_descriptors,
        );
        self.add_descriptors(
            vk::DescriptorType::STORAGE_BUFFER,
            stage,
            &info.storage_buffers_descriptors,
        );
        self.add_descriptors(
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            stage,
            &info.texture_buffer_descriptors,
        );
        self.add_descriptors(
            vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            stage,
            &info.image_buffer_descriptors,
        );
        if self.separate_arrays && stage_separates_texture_arrays(stage) {
            self.add_textures(stage, &info.texture_descriptors);
        } else {
            self.add_descriptors(
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                stage,
                &info.texture_descriptors,
            );
        }
        self.add_descriptors(vk::DescriptorType::STORAGE_IMAGE, stage, &info.image_descriptors);
    }

    #[must_use]
    pub fn separate_arrays(&self) -> &[SeparateArray] {
        &self.separate_arrays_list
    }

    #[must_use]
    pub fn separate_bindings(&self) -> &[vk::DescriptorSetLayoutBinding<'static>] {
        &self.separate_bindings
    }

    fn add_textures(&mut self, stage: vk::ShaderStageFlags, descriptors: &[TextureDescriptor]) {
        for desc in descriptors {
            if !shader_info::is_separate_texture_array(desc) {
                self.add_descriptors(
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    stage,
                    std::slice::from_ref(desc),
                );
                continue;
            }
            let separate_binding = self.separate_bindings.len() as u32;
            self.separate_bindings.push(layout_binding(
                separate_binding,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                desc.count,
                stage,
            ));
            self.separate_arrays_list
                .push(SeparateArray { binding: separate_binding, count: desc.count });
        }
    }

    fn add_descriptors<D: Descriptor>(
        &mut self,
        type_: vk::DescriptorType,
        stage: vk::ShaderStageFlags,
        descriptors: &[D],
    ) {
        for desc in descriptors {
            self.push_binding(self.binding, type_, desc.count(), stage);
            self.binding += 1;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RescalingPushConstant {
    words: [u32; NUM_TEXTURE_AND_IMAGE_SCALING_WORDS],
    texture_ptr: usize,
    image_ptr: usize,
    texture_bit: u32,
    image_bit: u32,
}

impl Default for RescalingPushConstant {
    fn default() -> Self {
        Self {
            words: [0; NUM_TEXTURE_AND_IMAGE_SCALING_WORDS],
            texture_ptr: 0,
            image_ptr: NUM_TEXTURE_SCALING_WORDS,
            texture_bit: 1,
            image_bit: 1,
        }
    }
}

impl RescalingPushConstant {
    /// Sets a bit of the words, of which C++ would write past the array's end for more than they hold.
    fn push(&mut self, at: usize, bit: u32, is_rescaled: bool) {
        if is_rescaled && let Some(word) = self.words.get_mut(at) {
            *word |= bit;
        }
    }

    pub fn push_texture(&mut self, is_rescaled: bool) {
        self.push(self.texture_ptr, self.texture_bit, is_rescaled);
        self.texture_bit <<= 1;
        if self.texture_bit == 0 {
            self.texture_bit = 1;
            self.texture_ptr += 1;
        }
    }

    pub fn push_image(&mut self, is_rescaled: bool) {
        self.push(self.image_ptr, self.image_bit, is_rescaled);
        self.image_bit <<= 1;
        if self.image_bit == 0 {
            self.image_bit = 1;
            self.image_ptr += 1;
        }
    }

    #[must_use]
    pub const fn data(&self) -> &[u32; NUM_TEXTURE_AND_IMAGE_SCALING_WORDS] {
        &self.words
    }

    /// The words of an earlier draw's pushes (delta draws); push no more.
    pub fn assign(&mut self, data: &[u32; NUM_TEXTURE_AND_IMAGE_SCALING_WORDS]) {
        self.words = *data;
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RenderAreaPushConstant {
    pub uses_render_area: bool,
    pub words: [f32; 4],
}

/// Whether a depth-compare sample of image_view is undefined and its handle garbage: its format
/// has no depth comparison on this device (what the sample returns then differs between vendors)
/// and it is an integer or block-compressed color texture, or its handle was read from memory (a
/// handle program). A single-channel color texture with a cbuf handle may be one a game compares
/// on purpose, and keeps its view.
#[must_use]
pub fn is_uncomparable(image_view: &ImageView, read_from_memory: bool) -> bool {
    if image_view.supports_depth_comparison() {
        return false;
    }
    let format = image_view.format;
    read_from_memory
        || surface::is_pixel_format_integer(format)
        || surface::is_pixel_format_astc(format)
        || surface::is_pixel_format_bcn(format)
        || surface::is_pixel_format_etc2(format)
}

/// push_image_descriptors: the entries a large array of view and sampler pairs pushed.
///
/// A draw's set 1 shares them ([`SeparateArrayRef`]) where C++ points at them.
#[derive(Default)]
pub struct KeptArrayDescriptors {
    pub pairs: Vec<u64>,
    pub entries: Arc<Vec<DescriptorUpdateEntry>>,
    pub kind: u64,
    pub removal_serial: u64,
    pub scale_epoch: u64,
    pub sampler_changes: u64,
    /// The key of the sampler table, none before the first fill
    pub sampler_table: Option<u64>,
    /// Changes whenever the entries do
    pub serial: u64,
    /// SeparateArrayRefs::draw of the last draw that took them
    pub last_draw: u64,
    pub rescaled: bool,
    pub valid: bool,
}

#[derive(Clone, Copy, Default)]
pub struct SampledEntry {
    pub view: vk::ImageView,
    pub sampler: vk::Sampler,
    pub rescaled: bool,
}

/// push_image_descriptors' per-descriptor table of resolved view and sampler pairs.
pub struct SampledDescriptorMemo {
    stamps: Vec<u32>,
    keys: Vec<u64>,
    entries: Vec<SampledEntry>,
    stamp: u32,
}

impl SampledDescriptorMemo {
    pub const SIZE: usize = 8192;
}

impl Default for SampledDescriptorMemo {
    fn default() -> Self {
        Self {
            stamps: vec![0; Self::SIZE],
            keys: vec![0; Self::SIZE],
            entries: vec![SampledEntry::default(); Self::SIZE],
            stamp: 0,
        }
    }
}

#[derive(Clone)]
pub struct SeparateArrayRef {
    pub serial: u64,
    pub entries: Arc<Vec<DescriptorUpdateEntry>>,
}

/// The large texture arrays of a draw's set 1, in binding order: each array's entries and the
/// serial its kept entries had when written (a new serial whenever they change).
#[derive(Default)]
pub struct SeparateArrayRefs {
    pub arrays: Vec<SeparateArrayRef>,
    /// Nonzero: keeps the arrays it refers to from eviction while it is filled
    pub draw: u64,
    /// In: per array in order, a number the same exactly when its views and samplers are
    /// (TextureCache fill serials), or 0 when unknown: then they are compared.
    pub keys: Vec<u64>,
    pub next_key: usize,
}

/// The `thread_local`s of `PushImageDescriptors`
#[derive(Default)]
struct KeptArrays {
    pairs: Vec<u64>,
    kept_arrays: FastHashMap<u64, KeptArrayDescriptors>,
    kept_by_fill: FastHashMap<u64, (u64, u64)>,
    memo: Option<Box<SampledDescriptorMemo>>,
}

#[derive(Clone, Copy, Default)]
struct BindlessSampledEntry {
    row: [u32; 4],
    view: vk::ImageView,
    rescaled: bool,
}

struct BindlessSampledMemo {
    stamps: Vec<u32>,
    keys: Vec<u64>,
    entries: Vec<BindlessSampledEntry>,
    stamp: u32,
}

impl Default for BindlessSampledMemo {
    fn default() -> Self {
        Self {
            stamps: vec![0; SampledDescriptorMemo::SIZE],
            keys: vec![0; SampledDescriptorMemo::SIZE],
            entries: vec![BindlessSampledEntry::default(); SampledDescriptorMemo::SIZE],
            stamp: 0,
        }
    }
}

#[derive(Default)]
struct KeptBindlessArray {
    pairs: Vec<u64>,
    entries: Vec<DescriptorUpdateEntry>,
    kind: u64,
    serial: u64,
    last_draw: u64,
    removal_serial: u64,
    scale_epoch: u64,
    sampler_changes: u64,
    sampler_table: Option<u64>,
    rescaled: bool,
    valid: bool,
}

#[derive(Default)]
struct KeptBindlessArrays {
    pairs: Vec<u64>,
    kept_arrays: FastHashMap<u64, KeptBindlessArray>,
    kept_by_fill: FastHashMap<u64, (u64, u64)>,
    memo: Option<Box<BindlessSampledMemo>>,
}

#[inline]
fn hash_u64_pairs(pairs: &[u64]) -> u64 {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u64` has no padding bytes and `pairs` is valid for `pairs.len() * 8` bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(pairs.as_ptr().cast::<u8>(), std::mem::size_of_val(pairs))
        };
        city_hash64(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let bytes: Vec<u8> = pairs.iter().flat_map(|pair| pair.to_le_bytes()).collect();
        city_hash64(&bytes)
    }
}

thread_local! {
    static KEPT: RefCell<KeptArrays> = RefCell::default();
    static KEPT_BINDLESS: RefCell<KeptBindlessArrays> = RefCell::default();
}

/// The `resolve` of `PushImageDescriptors`
#[inline(always)]
fn resolve(
    texture_cache: &mut TextureCache,
    desc: &TextureDescriptor,
    rescaling_active: bool,
    image_view_id: ImageViewId,
    sampler_id: SamplerId,
) -> SampledEntry {
    let mut image_view = &texture_cache.slot_image_views[image_view_id];
    if desc.is_depth
        && image_view_id != NULL_IMAGE_VIEW_ID
        && is_uncomparable(image_view, desc.handle_program != !0)
    {
        image_view = &texture_cache.slot_image_views[NULL_IMAGE_VIEW_ID];
    }
    let mut vk_image_view = image_view.handle(desc.type_);
    if vk_image_view == vk::ImageView::null() {
        vk_image_view = texture_cache.slot_image_views[NULL_IMAGE_VIEW_ID].handle(desc.type_);
    }
    let rescaled = rescaling_active && texture_cache.is_rescaling_view(image_view);
    // The fields of GetImageView and GetSampler, as a sampler makes its variant for the view.
    let sampler = texture_cache.slot_samplers[sampler_id].handle_for(image_view, desc.is_depth);
    SampledEntry { view: vk_image_view, sampler, rescaled }
}

const fn image_info(view: vk::ImageView, sampler: vk::Sampler) -> DescriptorUpdateEntry {
    DescriptorUpdateEntry {
        image: vk::DescriptorImageInfo {
            sampler,
            image_view: view,
            image_layout: vk::ImageLayout::GENERAL,
        },
    }
}

#[expect(clippy::too_many_arguments)]
fn push_array_bindless(
    kept_state: &mut KeptBindlessArrays,
    texture_cache: &mut TextureCache,
    scheduler: &mut Scheduler,
    guest_descriptor_queue: &mut GuestDescriptorQueue,
    desc: &TextureDescriptor,
    rescaling_active: bool,
    samplers: &[SamplerId],
    views: &[ImageViewInOut],
    mut separate: Option<&mut SeparateArrayRefs>,
) -> bool {
    static NEXT_SERIAL: AtomicU64 = AtomicU64::new(0);
    let KeptBindlessArrays { pairs, kept_arrays, kept_by_fill, memo } = kept_state;
    let kind = u64::from(desc.type_ as u32) << 2
        | u64::from(desc.is_depth)
        | if desc.handle_program != !0 { 2 } else { 0 };
    let mut fill_key = 0;
    if let Some(separate) = &mut separate
        && let Some(key) = separate.keys.get(separate.next_key)
    {
        fill_key = *key;
        separate.next_key += 1;
    }
    let fill_lookup = fill_key.wrapping_mul(GOLDEN) ^ kind;
    let removal_serial = texture_cache.image_view_removal_serial();
    let scale_epoch = texture_cache.scale_epoch();
    let sampler_table = texture_cache.graphics_sampler_table_key() as u64;
    let sampler_changes = texture_cache.graphics_sampler_table_changes();
    let fresh = |kept: &KeptBindlessArray| {
        kept.valid
            && kept.kind == kind
            && kept.removal_serial == removal_serial
            && kept.scale_epoch == scale_epoch
            && kept.sampler_table == Some(sampler_table)
            && kept.sampler_changes == sampler_changes
    };
    let mut array_key = 0;
    let mut linked = false;
    if fill_key != 0
        && let Some((key, serial)) = kept_by_fill.get(&fill_lookup)
        && let Some(kept) = kept_arrays.get(key)
        && kept.serial == *serial
        && fresh(kept)
    {
        array_key = *key;
        linked = true;
    }
    if !linked {
        pairs.clear();
        pairs.extend(
            views
                .iter()
                .zip(samplers)
                .map(|(view, sampler)| u64::from(view.id.index) << 32 | u64::from(sampler.index)),
        );
        array_key = hash_u64_pairs(pairs) ^ kind.wrapping_mul(GOLDEN);
        while kept_arrays
            .get(&array_key)
            .is_some_and(|kept| kept.kind != kind || kept.pairs != *pairs)
        {
            array_key = array_key.wrapping_add(1);
        }
    }
    let draw = separate.as_ref().map_or(0, |separate| separate.draw);
    if kept_arrays.len() >= 64 && !kept_arrays.contains_key(&array_key) {
        kept_arrays.retain(|_, kept| draw != 0 && kept.last_draw == draw);
    }
    let kept = kept_arrays.entry(array_key).or_default();
    if !linked && !(fresh(kept) && kept.pairs == *pairs) {
        let memo = memo.get_or_insert_default();
        memo.stamp = memo.stamp.wrapping_add(1);
        if memo.stamp == 0 {
            memo.stamps.fill(0);
            memo.stamp = 1;
        }
        let mut is_rescaled = false;
        kept.entries.clear();
        kept.entries.reserve(pairs.len());
        for (index, &key) in pairs.iter().enumerate() {
            let mut slot = (key.wrapping_mul(GOLDEN) >> 51) as usize;
            while memo.stamps[slot] == memo.stamp && memo.keys[slot] != key {
                slot = (slot + 1) & (SampledDescriptorMemo::SIZE - 1);
            }
            if memo.stamps[slot] != memo.stamp {
                memo.stamps[slot] = memo.stamp;
                memo.keys[slot] = key;
                let view = &views[index];
                let sampler = samplers[index];
                let mut image_view = &texture_cache.slot_image_views[view.id];
                if desc.is_depth
                    && view.id != NULL_IMAGE_VIEW_ID
                    && is_uncomparable(image_view, desc.handle_program != !0)
                {
                    image_view = &texture_cache.slot_image_views[NULL_IMAGE_VIEW_ID];
                }
                let (mut img_slot, mut vk_view) =
                    image_view.bindless_sampled_slot(desc.type_, scheduler);
                if vk_view == vk::ImageView::null() {
                    (img_slot, vk_view) = texture_cache.slot_image_views[NULL_IMAGE_VIEW_ID]
                        .bindless_sampled_slot(desc.type_, scheduler);
                }
                let samp_slot = texture_cache.slot_samplers[sampler].bindless_slot_for(
                    image_view,
                    desc.is_depth,
                    scheduler,
                );
                let rescaled = rescaling_active && texture_cache.is_rescaling_view(image_view);
                memo.entries[slot] = BindlessSampledEntry {
                    row: [img_slot, samp_slot, 0, 0],
                    view: vk_view,
                    rescaled,
                };
            }
            let entry = memo.entries[slot];
            kept.entries.push(DescriptorUpdateEntry {
                bindless: crate::renderer_vulkan::vk_update_descriptor::BindlessEntry {
                    row: entry.row,
                    view: entry.view,
                },
            });
            is_rescaled |= entry.rescaled;
        }
        kept.pairs.clone_from(pairs);
        kept.kind = kind;
        kept.rescaled = is_rescaled;
        kept.removal_serial = texture_cache.image_view_removal_serial();
        kept.scale_epoch = texture_cache.scale_epoch();
        kept.sampler_table = Some(texture_cache.graphics_sampler_table_key() as u64);
        kept.sampler_changes = texture_cache.graphics_sampler_table_changes();
        kept.serial = NEXT_SERIAL.fetch_add(1, Ordering::Relaxed) + 1;
        kept.valid = true;
    }
    kept.last_draw = draw;
    if fill_key != 0 && !linked {
        if kept_by_fill.len() >= 1024 {
            kept_by_fill.clear();
        }
        kept_by_fill.insert(fill_lookup, (array_key, kept.serial));
    }
    guest_descriptor_queue.add_entries(&kept.entries);
    kept.rescaled
}

/// Bindless-BDA counterpart of [`push_image_descriptors`]: pushes `[img_slot, samp_slot, 0, 0]`
/// for sampled textures and `[storage_slot, 0, 0, 0]` for storage images into
/// `guest_descriptor_queue`, caching bindless slots directly on `ImageView` and `Sampler`.
#[expect(clippy::too_many_arguments)]
pub fn push_image_descriptors_bindless(
    texture_cache: &mut TextureCache,
    scheduler: &mut Scheduler,
    _registry: &BindlessRegistry,
    guest_descriptor_queue: &mut GuestDescriptorQueue,
    info: &Info,
    rescaling: &mut RescalingPushConstant,
    samplers: &mut &[SamplerId],
    views: &mut &[ImageViewInOut],
    mut separate: Option<&mut SeparateArrayRefs>,
) {
    let num_texture_buffers = num_descriptors(&info.texture_buffer_descriptors);
    let num_image_buffers = num_descriptors(&info.image_buffer_descriptors);
    *views = &views[(num_texture_buffers + num_image_buffers) as usize..];
    let rescaling_active = texture_cache.is_rescaling();
    for desc in &info.texture_descriptors {
        let count = desc.count as usize;
        let (desc_views, rest_views) = views.split_at(count);
        let (desc_samplers, rest_samplers) = samplers.split_at(count);
        *views = rest_views;
        *samplers = rest_samplers;
        if shader_info::is_separate_texture_array(desc) {
            let rescaled = KEPT_BINDLESS.with_borrow_mut(|kept| {
                push_array_bindless(
                    kept,
                    texture_cache,
                    scheduler,
                    guest_descriptor_queue,
                    desc,
                    rescaling_active,
                    desc_samplers,
                    desc_views,
                    separate.as_deref_mut(),
                )
            });
            rescaling.push_texture(rescaled);
            continue;
        }
        let mut is_rescaled = false;
        for (view, sampler) in desc_views.iter().zip(desc_samplers) {
            let mut image_view = &texture_cache.slot_image_views[view.id];
            if desc.is_depth
                && view.id != NULL_IMAGE_VIEW_ID
                && is_uncomparable(image_view, desc.handle_program != !0)
            {
                image_view = &texture_cache.slot_image_views[NULL_IMAGE_VIEW_ID];
            }
            let (mut img_slot, mut vk_view) =
                image_view.bindless_sampled_slot(desc.type_, scheduler);
            if vk_view == vk::ImageView::null() {
                (img_slot, vk_view) = texture_cache.slot_image_views[NULL_IMAGE_VIEW_ID]
                    .bindless_sampled_slot(desc.type_, scheduler);
            }
            let samp_slot = texture_cache.slot_samplers[*sampler].bindless_slot_for(
                image_view,
                desc.is_depth,
                scheduler,
            );
            if rescaling_active {
                is_rescaled |= texture_cache.is_rescaling_view(image_view);
            }
            guest_descriptor_queue.add_bindless_row([img_slot, samp_slot, 0, 0], vk_view);
        }
        rescaling.push_texture(is_rescaled);
    }
    for desc in &info.image_descriptors {
        let mut is_rescaled = false;
        for _ in 0..desc.count {
            let image_view_id = views[0].id;
            *views = &views[1..];
            let (mut storage_slot, mut vk_image_view) =
                texture_cache.get_image_view_mut(image_view_id).bindless_storage_slot(
                    desc.type_,
                    desc.format,
                    desc.is_byte_addressed,
                    desc.read_format,
                    scheduler,
                );
            if vk_image_view == vk::ImageView::null() {
                (storage_slot, vk_image_view) = texture_cache
                    .get_image_view_mut(NULL_IMAGE_VIEW_ID)
                    .bindless_storage_slot(desc.type_, desc.format, false, None, scheduler);
            }
            if desc.is_written {
                texture_cache.mark_storage_write(image_view_id);
            }
            guest_descriptor_queue.add_bindless_row([storage_slot, 0, 0, 0], vk_image_view);
            if rescaling_active {
                is_rescaled |=
                    texture_cache.is_rescaling_view(texture_cache.get_image_view(image_view_id));
            }
        }
        rescaling.push_image(is_rescaled);
    }
}

/// `separate`: the stage keeps its large texture arrays in set 1; their entries go there.
///
/// `samplers` and `views` are moved on past what the stage took, as the iterators are in C++.
#[inline]
pub fn push_image_descriptors(
    texture_cache: &mut TextureCache,
    guest_descriptor_queue: &mut GuestDescriptorQueue,
    info: &Info,
    rescaling: &mut RescalingPushConstant,
    samplers: &mut &[SamplerId],
    views: &mut &[ImageViewInOut],
    mut separate: Option<&mut SeparateArrayRefs>,
) {
    let num_texture_buffers = num_descriptors(&info.texture_buffer_descriptors);
    let num_image_buffers = num_descriptors(&info.image_buffer_descriptors);
    *views = &views[(num_texture_buffers + num_image_buffers) as usize..];
    let rescaling_active = texture_cache.is_rescaling();
    for desc in &info.texture_descriptors {
        let count = desc.count as usize;
        let (desc_views, rest_views) = views.split_at(count);
        let (desc_samplers, rest_samplers) = samplers.split_at(count);
        *views = rest_views;
        *samplers = rest_samplers;
        if shader_info::is_separate_texture_array(desc) {
            let rescaled = KEPT.with_borrow_mut(|kept| {
                push_array(
                    kept,
                    texture_cache,
                    guest_descriptor_queue,
                    desc,
                    rescaling_active,
                    desc_samplers,
                    desc_views,
                    separate.as_deref_mut(),
                )
            });
            rescaling.push_texture(rescaled);
            continue;
        }
        if !rescaling_active && !desc.is_depth {
            let image_views = &texture_cache.slot_image_views;
            let null_view = &image_views[NULL_IMAGE_VIEW_ID];
            let samplers_slot = &mut texture_cache.slot_samplers;
            let tex_type = desc.type_;
            for (view, sampler) in desc_views.iter().zip(desc_samplers) {
                let image_view = &image_views[view.id];
                let mut vk_image_view = image_view.handle(tex_type);
                if vk_image_view == vk::ImageView::null() {
                    vk_image_view = null_view.handle(tex_type);
                }
                let vk_sampler = samplers_slot[*sampler].handle_for(image_view, false);
                guest_descriptor_queue.add_sampled_image(vk_image_view, vk_sampler);
            }
            rescaling.push_texture(false);
        } else {
            let mut is_rescaled = false;
            for (view, sampler) in desc_views.iter().zip(desc_samplers) {
                let entry = resolve(texture_cache, desc, rescaling_active, view.id, *sampler);
                guest_descriptor_queue.add_sampled_image(entry.view, entry.sampler);
                is_rescaled |= entry.rescaled;
            }
            rescaling.push_texture(is_rescaled);
        }
    }
    for desc in &info.image_descriptors {
        let mut is_rescaled = false;
        for _ in 0..desc.count {
            let image_view_id = views[0].id;
            *views = &views[1..];
            let vk_image_view = texture_cache.get_image_view_mut(image_view_id).storage_view(
                desc.type_,
                desc.format,
                desc.is_byte_addressed,
                desc.read_format,
            );
            if desc.is_written {
                texture_cache.mark_storage_write(image_view_id);
            }
            guest_descriptor_queue.add_image(vk_image_view);
            if rescaling_active {
                is_rescaled |=
                    texture_cache.is_rescaling_view(texture_cache.get_image_view(image_view_id));
            }
        }
        rescaling.push_image(is_rescaled);
    }
}

/// The same array of views and samplers (the same table bound to many draws) takes the entries it
/// had before, while no view went away, no image changed its scale and the sampler table is the
/// same. In set 1 (`separate`) they go to the draw's set 1 instead of its set 0 entries.
#[inline(never)]
#[expect(clippy::too_many_arguments)]
fn push_array(
    kept_state: &mut KeptArrays,
    texture_cache: &mut TextureCache,
    guest_descriptor_queue: &mut GuestDescriptorQueue,
    desc: &TextureDescriptor,
    rescaling_active: bool,
    samplers: &[SamplerId],
    views: &[ImageViewInOut],
    separate: Option<&mut SeparateArrayRefs>,
) -> bool {
    static NEXT_SERIAL: AtomicU64 = AtomicU64::new(0);
    let KeptArrays { pairs, kept_arrays, kept_by_fill, memo } = kept_state;
    let mut separate = separate;
    let kind = u64::from(desc.type_ as u32) << 2
        | u64::from(desc.is_depth)
        | if desc.handle_program != !0 { 2 } else { 0 };
    let mut fill_key = 0;
    if let Some(separate) = &mut separate
        && let Some(key) = separate.keys.get(separate.next_key)
    {
        fill_key = *key;
        separate.next_key += 1;
    }
    let fill_lookup = fill_key.wrapping_mul(GOLDEN) ^ kind;
    let removal_serial = texture_cache.image_view_removal_serial();
    let scale_epoch = texture_cache.scale_epoch();
    let sampler_table = texture_cache.graphics_sampler_table_key() as u64;
    let sampler_changes = texture_cache.graphics_sampler_table_changes();
    let fresh = |kept: &KeptArrayDescriptors| {
        kept.valid
            && kept.kind == kind
            && kept.removal_serial == removal_serial
            && kept.scale_epoch == scale_epoch
            && kept.sampler_table == Some(sampler_table)
            && kept.sampler_changes == sampler_changes
    };
    let mut array_key = 0;
    let mut linked = false;
    if fill_key != 0
        // The same fill serial: the same views and samplers as when it was linked.
        && let Some((key, serial)) = kept_by_fill.get(&fill_lookup)
        && let Some(kept) = kept_arrays.get(key)
        && kept.serial == *serial
        && fresh(kept)
    {
        array_key = *key;
        linked = true;
    }
    if !linked {
        pairs.clear();
        pairs.extend(
            views
                .iter()
                .zip(samplers)
                .map(|(view, sampler)| u64::from(view.id.index) << 32 | u64::from(sampler.index)),
        );
        array_key = hash_u64_pairs(pairs) ^ kind.wrapping_mul(GOLDEN);
        while kept_arrays
            .get(&array_key)
            .is_some_and(|kept| kept.kind != kind || kept.pairs != *pairs)
        {
            array_key = array_key.wrapping_add(1);
        }
    }
    let draw = separate.as_ref().map_or(0, |separate| separate.draw);
    if kept_arrays.len() >= 64 && !kept_arrays.contains_key(&array_key) {
        // Arrays this draw took stay.
        kept_arrays.retain(|_, kept| draw != 0 && kept.last_draw == draw);
    }
    let kept = kept_arrays.entry(array_key).or_default();
    if !linked && !(fresh(kept) && kept.pairs == *pairs) {
        // Large arrays repeat few view and sampler pairs (Kirby Air Riders: ~410
        // textures in 4,096 elements a draw); within one descriptor the entry depends on
        // the pair alone.
        let memo = memo.get_or_insert_default();
        memo.stamp = memo.stamp.wrapping_add(1);
        if memo.stamp == 0 {
            memo.stamps.fill(0);
            memo.stamp = 1;
        }
        let mut is_rescaled = false;
        let mut entries = Vec::with_capacity(pairs.len());
        for (index, &key) in pairs.iter().enumerate() {
            let mut slot = (key.wrapping_mul(GOLDEN) >> 51) as usize;
            while memo.stamps[slot] == memo.stamp && memo.keys[slot] != key {
                slot = (slot + 1) & (SampledDescriptorMemo::SIZE - 1);
            }
            if memo.stamps[slot] != memo.stamp {
                memo.stamps[slot] = memo.stamp;
                memo.keys[slot] = key;
                memo.entries[slot] = resolve(
                    texture_cache,
                    desc,
                    rescaling_active,
                    views[index].id,
                    samplers[index],
                );
            }
            let entry = memo.entries[slot];
            entries.push(image_info(entry.view, entry.sampler));
            is_rescaled |= entry.rescaled;
        }
        kept.entries = Arc::new(entries);
        kept.pairs.clone_from(pairs);
        kept.kind = kind;
        kept.rescaled = is_rescaled;
        kept.removal_serial = texture_cache.image_view_removal_serial();
        kept.scale_epoch = texture_cache.scale_epoch();
        kept.sampler_table = Some(texture_cache.graphics_sampler_table_key() as u64);
        kept.sampler_changes = texture_cache.graphics_sampler_table_changes();
        kept.serial = NEXT_SERIAL.fetch_add(1, Ordering::Relaxed) + 1;
        kept.valid = true;
    }
    kept.last_draw = draw;
    if fill_key != 0 && !linked {
        if kept_by_fill.len() >= 1024 {
            kept_by_fill.clear();
        }
        kept_by_fill.insert(fill_lookup, (array_key, kept.serial));
    }
    match separate {
        Some(separate) => separate
            .arrays
            .push(SeparateArrayRef { serial: kept.serial, entries: Arc::clone(&kept.entries) }),
        None => guest_descriptor_queue.add_entries(&kept.entries),
    }
    kept.rescaled
}
