// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

//! `video_core/renderer_vulkan/vk_compute_pass` (.h and.cpp) (upstream reference), with `VertexRepackParameters` and
//! `MakeVertexRepackParameters` of `vertex_repack.h`, which only `VertexRepackPass` uses.
//!
//! The scheduler, descriptor pool, staging buffer pool, descriptor queue and memory allocator, which C++ stores references
//! to, are arguments. A recorded command commits its descriptor set when the scheduler's worker runs it, so the allocator
//! is shared with the commands (`RecordedPass`, which is `this` in the C++ lambdas).

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use ash::vk;
use nx2_gpu::engines::maxwell_3d::IndexFormat;

use crate::common::alignment;
use crate::host_shaders::*;
use crate::renderer_vulkan::vk_descriptor_pool::{
    DescriptorAllocator, DescriptorBankInfo, DescriptorPool,
};
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_staging_buffer_pool::{StagingBufferPool, StagingBufferRef};
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::renderer_vulkan::vk_texture_cache::Image;
use crate::renderer_vulkan::vk_update_descriptor::{
    ComputePassDescriptorQueue, DescriptorUpdateEntry,
};
use crate::surface::{default_block_height, default_block_width};
use crate::texture_cache::accelerated_swizzle::{
    BlockLinearSwizzle2DParams, BlockLinearSwizzle3DParams, make_block_linear_swizzle_2d_params,
    make_block_linear_swizzle_3d_params,
};
use crate::texture_cache::image_info::ImageInfo;
use crate::texture_cache::types::{BufferImageCopy, SwizzleParameters};
use crate::texture_cache::util::full_upload_swizzles;
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_memory_allocator::{MemoryAllocator, MemoryUsage};
use crate::vulkan_common::vulkan_wrapper::{
    self as vkw, PIPELINE_STAGE_GRAPHICS_COMPUTE, PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
    log_error, log_info,
};

const ASTC_BINDING_INPUT_BUFFER: u32 = 0;
const ASTC_BINDING_OUTPUT_IMAGE: u32 = 1;

const COMPUTE: vk::PipelineBindPoint = vk::PipelineBindPoint::COMPUTE;

/// `COMPUTE_PUSH_CONSTANT_RANGE<size>`
const fn compute_push_constant_range(size: usize) -> vk::PushConstantRange {
    vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: size as u32,
    }
}

/// One descriptor of a compute shader.
fn descriptor_set_binding(
    binding: u32,
    descriptor_type: vk::DescriptorType,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding {
        binding,
        descriptor_type,
        descriptor_count: 1,
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        ..Default::default()
    }
}

/// `descriptor_count` descriptors from `dst_binding` on, at the same place in the descriptor queue's data.
fn descriptor_update_template_entry(
    dst_binding: u32,
    descriptor_count: u32,
    descriptor_type: vk::DescriptorType,
) -> vk::DescriptorUpdateTemplateEntry {
    vk::DescriptorUpdateTemplateEntry {
        dst_binding,
        dst_array_element: 0,
        descriptor_count,
        descriptor_type,
        offset: dst_binding as usize * size_of::<DescriptorUpdateEntry>(),
        stride: size_of::<DescriptorUpdateEntry>(),
    }
}

/// `INPUT_OUTPUT_DESCRIPTOR_SET_BINDINGS`
fn input_output_descriptor_set_bindings() -> [vk::DescriptorSetLayoutBinding<'static>; 2] {
    [
        descriptor_set_binding(0, vk::DescriptorType::STORAGE_BUFFER),
        descriptor_set_binding(1, vk::DescriptorType::STORAGE_BUFFER),
    ]
}

/// `QUERIES_SCAN_DESCRIPTOR_SET_BINDINGS`
fn queries_scan_descriptor_set_bindings() -> [vk::DescriptorSetLayoutBinding<'static>; 3] {
    [
        descriptor_set_binding(0, vk::DescriptorType::STORAGE_BUFFER),
        descriptor_set_binding(1, vk::DescriptorType::STORAGE_BUFFER),
        descriptor_set_binding(2, vk::DescriptorType::STORAGE_BUFFER),
    ]
}

/// `INPUT_OUTPUT_BANK_INFO`
fn input_output_bank_info() -> DescriptorBankInfo {
    DescriptorBankInfo { storage_buffers: 2, score: 2, ..Default::default() }
}

/// `QUERIES_SCAN_BANK_INFO`
fn queries_scan_bank_info() -> DescriptorBankInfo {
    DescriptorBankInfo { storage_buffers: 3, score: 3, ..Default::default() }
}

/// `ASTC_DESCRIPTOR_SET_BINDINGS`
fn astc_descriptor_set_bindings() -> [vk::DescriptorSetLayoutBinding<'static>; 2] {
    [
        descriptor_set_binding(ASTC_BINDING_INPUT_BUFFER, vk::DescriptorType::STORAGE_BUFFER),
        descriptor_set_binding(ASTC_BINDING_OUTPUT_IMAGE, vk::DescriptorType::STORAGE_IMAGE),
    ]
}

/// `ASTC_BANK_INFO`
fn astc_bank_info() -> DescriptorBankInfo {
    DescriptorBankInfo { storage_buffers: 1, images: 1, score: 2, ..Default::default() }
}

/// `INPUT_OUTPUT_DESCRIPTOR_UPDATE_TEMPLATE`
fn input_output_descriptor_update_template() -> [vk::DescriptorUpdateTemplateEntry; 1] {
    [descriptor_update_template_entry(0, 2, vk::DescriptorType::STORAGE_BUFFER)]
}

/// `QUERIES_SCAN_DESCRIPTOR_UPDATE_TEMPLATE`
fn queries_scan_descriptor_update_template() -> [vk::DescriptorUpdateTemplateEntry; 1] {
    [descriptor_update_template_entry(0, 3, vk::DescriptorType::STORAGE_BUFFER)]
}

/// `ASTC_PASS_DESCRIPTOR_UPDATE_TEMPLATE_ENTRY`
fn astc_pass_descriptor_update_template_entry() -> [vk::DescriptorUpdateTemplateEntry; 2] {
    [
        descriptor_update_template_entry(
            ASTC_BINDING_INPUT_BUFFER,
            1,
            vk::DescriptorType::STORAGE_BUFFER,
        ),
        descriptor_update_template_entry(
            ASTC_BINDING_OUTPUT_IMAGE,
            1,
            vk::DescriptorType::STORAGE_IMAGE,
        ),
    ]
}

#[derive(Clone, Copy)]
#[repr(C)]
struct AstcPushConstants {
    blocks_dims: [u32; 2],
    layer_stride: u32,
    block_size: u32,
    x_shift: u32,
    block_height: u32,
    block_height_mask: u32,
    native_tiling: u32,
    level_extent: [u32; 2], // texels of the decoded level; offset 32 like the shader
}
const _: () = assert!(size_of::<AstcPushConstants>() == 40);

/// `BC_ENCODER_DESCRIPTOR_SET_BINDINGS`
fn bc_encoder_descriptor_set_bindings() -> [vk::DescriptorSetLayoutBinding<'static>; 2] {
    [
        descriptor_set_binding(0, vk::DescriptorType::STORAGE_IMAGE),
        descriptor_set_binding(1, vk::DescriptorType::STORAGE_BUFFER),
    ]
}

/// `BC_ENCODER_DESCRIPTOR_UPDATE_TEMPLATE`
fn bc_encoder_descriptor_update_template() -> [vk::DescriptorUpdateTemplateEntry; 2] {
    [
        descriptor_update_template_entry(0, 1, vk::DescriptorType::STORAGE_IMAGE),
        descriptor_update_template_entry(1, 1, vk::DescriptorType::STORAGE_BUFFER),
    ]
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct BcEncoderPushConstants {
    blocks_x: u32,
    blocks_y: u32,
    width: u32,
    height: u32,
    bc3: u32,
    out_offset: u32, // in 8-byte units
}

#[derive(Clone, Copy)]
#[repr(C)]
struct AstcBcPushConstants {
    width: u32,
    height: u32,
    blocks_x: u32,
    blocks_y: u32,
    block_w: u32,
    block_h: u32,
    recip_w: u32,
    recip_h: u32,
    infill_ds: u32,
    infill_dt: u32,
    layer_stride: u32,
    block_size: u32,
    x_shift: u32,
    block_height: u32,
    block_height_mask: u32,
    native_tiling: u32,
    out_offset: u32,
}
const _: () = assert!(size_of::<AstcBcPushConstants>() == 17 * size_of::<u32>());

#[derive(Clone, Copy)]
#[repr(C)]
struct QueriesPrefixScanPushConstants {
    first_slot: u32,
    read_carry: u32,
    accumulation_limit: u32,
    buffer_offset: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct ConditionalRenderingResolvePushConstants {
    compare_to_zero: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexRepackParameters {
    pub vertices: u32,
    pub output_size: u32,
    pub source_base: u32,
    pub source_bias: u32,
    pub source_range: u32,
    pub dispatch_groups: u32,
}

#[must_use]
pub fn make_vertex_repack_parameters(
    offset: u32,
    size: u32,
    alignment: u64,
    max_storage_range: u64,
    max_dispatch_groups: u32,
    buffer_size: u64,
) -> Option<VertexRepackParameters> {
    if size == 0 || alignment == 0 {
        return None;
    }
    let vertices = (u64::from(size) + 68) / 69;
    let output_size = vertices * 72;
    let base = u64::from(offset) / alignment * alignment;
    let bias = u64::from(offset) - base;
    // The word-rounded range must not run past the end of the source buffer
    let available = buffer_size.saturating_sub(base);
    let range = ((bias + u64::from(size) + 3) / 4 * 4).min(available);
    let groups = (vertices * 18 + 127) / 128;
    if range < bias + u64::from(size)
        || output_size > u64::from(u32::MAX)
        || range > u64::from(u32::MAX)
        || output_size > max_storage_range
        || range > max_storage_range
        || groups > u64::from(max_dispatch_groups)
    {
        return None;
    }
    Some(VertexRepackParameters {
        vertices: vertices as u32,
        output_size: output_size as u32,
        source_base: base as u32,
        source_bias: bias as u32,
        source_range: range as u32,
        dispatch_groups: groups as u32,
    })
}

/// `VkImageMemoryBarrier` over the levels and layers of `subresource_range`, with no change of queue family.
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

/// Every level and layer.
const fn whole_image(aspect_mask: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask,
        base_mip_level: 0,
        level_count: vk::REMAINING_MIP_LEVELS,
        base_array_layer: 0,
        layer_count: vk::REMAINING_ARRAY_LAYERS,
    }
}

fn buffer_memory_barrier(
    src_access_mask: vk::AccessFlags,
    dst_access_mask: vk::AccessFlags,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
) -> vk::BufferMemoryBarrier<'static> {
    vk::BufferMemoryBarrier {
        src_access_mask,
        dst_access_mask,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        buffer,
        offset,
        size,
        ..Default::default()
    }
}

fn memory_barrier(
    src_access_mask: vk::AccessFlags,
    dst_access_mask: vk::AccessFlags,
) -> vk::MemoryBarrier<'static> {
    vk::MemoryBarrier { src_access_mask, dst_access_mask, ..Default::default() }
}

/// What `ComputePassDescriptorQueue::update_data` gives: entries that stay in place until the command that reads them has
/// run.
#[derive(Clone, Copy)]
struct DescriptorData(*const DescriptorUpdateEntry);

// SAFETY: the queue does not write these entries again before the GPU is past the command that reads them.
unsafe impl Send for DescriptorData {}

impl DescriptorData {
    /// The entries from `index` on.
    fn at(self, index: usize) -> Self {
        // SAFETY: the caller added more than `index` entries since `acquire`.
        Self(unsafe { self.0.add(index) })
    }

    fn as_ptr(self) -> *const c_void {
        self.0.cast()
    }
}

/// What a recorded command uses of its pass.
#[derive(Clone)]
struct RecordedPass {
    device: Arc<Device>,
    descriptor_template: vk::DescriptorUpdateTemplate,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    descriptor_allocator: Option<Arc<Mutex<DescriptorAllocator>>>,
}

impl RecordedPass {
    /// `descriptor_allocator.Commit()`
    fn commit(&self) -> vk::DescriptorSet {
        self.descriptor_allocator
            .as_ref()
            .expect("the pass has descriptors")
            .lock()
            .expect("descriptor_allocator")
            .commit()
    }

    /// `device.GetLogical().UpdateDescriptorSet(set, *descriptor_template, data)`
    fn update(&self, set: vk::DescriptorSet, data: DescriptorData) {
        // SAFETY: the pass added every entry that its template reads.
        unsafe {
            self.device.get_logical().update_descriptor_set(
                set,
                self.descriptor_template,
                data.as_ptr(),
            );
        }
    }

    fn bind_set(&self, cmdbuf: vkw::CommandBuffer, set: vk::DescriptorSet) {
        cmdbuf.bind_descriptor_sets(COMPUTE, self.layout, 0, &[set], &[]);
    }

    fn push<T: Copy>(&self, cmdbuf: vkw::CommandBuffer, values: &T) {
        cmdbuf.push_constants(self.layout, vk::ShaderStageFlags::COMPUTE, values);
    }
}

/// The fields are dropped in this order.
pub struct ComputePass {
    device: Arc<Device>,
    pipeline: vkw::Pipeline,
    module: vkw::ShaderModule,
    descriptor_allocator: Option<Arc<Mutex<DescriptorAllocator>>>,
    descriptor_template: vkw::DescriptorUpdateTemplate,
    layout: vkw::PipelineLayout,
    descriptor_set_layout: vkw::DescriptorSetLayout,
}

impl ComputePass {
    /// `Device::SaveShader` (vk_compute_pass.cpp:328) is left out: it is for Nsight Aftermath, which is not ported.
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: Arc<Device>,
        scheduler: &mut Scheduler,
        descriptor_pool: &mut DescriptorPool,
        bindings: &[vk::DescriptorSetLayoutBinding<'_>],
        templates: &[vk::DescriptorUpdateTemplateEntry],
        bank_info: &DescriptorBankInfo,
        push_constants: &[vk::PushConstantRange],
        code: &[u32],
        optional_subgroup_size: Option<u32>,
        defer_pipeline: bool,
    ) -> Self {
        let logical = device.get_logical();
        let descriptor_set_layout = logical
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings),
            )
            .expect("vkCreateDescriptorSetLayout");
        let set_layouts = [*descriptor_set_layout];
        let layout = logical
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(push_constants),
            )
            .expect("vkCreatePipelineLayout");
        let mut descriptor_template = vkw::DescriptorUpdateTemplate::default();
        let mut descriptor_allocator = None;
        if !templates.is_empty() {
            descriptor_template = logical
                .create_descriptor_update_template(
                    &vk::DescriptorUpdateTemplateCreateInfo::default()
                        .descriptor_update_entries(templates)
                        .template_type(vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET)
                        .descriptor_set_layout(*descriptor_set_layout)
                        .pipeline_bind_point(COMPUTE)
                        .pipeline_layout(*layout)
                        .set(0),
                )
                .expect("vkCreateDescriptorUpdateTemplate");
            descriptor_allocator = Some(Arc::new(Mutex::new(descriptor_pool.allocator_bank_info(
                &device,
                scheduler,
                *descriptor_set_layout,
                bank_info,
            ))));
        }
        let module = if code.is_empty() {
            vkw::ShaderModule::default()
        } else {
            logical
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code))
                .expect("vkCreateShaderModule")
        };
        let mut pass = Self {
            device,
            pipeline: vkw::Pipeline::default(),
            module,
            descriptor_allocator,
            descriptor_template,
            layout,
            descriptor_set_layout,
        };
        if !code.is_empty() && !defer_pipeline {
            pass.pipeline = pass.create_pipeline(None, optional_subgroup_size);
        }
        pass
    }

    fn create_pipeline(
        &self,
        specialization: Option<&vk::SpecializationInfo<'_>>,
        subgroup_size: Option<u32>,
    ) -> vkw::Pipeline {
        let mut subgroup_size_ci = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo {
            required_subgroup_size: subgroup_size.unwrap_or(32),
            ..Default::default()
        };
        let use_setup_size =
            self.device.is_ext_subgroup_size_control_supported() && subgroup_size.is_some();
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(*self.module)
            .name(c"main");
        if use_setup_size {
            stage = stage.push_next(&mut subgroup_size_ci);
        }
        if let Some(specialization) = specialization {
            stage = stage.specialization_info(specialization);
        }
        self.device
            .get_logical()
            .create_compute_pipeline(
                &vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(*self.layout)
                    .base_pipeline_handle(vk::Pipeline::null())
                    .base_pipeline_index(0),
                self.device.static_pipeline_cache(),
            )
            .expect("vkCreateComputePipelines")
    }

    fn recorded(&self) -> RecordedPass {
        RecordedPass {
            device: Arc::clone(&self.device),
            descriptor_template: *self.descriptor_template,
            layout: *self.layout,
            pipeline: *self.pipeline,
            descriptor_allocator: self.descriptor_allocator.clone(),
        }
    }
}

pub struct VertexRepackPass {
    base: ComputePass,
}

impl VertexRepackPass {
    pub fn new(
        device: Arc<Device>,
        scheduler: &mut Scheduler,
        descriptor_pool: &mut DescriptorPool,
        _staging_pool: &mut StagingBufferPool,
        _descriptor_queue: &mut ComputePassDescriptorQueue,
    ) -> Self {
        Self {
            base: ComputePass::new(
                device,
                scheduler,
                descriptor_pool,
                &input_output_descriptor_set_bindings(),
                &input_output_descriptor_update_template(),
                &input_output_bank_info(),
                &[compute_push_constant_range(12)],
                VULKAN_VERTEX_REPACK_COMP_SPV,
                None,
                false,
            ),
        }
    }

    /// Returns nothing when the range exceeds the device limits or the source buffer; the binding is then left as is.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble(
        &mut self,
        scheduler: &mut Scheduler,
        _descriptor_pool: &mut DescriptorPool,
        staging_pool: &mut StagingBufferPool,
        descriptor_queue: &mut ComputePassDescriptorQueue,
        memory_allocator: &MemoryAllocator,
        source: vk::Buffer,
        offset: u32,
        size: u32,
        buffer_size: u64,
    ) -> Option<(vk::Buffer, vk::DeviceSize)> {
        let device = &self.base.device;
        let Some(parameters) = make_vertex_repack_parameters(
            offset,
            size,
            device.get_storage_buffer_alignment(),
            device.get_max_storage_buffer_range(),
            device.get_max_compute_work_group_count()[0],
            buffer_size,
        ) else {
            log_error!("Vertex repack exceeds device limits: offset={offset}, size={size}");
            return None;
        };
        let num_vertices = parameters.vertices;
        let output_size = parameters.output_size;
        let dest = staging_pool.request(
            memory_allocator,
            scheduler,
            output_size as usize,
            MemoryUsage::DeviceLocal,
            false,
        );
        let base_offset = parameters.source_base;
        let bias = parameters.source_bias;
        descriptor_queue.acquire(scheduler, 2);
        descriptor_queue.add_buffer(
            source,
            u64::from(base_offset),
            u64::from(parameters.source_range),
        );
        descriptor_queue.add_buffer(dest.buffer, dest.offset, u64::from(output_size));
        let data = DescriptorData(descriptor_queue.update_data());
        scheduler.request_outside_render_pass_operation_context();
        let groups = parameters.dispatch_groups;
        let pass = self.base.recorded();
        scheduler.record(move |cmdbuf| {
            let read_barrier =
                memory_barrier(vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::SHADER_READ);
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &read_barrier,
            );
            let set = pass.commit();
            pass.update(set, data);
            cmdbuf.bind_pipeline(COMPUTE, pass.pipeline);
            pass.bind_set(cmdbuf, set);
            let constants: [u32; 3] = [bias, size, num_vertices * 18];
            pass.push(cmdbuf, &constants);
            cmdbuf.dispatch(groups, 1, 1);
            let write_barrier = memory_barrier(
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::VERTEX_ATTRIBUTE_READ,
            );
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::VERTEX_INPUT,
                vk::DependencyFlags::empty(),
                &write_barrier,
            );
        });
        Some((dest.buffer, dest.offset))
    }
}

pub struct DepthStencilPackPass {
    base: ComputePass,
}

impl DepthStencilPackPass {
    pub fn new(
        device: Arc<Device>,
        scheduler: &mut Scheduler,
        descriptor_pool: &mut DescriptorPool,
        _queue: &mut ComputePassDescriptorQueue,
    ) -> Self {
        Self {
            base: ComputePass::new(
                device,
                scheduler,
                descriptor_pool,
                &input_output_descriptor_set_bindings(),
                &input_output_descriptor_update_template(),
                &input_output_bank_info(),
                &[compute_push_constant_range(12)],
                VULKAN_DEPTH_STENCIL_PACK_COMP_SPV,
                None,
                false,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pack(
        &mut self,
        scheduler: &mut Scheduler,
        descriptor_queue: &mut ComputePassDescriptorQueue,
        buffer: vk::Buffer,
        depth_offset: vk::DeviceSize,
        stencil_offset: vk::DeviceSize,
        texels: vk::DeviceSize,
        float_depth: bool,
        stencil_low: bool,
    ) {
        const TEXELS_PER_GROUP: vk::DeviceSize = 64 * 4;
        let device = &self.base.device;
        let alignment = device.get_storage_buffer_alignment().max(4);
        let limit = alignment::u64::align_down(
            (device.get_max_storage_buffer_range() / 4)
                .min(u64::from(device.get_max_compute_work_group_count()[0]) * TEXELS_PER_GROUP),
            alignment as usize,
        );
        assert!(limit != 0);
        let mut base = 0;
        while base < texels {
            let count = (texels - base).min(limit);
            descriptor_queue.acquire(scheduler, 2);
            descriptor_queue.add_buffer(buffer, depth_offset + base * 4, count * 4);
            descriptor_queue.add_buffer(
                buffer,
                stencil_offset + base,
                alignment::u64::align_up(count, 4),
            );
            let data = DescriptorData(descriptor_queue.update_data());
            let constants: [u32; 3] =
                [count as u32, u32::from(float_depth), u32::from(stencil_low)];
            let groups = count.div_ceil(TEXELS_PER_GROUP) as u32;
            let pass = self.base.recorded();
            scheduler.record(move |cmdbuf| {
                let set = pass.commit();
                pass.update(set, data);
                cmdbuf.bind_pipeline(COMPUTE, pass.pipeline);
                pass.bind_set(cmdbuf, set);
                pass.push(cmdbuf, &constants);
                cmdbuf.dispatch(groups, 1, 1);
            });
            base += limit;
        }
    }
}

pub struct Uint8Pass {
    base: ComputePass,
}

impl Uint8Pass {
    pub fn new(
        device: Arc<Device>,
        scheduler: &mut Scheduler,
        descriptor_pool: &mut DescriptorPool,
        _staging_buffer_pool: &mut StagingBufferPool,
        _compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
    ) -> Self {
        Self {
            base: ComputePass::new(
                device,
                scheduler,
                descriptor_pool,
                &input_output_descriptor_set_bindings(),
                &input_output_descriptor_update_template(),
                &input_output_bank_info(),
                &[],
                VULKAN_UINT8_COMP_SPV,
                None,
                false,
            ),
        }
    }

    /// Assemble uint8 indices into an uint16 index buffer
    /// Returns a pair with the staging buffer, and the offset where the assembled data is
    #[allow(clippy::too_many_arguments)]
    pub fn assemble(
        &mut self,
        scheduler: &mut Scheduler,
        _descriptor_pool: &mut DescriptorPool,
        staging_buffer_pool: &mut StagingBufferPool,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        memory_allocator: &MemoryAllocator,
        num_vertices: u32,
        src_buffer: vk::Buffer,
        src_offset: u32,
    ) -> (vk::Buffer, vk::DeviceSize) {
        let staging_size = (num_vertices as usize * size_of::<u16>()) as u32;
        let staging = staging_buffer_pool.request(
            memory_allocator,
            scheduler,
            staging_size as usize,
            MemoryUsage::DeviceLocal,
            false,
        );

        compute_pass_descriptor_queue.acquire(scheduler, 2);
        compute_pass_descriptor_queue.add_buffer(
            src_buffer,
            u64::from(src_offset),
            u64::from(num_vertices),
        );
        compute_pass_descriptor_queue.add_buffer(
            staging.buffer,
            staging.offset,
            u64::from(staging_size),
        );
        let descriptor_data = DescriptorData(compute_pass_descriptor_queue.update_data());

        scheduler.request_outside_render_pass_operation_context();
        let pass = self.base.recorded();
        scheduler.record(move |cmdbuf| {
            const DISPATCH_SIZE: u32 = 1024;
            let write_barrier = memory_barrier(
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::VERTEX_ATTRIBUTE_READ,
            );
            let set = pass.commit();
            pass.update(set, descriptor_data);
            cmdbuf.bind_pipeline(COMPUTE, pass.pipeline);
            pass.bind_set(cmdbuf, set);
            cmdbuf.dispatch(num_vertices.div_ceil(DISPATCH_SIZE), 1, 1);
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::VERTEX_INPUT,
                vk::DependencyFlags::empty(),
                &write_barrier,
            );
        });
        (staging.buffer, staging.offset)
    }
}

pub struct QuadIndexedPass {
    base: ComputePass,
}

impl QuadIndexedPass {
    pub fn new(
        device: Arc<Device>,
        scheduler: &mut Scheduler,
        descriptor_pool: &mut DescriptorPool,
        _staging_buffer_pool: &mut StagingBufferPool,
        _compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
    ) -> Self {
        Self {
            base: ComputePass::new(
                device,
                scheduler,
                descriptor_pool,
                &input_output_descriptor_set_bindings(),
                &input_output_descriptor_update_template(),
                &input_output_bank_info(),
                &[compute_push_constant_range(size_of::<u32>() * 3)],
                VULKAN_QUAD_INDEXED_COMP_SPV,
                None,
                false,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn assemble(
        &mut self,
        scheduler: &mut Scheduler,
        _descriptor_pool: &mut DescriptorPool,
        staging_buffer_pool: &mut StagingBufferPool,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        memory_allocator: &MemoryAllocator,
        index_format: IndexFormat,
        num_vertices: u32,
        base_vertex: u32,
        src_buffer: vk::Buffer,
        src_offset: u32,
        is_strip: bool,
    ) -> (vk::Buffer, vk::DeviceSize) {
        let index_shift: u32 = if index_format == IndexFormat::UnsignedByte {
            0
        } else if index_format == IndexFormat::UnsignedShort {
            1
        } else {
            debug_assert!(index_format == IndexFormat::UnsignedInt);
            2
        };
        let input_size = num_vertices << index_shift;
        // The subtraction wraps in C++.
        let num_tri_vertices =
            (if is_strip { num_vertices.wrapping_sub(2) / 2 } else { num_vertices / 4 })
                .wrapping_mul(6);

        let staging_size = num_tri_vertices as usize * size_of::<u32>();
        let staging = staging_buffer_pool.request(
            memory_allocator,
            scheduler,
            staging_size,
            MemoryUsage::DeviceLocal,
            false,
        );

        compute_pass_descriptor_queue.acquire(scheduler, 2);
        compute_pass_descriptor_queue.add_buffer(
            src_buffer,
            u64::from(src_offset),
            u64::from(input_size),
        );
        compute_pass_descriptor_queue.add_buffer(
            staging.buffer,
            staging.offset,
            staging_size as u64,
        );
        let descriptor_data = DescriptorData(compute_pass_descriptor_queue.update_data());

        scheduler.request_outside_render_pass_operation_context();
        let pass = self.base.recorded();
        scheduler.record(move |cmdbuf| {
            const DISPATCH_SIZE: u32 = 1024;
            let write_barrier =
                memory_barrier(vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::INDEX_READ);
            let push_constants: [u32; 3] = [base_vertex, index_shift, u32::from(is_strip)];
            let set = pass.commit();
            pass.update(set, descriptor_data);
            cmdbuf.bind_pipeline(COMPUTE, pass.pipeline);
            pass.bind_set(cmdbuf, set);
            pass.push(cmdbuf, &push_constants);
            cmdbuf.dispatch(num_tri_vertices.div_ceil(DISPATCH_SIZE), 1, 1);
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::VERTEX_INPUT,
                vk::DependencyFlags::empty(),
                &write_barrier,
            );
        });
        (staging.buffer, staging.offset)
    }
}

pub struct ConditionalRenderingResolvePass {
    base: ComputePass,
}

impl ConditionalRenderingResolvePass {
    pub fn new(
        device: &Arc<Device>,
        scheduler: &mut Scheduler,
        descriptor_pool: &mut DescriptorPool,
        _compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
    ) -> Self {
        Self {
            base: ComputePass::new(
                Arc::clone(device),
                scheduler,
                descriptor_pool,
                &input_output_descriptor_set_bindings(),
                &input_output_descriptor_update_template(),
                &input_output_bank_info(),
                &[compute_push_constant_range(
                    size_of::<ConditionalRenderingResolvePushConstants>(),
                )],
                RESOLVE_CONDITIONAL_RENDER_COMP_SPV,
                None,
                false,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        &mut self,
        scheduler: &mut Scheduler,
        _descriptor_pool: &mut DescriptorPool,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        dst_buffer: vk::Buffer,
        src_buffer: vk::Buffer,
        src_offset: u32,
        compare_to_zero: bool,
    ) {
        if !self.base.device.is_ext_conditional_rendering() {
            return;
        }
        let compare_size: vk::DeviceSize = if compare_to_zero { 8 } else { 24 };

        compute_pass_descriptor_queue.acquire(scheduler, 2);
        compute_pass_descriptor_queue.add_buffer(src_buffer, u64::from(src_offset), compare_size);
        compute_pass_descriptor_queue.add_buffer(dst_buffer, 0, size_of::<u32>() as u64);
        let descriptor_data = DescriptorData(compute_pass_descriptor_queue.update_data());

        scheduler.request_outside_render_pass_operation_context();
        let pass = self.base.recorded();
        scheduler.record(move |cmdbuf| {
            let read_barrier = memory_barrier(
                vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            );
            let write_barrier = memory_barrier(
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT,
            );
            let uniforms = ConditionalRenderingResolvePushConstants {
                compare_to_zero: u32::from(compare_to_zero),
            };
            let set = pass.commit();
            pass.update(set, descriptor_data);

            cmdbuf.pipeline_barrier_memory(
                PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &read_barrier,
            );
            cmdbuf.bind_pipeline(COMPUTE, pass.pipeline);
            pass.bind_set(cmdbuf, set);
            pass.push(cmdbuf, &uniforms);
            cmdbuf.dispatch(1, 1, 1);
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT,
                vk::DependencyFlags::empty(),
                &write_barrier,
            );
        });
    }
}

pub struct QueriesPrefixScanPass {
    base: ComputePass,
}

impl QueriesPrefixScanPass {
    pub fn new(
        device: &Arc<Device>,
        scheduler: &mut Scheduler,
        descriptor_pool: &mut DescriptorPool,
        _compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
    ) -> Self {
        let code = if device.is_subgroup_feature_supported(vk::SubgroupFeatureFlags::BASIC)
            && device.is_subgroup_feature_supported(vk::SubgroupFeatureFlags::ARITHMETIC)
            && device.is_subgroup_feature_supported(vk::SubgroupFeatureFlags::SHUFFLE)
            && device.is_subgroup_feature_supported(vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE)
        {
            QUERIES_PREFIX_SCAN_SUM_COMP_SPV
        } else {
            QUERIES_PREFIX_SCAN_SUM_NOSUBGROUPS_COMP_SPV
        };
        Self {
            base: ComputePass::new(
                Arc::clone(device),
                scheduler,
                descriptor_pool,
                &queries_scan_descriptor_set_bindings(),
                &queries_scan_descriptor_update_template(),
                &queries_scan_bank_info(),
                &[compute_push_constant_range(size_of::<QueriesPrefixScanPushConstants>())],
                code,
                None,
                false,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        scheduler: &mut Scheduler,
        _descriptor_pool: &mut DescriptorPool,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        accumulation_buffer: vk::Buffer,
        dst_buffer: vk::Buffer,
        src_buffer: vk::Buffer,
        first_slot: usize,
        slot_count: usize,
        read_carry: bool,
    ) {
        const DISPATCH_SIZE: usize = 2048;
        let bound_size = ((first_slot + slot_count) * size_of::<u64>()) as u64;
        let mut current_runs = slot_count;
        let mut offset = first_slot;
        while current_runs != 0 {
            let runs_to_do = current_runs.min(DISPATCH_SIZE);
            current_runs -= runs_to_do;
            compute_pass_descriptor_queue.acquire(scheduler, 3);
            compute_pass_descriptor_queue.add_buffer(src_buffer, 0, bound_size);
            compute_pass_descriptor_queue.add_buffer(dst_buffer, 0, bound_size);
            compute_pass_descriptor_queue.add_buffer(
                accumulation_buffer,
                0,
                size_of::<u64>() as u64,
            );
            let descriptor_data = DescriptorData(compute_pass_descriptor_queue.update_data());
            let used_offset = offset;
            offset += runs_to_do;

            scheduler.request_outside_render_pass_operation_context();
            let pass = self.base.recorded();
            scheduler.record(move |cmdbuf| {
                let read_barrier = memory_barrier(
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                );
                let write_barrier = memory_barrier(
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_READ
                        | vk::AccessFlags::TRANSFER_WRITE,
                );
                let uniforms = QueriesPrefixScanPushConstants {
                    first_slot: first_slot as u32,
                    read_carry: u32::from(read_carry),
                    accumulation_limit: (runs_to_do - 1) as u32,
                    buffer_offset: used_offset as u32,
                };
                let set = pass.commit();
                pass.update(set, descriptor_data);

                cmdbuf.pipeline_barrier_memory(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &read_barrier,
                );
                cmdbuf.bind_pipeline(COMPUTE, pass.pipeline);
                pass.bind_set(cmdbuf, set);
                pass.push(cmdbuf, &uniforms);
                cmdbuf.dispatch(1, 1, 1);
                cmdbuf.pipeline_barrier_memory(
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &write_barrier,
                );
            });
        }
    }
}

/// `ASTCDecoderPass::Target`: where a decode writes, an RGBA8 image with a storage view per (host) level.
pub struct Target<'a> {
    pub image: vk::Image,
    pub aspect_mask: vk::ImageAspectFlags,
    pub initialized: bool,
    pub level_view: Box<dyn Fn(i32) -> vk::ImageView + 'a>,
    /// Wait for the GPU afterwards (the decoded image itself is sampled).
    pub wait: bool,
    /// When set, the input holds only these layers (in order), each decoded into `layer_view(host level, layer)`.
    pub layers: &'a [u32],
    pub layer_view: Option<Box<dyn Fn(i32, u32) -> vk::ImageView + 'a>>,
    pub levels: u32,
}

/// The function statics at the end of `AssembleInto`.
struct AstcDecodeMeter {
    decodes: u32,
    waited: Duration,
    window_start: Instant,
}

pub struct ASTCDecoderPass {
    base: ComputePass,
}

impl ASTCDecoderPass {
    pub fn new(
        device: Arc<Device>,
        scheduler: &mut Scheduler,
        descriptor_pool: &mut DescriptorPool,
        _staging_buffer_pool: &mut StagingBufferPool,
        _compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        _memory_allocator: &MemoryAllocator,
    ) -> Self {
        Self {
            base: ComputePass::new(
                device,
                scheduler,
                descriptor_pool,
                &astc_descriptor_set_bindings(),
                &astc_pass_descriptor_update_template_entry(),
                &astc_bank_info(),
                &[compute_push_constant_range(size_of::<AstcPushConstants>())],
                ASTC_DECODER_COMP_SPV,
                None,
                false,
            ),
        }
    }

    pub fn assemble(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        image: &mut Image,
        map: &StagingBufferRef,
        swizzles: &[SwizzleParameters],
    ) {
        self.assemble_image(
            scheduler,
            state_tracker,
            compute_pass_descriptor_queue,
            image,
            map,
            swizzles,
            None,
        );
    }

    /// Decodes only `layers` of `image` (an initialized array); `map` holds them in order.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble_layers(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        image: &mut Image,
        map: &StagingBufferRef,
        swizzles: &[SwizzleParameters],
        layers: &[u32],
    ) {
        self.assemble_image(
            scheduler,
            state_tracker,
            compute_pass_descriptor_queue,
            image,
            map,
            swizzles,
            Some(layers),
        );
    }

    /// The body of `Assemble` and, with `layers`, of `AssembleLayers`.
    #[allow(clippy::too_many_arguments)]
    fn assemble_image(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        image: &mut Image,
        map: &StagingBufferRef,
        swizzles: &[SwizzleParameters],
        layers: Option<&[u32]>,
    ) {
        let info = image.info;
        let skip = image.host_level_offset;
        let guest_size_bytes = image.guest_size_bytes as usize;
        let vk_image = image.handle();
        let aspect_mask = image.aspect_mask();
        let initialized = image.is_initialized();
        let levels = image.host_mip_levels();
        {
            // Both functions make views of the image when they are first asked for.
            let image = RefCell::new(&mut *image);
            let image = &image;
            let layer_view: Option<Box<dyn Fn(i32, u32) -> vk::ImageView + '_>> =
                if layers.is_some() {
                    Some(Box::new(move |host_level, layer| {
                        image.borrow_mut().storage_image_layer_view(host_level, layer)
                    }))
                } else {
                    None
                };
            let target = Target {
                image: vk_image,
                aspect_mask,
                initialized,
                level_view: Box::new(move |host_level| {
                    image.borrow_mut().storage_image_view(host_level)
                }),
                wait: true,
                layers: layers.unwrap_or(&[]),
                layer_view,
                levels,
            };
            self.assemble_into(
                scheduler,
                state_tracker,
                compute_pass_descriptor_queue,
                &info,
                skip,
                guest_size_bytes,
                &target,
                map.buffer,
                map.offset,
                swizzles,
            );
        }
        // Only once the decode is recorded: if recording throws, the image is left unmarked, so a later definition does not
        // take it for one with contents.
        let _ = image.exchange_initialization();
    }

    /// Decodes `info`'s ASTC data in `map` into `target`. `skip` leading levels are absent on the host (TrimmedLevels) and
    /// `guest_size_bytes` is the full guest size.
    ///
    /// Of `map`, only the buffer and offset are read, and a batch moves the offset.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble_into(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        info: &ImageInfo,
        skip: u32,
        guest_size_bytes: usize,
        target: &Target<'_>,
        map_buffer: vk::Buffer,
        map_offset: vk::DeviceSize,
        swizzles: &[SwizzleParameters],
    ) {
        let block_dims = [default_block_width(info.format), default_block_height(info.format)];
        scheduler.request_outside_render_pass_operation_context();
        let vk_pipeline = *self.base.pipeline;
        let aspect_mask = target.aspect_mask;
        let vk_image = target.image;
        let is_initialized = target.initialized;
        scheduler.record(move |cmdbuf| {
            let image_barrier = image_memory_barrier(
                if is_initialized {
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE
                } else {
                    vk::AccessFlags::NONE
                },
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                if is_initialized { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED },
                vk::ImageLayout::GENERAL,
                vk_image,
                whole_image(aspect_mask),
            );
            cmdbuf.pipeline_barrier_image(
                if is_initialized {
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER
                } else {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                },
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &image_barrier,
            );
            cmdbuf.bind_pipeline(COMPUTE, vk_pipeline);
        });
        // With trimmed host levels the input holds each layer's mip chain from host_level_offset on (see
        // TextureCache::upload_image_contents), so its layer stride is that tail's size.
        let input_layer_stride = if skip != 0 {
            info.layer_stride - full_upload_swizzles(info)[skip as usize].buffer_offset as u32
        } else {
            info.layer_stride
        };
        let input_size = if skip != 0 {
            input_layer_stride as usize * info.resources.layers as usize
        } else {
            guest_size_bytes
        };
        let on_host = |swizzle: &SwizzleParameters| {
            swizzle.level >= skip as i32 && ((swizzle.level - skip as i32) as u32) < target.levels
        };
        let level_extent = |swizzle: &SwizzleParameters| {
            [(info.size.width >> swizzle.level).max(1), (info.size.height >> swizzle.level).max(1)]
        };
        // `AstcPushConstants` as both lambdas of C++ make it.
        let push_constants =
            |params: &BlockLinearSwizzle2DParams, level_extent: [u32; 2]| AstcPushConstants {
                blocks_dims: block_dims,
                layer_stride: params.layer_stride,
                block_size: params.block_size,
                x_shift: params.x_shift,
                block_height: params.block_height,
                block_height_mask: params.block_height_mask,
                native_tiling: params.native_tiling,
                level_extent,
            };
        // Only some layers: one dispatch per layer and level, into that layer's own view.
        for (i, &layer) in target.layers.iter().enumerate() {
            for swizzle in swizzles {
                if !on_host(swizzle) {
                    continue;
                }
                let layer_offset = i * input_layer_stride as usize;
                compute_pass_descriptor_queue.acquire(scheduler, 2);
                compute_pass_descriptor_queue.add_buffer(
                    map_buffer,
                    map_offset + (layer_offset + swizzle.buffer_offset) as u64,
                    (input_layer_stride as usize - swizzle.buffer_offset) as u64,
                );
                let layer_view = target.layer_view.as_ref().expect("layer_view");
                compute_pass_descriptor_queue
                    .add_image(layer_view(swizzle.level - skip as i32, layer));
                let descriptor_data = DescriptorData(compute_pass_descriptor_queue.update_data());
                let mut params = make_block_linear_swizzle_2d_params(swizzle, info);
                params.layer_stride = input_layer_stride;
                let uniforms = push_constants(&params, level_extent(swizzle));
                let num_dispatches_x = swizzle.num_tiles.width.div_ceil(8);
                let num_dispatches_y = swizzle.num_tiles.height.div_ceil(8);
                let pass = self.base.recorded();
                scheduler.record(move |cmdbuf| {
                    let set = pass.commit();
                    pass.update(set, descriptor_data);
                    pass.bind_set(cmdbuf, set);
                    pass.push(cmdbuf, &uniforms);
                    cmdbuf.dispatch(num_dispatches_x, num_dispatches_y, 1);
                });
            }
        }
        let whole_swizzles = if target.layers.is_empty() { swizzles } else { &[] };
        for swizzle in whole_swizzles {
            if !on_host(swizzle) {
                continue;
            }
            let input_offset = swizzle.buffer_offset as u64 + map_offset;
            let num_dispatches_x = swizzle.num_tiles.width.div_ceil(8);
            let num_dispatches_y = swizzle.num_tiles.height.div_ceil(8);
            let num_dispatches_z = info.resources.layers as u32;

            compute_pass_descriptor_queue.acquire(scheduler, 2);
            compute_pass_descriptor_queue.add_buffer(
                map_buffer,
                input_offset,
                (input_size - swizzle.buffer_offset) as u64,
            );
            compute_pass_descriptor_queue
                .add_image((target.level_view)(swizzle.level - skip as i32));
            let descriptor_data = DescriptorData(compute_pass_descriptor_queue.update_data());

            // To unswizzle the ASTC data
            let mut params = make_block_linear_swizzle_2d_params(swizzle, info);
            params.layer_stride = input_layer_stride;
            debug_assert!(params.origin == [0, 0, 0]);
            debug_assert!(params.destination == [0, 0, 0]);
            debug_assert!(params.bytes_per_block_log2 == 4);
            let uniforms = push_constants(&params, level_extent(swizzle));
            let pass = self.base.recorded();
            scheduler.record(move |cmdbuf| {
                let set = pass.commit();
                pass.update(set, descriptor_data);
                pass.bind_set(cmdbuf, set);
                pass.push(cmdbuf, &uniforms);
                cmdbuf.dispatch(num_dispatches_x, num_dispatches_y, num_dispatches_z);
            });
        }
        scheduler.record(move |cmdbuf| {
            let image_barrier = image_memory_barrier(
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk_image,
                whole_image(aspect_mask),
            );
            cmdbuf.pipeline_barrier_image(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                PIPELINE_STAGE_GRAPHICS_COMPUTE,
                vk::DependencyFlags::empty(),
                &image_barrier,
            );
        });
        // Each decode ends with a submit to the host GPU. Measured here (count and time per 5 s); NX2EMU_ASTC_FLUSH=0
        // waits for the host GPU to go idle instead.
        static FLUSH_ONLY: OnceLock<bool> = OnceLock::new();
        let flush_only = *FLUSH_ONLY.get_or_init(|| {
            std::env::var("NX2EMU_ASTC_FLUSH").map_or(true, |value| !value.starts_with('0'))
        });
        if !target.wait {
            return;
        }
        let start = Instant::now();
        if flush_only {
            scheduler.flush(state_tracker);
        } else {
            scheduler.finish(state_tracker);
        }
        let end = Instant::now();
        static METER: Mutex<Option<AstcDecodeMeter>> = Mutex::new(None);
        let mut meter = METER.lock().expect("ASTC decode meter");
        let meter = meter.get_or_insert(AstcDecodeMeter {
            decodes: 0,
            waited: Duration::ZERO,
            window_start: end,
        });
        meter.decodes += 1;
        meter.waited += end - start;
        let window = end.saturating_duration_since(meter.window_start);
        if window >= Duration::from_secs(5) {
            log_info!(
                "ASTC GPU decodes: {} in {} ms, {} ms waiting ({})",
                meter.decodes,
                window.as_millis(),
                meter.waited.as_millis(),
                if flush_only { "flush" } else { "finish" }
            );
            meter.decodes = 0;
            meter.waited = Duration::ZERO;
            meter.window_start = end;
        }
    }
}

/// Compresses an RGBA8 image level to BC1 or BC3 blocks in a buffer (bc_encoder.comp).
pub struct BcEncoderPass {
    base: ComputePass,
}

impl BcEncoderPass {
    pub fn new(
        device: Arc<Device>,
        scheduler: &mut Scheduler,
        descriptor_pool: &mut DescriptorPool,
        _compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
    ) -> Self {
        Self {
            base: ComputePass::new(
                device,
                scheduler,
                descriptor_pool,
                &bc_encoder_descriptor_set_bindings(),
                &bc_encoder_descriptor_update_template(),
                &astc_bank_info(),
                &[compute_push_constant_range(size_of::<BcEncoderPushConstants>())],
                BC_ENCODER_COMP_SPV,
                None,
                false,
            ),
        }
    }

    /// Encodes every layer of one level (`source` is its RGBA8 storage view) into `buffer`, `out_offset` bytes past
    /// `buffer_offset`; blocks are row-major, layer after layer.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        scheduler: &mut Scheduler,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        source: vk::ImageView,
        width: u32,
        height: u32,
        layers: u32,
        bc3: bool,
        buffer: vk::Buffer,
        buffer_offset: vk::DeviceSize,
        buffer_size: vk::DeviceSize,
        out_offset: vk::DeviceSize,
    ) {
        scheduler.request_outside_render_pass_operation_context();
        compute_pass_descriptor_queue.acquire(scheduler, 2);
        compute_pass_descriptor_queue.add_image(source);
        compute_pass_descriptor_queue.add_buffer(buffer, buffer_offset, buffer_size);
        let descriptor_data = DescriptorData(compute_pass_descriptor_queue.update_data());
        let uniforms = BcEncoderPushConstants {
            blocks_x: width.div_ceil(4),
            blocks_y: height.div_ceil(4),
            width,
            height,
            bc3: u32::from(bc3),
            out_offset: (out_offset / 8) as u32,
        };
        let pass = self.base.recorded();
        scheduler.record(move |cmdbuf| {
            let set = pass.commit();
            pass.update(set, descriptor_data);
            cmdbuf.bind_pipeline(COMPUTE, pass.pipeline);
            pass.bind_set(cmdbuf, set);
            pass.push(cmdbuf, &uniforms);
            cmdbuf.dispatch(uniforms.blocks_x.div_ceil(8), uniforms.blocks_y.div_ceil(8), layers);
        });
    }

    /// Batched version of `encode` across all mip levels of one layer batch, binding the compute pipeline once and recording
    /// a single command-buffer closure.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_levels(
        &mut self,
        scheduler: &mut Scheduler,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        level_views: &[vkw::ImageView],
        base_width: u32,
        base_height: u32,
        levels: u32,
        layers: u32,
        bc3: bool,
        buffer: vk::Buffer,
        buffer_offset: vk::DeviceSize,
        buffer_size: vk::DeviceSize,
        level_offsets: &[u64],
        layer_bytes: &[u64],
        base_layer: u32,
    ) {
        const MAX_BATCHED_LEVELS: usize = 16;
        if levels == 0 {
            return;
        }
        if levels as usize > MAX_BATCHED_LEVELS {
            for level in 0..levels as usize {
                self.encode(
                    scheduler,
                    compute_pass_descriptor_queue,
                    *level_views[level],
                    (base_width >> level).max(1),
                    (base_height >> level).max(1),
                    layers,
                    bc3,
                    buffer,
                    buffer_offset,
                    buffer_size,
                    level_offsets[level] + layer_bytes[level] * u64::from(base_layer),
                );
            }
            return;
        }
        scheduler.request_outside_render_pass_operation_context();
        compute_pass_descriptor_queue.acquire(scheduler, 2 * levels as usize);
        let mut level_uniforms = [BcEncoderPushConstants::default(); MAX_BATCHED_LEVELS];
        for level in 0..levels as usize {
            let w = (base_width >> level).max(1);
            let h = (base_height >> level).max(1);
            let out_offset = level_offsets[level] + layer_bytes[level] * u64::from(base_layer);
            compute_pass_descriptor_queue.add_image(*level_views[level]);
            compute_pass_descriptor_queue.add_buffer(buffer, buffer_offset, buffer_size);
            level_uniforms[level] = BcEncoderPushConstants {
                blocks_x: w.div_ceil(4),
                blocks_y: h.div_ceil(4),
                width: w,
                height: h,
                bc3: u32::from(bc3),
                out_offset: (out_offset / 8) as u32,
            };
        }
        let base_data = DescriptorData(compute_pass_descriptor_queue.update_data());
        let pass = self.base.recorded();
        scheduler.record(move |cmdbuf| {
            cmdbuf.bind_pipeline(COMPUTE, pass.pipeline);
            for (level, uniforms) in level_uniforms[..levels as usize].iter().enumerate() {
                let set = pass.commit();
                pass.update(set, base_data.at(2 * level));
                pass.bind_set(cmdbuf, set);
                pass.push(cmdbuf, uniforms);
                cmdbuf.dispatch(
                    uniforms.blocks_x.div_ceil(8),
                    uniforms.blocks_y.div_ceil(8),
                    layers,
                );
            }
        });
    }
}

pub struct AstcBcPass {
    // The pipelines go before the module and layout that they are made from.
    pipelines: [vkw::Pipeline; 2],
    base: ComputePass,
}

impl AstcBcPass {
    pub fn new(
        device: Arc<Device>,
        scheduler: &mut Scheduler,
        descriptor_pool: &mut DescriptorPool,
        _descriptor_queue: &mut ComputePassDescriptorQueue,
    ) -> Self {
        Self {
            pipelines: Default::default(),
            base: ComputePass::new(
                device,
                scheduler,
                descriptor_pool,
                &input_output_descriptor_set_bindings(),
                &input_output_descriptor_update_template(),
                &input_output_bank_info(),
                &[compute_push_constant_range(size_of::<AstcBcPushConstants>())],
                ASTC_BC_COMP_SPV,
                None,
                true,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn transcode(
        &mut self,
        scheduler: &mut Scheduler,
        descriptor_queue: &mut ComputePassDescriptorQueue,
        info: &ImageInfo,
        input_size: usize,
        input: &StagingBufferRef,
        output: &StagingBufferRef,
        output_size: usize,
        swizzles: &[SwizzleParameters],
        copies: &[BufferImageCopy],
        bc3: bool,
    ) {
        let kind = u32::from(bc3);
        if self.pipelines[kind as usize].is_null() {
            let entries =
                [vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: size_of::<u32>() }];
            let data = kind.to_ne_bytes();
            let specialization =
                vk::SpecializationInfo::default().map_entries(&entries).data(&data);
            self.pipelines[kind as usize] = self.base.create_pipeline(Some(&specialization), None);
        }
        let vk_pipeline = *self.pipelines[kind as usize];
        let block_w = default_block_width(info.format);
        let block_h = default_block_height(info.format);
        let layers = info.resources.layers as u32;
        let whole_blocks = ((block_w | block_h) & 3) == 0;
        scheduler.request_outside_render_pass_operation_context();
        for swizzle in swizzles {
            let level = swizzle.level as usize;
            if level >= copies.len() {
                continue;
            }
            let copy = &copies[level];
            let params = make_block_linear_swizzle_2d_params(swizzle, info);
            let uniforms = AstcBcPushConstants {
                width: copy.image_extent.width,
                height: copy.image_extent.height,
                blocks_x: copy.image_extent.width.div_ceil(block_w),
                blocks_y: copy.image_extent.height.div_ceil(block_h),
                block_w,
                block_h,
                recip_w: (1u32 << 18).div_ceil(block_w),
                recip_h: (1u32 << 18).div_ceil(block_h),
                infill_ds: (1024 + block_w / 2) / (block_w - 1),
                infill_dt: (1024 + block_h / 2) / (block_h - 1),
                layer_stride: info.layer_stride,
                block_size: params.block_size,
                x_shift: params.x_shift,
                block_height: params.block_height,
                block_height_mask: params.block_height_mask,
                native_tiling: params.native_tiling,
                out_offset: (copy.buffer_offset / 8) as u32,
            };
            let columns = if whole_blocks { uniforms.blocks_x } else { copy.buffer_row_length / 4 };
            let rows = if whole_blocks { uniforms.blocks_y } else { copy.buffer_image_height / 4 };
            descriptor_queue.acquire(scheduler, 2);
            descriptor_queue.add_buffer(
                input.buffer,
                input.offset + swizzle.buffer_offset as u64,
                (input_size - swizzle.buffer_offset) as u64,
            );
            descriptor_queue.add_buffer(output.buffer, output.offset, output_size as u64);
            let descriptor_data = DescriptorData(descriptor_queue.update_data());
            let pass = self.base.recorded();
            scheduler.record(move |cmdbuf| {
                let set = pass.commit();
                pass.update(set, descriptor_data);
                cmdbuf.bind_pipeline(COMPUTE, vk_pipeline);
                pass.bind_set(cmdbuf, set);
                pass.push(cmdbuf, &uniforms);
                cmdbuf.dispatch(columns.div_ceil(64), rows, layers);
            });
        }
    }
}

/// Decodes the ASTC array `info` in `map` into `decode` (RGBA8 with `batch` layers, one storage view per level) and encodes it
/// into `output`, `batch` layers at a time. Each level's blocks start at `level_offsets` and take `layer_bytes` a layer. The
/// last batch's decode submits. `decode_in_use`: `decode` may still be read by an earlier transcode's encode in flight, so
/// the first batch's decode waits for it too.
#[allow(clippy::too_many_arguments)]
pub fn transcode_astc_batches(
    scheduler: &mut Scheduler,
    state_tracker: &mut StateTracker,
    compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
    decoder: &mut ASTCDecoderPass,
    encoder: &mut BcEncoderPass,
    info: &ImageInfo,
    guest_size_bytes: usize,
    map: &StagingBufferRef,
    swizzles: &[SwizzleParameters],
    decode: vk::Image,
    level_views: &[vkw::ImageView],
    batch: u32,
    bc3: bool,
    output: vk::Buffer,
    output_offset: vk::DeviceSize,
    output_size: vk::DeviceSize,
    level_offsets: &[u64],
    layer_bytes: &[u64],
    decode_in_use: bool,
) {
    let levels = level_offsets.len() as u32;
    debug_assert!(level_views.len() >= levels as usize);
    let layers = info.resources.layers as u32;
    let layer_stride = u64::from(info.layer_stride);
    let mut base = 0;
    while base < layers {
        let count = batch.min(layers - base);
        // The swizzles describe one layer's levels and the decoder steps layer_stride per layer from the start of its input,
        // so a batch is the same info with fewer layers, read from its first layer on. The swizzle math does not depend on
        // the layer count.
        let mut batch_info = *info;
        batch_info.resources.layers = count as i32;
        let guest_offset = (u64::from(base) * layer_stride) as usize;
        let batch_size = if batch == layers {
            guest_size_bytes
        } else {
            ((u64::from(count) * layer_stride) as usize)
                .min(guest_size_bytes - guest_size_bytes.min(guest_offset))
        };
        decoder.assemble_into(
            scheduler,
            state_tracker,
            compute_pass_descriptor_queue,
            &batch_info,
            0,
            batch_size,
            &Target {
                image: decode,
                aspect_mask: vk::ImageAspectFlags::COLOR,
                // A later batch overwrites what the previous batch's encode read: its barrier waits for that (initialized).
                initialized: decode_in_use || base != 0,
                level_view: Box::new(move |level| *level_views[level as usize]),
                // Flush only on the last batch. `map` carries this tick: a later batch reading it after a submit could find
                // it freed, or refilled with the next upload.
                wait: base + count >= layers,
                layers: &[],
                layer_view: None,
                levels,
            },
            map.buffer,
            map.offset + u64::from(base) * layer_stride,
            swizzles,
        );
        encoder.encode_levels(
            scheduler,
            compute_pass_descriptor_queue,
            level_views,
            info.size.width,
            info.size.height,
            levels,
            count,
            bc3,
            output,
            output_offset,
            output_size,
            level_offsets,
            layer_bytes,
            base,
        );
        base += batch;
    }
}

const BL3D_BINDING_INPUT_BUFFER: u32 = 0;
const BL3D_BINDING_OUTPUT_BUFFER: u32 = 1;

const BL2D_BINDING_INPUT_BUFFER: u32 = 0;
const BL2D_BINDING_OUTPUT_IMAGE: u32 = 1;

pub struct BlockLinearUnswizzle2DPass {
    base: ComputePass,
}

impl BlockLinearUnswizzle2DPass {
    pub fn new(
        device: Arc<Device>,
        scheduler: &mut Scheduler,
        descriptor_pool: &mut DescriptorPool,
        _compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
    ) -> Self {
        Self {
            base: ComputePass::new(
                device,
                scheduler,
                descriptor_pool,
                &[
                    descriptor_set_binding(
                        BL2D_BINDING_INPUT_BUFFER,
                        vk::DescriptorType::STORAGE_BUFFER,
                    ),
                    descriptor_set_binding(
                        BL2D_BINDING_OUTPUT_IMAGE,
                        vk::DescriptorType::STORAGE_IMAGE,
                    ),
                ],
                &[
                    descriptor_update_template_entry(
                        BL2D_BINDING_INPUT_BUFFER,
                        1,
                        vk::DescriptorType::STORAGE_BUFFER,
                    ),
                    descriptor_update_template_entry(
                        BL2D_BINDING_OUTPUT_IMAGE,
                        1,
                        vk::DescriptorType::STORAGE_IMAGE,
                    ),
                ],
                &DescriptorBankInfo {
                    storage_buffers: 1,
                    images: 1,
                    score: 2,
                    ..Default::default()
                },
                &[compute_push_constant_range(size_of::<BlockLinearSwizzle2DParams>())],
                BLOCK_LINEAR_UNSWIZZLE_2D_COMP_SPV,
                None,
                false,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn unswizzle_from_buffer(
        &mut self,
        scheduler: &mut Scheduler,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        image: &mut Image,
        src_buffer: vk::Buffer,
        src_offset: vk::DeviceSize,
        src_size: vk::DeviceSize,
        raw_storage_format: vk::Format,
    ) {
        let info = image.info;
        let swizzles = full_upload_swizzles(&info);
        if swizzles.is_empty() {
            return;
        }
        let dst_image = image.handle();
        let aspect_mask = image.aspect_mask();
        let is_initialized = image.exchange_initialization();
        let vk_pipeline = *self.base.pipeline;
        scheduler.request_outside_render_pass_operation_context();
        scheduler.record(move |cmdbuf| {
            let buffer_barrier = buffer_memory_barrier(
                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                src_buffer,
                src_offset,
                src_size,
            );
            let image_barrier = image_memory_barrier(
                if is_initialized {
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::TRANSFER_READ
                        | vk::AccessFlags::TRANSFER_WRITE
                } else {
                    vk::AccessFlags::NONE
                },
                vk::AccessFlags::SHADER_WRITE,
                if is_initialized { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED },
                vk::ImageLayout::GENERAL,
                dst_image,
                whole_image(aspect_mask),
            );
            cmdbuf.pipeline_barrier(
                if is_initialized {
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER
                } else {
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER
                },
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[buffer_barrier],
                &[image_barrier],
            );
            cmdbuf.bind_pipeline(COMPUTE, vk_pipeline);
        });

        let num_layers = info.resources.layers as u32;
        for swizzle in &swizzles {
            let dst_view = image.raw_storage_image_view(swizzle.level, raw_storage_format);
            if dst_view == vk::ImageView::null() || swizzle.buffer_offset as u64 >= src_size {
                continue;
            }
            let level_offset = src_offset + swizzle.buffer_offset as u64;
            let level_size = src_size - swizzle.buffer_offset as u64;
            compute_pass_descriptor_queue.acquire(scheduler, 2);
            compute_pass_descriptor_queue.add_buffer(src_buffer, level_offset, level_size);
            compute_pass_descriptor_queue.add_image(dst_view);
            let descriptor_data = DescriptorData(compute_pass_descriptor_queue.update_data());
            let params = make_block_linear_swizzle_2d_params(swizzle, &info);
            let level_w = (info.size.width >> swizzle.level).max(1);
            let level_h = (info.size.height >> swizzle.level).max(1);
            let gx = level_w.div_ceil(16);
            let gy = level_h.div_ceil(8);
            let pass = self.base.recorded();
            scheduler.record(move |cmdbuf| {
                let set = pass.commit();
                pass.update(set, descriptor_data);
                pass.bind_set(cmdbuf, set);
                pass.push(cmdbuf, &params);
                cmdbuf.dispatch(gx, gy, num_layers);
            });
        }

        scheduler.record(move |cmdbuf| {
            let image_barrier = image_memory_barrier(
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                dst_image,
                whole_image(aspect_mask),
            );
            cmdbuf.pipeline_barrier_image(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                vk::DependencyFlags::empty(),
                &image_barrier,
            );
        });
    }
}

pub struct BlockLinearSwizzle2DPass {
    base: ComputePass,
    sampler: vkw::Sampler,
}

impl BlockLinearSwizzle2DPass {
    pub fn new(
        device: Arc<Device>,
        scheduler: &mut Scheduler,
        descriptor_pool: &mut DescriptorPool,
        _compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
    ) -> Self {
        let base = ComputePass::new(
            device,
            scheduler,
            descriptor_pool,
            &[
                descriptor_set_binding(
                    BL2D_BINDING_INPUT_BUFFER,
                    vk::DescriptorType::STORAGE_BUFFER,
                ),
                descriptor_set_binding(
                    BL2D_BINDING_OUTPUT_IMAGE,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                ),
            ],
            &[
                descriptor_update_template_entry(
                    BL2D_BINDING_INPUT_BUFFER,
                    1,
                    vk::DescriptorType::STORAGE_BUFFER,
                ),
                descriptor_update_template_entry(
                    BL2D_BINDING_OUTPUT_IMAGE,
                    1,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                ),
            ],
            &DescriptorBankInfo { storage_buffers: 1, textures: 1, score: 2, ..Default::default() },
            &[compute_push_constant_range(size_of::<BlockLinearSwizzle2DParams>())],
            VULKAN_BLOCK_LINEAR_SWIZZLE_2D_COMP_SPV,
            None,
            false,
        );
        let sampler = base
            .device
            .get_logical()
            .create_sampler(&vk::SamplerCreateInfo {
                mag_filter: vk::Filter::NEAREST,
                min_filter: vk::Filter::NEAREST,
                mipmap_mode: vk::SamplerMipmapMode::NEAREST,
                address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                mip_lod_bias: 0.0,
                anisotropy_enable: vk::FALSE,
                max_anisotropy: 1.0,
                compare_enable: vk::FALSE,
                compare_op: vk::CompareOp::ALWAYS,
                min_lod: 0.0,
                max_lod: 0.0,
                border_color: vk::BorderColor::INT_OPAQUE_BLACK,
                unnormalized_coordinates: vk::FALSE,
                ..Default::default()
            })
            .expect("vkCreateSampler");
        Self { base, sampler }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swizzle_to_buffer(
        &mut self,
        scheduler: &mut Scheduler,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        image: &mut Image,
        dst_buffer: vk::Buffer,
        dst_offset: vk::DeviceSize,
        dst_size: vk::DeviceSize,
        raw_storage_format: vk::Format,
    ) {
        let info = image.info;
        let swizzles = full_upload_swizzles(&info);
        if swizzles.is_empty() {
            return;
        }
        let src_image = image.handle();
        let aspect_mask = image.aspect_mask();
        let vk_pipeline = *self.base.pipeline;
        scheduler.request_outside_render_pass_operation_context();
        scheduler.record(move |cmdbuf| {
            let buffer_barrier = buffer_memory_barrier(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_WRITE,
                dst_buffer,
                dst_offset,
                dst_size,
            );
            let image_barrier = image_memory_barrier(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                src_image,
                whole_image(aspect_mask),
            );
            cmdbuf.pipeline_barrier(
                PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[buffer_barrier],
                &[image_barrier],
            );
            cmdbuf.bind_pipeline(COMPUTE, vk_pipeline);
        });

        let num_layers = info.resources.layers as u32;
        for swizzle in &swizzles {
            let src_view = image.raw_storage_image_view(swizzle.level, raw_storage_format);
            if src_view == vk::ImageView::null() || swizzle.buffer_offset as u64 >= dst_size {
                continue;
            }
            let level_offset = dst_offset + swizzle.buffer_offset as u64;
            let level_size = dst_size - swizzle.buffer_offset as u64;
            compute_pass_descriptor_queue.acquire(scheduler, 2);
            compute_pass_descriptor_queue.add_buffer(dst_buffer, level_offset, level_size);
            compute_pass_descriptor_queue.add_sampled_image(src_view, *self.sampler);
            let descriptor_data = DescriptorData(compute_pass_descriptor_queue.update_data());
            let params = make_block_linear_swizzle_2d_params(swizzle, &info);
            let level_w = (info.size.width >> swizzle.level).max(1);
            let level_h = (info.size.height >> swizzle.level).max(1);
            let gx = level_w.div_ceil(16);
            let gy = level_h.div_ceil(8);
            let pass = self.base.recorded();
            scheduler.record(move |cmdbuf| {
                let set = pass.commit();
                pass.update(set, descriptor_data);
                pass.bind_set(cmdbuf, set);
                pass.push(cmdbuf, &params);
                cmdbuf.dispatch(gx, gy, num_layers);
            });
        }

        scheduler.record(move |cmdbuf| {
            let buffer_barrier = buffer_memory_barrier(
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
                dst_buffer,
                dst_offset,
                dst_size,
            );
            cmdbuf.pipeline_barrier_buffer(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                vk::DependencyFlags::empty(),
                &buffer_barrier,
            );
        });
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
struct BlockLinearUnswizzle3DPushConstants {
    blocks_dim: [u32; 3],      // Offset 0
    bytes_per_block_log2: u32, // Offset 12

    origin: [u32; 3], // Offset 16
    slice_size: u32,  // Offset 28

    block_size: u32,        // Offset 32
    x_shift: u32,           // Offset 36
    block_height: u32,      // Offset 40
    block_height_mask: u32, // Offset 44

    block_depth: u32,      // Offset 48
    block_depth_mask: u32, // Offset 52
    _pad: i32,             // Offset 56

    destination: [i32; 3], // Offset 60
    _pad_end: i32,         // Offset 72
    /// What `alignas(16)` leaves at the end, so that no byte pushed is undefined.
    _pad_align: i32,
}
const _: () = assert!(size_of::<BlockLinearUnswizzle3DPushConstants>() <= 128);

pub struct BlockLinearUnswizzle3DPass {
    base: ComputePass,
}

impl BlockLinearUnswizzle3DPass {
    pub fn new(
        device: Arc<Device>,
        scheduler: &mut Scheduler,
        descriptor_pool: &mut DescriptorPool,
        _staging_buffer_pool: &mut StagingBufferPool,
        _compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
    ) -> Self {
        Self {
            base: ComputePass::new(
                device,
                scheduler,
                descriptor_pool,
                &[
                    // block-linear input
                    descriptor_set_binding(
                        BL3D_BINDING_INPUT_BUFFER,
                        vk::DescriptorType::STORAGE_BUFFER,
                    ),
                    descriptor_set_binding(
                        BL3D_BINDING_OUTPUT_BUFFER,
                        vk::DescriptorType::STORAGE_BUFFER,
                    ),
                ],
                &[
                    descriptor_update_template_entry(
                        BL3D_BINDING_INPUT_BUFFER,
                        1,
                        vk::DescriptorType::STORAGE_BUFFER,
                    ),
                    descriptor_update_template_entry(
                        BL3D_BINDING_OUTPUT_BUFFER,
                        1,
                        vk::DescriptorType::STORAGE_BUFFER,
                    ),
                ],
                &DescriptorBankInfo { storage_buffers: 2, score: 2, ..Default::default() },
                &[compute_push_constant_range(size_of::<BlockLinearUnswizzle3DPushConstants>())],
                BLOCK_LINEAR_UNSWIZZLE_3D_BCN_COMP_SPV,
                None,
                false,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn unswizzle(
        &mut self,
        scheduler: &mut Scheduler,
        memory_allocator: &MemoryAllocator,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        image: &mut Image,
        swizzled: &StagingBufferRef,
        swizzles: &[SwizzleParameters],
        z_start: u32,
        z_count: u32,
    ) {
        let max_batch_slices = z_count.min(image.info.size.depth);

        // Allocate or grow to cover this batch's slice count
        image.allocate_compute_unswizzle_buffer(memory_allocator, max_batch_slices);

        debug_assert!(swizzles.len() == 1);
        let sw = &swizzles[0];
        let params = make_block_linear_swizzle_3d_params(sw, &image.info);

        let blocks_x = (image.info.size.width + 3) / 4;
        let blocks_y = (image.info.size.height + 3) / 4;

        scheduler.request_outside_render_pass_operation_context();
        let mut z_offset = 0;
        while z_offset < z_count {
            let current_chunk_slices = max_batch_slices.min(z_count - z_offset);
            let current_z_start = z_start + z_offset;

            self.unswizzle_chunk(
                scheduler,
                compute_pass_descriptor_queue,
                image,
                swizzled,
                sw,
                &params,
                blocks_x,
                blocks_y,
                current_z_start,
                current_chunk_slices,
            );
            z_offset += max_batch_slices;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn unswizzle_chunk(
        &mut self,
        scheduler: &mut Scheduler,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        image: &mut Image,
        swizzled: &StagingBufferRef,
        sw: &SwizzleParameters,
        params: &BlockLinearSwizzle3DParams,
        blocks_x: u32,
        blocks_y: u32,
        z_start: u32,
        z_count: u32,
    ) {
        let pc = BlockLinearUnswizzle3DPushConstants {
            // Only process the count
            blocks_dim: [blocks_x, blocks_y, z_count],
            bytes_per_block_log2: params.bytes_per_block_log2,
            // Current chunk's Z start
            origin: [params.origin[0], params.origin[1], z_start],
            slice_size: params.slice_size,
            block_size: params.block_size,
            x_shift: params.x_shift,
            block_height: params.block_height,
            block_height_mask: params.block_height_mask,
            block_depth: params.block_depth,
            block_depth_mask: params.block_depth_mask,
            // Shader writes to start of output buffer
            destination: [params.destination[0], params.destination[1], 0],
            ..Default::default()
        };

        let out_buffer = *image.compute_unswizzle_buffer;

        compute_pass_descriptor_queue.acquire(scheduler, 3);
        compute_pass_descriptor_queue.add_buffer(
            swizzled.buffer,
            sw.buffer_offset as u64 + swizzled.offset,
            image.guest_size_bytes - sw.buffer_offset as u64,
        );
        compute_pass_descriptor_queue.add_buffer(
            out_buffer,
            0,
            image.compute_unswizzle_buffer_size,
        );

        let descriptor_data = DescriptorData(compute_pass_descriptor_queue.update_data());
        let pass = self.base.recorded();
        let set = pass.commit();

        let gx = blocks_x.div_ceil(8);
        let gy = blocks_y.div_ceil(8);
        let gz = z_count.div_ceil(4);

        let bytes_per_block = 1u32 << pc.bytes_per_block_log2;
        let output_slice_size =
            u64::from(blocks_x) * u64::from(blocks_y) * u64::from(bytes_per_block);
        let barrier_size: vk::DeviceSize = output_slice_size * u64::from(z_count);

        let is_first_chunk = z_start == 0;

        let dst_image = image.handle();
        let aspect = image.aspect_mask();
        let image_width = image.info.size.width;
        let image_height = image.info.size.height;

        scheduler.record(move |cmdbuf| {
            if dst_image == vk::Image::null() || out_buffer == vk::Buffer::null() {
                return;
            }

            pass.update(set, descriptor_data);
            cmdbuf.bind_pipeline(COMPUTE, pass.pipeline);
            pass.bind_set(cmdbuf, set);
            pass.push(cmdbuf, &pc);
            cmdbuf.dispatch(gx, gy, gz);

            let first_level_and_layer = vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };

            // Single barrier for compute -> transfer (buffer ready, image transition)
            let buffer_barrier = buffer_memory_barrier(
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                out_buffer,
                0,
                barrier_size,
            );

            // Image layout transition
            let pre_barrier = image_memory_barrier(
                if is_first_chunk {
                    vk::AccessFlags::empty()
                } else {
                    vk::AccessFlags::TRANSFER_WRITE
                },
                vk::AccessFlags::TRANSFER_WRITE,
                if is_first_chunk {
                    vk::ImageLayout::UNDEFINED
                } else {
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL
                },
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                dst_image,
                first_level_and_layer,
            );

            // Single barrier handles both buffer and image
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[buffer_barrier],
                &[pre_barrier],
            );

            // Copy chunk to correct Z position in image
            let copy = vk::BufferImageCopy {
                buffer_offset: 0, // Read from start of staging buffer
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: aspect,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D { x: 0, y: 0, z: z_start as i32 }, // Write to correct Z
                image_extent: vk::Extent3D {
                    width: image_width,
                    height: image_height,
                    depth: z_count,
                },
            };
            cmdbuf.copy_buffer_to_image(
                out_buffer,
                dst_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );

            // Post-copy transition
            let post_barrier = image_memory_barrier(
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
                dst_image,
                first_level_and_layer,
            );

            cmdbuf.pipeline_barrier_image(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &post_barrier,
            );
        });
    }
}
