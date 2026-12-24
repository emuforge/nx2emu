//! `video_core/renderer_vulkan/vk_buffer_arena` (.h and .cpp) of Lichii, with `vertex_bind_tracker.h` in
//! [`vertex_bind_tracker`].
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! The arena is the one with `EDEN_NX2_BUFFER_ARENA=0`, as the scheduler has no recorder to join: each command runs at once,
//! and stamps are the scheduler's ticks. Left out with that is what queues commands and plays them, and what only the split
//! uses: `Submit`'s queue, `Play`, `PlayCollected`, `RebindVerticesIfNewCommandBuffer`, `PlayRecords`, `Collect`,
//! `CloseCollected`, `CheckRecord`, `SideScope`, `ImmediateScope` and the counts of them (vk_buffer_arena.h:102 to 185,
//! vk_buffer_arena.cpp:177 to 195 and 339 to 511). So `bound_in_epoch_mask` and `last_vertex_epoch`, which only
//! `RebindVerticesIfNewCommandBuffer` reads, are not kept either.

use std::sync::{Arc, OnceLock};

use ash::vk;

use self::vertex_bind_tracker::VertexBindTracker;
use crate::buffer_cache::command_arena::ArenaClock;
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::vulkan_common::vulkan_device::{Device, settings};
use crate::vulkan_common::vulkan_wrapper::{
    PIPELINE_STAGE_GRAPHICS_COMPUTE, PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER_HOST, log_info, log_warning,
};

/// `video_core/renderer_vulkan/vertex_bind_tracker.h`
pub mod vertex_bind_tracker {
    use nx2_gpu::engines::maxwell_3d::regs::VertexAttribute;

    /// The vertex buffers a draw's vertex input reads: the buffers of the generic attributes the
    /// vertex stage loads (`loads`, one bit per attribute) that aren't constant.
    #[must_use]
    pub fn vertex_buffers_read(
        attributes: &[VertexAttribute],
        mut loads: u32,
        max_bindings: u32,
    ) -> u32 {
        let mut reads = 0;
        while loads != 0 {
            let Some(attribute) = attributes.get(loads.trailing_zeros() as usize) else { break };
            if attribute.constant() == 0 && attribute.buffer() < max_bindings {
                reads |= 1 << attribute.buffer();
            }
            loads &= loads - 1;
        }
        reads
    }

    /// The vertex buffers bound in one command buffer, named by the scheduler tick it records in.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct VertexBindTracker {
        bound_tick: u64,
        bound_mask: u32,
    }

    impl VertexBindTracker {
        pub fn note(&mut self, tick: u64, first: u32, count: usize) {
            if tick != self.bound_tick {
                self.bound_tick = tick;
                self.bound_mask = 0;
            }
            let last = (first as usize + count).min(32) as u32;
            for binding in first..last {
                self.bound_mask |= 1 << binding;
            }
        }

        #[must_use]
        pub const fn bound(&self, tick: u64) -> u32 {
            if tick == self.bound_tick { self.bound_mask } else { 0 }
        }

        /// The buffers in `reads` with nothing bound in the command buffer of `tick`.
        #[must_use]
        pub const fn missing(&self, tick: u64, reads: u32) -> u32 {
            reads & !self.bound(tick)
        }
    }
}

const fn memory_barrier(
    src_access_mask: vk::AccessFlags,
    dst_access_mask: vk::AccessFlags,
) -> vk::MemoryBarrier<'static> {
    vk::MemoryBarrier {
        s_type: vk::StructureType::MEMORY_BARRIER,
        p_next: std::ptr::null(),
        src_access_mask,
        dst_access_mask,
        _marker: std::marker::PhantomData,
    }
}

const COPY_READ_BARRIER: vk::MemoryBarrier<'static> = memory_barrier(
    vk::AccessFlags::MEMORY_WRITE,
    vk::AccessFlags::from_raw(
        vk::AccessFlags::TRANSFER_READ.as_raw() | vk::AccessFlags::TRANSFER_WRITE.as_raw(),
    ),
);
const COPY_WRITE_BARRIER: vk::MemoryBarrier<'static> = memory_barrier(
    vk::AccessFlags::TRANSFER_WRITE,
    vk::AccessFlags::from_raw(
        vk::AccessFlags::MEMORY_READ.as_raw() | vk::AccessFlags::MEMORY_WRITE.as_raw(),
    ),
);
const POST_COPY_BARRIER: vk::MemoryBarrier<'static> = memory_barrier(
    vk::AccessFlags::TRANSFER_WRITE,
    vk::AccessFlags::from_raw(
        vk::AccessFlags::MEMORY_READ.as_raw()
            | vk::AccessFlags::MEMORY_WRITE.as_raw()
            | vk::AccessFlags::HOST_READ.as_raw(),
    ),
);

/// `VideoCommon::Nx2Perf::Verify()` (nx2_perf.h): `EDEN_NX2_PERF_VERIFY=1`, read once
fn verify() -> bool {
    static VERIFY: OnceLock<bool> = OnceLock::new();
    *VERIFY.get_or_init(|| {
        std::env::var("EDEN_NX2_PERF_VERIFY").is_ok_and(|value| value.starts_with('1'))
    })
}

#[expect(clippy::too_many_arguments, reason = "those of the C++ function")]
fn record_vertices_range(
    scheduler: &mut Scheduler,
    first: u32,
    extended: bool,
    pass_strides: bool,
    buffers: &[vk::Buffer],
    offsets: &[u64],
    sizes: &[u64],
    strides: &[u64],
) {
    let count = buffers.len();
    if count == 0 {
        return;
    }
    if count == 1 {
        let (buffer, offset) = (buffers[0], offsets[0]);
        if extended {
            let (size, stride) = (sizes[0], strides[0]);
            scheduler.record(move |cmdbuf| {
                let strides = [stride];
                cmdbuf.bind_vertex_buffers2_ext(
                    first,
                    1,
                    &[buffer],
                    &[offset],
                    &[size],
                    if pass_strides { &strides } else { &[] },
                );
            });
        } else {
            scheduler.record(move |cmdbuf| cmdbuf.bind_vertex_buffer(first, buffer, offset));
        }
        return;
    }
    if count <= 4 {
        let mut small_buffers = [vk::Buffer::null(); 4];
        let mut small_offsets = [0; 4];
        small_buffers[..count].copy_from_slice(buffers);
        small_offsets[..count].copy_from_slice(offsets);
        let count = count as u32;
        if extended {
            let mut small_sizes = [0; 4];
            let mut small_strides = [0; 4];
            small_sizes[..buffers.len()].copy_from_slice(sizes);
            small_strides[..buffers.len()].copy_from_slice(strides);
            scheduler.record(move |cmdbuf| {
                cmdbuf.bind_vertex_buffers2_ext(
                    first,
                    count,
                    &small_buffers,
                    &small_offsets,
                    &small_sizes,
                    if pass_strides { &small_strides } else { &[] },
                );
            });
        } else {
            scheduler.record(move |cmdbuf| {
                cmdbuf.bind_vertex_buffers(first, count, &small_buffers, &small_offsets);
            });
        }
        return;
    }
    let vec_buffers = buffers.to_vec();
    let vec_offsets = offsets.to_vec();
    if extended {
        let vec_sizes = sizes.to_vec();
        let vec_strides = strides.to_vec();
        scheduler.record(move |cmdbuf| {
            cmdbuf.bind_vertex_buffers2_ext(
                first,
                vec_buffers.len() as u32,
                &vec_buffers,
                &vec_offsets,
                &vec_sizes,
                if pass_strides { &vec_strides } else { &[] },
            );
        });
        return;
    }
    scheduler.record(move |cmdbuf| {
        cmdbuf.bind_vertex_buffers(first, vec_buffers.len() as u32, &vec_buffers, &vec_offsets);
    });
}

fn record_feedback(
    scheduler: &mut Scheduler,
    first: u32,
    buffers: Vec<vk::Buffer>,
    offsets: Vec<vk::DeviceSize>,
    sizes: Vec<vk::DeviceSize>,
) {
    scheduler.record(move |cmdbuf| {
        cmdbuf.bind_transform_feedback_buffers_ext(
            first,
            buffers.len() as u32,
            &buffers,
            &offsets,
            &sizes,
        );
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Barrier {
    PreCopy,
    PostCopy,
    HostRead,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyMode {
    Plain,
    Batched,
    UploadBuffer,
}

/// EDEN_NX2_VERTEX_BIND_CHECK: the vertex buffers a draw's vertex input reads. When it plays,
/// those not bound in the current command buffer are logged with the draw's pipeline.
#[derive(Clone, Copy, Debug, Default)]
pub struct VertexReads {
    pub pipeline: u64,
    pub vertex: u64,
    pub fragment: u64,
    pub reads: u32,
    pub enabled: u32,
    pub disabled: u32,
}

/// Per-slot vertex buffers bound last, keyed by scheduler recording epoch, to skip redundant binds in the same epoch.
#[derive(Clone, Copy, Debug, Default)]
struct BoundVertexState {
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    stride: vk::DeviceSize,
    epoch: u64,
    extended: bool,
    valid: bool,
}

/// Every Vulkan command the buffer cache runtime records goes through here.
/// Design after Fritchii's memory stage recorder and player (c351072099, 0225a76fbb).
pub struct BufferArena {
    /// vkCmdBindVertexBuffers2 is given strides only when graphics pipelines take them from it
    /// (VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE). With dynamic vertex input they have
    /// VK_DYNAMIC_STATE_VERTEX_INPUT_EXT instead and vkCmdSetVertexInputEXT sets the same strides:
    /// strides given here too are state the pipeline has static (VUID-vkCmdDraw-None-08608).
    pass_strides: bool,

    /// The index buffer bound last, at scheduler recording epoch bound_index_epoch (PR #161).
    bound_index_buffer: vk::Buffer,
    bound_index_offset: vk::DeviceSize,
    bound_index_type: vk::IndexType,
    bound_index_epoch: u64,
    bound_index_valid: bool,

    bound_vertices: [BoundVertexState; 32],

    /// EDEN_NX2_VERTEX_BIND_CHECK: the vertex buffers bound in the current command buffer, and
    /// what the check found.
    vertex_binds: VertexBindTracker,
    vertex_checks: u64,
    vertex_misses: u64,
    vertex_unbound: u64,
}

impl BufferArena {
    #[must_use]
    pub fn new(device: Arc<Device>, scheduler: &Scheduler) -> Self {
        assert!(!scheduler.buffer_arena_enabled());
        Self {
            // As the pipeline cache's has_dynamic_vertex_input, which pipelines' keys must match.
            pass_strides: !(device.is_ext_vertex_input_dynamic_state_supported()
                && settings::VERTEX_INPUT_DYNAMIC_STATE),
            bound_index_buffer: vk::Buffer::null(),
            bound_index_offset: 0,
            bound_index_type: vk::IndexType::UINT32,
            bound_index_epoch: 0,
            bound_index_valid: false,
            bound_vertices: [BoundVertexState::default(); 32],
            vertex_binds: VertexBindTracker::default(),
            vertex_checks: 0,
            vertex_misses: 0,
            vertex_unbound: 0,
        }
    }

    pub fn outside_render_pass(
        &mut self,
        scheduler: &mut Scheduler,
        _state_tracker: &mut StateTracker,
    ) {
        scheduler.request_outside_render_pass_operation_context();
    }

    pub fn copy(
        &mut self,
        scheduler: &mut Scheduler,
        src: vk::Buffer,
        dst: vk::Buffer,
        copies: &[vk::BufferCopy],
        mode: CopyMode,
        barrier: bool,
    ) {
        if mode == CopyMode::Batched {
            scheduler.record_upload(src, dst, copies);
            return;
        }
        if mode == CopyMode::UploadBuffer {
            if !scheduler.is_render_pass_active() {
                scheduler.record_upload(src, dst, copies);
                return;
            }
            let copies = copies.to_vec();
            scheduler.record_upload_buffer(move |upload_cmdbuf| {
                upload_cmdbuf.copy_buffer(src, dst, &copies);
            });
            return;
        }
        scheduler.record_with_array(copies, move |cmdbuf, copies| {
            if barrier {
                cmdbuf.pipeline_barrier_memory(
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &COPY_READ_BARRIER,
                );
            }
            cmdbuf.copy_buffer(src, dst, copies);
            if barrier {
                // Later transfers too: a reordered upload of the same bytes in a later
                // submission has no barrier of its own before it.
                cmdbuf.pipeline_barrier_memory(
                    vk::PipelineStageFlags::TRANSFER,
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                    vk::DependencyFlags::empty(),
                    &COPY_WRITE_BARRIER,
                );
            }
        });
    }

    pub fn copy_barrier(&mut self, scheduler: &mut Scheduler, barrier: Barrier) {
        match barrier {
            Barrier::PreCopy => scheduler.record(|cmdbuf| {
                cmdbuf.pipeline_barrier_memory(
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &COPY_READ_BARRIER,
                );
            }),
            Barrier::PostCopy => scheduler.record(|cmdbuf| {
                // Copies bracketed explicitly need the same ordering as copy_buffer(barrier = true),
                // and host reads as well, as the query cache's value syncs had (Barriers).
                cmdbuf.pipeline_barrier_memory(
                    vk::PipelineStageFlags::TRANSFER,
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER_HOST,
                    vk::DependencyFlags::empty(),
                    &POST_COPY_BARRIER,
                );
            }),
            Barrier::HostRead => scheduler.record(|cmdbuf| {
                cmdbuf.pipeline_barrier_memory(
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &memory_barrier(vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::HOST_READ),
                );
            }),
        }
    }

    pub fn clear(
        &mut self,
        scheduler: &mut Scheduler,
        buffer: vk::Buffer,
        offset: u32,
        size: usize,
        value: u32,
    ) {
        scheduler.record(move |cmdbuf| {
            cmdbuf.pipeline_barrier_memory(
                PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &COPY_READ_BARRIER,
            );
            cmdbuf.fill_buffer(buffer, u64::from(offset), size as u64, value);
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::TRANSFER,
                PIPELINE_STAGE_GRAPHICS_COMPUTE,
                vk::DependencyFlags::empty(),
                &COPY_WRITE_BARRIER,
            );
        });
    }

    /// Zeroes [offset, +size) and makes it visible to dst_access.
    pub fn fill(
        &mut self,
        scheduler: &mut Scheduler,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
        dst_access: vk::AccessFlags,
    ) {
        scheduler.record(move |cmdbuf| {
            cmdbuf.fill_buffer(buffer, offset, size, 0);
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &memory_barrier(vk::AccessFlags::TRANSFER_WRITE, dst_access),
            );
        });
    }

    /// Copies a quad index table from staging and makes it visible to index reads.
    #[track_caller]
    pub fn index_table(
        &mut self,
        scheduler: &mut Scheduler,
        src: vk::Buffer,
        src_offset: vk::DeviceSize,
        dst: vk::Buffer,
        size: vk::DeviceSize,
    ) {
        Scheduler::count_copy(1);
        scheduler.record(move |cmdbuf| {
            let copy = vk::BufferCopy { src_offset, dst_offset: 0, size };
            let write_barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::INDEX_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(dst)
                .offset(0)
                .size(size);
            cmdbuf.copy_buffer(src, dst, &[copy]);
            cmdbuf.pipeline_barrier_buffer(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::VERTEX_INPUT,
                vk::DependencyFlags::empty(),
                &write_barrier,
            );
        });
    }

    /// tracked: skipped while the same buffer is still bound in the command buffer.
    pub fn bind_index(
        &mut self,
        scheduler: &mut Scheduler,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        index_type: vk::IndexType,
        tracked: bool,
    ) {
        if !tracked {
            self.bound_index_valid = false;
        } else if !verify() {
            // The same index buffer is still bound in this command buffer (PR #161): skip the rebind.
            let epoch = scheduler.recording_epoch();
            if self.bound_index_valid
                && buffer == self.bound_index_buffer
                && offset == self.bound_index_offset
                && index_type == self.bound_index_type
                && epoch == self.bound_index_epoch
            {
                return;
            }
            self.bound_index_valid = true;
            self.bound_index_buffer = buffer;
            self.bound_index_offset = offset;
            self.bound_index_type = index_type;
            self.bound_index_epoch = epoch;
        }
        scheduler.record(move |cmdbuf| cmdbuf.bind_index_buffer(buffer, offset, index_type));
    }

    #[expect(clippy::too_many_arguments, reason = "those of the C++ function")]
    pub fn bind_vertex(
        &mut self,
        scheduler: &mut Scheduler,
        index: u32,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
        stride: vk::DeviceSize,
        extended: bool,
    ) {
        self.note_vertices_bound(scheduler, index, 1);
        let epoch = scheduler.recording_epoch();
        let (vk_offset, vk_size) =
            if buffer == vk::Buffer::null() { (0, vk::WHOLE_SIZE) } else { (offset, size) };
        if let Some(cur) = self.bound_vertices.get_mut(index as usize) {
            if !verify()
                && cur.valid
                && cur.epoch == epoch
                && cur.extended == extended
                && cur.buffer == buffer
                && cur.offset == vk_offset
                && (!extended || (cur.size == vk_size && cur.stride == stride))
            {
                return;
            }
            *cur = BoundVertexState {
                buffer,
                offset: vk_offset,
                size: if extended { vk_size } else { 0 },
                stride: if extended { stride } else { 0 },
                epoch,
                extended,
                valid: true,
            };
        }
        if extended {
            let pass = self.pass_strides;
            scheduler.record(move |cmdbuf| {
                let strides = [stride];
                cmdbuf.bind_vertex_buffers2_ext(
                    index,
                    1,
                    &[buffer],
                    &[vk_offset],
                    &[vk_size],
                    if pass { &strides } else { &[] },
                );
            });
            return;
        }
        scheduler.record(move |cmdbuf| cmdbuf.bind_vertex_buffer(index, buffer, vk_offset));
    }

    /// The other arrays can be longer than `buffers`, as in C++.
    #[expect(clippy::too_many_arguments, reason = "those of the C++ function")]
    pub fn bind_vertices(
        &mut self,
        scheduler: &mut Scheduler,
        first: u32,
        buffers: &[vk::Buffer],
        offsets: &[u64],
        sizes: &[u64],
        strides: &[u64],
        extended: bool,
    ) {
        let count = buffers.len();
        if count == 0 {
            return;
        }
        self.note_vertices_bound(scheduler, first, count);
        let mut begin = 0;
        let mut end = count;
        let slot = first as usize;
        if !verify() && slot + count <= self.bound_vertices.len() {
            let epoch = scheduler.recording_epoch();
            let bound = &mut self.bound_vertices[slot..slot + count];
            let matches = |bound: &[BoundVertexState], i: usize| {
                let cur = &bound[i];
                if !cur.valid
                    || cur.epoch != epoch
                    || cur.extended != extended
                    || cur.buffer != buffers[i]
                    || cur.offset != offsets[i]
                {
                    return false;
                }
                !extended || (cur.size == sizes[i] && cur.stride == strides[i])
            };
            while begin < end && matches(bound, begin) {
                begin += 1;
            }
            while end > begin && matches(bound, end - 1) {
                end -= 1;
            }
            if begin == end {
                return;
            }
            for i in begin..end {
                bound[i] = BoundVertexState {
                    buffer: buffers[i],
                    offset: offsets[i],
                    size: if extended { sizes[i] } else { 0 },
                    stride: if extended { strides[i] } else { 0 },
                    epoch,
                    extended,
                    valid: true,
                };
            }
        }
        record_vertices_range(
            scheduler,
            first + begin as u32,
            extended,
            self.pass_strides,
            &buffers[begin..end],
            &offsets[begin..end],
            if extended { &sizes[begin..end] } else { &[] },
            if extended { &strides[begin..end] } else { &[] },
        );
    }

    pub fn bind_transform_feedback(
        &mut self,
        scheduler: &mut Scheduler,
        first: u32,
        buffers: &[vk::Buffer],
        offsets: &[u64],
        sizes: &[u64],
    ) {
        record_feedback(
            scheduler,
            first,
            buffers.to_vec(),
            offsets[..buffers.len()].to_vec(),
            sizes[..buffers.len()].to_vec(),
        );
    }

    #[must_use]
    pub fn checks_vertex_reads() -> bool {
        static CHECKS: OnceLock<bool> = OnceLock::new();
        *CHECKS.get_or_init(|| {
            std::env::var("EDEN_NX2_VERTEX_BIND_CHECK")
                .is_ok_and(|value| !value.is_empty() && !value.starts_with('0'))
        })
    }

    pub fn check_vertex_reads(&mut self, scheduler: &Scheduler, reads: &VertexReads) {
        self.vertex_checks += 1;
        let tick = scheduler.current_tick();
        let bound = self.vertex_binds.bound(tick);
        let missing = self.vertex_binds.missing(tick, reads.reads);
        if missing == 0 {
            return;
        }
        self.vertex_misses += 1;
        self.vertex_unbound += u64::from(bound == 0);
        if self.vertex_misses > 32 && !self.vertex_misses.is_power_of_two() {
            return;
        }
        // AMD PAL reads a command buffer's unset vertex buffer table through its unbound descriptor
        // SRD, which faults at 0xbeefdeadb000.
        log_warning!(
            "Vertex bind check: pipeline {:016x} (vs {:016x}, fs {:016x}) reads vertex buffers {:#x}, {:#x} not bound in the command buffer of tick {} ({}): {:#x} disabled streams, {:#x} enabled streams without memory, {:#x} enabled streams not rebound; {} of {} checked draws so far",
            reads.pipeline,
            reads.vertex,
            reads.fragment,
            reads.reads,
            missing,
            tick,
            if bound == 0 { "none bound in it".to_owned() } else { format!("bound {bound:#x}") },
            missing & reads.disabled,
            missing & !reads.disabled & !reads.enabled,
            missing & reads.enabled,
            self.vertex_misses,
            self.vertex_checks
        );
    }

    fn note_vertices_bound(&mut self, scheduler: &Scheduler, first: u32, count: usize) {
        if Self::checks_vertex_reads() {
            self.vertex_binds.note(scheduler.current_tick(), first, count);
        }
    }

    /// The stamp of what is recorded now (buffer usage, the buffer staging pool).
    #[must_use]
    pub fn now(&self, scheduler: &Scheduler) -> u64 {
        scheduler.current_tick()
    }

    #[must_use]
    pub fn is_free(&self, scheduler: &Scheduler, stamp: u64) -> bool {
        scheduler.is_free(stamp)
    }

    /// Returns cached mapped cursor when fresh, or `!0` to force a slow check/refresh.
    #[must_use]
    pub const fn mapped_fast(&self, _now: u64) -> u64 {
        !0
    }

    /// Returns cached GPU completed tick (valid after `mapped_fast != !0`): 0, as nothing is cached here.
    #[must_use]
    pub const fn gpu_tick_fast(&self) -> u64 {
        0
    }

    /// Conservative fast check for buffer usage tracking on the buffer cache's owner.
    #[must_use]
    pub fn is_free_fast(&self, scheduler: &Scheduler, stamp: u64, _now: u64) -> bool {
        scheduler.is_free(stamp)
    }

    /// The tick a stamp went in, or a later one; none while it is not mapped.
    #[must_use]
    pub const fn tick_of(&self, _scheduler: &Scheduler, stamp: u64) -> Option<u64> {
        Some(stamp)
    }

    /// With the arena on, the buffer staging pool's clock; none otherwise.
    #[must_use]
    pub const fn clock(&self) -> Option<&Arc<ArenaClock>> {
        None
    }

    /// Once a frame: frees the stamp of commands that ran without the arena. Without one there is nothing to do.
    pub const fn tick_frame(&mut self) {}
}

impl Drop for BufferArena {
    fn drop(&mut self) {
        if Self::checks_vertex_reads() {
            log_info!(
                "Vertex bind check: {} draws checked, {} draws read vertex buffers not bound in their command buffer, {} of those draws with no vertex buffer bound in it",
                self.vertex_checks,
                self.vertex_misses,
                self.vertex_unbound
            );
        }
    }
}
