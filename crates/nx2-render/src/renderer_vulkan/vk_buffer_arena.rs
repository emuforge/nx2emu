//! `video_core/renderer_vulkan/vk_buffer_arena` (.h and.cpp) (upstream reference), with `vertex_bind_tracker.h` in
//! [`vertex_bind_tracker`].
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! In C++ `pending` is the arena whose commands wait, and the scheduler's entry points reach it through that pointer. Here
//! what they need is an [`ArenaPlayer`], which the scheduler owns: [`BufferArena::new`] gives it to the scheduler, and
//! `Scheduler::join_recorders` plays its queue. [`BufferArena`] has the rest, and shares the clock with it.
//!
//! The queue works without the split: `GpuSplit::OwnsScheduler()` is true for the one graphics thread (gpu_split.h:228), so
//! no record runs at once with the arena on, and `direct_records` is left out. NX2EMU_BUFFER_ARENA=0 or
//! NX2EMU_RENDER_FOLLOWER=0 turns it off: each command runs at once then, and stamps are the scheduler's ticks.
//!
//! Left out is what only the split's back thread (gpu_split.cpp:2308) reaches:
//! - `Collect`, `Collecting`, `CloseCollected`, `PlayCollected`, `RebindVerticesIfNewCommandBuffer` with its
//!   `bound_in_epoch_mask` and `last_vertex_epoch`, and `NoteStamp`'s counts (vk_buffer_arena.h:110 to 136 and 337 to 348,
//!   vk_buffer_arena.cpp:353 to 417). A `Collect` is made for a packet that the back posts, and each of those needs
//!   `on_back_thread`: gpu_split.h:460, 551, 579 and 1026.
//! - `SideScope`, `ImmediateScope` and `CheckRecord` (vk_buffer_arena.h:148 to 185, vk_buffer_arena.cpp:478 to 494): they
//!   count records for `check_owner`, which only the start of the split sets (gpu_split.cpp:204).

use std::cell::Cell;
use std::panic::Location;
use std::sync::{Arc, OnceLock};

use ash::vk;

use self::vertex_bind_tracker::VertexBindTracker;
use crate::buffer_cache::command_arena::{ArenaClock, CommandArena, Record};
use crate::renderer_vulkan::vk_master_semaphore::MasterSemaphore;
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

/// `VideoCommon::Nx2Perf::Verify()` (nx2_perf.h): `NX2EMU_PERF_VERIFY=1`, read once
fn verify() -> bool {
    static VERIFY: OnceLock<bool> = OnceLock::new();
    *VERIFY.get_or_init(|| {
        std::env::var("NX2EMU_PERF_VERIFY").is_ok_and(|value| value.starts_with('1'))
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

/// NX2EMU_VERTEX_BIND_CHECK: the vertex buffers a draw's vertex input reads. When it plays,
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

#[derive(Clone, Copy, Debug)]
#[repr(u16)]
enum Op {
    OutsideRenderPass,
    Copy,
    CopyBarrier,
    Clear,
    Fill,
    IndexTable,
    BindIndex,
    BindVertex,
    BindVertices,
    BindTransformFeedback,
    CheckVertexReads,
}

impl Op {
    /// In the order of their numbers
    const ALL: [Self; 11] = [
        Self::OutsideRenderPass,
        Self::Copy,
        Self::CopyBarrier,
        Self::Clear,
        Self::Fill,
        Self::IndexTable,
        Self::BindIndex,
        Self::BindVertex,
        Self::BindVertices,
        Self::BindTransformFeedback,
        Self::CheckVertexReads,
    ];
}

/// What a record holds. `exec` is the C++ `Exec` for it.
trait Body: Copy + 'static {
    const OP: Op;
    /// Of the array behind the body; `u8` where there is none
    type Element: Copy + 'static;

    fn exec(self, player: &mut ArenaPlayer, scheduler: &mut Scheduler, array: &[Self::Element]);
}

#[derive(Clone, Copy)]
struct OutsideBody {
    location: &'static Location<'static>,
}
#[derive(Clone, Copy)]
struct CopyBody {
    src: vk::Buffer,
    dst: vk::Buffer,
    mode: CopyMode,
    barrier: bool,
}
#[derive(Clone, Copy)]
struct BarrierBody {
    barrier: Barrier,
}
#[derive(Clone, Copy)]
struct ClearBody {
    buffer: vk::Buffer,
    size: u64,
    offset: u32,
    value: u32,
}
#[derive(Clone, Copy)]
struct FillBody {
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    dst_access: vk::AccessFlags,
}
#[derive(Clone, Copy)]
struct IndexTableBody {
    src: vk::Buffer,
    dst: vk::Buffer,
    src_offset: vk::DeviceSize,
    size: vk::DeviceSize,
}
#[derive(Clone, Copy)]
struct BindIndexBody {
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    index_type: vk::IndexType,
    tracked: bool,
}
#[derive(Clone, Copy)]
struct BindVertexBody {
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    stride: vk::DeviceSize,
    index: u32,
    extended: bool,
}
#[derive(Clone, Copy, Default)]
struct VertexBinding {
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    stride: vk::DeviceSize,
}
#[derive(Clone, Copy)]
struct BindVerticesBody {
    first: u32,
    extended: bool,
}
#[derive(Clone, Copy)]
struct BindFeedbackBody {
    first: u32,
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

/// The part of the C++ `BufferArena` that plays commands. The scheduler has it, see the top of this file.
pub(super) struct ArenaPlayer {
    enabled: bool,
    /// vkCmdBindVertexBuffers2 is given strides only when graphics pipelines take them from it
    /// (VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE). With dynamic vertex input they have
    /// VK_DYNAMIC_STATE_VERTEX_INPUT_EXT instead and vkCmdSetVertexInputEXT sets the same strides:
    /// strides given here too are state the pipeline has static (VUID-vkCmdDraw-None-08608).
    pass_strides: bool,
    queued: CommandArena,
    play: CommandArena,
    clock: Arc<ArenaClock>,

    /// The index buffer bound last, at scheduler recording epoch bound_index_epoch (PR #161).
    bound_index_buffer: vk::Buffer,
    bound_index_offset: vk::DeviceSize,
    bound_index_type: vk::IndexType,
    bound_index_epoch: u64,
    bound_index_valid: bool,

    bound_vertices: [BoundVertexState; NUM_VERTEX_BUFFERS],
    last_vertex_epoch: u64,
    bound_in_epoch_mask: u32,

    /// NX2EMU_VERTEX_BIND_CHECK: the vertex buffers bound in the current command buffer, and
    /// what the check found.
    vertex_binds: VertexBindTracker,
    vertex_checks: u64,
    vertex_misses: u64,
    vertex_unbound: u64,

    plays: u64,
    played_records: u64,
}

const NUM_VERTEX_BUFFERS: usize = 32;

impl ArenaPlayer {
    /// Calls `f` with the scheduler's player, which the scheduler does not have meanwhile.
    fn with(scheduler: &mut Scheduler, f: impl FnOnce(&mut Self, &mut Scheduler)) {
        let mut player = scheduler.arena_player.take().expect("the buffer arena's player");
        f(&mut player, scheduler);
        scheduler.arena_player = Some(player);
    }

    /// `Play` through `PlayPending`: plays the queued commands. The scheduler's entry points call it while `arena_pending`.
    pub(super) fn play_pending(scheduler: &mut Scheduler) {
        // First, as the commands come to these entry points too.
        scheduler.arena_pending = false;
        Self::with(scheduler, |player, scheduler| {
            if player.queued.empty() {
                return;
            }
            let mut play = std::mem::take(&mut player.play);
            play.swap(&mut player.queued);
            player.clock.map(scheduler.current_tick());
            player.play_records(scheduler, &play);
            play.clear();
            player.play = play;
        });
    }

    /// `PlayCollected` (`vk_buffer_arena.cpp:353-366`): plays an unlent packet's collected buffer
    /// commands on `GPURender`, maps its arena stamp to the current Vulkan tick, and rebinds any
    /// vertex buffers missing from a newly started command buffer epoch.
    pub(super) fn play_collected(
        scheduler: &mut Scheduler,
        commands: &CommandArena,
        stamp: u64,
        ensure_vertex_mask: u32,
    ) {
        Self::with(scheduler, |player, scheduler| {
            player.clock.map_stamp(stamp, scheduler.current_tick());
            if !commands.empty() {
                player.play_records(scheduler, commands);
            }
            if ensure_vertex_mask != 0 {
                player.rebind_vertices_if_new_command_buffer(scheduler, ensure_vertex_mask);
            }
        });
    }

    /// Extends `stamp`'s mapped tick when a render-target flush moved the draw to a later tick.
    pub(super) fn extend_collected_stamp(scheduler: &mut Scheduler, stamp: u64) {
        Self::with(scheduler, |player, scheduler| {
            player.clock.extend_latest_stamp(stamp, scheduler.current_tick());
        });
    }

    /// Rebinds vertex buffers and (if indexed) the last index buffer when a new command buffer
    /// recording epoch began between `play_collected` and `configure_draw`.
    pub(super) fn rebind_geometry_if_new_command_buffer(
        scheduler: &mut Scheduler,
        ensure_vertex_mask: u32,
        is_indexed: bool,
    ) {
        Self::with(scheduler, |player, scheduler| {
            if ensure_vertex_mask != 0 {
                player.rebind_vertices_if_new_command_buffer(scheduler, ensure_vertex_mask);
            }
            if is_indexed && player.bound_index_valid {
                let epoch = scheduler.recording_epoch();
                if player.bound_index_epoch != epoch {
                    let buffer = player.bound_index_buffer;
                    let offset = player.bound_index_offset;
                    let index_type = player.bound_index_type;
                    player.bound_index_epoch = epoch;
                    scheduler.record(move |cmdbuf| {
                        cmdbuf.bind_index_buffer(buffer, offset, index_type);
                    });
                }
            }
        });
    }

    /// `RebindVerticesIfNewCommandBuffer` (`vk_buffer_arena.cpp:368-417`).
    fn rebind_vertices_if_new_command_buffer(
        &mut self,
        scheduler: &mut Scheduler,
        enabled_mask: u32,
    ) {
        let epoch = scheduler.recording_epoch();
        if epoch != self.last_vertex_epoch {
            self.last_vertex_epoch = epoch;
            self.bound_in_epoch_mask = 0;
        }
        let mut missing = enabled_mask & !self.bound_in_epoch_mask;
        if missing == 0 {
            return;
        }
        let mut buffers = [vk::Buffer::null(); NUM_VERTEX_BUFFERS];
        let mut offsets = [0u64; NUM_VERTEX_BUFFERS];
        let mut sizes = [0u64; NUM_VERTEX_BUFFERS];
        let mut strides = [0u64; NUM_VERTEX_BUFFERS];
        let mut run_len = 0usize;
        let mut run_first = 0u32;
        let mut run_extended = false;
        let flush_run = |player: &mut Self,
                         scheduler: &mut Scheduler,
                         run_first: u32,
                         run_extended: bool,
                         run_len: &mut usize,
                         buffers: &[vk::Buffer; NUM_VERTEX_BUFFERS],
                         offsets: &[u64; NUM_VERTEX_BUFFERS],
                         sizes: &[u64; NUM_VERTEX_BUFFERS],
                         strides: &[u64; NUM_VERTEX_BUFFERS]| {
            let len = *run_len;
            if len == 0 {
                return;
            }
            player.note_vertices_bound(scheduler, run_first, len);
            record_vertices_range(
                scheduler,
                run_first,
                run_extended,
                player.pass_strides,
                &buffers[..len],
                &offsets[..len],
                if run_extended { &sizes[..len] } else { &[] },
                if run_extended { &strides[..len] } else { &[] },
            );
            *run_len = 0;
        };
        while missing != 0 {
            let slot = missing.trailing_zeros();
            missing &= missing - 1;
            let idx = slot as usize;
            if idx >= self.bound_vertices.len() || !self.bound_vertices[idx].valid {
                flush_run(
                    self,
                    scheduler,
                    run_first,
                    run_extended,
                    &mut run_len,
                    &buffers,
                    &offsets,
                    &sizes,
                    &strides,
                );
                continue;
            }
            let b = self.bound_vertices[idx];
            if run_len != 0
                && (slot != run_first + run_len as u32 || b.extended != run_extended)
            {
                flush_run(
                    self,
                    scheduler,
                    run_first,
                    run_extended,
                    &mut run_len,
                    &buffers,
                    &offsets,
                    &sizes,
                    &strides,
                );
            }
            if run_len == 0 {
                run_first = slot;
                run_extended = b.extended;
            }
            buffers[run_len] = b.buffer;
            offsets[run_len] = b.offset;
            sizes[run_len] = b.size;
            strides[run_len] = b.stride;
            run_len += 1;
            self.bound_vertices[idx].epoch = epoch;
            self.bound_in_epoch_mask |= 1u32 << slot;
        }
        flush_run(
            self,
            scheduler,
            run_first,
            run_extended,
            &mut run_len,
            &buffers,
            &offsets,
            &sizes,
            &strides,
        );
    }

    fn play_records(&mut self, scheduler: &mut Scheduler, commands: &CommandArena) {
        self.plays += 1;
        self.played_records += commands.records() as u64;
        commands.for_each(|kind, record| match Op::ALL[kind as usize] {
            Op::OutsideRenderPass => self.play_record::<OutsideBody>(scheduler, record),
            Op::Copy => self.play_record::<CopyBody>(scheduler, record),
            Op::CopyBarrier => self.play_record::<BarrierBody>(scheduler, record),
            Op::Clear => self.play_record::<ClearBody>(scheduler, record),
            Op::Fill => self.play_record::<FillBody>(scheduler, record),
            Op::IndexTable => self.play_record::<IndexTableBody>(scheduler, record),
            Op::BindIndex => self.play_record::<BindIndexBody>(scheduler, record),
            Op::BindVertex => self.play_record::<BindVertexBody>(scheduler, record),
            Op::BindVertices => self.play_record::<BindVerticesBody>(scheduler, record),
            Op::BindTransformFeedback => self.play_record::<BindFeedbackBody>(scheduler, record),
            Op::CheckVertexReads => self.play_record::<VertexReads>(scheduler, record),
        });
    }

    fn play_record<B: Body>(&mut self, scheduler: &mut Scheduler, record: Record<'_>) {
        record.body::<B>().exec(self, scheduler, record.array::<B, B::Element>());
    }

    /// `BindVertices` without the arena. The other arrays can be longer than `buffers`.
    #[expect(clippy::too_many_arguments, reason = "those of the C++ function")]
    fn bind_vertices_now(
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
            if epoch != self.last_vertex_epoch {
                self.last_vertex_epoch = epoch;
                self.bound_in_epoch_mask = 0;
            }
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
                if slot + begin < NUM_VERTEX_BUFFERS {
                    self.bound_in_epoch_mask |= 1u32 << (slot + begin);
                }
                begin += 1;
            }
            while end > begin && matches(bound, end - 1) {
                if slot + end - 1 < NUM_VERTEX_BUFFERS {
                    self.bound_in_epoch_mask |= 1u32 << (slot + end - 1);
                }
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
                if slot + i < NUM_VERTEX_BUFFERS {
                    self.bound_in_epoch_mask |= 1u32 << (slot + i);
                }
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

    fn note_vertices_bound(&mut self, scheduler: &Scheduler, first: u32, count: usize) {
        if BufferArena::checks_vertex_reads() {
            self.vertex_binds.note(scheduler.current_tick(), first, count);
        }
    }
}

impl Drop for ArenaPlayer {
    fn drop(&mut self) {
        if BufferArena::checks_vertex_reads() {
            log_info!(
                "Vertex bind check: {} draws checked, {} draws read vertex buffers not bound in their command buffer, {} of those draws with no vertex buffer bound in it",
                self.vertex_checks,
                self.vertex_misses,
                self.vertex_unbound
            );
        }
        if !self.enabled {
            return;
        }
        log_info!("Buffer arena: {} records in {} plays", self.played_records, self.plays);
        if self.clock.out_of_order_maps() != 0 {
            log_info!(
                "Buffer arena clock: must be 0: {} batches mapped out of order",
                self.clock.out_of_order_maps()
            );
        }
    }
}

impl Body for OutsideBody {
    const OP: Op = Op::OutsideRenderPass;
    type Element = u8;

    fn exec(self, _: &mut ArenaPlayer, scheduler: &mut Scheduler, _: &[u8]) {
        scheduler.request_outside_render_pass_operation_context_at(self.location);
    }
}

impl Body for CopyBody {
    const OP: Op = Op::Copy;
    type Element = vk::BufferCopy;

    fn exec(self, _: &mut ArenaPlayer, scheduler: &mut Scheduler, copies: &[vk::BufferCopy]) {
        let Self { src, dst, mode, barrier } = self;
        if mode == CopyMode::Batched {
            scheduler.record_upload(src, dst, copies);
            return;
        }
        if mode == CopyMode::UploadBuffer {
            if !scheduler.is_render_pass_active() {
                scheduler.record_upload(src, dst, copies);
                return;
            }
            if copies.len() <= 4 {
                let len = copies.len();
                let mut inline = [vk::BufferCopy::default(); 4];
                inline[..len].copy_from_slice(copies);
                scheduler.record_upload_buffer(move |upload_cmdbuf| {
                    upload_cmdbuf.copy_buffer(src, dst, &inline[..len]);
                });
            } else {
                let copies = copies.to_vec();
                scheduler.record_upload_buffer(move |upload_cmdbuf| {
                    upload_cmdbuf.copy_buffer(src, dst, &copies);
                });
            }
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
}

impl Body for BarrierBody {
    const OP: Op = Op::CopyBarrier;
    type Element = u8;

    fn exec(self, _: &mut ArenaPlayer, scheduler: &mut Scheduler, _: &[u8]) {
        match self.barrier {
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
}

impl Body for ClearBody {
    const OP: Op = Op::Clear;
    type Element = u8;

    fn exec(self, _: &mut ArenaPlayer, scheduler: &mut Scheduler, _: &[u8]) {
        let Self { buffer, size, offset, value } = self;
        scheduler.record(move |cmdbuf| {
            cmdbuf.pipeline_barrier_memory(
                PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &COPY_READ_BARRIER,
            );
            cmdbuf.fill_buffer(buffer, u64::from(offset), size, value);
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::TRANSFER,
                PIPELINE_STAGE_GRAPHICS_COMPUTE,
                vk::DependencyFlags::empty(),
                &COPY_WRITE_BARRIER,
            );
        });
    }
}

impl Body for FillBody {
    const OP: Op = Op::Fill;
    type Element = u8;

    fn exec(self, _: &mut ArenaPlayer, scheduler: &mut Scheduler, _: &[u8]) {
        let Self { buffer, offset, size, dst_access } = self;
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
}

impl Body for IndexTableBody {
    const OP: Op = Op::IndexTable;
    type Element = u8;

    fn exec(self, _: &mut ArenaPlayer, scheduler: &mut Scheduler, _: &[u8]) {
        let Self { src, dst, src_offset, size } = self;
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
}

impl Body for BindIndexBody {
    const OP: Op = Op::BindIndex;
    type Element = u8;

    fn exec(self, player: &mut ArenaPlayer, scheduler: &mut Scheduler, _: &[u8]) {
        let Self { buffer, offset, index_type, tracked } = self;
        if !tracked {
            player.bound_index_valid = false;
        } else if !verify() {
            // The same index buffer is still bound in this command buffer (PR #161): skip the rebind.
            let epoch = scheduler.recording_epoch();
            if player.bound_index_valid
                && buffer == player.bound_index_buffer
                && offset == player.bound_index_offset
                && index_type == player.bound_index_type
                && epoch == player.bound_index_epoch
            {
                return;
            }
            player.bound_index_valid = true;
            player.bound_index_buffer = buffer;
            player.bound_index_offset = offset;
            player.bound_index_type = index_type;
            player.bound_index_epoch = epoch;
        }
        scheduler.record(move |cmdbuf| cmdbuf.bind_index_buffer(buffer, offset, index_type));
    }
}

impl Body for BindVertexBody {
    const OP: Op = Op::BindVertex;
    type Element = u8;

    fn exec(self, player: &mut ArenaPlayer, scheduler: &mut Scheduler, _: &[u8]) {
        let Self { buffer, offset, size, stride, index, extended } = self;
        player.note_vertices_bound(scheduler, index, 1);
        let epoch = scheduler.recording_epoch();
        let (vk_offset, vk_size) =
            if buffer == vk::Buffer::null() { (0, vk::WHOLE_SIZE) } else { (offset, size) };
        if let Some(cur) = player.bound_vertices.get_mut(index as usize) {
            if !verify()
                && cur.valid
                && cur.epoch == epoch
                && cur.extended == extended
                && cur.buffer == buffer
                && cur.offset == vk_offset
                && (!extended || (cur.size == vk_size && cur.stride == stride))
            {
                if epoch == player.last_vertex_epoch && (index as usize) < NUM_VERTEX_BUFFERS {
                    player.bound_in_epoch_mask |= 1u32 << index;
                }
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
            if epoch != player.last_vertex_epoch {
                player.last_vertex_epoch = epoch;
                player.bound_in_epoch_mask = 0;
            }
            if (index as usize) < NUM_VERTEX_BUFFERS {
                player.bound_in_epoch_mask |= 1u32 << index;
            }
        }
        if extended {
            let pass = player.pass_strides;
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
}

impl Body for BindVerticesBody {
    const OP: Op = Op::BindVertices;
    type Element = VertexBinding;

    fn exec(self, player: &mut ArenaPlayer, scheduler: &mut Scheduler, bindings: &[VertexBinding]) {
        let Self { first, extended } = self;
        let count = bindings.len();
        if count == 0 {
            return;
        }
        player.note_vertices_bound(scheduler, first, count);
        let epoch = scheduler.recording_epoch();
        let mut begin = 0;
        let mut end = count;
        let slot = first as usize;
        if slot + count <= player.bound_vertices.len() {
            let bound = &mut player.bound_vertices[slot..slot + count];
            if !verify() {
                let matches = |bound: &[BoundVertexState], i: usize| {
                    let (b, cur) = (&bindings[i], &bound[i]);
                    if !cur.valid
                        || cur.epoch != epoch
                        || cur.extended != extended
                        || cur.buffer != b.buffer
                        || cur.offset != b.offset
                    {
                        return false;
                    }
                    !extended || (cur.size == b.size && cur.stride == b.stride)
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
            }
            for i in begin..end {
                let b = &bindings[i];
                bound[i] = BoundVertexState {
                    buffer: b.buffer,
                    offset: b.offset,
                    size: if extended { b.size } else { 0 },
                    stride: if extended { b.stride } else { 0 },
                    epoch,
                    extended,
                    valid: true,
                };
            }
            if epoch != player.last_vertex_epoch {
                player.last_vertex_epoch = epoch;
                player.bound_in_epoch_mask = 0;
            }
            for i in 0..count {
                let b_idx = slot + i;
                if b_idx < NUM_VERTEX_BUFFERS {
                    player.bound_in_epoch_mask |= 1u32 << b_idx;
                }
            }
        }
        let slice = &bindings[begin..end];
        let len = slice.len();
        let first_slot = first + begin as u32;
        let pass_strides = player.pass_strides;
        if len == 1 {
            let b = slice[0];
            if extended {
                scheduler.record(move |cmdbuf| {
                    let strides = [b.stride];
                    cmdbuf.bind_vertex_buffers2_ext(
                        first_slot,
                        1,
                        &[b.buffer],
                        &[b.offset],
                        &[b.size],
                        if pass_strides { &strides } else { &[] },
                    );
                });
            } else {
                scheduler.record(move |cmdbuf| {
                    cmdbuf.bind_vertex_buffer(first_slot, b.buffer, b.offset);
                });
            }
            return;
        }
        if len <= 4 {
            let mut small_buffers = [vk::Buffer::null(); 4];
            let mut small_offsets = [0u64; 4];
            for (i, b) in slice.iter().enumerate() {
                small_buffers[i] = b.buffer;
                small_offsets[i] = b.offset;
            }
            let count = len as u32;
            if extended {
                let mut small_sizes = [0u64; 4];
                let mut small_strides = [0u64; 4];
                for (i, b) in slice.iter().enumerate() {
                    small_sizes[i] = b.size;
                    small_strides[i] = b.stride;
                }
                scheduler.record(move |cmdbuf| {
                    cmdbuf.bind_vertex_buffers2_ext(
                        first_slot,
                        count,
                        &small_buffers,
                        &small_offsets,
                        &small_sizes,
                        if pass_strides { &small_strides } else { &[] },
                    );
                });
            } else {
                scheduler.record(move |cmdbuf| {
                    cmdbuf.bind_vertex_buffers(first_slot, count, &small_buffers, &small_offsets);
                });
            }
            return;
        }
        let mut buffers = [vk::Buffer::null(); NUM_VERTEX_BUFFERS];
        let mut offsets = [0; NUM_VERTEX_BUFFERS];
        let mut sizes = [0; NUM_VERTEX_BUFFERS];
        let mut strides = [0; NUM_VERTEX_BUFFERS];
        for (i, binding) in slice.iter().enumerate() {
            buffers[i] = binding.buffer;
            offsets[i] = binding.offset;
            sizes[i] = binding.size;
            strides[i] = binding.stride;
        }
        record_vertices_range(
            scheduler,
            first_slot,
            extended,
            pass_strides,
            &buffers[..len],
            &offsets[..len],
            if extended { &sizes[..len] } else { &[] },
            if extended { &strides[..len] } else { &[] },
        );
    }
}

impl Body for BindFeedbackBody {
    const OP: Op = Op::BindTransformFeedback;
    type Element = VertexBinding;

    fn exec(self, _: &mut ArenaPlayer, scheduler: &mut Scheduler, bindings: &[VertexBinding]) {
        record_feedback(
            scheduler,
            self.first,
            bindings.iter().map(|binding| binding.buffer).collect(),
            bindings.iter().map(|binding| binding.offset).collect(),
            bindings.iter().map(|binding| binding.size).collect(),
        );
    }
}

impl Body for VertexReads {
    const OP: Op = Op::CheckVertexReads;
    type Element = u8;

    fn exec(self, player: &mut ArenaPlayer, scheduler: &mut Scheduler, _: &[u8]) {
        player.vertex_checks += 1;
        let tick = scheduler.current_tick();
        let bound = player.vertex_binds.bound(tick);
        let missing = player.vertex_binds.missing(tick, self.reads);
        if missing == 0 {
            return;
        }
        player.vertex_misses += 1;
        player.vertex_unbound += u64::from(bound == 0);
        if player.vertex_misses > 32 && !player.vertex_misses.is_power_of_two() {
            return;
        }
        // AMD PAL reads a command buffer's unset vertex buffer table through its unbound descriptor
        // SRD, which faults at 0xbeefdeadb000.
        log_warning!(
            "Vertex bind check: pipeline {:016x} (vs {:016x}, fs {:016x}) reads vertex buffers {:#x}, {:#x} not bound in the command buffer of tick {} ({}): {:#x} disabled streams, {:#x} enabled streams without memory, {:#x} enabled streams not rebound; {} of {} checked draws so far",
            self.pipeline,
            self.vertex,
            self.fragment,
            self.reads,
            missing,
            tick,
            if bound == 0 { "none bound in it".to_owned() } else { format!("bound {bound:#x}") },
            missing & self.disabled,
            missing & !self.disabled & !self.enabled,
            missing & self.enabled,
            player.vertex_misses,
            player.vertex_checks
        );
    }
}

/// Every Vulkan command the buffer cache runtime records goes through here. With
/// NX2EMU_BUFFER_ARENA=1, the default, the scheduler's owner queues them by value in a command arena and
/// plays them at its next use of the scheduler (`Scheduler::join_recorders`), so they keep their
/// place in the command stream. Otherwise each command runs at once.
/// Design after Fritchii's memory stage recorder and player (c351072099, 0225a76fbb).
pub struct BufferArena {
    enabled: bool,
    master_semaphore: Arc<MasterSemaphore>,
    clock: Arc<ArenaClock>,
    collecting: Option<CommandArena>,
    back_clock_stamp: Cell<u64>,
    back_mapped_cache: Cell<u64>,
    back_gpu_tick_cache: Cell<u64>,
}

impl BufferArena {
    /// A scheduler has one arena: this gives it the player.
    #[must_use]
    pub fn new(device: Arc<Device>, scheduler: &mut Scheduler) -> Self {
        assert!(scheduler.arena_player.is_none(), "a scheduler has one buffer arena");
        let enabled = scheduler.buffer_arena_enabled();
        let clock = Arc::<ArenaClock>::default();
        let master_semaphore = Arc::clone(scheduler.get_master_semaphore());
        scheduler.arena_player = Some(Box::new(ArenaPlayer {
            enabled,
            // As the pipeline cache's has_dynamic_vertex_input, which pipelines' keys must match.
            pass_strides: !(device.is_ext_vertex_input_dynamic_state_supported()
                && settings::VERTEX_INPUT_DYNAMIC_STATE),
            queued: CommandArena::default(),
            play: CommandArena::default(),
            clock: Arc::clone(&clock),
            bound_index_buffer: vk::Buffer::null(),
            bound_index_offset: 0,
            bound_index_type: vk::IndexType::UINT32,
            bound_index_epoch: 0,
            bound_index_valid: false,
            bound_vertices: [BoundVertexState::default(); NUM_VERTEX_BUFFERS],
            last_vertex_epoch: !0,
            bound_in_epoch_mask: 0,
            vertex_binds: VertexBindTracker::default(),
            vertex_checks: 0,
            vertex_misses: 0,
            vertex_unbound: 0,
            plays: 0,
            played_records: 0,
        }));
        if enabled {
            log_info!("NX2EMU_BUFFER_ARENA: buffer commands queued by value");
        }
        Self {
            enabled,
            master_semaphore,
            clock,
            collecting: None,
            back_clock_stamp: Cell::new(0),
            back_mapped_cache: Cell::new(0),
            back_gpu_tick_cache: Cell::new(0),
        }
    }

    /// Starts collecting buffer commands into `target` for an unlent packet (`BufferArena::Collect`).
    pub fn begin_collect(&mut self, mut target: CommandArena) {
        debug_assert!(self.enabled && self.collecting.is_none());
        target.clear();
        self.collecting = Some(target);
    }

    /// Finishes collecting for an unlent packet (`CloseCollected`), advancing the arena clock and
    /// returning `(commands, stamp)`.
    pub fn close_collect(&mut self) -> (CommandArena, u64) {
        let commands = self.collecting.take().expect("BufferArena::close_collect without begin");
        let stamp = self.clock.close();
        (commands, stamp)
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[must_use]
    pub const fn is_collecting(&self) -> bool {
        self.collecting.is_some()
    }

    fn submit<B: Body>(
        &mut self,
        scheduler: Option<&mut Scheduler>,
        body: B,
        array: &[B::Element],
    ) {
        if let Some(collecting) = &mut self.collecting {
            collecting.push_array(B::OP as u16, &body, array);
            return;
        }
        let scheduler = scheduler.expect("Scheduler required outside BufferArena::begin_collect");
        if self.enabled {
            let player = scheduler.arena_player.as_mut().expect("the buffer arena's player");
            player.queued.push_array(B::OP as u16, &body, array);
            scheduler.arena_pending = true;
            return;
        }
        ArenaPlayer::with(scheduler, |player, scheduler| body.exec(player, scheduler, array));
    }

    #[track_caller]
    pub fn outside_render_pass(
        &mut self,
        scheduler: Option<&mut Scheduler>,
        _state_tracker: Option<&mut StateTracker>,
    ) {
        self.submit(scheduler, OutsideBody { location: Location::caller() }, &[]);
    }

    pub fn copy(
        &mut self,
        scheduler: Option<&mut Scheduler>,
        src: vk::Buffer,
        dst: vk::Buffer,
        copies: &[vk::BufferCopy],
        mode: CopyMode,
        barrier: bool,
    ) {
        self.submit(scheduler, CopyBody { src, dst, mode, barrier }, copies);
    }

    pub fn copy_barrier(&mut self, scheduler: Option<&mut Scheduler>, barrier: Barrier) {
        self.submit(scheduler, BarrierBody { barrier }, &[]);
    }

    pub fn clear(
        &mut self,
        scheduler: Option<&mut Scheduler>,
        buffer: vk::Buffer,
        offset: u32,
        size: usize,
        value: u32,
    ) {
        self.submit(scheduler, ClearBody { buffer, size: size as u64, offset, value }, &[]);
    }

    /// Zeroes [offset, +size) and makes it visible to dst_access.
    pub fn fill(
        &mut self,
        scheduler: Option<&mut Scheduler>,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
        dst_access: vk::AccessFlags,
    ) {
        self.submit(scheduler, FillBody { buffer, offset, size, dst_access }, &[]);
    }

    /// Copies a quad index table from staging and makes it visible to index reads.
    pub fn index_table(
        &mut self,
        scheduler: Option<&mut Scheduler>,
        src: vk::Buffer,
        src_offset: vk::DeviceSize,
        dst: vk::Buffer,
        size: vk::DeviceSize,
    ) {
        Scheduler::count_copy(1);
        self.submit(scheduler, IndexTableBody { src, dst, src_offset, size }, &[]);
    }

    /// tracked: skipped while the same buffer is still bound in the command buffer.
    pub fn bind_index(
        &mut self,
        scheduler: Option<&mut Scheduler>,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        index_type: vk::IndexType,
        tracked: bool,
    ) {
        self.submit(scheduler, BindIndexBody { buffer, offset, index_type, tracked }, &[]);
    }

    #[expect(clippy::too_many_arguments, reason = "those of the C++ function")]
    pub fn bind_vertex(
        &mut self,
        scheduler: Option<&mut Scheduler>,
        index: u32,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
        stride: vk::DeviceSize,
        extended: bool,
    ) {
        let body = BindVertexBody { buffer, offset, size, stride, index, extended };
        self.submit(scheduler, body, &[]);
    }

    /// The other arrays can be longer than `buffers`, as in C++.
    #[expect(clippy::too_many_arguments, reason = "those of the C++ function")]
    pub fn bind_vertices(
        &mut self,
        scheduler: Option<&mut Scheduler>,
        first: u32,
        buffers: &[vk::Buffer],
        offsets: &[u64],
        sizes: &[u64],
        strides: &[u64],
        extended: bool,
    ) {
        if !self.enabled {
            let scheduler = scheduler.expect("Scheduler required when arena is disabled");
            ArenaPlayer::with(scheduler, |player, scheduler| {
                player.bind_vertices_now(
                    scheduler, first, buffers, offsets, sizes, strides, extended,
                );
            });
            return;
        }
        let mut bindings = [VertexBinding::default(); NUM_VERTEX_BUFFERS];
        for (i, &buffer) in buffers.iter().enumerate() {
            bindings[i] =
                VertexBinding { buffer, offset: offsets[i], size: sizes[i], stride: strides[i] };
        }
        self.submit(scheduler, BindVerticesBody { first, extended }, &bindings[..buffers.len()]);
    }

    pub fn bind_transform_feedback(
        &mut self,
        scheduler: Option<&mut Scheduler>,
        first: u32,
        buffers: &[vk::Buffer],
        offsets: &[u64],
        sizes: &[u64],
    ) {
        let mut bindings = [VertexBinding::default(); NUM_VERTEX_BUFFERS];
        for (i, &buffer) in buffers.iter().enumerate() {
            bindings[i] = VertexBinding { buffer, offset: offsets[i], size: sizes[i], stride: 0 };
        }
        self.submit(scheduler, BindFeedbackBody { first }, &bindings[..buffers.len()]);
    }

    #[must_use]
    pub fn checks_vertex_reads() -> bool {
        static CHECKS: OnceLock<bool> = OnceLock::new();
        *CHECKS.get_or_init(|| {
            std::env::var("NX2EMU_VERTEX_BIND_CHECK")
                .is_ok_and(|value| !value.is_empty() && !value.starts_with('0'))
        })
    }

    pub fn check_vertex_reads(&mut self, scheduler: Option<&mut Scheduler>, reads: &VertexReads) {
        self.submit(scheduler, *reads, &[]);
    }

    /// The stamp of what is recorded now (buffer usage, the buffer staging pool).
    #[must_use]
    pub fn now(&self) -> u64 {
        if self.enabled { self.clock.now() } else { self.master_semaphore.current_tick() }
    }

    #[must_use]
    pub fn is_free(&self, stamp: u64) -> bool {
        if !self.enabled {
            return self.master_semaphore.is_free(stamp);
        }
        self.clock.is_free(stamp, |tick| self.master_semaphore.is_free(tick))
    }

    /// Returns cached mapped cursor when fresh, or `!0` to force a slow check/refresh.
    #[must_use]
    pub fn mapped_fast(&self, now: u64) -> u64 {
        if self.enabled && (now >> 6) == self.back_clock_stamp.get() {
            return self.back_mapped_cache.get();
        }
        !0
    }

    /// Returns cached GPU completed tick (valid after `mapped_fast != !0` or `is_free_fast`).
    #[must_use]
    pub fn gpu_tick_fast(&self) -> u64 {
        self.back_gpu_tick_cache.get()
    }

    /// Conservative fast check for buffer usage tracking on the buffer cache's owner:
    /// caches the mapped cursor and known GPU tick every few stamps.
    #[must_use]
    pub fn is_free_fast(&self, stamp: u64, now: u64) -> bool {
        if self.enabled && (now >> 6) == self.back_clock_stamp.get() {
            let mapped = self.back_mapped_cache.get();
            if stamp > mapped {
                return false;
            }
            return self.clock.tick_at(stamp, mapped) <= self.back_gpu_tick_cache.get();
        }
        self.is_free_fast_slow(stamp, now)
    }

    fn is_free_fast_slow(&self, stamp: u64, now: u64) -> bool {
        if !self.enabled {
            return self.master_semaphore.is_free(stamp);
        }
        self.back_clock_stamp.set(now >> 6);
        self.back_mapped_cache.set(self.clock.mapped());
        self.back_gpu_tick_cache.set(self.master_semaphore.known_gpu_tick());
        let mapped = self.back_mapped_cache.get();
        if stamp > mapped {
            return false;
        }
        self.clock.tick_at(stamp, mapped) <= self.back_gpu_tick_cache.get()
    }

    /// The tick a stamp went in, or a later one; none while it is not mapped.
    #[must_use]
    pub fn tick_of(&self, stamp: u64) -> Option<u64> {
        if self.enabled { self.clock.tick_of(stamp) } else { Some(stamp) }
    }

    /// With the arena on, the buffer staging pool's clock; none otherwise.
    #[must_use]
    pub fn clock(&self) -> Option<&Arc<ArenaClock>> {
        self.enabled.then_some(&self.clock)
    }

    /// Once a frame: frees the stamp of commands that ran without the arena.
    pub fn tick_frame(&mut self, scheduler: &Scheduler) {
        if self.enabled && !scheduler.arena_pending {
            self.clock.map(scheduler.current_tick());
        }
    }
}
