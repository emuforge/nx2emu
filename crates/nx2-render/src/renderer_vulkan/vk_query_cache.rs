//! `video_core/renderer_vulkan/vk_query_cache` (.h and.cpp) and `vk_query_copy.h` (upstream reference).
//!
//! The scheduler ends counters and conditional rendering when a render pass ends, in C++ through a pointer to the query
//! cache that is often busy with the scheduler at that moment. What that takes is in [`QuerySegments`], which both have.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use ash::vk;
use nx2_gpu::engines::maxwell_3d::regs::{PrimitiveTopology, tessellation::OutputPrimitives};
use nx2_gpu::engines::maxwell_3d::{Maxwell3D, NUM_TRANSFORM_FEEDBACK_BUFFERS};

use crate::buffer_cache::buffer_cache_base::{
    BufferCache, ObtainBufferOperation, ObtainBufferSynchronize,
};
use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::cache_types::{DAddr, DEVICE_PAGESIZE};
use crate::query_cache::bank_base::{BankBase, BankPool, ChainedBank};
use crate::query_cache::frame_trace::{self, Event};
use crate::query_cache::query_base::{HostQueryBase, IsQuery, QueryBase, QueryFlagBits};
use crate::query_cache::query_cache_::{GuestStreamer, StubStreamer};
use crate::query_cache::query_cache_base::{LookupData, QueryCacheBase};
use crate::query_cache::query_stream::{SimpleStreamer, StreamerInterface, StreamerState};
use crate::query_cache::samples_query_resolve::resolve_samples_query_index_ranges;
use crate::query_cache::types::QueryType;
use crate::rasterizer_interface::{Gpu, Operation, OperationList};
use crate::renderer_vulkan::vk_buffer_cache::{self, BufferCacheRuntime};
use crate::renderer_vulkan::vk_compute_pass::{
    ConditionalRenderingResolvePass, QueriesPrefixScanPass,
};
use crate::renderer_vulkan::vk_descriptor_pool::DescriptorPool;
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_staging_buffer_pool::{StagingBufferPool, StagingBufferRef};
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::renderer_vulkan::vk_update_descriptor::{
    ComputePassDescriptorQueue, GuestDescriptorQueue,
};
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_memory_allocator::{MemoryAllocator, MemoryUsage};
use crate::vulkan_common::vulkan_wrapper::{
    self as wrapper, Buffer, PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER_HOST, PIPELINE_STAGE_HOST, log_error, log_info,
    log_warning,
};

/// Pending query writes are ordered. Keep the last writer of each byte, since a single
/// vkCmdCopyBuffer must not contain overlapping destination regions.
pub fn non_overlapping_query_copies(copies: &[vk::BufferCopy]) -> Vec<vk::BufferCopy> {
    if copies.len() <= 1 {
        return copies.to_vec();
    }
    // Fast path: most query batches write strictly ascending (or descending) non-overlapping
    // destination offsets, avoiding `BTreeMap` allocation and per-copy tree balancing.
    let mut strictly_asc = true;
    for w in copies.windows(2) {
        if w[0].dst_offset.saturating_add(w[0].size) > w[1].dst_offset {
            strictly_asc = false;
            break;
        }
    }
    if strictly_asc {
        return copies.to_vec();
    }
    let mut strictly_desc = true;
    for w in copies.windows(2) {
        if w[1].dst_offset.saturating_add(w[1].size) > w[0].dst_offset {
            strictly_desc = false;
            break;
        }
    }
    if strictly_desc {
        return copies.to_vec();
    }
    let mut covered: BTreeMap<vk::DeviceSize, vk::DeviceSize> = BTreeMap::new();
    let mut result = Vec::with_capacity(copies.len());
    for copy in copies.iter().rev() {
        let end = copy.dst_offset + copy.size;
        let mut cursor = copy.dst_offset;
        let mut append = |begin: vk::DeviceSize, finish: vk::DeviceSize| {
            if begin < finish {
                result.push(vk::BufferCopy {
                    src_offset: copy.src_offset + begin - copy.dst_offset,
                    dst_offset: begin,
                    size: finish - begin,
                });
            }
        };
        let before = covered.range(..cursor).next_back().filter(|(_, last)| **last > cursor);
        let from = before.map_or(cursor, |(first, _)| *first);
        for (&first, &last) in covered.range(from..end.max(from)) {
            append(cursor, end.min(first));
            cursor = cursor.max(last);
        }
        append(cursor, end);

        let mut begin = copy.dst_offset;
        let mut finish = end;
        let before = covered.range(..begin).next_back().filter(|(_, last)| **last >= begin);
        let mut from = before.map_or(begin, |(first, _)| *first);
        while let Some((&first, &last)) = covered.range(from..=finish).next() {
            begin = begin.min(first);
            finish = finish.max(last);
            covered.remove(&first);
            from = first;
        }
        covered.insert(begin, finish);
    }
    result
}

/// What the streamers and the runtime reach through stored references in C++.
pub struct QueryContext<'a> {
    pub device_memory: &'a MaxwellDeviceMemoryManager,
    pub buffer_cache: Option<&'a mut BufferCache>,
    pub buffer_cache_runtime: Option<&'a mut BufferCacheRuntime>,
    pub device: &'a Arc<Device>,
    pub memory_allocator: &'a MemoryAllocator,
    pub state_tracker: &'a mut StateTracker,
    pub scheduler: &'a mut Scheduler,
    pub staging_pool: &'a mut StagingBufferPool,
    pub guest_descriptor_queue: &'a mut GuestDescriptorQueue,
    pub compute_pass_descriptor_queue: &'a mut ComputePassDescriptorQueue,
    pub descriptor_pool: &'a mut DescriptorPool,
    pub gpu: &'a Gpu,
    /// The bound 3D engine (`Bind3DEngine`), none in what a fence runs.
    pub maxwell3d: Option<&'a Maxwell3D>,
    /// The fence manager's list, for `RasterizerInterface::SyncOperation`.
    pub uncommitted_operations: &'a mut OperationList,
}

impl QueryContext<'_> {
    #[inline]
    fn buffer_cache(&mut self) -> &mut BufferCache {
        self.buffer_cache.as_deref_mut().expect("QueryContext requires buffer_cache")
    }

    /// `RasterizerVulkan::FinishRead`
    pub fn finish_read(&mut self, addr: DAddr, size: u64) {
        let (buffer_cache, mut runtime) = self.buffers();
        buffer_cache.finish_read_downloads(&mut runtime, addr, size);
    }

    /// The buffer cache, and its runtime with what that reaches.
    fn buffers(&mut self) -> (&mut BufferCache, vk_buffer_cache::Runtime<'_>) {
        (
            self.buffer_cache.as_deref_mut().expect("QueryContext requires buffer_cache"),
            vk_buffer_cache::Runtime {
                this: self
                    .buffer_cache_runtime
                    .as_deref_mut()
                    .expect("QueryContext requires buffer_cache_runtime"),
                memory_allocator: self.memory_allocator,
                scheduler: Some(self.scheduler),
                state_tracker: Some(self.state_tracker),
                staging_pool: Some(self.staging_pool),
                guest_descriptor_queue: self.guest_descriptor_queue,
                compute_pass_descriptor_queue: Some(self.compute_pass_descriptor_queue),
                descriptor_pool: Some(self.descriptor_pool),
            },
        )
    }

    /// `ObtainCPUBuffer(address, size, FullSynchronize, DoNothing)`: the buffer's handle and the offset in it.
    fn obtain_cpu_buffer(&mut self, address: DAddr, size: u32) -> (vk::Buffer, vk::DeviceSize) {
        let (buffer_cache, mut runtime) = self.buffers();
        let (buffer, offset) = buffer_cache.obtain_cpu_buffer(
            &mut runtime,
            address,
            size,
            ObtainBufferSynchronize::FullSynchronize,
            ObtainBufferOperation::DoNothing,
        );
        (buffer_cache.get_buffer(buffer).handle(), u64::from(offset))
    }
}

/// Tilers skip the samples query write sync and the conditional rendering compares (dbb9e0c5fe).
/// Apple GPUs are tilers too: on MoltenVK each sync ends the Metal render pass and adds blit and
/// compute encoders, which Metal serializes (#1068).
fn is_tiler_query_driver(driver_id: vk::DriverId) -> bool {
    driver_id == vk::DriverId::QUALCOMM_PROPRIETARY
        || driver_id == vk::DriverId::ARM_PROPRIETARY
        || driver_id == vk::DriverId::MESA_TURNIP
        || driver_id == vk::DriverId::MOLTENVK
}

const NUM_STREAMS: usize = 4;
const INVALID_SLOT: usize = NUM_STREAMS;

/// The part of `SamplesStreamer` that the end of a render pass changes.
#[derive(Default)]
struct SamplesSegment {
    current_query_pool: vk::QueryPool,
    current_bank_slot: usize,
    /// The slots of the running query, 0 without one.
    running_slots: usize,
}

impl SamplesSegment {
    fn pause_counter(&mut self, started: &AtomicBool, scheduler: &mut Scheduler) {
        if !started.load(Ordering::Relaxed) {
            return;
        }
        let (query_pool, query_index) = (self.current_query_pool, self.current_bank_slot);
        scheduler.record(move |cmdbuf| cmdbuf.end_query(query_pool, query_index as u32));
        started.store(false, Ordering::Release);
    }

    /// Called at each submission. The running query carries the count across it: a guest's
    /// reset-to-report window can span one.
    fn close_counter(
        &mut self,
        started: &AtomicBool,
        bound_reset: &AtomicBool,
        scheduler: &mut Scheduler,
    ) {
        self.pause_counter(started, scheduler);
        // A title that counts without resetting or reporting grows the query by a slot at every
        // submission and render pass, and the query keeps every bank it touches alive. Ocarina of
        // Time's title screen and file select reached 16,384 slots over 64 banks, while gameplay
        // windows in Hyrule Field, Kakariko Village, and the Shooting Gallery reach up to 346
        // slots across two banks. Past 4 banks (1,024 slots), drop the count as a reset would.
        const MAX_RUNNING_QUERY_SLOTS: usize = 4 * SamplesQueryBank::BANK_SIZE;
        if self.running_slots > MAX_RUNNING_QUERY_SLOTS {
            bound_reset.store(true, Ordering::Release);
        }
    }
}

/// The part of `TFBCounterStreamer` that the end of a render pass changes.
struct TfbSegment {
    has_started: bool,
    has_flushed_end_pending: bool,
    buffers_count: usize,
    counter_buffers: [vk::Buffer; NUM_STREAMS],
    offsets: [vk::DeviceSize; NUM_STREAMS],
    streams_mask: u64,
    /// `regs.transform_feedback_enabled` of the bound engine.
    transform_feedback_enabled: bool,
}

impl TfbSegment {
    fn close_counter(&mut self, scheduler: &mut Scheduler) {
        if self.has_flushed_end_pending && scheduler.is_render_pass_active() {
            self.flush_end_tfb(scheduler);
        }
        if !self.transform_feedback_enabled {
            self.streams_mask = 0;
            self.has_started = false;
        }
    }

    fn flush_end_tfb(&mut self, scheduler: &mut Scheduler) {
        self.has_flushed_end_pending = false;
        if self.buffers_count == 0 {
            scheduler.record(|cmdbuf| cmdbuf.end_transform_feedback_ext(0, 0, &[], &[]));
        } else {
            let total = self.buffers_count;
            let (counter_buffers, offsets) = (self.counter_buffers, self.offsets);
            scheduler.record(move |cmdbuf| {
                cmdbuf.end_transform_feedback_ext(
                    0,
                    total as u32,
                    &counter_buffers[..total],
                    &offsets[..total],
                );
            });
        }
    }
}

struct Segments {
    samples: SamplesSegment,
    tfb: TfbSegment,
}

struct QuerySegmentsInner {
    samples_started: AtomicBool,
    samples_bound_reset: AtomicBool,
    hcr_is_set: AtomicBool,
    hcr_is_running: AtomicBool,
    segments: Mutex<Segments>,
}

/// The query cache as the scheduler sees it (`Scheduler::SetQueryCache`).
#[derive(Clone)]
pub struct QuerySegments(Arc<QuerySegmentsInner>);

impl QuerySegments {
    fn new() -> Self {
        Self(Arc::new(QuerySegmentsInner {
            samples_started: AtomicBool::new(false),
            samples_bound_reset: AtomicBool::new(false),
            hcr_is_set: AtomicBool::new(false),
            hcr_is_running: AtomicBool::new(false),
            segments: Mutex::new(Segments {
                samples: SamplesSegment::default(),
                tfb: TfbSegment {
                    has_started: false,
                    has_flushed_end_pending: false,
                    buffers_count: 0,
                    counter_buffers: [vk::Buffer::null(); NUM_STREAMS],
                    offsets: [0; NUM_STREAMS],
                    streams_mask: 0,
                    transform_feedback_enabled: false,
                },
            }),
        }))
    }

    fn lock(&self) -> MutexGuard<'_, Segments> {
        self.0.segments.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[inline]
    #[must_use]
    pub fn samples_started(&self) -> bool {
        self.0.samples_started.load(Ordering::Acquire)
    }

    #[inline]
    #[must_use]
    pub fn samples_bound_reset(&self) -> bool {
        self.0.samples_bound_reset.load(Ordering::Acquire)
    }

    #[inline]
    #[must_use]
    pub fn hcr_is_set(&self) -> bool {
        self.0.hcr_is_set.load(Ordering::Acquire)
    }

    #[inline]
    #[must_use]
    pub fn hcr_is_running(&self) -> bool {
        self.0.hcr_is_running.load(Ordering::Acquire)
    }

    pub fn counter_close(&self, scheduler: &mut Scheduler, counter_type: QueryType) {
        let mut segments = self.lock();
        match counter_type {
            QueryType::ZPassPixelCount64 => segments.samples.close_counter(
                &self.0.samples_started,
                &self.0.samples_bound_reset,
                scheduler,
            ),
            QueryType::StreamingByteCount => segments.tfb.close_counter(scheduler),
            _ => unreachable!("the scheduler closes no other counter"),
        }
    }

    /// `CounterEnable(ZPassPixelCount64, false)`, which is all that the scheduler asks for.
    pub fn counter_disable(&self, scheduler: &mut Scheduler, counter_type: QueryType) {
        assert_eq!(counter_type, QueryType::ZPassPixelCount64);
        if !self.samples_started() {
            return;
        }
        self.lock().samples.pause_counter(&self.0.samples_started, scheduler);
    }

    /// `NotifySegment(false)`
    pub fn notify_segment_end(&self, scheduler: &mut Scheduler) {
        if !self.hcr_is_set() {
            return;
        }
        let _guard = self.lock();
        pause_host_conditional_rendering(&self.0, scheduler);
    }

    /// The register that a closed transform feedback counter looks at. Set when a channel's registers are handed over.
    pub fn set_transform_feedback_enabled(&self, enabled: bool) {
        self.lock().tfb.transform_feedback_enabled = enabled;
    }
}

fn pause_host_conditional_rendering(inner: &QuerySegmentsInner, scheduler: &mut Scheduler) {
    if !inner.hcr_is_set.load(Ordering::Relaxed) {
        return;
    }
    if inner.hcr_is_running.swap(false, Ordering::Release) {
        scheduler.record(|cmdbuf| cmdbuf.end_conditional_rendering_ext());
    }
}

fn buffer_ci(size: vk::DeviceSize, usage: vk::BufferUsageFlags) -> vk::BufferCreateInfo<'static> {
    vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE)
}

fn memory_barrier(
    src_access_mask: vk::AccessFlags,
    dst_access_mask: vk::AccessFlags,
) -> vk::MemoryBarrier<'static> {
    vk::MemoryBarrier::default().src_access_mask(src_access_mask).dst_access_mask(dst_access_mask)
}

struct SamplesQueryBank {
    base: BankBase,
    next_bank: usize,
    device: Arc<Device>,
    index: usize,
    query_pool: Arc<wrapper::QueryPool>,
    host_results: Box<[u64; SamplesQueryBank::BANK_SIZE]>,
    last_used_tick: u64,
}

impl Deref for SamplesQueryBank {
    type Target = BankBase;
    fn deref(&self) -> &BankBase {
        &self.base
    }
}
impl DerefMut for SamplesQueryBank {
    fn deref_mut(&mut self) -> &mut BankBase {
        &mut self.base
    }
}
impl ChainedBank for SamplesQueryBank {
    fn next_bank(&self) -> usize {
        self.next_bank
    }
}

impl SamplesQueryBank {
    const BANK_SIZE: usize = 256;
    const QUERY_SIZE: usize = 8;

    fn new(device: &Arc<Device>, scheduler: &mut Scheduler, index: usize) -> Self {
        let query_pool = device
            .get_logical()
            .create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::OCCLUSION)
                    .query_count(Self::BANK_SIZE as u32),
            )
            .expect("vkCreateQueryPool");
        let mut bank = Self {
            base: BankBase::new(Self::BANK_SIZE),
            next_bank: 0,
            device: Arc::clone(device),
            index,
            query_pool: Arc::new(query_pool),
            host_results: Box::new([0; Self::BANK_SIZE]),
            last_used_tick: 0,
        };
        bank.reset(scheduler);
        bank
    }

    fn reset(&mut self, scheduler: &mut Scheduler) {
        assert_eq!(self.references(), 0);
        self.base.reset();
        let pool = self.get_inner_pool();
        if self.device.is_host_query_reset_supported() {
            // On the Vulkan worker, ahead of the BeginQuery commands recorded after it: a host
            // reset costs the recording thread ~100 us a bank on AMD's driver. The bank is dead
            // (no query uses it and the GPU is done with it), so nothing else touches the pool.
            let dev = Arc::clone(&self.device);
            scheduler.record(move |_cmdbuf| {
                dev.get_logical().reset_query_pool(pool, 0, Self::BANK_SIZE as u32);
            });
        } else {
            scheduler.request_outside_render_pass_operation_context();
            scheduler
                .record(move |cmdbuf| cmdbuf.reset_query_pool(pool, 0, Self::BANK_SIZE as u32));
        }
        self.host_results.fill(0);
        self.next_bank = 0;
    }

    fn add_reference(&mut self, scheduler: &Scheduler, how_many: usize) {
        self.base.add_reference(how_many);
        self.last_used_tick = scheduler.current_tick();
    }

    fn is_dead(&self, scheduler: &Scheduler) -> bool {
        self.base.is_dead() && scheduler.is_free(self.last_used_tick)
    }

    fn sync(&mut self, scheduler: &mut Scheduler, start: usize, size: usize, written_tick: u64) {
        let device = Arc::clone(&self.device);
        let dev = device.get_logical();
        let pool = self.get_inner_pool();
        let results = &mut self.host_results[start..start + size];
        let mut read = || {
            // SAFETY: the bytes of numbers, which may hold any bits.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    results.as_mut_ptr().cast::<u8>(),
                    std::mem::size_of_val(results),
                )
            };
            dev.get_query_results(
                pool,
                start as u32,
                size as u32,
                bytes,
                Self::QUERY_SIZE as u64,
                vk::QueryResultFlags::TYPE_64,
            )
        };
        // Polled instead of VK_QUERY_RESULT_WAIT_BIT: once the host GPU has passed the submission
        // that wrote these queries, their results are written. If they still aren't, that
        // submission was dropped (the kernel reset a hung ring and recovered without a device
        // loss), and RADV's wait would spin for 20 s per query.
        let mut query_result = read();
        let mut passed_at: Option<Instant> = None;
        while query_result == vk::Result::NOT_READY {
            scheduler.get_master_semaphore().refresh();
            if passed_at.is_none() && scheduler.is_free(written_tick) {
                passed_at = Some(Instant::now());
            }
            if passed_at.is_some_and(|passed_at| passed_at.elapsed() > Duration::from_secs(1)) {
                log_error!(
                    "Occlusion queries {start}..{} of bank {} are unavailable 1 s after the GPU passed tick \
                     {written_tick}: their submission was dropped",
                    start + size,
                    self.index
                );
                query_result = vk::Result::ERROR_DEVICE_LOST;
                break;
            }
            std::thread::yield_now();
            query_result = read();
        }
        match query_result {
            vk::Result::SUCCESS => {}
            error => {
                if error == vk::Result::ERROR_DEVICE_LOST {
                    device.report_loss();
                }
                panic!("vkGetQueryPoolResults: {error}");
            }
        }
    }

    fn get_inner_pool(&self) -> vk::QueryPool {
        **self.query_pool
    }

    fn get_index(&self) -> usize {
        self.index
    }

    fn get_results(&self) -> &[u64; Self::BANK_SIZE] {
        &self.host_results
    }
}

/// What `SyncValues` is given.
pub trait SyncValue {
    const GENERATES_BASE_BUFFER: bool;
    fn address(&self) -> DAddr;
    fn size(&self) -> u64;
    /// With a base buffer to generate.
    fn value(&self) -> u64;
    /// Without: the place in the buffer that is given.
    fn offset(&self) -> u64;
}

#[derive(Clone, Copy, Debug)]
struct HostSyncValues {
    address: DAddr,
    size: usize,
    offset: usize,
}

impl SyncValue for HostSyncValues {
    const GENERATES_BASE_BUFFER: bool = false;
    fn address(&self) -> DAddr {
        self.address
    }
    fn size(&self) -> u64 {
        self.size as u64
    }
    fn value(&self) -> u64 {
        unreachable!("the value is in a buffer")
    }
    fn offset(&self) -> u64 {
        self.offset as u64
    }
}

#[derive(Clone, Copy, Debug)]
struct QueryScanRange {
    start: usize,
    count: usize,
    read_carry: bool,
}

#[derive(Clone, Copy, Debug)]
struct QueryCopyRange {
    query_pool: vk::QueryPool,
    start: usize,
    amount: usize,
    base_offset: usize,
}

pub struct SamplesStreamer {
    base: SimpleStreamer<HostQueryBase>,
    segments: QuerySegments,

    bank_pool: BankPool<SamplesQueryBank>,
    buffers: Vec<Buffer>,
    resolve_table: [usize; 32],
    intermediary_table: [usize; 32],
    accumulation_buffer: Buffer,
    sync_values_stash: [Vec<HostSyncValues>; 2],
    sync_values_stash_count: usize,
    resolve_buffers: Vec<usize>,
    scan_ranges: Vec<QueryScanRange>,
    presync_ranges: Vec<(std::ops::Range<usize>, HostQueryBase, usize, bool, bool)>,

    // syncing queue
    pending_sync: Vec<usize>,
    reset_boundaries: Vec<usize>,

    // flush levels
    pending_flush_queries: Vec<usize>,
    pending_flush_sets: VecDeque<Vec<usize>>,
    /// Tick that recorded each set
    pending_flush_ticks: VecDeque<u64>,
    spare_flush_queries: Vec<Vec<usize>>,

    // State Machine
    current_bank_id: usize,
    /// Whether `current_bank_id` names a bank (`current_bank` in C++).
    has_current_bank: bool,
    current_query_id: usize,
    num_slots_used: usize,
    has_gpu_carry: bool,
    /// Whether `current_query_id` names a query (`current_query` in C++).
    has_current_query: bool,
    /// Counts CloseCounter dropped once a query outgrew the bank bound.
    bank_bound_resets: u64,
    queries_prefix_scan_pass: QueriesPrefixScanPass,
}

impl SamplesStreamer {
    const MAX_SPARE_FLUSH_QUERIES: usize = 16;

    fn new(id: usize, segments: QuerySegments, context: &mut QueryContext<'_>) -> Self {
        let queries_prefix_scan_pass = QueriesPrefixScanPass::new(
            context.device,
            context.scheduler,
            context.descriptor_pool,
            context.compute_pass_descriptor_queue,
        );
        let accumulation_buffer = context
            .memory_allocator
            .create_buffer(
                &buffer_ci(8, vk::BufferUsageFlags::STORAGE_BUFFER),
                MemoryUsage::DeviceLocal,
            )
            .expect("vmaCreateBuffer");
        let mut base = SimpleStreamer::new(id);
        base.state.tracks_counter_state = true;
        Self {
            base,
            segments,
            bank_pool: BankPool::default(),
            buffers: Vec::new(),
            resolve_table: [0; 32],
            intermediary_table: [0; 32],
            accumulation_buffer,
            sync_values_stash: Default::default(),
            sync_values_stash_count: 0,
            resolve_buffers: Vec::new(),
            scan_ranges: Vec::new(),
            presync_ranges: Vec::new(),
            pending_sync: Vec::new(),
            reset_boundaries: Vec::new(),
            pending_flush_queries: Vec::new(),
            pending_flush_sets: VecDeque::new(),
            pending_flush_ticks: VecDeque::new(),
            spare_flush_queries: Vec::new(),
            current_bank_id: 0,
            has_current_bank: false,
            current_query_id: 0,
            num_slots_used: 0,
            has_gpu_carry: false,
            has_current_query: false,
            bank_bound_resets: 0,
            queries_prefix_scan_pass,
        }
    }

    /// The reset that a `CloseCounter` of the scheduler asked for.
    #[inline]
    fn settle(&mut self, context: &mut QueryContext<'_>) {
        if !self.segments.samples_bound_reset() {
            return;
        }
        let _guard = self.segments.lock();
        if !self.segments.0.samples_bound_reset.swap(false, Ordering::AcqRel) {
            return;
        }
        drop(_guard);
        // It drops a real count. Logged on the 1st, 2nd, 4th, 8th... drop, so a window this
        // long during gameplay doesn't go unnoticed and a title screen doesn't flood the log.
        self.bank_bound_resets += 1;
        if self.bank_bound_resets.is_power_of_two() {
            log_warning!(
                "Samples query ran {} slots with no reset or report, dropped its count (drop {})",
                self.base.slot_queries[self.current_query_id].size_slots,
                self.bank_bound_resets
            );
        }
        self.reset_counter_now(context);
    }

    fn reset_counter_now(&mut self, context: &mut QueryContext<'_>) {
        self.segments
            .lock()
            .samples
            .pause_counter(&self.segments.0.samples_started, context.scheduler);
        self.abandon_current_query();
        context.uncommitted_operations.push(Operation::ResetSamplesState);
        if self.reset_boundaries.last() != Some(&self.pending_sync.len()) {
            self.reset_boundaries.push(self.pending_sync.len());
        }
    }

    fn apply_banks_wide_op(
        &mut self,
        queries: &[usize],
        mut func: impl FnMut(&mut SamplesQueryBank, usize, usize),
    ) {
        let mut indexer: HashMap<usize, (usize, usize)> = HashMap::new();
        for &q in queries {
            let query = self.base.slot_queries[q];
            self.bank_pool.for_each_bank_of(&query, |bank, start, amount| {
                let current_pair =
                    indexer.entry(bank.get_index()).or_insert((usize::MAX, usize::MIN));
                current_pair.0 = current_pair.0.min(start);
                current_pair.1 = current_pair.1.max(amount + start);
            });
        }
        for (id, (first, last)) in indexer {
            func(self.bank_pool.get_bank(id), first, last - first);
        }
    }

    fn reserve_bank(&mut self, context: &mut QueryContext<'_>) {
        let device = Arc::clone(context.device);
        let new_bank = self.bank_pool.reserve_bank(
            &mut *context.scheduler,
            |bank, scheduler| bank.is_dead(scheduler),
            |bank, scheduler| bank.reset(scheduler),
            |scheduler, index| SamplesQueryBank::new(&device, scheduler, index),
        );
        let previous_bank = std::mem::replace(&mut self.current_bank_id, new_bank);
        if self.has_current_bank {
            self.bank_pool.get_bank(previous_bank).next_bank = new_bank + 1;
        }
        self.has_current_bank = true;
        self.segments.lock().samples.current_query_pool =
            self.bank_pool.get_bank(new_bank).get_inner_pool();
    }

    fn reserve_bank_slot(&mut self, context: &mut QueryContext<'_>) -> usize {
        if !self.has_current_bank || self.bank_pool.get_bank(self.current_bank_id).is_closed() {
            self.reserve_bank(context);
        }
        let (_, index) = self.bank_pool.get_bank(self.current_bank_id).reserve();
        self.segments.lock().samples.current_bank_slot = index;
        index
    }

    fn reserve_host_query(&mut self, context: &mut QueryContext<'_>) {
        let new_slot = self.reserve_bank_slot(context);
        let current_bank_id = self.current_bank_id;
        self.bank_pool.get_bank(current_bank_id).add_reference(context.scheduler, 1);
        self.num_slots_used += 1;
        if self.has_current_query {
            let current_query = &mut self.base.slot_queries[self.current_query_id];
            let mut bank_id = current_query.start_bank_id as usize;
            let mut banks_set = current_query.size_banks - 1;
            let mut found = bank_id == current_bank_id;
            while !found && banks_set > 0 {
                bank_id = self.bank_pool.get_bank(bank_id).next_bank - 1;
                found = bank_id == current_bank_id;
                banks_set -= 1;
            }
            if !found {
                current_query.size_banks += 1;
            }
            current_query.size_slots += 1;
        } else {
            self.current_query_id = self.base.build_query(HostQueryBase::default());
            self.has_current_query = true;
            let current_query = &mut self.base.slot_queries[self.current_query_id];
            current_query.start_bank_id = current_bank_id as u32;
            current_query.size_banks = 1;
            current_query.start_slot = new_slot;
            current_query.size_slots = 1;
        }
        self.segments.lock().samples.running_slots =
            self.base.slot_queries[self.current_query_id].size_slots;
    }

    fn abandon_current_query(&mut self) {
        if !self.has_current_query {
            return;
        }
        self.free(self.current_query_id);
        self.has_current_query = false;
        self.current_query_id = 0;
        self.segments.lock().samples.running_slots = 0;
    }

    /// A query that ends where the running one does.
    fn build_query_of_current(&mut self, scheduler: &Scheduler, new_query: HostQueryBase) -> usize {
        let index = self.base.build_query(new_query);
        let current_query = self.base.slot_queries[self.current_query_id];
        let new_query = &mut self.base.slot_queries[index];
        new_query.start_bank_id = current_query.start_bank_id;
        new_query.size_banks = current_query.size_banks;
        new_query.start_slot = current_query.start_slot;
        new_query.size_slots = current_query.size_slots;
        let new_query = *new_query;
        self.bank_pool.for_each_bank_of(&new_query, |bank, _, amount| {
            bank.add_reference(scheduler, amount);
        });
        index
    }

    fn replicate_current_query_if_needed(&mut self, context: &mut QueryContext<'_>) {
        if self.pending_sync.is_empty() || !self.has_current_query {
            return;
        }
        let mut new_query = HostQueryBase::default();
        new_query.flags &= !QueryFlagBits::IS_ORPHAN;
        let index = self.build_query_of_current(context.scheduler, new_query);
        self.pending_flush_queries.push(index);
        context.uncommitted_operations.push(Operation::FinalizeSampleQuery(index));
    }

    fn obtain_buffer<const IS_RESOLVE: bool>(
        &mut self,
        memory_allocator: &MemoryAllocator,
        num_needed: usize,
    ) -> usize {
        // `Log2Ceil`
        let log_2 = 11.max(num_needed.next_power_of_two().ilog2() as usize);
        let table = if IS_RESOLVE { &mut self.resolve_table } else { &mut self.intermediary_table };
        if table[log_2] != 0 {
            return table[log_2] - 1;
        }
        let buffer = memory_allocator.create_buffer(
            &buffer_ci(
                SamplesQueryBank::QUERY_SIZE as u64 * (1 << log_2),
                vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::STORAGE_BUFFER,
            ),
            MemoryUsage::DeviceLocal,
        );
        self.buffers.push(buffer.expect("vmaCreateBuffer"));
        table[log_2] = self.buffers.len();
        self.buffers.len() - 1
    }

    fn copy_range(
        scheduler: &mut Scheduler,
        wait_on_last: bool,
        buffer: vk::Buffer,
        range: QueryCopyRange,
    ) {
        const QUERY_SIZE: u64 = SamplesQueryBank::QUERY_SIZE as u64;
        let QueryCopyRange { query_pool, start, amount, base_offset } = range;
        scheduler.request_outside_render_pass_operation_context();
        scheduler.record(move |cmdbuf| {
            let copy_query_pool_barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(buffer)
                .offset(base_offset as u64)
                .size(amount as u64 * QUERY_SIZE);

            if !wait_on_last || amount == 1 {
                cmdbuf.copy_query_pool_results(
                    query_pool,
                    start as u32,
                    amount as u32,
                    buffer,
                    base_offset as u64,
                    QUERY_SIZE,
                    vk::QueryResultFlags::WAIT | vk::QueryResultFlags::TYPE_64,
                );
            } else {
                let last = amount - 1;
                let last_offset = base_offset as u64 + last as u64 * QUERY_SIZE;
                cmdbuf.copy_query_pool_results(
                    query_pool,
                    (start + last) as u32,
                    1,
                    buffer,
                    last_offset,
                    QUERY_SIZE,
                    vk::QueryResultFlags::WAIT | vk::QueryResultFlags::TYPE_64,
                );
                // Orders the unwaited copy after the waited one.
                let waited_barrier = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(buffer)
                    .offset(last_offset)
                    .size(QUERY_SIZE);
                cmdbuf.pipeline_barrier_buffer(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &waited_barrier,
                );
                cmdbuf.copy_query_pool_results(
                    query_pool,
                    start as u32,
                    last as u32,
                    buffer,
                    base_offset as u64,
                    QUERY_SIZE,
                    vk::QueryResultFlags::TYPE_64,
                );
            }
            cmdbuf.pipeline_barrier_buffer(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &copy_query_pool_barrier,
            );
        });
    }
}

impl StreamerInterface for SamplesStreamer {
    fn state(&self) -> &StreamerState {
        &self.base.state
    }
    fn state_mut(&mut self) -> &mut StreamerState {
        &mut self.base.state
    }
    fn get_query(&mut self, id: usize) -> Option<&mut QueryBase> {
        self.base.get_query(id).map(|query| &mut **query)
    }

    /// `counter_started` is `has_started`, which the scheduler changes too.
    #[inline]
    fn counter_matches(&self, enabled: bool) -> bool {
        self.segments.samples_started() == enabled
    }

    fn start_counter(&mut self, context: &mut QueryContext<'_>) {
        self.settle(context);
        if self.segments.samples_started() {
            return;
        }

        self.reserve_host_query(context);

        let segments = self.segments.lock();
        let samples = &segments.samples;
        let (query_pool, query_index) = (samples.current_query_pool, samples.current_bank_slot);
        // `Settings::IsGPULevelHigh`: precise.
        context.scheduler.record(move |cmdbuf| {
            cmdbuf.begin_query(query_pool, query_index as u32, vk::QueryControlFlags::PRECISE);
        });
        self.segments.0.samples_started.store(true, Ordering::Release);
    }

    fn pause_counter(&mut self, context: &mut QueryContext<'_>) {
        if !self.segments.samples_started() {
            return;
        }
        self.segments
            .lock()
            .samples
            .pause_counter(&self.segments.0.samples_started, context.scheduler);
    }

    fn reset_counter(&mut self, context: &mut QueryContext<'_>) {
        self.settle(context);
        self.reset_counter_now(context);
    }

    fn close_counter(&mut self, context: &mut QueryContext<'_>) {
        self.segments.lock().samples.close_counter(
            &self.segments.0.samples_started,
            &self.segments.0.samples_bound_reset,
            context.scheduler,
        );
        self.settle(context);
    }

    fn has_pending_sync(&self) -> bool {
        !self.pending_sync.is_empty()
    }

    fn sync_writes(&mut self, context: &mut QueryContext<'_>, runtime: &mut ValueSync) {
        if self.sync_values_stash_count == 0 {
            return;
        }

        for i in 0..self.sync_values_stash_count {
            let base_src_buffer = *self.buffers[self.resolve_buffers[i]];
            runtime.sync_values(context, &self.sync_values_stash[i], base_src_buffer);
            self.sync_values_stash[i].clear();
        }

        self.sync_values_stash_count = 0;
    }

    fn presync_writes(&mut self, context: &mut QueryContext<'_>) {
        if self.pending_sync.is_empty() {
            return;
        }
        self.settle(context);
        self.pause_counter(context);
        let driver_id = context.device.get_driver_id();
        if is_tiler_query_driver(driver_id) {
            self.pending_sync.clear();
            self.reset_boundaries.clear();
            for stash in &mut self.sync_values_stash[..self.sync_values_stash_count] {
                stash.clear();
            }
            self.sync_values_stash_count = 0;
            return;
        }
        self.sync_values_stash[0].clear();
        self.sync_values_stash[1].clear();
        self.sync_values_stash_count = 1;
        self.resolve_buffers.clear();
        let resolve_buffer_index =
            self.obtain_buffer::<true>(context.memory_allocator, self.num_slots_used);
        self.resolve_buffers.push(resolve_buffer_index);
        let resolve_buffer = *self.buffers[resolve_buffer_index];
        // AMD's drivers wait on each query of a WAIT_BIT copy separately (3.8 us per query, ~5 ms
        // a frame in Ocarina), and Intel Windows' by about the same (3.1 us each: 220 us a copy,
        // 17-18 copies a frame, 2.7 ms measured on an Arc Xe3). Queries complete in order on the
        // queue, so waiting for the newest one is enough before copying the range without the wait.
        // Intel's Mesa drivers are left out: nothing measured them, and it needs its own check.
        let wait_on_last = driver_id == vk::DriverId::AMD_PROPRIETARY
            || driver_id == vk::DriverId::AMD_OPEN_SOURCE
            || driver_id == vk::DriverId::INTEL_PROPRIETARY_WINDOWS;

        let mut next_copy: Option<QueryCopyRange> = None;
        self.scan_ranges.clear();
        // The callbacks change the streamer that they read from, so index ranges into
        // `self.pending_sync` are collected into a reusable scratch Vec without per-range copies.
        let mut ranges = std::mem::take(&mut self.presync_ranges);
        ranges.clear();
        resolve_samples_query_index_ranges(
            &self.pending_sync,
            &self.reset_boundaries,
            self.has_current_query.then(|| self.base.slot_queries[self.current_query_id]),
            self.has_gpu_carry,
            |query_id| self.base.slot_queries[query_id],
            |report_range, coverage, packed_offset, read_carry, scan| {
                ranges.push((report_range, *coverage, packed_offset, read_carry, scan));
            },
        );
        for &(ref report_range, coverage, packed_offset, read_carry, scan) in &ranges {
            let mut copy_offset = packed_offset * SamplesQueryBank::QUERY_SIZE;
            self.bank_pool.for_each_bank_of(&coverage, |bank, start, count| {
                let pool = bank.get_inner_pool();
                if let Some(next_copy) = &mut next_copy
                    && next_copy.query_pool == pool
                    && next_copy.start + next_copy.amount == start
                {
                    next_copy.amount += count;
                } else {
                    let range = QueryCopyRange {
                        query_pool: pool,
                        start,
                        amount: count,
                        base_offset: copy_offset,
                    };
                    if let Some(done) = next_copy.replace(range) {
                        Self::copy_range(context.scheduler, wait_on_last, resolve_buffer, done);
                    }
                }
                copy_offset += count * SamplesQueryBank::QUERY_SIZE;
            });

            if scan && self.resolve_buffers.len() == 1 {
                let buffer =
                    self.obtain_buffer::<false>(context.memory_allocator, self.num_slots_used);
                self.resolve_buffers.push(buffer);
                self.sync_values_stash_count = 2;
            }
            if scan {
                self.scan_ranges.push(QueryScanRange {
                    start: packed_offset,
                    count: coverage.size_slots,
                    read_carry,
                });
            }
            let sync_values = &mut self.sync_values_stash[usize::from(scan)];
            for &report_id in &self.pending_sync[report_range.clone()] {
                let query = &mut self.base.slot_queries[report_id];
                if query.flags.has(QueryFlagBits::IS_REWRITTEN | QueryFlagBits::IS_INVALIDATED) {
                    continue;
                }
                query.flags |= QueryFlagBits::IS_HOST_SYNCED;
                sync_values.push(HostSyncValues {
                    address: query.guest_address,
                    size: SamplesQueryBank::QUERY_SIZE,
                    offset: (packed_offset + query.size_slots - 1) * SamplesQueryBank::QUERY_SIZE,
                });
            }
        }
        self.presync_ranges = ranges;
        if let Some(done) = next_copy {
            Self::copy_range(context.scheduler, wait_on_last, resolve_buffer, done);
        }
        for range in &self.scan_ranges {
            self.queries_prefix_scan_pass.run(
                context.scheduler,
                context.descriptor_pool,
                context.compute_pass_descriptor_queue,
                *self.accumulation_buffer,
                *self.buffers[self.resolve_buffers[1]],
                resolve_buffer,
                range.start,
                range.count,
                range.read_carry,
            );
        }

        // The render pass that the copies ended may have dropped the count.
        self.settle(context);
        self.has_gpu_carry = self.has_current_query;
        self.replicate_current_query_if_needed(context);
        context.uncommitted_operations.push(Operation::AmendSamplesState);
        self.abandon_current_query();
        self.num_slots_used = 0;
        self.reset_boundaries.clear();
        self.pending_sync.clear();
    }

    fn write_counter(
        &mut self,
        context: &mut QueryContext<'_>,
        address: DAddr,
        has_timestamp: bool,
        _value: u32,
        _subreport: Option<u32>,
    ) -> usize {
        self.settle(context);
        self.pause_counter(context);
        let mut new_query = HostQueryBase::default();
        new_query.guest_address = address;
        new_query.flags &= !QueryFlagBits::IS_ORPHAN;
        if has_timestamp {
            new_query.flags |= QueryFlagBits::HAS_TIMESTAMP;
        }
        if !self.has_current_query {
            new_query.flags |= QueryFlagBits::IS_FINAL_VALUE_SYNCED;
            return self.base.build_query(new_query);
        }
        let index = self.build_query_of_current(context.scheduler, new_query);
        self.pending_sync.push(index);
        self.pending_flush_queries.push(index);
        index
    }

    fn has_unsynced_queries(&self) -> bool {
        !self.pending_flush_queries.is_empty()
    }

    fn push_unsynced_queries(&mut self, context: &mut QueryContext<'_>) {
        self.settle(context);
        self.pause_counter(context);
        self.bank_pool.get_bank(self.current_bank_id).close();
        // A list the fencing thread is done with, with its capacity: a fence made with
        // reports pending grew a new one from nothing (~2,400 a second at Ocarina's water).
        let spare = self.spare_flush_queries.pop().unwrap_or_default();
        let queries = std::mem::replace(&mut self.pending_flush_queries, spare);
        self.pending_flush_sets.push_back(queries);
        self.pending_flush_ticks.push_back(context.scheduler.current_tick());
    }

    fn pop_unsynced_queries(&mut self, context: &mut QueryContext<'_>) {
        let mut current_flush_queries =
            self.pending_flush_sets.pop_front().expect("the queries of a fence");
        let written_tick = self.pending_flush_ticks.pop_front().expect("the tick of a fence");
        self.apply_banks_wide_op(&current_flush_queries, |bank, start, amount| {
            bank.sync(context.scheduler, start, amount, written_tick);
        });
        for &q in &current_flush_queries {
            let query = self.base.slot_queries[q];
            let mut total = 0u64;
            self.bank_pool.for_each_bank_of(&query, |bank, start, amount| {
                for &result in &bank.get_results()[start..start + amount] {
                    total = total.wrapping_add(result);
                }
            });
            let query = &mut self.base.slot_queries[q];
            query.value = total;
            query.flags |= QueryFlagBits::IS_FINAL_VALUE_SYNCED;
            trace_host_result(query, self.base.state.id, q, "occlusion");
        }
        current_flush_queries.clear();
        if self.spare_flush_queries.len() < Self::MAX_SPARE_FLUSH_QUERIES {
            self.spare_flush_queries.push(current_flush_queries);
        }
    }

    fn free(&mut self, query_id: usize) {
        let query = self.base.slot_queries[query_id];
        self.bank_pool.for_each_bank_of(&query, |bank, _, amount| bank.close_reference(amount));
        self.base.release_query(query_id);
    }
}

fn trace_host_result(query: &QueryBase, stream: usize, slot: usize, source: &str) {
    let trace = frame_trace::sample(Event::HostResult);
    if trace != 0 {
        log_info!(
            "DKB_QUERY host-result n={trace} device={:#x} stream={stream} slot={slot} value={:#x} flags={:#x} \
             source={source} pre_amend=true",
            query.guest_address,
            query.value,
            query.flags.0
        );
    }
}

// Transform feedback queries
struct TFBQueryBank {
    base: BankBase,
    index: usize,
    buffer: Buffer,
    last_used_tick: u64,
}

impl Deref for TFBQueryBank {
    type Target = BankBase;
    fn deref(&self) -> &BankBase {
        &self.base
    }
}
impl DerefMut for TFBQueryBank {
    fn deref_mut(&mut self) -> &mut BankBase {
        &mut self.base
    }
}

impl TFBQueryBank {
    const BANK_SIZE: usize = 1024;
    const QUERY_SIZE: usize = 4;

    fn new(memory_allocator: &MemoryAllocator, index: usize) -> Self {
        let buffer = memory_allocator
            .create_buffer(
                &buffer_ci(
                    (Self::QUERY_SIZE * Self::BANK_SIZE) as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                ),
                MemoryUsage::DeviceLocal,
            )
            .expect("vmaCreateBuffer");
        Self { base: BankBase::new(Self::BANK_SIZE), index, buffer, last_used_tick: 0 }
    }

    fn reset(&mut self) {
        assert_eq!(self.references(), 0);
        self.base.reset();
    }

    fn add_reference(&mut self, scheduler: &Scheduler, how_many: usize) {
        self.base.add_reference(how_many);
        self.last_used_tick = scheduler.current_tick();
    }

    fn is_dead(&self, scheduler: &Scheduler) -> bool {
        self.base.is_dead() && scheduler.is_free(self.last_used_tick)
    }

    fn sync(
        &self,
        scheduler: &mut Scheduler,
        stagging_buffer: &StagingBufferRef,
        extra_offset: vk::DeviceSize,
        start: usize,
        size: usize,
    ) {
        scheduler.request_outside_render_pass_operation_context();
        Scheduler::count_copy(1);
        let (buffer, dst_buffer) = (*self.buffer, stagging_buffer.buffer);
        scheduler.record(move |cmdbuf| {
            let copy = vk::BufferCopy {
                src_offset: (start * Self::QUERY_SIZE) as u64,
                dst_offset: extra_offset,
                size: (size * Self::QUERY_SIZE) as u64,
            };
            cmdbuf.copy_buffer(buffer, dst_buffer, &[copy]);
        });
    }

    fn get_index(&self) -> usize {
        self.index
    }

    fn get_buffer(&self) -> vk::Buffer {
        *self.buffer
    }
}

pub struct TFBCounterStreamer {
    base: SimpleStreamer<HostQueryBase>,
    segments: QuerySegments,

    bank_pool: BankPool<TFBQueryBank>,
    current_bank_id: usize,
    /// Whether `current_bank_id` names a bank (`current_bank` in C++).
    has_current_bank: bool,
    counters_buffer: Buffer,

    // syncing queue
    pending_sync: Vec<usize>,

    // flush levels
    pending_flush_queries: Vec<usize>,
    download_buffers: VecDeque<StagingBufferRef>,
    pending_flush_sets: VecDeque<Vec<usize>>,
    free_queue: Vec<StagingBufferRef>,

    // state machine
    last_queries: [DAddr; NUM_STREAMS],
    last_queries_stride: [usize; NUM_STREAMS],
    stream_to_slot: [usize; NUM_STREAMS],
    out_topology: PrimitiveTopology,
    patch_vertices: u32,
}

impl TFBCounterStreamer {
    fn new(id: usize, segments: QuerySegments, context: &mut QueryContext<'_>) -> Self {
        let mut counter_buffer_usage =
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        if context.device.is_ext_transform_feedback_supported() {
            counter_buffer_usage |= vk::BufferUsageFlags::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT;
        }
        let counters_buffer = context
            .memory_allocator
            .create_buffer(
                &buffer_ci((TFBQueryBank::QUERY_SIZE * NUM_STREAMS) as u64, counter_buffer_usage),
                MemoryUsage::DeviceLocal,
            )
            .expect("vmaCreateBuffer");
        {
            let mut segments = segments.lock();
            segments.tfb.counter_buffers.fill(*counters_buffer);
            for (i, offset) in segments.tfb.offsets.iter_mut().enumerate() {
                *offset = (i * TFBQueryBank::QUERY_SIZE) as u64;
            }
        }
        Self {
            base: SimpleStreamer::new(id),
            segments,
            bank_pool: BankPool::default(),
            current_bank_id: 0,
            has_current_bank: false,
            counters_buffer,
            pending_sync: Vec::new(),
            pending_flush_queries: Vec::new(),
            download_buffers: VecDeque::new(),
            pending_flush_sets: VecDeque::new(),
            free_queue: Vec::new(),
            last_queries: [0; NUM_STREAMS],
            last_queries_stride: [1; NUM_STREAMS],
            stream_to_slot: [INVALID_SLOT; NUM_STREAMS],
            out_topology: PrimitiveTopology::Points,
            patch_vertices: 1,
        }
    }

    fn get_last_query_stream(&self, stream: usize) -> Option<(DAddr, usize)> {
        if stream >= NUM_STREAMS {
            return None;
        }
        (self.last_queries[stream] != 0)
            .then(|| (self.last_queries[stream], self.last_queries_stride[stream]))
    }

    fn get_output_topology(&self) -> PrimitiveTopology {
        self.out_topology
    }

    fn get_patch_vertices(&self) -> u32 {
        self.patch_vertices
    }

    fn flush_begin_tfb(&mut self, context: &mut QueryContext<'_>) {
        if !context.device.is_ext_transform_feedback_supported() {
            return;
        }
        {
            let mut segments = self.segments.lock();
            if segments.tfb.has_flushed_end_pending {
                return;
            }
            segments.tfb.has_flushed_end_pending = true;
        }
        context.scheduler.note_transform_feedback();
        // The capture writes buffers a command hoisted before this pass could read.
        context.scheduler.close_hoist_slot();
        // Refresh buffers state before beginning transform feedback so counters are up-to-date
        self.update_buffers(context);
        let segments = self.segments.lock();
        let tfb = &segments.tfb;
        if !tfb.has_started || tfb.buffers_count == 0 {
            // No counter buffers available: begin without counters
            context.scheduler.record(|cmdbuf| cmdbuf.begin_transform_feedback_ext(0, 0, &[], &[]));
            return;
        }
        let total = tfb.buffers_count;
        let (counter_buffers, offsets) = (tfb.counter_buffers, tfb.offsets);
        context.scheduler.record(move |cmdbuf| {
            let counter_resume_barrier = memory_barrier(
                vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT,
                vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_READ_EXT,
            );
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT,
                vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT,
                vk::DependencyFlags::empty(),
                &counter_resume_barrier,
            );
            cmdbuf.begin_transform_feedback_ext(
                0,
                total as u32,
                &counter_buffers[..total],
                &offsets[..total],
            );
        });
    }

    fn update_buffers(&mut self, context: &mut QueryContext<'_>) {
        self.last_queries.fill(0);
        self.last_queries_stride.fill(1);
        self.stream_to_slot.fill(INVALID_SLOT);
        let mut segments = self.segments.lock();
        let tfb = &mut segments.tfb;
        tfb.streams_mask = 0; // reset previously recorded streams
        let Some(maxwell3d) = context.maxwell3d else { return };
        tfb.buffers_count = 0;
        self.out_topology = maxwell3d.draw_manager.draw_state.topology;
        self.patch_vertices = maxwell3d.regs.patch_vertices.max(1);
        if self.out_topology == PrimitiveTopology::Patches {
            match maxwell3d.regs.tessellation.params.output_primitives() {
                OutputPrimitives::Points => self.out_topology = PrimitiveTopology::Points,
                OutputPrimitives::Lines => self.out_topology = PrimitiveTopology::LineStrip,
                OutputPrimitives::Triangles_CW | OutputPrimitives::Triangles_CCW => {
                    self.out_topology = PrimitiveTopology::TriangleStrip;
                }
                _ => {}
            }
        }
        for i in 0..NUM_TRANSFORM_FEEDBACK_BUFFERS {
            let buffer = maxwell3d.regs.transform_feedback.buffers[i];
            if buffer.enable == 0 {
                continue;
            }
            tfb.buffers_count = tfb.buffers_count.max(i + 1);
            let control = maxwell3d.regs.transform_feedback.controls[i];
            let stream = control.stream as usize;
            if stream >= self.last_queries_stride.len() {
                log_warning!("TransformFeedback stream {stream} out of range");
                continue;
            }
            if tfb.streams_mask & (1 << stream) != 0 {
                continue;
            }
            self.last_queries_stride[stream] = control.stride as usize;
            self.stream_to_slot[stream] = i;
            tfb.streams_mask |= 1 << stream;
        }
    }

    fn produce_counter_buffer(
        &mut self,
        context: &mut QueryContext<'_>,
        slot_index: usize,
    ) -> (usize, usize) {
        if !self.has_current_bank || self.bank_pool.get_bank(self.current_bank_id).is_closed() {
            let memory_allocator = context.memory_allocator;
            self.current_bank_id = self.bank_pool.reserve_bank(
                &mut *context.scheduler,
                |bank, scheduler| bank.is_dead(scheduler),
                |bank, _| bank.reset(),
                |_, index| TFBQueryBank::new(memory_allocator, index),
            );
            self.has_current_bank = true;
        }
        let current_bank = self.bank_pool.get_bank(self.current_bank_id);
        let (_, slot) = current_bank.reserve();
        current_bank.add_reference(context.scheduler, 1);

        context.scheduler.request_outside_render_pass_operation_context();
        Scheduler::count_copy(1);
        let dst_buffer = current_bank.get_buffer();
        let (src_buffer, src_offset) = {
            let segments = self.segments.lock();
            (segments.tfb.counter_buffers[slot_index], segments.tfb.offsets[slot_index])
        };
        context.scheduler.record(move |cmdbuf| {
            let read_barrier = memory_barrier(
                vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT,
                vk::AccessFlags::TRANSFER_READ,
            );
            let write_barrier =
                memory_barrier(vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::MEMORY_READ);
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &read_barrier,
            );
            let copy = vk::BufferCopy {
                src_offset,
                dst_offset: (slot * TFBQueryBank::QUERY_SIZE) as u64,
                size: TFBQueryBank::QUERY_SIZE as u64,
            };
            cmdbuf.copy_buffer(src_buffer, dst_buffer, &[copy]);
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &write_barrier,
            );
        });
        (self.current_bank_id, slot)
    }
}

impl StreamerInterface for TFBCounterStreamer {
    fn state(&self) -> &StreamerState {
        &self.base.state
    }
    fn state_mut(&mut self) -> &mut StreamerState {
        &mut self.base.state
    }
    fn get_query(&mut self, id: usize) -> Option<&mut QueryBase> {
        self.base.get_query(id).map(|query| &mut **query)
    }
    fn free(&mut self, query_id: usize) {
        self.base.free(query_id);
    }

    fn start_counter(&mut self, context: &mut QueryContext<'_>) {
        if !context.device.is_ext_transform_feedback_supported() {
            return;
        }
        self.flush_begin_tfb(context);
        self.segments.lock().tfb.has_started = true;
    }

    fn pause_counter(&mut self, context: &mut QueryContext<'_>) {
        self.close_counter(context);
    }

    fn reset_counter(&mut self, context: &mut QueryContext<'_>) {
        self.close_counter(context);
    }

    fn close_counter(&mut self, context: &mut QueryContext<'_>) {
        self.segments.lock().tfb.close_counter(context.scheduler);
    }

    fn has_pending_sync(&self) -> bool {
        !self.pending_sync.is_empty()
    }

    fn sync_writes(&mut self, context: &mut QueryContext<'_>, runtime: &mut ValueSync) {
        self.close_counter(context);
        let mut sync_values_stash: HashMap<usize, Vec<HostSyncValues>> = HashMap::new();
        for q in std::mem::take(&mut self.pending_sync) {
            let query = &mut self.base.slot_queries[q];
            if query.flags.has(QueryFlagBits::IS_REWRITTEN | QueryFlagBits::IS_INVALIDATED) {
                continue;
            }
            query.flags |= QueryFlagBits::IS_HOST_SYNCED;
            sync_values_stash.entry(query.start_bank_id as usize).or_default().push(
                HostSyncValues {
                    address: query.guest_address,
                    size: TFBQueryBank::QUERY_SIZE,
                    offset: query.start_slot * TFBQueryBank::QUERY_SIZE,
                },
            );
        }
        for (bank_id, values) in sync_values_stash {
            let buffer = self.bank_pool.get_bank(bank_id).get_buffer();
            runtime.sync_values(context, &values, buffer);
        }
    }

    fn write_counter(
        &mut self,
        context: &mut QueryContext<'_>,
        address: DAddr,
        has_timestamp: bool,
        _value: u32,
        subreport: Option<u32>,
    ) -> usize {
        let index = self.base.build_query(HostQueryBase::default());
        let new_query = &mut self.base.slot_queries[index];
        new_query.guest_address = address;
        new_query.value = 0;
        new_query.flags &= !QueryFlagBits::IS_ORPHAN;
        if has_timestamp {
            new_query.flags |= QueryFlagBits::HAS_TIMESTAMP;
        }
        if !context.device.is_ext_transform_feedback_supported() {
            new_query.flags |= QueryFlagBits::IS_FINAL_VALUE_SYNCED;
            return index;
        }
        let Some(subreport) = subreport.map(|subreport| subreport as usize) else {
            new_query.flags |= QueryFlagBits::IS_FINAL_VALUE_SYNCED;
            return index;
        };
        if subreport >= NUM_STREAMS {
            new_query.flags |= QueryFlagBits::IS_FINAL_VALUE_SYNCED;
            return index;
        }
        self.last_queries[subreport] = address;
        if self.segments.lock().tfb.streams_mask & (1 << subreport) == 0 {
            new_query.flags |= QueryFlagBits::IS_FINAL_VALUE_SYNCED;
            return index;
        }
        let slot = self.stream_to_slot[subreport];
        if slot >= NUM_STREAMS {
            new_query.flags |= QueryFlagBits::IS_FINAL_VALUE_SYNCED;
            return index;
        }

        context.scheduler.request_outside_render_pass_operation_context();
        self.close_counter(context);
        let (bank_slot, data_slot) = self.produce_counter_buffer(context, slot);
        let new_query = &mut self.base.slot_queries[index];
        new_query.start_bank_id = bank_slot as u32;
        new_query.size_banks = 1;
        new_query.start_slot = data_slot;
        new_query.size_slots = 1;
        self.pending_sync.push(index);
        self.pending_flush_queries.push(index);
        index
    }

    fn has_unsynced_queries(&self) -> bool {
        !self.pending_flush_queries.is_empty()
    }

    fn push_unsynced_queries(&mut self, context: &mut QueryContext<'_>) {
        self.close_counter(context);
        let staging_ref = context.staging_pool.request(
            context.memory_allocator,
            context.scheduler,
            self.pending_flush_queries.len() * TFBQueryBank::QUERY_SIZE,
            MemoryUsage::Download,
            true,
        );
        let mut offset_base = staging_ref.offset;
        for &q in &self.pending_flush_queries {
            let query = self.base.slot_queries[q];
            let bank = self.bank_pool.get_bank(query.start_bank_id as usize);
            bank.sync(context.scheduler, &staging_ref, offset_base, query.start_slot, 1);
            offset_base += TFBQueryBank::QUERY_SIZE as u64;
            bank.close_reference(1);
        }
        context.scheduler.request_outside_render_pass_operation_context();
        context.scheduler.record(|cmdbuf| {
            let write_barrier = memory_barrier(
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            );
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::TRANSFER,
                PIPELINE_STAGE_HOST,
                vk::DependencyFlags::empty(),
                &write_barrier,
            );
        });

        for mut used in self.free_queue.drain(..) {
            context.staging_pool.free_deferred(&mut used);
        }
        self.download_buffers.push_back(staging_ref);
        self.pending_flush_sets.push_back(std::mem::take(&mut self.pending_flush_queries));
    }

    fn pop_unsynced_queries(&mut self, _context: &mut QueryContext<'_>) {
        let staging_ref = self.download_buffers.pop_front().expect("the download of a fence");
        let flushed_queries = self.pending_flush_sets.pop_front().expect("the queries of a fence");

        let mut offset_base = staging_ref.offset as usize;
        for q in flushed_queries {
            let bytes = &staging_ref.mapped_span()[offset_base..offset_base + 4];
            let result = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let query = &mut self.base.slot_queries[q];
            query.value = u64::from(result);
            query.flags |= QueryFlagBits::IS_FINAL_VALUE_SYNCED;
            trace_host_result(query, self.base.state.id, q, "transform-feedback");
            offset_base += TFBQueryBank::QUERY_SIZE;
        }

        self.free_queue.push(staging_ref);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PrimitivesQueryBase {
    base: QueryBase,
    stride: u64,
    dependant_address: DAddr,
    topology: PrimitiveTopology,
    patch_vertices: u32,
    dependant_index: usize,
    dependant_manage: bool,
}

impl PrimitivesQueryBase {
    fn new(has_timestamp: bool, address: DAddr) -> Self {
        let mut flags = QueryFlagBits::IS_HOST_MANAGED;
        if has_timestamp {
            flags |= QueryFlagBits::HAS_TIMESTAMP;
        }
        Self {
            base: QueryBase { guest_address: address, flags, value: 0 },
            stride: 0,
            dependant_address: 0,
            topology: PrimitiveTopology::Points,
            patch_vertices: 1,
            dependant_index: 0,
            dependant_manage: false,
        }
    }
}

impl Deref for PrimitivesQueryBase {
    type Target = QueryBase;
    fn deref(&self) -> &QueryBase {
        &self.base
    }
}
impl DerefMut for PrimitivesQueryBase {
    fn deref_mut(&mut self) -> &mut QueryBase {
        &mut self.base
    }
}
impl IsQuery for PrimitivesQueryBase {}

pub struct PrimitivesSucceededStreamer {
    base: SimpleStreamer<PrimitivesQueryBase>,
    // flush levels
    pending_flush_queries: Vec<usize>,
    pending_flush_sets: VecDeque<Vec<usize>>,
}

/// [`PrimitivesSucceededStreamer`] with the streamer that it has a reference to in C++.
struct PrimitivesSucceeded<'a> {
    streamer: &'a mut PrimitivesSucceededStreamer,
    tfb_streamer: &'a mut TFBCounterStreamer,
}

impl PrimitivesSucceededStreamer {
    fn new(id: usize, tfb_streamer: &mut TFBCounterStreamer) -> Self {
        let mut base = SimpleStreamer::new(id);
        base.state.make_dependent(&mut tfb_streamer.base.state);
        Self { base, pending_flush_queries: Vec::new(), pending_flush_sets: VecDeque::new() }
    }

    /// The number of primitives of `num_vertices` vertices.
    fn primitives(query: &PrimitivesQueryBase, num_vertices: u64) -> u64 {
        match query.topology {
            PrimitiveTopology::Points => num_vertices,
            PrimitiveTopology::Lines => num_vertices / 2,
            PrimitiveTopology::LineLoop => {
                if num_vertices > 1 {
                    num_vertices
                } else {
                    0
                }
            }
            PrimitiveTopology::LineStrip => num_vertices.saturating_sub(1),
            PrimitiveTopology::LinesAdjacency => num_vertices / 4,
            PrimitiveTopology::LineStripAdjacency => num_vertices.saturating_sub(3),
            PrimitiveTopology::Triangles => num_vertices / 3,
            PrimitiveTopology::TrianglesAdjacency => num_vertices / 6,
            PrimitiveTopology::TriangleFan | PrimitiveTopology::TriangleStrip => {
                num_vertices.saturating_sub(2)
            }
            PrimitiveTopology::TriangleStripAdjacency => num_vertices.saturating_sub(4) / 2,
            PrimitiveTopology::Quads => num_vertices / 4,
            PrimitiveTopology::QuadStrip => num_vertices.saturating_sub(2) / 2,
            PrimitiveTopology::Polygon => u64::from(num_vertices >= 3),
            PrimitiveTopology::Patches => num_vertices / u64::from(query.patch_vertices.max(1)),
            _ => num_vertices,
        }
    }
}

impl StreamerInterface for PrimitivesSucceeded<'_> {
    fn state(&self) -> &StreamerState {
        &self.streamer.base.state
    }
    fn state_mut(&mut self) -> &mut StreamerState {
        &mut self.streamer.base.state
    }
    fn get_query(&mut self, id: usize) -> Option<&mut QueryBase> {
        self.streamer.base.get_query(id).map(|query| &mut **query)
    }
    fn free(&mut self, query_id: usize) {
        self.streamer.base.free(query_id);
    }

    fn reset_counter(&mut self, context: &mut QueryContext<'_>) {
        self.tfb_streamer.reset_counter(context);
    }

    fn write_counter(
        &mut self,
        context: &mut QueryContext<'_>,
        address: DAddr,
        has_timestamp: bool,
        value: u32,
        subreport_: Option<u32>,
    ) -> usize {
        // C++ builds the query without the address and sets it after.
        let index =
            self.streamer.base.build_query(PrimitivesQueryBase::new(has_timestamp, address));
        let new_query = &mut self.streamer.base.slot_queries[index];
        let Some(subreport) = subreport_.map(|subreport| subreport as usize) else {
            new_query.flags |= QueryFlagBits::IS_FINAL_VALUE_SYNCED;
            return index;
        };
        let dependant_address_opt = self.tfb_streamer.get_last_query_stream(subreport);
        let mut must_manage_dependance = false;
        new_query.topology = self.tfb_streamer.get_output_topology();
        new_query.patch_vertices = self.tfb_streamer.get_patch_vertices();
        if let Some((dep_address, stride)) = dependant_address_opt {
            new_query.dependant_address = dep_address;
            new_query.stride = stride as u64;
        } else {
            new_query.dependant_index =
                self.tfb_streamer.write_counter(context, address, has_timestamp, value, subreport_);
            let dependant_query =
                &mut self.tfb_streamer.base.slot_queries[new_query.dependant_index];
            dependant_query.flags |= QueryFlagBits::IS_INVALIDATED;
            must_manage_dependance = true;
            if dependant_query.flags.has(QueryFlagBits::IS_FINAL_VALUE_SYNCED) {
                new_query.value = 0;
                new_query.flags |= QueryFlagBits::IS_FINAL_VALUE_SYNCED;
                self.tfb_streamer.free(new_query.dependant_index);
                return index;
            }
            new_query.stride = 1;
            if let Some(maxwell3d) = context.maxwell3d {
                new_query.patch_vertices = maxwell3d.regs.patch_vertices.max(1);
                for i in 0..NUM_TRANSFORM_FEEDBACK_BUFFERS {
                    if maxwell3d.regs.transform_feedback.buffers[i].enable == 0 {
                        continue;
                    }
                    let control = maxwell3d.regs.transform_feedback.controls[i];
                    if control.stream as usize != subreport {
                        continue;
                    }
                    new_query.stride = u64::from(control.stride);
                    break;
                }
            }
        }

        new_query.dependant_manage = must_manage_dependance;
        self.streamer.pending_flush_queries.push(index);
        index
    }

    fn has_unsynced_queries(&self) -> bool {
        !self.streamer.pending_flush_queries.is_empty()
    }

    fn push_unsynced_queries(&mut self, _context: &mut QueryContext<'_>) {
        let queries = std::mem::take(&mut self.streamer.pending_flush_queries);
        self.streamer.pending_flush_sets.push_back(queries);
    }

    fn pop_unsynced_queries(&mut self, context: &mut QueryContext<'_>) {
        let flushed_queries =
            self.streamer.pending_flush_sets.pop_front().expect("the queries of a fence");

        for q in flushed_queries {
            let query = &mut self.streamer.base.slot_queries[q];
            if query.flags.has(QueryFlagBits::IS_FINAL_VALUE_SYNCED) {
                continue;
            }

            query.flags |= QueryFlagBits::IS_FINAL_VALUE_SYNCED;
            // Protect against stride == 0 (avoid divide-by-zero). Use fallback stride=1 and warn.
            let safe_stride = query.stride.max(1);
            if query.stride == 0 {
                log_warning!(
                    "TransformFeedback query has stride 0; using 1 to avoid div-by-zero (addr={:#x})",
                    query.dependant_address
                );
            }
            let num_vertices = if query.dependant_manage {
                let dependant_query = &self.tfb_streamer.base.slot_queries[query.dependant_index];
                let num_vertices = dependant_query.value / safe_stride;
                self.tfb_streamer.free(query.dependant_index);
                num_vertices
            } else {
                u64::from(context.device_memory.read_u32(query.dependant_address)) / safe_stride
            };
            query.value = PrimitivesSucceededStreamer::primitives(query, num_vertices);
        }
    }
}

/// The scratch lists of `QueryCacheRuntime::SyncValues`.
#[derive(Default)]
pub struct ValueSync {
    little_cache: Vec<(DAddr, DAddr)>,
    buffers_to_upload_to: Vec<(vk::Buffer, vk::DeviceSize)>,
    redirect_cache: Vec<usize>,
    copies_setup: Vec<Vec<vk::BufferCopy>>,
    /// 4 KiB page -> `(vk::Buffer, page_offset)` pre-resolved by `GPUBack` for unlent query
    /// reports so `GPURender` can execute `sync_values` without touching `BufferCache`.
    pre_resolved_buffers: crate::common::page_hash::PageMap<DAddr, (vk::Buffer, vk::DeviceSize)>,
    last_pre_resolved: (DAddr, vk::Buffer, vk::DeviceSize),
    last_pre_resolved_valid: bool,
}

pub struct QueryCacheRuntime {
    // Streamers
    guest_streamer: GuestStreamer,
    sample_streamer: SamplesStreamer,
    tfb_streamer: TFBCounterStreamer,
    primitives_succeeded_streamer: PrimitivesSucceededStreamer,
    primitives_needed_minus_succeeded_streamer: StubStreamer,

    value_sync: ValueSync,

    // Host conditional rendering data
    conditional_resolve_pass: Option<ConditionalRenderingResolvePass>,
    hcr_resolve_buffer: Buffer,
    hcr_setup: HcrSetup,
    hcr_buffer: vk::Buffer,
    hcr_offset: vk::DeviceSize,
    segments: QuerySegments,
}

/// `VkConditionalRenderingBeginInfoEXT`
#[derive(Clone, Copy, Default)]
struct HcrSetup {
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    flags: vk::ConditionalRenderingFlagsEXT,
}

/// `QueryCacheParams`, and the only query cache there is.
pub type QueryCache = QueryCacheBase;

impl QueryCacheRuntime {
    pub fn new(context: &mut QueryContext<'_>) -> Self {
        let segments = QuerySegments::new();
        let sample_streamer = SamplesStreamer::new(
            QueryType::ZPassPixelCount64.0 as usize,
            segments.clone(),
            context,
        );
        let mut tfb_streamer = TFBCounterStreamer::new(
            QueryType::StreamingByteCount.0 as usize,
            segments.clone(),
            context,
        );
        let primitives_succeeded_streamer = PrimitivesSucceededStreamer::new(
            QueryType::StreamingPrimitivesSucceeded.0 as usize,
            &mut tfb_streamer,
        );

        let mut hcr_buffer_usage =
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER;
        let mut conditional_resolve_pass = None;
        if context.device.is_ext_conditional_rendering() {
            conditional_resolve_pass = Some(ConditionalRenderingResolvePass::new(
                context.device,
                context.scheduler,
                context.descriptor_pool,
                context.compute_pass_descriptor_queue,
            ));
            hcr_buffer_usage |= vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT;
        }
        let hcr_resolve_buffer = context
            .memory_allocator
            .create_buffer(&buffer_ci(4, hcr_buffer_usage), MemoryUsage::DeviceLocal)
            .expect("vmaCreateBuffer");
        Self {
            guest_streamer: GuestStreamer::new(QueryType::Payload.0 as usize),
            sample_streamer,
            tfb_streamer,
            primitives_succeeded_streamer,
            primitives_needed_minus_succeeded_streamer: StubStreamer::new(
                QueryType::StreamingPrimitivesNeededMinusSucceeded.0 as usize,
                0,
            ),
            value_sync: ValueSync::default(),
            conditional_resolve_pass,
            hcr_resolve_buffer,
            hcr_setup: HcrSetup::default(),
            hcr_buffer: vk::Buffer::null(),
            hcr_offset: 0,
            segments,
        }
    }

    /// What the scheduler is given as the query cache.
    pub fn segments(&self) -> &QuerySegments {
        &self.segments
    }

    pub fn end_host_conditional_rendering(&mut self, context: &mut QueryContext<'_>) {
        if !self.segments.hcr_is_set() {
            self.hcr_buffer = vk::Buffer::null();
            self.hcr_offset = 0;
            return;
        }
        let _guard = self.segments.lock();
        pause_host_conditional_rendering(&self.segments.0, context.scheduler);
        self.segments.0.hcr_is_set.store(false, Ordering::Release);
        self.segments.0.hcr_is_running.store(false, Ordering::Release);
        self.hcr_buffer = vk::Buffer::null();
        self.hcr_offset = 0;
    }

    pub fn pause_host_conditional_rendering(&mut self, context: &mut QueryContext<'_>) {
        if !self.segments.hcr_is_set() {
            return;
        }
        let _guard = self.segments.lock();
        pause_host_conditional_rendering(&self.segments.0, context.scheduler);
    }

    pub fn resume_host_conditional_rendering(&mut self, context: &mut QueryContext<'_>) {
        if !self.segments.hcr_is_set() || self.segments.hcr_is_running() {
            return;
        }
        let _guard = self.segments.lock();
        if !self.segments.0.hcr_is_set.load(Ordering::Relaxed) {
            return;
        }
        if !self.segments.0.hcr_is_running.load(Ordering::Relaxed) {
            let setup = self.hcr_setup;
            context.scheduler.record(move |cmdbuf| {
                cmdbuf.begin_conditional_rendering_ext(
                    &vk::ConditionalRenderingBeginInfoEXT::default()
                        .buffer(setup.buffer)
                        .offset(setup.offset)
                        .flags(setup.flags),
                );
            });
            self.segments.0.hcr_is_running.store(true, Ordering::Release);
        }
    }

    #[inline]
    #[must_use]
    pub fn is_host_conditional_rendering_set(&self) -> bool {
        self.segments.hcr_is_set()
    }

    /// Sets the condition up, and goes on with it when one was running.
    fn set_hcr(&mut self, context: &mut QueryContext<'_>, was_running: bool, setup: HcrSetup) {
        self.hcr_setup = setup;
        {
            let _guard = self.segments.lock();
            self.segments.0.hcr_is_set.store(true, Ordering::Release);
            self.segments.0.hcr_is_running.store(false, Ordering::Release);
        }
        if was_running {
            self.resume_host_conditional_rendering(context);
        }
    }

    fn host_conditional_rendering_compare_value_impl(
        &mut self,
        context: &mut QueryContext<'_>,
        object: LookupData,
        is_equal: bool,
    ) {
        (self.hcr_buffer, self.hcr_offset) = context.obtain_cpu_buffer(object.address, 8);
        if self.is_host_conditional_rendering_set()
            && self.hcr_setup.buffer == self.hcr_buffer
            && self.hcr_setup.offset == self.hcr_offset
        {
            return;
        }
        let was_running = self.segments.hcr_is_running();
        if was_running {
            self.pause_host_conditional_rendering(context);
        }
        let setup = HcrSetup {
            buffer: self.hcr_buffer,
            offset: self.hcr_offset,
            flags: if is_equal {
                vk::ConditionalRenderingFlagsEXT::INVERTED
            } else {
                vk::ConditionalRenderingFlagsEXT::empty()
            },
        };
        self.set_hcr(context, was_running, setup);
    }

    fn host_conditional_rendering_compare_bc_impl(
        &mut self,
        context: &mut QueryContext<'_>,
        address: DAddr,
        is_equal: bool,
        compare_to_zero: bool,
    ) {
        let resolve_size = if compare_to_zero { 8 } else { 24 };
        let (to_resolve, to_resolve_offset) = context.obtain_cpu_buffer(address, resolve_size);
        let was_running = self.segments.hcr_is_running();
        if was_running {
            self.pause_host_conditional_rendering(context);
        }
        let resolve_buffer = *self.hcr_resolve_buffer;
        self.conditional_resolve_pass
            .as_mut()
            .expect("the device has conditional rendering")
            .resolve(
                context.scheduler,
                context.descriptor_pool,
                context.compute_pass_descriptor_queue,
                resolve_buffer,
                to_resolve,
                to_resolve_offset as u32,
                compare_to_zero,
            );
        let setup = HcrSetup {
            buffer: resolve_buffer,
            offset: 0,
            flags: if is_equal {
                vk::ConditionalRenderingFlagsEXT::empty()
            } else {
                vk::ConditionalRenderingFlagsEXT::INVERTED
            },
        };
        self.set_hcr(context, was_running, setup);
    }

    /// Executes host conditional rendering strictly on `"GPURender"` using a buffer handle and
    /// offset already resolved and synchronized on `"draws"`, without touching `BufferCache`.
    pub fn begin_host_conditional_rendering_pre_resolved(
        &mut self,
        context: &mut QueryContext<'_>,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        is_equal: bool,
        compare_to_zero: bool,
        direct: bool,
    ) {
        if direct {
            self.hcr_buffer = buffer;
            self.hcr_offset = offset;
            if self.is_host_conditional_rendering_set()
                && self.hcr_setup.buffer == self.hcr_buffer
                && self.hcr_setup.offset == self.hcr_offset
            {
                return;
            }
            let was_running = self.segments.hcr_is_running();
            if was_running {
                self.pause_host_conditional_rendering(context);
            }
            let setup = HcrSetup {
                buffer: self.hcr_buffer,
                offset: self.hcr_offset,
                flags: if is_equal {
                    vk::ConditionalRenderingFlagsEXT::INVERTED
                } else {
                    vk::ConditionalRenderingFlagsEXT::empty()
                },
            };
            self.set_hcr(context, was_running, setup);
            return;
        }
        let was_running = self.segments.hcr_is_running();
        if was_running {
            self.pause_host_conditional_rendering(context);
        }
        let resolve_buffer = *self.hcr_resolve_buffer;
        self.conditional_resolve_pass
            .as_mut()
            .expect("the device has conditional rendering")
            .resolve(
                context.scheduler,
                context.descriptor_pool,
                context.compute_pass_descriptor_queue,
                resolve_buffer,
                buffer,
                offset as u32,
                compare_to_zero,
            );
        let setup = HcrSetup {
            buffer: resolve_buffer,
            offset: 0,
            flags: if is_equal {
                vk::ConditionalRenderingFlagsEXT::empty()
            } else {
                vk::ConditionalRenderingFlagsEXT::INVERTED
            },
        };
        self.set_hcr(context, was_running, setup);
    }

    fn trace_conditional_rendering(
        &self,
        context: &QueryContext<'_>,
        path: &str,
        handled: bool,
        address: DAddr,
        address_2: DAddr,
    ) {
        let trace = frame_trace::sample(Event::VulkanCondition);
        if trace == 0 {
            return;
        }
        let (gpu, mode) = context.maxwell3d.map_or((0, 0), |engine| {
            let render_enable = &engine.regs.render_enable;
            (render_enable.address(), render_enable.mode.0)
        });
        let hcr_is_set = self.is_host_conditional_rendering_set();
        log_info!(
            "DKB_CONDITION vulkan n={trace} gpu={gpu:#x} mode={mode} device={address:#x}/{address_2:#x} path={path} \
             handled={handled} hcr_set={hcr_is_set} decision={} predicate=unknown inverted={}",
            if !handled {
                "cpu-fallback"
            } else if hcr_is_set {
                "GPU-deferred"
            } else {
                "execute-bypass"
            },
            hcr_is_set && self.hcr_setup.flags.contains(vk::ConditionalRenderingFlagsEXT::INVERTED)
        );
    }

    pub fn host_conditional_rendering_compare_value(
        &mut self,
        context: &mut QueryContext<'_>,
        object_1: LookupData,
        _qc_dirty: bool,
    ) -> bool {
        if !context.device.is_ext_conditional_rendering() {
            self.trace_conditional_rendering(
                context,
                "extension-unavailable",
                false,
                object_1.address,
                0,
            );
            return false;
        }
        self.host_conditional_rendering_compare_bc_impl(context, object_1.address, true, true);
        self.trace_conditional_rendering(context, "resolve-zero", true, object_1.address, 0);
        true
    }

    pub fn host_conditional_rendering_compare_values(
        &mut self,
        context: &mut QueryContext<'_>,
        object_1: LookupData,
        object_2: LookupData,
        qc_dirty: bool,
        equal_check: bool,
    ) -> bool {
        let trace = |runtime: &Self, context: &QueryContext<'_>, path: &str, handled: bool| {
            runtime.trace_conditional_rendering(
                context,
                path,
                handled,
                object_1.address,
                object_2.address,
            );
        };
        if !context.device.is_ext_conditional_rendering() {
            trace(self, context, "extension-unavailable", false);
            return false;
        }

        let objects = [object_1, object_2];
        let is_in_qc = objects.map(|object| object.found_query.is_some());
        let mut is_in_bc = [false; 2];
        let mut is_in_ac = [false; 2];
        for i in 0..2 {
            is_in_bc[i] = !is_in_qc[i]
                && context.buffer_cache().is_region_gpu_modified(objects[i].address, 8);
            is_in_ac[i] = is_in_qc[i] || is_in_bc[i];
        }

        if !is_in_ac[0] && !is_in_ac[1] {
            self.end_host_conditional_rendering(context);
            trace(self, context, "uncached", false);
            return false;
        }

        if !qc_dirty && !is_in_bc[0] && !is_in_bc[1] {
            self.end_host_conditional_rendering(context);
            trace(self, context, "guest-synchronized", false);
            return false;
        }

        // Below High accuracy Intel's Windows driver takes this way too. The accuracy is High.
        if is_tiler_query_driver(context.device.get_driver_id()) {
            self.end_host_conditional_rendering(context);
            trace(self, context, "driver-bypass", true);
            return true;
        }

        for i in 0..2 {
            let is_null = !is_in_ac[i] && context.device_memory.read_u64(objects[i].address) == 0;
            if is_null {
                let j = (i + 1) % 2;
                self.host_conditional_rendering_compare_value_impl(
                    context,
                    objects[j],
                    equal_check,
                );
                trace(self, context, if i == 0 { "initial-zero" } else { "current-zero" }, true);
                return true;
            }
        }

        if !is_in_bc[0] && !is_in_bc[1] {
            self.end_host_conditional_rendering(context);
            trace(self, context, "query-cache-bypass", true);
            return true;
        }
        self.host_conditional_rendering_compare_bc_impl(
            context,
            object_1.address,
            equal_check,
            false,
        );
        trace(self, context, "resolve-compare", true);
        true
    }

    /// `GetStreamerInterface`: calls `func` with the streamer of a query type, and with what `SyncValues` keeps.
    pub fn with_streamer_interface<R>(
        &mut self,
        query_type: QueryType,
        func: impl FnOnce(&mut dyn StreamerInterface, &mut ValueSync) -> R,
    ) -> Option<R> {
        let value_sync = &mut self.value_sync;
        match query_type {
            QueryType::Payload => Some(func(&mut self.guest_streamer, value_sync)),
            QueryType::ZPassPixelCount64 => Some(func(&mut self.sample_streamer, value_sync)),
            QueryType::StreamingByteCount => Some(func(&mut self.tfb_streamer, value_sync)),
            QueryType::StreamingPrimitivesNeeded
            | QueryType::VtgPrimitivesOut
            | QueryType::StreamingPrimitivesSucceeded => Some(func(
                &mut PrimitivesSucceeded {
                    streamer: &mut self.primitives_succeeded_streamer,
                    tfb_streamer: &mut self.tfb_streamer,
                },
                value_sync,
            )),
            QueryType::StreamingPrimitivesNeededMinusSucceeded => {
                Some(func(&mut self.primitives_needed_minus_succeeded_streamer, value_sync))
            }
            _ => None,
        }
    }

    #[inline]
    pub fn register_pre_resolved_buffer(
        &mut self,
        page_base: DAddr,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
    ) {
        if self.value_sync.last_pre_resolved_valid
            && self.value_sync.last_pre_resolved == (page_base, buffer, offset)
        {
            return;
        }
        self.value_sync.last_pre_resolved = (page_base, buffer, offset);
        self.value_sync.last_pre_resolved_valid = true;
        self.value_sync.pre_resolved_buffers.insert(page_base, (buffer, offset));
    }

    pub fn clear_pre_resolved_buffers(&mut self) {
        self.value_sync.pre_resolved_buffers.clear();
        self.value_sync.last_pre_resolved_valid = false;
    }

    #[inline]
    pub(crate) fn reset_samples_state(&mut self) {
        let state = &mut self.sample_streamer.base.state;
        state.amend_value = 0;
        state.accumulation_value = 0;
    }

    #[inline]
    pub(crate) fn finalize_sample_query(&mut self, index: usize) {
        let streamer = &mut self.sample_streamer;
        let amend_value = streamer.get_amend_value();
        let query = &mut streamer.base.slot_queries[index];
        query.value = query.value.wrapping_add(amend_value);
        let value = query.value;
        streamer.set_accumulation_value(value);
        streamer.free(index);
    }

    #[inline]
    pub(crate) fn amend_samples_state(&mut self) {
        let state = &mut self.sample_streamer.base.state;
        state.amend_value = state.accumulation_value;
    }

    pub fn barriers(&mut self, context: &mut QueryContext<'_>, is_prebarrier: bool) {
        context.scheduler.request_outside_render_pass_operation_context();
        if is_prebarrier {
            context.scheduler.record(|cmdbuf| {
                let read_barrier = memory_barrier(
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                );
                cmdbuf.pipeline_barrier_memory(
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &read_barrier,
                );
            });
        } else {
            context.scheduler.record(|cmdbuf| {
                let write_barrier = memory_barrier(
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                );
                cmdbuf.pipeline_barrier_memory(
                    vk::PipelineStageFlags::TRANSFER,
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER_HOST,
                    vk::DependencyFlags::empty(),
                    &write_barrier,
                );
            });
        }
    }
}

#[derive(Clone, Copy)]
struct InlineUpdate {
    buffer: vk::Buffer,
    offset: u64,
    value: u64,
    size: u32,
}

#[derive(Clone, Copy)]
struct DstCopyGroup {
    dst: vk::Buffer,
    first: u32,
    count: u32,
}

impl ValueSync {
    /// `QueryCacheRuntime::SyncValues`. The streamers call it, which are beside it in the runtime.
    pub fn sync_values<SyncValuesType: SyncValue>(
        &mut self,
        context: &mut QueryContext<'_>,
        values: &[SyncValuesType],
        base_src_buffer: vk::Buffer,
    ) {
        if values.is_empty() {
            return;
        }
        self.redirect_cache.clear();
        self.little_cache.clear();
        let has_buffer_cache = context.buffer_cache.is_some();
        let mut total_size = 0u64;
        for sync_val in values {
            total_size += sync_val.size();
            let base = sync_val.address() & !(DEVICE_PAGESIZE - 1);
            let base_end = base + DEVICE_PAGESIZE;
            if let Some(back) = self.little_cache.last_mut() {
                if base >= back.0 && base_end <= back.1 {
                    continue;
                }
                if has_buffer_cache && back.1 == base {
                    back.1 = base_end;
                    continue;
                }
            }
            self.little_cache.push((base, base_end));
        }
        if self.little_cache.len() > 1 {
            self.little_cache.sort_unstable_by_key(|range| range.0);
            if has_buffer_cache {
                let mut out = 0;
                for i in 1..self.little_cache.len() {
                    if self.little_cache[i].0 <= self.little_cache[out].1 {
                        self.little_cache[out].1 =
                            self.little_cache[out].1.max(self.little_cache[i].1);
                    } else {
                        out += 1;
                        self.little_cache[out] = self.little_cache[i];
                    }
                }
                self.little_cache.truncate(out + 1);
            } else {
                self.little_cache.dedup();
            }
        }
        self.redirect_cache.reserve(values.len());
        for sync_val in values {
            let base = sync_val.address() & !(DEVICE_PAGESIZE - 1);
            let idx = if self.little_cache.len() <= 4 {
                self.little_cache
                    .iter()
                    .position(|range| base >= range.0 && base < range.1)
                    .unwrap_or(self.little_cache.len())
            } else {
                self.little_cache.partition_point(|range| range.1 <= base)
            };
            self.redirect_cache.push(idx);
        }

        // Vulkan part.
        if has_buffer_cache {
            let little_cache = &self.little_cache;
            let buffers_to_upload_to = &mut self.buffers_to_upload_to;
            let (buffer_cache, mut runtime) = context.buffers();
            buffer_cache.buffer_operations(&mut runtime, |buffer_cache, runtime| {
                buffers_to_upload_to.clear();
                for pair in little_cache {
                    let (buffer, offset) = buffer_cache.obtain_cpu_buffer(
                        runtime,
                        pair.0,
                        (pair.1 - pair.0) as u32,
                        ObtainBufferSynchronize::FullSynchronize,
                        ObtainBufferOperation::DoNothing,
                    );
                    buffers_to_upload_to
                        .push((buffer_cache.get_buffer(buffer).handle(), u64::from(offset)));
                }
            });
            // The copies below are GPU writes the buffer cache doesn't record: reads taken before
            // them must not keep the bytes they downloaded as the newest.
            for value in values {
                context.buffer_cache().outdate_read_downloads(value.address(), value.size());
            }
        } else {
            self.buffers_to_upload_to.clear();
            for pair in &self.little_cache {
                let &(buffer, offset) = self
                    .pre_resolved_buffers
                    .get(&pair.0)
                    .expect("GPURender query sync page must be pre-resolved");
                self.buffers_to_upload_to.push((buffer, offset));
            }
        }

        let dst_offset_of = |sync: &Self, i: usize| {
            let which = sync.redirect_cache[i];
            sync.buffers_to_upload_to[which].1 + values[i].address() - sync.little_cache[which].0
        };
        if SyncValuesType::GENERATES_BASE_BUFFER {
            const MAX_INLINE_UPDATES: usize = 16;
            let mut use_update_buffer = values.len() <= MAX_INLINE_UPDATES;
            let mut updates: Vec<InlineUpdate> = Vec::with_capacity(MAX_INLINE_UPDATES);
            if use_update_buffer {
                for (i, value) in values.iter().enumerate() {
                    let buffer = self.buffers_to_upload_to[self.redirect_cache[i]].0;
                    let dst_offset = dst_offset_of(self, i);
                    let size = value.size();
                    if dst_offset & 3 != 0 || size == 0 || size & 3 != 0 || size > 8 {
                        use_update_buffer = false;
                        break;
                    }
                    let dst_end = dst_offset + size;
                    if updates.iter().any(|prev| {
                        prev.buffer == buffer
                            && dst_offset < prev.offset + u64::from(prev.size)
                            && prev.offset < dst_end
                    }) {
                        use_update_buffer = false;
                        break;
                    }
                    updates.push(InlineUpdate {
                        buffer,
                        offset: dst_offset,
                        value: value.value(),
                        size: size as u32,
                    });
                }
            }
            if use_update_buffer {
                context.scheduler.request_outside_render_pass_operation_context();
                context.scheduler.record(move |cmdbuf| {
                    for u in &updates {
                        let value = u.value.to_le_bytes();
                        cmdbuf.update_buffer(u.buffer, u.offset, &value[..u.size as usize]);
                    }
                });
                return;
            }
        }

        let num_dst = self.buffers_to_upload_to.len();
        if self.copies_setup.len() < num_dst {
            self.copies_setup.resize_with(num_dst, Vec::new);
        }
        for copies in &mut self.copies_setup[..num_dst] {
            copies.clear();
        }
        let src_buffer = if SyncValuesType::GENERATES_BASE_BUFFER {
            let mut reference = context.staging_pool.request(
                context.memory_allocator,
                context.scheduler,
                total_size as usize,
                MemoryUsage::Upload,
                false,
            );
            let current_offset = reference.offset;
            let mut accumulated_size = 0u64;
            for (i, value) in values.iter().enumerate() {
                let copy = vk::BufferCopy {
                    src_offset: current_offset + accumulated_size,
                    dst_offset: dst_offset_of(self, i),
                    size: value.size(),
                };
                self.copies_setup[self.redirect_cache[i]].push(copy);
                let begin = accumulated_size as usize;
                let bytes = value.value().to_le_bytes();
                reference.mapped_span_mut()[begin..begin + value.size() as usize]
                    .copy_from_slice(&bytes[..value.size() as usize]);
                accumulated_size += value.size();
            }
            reference.buffer
        } else {
            for (i, value) in values.iter().enumerate() {
                let copy = vk::BufferCopy {
                    src_offset: value.offset(),
                    dst_offset: dst_offset_of(self, i),
                    size: value.size(),
                };
                self.copies_setup[self.redirect_cache[i]].push(copy);
            }
            base_src_buffer
        };

        let mut dst_groups: Vec<DstCopyGroup> = Vec::with_capacity(num_dst);
        let mut flat_copies: Vec<vk::BufferCopy> = Vec::with_capacity(values.len());
        for i in 0..num_dst {
            let group_copies = &self.copies_setup[i];
            if group_copies.is_empty() {
                continue;
            }
            let first = flat_copies.len() as u32;
            if group_copies.len() <= 1 {
                flat_copies.push(group_copies[0]);
            } else {
                flat_copies.extend(non_overlapping_query_copies(group_copies));
            }
            dst_groups.push(DstCopyGroup {
                dst: self.buffers_to_upload_to[i].0,
                first,
                count: flat_copies.len() as u32 - first,
            });
        }

        context.scheduler.request_outside_render_pass_operation_context();
        Scheduler::count_copy(dst_groups.len() as u64);
        context.scheduler.record(move |cmdbuf| {
            for g in &dst_groups {
                let copies = &flat_copies[g.first as usize..(g.first + g.count) as usize];
                cmdbuf.copy_buffer(src_buffer, g.dst, copies);
            }
        });
    }
}
