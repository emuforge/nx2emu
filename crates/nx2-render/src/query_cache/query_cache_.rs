//! `video_core/query_cache/query_cache` (.h) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::LazyLock;

use nx2_gpu::engines::maxwell_3d::Maxwell3D;
use nx2_gpu::engines::maxwell_3d::regs::render_enable;

use crate::cache_types::{DAddr, DEVICE_PAGEBITS, DEVICE_PAGEMASK, GPUVAddr, VAddr};
use crate::memory_manager::MemoryManager;
use crate::query_cache::frame_trace::{self, Event};
use crate::query_cache::query_base::{GuestQuery, QueryBase, QueryFlagBits};
use crate::query_cache::query_cache_base::{LookupData, QueryCacheBase, QueryLocation};
use crate::query_cache::query_stream::{SimpleStreamer, StreamerInterface, StreamerState};
use crate::query_cache::types::{ComparisonMode, QueryPropertiesFlags, QueryType};
use crate::rasterizer_interface::{
    G_SIGNALING_QUERY_REPORT_FENCE, Operation, read_downloads_may_cover,
};
use crate::renderer_vulkan::vk_query_cache::{
    QueryCacheRuntime, QueryContext, SyncValue, ValueSync,
};
use crate::renderer_vulkan::vk_rasterizer::RasterizerVulkan;
use crate::vulkan_common::vulkan_wrapper::{log_error, log_info};

/// `QueryType::MaxQueryTypes`.
pub const MAX_QUERY_TYPES: usize = 32;

#[derive(Clone, Copy, Debug, Default)]
pub struct SyncValuesStruct {
    pub address: VAddr,
    pub value: u64,
    pub size: u64,
}

impl SyncValue for SyncValuesStruct {
    const GENERATES_BASE_BUFFER: bool = true;
    fn address(&self) -> DAddr {
        self.address
    }
    fn size(&self) -> u64 {
        self.size
    }
    fn value(&self) -> u64 {
        self.value
    }
    fn offset(&self) -> u64 {
        unreachable!("the value is copied from memory of the host")
    }
}

/// A query of the streamer, or a value with no query behind it.
#[derive(Clone, Copy, Debug)]
enum PendingSync {
    Query(usize),
    Value(SyncValuesStruct),
}

pub struct GuestStreamer {
    base: SimpleStreamer<GuestQuery>,
    pending_sync: Vec<PendingSync>,
    sync_values_scratch: Vec<SyncValuesStruct>,
}

impl GuestStreamer {
    pub fn new(id: usize) -> Self {
        Self {
            base: SimpleStreamer::new(id),
            pending_sync: Vec::new(),
            sync_values_scratch: Vec::new(),
        }
    }
}

impl StreamerInterface for GuestStreamer {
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
    fn free_many(&mut self, query_ids: &[usize]) {
        self.base.free_many(query_ids);
    }

    fn write_counter(
        &mut self,
        _context: &mut QueryContext<'_>,
        address: VAddr,
        has_timestamp: bool,
        value: u32,
        _subreport: Option<u32>,
    ) -> usize {
        let new_id =
            self.base.build_query(GuestQuery::new(has_timestamp, address, u64::from(value)));
        self.pending_sync.push(PendingSync::Query(new_id));
        new_id
    }

    fn add_sync_value(&mut self, address: VAddr, value: u64, size: u64) {
        self.pending_sync.push(PendingSync::Value(SyncValuesStruct { address, value, size }));
    }

    fn forget_pending_sync(&mut self, query_id: usize) {
        if matches!(self.pending_sync.last(), Some(&PendingSync::Query(id)) if id == query_id) {
            self.pending_sync.pop();
        }
    }

    fn has_pending_sync(&self) -> bool {
        !self.pending_sync.is_empty()
    }

    fn sync_writes(&mut self, context: &mut QueryContext<'_>, runtime: &mut ValueSync) {
        if self.pending_sync.is_empty() {
            return;
        }
        self.sync_values_scratch.clear();
        self.sync_values_scratch.reserve(self.pending_sync.len());
        for &pending in &self.pending_sync {
            let id = match pending {
                PendingSync::Value(value) => {
                    self.sync_values_scratch.push(value);
                    continue;
                }
                PendingSync::Query(id) => id,
            };
            let query = &mut self.base.slot_queries[id];
            if query.flags.has(QueryFlagBits::IS_REWRITTEN)
                || query.flags.has(QueryFlagBits::IS_INVALIDATED)
            {
                continue;
            }
            query.flags |= QueryFlagBits::IS_HOST_SYNCED;
            self.sync_values_scratch.push(SyncValuesStruct {
                address: query.guest_address,
                value: query.value,
                size: if query.flags.has(QueryFlagBits::HAS_TIMESTAMP) { 8 } else { 4 },
            });
        }
        self.pending_sync.clear();
        if !self.sync_values_scratch.is_empty() {
            runtime.sync_values(context, &self.sync_values_scratch, ash::vk::Buffer::null());
        }
    }
}

pub struct StubStreamer {
    base: GuestStreamer,
    stub_value: u32,
}

impl StubStreamer {
    pub fn new(id: usize, stub_value: u32) -> Self {
        Self { base: GuestStreamer::new(id), stub_value }
    }
}

impl StreamerInterface for StubStreamer {
    fn state(&self) -> &StreamerState {
        self.base.state()
    }
    fn state_mut(&mut self) -> &mut StreamerState {
        self.base.state_mut()
    }
    fn get_query(&mut self, id: usize) -> Option<&mut QueryBase> {
        self.base.get_query(id)
    }
    fn free(&mut self, query_id: usize) {
        self.base.free(query_id);
    }
    fn free_many(&mut self, query_ids: &[usize]) {
        self.base.free_many(query_ids);
    }
    fn write_counter(
        &mut self,
        context: &mut QueryContext<'_>,
        address: VAddr,
        has_timestamp: bool,
        _value: u32,
        subreport: Option<u32>,
    ) -> usize {
        self.base.write_counter(context, address, has_timestamp, self.stub_value, subreport)
    }
    fn add_sync_value(&mut self, address: VAddr, value: u64, size: u64) {
        self.base.add_sync_value(address, value, size);
    }
    fn forget_pending_sync(&mut self, query_id: usize) {
        self.base.forget_pending_sync(query_id);
    }
    fn has_pending_sync(&self) -> bool {
        self.base.has_pending_sync()
    }
    fn sync_writes(&mut self, context: &mut QueryContext<'_>, runtime: &mut ValueSync) {
        self.base.sync_writes(context, runtime);
    }
}

/// NX2EMU_SEM_WATCH
static SEM_WATCH: LazyLock<GPUVAddr> = LazyLock::new(|| {
    std::env::var("NX2EMU_SEM_WATCH")
        .ok()
        .and_then(|value| GPUVAddr::from_str_radix(value.trim_start_matches("0x"), 16).ok())
        .unwrap_or(0)
});
/// NX2EMU_QUERY_TRACE
static QUERY_TRACE: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("NX2EMU_QUERY_TRACE").is_some());

/// The page and the offset in it.
fn gen_caching_indexing(cur_addr: VAddr) -> (u64, u32) {
    (cur_addr >> DEVICE_PAGEBITS, (cur_addr & DEVICE_PAGEMASK) as u32)
}

/// What a report's operation needs. The query is found by its place: in C++ it is a pointer.
#[derive(Clone, Copy)]
pub struct ReportOp {
    timestamp: u64,
    addr: GPUVAddr,
    location: QueryLocation,
    asid: u32,
    counter_type: QueryType,
    mirrored: bool,
    wide: bool,
    noted: bool,
    timestamp_captured: bool,
}

impl QueryCacheBase {
    pub fn new(runtime: &mut QueryCacheRuntime) -> Self {
        let mut streamer_mask = 0;
        for i in 0..MAX_QUERY_TYPES {
            if let Some(id) = runtime
                .with_streamer_interface(QueryType(i as u32), |streamer, _| streamer.get_id())
            {
                streamer_mask |= 1 << id;
            }
        }
        Self {
            page_filter: Default::default(),
            active_page_filter: Default::default(),
            pending_reports: Default::default(),
            cached_queries: Default::default(),
            pending_timestamps: Default::default(),
            pending_timestamps_active: std::sync::atomic::AtomicBool::new(false),
            has_unaligned_timestamps: false,
            streamer_mask,
            flushes_pending: Default::default(),
            pending_unregister: Default::default(),
            unregister_scratch: Default::default(),
        }
    }

    fn for_each_streamer_in(
        runtime: &mut QueryCacheRuntime,
        mut mask: u64,
        mut func: impl FnMut(&mut dyn StreamerInterface, &mut ValueSync),
    ) {
        while mask != 0 {
            let position = mask.trailing_zeros();
            mask &= !(1 << position);
            runtime.with_streamer_interface(QueryType(position), &mut func);
        }
    }

    fn for_each_streamer(
        &self,
        runtime: &mut QueryCacheRuntime,
        func: impl FnMut(&mut dyn StreamerInterface, &mut ValueSync),
    ) {
        Self::for_each_streamer_in(runtime, self.streamer_mask, func);
    }

    /// `ObtainQuery`: calls `func` with the query when there is one.
    fn obtain_query<R>(
        runtime: &mut QueryCacheRuntime,
        location: QueryLocation,
        func: impl FnOnce(&mut QueryBase) -> R,
    ) -> Option<R> {
        runtime
            .with_streamer_interface(QueryType(location.stream_id() as u32), |streamer, _| {
                streamer.get_query(location.query_id()).map(func)
            })
            .flatten()
    }

    pub fn counter_enable(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        context: &mut QueryContext<'_>,
        counter_type: QueryType,
        is_enabled: bool,
    ) {
        runtime
            .with_streamer_interface(counter_type, |streamer, _| {
                if streamer.counter_matches(is_enabled) {
                    return;
                }
                if is_enabled {
                    streamer.start_counter(context);
                } else {
                    streamer.pause_counter(context);
                }
            })
            .expect("CounterEnable of a counter that has no streamer");
    }

    pub fn counter_close(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        context: &mut QueryContext<'_>,
        counter_type: QueryType,
    ) {
        runtime
            .with_streamer_interface(counter_type, |streamer, _| streamer.close_counter(context))
            .expect("CounterClose of a counter that has no streamer");
    }

    pub fn counter_reset(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        context: &mut QueryContext<'_>,
        counter_type: QueryType,
    ) {
        if runtime
            .with_streamer_interface(counter_type, |streamer, _| streamer.reset_counter(context))
            .is_none()
        {
            log_error!("query_cache.h:264: CounterReset of the counter {counter_type:?}");
        }
    }

    /// It calls the rasterizer for the fence between its own steps, so it gets the rasterizer, whose field the cache is.
    #[expect(clippy::too_many_arguments, reason = "those of C++, and the bound channel")]
    pub fn counter_report(
        rasterizer: &mut RasterizerVulkan,
        maxwell3d: &Maxwell3D,
        gpu_memory: &MemoryManager,
        addr: GPUVAddr,
        mut counter_type: QueryType,
        flags: QueryPropertiesFlags,
        mut payload: u32,
        subreport: u32,
    ) {
        let has_timestamp = flags.has(QueryPropertiesFlags::HasTimeout);
        let is_fence = flags.has(QueryPropertiesFlags::IsAFence);
        let mirrored = flags.has(QueryPropertiesFlags::Nx2Mirror);
        let requested_type = counter_type;
        let asid = gpu_memory.get_id();
        if *QUERY_TRACE || (*SEM_WATCH != 0 && (addr & !0xf) == *SEM_WATCH) {
            log_info!(
                "nx2 report addr={addr:#x} type={} flags={:#x} payload={payload:#x} as={asid} device={:#x}",
                counter_type.0,
                flags.0,
                gpu_memory.gpu_to_cpu_address(addr).unwrap_or(0)
            );
        }
        let has_streamer = {
            let (_, runtime, _) = rasterizer.query_parts(Some(maxwell3d));
            runtime.with_streamer_interface(counter_type, |_, _| ()).is_some()
        };
        if !has_streamer {
            counter_type = QueryType::Payload;
            payload = 1;
        }
        let streamer_id = counter_type.0 as usize;
        let cpu_addr_opt = gpu_memory.gpu_to_cpu_address(addr);
        let trace = frame_trace::sample(Event::Request);
        if trace != 0 {
            log_info!(
                "DKB_QUERY request n={trace} as={asid} gpu={addr:#x} device={:#x} mapped={} type={} \
                 effective_type={} flags={:#x} payload={payload:#x} subreport={subreport}",
                cpu_addr_opt.unwrap_or(0),
                cpu_addr_opt.is_some(),
                requested_type.0,
                counter_type.0,
                flags.0
            );
        }
        let Some(cpu_addr) = cpu_addr_opt else { return };
        // Non-fence Payload reports queue behind `sync_operation` so guest CPU threads never see
        // frame-completion semaphores land before the host GPU finishes reading dynamic buffers.
        let sync_timestamp;
        let report_timestamp;
        let query_location;
        {
            let (_, runtime, mut context) = rasterizer.query_parts(Some(maxwell3d));
            // Keep both halves of a wide report coherent. Otherwise a later buffer
            // download can replace the timestamp the guest polls with a stale zero.
            sync_timestamp = has_timestamp
                && !mirrored
                && !is_fence
                && (counter_type == QueryType::ZPassPixelCount64
                    || counter_type == QueryType::Payload);
            let new_query_id = runtime
                .with_streamer_interface(counter_type, |streamer, _| {
                    let new_query_id = streamer.write_counter(
                        &mut context,
                        cpu_addr,
                        has_timestamp,
                        payload,
                        Some(subreport),
                    );
                    if is_fence && let Some(query) = streamer.get_query(new_query_id) {
                        query.flags |= QueryFlagBits::IS_FENCE;
                    }
                    new_query_id
                })
                .expect("the payload counter has a streamer");
            report_timestamp = if sync_timestamp { context.gpu.get_ticks() } else { 0 };
            query_location = QueryLocation::new(streamer_id, new_query_id);
        }
        let report_size = if has_timestamp { 16 } else { 4 };
        // Track the report as pending from before it is queued until run_report finishes.
        rasterizer.query_cache.note_pending_report(cpu_addr);
        // Written later: the buffer cache keeps GPU writes over it until then (NoteReportPending).
        let report_noted = rasterizer.note_report_pending(cpu_addr, report_size);
        let report_op = ReportOp {
            timestamp: report_timestamp,
            addr,
            location: query_location,
            asid: asid as u32,
            counter_type,
            mirrored,
            wide: has_timestamp,
            noted: report_noted,
            timestamp_captured: sync_timestamp,
        };
        let operation = Operation::Report(report_op);
        if is_fence {
            G_SIGNALING_QUERY_REPORT_FENCE.set(true);
            rasterizer.signal_fence(operation);
            G_SIGNALING_QUERY_REPORT_FENCE.set(false);
        } else {
            rasterizer.sync_operation(operation);
        }
        let (cont_addr, base) = gen_caching_indexing(cpu_addr);
        let (cache, runtime, _) = rasterizer.query_parts(Some(maxwell3d));
        cache.page_filter.mark(cpu_addr, 16);
        if sync_timestamp
            && report_size == 16
            && (cpu_addr & 15) == 0
            && !cache.has_unaligned_timestamps
        {
            cache.pending_timestamps.insert(cpu_addr, report_timestamp);
            cache.sync_pending_timestamps_active();
        } else {
            if cache.has_pending_timestamps() {
                cache.cancel_pending_timestamps(cpu_addr, report_size, 0);
            }
            if sync_timestamp {
                cache.insert_pending_timestamp(cpu_addr, report_timestamp);
            }
        }
        let sub_container = cache.cached_queries.entry(cont_addr).or_default();
        cache.active_page_filter.set_page(cont_addr);
        if let Some(old) = sub_container.insert(base, query_location) {
            Self::obtain_query(runtime, old, |old_query| {
                old_query.flags |= QueryFlagBits::IS_REWRITTEN;
            });
        }
    }

    /// Executes a posted query or fence report strictly on `"GPURender"` without touching
    /// `BufferCache` or `Maxwell3D` (`PostedOp::QueryReport` / `PostedOp::FenceReport` /
    /// `PostedOp::PayloadWrite`).
    #[allow(clippy::too_many_arguments)]
    pub fn counter_report_posted(
        rasterizer: &mut RasterizerVulkan,
        addr: GPUVAddr,
        cpu_addr: DAddr,
        asid: usize,
        counter_type: QueryType,
        flags: QueryPropertiesFlags,
        payload: u32,
        subreport: u32,
        skip_buffer_sync: bool,
        cpu_written_timestamp: Option<u64>,
    ) {
        let has_timestamp = flags.has(QueryPropertiesFlags::HasTimeout);
        let is_fence = flags.has(QueryPropertiesFlags::IsAFence);
        let mirrored = flags.has(QueryPropertiesFlags::Nx2Mirror);
        if !is_fence
            && !crate::common::settings::is_gpu_level_high()
            && counter_type == QueryType::Payload
        {
            let (cache, runtime, mut context) = rasterizer.query_parts_render(None);
            if let Some(timestamp) = cpu_written_timestamp {
                let size = if has_timestamp { 16 } else { 4 };
                let defer_timestamp = Self::defers_timestamp(has_timestamp, mirrored);
                if defer_timestamp
                    || (cache.has_pending_timestamps() && cache.page_filter.any(cpu_addr, size))
                {
                    cache.cancel_pending_timestamps(cpu_addr, size, 8);
                    if defer_timestamp {
                        cache.page_filter.mark(cpu_addr, 16);
                        cache.insert_pending_timestamp(cpu_addr, timestamp);
                    }
                }
                if !skip_buffer_sync {
                    let sync_size = if has_timestamp { 8 } else { 4 };
                    cache.add_payload_sync(runtime, cpu_addr, u64::from(payload), sync_size);
                }
                return;
            }
            let timestamp = if has_timestamp { context.gpu.get_ticks() } else { 0 };
            cache.write_immediate(
                &mut context,
                addr,
                cpu_addr,
                payload,
                has_timestamp,
                mirrored,
                timestamp,
            );
            if !skip_buffer_sync {
                let sync_size = if has_timestamp { 8 } else { 4 };
                cache.add_payload_sync(runtime, cpu_addr, u64::from(payload), sync_size);
            }
            cache.note_report_landed(cpu_addr);
            return;
        }
        let streamer_id = counter_type.0 as usize;
        let sync_timestamp;
        let report_timestamp;
        let query_location;
        {
            let (_, runtime, mut context) = rasterizer.query_parts_render(None);
            sync_timestamp = has_timestamp
                && !mirrored
                && !is_fence
                && (counter_type == QueryType::ZPassPixelCount64
                    || counter_type == QueryType::Payload);
            let new_query_id = runtime
                .with_streamer_interface(counter_type, |streamer, _| {
                    let new_query_id = streamer.write_counter(
                        &mut context,
                        cpu_addr,
                        has_timestamp,
                        payload,
                        Some(subreport),
                    );
                    if is_fence && let Some(query) = streamer.get_query(new_query_id) {
                        query.flags |= QueryFlagBits::IS_FENCE;
                    }
                    if skip_buffer_sync {
                        streamer.forget_pending_sync(new_query_id);
                    }
                    new_query_id
                })
                .expect("posted query counter has a streamer");
            report_timestamp = if sync_timestamp { context.gpu.get_ticks() } else { 0 };
            query_location = QueryLocation::new(streamer_id, new_query_id);
        }
        let report_size = if has_timestamp { 16 } else { 4 };
        let report_op = ReportOp {
            timestamp: report_timestamp,
            addr,
            location: query_location,
            asid: asid as u32,
            counter_type,
            mirrored,
            wide: has_timestamp,
            noted: false,
            timestamp_captured: sync_timestamp,
        };
        let operation = Operation::Report(report_op);
        if is_fence {
            G_SIGNALING_QUERY_REPORT_FENCE.set(true);
            crate::fence_manager::FenceManager::signal_fence(rasterizer, operation);
            G_SIGNALING_QUERY_REPORT_FENCE.set(false);
        } else {
            rasterizer.fence_manager.sync_operation(operation);
        }
        let (cont_addr, base) = gen_caching_indexing(cpu_addr);
        let (cache, runtime, _) = rasterizer.query_parts_render(None);
        cache.page_filter.mark(cpu_addr, 16);
        if sync_timestamp
            && !skip_buffer_sync
            && report_size == 16
            && (cpu_addr & 15) == 0
            && !cache.has_unaligned_timestamps
        {
            cache.pending_timestamps.insert(cpu_addr, report_timestamp);
            cache.sync_pending_timestamps_active();
        } else {
            if cache.has_pending_timestamps() {
                cache.cancel_pending_timestamps(cpu_addr, report_size, 0);
            }
            if sync_timestamp && !skip_buffer_sync {
                cache.insert_pending_timestamp(cpu_addr, report_timestamp);
            }
        }
        let sub_container = cache.cached_queries.entry(cont_addr).or_default();
        cache.active_page_filter.set_page(cont_addr);
        if let Some(old) = sub_container.insert(base, query_location) {
            Self::obtain_query(runtime, old, |old_query| {
                old_query.flags |= QueryFlagBits::IS_REWRITTEN;
            });
        }
    }

    /// Whether a release's timestamp is synced to the host at the next NotifyWFI.
    #[must_use]
    pub fn defers_timestamp(has_timestamp: bool, mirrored: bool) -> bool {
        has_timestamp && !mirrored
    }

    /// Guest-memory and semaphore half of [`Self::write_immediate`], safe to execute directly on
    /// `GPUBack` when no prior pending report, read download, or zero-copy direct read overlaps.
    #[allow(clippy::too_many_arguments)]
    pub fn write_immediate_guest_only(
        gpu: &crate::rasterizer_interface::Gpu,
        device_memory: &crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager,
        addr: GPUVAddr,
        cpu_addr: DAddr,
        payload: u32,
        has_timestamp: bool,
        mirrored: bool,
        timestamp: u64,
    ) {
        let semaphores = gpu.semaphores();
        if mirrored && semaphores.is_direct_release_word(addr) {
            // The word got a direct release since the puller sent this one (upstream `query_cache.h:521`).
            return;
        }
        if device_memory.get_pointer(cpu_addr).is_none() {
            // Unmapped: nothing to write.
        } else if mirrored && semaphores.diverts(cpu_addr) {
            nx2_gpu::nx2_fast_draw::note_sync_from_completion();
            let guest = device_memory.read_u32(cpu_addr);
            semaphores.set(cpu_addr, payload, guest);
        } else if has_timestamp {
            nx2_gpu::nx2_fast_draw::note_sync_from_completion();
            device_memory.write_block_unsafe(cpu_addr + 8, &timestamp.to_le_bytes());
            device_memory.write_block_unsafe(cpu_addr, &u64::from(payload).to_le_bytes());
        } else {
            nx2_gpu::nx2_fast_draw::note_sync_from_completion();
            device_memory.write_block_unsafe(cpu_addr, &payload.to_le_bytes());
        }
        if !mirrored {
            semaphores.note_direct_release(cpu_addr, addr);
        }
        semaphores.on_write(cpu_addr, payload);
        let trace = frame_trace::sample(Event::Write);
        if trace != 0 {
            log_info!(
                "DKB_QUERY write n={trace} path=immediate gpu={addr:#x} device={cpu_addr:#x} type=0 bytes={} value={payload:#x}",
                if has_timestamp { 8 } else { 4 }
            );
        }
    }

    /// Any thread: a payload release with no fence flag below High accuracy, written now (on the
    /// back with NX2EMU_RENDER_PAYLOAD_E). The caller syncs its value to the host, and only its
    /// value: a deferred timestamp stays here, where a later write can still cancel it.
    pub fn write_immediate(
        &mut self,
        context: &mut QueryContext<'_>,
        addr: GPUVAddr,
        cpu_addr: DAddr,
        payload: u32,
        has_timestamp: bool,
        mirrored: bool,
        timestamp: u64,
    ) {
        let size = if has_timestamp { 16 } else { 4 };
        finish_reads(context, cpu_addr, size);
        let defer_timestamp = Self::defers_timestamp(has_timestamp, mirrored);
        if defer_timestamp
            || (self.has_pending_timestamps() && self.page_filter.any(cpu_addr, size))
        {
            self.cancel_pending_timestamps(cpu_addr, size, 8);
            if defer_timestamp {
                self.page_filter.mark(cpu_addr, 16);
                self.insert_pending_timestamp(cpu_addr, timestamp);
            }
        }
        Self::write_immediate_guest_only(
            context.gpu,
            context.device_memory,
            addr,
            cpu_addr,
            payload,
            has_timestamp,
            mirrored,
            timestamp,
        );
    }

    /// GPURender: the host sync of a value WriteImmediate wrote, at the next NotifyWFI.
    pub fn add_payload_sync(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        address: DAddr,
        value: u64,
        size: u64,
    ) {
        runtime.with_streamer_interface(QueryType::Payload, |streamer, _| {
            streamer.add_sync_value(address, value, size);
        });
    }

    pub(crate) fn unregister_pending(&mut self, runtime: &mut QueryCacheRuntime) {
        for ids in &mut self.unregister_scratch {
            ids.clear();
        }
        for loc in std::mem::take(&mut self.pending_unregister) {
            let (streamer_id, query_id) = loc.unpack();
            let Some(guest_address) = Self::obtain_query(runtime, loc, |query| query.guest_address)
            else {
                continue;
            };
            let (cont_addr, base) = gen_caching_indexing(guest_address);
            if let Some(contents) = self.cached_queries.get_mut(&cont_addr)
                && contents.get(&base) == Some(&loc)
            {
                contents.remove(&base);
                if contents.is_empty() {
                    self.cached_queries.remove(&cont_addr);
                    self.active_page_filter.clear_page(cont_addr);
                }
            }
            self.unregister_scratch[streamer_id].push(query_id);
        }
        for (streamer_id, freed) in self.unregister_scratch.iter().enumerate() {
            if !freed.is_empty() {
                runtime.with_streamer_interface(QueryType(streamer_id as u32), |streamer, _| {
                    streamer.free_many(freed);
                });
            }
        }
    }

    pub fn notify_wfi(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        context: &mut QueryContext<'_>,
        skip_post_barrier: bool,
    ) -> bool {
        if !self.pending_timestamps.is_empty() {
            let mut pending = std::mem::take(&mut self.pending_timestamps);
            self.pending_timestamps_active.store(false, std::sync::atomic::Ordering::Release);
            self.has_unaligned_timestamps = false;
            for (base, timestamp) in pending.drain() {
                self.add_payload_sync(runtime, base + 8, timestamp, 8);
            }
            self.pending_timestamps = pending;
        }
        let mut should_sync = false;
        self.for_each_streamer(runtime, |streamer, _| should_sync |= streamer.has_pending_sync());
        if !should_sync {
            return false;
        }

        self.for_each_streamer(runtime, |streamer, _| streamer.presync_writes(context));
        runtime.barriers(context, true);
        self.for_each_streamer(runtime, |streamer, values| streamer.sync_writes(context, values));
        if !skip_post_barrier {
            runtime.barriers(context, false);
        }
        true
    }

    pub fn notify_segment(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        context: &mut QueryContext<'_>,
        resume: bool,
    ) {
        if resume {
            runtime.resume_host_conditional_rendering(context);
        } else {
            runtime.pause_host_conditional_rendering(context);
        }
    }

    /// GPURender: what AccelerateHostConditionalRendering does for a static render enable.
    pub fn end_host_conditional_rendering(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        context: &mut QueryContext<'_>,
    ) {
        runtime.end_host_conditional_rendering(context);
    }

    pub fn accelerate_host_conditional_rendering(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        context: &mut QueryContext<'_>,
        gpu_memory: &MemoryManager,
    ) -> bool {
        let mut qc_dirty = false;
        let mut gen_lookup = |runtime: &mut QueryCacheRuntime, address: GPUVAddr| {
            let Some(cpu_addr) = gpu_memory.gpu_to_cpu_address(address) else {
                return LookupData { address: 0, found_query: None };
            };
            let (cont_addr, base) = gen_caching_indexing(cpu_addr);
            let location = self
                .cached_queries
                .get(&cont_addr)
                .and_then(|contents| contents.get(&base).or_else(|| contents.get(&(base + 4))));
            let found_query = location
                .and_then(|&location| Self::obtain_query(runtime, location, |query| *query));
            if let Some(query) = &found_query {
                qc_dirty |= query.flags.has(QueryFlagBits::IS_HOST_MANAGED)
                    && !query.flags.has(QueryFlagBits::IS_GUEST_SYNCED);
            }
            LookupData { address: cpu_addr, found_query }
        };

        let (render_enable_override, condition) = {
            let maxwell3d = context
                .maxwell3d
                .as_ref()
                .expect("a channel is bound when it renders conditionally");
            (maxwell3d.regs.render_enable_override, maxwell3d.regs.render_enable)
        };
        if render_enable_override != render_enable::Override::UseRenderEnable {
            runtime.end_host_conditional_rendering(context);
            return false;
        }
        let mode = ComparisonMode(condition.mode.0);
        let address = condition.address();
        match mode {
            ComparisonMode::True | ComparisonMode::False => {
                runtime.end_host_conditional_rendering(context);
                false
            }
            ComparisonMode::Conditional => {
                let object_1 = gen_lookup(runtime, address);
                runtime.host_conditional_rendering_compare_value(context, object_1, qc_dirty)
            }
            ComparisonMode::IfEqual | ComparisonMode::IfNotEqual => {
                let object_1 = gen_lookup(runtime, address);
                let object_2 = gen_lookup(runtime, address + 16);
                runtime.host_conditional_rendering_compare_values(
                    context,
                    object_1,
                    object_2,
                    qc_dirty,
                    mode == ComparisonMode::IfEqual,
                )
            }
            _ => false,
        }
    }

    // Async downloads

    /// The operation goes into `context.uncommitted_operations`, which is what the rasterizer's `SyncOperation` does.
    pub fn commit_async_flushes(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        context: &mut QueryContext<'_>,
    ) {
        // Make sure to have the results synced in Host.
        self.notify_wfi(runtime, context, false);

        let mut mask = 0u64;
        self.for_each_streamer(runtime, |streamer, _| {
            if streamer.has_unsynced_queries() {
                mask |= 1 << streamer.get_id();
            }
        });
        self.flushes_pending.push_back(mask);
        context.uncommitted_operations.push(Operation::UnregisterPendingQueries);
        let mut ran_mask = !mask;
        while mask != 0 {
            Self::for_each_streamer_in(runtime, mask, |streamer, _| {
                let dep_mask = streamer.get_dependent_mask();
                if dep_mask & !ran_mask != 0 {
                    return;
                }
                let index = streamer.get_id();
                ran_mask |= 1 << index;
                mask &= !(1 << index);
                streamer.push_unsynced_queries(context);
            });
        }
    }

    pub fn has_uncommitted_flushes(&self, runtime: &mut QueryCacheRuntime) -> bool {
        let mut result = false;
        self.for_each_streamer(runtime, |streamer, _| result |= streamer.has_unsynced_queries());
        result
    }

    /// Whether a streamer has values NotifyWFI would sync.
    pub fn has_pending_sync(&self, runtime: &mut QueryCacheRuntime) -> bool {
        let mut result = self.has_pending_timestamps();
        self.for_each_streamer(runtime, |streamer, _| result |= streamer.has_pending_sync());
        result
    }

    /// Whether a new fence has queries to flush or host writes to sync for this cache.
    pub fn has_pending_fence_work(&self, runtime: &mut QueryCacheRuntime) -> bool {
        let mut result = self.has_pending_timestamps();
        self.for_each_streamer(runtime, |streamer, _| {
            result |= streamer.has_unsynced_queries() || streamer.has_pending_sync();
        });
        result
    }

    pub fn should_wait_async_flushes(&self) -> bool {
        self.flushes_pending.front().is_some_and(|&mask| mask != 0)
    }

    pub fn pop_async_flushes(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        context: &mut QueryContext<'_>,
    ) {
        let mut mask = self.flushes_pending.pop_front().expect("a fence has its flushes");
        let mut ran_mask = !mask;
        while mask != 0 {
            Self::for_each_streamer_in(runtime, mask, |streamer, _| {
                let dep_mask = streamer.get_dependence_mask();
                if dep_mask & !ran_mask != 0 {
                    return;
                }
                let index = streamer.get_id();
                ran_mask |= 1 << index;
                mask &= !(1 << index);
                streamer.pop_unsynced_queries(context);
            });
        }
    }

    /// What `ReleaseFences` does for the reports that have no value yet, where the fence manager cannot run: the texture
    /// cache reads guest memory in the middle of its work (`CachesFlush`). The fences pop these flushes later, and find them
    /// empty.
    pub fn land_async_flushes(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        context: &mut QueryContext<'_>,
    ) {
        self.commit_async_flushes(runtime, context);
        context.scheduler.finish(context.state_tracker);
        let fences = self.flushes_pending.len() - 1;
        for _ in 0..=fences {
            self.pop_async_flushes(runtime, context);
        }
        self.flushes_pending.resize(fences, 0);
    }

    // Invalidation

    pub(super) fn is_wide_query(runtime: &mut QueryCacheRuntime, location: QueryLocation) -> bool {
        Self::obtain_query(runtime, location, |query| query.flags.has(QueryFlagBits::HAS_TIMESTAMP))
            .unwrap_or(false)
    }

    pub(super) fn invalidate_query(runtime: &mut QueryCacheRuntime, location: QueryLocation) {
        Self::obtain_query(runtime, location, |query| query.flags |= QueryFlagBits::IS_INVALIDATED);
    }

    pub(super) fn is_query_dirty(runtime: &mut QueryCacheRuntime, location: QueryLocation) -> bool {
        Self::obtain_query(runtime, location, |query| {
            query.flags.has(QueryFlagBits::IS_HOST_MANAGED)
                && !query.flags.has(QueryFlagBits::IS_GUEST_SYNCED)
        })
        .unwrap_or(false)
    }

    pub(super) fn semi_flush_query_dirty(
        runtime: &mut QueryCacheRuntime,
        context: &mut QueryContext<'_>,
        location: QueryLocation,
    ) -> bool {
        let Some(query_base) = Self::obtain_query(runtime, location, |query| *query) else {
            return false;
        };
        let wide = query_base.flags.has(QueryFlagBits::HAS_TIMESTAMP);
        if query_base.flags.has(QueryFlagBits::IS_FINAL_VALUE_SYNCED)
            && !query_base.flags.has(QueryFlagBits::IS_GUEST_SYNCED)
        {
            finish_reads(context, query_base.guest_address, if wide { 8 } else { 4 });
            let value = query_base.value.to_le_bytes();
            let bytes = if wide { 8 } else { 4 };
            context.device_memory.write_block_unsafe(query_base.guest_address, &value[..bytes]);
            let trace = frame_trace::sample(Event::Write);
            if trace != 0 {
                log_info!(
                    "DKB_QUERY write n={trace} path=semi-flush device={:#x} stream={} slot={} bytes={bytes} \
                     value={:#x} flags={:#x}",
                    query_base.guest_address,
                    location.stream_id(),
                    location.query_id(),
                    query_base.value,
                    query_base.flags.0
                );
            }
            return false;
        }
        query_base.flags.has(QueryFlagBits::IS_HOST_MANAGED)
            && !query_base.flags.has(QueryFlagBits::IS_GUEST_SYNCED)
    }
}

/// Before a report's bytes go to guest memory: a download for a guest read still on its way
/// would write the GPU's older copy over them later (as MemoryManager::Write).
fn finish_reads(context: &mut QueryContext<'_>, address: DAddr, size: u64) {
    if read_downloads_may_cover(address, size) {
        context.finish_read(address, size);
    }
}

/// The body of the operation in `QueryCacheBase::CounterReport`.
pub(crate) fn run_report(rasterizer: &mut RasterizerVulkan, op: ReportOp) {
    let (cache, runtime, mut context) = if rasterizer.is_posted_fence_playing() {
        rasterizer.query_parts_render(None)
    } else {
        rasterizer.query_parts(None)
    };
    let Some(mut query_base) = QueryCacheBase::obtain_query(runtime, op.location, |query| *query)
    else {
        unreachable!("query_cache.h: a report without its query");
    };
    let op_cpu_addr = query_base.guest_address;
    let discard = |reason: &str, flags: QueryFlagBits| {
        let trace = frame_trace::sample(Event::Discard);
        if trace != 0 {
            log_info!(
                "DKB_QUERY discard n={trace} as={} gpu={:#x} device={op_cpu_addr:#x} type={} reason={reason} \
                 flags={:#x}",
                op.asid,
                op.addr,
                op.counter_type.0,
                flags.0
            );
        }
    };
    if query_base.flags.has(QueryFlagBits::IS_INVALIDATED) {
        discard("invalidated", query_base.flags);
    } else if !query_base.flags.has(QueryFlagBits::IS_FINAL_VALUE_SYNCED) {
        discard("unsynchronized", query_base.flags);
        log_error!("Query report value not synchronized. Consider increasing GPU accuracy.");
    } else {
        runtime.with_streamer_interface(
            QueryType(op.location.stream_id() as u32),
            |streamer, _| {
                query_base.value = query_base.value.wrapping_add(streamer.get_amend_value());
                streamer.set_accumulation_value(query_base.value);
                if let Some(query) = streamer.get_query(op.location.query_id()) {
                    query.value = query_base.value;
                }
            },
        );
        let wide = query_base.flags.has(QueryFlagBits::HAS_TIMESTAMP);
        if context.buffer_cache.is_some() {
            finish_reads(&mut context, op_cpu_addr, if wide { 16 } else { 4 });
        }
        let semaphores = context.gpu.semaphores();
        if op.mirrored && semaphores.is_direct_release_word(op.addr) {
            // The word got a direct release since the puller sent this one (upstream `query_cache.h:429`).
        } else {
            if context.device_memory.get_pointer(op_cpu_addr).is_none() {
                // Unmapped since the report: nothing to write.
            } else if op.mirrored && semaphores.diverts(op_cpu_addr) {
                nx2_gpu::nx2_fast_draw::note_sync_from_completion();
                let guest = context.device_memory.read_u32(op_cpu_addr);
                semaphores.set(op_cpu_addr, query_base.value as u32, guest);
            } else if wide {
                nx2_gpu::nx2_fast_draw::note_sync_from_completion();
                let timestamp =
                    if op.timestamp_captured { op.timestamp } else { context.gpu.get_ticks() };
                context.device_memory.write_block_unsafe(op_cpu_addr + 8, &timestamp.to_le_bytes());
                context
                    .device_memory
                    .write_block_unsafe(op_cpu_addr, &query_base.value.to_le_bytes());
            } else {
                nx2_gpu::nx2_fast_draw::note_sync_from_completion();
                let value = query_base.value as u32;
                context.device_memory.write_block_unsafe(op_cpu_addr, &value.to_le_bytes());
            }
            if !op.mirrored && op.counter_type == QueryType::Payload {
                semaphores.note_direct_release(op_cpu_addr, op.addr);
            }
            semaphores.on_write(op_cpu_addr, query_base.value as u32);
            let trace = frame_trace::sample(Event::Write);
            if trace != 0 {
                log_info!(
                    "DKB_QUERY write n={trace} path=completion as={} gpu={:#x} device={op_cpu_addr:#x} type={} bytes={} \
                     value={:#x} flags={:#x}",
                    op.asid,
                    op.addr,
                    op.counter_type.0,
                    if wide { 8 } else { 4 },
                    query_base.value,
                    query_base.flags.0
                );
            }
        }
    }
    cache.pending_unregister.push(op.location);
    cache.note_report_landed(op_cpu_addr);
    if op.noted {
        rasterizer.finish_report(op_cpu_addr, if op.wide { 16 } else { 4 });
    }
}
