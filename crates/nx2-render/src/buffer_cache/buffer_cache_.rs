//! `video_core/buffer_cache/buffer_cache` (.h) (upstream reference): the functions of the buffer cache, in the
//! order of the C++. The data is in `buffer_cache_base`.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! One thread owns the cache, so its locks are not here, and the guest memory it reads is copied
//! out where the C++ takes a pointer. Where a C++ function walks ranges and changes the cache in
//! the same walk, the ranges are collected first.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use super::buffer_base::NullBufferParams;
use super::buffer_cache_base::*;
use super::compute_write_grid::compute_write_grid;
use super::device_memory_manager::{DeviceTracker, MaxwellDeviceMemoryManager};
use super::multi_range_refresh::{
    bind_fresh_multi_range_storage, invalidate_multi_range_segments, multi_range_segments_live,
    refresh_multi_range_segments,
};
use super::nx2;
use super::nx2_async_readback::{
    DownloadLanding, G_READ_DOWNLOADS, RasterizerDownloadArea, Source, T_FINISHED_READS_ONLY,
};
use super::nx2_fast_draw;
use super::nx2_owed_words::OwedReader;
use super::range_sets::RangeSet;
use super::uniform_cache_history::advance_uniform_cache_history;
use super::uniform_stream_reuse::{
    DeferredStreamUniform, MAX_BOUND_BYTES, MAX_BYTES as REUSE_MAX_BYTES,
    bind_small_uniform_reusing, kept_uniform_holds, kept_uniform_matches, rebind_kept_uniform,
    small_bytes_copy, stream_uniform_slot_alive, uniform_stream_reuse_enabled,
};
use crate::cache_types::{DAddr, DEVICE_PAGEMASK, DEVICE_PAGESIZE, GPUVAddr};
use crate::dirty_flags;
use crate::maxwell_3d::{IndexFormat, Maxwell3D, PrimitiveTopology};
use crate::memory_manager::MemoryManager;
use crate::renderer_vulkan::vk_buffer_cache::{Buffer, Runtime};
use crate::renderer_vulkan::vk_staging_buffer_pool::StagingBufferRef;
use crate::shader_environment::shader_info::{StorageWriteExtent, resolve_storage_write_extent};
use crate::surface::PixelFormat;
use crate::texture_cache::types::BufferCopy;
use crate::textures::workers::{SharedOutput, run_with_helpers};

const STAGES: usize = NUM_STAGES as usize;

/// Whether an environment switch is on. `None` when it is not set.
fn env_switch(name: &str) -> Option<bool> {
    std::env::var(name).ok().map(|value| !value.starts_with('0'))
}

impl Drop for BufferCache {
    fn drop(&mut self) {
        G_READ_DOWNLOADS.fetch_sub(self.read_downloads.len() as u32, Ordering::Relaxed);
    }
}

/// A copy out of one of several buffers.
struct Download {
    buffer_id: BufferId,
    copy: BufferCopy,
}

struct ReadCopy {
    buffer_id: BufferId,
    copy: BufferCopy,
    begin: DAddr,
    speculative: bool,
}

impl BufferCache {
    #[must_use]
    pub fn new(device_memory: Arc<MaxwellDeviceMemoryManager>, runtime: &mut Runtime<'_>) -> Self {
        let mut cache = new_buffer_cache(device_memory);
        // Ensure the first slot is used for the null buffer
        let null_buffer = Buffer::new_null(runtime, NullBufferParams);
        let null_id = cache.slot_buffers.insert(null_buffer);
        cache.slot_buffers[null_id].id = null_id;
        cache.inline_buffer_id = NULL_BUFFER_ID;
        if !runtime.can_report_memory_usage() {
            cache.minimum_memory = DEFAULT_EXPECTED_MEMORY as u64;
            cache.critical_memory = DEFAULT_CRITICAL_MEMORY as u64;
            return cache;
        }

        let device_local_memory = runtime.get_device_local_memory() as i64;
        let min_spacing_expected = device_local_memory - (1 << 30);
        let min_spacing_critical = device_local_memory - (512 << 20);
        let mem_threshold = device_local_memory.min(TARGET_THRESHOLD);
        let min_vacancy_expected = (6 * mem_threshold) / 10;
        let min_vacancy_critical = (2 * mem_threshold) / 10;
        cache.minimum_memory = (device_local_memory - min_vacancy_expected)
            .min(min_spacing_expected)
            .max(DEFAULT_EXPECTED_MEMORY) as u64;
        cache.critical_memory = (device_local_memory - min_vacancy_critical)
            .min(min_spacing_critical)
            .max(DEFAULT_CRITICAL_MEMORY) as u64;
        cache
    }

    /// Deletes buffers unused for `idle_frames` frames (when not 0) or else 120 (60 if
    /// `aggressive_gc`). Unless `aggressive_gc`, buffers holding GPU-written data stay.
    fn run_garbage_collector(
        &mut self,
        runtime: &mut Runtime<'_>,
        aggressive_gc: bool,
        idle_frames: u64,
    ) {
        let ticks_to_destroy = match (idle_frames, aggressive_gc) {
            (0, true) => 60,
            (0, false) => 120,
            _ => idle_frames,
        };
        let mut num_iterations = if aggressive_gc { 64 } else { 32 };
        // Their GPU-written data is downloaded first, all with one wait for the GPU.
        let mut evicted = Vec::new();
        let slot_buffers = &self.slot_buffers;
        let gpu_modified_ranges = &self.gpu_modified_ranges;
        self.lru_cache.for_each_item_below(
            self.frame_tick.wrapping_sub(ticks_to_destroy),
            |buffer_id| {
                if num_iterations == 0 {
                    return true;
                }
                num_iterations -= 1;
                // Below the critical threshold, buffers holding GPU-written data stay: evicting one
                // means downloading it first.
                let buffer = &slot_buffers[buffer_id];
                if !aggressive_gc
                    && gpu_modified_ranges.intersects(buffer.cpu_addr(), buffer.size_bytes() as u64)
                {
                    return false;
                }
                evicted.push(buffer_id);
                false
            },
        );
        self.download_buffers_memory(runtime, &evicted);
        for buffer_id in evicted {
            self.delete_buffer(runtime, buffer_id, false);
        }
    }

    /// Calculate hits and shots and move hit bits to the right
    fn advance_uniform_history(&mut self) {
        let channel_state = &mut channel!(self);
        let hits: u32 = channel_state.uniform_cache_hits.iter().fold(0, |a, b| a.wrapping_add(*b));
        let shots: u32 =
            channel_state.uniform_cache_shots.iter().fold(0, |a, b| a.wrapping_add(*b));
        advance_uniform_cache_history(&mut channel_state.uniform_cache_hits);
        advance_uniform_cache_history(&mut channel_state.uniform_cache_shots);

        let skip_preferred = shots == 0 || hits.wrapping_mul(256) < shots.wrapping_mul(251);
        let new_skip_cache_size = if skip_preferred { DEFAULT_SKIP_CACHE_SIZE } else { 0 };
        if new_skip_cache_size < channel_state.uniform_buffer_skip_cache_size {
            self.uniform_keep.clean = [0; STAGES];
            self.uniform_keep.deferred_clean = [0; STAGES];
            self.uniform_keep.tracked_at_save = [0; STAGES];
            self.uniform_keep.verified_tracked = [0; STAGES];
        }
        channel_state.uniform_buffer_skip_cache_size = new_skip_cache_size;
    }

    pub fn tick_frame(&mut self, runtime: &mut Runtime<'_>) {
        // Homebrew console apps don't create or bind any channels, so there may be none.
        if !self.has_channel() {
            return;
        }
        runtime.tick_frame(&mut self.slot_buffers);
        self.frame_created_buffers.clear();
        self.reset_native_uniform_upload_history();
        if self.frame_tick % 600 == 0 {
            let keep = &mut self.uniform_keep;
            if self.ubo_keep_verify {
                eprintln!(
                    "Uniform keeps in 600 frames: {} kept, {} streamed, {} verified, {} verify \
                     mismatches",
                    keep.kept, keep.streamed_binds, keep.verified, keep.mismatches
                );
            }
            keep.kept = 0;
            keep.streamed_binds = 0;
            keep.verified = 0;
            keep.mismatches = 0;
        }

        self.advance_uniform_history();

        // If we can obtain the memory info, use it instead of the estimate.
        if runtime.can_report_memory_usage() {
            self.total_used_memory = runtime.get_device_memory_usage();
        }
        // Switch 2 titles fill the device with textures (their collector watches the budget).
        // Collect when the buffers themselves are large.
        if self.buffer_bytes >= 512 << 20 {
            self.run_garbage_collector(runtime, self.buffer_bytes >= 1 << 30, 0);
        } else {
            // Below that, buffers unused for a minute or more (3600 frames) go too. Their contents
            // are in guest memory, as for any collected buffer; GPU-written ones stay.
            self.run_garbage_collector(runtime, false, 3600);
        }
        self.frame_tick += 1;
        self.delayed_destruction_ring.tick();

        // Pages draws wrote: their early downloads, now that the frame's work is recorded.
        self.record_early_downloads(runtime);
        self.early_bytes_this_frame = 0;
        // Read downloads no thread waited for (the other ranges the guest read before, early ones).
        if let Some(front) = self.read_downloads.front() {
            let _ = runtime.is_free_now(front.tick);
        }
        self.write_completed_read_downloads(runtime);
        for mut buffer in std::mem::take(&mut self.async_buffers_death_ring) {
            runtime.free_deferred_staging_buffer(&mut buffer);
        }
    }

    /// Whether `tick_frame` must run on this frame (high memory, pending downloads/deaths).
    #[must_use]
    pub fn needs_full_frame_tick(&self) -> bool {
        self.has_channel()
            && (self.buffer_bytes >= 1 << 30
                || self.frame_tick % 600 == 0
                || !self.async_buffers_death_ring.is_empty()
                || !self.read_downloads.is_empty())
    }

    /// Lightweight per-frame tick: updates pure `GPUBack` per-frame tracking state without
    /// touching `scheduler`, `staging_pool`, or freeing host buffers.
    pub fn tick_frame_light(&mut self) {
        if !self.has_channel() {
            return;
        }
        self.frame_created_buffers.clear();
        self.reset_native_uniform_upload_history();
        self.advance_uniform_history();
        self.frame_tick += 1;
    }

    pub fn unmap_gpu_memory(&mut self, as_id: usize, gpu_addr: GPUVAddr, size: usize) {
        self.virtual_ranges.unmap(as_id, gpu_addr, size as u64);
    }

    fn mark_written_by_cpu(&mut self, device_addr: DAddr, size: u64, engine_write: bool) {
        if engine_write {
            // Untracking the pages and tracking them again at the upload would change their
            // protection twice for writes no guest CPU access saw.
            self.memory_tracker.mark_region_as_written_tracked(device_addr, size);
        } else {
            self.memory_tracker.mark_region_as_cpu_modified(device_addr, size);
        }
        self.mark_vertex_buffers_stale(device_addr, size);
    }

    /// `keep_page_gpu_data`: download GPU-written bytes sharing the written pages first (false when
    /// the memory is going away). `engine_write`: the GPU's own engines wrote it (inline constant
    /// buffer data, MemoryManager::FlushCaching), not the guest CPU.
    pub fn write_memory(
        &mut self,
        runtime: &mut Runtime<'_>,
        device_addr: DAddr,
        size: u64,
        keep_page_gpu_data: bool,
        engine_write: bool,
        already_claimed: bool,
    ) {
        self.nx2_note_list_host_write(device_addr, size);
        self.note_uniform_write(device_addr, size);
        let page_begin = align_down(device_addr, DEVICE_PAGESIZE);
        let page_end = align_up(device_addr + size, DEVICE_PAGESIZE);
        // The written range lies within its pages: when they hold no GPU-written data, both lookups
        // below find nothing, so one lookup answers them.
        if keep_page_gpu_data
            && (!nx2::nx2_may_be_gpu_written(page_begin, page_end - page_begin)
                || !self.gpu_modified_ranges.intersects(page_begin, page_end - page_begin))
        {
            self.mark_written_by_cpu(device_addr, size, engine_write);
            return;
        }
        if !already_claimed && self.is_region_gpu_modified(device_addr, size as usize) {
            self.clear_replaced_download(device_addr, size);
            self.gpu_modified_ranges.subtract(device_addr, size);
        }
        // The tracker marks whole pages CPU-modified, which drops their GPU-modified state:
        // GPU-written bytes elsewhere on these pages would never be downloaded, and the page's next
        // upload would send the stale guest copy over them. Download those bytes first (the CPU's
        // own were subtracted above, so they aren't overwritten).
        if keep_page_gpu_data
            && self.gpu_modified_ranges.intersects(page_begin, page_end - page_begin)
        {
            // Switch 2 titles: upload the CPU's bytes into the buffer instead, as
            // cached_write_memory does, so the page stays GPU-owned and nothing waits for the host
            // GPU.
            if self.inlines_page_write(device_addr, size) {
                self.inline_memory_from_guest(runtime, device_addr, size as usize, already_claimed);
                return;
            }
            self.download_memory(runtime, page_begin, page_end - page_begin);
        }
        self.mark_written_by_cpu(device_addr, size, engine_write);
    }

    /// Whether `write_memory` uploads a write on a page holding GPU-written data into its buffer (a
    /// buffer registered there) instead of downloading the page first.
    #[must_use]
    pub fn inlines_page_write(&self, device_addr: DAddr, size: u64) -> bool {
        static FORCED: OnceLock<Option<bool>> = OnceLock::new();
        FORCED.get_or_init(|| env_switch("NX2EMU_INLINE_PAGE_WRITES")).unwrap_or(true)
            && self.is_region_registered(device_addr, size as usize)
    }

    pub fn cached_write_memory(
        &mut self,
        runtime: &mut Runtime<'_>,
        device_addr: DAddr,
        size: u64,
    ) {
        if !self.is_region_registered(device_addr, size as usize) {
            return;
        }
        let aligned_start = align_down(device_addr, DEVICE_PAGESIZE);
        let aligned_end = align_up(device_addr + size, DEVICE_PAGESIZE);
        if !self.is_region_gpu_modified(aligned_start, (aligned_end - aligned_start) as usize) {
            self.write_memory(runtime, device_addr, size, true, false, false);
            return;
        }

        self.nx2_note_list_host_write(device_addr, size);
        self.note_uniform_write(device_addr, size);
        let mut tmp_buffer = std::mem::take(&mut self.tmp_buffer);
        tmp_buffer.resize_destructive(size as usize);
        self.device_memory.read_block_unsafe(device_addr, &mut tmp_buffer[..size as usize]);

        self.inline_memory_implementation(
            runtime,
            device_addr,
            size as usize,
            &tmp_buffer[..size as usize],
        );
        self.tmp_buffer = tmp_buffer;
    }

    pub fn on_cpu_write(
        &mut self,
        runtime: &mut Runtime<'_>,
        device_addr: DAddr,
        size: u64,
    ) -> bool {
        self.on_cbuf_watch_cpu_write(device_addr, size);
        if !self.is_region_registered(device_addr, size as usize) {
            return false;
        }
        if self.memory_tracker.is_region_gpu_modified(device_addr, size) {
            return true;
        }
        self.write_memory(runtime, device_addr, size, true, false, false);
        false
    }

    /// Arms a lightweight write-watch on `dev_addr`'s 4 KiB page so `GraphicsBackSpec::cbufs_unchanged`
    /// can safely cache SSBO/handle snapshots residing in streamed (non-uploaded) constant buffers.
    pub fn watch_cbuf_snapshot_page(&mut self, dev_addr: DAddr) {
        let page = align_down(dev_addr, DEVICE_PAGESIZE);
        if self.cbuf_watch_pages.len() >= 256 || !self.cbuf_watch_pages.insert(page) {
            return;
        }
        self.device_memory.update_pages_cached_count(page, DEVICE_PAGESIZE as usize, 1);
    }

    /// Releases any `cbuf_watch_pages` overlapping `[addr, addr + size)` when the guest CPU writes
    /// to them, and notes the tracked write so `cbufs_unchanged` invalidates affected snapshots.
    pub fn on_cbuf_watch_cpu_write(&mut self, addr: DAddr, size: u64) {
        if self.cbuf_watch_pages.is_empty() || size == 0 {
            return;
        }
        let mut page = align_down(addr, DEVICE_PAGESIZE);
        let end = align_up(addr + size, DEVICE_PAGESIZE);
        let mut hit = false;
        while page < end {
            if self.cbuf_watch_pages.remove(&page) {
                self.device_memory.update_pages_cached_count(page, DEVICE_PAGESIZE as usize, -1);
                hit = true;
            }
            page += DEVICE_PAGESIZE;
        }
        if hit {
            self.memory_tracker.note_tracked_write(addr, size);
        }
    }

    #[must_use]
    pub fn get_flush_area(
        &mut self,
        runtime: &mut Runtime<'_>,
        device_addr: DAddr,
        size: u64,
    ) -> Option<RasterizerDownloadArea> {
        let start = align_down(device_addr, DEVICE_PAGESIZE);
        let end = align_up(device_addr + size, DEVICE_PAGESIZE);
        let aligned_size = end - start;
        let mut area = RasterizerDownloadArea {
            start_address: start,
            end_address: end,
            ..RasterizerDownloadArea::default()
        };
        let speculative = self.read_run_page_allowed.is_some()
            && self.read_downloads.iter().any(|download| {
                download
                    .speculative_clean_ranges
                    .as_ref()
                    .is_some_and(|ranges| ranges.intersects(start, aligned_size))
            });
        let speculative_pending =
            speculative && !self.write_finished_read_downloads(runtime, start, aligned_size);
        // Preflushable data is downloaded at fences, but only where it is marked
        // (queue_fence_download): the rest of the range still needs this flush.
        if !speculative_pending
            && self.memory_tracker.is_region_preflushable(device_addr, size)
            && !self.has_gpu_writes_not_downloaded_at_fence(start, aligned_size)
        {
            // Fence downloads keep it, once the first read's download is in guest memory.
            area.in_flight = self
                .read_downloads
                .iter()
                .any(|download| download.write_ranges.intersects(start, aligned_size));
            area.preemtive = !area.in_flight;
            // The core keeps this area: a later GPU write to its unmarked pages must arm them
            // again.
            self.read_trapped_ranges.subtract(start, aligned_size);
            return Some(area);
        }
        area.preemtive = !self.is_region_gpu_modified(start, aligned_size as usize);
        self.note_read_back(start, end, !area.preemtive);
        if !area.preemtive
            && !self.read_downloads.is_empty()
            && self.read_downloads_cover(start, aligned_size)
        {
            // All of it on its way, for an earlier read or right behind its GPU write: no new
            // copies. The core took the trap, as below.
            self.read_trapped_ranges.subtract(start, aligned_size);
            if !self.write_finished_read_downloads(runtime, start, aligned_size) {
                area.in_flight = true;
                return Some(area);
            }
            // The host GPU had run them: in guest memory now, nothing is left to wait for.
            area.preemtive = !self.is_region_gpu_modified(start, aligned_size as usize);
            if area.preemtive {
                return Some(area);
            }
        }
        // A preflushable mark persists and downloads later GPU writes at every fence. Native titles
        // instead keep read traps and flush on demand.
        if !area.preemtive {
            self.cpu_read_ranges.add(start, aligned_size);
            self.download_cpu_read_ranges = true;
        }
        // The core consumed this trap before get_flush_area, or keeps this area and has no mark.
        // Forget it so the next GPU write really rearms the core instead of being skipped by the
        // deduplication cache.
        self.read_trapped_ranges.subtract(start, aligned_size);
        Some(area)
    }

    /// The ranges `download_memory` takes besides its own: the guest CPU soon reads those it read
    /// before too.
    fn take_cpu_read_ranges(&mut self, ranges: &mut Vec<(DAddr, u64)>) {
        self.download_cpu_read_ranges = false;
        let gpu_modified_ranges = &self.gpu_modified_ranges;
        self.cpu_read_ranges.for_each(|lower, upper| {
            gpu_modified_ranges.for_each_in_range(lower, upper - lower, |start, end| {
                ranges.push((start, end - start));
            });
        });
    }

    pub fn download_memory(&mut self, runtime: &mut Runtime<'_>, device_addr: DAddr, size: u64) {
        if self.download_cpu_read_ranges {
            let mut ranges = vec![(device_addr, size)];
            self.take_cpu_read_ranges(&mut ranges);
            self.download_ranges_memory(runtime, &ranges);
            return;
        }
        for buffer_id in self.buffers_in_range(device_addr, size) {
            let buffer = &self.slot_buffers[buffer_id];
            let start = device_addr.max(buffer.cpu_addr());
            let end = (device_addr + size).min(buffer.cpu_addr() + buffer.size_bytes() as u64);
            if start < end {
                self.download_buffer_memory_range(runtime, buffer_id, start, end - start);
            }
        }
    }

    /// The part of a range that a buffer holds.
    fn part_in_buffer(
        &self,
        buffer_id: BufferId,
        addr: DAddr,
        size: u64,
    ) -> Option<(DAddr, DAddr)> {
        let buffer = &self.slot_buffers[buffer_id];
        let begin = addr.max(buffer.cpu_addr());
        let end = (addr + size).min(buffer.cpu_addr() + buffer.size_bytes() as u64);
        (begin < end).then_some((begin, end))
    }

    /// Takes the GPU-written bytes of a part of a buffer to be downloaded: they are no longer
    /// GPU-modified. (start, end) of each.
    fn take_download_ranges(&mut self, begin: DAddr, size: u64) -> Vec<(DAddr, DAddr)> {
        let mut runs = Vec::new();
        self.memory_tracker.for_each_download_range_and_clear(begin, size, |addr, range_size| {
            runs.push((addr, range_size));
        });
        let mut result = Vec::new();
        for (addr, range_size) in runs {
            result.extend(self.gpu_modified_ranges.ranges_in(addr, range_size));
            self.clear_replaced_download(addr, range_size);
            self.gpu_modified_ranges.subtract(addr, range_size);
        }
        result
    }

    /// Records the copies of `staged` into `staging`, one command for each buffer.
    fn record_downloads(
        &mut self,
        runtime: &mut Runtime<'_>,
        staging: &StagingBufferRef,
        staged: &mut [Download],
    ) {
        staged.sort_by_key(|download| download.buffer_id);
        for group in staged.chunk_by_mut(|a, b| a.buffer_id == b.buffer_id) {
            let buffer = &mut self.slot_buffers[group[0].buffer_id];
            let mut buffer_copies = Vec::with_capacity(group.len());
            for download in group {
                download.copy.dst_offset += staging.offset;
                buffer.mark_usage(runtime, download.copy.src_offset, download.copy.size as u64);
                buffer_copies.push(download.copy);
            }
            runtime.copy_buffer(staging.buffer, buffer.handle(), &buffer_copies, true, false);
        }
    }

    /// Once the host GPU ran the copies: the CPU writes collected meanwhile keep their bytes too.
    fn land_downloads(
        &self,
        staging: Option<&StagingBufferRef>,
        staged: &[Download],
        mapped: &[Download],
    ) {
        let address_of = |download: &Download| {
            self.slot_buffers[download.buffer_id].cpu_addr() + download.copy.src_offset
        };
        let mut landing_begin = !0;
        let mut landing_end = 0;
        for download in staged.iter().chain(mapped) {
            let address = address_of(download);
            landing_begin = address.min(landing_begin);
            landing_end = landing_end.max(address + download.copy.size as u64);
        }
        let _landing = DownloadLanding::new(landing_begin, landing_end, Source::BufferCache);
        let cpu_written = self.pending_cpu_write_ranges();
        if let Some(staging) = staging {
            let bytes = staging.mapped_span();
            for download in staged {
                let at = (download.copy.dst_offset - staging.offset) as usize;
                self.write_downloaded_memory(
                    &cpu_written,
                    address_of(download),
                    &bytes[at..at + download.copy.size],
                );
            }
        }
        for download in mapped {
            let at = download.copy.src_offset as usize;
            self.write_downloaded_memory(
                &cpu_written,
                address_of(download),
                &self.slot_buffers[download.buffer_id].mapped()[at..at + download.copy.size],
            );
        }
    }

    fn download_ranges_memory(&mut self, runtime: &mut Runtime<'_>, ranges: &[(DAddr, u64)]) {
        let mut staged = Vec::new();
        let mut mapped = Vec::new();
        let mut total_size_bytes = 0;
        for &(device_addr, size) in ranges {
            for buffer_id in self.buffers_in_range(device_addr, size) {
                let Some((begin, end)) = self.part_in_buffer(buffer_id, device_addr, size) else {
                    continue;
                };
                let buffer_addr = self.slot_buffers[buffer_id].cpu_addr();
                let is_mapped = !self.slot_buffers[buffer_id].mapped().is_empty();
                for (start, range_end) in self.take_download_ranges(begin, end - begin) {
                    let copy = BufferCopy {
                        src_offset: start - buffer_addr,
                        dst_offset: total_size_bytes,
                        size: (range_end - start) as usize,
                    };
                    if is_mapped {
                        mapped.push(Download { buffer_id, copy });
                        continue;
                    }
                    staged.push(Download { buffer_id, copy });
                    total_size_bytes += align_up(range_end - start, 64);
                }
            }
        }
        if staged.is_empty() && mapped.is_empty() {
            return;
        }
        if staged.is_empty() {
            runtime.finish_for_host_read();
            self.land_downloads(None, &staged, &mapped);
        } else {
            let staging = runtime.download_staging_buffer(total_size_bytes as usize, false);
            self.record_downloads(runtime, &staging, &mut staged);
            runtime.finish_for_host_read();
            self.land_downloads(Some(&staging), &staged, &mapped);
        }
    }

    /// `download_memory` for a guest CPU read: submits the copies without waiting for the host GPU,
    /// for `finish_read_downloads` to write to guest memory. Their ranges stay GPU-modified until
    /// then, and another read of them waits for these copies (`get_flush_area`: in_flight).
    pub fn download_memory_for_read(
        &mut self,
        runtime: &mut Runtime<'_>,
        device_addr: DAddr,
        size: u64,
    ) {
        self.write_completed_read_downloads(runtime);
        // Early downloads still to record are of older writes: they go first.
        self.record_early_downloads(runtime);
        let mut ranges = vec![(device_addr, size)];
        if self.download_cpu_read_ranges {
            self.take_cpu_read_ranges(&mut ranges);
        }
        let extra = self.adjacent_read_ranges(device_addr, size);
        self.record_read_download(runtime, &ranges, false, &extra);
    }

    fn adjacent_read_ranges(&mut self, addr: DAddr, size: u64) -> [(DAddr, u64); 2] {
        const MAX_RUN_BYTES: u64 = 256 << 10;
        const NONE: [(DAddr, u64); 2] = [(0, 0); 2];
        if self.read_run_page_allowed.is_none()
            || size == 0
            || !self.is_region_gpu_modified(addr, size as usize)
        {
            return NONE;
        }
        let begin = align_down(addr, DEVICE_PAGESIZE);
        let end = align_up(addr + size, DEVICE_PAGESIZE);
        if end - begin >= MAX_RUN_BYTES {
            return NONE;
        }
        let id = self.page_table[(begin >> CACHING_PAGEBITS) as usize];
        if !id.is_valid() {
            return NONE;
        }
        let buffer = &self.slot_buffers[id];
        let buffer_begin = buffer.cpu_addr();
        let buffer_end = buffer_begin + buffer.size_bytes() as u64;
        if begin < buffer_begin || end > buffer_end {
            return NONE;
        }

        let pending = self.pending_cpu_write_ranges();
        let gpu_modified_ranges = &self.gpu_modified_ranges;
        let memory_tracker = &mut self.memory_tracker;
        let read_run_page_allowed = &self.read_run_page_allowed;
        let mut eligible = |page: DAddr| {
            gpu_modified_ranges.intersects(page, DEVICE_PAGESIZE)
                && memory_tracker.is_region_gpu_modified(page, DEVICE_PAGESIZE)
                && !memory_tracker.is_region_cpu_modified(page, DEVICE_PAGESIZE)
                && !memory_tracker.is_region_preflushable(page, DEVICE_PAGESIZE)
                && !pending.intersects(page, DEVICE_PAGESIZE)
                && read_run_page_allowed
                    .as_ref()
                    .is_some_and(|allowed| allowed(page, DEVICE_PAGESIZE))
        };
        let mut run_begin = begin;
        let mut run_end = end;
        while run_end - run_begin < MAX_RUN_BYTES
            && buffer_end - run_end >= DEVICE_PAGESIZE
            && eligible(run_end)
        {
            run_end += DEVICE_PAGESIZE;
        }
        while run_end - run_begin < MAX_RUN_BYTES
            && run_begin - buffer_begin >= DEVICE_PAGESIZE
            && eligible(run_begin - DEVICE_PAGESIZE)
        {
            run_begin -= DEVICE_PAGESIZE;
        }
        [(end, run_end - end), (run_begin, begin - run_begin)]
    }

    /// `record_range` of RecordReadDownload.
    fn record_read_range(
        &mut self,
        copies: &mut Vec<ReadCopy>,
        total_size_bytes: &mut u64,
        range_addr: DAddr,
        range_size: u64,
        speculative: bool,
    ) {
        for buffer_id in self.buffers_in_range(range_addr, range_size) {
            let Some((begin, end)) = self.part_in_buffer(buffer_id, range_addr, range_size) else {
                continue;
            };
            let buffer_addr = self.slot_buffers[buffer_id].cpu_addr();
            // The bytes download_ranges_memory takes, but they stay GPU-modified until they are in
            // guest memory (write_read_downloads).
            let mut runs = Vec::new();
            self.memory_tracker.for_each_download_range(begin, end - begin, false, |addr, size| {
                runs.push((addr, size));
            });
            for (run_addr, run_size) in runs {
                for (start, range_end) in self.gpu_modified_ranges.ranges_in(run_addr, run_size) {
                    // Skip bytes a required copy already brings. Speculative copies can be
                    // discarded and cannot stand in for a required copy.
                    let mut gaps = Vec::new();
                    let mut next = start;
                    self.read_download_ranges.for_each_in_range(
                        start,
                        range_end - start,
                        |lower, upper| {
                            if lower > next {
                                gaps.push((next, lower));
                            }
                            next = next.max(upper);
                        },
                    );
                    if next < range_end {
                        gaps.push((next, range_end));
                    }
                    for (gap_begin, gap_end) in gaps {
                        copies.push(ReadCopy {
                            buffer_id,
                            copy: BufferCopy {
                                src_offset: gap_begin - buffer_addr,
                                dst_offset: *total_size_bytes,
                                size: (gap_end - gap_begin) as usize,
                            },
                            begin: gap_begin,
                            speculative,
                        });
                        *total_size_bytes += align_up(gap_end - gap_begin, 64);
                        if !speculative {
                            self.read_download_ranges.add(gap_begin, gap_end - gap_begin);
                        }
                    }
                }
                // The downloads taken at fences are older: they must not land over these.
                if !speculative {
                    self.clear_fence_downloads(run_addr, run_size);
                }
            }
        }
    }

    /// Records a read download of the GPU-modified bytes over `ranges` that no read download brings
    /// yet. A read's download is submitted at once; an early one goes with the GPU thread's next
    /// submission.
    fn record_read_download(
        &mut self,
        runtime: &mut Runtime<'_>,
        ranges: &[(DAddr, u64)],
        early: bool,
        extra: &[(DAddr, u64)],
    ) {
        let mut copies = Vec::new();
        let mut total_size_bytes = 0;
        for &(range_addr, range_size) in ranges {
            self.record_read_range(
                &mut copies,
                &mut total_size_bytes,
                range_addr,
                range_size,
                false,
            );
        }
        if copies.is_empty() {
            return;
        }
        let mut download =
            ReadDownload { early, first_extra_copy: copies.len(), ..ReadDownload::default() };
        for &(range_addr, range_size) in extra {
            if range_size != 0 {
                self.record_read_range(
                    &mut copies,
                    &mut total_size_bytes,
                    range_addr,
                    range_size,
                    true,
                );
            }
        }
        for entry in &copies {
            download.add_copy_range(entry.begin, entry.copy.size as u64, entry.speculative);
        }
        let staging = runtime.download_staging_buffer(total_size_bytes as usize, true);
        for entry in &mut copies {
            let buffer = &mut self.slot_buffers[entry.buffer_id];
            entry.copy.dst_offset += staging.offset;
            buffer.mark_usage(runtime, entry.copy.src_offset, entry.copy.size as u64);
            download.copies.push(BufferCopy {
                src_offset: buffer.cpu_addr() + entry.copy.src_offset,
                dst_offset: entry.copy.dst_offset,
                size: entry.copy.size,
            });
        }
        copies.sort_by_key(|entry| entry.buffer_id);
        for group in copies.chunk_by(|a, b| a.buffer_id == b.buffer_id) {
            let buffer_copies: Vec<BufferCopy> = group.iter().map(|entry| entry.copy).collect();
            // Mapped buffers too: the GPU thread's later work may write them before the copy is
            // read.
            let handle = self.slot_buffers[group[0].buffer_id].handle();
            runtime.copy_buffer(staging.buffer, handle, &buffer_copies, true, false);
        }
        download.staging = staging;
        // A read waits for its copies; an early download's go with the next submission.
        download.tick =
            if early { runtime.queue_for_host_read() } else { runtime.submit_for_host_read() };
        if early {
            self.pending_early_downloads += 1;
            self.early_bytes_this_frame += total_size_bytes;
        }
        self.read_downloads.push_back(download);
        G_READ_DOWNLOADS.fetch_add(1, Ordering::Release);
    }

    /// Resolves a pending unlent read download once `GPURender` has published its staging buffer
    /// and GPU tick (`BufferCache::ResolvePendingReadDownload`, the upstream reference `buffer_cache.h`).
    fn resolve_pending_read_download(download: &mut ReadDownload) -> bool {
        let Some(pending) = &download.pending else {
            return true;
        };
        let tick = pending.tick.load(Ordering::Acquire);
        if tick == 0 {
            return false;
        }
        if let Some(staging) =
            pending.staging.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
        {
            download.staging = staging;
            // Adjust dst_offset by the staging buffer's base offset once staging is assigned.
            if download.staging.offset != 0 {
                for copy in &mut download.copies {
                    copy.dst_offset += download.staging.offset;
                }
            }
        }
        download.tick = tick;
        download.pending = None;
        true
    }

    /// Prepares an unlent read/early download on `GPUBack` without touching `Scheduler` or
    /// `StagingBufferPool` (`BufferCache::PrepareUnlentDownloadRanges`, the upstream reference `buffer_cache.h:1045-1135`).
    fn prepare_unlent_download_ranges(
        &mut self,
        runtime: &mut Runtime<'_>,
        ranges: &[(DAddr, u64)],
        early: bool,
        extra: &[(DAddr, u64)],
    ) -> Nx2UnlentReadDownload {
        let mut out = Nx2UnlentReadDownload { early, ..Nx2UnlentReadDownload::default() };
        let mut copies = Vec::new();
        let mut total_size_bytes = 0u64;
        for &(range_addr, range_size) in ranges {
            self.record_read_range(
                &mut copies,
                &mut total_size_bytes,
                range_addr,
                range_size,
                false,
            );
        }
        if copies.is_empty() {
            return out;
        }
        let mut download =
            ReadDownload { early, first_extra_copy: copies.len(), ..ReadDownload::default() };
        for &(range_addr, range_size) in extra {
            if range_size != 0 {
                self.record_read_range(
                    &mut copies,
                    &mut total_size_bytes,
                    range_addr,
                    range_size,
                    true,
                );
            }
        }
        for entry in &copies {
            download.add_copy_range(entry.begin, entry.copy.size as u64, entry.speculative);
        }
        out.copies.reserve(copies.len());
        for entry in &copies {
            let buffer = &mut self.slot_buffers[entry.buffer_id];
            buffer.mark_usage(runtime, entry.copy.src_offset, entry.copy.size as u64);
            download.copies.push(BufferCopy {
                src_offset: buffer.cpu_addr() + entry.copy.src_offset,
                dst_offset: entry.copy.dst_offset,
                size: entry.copy.size,
            });
            out.copies.push(Nx2UnlentReadCopy { src: buffer.handle(), region: entry.copy });
        }
        let pending = Arc::new(Nx2PendingReadTick::default());
        out.total_size_bytes = total_size_bytes;
        out.pending = Some(Arc::clone(&pending));
        download.pending = Some(pending);
        if early {
            self.pending_early_downloads += 1;
            self.early_bytes_this_frame += total_size_bytes;
        }
        self.read_downloads.push_back(download);
        G_READ_DOWNLOADS.fetch_add(1, Ordering::Release);
        out
    }

    /// Prepares a buffer-only CPU readback on `GPUBack` for `GPURender` (`PrepareUnlentReadDownload`,
    /// The upstream reference `buffer_cache.h:1138-1164`).
    pub fn prepare_unlent_read_download(
        &mut self,
        runtime: &mut Runtime<'_>,
        device_addr: DAddr,
        size: u64,
    ) -> Nx2UnlentReadDownload {
        self.write_completed_read_downloads(runtime);
        let mut ranges = Vec::with_capacity(1 + self.early_pages.len());
        ranges.push((device_addr, size));
        for page in self.early_pages.drain(..) {
            ranges.push((page, DEVICE_PAGESIZE));
        }
        if self.download_cpu_read_ranges {
            self.download_cpu_read_ranges = false;
            let cpu_ranges = self.cpu_read_ranges.ranges();
            for (lower, upper) in cpu_ranges {
                for (start, end) in self.gpu_modified_ranges.ranges_in(lower, upper - lower) {
                    ranges.push((start, end - start));
                }
            }
        }
        let extra = self.adjacent_read_ranges(device_addr, size);
        self.prepare_unlent_download_ranges(runtime, &ranges, false, &extra)
    }

    /// Prepares queued speculative early downloads on `GPUBack` for an unlent compute dispatch
    /// (`PrepareUnlentEarlyDownload`, the upstream reference `buffer_cache.h:1166-1185`).
    pub fn prepare_unlent_early_download(
        &mut self,
        runtime: &mut Runtime<'_>,
    ) -> Nx2UnlentReadDownload {
        if self.early_pages.is_empty() {
            return Nx2UnlentReadDownload::default();
        }
        let pages: Vec<(DAddr, u64)> =
            self.early_pages.drain(..).map(|page| (page, DEVICE_PAGESIZE)).collect();
        if self.pending_early_downloads >= MAX_PENDING_EARLY_DOWNLOADS
            || self.early_bytes_this_frame >= EARLY_BYTES_PER_FRAME
        {
            return Nx2UnlentReadDownload::default();
        }
        self.prepare_unlent_download_ranges(runtime, &pages, true, &[])
    }

    /// The tick of the newest read download over the range: those before it are written first. None is left out but the
    /// unfinished ones where only finished ones count.
    pub fn read_download_tick(
        &mut self,
        runtime: &Runtime<'_>,
        device_addr: DAddr,
        size: u64,
    ) -> Option<u64> {
        let finished_only = T_FINISHED_READS_ONLY.get();
        let mut tick = None;
        for download in &mut self.read_downloads {
            if !download.write_ranges.intersects(device_addr, size) {
                continue;
            }
            if !Self::resolve_pending_read_download(download) {
                if finished_only {
                    continue;
                }
                if let Some(pending) = download.pending.clone() {
                    let resolved = pending.wait_tick();
                    Self::resolve_pending_read_download(download);
                    if resolved != u64::MAX {
                        tick = Some(resolved);
                    }
                }
                continue;
            }
            if download.tick == u64::MAX {
                continue;
            }
            if finished_only && !runtime.is_free(download.tick) {
                continue;
            }
            tick = Some(download.tick);
        }
        tick
    }

    /// Writes the `download_memory_for_read` copies over [device_addr, device_addr + size), and
    /// those submitted before them, to guest memory, waiting for the host GPU if it must. Returns
    /// how long it waited for the host GPU (at least 1 ns if it did), or nothing when no download
    /// was over the range.
    pub fn finish_read_downloads(
        &mut self,
        runtime: &mut Runtime<'_>,
        device_addr: DAddr,
        size: u64,
    ) -> Option<u64> {
        let finished_only = T_FINISHED_READS_ONLY.get();
        let mut tick = 0u64;
        let mut has_tick = false;
        let mut pending_wait: Option<Arc<Nx2PendingReadTick>> = None;
        for download in &mut self.read_downloads {
            if !download.write_ranges.intersects(device_addr, size) {
                continue;
            }
            if !Self::resolve_pending_read_download(download) {
                if finished_only {
                    continue;
                }
                pending_wait = download.pending.clone();
                has_tick = false;
                continue;
            }
            if download.tick == u64::MAX {
                continue;
            }
            if finished_only && !runtime.is_free(download.tick) {
                continue;
            }
            pending_wait = None;
            tick = download.tick;
            has_tick = true;
        }
        if !has_tick && pending_wait.is_none() {
            return None;
        }
        let mut waited = 0;
        if let Some(pending) = pending_wait {
            let wait_start = Instant::now();
            let resolved = pending.wait_tick();
            if resolved != 0 && resolved != u64::MAX && !runtime.is_free(resolved) {
                runtime.wait_for_host_read(resolved);
            }
            waited = (wait_start.elapsed().as_nanos() as u64).max(1);
            if resolved == 0 || resolved == u64::MAX {
                return Some(waited);
            }
            tick = resolved;
        } else if !runtime.is_free(tick) {
            let wait_start = Instant::now();
            runtime.wait_for_host_read(tick);
            waited = (wait_start.elapsed().as_nanos() as u64).max(1);
        }
        self.write_read_downloads(runtime, tick);
        Some(waited)
    }

    /// A GPU write into the buffers over [device_addr, device_addr + size), after the read downloads
    /// taken so far: they still write their older bytes to guest memory, as synchronous ones would
    /// have, but a later read takes the range again. `mark_written_buffer` does this for the writes
    /// it records; the query cache's copies of its results call it themselves.
    pub fn outdate_read_downloads(&mut self, device_addr: DAddr, size: u64) {
        // The bytes stay GPU-modified when the downloads land, so a later read downloads them.
        if self.read_downloads.is_empty() {
            return;
        }
        let range_end = device_addr + size;
        for download in &mut self.read_downloads {
            if device_addr >= download.max_end || range_end <= download.min_addr {
                continue;
            }
            download.clean_ranges.subtract(device_addr, size);
            if let Some(speculative) = &mut download.speculative_clean_ranges {
                let write_ranges = &mut download.write_ranges;
                speculative.for_each_in_range(device_addr, size, |lower, upper| {
                    write_ranges.subtract(lower, upper - lower);
                });
                speculative.subtract(device_addr, size);
            }
        }
        self.read_download_ranges.subtract(device_addr, size);
    }

    /// `write_read_downloads` up to the newest read download over the range, if the host GPU ran
    /// it. Returns whether it did.
    fn write_finished_read_downloads(
        &mut self,
        runtime: &mut Runtime<'_>,
        device_addr: DAddr,
        size: u64,
    ) -> bool {
        let mut tick = None;
        for download in &mut self.read_downloads {
            if download.write_ranges.intersects(device_addr, size)
                && Self::resolve_pending_read_download(download)
                && download.tick != u64::MAX
            {
                tick = Some(download.tick);
            }
        }
        let Some(tick) = tick.filter(|tick| runtime.is_free_now(*tick)) else {
            return false;
        };
        self.write_read_downloads(runtime, tick);
        true
    }

    /// The GPU thread recorded a draw or dispatch. After a dispatch, the downloads of the pages
    /// written since that the guest reads after each write go right behind it
    /// (`record_early_downloads`). Those the host GPU has run land in guest memory.
    pub fn note_work_recorded(&mut self, runtime: &mut Runtime<'_>, dispatch: bool) {
        if dispatch {
            // Outside any render pass: the copies go right behind the dispatch.
            self.record_early_downloads(runtime);
        }
        // Early downloads the host GPU ran go to guest memory, where their reads then find them.
        // Check the cached timeline first; rate-limit vkGetSemaphoreCounterValue calls.
        if self.pending_early_downloads == 0 {
            return;
        }
        let front_tick = {
            let Some(front) = self.read_downloads.front_mut() else {
                return;
            };
            if !Self::resolve_pending_read_download(front) {
                return;
            }
            front.tick
        };
        if front_tick == u64::MAX {
            self.write_completed_read_downloads(runtime);
            return;
        }
        let done = if dispatch {
            runtime.is_free(front_tick) || {
                self.early_dispatch_checks = self.early_dispatch_checks.wrapping_add(1);
                self.early_dispatch_checks & 7 == 0 && runtime.is_free_now(front_tick)
            }
        } else {
            self.early_landing_checks = self.early_landing_checks.wrapping_add(1);
            self.early_landing_checks & 31 == 0
                && (runtime.is_free(front_tick) || runtime.is_free_now(front_tick))
        };
        if done {
            self.write_completed_read_downloads(runtime);
        }
    }

    /// A guest read of the pages [begin, end): learns which pages the guest reads after the GPU
    /// writes them. `gpu_modified`: the read found GPU writes not yet in guest memory.
    fn note_read_back(&mut self, begin: DAddr, end: DAddr, gpu_modified: bool) {
        if !gpu_modified && self.read_back_pages.is_empty() {
            return;
        }
        let pages = &mut self.read_back_pages;
        for page in (begin..end).step_by(DEVICE_PAGESIZE as usize) {
            let mut it = pages.partition_point(|entry| entry.page < page);
            if pages.get(it).is_none_or(|entry| entry.page != page) {
                // Learned from reads that find GPU writes.
                if !gpu_modified {
                    continue;
                }
                if pages.len() >= MAX_READ_BACK_PAGES {
                    // The page whose writes were read longest ago makes room.
                    let oldest = pages
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, entry)| entry.last_read)
                        .map_or(0, |(index, _)| index);
                    pages.remove(oldest);
                    it = pages.partition_point(|entry| entry.page < page);
                }
                pages.insert(it, ReadBackPage { page, written: true, ..ReadBackPage::default() });
                self.read_back_first = pages[0].page;
                self.read_back_last = pages[pages.len() - 1].page;
            }
            let entry = &mut pages[it];
            if !entry.written {
                // Nothing new since its last read.
                continue;
            }
            entry.written = false;
            entry.unread_writes = 0;
            entry.reads = (entry.reads + 1).min(EARLY_AFTER_READS);
            self.read_back_reads += 1;
            entry.last_read = self.read_back_reads;
        }
    }

    /// A query result over [device_addr, device_addr + size) that the query cache writes to guest
    /// memory later, at a fence or sync point (QueryCacheBase::CounterReport). On a page that gets
    /// early downloads, a GPU write over it after the report stays GPU-modified when a download
    /// lands it: the older result lands over it, and a later read downloads it again. True when it
    /// keeps the result, which `finish_report` then ends.
    #[must_use]
    pub fn note_report_pending(&mut self, device_addr: DAddr, size: u64) -> bool {
        let page = align_down(device_addr, DEVICE_PAGESIZE);
        if self.read_back_pages.binary_search_by_key(&page, |entry| entry.page).is_err() {
            return false;
        }
        self.pending_reports.push(PendingReport { addr: device_addr, size, rewritten: false });
        true
    }

    /// The query cache wrote a result `note_report_pending` kept to guest memory, or dropped it.
    pub fn finish_report(&mut self, device_addr: DAddr, size: u64) {
        let found = self
            .pending_reports
            .iter()
            .position(|report| report.addr == device_addr && report.size == size);
        if let Some(index) = found {
            self.pending_reports.remove(index);
        }
    }

    /// A GPU write: the pages under it that the guest reads after each write get an early download
    /// once the writing work is recorded.
    fn note_read_back_write(&mut self, device_addr: DAddr, size: u64) {
        let end = device_addr + size;
        for report in &mut self.pending_reports {
            if report.addr < end && device_addr < report.addr + report.size {
                report.rewritten = true;
            }
        }
        let first_page = align_down(device_addr, DEVICE_PAGESIZE);
        let first = self.read_back_pages.partition_point(|entry| entry.page < first_page);
        for entry in &mut self.read_back_pages[first..] {
            if entry.page >= end {
                break;
            }
            entry.written = true;
            if entry.unread_writes < MAX_UNREAD_WRITES {
                entry.unread_writes += 1;
            } else {
                // The guest no longer reads it after its writes.
                entry.reads = 0;
            }
            if entry.reads >= EARLY_AFTER_READS && !self.early_pages.contains(&entry.page) {
                self.early_pages.push(entry.page);
            }
        }
    }

    /// Records the early downloads of the pages written since their last one.
    fn record_early_downloads(&mut self, runtime: &mut Runtime<'_>) {
        if self.early_pages.is_empty() {
            return;
        }
        let pages: Vec<(DAddr, u64)> =
            self.early_pages.drain(..).map(|page| (page, DEVICE_PAGESIZE)).collect();
        // Bounded: past it, the reads of these pages flush on demand.
        if self.pending_early_downloads >= MAX_PENDING_EARLY_DOWNLOADS
            || self.early_bytes_this_frame >= EARLY_BYTES_PER_FRAME
        {
            return;
        }
        self.record_read_download(runtime, &pages, true, &[]);
    }
}

/// Read downloads in guest memory, and the copies of the GPU's engines.
impl BufferCache {
    /// Disarms `ON_CARD` read traps on unaliased pages in `[start, end)` that have no remaining
    /// GPU-modified buffer bytes, GPU-modified images, or owed list words.
    fn disarm_clean_pages(&mut self, runtime: &Runtime<'_>, start: DAddr, end: DAddr) {
        let last = align_up(end, DEVICE_PAGESIZE);
        let mut page = align_down(start, DEVICE_PAGESIZE);
        while page < last {
            if !self.gpu_modified_ranges.intersects(page, DEVICE_PAGESIZE) {
                self.memory_tracker.unmark_region_as_gpu_modified(page, DEVICE_PAGESIZE);
                let has_pending_report = !self.pending_reports.is_empty()
                    && self
                        .pending_reports
                        .iter()
                        .any(|r| r.addr < page + DEVICE_PAGESIZE && r.addr + r.size > page);
                if !has_pending_report
                    && !self
                        .image_async_downloads
                        .as_ref()
                        .is_some_and(|f| f.any(page, DEVICE_PAGESIZE))
                    && !self
                        .image_gpu_modified
                        .as_ref()
                        .is_some_and(|f| f.any(page, DEVICE_PAGESIZE))
                    && !runtime.nx2_owes(page, DEVICE_PAGESIZE)
                    && self
                        .device_memory
                        .disarm_read_traps_if_unaliased(page, DEVICE_PAGESIZE as usize)
                {
                    self.read_trapped_ranges.subtract(page, DEVICE_PAGESIZE);
                }
            }
            page += DEVICE_PAGESIZE;
        }
    }

    /// Whether any read download ready up to `tick` would overwrite a page currently referenced by
    /// an in-flight zero-copy deferred UBO or handle read on `GPURender`.
    #[must_use]
    pub fn read_downloads_overlap_deferred_direct(&mut self, tick: u64) -> bool {
        if !self.deferred_direct_pages.is_active() || self.read_downloads.is_empty() {
            return false;
        }
        for download in &mut self.read_downloads {
            if !Self::resolve_pending_read_download(download) {
                break;
            }
        }
        let mut overlaps = false;
        for download in &self.read_downloads {
            if download.pending.is_some() || (download.tick != u64::MAX && download.tick > tick) {
                break;
            }
            if download.tick == u64::MAX {
                continue;
            }
            download.write_ranges.for_each(|start, end| {
                if self.deferred_direct_pages.any(start, end - start) {
                    overlaps = true;
                }
            });
            if overlaps {
                return true;
            }
        }
        false
    }

    /// Writes the read downloads up to `tick` to guest memory, oldest first (the host GPU past
    /// `tick`).
    pub fn write_read_downloads(&mut self, runtime: &mut Runtime<'_>, tick: u64) {
        for download in &mut self.read_downloads {
            if !Self::resolve_pending_read_download(download) {
                break;
            }
        }
        let completed = self
            .read_downloads
            .iter()
            .take_while(|download| {
                download.pending.is_none() && (download.tick == u64::MAX || download.tick <= tick)
            })
            .count();
        // Drop bytes from earlier completed downloads that a later completed download in the same
        // batch immediately overwrites; clean_ranges stay intact.
        for i in 0..completed.saturating_sub(1) {
            for j in i + 1..completed {
                if self.read_downloads[i].write_ranges.empty() {
                    break;
                }
                let (earlier, later) = (&self.read_downloads[i], &self.read_downloads[j]);
                if later.tick == u64::MAX
                    || later.write_ranges.empty()
                    || later.min_addr >= earlier.max_end
                    || later.max_end <= earlier.min_addr
                {
                    continue;
                }
                let later_ranges = later.write_ranges.ranges();
                for (start, end) in later_ranges {
                    self.read_downloads[i].write_ranges.subtract(start, end - start);
                }
            }
        }
        while self.read_downloads.front().is_some_and(|download| {
            download.pending.is_none() && (download.tick == u64::MAX || download.tick <= tick)
        }) {
            let mut download = self.read_downloads.pop_front().expect("there is one");
            if download.tick == u64::MAX {
                if download.early {
                    self.pending_early_downloads -= 1;
                }
                G_READ_DOWNLOADS.fetch_sub(1, Ordering::Release);
                continue;
            }
            // Guest memory this writes. The guest CPU writes collected from now on store their
            // bytes once this download is in guest memory.
            let mut landing_begin = !0;
            let mut landing_end = 0;
            for copy in &download.copies {
                landing_begin = copy.src_offset.min(landing_begin);
                landing_end = landing_end.max(copy.src_offset + copy.size as u64);
            }
            let landing = DownloadLanding::new(landing_begin, landing_end, Source::BufferCache);
            // CPU writes are collected before they reach guest memory, and stay pending until
            // applied, which takes them out of write_ranges (claim_cpu_writes): either way they
            // keep their bytes.
            let cpu_written = self.pending_cpu_write_ranges();
            for copy in &download.copies[download.first_extra_copy..] {
                let end = copy.src_offset + copy.size as u64;
                let mut start = copy.src_offset;
                while start < end {
                    let stop = end.min(align_down(start, DEVICE_PAGESIZE) + DEVICE_PAGESIZE);
                    if !self.memory_tracker.is_region_gpu_modified(start, stop - start)
                        || self.memory_tracker.is_region_cpu_modified(start, stop - start)
                    {
                        if let Some(speculative) = &mut download.speculative_clean_ranges {
                            speculative.subtract(start, stop - start);
                        }
                        download.write_ranges.subtract(start, stop - start);
                    }
                    start = stop;
                }
            }
            let bytes = download.staging.mapped_span();
            for copy in &download.copies {
                let at = (copy.dst_offset - download.staging.offset) as usize;
                let data = &bytes[at..at + copy.size];
                download.write_ranges.for_each_in_range(
                    copy.src_offset,
                    copy.size as u64,
                    |start, end| {
                        let from = (start - copy.src_offset) as usize;
                        let to = (end - copy.src_offset) as usize;
                        self.write_downloaded_memory(&cpu_written, start, &data[from..to]);
                    },
                );
            }
            // A query result older than these bytes lands over them later: they stay GPU-modified,
            // for a later read to download again.
            for report in self.pending_reports.iter().filter(|report| report.rewritten) {
                download.clean_ranges.subtract(report.addr, report.size);
                if let Some(speculative) = &mut download.speculative_clean_ranges {
                    speculative.subtract(report.addr, report.size);
                }
                self.read_download_ranges.subtract(report.addr, report.size);
            }
            let clean = download.clean_ranges.ranges();
            let speculative = download
                .speculative_clean_ranges
                .as_ref()
                .map(RangeSet::ranges)
                .unwrap_or_default();
            for &(start, end) in &clean {
                self.gpu_modified_ranges.subtract(start, end - start);
                self.read_download_ranges.subtract(start, end - start);
            }
            for &(start, end) in &speculative {
                self.gpu_modified_ranges.subtract(start, end - start);
            }
            // As a synchronous download leaves them: pages without GPU-modified bytes left are
            // clean in the tracker too. Also disarm `ON_CARD` read traps on unaliased pages with
            // no remaining GPU-modified image or owed list words so the guest CPU does not fault
            // and drain `GPURender` on pages already landed in guest memory.
            for &(start, end) in clean.iter().chain(&speculative) {
                self.disarm_clean_pages(runtime, start, end);
            }
            // Freed by tick_frame.
            if !download.copies.is_empty() {
                self.async_buffers_death_ring.push_back(download.staging);
            }
            if download.early {
                self.pending_early_downloads -= 1;
            }
            G_READ_DOWNLOADS.fetch_sub(1, Ordering::Release);
            drop(landing);
        }
    }

    /// `write_read_downloads` for those the host GPU has completed: nothing waits.
    fn write_completed_read_downloads(&mut self, runtime: &mut Runtime<'_>) {
        let mut max_free_tick: Option<u64> = None;
        let mut has_cancelled = false;
        for download in &mut self.read_downloads {
            if !Self::resolve_pending_read_download(download) {
                break;
            }
            if download.tick == u64::MAX {
                has_cancelled = true;
                continue;
            }
            if !runtime.is_free(download.tick) {
                break;
            }
            max_free_tick = Some(download.tick);
        }
        if let Some(tick) = max_free_tick {
            self.write_read_downloads(runtime, tick);
        } else if has_cancelled {
            self.write_read_downloads(runtime, 0);
        }
    }

    /// Whether every GPU-modified byte in the range is in a read download's `clean_ranges`.
    fn read_downloads_cover(&self, device_addr: DAddr, size: u64) -> bool {
        let mut covered = true;
        self.gpu_modified_ranges.for_each_in_range(device_addr, size, |start, end| {
            let mut next = start;
            self.read_download_ranges.for_each_in_range(start, end - start, |lower, upper| {
                covered = covered && lower <= next;
                next = next.max(upper);
            });
            covered = covered && next >= end;
        });
        covered
    }

    /// Cancels pending downloads over the range (fences' and reads'), so none writes them over newer
    /// bytes. Those bytes reach guest memory later if at all (a GPU copy, a clear, an inline or a
    /// discarded write), so read downloads already taken land first: their reads get what a
    /// synchronous flush would have written.
    pub fn clear_download(&mut self, runtime: &mut Runtime<'_>, device_addr: DAddr, size: u64) {
        let _ = self.finish_read_downloads(runtime, device_addr, size);
        self.clear_replaced_download(device_addr, size);
    }

    /// `clear_download` where guest memory gets the newer bytes before a read can find the range: a
    /// guest CPU write, a synchronous download landing, or a GPU-side write whose read downloads
    /// MemoryManager landed first. Read downloads leave the range rather than land, so this never
    /// waits for the host GPU.
    pub fn clear_replaced_download(&mut self, device_addr: DAddr, size: u64) {
        self.clear_fence_downloads(device_addr, size);
        if self.read_downloads.is_empty() {
            return;
        }
        let range_end = device_addr + size;
        for download in &mut self.read_downloads {
            if device_addr >= download.max_end || range_end <= download.min_addr {
                continue;
            }
            download.write_ranges.subtract(device_addr, size);
            download.clean_ranges.subtract(device_addr, size);
            if let Some(speculative) = &mut download.speculative_clean_ranges {
                speculative.subtract(device_addr, size);
            }
        }
        self.read_download_ranges.subtract(device_addr, size);
    }

    /// `clear_download`, for the downloads taken at fences only.
    fn clear_fence_downloads(&mut self, device_addr: DAddr, size: u64) {
        for ranges in self
            .pending_download_ranges
            .iter_mut()
            .chain([&mut self.uncommitted_gpu_modified_ranges])
            .chain(&mut self.committed_gpu_modified_ranges)
        {
            if !ranges.empty() {
                ranges.subtract(device_addr, size);
            }
        }
    }

    /// `gpu_written_dest`: the destination ranges that took GPU-written bytes, which guest memory
    /// doesn't hold until they are downloaded.
    ///
    /// The C++ ends with `gpu_memory->InvalidateRegion(dest_address, amount, ShaderCache)`, which
    /// reaches the rasterizer: the caller does that when this returned true.
    pub fn dma_copy(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
        src_address: GPUVAddr,
        dest_address: GPUVAddr,
        amount: u64,
        gpu_written_dest: Option<&mut Vec<(DAddr, usize)>>,
    ) -> bool {
        let (Some(cpu_src_address), Some(cpu_dest_address)) = (
            gpu_memory.gpu_to_cpu_address(src_address),
            gpu_memory.gpu_to_cpu_address(dest_address),
        ) else {
            return false;
        };
        let source_dirty = self.is_region_registered(cpu_src_address, amount as usize);
        let dest_dirty = self.is_region_registered(cpu_dest_address, amount as usize);
        if !source_dirty && !dest_dirty {
            return false;
        }
        // GPU-written list words owed in either range land first (Nx2ListIndirect): the guest copy
        // below would take the source's placeholders, and a word the copy covers in part keeps its
        // other bytes.
        self.nx2_land_owed(runtime, cpu_src_address, amount);
        self.nx2_land_owed(runtime, cpu_dest_address, amount);

        self.clear_download(runtime, cpu_dest_address, amount);
        self.mark_vertex_buffers_stale(cpu_dest_address, amount);
        self.note_uniform_write(cpu_dest_address, amount);

        let mut buffer_a;
        let mut buffer_b;
        loop {
            channel!(self).has_deleted_buffers = false;
            buffer_a = self.find_buffer(runtime, cpu_src_address, amount as u32, false);
            buffer_b = self.find_buffer(runtime, cpu_dest_address, amount as u32, false);
            if !channel!(self).has_deleted_buffers {
                break;
            }
        }
        for (buffer, address) in [(buffer_a, cpu_src_address), (buffer_b, cpu_dest_address)] {
            self.synchronize_buffer(
                runtime,
                buffer,
                address,
                amount as u32,
                OwedReader::Bind,
                false,
            );
        }
        let copy = BufferCopy {
            src_offset: u64::from(self.slot_buffers[buffer_a].offset(cpu_src_address)),
            dst_offset: u64::from(self.slot_buffers[buffer_b].offset(cpu_dest_address)),
            size: amount as usize,
        };

        let mut tmp_intervals = Vec::new();
        for (base, base_end) in self.gpu_modified_ranges.ranges_in(cpu_src_address, amount) {
            let size = base_end - base;
            let new_base_address = cpu_dest_address + (base - cpu_src_address);
            tmp_intervals.push((new_base_address, size as usize));
            nx2::nx2_mark_gpu_written(new_base_address, size);
            self.queue_fence_download(new_base_address, size);
        }
        // This subtraction in this order is important for overlapping copies.
        self.gpu_modified_ranges.subtract(cpu_dest_address, amount);
        let has_new_downloads = !tmp_intervals.is_empty();
        for &(address, size) in &tmp_intervals {
            self.gpu_modified_ranges.add(address, size as u64);
            self.note_read_back_write(address, size as u64);
        }
        // The copy rewrites all of the destination, not only the bytes that came from GPU-written
        // source data: a command list page's copy taken before it no longer holds the page.
        self.nx2_note_list_write(buffer_b, cpu_dest_address, amount);
        self.slot_buffers[buffer_a].mark_usage(runtime, copy.src_offset, amount);
        self.slot_buffers[buffer_b].mark_usage(runtime, copy.dst_offset, amount);
        runtime.copy_buffer(
            self.slot_buffers[buffer_b].handle(),
            self.slot_buffers[buffer_a].handle(),
            &[copy],
            true,
            false,
        );
        if let Some(gpu_written_dest) = gpu_written_dest {
            *gpu_written_dest = tmp_intervals;
        }
        if has_new_downloads {
            self.memory_tracker.mark_region_as_gpu_modified(cpu_dest_address, amount);
            self.arm_read_traps(cpu_dest_address, amount);
            let gpu_page_begin = align_down(cpu_dest_address, DEVICE_PAGESIZE);
            let gpu_page_end = align_up(cpu_dest_address + amount, DEVICE_PAGESIZE);
            self.note_uniform_write(gpu_page_begin, gpu_page_end - gpu_page_begin);
            if GPU_FENCE_BEHAVIOR != GpuFenceBehavior::Default {
                runtime.finish();
            }
        }

        let mut bytes = vec![0; amount as usize];
        self.device_memory.read_block_unsafe(cpu_src_address, &mut bytes);
        self.device_memory.write_block_unsafe(cpu_dest_address, &bytes);
        true
    }

    pub fn dma_clear(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
        dst_address: GPUVAddr,
        amount: u64,
        value: u32,
    ) -> bool {
        let Some(cpu_dst_address) = gpu_memory.gpu_to_cpu_address(dst_address) else {
            return false;
        };
        // amount counts words: the range is checked in bytes, as it is cleared.
        let size = amount * 4;
        if !self.is_region_registered(cpu_dst_address, size as usize) {
            return false;
        }

        self.clear_download(runtime, cpu_dst_address, size);
        self.gpu_modified_ranges.subtract(cpu_dst_address, size);
        self.note_uniform_write(cpu_dst_address, size);

        let buffer = self.find_buffer(runtime, cpu_dst_address, size as u32, false);
        // As dma_copy: the CPU's bytes on these pages reach the buffer first. A command list page
        // is copied from the buffer whole after the clear (nx2_copy_list_pages).
        self.synchronize_buffer(
            runtime,
            buffer,
            cpu_dst_address,
            size as u32,
            OwedReader::Bind,
            false,
        );
        let dest_buffer = &mut self.slot_buffers[buffer];
        let offset = dest_buffer.offset(cpu_dst_address);
        runtime.clear_buffer(dest_buffer.handle(), offset, size as usize, value);
        dest_buffer.mark_usage(runtime, u64::from(offset), size);
        self.nx2_note_list_write(buffer, cpu_dst_address, size);
        true
    }

    pub fn obtain_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
        gpu_addr: GPUVAddr,
        size: u32,
        sync_info: ObtainBufferSynchronize,
        post_op: ObtainBufferOperation,
    ) -> (BufferId, u32) {
        match gpu_memory.gpu_to_cpu_address(gpu_addr) {
            Some(device_addr) => {
                self.obtain_cpu_buffer(runtime, device_addr, size, sync_info, post_op)
            }
            None => (NULL_BUFFER_ID, 0),
        }
    }

    pub fn obtain_cpu_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        device_addr: DAddr,
        size: u32,
        sync_info: ObtainBufferSynchronize,
        post_op: ObtainBufferOperation,
    ) -> (BufferId, u32) {
        let buffer_id = self.find_buffer(runtime, device_addr, size, false);

        // synchronize op
        if sync_info == ObtainBufferSynchronize::FullSynchronize {
            self.synchronize_buffer(runtime, buffer_id, device_addr, size, OwedReader::Bind, false);
        }

        let offset = self.slot_buffers[buffer_id].offset(device_addr);
        match post_op {
            ObtainBufferOperation::MarkAsWritten => {
                self.mark_written_buffer(runtime, buffer_id, device_addr, size, false);
                self.slot_buffers[buffer_id].mark_usage(
                    runtime,
                    u64::from(offset),
                    u64::from(size),
                );
            }
            ObtainBufferOperation::DiscardWrite => {
                self.clear_download(runtime, device_addr, u64::from(size));
                self.gpu_modified_ranges.subtract(device_addr, u64::from(size));
            }
            ObtainBufferOperation::DoNothing | ObtainBufferOperation::MarkQuery => {}
        }

        (buffer_id, offset)
    }
}

/// `Settings::values.gpu_fence_behavior`
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuFenceBehavior {
    Default,
    Balanced,
    Accurate,
}
const GPU_FENCE_BEHAVIOR: GpuFenceBehavior = GpuFenceBehavior::Default;

/// `Settings::values.native_compute_write_mark`
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NativeComputeWriteMark {
    Auto,
    Full,
}
const NATIVE_COMPUTE_WRITE_MARK: NativeComputeWriteMark = NativeComputeWriteMark::Auto;

/// `GetNativeMacroEngine().native_turing` and `KeplerCompute::IsNativeMode()`: every program here is
/// one of the Switch 2.
const NATIVE: bool = true;

/// The address and size of a bindless constant buffer descriptor.
const fn decode_bindless_cbuf(raw_desc: u64) -> (GPUVAddr, u64) {
    ((raw_desc & 0x1fff_ffff_ffff) << 4, ((raw_desc >> 45) & 0x3ffff) << 4)
}

/// `new_binding` keeps the buffer of the binding before it when the range is the same.
fn keep_buffer(prev: &Binding, new_binding: &mut Binding) {
    if prev.buffer_id.is_valid()
        && prev.buffer_id != NULL_BUFFER_ID
        && prev.device_addr == new_binding.device_addr
        && prev.size == new_binding.size
        && prev.gpu_addr == new_binding.gpu_addr
    {
        new_binding.buffer_id = prev.buffer_id;
    }
}

/// What the pipelines bind.
impl BufferCache {
    pub fn bind_graphics_uniform_buffer(
        &mut self,
        gpu_memory: &MemoryManager,
        stage: usize,
        index: u32,
        gpu_addr: GPUVAddr,
        size: u32,
    ) {
        let bit = 1 << index;
        let gpu_page = gpu_addr & !0xfff;
        let Some(page) = self.lookup_gpu_page_device(gpu_memory, gpu_page) else {
            channel!(self).uniform_buffers[stage][index as usize] = NULL_BINDING;
            channel!(self).unresolved_uniform_buffers[stage] &= !bit;
            return;
        };
        let device_addr = (page & !0xfff) + (gpu_addr & 0xfff);
        let channel_state = &mut channel!(self);
        let current = &mut channel_state.uniform_buffers[stage][index as usize];
        if current.buffer_id.is_valid() && current.buffer_id != NULL_BUFFER_ID {
            if current.device_addr == device_addr && current.size == size {
                channel_state.unresolved_uniform_buffers[stage] &= !bit;
                return;
            }
            if GPU_FENCE_BEHAVIOR != GpuFenceBehavior::Accurate
                && self.slot_buffers[current.buffer_id].is_in_bounds(device_addr, u64::from(size))
            {
                current.device_addr = device_addr;
                current.size = size;
                channel_state.unresolved_uniform_buffers[stage] &= !bit;
                return;
            }
        }
        *current = Binding { device_addr, size, ..Binding::default() };
        channel_state.unresolved_uniform_buffers[stage] |= bit;
    }

    pub fn disable_graphics_uniform_buffer(&mut self, stage: usize, index: u32) {
        let channel_state = &mut channel!(self);
        channel_state.unresolved_uniform_buffers[stage] &= !(1 << index);
        channel_state.uniform_buffers[stage][index as usize] = NULL_BINDING;
    }

    pub fn update_graphics_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &MemoryManager,
        is_indexed: bool,
        mut skip_storage_update: bool,
    ) {
        loop {
            channel!(self).has_deleted_buffers = false;
            self.do_update_graphics_buffers(
                runtime,
                maxwell3d,
                gpu_memory,
                is_indexed,
                skip_storage_update,
            );
            skip_storage_update = false;
            if !channel!(self).has_deleted_buffers {
                break;
            }
        }
    }

    pub fn update_compute_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
    ) {
        self.draw_generation += 1;
        loop {
            channel!(self).has_deleted_buffers = false;
            self.do_update_compute_buffers(runtime, gpu_memory);
            if !channel!(self).has_deleted_buffers {
                break;
            }
        }
    }

    /// Fast draw verify (`nx2_fast_draw`): a hash of the bindings a delta draw keeps.
    #[must_use]
    pub fn kept_graphics_bindings_hash(&self, vertex: bool, storage: bool, texture: bool) -> u64 {
        fn mix(hash: &mut u64, value: u64) {
            *hash = (*hash ^ value).wrapping_mul(0x0100_0000_01b3);
        }
        fn mix_binding(hash: &mut u64, binding: &Binding) {
            mix(hash, binding.device_addr);
            mix(hash, u64::from(binding.size));
        }
        let mut hash = 0xcbf2_9ce4_8422_2325;
        let channel_state = &channel!(self);
        if vertex {
            for binding in &channel_state.vertex_buffers {
                mix_binding(&mut hash, binding);
            }
        }
        for stage in 0..STAGES {
            if storage {
                mix(&mut hash, channel_state.enabled_storage_buffers[stage]);
                mix(&mut hash, channel_state.written_storage_buffers[stage]);
                for index in enabled_bits(channel_state.enabled_storage_buffers[stage]) {
                    let binding = &channel_state.storage_buffers[stage][index as usize];
                    mix_binding(&mut hash, binding);
                }
            }
            if texture {
                mix(&mut hash, u64::from(channel_state.enabled_texture_buffers[stage]));
                for index in enabled_bits(channel_state.enabled_texture_buffers[stage]) {
                    let binding = &channel_state.texture_buffers[stage][index as usize];
                    mix_binding(&mut hash, binding);
                    mix(&mut hash, u64::from(binding.format as u32));
                }
            }
        }
        hash
    }

    pub fn bind_host_geometry_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
        is_indexed: bool,
    ) {
        if nx2_gpu::perf_counters::enabled() {
            nx2_gpu::perf_counters::DRAWS.geom_bind_calls.inc();
        }
        if is_indexed {
            self.bind_host_index_buffer(runtime, maxwell3d);
        } else {
            let draw_state = &maxwell3d.draw_manager.draw_state;
            if draw_state.topology == PrimitiveTopology::Quads
                || draw_state.topology == PrimitiveTopology::QuadStrip
            {
                runtime.bind_quad_index_buffer(
                    draw_state.topology,
                    draw_state.vertex_buffer.first,
                    draw_state.vertex_buffer.count,
                );
            }
        }
        self.bind_host_vertex_buffers(runtime, maxwell3d);
        if maxwell3d.regs.transform_feedback_enabled != 0 {
            self.bind_host_transform_feedback_buffers(runtime, maxwell3d);
        }
        if self.current_draw_indirect.is_some() {
            self.bind_host_draw_indirect_buffers(runtime);
        }
    }

    pub fn bind_host_stage_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        gpu_memory: &MemoryManager,
        stage: usize,
    ) {
        self.bind_host_graphics_uniform_buffers(runtime, maxwell3d, stage);
        if channel!(self).enabled_storage_buffers[stage] != 0 {
            self.bind_host_graphics_storage_buffers(runtime, gpu_memory, stage);
        }
        if channel!(self).enabled_texture_buffers[stage] != 0 {
            self.bind_host_graphics_texture_buffers(runtime, stage);
        }
    }

    /// `GPUBack::ConfigureBack`: binds a stage's buffers while deferring clean small uniform binds
    /// into `RenderInlineRing` + `deferred_out` for `GPURender` (`ResolveDeferredUniforms`).
    pub fn bind_host_stage_buffers_deferred(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        gpu_memory: &MemoryManager,
        stage: usize,
        deferred_out: Option<&mut Vec<DeferredStreamUniform>>,
    ) {
        if let Some(deferred_out) = deferred_out
            && !self.ubo_keep_verify
            && runtime.has_render_inline()
        {
            self.bind_host_graphics_uniform_buffers_deferred(
                runtime,
                maxwell3d,
                gpu_memory,
                stage,
                deferred_out,
            );
        } else {
            self.bind_host_graphics_uniform_buffers(runtime, maxwell3d, stage);
        }
        if channel!(self).enabled_storage_buffers[stage] != 0 {
            self.bind_host_graphics_storage_buffers(runtime, gpu_memory, stage);
        }
        if channel!(self).enabled_texture_buffers[stage] != 0 {
            self.bind_host_graphics_texture_buffers(runtime, stage);
        }
    }

    pub fn bind_host_compute_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
    ) {
        self.bind_host_compute_buffers_deferred(runtime, gpu_memory, None);
    }

    pub fn bind_host_compute_buffers_deferred(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
        deferred_out: Option<&mut Vec<DeferredStreamUniform>>,
    ) {
        self.bind_host_compute_uniform_buffers(runtime, deferred_out);
        if channel!(self).enabled_compute_storage_buffers != 0 {
            self.bind_host_compute_storage_buffers(runtime, gpu_memory);
        }
        if channel!(self).enabled_compute_texture_buffers != 0 {
            self.bind_host_compute_texture_buffers(runtime);
        }
        if self.any_buffer_uploaded {
            runtime.post_copy_barrier();
            self.any_buffer_uploaded = false;
        }
    }

    pub fn set_uniform_buffers_state(
        &mut self,
        mask: &[u32; STAGES],
        sizes: &Arc<UniformBufferSizes>,
    ) {
        let channel_state = &mut channel!(self);
        if channel_state.enabled_uniform_buffer_masks != *mask {
            channel_state.fast_bound_uniform_buffers = [0; STAGES];
            channel_state.enabled_uniform_buffer_masks = *mask;
        }
        if channel_state.uniform_buffer_sizes.as_ref().is_none_or(|cur| !Arc::ptr_eq(cur, sizes)) {
            channel_state.uniform_buffer_sizes = Some(Arc::clone(sizes));
        }
    }

    /// Called before each graphics draw binds its buffers (uniform keeps). `delta`: the constant
    /// buffer binds and data since the previous call, or `None` when they aren't known (then
    /// nothing is kept).
    pub fn begin_graphics_uniforms(
        &mut self,
        gpu_memory: &MemoryManager,
        delta: Option<&nx2_fast_draw::Delta>,
    ) {
        self.draw_generation += 1;
        let sync_serial = nx2_fast_draw::sync_serial();
        let host_serial = gpu_memory.remap_host_serial();
        let ext_cpu_serial = self.memory_tracker.external_cpu_dirty_serial();
        let tracked_write_serial = self.memory_tracker.tracked_write_serial();
        let memory_id = Some(gpu_memory.get_id());
        let frame_tick = self.frame_tick;
        let keep = &mut self.uniform_keep;
        let prof = nx2_gpu::perf_counters::enabled();
        if prof {
            nx2_gpu::perf_counters::DRAWS.ubo_begin_calls.inc();
        }
        let same_context = delta.filter(|d| {
            !d.no_uniform_keeps
                && keep.draw_deletions == self.buffer_deletions
                && keep.host_serial == host_serial
                && keep.gpu_memory == memory_id
                && keep.channel_id == self.current_channel_id
        });
        let sync_unchanged = keep.sync_serial == sync_serial;
        let same_deferred_frame = keep.deferred_frame == frame_tick;
        let same_ext_cpu = keep.ext_cpu_serial == ext_cpu_serial;
        let prev_host = keep.host_serial;
        keep.draw_deletions = self.buffer_deletions;
        keep.ext_cpu_serial = ext_cpu_serial;
        keep.deferred_frame = frame_tick;
        keep.gpu_memory = memory_id;
        keep.channel_id = self.current_channel_id;
        keep.sync_serial = sync_serial;
        keep.host_serial = host_serial;
        let Some(delta) = same_context else {
            if prof {
                if delta.is_some_and(|d| d.no_uniform_keeps) {
                    nx2_gpu::perf_counters::DRAWS.ubo_begin_reset_no_keeps.inc();
                } else if prev_host != host_serial {
                    nx2_gpu::perf_counters::DRAWS.ubo_begin_reset_host.inc();
                } else {
                    nx2_gpu::perf_counters::DRAWS.ubo_begin_reset_other.inc();
                }
            }
            keep.clean = [0; STAGES];
            keep.deferred_clean = [0; STAGES];
            keep.tracked_at_save = [0; STAGES];
            keep.verified_tracked = [0; STAGES];
            return;
        };
        if !same_deferred_frame || !same_ext_cpu {
            if prof {
                if !same_ext_cpu {
                    nx2_gpu::perf_counters::DRAWS.ubo_begin_reset_ext_cpu.inc();
                }
                if !same_deferred_frame {
                    nx2_gpu::perf_counters::DRAWS.ubo_begin_reset_frame.inc();
                }
            }
            keep.deferred_clean = [0; STAGES];
        }
        if (keep.clean[0]
            | keep.clean[1]
            | keep.clean[2]
            | keep.clean[3]
            | keep.clean[4]
            | keep.deferred_clean[0]
            | keep.deferred_clean[1]
            | keep.deferred_clean[2]
            | keep.deferred_clean[3]
            | keep.deferred_clean[4])
            == 0
        {
            return;
        }
        let writes = delta.num_device_writes as usize;
        let has_binds =
            (delta.binds[0] | delta.binds[1] | delta.binds[2] | delta.binds[3] | delta.binds[4])
                != 0;
        if sync_unchanged && writes == 0 && !has_binds {
            return;
        }
        if !sync_unchanged {
            if prof {
                nx2_gpu::perf_counters::DRAWS.ubo_begin_reset_sync.inc();
            }
            if keep.verified_ext_cpu_serial != ext_cpu_serial
                || keep.verified_tracked_write_serial != tracked_write_serial
            {
                keep.verified_tracked = [0; STAGES];
                keep.verified_ext_cpu_serial = ext_cpu_serial;
                keep.verified_tracked_write_serial = tracked_write_serial;
            }
        }
        let (min_wb, max_we) = if writes != 0 {
            let mut lo = delta.device_begin[0];
            let mut hi = delta.device_end[0];
            for w in 1..writes {
                lo = lo.min(delta.device_begin[w]);
                hi = hi.max(delta.device_end[w]);
            }
            (lo, hi)
        } else {
            (u64::MAX, 0)
        };
        for stage in 0..STAGES {
            let bind_mask = !delta.binds[stage];
            let mut clean = keep.clean[stage] & bind_mask;
            let mut deferred = keep.deferred_clean[stage] & bind_mask;
            if !sync_unchanged {
                let tracked = keep.tracked_at_save[stage];
                clean &= tracked;
                deferred &= tracked;
            }
            let active = clean | deferred;
            if active == 0 {
                keep.clean[stage] = 0;
                keep.deferred_clean[stage] = 0;
                keep.tracked_at_save[stage] = 0;
                keep.verified_tracked[stage] = 0;
                continue;
            }
            let mut verified = keep.verified_tracked[stage] & active;
            if writes != 0 || (!sync_unchanged && (active & !verified) != 0) {
                for index in enabled_bits(active) {
                    let bit = 1u32 << index;
                    let (begin, size) = keep.ranges[stage][index as usize];
                    let bytes = u64::from(size);
                    if !sync_unchanged && (verified & bit) == 0 {
                        if !self.memory_tracker.is_region_tracked_clean(begin, bytes)
                            || !self.device_memory.is_range_cached(begin, size as usize)
                        {
                            clean &= !bit;
                            deferred &= !bit;
                            continue;
                        }
                        verified |= bit;
                    }
                    if writes != 0 {
                        let end = begin + bytes;
                        if min_wb < end
                            && begin < max_we
                            && (0..writes)
                                .any(|w| delta.device_begin[w] < end && begin < delta.device_end[w])
                        {
                            clean &= !bit;
                            deferred &= !bit;
                            verified &= !bit;
                        }
                    }
                }
            }
            let kept = clean | deferred;
            keep.clean[stage] = clean;
            keep.deferred_clean[stage] = deferred;
            keep.tracked_at_save[stage] &= kept;
            keep.verified_tracked[stage] = verified & kept;
        }
    }

    fn uniform_range_kept(&self, stage: usize, index: u32, device_addr: DAddr, size: u32) -> bool {
        let keep = &self.uniform_keep;
        let (kept_addr, kept_size) = keep.ranges[stage][index as usize];
        (keep.clean[stage] >> index) & 1 != 0 && kept_addr == device_addr && kept_size >= size
    }

    /// Whether constant buffer data written to [device_addr, device_addr + size) must reach
    /// `write_memory`. Pages no buffer was ever uploaded from and the GPU never wrote are
    /// CPU-modified still, so `write_memory` would change nothing there that the streamed uniform
    /// buffers reading them need: those read guest memory, and their keeps learn of the write from
    /// the draw's fast draw delta.
    #[must_use]
    pub fn constant_data_reaches_buffers(
        &self,
        runtime: &Runtime<'_>,
        device_addr: DAddr,
        size: u64,
    ) -> bool {
        self.memory_tracker.is_region_ever_synchronized(device_addr, size)
            || nx2::nx2_may_be_gpu_written(device_addr, size)
            // Guest memory newer than a command list copy of the page (nx2_note_list_host_write).
            || self.nx2_is_list_page_range(device_addr, size)
            // Repacked vertex buffers read guest memory again only when marked stale.
            || runtime.any_vertex_repacked()
    }

    pub fn set_compute_uniform_buffer_state(
        &mut self,
        mask: u32,
        sizes: &ComputeUniformBufferSizes,
    ) {
        let channel_state = &mut channel!(self);
        channel_state.enabled_compute_uniform_buffer_mask = mask;
        channel_state.compute_uniform_buffer_sizes = Some(*sizes);
    }

    pub fn unbind_graphics_storage_buffers(&mut self, runtime: &Runtime<'_>, stage: usize) {
        self.last_graphics_ssbo_pipeline = None;
        let channel_state = &mut channel!(self);
        if channel_state.enabled_storage_buffers[stage] == 0 {
            return;
        }
        if runtime.should_limit_dynamic_storage_buffers() {
            channel_state.total_graphics_storage_buffers -=
                channel_state.enabled_storage_buffers[stage].count_ones();
        }
        channel_state.enabled_storage_buffers[stage] = 0;
        channel_state.written_storage_buffers[stage] = 0;
    }

    /// Captures all currently enabled graphics storage buffer bindings into `out` when every
    /// binding is resolved (`buffer_id.is_valid()`) and single-range (`known_single_range`).
    /// Returns `true` if the snapshot is complete and safe for cross-pipeline restore.
    pub fn capture_graphics_storage_buffers(&self, out: &mut Vec<(u8, u8, bool, Binding)>) -> bool {
        out.clear();
        if GPU_FENCE_BEHAVIOR == GpuFenceBehavior::Accurate {
            return false;
        }
        let channel_state = &channel!(self);
        for stage in 0..STAGES {
            let mask = channel_state.enabled_storage_buffers[stage];
            if mask == 0 {
                continue;
            }
            let written = channel_state.written_storage_buffers[stage];
            for index in enabled_bits(mask) {
                let binding = channel_state.storage_buffers[stage][index as usize];
                if !binding.buffer_id.is_valid()
                    || !binding.known_single_range
                    || binding.segment_count != 0
                {
                    out.clear();
                    return false;
                }
                out.push((stage as u8, index as u8, ((written >> index) & 1) != 0, binding));
            }
        }
        !out.is_empty()
    }

    /// Restores a previously captured set of resolved single-range graphics storage buffer
    /// bindings across a pipeline switch without re-reading guest memory or probing `binding_cache`.
    pub fn restore_graphics_storage_buffers(
        &mut self,
        runtime: &Runtime<'_>,
        bindings: &[(u8, u8, bool, Binding)],
    ) {
        self.graphics_segments.clear();
        let channel_state = &mut channel!(self);
        channel_state.enabled_storage_buffers = [0; STAGES];
        channel_state.written_storage_buffers = [0; STAGES];
        for &(stage, ssbo_index, is_written, binding) in bindings {
            let st = stage as usize;
            channel_state.enabled_storage_buffers[st] |= 1u64 << ssbo_index;
            channel_state.written_storage_buffers[st] |= u64::from(is_written) << ssbo_index;
            channel_state.storage_buffers[st][ssbo_index as usize] = binding;
        }
        if runtime.should_limit_dynamic_storage_buffers() {
            channel_state.total_graphics_storage_buffers = bindings.len() as u32;
        }
    }

    /// `indirect_offset` is `u32::MAX` when the pointer is not an entry of a table.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_graphics_storage_buffer(
        &mut self,
        runtime: &Runtime<'_>,
        maxwell3d: &Maxwell3D,
        gpu_memory: &MemoryManager,
        stage: usize,
        ssbo_index: usize,
        cbuf_index: u32,
        cbuf_offset: u32,
        is_written: bool,
        indirect_offset: u32,
        is_bindless_cbuf: bool,
    ) -> bool {
        if stage >= STAGES || ssbo_index >= NUM_STORAGE_BUFFERS as usize {
            eprintln!("Invalid graphics storage buffer binding: stage {stage}, index {ssbo_index}");
            return false;
        }
        let channel_state = &mut channel!(self);
        let already_enabled = (channel_state.enabled_storage_buffers[stage] >> ssbo_index) & 1 != 0;
        if runtime.should_limit_dynamic_storage_buffers() && !already_enabled {
            let max_bindings = runtime.get_max_dynamic_storage_buffers();
            if channel_state.total_graphics_storage_buffers >= max_bindings {
                eprintln!(
                    "Skipping graphics storage buffer {ssbo_index} due to driver limit \
                     {max_bindings}"
                );
                return false;
            }
            channel_state.total_graphics_storage_buffers += 1;
        }
        channel_state.enabled_storage_buffers[stage] |= 1 << ssbo_index;
        channel_state.written_storage_buffers[stage] |= u64::from(is_written) << ssbo_index;

        let cbuf = &maxwell3d.state.shader_stages[stage].const_buffers[cbuf_index as usize];
        // A root table (bank 17 unbound) holds the pointer and size words directly. Read them from
        // the same array the buffer cache streams, instead of cbuf.address + offset.
        let root_words = maxwell3d.root_tables.tables.as_flattened();
        let min_root_bytes = if is_bindless_cbuf { 8 } else { 16 };
        let root_table = cbuf_index == 17
            && !cbuf.enabled
            && maxwell3d.root_tables.loaded
            && cbuf_offset % 4 == 0
            && cbuf_offset as usize + min_root_bytes <= root_words.len() * 4;
        let root_word = |offset: u32| {
            let at = offset as usize / 4;
            u64::from(root_words[at]) | u64::from(root_words[at + 1]) << 32
        };
        let map_serial = gpu_memory.remap_serial();
        if is_bindless_cbuf {
            let raw_desc = if root_table {
                root_word(cbuf_offset)
            } else if cbuf.enabled {
                self.read_u64_fast(gpu_memory, cbuf.address + u64::from(cbuf_offset), map_serial)
            } else {
                0
            };
            let (decoded_addr, decoded_size) = decode_bindless_cbuf(raw_desc);
            let mut next = self.storage_buffer_binding(
                runtime,
                gpu_memory,
                decoded_addr,
                cbuf_index,
                is_written,
                false,
                false,
                false,
                true,
                Some(decoded_addr),
                Some(decoded_size),
            );
            let slot = &mut channel!(self).storage_buffers[stage][ssbo_index];
            keep_buffer(slot, &mut next);
            *slot = next;
            return next.buffer_id != NULL_BUFFER_ID && next.known_single_range;
        }
        let (root_addr, root_size) =
            if root_table { (root_word(cbuf_offset), root_word(cbuf_offset + 8)) } else { (0, 0) };
        let mut ssbo_addr =
            if root_table { root_addr } else { cbuf.address + u64::from(cbuf_offset) };
        let indirect = indirect_offset != !0;
        if indirect {
            // The pointer is an entry of a table the constant buffer points to.
            let holder = if root_table {
                // The table pointer itself is the root-table word.
                root_addr
            } else {
                self.read_u64_fast(gpu_memory, ssbo_addr, map_serial)
            };
            if holder == 0 {
                channel!(self).storage_buffers[stage][ssbo_index] = NULL_BINDING;
                return false;
            }
            ssbo_addr = holder + u64::from(indirect_offset);
        }
        // NVN puts each stage's storage buffer descriptors in bank 0 from 0x110 + stage * 0x100, 16
        // bytes each: an address and a size. Reads can run past the 8 MiB
        // bare-pointer cap inside the size those slots declare.
        let nvn_slots = 0x110 + stage as u32 * 0x100;
        let sized = !indirect
            && !is_written
            && (root_table
                || (NATIVE
                    && cbuf_index == 0
                    && cbuf_offset >= nvn_slots
                    && cbuf_offset < nvn_slots + 0x100
                    && (cbuf_offset - nvn_slots) % 0x10 == 0
                    && cbuf.enabled
                    && cbuf.size >= cbuf_offset + 16));
        let direct_root = root_table && !indirect;
        let mut next = self.storage_buffer_binding(
            runtime,
            gpu_memory,
            ssbo_addr,
            cbuf_index,
            is_written,
            NATIVE || indirect,
            indirect,
            false,
            sized,
            direct_root.then_some(root_addr),
            direct_root.then_some(root_size),
        );
        let slot = &mut channel!(self).storage_buffers[stage][ssbo_index];
        keep_buffer(slot, &mut next);
        *slot = next;
        next.buffer_id != NULL_BUFFER_ID && next.known_single_range
    }

    #[inline]
    #[must_use]
    pub fn has_graphics_segments(&self) -> bool {
        !self.graphics_segments.is_empty()
    }

    pub fn unbind_graphics_texture_buffers(&mut self, stage: usize) {
        let channel_state = &mut channel!(self);
        if channel_state.enabled_texture_buffers[stage] == 0 {
            return;
        }
        channel_state.enabled_texture_buffers[stage] = 0;
        channel_state.written_texture_buffers[stage] = 0;
        channel_state.image_texture_buffers[stage] = 0;
        channel_state.enabled_texture_buffers_stage_mask &= !(1 << stage);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_graphics_texture_buffer(
        &mut self,
        gpu_memory: &MemoryManager,
        stage: usize,
        tbo_index: usize,
        gpu_addr: GPUVAddr,
        size: u32,
        format: PixelFormat,
        is_written: bool,
        _is_image: bool,
    ) {
        let binding = self.get_texture_buffer_binding(gpu_memory, gpu_addr, size, format);
        let channel_state = &mut channel!(self);
        channel_state.enabled_texture_buffers[stage] |= 1 << tbo_index;
        channel_state.enabled_texture_buffers_stage_mask |= 1 << stage;
        channel_state.written_texture_buffers[stage] |= u32::from(is_written) << tbo_index;
        channel_state.texture_buffers[stage][tbo_index] = binding;
    }

    pub fn unbind_compute_storage_buffers(&mut self, runtime: &Runtime<'_>) {
        let channel_state = &mut channel!(self);
        if runtime.should_limit_dynamic_storage_buffers() {
            channel_state.total_compute_storage_buffers -=
                channel_state.enabled_compute_storage_buffers.count_ones();
        }
        channel_state.enabled_compute_storage_buffers = 0;
        channel_state.written_compute_storage_buffers = 0;
        channel_state.native_compute_storage_buffers = 0;
        channel_state.exact_compute_storage_write_marks = 0;
        channel_state.image_compute_texture_buffers = 0;
    }

    /// `write_extent`: how far the program's stores reach past the pointer (native programs).
    /// `indirect_offset` is `u32::MAX` when the pointer is not an entry of a table.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_compute_storage_buffer(
        &mut self,
        runtime: &Runtime<'_>,
        gpu_memory: &MemoryManager,
        ssbo_index: usize,
        cbuf_index: u32,
        cbuf_offset: u32,
        is_written: bool,
        indirect_offset: u32,
        write_extent: &StorageWriteExtent,
        is_bindless_cbuf: bool,
    ) {
        let channel_state = &mut channel!(self);
        if ssbo_index >= channel_state.compute_storage_buffers.len() {
            eprintln!("Storage buffer index {ssbo_index} exceeds maximum storage buffer count");
            return;
        }
        let bit = 1u64 << ssbo_index;
        if runtime.should_limit_dynamic_storage_buffers()
            && channel_state.enabled_compute_storage_buffers & bit == 0
        {
            let max_bindings = runtime.get_max_dynamic_storage_buffers();
            if channel_state.total_compute_storage_buffers >= max_bindings {
                eprintln!(
                    "Skipping compute storage buffer {ssbo_index} due to driver limit \
                     {max_bindings}"
                );
                return;
            }
            channel_state.total_compute_storage_buffers += 1;
        }
        channel_state.enabled_compute_storage_buffers |= bit;
        channel_state.written_compute_storage_buffers |= u64::from(is_written) << ssbo_index;

        let launch = self.compute_launch;
        let launch_desc = &launch.launch_description;
        if (launch_desc.const_buffer_enable_mask() >> cbuf_index) & 1 == 0 {
            eprintln!("Skipped binding SSBO: cbuf index {cbuf_index} is not enabled");
            return;
        }

        let mut ssbo_addr =
            launch_desc.const_buffer_config[cbuf_index as usize].address() + u64::from(cbuf_offset);
        let map_serial = gpu_memory.remap_serial();
        if is_bindless_cbuf {
            let raw_desc = self.read_u64_fast(gpu_memory, ssbo_addr, map_serial);
            let (decoded_addr, decoded_size) = decode_bindless_cbuf(raw_desc);
            let channel_state = &mut channel!(self);
            channel_state.native_compute_storage_buffers &= !bit;
            if is_written {
                channel_state.exact_compute_storage_write_marks |= bit;
            }
            let mut binding = self.storage_buffer_binding(
                runtime,
                gpu_memory,
                decoded_addr,
                cbuf_index,
                is_written,
                false,
                false,
                true,
                true,
                Some(decoded_addr),
                Some(decoded_size),
            );
            let channel_state = &mut channel!(self);
            keep_buffer(&channel_state.compute_storage_buffers[ssbo_index], &mut binding);
            channel_state.compute_storage_buffers[ssbo_index] = binding;
            channel_state.compute_storage_write_marks[ssbo_index] = binding.size;
            return;
        }
        let table_pointer = indirect_offset != !0;
        let mut holder = 0;
        if table_pointer {
            holder = self.read_u64_fast(gpu_memory, ssbo_addr, map_serial);
            ssbo_addr = holder.wrapping_add(u64::from(indirect_offset));
        }
        let native_pointer = NATIVE;
        let channel_state = &mut channel!(self);
        channel_state.native_compute_storage_buffers =
            (channel_state.native_compute_storage_buffers & !bit)
                | u64::from(native_pointer) << ssbo_index;
        let mut binding = if table_pointer && holder == 0 {
            NULL_BINDING
        } else {
            self.storage_buffer_binding(
                runtime,
                gpu_memory,
                ssbo_addr,
                cbuf_index,
                is_written,
                native_pointer,
                table_pointer,
                true,
                false,
                None,
                None,
            )
        };
        keep_buffer(&channel!(self).compute_storage_buffers[ssbo_index], &mut binding);
        channel!(self).compute_storage_buffers[ssbo_index] = binding;

        // How much of the binding the dispatch marks GPU-written. A native pointer has no size, so
        // the binding is up to 8 MiB past it, and marking all of it defers the CPU's later writes
        // to those pages until the next fence and has fences copy the over-marked range back.
        let mut mark = u64::from(binding.size);
        let mut exact_mark = !native_pointer;
        if native_pointer
            && is_written
            && binding.size != 0
            && NATIVE_COMPUTE_WRITE_MARK == NativeComputeWriteMark::Auto
        {
            let grid = compute_write_grid(&launch);
            let block_dim =
                [launch_desc.block_dim_x(), launch_desc.block_dim_y(), launch_desc.block_dim_z()];
            let extent = resolve_storage_write_extent(write_extent, &block_dim, grid.as_ref());
            if let Some(extent) = extent {
                // The extent counts from the pointer, the binding from the pointer aligned down.
                let pointer = self.read_u64_fast(gpu_memory, ssbo_addr, map_serial);
                let pad = pointer.saturating_sub(binding.gpu_addr);
                mark = u64::from(binding.size).min(pad.saturating_add(extent));
                exact_mark = true;
            }
        }
        let channel_state = &mut channel!(self);
        if is_written && exact_mark {
            channel_state.exact_compute_storage_write_marks |= bit;
        } else {
            channel_state.exact_compute_storage_write_marks &= !bit;
        }
        channel_state.compute_storage_write_marks[ssbo_index] = mark as u32;
    }

    /// `func(buffer, offset, device_addr, gpu_addr, mark, exact)`
    pub fn for_each_written_compute_storage_buffer(
        &self,
        mut func: impl FnMut(&Buffer, u32, DAddr, GPUVAddr, u32, bool),
    ) {
        let channel_state = &channel!(self);
        for index in enabled_bits(channel_state.written_compute_storage_buffers) {
            let binding = &channel_state.compute_storage_buffers[index as usize];
            let mark = channel_state.compute_storage_write_marks[index as usize];
            if !binding.buffer_id.is_valid()
                || binding.buffer_id == NULL_BUFFER_ID
                || binding.size == 0
                || mark == 0
            {
                continue;
            }
            let exact = (channel_state.exact_compute_storage_write_marks >> index) & 1 != 0;
            if let Some(segments) = self.live_segments(binding, &self.compute_segments) {
                let mut remaining = mark;
                let mut seg_gpu_addr = binding.gpu_addr;
                for segment in segments {
                    if remaining == 0 {
                        break;
                    }
                    let seg_mark = segment.size.min(remaining);
                    if seg_mark != 0 {
                        let seg_buffer = &self.slot_buffers[segment.buffer_id];
                        func(
                            seg_buffer,
                            seg_buffer.offset(segment.device_addr),
                            segment.device_addr,
                            seg_gpu_addr,
                            seg_mark,
                            exact,
                        );
                        remaining -= seg_mark;
                    }
                    seg_gpu_addr += u64::from(segment.size);
                }
                continue;
            }
            let buffer = &self.slot_buffers[binding.buffer_id];
            func(
                buffer,
                buffer.offset(binding.device_addr),
                binding.device_addr,
                binding.gpu_addr,
                mark,
                exact,
            );
        }
    }

    /// The segments of a binding that has several, when all of their buffers are alive.
    fn live_segments<'a>(
        &self,
        binding: &Binding,
        pool: &'a [MultiRangeSegment],
    ) -> Option<&'a [MultiRangeSegment]> {
        if binding.segment_count < 2 {
            return None;
        }
        let first = binding.segment_first as usize;
        let segments = pool.get(first..first + usize::from(binding.segment_count))?;
        multi_range_segments_live(segments, |id| self.slot_buffers.contains(id)).then_some(segments)
    }

    pub fn unbind_compute_texture_buffers(&mut self) {
        let channel_state = &mut channel!(self);
        channel_state.enabled_compute_texture_buffers = 0;
        channel_state.written_compute_texture_buffers = 0;
        channel_state.image_compute_texture_buffers = 0;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_compute_texture_buffer(
        &mut self,
        gpu_memory: &MemoryManager,
        tbo_index: usize,
        gpu_addr: GPUVAddr,
        size: u32,
        format: PixelFormat,
        is_written: bool,
        _is_image: bool,
    ) {
        if tbo_index >= NUM_TEXTURE_BUFFERS as usize {
            eprintln!("Texture buffer index {tbo_index} exceeds maximum texture buffer count");
            return;
        }
        let binding = self.get_texture_buffer_binding(gpu_memory, gpu_addr, size, format);
        let channel_state = &mut channel!(self);
        channel_state.enabled_compute_texture_buffers |= 1 << tbo_index;
        channel_state.written_compute_texture_buffers |= u32::from(is_written) << tbo_index;
        channel_state.compute_texture_buffers[tbo_index] = binding;
    }
}

/// Downloads at fences, and what is asked of a range.
impl BufferCache {
    pub fn flush_cached_writes(&mut self) {
        self.uniform_keep.deferred_clean = [0; STAGES];
        self.memory_tracker.flush_cached_writes();
    }

    /// Return true when there are uncommitted buffers to be downloaded
    #[must_use]
    pub fn has_uncommitted_flushes(&self) -> bool {
        !self.uncommitted_gpu_modified_ranges.empty()
            || !self.committed_gpu_modified_ranges.is_empty()
    }

    pub fn accumulate_flushes(&mut self) {
        if self.uncommitted_gpu_modified_ranges.empty() {
            return;
        }
        self.committed_gpu_modified_ranges
            .push_back(std::mem::take(&mut self.uncommitted_gpu_modified_ranges));
    }

    /// Return true when the caller should wait for async downloads
    #[must_use]
    pub fn should_wait_async_flushes(&self) -> bool {
        self.async_buffers.front().is_some_and(Option::is_some)
    }

    pub fn commit_async_flushes_high(&mut self, runtime: &mut Runtime<'_>) {
        self.accumulate_flushes();

        if self.committed_gpu_modified_ranges.is_empty() {
            self.async_buffers.push_back(None);
            return;
        }

        let mut committed = std::mem::take(&mut self.committed_gpu_modified_ranges);
        for i in 0..committed.len() {
            for j in i + 1..committed.len() {
                for (start, end) in committed[j].ranges() {
                    committed[i].subtract(start, end - start);
                }
            }
        }

        let mut downloads = Vec::new();
        let mut total_size_bytes = 0;
        for (lower, upper) in committed.iter().flat_map(RangeSet::ranges) {
            for buffer_id in self.buffers_in_range(lower, upper - lower) {
                // An empty part has nothing to visit.
                let Some((new_start, new_end)) =
                    self.part_in_buffer(buffer_id, lower, upper - lower)
                else {
                    continue;
                };
                let buffer_addr = self.slot_buffers[buffer_id].cpu_addr();
                let mut runs = Vec::new();
                self.memory_tracker.for_each_download_range(
                    new_start,
                    new_end - new_start,
                    false,
                    |addr, size| runs.push((addr, size)),
                );
                for (addr, size) in runs {
                    for (start, end) in self.gpu_modified_ranges.ranges_in(addr, size) {
                        let copy = BufferCopy {
                            src_offset: start - buffer_addr,
                            dst_offset: total_size_bytes,
                            size: (end - start) as usize,
                        };
                        downloads.push(Download { buffer_id, copy });
                        // Align up to avoid cache conflicts
                        total_size_bytes += align_up(end - start, 64);
                    }
                }
            }
        }
        if downloads.is_empty() {
            self.async_buffers.push_back(None);
            return;
        }
        let download_staging = runtime.download_staging_buffer(total_size_bytes as usize, true);
        let mut normalized_copies = Vec::with_capacity(downloads.len());
        let mut download_ranges = RangeSet::default();
        runtime.pre_copy_barrier();
        for Download { buffer_id, mut copy } in downloads {
            copy.dst_offset += download_staging.offset;
            let buffer = &mut self.slot_buffers[buffer_id];
            let orig_device_addr = buffer.cpu_addr() + copy.src_offset;
            download_ranges.add(orig_device_addr, copy.size as u64);
            buffer.mark_usage(runtime, copy.src_offset, copy.size as u64);
            runtime.copy_buffer(download_staging.buffer, buffer.handle(), &[copy], false, false);
            normalized_copies.push(BufferCopy { src_offset: orig_device_addr, ..copy });
        }
        runtime.post_copy_barrier();
        self.pending_downloads.push_back(normalized_copies);
        self.pending_download_ranges.push_back(download_ranges);
        self.async_buffers.push_back(Some(download_staging));
    }

    /// Commit asynchronous downloads
    pub fn commit_async_flushes(&mut self, runtime: &mut Runtime<'_>) {
        self.commit_async_flushes_high(runtime);
    }

    /// Pop asynchronous downloads
    pub fn pop_async_flushes(&mut self, runtime: &mut Runtime<'_>) {
        self.pop_async_buffers(runtime);
    }

    /// Takes CPU writes about to be applied one by one out of the GPU-written ranges first, so
    /// applying one doesn't download the GPU's copy over another (`write_memory` keeps the GPU data
    /// on the pages it writes).
    pub fn claim_cpu_writes(&mut self, ranges: &[(DAddr, usize)]) {
        for &(device_addr, size) in ranges {
            if self.is_region_gpu_modified(device_addr, size) {
                self.clear_replaced_download(device_addr, size as u64);
                self.gpu_modified_ranges.subtract(device_addr, size as u64);
            }
        }
    }

    /// CPU writes collected but not yet applied (`set_pending_cpu_writes`).
    #[must_use]
    pub fn pending_cpu_write_ranges(&self) -> RangeSet {
        let mut ranges = RangeSet::default();
        if let Some(pending_cpu_writes) = &self.pending_cpu_writes {
            pending_cpu_writes(&mut |device_addr, size| ranges.add(device_addr, size as u64));
        }
        ranges
    }

    /// Writes downloaded bytes to guest memory, except over `cpu_written`. Callers take
    /// `cpu_written` inside a `DownloadLanding` over the bytes and write in it: the CPU writes
    /// collected after it store their bytes once the landing has ended.
    pub fn write_downloaded_memory(&self, cpu_written: &RangeSet, device_addr: DAddr, data: &[u8]) {
        let size = data.len() as u64;
        if !cpu_written.intersects(device_addr, size) {
            self.device_memory.write_block_unsafe(device_addr, data);
            return;
        }
        let mut parts = RangeSet::default();
        parts.add(device_addr, size);
        cpu_written.for_each_in_range(device_addr, size, |start, end| {
            parts.subtract(start, end - start);
        });
        parts.for_each(|start, end| {
            let part = &data[(start - device_addr) as usize..(end - device_addr) as usize];
            self.device_memory.write_block_unsafe(start, part);
        });
    }

    pub fn pop_async_buffers(&mut self, runtime: &mut Runtime<'_>) {
        // The host GPU is past this fence: the read downloads taken before its copies are complete,
        // and go to guest memory first. Those taken after took their bytes out of its copies.
        self.write_completed_read_downloads(runtime);
        let Some(Some(async_buffer)) = self.async_buffers.pop_front() else {
            return;
        };
        let downloads = self.pending_downloads.pop_front().expect("a fence's downloads");
        let ranges = self.pending_download_ranges.pop_front().expect("a fence's downloads");
        let mut landing_begin = !0;
        let mut landing_end = 0;
        for copy in &downloads {
            landing_begin = copy.src_offset.min(landing_begin);
            landing_end = landing_end.max(copy.src_offset + copy.size as u64);
        }
        let _landing = DownloadLanding::new(landing_begin, landing_end, Source::BufferCache);
        // The CPU keeps writing meanwhile: CPU writes collected since the copy was taken are newer
        // than it, and nothing has dropped them from `ranges` yet.
        let cpu_written = self.pending_cpu_write_ranges();
        let bytes = async_buffer.mapped_span();
        for copy in &downloads {
            let at = (copy.dst_offset - async_buffer.offset) as usize;
            // Only what no write replaced since the copy was taken: the rest is older than guest
            // memory (CPU writes) or than the GPU's copy (GPU writes, still to be downloaded).
            for (start, end) in ranges.ranges_in(copy.src_offset, copy.size as u64) {
                let from = at + (start - copy.src_offset) as usize;
                let data = &bytes[from..from + (end - start) as usize];
                self.write_downloaded_memory(&cpu_written, start, data);
                self.gpu_modified_ranges.subtract(start, end - start);
                self.disarm_clean_pages(runtime, start, end);
            }
        }
        self.async_buffers_death_ring.push_back(async_buffer);
    }

    /// Return true when a CPU region is modified from the GPU
    #[must_use]
    pub fn is_region_gpu_modified(&self, addr: DAddr, size: usize) -> bool {
        self.gpu_modified_ranges.intersects(addr, size as u64)
    }

    /// Whether any queued `read_downloads` entry overlaps `[addr, addr + size)` in either its
    /// write ranges or its speculative clean ranges.
    #[must_use]
    pub fn has_pending_read_downloads_in(&self, addr: DAddr, size: u64) -> bool {
        self.read_downloads.iter().any(|download| {
            download.write_ranges.intersects(addr, size)
                || download
                    .speculative_clean_ranges
                    .as_ref()
                    .is_some_and(|ranges| ranges.intersects(addr, size))
        })
    }

    /// Returns the newest resolved GPU tick covering `[start, start + size)` when every GPU-written
    /// byte in the range is already covered by queued `read_downloads` whose `GPURender` packets
    /// have resolved their ticks. Returns `None` if any overlapping download is still unresolved
    /// or if new GPU writes remain uncovered.
    #[must_use]
    pub fn try_unlent_in_flight_read_tick(&mut self, start: DAddr, size: u64) -> Option<u64> {
        if self.read_downloads.is_empty() {
            return None;
        }
        let covered = self.read_downloads_cover(start, size)
            || (self.memory_tracker.is_region_preflushable(start, size)
                && !self.has_gpu_writes_not_downloaded_at_fence(start, size));
        if !covered {
            return None;
        }
        let mut max_tick: Option<u64> = None;
        for download in &mut self.read_downloads {
            let overlaps = download.write_ranges.intersects(start, size)
                || download
                    .speculative_clean_ranges
                    .as_ref()
                    .is_some_and(|ranges| ranges.intersects(start, size));
            if !overlaps {
                continue;
            }
            if !Self::resolve_pending_read_download(download) || download.tick == u64::MAX {
                return None;
            }
            max_tick = Some(max_tick.map_or(download.tick, |t| t.max(download.tick)));
        }
        max_tick
    }

    /// Resolves the newest GPU tick for any queued `read_downloads` whose `write_ranges` overlap
    /// `[device_addr, device_addr + size)` without touching `GPURender`.
    /// Returns `Some(None)` if no download overlaps the range, `Some(Some(tick))` if all
    /// overlapping downloads have resolved ticks, or `None` if an overlapping download still has
    /// an unresolved pending `GPURender` tick.
    #[must_use]
    pub fn try_unlent_finish_read_tick(
        &mut self,
        device_addr: DAddr,
        size: u64,
    ) -> Option<Option<u64>> {
        if self.read_downloads.is_empty() || size == 0 {
            return Some(None);
        }
        let finished_only = T_FINISHED_READS_ONLY.get();
        let mut tick: Option<u64> = None;
        for download in &mut self.read_downloads {
            if !download.write_ranges.intersects(device_addr, size) {
                continue;
            }
            if !Self::resolve_pending_read_download(download) {
                if finished_only {
                    continue;
                }
                return None;
            }
            if download.tick == u64::MAX {
                continue;
            }
            tick = Some(tick.map_or(download.tick, |t| t.max(download.tick)));
        }
        Some(tick)
    }

    /// Records a guest CPU read-back of `[begin, end)` for read-back page tracking.
    pub fn note_read_back_range(&mut self, begin: DAddr, end: DAddr, gpu_modified: bool) {
        self.note_read_back(begin, end, gpu_modified);
    }

    /// Whether every byte the bound compute storage and texture buffers would mark GPU-written for
    /// this dispatch already holds GPU writes. Call before the bindings are made (and mark).
    #[must_use]
    pub fn compute_writes_hold_gpu_data(&self) -> bool {
        let channel_state = &channel!(self);
        let storage = enabled_bits(
            channel_state.enabled_compute_storage_buffers
                & channel_state.written_compute_storage_buffers,
        )
        .all(|index| {
            let binding = &channel_state.compute_storage_buffers[index as usize];
            // As much as bind_host_compute_storage_buffers marks written
            let native = (channel_state.native_compute_storage_buffers >> index) & 1 != 0;
            let size = if native {
                binding.size.min(channel_state.compute_storage_write_marks[index as usize])
            } else {
                binding.size
            };
            self.is_region_fully_gpu_modified(binding.device_addr, size as usize)
        });
        storage
            && enabled_bits(
                channel_state.enabled_compute_texture_buffers
                    & channel_state.written_compute_texture_buffers,
            )
            .all(|index| {
                let binding = &channel_state.compute_texture_buffers[index as usize];
                self.is_region_fully_gpu_modified(binding.device_addr, binding.size as usize)
            })
    }

    /// Whether every byte of the range holds GPU writes (a DMA clear or CPU write removes them).
    #[must_use]
    pub fn is_region_fully_gpu_modified(&self, addr: DAddr, size: usize) -> bool {
        let mut covered = 0;
        self.gpu_modified_ranges.for_each_in_range(addr, size as u64, |lower, upper| {
            covered += upper - lower;
        });
        covered == size as u64
    }

    /// Return true when a region is registered on the cache
    #[must_use]
    pub fn is_region_registered(&self, addr: DAddr, size: usize) -> bool {
        let end_addr = addr + size as u64;
        let page_end = end_addr.div_ceil(CACHING_PAGESIZE);
        let mut page = addr >> CACHING_PAGEBITS;
        while page < page_end {
            let buffer_id = self.page_table[page as usize];
            if !buffer_id.is_valid() {
                page += 1;
                continue;
            }
            let buffer = &self.slot_buffers[buffer_id];
            let buf_start_addr = buffer.cpu_addr();
            let buf_end_addr = buf_start_addr + buffer.size_bytes() as u64;
            if buf_start_addr < end_addr && addr < buf_end_addr {
                return true;
            }
            page = end_addr.div_ceil(CACHING_PAGESIZE);
        }
        false
    }

    /// Return true when a CPU region is modified from the CPU
    #[must_use]
    pub fn is_region_cpu_modified(&mut self, addr: DAddr, size: usize) -> bool {
        self.memory_tracker.is_region_cpu_modified(addr, size as u64)
    }

    /// Returns true if every page in `[addr, addr + size)` has an initialized `WordManager` with
    /// neither CPU-dirty nor Untracked bits set.
    #[must_use]
    pub fn is_region_tracked_clean(&self, addr: DAddr, size: usize) -> bool {
        self.memory_tracker.is_region_tracked_clean(addr, size as u64)
    }
}

const VERTEX_BUFFER0: u32 = dirty_flags::VertexBuffer0 as u32;
const VERTEX_BUFFERS: u32 = dirty_flags::VertexBuffers as u32;
const INDEX_BUFFER: u32 = dirty_flags::IndexBuffer as u32;

/// The dirty flags of the vertex buffers, as a mask.
#[inline(always)]
fn dirty_vertex_buffers(maxwell3d: &Maxwell3D) -> u32 {
    const {
        assert!(dirty_flags::VertexBuffer0 == 16 && dirty_flags::VertexBuffer31 == 47);
    }
    (maxwell3d.dirty.flags.words()[0] >> 16) as u32
}

/// Runtime AVX2 128-byte-wide hash for native 64 KiB constant banks (`buffer_cache.h`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hash_bytes_avx2(data: &[u8]) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_loadu_si256, _mm256_set1_epi64x, _mm256_slli_epi64,
        _mm256_storeu_si256, _mm256_xor_si256,
    };

    const A: u64 = 0x9E37_79B9_7F4A_7C15;
    const B: u64 = 0xBF58_476D_1CE4_E5B9;
    const C: u64 = 0x94D0_49BB_1331_11EB;
    const D: u64 = 0xD6E8_FEB8_6659_FD93;

    let len = data.len();
    let ptr = data.as_ptr();
    let mut v0 = _mm256_set1_epi64x((A ^ len as u64) as i64);
    let mut v1 = _mm256_set1_epi64x(B as i64);
    let mut v2 = _mm256_set1_epi64x(C as i64);
    let mut v3 = _mm256_set1_epi64x(D as i64);
    let mut off = 0usize;
    while off + 128 <= len {
        // SAFETY: `off + 128 <= len`, so 128 bytes from `ptr.add(off)` are within `data`.
        let (d0, d1, d2, d3) = unsafe {
            (
                _mm256_loadu_si256(ptr.add(off).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(off + 32).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(off + 64).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(off + 96).cast::<__m256i>()),
            )
        };
        v0 = _mm256_add_epi64(_mm256_xor_si256(v0, d0), _mm256_slli_epi64::<1>(v0));
        v1 = _mm256_add_epi64(_mm256_xor_si256(v1, d1), _mm256_slli_epi64::<1>(v1));
        v2 = _mm256_add_epi64(_mm256_xor_si256(v2, d2), _mm256_slli_epi64::<1>(v2));
        v3 = _mm256_add_epi64(_mm256_xor_si256(v3, d3), _mm256_slli_epi64::<1>(v3));
        off += 128;
    }
    let acc = _mm256_xor_si256(_mm256_add_epi64(v0, v1), _mm256_add_epi64(v2, v3));
    let mut lanes = [0u64; 4];
    // SAFETY: `lanes` is 32 bytes writable.
    unsafe {
        _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), acc);
    }
    let mut h0 = lanes[0] ^ lanes[1].wrapping_mul(A);
    let mut h1 = lanes[2] ^ lanes[3].wrapping_mul(B);
    while off + 8 <= len {
        let v = u64::from_le_bytes(data[off..off + 8].try_into().expect("eight bytes"));
        h0 = (h0 ^ v).wrapping_mul(A);
        off += 8;
    }
    for &byte in &data[off..] {
        h1 = (h1 ^ u64::from(byte)).wrapping_mul(B);
    }
    let mut h = h0 ^ h1.wrapping_mul(B);
    h ^= h >> 30;
    h = h.wrapping_mul(B);
    h ^= h >> 27;
    h = h.wrapping_mul(C);
    h ^ (h >> 31)
}

/// The hash `bind_host_graphics_uniform_buffer` knows an uploaded bank by. It is only compared
/// within a run. Each `v` is the two halves of a 128 bit register.
fn hash_bytes(data: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if data.len() >= 128 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was verified dynamically on this x86-64 CPU.
            return unsafe { hash_bytes_avx2(data) };
        }
    }
    const A: u64 = 0x9E37_79B9_7F4A_7C15;
    const B: u64 = 0xBF58_476D_1CE4_E5B9;
    const C: u64 = 0x94D0_49BB_1331_11EB;
    const D: u64 = 0xD6E8_FEB8_6659_FD93;
    let word = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().expect("eight bytes"));
    let mut v = [[A ^ data.len() as u64; 2], [B; 2], [C; 2], [D; 2]];
    let mut blocks = data.chunks_exact(64);
    for block in &mut blocks {
        for (i, bytes) in block.chunks_exact(8).enumerate() {
            let lane = &mut v[i / 2][i % 2];
            *lane = (*lane ^ word(bytes)).wrapping_add(*lane << 1);
        }
    }
    let acc =
        |lane: usize| v[0][lane].wrapping_add(v[1][lane]) ^ v[2][lane].wrapping_add(v[3][lane]);
    let (mut h0, mut h1) = (acc(0), acc(1));
    let mut words = blocks.remainder().chunks_exact(8);
    for bytes in &mut words {
        h0 = (h0 ^ word(bytes)).wrapping_mul(A);
    }
    for byte in words.remainder() {
        h1 = (h1 ^ u64::from(*byte)).wrapping_mul(B);
    }
    let mut h = h0 ^ h1.wrapping_mul(B);
    h ^= h >> 30;
    h = h.wrapping_mul(B);
    h ^= h >> 27;
    h = h.wrapping_mul(C);
    h ^ (h >> 31)
}

/// The geometry buffers of a draw, bound.
impl BufferCache {
    fn bind_host_index_buffer(&mut self, runtime: &mut Runtime<'_>, maxwell3d: &Maxwell3D) {
        let Binding { buffer_id, device_addr, size, .. } = channel!(self).index_buffer;
        let mut touch = self.index_touch;
        self.touch_buffer_once_in(&mut touch, buffer_id);
        self.index_touch = touch;
        let offset = self.slot_buffers[buffer_id].offset(device_addr);
        let draw_state = &maxwell3d.draw_manager.draw_state;
        let index_buffer = &draw_state.index_buffer;
        let inline_indexes = &draw_state.inline_index_draw_indexes;
        if index_buffer.format == IndexFormat::UnsignedByte
            && draw_state.topology != PrimitiveTopology::Quads
            && draw_state.topology != PrimitiveTopology::QuadStrip
            && runtime.widens_uint8_indices_on_host()
        {
            let guest_size = ((index_buffer.end_address() - index_buffer.start_address()) as u32)
                .min(index_buffer.first.wrapping_add(index_buffer.count));
            let mut indices: &[u8] = &[];
            if !inline_indexes.is_empty() {
                indices = &inline_indexes[..size as usize];
            } else if guest_size != 0
                && !self.is_region_gpu_modified(device_addr, guest_size as usize)
            {
                self.guest_uint8_indices.resize(guest_size as usize, 0);
                self.device_memory.read_block_unsafe(device_addr, &mut self.guest_uint8_indices);
                indices = &self.guest_uint8_indices;
            }
            if !indices.is_empty() {
                runtime.bind_host_uint8_index_buffer(indices);
                return;
            }
        }
        if inline_indexes.is_empty() {
            self.synchronize_geometry_buffer(
                runtime,
                NUM_VERTEX_BUFFERS,
                buffer_id,
                device_addr,
                size,
            );
        } else {
            let mut upload_staging = runtime.upload_staging_buffer(size as usize);
            let copies = [BufferCopy {
                src_offset: upload_staging.offset,
                dst_offset: 0,
                size: size as usize,
            }];
            upload_staging.mapped_span_mut()[..size as usize]
                .copy_from_slice(&inline_indexes[..size as usize]);
            runtime.copy_buffer(
                self.slot_buffers[buffer_id].handle(),
                upload_staging.buffer,
                &copies,
                true,
                false,
            );
        }
        let tick = runtime.current_tick();
        let memo = &self.index_usage_memo;
        if memo.buffer_id != buffer_id
            || memo.offset != offset
            || memo.size != size
            || memo.deletions != self.buffer_deletions
            || memo.tick != tick
        {
            self.slot_buffers[buffer_id].mark_usage(runtime, u64::from(offset), u64::from(size));
            self.index_usage_memo = IndexUsageMemo {
                buffer_id,
                offset,
                size,
                deletions: self.buffer_deletions,
                tick: runtime.current_tick(),
            };
        }
        runtime.bind_index_buffer(
            draw_state.topology,
            index_buffer.format,
            index_buffer.first,
            index_buffer.count,
            self.slot_buffers[buffer_id].handle(),
            offset,
            size,
        );
    }

    fn update_vertex_buffer_slot(&mut self, index: u32, binding: Binding) {
        let slot = &mut self.v_buffer[index as usize];
        if slot.device_addr != binding.device_addr || slot.size != binding.size {
            self.vertex_buffers_serial += 1;
        }
        *slot = binding;
        if binding.buffer_id != NULL_BUFFER_ID && binding.size != 0 {
            self.enabled_vertex_buffers_mask |= 1 << index;
        } else {
            self.enabled_vertex_buffers_mask &= !(1 << index);
        }
    }

    /// Vertex buffers repacked for the host read guest memory again once it changed.
    pub fn mark_vertex_buffers_stale(&mut self, device_addr: DAddr, size: u64) {
        for index in enabled_bits(self.enabled_vertex_buffers_mask) {
            let binding = &self.v_buffer[index as usize];
            if device_addr < binding.device_addr + u64::from(binding.size)
                && binding.device_addr < device_addr + size
            {
                self.stale_vertex_buffers_mask |= 1 << index;
            }
        }
    }

    fn refresh_repacked_vertex_buffers(
        &mut self,
        runtime: &Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
    ) {
        let mask =
            std::mem::take(&mut self.stale_vertex_buffers_mask) & self.enabled_vertex_buffers_mask;
        for index in enabled_bits(mask) {
            if runtime.is_vertex_repacked(index) {
                maxwell3d.dirty.flags.set((VERTEX_BUFFER0 + index) as usize);
            }
        }
    }

    fn bind_host_vertex_buffers(&mut self, runtime: &mut Runtime<'_>, maxwell3d: &mut Maxwell3D) {
        self.apply_deleted_flags(maxwell3d);
        self.refresh_repacked_vertex_buffers(runtime, maxwell3d);

        let enabled_mask = self.enabled_vertex_buffers_mask;
        let dirty_vb_mask = dirty_vertex_buffers(maxwell3d);
        let ext_cpu_serial = self.memory_tracker.external_cpu_dirty_serial();
        let tracked_write_serial = self.memory_tracker.tracked_write_serial();
        let gpu_serial = self.memory_tracker.gpu_dirty_serial();
        let cur_tick = runtime.current_tick();
        let check = &self.vertex_bind_fast_check;
        if dirty_vb_mask & enabled_mask == 0
            && !runtime.nx2_slots().has_owed()
            && check.valid
            && check.channel_id == self.current_channel_id
            && check.enabled_mask == enabled_mask
            && check.vertex_serial == self.vertex_buffers_serial
            && check.deletions == self.buffer_deletions
            && check.ext_cpu_serial == ext_cpu_serial
            && check.gpu_serial == gpu_serial
            && check.frame_tick == self.frame_tick
        {
            if check.tracked_write_serial == tracked_write_serial {
                return;
            }
            let all_clean = enabled_bits(enabled_mask).all(|index| {
                let binding = &self.v_buffer[index as usize];
                self.memory_tracker.clean_since(
                    ext_cpu_serial,
                    check.tracked_write_serial,
                    binding.device_addr,
                    u64::from(binding.size),
                )
            });
            if all_clean {
                self.vertex_bind_fast_check.tracked_write_serial = tracked_write_serial;
                return;
            }
        }
        let mut bindings = HostBindings::default();
        let mut last_index = u32::MAX;
        for index in enabled_bits(enabled_mask) {
            let Binding { buffer_id, device_addr, size, .. } = self.v_buffer[index as usize];
            let mut touch = self.vertex_touches[index as usize];
            self.touch_buffer_once_in(&mut touch, buffer_id);
            self.vertex_touches[index as usize] = touch;
            self.synchronize_geometry_buffer(runtime, index, buffer_id, device_addr, size);
            if !maxwell3d.dirty.flags.take((VERTEX_BUFFER0 + index) as usize) {
                self.flush_vertex_bindings(runtime, &mut bindings);
                last_index = u32::MAX;
                continue;
            }
            let stride = maxwell3d.regs.vertex_streams[index as usize].stride();
            let buffer = &mut self.slot_buffers[buffer_id];
            let offset = u64::from(buffer.offset(device_addr));
            buffer.mark_usage(runtime, offset, u64::from(size));
            if !bindings.is_empty() && index != last_index.wrapping_add(1) {
                self.flush_vertex_bindings(runtime, &mut bindings);
            }
            if bindings.is_empty() {
                bindings.min_index = index;
            }
            bindings.push_vertex(buffer_id, offset, u64::from(size), u64::from(stride));
            last_index = index;
        }
        self.flush_vertex_bindings(runtime, &mut bindings);
        self.vertex_bind_fast_check = VertexBindFastCheck {
            channel_id: self.current_channel_id,
            enabled_mask: self.enabled_vertex_buffers_mask,
            vertex_serial: self.vertex_buffers_serial,
            deletions: self.buffer_deletions,
            ext_cpu_serial: self.memory_tracker.external_cpu_dirty_serial(),
            tracked_write_serial: self.memory_tracker.tracked_write_serial(),
            gpu_serial: self.memory_tracker.gpu_dirty_serial(),
            frame_tick: self.frame_tick,
            tick: cur_tick,
            valid: true,
        };
    }

    fn flush_vertex_bindings(&self, runtime: &mut Runtime<'_>, bindings: &mut HostBindings) {
        if bindings.is_empty() {
            return;
        }
        bindings.max_index = bindings.min_index + bindings.len as u32;
        runtime.bind_vertex_buffers(&self.slot_buffers, bindings);
        bindings.clear();
    }

    fn bind_host_draw_indirect_buffers(&mut self, runtime: &mut Runtime<'_>) {
        let channel_state = &channel!(self);
        let count = channel_state.count_buffer_binding;
        let indirect = channel_state.indirect_buffer_binding;
        if self.current_draw_indirect.is_some_and(|params| params.include_count) {
            self.touch_buffer(count.buffer_id);
            self.synchronize_binding(runtime, &count);
        }
        self.touch_buffer(indirect.buffer_id);
        self.synchronize_binding(runtime, &indirect);
    }

    /// `SynchronizeBuffer(buffer, binding.device_addr, binding.size)`
    fn synchronize_binding(&mut self, runtime: &mut Runtime<'_>, binding: &Binding) -> bool {
        self.synchronize_buffer(
            runtime,
            binding.buffer_id,
            binding.device_addr,
            binding.size,
            OwedReader::Bind,
            true,
        )
    }

    fn bind_host_transform_feedback_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
    ) {
        if maxwell3d.regs.transform_feedback_enabled == 0 {
            return;
        }
        let mut host_bindings = HostBindings::default();
        for index in 0..NUM_TRANSFORM_FEEDBACK_BUFFERS as usize {
            let binding = channel!(self).transform_feedback_buffers[index];
            let control = &maxwell3d.regs.transform_feedback.controls[index];
            let has_layout = control.varying_count != 0 || control.stride != 0;

            let mut host_buffer = NULL_BUFFER_ID;
            let mut offset = 0;
            let mut size = 0;

            if has_layout && binding.buffer_id != NULL_BUFFER_ID && binding.size != 0 {
                let Binding { buffer_id, device_addr, .. } = binding;
                self.touch_buffer(buffer_id);
                size = u64::from(binding.size);
                self.synchronize_binding(runtime, &binding);
                self.mark_written_buffer(runtime, buffer_id, device_addr, binding.size, false);
                let buffer = &mut self.slot_buffers[buffer_id];
                offset = u64::from(buffer.offset(device_addr));
                buffer.mark_usage(runtime, offset, size);
                host_buffer = buffer_id;
            }

            host_bindings.push_tfb(host_buffer, offset, size);
        }
        runtime.bind_transform_feedback_buffers(&self.slot_buffers, &mut host_bindings);
    }
}

/// The uniform, storage and texture buffers of a draw or a dispatch, bound.
impl BufferCache {
    fn bind_host_graphics_uniform_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        stage: usize,
    ) {
        for index in enabled_bits(channel!(self).enabled_uniform_buffer_masks[stage]) {
            self.bind_host_graphics_uniform_buffer(runtime, maxwell3d, stage, index, 0, true);
        }
    }

    /// The upstream reference `BufferCache::BindHostGraphicsUniformBuffers` deferred fast path
    /// (`buffer_cache.h:3400-3530`): snapshots clean small uniform buffers into `RenderInlineRing`
    /// and pushes a `DeferredStreamUniform` so `GPURender` performs reuse + staging allocation.
    fn bind_host_graphics_uniform_buffers_deferred(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        gpu_memory: &MemoryManager,
        stage: usize,
        deferred_out: &mut Vec<DeferredStreamUniform>,
    ) {
        const MAX_DEFERRED_LARGE: u32 = 16384;
        let channel_id = self.current_channel_id;
        let mask = self.channel_storage[channel_id].enabled_uniform_buffer_masks[stage];
        if mask == 0 {
            return;
        }
        let skip_limit =
            self.channel_storage[channel_id].uniform_buffer_skip_cache_size.min(REUSE_MAX_BYTES);
        let has_owed = self.nx2_has_owed(runtime);
        let native_tiling = gpu_memory.uses_native_tiling();
        let reuse_enabled = uniform_stream_reuse_enabled();
        let uniform_alignment = runtime.get_uniform_buffer_alignment();
        let uniform_align_pow2 = uniform_alignment <= 1 || uniform_alignment.is_power_of_two();
        let mut cur_tick: Option<u64> = None;
        let stage_sizes = self.channel_storage[channel_id]
            .uniform_buffer_sizes
            .as_ref()
            .expect("the pipeline set them")[stage];
        let deferred_clean = self.uniform_keep.deferred_clean[stage];
        let mut deferred_mask = 0u32;
        let mut last_bound_size = 0u32;
        let mut cache_hits = 0u32;
        let mut shots = 0u32;
        let mut zcopy_synced = false;
        for index in enabled_bits(mask) {
            if index != 17 {
                let slot = index as usize;
                let binding = self.channel_storage[channel_id].uniform_buffers[stage][slot];
                let shader_size = stage_sizes[slot];
                let size = binding.size.min(shader_size);
                let device_addr = binding.device_addr;
                let bytes = u64::from(size);
                let has_host_buffer = binding.buffer_id != NULL_BUFFER_ID;
                // Fast keep path: when nothing since the previous draw modified this slot's
                // binding or guest bytes, rebind GPURender's existing StreamUniformRef without
                // reading guest memory or copying through RenderInlineRing.
                // `deferred_clean` is only set when `reuse_enabled && has_host_buffer && size <=
                // REUSE_MAX_BYTES` after touching `binding.buffer_id`, and `begin_graphics_uniforms`
                // clears it on any `frame_tick`, `buffer_deletions`, `channel_id`, or bind change.
                if ((deferred_clean >> index) & 1) != 0
                    && self.uniform_keep.ranges[stage][slot] == (device_addr, size)
                    && (!has_owed || !runtime.nx2_owes(device_addr, bytes))
                {
                    shots += 1;
                    deferred_mask |= 1u32 << index;
                    last_bound_size = size;
                    let entry_index = runtime.reserve_deferred_uniform_entry();
                    deferred_out.push(DeferredStreamUniform {
                        device_addr: super::uniform_stream_reuse::DEFERRED_KEEP_BIT
                            | (device_addr & super::uniform_stream_reuse::DEFERRED_ADDR_MASK),
                        size: size as u16,
                        bound_size: size as u16,
                        entry_index,
                        stage: stage as u8,
                        slot: index as u8,
                    });
                    if nx2_gpu::perf_counters::enabled() {
                        nx2_gpu::perf_counters::DRAWS.ubo_bind_keep.inc();
                    }
                    continue;
                }
                // Direct cached-buffer memo fast path for all UBOs larger than `skip_limit`
                // (including 4 KiB..16 KiB UBOs and 64 KiB native banks after their once-per-frame
                // upload): binds the cached Vulkan buffer directly with zero RenderInlineRing copy
                // and zero GPURender staging copy.
                if has_host_buffer
                    && size > skip_limit
                    && (!has_owed || !runtime.nx2_owes(device_addr, bytes))
                {
                    let is_native_bank = shader_size == 0x1_0000 && native_tiling;
                    let mut memo = self.uniform_bind_memo[stage][slot];
                    if (!is_native_bank || memo.native_checked)
                        && self.bind_memo_sync_hit(&mut memo, binding.buffer_id, device_addr, size)
                    {
                        let offset = self.slot_buffers[binding.buffer_id].offset(device_addr);
                        let aligned = uniform_alignment <= 1
                            || if uniform_align_pow2 {
                                (offset & (uniform_alignment - 1)) == 0
                            } else {
                                offset % uniform_alignment == 0
                            };
                        if aligned {
                            let tick = *cur_tick.get_or_insert_with(|| runtime.current_tick());
                            let buffer = &mut self.slot_buffers[binding.buffer_id];
                            if !memo.usage_marked || memo.tick != tick {
                                buffer.mark_usage(runtime, u64::from(offset), bytes);
                                memo.tick = tick;
                                memo.usage_marked = true;
                            }
                            self.uniform_bind_memo[stage][slot] = memo;
                            shots += 1;
                            cache_hits += 1;
                            let mut touch = self.uniform_touches[stage][slot];
                            self.touch_buffer_once(&mut touch, binding.buffer_id);
                            self.uniform_touches[stage][slot] = touch;
                            deferred_mask |= 1u32 << index;
                            self.uniform_keep.deferred_clean[stage] &= !(1u32 << index);
                            let buffer = &self.slot_buffers[binding.buffer_id];
                            runtime.bind_uniform_buffer(buffer, offset, size);
                            if nx2_gpu::perf_counters::enabled() {
                                nx2_gpu::perf_counters::DRAWS.ubo_bind_direct_memo.inc();
                            }
                            continue;
                        }
                    }
                }
                // Small / CPU-modified UBOs stream into `RenderInlineRing` so `GPURender` performs
                // reuse + staging allocation off `GPUBack`. Native 64 KiB banks larger than
                // `skip_limit` fall through once per frame to populate `uniform_bind_memo` with
                // `native_checked = true`, avoiding per-draw multi-page inline copies.
                let is_large_native = shader_size == 0x1_0000 && native_tiling && size > skip_limit;
                if has_host_buffer
                    && size > 0
                    && size <= MAX_DEFERRED_LARGE
                    && !is_large_native
                    && (size <= skip_limit
                        || self.memory_tracker.is_region_cpu_modified(device_addr, bytes))
                    && (!has_owed || !runtime.nx2_owes(device_addr, bytes))
                {
                    let single_page = (device_addr & DEVICE_PAGEMASK) + bytes <= DEVICE_PAGESIZE;
                    let page_idx = device_addr >> crate::cache_types::DEVICE_PAGEBITS;
                    let memo_slot = (page_idx as usize) & 511;
                    if single_page && !zcopy_synced {
                        let zcopy_epoch = (
                            nx2::nx2_gpu_written_generation(),
                            self.engine_written_pages.generation(),
                            self.deferred_direct_pages.clear_serial(),
                        );
                        if self.zcopy_page_memo_epoch != zcopy_epoch {
                            self.zcopy_page_memo.fill(u64::MAX);
                            self.zcopy_page_memo_epoch = zcopy_epoch;
                        }
                        zcopy_synced = true;
                    }
                    let memo_hit = single_page && self.zcopy_page_memo[memo_slot] == page_idx;
                    if memo_hit {
                        shots += 1;
                        let touch = self.uniform_touches[stage][slot];
                        if touch.frame != self.frame_tick
                            || touch.buffer_id != binding.buffer_id
                            || touch.deletions != self.buffer_deletions
                        {
                            self.uniform_touches[stage][slot] = TouchMemo {
                                frame: self.frame_tick,
                                buffer_id: binding.buffer_id,
                                deletions: self.buffer_deletions,
                            };
                            self.touch_buffer(binding.buffer_id);
                        }
                        deferred_mask |= 1u32 << index;
                        last_bound_size = size;
                        if reuse_enabled && size <= REUSE_MAX_BYTES {
                            let bit = 1u32 << index;
                            self.uniform_keep.deferred_clean[stage] |= bit;
                            self.uniform_keep.ranges[stage][slot] = (device_addr, size);
                            if self.memory_tracker.is_region_tracked_clean(device_addr, bytes)
                                && self.device_memory.is_range_cached(device_addr, size as usize)
                            {
                                self.uniform_keep.tracked_at_save[stage] |= bit;
                            } else {
                                self.uniform_keep.tracked_at_save[stage] &= !bit;
                            }
                            self.uniform_keep.verified_tracked[stage] &= !bit;
                        } else {
                            let bit = !(1u32 << index);
                            self.uniform_keep.deferred_clean[stage] &= bit;
                            self.uniform_keep.tracked_at_save[stage] &= bit;
                            self.uniform_keep.verified_tracked[stage] &= bit;
                        }
                        let entry_index = runtime.reserve_deferred_uniform_entry();
                        deferred_out.push(DeferredStreamUniform {
                            device_addr: device_addr
                                & super::uniform_stream_reuse::DEFERRED_ADDR_MASK,
                            size: size as u16,
                            bound_size: size as u16,
                            entry_index,
                            stage: stage as u8,
                            slot: index as u8,
                        });
                        if nx2_gpu::perf_counters::enabled() {
                            nx2_gpu::perf_counters::DRAWS.ubo_bind_direct_zero_copy.inc();
                        }
                        continue;
                    }
                    let may_be_gpu_mod = nx2::nx2_may_be_gpu_written(device_addr, bytes);
                    if !may_be_gpu_mod
                        || !self.memory_tracker.is_region_gpu_modified(device_addr, bytes)
                        || !self.gpu_modified_ranges.intersects(device_addr, bytes)
                    {
                        if !self.engine_written_pages.any(device_addr, bytes) {
                            // Zero-copy direct path: guest CPU UBO ring buffers never written by
                            // inline GPU commands (`process_cb_multi_data` / `I2M`) are read
                            // straight from guest RAM by `GPURender`, avoiding both the
                            // `RenderInlineRing` copy on `draws` and the intermediate buffer hop.
                            if self.deferred_direct_pages.mark_added(device_addr, bytes) {
                                let page_start = device_addr & !DEVICE_PAGEMASK;
                                let page_end = device_addr
                                    .saturating_add(bytes)
                                    .saturating_add(DEVICE_PAGEMASK)
                                    & !DEVICE_PAGEMASK;
                                nx2_fast_draw::note_deferred_direct(
                                    page_start,
                                    page_end - page_start,
                                );
                            }
                            self.shader_read_pages.mark(device_addr, bytes);
                            if single_page && !may_be_gpu_mod {
                                self.zcopy_page_memo[memo_slot] = page_idx;
                            }
                            shots += 1;
                            let mut touch = self.uniform_touches[stage][slot];
                            self.touch_buffer_once(&mut touch, binding.buffer_id);
                            self.uniform_touches[stage][slot] = touch;
                            deferred_mask |= 1u32 << index;
                            last_bound_size = size;
                            if reuse_enabled && size <= REUSE_MAX_BYTES {
                                self.uniform_keep.deferred_clean[stage] |= 1u32 << index;
                                self.uniform_keep.ranges[stage][slot] = (device_addr, size);
                            } else {
                                self.uniform_keep.deferred_clean[stage] &= !(1u32 << index);
                            }
                            let entry_index = runtime.reserve_deferred_uniform_entry();
                            deferred_out.push(DeferredStreamUniform {
                                device_addr: device_addr
                                    & super::uniform_stream_reuse::DEFERRED_ADDR_MASK,
                                size: size as u16,
                                bound_size: size as u16,
                                entry_index,
                                stage: stage as u8,
                                slot: index as u8,
                            });
                            if nx2_gpu::perf_counters::enabled() {
                                nx2_gpu::perf_counters::DRAWS.ubo_bind_direct_zero_copy.inc();
                            }
                            continue;
                        }
                        if let Some((dst, ring_off)) = runtime.alloc_render_inline(size) {
                            if let Some(src) =
                                self.device_memory.get_direct_ptr(device_addr, size as usize)
                            {
                                // SAFETY: `src` is valid for `size` contiguous bytes in guest RAM
                                // and `dst` is `size` bytes inside `RenderInlineRing` (disjoint).
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        src,
                                        dst.as_mut_ptr(),
                                        size as usize,
                                    );
                                }
                            } else {
                                self.device_memory.read_block_unsafe(device_addr, dst);
                            }
                            self.shader_read_pages.mark(device_addr, bytes);
                            shots += 1;
                            let mut touch = self.uniform_touches[stage][slot];
                            self.touch_buffer_once(&mut touch, binding.buffer_id);
                            self.uniform_touches[stage][slot] = touch;
                            deferred_mask |= 1u32 << index;
                            last_bound_size = size;
                            if reuse_enabled && size <= REUSE_MAX_BYTES {
                                self.uniform_keep.deferred_clean[stage] |= 1u32 << index;
                                self.uniform_keep.ranges[stage][slot] = (device_addr, size);
                            } else {
                                self.uniform_keep.deferred_clean[stage] &= !(1u32 << index);
                            }
                            let entry_index = runtime.reserve_deferred_uniform_entry();
                            deferred_out.push(DeferredStreamUniform {
                                device_addr: super::uniform_stream_reuse::DEFERRED_INLINE_BIT
                                    | u64::from(ring_off),
                                size: size as u16,
                                bound_size: size as u16,
                                entry_index,
                                stage: stage as u8,
                                slot: index as u8,
                            });
                            if nx2_gpu::perf_counters::enabled() {
                                nx2_gpu::perf_counters::DRAWS.ubo_bind_inline_ring.inc();
                            }
                            continue;
                        }
                    }
                }
            }
            if nx2_gpu::perf_counters::enabled() {
                nx2_gpu::perf_counters::DRAWS.ubo_bind_full.inc();
            }
            self.uniform_keep.deferred_clean[stage] &= !(1u32 << index);
            self.bind_host_graphics_uniform_buffer(runtime, maxwell3d, stage, index, 0, true);
        }
        let channel_state = &mut self.channel_storage[channel_id];
        if deferred_mask != 0 {
            self.uniform_keep.clean[stage] &= !deferred_mask;
            channel_state.fast_bound_uniform_buffers[stage] |= 1;
            if last_bound_size != 0 {
                channel_state.uniform_buffer_binding_sizes[stage][0] = last_bound_size;
            }
        }
        channel_state.uniform_cache_hits[0] += cache_hits;
        channel_state.uniform_cache_shots[0] += shots;
    }

    /// Marks a uniform buffer binding as one of the stream buffer.
    fn note_fast_bound_uniform(&mut self, stage: usize, binding_index: u32, size: u32) {
        let channel_state = &mut channel!(self);
        channel_state.fast_bound_uniform_buffers[stage] |= 1 << binding_index;
        channel_state.uniform_buffer_binding_sizes[stage][binding_index as usize] = size;
    }

    fn bind_host_graphics_uniform_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        stage: usize,
        index: u32,
        binding_index: u32,
        mut needs_bind: bool,
    ) {
        let slot = index as usize;
        channel!(self).uniform_cache_shots[0] += 1;
        let binding = channel!(self).uniform_buffers[stage][slot];
        let sizes = channel!(self).uniform_buffer_sizes.as_ref().expect("the pipeline set them");
        let shader_size = sizes[stage][slot];
        // Banks 24-31 (the root tables; NVN2 keeps push constants in table 0) are read from bank
        // 17, which such games do not bind: stream the tables' current words, one after another, as
        // that buffer.
        if index == 17 && maxwell3d.root_tables.loaded && binding.size == 0 {
            let words = maxwell3d.root_tables.tables.as_flattened();
            let size = shader_size;
            let serial = maxwell3d.root_tables.serial;
            let cache = &self.root_tables_stream_cache;
            if cache.engine == Some(self.current_channel_id)
                && cache.size >= size
                && cache.serial == serial
                && stream_uniform_slot_alive(runtime, &cache.reference, cache.tick)
            {
                runtime.rebind_stream_uniform(&cache.reference, size);
            } else {
                let span = runtime.bind_mapped_uniform_buffer(stage, binding_index, size);
                span.fill(0);
                for (out, word) in span.chunks_mut(4).zip(words) {
                    out.copy_from_slice(&word.to_le_bytes()[..out.len()]);
                }
                self.root_tables_stream_cache = RootTablesStreamCache {
                    reference: runtime.last_stream_uniform_ref(),
                    engine: Some(self.current_channel_id),
                    serial,
                    tick: runtime.current_tick(),
                    size,
                };
            }
            self.note_fast_bound_uniform(stage, binding_index, size);
            return;
        }
        let Binding { device_addr, buffer_id, .. } = binding;
        let size = binding.size.min(shader_size);
        let bytes = u64::from(size);
        let has_host_buffer = buffer_id != NULL_BUFFER_ID;
        let needs_bindless_pad = runtime.device.is_bindless_bda_supported()
            && has_host_buffer
            && shader_size < 0x1_0000
            && size > 0
            && size < shader_size;
        let bound_size = if needs_bindless_pad { shader_size } else { size };
        // Native programs keep tables next to their code in a 64 KiB bank read with indirect
        // offsets. Writes to that memory can go unnoticed by the memory tracker, leaving stale host
        // contents, so upload such a bank again once per frame.
        let native_bank = shader_size == 0x10000 && has_host_buffer && size != 0;
        let mut verify_kept = false;
        // Nothing below changes what is owed before the last use of this.
        let range_owes = runtime.nx2_owes(device_addr, bytes);
        // Unnoticed writes would reach a kept bank too: those stream as before.
        // A range with GPU-written list words owed in it streams: they go over the stream
        // (Nx2ListIndirect).
        if self.uniform_range_kept(stage, index, device_addr, size) && !native_bank && !range_owes {
            let reuse = &mut self.channel_storage[self.current_channel_id].uniform_reuse;
            if self.ubo_keep_verify {
                // Only the ranges rebind_kept_uniform would bind again: the others are streamed.
                if kept_uniform_matches(reuse, runtime, stage, index, device_addr, size, bound_size)
                {
                    self.uniform_keep.verified += 1;
                    verify_kept = true;
                    if !kept_uniform_holds(
                        reuse,
                        &self.device_memory,
                        stage,
                        index,
                        device_addr,
                        size,
                        bound_size,
                    ) {
                        if self.uniform_keep.mismatches < 16 {
                            eprintln!(
                                "Uniform keep verify: stage {stage} slot {index} at \
                                 {device_addr:#x}+{size:#x} changed since the previous draw"
                            );
                        }
                        self.uniform_keep.mismatches += 1;
                    }
                }
            } else if rebind_kept_uniform(
                reuse,
                runtime,
                stage,
                index,
                device_addr,
                size,
                bound_size,
            ) {
                self.note_fast_bound_uniform(stage, binding_index, bound_size);
                self.uniform_keep.kept += 1;
                return;
            }
        }
        self.uniform_keep.clean[stage] &= !(1 << index);
        self.uniform_keep.deferred_clean[stage] &= !(1 << index);
        // A kept range binds a stream allocation, not the buffer: the buffer is touched once it is
        // read.
        let mut touch = self.uniform_touches[stage][slot];
        self.touch_buffer_once(&mut touch, buffer_id);
        self.uniform_touches[stage][slot] = touch;
        let may_be_gpu_modified = nx2::nx2_may_be_gpu_written(device_addr, bytes);
        let gpu_mod = may_be_gpu_modified
            && self.memory_tracker.is_region_gpu_modified(device_addr, bytes)
            && self.gpu_modified_ranges.intersects(device_addr, bytes);
        let mut use_fast_buffer = has_host_buffer
            && !gpu_mod
            && (needs_bindless_pad || size <= channel!(self).uniform_buffer_skip_cache_size);
        let mut offset = 0;
        if !use_fast_buffer && has_host_buffer {
            offset = self.slot_buffers[buffer_id].offset(device_addr);
            let alignment = runtime.get_uniform_buffer_alignment();
            use_fast_buffer = alignment > 1 && offset % alignment != 0;
        }
        if use_fast_buffer {
            self.note_fast_bound_uniform(stage, binding_index, bound_size);
            // Stream buffer path to avoid stalling on non-Nvidia drivers or Vulkan
            let mut streamed = false;
            // The same bytes as this slot's previous bind, in the same command buffer: bind that
            // stream allocation again instead of allocating and copying (uniform_stream_reuse).
            // NX2EMU_UBOREUSE=0 turns it off.
            if uniform_stream_reuse_enabled() && !range_owes {
                let mut kept_size = size;
                let reuse = &mut self.channel_storage[self.current_channel_id].uniform_reuse;
                streamed = bind_small_uniform_reusing(
                    reuse,
                    runtime,
                    &self.device_memory,
                    stage,
                    index,
                    binding_index,
                    device_addr,
                    size,
                    bound_size,
                    self.ubo_keep_verify,
                    Some(&mut kept_size),
                );
                if streamed {
                    let bit = 1u32 << index;
                    self.uniform_keep.clean[stage] |= bit;
                    self.uniform_keep.ranges[stage][slot] = (device_addr, kept_size);
                    if self
                        .memory_tracker
                        .is_region_tracked_clean(device_addr, u64::from(kept_size))
                        && self.device_memory.is_range_cached(device_addr, kept_size as usize)
                    {
                        self.uniform_keep.tracked_at_save[stage] |= bit;
                    } else {
                        self.uniform_keep.tracked_at_save[stage] &= !bit;
                    }
                    self.uniform_keep.verified_tracked[stage] &= !bit;
                    self.uniform_keep.streamed_binds += 1;
                }
            }
            if !streamed {
                if needs_bindless_pad {
                    self.stream_uniform_padded(
                        runtime,
                        stage,
                        binding_index,
                        device_addr,
                        size,
                        shader_size,
                        OwedReader::GraphicsUniform,
                    );
                } else {
                    self.stream_uniform(
                        runtime,
                        stage,
                        binding_index,
                        device_addr,
                        size,
                        OwedReader::GraphicsUniform,
                    );
                }
            }
            return;
        }
        // Classic cached path
        let mut native_uploaded_full = false;
        if native_bank
            && (device_addr < self.last_native_indirect_begin
                || device_addr + bytes > self.last_native_indirect_end)
        {
            native_uploaded_full =
                self.upload_native_bank(runtime, buffer_id, device_addr, size, may_be_gpu_modified);
        }
        if verify_kept {
            if self.uniform_keep.mismatches < 16 {
                eprintln!(
                    "Uniform keep verify: stage {stage} slot {index} at \
                     {device_addr:#x}+{size:#x} is no longer streamed"
                );
            }
            self.uniform_keep.mismatches += 1;
        }
        let mut bind_memo = self.uniform_bind_memo[stage][slot];
        let bind_memo_hit = !native_uploaded_full
            && has_host_buffer
            && !range_owes
            && self.bind_memo_sync_hit(&mut bind_memo, buffer_id, device_addr, size);
        if bind_memo_hit {
            if native_bank && self.device_memory.is_range_cached(device_addr, size as usize) {
                bind_memo.native_checked = true;
            }
            channel!(self).uniform_cache_hits[0] += 1;
        } else {
            let ext_cpu_before = self.memory_tracker.external_cpu_dirty_serial();
            let tracked_before = self.memory_tracker.tracked_write_serial();
            let native_checked;
            if native_uploaded_full {
                self.shader_read_pages.mark(device_addr, bytes);
                self.patch_owed(
                    runtime,
                    buffer_id,
                    device_addr,
                    size,
                    offset,
                    OwedReader::GraphicsUniform,
                );
                native_checked = true;
            } else {
                if self.synchronize_buffer(
                    runtime,
                    buffer_id,
                    device_addr,
                    size,
                    OwedReader::GraphicsUniform,
                    true,
                ) {
                    channel!(self).uniform_cache_hits[0] += 1;
                }
                native_checked =
                    native_bank && self.device_memory.is_range_cached(device_addr, size as usize);
            }
            if has_host_buffer {
                self.bind_memo_note(
                    runtime,
                    &mut bind_memo,
                    buffer_id,
                    device_addr,
                    size,
                    ext_cpu_before,
                    tracked_before,
                    false,
                    range_owes,
                    native_checked,
                );
            }
        }
        // Skip binding if it's not needed and if the bound buffer is not the fast version
        // This exists to avoid instances where the fast buffer is bound and a GPU write happens
        needs_bind |= self.has_fast_uniform_buffer_bound(stage, binding_index);
        if !needs_bind {
            self.uniform_bind_memo[stage][slot] = bind_memo;
            return;
        }
        let cur_tick = runtime.current_tick();
        let buffer = &mut self.slot_buffers[buffer_id];
        if !bind_memo_hit || !bind_memo.usage_marked || bind_memo.tick != cur_tick {
            buffer.mark_usage(runtime, u64::from(offset), bytes);
            if has_host_buffer && bind_memo.valid {
                bind_memo.tick = cur_tick;
                bind_memo.usage_marked = true;
            }
        }
        self.uniform_bind_memo[stage][slot] = bind_memo;
        runtime.bind_uniform_buffer(buffer, offset, size);
        channel!(self).fast_bound_uniform_buffers[stage] &= !(1 << binding_index);
    }

    /// Binds a uniform buffer by copying guest memory to the stream buffer. GPU-written list words
    /// owed there go over their placeholders (Nx2ListIndirect).
    fn stream_uniform(
        &mut self,
        runtime: &mut Runtime<'_>,
        stage: usize,
        binding_index: u32,
        device_addr: DAddr,
        size: u32,
        reader: OwedReader,
    ) {
        let span = runtime.bind_mapped_uniform_buffer(stage, binding_index, size);
        let len = size as usize;
        if let Some(direct) = self.device_memory.get_direct_ptr(device_addr, len) {
            // SAFETY: `direct` is valid for `len` bytes in guest RAM and `span` holds `len` bytes.
            unsafe { small_bytes_copy(span.as_mut_ptr(), direct, len) };
        } else {
            self.device_memory.read_block_unsafe(device_addr, &mut span[..len]);
        }
        let stream = runtime.last_stream_uniform_ref();
        runtime.nx2_patch_owed(
            &self.device_memory,
            device_addr,
            size,
            stream.buffer,
            u64::from(stream.offset),
            reader,
        );
    }

    /// Streams a short uniform buffer into a zero-padded `padded_size` slice so static BDA CB
    /// loads past `size` read zero without per-load shader bounds checks.
    fn stream_uniform_padded(
        &mut self,
        runtime: &mut Runtime<'_>,
        stage: usize,
        binding_index: u32,
        device_addr: DAddr,
        size: u32,
        padded_size: u32,
        reader: OwedReader,
    ) {
        let span = runtime.bind_mapped_uniform_buffer(stage, binding_index, padded_size);
        let copy_len = (size as usize).min(span.len());
        if let Some(direct) = self.device_memory.get_direct_ptr(device_addr, copy_len) {
            // SAFETY: `direct` is valid for `copy_len` bytes in guest RAM and `span` holds
            // at least `copy_len` bytes.
            unsafe { small_bytes_copy(span.as_mut_ptr(), direct, copy_len) };
        } else {
            self.device_memory.read_block_unsafe(device_addr, &mut span[..copy_len]);
        }
        span[copy_len..].fill(0);
        let stream = runtime.last_stream_uniform_ref();
        runtime.nx2_patch_owed(
            &self.device_memory,
            device_addr,
            size,
            stream.buffer,
            u64::from(stream.offset),
            reader,
        );
    }

    /// `Nx2PatchOwed` for a range of a buffer. Whether it copied any.
    fn patch_owed(
        &mut self,
        runtime: &mut Runtime<'_>,
        buffer_id: BufferId,
        device_addr: DAddr,
        size: u32,
        offset: u32,
        reader: OwedReader,
    ) -> bool {
        let buffer = &mut self.slot_buffers[buffer_id];
        let offset = u64::from(offset);
        let patched = runtime.nx2_patch_owed(
            &self.device_memory,
            device_addr,
            size,
            buffer.handle(),
            offset,
            reader,
        );
        if patched {
            buffer.mark_usage(runtime, offset, u64::from(size));
        }
        patched
    }

    /// The block of `bind_host_graphics_uniform_buffer` that uploads what this frame has not
    /// uploaded yet of a bank read with indirect offsets. Whether all of it was uploaded whole
    /// (`native_uploaded_full`).
    fn upload_native_bank(
        &mut self,
        runtime: &mut Runtime<'_>,
        buffer_id: BufferId,
        device_addr: DAddr,
        size: u32,
        may_be_gpu_modified: bool,
    ) -> bool {
        let req_end = device_addr + u64::from(size);
        let mut cursor = device_addr;
        let mut uncovered = Vec::new();
        self.native_indirect_uniforms_this_frame.for_each_in_range(
            device_addr,
            u64::from(size),
            |lower, upper| {
                if cursor < lower {
                    uncovered.push((cursor, lower));
                }
                cursor = cursor.max(upper);
            },
        );
        if cursor < req_end {
            uncovered.push((cursor, req_end));
        }
        if uncovered.is_empty() {
            self.last_native_indirect_begin = device_addr;
            self.last_native_indirect_end = req_end;
            return false;
        }
        if may_be_gpu_modified
            && self.memory_tracker.is_region_gpu_modified(device_addr, u64::from(size))
        {
            return false;
        }
        let buffer = &self.slot_buffers[buffer_id];
        let buf_end = buffer.cpu_addr() + buffer.size_bytes() as u64;
        let creation_id = buffer.get_creation_id();
        let mut total_uploaded = 0;
        let mut covered_bytes = 0;
        let mut largest = 0;
        let mut upload_copies = std::mem::take(&mut self.upload_copies);
        upload_copies.clear();
        let mut uploaded_chunks = Vec::new();
        for &(sub_begin, sub_end) in &uncovered {
            let target_end = align_up(sub_end, DEVICE_PAGESIZE).min(buf_end);
            let mut mapped_end = sub_begin;
            while mapped_end < target_end
                && !self.device_memory.is_range_unbacked_zero(mapped_end, 1)
            {
                mapped_end += DEVICE_PAGESIZE - (mapped_end & DEVICE_PAGEMASK);
            }
            mapped_end = mapped_end.min(target_end);
            if mapped_end <= sub_begin {
                self.native_indirect_uniforms_this_frame.add(sub_begin, sub_end - sub_begin);
                continue;
            }
            let chunk = mapped_end - sub_begin;
            if may_be_gpu_modified && self.memory_tracker.is_region_gpu_modified(sub_begin, chunk) {
                continue;
            }
            let mut hash_unchanged = false;
            let mut chunk_hash = None;
            if !may_be_gpu_modified {
                let cpu_mod = self.memory_tracker.is_region_cpu_modified(sub_begin, chunk);
                if !cpu_mod
                    && self.device_memory.is_range_cached(sub_begin, chunk as usize)
                    && self.native_indirect_hashes.get(&sub_begin).is_some_and(|entry| {
                        entry.size == chunk && entry.creation_id == creation_id
                    })
                {
                    // Every page in `[sub_begin .. sub_begin + chunk)` is write-watched, neither
                    // CPU-modified nor GPU-modified, and already uploaded to this buffer generation.
                    hash_unchanged = true;
                } else if !cpu_mod {
                    let mut tmp = std::mem::take(&mut self.tmp_buffer);
                    tmp.resize_destructive(chunk as usize);
                    let bytes = &mut tmp[..chunk as usize];
                    if let Some(ptr) = self.device_memory.get_direct_ptr(sub_begin, chunk as usize)
                    {
                        // SAFETY: `ptr` is valid for `chunk` contiguous bytes in guest RAM and
                        // `bytes` is disjoint scratch memory.
                        unsafe {
                            std::ptr::copy_nonoverlapping(ptr, bytes.as_mut_ptr(), chunk as usize);
                        }
                    } else {
                        self.device_memory.read_block_unsafe(sub_begin, bytes);
                    }
                    let hash = hash_bytes(bytes);
                    self.tmp_buffer = tmp;
                    chunk_hash = Some(hash);
                    hash_unchanged =
                        self.native_indirect_hashes.get(&sub_begin).is_some_and(|entry| {
                            entry.size == chunk
                                && entry.creation_id == creation_id
                                && entry.hash == hash
                        });
                } else {
                    // `cpu_mod` is true so this chunk must be uploaded; record its generation entry
                    // without double-reading and hashing `chunk` bytes first.
                    chunk_hash = Some(0);
                }
            }
            if !hash_unchanged {
                upload_copies.push(BufferCopy {
                    src_offset: total_uploaded,
                    dst_offset: u64::from(self.slot_buffers[buffer_id].offset(sub_begin)),
                    size: chunk as usize,
                });
                uploaded_chunks.push((sub_begin, chunk));
                total_uploaded += chunk;
                largest = chunk.max(largest);
                if let Some(hash) = chunk_hash {
                    if self.native_indirect_hashes.len() >= 2048 {
                        self.native_indirect_hashes.clear();
                    }
                    self.native_indirect_hashes
                        .insert(sub_begin, NativeBankHash { size: chunk, hash, creation_id });
                }
            }
            covered_bytes += chunk;
            self.native_indirect_uniforms_this_frame.add(sub_begin, chunk);
            if mapped_end < sub_end {
                self.native_indirect_uniforms_this_frame.add(mapped_end, sub_end - mapped_end);
            }
        }
        if total_uploaded != 0 {
            self.upload_memory(runtime, buffer_id, total_uploaded, largest, &mut upload_copies);
            if !may_be_gpu_modified {
                for (chunk_begin, chunk_size) in uploaded_chunks {
                    let clear_begin = align_up(chunk_begin, DEVICE_PAGESIZE);
                    let clear_end = align_down(chunk_begin + chunk_size, DEVICE_PAGESIZE);
                    if clear_end > clear_begin {
                        let clear_size = clear_end - clear_begin;
                        let _ = self.memory_tracker.for_each_dirty_upload_range(
                            clear_begin,
                            clear_size,
                            |_, _| {},
                        );
                    }
                }
            }
        }
        self.upload_copies = upload_copies;
        self.last_native_indirect_begin = device_addr;
        self.last_native_indirect_end = req_end;
        !may_be_gpu_modified
            && total_uploaded != 0
            && uncovered.len() == 1
            && uncovered[0].0 == device_addr
            && covered_bytes >= u64::from(size)
            && device_addr & DEVICE_PAGEMASK == 0
            && covered_bytes & DEVICE_PAGEMASK == 0
            && self.device_memory.is_range_cached(device_addr, size as usize)
    }

    fn segments_mut(&mut self, compute: bool) -> &mut Vec<MultiRangeSegment> {
        if compute { &mut self.compute_segments } else { &mut self.graphics_segments }
    }

    fn refresh_multi_range_segments(&mut self, runtime: &mut Runtime<'_>, compute: bool) {
        let prefer_sparse = runtime.prefers_sparse_sources();
        let _ = refresh_multi_range_segments(
            self,
            |cache| cache.segments_mut(compute),
            |cache, id| cache.slot_buffers.contains(id),
            |cache, address, size| cache.find_buffer(runtime, address, size, prefer_sparse),
        );
    }

    /// The first segment and the number of segments of a binding (none: one buffer holds it), which
    /// the caller stores in it: finding their buffers may change the channel's bindings.
    fn resolve_multi_range_storage(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
        binding: Binding,
        is_written: bool,
        compute: bool,
    ) -> (u32, u16) {
        if binding.known_single_range || binding.gpu_addr == 0 || binding.size == 0 {
            return (0, 0);
        }
        // A range contained within a single 4 KiB GPU page can never span multiple segments.
        if u64::from(binding.size) <= DEVICE_PAGESIZE - (binding.gpu_addr & DEVICE_PAGEMASK) {
            return (0, 0);
        }
        if is_written && !runtime.prefers_sparse_sources() {
            return (0, 0);
        }
        // Ranges found in one segment, until a map changes: the query is a hash lookup, for every
        // storage binding of every draw.
        let map_serial = gpu_memory.remap_serial();
        let memory = Some(gpu_memory.get_id());
        let sr_idx = ((binding.gpu_addr >> 8).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize;
        let memo = &mut self.single_ranges[sr_idx];
        if memo.memory == memory
            && memo.map_serial == map_serial
            && memo.gpu_addr == binding.gpu_addr
            && binding.size <= memo.size
        {
            return (0, 0);
        }
        let found = self.virtual_ranges.query(gpu_memory, binding.gpu_addr, binding.size);
        if found.len() < 2 {
            // No segments also means a gap: a shorter range at the address may still be split.
            if found.len() == 1 {
                *memo = SingleRangeMemo {
                    memory,
                    map_serial,
                    gpu_addr: binding.gpu_addr,
                    size: binding.size,
                };
            }
            return (0, 0);
        }
        let segments = found.clone();
        let first = self.segments_mut(compute).len();
        let prefer_sparse = runtime.prefers_sparse_sources();
        for segment in &segments {
            let buffer_id =
                self.find_buffer(runtime, segment.device_addr, segment.size, prefer_sparse);
            if !buffer_id.is_valid() {
                self.segments_mut(compute).truncate(first);
                return (0, 0);
            }
            self.segments_mut(compute).push(MultiRangeSegment {
                buffer_id,
                device_addr: segment.device_addr,
                size: segment.size,
            });
        }
        let Ok(count) = u16::try_from(segments.len()) else {
            self.segments_mut(compute).truncate(first);
            return (0, 0);
        };
        (first as u32, count)
    }

    fn bind_multi_range_storage(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
        binding: &Binding,
        is_written: bool,
        compute: bool,
        mut write_mark_limit: u64,
    ) -> bool {
        let pool = if compute { &self.compute_segments } else { &self.graphics_segments };
        let Some(segments) = self.live_segments(binding, pool).map(<[_]>::to_vec) else {
            return false;
        };
        let key = ((gpu_memory.get_id() as u64) << 48) ^ binding.gpu_addr;
        runtime.reset_multi_range();
        for segment in segments {
            let MultiRangeSegment { buffer_id, device_addr, size } = segment;
            self.touch_buffer(buffer_id);
            self.synchronize_buffer(runtime, buffer_id, device_addr, size, OwedReader::Bind, true);
            let buffer = &mut self.slot_buffers[buffer_id];
            let offset = buffer.offset(device_addr);
            buffer.mark_usage(runtime, u64::from(offset), u64::from(size));
            if is_written && write_mark_limit != 0 {
                // write_mark_limit: the native write mark (bind_compute_storage_buffer), spread
                // over the segments in order.
                let mark = u64::from(size).min(write_mark_limit) as u32;
                self.mark_written_buffer(runtime, buffer_id, device_addr, mark, false);
                if write_mark_limit != !0 {
                    write_mark_limit -= u64::from(mark);
                }
            }
            runtime.push_multi_range_source(&self.slot_buffers[buffer_id], offset, size);
        }
        bind_fresh_multi_range_storage(runtime, key, is_written)
    }

    fn bind_host_graphics_storage_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
        stage: usize,
    ) {
        let mask = channel!(self).enabled_storage_buffers[stage];
        if mask == 0 {
            return;
        }
        let has_owed = self.nx2_has_owed(runtime);
        let cur_tick = runtime.current_tick();
        for index in enabled_bits(mask) {
            let slot = index as usize;
            let channel_state = &channel!(self);
            let binding = channel_state.storage_buffers[stage][slot];
            let is_written = (channel_state.written_storage_buffers[stage] >> index) & 1 != 0;
            if binding.segment_count != 0
                && self
                    .bind_multi_range_storage(runtime, gpu_memory, &binding, is_written, false, !0)
            {
                continue;
            }
            let mut memo = self.storage_bind_memo[stage][slot];
            let mark = if is_written { binding.size } else { 0 };
            let offset = self.bind_host_storage_buffer(
                runtime,
                &binding,
                &mut memo,
                OwedReader::Bind,
                is_written,
                mark,
                false,
                has_owed,
                cur_tick,
            );
            self.storage_bind_memo[stage][slot] = memo;
            let buffer = &self.slot_buffers[binding.buffer_id];
            runtime.bind_storage_buffer(buffer, offset, binding.size, is_written);
        }
    }

    /// What binding a storage buffer and a compute uniform buffer do alike in the C++ before the
    /// runtime binds it: the memo, or the synchronization, the usage and the write mark.
    #[allow(clippy::too_many_arguments)]
    fn bind_host_storage_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        binding: &Binding,
        memo: &mut BindMemo,
        reader: OwedReader,
        is_written: bool,
        mark: u32,
        needs_sync: bool,
        has_owed: bool,
        cur_tick: u64,
    ) -> u32 {
        let &Binding { buffer_id, device_addr, size, .. } = binding;
        let bytes = u64::from(size);
        let offset_u32 = self.slot_buffers[buffer_id].offset(device_addr);
        let offset = u64::from(offset_u32);
        let has_memo = !is_written && buffer_id != NULL_BUFFER_ID;
        if has_memo
            && (!has_owed || !runtime.nx2_owes(device_addr, bytes))
            && self.bind_memo_sync_hit(memo, buffer_id, device_addr, size)
        {
            if !memo.usage_marked || memo.tick != cur_tick {
                self.slot_buffers[buffer_id].mark_usage(runtime, offset, bytes);
                memo.tick = cur_tick;
                memo.usage_marked = true;
            }
            return offset_u32;
        }
        let ext_cpu_before = self.memory_tracker.external_cpu_dirty_serial();
        let tracked_before = self.memory_tracker.tracked_write_serial();
        self.touch_buffer(buffer_id);
        self.synchronize_buffer(runtime, buffer_id, device_addr, size, reader, true);
        self.slot_buffers[buffer_id].mark_usage(runtime, offset, bytes);
        if mark != 0 {
            self.mark_written_buffer(runtime, buffer_id, device_addr, mark, needs_sync);
        } else if has_memo {
            let owes = has_owed && runtime.nx2_owes(device_addr, bytes);
            self.bind_memo_note(
                runtime,
                memo,
                buffer_id,
                device_addr,
                size,
                ext_cpu_before,
                tracked_before,
                true,
                owes,
                false,
            );
        }
        offset_u32
    }

    fn bind_host_graphics_texture_buffers(&mut self, runtime: &mut Runtime<'_>, stage: usize) {
        for index in enabled_bits(channel!(self).enabled_texture_buffers[stage]) {
            let channel_state = &channel!(self);
            let binding = channel_state.texture_buffers[stage][index as usize];
            let is_written = (channel_state.written_texture_buffers[stage] >> index) & 1 != 0;
            self.bind_host_texture_buffer(runtime, &binding, is_written);
        }
    }

    fn bind_host_texture_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        binding: &TextureBufferBinding,
        is_written: bool,
    ) {
        let Binding { buffer_id, device_addr, size, .. } = binding.binding;
        self.synchronize_binding(runtime, binding);
        if is_written {
            self.mark_written_buffer(runtime, buffer_id, device_addr, size, false);
        }
        let buffer = &mut self.slot_buffers[buffer_id];
        let offset = buffer.offset(device_addr);
        buffer.mark_usage(runtime, u64::from(offset), u64::from(size));
        runtime.bind_texture_buffer(buffer, offset, size, binding.format);
    }

    fn bind_host_compute_uniform_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        mut deferred_out: Option<&mut Vec<DeferredStreamUniform>>,
    ) {
        let can_defer = deferred_out.is_some() && runtime.has_render_inline();
        let has_owed = self.nx2_has_owed(runtime);
        let cur_tick = runtime.current_tick();
        for index in enabled_bits(channel!(self).enabled_compute_uniform_buffer_mask) {
            let slot = index as usize;
            let channel_state = &channel!(self);
            let mut binding = channel_state.compute_uniform_buffers[slot];
            let sizes = channel_state.compute_uniform_buffer_sizes.as_ref();
            let shader_size = sizes.expect("the pipeline set them")[slot];
            binding.size = binding.size.min(shader_size);
            let skip_cache_size = channel_state.uniform_buffer_skip_cache_size;
            let Binding { buffer_id, device_addr, size, .. } = binding;
            let bytes = u64::from(size);
            let has_host_buffer = buffer_id != NULL_BUFFER_ID;
            let needs_bindless_pad = runtime.device.is_bindless_bda_supported()
                && has_host_buffer
                && shader_size < 0x1_0000
                && size > 0
                && size < shader_size;
            let bound_size = if needs_bindless_pad { shader_size } else { size };
            let offset =
                if has_host_buffer { self.slot_buffers[buffer_id].offset(device_addr) } else { 0 };
            let alignment = runtime.get_uniform_buffer_alignment();
            let needs_alignment_stream =
                has_host_buffer && alignment > 1 && offset % alignment != 0;
            // Small buffers the GPU has not written are streamed, as graphics ones are:
            // synchronizing them made every dispatch re-protect pages an inline upload had just
            // unprotected.
            const MAX_COMPUTE_STREAM: u32 = 16384;
            let gpu_mod = nx2::nx2_may_be_gpu_written(device_addr, bytes)
                && self.memory_tracker.is_region_gpu_modified(device_addr, bytes)
                && self.gpu_modified_ranges.intersects(device_addr, bytes);
            let use_fast_buffer = needs_alignment_stream
                || (needs_bindless_pad && !gpu_mod)
                || (has_host_buffer
                    && size <= MAX_COMPUTE_STREAM
                    && !gpu_mod
                    && (size <= skip_cache_size
                        || self.memory_tracker.is_region_cpu_modified(device_addr, bytes)));
            if use_fast_buffer {
                self.shader_read_pages.mark(device_addr, bytes);
                if can_defer
                    && size > 0
                    && size <= MAX_COMPUTE_STREAM
                    && bound_size <= u32::from(u16::MAX)
                    && (!needs_bindless_pad || bound_size <= MAX_BOUND_BYTES)
                    && (!has_owed || !runtime.nx2_owes(device_addr, bytes))
                    && let Some(out) = deferred_out.as_deref_mut()
                    && let Some((dst, ring_off)) = runtime.alloc_render_inline(size)
                {
                    if let Some(direct) =
                        self.device_memory.get_direct_ptr(device_addr, size as usize)
                    {
                        // SAFETY: `direct` is valid for `size` bytes in guest RAM and `dst` is
                        // `size` bytes inside `RenderInlineRing`.
                        unsafe { small_bytes_copy(dst.as_mut_ptr(), direct, size as usize) };
                    } else {
                        self.device_memory.read_block_unsafe(device_addr, dst);
                    }
                    let entry_index = runtime.reserve_deferred_uniform_entry();
                    out.push(DeferredStreamUniform {
                        device_addr: (1u64 << 63) | u64::from(ring_off),
                        size: size as u16,
                        bound_size: bound_size as u16,
                        entry_index,
                        stage: u8::MAX,
                        slot: index as u8,
                    });
                    continue;
                }
                if needs_bindless_pad {
                    self.stream_uniform_padded(
                        runtime,
                        0,
                        0,
                        device_addr,
                        size,
                        shader_size,
                        OwedReader::ComputeUniform,
                    );
                } else {
                    self.stream_uniform(
                        runtime,
                        0,
                        0,
                        device_addr,
                        size,
                        OwedReader::ComputeUniform,
                    );
                }
                continue;
            }

            let mut memo = self.compute_uniform_bind_memo[slot];
            self.bind_host_storage_buffer(
                runtime,
                &binding,
                &mut memo,
                OwedReader::ComputeUniform,
                false,
                0,
                false,
                has_owed,
                cur_tick,
            );
            self.compute_uniform_bind_memo[slot] = memo;
            runtime.bind_uniform_buffer(&self.slot_buffers[buffer_id], offset, size);
        }
    }

    fn bind_host_compute_storage_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
    ) {
        let mask = channel!(self).enabled_compute_storage_buffers;
        if mask == 0 {
            return;
        }
        let has_owed = self.nx2_has_owed(runtime);
        let cur_tick = runtime.current_tick();
        for index in enabled_bits(mask) {
            let slot = index as usize;
            let channel_state = &channel!(self);
            let binding = channel_state.compute_storage_buffers[slot];
            let is_written = (channel_state.written_compute_storage_buffers >> index) & 1 != 0;
            // A native program's binding is min(layout, 8 MiB) because its pointer has no size, and
            // marking all of it GPU-written defers the CPU's later writes to those pages. Mark only
            // what bind_compute_storage_buffer worked out the dispatch can write; the binding keeps
            // its size so the shader can still read all of it.
            let native = (channel_state.native_compute_storage_buffers >> index) & 1 != 0;
            let write_mark_limit = if native {
                u64::from(channel_state.compute_storage_write_marks[slot])
            } else {
                !0
            };
            if binding.segment_count != 0
                && self.bind_multi_range_storage(
                    runtime,
                    gpu_memory,
                    &binding,
                    is_written,
                    true,
                    write_mark_limit,
                )
            {
                continue;
            }
            let mark =
                if is_written { u64::from(binding.size).min(write_mark_limit) as u32 } else { 0 };
            let mut memo = self.compute_storage_bind_memo[slot];
            self.bind_host_storage_buffer(
                runtime,
                &binding,
                &mut memo,
                OwedReader::Bind,
                is_written,
                mark,
                true,
                has_owed,
                cur_tick,
            );
            self.compute_storage_bind_memo[slot] = memo;
            let buffer = &self.slot_buffers[binding.buffer_id];
            let offset = buffer.offset(binding.device_addr);
            runtime.bind_storage_buffer(buffer, offset, binding.size, is_written);
        }
    }

    fn bind_host_compute_texture_buffers(&mut self, runtime: &mut Runtime<'_>) {
        for index in enabled_bits(channel!(self).enabled_compute_texture_buffers) {
            let channel_state = &channel!(self);
            let binding = channel_state.compute_texture_buffers[index as usize];
            let is_written = (channel_state.written_compute_texture_buffers >> index) & 1 != 0;
            self.bind_host_texture_buffer(runtime, &binding, is_written);
        }
    }
}

/// The buffers of the bindings, found.
impl BufferCache {
    fn do_update_graphics_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &MemoryManager,
        is_indexed: bool,
        skip_storage_update: bool,
    ) {
        if skip_storage_update
            && !channel!(self).deleted_index_buffer
            && channel!(self).deleted_vertex_buffers == 0
            && (!is_indexed || !maxwell3d.dirty.flags.get(INDEX_BUFFER as usize))
            && !maxwell3d.dirty.flags.get(VERTEX_BUFFERS as usize)
            && maxwell3d.regs.transform_feedback_enabled == 0
            && {
                let unresolved = channel!(self).unresolved_uniform_buffers;
                (unresolved[0] | unresolved[1] | unresolved[2] | unresolved[3] | unresolved[4]) == 0
            }
            && !self.has_any_graphics_texture_buffers()
            && self.current_draw_indirect.is_none()
        {
            return;
        }
        if !skip_storage_update {
            self.graphics_segments.clear();
        }
        self.buffer_operations(runtime, |cache, runtime| {
            cache.apply_deleted_flags(maxwell3d);
            if is_indexed {
                cache.update_index_buffer(runtime, maxwell3d, gpu_memory);
            }
            cache.update_vertex_buffers(runtime, maxwell3d, gpu_memory);
            if maxwell3d.regs.transform_feedback_enabled != 0 {
                cache.update_transform_feedback_buffers(runtime, maxwell3d, gpu_memory);
            }
            let unresolved = channel!(cache).unresolved_uniform_buffers;
            if (unresolved[0] | unresolved[1] | unresolved[2] | unresolved[3] | unresolved[4]) != 0
            {
                for stage in 0..STAGES {
                    if unresolved[stage] != 0 {
                        cache.update_uniform_buffers(runtime, stage);
                    }
                }
            }
            if !skip_storage_update {
                let storage_masks = channel!(cache).enabled_storage_buffers;
                for stage in 0..STAGES {
                    if storage_masks[stage] != 0 {
                        cache.update_storage_buffers(runtime, gpu_memory, stage);
                    }
                }
            }
            if cache.has_any_graphics_texture_buffers() {
                for stage in 0..STAGES {
                    cache.update_texture_buffers(runtime, stage);
                }
            }
            if cache.current_draw_indirect.is_some() {
                cache.update_draw_indirect(runtime, gpu_memory);
            }
            if !skip_storage_update {
                cache.refresh_multi_range_segments(runtime, false);
            }
        });
    }

    fn do_update_compute_buffers(&mut self, runtime: &mut Runtime<'_>, gpu_memory: &MemoryManager) {
        self.compute_segments.clear();
        self.buffer_operations(runtime, |cache, runtime| {
            cache.update_compute_uniform_buffers(runtime, gpu_memory);
            cache.update_compute_storage_buffers(runtime, gpu_memory);
            cache.update_compute_texture_buffers(runtime);
            cache.refresh_multi_range_segments(runtime, true);
        });
    }

    /// The device address of a graphics address, through the channel's page memos.
    fn lookup_device_addr(
        &mut self,
        gpu_memory: &MemoryManager,
        gpu_addr: GPUVAddr,
    ) -> Option<DAddr> {
        let page = self.lookup_gpu_page_device(gpu_memory, gpu_addr & !0xfff)?;
        Some((page & !0xfff) + (gpu_addr & 0xfff))
    }

    fn update_index_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &MemoryManager,
    ) {
        // `do_update_graphics_buffers` already called `apply_deleted_flags`.
        // We have to check for the dirty flags and index count
        // The index count is currently changed without updating the dirty flags
        if !maxwell3d.dirty.flags.take(INDEX_BUFFER as usize) {
            return;
        }
        let draw_state = &maxwell3d.draw_manager.draw_state;
        let index_buffer_ref = &draw_state.index_buffer;
        if !draw_state.inline_index_draw_indexes.is_empty() {
            let inline_index_size = draw_state.inline_index_draw_indexes.len() as u32;
            let buffer_size = align_up(u64::from(inline_index_size), CACHING_PAGESIZE) as u32;
            if self.inline_buffer_id == NULL_BUFFER_ID {
                self.inline_buffer_id = self.create_buffer(runtime, 0, buffer_size, false);
            }
            if self.slot_buffers[self.inline_buffer_id].size_bytes() < buffer_size as usize {
                self.delete_buffer(runtime, self.inline_buffer_id, false);
                self.inline_buffer_id = self.create_buffer(runtime, 0, buffer_size, false);
            }
            channel!(self).index_buffer = Binding {
                device_addr: 0,
                size: inline_index_size,
                buffer_id: self.inline_buffer_id,
                ..Binding::default()
            };
            return;
        }

        let gpu_addr_begin = index_buffer_ref.start_address();
        let gpu_addr_end = index_buffer_ref.end_address();
        let address_size = gpu_addr_end.wrapping_sub(gpu_addr_begin) as u32;
        let draw_size = index_buffer_ref
            .count
            .wrapping_add(index_buffer_ref.first)
            .wrapping_mul(index_buffer_ref.format_size_in_bytes() as u32);
        let size = address_size.min(draw_size);
        if size == 0 {
            channel!(self).index_buffer = NULL_BINDING;
            return;
        }
        let Some(device_addr) = self.lookup_device_addr(gpu_memory, gpu_addr_begin) else {
            channel!(self).index_buffer = NULL_BINDING;
            return;
        };
        let current_index = &mut channel!(self).index_buffer;
        if self.slot_buffers.holds(current_index, device_addr, size) {
            current_index.device_addr = device_addr;
            current_index.size = size;
            return;
        }
        let buffer_id = self.find_buffer(runtime, device_addr, size, false);
        channel!(self).index_buffer =
            Binding { device_addr, size, buffer_id, ..Binding::default() };
    }

    fn update_vertex_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &MemoryManager,
    ) {
        // `do_update_graphics_buffers` already called `apply_deleted_flags`.
        if !maxwell3d.dirty.flags.take(VERTEX_BUFFERS as usize) {
            return;
        }

        for index in enabled_bits(dirty_vertex_buffers(maxwell3d)) {
            self.update_vertex_buffer(runtime, maxwell3d, gpu_memory, index);
        }
    }

    fn update_vertex_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &MemoryManager,
        index: u32,
    ) {
        let slot = index as usize;
        if !maxwell3d.dirty.flags.get((VERTEX_BUFFER0 + index) as usize) {
            return;
        }
        let array = maxwell3d.regs.vertex_streams[slot];
        if array.enable() == 0 {
            // Nothing binds a disabled stream (bind_host_vertex_buffers takes the enabled ones), so
            // its flag stayed set and every later change of another stream resolved it again.
            maxwell3d.dirty.flags.clear((VERTEX_BUFFER0 + index) as usize);
            channel!(self).vertex_buffers[slot] = NULL_BINDING;
            self.update_vertex_buffer_slot(index, NULL_BINDING);
            return;
        }
        let gpu_addr_begin = array.address();
        let native_size = maxwell3d.regs.native_vertex_stream_size(slot);
        assert!(
            !NATIVE || native_size <= u64::from(u32::MAX),
            "Native vertex stream exceeds supported 32-bit buffer size"
        );
        let gpu_addr_end = if NATIVE {
            gpu_addr_begin + native_size
        } else {
            maxwell3d.regs.vertex_stream_limits[slot].address() + 1
        };
        // TODO: Analyze stride and number of vertices
        let mut size = gpu_addr_end.wrapping_sub(gpu_addr_begin) as u32;
        let device_addr =
            if size == 0 { None } else { self.lookup_device_addr(gpu_memory, gpu_addr_begin) };
        let Some(device_addr) = device_addr else {
            channel!(self).vertex_buffers[slot] = NULL_BINDING;
            self.update_vertex_buffer_slot(index, NULL_BINDING);
            return;
        };
        if !gpu_memory.is_within_gpu_address_range(gpu_addr_end) || size >= 64 << 20 {
            size = gpu_memory.max_continuous_range(gpu_addr_begin, size as usize) as u32;
        }
        let current_vb = &mut channel!(self).vertex_buffers[slot];
        if self.slot_buffers.holds(current_vb, device_addr, size) {
            current_vb.device_addr = device_addr;
            current_vb.size = size;
            let binding = *current_vb;
            self.update_vertex_buffer_slot(index, binding);
            return;
        }
        let buffer_id = self.find_buffer(runtime, device_addr, size, false);
        let binding = Binding { device_addr, size, buffer_id, ..Binding::default() };
        channel!(self).vertex_buffers[slot] = binding;
        self.update_vertex_buffer_slot(index, binding);
    }

    fn update_draw_indirect(&mut self, runtime: &mut Runtime<'_>, gpu_memory: &MemoryManager) {
        let Some(params) = self.current_draw_indirect else { return };
        if params.include_count {
            let binding = self.indirect_binding(runtime, gpu_memory, params.count_start_address, 4);
            channel!(self).count_buffer_binding = binding;
        }
        let binding = self.indirect_binding(
            runtime,
            gpu_memory,
            params.indirect_start_address,
            params.buffer_size as u32,
        );
        channel!(self).indirect_buffer_binding = binding;
    }

    fn indirect_binding(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
        gpu_addr: GPUVAddr,
        size: u32,
    ) -> Binding {
        let Some(device_addr) = gpu_memory.gpu_to_cpu_address(gpu_addr) else {
            return NULL_BINDING;
        };
        let buffer_id = self.find_buffer(runtime, device_addr, size, false);
        Binding { device_addr, size, buffer_id, ..Binding::default() }
    }

    fn update_uniform_buffers(&mut self, runtime: &mut Runtime<'_>, stage: usize) {
        let channel_state = &channel!(self);
        let unresolved = channel_state.enabled_uniform_buffer_masks[stage]
            & channel_state.unresolved_uniform_buffers[stage];
        for index in enabled_bits(unresolved) {
            let channel_state = &mut channel!(self);
            channel_state.unresolved_uniform_buffers[stage] &= !(1 << index);
            let binding = channel_state.uniform_buffers[stage][index as usize];
            if binding.buffer_id.is_valid() {
                // Already updated
                continue;
            }
            // Resolve buffer
            let buffer_id = self.find_buffer(runtime, binding.device_addr, binding.size, false);
            channel!(self).uniform_buffers[stage][index as usize].buffer_id = buffer_id;
        }
    }

    fn update_storage_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
        stage: usize,
    ) {
        let should_sync = GPU_FENCE_BEHAVIOR == GpuFenceBehavior::Accurate;
        for index in enabled_bits(channel!(self).enabled_storage_buffers[stage]) {
            let slot = index as usize;
            // Resolve buffer
            let binding = channel!(self).storage_buffers[stage][slot];
            if !binding.buffer_id.is_valid() || should_sync {
                let buffer_id = self.find_buffer(runtime, binding.device_addr, binding.size, false);
                channel!(self).storage_buffers[stage][slot].buffer_id = buffer_id;
            }
            let is_written = (channel!(self).written_storage_buffers[stage] >> index) & 1 != 0;
            if binding.known_single_range {
                if binding.segment_count != 0 {
                    let slot_binding = &mut channel!(self).storage_buffers[stage][slot];
                    slot_binding.segment_first = 0;
                    slot_binding.segment_count = 0;
                }
            } else {
                let (first, count) = self
                    .resolve_multi_range_storage(runtime, gpu_memory, binding, is_written, false);
                let slot_binding = &mut channel!(self).storage_buffers[stage][slot];
                slot_binding.segment_first = first;
                slot_binding.segment_count = count;
            }
        }
    }

    fn update_texture_buffers(&mut self, runtime: &mut Runtime<'_>, stage: usize) {
        for index in enabled_bits(channel!(self).enabled_texture_buffers[stage]) {
            let binding = channel!(self).texture_buffers[stage][index as usize];
            let buffer_id = self.find_buffer(runtime, binding.device_addr, binding.size, false);
            channel!(self).texture_buffers[stage][index as usize].buffer_id = buffer_id;
        }
    }

    fn update_transform_feedback_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        gpu_memory: &MemoryManager,
    ) {
        if maxwell3d.regs.transform_feedback_enabled == 0 {
            return;
        }
        for index in 0..NUM_TRANSFORM_FEEDBACK_BUFFERS {
            self.update_transform_feedback_buffer(runtime, maxwell3d, gpu_memory, index);
        }
    }

    fn update_transform_feedback_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        gpu_memory: &MemoryManager,
        index: u32,
    ) {
        let binding = &maxwell3d.regs.transform_feedback.buffers[index as usize];
        let gpu_addr = binding.address().wrapping_add_signed(i64::from(binding.start_offset));
        let size = binding.size as u32;
        let new_binding = if binding.enable == 0 || size == 0 {
            NULL_BINDING
        } else {
            self.indirect_binding(runtime, gpu_memory, gpu_addr, size)
        };
        channel!(self).transform_feedback_buffers[index as usize] = new_binding;
    }

    fn update_compute_uniform_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
    ) {
        let launch = self.compute_launch;
        let launch_desc = &launch.launch_description;
        let should_sync = GPU_FENCE_BEHAVIOR == GpuFenceBehavior::Accurate;
        let map_serial = gpu_memory.remap_serial();
        for index in enabled_bits(channel!(self).enabled_compute_uniform_buffer_mask) {
            let slot = index as usize;
            let mut device_addr = 0;
            let mut size = 0;
            if (launch_desc.const_buffer_enable_mask() >> index) & 1 != 0 {
                let cbuf = &launch_desc.const_buffer_config[slot];
                let gpu_addr = cbuf.address();
                if let Some(page) =
                    self.lookup_gpu_page_device_fast(gpu_memory, gpu_addr & !0xfff, map_serial)
                {
                    device_addr = page | (gpu_addr & 0xfff);
                    size = cbuf.size();
                }
            }
            let binding = &mut channel!(self).compute_uniform_buffers[slot];
            if binding.buffer_id.is_valid()
                && !should_sync
                && binding.device_addr == device_addr
                && binding.size == size
            {
                continue;
            }
            *binding = Binding { device_addr, size, ..NULL_BINDING };
            let buffer_id = self.find_buffer(runtime, device_addr, size, false);
            channel!(self).compute_uniform_buffers[slot].buffer_id = buffer_id;
        }
    }

    fn update_compute_storage_buffers(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
    ) {
        let should_sync = GPU_FENCE_BEHAVIOR == GpuFenceBehavior::Accurate;
        for index in enabled_bits(channel!(self).enabled_compute_storage_buffers) {
            let slot = index as usize;
            // Resolve buffer
            let binding = channel!(self).compute_storage_buffers[slot];
            if !binding.buffer_id.is_valid() || should_sync {
                let buffer_id = self.find_buffer(runtime, binding.device_addr, binding.size, false);
                channel!(self).compute_storage_buffers[slot].buffer_id = buffer_id;
            }
            let is_written = (channel!(self).written_compute_storage_buffers >> index) & 1 != 0;
            let (first, count) =
                self.resolve_multi_range_storage(runtime, gpu_memory, binding, is_written, true);
            let binding = &mut channel!(self).compute_storage_buffers[slot];
            binding.segment_first = first;
            binding.segment_count = count;
        }
    }

    fn update_compute_texture_buffers(&mut self, runtime: &mut Runtime<'_>) {
        for index in enabled_bits(channel!(self).enabled_compute_texture_buffers) {
            let binding = channel!(self).compute_texture_buffers[index as usize];
            let buffer_id = self.find_buffer(runtime, binding.device_addr, binding.size, false);
            channel!(self).compute_texture_buffers[index as usize].buffer_id = buffer_id;
        }
    }

    /// `needs_sync`: a dispatch's write, which `can_reorder_upload` and the gathered copies of
    /// several ranges ask the tick of.
    fn mark_written_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        buffer_id: BufferId,
        device_addr: DAddr,
        size: u32,
        needs_sync: bool,
    ) {
        if needs_sync {
            self.slot_buffers[buffer_id].set_write_tick(runtime.current_tick());
        }
        let (device_addr, size) = self.nx2_widen_over_owed(runtime, buffer_id, device_addr, size);
        let bytes = u64::from(size);
        runtime.nx2_forget_owed(device_addr, bytes);
        // The downloads already taken over this range hold older bytes: when their fences pop they
        // must not write them over this write's result in guest memory, nor drop the range from
        // gpu_modified_ranges (the next fence downloads it instead).
        for ranges in &mut self.pending_download_ranges {
            ranges.subtract(device_addr, bytes);
        }
        self.outdate_read_downloads(device_addr, bytes);
        self.note_read_back_write(device_addr, bytes);
        self.memory_tracker.mark_region_as_gpu_modified(device_addr, bytes);
        // is_region_gpu_modified tracks at device-page granularity: invalidate any kept uniforms on
        // the affected pages so UniformKeep stays consistent with the stream-vs-cached path choice.
        let gpu_page_begin = align_down(device_addr, DEVICE_PAGESIZE);
        let gpu_page_end = align_up(device_addr + bytes, DEVICE_PAGESIZE);
        self.note_uniform_write(gpu_page_begin, gpu_page_end - gpu_page_begin);
        self.mark_vertex_buffers_stale(device_addr, bytes);
        self.gpu_modified_ranges.add(device_addr, bytes);
        // Before queue_fence_download arms read traps: guest reads skip the buffer cache on pages
        // without the mark, and the arm is what ends a core's read area.
        nx2::nx2_mark_gpu_written(device_addr, bytes);
        self.queue_fence_download(device_addr, bytes);
        self.nx2_note_list_write(buffer_id, device_addr, bytes);
    }
}

/// `IsInBounds` for a binding that already has a buffer.
trait Holds {
    fn holds(&self, binding: &Binding, device_addr: DAddr, size: u32) -> bool;
}

impl Holds for crate::common::slot_vector::SlotVector<Buffer> {
    fn holds(&self, binding: &Binding, device_addr: DAddr, size: u32) -> bool {
        binding.buffer_id.is_valid()
            && binding.buffer_id != NULL_BUFFER_ID
            && ((binding.device_addr == device_addr && binding.size == size)
                || (GPU_FENCE_BEHAVIOR != GpuFenceBehavior::Accurate
                    && self[binding.buffer_id].is_in_bounds(device_addr, u64::from(size))))
    }
}

const LIST_PAGE_SIZE: u64 = 1 << nx2::NX2_WRITTEN_PAGE_BITS;

/// The pages command lists are read from.
impl BufferCache {
    /// Counts a GPU write to the command list pages in the range (invalidating their copies) and,
    /// while collecting, asks for new copies.
    fn nx2_note_list_write(&mut self, buffer_id: BufferId, device_addr: DAddr, size: u64) {
        if size == 0 || !nx2::G_NX2_HAS_COMMAND_LIST_PAGES.load(Ordering::Relaxed) {
            return;
        }
        let collect = self.nx2_collect_list_copies;
        let mut list_pages =
            self.nx2_list_pages.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        nx2::nx2_for_each_command_list_page(device_addr, size, |page| {
            let page_addr = page << nx2::NX2_WRITTEN_PAGE_BITS;
            let entry = list_pages.entry(page_addr).or_default();
            entry.writes += 1;
            nx2::nx2_set_command_list_page_synced(page_addr, false);
            nx2::nx2_note_command_list_page_write(page_addr);
            if !collect && !entry.draw_written {
                entry.draw_written = true;
                eprintln!(
                    "Command list page {page_addr:#x} is written by draws too: its lists wait for \
                     the work before the last host sync"
                );
            }
            if collect {
                self.nx2_list_copy_requests.push((buffer_id, page_addr));
            }
            true
        });
    }

    /// Records the copies of the command list pages that were asked for since the last call, which
    /// `tick` completes. Whether any was recorded: the caller flushes then. The copies are not
    /// batched in a compute pass (`CanBatchListPageCopies` is false here).
    pub fn nx2_copy_list_pages(
        &mut self,
        runtime: &mut Runtime<'_>,
        tick: u64,
        _batch_compute: bool,
    ) -> bool {
        if self.nx2_list_copy_requests.is_empty() {
            return false;
        }
        let mut requests = std::mem::take(&mut self.nx2_list_copy_requests);
        requests.sort_by_key(|request| request.1);
        let mut recorded = false;
        for (i, &(buffer_id, page)) in requests.iter().enumerate() {
            if requests.get(i + 1).is_some_and(|next| next.1 == page) {
                continue;
            }
            let Some((begin, end)) = self.part_in_buffer(buffer_id, page, LIST_PAGE_SIZE) else {
                continue;
            };
            // A copy recorded earlier in the open tick is read only once the tick is done, after
            // this one: copy into its buffer again.
            let open_copy = {
                let list_pages = self
                    .nx2_list_pages
                    .pages
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                list_pages
                    .get(&page)
                    .filter(|state| state.copy_tick == runtime.current_tick())
                    .and_then(|state| state.copy.clone())
            };
            let reuses = open_copy.is_some();
            let staging = open_copy
                .unwrap_or_else(|| runtime.download_staging_buffer(LIST_PAGE_SIZE as usize, true));
            let buffer = &mut self.slot_buffers[buffer_id];
            let copy = BufferCopy {
                src_offset: u64::from(buffer.offset(begin)),
                dst_offset: staging.offset + (begin - page),
                size: (end - begin) as usize,
            };
            buffer.mark_usage(runtime, copy.src_offset, copy.size as u64);
            // One barrier pair for the batch: its pages and their staging copies don't overlap.
            if !recorded {
                runtime.pre_copy_barrier();
            }
            runtime.copy_buffer(staging.buffer, buffer.handle(), &[copy], false, false);
            recorded = true;
            let mut list_pages =
                self.nx2_list_pages.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = list_pages.entry(page).or_default();
            if let Some(old) = entry.copy.replace(staging)
                && !reuses
            {
                self.nx2_retired_list_copies.push((entry.copy_tick, old));
            }
            entry.copy_writes = entry.writes;
            entry.copy_tick = tick;
            entry.copy_begin = (begin - page) as u32;
            entry.copy_end = (end - page) as u32;
        }
        if recorded {
            runtime.post_copy_barrier();
            self.nx2_list_pages.notify_waiters();
        }
        requests.clear();
        self.nx2_list_copy_requests = requests;
        self.nx2_retired_list_copies.retain_mut(|(retired_tick, staging)| {
            if !runtime.is_free(*retired_tick) {
                return true;
            }
            runtime.free_deferred_staging_buffer(staging);
            false
        });
        recorded
    }

    /// Takes the command-list page copies collected during an unlent compute dispatch on `GPUBack`
    /// so `GPURender` records them immediately after the dispatch (`Nx2TakeUnlentListCopies`,
    /// The upstream reference `buffer_cache.h:4956-5011`). Always clears `nx2_collect_list_copies`.
    pub fn nx2_take_unlent_list_copies(
        &mut self,
        runtime: &mut Runtime<'_>,
        out: &mut Vec<super::buffer_cache_base::Nx2UnlentListCopy>,
    ) {
        out.clear();
        if self.nx2_list_copy_requests.is_empty() {
            self.nx2_collect_list_copies = false;
            return;
        }
        let mut requests = std::mem::take(&mut self.nx2_list_copy_requests);
        requests.sort_by_key(|request| request.1);
        for (i, &(buffer_id, page)) in requests.iter().enumerate() {
            if requests.get(i + 1).is_some_and(|next| next.1 == page) {
                continue;
            }
            let Some((begin, end)) = self.part_in_buffer(buffer_id, page, LIST_PAGE_SIZE) else {
                continue;
            };
            let buffer = &mut self.slot_buffers[buffer_id];
            let src = buffer.handle();
            if src == ash::vk::Buffer::null() {
                continue;
            }
            let src_offset = u64::from(buffer.offset(begin));
            let size = (end - begin) as u32;
            buffer.mark_usage(runtime, src_offset, u64::from(size));
            let writes = {
                let mut list_pages = self
                    .nx2_list_pages
                    .pages
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(entry) = list_pages.get_mut(&page) {
                    entry.pending_writes = entry.writes;
                    entry.writes
                } else {
                    0
                }
            };
            out.push(super::buffer_cache_base::Nx2UnlentListCopy {
                src,
                page,
                src_offset,
                page_offset: (begin - page) as u32,
                size,
                writes,
            });
        }
        requests.clear();
        self.nx2_list_copy_requests = requests;
        self.nx2_collect_list_copies = false;
    }

    /// Reads a part of a command list page from its copy. With `pending_tick`, a copy the host GPU
    /// has not completed gives its tick there; without, this waits for it.
    pub fn nx2_read_list_copy(
        &mut self,
        runtime: &mut Runtime<'_>,
        device_addr: DAddr,
        out: &mut [u8],
        past_sync: bool,
        pending_tick: Option<&mut u64>,
    ) -> Nx2ListRead {
        let page = align_down(device_addr, LIST_PAGE_SIZE);
        let offset = device_addr - page;
        let end = offset + out.len() as u64;
        if end > LIST_PAGE_SIZE {
            return Nx2ListRead::Unknown;
        }
        let (wait_tick, wait_writes) = {
            let list_pages =
                self.nx2_list_pages.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(entry) = list_pages.get(&page) else {
                return Nx2ListRead::Unknown;
            };
            if entry.draw_written {
                // NX2EMU_CMDPAGE_DRAIN=1: drain and flush for every list on such pages.
                static ALWAYS_DRAIN: OnceLock<bool> = OnceLock::new();
                if *ALWAYS_DRAIN.get_or_init(|| std::env::var_os("NX2EMU_CMDPAGE_DRAIN").is_some())
                {
                    return Nx2ListRead::Unknown;
                }
                if !past_sync {
                    return Nx2ListRead::NeedsSync;
                }
            }
            // Pages the CPU writes the lists of (GPU-written once, long before) stay synced.
            if entry.synced_writes == entry.writes {
                return Nx2ListRead::Synced;
            }
            let is_current = entry.copy_writes == entry.writes
                && offset >= u64::from(entry.copy_begin)
                && end <= u64::from(entry.copy_end);
            let Some(copy) = entry.copy.as_ref().filter(|_| is_current) else {
                return Nx2ListRead::Unknown;
            };
            // The lists after the first of a batch find the copy done: read it at once.
            if runtime.is_free(entry.copy_tick) {
                out.copy_from_slice(&copy.mapped_span()[offset as usize..end as usize]);
                return Nx2ListRead::Copied;
            }
            if let Some(pending_tick) = pending_tick {
                *pending_tick = entry.copy_tick;
                return Nx2ListRead::Pending;
            }
            (entry.copy_tick, entry.copy_writes)
        };
        // Submitted with the work that wrote the page (nx2_copy_list_pages's caller flushes).
        runtime.wait_submitted_tick(wait_tick);
        let list_pages =
            self.nx2_list_pages.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = list_pages.get(&page) else {
            return Nx2ListRead::Unknown;
        };
        let is_current = entry.copy_writes == entry.writes
            && entry.copy_tick == wait_tick
            && entry.copy_writes == wait_writes
            && offset >= u64::from(entry.copy_begin)
            && end <= u64::from(entry.copy_end);
        let Some(copy) = entry.copy.as_ref().filter(|_| is_current) else {
            return Nx2ListRead::Unknown;
        };
        out.copy_from_slice(&copy.mapped_span()[offset as usize..end as usize]);
        Nx2ListRead::Copied
    }

    /// The bytes that the current copy of a page has, once the host GPU made it, and where in the
    /// page they begin.
    pub fn nx2_list_page_copy(&self, runtime: &Runtime<'_>, page: DAddr) -> Option<(u32, Vec<u8>)> {
        let list_pages =
            self.nx2_list_pages.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = list_pages.get(&page)?;
        let copy = entry.copy.as_ref()?;
        if entry.copy_writes != entry.writes
            || entry.synced_writes == entry.writes
            || !runtime.is_free(entry.copy_tick)
        {
            return None;
        }
        let part = entry.copy_begin as usize..entry.copy_end as usize;
        Some((entry.copy_begin, copy.mapped_span()[part].to_vec()))
    }

    /// The front flushed the page: guest memory holds it.
    pub fn nx2_note_list_synced(&mut self, page: DAddr) {
        {
            let mut list_pages =
                self.nx2_list_pages.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = list_pages.entry(page).or_default();
            entry.synced_writes = entry.writes;
            nx2::nx2_set_command_list_page_synced(page, true);
        }
        self.nx2_list_pages.notify_waiters();
    }

    /// Downloads the pages, and with them every page draws wrote that guest memory doesn't hold.
    pub fn nx2_flush_list_pages(&mut self, runtime: &mut Runtime<'_>, pages: &[DAddr]) {
        let mut ranges: Vec<(DAddr, u64)> =
            pages.iter().map(|page| (*page, LIST_PAGE_SIZE)).collect();
        let mut drawn = Vec::new();
        {
            let list_pages =
                self.nx2_list_pages.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            for (page, entry) in list_pages.iter() {
                if entry.draw_written && entry.synced_writes != entry.writes {
                    ranges.push((*page, LIST_PAGE_SIZE));
                    drawn.push((*page, entry.writes));
                }
            }
        }
        self.download_ranges_memory(runtime, &ranges);
        {
            let mut list_pages =
                self.nx2_list_pages.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            for (page, writes) in drawn {
                if let Some(entry) = list_pages.get_mut(&page)
                    && entry.writes == writes
                {
                    entry.synced_writes = writes;
                    nx2::nx2_set_command_list_page_synced(page, true);
                }
            }
        }
        self.nx2_list_pages.notify_waiters();
    }

    /// Guest memory got a newer value on these pages: a copy taken before is not theirs any more.
    pub fn nx2_note_list_host_write(&mut self, device_addr: DAddr, size: u64) {
        if size == 0 || !nx2::G_NX2_HAS_COMMAND_LIST_PAGES.load(Ordering::Relaxed) {
            return;
        }
        let mut list_pages =
            self.nx2_list_pages.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        nx2::nx2_for_each_command_list_page(device_addr, size, |page| {
            let page = page << nx2::NX2_WRITTEN_PAGE_BITS;
            nx2::nx2_note_command_list_page_write(page);
            if let Some(entry) = list_pages.get_mut(&page) {
                let synced = entry.synced_writes == entry.writes;
                entry.writes += 1;
                if synced {
                    entry.synced_writes = entry.writes;
                }
            }
            true
        });
    }
}

/// The buffers themselves.
impl BufferCache {
    #[must_use]
    fn find_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        device_addr: DAddr,
        size: u32,
        sparse_compatible: bool,
    ) -> BufferId {
        let page = device_addr >> CACHING_PAGEBITS;
        if device_addr == 0 || page >= self.page_table.len() as u64 {
            return NULL_BUFFER_ID;
        }
        // A recent result for the page, found without touching the buffer (draws look up ~20 ranges
        // each). Only a deletion takes a buffer off the page table: a bigger one joining it deletes
        // it.
        let should_sync = GPU_FENCE_BEHAVIOR == GpuFenceBehavior::Accurate;
        let fm_idx = (page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55) as usize;
        let memo = &mut self.find_memos[fm_idx];
        if !should_sync
            && memo.page == page
            && memo.deletions == self.buffer_deletions
            && device_addr >= memo.begin
            && device_addr + u64::from(size) <= memo.end
            && (memo.sparse_compatible || !sparse_compatible)
        {
            return memo.buffer_id;
        }
        let buffer_id = self.page_table[page as usize];
        if buffer_id.is_valid() {
            let buffer = &self.slot_buffers[buffer_id];
            if buffer.is_in_bounds(device_addr, u64::from(size)) {
                if should_sync {
                    Self::synchronize_buffer_writes(runtime, buffer);
                }
                let sparse = buffer.is_sparse_compatible();
                if !sparse_compatible || sparse {
                    *memo = FindMemo {
                        page,
                        deletions: self.buffer_deletions,
                        begin: buffer.cpu_addr(),
                        end: buffer.cpu_addr() + buffer.size_bytes() as u64,
                        buffer_id,
                        sparse_compatible: sparse,
                    };
                    return buffer_id;
                }
            }
        }
        self.create_buffer(runtime, device_addr, size, sparse_compatible)
    }

    fn synchronize_buffer_writes(runtime: &mut Runtime<'_>, buffer: &Buffer) {
        let buffer_tick = buffer.get_write_tick();
        if !runtime.is_free(buffer_tick) {
            runtime.wait(buffer_tick);
        }
    }

    fn resolve_overlaps(&mut self, mut device_addr: DAddr, wanted_size: u32) -> OverlapResult {
        const STREAM_LEAP_THRESHOLD: i32 = 16;
        // A buffer this large that shares no more than a page with the wanted range is not joined.
        // Large buffers read from blocks laid end to end in a heap, a few new ones a second at
        // rising addresses, each share a page with the buffer before: one buffer would take them
        // all over and be copied whole for every block, past what a u32 size holds. Such a buffer
        // is deleted instead, after what the GPU wrote of it is downloaded, as when the collector
        // evicts one; what the game still reads of it is uploaded again from its memory.
        // A buffer made this frame is always joined. The callers resolve their ranges again after a
        // buffer is deleted, and two large ranges of one draw or copy that share a page would
        // otherwise delete each other's buffer in turn without end. This way a frame cuts only
        // buffers older than itself, and once those are gone it joins as before.
        const CHAIN_LIMIT: u64 = 128 << 20;
        const MIN_PAGE: DAddr = CACHING_PAGESIZE + DEVICE_PAGESIZE;
        const MAX_PAGE: DAddr = (PAGE_TABLE_SIZE as u64) << CACHING_PAGEBITS;
        let mut result = OverlapResult {
            ids: Vec::new(),
            cut: Vec::new(),
            begin: device_addr,
            end: device_addr + u64::from(wanted_size),
            has_stream_leap: false,
        };
        let wanted_begin = result.begin;
        let wanted_end = result.end;
        let mut stream_score = 0;
        if result.begin == 0 {
            return result;
        }
        while device_addr >> CACHING_PAGEBITS < result.end.div_ceil(CACHING_PAGESIZE) {
            let page = (device_addr >> CACHING_PAGEBITS) as usize;
            device_addr += CACHING_PAGESIZE;
            let overlap_id = self.page_table[page];
            if !overlap_id.is_valid() {
                continue;
            }
            let overlap = &mut self.slot_buffers[overlap_id];
            if overlap.is_picked() {
                continue;
            }
            let overlap_device_addr = overlap.cpu_addr();
            let overlap_size = overlap.size_bytes() as u64;
            let overlap_end = overlap_device_addr + overlap_size;
            if overlap_size >= CHAIN_LIMIT && !self.frame_created_buffers.contains(&overlap_id) {
                let shared_begin = overlap_device_addr.max(wanted_begin);
                let shared_end = overlap_end.min(wanted_end);
                if shared_end <= shared_begin + CACHING_PAGESIZE {
                    overlap.pick();
                    result.cut.push(overlap_id);
                    continue;
                }
            }
            result.ids.push(overlap_id);
            overlap.pick();
            let expands_left = overlap_device_addr < result.begin;
            if expands_left {
                result.begin = overlap_device_addr;
            }
            let expands_right = overlap_end > result.end;
            if expands_right {
                result.end = overlap_end;
            }
            stream_score += overlap.stream_score();
            if stream_score > STREAM_LEAP_THRESHOLD && !result.has_stream_leap {
                // When this memory region has been joined a bunch of times, we assume it's being
                // used as a stream buffer. Increase the size to skip constantly recreating buffers.
                const LEAP: DAddr = CACHING_PAGESIZE * 128;
                result.has_stream_leap = true;
                if expands_right {
                    // expand_begin. The walk goes on from its new address, a page further.
                    if LEAP > result.begin.wrapping_sub(MIN_PAGE) {
                        result.begin = MIN_PAGE;
                        device_addr = DEVICE_PAGESIZE + CACHING_PAGESIZE;
                    } else {
                        result.begin -= LEAP;
                        device_addr = result.begin;
                    }
                }
                if expands_left {
                    // expand_end
                    result.end =
                        if LEAP > MAX_PAGE - result.end { MAX_PAGE } else { result.end + LEAP };
                }
            }
        }
        result
    }

    fn join_overlap(
        &mut self,
        runtime: &mut Runtime<'_>,
        new_buffer_id: BufferId,
        overlap_id: BufferId,
        accumulate_stream_score: bool,
    ) {
        let (new_buffer, overlap) = self.slot_buffers.get_two_mut(new_buffer_id, overlap_id);
        if accumulate_stream_score {
            new_buffer.increase_stream_score(overlap.stream_score() + 1);
        }
        let copies = [BufferCopy {
            src_offset: 0,
            dst_offset: overlap.cpu_addr() - new_buffer.cpu_addr(),
            size: overlap.size_bytes(),
        }];
        new_buffer.mark_usage(runtime, copies[0].dst_offset, copies[0].size as u64);
        runtime.copy_buffer(new_buffer.handle(), overlap.handle(), &copies, true, false);
        self.delete_buffer(runtime, overlap_id, true);
    }

    fn create_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        device_addr: DAddr,
        wanted_size: u32,
        sparse_compatible: bool,
    ) -> BufferId {
        let device_addr_end = align_up(device_addr + u64::from(wanted_size), CACHING_PAGESIZE);
        let device_addr = align_down(device_addr, CACHING_PAGESIZE);
        let wanted_size = (device_addr_end - device_addr) as u32;
        let overlap = self.resolve_overlaps(device_addr, wanted_size);
        for cut_id in overlap.cut {
            self.download_buffer_memory(runtime, cut_id);
            self.delete_buffer(runtime, cut_id, false);
        }
        let size = (overlap.end - overlap.begin) as u32;
        let new_buffer = Buffer::new(runtime, overlap.begin, u64::from(size), sparse_compatible);
        let new_buffer_id = self.slot_buffers.insert(new_buffer);
        self.frame_created_buffers.push(new_buffer_id);
        self.next_buffer_creation_id += 1;
        let new_buffer = &mut self.slot_buffers[new_buffer_id];
        new_buffer.id = new_buffer_id;
        new_buffer.set_creation_id(self.next_buffer_creation_id);
        let size_bytes = new_buffer.size_bytes();
        runtime.clear_buffer(new_buffer.handle(), 0, size_bytes, 0);
        new_buffer.mark_usage(runtime, 0, size_bytes as u64);
        for overlap_id in overlap.ids {
            self.join_overlap(runtime, new_buffer_id, overlap_id, !overlap.has_stream_leap);
        }
        self.register(runtime, new_buffer_id);
        self.touch_buffer(new_buffer_id);
        new_buffer_id
    }

    fn register(&mut self, runtime: &Runtime<'_>, buffer_id: BufferId) {
        self.change_register(runtime, buffer_id, true);
    }

    fn unregister(&mut self, runtime: &Runtime<'_>, buffer_id: BufferId) {
        self.change_register(runtime, buffer_id, false);
    }

    fn change_register(&mut self, runtime: &Runtime<'_>, buffer_id: BufferId, insert: bool) {
        let buffer = &mut self.slot_buffers[buffer_id];
        let size = buffer.size_bytes() as u64;
        let allocated = align_up(size + runtime.get_buffer_allocation_tail(), 1024);
        if insert {
            self.buffer_bytes += allocated;
            self.total_used_memory = self.total_used_memory.wrapping_add(allocated);
            buffer.set_lru_id(self.lru_cache.insert(buffer_id, self.frame_tick));
            buffer.set_lru_tick(self.frame_tick);
        } else {
            self.buffer_bytes -= allocated;
            // It may have been the device's number since.
            self.total_used_memory = self.total_used_memory.wrapping_sub(allocated);
            self.lru_cache.free(buffer.get_lru_id());
        }
        let device_addr_begin = buffer.cpu_addr();
        let page_begin = (device_addr_begin / CACHING_PAGESIZE) as usize;
        let page_end = (device_addr_begin + size).div_ceil(CACHING_PAGESIZE) as usize;
        self.page_table[page_begin..page_end].fill(if insert {
            buffer_id
        } else {
            BufferId::default()
        });
    }

    #[cold]
    #[inline(never)]
    fn touch_buffer(&mut self, buffer_id: BufferId) {
        let buffer = &mut self.slot_buffers[buffer_id];
        if buffer_id != NULL_BUFFER_ID && buffer.get_lru_tick() != self.frame_tick {
            buffer.set_lru_tick(self.frame_tick);
            self.lru_cache.touch(buffer.get_lru_id(), self.frame_tick);
        }
    }

    /// `TouchBufferOnce(memo, buffer, buffer_id)`
    fn touch_buffer_once_in(&mut self, memo: &mut TouchMemo, buffer_id: BufferId) {
        // The collector goes by the frame of a buffer's last touch: one a frame is enough.
        let buffer = &mut self.slot_buffers[buffer_id];
        if buffer_id != NULL_BUFFER_ID && buffer.get_lru_tick() != self.frame_tick {
            buffer.set_lru_tick(self.frame_tick);
            *memo =
                TouchMemo { frame: self.frame_tick, buffer_id, deletions: self.buffer_deletions };
            self.lru_cache.touch(buffer.get_lru_id(), self.frame_tick);
        }
    }

    /// `TouchBufferOnce(memo, buffer_id)`
    #[inline(always)]
    fn touch_buffer_once(&mut self, memo: &mut TouchMemo, buffer_id: BufferId) {
        if memo.frame != self.frame_tick
            || memo.buffer_id != buffer_id
            || memo.deletions != self.buffer_deletions
        {
            *memo =
                TouchMemo { frame: self.frame_tick, buffer_id, deletions: self.buffer_deletions };
            self.touch_buffer(buffer_id);
        }
    }

    /// Uploads the CPU-modified bytes of [device_addr, +size) into `buffer` for `reader`, and the
    /// GPU-written list words owed there over their placeholders (Nx2ListIndirect). Whether nothing
    /// had to be uploaded.
    pub fn synchronize_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        buffer_id: BufferId,
        device_addr: DAddr,
        size: u32,
        reader: OwedReader,
        track_shader_read: bool,
    ) -> bool {
        if nx2_gpu::perf_counters::enabled() {
            nx2_gpu::perf_counters::DRAWS.sync_buf_calls.inc();
        }
        let uploaded_nothing =
            self.upload_modified_memory(runtime, buffer_id, device_addr, size, track_shader_read);
        if self.nx2_has_owed(runtime) {
            let offset = self.slot_buffers[buffer_id].offset(device_addr);
            // As ObtainIndirectBuffer: a later upload must not be reordered ahead of the copies, so
            // this marks the usage.
            self.patch_owed(runtime, buffer_id, device_addr, size, offset, reader);
        }
        uploaded_nothing
    }

    fn upload_modified_memory(
        &mut self,
        runtime: &mut Runtime<'_>,
        buffer_id: BufferId,
        device_addr: DAddr,
        size: u32,
        track_shader_read: bool,
    ) -> bool {
        // An upload over a clean word of the tracker (word_manager) finds and changes nothing: walk
        // only the dirty ones.
        let bytes = u64::from(size);
        let ext_cpu_serial = self.memory_tracker.external_cpu_dirty_serial();
        let tracked_serial = self.memory_tracker.tracked_write_serial();
        let cu_idx = ((device_addr >> 8).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize;
        let creation_id = self.slot_buffers[buffer_id].get_creation_id();
        let cu_memo = &mut self.clean_upload_memos[cu_idx];
        if cu_memo.size != 0
            && cu_memo.creation_id == creation_id
            && device_addr >= cu_memo.device_addr
            && device_addr + bytes <= cu_memo.device_addr + u64::from(cu_memo.size)
            && self.memory_tracker.clean_since(
                cu_memo.ext_cpu_serial,
                cu_memo.tracked_write_serial,
                device_addr,
                bytes,
            )
        {
            let exact = cu_memo.device_addr == device_addr && cu_memo.size == size;
            if exact {
                cu_memo.tracked_write_serial = tracked_serial;
            }
            if track_shader_read && !cu_memo.shader_read_marked {
                if exact {
                    cu_memo.shader_read_marked = true;
                }
                self.shader_read_pages.mark(device_addr, bytes);
            }
            return true;
        }
        if track_shader_read {
            self.shader_read_pages.mark(device_addr, bytes);
        }
        let mut upload_copies = std::mem::take(&mut self.upload_copies);
        upload_copies.clear();
        let mut total_size_bytes = 0;
        let mut largest_copy = 0;
        let buffer_start = self.slot_buffers[buffer_id].cpu_addr();
        let mut add_upload = |start: DAddr, end: DAddr| {
            if start == end {
                return;
            }
            let range_size = end - start;
            upload_copies.push(BufferCopy {
                src_offset: total_size_bytes,
                dst_offset: start - buffer_start,
                size: range_size as usize,
            });
            total_size_bytes += range_size;
            largest_copy = range_size.max(largest_copy);
        };
        let gpu_modified_ranges = &self.gpu_modified_ranges;
        let cleared_untracked = self.memory_tracker.for_each_dirty_upload_range(
            device_addr,
            bytes,
            |device_addr_out, range_size| {
                let mut upload_start = device_addr_out;
                if nx2::nx2_may_be_gpu_written(device_addr_out, range_size) {
                    gpu_modified_ranges.for_each_in_range(
                        device_addr_out,
                        range_size,
                        |gpu_start, gpu_end| {
                            add_upload(upload_start, gpu_start);
                            upload_start = gpu_end;
                        },
                    );
                }
                add_upload(upload_start, device_addr_out + range_size);
            },
        );
        // for_each_upload_range clears Untracked bits even when CPU bits are 0, which can unmask an
        // existing Type::GPU bit on the same 4 KiB page and switch a kept uniform off the stream.
        if cleared_untracked {
            let page_begin = align_down(device_addr, DEVICE_PAGESIZE);
            let page_end = align_up(device_addr + bytes, DEVICE_PAGESIZE);
            for stage in 0..STAGES {
                let mut clean = self.uniform_keep.clean[stage];
                let mut deferred = self.uniform_keep.deferred_clean[stage];
                for index in enabled_bits(clean | deferred) {
                    let (begin, kept_size) = self.uniform_keep.ranges[stage][index as usize];
                    let kept_size = u64::from(kept_size);
                    if page_begin < begin + kept_size
                        && begin < page_end
                        && self.memory_tracker.is_region_gpu_modified(begin, kept_size)
                    {
                        let bit = !(1u32 << index);
                        clean &= bit;
                        deferred &= bit;
                    }
                }
                let kept = clean | deferred;
                self.uniform_keep.clean[stage] = clean;
                self.uniform_keep.deferred_clean[stage] = deferred;
                self.uniform_keep.tracked_at_save[stage] &= kept;
                self.uniform_keep.verified_tracked[stage] &= kept;
            }
        }
        // The runtime's uploads carry their own barriers (or run in the upload command buffer,
        // which ends with one), so any_buffer_uploaded stays unset.
        if total_size_bytes != 0 {
            self.upload_memory(
                runtime,
                buffer_id,
                total_size_bytes,
                largest_copy,
                &mut upload_copies,
            );
        }
        self.upload_copies = upload_copies;
        if self.memory_tracker.external_cpu_dirty_serial() == ext_cpu_serial
            && self.memory_tracker.tracked_write_serial() == tracked_serial
        {
            self.clean_upload_memos[cu_idx] = CleanUploadMemo {
                ext_cpu_serial,
                tracked_write_serial: tracked_serial,
                creation_id,
                device_addr,
                size,
                shader_read_marked: track_shader_read,
            };
        }
        total_size_bytes == 0
    }

    /// `synchronize_buffer` for vertex buffer slots 0-31 and the index buffer (slot 32).
    fn synchronize_geometry_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        slot: u32,
        buffer_id: BufferId,
        device_addr: DAddr,
        size: u32,
    ) {
        // The deletion count keeps a freed and reused buffer id from passing for the scanned one.
        let sync = &self.geometry_syncs[slot as usize];
        if self.memory_tracker.is_synchronized(slot)
            && sync.buffer_id == buffer_id
            && sync.device_addr == device_addr
            && sync.size == size
            && sync.deletions == self.buffer_deletions
        {
            return;
        }
        self.synchronize_buffer(runtime, buffer_id, device_addr, size, OwedReader::Bind, true);
        self.geometry_syncs[slot as usize] =
            GeometrySync { buffer_id, device_addr, size, deletions: self.buffer_deletions };
        self.memory_tracker.watch_synchronized(slot, device_addr, u64::from(size));
    }

    fn upload_memory(
        &mut self,
        runtime: &mut Runtime<'_>,
        buffer_id: BufferId,
        total_size_bytes: u64,
        _largest_copy: u64,
        copies: &mut [BufferCopy],
    ) {
        self.mapped_upload_memory(runtime, buffer_id, total_size_bytes, copies);
    }

    fn mapped_upload_memory(
        &mut self,
        runtime: &mut Runtime<'_>,
        buffer_id: BufferId,
        total_size_bytes: u64,
        copies: &mut [BufferCopy],
    ) {
        let buffer = &mut self.slot_buffers[buffer_id];
        let cpu_addr = buffer.cpu_addr();
        if total_size_bytes >= 64 << 10 {
            let all_unbacked_zero = copies.iter().all(|copy| {
                copy.dst_offset & 3 == 0
                    && copy.size & 3 == 0
                    && copy.dst_offset <= u64::from(u32::MAX)
                    && self
                        .device_memory
                        .is_range_unbacked_zero(cpu_addr + copy.dst_offset, copy.size)
            });
            if all_unbacked_zero {
                for copy in copies {
                    runtime.clear_buffer(buffer.handle(), copy.dst_offset as u32, copy.size, 0);
                    buffer.mark_usage(runtime, copy.dst_offset, copy.size as u64);
                }
                return;
            }
        }
        let mut upload_staging = runtime.upload_staging_buffer(total_size_bytes as usize);
        let staging_offset = upload_staging.offset;
        let staging_pointer = upload_staging.mapped_span_mut();
        const PARALLEL_MIN_BYTES: usize = 512 << 10;
        const PARALLEL_CHUNK_BYTES: usize = 256 << 10;
        let device_memory = &*self.device_memory;
        for copy in copies.iter_mut() {
            let at = copy.src_offset as usize;
            let src_pointer = &mut staging_pointer[at..at + copy.size];
            let device_addr = cpu_addr + copy.dst_offset;
            if copy.size >= PARALLEL_MIN_BYTES {
                let num_chunks = copy.size.div_ceil(PARALLEL_CHUNK_BYTES);
                let next_chunk = AtomicUsize::new(0);
                let size = copy.size;
                let output = SharedOutput::new(src_pointer);
                let run = || {
                    loop {
                        let chunk = next_chunk.fetch_add(1, Ordering::Relaxed);
                        if chunk >= num_chunks {
                            return;
                        }
                        let offset = chunk * PARALLEL_CHUNK_BYTES;
                        let len = PARALLEL_CHUNK_BYTES.min(size - offset);
                        // SAFETY: each chunk is taken once, and `src_pointer` is borrowed until all threads are done.
                        let part = unsafe { output.slice(offset, len) };
                        if let Some(ptr) =
                            device_memory.get_direct_ptr(device_addr + offset as u64, len)
                        {
                            // SAFETY: `ptr` is valid for `len` contiguous bytes in guest RAM and
                            // `part` is disjoint mapped staging memory of `len` bytes.
                            unsafe { std::ptr::copy_nonoverlapping(ptr, part.as_mut_ptr(), len) };
                        } else {
                            device_memory.read_block_unsafe(device_addr + offset as u64, part);
                        }
                    }
                };
                run_with_helpers(|queued| queued + 1 < num_chunks, &run);
            } else if let Some(ptr) = device_memory.get_direct_ptr(device_addr, copy.size) {
                // SAFETY: `get_direct_ptr` verified `[device_addr .. device_addr + copy.size)` maps
                // to a contiguous slice of guest physical memory backed by `PhysicalMemory`, and
                // `src_pointer` is disjoint mapped staging memory of `copy.size` bytes.
                unsafe { std::ptr::copy_nonoverlapping(ptr, src_pointer.as_mut_ptr(), copy.size) };
            } else {
                device_memory.read_block_unsafe(device_addr, src_pointer);
            }
            // Apply the staging offset
            copy.src_offset += staging_offset;
        }
        let can_reorder = runtime.can_reorder_upload(buffer, copies);
        runtime.copy_buffer(buffer.handle(), upload_staging.buffer, copies, true, can_reorder);
    }

    pub fn inline_memory(
        &mut self,
        runtime: &mut Runtime<'_>,
        dest_address: DAddr,
        copy_size: usize,
        inlined_buffer: &[u8],
    ) -> bool {
        if !self.is_region_registered(dest_address, copy_size) {
            return false;
        }
        let aligned_start = align_down(dest_address, DEVICE_PAGESIZE);
        let aligned_end = align_up(dest_address + copy_size as u64, DEVICE_PAGESIZE);
        if !self.is_region_gpu_modified(aligned_start, (aligned_end - aligned_start) as usize) {
            return false;
        }

        self.note_uniform_write(dest_address, copy_size as u64);
        self.inline_memory_implementation(runtime, dest_address, copy_size, inlined_buffer);

        true
    }

    /// Uploads bytes the guest wrote to its memory into their buffer. `already_claimed`: they were
    /// taken out of the GPU-written ranges before (`claim_cpu_writes`).
    fn inline_memory_from_guest(
        &mut self,
        runtime: &mut Runtime<'_>,
        dest_address: DAddr,
        copy_size: usize,
        already_claimed: bool,
    ) {
        let bytes = copy_size as u64;
        self.memory_tracker.note_tracked_write(dest_address, bytes);
        if !already_claimed {
            self.clear_download(runtime, dest_address, bytes);
            self.gpu_modified_ranges.subtract(dest_address, bytes);
        }
        self.mark_vertex_buffers_stale(dest_address, bytes);

        let buffer_id = self.find_buffer(runtime, dest_address, copy_size as u32, false);
        let uploaded_nothing = self.synchronize_buffer(
            runtime,
            buffer_id,
            dest_address,
            copy_size as u32,
            OwedReader::Bind,
            false,
        );
        if !uploaded_nothing
            && (dest_address & DEVICE_PAGEMASK) + bytes <= DEVICE_PAGESIZE
            && !self.gpu_modified_ranges.intersects(dest_address, bytes)
        {
            return;
        }

        let mut upload_staging = runtime.upload_staging_buffer(copy_size);
        let dst = &mut upload_staging.mapped_span_mut()[..copy_size];
        if let Some(direct) = self.device_memory.get_direct_ptr(dest_address, copy_size) {
            // SAFETY: `direct` is valid for `copy_size` bytes in guest RAM and `dst` is
            // `copy_size` bytes in the upload staging buffer.
            unsafe { std::ptr::copy_nonoverlapping(direct, dst.as_mut_ptr(), copy_size) };
        } else {
            self.device_memory.read_block_unsafe(dest_address, dst);
        }
        self.copy_inline_memory(runtime, buffer_id, dest_address, copy_size, &upload_staging);
    }

    fn inline_memory_implementation(
        &mut self,
        runtime: &mut Runtime<'_>,
        dest_address: DAddr,
        copy_size: usize,
        inlined_buffer: &[u8],
    ) {
        let bytes = copy_size as u64;
        self.memory_tracker.note_tracked_write(dest_address, bytes);
        self.clear_download(runtime, dest_address, bytes);
        self.gpu_modified_ranges.subtract(dest_address, bytes);
        self.mark_vertex_buffers_stale(dest_address, bytes);

        let buffer_id = self.find_buffer(runtime, dest_address, copy_size as u32, false);
        self.synchronize_buffer(
            runtime,
            buffer_id,
            dest_address,
            copy_size as u32,
            OwedReader::Bind,
            false,
        );

        let mut upload_staging = runtime.upload_staging_buffer(copy_size);
        upload_staging.mapped_span_mut()[..copy_size].copy_from_slice(&inlined_buffer[..copy_size]);
        self.copy_inline_memory(runtime, buffer_id, dest_address, copy_size, &upload_staging);
    }

    fn copy_inline_memory(
        &mut self,
        runtime: &mut Runtime<'_>,
        buffer_id: BufferId,
        dest_address: DAddr,
        copy_size: usize,
        upload_staging: &StagingBufferRef,
    ) {
        let buffer = &mut self.slot_buffers[buffer_id];
        let copies = [BufferCopy {
            src_offset: upload_staging.offset,
            dst_offset: u64::from(buffer.offset(dest_address)),
            size: copy_size,
        }];
        let can_reorder = runtime.can_reorder_upload(buffer, &copies);
        runtime.copy_buffer(buffer.handle(), upload_staging.buffer, &copies, true, can_reorder);
    }

    fn download_buffer_memory(&mut self, runtime: &mut Runtime<'_>, buffer_id: BufferId) {
        let buffer = &self.slot_buffers[buffer_id];
        let (cpu_addr, size) = (buffer.cpu_addr(), buffer.size_bytes() as u64);
        self.download_buffer_memory_range(runtime, buffer_id, cpu_addr, size);
    }

    /// Downloads the GPU-written data of several buffers with one wait for the GPU.
    fn download_buffers_memory(&mut self, runtime: &mut Runtime<'_>, buffer_ids: &[BufferId]) {
        let mut downloads = Vec::new();
        let mut total_size_bytes = 0;
        for &buffer_id in buffer_ids {
            let buffer = &self.slot_buffers[buffer_id];
            let (buffer_addr, size) = (buffer.cpu_addr(), buffer.size_bytes() as u64);
            for (start, end) in self.take_download_ranges(buffer_addr, size) {
                let copy = BufferCopy {
                    src_offset: start - buffer_addr,
                    dst_offset: total_size_bytes,
                    size: (end - start) as usize,
                };
                downloads.push(Download { buffer_id, copy });
                total_size_bytes += align_up(end - start, 64);
            }
        }
        if total_size_bytes == 0 {
            return;
        }
        let download_staging = runtime.download_staging_buffer(total_size_bytes as usize, false);
        for Download { buffer_id, copy } in &mut downloads {
            copy.dst_offset += download_staging.offset;
            let buffer = &mut self.slot_buffers[*buffer_id];
            buffer.mark_usage(runtime, copy.src_offset, copy.size as u64);
            runtime.copy_buffer(download_staging.buffer, buffer.handle(), &[*copy], true, false);
        }
        runtime.finish();
        self.land_downloads(Some(&download_staging), &downloads, &[]);
    }

    fn download_buffer_memory_range(
        &mut self,
        runtime: &mut Runtime<'_>,
        buffer_id: BufferId,
        device_addr: DAddr,
        size: u64,
    ) {
        let buffer_addr = self.slot_buffers[buffer_id].cpu_addr();
        let mut downloads = Vec::new();
        let mut total_size_bytes = 0;
        for (start, end) in self.take_download_ranges(device_addr, size) {
            let copy = BufferCopy {
                src_offset: start - buffer_addr,
                dst_offset: total_size_bytes,
                size: (end - start) as usize,
            };
            downloads.push(Download { buffer_id, copy });
            // Align up to avoid cache conflicts
            total_size_bytes += align_up(end - start, 64);
        }
        if total_size_bytes == 0 {
            return;
        }
        // Guest memory is written once the host GPU ran the copies: the CPU writes collected
        // meanwhile keep their bytes too.
        if !self.slot_buffers[buffer_id].mapped().is_empty() {
            runtime.finish_for_host_read();
            self.land_downloads(None, &[], &downloads);
            return;
        }
        let download_staging = runtime.download_staging_buffer(total_size_bytes as usize, false);
        self.record_downloads(runtime, &download_staging, &mut downloads);
        runtime.finish();
        self.land_downloads(Some(&download_staging), &downloads, &[]);
    }

    fn delete_buffer(&mut self, runtime: &mut Runtime<'_>, buffer_id: BufferId, do_not_mark: bool) {
        self.buffer_deletions += 1;
        self.last_graphics_ssbo_pipeline = None;
        let buffer = &self.slot_buffers[buffer_id];
        if !self.query_watched_buffers.is_empty()
            && self.query_watched_buffers.contains(&buffer.handle())
        {
            self.query_watched_buffer_deleted = true;
        }
        let (cpu_addr, size) = (buffer.cpu_addr(), buffer.size_bytes() as u64);
        self.read_trapped_ranges.subtract(cpu_addr, size);
        self.cpu_read_ranges.subtract(cpu_addr, size);
        // Every channel keeps its own bindings, and a resolved uniform buffer id survives across
        // its draws. A channel left out would address whatever buffer reuses the slot next at the
        // old offset.
        let channel_ids: Vec<usize> = self.channel_map.values().copied().collect();
        for channel_id in channel_ids {
            self.scrub_channel(channel_id, buffer_id);
        }

        // Adapted from the pre-refresh branch: merged buffers invalidate segment references too.
        invalidate_multi_range_segments(&mut self.graphics_segments, buffer_id);
        invalidate_multi_range_segments(&mut self.compute_segments, buffer_id);

        // Mark the whole buffer as CPU written to stop tracking CPU writes
        if !do_not_mark {
            self.memory_tracker.mark_region_as_cpu_modified(cpu_addr, size);
        }

        self.unregister(runtime, buffer_id);
        if buffer_id == self.inline_buffer_id {
            self.inline_buffer_id = NULL_BUFFER_ID;
        }

        // Its id is another buffer's next, and only a cached buffer's usage is asked for.
        runtime.unlink_usage_tracked(buffer_id);
        let buffer = self.slot_buffers.take(buffer_id);
        if let Some(buffer) = runtime.retire_buffer_if_sparse_source(buffer) {
            self.delayed_destruction_ring.push(buffer);
        }
    }

    /// Takes a deleted buffer out of a channel's bindings. The dirty flags are the engine's, which
    /// the cache has no reference to: they wait in the channel (`apply_deleted_flags`).
    fn scrub_channel(&mut self, channel_id: usize, buffer_id: BufferId) {
        let is_current = channel_id == self.current_channel_id;
        let channel = &mut self.channel_storage[channel_id];
        let scalar_replace = |binding: &mut Binding| {
            if binding.buffer_id == buffer_id {
                binding.buffer_id = BufferId::default();
            }
        };
        if channel.index_buffer.buffer_id == buffer_id {
            channel.index_buffer.buffer_id = BufferId::default();
            channel.deleted_index_buffer = true;
        }
        let mut stale_slots = Vec::new();
        for (index, binding) in channel.vertex_buffers.iter_mut().enumerate() {
            if binding.buffer_id != buffer_id {
                continue;
            }
            binding.buffer_id = BufferId::default();
            channel.deleted_vertex_buffers |= 1 << index;
            stale_slots.push((index as u32, *binding));
        }
        channel.uniform_buffers.as_flattened_mut().iter_mut().for_each(scalar_replace);
        channel.unresolved_uniform_buffers = [!0; STAGES];
        channel.storage_buffers.as_flattened_mut().iter_mut().for_each(scalar_replace);
        for binding in channel.texture_buffers.as_flattened_mut() {
            scalar_replace(&mut binding.binding);
        }
        channel.transform_feedback_buffers.iter_mut().for_each(scalar_replace);
        scalar_replace(&mut channel.count_buffer_binding);
        scalar_replace(&mut channel.indirect_buffer_binding);
        channel.compute_uniform_buffers.iter_mut().for_each(scalar_replace);
        channel.compute_storage_buffers.iter_mut().for_each(scalar_replace);
        for binding in &mut channel.compute_texture_buffers {
            scalar_replace(&mut binding.binding);
        }
        channel.has_deleted_buffers = true;
        if is_current {
            for (index, binding) in stale_slots {
                self.update_vertex_buffer_slot(index, binding);
            }
        }
    }

    /// Sets the dirty flags of the bindings whose buffers were deleted since the last call, in the
    /// engine of the current channel. `delete_buffer` does so itself in the C++. The functions here
    /// that read these flags call it first; the rasterizer does before it reads them.
    pub fn apply_deleted_flags(&mut self, maxwell3d: &mut Maxwell3D) {
        let channel_state = &mut channel!(self);
        if std::mem::take(&mut channel_state.deleted_index_buffer) {
            maxwell3d.dirty.flags.set(INDEX_BUFFER as usize);
        }
        let vertex_buffers = std::mem::take(&mut channel_state.deleted_vertex_buffers);
        if vertex_buffers != 0 {
            const {
                assert!(dirty_flags::VertexBuffer0 == 16 && dirty_flags::VertexBuffer31 == 47);
            }
            maxwell3d.dirty.flags.set(VERTEX_BUFFERS as usize);
            maxwell3d.dirty.flags.words_mut()[0] |= u64::from(vertex_buffers) << 16;
        }
    }
}

/// Bindings from what the guest gives.
impl BufferCache {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    fn storage_buffer_binding(
        &mut self,
        runtime: &Runtime<'_>,
        gpu_memory: &MemoryManager,
        ssbo_addr: GPUVAddr,
        cbuf_index: u32,
        is_written: bool,
        native_pointer: bool,
        table_pointer: bool,
        compute: bool,
        sized: bool,
        resolved_addr: Option<u64>,
        resolved_size: Option<u64>,
    ) -> Binding {
        let reads_size_word =
            !(table_pointer && !is_written) && (!native_pointer || sized || compute);
        let map_serial = gpu_memory.remap_serial();
        // The caller may already have read the pointer (and size) word from a root table.
        let gpu_addr =
            resolved_addr.unwrap_or_else(|| self.read_u64_fast(gpu_memory, ssbo_addr, map_serial));
        if gpu_addr == 0 {
            return NULL_BINDING;
        }
        let next_qword = if !reads_size_word {
            0
        } else if resolved_addr.is_some() {
            resolved_size.unwrap_or(0)
        } else {
            self.read_u64_fast(gpu_memory, ssbo_addr + 8, map_serial)
        };
        let alignment = runtime.get_storage_buffer_alignment();
        let flags = u32::from(is_written)
            | u32::from(native_pointer) << 1
            | u32::from(table_pointer) << 2
            | u32::from(compute) << 3
            | u32::from(sized) << 4;
        let owner = gpu_memory.get_id() + 1;
        let set_idx = ((gpu_addr ^ next_qword ^ u64::from(flags))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            >> 55) as usize;
        let set = &mut self.binding_cache[set_idx];
        for way in 0..BINDING_CACHE_WAYS {
            let cached = &set[way];
            if cached.owner == owner
                && cached.gpu_addr == gpu_addr
                && cached.next_qword == next_qword
                && cached.serial == map_serial
                && cached.alignment == alignment
                && cached.flags == flags
            {
                let binding = cached.binding;
                if way != 0 {
                    set.swap(0, way);
                }
                return binding;
            }
        }
        let binding = Self::make_storage_buffer_binding(
            runtime,
            gpu_memory,
            gpu_addr,
            next_qword,
            alignment,
            cbuf_index,
            is_written,
            native_pointer,
            table_pointer,
            compute,
            sized,
        );
        let set = &mut self.binding_cache[set_idx];
        set.rotate_right(1);
        set[0] = CachedBinding {
            owner,
            gpu_addr,
            next_qword,
            serial: map_serial,
            alignment,
            flags,
            binding,
        };
        binding
    }

    /// The part of `StorageBufferBinding` behind its cache.
    #[allow(clippy::too_many_arguments)]
    fn make_storage_buffer_binding(
        runtime: &Runtime<'_>,
        gpu_memory: &MemoryManager,
        gpu_addr: GPUVAddr,
        next_qword: u64,
        alignment: u32,
        cbuf_index: u32,
        is_written: bool,
        native_pointer: bool,
        table_pointer: bool,
        compute: bool,
        sized: bool,
    ) -> Binding {
        const BARE_LIMIT: u32 = 8 << 20;
        let reach = runtime.get_max_storage_buffer_range().min(1 << 30);
        let limit = (reach - reach.min(64 << 10)) as u32;
        let packed_size = next_qword as u32;
        let layout_cap = if table_pointer && !is_written {
            limit
        } else if next_qword >> 32 == 0 && packed_size != 0 {
            packed_size.max(BARE_LIMIT)
        } else {
            BARE_LIMIT
        };
        let memory_layout_size = gpu_memory
            .get_memory_layout_size_capped(gpu_addr, layout_cap as usize)
            .min(u32::MAX as usize) as u32;
        let next_qword_is_size =
            next_qword >> 32 == 0 && packed_size != 0 && packed_size <= memory_layout_size;
        let mut size = if table_pointer && !is_written {
            // A pointer read from a table in memory is the base of an object pool, read anywhere in
            // it: bound to the end of its mapping, as far as a storage buffer may reach (at most
            // 1 GiB). Written pools keep a cap: a write marks the whole binding GPU-modified.
            memory_layout_size.min(limit)
        } else if native_pointer {
            // A native compute program's pointer is bare: the word after it is another parameter (a
            // dimension, stride or texture handle), not an NVN buffer size.
            let bare = memory_layout_size.min(BARE_LIMIT);
            // A declared size only extends the binding: a smaller one keeps the bare range, as the
            // word after a bare pointer is not always a size. A compute binding takes a larger size
            // word: programs read and write past 8 MiB inside it. Binding to the end of the mapping
            // instead could span a whole heap and back it with a buffer.
            if (sized || compute) && next_qword_is_size && packed_size > bare {
                packed_size.min(limit)
            } else {
                bare
            }
        } else if next_qword_is_size {
            packed_size
        } else {
            memory_layout_size.min(BARE_LIMIT)
        };
        if (native_pointer || table_pointer) && size != 0 {
            // Stop where the mapping or its device range does: the binding is one device range, and
            // a written one isn't split into separate ranges without sparse sources.
            size = gpu_memory.max_continuous_range(gpu_addr, size as usize) as u32;
        }

        // Alignment only applies to the offset of the buffer
        let aligned_gpu_addr = align_down(gpu_addr, u64::from(alignment));
        let aligned_size = (gpu_addr - aligned_gpu_addr) as u32 + size;

        let aligned_device_addr = gpu_memory.gpu_to_cpu_address(aligned_gpu_addr);
        let Some(aligned_device_addr) = aligned_device_addr.filter(|_| size != 0) else {
            return NULL_BINDING;
        };
        let same_page = gpu_addr / DEVICE_PAGESIZE == aligned_gpu_addr / DEVICE_PAGESIZE;
        let device_addr = if same_page {
            aligned_device_addr + (gpu_addr - aligned_gpu_addr)
        } else {
            let Some(addr) = gpu_memory.gpu_to_cpu_address(gpu_addr) else {
                eprintln!("Unaligned storage buffer address not found for cbuf index {cbuf_index}");
                return NULL_BINDING;
            };
            addr
        };
        // The end address used for size calculation does not need to be aligned
        let cpu_end = align_up(device_addr + u64::from(size), DEVICE_PAGESIZE);

        let binding_size = if is_written {
            aligned_size
        } else {
            cpu_end.wrapping_sub(aligned_device_addr) as u32
        };
        // native_pointer/table_pointer already clamped `size` via max_continuous_range; for other
        // bindings (e.g. bindless cbufs), check the thread-local run TLB once on BINDING_CACHE miss
        // so `update_storage_buffers` skips `resolve_multi_range_storage` on every draw.
        let known_single_range = ((native_pointer || table_pointer) && same_page)
            || gpu_memory.is_continuous_range(aligned_gpu_addr, binding_size as usize);
        Binding {
            device_addr: aligned_device_addr,
            gpu_addr: aligned_gpu_addr,
            size: binding_size,
            known_single_range,
            ..Binding::default()
        }
    }

    #[must_use]
    fn get_texture_buffer_binding(
        &self,
        gpu_memory: &MemoryManager,
        gpu_addr: GPUVAddr,
        size: u32,
        format: PixelFormat,
    ) -> TextureBufferBinding {
        match gpu_memory.gpu_to_cpu_address(gpu_addr) {
            Some(device_addr) if size != 0 => TextureBufferBinding {
                binding: Binding { device_addr, size, ..Binding::default() },
                format,
            },
            _ => TextureBufferBinding { binding: NULL_BINDING, format: PixelFormat::Invalid },
        }
    }

    #[must_use]
    fn has_fast_uniform_buffer_bound(&self, stage: usize, binding_index: u32) -> bool {
        (channel!(self).fast_bound_uniform_buffers[stage] >> binding_index) & 1 != 0
    }

    #[must_use]
    pub fn get_draw_indirect_count(&self) -> (&Buffer, u32) {
        self.buffer_and_offset(&channel!(self).count_buffer_binding)
    }

    #[must_use]
    pub fn get_draw_indirect_buffer(&self) -> (&Buffer, u32) {
        self.buffer_and_offset(&channel!(self).indirect_buffer_binding)
    }

    fn buffer_and_offset(&self, binding: &Binding) -> (&Buffer, u32) {
        let buffer = &self.slot_buffers[binding.buffer_id];
        (buffer, buffer.offset(binding.device_addr))
    }
}
