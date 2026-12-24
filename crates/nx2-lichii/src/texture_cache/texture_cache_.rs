//! `video_core/texture_cache/texture_cache.h` of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! What is there for single titles in C++ is left out (texture_cache.h:63-102 and 184-196, and what asks for it): the GOB
//! order of textures with a load/store hint in those games. So are the statistics, traces and overrides by environment
//! variables, and `PublishComputeCollisionImage`.
//!
//! An image of the cache is passed by its id. Where C++ goes over the images of a region with a function, the ids are
//! collected first (`images_in_region`), as the function needs the cache. C++ exceptions for host memory that runs out have
//! no counterpart: an allocation that fails ends the program.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use ash::vk;

use crate::buffer_cache::device_memory_manager::{DeviceTracker, MaxwellDeviceMemoryManager};
use crate::buffer_cache::nx2_async_readback::{DownloadLanding, RasterizerDownloadArea, Source};
use crate::buffer_cache::nx2_fast_draw;
use crate::cache_types::{CacheType, DAddr, DEVICE_PAGESIZE, GPUVAddr};
use crate::common::alignment::u64::{align_down, align_up};
use crate::common::scratch_buffer::ScratchBuffer;
use crate::common::settings::{
    self, AstcDecodeMode, GpuUnswizzle, GpuUnswizzleChunk, GpuUnswizzleSize,
};
use crate::common::slot_vector::SlotVector;
use crate::common::thread_worker::ThreadWorker;
use crate::compatible_formats::{is_copy_compatible, is_view_compatible};
use crate::dirty_flags as dirty;
use crate::fermi_2d;
use crate::maxwell_3d::{KeplerCompute, Maxwell3D, RtControlMap, SamplerBinding, window_origin};
use crate::maxwell_dma as dma;
use crate::memory_manager::MemoryManager;
use crate::page_filter::PageFilter;
use crate::renderer_vulkan::vk_staging_buffer_pool::StagingBufferRef;
use crate::renderer_vulkan::vk_texture_cache::{
    BufferType, Framebuffer, Image, ImageAlloc, ImageView, Runtime, Sampler,
};
use crate::shader_environment::cityhash::city_hash64;
use crate::surface::{
    self, PixelFormat, SurfaceType, bytes_per_block, get_format_type, is_pixel_format_astc,
    is_pixel_format_bcn, is_pixel_format_integer, is_pixel_format_srgb,
    pixel_format_from_depth_format, pixel_format_from_render_target_format,
};
use crate::texture_cache::attachmentless_render_area::{
    AttachmentlessState, GuestScissor, attachmentless_render_area, next_attachmentless_size,
};
use crate::texture_cache::clear_targets::{
    CLEAR_ANY_SLOT, CLEAR_DEPTH_SLOT, clear_covers_target, clear_writes_first_layer,
    clear_writes_target,
};
use crate::texture_cache::descriptor_table::DescriptorTable;
use crate::texture_cache::dirty_layers::{
    TakenDirtyLayers, dirty_layer_list, merge_dirty_layers, upload_compact_layers,
};
use crate::texture_cache::eviction_age::{eviction_age, retention_budget};
use crate::texture_cache::host_memory_limit::host_critical_memory;
use crate::texture_cache::host_mip_limits::host_mip_level_count;
use crate::texture_cache::image_base::{
    ImageBase, ImageFlagBits, ImageMapView, NullImageParams, SAMPLING_CHANGE_SERIAL,
    add_image_alias, holds_storage_writes, layers_by_offset, note_sampling_change,
    note_storage_write, set_modification_tick, uploads_admitted_layers,
};
use crate::texture_cache::image_info::{ImageInfo, texture_view_header};
use crate::texture_cache::image_view_base::{ImageViewBase, ImageViewFlagBits};
use crate::texture_cache::image_view_info::ImageViewInfo;
use crate::texture_cache::pending_download::{
    RetiredImage, deduplicate_pending_image_downloads, retain_pending_image_downloads,
};
use crate::texture_cache::render_targets::RenderTargets;
use crate::texture_cache::sampled_views::{prepares_image, sampling_changes_image};
use crate::texture_cache::samples_helper::{num_samples, samples_log2};
use crate::texture_cache::texture_cache_base::*;
use crate::texture_cache::types::*;
use crate::texture_cache::util::*;
use crate::texture_cache::writeback_ranges::{
    self, TickedRange, TickedRanges, append_landed, append_newer_landed, cap_page_records,
    keep_newer_bytes, merge_ranges, note_tick,
};
use crate::texture_cache::writeback_switches::{any_writeback_on, upload_stale, writeback_default};
use crate::textures::texture::{
    TICEntry, TSCEntry, TextureFilter, TextureMipmapFilter, texture_header_index, texture_pair,
};
use crate::vulkan_common::vulkan_wrapper::{log_error, log_warning};

/// What the write-backs read of an image, copied out of it: C++ passes them a reference to an image of the cache that they
/// change.
#[derive(Clone, Copy)]
pub(super) struct WrittenImage {
    pub info: ImageInfo,
    pub flags: ImageFlagBits,
    pub gpu_addr: GPUVAddr,
    pub cpu_addr: DAddr,
    pub cpu_addr_end: DAddr,
    pub guest_size_bytes: u64,
    pub address_space: usize,
    pub modification_tick: u64,
    pub load_tick: u64,
}

impl WrittenImage {
    fn new(image: &ImageBase) -> Self {
        Self {
            info: image.info,
            flags: image.flags,
            gpu_addr: image.gpu_addr,
            cpu_addr: image.cpu_addr,
            cpu_addr_end: image.cpu_addr_end,
            guest_size_bytes: image.guest_size_bytes,
            address_space: image.address_space,
            modification_tick: image.modification_tick,
            load_tick: image.load_tick,
        }
    }

    /// `HasGuestRange`
    fn has_guest_range(&self) -> bool {
        (self.flags & ImageFlagBits::Sparse).none() && self.cpu_addr < !(1 << 40)
    }

    // Sparse and disjoint images land in pieces, not just [cpu_addr, cpu_addr_end).
    fn landing(&self) -> (DAddr, DAddr) {
        if (self.flags & (ImageFlagBits::Sparse | ImageFlagBits::NonContiguous)).any() {
            return (0, !0);
        }
        (self.cpu_addr, self.cpu_addr_end)
    }
}

/// `LandingFor`
fn landing_for(image: &ImageBase) -> (DAddr, DAddr) {
    WrittenImage::new(image).landing()
}

/// Whether `image` still holds GPU-written native-order contents (not replaced by guest writes or
/// remapped). Retained across GPU writebacks, which keep the bytes in the native GOB order, and
/// across partial tile/layer writes where untouched subregions still hold GPU-written native bytes.
fn has_native_gpu_written_layout(image: &ImageBase) -> bool {
    if !image.info.native_tiling
        || !image.gpu_written
        || (image.flags & (ImageFlagBits::Remapped | ImageFlagBits::GuestReplacedContents)).any()
    {
        return false;
    }
    if (image.flags & ImageFlagBits::CpuModified).none() {
        return true;
    }
    !image.dirty_ranges.is_empty() || !image.dirty_layers.is_empty()
}

/// Whether `image` holds GPU-written native-order contents covering every byte of
/// `[range_addr, range_addr + range_size)`, excluding layers or byte ranges already replaced by
/// guest CPU writes.
fn has_native_gpu_written_layout_at(image: &ImageBase, range_addr: DAddr, range_size: u64) -> bool {
    if range_size == 0
        || !has_native_gpu_written_layout(image)
        || (image.flags & (ImageFlagBits::Sparse | ImageFlagBits::NonContiguous)).any()
        || image.cpu_addr > range_addr
        || range_size > image.cpu_addr_end.wrapping_sub(range_addr)
    {
        return false;
    }
    let cpu_modified = (image.flags & ImageFlagBits::CpuModified).any();
    if !cpu_modified && image.cpu_replaced_layers.is_empty() && image.cpu_replaced_ranges.is_empty()
    {
        return true;
    }
    let rel_begin = range_addr - image.cpu_addr;
    let rel_end = rel_begin + range_size;
    let layer_bitmap_overlaps = |bitmap: &[u64]| {
        if bitmap.is_empty() {
            return false;
        }
        let stride = image.info.layer_stride;
        let layers = image.info.resources.layers as u32;
        if stride == 0 || layers == 0 {
            return true;
        }
        let first = (rel_begin / u64::from(stride)) as u32;
        let last = (((rel_end - 1) / u64::from(stride)) as u32).min(layers - 1);
        (first..=last).any(|layer| {
            bitmap.get(layer as usize / 64).is_some_and(|word| word & (1 << (layer % 64)) != 0)
        })
    };
    let ranges_overlap = |ranges: &[(u64, u64)]| {
        ranges.iter().any(|&(off, len)| {
            let clamped_off = off.min(image.guest_size_bytes);
            let clamped_end = clamped_off + len.min(image.guest_size_bytes - clamped_off);
            clamped_end > clamped_off && clamped_off < rel_end && clamped_end > rel_begin
        })
    };
    if layer_bitmap_overlaps(&image.cpu_replaced_layers)
        || ranges_overlap(&image.cpu_replaced_ranges)
    {
        return false;
    }
    if cpu_modified
        && (layer_bitmap_overlaps(&image.dirty_layers) || ranges_overlap(&image.dirty_ranges))
    {
        return false;
    }
    true
}

/// Whether the guest range an image occupies covers all of another one, so a write to it replaces
/// every byte instead of only part.
const fn covers_guest_range(
    image_addr: DAddr,
    image_end: DAddr,
    range_addr: DAddr,
    range_size: u64,
) -> bool {
    image_addr <= range_addr && image_end >= range_addr.wrapping_add(range_size)
}

/// GPU-written images that overlap others without fitting them (BadOverlap) were dropped
/// without a download, their pages marked stale. The Duskbloods renders its characters'
/// small detail maps that way, into regions other images sample: once the sampling image
/// was made again, the outfit, blade or enemy drew zeros (black) or, before the image
/// loaded stale pages, leftover host memory (rainbow noise). Download them, all with one
/// wait, oldest modification first so the newest data wins where they overlap.
struct OverlapDownload {
    tick: u64,
    gpu_addr: GPUVAddr,
    cpu_addr: DAddr,
    size: u64,
    info: ImageInfo,
    copies: Vec<BufferImageCopy>,
    map: StagingBufferRef,
    keep: KeepRanges,
    keep_ticks: TickedRanges,
    address_space: usize,
}

impl writeback_ranges::Download for OverlapDownload {
    fn cpu_addr(&self) -> DAddr {
        self.cpu_addr
    }
    fn size(&self) -> u64 {
        self.size
    }
    fn tick(&self) -> u64 {
        self.tick
    }
    fn keep(&mut self) -> (&mut Vec<(DAddr, DAddr)>, &mut TickedRanges) {
        (&mut self.keep, &mut self.keep_ticks)
    }
}

struct PendingWriteBack {
    image_id: ImageId,
    copies: Vec<BufferImageCopy>,
    map: StagingBufferRef,
}

const MAX_WRITE_BACK_BATCH_BYTES: usize = 64 << 20;

/// The local variables of `RunGarbageCollector` that its lambdas capture, and those lambdas.
struct GarbageCollector {
    out_of_memory: bool,
    at_critical: bool,
    high_priority_mode: bool,
    aggressive_mode: bool,
    evict_old_costly: bool,
    evict_bad_overlaps: bool,
    mode_age: u64,
    ticks_to_destroy: u64,
    num_iterations: usize,
    /// Memory the images queued for a write-back give back when they go (after their write-back), so
    /// the pass's modes see it already.
    pending_freed_bytes: u64,
    overlap_downloads: Vec<OverlapDownload>,
    download_overlaps: bool,
    /// The collector does not wait for its
    /// write-backs (each wait was 5-10 ms, several a second in combat); they reach guest memory
    /// when the GPU is done with them.
    async_downloads: bool,
    keep: KeepRanges,
    keep_ticks: TickedRanges,
    /// Images the GPU wrote are downloaded before the collector drops them. Each used to wait for the
    /// GPU on its own (Finish per image), so a pass with dozens of them drained the GPU dozens of
    /// times. A pass now records the copies, waits once and writes them back in the order they were
    /// queued (the order the writes used to land in), as DownloadMemory does. Such an image stays
    /// registered and tracked until its data is written back, and only then goes: a guest write to
    /// its pages in between waits on the cache's lock and lands after the write-back, as it did when
    /// each image was written back on its own. A batch is capped so the staging memory held at once
    /// stays bounded; its staging buffers are reserved (deferred) until their swizzle has read them.
    pending_write_backs: Vec<PendingWriteBack>,
    pending_write_back_bytes: usize,
}

impl GarbageCollector {
    fn new(out_of_memory: bool, at_critical: bool) -> Self {
        let download_overlaps = writeback_default();
        Self {
            out_of_memory,
            at_critical,
            high_priority_mode: false,
            aggressive_mode: false,
            evict_old_costly: false,
            evict_bad_overlaps: false,
            mode_age: 0,
            ticks_to_destroy: 0,
            num_iterations: 0,
            pending_freed_bytes: 0,
            overlap_downloads: Vec::new(),
            download_overlaps,
            async_downloads: download_overlaps && TextureCache::async_overlap_downloads_enabled(),
            keep: KeepRanges::new(),
            keep_ticks: TickedRanges::new(),
            pending_write_backs: Vec::new(),
            pending_write_back_bytes: 0,
        }
    }

    fn used_memory(&self, cache: &TextureCache) -> u64 {
        cache.total_used_memory.saturating_sub(self.pending_freed_bytes)
    }

    fn configure(&mut self, cache: &TextureCache, allow_aggressive: bool) {
        let used_memory = self.used_memory(cache);
        self.high_priority_mode =
            self.out_of_memory || self.at_critical || used_memory >= cache.expected_memory;
        self.aggressive_mode = allow_aggressive
            && (self.out_of_memory || self.at_critical || used_memory >= cache.critical_memory);
        self.mode_age = if self.aggressive_mode {
            10
        } else if self.high_priority_mode {
            25
        } else {
            50
        };
        self.ticks_to_destroy = eviction_age(
            self.mode_age,
            0,
            cache.total_used_memory,
            cache.retention_limit,
            self.out_of_memory,
        );
        self.num_iterations = if self.aggressive_mode {
            40
        } else if self.high_priority_mode {
            20
        } else {
            10
        };
    }

    /// Whether the image may go, and whether it is to be downloaded first.
    fn can_evict(&self, cache: &TextureCache, runtime: &Runtime<'_>, image_id: ImageId) -> Option<bool> {
        let image = &cache.slot_images[image_id];
        if (image.flags & ImageFlagBits::IsDecoding).any()
            || (self.evict_bad_overlaps && (image.flags & ImageFlagBits::BadOverlap).none())
        {
            return None;
        }
        let must_download = TextureCache::is_downloadable(runtime, image)
            && (image.flags & ImageFlagBits::BadOverlap).none();
        if (!self.aggressive_mode
            && !self.evict_old_costly
            && (image.flags & ImageFlagBits::CostlyLoad).any())
            || (!self.high_priority_mode && must_download)
        {
            return None;
        }
        Some(must_download)
    }

    fn is_pending(&self, image_id: ImageId) -> bool {
        self.pending_write_backs.iter().any(|entry| entry.image_id == image_id)
    }

    fn overlaps_pending(&self, cache: &TextureCache, image_id: ImageId) -> bool {
        let (begin, end) = landing_for(&cache.slot_images[image_id]);
        self.pending_write_backs.iter().any(|entry| {
            let (pending_begin, pending_end) = landing_for(&cache.slot_images[entry.image_id]);
            pending_begin < end && begin < pending_end
        })
    }

    /// `download_queued`: an overlap write-back still reads the image on the GPU.
    fn remove_image(
        cache: &mut TextureCache,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
        image_id: ImageId,
        download_queued: bool,
    ) {
        if (cache.slot_images[image_id].flags & ImageFlagBits::Tracked).any() {
            cache.untrack_image(image_id);
        }
        let image = &cache.slot_images[image_id];
        let block = image.memory_block();
        if block.block != 0 {
            if let Some(bytes) = cache.block_image_bytes.get_mut(&block.block) {
                *bytes = bytes.saturating_sub(block.size);
            }
        }
        if (image.flags & ImageFlagBits::CostlyLoad).any() {
            cache.gc_costly_deletes += 1;
        } else {
            cache.gc_deletes += 1;
        }
        cache.unregister_image(image_id);
        let immediate_delete =
            !download_queued && cache.slot_images[image_id].scale_tick > cache.frame_tick + 5;
        cache.delete_image(runtime, maxwell3d, image_id, immediate_delete);
    }

    fn flush_write_backs(
        &mut self,
        cache: &mut TextureCache,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
    ) {
        if self.pending_write_backs.is_empty() {
            return;
        }
        runtime.finish();
        // A guest CPU write into memory the buffer cache holds GPU-written bytes of is stored at
        // once and reaches this cache only later (OnCacheInvalidations, which waits for this
        // lock). So each image is written back inside a DownloadLanding over its device range:
        // writes there collected from then on store their bytes once it has ended
        // (DownloadLanding::Await), and one collected before is still pending. An image under a
        // pending one isn't written back and stays cached, as if the collector hadn't picked it:
        // its bytes would land over the guest's newer ones.
        let is_written_by_cpu = |cache: &TextureCache, begin: DAddr, end: DAddr| {
            let mut written = false;
            if let Some(pending_cpu_writes) = &cache.pending_cpu_writes {
                pending_cpu_writes(&mut |addr, size| {
                    written |= addr < end && begin < addr + size as u64;
                });
            }
            written
        };
        for mut entry in std::mem::take(&mut self.pending_write_backs) {
            let image = WrittenImage::new(&cache.slot_images[entry.image_id]);
            let mut written = false;
            let kept;
            {
                let (landing_begin, landing_end) = image.landing();
                let _landing = DownloadLanding::new(landing_begin, landing_end, Source::TextureCache);
                kept = is_written_by_cpu(cache, landing_begin, landing_end);
                if !kept {
                    // Newer data that landed over it stays; write-backs this pass queued land
                    // after it.
                    let queued: Vec<TickedRange> = self
                        .overlap_downloads
                        .iter()
                        .map(|download| TickedRange {
                            begin: download.cpu_addr,
                            end: download.cpu_addr + download.size,
                            tick: download.tick,
                        })
                        .collect();
                    let mut newer = KeepRanges::new();
                    cache.keep_newer_landed(&image, image.modification_tick, &mut newer, &queued);
                    written =
                        cache.write_back_image(&image, &entry.copies, entry.map.mapped_span(), &newer);
                }
            }
            runtime.free_deferred_staging_buffer(&mut entry.map);
            if kept {
                continue;
            }
            if !written {
                cache.mark_stale(entry.image_id);
            } else {
                // Older write-backs still queued keep what this one wrote, and later ones see it as
                // newer data: also joins' when the collector's are off (NoteFlushed).
                if !self.overlap_downloads.is_empty() {
                    for (begin, end) in cache.written_ranges(&image) {
                        for download in &mut self.overlap_downloads {
                            keep_newer_bytes(download, begin, end, image.modification_tick);
                        }
                    }
                }
                cache.note_flushed(&image, image.modification_tick);
            }
            cache.gc_download_deletes += 1;
            Self::remove_image(cache, runtime, maxwell3d, entry.image_id, false);
        }
        self.pending_write_back_bytes = 0;
        self.pending_freed_bytes = 0;
    }

    /// In C++, staging memory that runs out while the batch holds its own writes the batch back and tries once more. The
    /// runtime has no error for that here.
    fn queue_write_back(
        &mut self,
        cache: &mut TextureCache,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
        image_id: ImageId,
    ) {
        let unswizzled_size_bytes = cache.slot_images[image_id].unswizzled_size_bytes as usize;
        if self.pending_write_back_bytes + unswizzled_size_bytes > MAX_WRITE_BACK_BATCH_BYTES {
            self.flush_write_backs(cache, runtime, maxwell3d);
        }
        let image = &mut cache.slot_images[image_id];
        let copies = full_download_copies(&image.info);
        let map = runtime.download_staging_buffer(unswizzled_size_bytes, true);
        runtime.download_image(image, &map, &copies);
        self.pending_write_back_bytes += unswizzled_size_bytes;
        self.pending_freed_bytes += if image.has_scaled() {
            TextureCache::get_scaled_image_size_bytes(image)
        } else {
            0
        } + TextureCache::image_memory_bytes(image);
        self.pending_write_backs.push(PendingWriteBack { image_id, copies, map });
    }

    fn cleanup(
        &mut self,
        cache: &mut TextureCache,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
        image_id: ImageId,
    ) -> bool {
        if self.num_iterations == 0 {
            return true;
        }
        if self.is_pending(image_id) {
            return false;
        }
        let Some(mut must_download) = self.can_evict(cache, runtime, image_id) else {
            return false;
        };
        // What this one marks (stale pages, a lost or queued write-back) goes over what queued
        // write-backs under it write, as when they were written back at once. Deleting those can
        // also clear its BadOverlap (one was its last bad overlap): it then holds GPU-written
        // bytes of its own and must be written back, or kept, as when the overlap had gone first.
        if !must_download && self.overlaps_pending(cache, image_id) {
            self.flush_write_backs(cache, runtime, maxwell3d);
            match self.can_evict(cache, runtime, image_id) {
                Some(download) => must_download = download,
                None => return false,
            }
        }
        self.num_iterations -= 1;
        if must_download {
            self.queue_write_back(cache, runtime, maxwell3d, image_id);
        } else {
            let image = WrittenImage::new(&cache.slot_images[image_id]);
            let mut download_queued = false;
            // A GPU-written overlap the collector may write back, and whether newer write-backs
            // already hold all of it (then its data is not lost with it).
            let overlap_writeback = self.download_overlaps
                && (image.flags & ImageFlagBits::BadOverlap).any()
                && (self.async_downloads
                    || image.guest_size_bytes <= TextureCache::overlap_download_max_bytes())
                && TextureCache::is_downloadable(runtime, &cache.slot_images[image_id])
                && image.has_guest_range();
            let covered = overlap_writeback
                && cache.overlap_has_newer_data(&image, &mut self.keep, Some(&mut self.keep_ticks));
            if overlap_writeback && !covered {
                download_queued = true;
                cache.note_overlap_writeback(&image, false, image.modification_tick);
                // Deferred also when waiting: a later image's synchronous download in this pass
                // finishes the GPU work, after which the pool would hand this buffer out again.
                let slot_image = &mut cache.slot_images[image_id];
                let map =
                    runtime.download_staging_buffer(slot_image.unswizzled_size_bytes as usize, true);
                let copies = full_download_copies(&image.info);
                runtime.download_image(slot_image, &map, &copies);
                self.overlap_downloads.push(OverlapDownload {
                    tick: image.modification_tick,
                    gpu_addr: image.gpu_addr,
                    cpu_addr: image.cpu_addr,
                    size: image.guest_size_bytes,
                    info: image.info,
                    copies,
                    map,
                    keep: self.keep.clone(),
                    keep_ticks: self.keep_ticks.clone(),
                    address_space: image.address_space,
                });
                cache.gc_download_deletes += 1;
                if (image.flags & ImageFlagBits::Sparse).none() {
                    cache.clear_stale(image.cpu_addr, image.guest_size_bytes, true);
                } else if let Some(memory) = cache.write_back_memory(&image) {
                    cache.clear_stale_gpu(&memory, image.gpu_addr, image.guest_size_bytes, true);
                }
            } else {
                if TextureCache::overlap_writebacks_enabled()
                    && (image.flags & ImageFlagBits::GpuModified).any()
                    && image.has_guest_range()
                {
                    // Its data is lost, but it is newer than what older images would write back.
                    // Under newer write-backs it is not lost: they hold what supersedes it.
                    let lost = !covered || cache.last_cover_lost;
                    cache.note_overlap_writeback(&image, lost, image.modification_tick);
                }
                cache.mark_stale(image_id); // before untrack_image (see mark_stale)
            }
            Self::remove_image(cache, runtime, maxwell3d, image_id, download_queued);
        }
        if self.out_of_memory {
            return false;
        }
        let used_memory = self.used_memory(cache);
        if self.aggressive_mode && used_memory < cache.critical_memory {
            self.num_iterations >>= 2;
            self.aggressive_mode = false;
        } else if self.high_priority_mode && used_memory < cache.expected_memory {
            self.num_iterations >>= 1;
            self.high_priority_mode = false;
        }
        false
    }

    /// Deleting by age alone left every device memory block partly used: the collector deletes
    /// thousands of images a minute and new ones land in the holes, so blocks seldom empty (title
    /// 1: ~0.8 GB of holes in ~190 32 MiB blocks after ten minutes, which the driver counts as
    /// used). Among the oldest candidates (8 per image this pass may delete), those in the
    /// emptiest blocks go first, so blocks drain and go back to the driver; placement already
    /// prefers the fullest blocks (best fit). Images with memory of their own sit in the middle.
    fn collect(
        &mut self,
        cache: &mut TextureCache,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
        age_override: u64,
    ) {
        let required_age = if age_override != 0 { age_override } else { self.ticks_to_destroy };
        if self.num_iterations == 0 || cache.frame_tick < required_age {
            return;
        }
        let last_tick = cache.frame_tick - required_age;
        let mut gc_candidates = std::mem::take(&mut cache.gc_candidates);
        gc_candidates.clear();
        let limit = self.num_iterations * 8;
        cache.lru_cache.for_each_item_below(last_tick, |image_id| {
            // An image an earlier pass of this run queued for write-back is still registered
            // and in the LRU, but a write-back this pass queues can flush the batch and
            // delete it before the loop reaches it: Cleanup would then download a deleted
            // image ("Missing image at download", then a crash). It goes with the batch.
            if !self.is_pending(image_id) && self.can_evict(cache, runtime, image_id).is_some() {
                gc_candidates.push(image_id);
            }
            gc_candidates.len() >= limit
        });
        if gc_candidates.is_empty() {
            cache.gc_candidates = gc_candidates;
            return;
        }
        if cache.block_image_bytes_frame == !0
            || cache.frame_tick - cache.block_image_bytes_frame >= 60
        {
            cache.block_image_bytes_frame = cache.frame_tick;
            cache.block_image_bytes.clear();
            for (_, image) in cache.slot_images.iter() {
                let block = image.memory_block();
                if block.block != 0 {
                    *cache.block_image_bytes.entry(block.block).or_default() += block.size;
                }
            }
        }
        let mut gc_ordered = std::mem::take(&mut cache.gc_ordered);
        gc_ordered.clear();
        for &image_id in &gc_candidates {
            let block = cache.slot_images[image_id].memory_block();
            let mut fill = 0.5;
            if block.block != 0 && block.block_size != 0 {
                fill = cache
                    .block_image_bytes
                    .get(&block.block)
                    .map_or(0.0, |&bytes| bytes as f64 / block.block_size as f64);
            }
            gc_ordered.push((fill, image_id));
        }
        gc_ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, image_id) in &gc_ordered {
            if self.cleanup(cache, runtime, maxwell3d, image_id) {
                break;
            }
        }
        cache.gc_candidates = gc_candidates;
        cache.gc_ordered = gc_ordered;
    }
}

impl TextureCache {
    pub fn new(
        runtime: &mut Runtime<'_>,
        device_memory: Arc<MaxwellDeviceMemoryManager>,
    ) -> Self {
        // Configure null sampler
        let mut sampler_descriptor = TSCEntry::default();
        sampler_descriptor.assign_min_filter(TextureFilter::Linear);
        sampler_descriptor.assign_mag_filter(TextureFilter::Linear);
        sampler_descriptor.assign_mipmap_filter(TextureMipmapFilter::Linear);
        sampler_descriptor.assign_cubemap_anisotropy(1);

        // These values were chosen based on typical peak swizzle data sizes seen in some titles
        const SWIZZLE_DATA_BUFFER_INITIAL_CAPACITY: usize = 8 << 20;
        const UNSWIZZLE_DATA_BUFFER_INITIAL_CAPACITY: usize = 1 << 20;

        // Make sure the first index is reserved for the null resources
        // This way the null resource becomes a compile time constant
        let mut slot_images = SlotVector::new();
        let mut slot_image_views =
            crate::texture_cache::image_view_slots::ImageViewSlots::default();
        let mut slot_samplers = SlotVector::new();
        slot_images.insert(Image::new_null(&NullImageParams));
        slot_image_views.insert(runtime.new_null_image_view());
        slot_samplers.insert(runtime.new_sampler(&sampler_descriptor));

        let expected_memory;
        let critical_memory;
        let minimum_memory;
        if HAS_DEVICE_MEMORY_INFO {
            let device_local_memory = runtime.get_device_local_memory() as i64;
            let min_spacing_expected = device_local_memory - GIB as i64;
            let min_spacing_critical = device_local_memory - (512 * MIB) as i64;
            let mem_threshold = device_local_memory.min(TARGET_THRESHOLD);
            let min_vacancy_expected = (6 * mem_threshold) / 10;
            let min_vacancy_critical = (2 * mem_threshold) / 10;
            expected_memory = (device_local_memory - min_vacancy_expected)
                .min(min_spacing_expected)
                .max(DEFAULT_EXPECTED_MEMORY) as u64;
            critical_memory = (device_local_memory - min_vacancy_critical)
                .min(min_spacing_critical)
                .max(DEFAULT_CRITICAL_MEMORY) as u64;
            minimum_memory = ((device_local_memory - mem_threshold) / 2) as u64;
        } else {
            expected_memory = DEFAULT_EXPECTED_MEMORY as u64 + 512 * MIB;
            critical_memory = DEFAULT_CRITICAL_MEMORY as u64 + GIB;
            minimum_memory = 0;
        }

        let values = &settings::values;
        let (gpu_unswizzle_maxsize, swizzle_chunk_size, swizzle_slices_per_batch) =
            if values.gpu_unswizzle_enabled {
                (
                    match values.gpu_unswizzle_texture_size {
                        GpuUnswizzleSize::VerySmall => 16 << 20,
                        GpuUnswizzleSize::Small => 32 << 20,
                        GpuUnswizzleSize::Normal => 128 << 20,
                        GpuUnswizzleSize::Large => 256 << 20,
                        GpuUnswizzleSize::VeryLarge => 512 << 20,
                    },
                    match values.gpu_unswizzle_stream_size {
                        GpuUnswizzle::VeryLow => 4 << 20,
                        GpuUnswizzle::Low => 8 << 20,
                        GpuUnswizzle::Normal => 16 << 20,
                        GpuUnswizzle::Medium => 32 << 20,
                        GpuUnswizzle::High => 64 << 20,
                    },
                    match values.gpu_unswizzle_chunk_size {
                        GpuUnswizzleChunk::VeryLow => 32,
                        GpuUnswizzleChunk::Low => 64,
                        GpuUnswizzleChunk::Normal => 128,
                        GpuUnswizzleChunk::Medium => 256,
                        GpuUnswizzleChunk::High => 512,
                    },
                )
            } else {
                (0, 0, 0)
            };

        let mut cache = Self {
            current_channel_id: UNSET_CHANNEL,
            current_address_space: 0,
            gpu_memory: None,
            channel_storage: Vec::new(),
            free_channel_ids: Default::default(),
            channel_map: Default::default(),
            active_channel_ids: Vec::new(),
            address_spaces: Default::default(),
            page_filter: Arc::new(PageFilter::new()),
            gc_deletes: 0,
            gc_costly_deletes: 0,
            gc_download_deletes: 0,
            async_decodes_queued: 0,
            images_created: 0,
            images_uploaded: 0,
            uploaded_bytes: 0,
            largest_upload: 0,
            layer_uploads: 0,
            native_thresholds_applied: false,
            native_critical_memory: 0,
            native_expected_memory: 0,
            budget_check_frames: 0,
            retention_limit: 0,
            retention_budget: 0,
            seen_pressure_events: 0,
            seen_failed_images: 0,
            pressure_margin: 0,
            pressure_quiet_frames: 0,
            slack_margin: 0,
            spill_margin: 0,
            spill_window_bytes: 0,
            spill_window_start: 0,
            spill_quiet_frames: 0,
            spill_collect_tick: 0,
            spill_forced_collects: 0,
            spill_last_collect: 0,
            astc_opaque_images: 0,
            astc_alpha_images: 0,
            astc_scan_buffer: ScratchBuffer::default(),
            images_deleted: 0,
            scale_epoch: 0,
            pending_cpu_writes: None,
            image_view_descriptors: Default::default(),
            image_view_tic_slots: Vec::new(),
            device_memory,
            gpu_page_table_storage: Vec::new(),
            render_targets: RenderTargets::default(),
            render_targets_serial: 0,
            rt_active_mask: 0,
            has_a2b10g10r10_color_rt: false,
            rt_image_id: [ImageId::default(); 8],
            rt_depth_image_id: ImageId::default(),
            has_failed_render_target: false,
            churn: Churn::default(),
            image_view_removal_serial: 0,
            image_structure_serial: 0,
            feedback_render_targets_serial: 0,
            feedback_depth_dirty: true,
            last_framebuffer_id: FramebufferId::default(),
            last_framebuffer_serial: 0,
            last_framebuffer_color_slots: 0,
            rt_view_cache: [RenderTargetViewCacheEntry::default(); RENDER_TARGET_VIEW_CACHE_SIZE],
            framebuffers: Default::default(),
            view_framebuffers: Default::default(),
            page_table: Default::default(),
            sparse_views: Default::default(),
            virtual_invalid_space: 0,
            join_writeback_reuses: 0,
            async_overlap_downloads: VecDeque::new(),
            async_overlap_cancels: 0,
            join_writebacks: 0,
            join_writeback_images: 0,
            overlap_writeback_ticks: Default::default(),
            last_cover_lost: false,
            overlap_writeback_ranges: Default::default(),
            overlap_partial_keeps: 0,
            overlap_download_skips: 0,
            overlap_download_batches: 0,
            overlap_download_images: 0,
            overlap_download_bytes: 0,
            stale_pages: Default::default(),
            native_order_pages: Default::default(),
            tc_stale_skips: 0,
            tc_stale_skip_bytes: 0,
            tc_stale_gpu_written: 0,
            tc_recycled_defined: [0; 4],
            tc_recycled_left: 0,
            has_deleted_images: false,
            prepare_log: None,
            prepare_log_dry: false,
            clearing_render_targets: false,
            active_rt_layer_override: -1,
            clear_layer_count: 1,
            drawing_render_targets: false,
            is_rescaling: false,
            depth_target_padded: false,
            render_target_clip: RenderTargetClip::default(),
            total_used_memory: 0,
            minimum_memory,
            expected_memory,
            critical_memory,
            gpu_unswizzle_maxsize,
            swizzle_chunk_size,
            swizzle_slices_per_batch,
            slot_images,
            slot_map_views: SlotVector::new(),
            slot_image_views,
            slot_image_allocs: SlotVector::new(),
            slot_samplers,
            slot_framebuffers: SlotVector::new(),
            slot_buffer_downloads: SlotVector::new(),
            uncommitted_downloads: Vec::new(),
            committed_downloads: VecDeque::new(),
            uncommitted_async_buffers: Vec::new(),
            async_buffers: VecDeque::new(),
            async_buffers_death_ring: VecDeque::new(),
            lru_cache: Default::default(),
            gpu_sentenced_images: VecDeque::new(),
            gpu_sentenced_bytes: 0,
            retained_image_keepers: VecDeque::new(),
            free_guard: FreeGuardStats::default(),
            block_image_bytes: Default::default(),
            block_image_bytes_frame: !0,
            gc_candidates: Vec::new(),
            gc_ordered: Vec::new(),
            sentenced_image_view: Default::default(),
            sentenced_framebuffers: Default::default(),
            image_allocs_table: Default::default(),
            swizzle_data_buffer: ScratchBuffer::new(SWIZZLE_DATA_BUFFER_INITIAL_CAPACITY),
            unswizzle_data_buffer: ScratchBuffer::new(UNSWIZZLE_DATA_BUFFER_INITIAL_CAPACITY),
            host_oom_retry_frame: 0,
            host_oom_failures: 0,
            host_oom_log_time: None,
            unswizzle_worker: Default::default(),
            read_trapped_ranges: Default::default(),
            modification_tick: 0,
            frame_tick: 0,
            kept_view_ranges: Default::default(),
            view_range_scratch: Vec::new(),
            view_header_scratch: Vec::new(),
            next_fill_serial: 0,
            texture_decode_worker: ThreadWorker::new(1, "TextureDecoder"),
            async_decodes: Vec::new(),
            unswizzle_queue: VecDeque::new(),
            current_unswizzle_frame: 0,
            join_overlap_ids: Vec::new(),
            join_overlaps_found: Default::default(),
            join_left_aliased_ids: Vec::new(),
            join_right_aliased_ids: Vec::new(),
            join_ignore_textures: Default::default(),
            join_bad_overlap_ids: Vec::new(),
            join_copies_to_do: Vec::new(),
            join_alias_indices: Default::default(),
        };
        cache.apply_threshold_overrides(runtime);
        cache
    }

    /// Runs the Garbage Collector; at_critical collects as if usage were at the critical threshold.
    fn run_garbage_collector(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
        out_of_memory: bool,
        at_critical: bool,
    ) {
        self.host_oom_retry_frame = 0;
        let mut pass = GarbageCollector::new(out_of_memory, at_critical);
        let usage_at_start = self.total_used_memory;
        pass.configure(self, false);
        // Images newer ones partly overwrote (BadOverlap: their bytes belong to the newer images, so
        // they are dropped without a download) get a tighter age under memory pressure so transient
        // upscaled render targets drain and recycle before pushing 8 GiB cards into host spill.
        let bad_overlap_age = if pass.aggressive_mode {
            6
        } else if pass.high_priority_mode {
            12
        } else {
            pass.mode_age
        };
        if pass.ticks_to_destroy > bad_overlap_age {
            pass.evict_bad_overlaps = true;
            pass.collect(self, runtime, maxwell3d, bad_overlap_age);
            pass.evict_bad_overlaps = false;
        }
        const OLD_AGE: u64 = 1800;
        if pass.high_priority_mode && self.frame_tick > OLD_AGE {
            pass.evict_old_costly = true;
            pass.collect(self, runtime, maxwell3d, OLD_AGE);
            pass.evict_old_costly = false;
        }
        // Retain regular live textures longer while device memory sits comfortably below the
        // expected threshold so turning the camera does not evict and re-upload active scene textures.
        // Transient BadOverlap render targets are still collected above at mode_age.
        if !out_of_memory
            && !at_critical
            && !pass.high_priority_mode
            && self.retention_limit != 0
            && self.expected_memory != 0
            && self.total_used_memory < (self.expected_memory * 3) / 4
        {
            let age = pass.ticks_to_destroy.max(900);
            pass.collect(self, runtime, maxwell3d, age);
        } else {
            pass.collect(self, runtime, maxwell3d, 0);
        }
        // A spill collect takes the aggressive pass only while the passes above freed nothing. What
        // they freed is known once their write-backs ran: one under a pending CPU write stays cached.
        if !out_of_memory {
            pass.flush_write_backs(self, runtime, maxwell3d);
        }
        if out_of_memory
            || self.total_used_memory >= self.critical_memory
            || (at_critical && self.total_used_memory >= usage_at_start)
        {
            pass.configure(self, true);
            pass.collect(self, runtime, maxwell3d, 0);
        }
        pass.flush_write_backs(self, runtime, maxwell3d);
        // Host images kept for reuse (EDEN_NX2_IMAGE_POOL), after the collection: all of them when
        // memory runs out or stays critical. Past the expected budget (where a device with little
        // memory sits while the collector keeps up) the pool keeps at most half the room left under
        // critical: emptying it there would only make the next frame's images again.
        // The cap: a quarter of the room under the expected budget, between 64 MiB and 1 GiB.
        let room = self.expected_memory.saturating_sub(self.total_used_memory);
        runtime.set_image_pool_cap((room / 4).clamp(64 << 20, 1 << 30));
        let pooled = runtime.pooled_image_bytes();
        if pooled != 0 {
            // The driver's usage already holds the pool's images; the estimate does not.
            let with_pool =
                self.total_used_memory + if runtime.can_report_memory_usage() { 0 } else { pooled };
            if out_of_memory || self.total_used_memory >= self.critical_memory {
                runtime.trim_image_pool(0);
            } else if with_pool > self.expected_memory {
                runtime.trim_image_pool((self.critical_memory - self.total_used_memory) / 2);
            }
        }
        let mut overlap_downloads = std::mem::take(&mut pass.overlap_downloads);
        if overlap_downloads.is_empty() {
            return;
        }
        overlap_downloads.sort_by_key(|download| download.tick);
        self.overlap_download_batches += 1;
        self.overlap_download_images += overlap_downloads.len() as u64;
        if pass.async_downloads {
            let gpu_tick = runtime.current_tick();
            for download in overlap_downloads {
                self.device_memory.update_pages_cached_count(
                    download.cpu_addr,
                    download.size as usize,
                    1,
                );
                self.arm_read_traps(download.cpu_addr, download.size);
                self.overlap_download_bytes += download.map.mapped_span().len() as u64;
                self.async_overlap_downloads.push_back(AsyncOverlapDownload {
                    gpu_tick,
                    gpu_addr: download.gpu_addr,
                    cpu_addr: download.cpu_addr,
                    size: download.size,
                    info: download.info,
                    copies: download.copies,
                    map: download.map,
                    cancelled: false,
                    keep: download.keep,
                    keep_ticks: download.keep_ticks,
                    tick: download.tick,
                    address_space: download.address_space,
                    gob_view: false,
                });
            }
            return;
        }
        runtime.finish();
        for mut download in overlap_downloads {
            if let Some(memory) = self.address_space_memory(download.address_space) {
                self.swizzle_keeping(
                    &memory,
                    download.gpu_addr,
                    &download.info,
                    &download.copies,
                    download.map.mapped_span(),
                    &download.keep,
                );
                self.reload_under_landed(download.cpu_addr, download.size, download.tick);
            } else {
                self.note_writeback_lost(download.cpu_addr, download.size, download.tick);
            }
            self.overlap_download_bytes += download.map.mapped_span().len() as u64;
            runtime.free_deferred_staging_buffer(&mut download.map);
        }
    }

    /// Fills `keep` with the image's bytes that newer write-backs (or newer images dropped
    /// without one) cover, and `keep_ticks` (when given) with the modification tick of each;
    /// true when they cover all of it.
    fn overlap_has_newer_data(
        &mut self,
        image: &WrittenImage,
        keep: &mut KeepRanges,
        mut keep_ticks: Option<&mut TickedRanges>,
    ) -> bool {
        // Memory the game reuses for other targets: an older image written back over it put another
        // format's data under the newer image's pages (purple enemies when that image was made again).
        keep.clear();
        if let Some(keep_ticks) = &mut keep_ticks {
            keep_ticks.clear();
        }
        self.last_cover_lost = false;
        let tick = image.modification_tick;
        let begin = image.cpu_addr;
        let end = image.cpu_addr + image.guest_size_bytes;
        let first_page = begin >> OVERLAP_PAGE_BITS;
        let last_page = (end - 1) >> OVERLAP_PAGE_BITS;
        // Only the bytes newer data owns are kept: small targets packed together share pages, and
        // skipping the whole image left its own bytes stale (black boxes where it was sampled).
        for page in first_page..=last_page {
            let Some(ranges) = self.overlap_writeback_ranges.get(&page) else { continue };
            for range in ranges {
                if range.end <= begin || end <= range.begin {
                    continue;
                }
                // A smaller image written back after this
                // one took its contents (or a clear replaced all of them) holds bytes this one only
                // has old copies of: a large render target written back whole put its stale snapshot
                // over The Duskbloods' 128x128 character maps (rainbow, purple, black outfits and
                // enemies). Its draws since don't count: the cache can't tell a draw over those
                // bytes from one elsewhere in the image.
                let newer = range.tick > tick;
                let small_after_load = !range.lost
                    && range.tick > image.load_tick
                    && range.end - range.begin < image.guest_size_bytes;
                if !newer && !small_after_load {
                    continue;
                }
                let kept = (range.begin.max(begin), range.end.min(end));
                keep.push(kept);
                if let Some(keep_ticks) = &mut keep_ticks {
                    note_tick(keep_ticks, kept.0, kept.1, range.tick);
                }
                self.last_cover_lost |= range.lost;
            }
        }
        if keep.is_empty() {
            return false;
        }
        merge_ranges(keep);
        if keep.len() == 1 && keep[0] == (begin, end) {
            self.overlap_download_skips += 1;
            keep.clear();
            if let Some(keep_ticks) = &mut keep_ticks {
                keep_ticks.clear();
            }
            return true;
        }
        self.overlap_partial_keeps += 1;
        // Live overlapping images are not checked: an image made over them writes them back first
        // (WriteBackBadOverlaps), newest last.
        false
    }

    /// SwizzleImage through `memory` that leaves the `keep` ranges of guest memory as they were.
    fn swizzle_keeping(
        &mut self,
        memory: &MemoryManager,
        gpu_addr: GPUVAddr,
        info: &ImageInfo,
        copies: &[BufferImageCopy],
        data: &[u8],
        keep: &[(DAddr, DAddr)],
    ) {
        if keep.is_empty() {
            swizzle_image(memory, gpu_addr, info, copies, data, &mut self.swizzle_data_buffer);
            return;
        }
        let total: u64 = keep.iter().map(|&(begin, end)| end - begin).sum();
        let mut saved = vec![0; total as usize];
        let mut offset = 0;
        for &(begin, end) in keep {
            let size = (end - begin) as usize;
            self.device_memory.read_block_unsafe(begin, &mut saved[offset..offset + size]);
            offset += size;
        }
        swizzle_image(memory, gpu_addr, info, copies, data, &mut self.swizzle_data_buffer);
        offset = 0;
        for &(begin, end) in keep {
            let size = (end - begin) as usize;
            self.device_memory.write_block_unsafe(begin, &saved[offset..offset + size]);
            offset += size;
        }
    }

    /// The GPU memory of an address space the cache has seen, or none.
    fn address_space_memory(&self, as_id: usize) -> Option<Arc<MemoryManager>> {
        self.address_spaces.get(&as_id)?.owner.upgrade()
    }

    fn keep_pending_cpu_writes(&self, begin: DAddr, end: DAddr, keep: &mut KeepRanges) {
        if let Some(pending_cpu_writes) = &self.pending_cpu_writes {
            pending_cpu_writes(&mut |addr, size| {
                let addr_end = addr + size as u64;
                if addr < end && begin < addr_end {
                    keep.push((begin.max(addr), end.min(addr_end)));
                }
            });
        }
    }

    fn finish_async_overlap_downloads(&mut self, runtime: &mut Runtime<'_>, wait_all: bool) {
        let Some(last) = self.async_overlap_downloads.back() else { return };
        if wait_all && !runtime.is_free(last.gpu_tick) {
            runtime.finish();
        }
        while self
            .async_overlap_downloads
            .front()
            .is_some_and(|download| runtime.is_free(download.gpu_tick))
        {
            let download = self.async_overlap_downloads.front_mut().expect("not empty");
            let (cpu_addr, size, tick) = (download.cpu_addr, download.size, download.tick);
            // Its address space, not the bound channel's: another one may be bound by now.
            let address_space = download.address_space;
            let memory = self.address_space_memory(address_space);
            let download = self.async_overlap_downloads.front_mut().expect("not empty");
            if !download.cancelled && memory.is_none() {
                download.cancelled = true;
                self.async_overlap_cancels += 1;
                self.note_writeback_lost(cpu_addr, size, tick);
            }
            // Out of the queue while it lands. Nothing below looks for it there.
            let mut download = self.async_overlap_downloads.pop_front().expect("not empty");
            if let (false, Some(memory)) = (download.cancelled, memory) {
                let end = cpu_addr + size;
                let _landing = DownloadLanding::new(cpu_addr, end, Source::TextureCache);
                self.keep_pending_cpu_writes(cpu_addr, end, &mut download.keep);
                self.swizzle_keeping(
                    &memory,
                    download.gpu_addr,
                    &download.info,
                    &download.copies,
                    download.map.mapped_span(),
                    &download.keep,
                );
                if download.gob_view {
                    self.clear_stale(cpu_addr, size, true);
                }
                self.reload_under_landed(cpu_addr, size, tick);
            }
            runtime.free_deferred_staging_buffer(&mut download.map);
            self.device_memory.update_pages_cached_count(cpu_addr, size as usize, -1);
            self.forget_read_traps(cpu_addr, size);
        }
    }

    fn gob_view_bytes_ready(
        &mut self,
        runtime: &mut Runtime<'_>,
        cpu_addr: DAddr,
        size: u64,
        native_piece: bool,
    ) -> bool {
        if self.writeback_pending_over(cpu_addr, size) {
            return false;
        }
        let mut source_id = ImageId::default();
        for id in self.images_in_region(cpu_addr, size as usize) {
            let image = &self.slot_images[id];
            if !image.info.native_tiling
                || (image.flags & ImageFlagBits::GpuModified).none()
                || (image.flags & (ImageFlagBits::Remapped | ImageFlagBits::GuestReplacedContents))
                    .any()
            {
                continue;
            }
            let mut landed = KeepRanges::new();
            self.keep_newer_landed(
                &WrittenImage::new(image),
                image.modification_tick.saturating_sub(1),
                &mut landed,
                &[],
            );
            let begin = cpu_addr.max(image.cpu_addr);
            let end = (cpu_addr + size).min(image.cpu_addr_end);
            if landed.iter().any(|range| range.0 <= begin && end <= range.1) {
                continue;
            }
            if !source_id.is_valid()
                || image.modification_tick < self.slot_images[source_id].modification_tick
            {
                source_id = id;
            }
        }
        if !source_id.is_valid() {
            return true;
        }
        let image = &self.slot_images[source_id];
        let mut layers: Option<ImageBase> = None;
        let mut base_layer = 0;
        let stride = image.info.layer_stride;
        if native_piece
            && image.info.r#type == ImageType::E2D
            && image.info.resources.layers > 1
            && stride != 0
            && has_native_gpu_written_layout_at(image, cpu_addr, size)
        {
            let offset = cpu_addr - image.cpu_addr;
            base_layer = (offset / u64::from(stride)) as i32;
            let last_layer = ((offset + size - 1) / u64::from(stride)) as i32;
            let begin = u64::from(stride) * base_layer as u64;
            let mut info = image.info;
            info.resources.layers = last_layer - base_layer + 1;
            let mut piece = ImageBase::new(&info, image.gpu_addr + begin, image.cpu_addr + begin);
            if !has_native_gpu_written_layout_at(image, piece.cpu_addr, piece.guest_size_bytes) {
                return false;
            }
            piece.flags = image.flags & !ImageFlagBits::CpuModified;
            piece.address_space = image.address_space;
            piece.modification_tick = image.modification_tick;
            layers = Some(piece);
        }
        let source: &ImageBase = layers.as_ref().unwrap_or(image);
        let unswizzled_size_bytes = source.unswizzled_size_bytes as usize;
        const MAX_GOB_READBACK_BYTES: usize = 64 << 20;
        if self.async_overlap_downloads.iter().any(|download| download.gob_view)
            || unswizzled_size_bytes > MAX_GOB_READBACK_BYTES
            || !Self::is_downloadable(runtime, source)
            || !Self::has_guest_range(source)
            || (source.flags & (ImageFlagBits::IsDecoding | ImageFlagBits::Converted)).any()
        {
            return false;
        }
        let source = WrittenImage::new(source);
        let maps_source = self.address_space_memory(source.address_space).is_some_and(|memory| {
            memory.gpu_to_cpu_address(source.gpu_addr) == Some(source.cpu_addr)
                && memory.is_continuous_range(source.gpu_addr, source.guest_size_bytes as usize)
        });
        if !maps_source {
            return false;
        }
        runtime.flush_deferred_clear();
        let mut keep = KeepRanges::new();
        self.keep_newer_landed(&source, source.modification_tick, &mut keep, &[]);
        let mut copies = full_download_copies(&source.info);
        for copy in &mut copies {
            copy.image_subresource.base_layer = base_layer;
        }
        let gpu_tick = runtime.current_tick();
        let map = runtime.download_staging_buffer(unswizzled_size_bytes, true);
        runtime.download_image(&mut self.slot_images[source_id], &map, &copies);
        self.device_memory.update_pages_cached_count(
            source.cpu_addr,
            source.guest_size_bytes as usize,
            1,
        );
        self.async_overlap_downloads.push_back(AsyncOverlapDownload {
            gpu_tick,
            gpu_addr: source.gpu_addr,
            cpu_addr: source.cpu_addr,
            size: source.guest_size_bytes,
            info: source.info,
            copies,
            map,
            cancelled: false,
            keep,
            keep_ticks: TickedRanges::new(),
            tick: source.modification_tick,
            address_space: source.address_space,
            gob_view: true,
        });
        self.note_overlap_writeback(&source, false, source.modification_tick);
        self.join_writebacks += 1;
        self.join_writeback_images += 1;
        false
    }

    /// After a write-back of [cpu_addr, cpu_addr + size) at modification tick `tick` landed,
    /// waiting or not: images over it the GPU did not write, with contents no newer, load it again.
    fn reload_under_landed(&mut self, cpu_addr: DAddr, size: u64, tick: u64) {
        // Images the GPU did not write loaded these pages before the data landed (made in the
        // meantime by a join, or kept from before it): they load them again. Not one whose contents
        // are newer than the landed data: a view made over a newer target took the target's pixels
        // by a GPU copy without becoming GPU-modified, and reloading it put the older images' bytes in
        // their place (The Duskbloods' 698x80 message banner band came out black or with other HUD
        // text in it).
        for id in self.images_in_region(cpu_addr, size as usize) {
            let image = &mut self.slot_images[id];
            if (image.flags & ImageFlagBits::GpuModified).none() && image.modification_tick <= tick {
                image.flags |= ImageFlagBits::CpuModified;
                note_sampling_change();
                if (image.flags
                    & (ImageFlagBits::AcceleratedUpload
                        | ImageFlagBits::SparseLayers
                        | ImageFlagBits::CompactLayers))
                    .none()
                {
                    image.dirty_layers.clear();
                }
            }
        }
    }

    /// Whether a write-back still waiting covers the image and would reload it when it lands
    /// (the image has not been GPU-written since that write-back's contents).
    fn writeback_would_reload(&self, image: &WrittenImage) -> bool {
        // As a landing write-back's reload (ReloadUnderLanded): not GPU-written, contents no newer
        // than the data, over any of the image's guest memory (a sparse image's mapped segments).
        if (image.flags & ImageFlagBits::GpuModified).any() {
            return false;
        }
        self.written_ranges(image).into_iter().any(|(begin, end)| {
            self.async_overlap_downloads.iter().any(|download| {
                !download.cancelled
                    && download.cpu_addr < end
                    && begin < download.cpu_addr + download.size
                    && image.modification_tick <= download.tick
            })
        })
    }

    /// Whether a write-back still waiting writes to [cpu_addr, cpu_addr + size): its GPU data
    /// is not in guest memory yet.
    fn writeback_pending_over(&self, cpu_addr: DAddr, size: u64) -> bool {
        self.async_overlap_downloads.iter().any(|download| {
            !download.cancelled
                && download.cpu_addr < cpu_addr + size
                && cpu_addr < download.cpu_addr + download.size
        })
    }

    /// The guest wrote [cpu_addr, cpu_addr + size): waiting write-backs keep those bytes (they
    /// are newer) and still land the rest; one written all over is cancelled.
    fn keep_guest_write(&mut self, cpu_addr: DAddr, size: u64) {
        // A write-back's image is newer than what guest memory held, and the guest's write is newer
        // still: guest memory as the console has it is the image's bytes with the write over them.
        // Cancelling the whole write-back for a write to part of it left the rest stale.
        const MAX_GUEST_KEEPS: usize = 32;
        let mut lost = Vec::new();
        for download in &mut self.async_overlap_downloads {
            let download_end = download.cpu_addr + download.size;
            if download.cancelled || download_end <= cpu_addr || cpu_addr + size <= download.cpu_addr {
                continue;
            }
            let begin = cpu_addr.max(download.cpu_addr);
            let end = (cpu_addr + size).min(download_end);
            // The guest's bytes are newer than every image's contents so far, and older than those
            // of images modified from now on.
            note_tick(&mut download.keep_ticks, begin, end, self.modification_tick + 1);
            // Coalesce every overlapping or touching range (a write can bridge two), so the checks
            // below see the distinct ranges.
            let keep = &mut download.keep;
            keep.push((begin, end));
            merge_ranges(keep);
            let all_written =
                keep.len() == 1 && keep[0].0 <= download.cpu_addr && download_end <= keep[0].1;
            if all_written || keep.len() > MAX_GUEST_KEEPS {
                // Nothing (or too scattered a rest) to land: as before, a write-back that never lands.
                download.cancelled = true;
                self.async_overlap_cancels += 1;
                lost.push((download.cpu_addr, download.size, download.tick));
            }
        }
        for (cpu_addr, size, tick) in lost {
            self.note_writeback_lost(cpu_addr, size, tick);
        }
    }

    fn cancel_async_overlap_downloads_if(
        &mut self,
        mut covers: impl FnMut(&AsyncOverlapDownload) -> bool,
    ) {
        let mut lost = Vec::new();
        for download in &mut self.async_overlap_downloads {
            if !download.cancelled && covers(download) {
                download.cancelled = true;
                self.async_overlap_cancels += 1;
                lost.push((download.cpu_addr, download.size, download.tick));
            }
        }
        for (cpu_addr, size, tick) in lost {
            self.note_writeback_lost(cpu_addr, size, tick);
        }
    }

    fn cancel_async_overlap_downloads(&mut self, cpu_addr: DAddr, size: u64) {
        self.cancel_async_overlap_downloads_if(|download| {
            download.cpu_addr < cpu_addr + size && cpu_addr < download.cpu_addr + download.size
        });
    }

    fn cancel_async_overlap_downloads_gpu(&mut self, as_id: usize, gpu_addr: GPUVAddr, size: u64) {
        self.cancel_async_overlap_downloads_if(|download| {
            download.address_space == as_id
                && download.gpu_addr < gpu_addr + size
                && gpu_addr < download.gpu_addr + download.size
        });
    }

    fn write_back_bad_overlaps(&mut self, runtime: &mut Runtime<'_>, new_image_id: ImageId) {
        // An image made over
        // GPU-written images it overlaps without fitting (kept alive, not copied in) loaded guest
        // memory without their data. The Duskbloods renders its characters' 64x64 detail maps through
        // other render targets at the same addresses and samples them through new images, which
        // showed the memory's fill pattern (purple enemies) or zeros (black outfits).
        if !writeback_default() {
            return;
        }
        let is_async = Self::async_overlap_downloads_enabled();
        // Collector write-backs still on the GPU may cover this image: they land first. Async: when
        // they land, images over their pages that the GPU did not write reload (one frame late).
        if !is_async && !self.async_overlap_downloads.is_empty() {
            let begin = self.slot_images[new_image_id].cpu_addr;
            let size = self.slot_images[new_image_id].guest_size_bytes;
            if self.writeback_pending_over(begin, size) {
                self.finish_async_overlap_downloads(runtime, true);
            }
        }
        let mut ids = Vec::new();
        for &overlap_id in &self.join_bad_overlap_ids {
            if overlap_id == new_image_id {
                continue;
            }
            let overlap = &self.slot_images[overlap_id];
            if Self::is_downloadable(runtime, overlap)
                && (is_async || overlap.guest_size_bytes <= Self::overlap_download_max_bytes())
                && (overlap.flags & ImageFlagBits::IsDecoding).none()
                && Self::has_guest_range(overlap)
            {
                if self.written_back_already(&WrittenImage::new(overlap)) {
                    self.join_writeback_reuses += 1;
                    continue;
                }
                ids.push(overlap_id);
            }
        }
        if ids.is_empty() {
            return;
        }
        ids.sort_by_key(|&id| self.slot_images[id].modification_tick);
        if is_async {
            // Waiting here took 60-70 ms per join in The Duskbloods (the GPU's whole queue,
            // frames ahead included): queue them with the collector's instead.
            let gpu_tick = runtime.current_tick();
            for &id in &ids {
                let overlap = WrittenImage::new(&self.slot_images[id]);
                // Bytes newer write-backs own stay theirs (OverlapHasNewerData); one they
                // own entirely is not written back at all.
                let mut keep = KeepRanges::new();
                let mut keep_ticks = TickedRanges::new();
                if self.overlap_has_newer_data(&overlap, &mut keep, Some(&mut keep_ticks)) {
                    continue;
                }
                let image = &mut self.slot_images[id];
                let map = runtime.download_staging_buffer(image.unswizzled_size_bytes as usize, true);
                let copies = full_download_copies(&overlap.info);
                runtime.download_image(image, &map, &copies);
                self.device_memory.update_pages_cached_count(
                    overlap.cpu_addr,
                    overlap.guest_size_bytes as usize,
                    1,
                );
                self.async_overlap_downloads.push_back(AsyncOverlapDownload {
                    gpu_tick,
                    gpu_addr: overlap.gpu_addr,
                    cpu_addr: overlap.cpu_addr,
                    size: overlap.guest_size_bytes,
                    info: overlap.info,
                    copies,
                    map,
                    cancelled: false,
                    keep,
                    keep_ticks,
                    tick: overlap.modification_tick,
                    address_space: overlap.address_space,
                    gob_view: false,
                });
                self.note_overlap_writeback(&overlap, false, overlap.modification_tick);
            }
            self.join_writebacks += 1;
            self.join_writeback_images += ids.len() as u64;
            return;
        }
        let mut pending = Vec::with_capacity(ids.len());
        for &id in &ids {
            let overlap = WrittenImage::new(&self.slot_images[id]);
            // As queued ones: bytes newer write-backs own stay theirs.
            let mut keep = KeepRanges::new();
            if self.overlap_has_newer_data(&overlap, &mut keep, None) {
                continue;
            }
            let image = &mut self.slot_images[id];
            let map = runtime.download_staging_buffer(image.unswizzled_size_bytes as usize, false);
            let copies = full_download_copies(&overlap.info);
            runtime.download_image(image, &map, &copies);
            pending.push((overlap, copies, map, keep));
        }
        if pending.is_empty() {
            return;
        }
        runtime.finish();
        for (overlap, copies, map, keep) in &pending {
            if self.write_back_image(overlap, copies, map.mapped_span(), keep) {
                self.reload_under_landed(
                    overlap.cpu_addr,
                    overlap.guest_size_bytes,
                    overlap.modification_tick,
                );
                self.note_overlap_writeback(overlap, false, overlap.modification_tick);
            } else {
                self.note_writeback_lost(
                    overlap.cpu_addr,
                    overlap.guest_size_bytes,
                    overlap.modification_tick,
                );
            }
        }
        self.join_writebacks += 1;
        self.join_writeback_images += pending.len() as u64;
    }

    fn written_back_already(&self, image: &WrittenImage) -> bool {
        // Guest memory still holds this image as it is now: the last write-back over each of its
        // pages was this image at its current modification (the 36 joins a second of a fight
        // otherwise waited for the same small targets again and again).
        let image_end = image.cpu_addr + image.guest_size_bytes;
        let first_page = image.cpu_addr >> OVERLAP_PAGE_BITS;
        let last_page = (image_end - 1) >> OVERLAP_PAGE_BITS;
        if (first_page..=last_page).any(|page| {
            self.overlap_writeback_ticks.get(&page) != Some(&image.modification_tick)
        }) {
            return false;
        }
        // ...and that write-back landed (it was not cancelled).
        self.overlap_writeback_ranges.get(&first_page).is_some_and(|ranges| {
            ranges.iter().any(|range| {
                range.begin == image.cpu_addr
                    && range.end == image_end
                    && range.tick == image.modification_tick
                    && !range.lost
            })
        })
    }

    /// A noted write-back that was cancelled before it landed: its range stays newer than older
    /// images, but its data is gone (like an image dropped without one).
    fn note_writeback_lost(&mut self, cpu_addr: DAddr, size: u64, tick: u64) {
        let end = cpu_addr + size;
        for page in cpu_addr >> OVERLAP_PAGE_BITS..=(end - 1) >> OVERLAP_PAGE_BITS {
            let Some(ranges) = self.overlap_writeback_ranges.get_mut(&page) else { continue };
            for range in ranges {
                if range.begin == cpu_addr && range.end == end && range.tick == tick {
                    range.lost = true;
                }
            }
        }
    }

    /// `NoteOverlapWriteback` for the image's contents at modification tick `tick`.
    fn note_overlap_writeback(&mut self, image: &WrittenImage, lost: bool, tick: u64) {
        let begin = image.cpu_addr;
        let end = image.cpu_addr + image.guest_size_bytes;
        for page in begin >> OVERLAP_PAGE_BITS..=(end - 1) >> OVERLAP_PAGE_BITS {
            let page_tick = self.overlap_writeback_ticks.entry(page).or_default();
            *page_tick = (*page_tick).max(tick);
            let ranges = self.overlap_writeback_ranges.entry(page).or_default();
            ranges.retain(|range| {
                !(range.tick <= tick
                    && (range.lost || !lost)
                    && begin <= range.begin
                    && range.end <= end)
            });
            ranges.push(WritebackRange { begin, end, tick, lost });
            // Not simply the oldest past the limit: bytes only it holds would lose their protection
            // from older write-backs (OverlapHasNewerData).
            let page_begin = page << OVERLAP_PAGE_BITS;
            cap_page_records(ranges, page_begin, page_begin + (1 << OVERLAP_PAGE_BITS));
        }
    }

    /// WritebackRanges::KeepNewerBytes for every write-back waiting for the GPU and every range
    /// `image` was written to, after it was written to guest memory.
    fn keep_in_waiting_writebacks(&mut self, image: &WrittenImage, tick: u64) {
        if self.async_overlap_downloads.is_empty() {
            return;
        }
        for (begin, end) in self.written_ranges(image) {
            for download in &mut self.async_overlap_downloads {
                if !download.cancelled {
                    keep_newer_bytes(download, begin, end, tick);
                }
            }
        }
    }

    /// After a flush wrote `image` to guest memory: write-backs still waiting keep its bytes, and
    /// later ones see it as newer data (NoteOverlapWriteback), while write-backs are on. For contents staged at modification
    /// tick `tick` (asynchronous flushes: the image may have been written again since).
    fn note_flushed(&mut self, image: &WrittenImage, tick: u64) {
        if !Self::overlap_writebacks_enabled() {
            return;
        }
        self.keep_in_waiting_writebacks(image, tick);
        if image.has_guest_range() && (image.flags & ImageFlagBits::NonContiguous).none() {
            self.note_overlap_writeback(image, false, tick);
        }
    }

    /// Fills `keep` with the bytes of the image's guest memory that landed write-backs and
    /// flushes with contents newer than `tick` hold (an asynchronous flush's snapshot leaves them).
    /// Not those of `queued` write-backs, which have yet to land.
    fn keep_newer_landed(
        &self,
        image: &WrittenImage,
        tick: u64,
        keep: &mut KeepRanges,
        queued: &[TickedRange],
    ) {
        keep.clear();
        if self.overlap_writeback_ranges.is_empty() {
            return;
        }
        let waiting = |range: &WritebackRange| {
            queued.iter().any(|download| {
                download.tick == range.tick
                    && download.begin == range.begin
                    && download.end == range.end
            }) || self.async_overlap_downloads.iter().any(|download| {
                !download.cancelled
                    && download.tick == range.tick
                    && download.cpu_addr == range.begin
                    && download.cpu_addr + download.size == range.end
            })
        };
        for (begin, end) in self.written_ranges(image) {
            for page in begin >> OVERLAP_PAGE_BITS..=(end - 1) >> OVERLAP_PAGE_BITS {
                if let Some(ranges) = self.overlap_writeback_ranges.get(&page) {
                    append_newer_landed(keep, ranges, begin, end, tick, waiting);
                }
            }
        }
        merge_ranges(keep);
    }

    /// Whether the collector's or joins' write-backs are on (writeback_switches.h).
    fn overlap_writebacks_enabled() -> bool {
        any_writeback_on()
    }

    /// `ForEachWrittenRange`: each range (begin, end) of guest memory the image's data is written to: the
    /// one range at cpu_addr, a sparse image's mapped segments, none for a stand-in address.
    fn written_ranges(&self, image: &WrittenImage) -> Vec<(DAddr, DAddr)> {
        if (image.flags & (ImageFlagBits::Sparse | ImageFlagBits::NonContiguous)).none() {
            if image.has_guest_range() {
                return vec![(image.cpu_addr, image.cpu_addr + image.guest_size_bytes)];
            }
            return Vec::new();
        }
        // As ForEachSparseSegment: each mapped segment is one range of guest memory.
        let Some(memory) = self.write_back_memory(image) else { return Vec::new() };
        memory
            .get_submapped_range(image.gpu_addr, image.guest_size_bytes as usize)
            .into_iter()
            .filter_map(|(gpu_addr, size)| {
                let cpu_addr = memory.gpu_to_cpu_address(gpu_addr)?;
                Some((cpu_addr, cpu_addr + size as u64))
            })
            .collect()
    }

    const fn async_overlap_downloads_enabled() -> bool {
        true
    }

    const fn overlap_download_max_bytes() -> u64 {
        // Larger overlapping images are
        // dropped as before. The Duskbloods' character maps are 16x42 to 256x256; the large ones are
        // full-screen and shadow targets it draws again before reading.
        1024 << 10
    }

    /// A GPU-written image dropped without being written back leaves its
    /// guest memory stale (the GPU's data is gone). Its whole pages are marked here and kept
    /// tracked, so CPU writes, unmaps and write-backs clear them. An image made entirely on marked
    /// pages starts without an upload: the upload would only copy stale bytes the GPU overwrites.
    fn mark_stale(&mut self, image_id: ImageId) {
        let image = &self.slot_images[image_id];
        if (image.flags & ImageFlagBits::GpuModified).none()
            || (image.flags
                & (ImageFlagBits::CpuModified | ImageFlagBits::Sparse | ImageFlagBits::Unbacked))
                .any()
        {
            return;
        }
        // Tracked from here on so CPU writes reach WriteMemory. Marking before the image's own
        // tracking goes keeps the pages' write protection from switching off and on again.
        let device_memory = &self.device_memory;
        self.stale_pages.mark(image.cpu_addr, image.guest_size_bytes, |addr, size| {
            device_memory.update_pages_cached_count(addr, size as usize, 1);
        });
    }

    fn clear_stale(&mut self, addr: DAddr, size: u64, clear_native_order: bool) {
        let device_memory = &self.device_memory;
        self.stale_pages.clear(addr, size, |run_addr, run_size| {
            device_memory.update_pages_cached_count(run_addr, run_size as usize, -1);
        });
        if clear_native_order {
            self.native_order_pages.clear(addr, size, |run_addr, run_size| {
                device_memory.update_pages_cached_count(run_addr, run_size as usize, -1);
            });
        }
    }

    /// The memory manager a downloaded image is written back through, or
    /// none when no live address space maps it.
    fn write_back_memory(&self, image: &WrittenImage) -> Option<Arc<MemoryManager>> {
        if (image.flags & ImageFlagBits::Remapped).any() {
            return None;
        }
        // The garbage collector and CPU-side downloads reach images of every address space, so the
        // bound channel's memory may map image.gpu_addr to other memory. The image's own address
        // space writes it; once nvdrv has closed that one, another address space that maps all of
        // the image's GPU range to its device memory does (FindImage shares images between them).
        // Only for an image its own address space mapped to one device range and has not remapped
        // since: the device pages of any other are no longer known, so it is not written back
        // (MarkStale) rather than risk writing other memory.
        // The returned reference keeps the memory manager alive while the image is written.
        let mut others = Vec::new();
        for (&id, space) in &self.address_spaces {
            let Some(memory) = space.owner.upgrade() else { continue };
            if id == image.address_space {
                return Some(memory);
            }
            others.push(memory);
        }
        if (image.flags & (ImageFlagBits::Sparse | ImageFlagBits::NonContiguous)).any() {
            return None;
        }
        others.into_iter().find(|memory| {
            memory.gpu_to_cpu_address(image.gpu_addr) == Some(image.cpu_addr)
                && memory.is_continuous_range(image.gpu_addr, image.guest_size_bytes as usize)
        })
    }

    /// Swizzles a downloaded image into guest memory through WriteBackMemory's memory manager and
    /// clears its stale pages. False, writing nothing, when there is none.
    fn write_back_image(
        &mut self,
        image: &WrittenImage,
        copies: &[BufferImageCopy],
        data: &[u8],
        keep: &[(DAddr, DAddr)],
    ) -> bool {
        let Some(memory) = self.write_back_memory(image) else { return false };
        self.swizzle_keeping(&memory, image.gpu_addr, &image.info, copies, data, keep);
        let clear_native_order = !image.info.native_tiling;
        if self.stale_pages.count() == 0
            && (!clear_native_order || self.native_order_pages.empty())
        {
            return true;
        }
        if (image.flags & (ImageFlagBits::Sparse | ImageFlagBits::NonContiguous)).none() {
            self.clear_stale(image.cpu_addr, image.guest_size_bytes, clear_native_order);
        } else {
            self.clear_stale_gpu(
                &memory,
                image.gpu_addr,
                image.guest_size_bytes,
                clear_native_order,
            );
        }
        true
    }

    /// Clears every device range [gpu_addr, gpu_addr + size) maps to in memory.
    fn clear_stale_gpu(
        &mut self,
        memory: &MemoryManager,
        gpu_addr: GPUVAddr,
        size: u64,
        clear_native_order: bool,
    ) {
        if self.stale_pages.count() == 0
            && (!clear_native_order || self.native_order_pages.empty())
        {
            return;
        }
        // Each piece is contiguous in device memory (GetSubmappedRange splits where it is not).
        for (piece_addr, piece_size) in memory.get_submapped_range(gpu_addr, size as usize) {
            if let Some(device_addr) = memory.gpu_to_cpu_address(piece_addr) {
                self.clear_stale(device_addr, piece_size as u64, clear_native_order);
            }
        }
    }

    fn apply_threshold_overrides(&mut self, runtime: &Runtime<'_>) {
        // Past what a frame needs, more device memory only keeps the textures of earlier scenes
        // (title 1 filled 6.7 GB of an 8 GB card and draws its races in ~5 GB), so collect from
        // MaxCriticalMemory on rather than near the card's budget. Larger cards get 5/8 of the
        // driver's budget (GetDeviceLocalMemory is capped near 7 GiB): at 5 GiB title 1's races
        // recreate and upload ~8 MiB of render targets a frame (16 GB card: 53 -> 59 fps at 10 GiB).
        let max_critical = MAX_CRITICAL_MEMORY.max(runtime.get_device_memory_budget() / 8 * 5);
        self.critical_memory = self.critical_memory.min(max_critical);
        self.expected_memory =
            self.expected_memory.min(self.critical_memory.saturating_sub(768 * MIB));
        self.minimum_memory = self.minimum_memory.min(self.expected_memory.saturating_sub(GIB));
        self.expected_memory = self.expected_memory.min(self.critical_memory);
    }

    /// Notify the cache that a new frame has been queued
    pub fn tick_frame(&mut self, runtime: &mut Runtime<'_>, maxwell3d: &mut Maxwell3D) {
        self.finish_async_overlap_downloads(runtime, false);
        // Upload buffers grown for one huge image (title 1's 341 MiB terrain layer pools) are freed
        // rather than kept for the rest of the session.
        for scratch in [&mut self.swizzle_data_buffer, &mut self.unswizzle_data_buffer] {
            if scratch.capacity() > LARGE_SCRATCH_CAPACITY {
                scratch.release();
            }
        }
        let mut recycle_depth_images = false;
        let mut recycle_transient_images = false;
        let pool_bytes = runtime.transient_image_pool_bytes();
        let pending_sentenced_bytes = self.gpu_sentenced_bytes;
        let hard_pressure = runtime.failed_images() != self.seen_failed_images
            || runtime.memory_pressure_events() != self.seen_pressure_events
            || self.spill_margin != 0;
        let live_usage = runtime
            .get_device_memory_usage()
            .saturating_sub(pending_sentenced_bytes + pool_bytes);
        let limit =
            if self.retention_limit != 0 { self.retention_limit } else { self.critical_memory };
        let pressure_headroom = limit.saturating_sub(live_usage);
        let soft_pressure = if self.retention_limit != 0 {
            live_usage + pool_bytes + 256 * MIB >= self.retention_limit
        } else {
            live_usage >= self.critical_memory
        };
        let under_pressure = hard_pressure || soft_pressure;
        if runtime.depth_image_reuse_enabled() {
            recycle_depth_images = runtime.prepare_depth_image_retirement(under_pressure);
        }
        if runtime.transient_image_reuse_enabled() {
            recycle_transient_images = runtime.prepare_transient_image_retirement(
                hard_pressure,
                soft_pressure,
                pressure_headroom,
            );
        }
        while self
            .gpu_sentenced_images
            .front()
            .is_some_and(|sentenced| runtime.is_free(sentenced.tick))
        {
            let mut sentenced = self.gpu_sentenced_images.pop_front().expect("not empty");
            self.gpu_sentenced_bytes -= sentenced.bytes;
            if recycle_depth_images {
                runtime.retire_depth_image(&mut sentenced.image);
            }
            if recycle_transient_images {
                runtime.retire_transient_images(&mut sentenced.image);
            }
            runtime.destroy_image(sentenced.image);
        }
        while self
            .retained_image_keepers
            .front()
            .is_some_and(|keeper| runtime.is_free(keeper.tick))
        {
            let keeper = self.retained_image_keepers.pop_front().expect("not empty");
            Self::release_retired_image(runtime, keeper.image);
        }
        // If we can obtain the memory info, use it instead of the estimate. Read before the budget
        // check below, which counts what isn't images from it.
        if runtime.can_report_memory_usage() {
            // Images the collector deleted keep their memory for TICKS_TO_DESTROY frames: counting
            // it kept the collector in aggressive mode, deleting 40+ images a frame for frames after
            // it had freed enough (title 1: frames over 100 ms for seconds at a time).
            // Transient pool memory is immediately reclaimable on pressure/OOM; excluding it avoids
            // pushing the GC into aggressive mode over cached free images.
            self.total_used_memory = runtime
                .get_device_memory_usage()
                .saturating_sub(self.gpu_sentenced_bytes)
                .saturating_sub(runtime.transient_image_pool_bytes());
        }
        let mut spill_collect = false; // Memory spilled to host memory: collect hard this frame
        if HAS_DEVICE_MEMORY_INFO {
            spill_collect = self.follow_device_memory_budget(runtime);
        }
        // An image that could not be made at all: the driver is out of memory whatever the counts
        // say, so collect as at the critical threshold.
        let failed = runtime.failed_images();
        let out_of_memory = failed != self.seen_failed_images;
        self.seen_failed_images = failed;
        // A forced collect for memory spilled to host memory collects as at the critical threshold
        // for this frame: it stops once usage is under it and keeps the retention floor. Collecting as
        // out of memory instead deleted every image unused for 10 frames, decoded ASTC included, on a
        // 4 GB GTX 1650 whose scene does not fit (#2127): each spill episode evicted the working set,
        // which was decoded again (ASTC decodes 1000-1585 per 5 s against 2-15 on a 16 GB card) and
        // spilled again, with frames up to 2.5 s.
        if out_of_memory || spill_collect || self.total_used_memory > self.minimum_memory {
            self.run_garbage_collector(runtime, maxwell3d, out_of_memory, spill_collect);
        }
        if out_of_memory {
            // Textures left out for lack of memory are made again on their next read, once a frame
            // while images keep failing.
            self.churn.invalidations += 1;
            for &c in &self.active_channel_ids {
                self.channel_storage[c].graphics_image_table.invalidate();
                self.channel_storage[c].compute_image_table.invalidate();
            }
        }
        self.sentenced_framebuffers.tick();
        self.sentenced_image_view.tick();
        self.tick_async_decode(runtime);
        self.tick_async_unswizzle(runtime);

        runtime.tick_frame();
        self.frame_tick += 1;

        if IMPLEMENTS_ASYNC_DOWNLOADS {
            for mut buffer in self.async_buffers_death_ring.drain(..) {
                runtime.free_deferred_staging_buffer(&mut buffer);
            }
        }
    }

    /// The last reference to a retired image destroys it, as `std::shared_ptr` does.
    fn release_retired_image(runtime: &mut Runtime<'_>, image: RetiredImage<Image>) {
        if let Some(image) = Arc::into_inner(image) {
            runtime.destroy_image(image.into_inner().unwrap_or_else(PoisonError::into_inner));
        }
    }

    /// The part of `TickFrame` that sets the thresholds from the driver's budget. Whether memory that spilled to host memory
    /// forces a collect.
    fn follow_device_memory_budget(&mut self, runtime: &mut Runtime<'_>) -> bool {
        let mut spill_collect = false;
        // Switch 2 titles (native tiling) stream far more texture data than Eden's thresholds
        // were tuned for: title 1's attract loop alone keeps ~5.3 GB resident, so the collector
        // sat in aggressive mode evicting decoded ASTC (and decoding it again). Total use is
        // measured from the driver, so collect only near the device budget instead.
        if !self.native_thresholds_applied
            && self.gpu_memory.as_ref().is_some_and(|memory| memory.uses_native_tiling())
        {
            self.native_thresholds_applied = true;
            let device_local = runtime.get_device_local_memory();
            self.critical_memory =
                self.critical_memory.max(device_local.wrapping_sub(256 * MIB));
            self.expected_memory =
                self.expected_memory.max(device_local.wrapping_sub(1280 * MIB));
            self.apply_threshold_overrides(runtime);
            self.native_critical_memory = self.critical_memory;
            self.native_expected_memory = self.expected_memory;
        }
        if !self.native_thresholds_applied {
            return false;
        }
        // Follow the driver's budget (re-read now and then): it shrinks when other programs use
        // VRAM (another game: 7.0 -> 6.4 GB), and collecting only past it means the driver pages
        // textures out. It is also the room to use: Eden's device memory figure is capped near
        // 7 GB, which on a 12 GB card (11.2 GB budget) kept title 1 evicting textures with 3 GB
        // unused. Both thresholds stay under it with a margin (1/8 of it, at most 1 GiB): past it
        // allocations fail and images end up unbacked (garbage textures), and Windows shrinks the
        // budget as the card fills (16 GB card: 13.5 GB left mid-race), hence the re-read every 30
        // frames.

        // Images that did not fit (made in host memory or with nothing bound) mean the
        // thresholds sit too high for this card and driver: leave more room until the
        // pressure has been gone for a while.
        let events = runtime.memory_pressure_events();
        if events != self.seen_pressure_events {
            self.seen_pressure_events = events;
            self.pressure_margin = (self.pressure_margin + 512 * MIB).min(3 * GIB);
            self.pressure_quiet_frames = 0;
            self.budget_check_frames = 0; // thresholds are recomputed below
            log_warning!(
                "Out of device memory: keeping {} MiB more free",
                self.pressure_margin >> 20
            );
        } else if self.pressure_margin != 0 {
            self.pressure_quiet_frames += 1;
            if self.pressure_quiet_frames % 600 == 0 {
                self.pressure_margin = self.pressure_margin.saturating_sub(128 * MIB);
                self.budget_check_frames = 0;
            }
        }
        // Device-local memory the allocator placed in host memory (heap over its
        // budget, discrete GPU). RTX 4050 Laptop in title 1's Castle Town: 290-420 MiB
        // spilled for minutes, 50-57 -> 20-26 fps. Answering each spill like an
        // out-of-memory event (+512 MiB) took the margin to 1.5 GiB while the scene
        // loaded (the old scene still resident) and left the cache under the new
        // scene's working set: ASTC decodes 55/s -> 950/s, no better fps. So, per
        // episode: first a few forced collects; only if it still spills after them,
        // a margin of what spilled in the last ~2 s plus 128 MiB (at most 768 MiB),
        // which shrinks by 128 MiB every 240 quiet frames.
        const SPILL_WINDOW_FRAMES: u64 = 120;
        const SPILL_GRACE_FRAMES: u64 = 60;
        const SPILL_COLLECT_SPACING: u64 = 15;
        const MAX_SPILL_COLLECTS: u32 = 4;
        const SPILL_DECAY_FRAMES: u64 = 240;
        const SPILL_EPISODE_END_FRAMES: u64 = 300;
        let spilled = runtime.take_spilled_bytes();
        if self.frame_tick - self.spill_window_start >= SPILL_WINDOW_FRAMES {
            self.spill_window_start = self.frame_tick;
            self.spill_window_bytes = 0;
        }
        if spilled != 0 {
            self.spill_window_bytes += spilled;
            self.spill_quiet_frames = 0;
            self.budget_check_frames = 0;
            if self.spill_collect_tick == 0 {
                self.spill_collect_tick = self.frame_tick + 1;
            }
            // The forced collects run only on frames that spill, so a sparse
            // episode may still have some left after the grace period: use them
            // all before raising the margin.
            let since = self.frame_tick + 1 - self.spill_collect_tick;
            if self.spill_forced_collects < MAX_SPILL_COLLECTS {
                if self.spill_forced_collects == 0
                    || self.frame_tick >= self.spill_last_collect + SPILL_COLLECT_SPACING
                {
                    self.spill_last_collect = self.frame_tick;
                    self.spill_forced_collects += 1;
                    spill_collect = true;
                }
            } else if since >= SPILL_GRACE_FRAMES {
                let target = (self.spill_window_bytes + 128 * MIB).min(768 * MIB);
                if target > self.spill_margin {
                    self.spill_margin = target;
                    self.budget_check_frames = 0; // thresholds are recomputed below
                    log_warning!(
                        "Still spilling to host memory after {} forced collects: keeping {} MiB more free",
                        self.spill_forced_collects,
                        self.spill_margin >> 20
                    );
                }
            }
        } else {
            self.spill_quiet_frames += 1;
            if self.spill_quiet_frames == SPILL_EPISODE_END_FRAMES {
                self.spill_collect_tick = 0;
                self.spill_forced_collects = 0;
            }
            if self.spill_margin != 0 && self.spill_quiet_frames % SPILL_DECAY_FRAMES == 0 {
                self.spill_margin = self.spill_margin.saturating_sub(128 * MIB);
                self.budget_check_frames = 0;
            }
        }
        // The larger of the two answers to memory that did not fit.
        let fit_margin = self.pressure_margin.max(self.spill_margin);
        let check = self.budget_check_frames % 30 == 0;
        self.budget_check_frames += 1;
        if !check {
            return spill_collect;
        }
        let budget = runtime.get_device_memory_budget();
        self.retention_limit = 0;
        if budget <= 2 * GIB {
            return spill_collect;
        }
        let margin = (budget / 8).min(GIB);
        // The usage counted here leaves out the unused part of the allocator's
        // blocks, which the driver counts and a full heap cannot hand to a new
        // image (RX 7800 XT: 1.06 GiB of it, the whole margin, with the heap at
        // its budget for a minute before images stopped fitting). Reserve it
        // too: at once when it grows, slowly when it shrinks, so evicting images
        // (which leaves partly used blocks) does not chase the threshold down.
        let slack = runtime.get_device_memory_slack().min(1536 * MIB);
        self.slack_margin = if slack >= self.slack_margin {
            slack
        } else {
            self.slack_margin - (self.slack_margin - slack).min(16 * MIB)
        };
        let reserved = margin + fit_margin + self.slack_margin;
        self.critical_memory = budget - reserved.min(budget / 2);
        // The device's budget is not all the room there is: see HostCriticalMemory.
        // The usage is the driver's, which still counts images waiting to be freed.
        // `Common::GetProcessCommitRoom` knows it on Windows alone (memory_detect.cpp:222).
        let commit_room: Option<u64> = None;
        let host_critical = commit_room.map_or(u64::MAX, |commit_room| {
            host_critical_memory(runtime.get_device_memory_usage(), commit_room)
        });
        self.critical_memory = self.critical_memory.min(host_critical);
        self.retention_budget = retention_budget(self.retention_budget, budget);
        // Room for a scene change. With the retention limit only the block slack
        // under the budget, the old scene's images (all used in the last 150 frames)
        // filled the card, and the new scene's render targets went to host memory:
        // Splatoon Raiders at 1.5x on a 12 GB RTX 4070 SUPER (10.3 GB budget) spilled
        // 0.7 GB in 3 s and ~3 GB over 20 s, at 3-5 fps. Keep a fixed reserve on cards
        // whose budget can afford it, so the collector starts on the old scene before
        // the new one runs out of room. The spill margin is an answer to the same
        // thing after the fact, so the larger of the two applies.
        let burst_reserve = if self.retention_budget >= 8 * GIB { GIB } else { 0 };
        let room_margin =
            (fit_margin.max(burst_reserve) + self.slack_margin).min(self.retention_budget / 2);
        self.retention_limit = (self.retention_budget - room_margin).min(host_critical);
        self.expected_memory = self.critical_memory - margin.min(self.critical_memory / 2);
        self.apply_threshold_overrides(runtime);
        // An integrated GPU's budget is the share of system memory it is capped
        // to (4 or 6 GiB) so that textures don't fill RAM, but the usage compared
        // with the thresholds is everything in device memory. Ocarina's ~4 GB of
        // other allocations kept a Radeon 860M past critical with 1.3 GB of
        // images: deleting them all could not get under it, and the collector
        // recreated ~480 images a second, downloading ~70 with a GPU wait (#739).
        // There the share bounds the images: what isn't images is added to the
        // thresholds, up to the heap's own budget and the host's commit.
        // Only where the budget is a capped share: elsewhere both figures are
        // the driver's budget read twice, and the second read was sometimes the
        // larger one (RX 6650 XT). That raised critical from 4 to ~6 GiB for a
        // check and dropped it at the next, every second in Ocarina's market,
        // and each drop collected hundreds of MiB the game made again at once.
        let heap_budget = runtime.get_device_heap_memory_budget();
        let capped_share = heap_budget > budget && runtime.caps_device_memory_budget();
        if capped_share {
            let mut image_bytes = 0;
            for (_, image) in self.slot_images.iter() {
                image_bytes += Self::image_allocation_bytes(image);
                if image.has_scaled() {
                    image_bytes += Self::get_scaled_image_size_bytes(image);
                }
            }
            // The pool's host images are in the driver's usage: they are
            // images, not other memory (EDEN_NX2_IMAGE_POOL).
            image_bytes += runtime.pooled_image_bytes();
            let other_memory = self.total_used_memory.saturating_sub(image_bytes);
            let heap_critical = heap_budget - reserved.min(heap_budget / 2);
            let gap = self.critical_memory - self.expected_memory;
            let raised =
                (self.critical_memory + other_memory).min(heap_critical).min(host_critical);
            self.critical_memory = self.critical_memory.max(raised);
            self.expected_memory = self.critical_memory - gap.min(self.critical_memory / 2);
            // The retention floor is compared with the same usage, so it gets the
            // same raise: without it the usage stayed past the floor, and images
            // went after the mode's age instead of MinEvictionAge.
            let heap_room = heap_budget - room_margin.min(heap_budget / 2);
            self.retention_limit =
                (self.retention_limit + other_memory).min(heap_room).min(host_critical);
        }
        spill_collect
    }
