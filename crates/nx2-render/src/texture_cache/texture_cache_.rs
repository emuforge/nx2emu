//! `video_core/texture_cache/texture_cache.h` (upstream reference).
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

use nx2_mem::Pod;

use crate::buffer_cache::device_memory_manager::{DeviceTracker, MaxwellDeviceMemoryManager};
use crate::buffer_cache::nx2_async_readback::{DownloadLanding, RasterizerDownloadArea, Source};
use crate::buffer_cache::nx2_fast_draw;
use crate::cache_types::{
    CacheType, DAddr, DEVICE_PAGEBITS, DEVICE_PAGEMASK, DEVICE_PAGESIZE, GPUVAddr,
};
use crate::common::alignment::u64::align_up;
use crate::common::scratch_buffer::ScratchBuffer;
use crate::common::settings::{self, GpuUnswizzle, GpuUnswizzleChunk, GpuUnswizzleSize};
use crate::common::slot_vector::SlotVector;
use crate::common::thread_worker::ThreadWorker;
use crate::compatible_formats::is_view_compatible;
use crate::dirty_flags as dirty;
use crate::fermi_2d;
use crate::kepler_compute::KeplerCompute;
use crate::maxwell_3d::{Maxwell3D, SamplerBinding, window_origin};
use crate::maxwell_dma as dma;
use crate::memory_manager::MemoryManager;
use crate::page_filter::{ActivePageFilter, PageFilter};
use crate::renderer_vulkan::vk_staging_buffer_pool::StagingBufferRef;
use crate::renderer_vulkan::vk_texture_cache::{
    BufferType, Image, ImageAlloc, ImageView, Runtime, Sampler,
};
use crate::shader_environment::cityhash::city_hash64;
use crate::surface::{
    self, PixelFormat, SurfaceType, bytes_per_block, get_format_type, is_pixel_format_astc,
    is_pixel_format_bcn, pixel_format_from_render_target_format,
};
use crate::texture_cache::attachmentless_render_area::{
    AttachmentlessState, GuestScissor, attachmentless_render_area, next_attachmentless_size,
};
use crate::texture_cache::clear_targets::{
    CLEAR_ANY_SLOT, CLEAR_DEPTH_SLOT, clear_writes_first_layer, clear_writes_target,
};
use crate::texture_cache::conversion::{get_alias_conversion_format, make_image_copy_layers};
use crate::texture_cache::descriptor_table::DescriptorTable;
use crate::texture_cache::dirty_layers::{
    TakenDirtyLayers, dirty_layer_list, upload_compact_layers,
};
use crate::texture_cache::eviction_age::{eviction_age, retention_budget};
use crate::texture_cache::host_memory_limit::host_critical_memory;
use crate::texture_cache::host_mip_limits::host_mip_level_count;
use crate::texture_cache::image_base::{
    AliasedImage, ImageBase, ImageFlagBits, ImageMapView, NullImageParams, SAMPLING_CHANGE_SERIAL,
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
use crate::texture_cache::sampled_views::prepares_image;
use crate::texture_cache::samples_helper::samples_log2;
use crate::texture_cache::texture_cache_base::*;
use crate::texture_cache::types::*;
use crate::texture_cache::util::*;
use crate::texture_cache::writeback_ranges::{
    self, TickedRange, TickedRanges, append_landed, append_newer_landed, cap_page_records,
    keep_newer_bytes, merge_ranges, note_tick,
};
use crate::texture_cache::writeback_switches::{any_writeback_on, upload_stale, writeback_default};
use crate::textures::texture::{
    SwizzleSource, TICEntry, TSCEntry, TextureFilter, TextureMipmapFilter, texture_header_index,
    texture_pair,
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

fn is_newer_maxwell_write(image: &ImageBase, tick: u64) -> bool {
    !image.info.native_tiling
        && image.modification_tick > tick
        && (image.flags & ImageFlagBits::GpuModified).any()
        && (image.flags & (ImageFlagBits::Remapped | ImageFlagBits::GuestReplacedContents)).none()
}

fn stencil_op_is_keep(op: crate::maxwell_3d::regs::stencil_op::Op) -> bool {
    op == crate::maxwell_3d::regs::stencil_op::Op::Keep_D3D
        || op == crate::maxwell_3d::regs::stencil_op::Op::Keep_GL
}

fn stencil_can_write(regs: &crate::maxwell_3d::regs::Regs) -> bool {
    if regs.stencil_enable == 0 {
        return false;
    }
    let front = regs.stencil_front_mask != 0
        && (!stencil_op_is_keep(regs.stencil_front_op.fail)
            || !stencil_op_is_keep(regs.stencil_front_op.zfail)
            || !stencil_op_is_keep(regs.stencil_front_op.zpass));
    if front {
        return true;
    }
    regs.stencil_two_side_enable != 0
        && regs.stencil_back_mask != 0
        && (!stencil_op_is_keep(regs.stencil_back_op.fail)
            || !stencil_op_is_keep(regs.stencil_back_op.zfail)
            || !stencil_op_is_keep(regs.stencil_back_op.zpass))
}

fn depth_target_is_modified(regs: &crate::maxwell_3d::regs::Regs, is_clear: bool) -> bool {
    if is_clear {
        regs.clear_surface.z() != 0 || regs.clear_surface.s() != 0
    } else {
        regs.depth_write_enabled != 0 || stencil_can_write(regs)
    }
}

fn color_target_is_modified(
    regs: &crate::maxwell_3d::regs::Regs,
    index: usize,
    is_clear: bool,
) -> bool {
    if is_clear {
        let s = regs.clear_surface;
        (s.r() | s.g() | s.b() | s.a()) != 0 && s.rt() as usize == index
    } else {
        let mask = &regs.color_mask[if regs.color_mask_common != 0 { 0 } else { index }];
        (mask.r() | mask.g() | mask.b() | mask.a()) != 0
    }
}

/// Game-agnostic mode for Switch 2 hinted Maxwell-GOB texture layouts (`load_store_hint`):
/// - `0` / `off`: disabled (only BC7 and cube-arrays handled in `ImageInfo::from_tic`)
/// - `1` / `standard`: standard hinted Maxwell-GOB formats with full native GPU provenance tracking
/// - `all`: all single-sample block-linear hinted formats with native GPU provenance tracking
/// Controlled by `NX2EMU_HINTED_MAXWELL_GOB` (defaults to `1` / standard).
#[derive(Clone, Copy, PartialEq, Eq)]
enum HintedMaxwellGobMode {
    Off,
    Standard,
    AllFormats,
}

fn hinted_maxwell_gob_mode() -> HintedMaxwellGobMode {
    static MODE: std::sync::OnceLock<HintedMaxwellGobMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("NX2EMU_HINTED_MAXWELL_GOB").as_deref() {
        Ok("0") | Ok("off") | Ok("false") => HintedMaxwellGobMode::Off,
        Ok("all") | Ok("2") => HintedMaxwellGobMode::AllFormats,
        _ => HintedMaxwellGobMode::Standard,
    })
}

pub fn uses_hinted_maxwell_gob() -> bool {
    hinted_maxwell_gob_mode() != HintedMaxwellGobMode::Off
}

fn uses_all_format_hinted_maxwell_gob() -> bool {
    hinted_maxwell_gob_mode() == HintedMaxwellGobMode::AllFormats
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
    fn can_evict(
        &self,
        cache: &TextureCache,
        runtime: &Runtime<'_>,
        image_id: ImageId,
    ) -> Option<bool> {
        let image = &cache.slot_images[image_id];
        if (image.flags & ImageFlagBits::IsDecoding).any()
            || (self.evict_bad_overlaps && (image.flags & ImageFlagBits::BadOverlap).none())
        {
            return None;
        }
        if !self.aggressive_mode
            && !self.evict_old_costly
            && (image.flags & ImageFlagBits::CostlyLoad).any()
        {
            return None;
        }
        let must_download = TextureCache::is_downloadable(runtime, image)
            && (image.flags & ImageFlagBits::BadOverlap).none();
        if !self.high_priority_mode && must_download {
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
        cache.delete_image(runtime, image_id, immediate_delete);
    }

    fn flush_write_backs(&mut self, cache: &mut TextureCache, runtime: &mut Runtime<'_>) {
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
                let _landing =
                    DownloadLanding::new(landing_begin, landing_end, Source::TextureCache);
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
                    written = cache.write_back_image(
                        &image,
                        &entry.copies,
                        entry.map.mapped_span(),
                        &newer,
                    );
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
            Self::remove_image(cache, runtime, entry.image_id, false);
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
        image_id: ImageId,
    ) {
        let unswizzled_size_bytes = cache.slot_images[image_id].unswizzled_size_bytes as usize;
        if self.pending_write_back_bytes + unswizzled_size_bytes > MAX_WRITE_BACK_BATCH_BYTES {
            self.flush_write_backs(cache, runtime);
        }
        let image = &mut cache.slot_images[image_id];
        let copies = full_download_copies(&image.info);
        let map = runtime.download_staging_buffer(unswizzled_size_bytes, true);
        runtime.download_image(image, &map, &copies);
        self.pending_write_back_bytes += unswizzled_size_bytes;
        self.pending_freed_bytes +=
            if image.has_scaled() { TextureCache::get_scaled_image_size_bytes(image) } else { 0 }
                + TextureCache::image_memory_bytes(image);
        self.pending_write_backs.push(PendingWriteBack { image_id, copies, map });
    }

    fn cleanup(
        &mut self,
        cache: &mut TextureCache,
        runtime: &mut Runtime<'_>,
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
            self.flush_write_backs(cache, runtime);
            match self.can_evict(cache, runtime, image_id) {
                Some(download) => must_download = download,
                None => return false,
            }
        }
        self.num_iterations -= 1;
        if must_download {
            self.queue_write_back(cache, runtime, image_id);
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
                let map = runtime
                    .download_staging_buffer(slot_image.unswizzled_size_bytes as usize, true);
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
            Self::remove_image(cache, runtime, image_id, download_queued);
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
    fn collect(&mut self, cache: &mut TextureCache, runtime: &mut Runtime<'_>, age_override: u64) {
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
            if self.cleanup(cache, runtime, image_id) {
                break;
            }
        }
        cache.gc_candidates = gc_candidates;
        cache.gc_ordered = gc_ordered;
    }
}

impl TextureCache {
    pub fn new(runtime: &mut Runtime<'_>, device_memory: Arc<MaxwellDeviceMemoryManager>) -> Self {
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
            gpu_modified_page_filter: Arc::new(ActivePageFilter::new()),
            gpu_modified_page_counts: Default::default(),
            gpu_modified_ranges: Default::default(),
            bad_overlap_ids: Default::default(),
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
            async_overlap_page_filter: Arc::new(ActivePageFilter::new()),
            async_overlap_page_counts: Default::default(),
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
            rt_history: std::sync::Mutex::new(Vec::new()),
            rt_history_frame_tick: std::sync::atomic::AtomicU64::new(0),
            is_rescaling: false,
            depth_target_padded: false,
            render_target_clip: RenderTargetClip::default(),
            total_used_memory: 0,
            minimum_memory,
            expected_memory,
            critical_memory,
            max_scaled_extent: runtime.get_max_scaled_extent(),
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
        out_of_memory: bool,
        at_critical: bool,
    ) {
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
        if pass.ticks_to_destroy > bad_overlap_age && !self.bad_overlap_ids.is_empty() {
            self.bad_overlap_ids.retain(|&id, _| {
                self.slot_images.contains(id) && {
                    let img = &self.slot_images[id];
                    (img.flags & ImageFlagBits::Registered).any()
                        && (img.flags & ImageFlagBits::BadOverlap).any()
                }
            });
            if !self.bad_overlap_ids.is_empty() {
                pass.evict_bad_overlaps = true;
                pass.collect(self, runtime, bad_overlap_age);
                pass.evict_bad_overlaps = false;
            }
        }
        const OLD_AGE: u64 = 1800;
        if pass.high_priority_mode && self.frame_tick > OLD_AGE {
            pass.evict_old_costly = true;
            pass.collect(self, runtime, OLD_AGE);
            pass.evict_old_costly = false;
        }
        // Retain regular live textures longer while device memory sits comfortably below the
        // expected threshold so turning the camera does not evict and re-upload active scene textures.
        // Transient BadOverlap render targets are still collected above at mode_age.
        // Under comfortable VRAM headroom (age >= 900 frames / 15 s), scan every 8 frames so we
        // do not re-walk thousands of retained CostlyLoad/GpuModified textures every 16 ms frame.
        if !out_of_memory
            && !at_critical
            && !pass.high_priority_mode
            && self.retention_limit != 0
            && self.expected_memory != 0
            && self.total_used_memory < (self.expected_memory * 3) / 4
        {
            if (self.frame_tick & 7) == 0 {
                let age = pass.ticks_to_destroy.max(900);
                pass.collect(self, runtime, age);
            }
        } else {
            pass.collect(self, runtime, 0);
        }
        // A spill collect takes the aggressive pass only while the passes above freed nothing. What
        // they freed is known once their write-backs ran: one under a pending CPU write stays cached.
        if !out_of_memory {
            pass.flush_write_backs(self, runtime);
        }
        if out_of_memory
            || self.total_used_memory >= self.critical_memory
            || (at_critical && self.total_used_memory >= usage_at_start)
        {
            pass.configure(self, true);
            pass.collect(self, runtime, 0);
        }
        pass.flush_write_backs(self, runtime);
        // Host images kept for reuse (NX2EMU_IMAGE_POOL), after the collection: all of them when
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
                let (dl_cpu_addr, dl_size) = (download.cpu_addr, download.size);
                self.async_overlap_downloads.push_back(AsyncOverlapDownload {
                    gpu_tick,
                    gpu_addr: download.gpu_addr,
                    cpu_addr: dl_cpu_addr,
                    size: dl_size,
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
                if dl_size > 0 {
                    let first = dl_cpu_addr >> 12;
                    let last = dl_cpu_addr.wrapping_add(dl_size).wrapping_sub(1) >> 12;
                    self.async_overlap_page_counts.add_range(
                        &self.async_overlap_page_filter,
                        first,
                        last,
                    );
                }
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
            if size > 0 {
                let first = cpu_addr >> 12;
                let last = cpu_addr.wrapping_add(size).wrapping_sub(1) >> 12;
                self.async_overlap_page_counts.sub_range(
                    &self.async_overlap_page_filter,
                    first,
                    last,
                );
            }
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
        if source.guest_size_bytes > 0 {
            let first = source.cpu_addr >> 12;
            let last = source.cpu_addr.wrapping_add(source.guest_size_bytes).wrapping_sub(1) >> 12;
            self.async_overlap_page_counts.add_range(&self.async_overlap_page_filter, first, last);
        }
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
            if (image.flags & ImageFlagBits::GpuModified).none() && image.modification_tick <= tick
            {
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
            if download.cancelled
                || download_end <= cpu_addr
                || cpu_addr + size <= download.cpu_addr
            {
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
                let map =
                    runtime.download_staging_buffer(image.unswizzled_size_bytes as usize, true);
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
                if overlap.guest_size_bytes > 0 {
                    let first = overlap.cpu_addr >> 12;
                    let last =
                        overlap.cpu_addr.wrapping_add(overlap.guest_size_bytes).wrapping_sub(1)
                            >> 12;
                    self.async_overlap_page_counts.add_range(
                        &self.async_overlap_page_filter,
                        first,
                        last,
                    );
                }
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
        if (first_page..=last_page)
            .any(|page| self.overlap_writeback_ticks.get(&page) != Some(&image.modification_tick))
        {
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
        if self.stale_pages.count() == 0 && (!clear_native_order || self.native_order_pages.empty())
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
        if self.stale_pages.count() == 0 && (!clear_native_order || self.native_order_pages.empty())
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
    pub fn tick_frame(&mut self, runtime: &mut Runtime<'_>) {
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
        let live_usage =
            runtime.get_device_memory_usage().saturating_sub(pending_sentenced_bytes + pool_bytes);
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
        while self.retained_image_keepers.front().is_some_and(|keeper| runtime.is_free(keeper.tick))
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
            self.run_garbage_collector(runtime, out_of_memory, spill_collect);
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
        self.rt_history_frame_tick.store(self.frame_tick, Ordering::Release);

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
        // Switch 2 titles (native tiling) stream far more texture data than legacy Switch 1 thresholds
        // were tuned for: title 1's attract loop alone keeps ~5.3 GB resident, so the collector
        // sat in aggressive mode evicting decoded ASTC (and decoding it again). Total use is
        // measured from the driver, so collect only near the device budget instead.
        if !self.native_thresholds_applied
            && self.gpu_memory.as_ref().is_some_and(|memory| memory.uses_native_tiling())
        {
            self.native_thresholds_applied = true;
            let device_local = runtime.get_device_local_memory();
            self.critical_memory = self.critical_memory.max(device_local.wrapping_sub(256 * MIB));
            self.expected_memory = self.expected_memory.max(device_local.wrapping_sub(1280 * MIB));
            self.apply_threshold_overrides(runtime);
            self.native_critical_memory = self.critical_memory;
            self.native_expected_memory = self.expected_memory;
        }
        if !self.native_thresholds_applied {
            return false;
        }
        // Follow the driver's budget (re-read now and then): it shrinks when other programs use
        // VRAM (another game: 7.0 -> 6.4 GB), and collecting only past it means the driver pages
        // textures out. It is also the room to use: the conservative device memory figure is capped near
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
            // images, not other memory (NX2EMU_IMAGE_POOL).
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

    /// Applies what deleting images left in the channel (see `RenderTargetsDirty`) to the engine's flags.
    #[inline]
    fn apply_dirty_render_targets(&mut self, maxwell3d: &mut Maxwell3D) {
        let ch_dirty = &mut self.channel_storage[self.current_channel_id].dirty;
        if !ch_dirty.render_targets
            && !ch_dirty.zeta_buffer
            && ch_dirty.color_buffers == [false; NUM_RT]
        {
            return;
        }
        let dirty = std::mem::take(ch_dirty);
        let flags = &mut maxwell3d.dirty.flags;
        flags.or_bit(dirty::RenderTargets as usize, dirty.render_targets);
        for (rt, color_buffer) in dirty.color_buffers.into_iter().enumerate() {
            flags.or_bit(dirty::ColorBuffer0 as usize + rt, color_buffer);
        }
        flags.or_bit(dirty::ZetaBuffer as usize, dirty.zeta_buffer);
    }

    /// Return a reference to the given image view id. `GetImageView(ImageViewId)`
    #[inline(always)]
    pub fn get_image_view(&self, id: ImageViewId) -> &ImageView {
        &self.slot_image_views[id]
    }

    pub fn get_image_view_mut(&mut self, id: ImageViewId) -> &mut ImageView {
        &mut self.slot_image_views[id]
    }

    /// Get the image view from the graphics descriptor table in the specified index: `GetImageView(u32)`, its id.
    pub fn get_image_view_index(&mut self, runtime: &mut Runtime<'_>, index: u32) -> ImageViewId {
        // Not compute!
        self.visit_image_view(runtime, index, false)
    }

    pub fn get_image(&self, id: ImageId) -> &Image {
        &self.slot_images[id]
    }

    pub fn get_image_mut(&mut self, id: ImageId) -> &mut Image {
        &mut self.slot_images[id]
    }

    /// Mark a storage image view's image as written, its shaders' writes with it.
    pub fn mark_storage_write(&mut self, id: ImageViewId) {
        let view: &ImageViewBase = &self.slot_image_views[id];
        let (image_id, range) = (view.image_id, view.range);
        if !image_id.is_valid() {
            return;
        }
        let levels_before = self.slot_images[image_id].storage_written_levels;
        self.mark_modification(image_id);
        note_storage_write(&mut self.slot_images[image_id], levels_before, &range);
    }

    /// Whether only shaders wrote what the view reads, so a barrier on it finds nothing else.
    pub fn storage_view_holds_shader_writes(&self, id: ImageViewId) -> bool {
        let view: &ImageViewBase = &self.slot_image_views[id];
        !view.image_id.is_valid()
            || holds_storage_writes(&self.slot_images[view.image_id], &view.range)
    }

    fn view_range_key(&mut self, views: &[ImageViewInOut], key: u64) -> u64 {
        if key != 0 {
            return key;
        }
        self.view_range_scratch.clear();
        self.view_range_scratch.extend(views.iter().map(|view| view.index));
        let bytes: Vec<u8> =
            self.view_range_scratch.iter().flat_map(|index| index.to_le_bytes()).collect();
        city_hash64(&bytes) | 1
    }

    /// The views of a range kept by keep_image_view_range, and its fill serial, when every one of them is still good this
    /// frame; the ids are written to `views`.
    pub fn reuse_image_view_range(
        &mut self,
        views: &mut [ImageViewInOut],
        key: u64,
    ) -> Option<(Arc<Vec<ImageViewInOut>>, u64)> {
        let keyed = key != 0;
        let range_key = self.view_range_key(views, key);
        let gpu_memory = self.gpu_memory();
        let current_channel_id = self.current_channel_id;
        let kept = self.kept_view_ranges.get(&range_key)?;
        let image_table = &mut self.channel_storage[current_channel_id].graphics_image_table;
        if kept.sampling_serial.is_none()
            || kept.frame != self.frame_tick
            || kept.removal_serial != self.image_view_removal_serial
            || kept.epoch != self.scale_epoch
            || kept.image_table != Some(current_channel_id)
            || kept.image_changes != image_table.changes
            || kept.memory != Some(gpu_memory.get_id())
            || kept.ids.len() != views.len()
            || (!keyed && kept.indices != self.view_range_scratch)
            || !image_table.matches_snapshot(&gpu_memory, &kept.headers)
        {
            return None;
        }
        let sampling_serial = SAMPLING_CHANGE_SERIAL.load(Ordering::Relaxed);
        if kept.sampling_serial != Some(sampling_serial) {
            if self.sampled_views_change(&kept.distinct) {
                return None;
            }
            self.kept_view_ranges.get_mut(&range_key)?.sampling_serial = Some(sampling_serial);
        }
        let kept = &self.kept_view_ranges[&range_key];
        for (view, &id) in views.iter_mut().zip(&kept.ids) {
            view.id = id;
        }
        Some((kept.distinct.clone(), kept.fill_serial))
    }

    pub fn capture_graphics_images(
        &self,
        views: &[ImageViewInOut],
        snapshot: &mut ImageSnapshot,
    ) -> bool {
        let table = &self.channel_state().graphics_image_table;
        let native_tiling = self.gpu_memory().uses_native_tiling();
        let mut stack_indices = [0u32; 32];
        let mut heap_indices = Vec::new();
        let indices: &mut [u32] = if views.len() <= stack_indices.len() {
            &mut stack_indices[..views.len()]
        } else {
            heap_indices.resize(views.len(), 0);
            &mut heap_indices
        };
        for (slot, view) in indices.iter_mut().zip(views) {
            if native_tiling && view.id.is_valid() {
                let image_id = self.slot_image_views[view.id].image_id;
                if image_id.is_valid() && self.slot_images[image_id].info.maxwell_gob_layout {
                    snapshot.valid = false;
                    return false;
                }
            }
            let idx = texture_header_index(view.index, table.current_limit);
            if table.contains_index(idx) && table.bound_ids[idx as usize] != view.id {
                snapshot.valid = false;
                return false;
            }
            *slot = idx;
        }
        table.capture_snapshot(indices, snapshot);
        snapshot.valid
    }

    /// Keeps the range for reuse_image_view_range, and gives its distinct views and its fill serial.
    pub fn keep_image_view_range(
        &mut self,
        views: &[ImageViewInOut],
        key: u64,
    ) -> (Arc<Vec<ImageViewInOut>>, u64) {
        let keyed = key != 0;
        let range_key = self.view_range_key(views, key);
        if self.kept_view_ranges.len() >= 256 && !self.kept_view_ranges.contains_key(&range_key) {
            // Ranges of this frame stay: the draw being configured may point at them.
            let frame_tick = self.frame_tick;
            self.kept_view_ranges.retain(|_, kept| kept.frame == frame_tick);
        }
        let gpu_memory = self.gpu_memory();
        let mut kept = self.kept_view_ranges.remove(&range_key).unwrap_or_default();
        kept.indices.clear();
        if !keyed {
            kept.indices.extend_from_slice(&self.view_range_scratch);
        }
        kept.ids.clear();
        self.view_header_scratch.clear();
        let image_table = &self.channel_storage[self.current_channel_id].graphics_image_table;
        let mut all_bound = true;
        for view in views {
            kept.ids.push(view.id);
            let index = texture_header_index(view.index, image_table.current_limit);
            self.view_header_scratch.push(index);
            all_bound &= !image_table.contains_index(index)
                || image_table.bound_ids[index as usize] == view.id;
        }
        image_table.capture_snapshot(&mut self.view_header_scratch, &mut kept.headers);
        kept.headers.valid &= all_bound;
        let image_changes = image_table.changes;
        let mut distinct = views.to_vec();
        distinct.sort_by_key(|view| view.id.index);
        distinct.dedup_by_key(|view| view.id);
        kept.frame = self.frame_tick;
        let sampling_serial = SAMPLING_CHANGE_SERIAL.load(Ordering::Relaxed);
        let native_gob = gpu_memory.uses_native_tiling()
            && distinct.iter().any(|view| {
                let image_id = if view.id.is_valid() {
                    self.slot_image_views[view.id].image_id
                } else {
                    ImageId::default()
                };
                image_id.is_valid() && self.slot_images[image_id].info.maxwell_gob_layout
            });
        kept.sampling_serial = if native_gob || self.sampled_views_change(&distinct) {
            None
        } else {
            Some(sampling_serial)
        };
        kept.distinct = Arc::new(distinct);
        kept.removal_serial = self.image_view_removal_serial;
        kept.image_changes = image_changes;
        kept.epoch = self.scale_epoch;
        kept.image_table = Some(self.current_channel_id);
        kept.memory = Some(gpu_memory.get_id());
        self.next_fill_serial += 1;
        kept.fill_serial = self.next_fill_serial;
        let result = (kept.distinct.clone(), kept.fill_serial);
        self.kept_view_ranges.insert(range_key, kept);
        result
    }
}

/// FillImageViews' table of the image views one pass visited, by texture header index.
struct FillImageViewsTable {
    stamps: Box<[u32]>,
    keys: Box<[u32]>,
    ids: Box<[ImageViewId]>,
    stamp: u32,
}

impl FillImageViewsTable {
    const SIZE: usize = 16384;

    fn new() -> Self {
        Self {
            stamps: vec![0; Self::SIZE].into(),
            keys: vec![0; Self::SIZE].into(),
            ids: vec![ImageViewId::default(); Self::SIZE].into(),
            stamp: 0,
        }
    }
}

thread_local! {
    /// `visit_table` of FillImageViews. It is taken out while a pass runs.
    static VISIT_TABLE: std::cell::RefCell<Option<FillImageViewsTable>> =
        const { std::cell::RefCell::new(None) };
}

impl TextureCache {
    /// Fill image_view_ids with the graphics images in indices
    pub fn fill_graphics_image_views(
        &mut self,
        runtime: &mut Runtime<'_>,
        views: &mut [ImageViewInOut],
        has_blacklists: bool,
    ) {
        self.fill_image_views(runtime, views, false, has_blacklists);
    }

    /// Fill image_view_ids with the compute images in indices
    pub fn fill_compute_image_views(
        &mut self,
        runtime: &mut Runtime<'_>,
        views: &mut [ImageViewInOut],
    ) {
        self.fill_image_views(runtime, views, true, true);
    }

    fn image_table_mut(&mut self, compute: bool) -> &mut DescriptorTable<TICEntry, ImageViewId> {
        let channel = &mut self.channel_storage[self.current_channel_id];
        if compute { &mut channel.compute_image_table } else { &mut channel.graphics_image_table }
    }

    fn sampler_table_mut(&mut self, compute: bool) -> &mut DescriptorTable<TSCEntry, SamplerId> {
        let channel = &mut self.channel_storage[self.current_channel_id];
        if compute {
            &mut channel.compute_sampler_table
        } else {
            &mut channel.graphics_sampler_table
        }
    }

    fn fill_image_views(
        &mut self,
        runtime: &mut Runtime<'_>,
        views: &mut [ImageViewInOut],
        compute: bool,
        blacklist: bool,
    ) {
        let gpu_memory = self.gpu_memory();
        let native_tiling = gpu_memory.uses_native_tiling();
        // Large lists repeat few textures many times (Kirby Air Riders binds 4,096 elements of ~410
        // textures to every draw): each index is visited once a pass, as a repeat right after it was.
        let mut table = None;
        if views.len() >= 64 && views.len() <= FillImageViewsTable::SIZE / 2 {
            table = Some(
                VISIT_TABLE
                    .with(|table| table.borrow_mut().take())
                    .unwrap_or_else(FillImageViewsTable::new),
            );
        }
        let mut has_blacklisted = false;
        loop {
            self.has_deleted_images = false;
            if blacklist {
                has_blacklisted = false;
            }
            self.image_table_mut(compute).prepare_read(&gpu_memory);
            if let Some(table) = &mut table {
                table.stamp = table.stamp.wrapping_add(1);
                if table.stamp == 0 {
                    table.stamps.fill(0);
                    table.stamp = 1;
                }
            }
            let mut previous: Option<ImageViewInOut> = None;
            for view in views.iter_mut() {
                // An element repeating one visited before (a handle table holding one shadow map in
                // many elements, say) is the same view: visiting it again only prepares it again.
                // Not once this pass has deleted image views (scaling an image down below does):
                // that view may have gone with them.
                if let Some(previous) = previous
                    .filter(|previous| previous.index == view.index && !self.has_deleted_images)
                {
                    view.id = previous.id;
                } else if let Some(table) = table.as_mut().filter(|_| !self.has_deleted_images) {
                    let mut slot = (view.index.wrapping_mul(0x9E37_79B1) >> 18) as usize;
                    while table.stamps[slot] == table.stamp && table.keys[slot] != view.index {
                        slot = (slot + 1) & (FillImageViewsTable::SIZE - 1);
                    }
                    if table.stamps[slot] == table.stamp {
                        view.id = table.ids[slot];
                    } else {
                        if self.image_table_mut(compute).invalidated {
                            self.image_table_mut(compute).prepare_read(&gpu_memory);
                        }
                        view.id = self.visit_image_view_prepared(
                            runtime,
                            &gpu_memory,
                            view.index,
                            compute,
                            native_tiling,
                        );
                        if !self.has_deleted_images {
                            table.stamps[slot] = table.stamp;
                            table.keys[slot] = view.index;
                            table.ids[slot] = view.id;
                        }
                    }
                } else {
                    if self.image_table_mut(compute).invalidated {
                        self.image_table_mut(compute).prepare_read(&gpu_memory);
                    }
                    view.id = self.visit_image_view_prepared(
                        runtime,
                        &gpu_memory,
                        view.index,
                        compute,
                        native_tiling,
                    );
                }
                previous = Some(*view);
                if blacklist && view.blacklist && view.id != NULL_IMAGE_VIEW_ID {
                    let image_id = self.slot_image_views[view.id].image_id;
                    if image_id == NULL_IMAGE_ID {
                        continue;
                    }
                    has_blacklisted |= self.scale_down(runtime, image_id);
                    self.slot_images[image_id].scale_rating = 0;
                }
            }
            if !(self.has_deleted_images || (blacklist && has_blacklisted)) {
                break;
            }
        }
        if table.is_some() {
            VISIT_TABLE.with(|slot| *slot.borrow_mut() = table);
        }
    }

    fn via_header_index(maxwell3d: &Maxwell3D) -> bool {
        maxwell3d.regs.sampler_binding == SamplerBinding::ViaHeaderBinding
    }

    /// `std::memcmp` of what lies at a device address that stands for a host pointer with an entry read before.
    /// Whether the value is in guest memory, in one page.
    fn host_holds<T: Pod + PartialEq>(
        memory: &MaxwellDeviceMemoryManager,
        host: Option<DAddr>,
        expected: &T,
    ) -> bool {
        host.is_some_and(|host| memory.read_in_page::<T>(host) == *expected)
    }

    /// Whether the memo's ids are still what the draw's handles resolve to.
    pub fn texture_memo_still_holds(
        &self,
        maxwell3d: &Maxwell3D,
        memo: &SampledTextureMemo,
        handle_addresses: &[GPUVAddr],
    ) -> bool {
        let image_table = &self.channel_state().graphics_image_table;
        let sampler_table = &self.channel_state().graphics_sampler_table;
        let gpu_memory = self.gpu_memory();
        if !memo.valid
            || memo.memory != Some(gpu_memory.get_id())
            || memo.image_table != Some(self.current_channel_id)
            || memo.image_changes != image_table.changes
            || memo.sampler_changes != sampler_table.changes
            || memo.via_header_index != Self::via_header_index(maxwell3d)
            || memo.entries.len() != handle_addresses.len()
            || memo.host_serial != gpu_memory.host_pointer_serial()
        {
            return false;
        }
        let memory = gpu_memory.memory();
        // The bytes the ids came from are what they were: the handle words, then the texture and
        // sampler descriptors they select. Also verify per-slot TIC eviction hasn't cleared the view.
        memo.entries.iter().zip(handle_addresses).all(|(entry, &handle_address)| {
            entry.handle_address == handle_address
                && Self::host_holds(memory, entry.handle_host, &entry.raw)
                && image_table.bound_ids.get(entry.tic_index as usize) == Some(&entry.view)
                && Self::host_holds(memory, entry.tic_host, &entry.tic.raw)
                && Self::host_holds(memory, entry.tsc_host, &entry.tsc.raw)
        })
    }

    /// The part of preparing an image for sampling that is left when nothing of it changes.
    #[inline]
    fn touch_or_prepare_image(&mut self, runtime: &mut Runtime<'_>, image_id: ImageId) {
        let image = &mut self.slot_images[image_id];
        if self.prepare_log.is_none()
            && (image.flags & ImageFlagBits::CpuModified).none()
            && image.aliased_images.is_empty()
        {
            if image.last_lru_tick != self.frame_tick {
                image.last_lru_tick = self.frame_tick;
                self.lru_cache.touch(image.lru_index, self.frame_tick);
            }
        } else {
            self.prepare_image(runtime, image_id, false, false);
        }
    }

    /// Resolves a draw's sampled textures from its pipeline's memo, preparing their images as
    /// fill_graphics_image_views would; false when the memo does not hold.
    pub fn resolve_memoized_textures(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        memo: &mut SampledTextureMemo,
        handle_addresses: &[GPUVAddr],
        views: &mut [ImageViewInOut],
        samplers: &mut [SamplerId],
    ) -> bool {
        if views.len() != handle_addresses.len()
            || samplers.len() != handle_addresses.len()
            || !self.texture_memo_still_holds(maxwell3d, memo, handle_addresses)
        {
            return false;
        }
        self.has_deleted_images = false;
        let mut prev_view = NULL_IMAGE_VIEW_ID;
        for (i, entry) in memo.entries.iter().enumerate() {
            views[i] = ImageViewInOut { index: entry.view_index, blacklist: false, id: entry.view };
            samplers[i] = entry.sampler;
            if entry.view == prev_view && !self.has_deleted_images {
                continue;
            }
            prev_view = entry.view;
            if prepares_image(&self.slot_image_views, entry.view) {
                let image_id = self.slot_image_views[entry.view].image_id;
                self.touch_or_prepare_image(runtime, image_id);
            }
        }
        if self.has_deleted_images {
            // Preparing an image deleted others: the full path resolves the views again.
            memo.valid = false;
            return false;
        }
        true
    }

    /// Fills the memo from a draw the full path resolved (memo.valid says whether it could).
    pub fn memoize_textures(
        &mut self,
        maxwell3d: &Maxwell3D,
        memo: &mut SampledTextureMemo,
        reads: &[TextureHandleRead],
        views: &[ImageViewInOut],
        samplers: &[SamplerId],
    ) {
        memo.valid = false;
        memo.entries.clear();
        let gpu_memory = self.gpu_memory();
        let image_table = &self.channel_state().graphics_image_table;
        let sampler_table = &self.channel_state().graphics_sampler_table;
        if image_table.invalidated
            || sampler_table.invalidated
            || reads.len() != views.len()
            || reads.len() != samplers.len()
        {
            return;
        }
        let via_header_index = Self::via_header_index(maxwell3d);
        let native_tiling = gpu_memory.uses_native_tiling();
        let memory = gpu_memory.memory();
        // The descriptors are read through one host page each (see DescriptorTable::Read).
        let mut pages = [(u64::MAX, None); 3];
        let mut host_of = |kind: usize, address: GPUVAddr, size: u64| {
            let (page, offset) = (address >> DEVICE_PAGEBITS, address & DEVICE_PAGEMASK);
            if offset + size > DEVICE_PAGESIZE {
                return None;
            }
            // A draw's handles mostly lie in one page, and so do their descriptors.
            if pages[kind].0 != page {
                pages[kind] = (page, gpu_memory.get_pointer(address - offset));
            }
            pages[kind].1.map(|host| host + offset)
        };
        for ((read, view), &sampler) in reads.iter().zip(views).zip(samplers) {
            let (view_index, sampler_index) = texture_pair(read.raw, via_header_index);
            let tic_index = texture_header_index(view_index, image_table.current_limit);
            if !view.id.is_valid()
                || !sampler.is_valid()
                || !image_table.contains_index(tic_index)
                || !sampler_table.contains_index(sampler_index)
            {
                return;
            }
            // A view still waiting for its bytes (a deferred lookup, or a bound view returned as
            // null until they land) must be looked up again on the next draw, not kept.
            if !image_table.has_read(tic_index)
                || (view.id == NULL_IMAGE_VIEW_ID
                    && image_table.bound_ids[tic_index as usize] != NULL_IMAGE_VIEW_ID)
            {
                return;
            }
            let image_id = self.slot_image_views[view.id].image_id;
            if native_tiling
                && image_id.is_valid()
                && self.slot_images[image_id].info.maxwell_gob_layout
            {
                return;
            }
            let entry = SampledTextureMemoEntry {
                handle_address: read.address,
                handle_host: host_of(0, read.address, 4),
                tic_host: host_of(1, image_table.current_gpu_addr + u64::from(tic_index) * 32, 32),
                tsc_host: host_of(
                    2,
                    sampler_table.current_gpu_addr + u64::from(sampler_index) * 32,
                    32,
                ),
                tic: image_table.descriptors[tic_index as usize],
                tsc: sampler_table.descriptors[sampler_index as usize],
                raw: read.raw,
                view_index,
                tic_index,
                view: view.id,
                sampler,
            };
            if !Self::host_holds(memory, entry.handle_host, &entry.raw)
                || !Self::host_holds(memory, entry.tic_host, &entry.tic.raw)
                || !Self::host_holds(memory, entry.tsc_host, &entry.tsc.raw)
            {
                memo.entries.clear();
                return;
            }
            memo.entries.push(entry);
        }
        memo.memory = Some(gpu_memory.get_id());
        memo.image_table = Some(self.current_channel_id);
        memo.host_serial = gpu_memory.host_pointer_serial();
        memo.image_changes = image_table.changes;
        memo.sampler_changes = sampler_table.changes;
        memo.via_header_index = via_header_index;
        memo.valid = true;
    }

    /// Handle feedback loops during draws.
    pub fn check_feedback_loop(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        views: &[ImageViewInOut],
        bound_view_serial: u64,
        skip_depth_barrier: bool,
    ) {
        if !settings::values.barrier_feedback_loops {
            return;
        }
        let regs = &maxwell3d.regs;
        let writes_depth_stencil = regs.depth_write_enabled != 0 || stencil_can_write(regs);
        self.barrier_feedback_loop(runtime, views, bound_view_serial, skip_depth_barrier);
        if writes_depth_stencil {
            self.feedback_depth_dirty = true;
        }
    }

    /// Fast path for `check_feedback_loop` when the caller already verified for the current
    /// `(render_targets_serial, image_view_removal_serial)` that none of the draw's sampled views
    /// alias the active depth render target. Preserves exact `feedback_depth_dirty` state without
    /// rescanning `slot_image_views`.
    #[inline]
    pub fn check_feedback_loop_known_no_depth(&mut self, maxwell3d: &Maxwell3D) {
        if !settings::values.barrier_feedback_loops {
            return;
        }
        if self.render_targets_serial != self.feedback_render_targets_serial {
            self.feedback_depth_dirty = true;
            self.feedback_render_targets_serial = self.render_targets_serial;
        }
        let regs = &maxwell3d.regs;
        if regs.depth_write_enabled != 0 || stencil_can_write(regs) {
            self.feedback_depth_dirty = true;
        }
    }

    /// Classifies in one pass whether `views` contains any view aliasing the active depth render
    /// target (`samples_depth_rt`, excluding the depth attachment view itself, matching
    /// `barrier_feedback_loop`) and whether any view aliases any active render target
    /// (`samples_any_rt`, matching `samples_render_target`).
    pub fn classify_rt_sampling(&self, views: &[ImageViewInOut]) -> (bool, bool) {
        let depth_valid = self.rt_depth_image_id.is_valid();
        let active_mask = self.rt_active_mask;
        if !depth_valid && active_mask == 0 {
            return (false, false);
        }
        let depth_active = active_mask & (1 << NUM_RT) != 0;
        let depth_view_id = self.render_targets.depth_buffer_id;
        let mut samples_depth = false;
        let mut samples_any = false;
        for view in views {
            if !view.id.is_valid() {
                continue;
            }
            let image_id = self.slot_image_views[view.id].image_id;
            if depth_valid && view.id != depth_view_id && image_id == self.rt_depth_image_id {
                samples_depth = true;
            }
            if !samples_any && active_mask != 0 {
                if (depth_active && image_id == self.rt_depth_image_id)
                    || (0..NUM_RT)
                        .any(|i| active_mask & (1 << i) != 0 && image_id == self.rt_image_id[i])
                {
                    samples_any = true;
                }
            }
            if samples_depth && samples_any {
                break;
            }
        }
        (samples_depth, samples_any)
    }

    /// The body of CheckFeedbackLoop, whose scope exit marks the depth as dirty.
    fn barrier_feedback_loop(
        &mut self,
        runtime: &mut Runtime<'_>,
        views: &[ImageViewInOut],
        bound_view_serial: u64,
        skip_depth_barrier: bool,
    ) {
        let views_retired = bound_view_serial != self.image_view_removal_serial;
        if self.render_targets_serial != self.feedback_render_targets_serial || views_retired {
            self.feedback_depth_dirty = true;
            self.feedback_render_targets_serial = self.render_targets_serial;
        }
        if skip_depth_barrier
            || !self.feedback_depth_dirty
            || !self.rt_depth_image_id.is_valid()
            || views.is_empty()
        {
            return;
        }
        // Render-target preparation can erase or reuse slots after we bind the descriptors.
        if !views_retired {
            let samples_depth = views.iter().any(|view| {
                view.id.is_valid()
                    && view.id != self.render_targets.depth_buffer_id
                    && self.slot_image_views[view.id].image_id == self.rt_depth_image_id
            });
            if !samples_depth || self.rt_image_id.contains(&self.rt_depth_image_id) {
                return;
            }
        }
        runtime.barrier_feedback_loop();
        self.feedback_depth_dirty = false;
    }

    /// Whether one of the views reads an image bound as a render target.
    pub fn samples_render_target(&self, views: &[ImageViewInOut]) -> bool {
        if self.rt_active_mask == 0 {
            return false;
        }
        let depth_active = self.rt_active_mask & (1 << NUM_RT) != 0;
        views.iter().filter(|view| view.id.is_valid()).any(|view| {
            let image_id = self.slot_image_views[view.id].image_id;
            (depth_active && image_id == self.rt_depth_image_id)
                || (0..NUM_RT)
                    .any(|i| self.rt_active_mask & (1 << i) != 0 && image_id == self.rt_image_id[i])
        })
    }

    /// Prepares the graphics sampler descriptor table once before a batch of `get_sampler_id_prepared`
    /// lookups in a draw, avoiding per-sampler atomic serial checks.
    #[inline]
    pub fn prepare_graphics_sampler_table(&mut self) {
        let gpu_memory = self.gpu_memory.as_deref().expect("a channel is bound");
        self.channel_storage[self.current_channel_id]
            .graphics_sampler_table
            .prepare_read(gpu_memory);
    }

    /// Get the sampler id from a prepared graphics or compute descriptor table.
    #[inline]
    pub fn get_sampler_id_prepared(
        &mut self,
        runtime: &mut Runtime<'_>,
        index: u32,
        compute: bool,
    ) -> SamplerId {
        let gpu_memory = self.gpu_memory.as_deref().expect("a channel is bound");
        let channel = &mut self.channel_storage[self.current_channel_id];
        let table = if compute {
            &mut channel.compute_sampler_table
        } else {
            &mut channel.graphics_sampler_table
        };
        if !table.contains_index(index) {
            return NULL_SAMPLER_ID;
        }
        if let Some(descriptor) = table.read_if_changed_prepared(gpu_memory, index) {
            let id = self.find_sampler(runtime, &descriptor, compute);
            self.sampler_table_mut(compute).bound_ids[index as usize] = id;
            return id;
        }
        table.bound_ids[index as usize]
    }

    /// Get the sampler id from the graphics or compute descriptor table in the specified index
    #[inline]
    pub fn get_sampler_id(
        &mut self,
        runtime: &mut Runtime<'_>,
        index: u32,
        compute: bool,
    ) -> SamplerId {
        let gpu_memory = self.gpu_memory.as_deref().expect("a channel is bound");
        let channel = &mut self.channel_storage[self.current_channel_id];
        let table = if compute {
            &mut channel.compute_sampler_table
        } else {
            &mut channel.graphics_sampler_table
        };
        if !table.contains_index(index) {
            return NULL_SAMPLER_ID;
        }
        if let Some(descriptor) = table.read_if_changed(gpu_memory, index) {
            let id = self.find_sampler(runtime, &descriptor, compute);
            self.sampler_table_mut(compute).bound_ids[index as usize] = id;
            return id;
        }
        table.bound_ids[index as usize]
    }

    /// `GetSampler(SamplerId)`
    pub fn get_sampler(&self, id: SamplerId) -> &Sampler {
        if !self.slot_samplers.contains(id) {
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
                log_error!("Invalid sampler id {:#x}, using the null sampler", id.index);
            }
            return &self.slot_samplers[NULL_SAMPLER_ID];
        }
        &self.slot_samplers[id]
    }

    /// Refresh the state for graphics or compute image view and sampler descriptors
    #[inline]
    pub fn synchronize_descriptors(
        &mut self,
        maxwell3d: &Maxwell3D,
        kepler_compute: &KeplerCompute,
        compute: bool,
    ) {
        if compute {
            let linked_tsc = kepler_compute.launch_description.linked_tsc();
            let tic_limit = kepler_compute.regs.tic.limit;
            self.synchronize_compute_descriptors(&ComputePools {
                tic: kepler_compute.regs.tic.address(),
                tic_limit,
                tsc: kepler_compute.regs.tsc.address(),
                tsc_limit: if linked_tsc { tic_limit } else { kepler_compute.regs.tsc.limit },
                linked_tsc,
            });
        } else {
            let regs = &maxwell3d.regs;
            let linked_tsc = Self::via_header_index(maxwell3d);
            let tic_limit = regs.tex_header.limit;
            let tsc_limit = if linked_tsc { tic_limit } else { regs.tex_sampler.limit };
            let channel = self.channel_state_mut();
            let mut bindings_changed =
                channel.graphics_sampler_table.synchronize(regs.tex_sampler.address(), tsc_limit);
            bindings_changed |=
                channel.graphics_image_table.synchronize(regs.tex_header.address(), tic_limit);
            if bindings_changed {
                self.churn.refreshes += 1;
            }
        }
    }

    pub fn synchronize_compute_descriptors(&mut self, pools: &ComputePools) {
        let channel = self.channel_state_mut();
        let mut bindings_changed =
            channel.compute_sampler_table.synchronize(pools.tsc, pools.tsc_limit);
        bindings_changed |= channel.compute_image_table.synchronize(pools.tic, pools.tic_limit);
        if bindings_changed {
            self.churn.refreshes += 1;
        }
    }

    /// Refresh the state for the render targets' images, and scale them together; whether they are scaled.
    pub fn rescale_render_targets(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
    ) -> bool {
        /// What `check_image_rescale` and `check_rescale` capture.
        struct Check {
            scale_rating: u32,
            any_rescaled: bool,
            can_rescale: bool,
        }
        impl Check {
            fn image(&mut self, cache: &mut TextureCache, image_id: ImageId) -> ImageId {
                if !image_id.is_valid() {
                    return CORRUPT_ID;
                }
                self.can_rescale &= cache.image_can_rescale(image_id);
                let image = &cache.slot_images[image_id];
                self.any_rescaled |= (image.flags & ImageFlagBits::Rescaled).any()
                    || get_format_type(image.info.format) != SurfaceType::ColorTexture;
                self.scale_rating =
                    self.scale_rating.max(if image.scale_tick <= cache.frame_tick {
                        image.scale_rating + 1
                    } else {
                        image.scale_rating
                    });
                image_id
            }

            fn view(&mut self, cache: &mut TextureCache, view_id: ImageViewId) -> ImageId {
                if view_id != NULL_IMAGE_VIEW_ID && view_id.is_valid() {
                    let image_id = cache.slot_image_views[view_id].image_id;
                    self.image(cache, image_id)
                } else {
                    CORRUPT_ID
                }
            }
        }

        let mut scale_rating;
        let mut rescaled;
        let mut tmp_color_images = [ImageId::default(); NUM_RT];
        let mut tmp_depth_image;
        let clip = maxwell3d.regs.surface_clip;
        let clip_moved = Self::use_padded_target_widths()
            && self.render_target_clip.update(clip.x() + clip.width());
        loop {
            self.apply_dirty_render_targets(maxwell3d);
            let flags = &mut maxwell3d.dirty.flags;
            flags.clear(dirty::RenderTargets as usize);

            self.has_deleted_images = false;
            // Render target control is used on all render targets, so force look ups when this one is
            // up
            let force = flags.take(dirty::RenderTargetControl as usize);

            let mut check = Check { scale_rating: 0, any_rescaled: false, can_rescale: true };
            let mut pending_color = [PendingRenderTarget::default(); NUM_RT];
            let mut pending_depth = PendingRenderTarget::default();
            for index in 0..NUM_RT {
                self.apply_dirty_render_targets(maxwell3d);
                let flag = dirty::ColorBuffer0 as usize + index;
                if maxwell3d.dirty.flags.get(flag) || force || clip_moved {
                    maxwell3d.dirty.flags.clear(flag);
                    let cached_view = self.find_color_buffer_pending(
                        runtime,
                        maxwell3d,
                        index,
                        &mut pending_color[index],
                    );
                    if pending_color[index].image_id.is_valid() {
                        tmp_color_images[index] = check.image(self, pending_color[index].image_id);
                        continue;
                    }
                    self.bind_render_target(index, cached_view);
                }
                let color_buffer_id = self.render_targets.color_buffer_ids[index];
                tmp_color_images[index] = check.view(self, color_buffer_id);
            }
            self.apply_dirty_render_targets(maxwell3d);
            // The surface clip, which a padded depth target's size depends on, has no flag of its own.
            let flag = dirty::ZetaBuffer as usize;
            tmp_depth_image = 'depth: {
                if maxwell3d.dirty.flags.get(flag)
                    || force
                    || clip_moved
                    || self.depth_target_padded
                {
                    maxwell3d.dirty.flags.clear(flag);
                    let cached_view =
                        self.find_depth_buffer_pending(runtime, maxwell3d, &mut pending_depth);
                    if pending_depth.image_id.is_valid() {
                        break 'depth check.image(self, pending_depth.image_id);
                    }
                    self.bind_render_target(NUM_RT, cached_view);
                }
                let depth_buffer_id = self.render_targets.depth_buffer_id;
                check.view(self, depth_buffer_id)
            };

            if check.can_rescale {
                scale_rating = check.scale_rating;
                rescaled = check.any_rescaled || scale_rating >= 2;
                if rescaled {
                    for image_id in tmp_color_images.into_iter().chain([tmp_depth_image]) {
                        if image_id != CORRUPT_ID {
                            self.scale_up(runtime, image_id);
                        }
                    }
                    scale_rating = 2;
                }
            } else {
                rescaled = false;
                for image_id in tmp_color_images.into_iter().chain([tmp_depth_image]) {
                    if image_id != CORRUPT_ID {
                        self.scale_down(runtime, image_id);
                    }
                }
                scale_rating = 1;
            }
            for (index, pending) in pending_color.iter().enumerate() {
                if pending.image_id.is_valid() {
                    let view_id = self.finalize_pending_render_target(runtime, pending);
                    self.bind_render_target(index, view_id);
                }
            }
            if pending_depth.image_id.is_valid() {
                let view_id = self.finalize_pending_render_target(runtime, &pending_depth);
                self.bind_render_target(NUM_RT, view_id);
            }
            if !self.has_deleted_images {
                break;
            }
        }
        for image_id in tmp_color_images.into_iter().chain([tmp_depth_image]) {
            if image_id != CORRUPT_ID {
                let image = &mut self.slot_images[image_id];
                image.scale_rating = scale_rating;
                if image.scale_tick <= self.frame_tick {
                    image.scale_tick = self.frame_tick + 1;
                }
            }
        }
        self.apply_dirty_render_targets(maxwell3d);
        rescaled
    }

    /// Update bound render targets and upload memory if necessary
    ///
    /// `is_clear`: whether the render targets are being used in a clear; `clear_layers`: how many layers it writes;
    /// `bounding_scissors`: how many scissors bound what a draw writes.
    pub fn update_render_targets(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
        is_clear: bool,
        clear_layers: u32,
        bounding_scissors: u32,
    ) {
        self.clearing_render_targets = is_clear;
        self.drawing_render_targets = !is_clear;
        self.clear_layer_count = clear_layers;
        self.update_bound_render_targets(runtime, maxwell3d, is_clear, bounding_scissors);
        // `ClearingScope`
        self.clearing_render_targets = false;
        self.drawing_render_targets = false;
    }

    /// Prepares the images of the bound targets for the clear or the draws.
    fn prepare_render_target_views(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        is_clear: bool,
    ) {
        let regs = &maxwell3d.regs;
        for index in 0..NUM_RT {
            let color_buffer_id = self.render_targets.color_buffer_ids[index];
            let is_mod = color_target_is_modified(regs, index, is_clear);
            let full_clear =
                is_clear && is_mod && self.is_full_clear(maxwell3d, color_buffer_id, index as u32);
            self.prepare_image_view(runtime, color_buffer_id, is_mod, full_clear);
        }
        let depth_buffer_id = self.render_targets.depth_buffer_id;
        let depth_mod = depth_target_is_modified(regs, is_clear);
        let full_clear = is_clear
            && depth_mod
            && self.is_full_clear(maxwell3d, depth_buffer_id, CLEAR_DEPTH_SLOT);
        self.prepare_image_view(runtime, depth_buffer_id, depth_mod, full_clear);
        if is_clear {
            self.note_cleared_whole(maxwell3d);
        }
    }

    /// The body of UpdateRenderTargets, inside of its `ClearingScope`.
    fn update_bound_render_targets(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &mut Maxwell3D,
        is_clear: bool,
        bounding_scissors: u32,
    ) {
        self.apply_dirty_render_targets(maxwell3d);
        let rt_layer_override = if !is_clear
            && maxwell3d.regs.rt_layer.control()
                == crate::maxwell_3d::rt_layer::Control::LayerSelectsLayer.0
        {
            maxwell3d.regs.rt_layer.layer() as i32
        } else {
            -1
        };
        if rt_layer_override != self.active_rt_layer_override {
            self.active_rt_layer_override = rt_layer_override;
            maxwell3d.dirty.flags.set(dirty::RenderTargets as usize);
            maxwell3d.dirty.flags.set(dirty::RenderTargetControl as usize);
        }
        // A bound target whose view failed is created again here, whatever else is dirty, so the
        // failure costs at most the draws recorded before this point.
        if self.has_failed_render_target {
            self.retry_failed_render_targets(runtime, maxwell3d);
            self.apply_dirty_render_targets(maxwell3d);
        }
        if !maxwell3d.dirty.flags.get(dirty::RenderTargets as usize) {
            if self.rt_active_mask == 0 && runtime.cuts_attachmentless_render_area() {
                // What a pass without attachments needs changes with the scissors, without the
                // targets: its framebuffer grows to it (NextAttachmentlessSize).
                let size = self.render_targets_size(runtime, maxwell3d, false, bounding_scissors);
                if size != self.render_targets.size {
                    self.render_targets.size = size;
                    self.render_targets_serial += 1;
                }
            }
            if !is_clear && self.prepare_log.is_none() && self.async_overlap_downloads.is_empty() {
                let rt_fast_mask = ImageFlagBits::GpuModified
                    | ImageFlagBits::CpuModified
                    | ImageFlagBits::SparseTiles
                    | ImageFlagBits::SparseLayers
                    | ImageFlagBits::UnwrittenSparse
                    | ImageFlagBits::GuestReplacedContents;
                let mut mask = self.rt_active_mask;
                while mask != 0 {
                    let index = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let (image_id, is_mod) = if index < NUM_RT {
                        (
                            self.rt_image_id[index],
                            color_target_is_modified(&maxwell3d.regs, index, false),
                        )
                    } else {
                        (self.rt_depth_image_id, depth_target_is_modified(&maxwell3d.regs, false))
                    };
                    if !image_id.is_valid() || image_id == NULL_IMAGE_ID {
                        continue;
                    }
                    let image = &mut self.slot_images[image_id];
                    if !is_mod {
                        if (image.flags & (rt_fast_mask & !ImageFlagBits::GpuModified)).none()
                            && !image.info.forced_flushed
                            && image.aliased_images.is_empty()
                            && image.overlapping_images.is_empty()
                            && image.storage_written_levels == 0
                        {
                            if image.last_lru_tick != self.frame_tick {
                                image.last_lru_tick = self.frame_tick;
                                self.lru_cache.touch(image.lru_index, self.frame_tick);
                            }
                        } else {
                            self.prepare_image(runtime, image_id, false, false);
                        }
                    } else if (image.flags & rt_fast_mask) == ImageFlagBits::GpuModified
                        && !image.info.forced_flushed
                        && image.aliased_images.is_empty()
                        && image.overlapping_images.is_empty()
                        && image.first_written_frame != 0
                        && image.storage_written_levels == 0
                    {
                        self.modification_tick += 1;
                        image.modification_tick = self.modification_tick;
                        if image.last_lru_tick != self.frame_tick {
                            image.last_lru_tick = self.frame_tick;
                            self.lru_cache.touch(image.lru_index, self.frame_tick);
                        }
                    } else {
                        self.prepare_image(runtime, image_id, true, false);
                    }
                }
                return;
            }
            self.prepare_render_target_views(runtime, maxwell3d, is_clear);
            return;
        }

        let previous_render_targets = self.render_targets;
        let rescaled = self.rescale_render_targets(runtime, maxwell3d);
        if self.is_rescaling != rescaled {
            maxwell3d.dirty.flags.set(dirty::RescaleViewports as usize);
            maxwell3d.dirty.flags.set(dirty::RescaleScissors as usize);
            self.is_rescaling = rescaled;
        }

        self.prepare_render_target_views(runtime, maxwell3d, is_clear);

        self.rt_active_mask = 0;
        self.has_a2b10g10r10_color_rt = false;
        self.rt_image_id = [ImageId::default(); 8];
        for i in 0..self.rt_image_id.len() {
            let view = self.render_targets.color_buffer_ids[i];
            if view.is_valid() {
                self.rt_active_mask |= 1 << i;
                let view_obj = &self.slot_image_views[view];
                self.rt_image_id[i] = view_obj.image_id;
                self.has_a2b10g10r10_color_rt |= view_obj.format == PixelFormat::A2B10G10R10_UNORM;
            }
        }
        let depth_buffer_id = self.render_targets.depth_buffer_id;
        if depth_buffer_id.is_valid() {
            self.rt_active_mask |= 1 << NUM_RT;
            self.rt_depth_image_id = self.slot_image_views[depth_buffer_id].image_id;
        } else {
            self.rt_depth_image_id = ImageId::default();
        }

        for index in 0..NUM_RT {
            self.render_targets.draw_buffers[index] = maxwell3d.regs.rt_control.map(index) as u8;
        }
        self.render_targets.size =
            self.render_targets_size(runtime, maxwell3d, true, bounding_scissors);
        self.render_targets.is_rescaled = self.is_rescaling;

        if self.render_targets != previous_render_targets {
            self.render_targets_serial += 1;
        }

        maxwell3d.dirty.flags.set(dirty::DepthBiasGlobal as usize);
    }

    /// The framebuffer size for the bound targets: the surface clip's, or what a pass without
    /// attachments needs where the host pays for the render area.
    fn render_targets_size(
        &self,
        runtime: &Runtime<'_>,
        maxwell3d: &Maxwell3D,
        targets_changed: bool,
        bounding_scissors: u32,
    ) -> Extent2D {
        let regs = &maxwell3d.regs;
        let resolution = &settings::values.resolution_info;
        let up_scale = if self.is_rescaling { resolution.up_scale } else { 1 };
        let down_shift = if self.is_rescaling { resolution.down_shift } else { 0 };
        let full = Extent2D {
            width: (regs.surface_clip.width() * up_scale) >> down_shift,
            height: (regs.surface_clip.height() * up_scale) >> down_shift,
        };
        let cut = self.rt_active_mask == 0 && runtime.cuts_attachmentless_render_area();
        let mut needed = full;
        if cut && bounding_scissors != 0 {
            let scissors: Vec<GuestScissor> = regs
                .scissor_test
                .iter()
                .take(bounding_scissors as usize)
                .map(|scissor| GuestScissor {
                    enable: scissor.enable != 0,
                    min_x: scissor.min_x(),
                    max_x: scissor.max_x(),
                    min_y: scissor.min_y(),
                    max_y: scissor.max_y(),
                })
                .collect();
            let state = AttachmentlessState {
                size: full,
                lower_left: regs.window_origin.mode() != window_origin::Mode::UpperLeft,
                viewport_transform: regs.viewport_scale_offset_enabled != 0,
                up_scale,
                down_shift,
            };
            needed = attachmentless_render_area(&state, &scissors);
        }
        next_attachmentless_size(cut, targets_changed, self.render_targets.size, full, needed)
    }

    /// Find a framebuffer with the currently bound render targets
    /// update_render_targets should be called before this
    pub fn get_framebuffer(&mut self, runtime: &mut Runtime<'_>, color_slots: u8) -> FramebufferId {
        if self.last_framebuffer_id.is_valid()
            && self.last_framebuffer_serial == self.render_targets_serial
            && self.last_framebuffer_color_slots == color_slots
        {
            return self.last_framebuffer_id;
        }
        let key = self.render_targets.with_color_slots(color_slots);
        let framebuffer_id = self.get_framebuffer_id(runtime, &key);
        self.last_framebuffer_color_slots = color_slots;
        self.last_framebuffer_id = framebuffer_id;
        self.last_framebuffer_serial = self.render_targets_serial;
        framebuffer_id
    }

    /// Whether the color target `index` was drawn to before this frame.
    pub fn color_target_written_before_this_frame(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        index: u32,
    ) -> bool {
        let index = index as usize;
        if index >= self.rt_image_id.len() {
            return false;
        }
        let regs = &maxwell3d.regs;
        let rt = &regs.rt[index];
        let gpu_addr = rt.address();
        if gpu_addr == 0 || rt.format == nx2_gpu::formats::RenderTargetFormat::NONE {
            return false;
        }
        let pending = self.channel_state().dirty;
        let image_id = if !maxwell3d.dirty.flags.get(dirty::RenderTargets as usize)
            && !pending.render_targets
            && !maxwell3d.dirty.flags.get(dirty::ColorBuffer0 as usize + index)
            && !pending.color_buffers[index]
        {
            self.rt_image_id[index]
        } else {
            let mut info = ImageInfo::from_render_target(rt, regs.anti_alias_samples_mode);
            self.clip_padded_target(maxwell3d, &mut info);
            if info.format == PixelFormat::Invalid
                || info.size.width == 0
                || info.size.height == 0
                || info.size.depth == 0
                || info.size.width > 65536
                || info.size.height > 65536
                || info.size.depth > 2048
                || info.resources.layers <= 0
                || info.resources.layers > 2048
            {
                return false;
            }
            self.find_image(runtime, &info, gpu_addr, RelaxedOptions::default())
        };
        if !image_id.is_valid() {
            return false;
        }
        let image = &self.slot_images[image_id];
        image.first_written_frame != 0 && image.first_written_frame < self.frame_tick + 1
    }

    /// Records or updates `image_id` in the lock-free-queryable `rt_history` table.
    pub(super) fn record_rt_history(&mut self, image_id: ImageId) {
        let (gpu_addr, format, width, height, first_written_frame) = {
            let image = &mut self.slot_images[image_id];
            image.in_rt_history = true;
            (
                image.gpu_addr,
                image.info.format,
                image.info.size.width,
                image.info.size.height,
                image.first_written_frame,
            )
        };
        let mut history = self.rt_history.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for entry in history.iter_mut() {
            if entry.image_id == image_id {
                entry.gpu_addr = gpu_addr;
                entry.format = format;
                entry.width = width;
                entry.height = height;
                entry.first_written_frame = first_written_frame;
                return;
            }
        }
        history.push(super::texture_cache_base::RtHistoryEntry {
            image_id,
            gpu_addr,
            format,
            width,
            height,
            first_written_frame,
        });
    }

    /// Removes `image_id` from `rt_history` if present.
    pub(super) fn clear_rt_history(&mut self, image_id: ImageId) {
        let image = &mut self.slot_images[image_id];
        if !image.in_rt_history {
            return;
        }
        image.in_rt_history = false;
        let mut history = self.rt_history.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        history.retain(|entry| entry.image_id != image_id);
    }

    /// Zero-lend variant of [`Self::color_target_written_before_this_frame`] reading Maxwell3D
    /// registers directly against `rt_history` without touching GPU page tables or lending.
    #[must_use]
    pub fn color_target_written_before_this_frame_from_regs(
        &self,
        regs: &nx2_gpu::engines::maxwell_3d::regs::Regs,
        index: u32,
    ) -> bool {
        let index = index as usize;
        if index >= regs.rt.len() {
            return false;
        }
        let rt = &regs.rt[index];
        let gpu_addr = rt.address();
        if gpu_addr == 0
            || rt.format == nx2_gpu::formats::RenderTargetFormat::NONE
            || rt.width == 0
            || rt.height == 0
            || crate::surface::try_pixel_format_from_render_target_format(rt.format).is_none()
        {
            return false;
        }
        if rt.tile_mode.is_pitch_linear() != 0 && rt.tile_mode.dim_control().0 != 1 {
            return false;
        }
        let mut info = ImageInfo::from_render_target(rt, regs.anti_alias_samples_mode);
        if Self::use_padded_target_widths() {
            let clip = &regs.surface_clip;
            info.size.width = padded_target_width(&info, clip.x() + clip.width());
        }
        if info.format == PixelFormat::Invalid {
            return false;
        }
        let tick = self.rt_history_frame_tick.load(Ordering::Acquire);
        let history = self.rt_history.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        history.iter().any(|entry| {
            entry.gpu_addr == gpu_addr
                && entry.format == info.format
                && entry.width == info.size.width
                && entry.height == info.size.height
                && entry.first_written_frame != 0
                && entry.first_written_frame < tick + 1
        })
    }

    /// Zero-lend check of whether the bound depth target was first written in an earlier frame,
    /// allowing depth-only shadow/prepass draws to skip while a cold pipeline builds.
    #[must_use]
    pub fn depth_target_written_before_this_frame_from_regs(
        &self,
        regs: &nx2_gpu::engines::maxwell_3d::regs::Regs,
    ) -> bool {
        if regs.zeta_enable == 0 {
            return false;
        }
        let gpu_addr = regs.zeta.address();
        if gpu_addr == 0 || regs.zeta_size.width == 0 || regs.zeta_size.height == 0 {
            return false;
        }
        if regs.zeta.tile_mode.is_pitch_linear() != 0 && regs.zeta.tile_mode.dim_control().0 != 1 {
            return false;
        }
        if regs.zeta.tile_mode.is_pitch_linear() == 0
            && regs.zeta.tile_mode.dim_control().0 == 0
            && regs.zeta_size.dim_control().0 != 1
        {
            return false;
        }
        let mut info =
            ImageInfo::from_zeta(&regs.zeta, &regs.zeta_size, regs.anti_alias_samples_mode);
        let padded = is_padded_square(&info);
        let clip_right = regs.surface_clip.x() + regs.surface_clip.width();
        if padded && clip_right <= info.size.height {
            info.size.width = info.size.height;
        } else if !padded && Self::use_padded_target_widths() {
            info.size.width = padded_target_width(&info, clip_right);
        }
        if info.format == PixelFormat::Invalid {
            return false;
        }
        let tick = self.rt_history_frame_tick.load(Ordering::Acquire);
        let history = self.rt_history.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        history.iter().any(|entry| {
            entry.gpu_addr == gpu_addr
                && entry.format == info.format
                && entry.width == info.size.width
                && entry.height == info.size.height
                && entry.first_written_frame != 0
                && entry.first_written_frame < tick + 1
        })
    }

    /// Find or create an image view from a guest descriptor
    fn visit_image_view(
        &mut self,
        runtime: &mut Runtime<'_>,
        index: u32,
        compute: bool,
    ) -> ImageViewId {
        let gpu_memory = self.gpu_memory();
        self.image_table_mut(compute).prepare_read(&gpu_memory);
        let native_tiling = gpu_memory.uses_native_tiling();
        self.visit_image_view_prepared(runtime, &gpu_memory, index, compute, native_tiling)
    }

    #[inline]
    fn visit_image_view_prepared(
        &mut self,
        runtime: &mut Runtime<'_>,
        gpu_memory: &MemoryManager,
        index: u32,
        compute: bool,
        native_tiling: bool,
    ) -> ImageViewId {
        let table = self.image_table_mut(compute);
        let index = texture_header_index(index, table.current_limit);
        if !table.contains_index(index) {
            return NULL_IMAGE_VIEW_ID;
        }
        if let Some(descriptor) = table.read_if_changed_prepared(gpu_memory, index) {
            if !is_valid_entry(gpu_memory, &descriptor) {
                self.bind_image_view_tic_slot(index, NULL_IMAGE_VIEW_ID, compute);
                return NULL_IMAGE_VIEW_ID;
            }
            let id = match self.channel_state().image_views.get(&descriptor) {
                Some(&id) => {
                    if !self.view_bytes_ready(runtime, id, native_tiling) {
                        self.bind_image_view_tic_slot(index, id, compute);
                        return NULL_IMAGE_VIEW_ID;
                    }
                    id
                }
                None => {
                    let failed_before = runtime.failed_images();
                    let mut retry = false;
                    let id = self.create_image_view(runtime, &descriptor, &mut retry);
                    if retry {
                        self.bind_image_view_tic_slot(index, NULL_IMAGE_VIEW_ID, compute);
                        self.image_table_mut(compute).retry(index);
                        return NULL_IMAGE_VIEW_ID;
                    }
                    if id == NULL_IMAGE_VIEW_ID && runtime.failed_images() != failed_before {
                        // No memory for its image: TickFrame invalidates the table after collecting,
                        // and the descriptor's next read makes the image again.
                        self.bind_image_view_tic_slot(index, NULL_IMAGE_VIEW_ID, compute);
                        return NULL_IMAGE_VIEW_ID;
                    }
                    self.channel_state_mut().image_views.insert(descriptor, id);
                    if id != NULL_IMAGE_VIEW_ID {
                        self.image_view_descriptors
                            .entry(id)
                            .or_default()
                            .push((self.current_channel_id, descriptor));
                    }
                    id
                }
            };
            self.prepare_image_view(runtime, id, false, false);
            self.bind_image_view_tic_slot(index, id, compute);
            return id;
        }
        let id = table.bound_ids[index as usize];
        if id == NULL_IMAGE_VIEW_ID {
            return NULL_IMAGE_VIEW_ID;
        }
        let view = &self.slot_image_views[id];
        let image_id = view.image_id;
        let is_buffer = view.is_buffer();
        if image_id.is_valid() {
            if !self.view_bytes_ready(runtime, id, native_tiling) {
                return NULL_IMAGE_VIEW_ID;
            }
            if !is_buffer {
                self.touch_or_prepare_image(runtime, image_id);
            }
        }
        id
    }

    /// `bytes_ready` of VisitImageViewPrepared
    #[inline]
    fn view_bytes_ready(
        &mut self,
        runtime: &mut Runtime<'_>,
        id: ImageViewId,
        native_tiling: bool,
    ) -> bool {
        if id == NULL_IMAGE_VIEW_ID {
            return true;
        }
        let image_id = self.slot_image_views[id].image_id;
        if !image_id.is_valid() || !native_tiling {
            return true;
        }
        let image = &self.slot_images[image_id];
        if !image.info.maxwell_gob_layout
            || (image.overlapping_images.is_empty() && self.async_overlap_downloads.is_empty())
        {
            return true;
        }
        let (cpu_addr, size) = (image.cpu_addr, image.guest_size_bytes);
        self.gob_view_bytes_ready(runtime, cpu_addr, size, false)
    }

    /// Get or create a framebuffer from a set of render targets
    pub(super) fn get_framebuffer_id(
        &mut self,
        runtime: &mut Runtime<'_>,
        key: &RenderTargets,
    ) -> FramebufferId {
        if let Some(&framebuffer_id) = self.framebuffers.get(key) {
            return framebuffer_id;
        }
        runtime.flush_deferred_clear();
        let color_buffers = key
            .color_buffer_ids
            .map(|id| if id.is_valid() { Some(&self.slot_image_views[id]) } else { None });
        let depth_buffer =
            key.depth_buffer_id.is_valid().then(|| &self.slot_image_views[key.depth_buffer_id]);
        let framebuffer = runtime.new_framebuffer(&color_buffers, depth_buffer, key);
        let framebuffer_id = self.slot_framebuffers.insert(framebuffer);
        self.framebuffers.insert(*key, framebuffer_id);
        let mut attached_views: Vec<ImageViewId> = Vec::with_capacity(NUM_RT + 1);
        for id in key.color_buffer_ids.into_iter().chain([key.depth_buffer_id]) {
            if id.is_valid() && !attached_views.contains(&id) {
                attached_views.push(id);
            }
        }
        for id in attached_views {
            self.view_framebuffers.entry(id).or_default().push(*key);
        }
        framebuffer_id
    }

    /// Mark images in a range as modified from the CPU
    pub fn write_memory(&mut self, _runtime: &mut Runtime<'_>, cpu_addr: DAddr, size: u64) {
        if !self.async_overlap_downloads.is_empty() {
            self.keep_guest_write(cpu_addr, size);
        }
        self.clear_stale(cpu_addr, size, true);
        for image_id in self.images_in_region(cpu_addr, size as usize) {
            self.mark_image_written(image_id, cpu_addr, size);
        }
    }

    /// An image the guest CPU wrote [cpu_addr, cpu_addr + size) of takes it from guest memory on its next use.
    fn mark_image_written(&mut self, image_id: ImageId, cpu_addr: DAddr, size: u64) {
        self.clear_rt_history(image_id);
        nx2_fast_draw::break_(nx2_fast_draw::Reason::Invalidation, 0);
        let image = &mut self.slot_images[image_id];
        let replaces_whole = Self::has_guest_range(image)
            && (image.flags & ImageFlagBits::NonContiguous).none()
            && cpu_addr <= image.cpu_addr
            && image.cpu_addr_end - cpu_addr <= size;
        if image.info.native_tiling
            && (image.flags & ImageFlagBits::GpuModified).any()
            && replaces_whole
        {
            image.flags |= ImageFlagBits::GuestReplacedContents;
        }
        if replaces_whole {
            image.gpu_written = false;
            image.cpu_replaced_layers.clear();
            image.cpu_replaced_ranges.clear();
        }
        if (image.flags & ImageFlagBits::UnwrittenSparse).any() {
            // Written at last: a backed image replaces it where it is used next.
            image.gpu_written = false;
            image.cpu_replaced_layers.clear();
            image.cpu_replaced_ranges.clear();
            image.flags |= ImageFlagBits::CpuModified | ImageFlagBits::Remapped;
            note_sampling_change();
            return;
        }
        if (image.flags & ImageFlagBits::SparseTiles).any() {
            self.mark_range_written(image_id, cpu_addr, size);
            return;
        }
        if Self::uploads_by_layer(image) {
            self.mark_layers_written(image_id, cpu_addr, size);
            return;
        }
        image.gpu_written = false;
        image.cpu_replaced_layers.clear();
        image.cpu_replaced_ranges.clear();
        if (image.flags & ImageFlagBits::CpuModified).any() {
            return;
        }
        image.flags |= ImageFlagBits::CpuModified;
        note_sampling_change();
        if (image.flags & ImageFlagBits::Tracked).any() {
            self.untrack_image(image_id);
        }
    }

    /// Mark images in the destination of a DMA copy that wrote guest memory directly as modified,
    /// except images under a source the GPU wrote (`gpu_written_dest` is where the buffer cache's went): guest memory
    /// does not hold that data yet.
    pub fn write_dma_copy(
        &mut self,
        _runtime: &mut Runtime<'_>,
        src_addr: GPUVAddr,
        dest_addr: GPUVAddr,
        size: u64,
        gpu_written_dest: &[(DAddr, usize)],
    ) {
        let gpu_memory = self.gpu_memory();
        let (Some(src), Some(dest)) =
            (gpu_memory.gpu_to_cpu_address(src_addr), gpu_memory.gpu_to_cpu_address(dest_addr))
        else {
            return;
        };
        if !self.async_overlap_downloads.is_empty() {
            self.keep_guest_write(dest, size);
        }
        // Destination bytes guest memory doesn't hold yet: the buffer cache's GPU writes and the
        // bytes of images the GPU wrote over the source.
        let mut unheld: Vec<(DAddr, u64)> =
            gpu_written_dest.iter().map(|&(begin, length)| (begin, length as u64)).collect();
        for image_id in self.images_in_region(src, size as usize) {
            let image = &self.slot_images[image_id];
            if (image.flags & ImageFlagBits::GpuModified).none() {
                continue;
            }
            let begin = image.cpu_addr.max(src);
            let end = image.cpu_addr_end.min(src + size);
            unheld.push((dest + (begin - src), end.wrapping_sub(begin)));
        }
        unheld.sort_unstable();
        let mut held = dest;
        for &(begin, length) in &unheld {
            if begin > held {
                self.clear_stale(held, begin - held, true);
            }
            held = held.max(begin.wrapping_add(length));
        }
        let dest_end = dest + size;
        if held < dest_end {
            self.clear_stale(held, dest_end - held, true);
        }
        for image_id in self.images_in_region(dest, size as usize) {
            let image = &self.slot_images[image_id];
            // An upload would take bytes guest memory doesn't hold.
            let takes_unheld = unheld.iter().any(|range| {
                range.0 < image.cpu_addr_end && image.cpu_addr < range.0.wrapping_add(range.1)
            });
            // GPU-written contents outside the copy are only in the image.
            let keeps_gpu_contents = (image.flags & ImageFlagBits::GpuModified).any()
                && (image.cpu_addr < dest || image.cpu_addr_end > dest_end);
            if !takes_unheld && !keeps_gpu_contents {
                self.mark_image_written(image_id, dest, size);
            }
        }
    }

    /// The images a compute shader's write of [device_addr, device_addr + write_size) covers whole, the largest first.
    fn images_covered_by_storage_write(
        &mut self,
        device_addr: DAddr,
        gpu_addr: GPUVAddr,
        write_size: u32,
        exact_size: bool,
    ) -> Vec<ImageId> {
        let mut covered = Vec::new();
        for image_id in self.images_in_region(device_addr, write_size as usize) {
            let image = &self.slot_images[image_id];
            let excluded =
                ImageFlagBits::Unbacked | ImageFlagBits::Sparse | ImageFlagBits::NonContiguous;
            if image.info.r#type == ImageType::Buffer
                || (image.flags & excluded).any()
                || !Self::has_guest_range(image)
            {
                continue;
            }
            if !exact_size && image.cpu_addr != device_addr && image.gpu_addr != gpu_addr {
                continue;
            }
            if device_addr <= image.cpu_addr
                && image.cpu_addr_end - device_addr <= u64::from(write_size)
            {
                covered.push(image_id);
            }
        }
        covered.sort_by_key(|&id| std::cmp::Reverse(self.slot_images[id].guest_size_bytes));
        covered
    }

    /// Whether one of `others` is a strictly larger alias of the image.
    fn subsumed_by_alias(&self, image_id: ImageId, others: &[ImageId]) -> bool {
        let image = &self.slot_images[image_id];
        others.iter().any(|&other_id| {
            self.slot_images[other_id].guest_size_bytes > image.guest_size_bytes
                && image.aliased_images.iter().any(|alias| alias.id == other_id)
        })
    }

    /// Before a compute dispatch writes a buffer over images: their contents are copied into it, so what the shader leaves
    /// stays. True when a copy was recorded.
    pub fn prepare_compute_storage_write(
        &mut self,
        runtime: &mut Runtime<'_>,
        dst_buffer: BufferType,
        dst_offset: u64,
        device_addr: DAddr,
        gpu_addr: GPUVAddr,
        write_size: u32,
        exact_size: bool,
    ) -> bool {
        if write_size == 0 || device_addr == 0 {
            return false;
        }
        let covered =
            self.images_covered_by_storage_write(device_addr, gpu_addr, write_size, exact_size);
        let mut prepared: Vec<ImageId> = Vec::new();
        let mut recorded = false;
        for image_id in covered {
            if self.subsumed_by_alias(image_id, &prepared) {
                continue;
            }
            let image = &self.slot_images[image_id];
            let stale = ImageFlagBits::CpuModified
                | ImageFlagBits::GuestReplacedContents
                | ImageFlagBits::Unbacked;
            let has_newer_clean_alias = !image.aliased_images.is_empty()
                && image.newest_alias_tick > image.modification_tick
                && image.aliased_images.iter().any(|alias| {
                    let other = &self.slot_images[alias.id];
                    other.modification_tick > image.modification_tick
                        && (other.flags & stale).none()
                });
            if (image.flags & ImageFlagBits::GuestReplacedContents).any() && !has_newer_clean_alias
            {
                continue;
            }
            if (image.flags & ImageFlagBits::CpuModified).any() {
                if image.dirty_ranges.is_empty()
                    && image.dirty_layers.is_empty()
                    && !has_newer_clean_alias
                {
                    continue;
                }
                self.refresh_contents(runtime, image_id);
                if (self.slot_images[image_id].flags & ImageFlagBits::CpuModified).any() {
                    continue;
                }
            }
            if has_newer_clean_alias {
                let mut alias_refresh_failed = false;
                let modification_tick = self.slot_images[image_id].modification_tick;
                let aliases: Vec<ImageId> = self.slot_images[image_id]
                    .aliased_images
                    .iter()
                    .map(|alias| alias.id)
                    .collect();
                for alias_id in aliases {
                    let other = &self.slot_images[alias_id];
                    if other.modification_tick > modification_tick
                        && (other.flags & ImageFlagBits::CpuModified).any()
                    {
                        self.refresh_contents(runtime, alias_id);
                        if (self.slot_images[alias_id].flags & ImageFlagBits::CpuModified).any() {
                            alias_refresh_failed = true;
                        }
                    }
                }
                if alias_refresh_failed {
                    continue;
                }
                self.synchronize_aliases(runtime, image_id);
            }
            if (self.slot_images[image_id].flags & ImageFlagBits::GpuModified).none() {
                continue;
            }
            self.scale_down(runtime, image_id);
            let image = &mut self.slot_images[image_id];
            let img_offset = dst_offset + (image.cpu_addr - device_addr);
            let size = image.guest_size_bytes;
            if runtime.copy_image_to_buffer_for_compute(image, dst_buffer, img_offset, size) {
                prepared.push(image_id);
                recorded = true;
            }
        }
        recorded
    }

    /// After a compute dispatch wrote a buffer over images: they take what it wrote.
    pub fn sync_compute_storage_write(
        &mut self,
        runtime: &mut Runtime<'_>,
        src_buffer: BufferType,
        src_offset: u64,
        device_addr: DAddr,
        gpu_addr: GPUVAddr,
        write_size: u32,
        exact_size: bool,
    ) {
        if write_size == 0 || device_addr == 0 {
            return;
        }
        let covered =
            self.images_covered_by_storage_write(device_addr, gpu_addr, write_size, exact_size);
        let mut synced: Vec<ImageId> = Vec::new();
        for image_id in covered {
            // If a strictly larger covered alias was already synced, let SynchronizeAliases
            // propagate its updated contents rather than unswizzling the smaller alias separately.
            if self.subsumed_by_alias(image_id, &synced) {
                continue;
            }
            self.scale_down(runtime, image_id);
            let image = &mut self.slot_images[image_id];
            let img_offset = src_offset + (image.cpu_addr - device_addr);
            let (cpu_addr, size) = (image.cpu_addr, image.guest_size_bytes);
            if !runtime.copy_buffer_to_image_from_compute(image, src_buffer, img_offset, size) {
                continue;
            }
            synced.push(image_id);
            self.clear_stale(cpu_addr, size, true);
            let image = &mut self.slot_images[image_id];
            image.flags &= !(ImageFlagBits::CpuModified | ImageFlagBits::GuestReplacedContents);
            image.dirty_ranges.clear();
            image.dirty_layers.clear();
            if (image.flags & ImageFlagBits::Tracked).none() {
                self.track_image(image_id);
            }
            self.mark_modification(image_id);
        }
    }

    /// Whether the image's contents can be downloaded to guest memory.
    fn is_downloadable(runtime: &Runtime<'_>, image: &ImageBase) -> bool {
        if !image.is_safe_gpu_copy()
            || (image.flags & (ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels)).any()
        {
            return false;
        }
        image.info.num_samples == 1 || runtime.can_download_msaa(&image.info)
    }

    /// Lands every write-back still on the GPU; `landed` gets the ranges and ticks they wrote.
    fn land_pending_downloads(&mut self, runtime: &mut Runtime<'_>, landed: &mut TickedRanges) {
        // Write-backs landed for this read: an older image downloaded below leaves their ranges as
        // they are, newest data winning as between write-backs. A range a write-back left to newer
        // data (or to the guest's writes) holds that data, at its own tick.
        for download in &self.async_overlap_downloads {
            if !download.cancelled {
                append_landed(
                    landed,
                    download.cpu_addr,
                    download.size,
                    download.tick,
                    &download.keep,
                    &download.keep_ticks,
                );
            }
        }
        self.finish_async_overlap_downloads(runtime, true);
    }

    /// Download contents of host images to guest memory in a region
    pub fn download_memory(&mut self, runtime: &mut Runtime<'_>, cpu_addr: DAddr, size: u64) {
        let mut landed = TickedRanges::new();
        if self.writeback_pending_over(cpu_addr, size) {
            self.land_pending_downloads(runtime, &mut landed);
        }
        let mut images = Vec::new();
        for image_id in self.images_in_region(cpu_addr, size as usize) {
            if !Self::is_downloadable(runtime, &self.slot_images[image_id]) {
                continue;
            }
            self.clear_gpu_modified_for_download(image_id);
            images.push(image_id);
        }
        self.download_images(runtime, &mut images, &landed);
    }

    /// The image's contents go to guest memory: it no longer holds newer ones.
    fn clear_gpu_modified_for_download(&mut self, image_id: ImageId) {
        let image = &mut self.slot_images[image_id];
        image.flags &= !ImageFlagBits::GpuModified;
        if (image.flags & ImageFlagBits::Sparse).none() {
            let (cpu_addr, size) = (image.cpu_addr, image.guest_size_bytes);
            self.forget_read_traps(cpu_addr, size);
        }
        self.untrack_gpu_modified_image(image_id);
    }

    /// Writes the images to guest memory, oldest contents first, waiting for the GPU once per
    /// batch. `landed`: ranges write-backs landed for this read (they stay where they are newer).
    fn download_images(
        &mut self,
        runtime: &mut Runtime<'_>,
        images: &mut [ImageId],
        landed: &[TickedRange],
    ) {
        if images.is_empty() {
            return;
        }
        images.sort_by_key(|&id| self.slot_images[id].modification_tick);
        // Record the copies of a batch, wait for the GPU once, then swizzle in modification order
        // (the copies only read, so they do not depend on each other). A batch is capped so the
        // staging memory held at once stays bounded.
        const MAX_BATCH_BYTES: usize = 64 << 20;
        let mut pending: Vec<PendingWriteBack> = Vec::new();
        let mut pending_bytes = 0;
        for &image_id in images.iter() {
            let image_bytes = self.slot_images[image_id].unswizzled_size_bytes as usize;
            if !pending.is_empty() && pending_bytes + image_bytes > MAX_BATCH_BYTES {
                self.write_back_downloads(runtime, &mut pending, landed);
                pending_bytes = 0;
            }
            let map = runtime.download_staging_buffer(image_bytes, false);
            let image = &mut self.slot_images[image_id];
            let copies = full_download_copies(&image.info);
            runtime.download_image(image, &map, &copies);
            pending_bytes += image_bytes;
            pending.push(PendingWriteBack { image_id, copies, map });
        }
        self.write_back_downloads(runtime, &mut pending, landed);
    }

    /// `flush_pending` of DownloadImages
    fn write_back_downloads(
        &mut self,
        runtime: &mut Runtime<'_>,
        pending: &mut Vec<PendingWriteBack>,
        landed: &[TickedRange],
    ) {
        if pending.is_empty() {
            return;
        }
        runtime.finish();
        for entry in pending.drain(..) {
            let image = WrittenImage::new(&self.slot_images[entry.image_id]);
            let mut keep = KeepRanges::new();
            self.keep_newer_landed(&image, image.modification_tick, &mut keep, &[]);
            let (landing_begin, landing_end) = image.landing();
            let _landing = DownloadLanding::new(landing_begin, landing_end, Source::TextureCache);
            let mut guest = KeepRanges::new();
            self.keep_pending_cpu_writes(landing_begin, landing_end, &mut guest);
            if !guest.is_empty() || !landed.is_empty() {
                for (begin, end) in self.written_ranges(&image) {
                    for &(first, last) in &guest {
                        if first < end && begin < last {
                            keep.push((first.max(begin), last.min(end)));
                        }
                    }
                    for range in landed {
                        if range.tick > image.modification_tick
                            && range.begin < end
                            && begin < range.end
                        {
                            keep.push((range.begin.max(begin), range.end.min(end)));
                        }
                    }
                }
                merge_ranges(&mut keep);
            }
            if self.write_back_image(&image, &entry.copies, entry.map.mapped_span(), &keep) {
                self.note_flushed(&image, image.modification_tick);
            }
        }
    }

    pub fn get_flush_area(&mut self, cpu_addr: DAddr, size: u64) -> Option<RasterizerDownloadArea> {
        let new_area = || RasterizerDownloadArea {
            start_address: cpu_addr,
            end_address: cpu_addr + size,
            preemtive: true,
            ..Default::default()
        };
        let mut area: Option<RasterizerDownloadArea> = None;
        for image_id in self.images_in_region(cpu_addr, size as usize) {
            let image = &mut self.slot_images[image_id];
            if (image.flags & ImageFlagBits::GpuModified).none() {
                continue;
            }
            let area = area.get_or_insert_with(new_area);
            area.start_address = area.start_address.min(image.cpu_addr);
            area.end_address = area.end_address.max(image.cpu_addr_end);
            for &image_view_id in image.image_view_ids.iter().chain(&image.alternate_image_view_ids)
            {
                self.slot_image_views[image_view_id].flags |= ImageViewFlagBits::PreemtiveDownload;
            }
            area.preemtive &= image.info.forced_flushed;
            image.info.forced_flushed = true;
        }
        // Write-backs still on the GPU: DownloadMemory lands them.
        for download in &self.async_overlap_downloads {
            if download.cancelled
                || download.cpu_addr + download.size <= cpu_addr
                || cpu_addr + size <= download.cpu_addr
            {
                continue;
            }
            let area = area.get_or_insert_with(new_area);
            area.start_address = area.start_address.min(download.cpu_addr);
            area.end_address = area.end_address.max(download.cpu_addr + download.size);
        }
        if let Some(area) = &area {
            let (start, end) = (area.start_address, area.end_address);
            self.forget_read_traps(start, end - start);
        }
        area
    }

    /// Remove images in a region
    pub fn unmap_memory(&mut self, runtime: &mut Runtime<'_>, cpu_addr: DAddr, size: u64) {
        self.forget_read_traps(cpu_addr, size);
        if !self.async_overlap_downloads.is_empty() {
            self.cancel_async_overlap_downloads(cpu_addr, size);
        }
        for id in self.images_in_region(cpu_addr, size as usize) {
            if (self.slot_images[id].flags & ImageFlagBits::Tracked).any() {
                self.untrack_image(id);
            }
            self.unregister_image(id);
            self.delete_image(runtime, id, false);
        }
        self.clear_stale(cpu_addr, size, true);
    }

    /// Remove images in a region of an address space, with what the GPU wrote to those only partly in it saved first.
    ///
    /// `can_download` of TryUnmapGPUMemory is always true: the thread that calls it has the scheduler.
    pub fn unmap_gpu_memory(
        &mut self,
        runtime: &mut Runtime<'_>,
        as_id: usize,
        gpu_addr: GPUVAddr,
        size: usize,
    ) {
        let gpu_end = gpu_addr + size as u64;
        let partial = |addr: GPUVAddr, bytes: u64| addr < gpu_addr || addr + bytes > gpu_end;
        let pending = self.async_overlap_downloads.iter().any(|download| {
            !download.cancelled
                && download.address_space == as_id
                && download.gpu_addr < gpu_end
                && gpu_addr < download.gpu_addr + download.size
                && partial(download.gpu_addr, download.size)
        });
        let deleted_images = self.images_in_region_gpu(as_id, gpu_addr, size);
        let mut downloads: Vec<ImageId> = deleted_images
            .iter()
            .copied()
            .filter(|&id| {
                let image = &self.slot_images[id];
                partial(image.gpu_addr, image.guest_size_bytes)
                    && Self::is_downloadable(runtime, image)
            })
            .collect();
        if !deleted_images.is_empty() {
            nx2_fast_draw::break_(nx2_fast_draw::Reason::Map, 0);
        }
        let mut landed = TickedRanges::new();
        if pending {
            self.land_pending_downloads(runtime, &mut landed);
        } else if !self.async_overlap_downloads.is_empty() {
            self.cancel_async_overlap_downloads_gpu(as_id, gpu_addr, size as u64);
        }
        if !downloads.is_empty() {
            downloads.retain(|&id| {
                self.clear_gpu_modified_for_download(id);
                let image = WrittenImage::new(&self.slot_images[id]);
                !(image.has_guest_range()
                    && (image.flags & ImageFlagBits::NonContiguous).none()
                    && self.written_back_already(&image))
            });
            if !downloads.is_empty() {
                runtime.flush_deferred_clear();
                self.download_images(runtime, &mut downloads, &landed);
            }
        }
        for id in deleted_images {
            self.clear_rt_history(id);
            let image = &mut self.slot_images[id];
            image.gpu_written = false;
            image.cpu_replaced_layers.clear();
            image.cpu_replaced_ranges.clear();
            if (image.flags & ImageFlagBits::CpuModified).none() {
                image.flags |= ImageFlagBits::CpuModified;
                note_sampling_change();
                if (image.flags & ImageFlagBits::Tracked).any() {
                    self.untrack_image(id);
                }
            }
            let image = &mut self.slot_images[id];
            image.dirty_layers.clear(); // all of it
            image.flags |= ImageFlagBits::Remapped;
        }
    }

    /// The cached volume and the depth of the slice that a 2D surface names by its address.
    fn find_volume_slice(
        &mut self,
        surface: &fermi_2d::Surface,
        format: PixelFormat,
    ) -> Option<(ImageId, i32)> {
        let address = surface.address();
        let as_id = self.gpu_memory().get_id();
        for id in self.images_in_region_gpu(as_id, address, 1) {
            let image = &self.slot_images[id];
            if image.info.r#type != ImageType::E3D
                || image.info.format != format
                || image.info.size.width != surface.width
                || image.info.size.height != surface.height
                || image.info.size.depth != surface.depth
                || address < image.gpu_addr
            {
                continue;
            }
            let offset = (address - image.gpu_addr) as u32;
            let Some(index) = image.slice_offsets.iter().position(|&slice| slice == offset) else {
                continue;
            };
            let base = image.slice_subresources[index];
            if base.level != 0 {
                continue;
            }
            return Some((id, base.layer));
        }
        None
    }

    // A 2D-engine copy between two 3D surfaces names one depth slice by its address inside the
    // volume (The Duskbloods network test copies its 16x16x16 grading table slice by slice). Copy
    // that slice of the cached 3D images when both exist with the surface's size and format;
    // otherwise the generic path treats each slice as its own 2D image.
    fn copy_volume_slice(
        &mut self,
        runtime: &mut Runtime<'_>,
        dst: &fermi_2d::Surface,
        src: &fermi_2d::Surface,
        copy: &fermi_2d::Config,
    ) -> bool {
        let is_volume = |surface: &fermi_2d::Surface| {
            surface.depth > 1
                && surface.linear == fermi_2d::MemoryLayout::BlockLinear
                && surface.layer == 0
        };
        let whole_slice = copy.src_x0 == 0
            && copy.src_y0 == 0
            && copy.dst_x0 == 0
            && copy.dst_y0 == 0
            && copy.src_x1 == src.width as i32
            && copy.src_y1 == src.height as i32
            && copy.dst_x1 == dst.width as i32
            && copy.dst_y1 == dst.height as i32;
        if !is_volume(src)
            || !is_volume(dst)
            || !whole_slice
            || src.format != dst.format
            || src.width != dst.width
            || src.height != dst.height
        {
            return false;
        }
        let format = pixel_format_from_render_target_format(src.format);
        let src_slice = self.find_volume_slice(src, format);
        let dst_slice = self.find_volume_slice(dst, format);
        let (src_slice, dst_slice) = match (src_slice, dst_slice) {
            (Some(src_slice), Some(dst_slice)) if src_slice.0 != dst_slice.0 => {
                (src_slice, dst_slice)
            }
            _ => {
                static REPORTED: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                if REPORTED.fetch_add(1, Ordering::Relaxed) < 16 {
                    log_warning!(
                        "2D copy between 3D surfaces {:#x} -> {:#x} without cached volumes",
                        src.address(),
                        dst.address()
                    );
                }
                return false;
            }
        };
        runtime.flush_deferred_clear();
        self.prepare_image(runtime, src_slice.0, false, false);
        self.prepare_image(runtime, dst_slice.0, true, false);
        let subresource = SubresourceLayers { base_level: 0, base_layer: 0, num_layers: 1 };
        let slice_copy = ImageCopy {
            src_subresource: subresource,
            dst_subresource: subresource,
            src_offset: Offset3D { x: 0, y: 0, z: src_slice.1 },
            dst_offset: Offset3D { x: 0, y: 0, z: dst_slice.1 },
            extent: Extent3D { width: src.width, height: src.height, depth: 1 },
        };
        runtime.copy_image(
            &self.slot_images[dst_slice.0],
            &self.slot_images[src_slice.0],
            &[slice_copy],
        );
        true
    }

    /// Blit an image with the given parameters
    pub fn blit_image(
        &mut self,
        runtime: &mut Runtime<'_>,
        dst: &fermi_2d::Surface,
        src: &fermi_2d::Surface,
        copy: &fermi_2d::Config,
    ) -> bool {
        // A deferred clear parked before this copy has to land before it: realizing it afterwards
        // starts its clear pass after the copy and wipes what the copy wrote. That is what made
        // Ocarina of Time draw its terrain layer over the scene (#101): the game clears the
        // occlusion depth, blits the scene depth over it, and reads it back during the layer draw.
        // GetFramebufferId only flushes when it creates a framebuffer, so the bug starts on the
        // second frame. Texture cache copies bypass render passes and keep stream order here.
        // Only when the copy proceeds: a rejected blit writes nothing and must not realize the
        // clear ahead of the next draw that consumes it as its load-op. GetBlitImages cannot
        // invalidate the parked clear: framebuffer removal flushes first (RemoveFramebuffers).
        if self.copy_volume_slice(runtime, dst, src, copy) {
            return true;
        }
        let Some(images) = self.get_blit_images(runtime, dst, src, copy) else { return false };
        runtime.flush_deferred_clear();
        let dst_id = images.dst_id;
        let src_id = images.src_id;

        self.prepare_image(runtime, src_id, false, false);
        self.prepare_image(runtime, dst_id, true, false);

        let is_rescaled = |cache: &Self, id: ImageId| {
            (cache.slot_images[id].flags & ImageFlagBits::Rescaled).any()
        };
        let mut is_src_rescaled = is_rescaled(self, src_id);
        let mut is_dst_rescaled = is_rescaled(self, dst_id);

        let is_resolve = self.slot_images[src_id].info.num_samples != 1
            && self.slot_images[dst_id].info.num_samples == 1;
        if is_src_rescaled != is_dst_rescaled {
            if self.image_can_rescale(src_id) {
                self.scale_up(runtime, src_id);
                is_src_rescaled = is_rescaled(self, src_id);
                if is_resolve {
                    let dst_image = &mut self.slot_images[dst_id];
                    dst_image.info.rescaleable = true;
                    let aliases: Vec<ImageId> =
                        dst_image.aliased_images.iter().map(|alias| alias.id).collect();
                    for alias_id in aliases {
                        self.slot_images[alias_id].info.rescaleable = true;
                    }
                }
            }
            if self.image_can_rescale(dst_id) {
                self.scale_up(runtime, dst_id);
                is_dst_rescaled = is_rescaled(self, dst_id);
            }
        }
        if is_resolve && is_src_rescaled != is_dst_rescaled {
            // A resolve requires both images to be the same dimensions. Resize down if needed.
            self.scale_down(runtime, src_id);
            self.scale_down(runtime, dst_id);
            is_src_rescaled = is_rescaled(self, src_id);
            is_dst_rescaled = is_rescaled(self, dst_id);
        }
        let resolution = &settings::values.resolution_info;
        let make_region = |points: [i32; 4], num_samples: u32, rescaled: bool| {
            let (samples_x, samples_y) = samples_log2(num_samples as i32);
            let [x0, y0, x1, y1] = points;
            let mut region = Region2D {
                start: Offset2D { x: x0 >> samples_x, y: y0 >> samples_y },
                end: Offset2D { x: x1 >> samples_x, y: y1 >> samples_y },
            };
            if rescaled {
                region.start.x = resolution.scale_up_s32(region.start.x);
                region.start.y = resolution.scale_up_s32(region.start.y);
                region.end.x = resolution.scale_up_s32(region.end.x);
                region.end.y = resolution.scale_up_s32(region.end.y);
            }
            region
        };

        // TODO: Deduplicate
        let extent = SubresourceExtent { levels: 1, layers: 1 };
        let src_base =
            self.slot_images[src_id].try_find_base(src.address()).expect("a base of the source");
        let src_range = SubresourceRange { base: src_base, extent };
        let src_view_info = ImageViewInfo::new(ImageViewType::E2D, images.src_format, src_range);
        let (_, src_view_id) = self.render_target_from_image(runtime, src_id, &src_view_info);
        let src_region = make_region(
            [copy.src_x0, copy.src_y0, copy.src_x1, copy.src_y1],
            self.slot_images[src_id].info.num_samples,
            is_src_rescaled,
        );

        let dst_base = self.slot_images[dst_id]
            .try_find_base(dst.address())
            .expect("a base of the destination");
        let dst_range = SubresourceRange { base: dst_base, extent };
        let dst_view_info = ImageViewInfo::new(ImageViewType::E2D, images.dst_format, dst_range);
        let (dst_framebuffer_id, dst_view_id) =
            self.render_target_from_image(runtime, dst_id, &dst_view_info);
        let dst_region = make_region(
            [copy.dst_x0, copy.dst_y0, copy.dst_x1, copy.dst_y1],
            self.slot_images[dst_id].info.num_samples,
            is_dst_rescaled,
        );

        // Vulkan can blit images, but it lacks format reinterpretations
        // Provide a framebuffer in case it's necessary
        runtime.blit_image(
            &self.slot_framebuffers[dst_framebuffer_id],
            &self.slot_image_views[dst_view_id],
            &self.slot_image_views[src_view_id],
            &dst_region,
            &src_region,
            copy.filter,
            copy.operation,
        );
        true
    }

    /// Try to find a cached image view in the given CPU address: its id, and whether its image is scaled.
    pub fn try_find_framebuffer_image_view(
        &mut self,
        runtime: &mut Runtime<'_>,
        config: &crate::framebuffer_config::FramebufferConfig,
        cpu_addr: DAddr,
    ) -> Option<(ImageViewId, bool)> {
        use crate::framebuffer_config::{BlendMode, PixelFormat as AndroidPixelFormat};
        // TODO: Properly implement this
        let image_map_ids = self.page_table.get(&(cpu_addr >> TEXTURE_PAGEBITS))?;
        let view_format = match config.pixel_format {
            AndroidPixelFormat::Rgb565 => PixelFormat::R5G6B5_UNORM,
            AndroidPixelFormat::Bgra8888 => PixelFormat::B8G8R8A8_UNORM,
            AndroidPixelFormat::Rgba1010102 => PixelFormat::A2B10G10R10_UNORM,
            AndroidPixelFormat::RgbaFp16 => PixelFormat::R16G16B16A16_FLOAT,
            _ => PixelFormat::A8B8G8R8_UNORM,
        };

        let mut valid_image_ids: Vec<ImageId> = Vec::new();
        for &map_id in image_map_ids {
            let image_id = self.slot_map_views[map_id].image_id;
            let image = &self.slot_images[image_id];
            if image.cpu_addr != cpu_addr {
                continue;
            }
            if image.image_view_ids.is_empty() && image.alternate_image_view_ids.is_empty() {
                continue;
            }
            if !is_view_compatible(image.info.format, view_format, false, true) {
                continue;
            }
            valid_image_ids.push(image_id);
        }

        // The first of the most recent ones, as `std::ranges::max_element` finds it.
        let mut most_recent = *valid_image_ids.first()?;
        for &id in &valid_image_ids[1..] {
            if self.slot_images[id].modification_tick
                > self.slot_images[most_recent].modification_tick
            {
                most_recent = id;
            }
        }
        let mut info =
            ImageViewInfo::new(ImageViewType::E2D, view_format, SubresourceRange::default());
        if config.blending == BlendMode::Opaque {
            info.x_source = SwizzleSource::R.0 as u8;
            info.y_source = SwizzleSource::G.0 as u8;
            info.z_source = SwizzleSource::B.0 as u8;
            info.w_source = SwizzleSource::OneFloat.0 as u8;
        }
        let view_id = self.find_or_emplace_image_view(runtime, most_recent, &info);
        Some((view_id, self.slot_images[most_recent].is_rescaled()))
    }

    /// Return true when there are uncommitted images to be downloaded
    pub fn has_uncommitted_flushes(&self) -> bool {
        !self.uncommitted_downloads.is_empty()
    }

    pub fn has_async_flush_work(&self) -> bool {
        !self.uncommitted_downloads.is_empty() || !self.uncommitted_async_buffers.is_empty()
    }

    pub fn render_targets_dirty(&self, maxwell3d: &Maxwell3D) -> bool {
        self.current_channel_id != UNSET_CHANNEL
            && (maxwell3d.dirty.flags.get(dirty::RenderTargets as usize)
                || self.channel_state().dirty.render_targets)
    }

    /// Return true when the caller should wait for async downloads
    pub fn should_wait_async_flushes(&self) -> bool {
        self.committed_downloads.front().is_some_and(|downloads| !downloads.is_empty())
    }

    /// Commit asynchronous downloads
    pub fn commit_async_flushes(&mut self, runtime: &mut Runtime<'_>) {
        // This is intentionally passing the value by copy
        deduplicate_pending_image_downloads(&mut self.uncommitted_downloads);
        let mut download_ids = std::mem::take(&mut self.uncommitted_downloads);
        let mut total_size_bytes = 0;
        let last_async_buffer_id = self.uncommitted_async_buffers.len();
        let mut any_none_dma = false;
        for download_info in &mut download_ids {
            if download_info.is_swizzle {
                let (size, tick) = download_info.with_image(&mut self.slot_images, |image| {
                    (image.unswizzled_size_bytes as usize, image.modification_tick)
                });
                total_size_bytes += size.next_multiple_of(64);
                any_none_dma = true;
                download_info.async_buffer_id = last_async_buffer_id;
                // Staged below: the flush writes these contents, however the image changes.
                download_info.tick = tick;
            }
        }

        if any_none_dma {
            let mut download_map = runtime.download_staging_buffer(total_size_bytes, true);
            for download_info in &download_ids {
                if download_info.is_swizzle {
                    download_info.with_image(&mut self.slot_images, |image| {
                        let copies = full_download_copies(&image.info);
                        runtime.download_image(image, &download_map, &copies);
                        download_map.offset +=
                            u64::from(image.unswizzled_size_bytes).next_multiple_of(64);
                    });
                }
            }
            self.uncommitted_async_buffers.push(download_map);
        }

        self.async_buffers.push_back(std::mem::take(&mut self.uncommitted_async_buffers));
        self.committed_downloads.push_back(download_ids);
    }

    /// Pop asynchronous downloads
    pub fn pop_async_flushes(&mut self, runtime: &mut Runtime<'_>) {
        let Some(download_ids) = self.committed_downloads.pop_front() else { return };
        let mut download_map = self.async_buffers.pop_front().expect("one for each commit");
        if download_ids.is_empty() {
            return;
        }
        let gpu_memory = self.gpu_memory();
        for download_info in download_ids.iter().rev() {
            let download_buffer = &mut download_map[download_info.async_buffer_id];
            if download_info.is_swizzle {
                let (image, unswizzled_size_bytes) = download_info
                    .with_image(&mut self.slot_images, |image| {
                        (WrittenImage::new(image), u64::from(image.unswizzled_size_bytes))
                    });
                if let Some(retired_image) = &download_info.retired_image {
                    if !runtime.is_free(download_info.retired_tick) {
                        if Arc::strong_count(retired_image) == 1 {
                            self.free_guard.freed_early += 1;
                        }
                        self.free_guard.landed_early += 1;
                        if self.free_guard.landed_early <= 8 {
                            log_warning!(
                                "Free guard: image {:#x} ({}x{}) deleted with a download queued; \
                                 the download landed before the GPU passed the delete (tick {}), \
                                 kept until it does",
                                image.gpu_addr,
                                image.info.size.width,
                                image.info.size.height,
                                download_info.retired_tick
                            );
                        }
                    }
                }
                let copies = full_download_copies(&image.info);
                download_buffer.offset -= unswizzled_size_bytes.next_multiple_of(64);
                let download_span =
                    &download_buffer.mapped_span()[download_buffer.offset as usize..];
                // Newer data written meanwhile stays: a write-back queued after this flush was
                // committed can land before it pops, and the snapshot is older.
                let mut keep = KeepRanges::new();
                self.keep_newer_landed(&image, download_info.tick, &mut keep, &[]);
                if self.write_back_image(&image, &copies, download_span, &keep) {
                    self.note_flushed(&image, download_info.tick);
                }
            } else {
                let buffer_info = self.slot_buffer_downloads[download_info.object_id];
                let begin = download_buffer.offset as usize + buffer_info.data_offset;
                let download_span = &download_buffer.mapped_span()[begin..];
                if buffer_info.row_pitch != 0 {
                    for row in 0..buffer_info.rows as usize {
                        let offset = row * buffer_info.row_pitch;
                        let address = buffer_info.address + offset as u64;
                        gpu_memory.write_block_unsafe(
                            address,
                            &download_span[offset..offset + buffer_info.row_bytes],
                        );
                        self.clear_stale_gpu(
                            &gpu_memory,
                            address,
                            buffer_info.row_bytes as u64,
                            true,
                        );
                    }
                } else {
                    gpu_memory.write_block_unsafe(
                        buffer_info.address,
                        &download_span[..buffer_info.size],
                    );
                    self.clear_stale_gpu(
                        &gpu_memory,
                        buffer_info.address,
                        buffer_info.size as u64,
                        true,
                    );
                }
                self.slot_buffer_downloads.erase(download_info.object_id);
            }
        }
        self.async_buffers_death_ring.extend(download_map);
        for download_info in download_ids {
            if let Some(retired_image) = download_info.retired_image {
                Self::release_retired_image(runtime, retired_image);
            }
        }
    }

    pub fn dma_image_id(
        &mut self,
        runtime: &mut Runtime<'_>,
        operand: &dma::ImageOperand,
        copy_info: &dma::ImageCopy,
        buffer_operand: &dma::BufferOperand,
        is_upload: bool,
    ) -> ImageId {
        let dst_info = ImageInfo::from_dma(operand);
        let dst_id = self.find_dma_image(runtime, &dst_info, operand.address);
        if !dst_id.is_valid() {
            return NULL_IMAGE_ID;
        }
        let image = &mut self.slot_images[dst_id];
        if (image.flags & ImageFlagBits::GpuModified).none() {
            // No need to waste time on an image that's synced with guest
            return NULL_IMAGE_ID;
        }
        if image.info.r#type == ImageType::E3D {
            // Don't accelerate 3D images.
            return NULL_IMAGE_ID;
        }
        let Some(base) = image.try_find_base(operand.address) else { return NULL_IMAGE_ID };
        if !is_dma_block_layout_compatible(&image.info, base.level as u32, operand) {
            return NULL_IMAGE_ID;
        }
        let level_size = mip_size(image.info.size, base.level as u32);
        if !is_dma_image_copy_valid(
            image.info.format,
            level_size,
            operand,
            copy_info,
            buffer_operand,
            is_upload,
        ) {
            return NULL_IMAGE_ID;
        }
        if !is_upload
            && (get_format_type(image.info.format) == SurfaceType::DepthStencil
                || operand.remap != dma::RemapKind::Identity)
            && !image.can_pack_depth_stencil()
        {
            return NULL_IMAGE_ID;
        }
        if !is_upload && !image.info.dma_downloaded {
            // Force a full sync.
            image.info.dma_downloaded = true;
            return NULL_IMAGE_ID;
        }
        dst_id
    }

    /// `IsRescaling()`
    #[inline(always)]
    pub fn is_rescaling(&self) -> bool {
        self.is_rescaling
    }

    /// `IsRescaling(const ImageViewBase&)`
    #[inline]
    pub fn is_rescaling_view(&self, image_view: &ImageViewBase) -> bool {
        if !self.is_rescaling || image_view.r#type == ImageViewType::Buffer {
            return false;
        }
        (self.slot_images[image_view.image_id].flags & ImageFlagBits::Rescaled).any()
    }

    /// Return true when a CPU region is modified from the GPU
    pub fn is_region_gpu_modified(&mut self, addr: DAddr, size: u64) -> bool {
        Self::pages(addr, size as usize)
            .filter_map(|page| self.page_table.get(&page))
            .flatten()
            .map(|&map_id| &self.slot_map_views[map_id])
            .any(|map| {
                map.overlaps(addr, size as usize)
                    && (self.slot_images[map.image_id].flags & ImageFlagBits::GpuModified).any()
            })
            || self.writeback_pending_over(addr, size)
    }

    /// `PublishComputeCollisionImage` (texture_cache.h:2340-2361): queues a preemptive download
    /// when a compute dispatch writes a CPU-readable 256x256 pitch-linear `R16G16B16A16_SNORM`
    /// height map, matching upstream without waiting synchronously on the GPU.
    pub fn publish_compute_collision_image_view(
        &mut self,
        runtime: &Runtime<'_>,
        view_id: ImageViewId,
    ) -> bool {
        if !view_id.is_valid() || !self.slot_image_views.contains(view_id) {
            return false;
        }
        let image_id = self.slot_image_views[view_id].image_id;
        if !image_id.is_valid() {
            return false;
        }
        let image = &self.slot_images[image_id];
        let info = &image.info;
        if info.r#type != ImageType::Linear
            || info.format != PixelFormat::R16G16B16A16_SNORM
            || info.size.width != 256
            || info.size.height != 256
            || info.size.depth != 1
            || info.pitch() != 2048
            || info.resources.layers != 1
            || info.resources.levels != 1
            || !Self::is_downloadable(runtime, image)
            || !self
                .gpu_memory()
                .is_fully_mapped_range(image.gpu_addr, image.guest_size_bytes as usize)
        {
            return false;
        }
        self.uncommitted_downloads.push(PendingDownload {
            is_swizzle: true,
            async_buffer_id: 0,
            object_id: image_id,
            retired_image: None,
            retired_tick: 0,
            tick: 0,
        });
        true
    }

    fn for_each_image_in_region_ro(
        &self,
        cpu_addr: DAddr,
        size: usize,
        mut func: impl FnMut(ImageId, &ImageBase) -> bool,
    ) {
        let mut seen: Vec<ImageId> = Vec::new();
        for page in Self::pages(cpu_addr, size) {
            let Some(map_ids) = self.page_table.get(&page) else {
                continue;
            };
            for &map_id in map_ids {
                let map = &self.slot_map_views[map_id];
                if !map.overlaps(cpu_addr, size) || seen.contains(&map.image_id) {
                    continue;
                }
                seen.push(map.image_id);
                if func(map.image_id, &self.slot_images[map.image_id]) {
                    return;
                }
            }
        }
    }

    /// Whether a DMA there writes the Maxwell GOB order (`texture_cache.h:4686-4741`).
    pub fn uses_maxwell_gob_layout_at(&self, gpu_addr: GPUVAddr, size: usize) -> bool {
        if !self.gpu_memory().uses_native_tiling() || !uses_hinted_maxwell_gob() {
            return false;
        }
        let all_format_gob = uses_all_format_hinted_maxwell_gob();
        let req_size = size.max(1);
        let mut maxwell = false;
        let mut native = false;
        let mut native_written = false;
        let mut all_pieces_native_written = true;
        let mut mapped = false;
        for (piece_addr, piece_size) in
            self.gpu_memory().get_submapped_device_range(gpu_addr, req_size)
        {
            mapped = true;
            let piece_size_u64 = piece_size as u64;
            let mut piece_native_written = if all_format_gob {
                self.native_order_pages.any(piece_addr, piece_size_u64)
            } else {
                self.native_order_pages.covers(piece_addr, piece_size_u64)
            };
            if all_format_gob {
                native_written |= piece_native_written;
            }
            self.for_each_image_in_region_ro(piece_addr, piece_size, |_, image| {
                if image.info.maxwell_gob_layout {
                    maxwell = true;
                } else if if all_format_gob {
                    has_native_gpu_written_layout(image)
                } else {
                    has_native_gpu_written_layout_at(image, piece_addr, piece_size_u64)
                } {
                    native = true;
                    piece_native_written = true;
                    if all_format_gob {
                        native_written = true;
                    }
                } else if (image.flags
                    & (ImageFlagBits::CpuModified
                        | ImageFlagBits::Remapped
                        | ImageFlagBits::GuestReplacedContents))
                    .none()
                {
                    native = true;
                }
                all_format_gob && native_written
            });
            if all_format_gob && native_written {
                return false;
            }
            all_pieces_native_written &= piece_native_written;
        }
        if mapped && !all_format_gob && all_pieces_native_written {
            return false;
        }
        if mapped && !maxwell && !native {
            return all_format_gob;
        }
        maxwell
    }

    /// Marks pages a DMA wrote in the native GOB order (`texture_cache.h:4743-4763`).
    pub fn mark_native_order_at(&mut self, gpu_addr: GPUVAddr, size: usize) {
        if !self.gpu_memory().uses_native_tiling() || !uses_hinted_maxwell_gob() {
            return;
        }
        let all_format_gob = uses_all_format_hinted_maxwell_gob();
        let req_size = size.max(1);
        let pieces = self.gpu_memory().get_submapped_device_range(gpu_addr, req_size);
        for &(piece_addr, piece_size) in &pieces {
            let page_filter = &self.page_filter;
            let device_memory = &self.device_memory;
            self.native_order_pages.mark(piece_addr, piece_size as u64, |addr, run_size| {
                page_filter.mark(addr, run_size);
                device_memory.update_pages_cached_count(addr, run_size as usize, 1);
            });
        }
        self.invalidate_gob_views_for_native_write(gpu_addr, req_size, &pieces, all_format_gob);
    }

    /// `HasFullNativeProvenance` (`texture_cache.h:4766-4797`): whether every submapped piece of
    /// `[gpu_addr, gpu_addr + size)` is proven to hold native-order GPU-written bytes.
    fn has_full_native_provenance(&self, gpu_addr: GPUVAddr, size: usize) -> bool {
        if size == 0 {
            return false;
        }
        let pieces = self.gpu_memory().get_submapped_device_range(gpu_addr, size);
        if pieces.is_empty() {
            return false;
        }
        for (piece_addr, piece_size) in pieces {
            let piece_size_u64 = piece_size as u64;
            if self.native_order_pages.covers(piece_addr, piece_size_u64) {
                continue;
            }
            let mut piece_covered = false;
            self.for_each_image_in_region_ro(piece_addr, piece_size, |_, other| {
                if !has_native_gpu_written_layout_at(other, piece_addr, piece_size_u64) {
                    return false;
                }
                if other.overlapping_images.iter().any(|&ov_id| {
                    is_newer_maxwell_write(&self.slot_images[ov_id], other.modification_tick)
                }) {
                    return false;
                }
                piece_covered = true;
                true
            });
            if !piece_covered {
                return false;
            }
        }
        true
    }

    /// `InvalidateXenobladeGobViews` (`texture_cache.h:8002-8017`).
    fn invalidate_xenoblade_gob_views(&mut self, image_id: ImageId) {
        if !self.slot_images[image_id].xenoblade_gob_view {
            return;
        }
        self.slot_images[image_id].xenoblade_gob_view = false;
        let view_ids = self.slot_images[image_id].image_view_ids.clone();
        self.remove_image_view_references(&view_ids);
        let alt_ids = self.slot_images[image_id].alternate_image_view_ids.clone();
        if !alt_ids.is_empty() {
            self.remove_image_view_references(&alt_ids);
        }
        for &channel_id in &self.active_channel_ids {
            let info = &mut self.channel_storage[channel_id];
            info.graphics_image_table.invalidate();
            info.compute_image_table.invalidate();
        }
        nx2_fast_draw::break_(nx2_fast_draw::Reason::Invalidation, 0);
    }

    /// `InvalidateGobViewsForNativeWrite` (`texture_cache.h:4800-4835`).
    fn invalidate_gob_views_for_native_write(
        &mut self,
        gpu_addr: GPUVAddr,
        size: usize,
        marked: &[(DAddr, usize)],
        all_format: bool,
    ) {
        let mut to_invalidate: Vec<ImageId> = Vec::new();
        let mut split_views: Vec<ImageId> = Vec::new();
        let current_as = self.current_address_space;
        for &(addr, length) in marked {
            for id in self.images_in_region(addr, length) {
                let image = &self.slot_images[id];
                if !image.xenoblade_gob_view || !image.info.maxwell_gob_layout {
                    continue;
                }
                if all_format || image.info.r#type == ImageType::E3D {
                    if !to_invalidate.contains(&id) {
                        to_invalidate.push(id);
                    }
                } else if (image.flags & ImageFlagBits::NonContiguous).any() {
                    if image.address_space == current_as && !split_views.contains(&id) {
                        split_views.push(id);
                    }
                } else if self.native_order_pages.covers(image.cpu_addr, image.guest_size_bytes)
                    && !to_invalidate.contains(&id)
                {
                    to_invalidate.push(id);
                }
            }
        }
        if size != 0 && self.current_channel_id != UNSET_CHANNEL {
            for id in self.images_in_region_gpu(current_as, gpu_addr, size) {
                let image = &self.slot_images[id];
                if (image.flags & ImageFlagBits::NonContiguous).none()
                    || !image.xenoblade_gob_view
                    || !image.info.maxwell_gob_layout
                {
                    continue;
                }
                if all_format || image.info.r#type == ImageType::E3D {
                    if !to_invalidate.contains(&id) {
                        to_invalidate.push(id);
                    }
                } else if image.address_space == current_as && !split_views.contains(&id) {
                    split_views.push(id);
                }
            }
        }
        for id in to_invalidate {
            self.invalidate_xenoblade_gob_views(id);
        }
        for id in split_views {
            let (check, img_gpu_addr, img_size) = {
                let image = &self.slot_images[id];
                (image.xenoblade_gob_view, image.gpu_addr, image.guest_size_bytes as usize)
            };
            if check && self.has_full_native_provenance(img_gpu_addr, img_size) {
                self.invalidate_xenoblade_gob_views(id);
            }
        }
    }

    pub fn dma_buffer_image_copy(
        &mut self,
        runtime: &mut Runtime<'_>,
        copy_info: &dma::ImageCopy,
        buffer_operand: &dma::BufferOperand,
        image_operand: &dma::ImageOperand,
        image_id: ImageId,
        modifies_image: bool,
    ) -> (ImageId, BufferImageCopy) {
        let (level, base) =
            self.prepare_dma_image(runtime, image_id, image_operand.address, modifies_image);
        let copy = make_dma_buffer_image_copy(
            self.slot_images[image_id].info.format,
            level,
            base,
            copy_info,
            buffer_operand,
            image_operand,
        );
        (image_id, copy)
    }

    /// Records the download of an image into a buffer, and into staging memory that a later flush writes to guest memory.
    pub fn download_image_into_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        image_id: ImageId,
        buffer: BufferType,
        buffer_offset: usize,
        copies: &[BufferImageCopy],
        address: GPUVAddr,
        size: usize,
        stencil_low_override: Option<bool>,
    ) {
        let image = &mut self.slot_images[image_id];
        let mut new_buffer_download = BufferDownload { address, size, ..Default::default() };
        if let [copy] = copies {
            let block_width = surface::default_block_width(image.info.format);
            let block_height = surface::default_block_height(image.info.format);
            let bpp = u64::from(bytes_per_block(image.info.format));
            if block_width == 1
                && block_height == 1
                && bpp != 0
                && copy.image_extent.width != 0
                && copy.image_extent.height != 0
                && copy.image_extent.depth == 1
                && copy.image_subresource.num_layers == 1
            {
                let width = u64::from(copy.image_extent.width) * bpp;
                let row_length = if copy.buffer_row_length != 0 {
                    u64::from(copy.buffer_row_length)
                } else {
                    u64::from(copy.image_extent.width)
                };
                let pitch = row_length * bpp;
                let rows = u64::from(copy.image_extent.height);
                let copy_offset = copy.buffer_offset as u64;
                if pitch >= width && copy_offset <= size as u64 {
                    let remaining = size as u64 - copy_offset;
                    if width <= remaining && (rows == 1 || (remaining - width) / pitch >= rows - 1)
                    {
                        new_buffer_download.address = address + copy_offset;
                        new_buffer_download.data_offset = copy_offset as usize;
                        if width == pitch {
                            new_buffer_download.size = (width * rows) as usize;
                        } else {
                            new_buffer_download.row_bytes = width as usize;
                            new_buffer_download.row_pitch = pitch as usize;
                            new_buffer_download.rows = copy.image_extent.height;
                        }
                    }
                }
            }
        }
        let slot = self.slot_buffer_downloads.insert(new_buffer_download);
        self.uncommitted_downloads.push(PendingDownload::new(
            false,
            self.uncommitted_async_buffers.len(),
            slot,
        ));
        let download_map = runtime.download_staging_buffer(size, true);
        let buffers = [buffer, download_map.buffer];
        let buffer_offsets = [buffer_offset, download_map.offset as usize];
        self.uncommitted_async_buffers.push(download_map);
        runtime.download_image_buffers(
            image,
            &buffers,
            &buffer_offsets,
            copies,
            stencil_low_override,
        );
    }

    /// The end of a refresh that uploads nothing: `recycled` is the mark the refresh found on the
    /// image. A pooled image is given defined contents where it can (`may_allocate` allows staging
    /// memory for them); any other only its layout.
    fn leave_without_contents(
        &mut self,
        runtime: &mut Runtime<'_>,
        image_id: ImageId,
        recycled: bool,
        what: RecycledCase,
        may_allocate: bool,
    ) {
        let image = &mut self.slot_images[image_id];
        if !recycled {
            runtime.transition_image_layout(image);
            return;
        }
        match runtime.define_recycled_contents(image, may_allocate) {
            RecycledFill::Zeroed => self.tc_recycled_defined[what as usize] += 1,
            RecycledFill::HadContents => {}
            RecycledFill::Left => self.tc_recycled_left += 1,
        }
    }

    /// Refresh the contents (pixel data) of an image
    ///
    /// NoteHostOutOfMemory and the retries after it (texture_cache.h:4911-4929, 4966-4970, 5055-5082, 5090-5122, 5196-5208)
    /// have nothing to catch here.
    fn refresh_contents(&mut self, runtime: &mut Runtime<'_>, image_id: ImageId) {
        let image = &mut self.slot_images[image_id];
        if (image.flags & ImageFlagBits::CpuModified).none() {
            // Only upload modified images
            return;
        }
        // From here on the image is defined, by an upload or by LeaveWithoutContents, so only its
        // first refresh can see a pooled image's previous contents.
        let recycled = std::mem::take(&mut image.recycled);

        // Images uploaded by layer stay tracked while some of their layers are dirty.
        if (image.flags & ImageFlagBits::Tracked).none() {
            self.track_image(image_id);
        }
        let image = &mut self.slot_images[image_id];
        if (image.flags & ImageFlagBits::SparseTiles).any() {
            self.refresh_sparse_tiles(runtime, image_id);
            self.clear_rt_history(image_id);
            return;
        }

        image.flags &= !ImageFlagBits::CpuModified;
        image.load_tick = self.modification_tick;
        image.storage_written_levels = 0;

        // Made where a dropped GPU-written image left stale bytes (MarkStale): nothing to upload.
        // Pages the buffer cache wrote on the GPU may hold data written back since: upload those.
        let excluded =
            ImageFlagBits::Sparse | ImageFlagBits::SparseLayers | ImageFlagBits::Unbacked;
        if image.dirty_layers.is_empty()
            && (image.flags & excluded).none()
            && self.stale_pages.is_all(image.cpu_addr, image.guest_size_bytes)
        {
            if !crate::buffer_cache::nx2::nx2_may_be_gpu_written(
                image.cpu_addr,
                image.guest_size_bytes,
            ) {
                if !upload_stale() {
                    self.tc_stale_skips += 1;
                    self.tc_stale_skip_bytes += image.guest_size_bytes;
                    // Nothing is uploaded, and it is sampled as it is.
                    self.leave_without_contents(
                        runtime,
                        image_id,
                        recycled,
                        RecycledCase::StaleSkip,
                        true,
                    );
                    return;
                }
            } else {
                self.tc_stale_gpu_written += 1;
            }
        }

        if (image.flags & ImageFlagBits::SparseLayers).any() {
            self.refresh_sparse_layers(runtime, image_id);
            return;
        }
        if (image.flags & ImageFlagBits::CompactLayers).any() {
            // The bitmap is out of the image while its layers upload (UploadCompactLayers): a write
            // during the upload (MarkLayersWritten, which reading guest memory can reach) starts a
            // bitmap of its own instead of replacing the one being uploaded, and a failure puts the
            // layers being uploaded back, or leaves the whole image dirty if that is what it was.
            let num_layers = image.info.resources.layers as u32;
            struct Upload<'a, 'r> {
                cache: &'a mut TextureCache,
                runtime: &'a mut Runtime<'r>,
                image_id: ImageId,
            }
            fn bitmap<'s>(state: &'s mut Upload<'_, '_>) -> &'s mut Vec<u64> {
                &mut state.cache.slot_images[state.image_id].dirty_layers
            }
            fn all_dirty(state: &mut Upload<'_, '_>) -> bool {
                let image = &state.cache.slot_images[state.image_id];
                (image.flags & ImageFlagBits::CpuModified).any() && image.dirty_layers.is_empty()
            }
            fn upload(
                state: &mut Upload<'_, '_>,
                layers: &[u32],
            ) -> Result<(), std::convert::Infallible> {
                state.cache.upload_layers(state.runtime, state.image_id, layers);
                Ok(())
            }
            let mut state = Upload { cache: self, runtime: &mut *runtime, image_id };
            let Ok(()) = upload_compact_layers(&mut state, bitmap, num_layers, all_dirty, upload);
            runtime.insert_upload_memory_barrier();
            return;
        }
        if !image.dirty_layers.is_empty() && self.upload_written_layers(runtime, image_id) {
            runtime.insert_upload_memory_barrier();
            return;
        }
        let image = &mut self.slot_images[image_id];
        image.dirty_layers.clear();

        if (image.flags & ImageFlagBits::Unbacked).any() {
            // Nothing to upload into (and staging it could take tens of GB).
            runtime.transition_image_layout(image);
            return;
        }

        if image.info.num_samples > 1 && !runtime.can_upload_msaa() {
            log_warning!("MSAA image uploads are not implemented");
            // Not a pooled image's path: the pool is Vulkan's, whose runtime uploads MSAA.
            runtime.transition_image_layout(image);
            return;
        }
        if (image.flags & ImageFlagBits::AsynchronousDecode).any() {
            self.queue_async_decode(runtime, image_id);
            return;
        }

        if settings::values.gpu_unswizzle_enabled
            && is_pixel_format_bcn(image.info.format)
            && image.info.r#type == ImageType::E3D
            && image.info.resources.levels == 1
            && image.info.resources.layers == 1
            && map_size_bytes(image) as usize >= self.gpu_unswizzle_maxsize
            && (image.flags & ImageFlagBits::GpuModified).none()
        {
            self.queue_async_unswizzle(image_id);
            return;
        }
        let gpu_memory = self.gpu_memory.clone().expect("a channel is bound");
        if runtime.can_clear_zero_image(image) {
            let is_unbacked_zero =
                gpu_memory.is_range_unbacked_zero(image.gpu_addr, image.guest_size_bytes as usize);
            let mut is_all_zero = is_unbacked_zero;
            if !is_all_zero && map_size_bytes(image) >= 16 << 20 {
                is_all_zero = is_guest_image_all_zero(
                    &gpu_memory,
                    image.gpu_addr,
                    image.guest_size_bytes as usize,
                );
            }
            if is_all_zero {
                runtime.clear_zero_image(image);
                runtime.insert_upload_memory_barrier();
                return;
            }
        }
        // The chunks read guest memory into a buffer of their own (ExecuteUnswizzlePlan).
        let guest_size_bytes = image.guest_size_bytes;
        let map_size = map_size_bytes(image) as usize;
        if !self.upload_in_chunks(runtime, image_id) {
            let mut staging = runtime.upload_staging_buffer(map_size, false);
            self.upload_image_contents(runtime, image_id, &mut staging);
            runtime.insert_upload_memory_barrier();
        }
        self.images_uploaded += 1;
        self.uploaded_bytes += guest_size_bytes;
        self.largest_upload = self.largest_upload.max(guest_size_bytes);
        // C++ notes here what TickFrame marks as cold memory for the OS (HintCold), which is left out.
    }

    /// Upload a very large plain 2D image through several smaller staging buffers; false when it
    /// needs the usual whole upload.
    fn upload_in_chunks(&mut self, runtime: &mut Runtime<'_>, image_id: ImageId) -> bool {
        // A whole upload of a very large image needs a staging buffer of its full size (rounded up to
        // a power of two: 1 GiB for 600 MiB of data), which can fail when memory is tight.
        const MIN_SIZE: u32 = 64 << 20;
        let excluded = ImageFlagBits::Sparse
            | ImageFlagBits::Converted
            | ImageFlagBits::AcceleratedUpload
            | ImageFlagBits::Unbacked
            | ImageFlagBits::TrimmedLevels;
        let image = &self.slot_images[image_id];
        if (image.flags & excluded).any()
            || image.info.r#type != ImageType::E2D
            || map_size_bytes(image) < MIN_SIZE
        {
            return false;
        }
        let end = image.guest_size_bytes;
        if !self.upload_rows(runtime, image_id, 0, end) {
            return false;
        }
        runtime.insert_upload_memory_barrier();
        true
    }

    /// Uploads the GOB rows holding guest bytes [begin, end) of the image, 32 MiB at a time; false,
    /// before any upload, when the layout is not handled.
    fn upload_rows(
        &mut self,
        runtime: &mut Runtime<'_>,
        image_id: ImageId,
        begin: u64,
        end: u64,
    ) -> bool {
        const CHUNK_SIZE: u64 = 32 << 20;
        let gpu_memory = self.gpu_memory();
        let image = &mut self.slot_images[image_id];
        // A new image gets its layout as a whole first: each chunk's upload only transitions the
        // levels and layers it writes, and a chunk that fails would leave the rest without one.
        runtime.transition_image_layout(image);
        let mut offset = begin;
        while offset < end {
            let range = [(offset, (offset + CHUNK_SIZE).min(end))];
            let plan = plan_unswizzle_image_rows(image.gpu_addr, &image.info, &range);
            if !plan.layout_valid {
                if offset == begin {
                    return false; // layout not handled: one staging buffer after all
                }
            } else if !plan.copies.is_empty() {
                // Otherwise padding between levels or layers
                let mut staging = runtime.upload_staging_buffer(plan.total_host_bytes, false);
                execute_unswizzle_plan(&gpu_memory, &plan, staging.mapped_span_mut());
                runtime.upload_image(image, &staging, &plan.copies);
            }
            offset += CHUNK_SIZE;
        }
        true
    }

    /// Whether guest writes to the image are tracked per layer and only the written layers are
    /// uploaded (dirty_layers): huge accelerated ASTC arrays.
    fn uploads_by_layer(image: &ImageBase) -> bool {
        // Title 1's terrain arrays (8192x8192x68 ASTC, 1.45 GB each) get a few layers streamed in at a
        // time; re-decoding all of them for each took a 2 GiB staging buffer and stalled the GPU.

        // A sparse-layer array keeps the layer path it has always taken: its layers are bound and
        // uploaded one at a time as the guest maps them, and its guest range is the whole sparse
        // pool, so gating it on that range being continuous would put its arrays back on the full
        // upload the layer path exists to avoid.
        if (image.flags & ImageFlagBits::SparseLayers).any() {
            return true;
        }
        if !layers_by_offset(image.flags) {
            return false;
        }
        if (image.flags & ImageFlagBits::CompactLayers).any() {
            return true;
        }
        if uploads_admitted_layers(image.flags) {
            return true;
        }
        let unusual = ImageFlagBits::Unbacked | ImageFlagBits::Sparse | ImageFlagBits::Remapped;
        if image.info.r#type != ImageType::E2D
            || image.info.resources.layers <= 1
            || (image.flags & unusual).any()
        {
            return false;
        }
        if (image.flags & ImageFlagBits::AcceleratedUpload).any() {
            return image.guest_size_bytes >= u64::from(LAYER_UPLOAD_MIN_SIZE);
        }
        // A plain array whose layers are separate guest ranges: a few dirty layers need only their
        // own upload instead of the whole array's (Star Fox's portrait atlas and cutscene arrays).
        let excluded = ImageFlagBits::Converted
            | ImageFlagBits::TrimmedLevels
            | ImageFlagBits::AsynchronousDecode
            | ImageFlagBits::NonContiguous
            | ImageFlagBits::Rescaled;
        image.guest_size_bytes >= u64::from(PLAIN_ARRAY_UPLOAD_MIN_SIZE)
            && (image.flags & excluded).none()
            && !image.info.is_sparse
            && image.info.num_samples == 1
            && image.info.size.depth == 1
            && get_format_type(image.info.format) == SurfaceType::ColorTexture
            && image.info.layer_stride == calculate_layer_stride(&image.info)
    }

    /// Mark the layers of such an image that a CPU write touches as dirty.
    fn mark_layers_written(&mut self, image_id: ImageId, cpu_addr: DAddr, size: u64) {
        let image = &mut self.slot_images[image_id];
        if (image.flags & ImageFlagBits::CpuModified).any() && image.dirty_layers.is_empty() {
            image.gpu_written = false;
            image.cpu_replaced_layers.clear();
            return; // all of it is dirty already
        }
        let layers = image.info.resources.layers as u32;
        let words = layers.div_ceil(64) as usize;
        if (image.flags & ImageFlagBits::CpuModified).none() {
            image.flags |= ImageFlagBits::CpuModified;
            note_sampling_change();
            image.dirty_layers.clear();
            image.dirty_layers.resize(words, 0);
        }
        let begin = cpu_addr.max(image.cpu_addr) - image.cpu_addr;
        let end = (cpu_addr + size)
            .min(image.cpu_addr + image.guest_size_bytes)
            .saturating_sub(image.cpu_addr);
        let stride = u64::from(image.info.layer_stride);
        if end <= begin || stride == 0 {
            return;
        }
        let first = (begin / stride) as u32;
        let last = (((end - 1) / stride) as u32).min(layers - 1);
        for layer in first..=last {
            image.dirty_layers[layer as usize / 64] |= 1 << (layer % 64);
        }
        if image.gpu_written {
            if image.cpu_replaced_layers.len() < words {
                image.cpu_replaced_layers.resize(words, 0);
            }
            for layer in first..=last {
                image.cpu_replaced_layers[layer as usize / 64] |= 1 << (layer % 64);
            }
        }
    }

    /// Marks the guest bytes of a sparse-tile image a CPU write touches as dirty.
    fn mark_range_written(&mut self, image_id: ImageId, cpu_addr: DAddr, size: u64) {
        let image = &mut self.slot_images[image_id];
        if (image.flags & ImageFlagBits::CpuModified).any() && image.dirty_ranges.is_empty() {
            image.gpu_written = false;
            image.cpu_replaced_ranges.clear();
            return; // all of it is dirty already
        }
        let begin = cpu_addr.max(image.cpu_addr);
        let end = (cpu_addr + size).min(image.cpu_addr + image.guest_size_bytes);
        if end <= begin {
            return;
        }
        image.flags |= ImageFlagBits::CpuModified;
        note_sampling_change();
        let range = (begin - image.cpu_addr, end - begin);
        image.dirty_ranges.push(range);
        if image.gpu_written {
            image.cpu_replaced_ranges.push(range);
        }
    }

    /// Binds and uploads the host tiles of a sparse-tile image the guest wrote.
    fn refresh_sparse_tiles(&mut self, runtime: &mut Runtime<'_>, image_id: ImageId) {
        // The ranges written since the last upload, or, for a new image, all of it that can hold
        // data (the tiles the game maps there, or the blocks written).
        let image = &self.slot_images[image_id];
        let discovered_ranges;
        let ranges = if image.dirty_ranges.is_empty() {
            discovered_ranges = crate::nx2::nx2_sparse_data_ranges(
                &runtime.sparse_regions,
                image.gpu_addr,
                image.guest_size_bytes,
            );
            &discovered_ranges
        } else {
            &image.dirty_ranges
        };
        let rects = sparse_tile_rects(
            &image.info,
            ranges,
            image.sparse_tile_width(),
            image.sparse_tile_height(),
            image.sparse_tail_level(),
        );
        if !rects.is_empty() && !self.bind_sparse_tiles(runtime, image_id, &rects) {
            runtime.transition_image_layout(&mut self.slot_images[image_id]);
            return;
        }
        let gpu_memory = self.gpu_memory();
        let image = &mut self.slot_images[image_id];
        if rects.is_empty() {
            runtime.transition_image_layout(image);
        } else {
            let bytes = unswizzled_rects_bytes(&image.info, &rects);
            let mut staging = runtime.upload_staging_buffer(bytes, false);
            let copies = unswizzle_image_rects(
                &gpu_memory,
                image.gpu_addr,
                &image.info,
                &rects,
                staging.mapped_span_mut(),
            );
            runtime.upload_image(image, &staging, &copies);
            runtime.insert_upload_memory_barrier();
            self.images_uploaded += 1;
            self.uploaded_bytes += bytes as u64;
        }
        image.dirty_ranges.clear();
        image.flags &= !ImageFlagBits::CpuModified;
        image.load_tick = self.modification_tick;
        image.storage_written_levels = 0;
    }

    /// RegisterImage counts what an image has bound by then; later binds are added here.
    fn count_bound_memory(&mut self, image_id: ImageId, bound_bytes: u64) {
        let image = &self.slot_images[image_id];
        if (image.flags & ImageFlagBits::Registered).any() {
            self.total_used_memory = self
                .total_used_memory
                .wrapping_add(Self::image_memory_bytes(image).wrapping_sub(bound_bytes));
        }
    }

    /// Binds the host tiles of a sparse-tile image the rectangles need, counting their memory.
    fn bind_sparse_tiles(
        &mut self,
        runtime: &mut Runtime<'_>,
        image_id: ImageId,
        rects: &[LevelRect],
    ) -> bool {
        let image = &mut self.slot_images[image_id];
        let bound_bytes = Self::image_memory_bytes(image);
        let bound = runtime.bind_tiles(image, rects);
        self.count_bound_memory(image_id, bound_bytes);
        bound
    }

    /// Gives a sparse-tile image memory for all its tiles (before the GPU writes it whole).
    fn back_sparse_tiles_whole(&mut self, runtime: &mut Runtime<'_>, image_id: ImageId) -> bool {
        let image = &mut self.slot_images[image_id];
        let bound_bytes = Self::image_memory_bytes(image);
        let backed = runtime.back_tiles_whole(image);
        self.count_bound_memory(image_id, bound_bytes);
        backed
    }

    /// Upload only the dirty layers of such an image; false when it needs a whole upload.
    fn upload_written_layers(&mut self, runtime: &mut Runtime<'_>, image_id: ImageId) -> bool {
        let image = &mut self.slot_images[image_id];
        let accelerated = (image.flags & ImageFlagBits::AcceleratedUpload).any();
        if !accelerated && !Self::uploads_by_layer(image) {
            return false;
        }
        let num_layers = image.info.resources.layers as u32;
        // Out of the image while its layers upload (TakenDirtyLayers).
        let written = TakenDirtyLayers::new(&mut image.dirty_layers);
        let layers = dirty_layer_list(written.words(), num_layers);
        if layers.is_empty() || layers.len() == num_layers as usize {
            return false;
        }
        self.upload_layers(runtime, image_id, &layers);
        true
    }

    /// Binds and uploads the layers of a sparse-layer image the guest wrote.
    fn refresh_sparse_layers(&mut self, runtime: &mut Runtime<'_>, image_id: ImageId) {
        // The layers written since the last upload, or, for a new image, every layer any of whose
        // blocks has been written.
        let image = &mut self.slot_images[image_id];
        let num_layers = image.info.resources.layers as u32;
        let stride = u64::from(image.info.layer_stride);
        let layers: Vec<u32> = (0..num_layers)
            .filter(|&layer| {
                if image.dirty_layers.is_empty() {
                    !crate::nx2::nx2_sparse_unwritten(
                        &runtime.sparse_regions,
                        image.gpu_addr + u64::from(layer) * stride,
                        stride,
                    )
                } else {
                    (image.dirty_layers[layer as usize / 64] >> (layer % 64)) & 1 != 0
                }
            })
            .collect();
        image.dirty_layers.clear();
        let bound = if layers.is_empty() {
            Vec::new()
        } else {
            self.bind_sparse_layers(runtime, image_id, &layers)
        };
        if bound.is_empty() {
            runtime.transition_image_layout(&mut self.slot_images[image_id]);
            return;
        }
        self.upload_layers(runtime, image_id, &bound);
        runtime.insert_upload_memory_barrier();
    }

    /// Binds layers of a sparse-layer image, counting their memory; the ones that got memory.
    fn bind_sparse_layers(
        &mut self,
        runtime: &mut Runtime<'_>,
        image_id: ImageId,
        layers: &[u32],
    ) -> Vec<u32> {
        let image = &mut self.slot_images[image_id];
        let bound_bytes = Self::image_memory_bytes(image);
        let bound = runtime.bind_layers(image, layers);
        self.count_bound_memory(image_id, bound_bytes);
        bound
    }

    /// Uploads the given layers of an array.
    fn upload_layers(&mut self, runtime: &mut Runtime<'_>, image_id: ImageId, layers: &[u32]) {
        // At most 32 MiB of layers per staging buffer, as UploadInChunks: all of a sparse array's
        // bound layers at once took a 128 MiB one an 8 GB laptop had no memory for (#262).
        const CHUNK_BYTES: usize = 32 << 20;
        let gpu_memory = self.gpu_memory();
        let image = &self.slot_images[image_id];
        let layer_stride = image.info.layer_stride as usize;
        let compact = (image.flags & ImageFlagBits::CompactLayers).any();
        let first_level = if compact { image.host_level_offset } else { 0 };
        let mip_offset = if compact {
            full_upload_swizzles(&image.info)[first_level as usize].buffer_offset as usize
        } else {
            0
        };
        let upload_stride = layer_stride - mip_offset;
        let chunk_layers = (CHUNK_BYTES / upload_stride.max(1)).max(1);
        if layers.len() > chunk_layers {
            for chunk in layers.chunks(chunk_layers) {
                self.upload_layers(runtime, image_id, chunk);
            }
            return;
        }
        if (image.flags & ImageFlagBits::AcceleratedUpload).none() {
            // Plain formats: each layer unswizzled on its own into its layer of the image.
            let mut layer_info = image.info;
            layer_info.resources.layers = 1;
            if compact {
                layer_info.resources.levels = host_mip_level_count(
                    layer_info.size.width,
                    layer_info.size.height,
                    1,
                    layer_info.resources.levels as u32,
                ) as i32;
            }
            let mut host_info = layer_info;
            if compact {
                host_info.size.width = (host_info.size.width >> first_level).max(1);
                host_info.size.height = (host_info.size.height >> first_level).max(1);
                host_info.resources.levels -= first_level as i32;
            }
            let layer_size = calculate_unswizzled_size_bytes(&host_info) as usize;
            let excluded =
                ImageFlagBits::Sparse | ImageFlagBits::Converted | ImageFlagBits::TrimmedLevels;
            if layers.len() == 1
                && layer_size >= 64 << 20
                && !compact
                && (image.flags & ImageFlagBits::SparseLayers).any()
                && (image.flags & excluded).none()
                && upload_stride == calculate_layer_stride(&image.info) as usize
            {
                let begin = u64::from(layers[0]) * upload_stride as u64;
                if self.upload_rows(runtime, image_id, begin, begin + upload_stride as u64) {
                    self.images_uploaded += 1;
                    self.uploaded_bytes += upload_stride as u64;
                    self.layer_uploads += 1;
                    return;
                }
            }
            let image = &mut self.slot_images[image_id];
            let mut staging = runtime.upload_staging_buffer(layer_size * layers.len(), false);
            let mut copies = Vec::new();
            for (i, &layer) in layers.iter().enumerate() {
                let layer_addr =
                    image.gpu_addr + u64::from(layer) * layer_stride as u64 + mip_offset as u64;
                self.swizzle_data_buffer.resize_destructive(upload_stride);
                gpu_memory.read_block_unsafe(layer_addr, &mut self.swizzle_data_buffer);
                let layer_copies = unswizzle_image(
                    &gpu_memory,
                    layer_addr,
                    &layer_info,
                    &self.swizzle_data_buffer,
                    &mut staging.mapped_span_mut()[i * layer_size..(i + 1) * layer_size],
                    None,
                    first_level,
                );
                for mut copy in layer_copies {
                    copy.buffer_offset += i * layer_size;
                    copy.image_subresource.base_layer = layer as i32;
                    copies.push(copy);
                }
            }
            runtime.upload_image(image, &staging, &copies);
            self.images_uploaded += 1;
            self.uploaded_bytes += (upload_stride * layers.len()) as u64;
            self.layer_uploads += 1;
            return;
        }
        // Each layer's mip chain from the first level the host keeps on (as UploadImageContents).
        let (staging, uploads, tail) = self.read_host_levels(runtime, image_id, layers, None);
        let staging = staging.expect("made there");
        let image = &mut self.slot_images[image_id];
        runtime.accelerate_image_upload_layers(image, &staging, &uploads, layers);
        self.images_uploaded += 1;
        self.uploaded_bytes += (tail * layers.len()) as u64;
        self.layer_uploads += 1;
    }

    /// Reads each layer's tail of the mip chain, from the first level that exists on the host, into a compact buffer: into
    /// `staging`, or into one made for it. Gives the levels in it and the size of a tail, which is its layer stride.
    fn read_host_levels(
        &mut self,
        runtime: &mut Runtime<'_>,
        image_id: ImageId,
        layers: &[u32],
        staging: Option<&mut StagingBufferRef>,
    ) -> (Option<StagingBufferRef>, Vec<SwizzleParameters>, usize) {
        let gpu_memory = self.gpu_memory();
        let image = &self.slot_images[image_id];
        let mut uploads = full_upload_swizzles(&image.info);
        let level_offset = uploads[image.host_level_offset as usize].buffer_offset;
        let tail = image.info.layer_stride as usize - level_offset as usize;
        let mut made = None;
        let staging = match staging {
            Some(staging) => staging,
            None => made.insert(runtime.upload_staging_buffer(tail * layers.len(), false)),
        };
        for (&layer, data) in layers.iter().zip(staging.mapped_span_mut().chunks_exact_mut(tail)) {
            gpu_memory.read_block(
                &mut |addr, size, which| runtime.flush_region(addr, size, which),
                image.gpu_addr
                    + u64::from(layer) * u64::from(image.info.layer_stride)
                    + level_offset as u64,
                data,
                CacheType::NO_TEXTURE_CACHE,
            );
        }
        uploads.drain(..image.host_level_offset as usize);
        for upload in &mut uploads {
            upload.buffer_offset -= level_offset;
        }
        (made, uploads, tail)
    }

    /// Upload data from guest to an image
    fn upload_image_contents(
        &mut self,
        runtime: &mut Runtime<'_>,
        image_id: ImageId,
        staging: &mut StagingBufferRef,
    ) {
        let gpu_memory = self.gpu_memory();
        let image = &self.slot_images[image_id];
        let gpu_addr = image.gpu_addr;
        let accelerated = (image.flags & ImageFlagBits::AcceleratedUpload).any();

        if accelerated && image.host_level_offset != 0 {
            // Only levels >= host_level_offset exist on the host: read each layer's tail of the mip
            // chain into a compact buffer (layer stride = that tail's size) and decode those levels.
            let layers: Vec<u32> = (0..image.info.resources.layers as u32).collect();
            let (_, uploads, _) = self.read_host_levels(runtime, image_id, &layers, Some(staging));
            runtime.accelerate_image_upload(
                &mut self.slot_images[image_id],
                staging,
                &uploads,
                0,
                0,
            );
            return;
        }

        // Single-slice 3D images with block.depth > 0 only read 1/(1<<block.depth) of guest_size_bytes.
        // Reading only z=0 GOB columns avoids prefaulting and copying unused interleaved slices.
        if !accelerated
            && image.info.r#type == ImageType::E3D
            && image.info.size.depth == 1
            && image.info.resources.levels == 1
            && image.info.resources.layers == 1
            && image.info.block.depth > 0
            && image.info.num_samples == 1
            && try_read_single_slice_3d(
                &gpu_memory,
                gpu_addr,
                &image.info,
                image.guest_size_bytes as usize,
                &mut self.swizzle_data_buffer,
            )
        {
            let mut compact_info = image.info;
            compact_info.block.depth = 0;
            self.unswizzle_and_upload(runtime, image_id, &compact_info, staging);
            return;
        }
        if accelerated {
            let mapped_span = staging.mapped_span_mut();
            if mapped_span.len() >= 1 << 20 {
                gpu_memory.flush_region(
                    &mut |addr, size, which| runtime.flush_region(addr, size, which),
                    gpu_addr,
                    mapped_span.len(),
                    CacheType::NO_TEXTURE_CACHE,
                );
                read_block_parallel(&gpu_memory, gpu_addr, mapped_span);
            } else {
                gpu_memory.read_block(
                    &mut |addr, size, which| runtime.flush_region(addr, size, which),
                    gpu_addr,
                    mapped_span,
                    CacheType::NO_TEXTURE_CACHE,
                );
            }
            let uploads = full_upload_swizzles(&image.info);
            runtime.accelerate_image_upload(
                &mut self.slot_images[image_id],
                staging,
                &uploads,
                0,
                0,
            );
            return;
        }

        // C++ reads a range that is continuous in host memory in place (GetSpan). There are no pointers into guest memory.
        self.swizzle_data_buffer.resize_destructive(image.guest_size_bytes as usize);
        read_block_parallel(&gpu_memory, gpu_addr, &mut self.swizzle_data_buffer);
        let info = image.info;
        self.unswizzle_and_upload(runtime, image_id, &info, staging);
    }

    /// The end of UploadImageContents: unswizzles `swizzle_data_buffer`, laid out as `swizzle_info`, into the staging
    /// buffer, converts it if the host lacks the format, and records the upload.
    fn unswizzle_and_upload(
        &mut self,
        runtime: &mut Runtime<'_>,
        image_id: ImageId,
        swizzle_info: &ImageInfo,
        staging: &mut StagingBufferRef,
    ) {
        let gpu_memory = self.gpu_memory();
        let image = &mut self.slot_images[image_id];
        let converted = (image.flags & ImageFlagBits::Converted).any();
        if converted {
            self.unswizzle_data_buffer.resize_destructive(image.unswizzled_size_bytes as usize);
        }
        let output: &mut [u8] =
            if converted { &mut self.unswizzle_data_buffer } else { staging.mapped_span_mut() };
        let mut copies = unswizzle_image(
            &gpu_memory,
            image.gpu_addr,
            swizzle_info,
            &self.swizzle_data_buffer,
            output,
            Some(&mut self.unswizzle_worker),
            0,
        );
        if converted {
            convert_image(
                &self.unswizzle_data_buffer,
                &image.info,
                staging.mapped_span_mut(),
                &mut copies,
            );
        }
        runtime.upload_image(image, staging, &copies);
    }

    /// Create an image view from a guest descriptor (`texture_cache.h:5770-5880`).
    fn create_image_view(
        &mut self,
        runtime: &mut Runtime<'_>,
        raw_config: &TICEntry,
        retry: &mut bool,
    ) -> ImageViewId {
        let native = self.gpu_memory().uses_native_tiling();
        let config = texture_view_header(*raw_config, native);
        let mut info = ImageInfo::from_tic(&config);
        if info.r#type == ImageType::Buffer {
            let view_info = ImageViewInfo::from_tic(&config, 0);
            let view = runtime.new_buffer_view(&info, &view_info, config.address());
            return self.slot_image_views.insert(view);
        }
        let layer_offset = u64::from(config.base_layer()) * u64::from(info.layer_stride);
        let image_gpu_addr = config.address() - layer_offset;
        let mut image_id = ImageId::default();
        let any_format = uses_all_format_hinted_maxwell_gob();
        let mut hinted_gob = native
            && uses_hinted_maxwell_gob()
            && crate::texture_cache::image_info::is_maxwell_gob_upload(&info, &config, any_format);
        let mut native_provenance_override = false;
        if hinted_gob {
            let size = calculate_guest_size_in_bytes(&info) as usize;
            if any_format {
                if let Some(cpu_addr) = self.image_cpu_address(image_gpu_addr, size) {
                    hinted_gob = !self.native_order_pages.any(cpu_addr, size as u64);
                    if hinted_gob {
                        self.for_each_image_in_region_ro(cpu_addr, size, |_, existing| {
                            if has_native_gpu_written_layout(existing) {
                                hinted_gob = false;
                            }
                            !hinted_gob
                        });
                    }
                }
            } else if self.has_full_native_provenance(image_gpu_addr, size) {
                hinted_gob = false;
            }
            if !hinted_gob {
                info.maxwell_gob_layout = false;
                native_provenance_override = true;
            }
        }
        if hinted_gob {
            info.maxwell_gob_layout = false;
            let native_id = self.find_image_retry(
                runtime,
                &info,
                image_gpu_addr,
                RelaxedOptions::default(),
                None,
            );
            if native_id.is_valid() {
                let image = &self.slot_images[native_id];
                if image.is_safe_gpu_copy()
                    && image.gpu_addr == image_gpu_addr
                    && image.info.format == info.format
                    && image.info.size == info.size
                    && (image.flags & ImageFlagBits::GuestReplacedContents).none()
                    && !image.overlapping_images.iter().any(|&other_id| {
                        is_newer_maxwell_write(&self.slot_images[other_id], image.modification_tick)
                    })
                {
                    image_id = native_id;
                }
            }
            info.maxwell_gob_layout = !image_id.is_valid();
        }
        if !image_id.is_valid() {
            image_id = self.find_or_insert_image(
                runtime,
                None,
                &info,
                image_gpu_addr,
                RelaxedOptions::default(),
                Some(retry),
            );
        }
        if !image_id.is_valid() {
            return NULL_IMAGE_VIEW_ID;
        }
        let image = &self.slot_images[image_id];
        let Some(base) = image.try_find_base(config.address()) else {
            log_warning!(
                "No subresource of image {:#x} at {:#x}, dropping the view",
                image.gpu_addr,
                config.address()
            );
            return NULL_IMAGE_VIEW_ID;
        };
        debug_assert!(base.level == 0);
        let view_info = ImageViewInfo::from_tic(&config, base.layer);
        let image_view_id = self.find_or_emplace_image_view(runtime, image_id, &view_info);
        self.slot_image_views[image_view_id].flags |= ImageViewFlagBits::Strong;
        self.slot_images[image_id].flags |= ImageFlagBits::Strong;
        self.slot_images[image_id].xenoblade_gob_view |= hinted_gob || native_provenance_override;
        image_view_id
    }

    /// Find or create an image from the given parameters
    ///
    /// `maxwell3d` is the bound engine when a clear or a draw looks up its render targets (`JoinImages` reads its registers).
    fn find_or_insert_image(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: Option<&Maxwell3D>,
        info: &ImageInfo,
        gpu_addr: GPUVAddr,
        options: RelaxedOptions,
        retry: Option<&mut bool>,
    ) -> ImageId {
        let mut deferred = false;
        let image_id = self.find_image_retry(runtime, info, gpu_addr, options, Some(&mut deferred));
        if image_id.is_valid() {
            return image_id;
        }
        if deferred {
            if let Some(retry) = retry {
                *retry = true;
            }
            return ImageId::default();
        }
        self.insert_image(runtime, maxwell3d, info, gpu_addr, options)
    }

    /// Find an image from the given parameters
    fn find_image(
        &mut self,
        runtime: &mut Runtime<'_>,
        info: &ImageInfo,
        gpu_addr: GPUVAddr,
        options: RelaxedOptions,
    ) -> ImageId {
        self.find_image_retry(runtime, info, gpu_addr, options, None)
    }

    fn find_image_retry(
        &mut self,
        runtime: &mut Runtime<'_>,
        info: &ImageInfo,
        gpu_addr: GPUVAddr,
        options: RelaxedOptions,
        retry: Option<&mut bool>,
    ) -> ImageId {
        let size = calculate_guest_size_in_bytes(info);
        let Some(cpu_addr) = self.image_cpu_address(gpu_addr, size as usize) else {
            return ImageId::default();
        };
        let uses_native_tiling = self.gpu_memory().uses_native_tiling();
        if let Some(retry) = retry {
            if info.maxwell_gob_layout
                && uses_native_tiling
                && !self.gob_view_bytes_ready(runtime, cpu_addr, size, false)
            {
                *retry = true;
                // No image, not the null image: NULL_IMAGE_ID is slot 0 and tests true.
                return ImageId::default();
            }
        }
        let broken_views = runtime.has_broken_texture_view_formats()
            || (options & RelaxedOptions::ForceBrokenViews).any();
        let native_bgr = runtime.has_native_bgr();
        let native_tiling = uses_native_tiling && !info.maxwell_gob_layout;
        let flexible_formats = (options & RelaxedOptions::Format).any();
        let mut image_ids: Vec<ImageId> = Vec::new();
        for existing_image_id in self.images_in_region(cpu_addr, size as usize) {
            let existing_image = &self.slot_images[existing_image_id];
            if (existing_image.flags & ImageFlagBits::Remapped).any() {
                continue;
            }
            let existing = &existing_image.info;
            let matches = if info.r#type == ImageType::Linear
                || existing.r#type == ImageType::Linear
            {
                let strict_size = (options & RelaxedOptions::Size).none()
                    && (existing_image.flags & ImageFlagBits::Strong).any();
                existing_image.gpu_addr == gpu_addr
                    && existing.r#type == info.r#type
                    && existing.pitch() == info.pitch()
                    && is_pitch_linear_same_size(existing, info, strict_size)
                    && is_view_compatible(existing.format, info.format, broken_views, native_bgr)
            } else {
                existing.native_tiling == native_tiling
                    && is_subresource(
                        info,
                        existing_image,
                        gpu_addr,
                        options,
                        broken_views,
                        native_bgr,
                    )
            };
            if matches {
                image_ids.push(existing_image_id);
                if !flexible_formats && existing.format == info.format {
                    break;
                }
            }
        }
        self.most_recent_image(&image_ids)
    }

    /// The end of FindImage and FindDMAImage: the first of the most recently modified ones, as `std::ranges::max_element`
    /// finds it, or no image.
    fn most_recent_image(&self, image_ids: &[ImageId]) -> ImageId {
        let Some(&first) = image_ids.first() else { return ImageId::default() };
        image_ids[1..].iter().fold(first, |best, &id| {
            if self.slot_images[id].modification_tick > self.slot_images[best].modification_tick {
                id
            } else {
                best
            }
        })
    }

    /// Return true if the image can be rescaled
    fn image_can_rescale(&mut self, image_id: ImageId) -> bool {
        let image = &self.slot_images[image_id];
        if !image.info.rescaleable || (image.flags & ImageFlagBits::CompactLayers).any() {
            return false;
        }
        let resolution = &settings::values.resolution_info;
        // Past the device's limits the scaled image is invalid. Ocarina of Time's 12288x12288
        // sun shadow map is 18432 wide at 1.5x and 24576 at 2x, over AMD's 16384, and drawing
        // into it hangs the GPU (#1885).
        if !scaled_image_fits(&image.info, resolution, self.max_scaled_extent) {
            return false;
        }
        if resolution.downscale && !image.info.downscaleable {
            return false;
        }
        if resolution.downscale {
            let info = &image.info;
            let levels = host_mip_level_count(
                info.size.width,
                info.size.height,
                info.size.depth,
                info.resources.levels as u32,
            );
            let width = resolution.scale_up(info.size.width);
            let height = if info.r#type == ImageType::E2D {
                resolution.scale_up(info.size.height)
            } else {
                info.size.height
            };
            if host_mip_level_count(width, height, info.size.depth, levels) < levels {
                return false;
            }
        }
        if (image.flags & (ImageFlagBits::Rescaled | ImageFlagBits::CheckingRescalable)).any() {
            return true;
        }
        if (image.flags & ImageFlagBits::IsRescalable).any() {
            return true;
        }
        let aliases: Vec<ImageId> = image.aliased_images.iter().map(|alias| alias.id).collect();
        self.slot_images[image_id].flags |= ImageFlagBits::CheckingRescalable;
        for alias_id in aliases {
            if !self.image_can_rescale(alias_id) {
                self.slot_images[image_id].flags &= !ImageFlagBits::CheckingRescalable;
                return false;
            }
        }
        let image = &mut self.slot_images[image_id];
        image.flags &= !ImageFlagBits::CheckingRescalable;
        image.flags |= ImageFlagBits::IsRescalable;
        true
    }

    /// Takes the views out of the bound render targets, marking them dirty: whether one was bound.
    fn unbind_render_target_views(&mut self, views: &[ImageViewId]) -> bool {
        let mut any_rt_dirty = false;
        let mut marks = RenderTargetsDirty::default();
        for &image_view_id in views {
            for rt in 0..NUM_RT {
                if self.render_targets.color_buffer_ids[rt] == image_view_id {
                    self.render_targets.color_buffer_ids[rt] = ImageViewId::default();
                    marks.color_buffers[rt] = true;
                    any_rt_dirty = true;
                }
            }
            if self.render_targets.depth_buffer_id == image_view_id {
                self.render_targets.depth_buffer_id = ImageViewId::default();
                marks.zeta_buffer = true;
                any_rt_dirty = true;
            }
        }
        if any_rt_dirty && self.current_channel_id != UNSET_CHANNEL {
            let dirty = &mut self.channel_state_mut().dirty;
            for (flag, mark) in dirty.color_buffers.iter_mut().zip(marks.color_buffers) {
                *flag |= mark;
            }
            dirty.zeta_buffer |= marks.zeta_buffer;
        }
        any_rt_dirty
    }

    fn mark_render_targets_flag(&mut self) {
        if self.current_channel_id != UNSET_CHANNEL {
            self.channel_state_mut().dirty.render_targets = true;
        }
    }

    fn invalidate_scale(&mut self, image_id: ImageId) {
        // Active views swap out for the new scale: a fast draw delta draw must not keep old ones.
        nx2_fast_draw::break_(nx2_fast_draw::Reason::Invalidation, 0);
        self.scale_epoch += 1;
        self.image_structure_serial += 1;
        let frame_tick = self.frame_tick;
        let image = &mut self.slot_images[image_id];
        if image.scale_tick <= frame_tick {
            image.scale_tick = frame_tick + 1;
        }
        let image_view_ids = image.image_view_ids.clone();
        if !image_view_ids.is_empty() {
            if self.unbind_render_target_views(&image_view_ids) {
                self.mark_render_targets_flag();
            }
            self.remove_image_view_references(&image_view_ids);
            self.evict_image_view_tic_slots(&image_view_ids);
            // Both original and scaled VkImages live until DeleteImage: keep the old scale's
            // ImageViews and Framebuffers cached in the alternate list instead of destroying and
            // recreating them on ScaleUp <-> ScaleDown ping-pong.
            for &image_view_id in &image_view_ids {
                self.slot_image_views.bump_generation(image_view_id);
                self.image_view_removal_serial += 1;
            }
        }
        self.has_deleted_images = true;
        let image: &mut ImageBase = &mut self.slot_images[image_id];
        std::mem::swap(&mut image.image_view_ids, &mut image.alternate_image_view_ids);
        std::mem::swap(&mut image.image_view_infos, &mut image.alternate_image_view_infos);
        self.churn.invalidations += 1;
    }

    fn get_scaled_image_size_bytes(image: &ImageBase) -> u64 {
        let resolution = &settings::values.resolution_info;
        let scale_up = u64::from(resolution.up_scale * resolution.up_scale);
        let down_shift = resolution.down_shift + resolution.down_shift;
        let image_size_bytes = image.guest_size_bytes.max(u64::from(image.unswizzled_size_bytes));
        let tentative_size = (image_size_bytes * scale_up) >> down_shift;
        align_up(tentative_size, 1024)
    }

    /// Device memory of an image by its guest and unswizzled sizes, for the cache's total.
    fn image_memory_bytes(image: &Image) -> u64 {
        if (image.flags & ImageFlagBits::Unbacked).any() {
            // No device memory but what BindLayers gave a SparseLayers image: at its full size (GBs
            // for title 1's sparse terrain images), deleting it would look to the collector like
            // freeing that much.
            return image.sparse_bound_bytes();
        }
        if (image.flags & ImageFlagBits::CompactLayers).any() {
            return image.memory_block().size;
        }
        let mut tentative_size = image.guest_size_bytes.max(u64::from(image.unswizzled_size_bytes));
        if (is_pixel_format_astc(image.info.format)
            && (image.flags & ImageFlagBits::AcceleratedUpload).any())
            || (image.flags & ImageFlagBits::Converted).any()
        {
            tentative_size = surface::transcoded_astc_size(tentative_size, image.info.format);
        }
        align_up(tentative_size, 1024)
    }

    /// Device memory the allocator gave an image, or `image_memory_bytes` where it has none of its own.
    fn image_allocation_bytes(image: &Image) -> u64 {
        // ImageMemoryBytes counts ASTC kept as RGBA8 (uneven block mips on AMD) at its BC size. Where
        // usage comes from the driver, the difference would count as memory that isn't images.
        let bytes = image.memory_block().size;
        if bytes != 0 {
            return bytes;
        }
        Self::image_memory_bytes(image)
    }

    fn queue_async_decode(&mut self, runtime: &mut Runtime<'_>, image_id: ImageId) {
        let gpu_memory = self.gpu_memory();
        let image = &mut self.slot_images[image_id];
        if (image.flags & ImageFlagBits::Converted).none() {
            log_error!("Unimplemented: an asynchronous decode of an image that is not converted");
        }

        image.flags |= ImageFlagBits::IsDecoding;
        self.async_decodes_queued += 1;
        let decode = Arc::new(AsyncDecodeContext {
            image_id,
            data: Mutex::new(AsyncDecodeData::default()),
            complete: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
        });
        self.async_decodes.push(decode.clone());

        let mut local_unswizzle_data_buffer = vec![0; image.unswizzled_size_bytes as usize];
        self.swizzle_data_buffer.resize_destructive(image.guest_size_bytes as usize);
        gpu_memory.read_block_unsafe(image.gpu_addr, &mut self.swizzle_data_buffer);
        let copies = unswizzle_image(
            &gpu_memory,
            image.gpu_addr,
            &image.info,
            &self.swizzle_data_buffer,
            &mut local_unswizzle_data_buffer,
            None,
            0,
        );
        let out_size = map_size_bytes(image) as usize;
        if (image.flags & ImageFlagBits::ZeroFilled).none() {
            // Until the decode lands (a second or more while title 1 streams ~40 textures a second)
            // a new image showed whatever its memory last held, often other textures. Zero blocks
            // read as opaque black (BC1) or transparent (BC3) instead.
            image.flags |= ImageFlagBits::ZeroFilled;
            let mut zero_copies = copies.clone();
            converted_layout(&image.info, &mut zero_copies);
            let mut staging = runtime.upload_staging_buffer(out_size, false);
            staging.mapped_span_mut()[..out_size].fill(0);
            runtime.upload_image(image, &staging, &zero_copies);
            runtime.insert_upload_memory_barrier();
        }

        let info = image.info;
        self.schedule_async_decode(decode, out_size, copies, info, local_unswizzle_data_buffer);
    }

    /// Queues the decode of already unswizzled guest data on the decode worker.
    fn schedule_async_decode(
        &mut self,
        decode: Arc<AsyncDecodeContext>,
        out_size: usize,
        mut copies: Vec<BufferImageCopy>,
        info: ImageInfo,
        input: Vec<u8>,
    ) {
        self.texture_decode_worker.queue_work(move |_| {
            let mut decoded_data = ScratchBuffer::default();
            decoded_data.resize_destructive(out_size);
            convert_image(&input, &info, &mut decoded_data, &mut copies);

            let mut data = decode.data.lock().unwrap_or_else(PoisonError::into_inner);
            data.decoded_data = decoded_data;
            data.copies = copies;
            decode.complete.store(true, Ordering::Release);
        });
    }

    fn queue_async_unswizzle(&mut self, image_id: ImageId) {
        let image = &mut self.slot_images[image_id];
        if (image.flags & ImageFlagBits::IsDecoding).any() {
            return;
        }

        image.flags |= ImageFlagBits::IsDecoding;

        self.unswizzle_queue.push_back(PendingUnswizzle {
            image_id,
            info: image.info,
            current_offset: 0,
            total_size: 0,
            staging_buffer: None,
            last_submitted_offset: 0,
            bytes_per_slice: 0,
            initialized: false,
        });
    }

    fn tick_async_decode(&mut self, runtime: &mut Runtime<'_>) {
        let mut has_uploads = false;
        let mut i = 0;
        while i < self.async_decodes.len() {
            if !self.async_decodes[i].complete.load(Ordering::Acquire) {
                i += 1;
                continue;
            }
            let async_decode = self.async_decodes.remove(i);
            if async_decode.cancelled.load(Ordering::Relaxed) {
                continue;
            }
            let image_id = async_decode.image_id;
            let data = async_decode.data.lock().unwrap_or_else(PoisonError::into_inner);
            if data.failed {
                // A newer decode of this image finishes it; otherwise upload it again later.
                let superseded = self.async_decodes[i..].iter().any(|other| {
                    other.image_id == image_id && !other.cancelled.load(Ordering::Relaxed)
                });
                if !superseded {
                    let image = &mut self.slot_images[image_id];
                    image.flags &= !ImageFlagBits::IsDecoding;
                    image.flags |= ImageFlagBits::CpuModified;
                    note_sampling_change();
                    if (image.flags & ImageFlagBits::Tracked).any() {
                        self.untrack_image(image_id);
                    }
                }
                continue;
            }
            let image = &mut self.slot_images[image_id];
            let map_size = map_size_bytes(image) as usize;
            if data.decoded_data.len() > map_size {
                log_error!(
                    "Async decode of {} bytes for a {}-byte image at {:#x}, dropped",
                    data.decoded_data.len(),
                    map_size,
                    image.gpu_addr
                );
                continue;
            }
            let mut staging = runtime.upload_staging_buffer(map_size, false);
            staging.mapped_span_mut()[..data.decoded_data.len()]
                .copy_from_slice(&data.decoded_data);
            runtime.upload_image(image, &staging, &data.copies);
            image.flags &= !ImageFlagBits::IsDecoding;
            has_uploads = true;
        }
        if has_uploads {
            runtime.insert_upload_memory_barrier();
        }
    }

    fn tick_async_unswizzle(&mut self, runtime: &mut Runtime<'_>) {
        if self.unswizzle_queue.is_empty() {
            return;
        }

        if self.current_unswizzle_frame > 0 {
            self.current_unswizzle_frame -= 1;
            return;
        }

        let gpu_memory = self.gpu_memory();
        let task = self.unswizzle_queue.front_mut().expect("not empty");
        let image = &mut self.slot_images[task.image_id];

        if !task.initialized {
            task.total_size = map_size_bytes(image) as usize;
            task.staging_buffer = Some(runtime.upload_staging_buffer(task.total_size, true));

            let info = &image.info;
            let bytes_per_block = bytes_per_block(info.format);
            let width_blocks = info.size.width.div_ceil(4);
            let height_blocks = info.size.height.div_ceil(4);

            let stride = width_blocks * bytes_per_block;
            let aligned_height = height_blocks;
            task.bytes_per_slice = stride as usize * aligned_height as usize;
            task.last_submitted_offset = 0;
            task.initialized = true;
        }

        // Read data
        if task.current_offset < task.total_size {
            let remaining = task.total_size - task.current_offset;

            let mut copy_amount = self.swizzle_chunk_size.min(remaining);

            if remaining > self.swizzle_chunk_size {
                copy_amount = (copy_amount / task.bytes_per_slice) * task.bytes_per_slice;
                if copy_amount == 0 {
                    copy_amount = task.bytes_per_slice;
                }
            }

            let offset = task.current_offset;
            let gpu_addr = image.gpu_addr + offset as u64;
            // The rasterizer's flush cannot reach this cache while it is at work: C++'s ReadBlock comes back to
            // DownloadMemory here, before it asks the other caches.
            let mut ranges = Vec::new();
            gpu_memory.flush_region(
                &mut |addr, size, _| ranges.push((addr, size)),
                gpu_addr,
                copy_amount,
                CacheType::TEXTURE_CACHE,
            );
            for (addr, size) in ranges {
                if addr != 0 && size != 0 {
                    self.download_memory(runtime, addr, size as u64);
                }
            }
            let task = self.unswizzle_queue.front_mut().expect("not empty");
            let staging_buffer = task.staging_buffer.as_mut().expect("made above");
            gpu_memory.read_block(
                &mut |addr, size, which| runtime.flush_region(addr, size, which),
                gpu_addr,
                &mut staging_buffer.mapped_span_mut()[offset..offset + copy_amount],
                CacheType::NO_TEXTURE_CACHE,
            );
            task.current_offset += copy_amount;
        }
        let task = self.unswizzle_queue.front_mut().expect("not empty");
        let image = &mut self.slot_images[task.image_id];
        let staging_buffer = task.staging_buffer.as_mut().expect("made above");

        let is_final_batch = task.current_offset >= task.total_size;
        let bytes_ready = task.current_offset - task.last_submitted_offset;
        let complete_slices = (bytes_ready / task.bytes_per_slice) as u32;

        if complete_slices >= self.swizzle_slices_per_batch
            || (is_final_batch && complete_slices > 0)
        {
            let z_start = (task.last_submitted_offset / task.bytes_per_slice) as u32;
            let slices_to_process = complete_slices.min(self.swizzle_slices_per_batch);
            let z_count = slices_to_process.min(image.info.size.depth.wrapping_sub(z_start));

            if z_count > 0 {
                let uploads = full_upload_swizzles(&task.info);
                runtime.accelerate_image_upload(image, staging_buffer, &uploads, z_start, z_count);
                task.last_submitted_offset += z_count as usize * task.bytes_per_slice;
            }
        }

        // Check if complete
        let slices_submitted = (task.last_submitted_offset / task.bytes_per_slice) as u32;
        let all_slices_submitted = slices_submitted >= image.info.size.depth;

        if is_final_batch && all_slices_submitted {
            runtime.free_deferred_staging_buffer(staging_buffer);
            image.flags &= !ImageFlagBits::IsDecoding;
            self.unswizzle_queue.pop_front();

            // Wait 4 frames to process the next entry
            self.current_unswizzle_frame = 4;
        }
    }

    fn scale_up(&mut self, runtime: &mut Runtime<'_>, image_id: ImageId) -> bool {
        let image = &mut self.slot_images[image_id];
        let has_copy = image.has_scaled();
        let rescaled = runtime.scale_up_image(image, false);
        if !has_copy && image.has_scaled() {
            self.total_used_memory += Self::get_scaled_image_size_bytes(image);
        }
        if !rescaled {
            return false;
        }
        self.invalidate_scale(image_id);
        true
    }

    fn scale_down(&mut self, runtime: &mut Runtime<'_>, image_id: ImageId) -> bool {
        if !runtime.scale_down_image(&mut self.slot_images[image_id], false) {
            return false;
        }
        self.invalidate_scale(image_id);
        true
    }

    /// The device address of an image's guest memory, or a stand-in fixed by its GPU address where it has none.
    fn image_cpu_address(&self, gpu_addr: GPUVAddr, size: usize) -> Option<DAddr> {
        let gpu_memory = self.gpu_memory();
        if let Some(cpu_addr) = gpu_memory.gpu_to_cpu_address(gpu_addr) {
            return Some(cpu_addr);
        }
        if let Some(cpu_addr) = gpu_memory.gpu_to_cpu_address_size(gpu_addr, size) {
            return Some(cpu_addr);
        }
        // No CPU backing (title 1 renders a bloom chain at GPU 0xf0000-0x15b600): a stand-in address
        // fixed by the GPU address, at or above ~(1 << 40) so TrackImage skips it. A fresh address per
        // lookup made every use create another image (thousands a minute, never found again).
        const STAND_IN_RANGE: GPUVAddr = 1 << 40;
        if gpu_addr >= STAND_IN_RANGE || size as u64 > STAND_IN_RANGE - gpu_addr - 1 {
            return None;
        }
        Some(!(1u64 << 40) + gpu_addr)
    }

    /// Create an image from the given parameters
    fn insert_image(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: Option<&Maxwell3D>,
        info: &ImageInfo,
        gpu_addr: GPUVAddr,
        _options: RelaxedOptions,
    ) -> ImageId {
        let size = calculate_guest_size_in_bytes(info);
        let cpu_addr = match self.image_cpu_address(gpu_addr, size as usize) {
            Some(cpu_addr) => cpu_addr,
            None => {
                let fake_addr = !(1u64 << 40) + self.virtual_invalid_space;
                self.virtual_invalid_space += align_up(size, 32);
                fake_addr
            }
        };
        let mut storage_info = *info;
        storage_info.native_tiling =
            self.gpu_memory().uses_native_tiling() && !info.maxwell_gob_layout;
        let image_id = self.join_images(runtime, maxwell3d, &storage_info, gpu_addr, cpu_addr);
        if !image_id.is_valid() {
            return image_id;
        }
        // Using "image.gpu_addr" instead of "gpu_addr" is important because it might be different
        let image_gpu_addr = self.slot_images[image_id].gpu_addr;
        let slot_image_allocs = &mut self.slot_image_allocs;
        let alloc_id = *self
            .image_allocs_table
            .entry(image_gpu_addr)
            .or_insert_with(|| slot_image_allocs.insert(ImageAlloc::default()));
        self.slot_image_allocs[alloc_id].images.push(image_id);
        image_id
    }

    /// The copy from an alias into the new image, as an index of its `aliased_images`, or none when it is skipped.
    fn join_alias_copy(&self, copy: &JoinCopy, new_image_id: ImageId) -> Option<usize> {
        if !copy.is_alias {
            return None;
        }
        let overlap = &self.slot_images[copy.id];
        let new_image = &self.slot_images[new_image_id];
        if !overlap.is_safe_gpu_copy()
            || overlap.info.num_samples != new_image.info.num_samples
            || (((overlap.flags | new_image.flags) & ImageFlagBits::CompactLayers).any()
                && overlap.info.format != new_image.info.format)
        {
            return None;
        }
        self.join_alias_indices.get(&copy.id).copied()
    }

    /// Remove joined images from the cache
    fn join_images(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: Option<&Maxwell3D>,
        info: &ImageInfo,
        mut gpu_addr: GPUVAddr,
        mut cpu_addr: DAddr,
    ) -> ImageId {
        let gpu_memory = self.gpu_memory();
        let mut new_info = *info;
        let size_bytes = calculate_guest_size_in_bytes(&new_info) as usize;
        let broken_views = runtime.has_broken_texture_view_formats();
        let native_bgr = runtime.has_native_bgr();
        self.join_overlap_ids.clear();
        self.join_overlaps_found.clear();
        self.join_left_aliased_ids.clear();
        self.join_right_aliased_ids.clear();
        self.join_ignore_textures.clear();
        self.join_bad_overlap_ids.clear();
        self.join_copies_to_do.clear();
        self.join_alias_indices.clear();
        let this_is_linear = info.r#type == ImageType::Linear;
        for overlap_id in self.images_in_region(cpu_addr, size_bytes) {
            let overlap = &mut self.slot_images[overlap_id];
            if (overlap.flags & ImageFlagBits::Remapped).any() {
                self.join_ignore_textures.insert(overlap_id);
                continue;
            }
            let overlap_is_linear = overlap.info.r#type == ImageType::Linear;
            if this_is_linear != overlap_is_linear {
                continue;
            }
            if this_is_linear && overlap_is_linear {
                if info.pitch() == overlap.info.pitch() && gpu_addr == overlap.gpu_addr {
                    // Alias linear images with the same pitch
                    self.join_left_aliased_ids.push(overlap_id);
                }
                continue;
            }
            self.join_overlaps_found.insert(overlap_id);
            if new_info.native_tiling != overlap.info.native_tiling {
                self.join_bad_overlap_ids.push(overlap_id);
                continue;
            }
            const STRICT_SIZE: bool = true;
            let solution = resolve_overlap(
                &new_info,
                gpu_addr,
                cpu_addr,
                overlap,
                STRICT_SIZE,
                broken_views,
                native_bgr,
            );
            if let Some(solution) = solution {
                gpu_addr = solution.gpu_addr;
                cpu_addr = solution.cpu_addr;
                new_info.resources = solution.resources;
                self.join_overlap_ids.push(overlap_id);
                self.join_copies_to_do.push(JoinCopy { is_alias: false, id: overlap_id });
                continue;
            }
            let options = RelaxedOptions::Size | RelaxedOptions::Format;
            let new_image_base = ImageBase::new(&new_info, gpu_addr, cpu_addr);
            if is_subresource(&new_info, overlap, gpu_addr, options, broken_views, native_bgr) {
                self.join_left_aliased_ids.push(overlap_id);
                overlap.flags |= ImageFlagBits::Alias;
                self.join_copies_to_do.push(JoinCopy { is_alias: true, id: overlap_id });
            } else if is_subresource(
                &overlap.info,
                &new_image_base,
                overlap.gpu_addr,
                options,
                broken_views,
                native_bgr,
            ) {
                self.join_right_aliased_ids.push(overlap_id);
                overlap.flags |= ImageFlagBits::Alias;
                self.join_copies_to_do.push(JoinCopy { is_alias: true, id: overlap_id });
            } else {
                self.join_bad_overlap_ids.push(overlap_id);
            }
        }
        for overlap_id in self.sparse_images_in_region(gpu_memory.get_id(), gpu_addr, size_bytes) {
            if self.join_overlaps_found.contains(&overlap_id) {
                continue;
            }
            let overlap = &self.slot_images[overlap_id];
            if (overlap.flags & ImageFlagBits::Remapped).any() {
                self.join_ignore_textures.insert(overlap_id);
            }
            if overlap.gpu_addr == gpu_addr
                && overlap.guest_size_bytes == size_bytes as u64
                && new_info.native_tiling == overlap.info.native_tiling
            {
                self.join_ignore_textures.insert(overlap_id);
            }
        }

        let mut join_copies_to_do = std::mem::take(&mut self.join_copies_to_do);
        let mut can_rescale = info.rescaleable;
        let mut any_rescaled = false;
        for copy in &join_copies_to_do {
            if !can_rescale {
                break;
            }
            can_rescale &= self.image_can_rescale(copy.id);
            any_rescaled |= (self.slot_images[copy.id].flags & ImageFlagBits::Rescaled).any();
        }

        can_rescale &= any_rescaled;

        for copy in &join_copies_to_do {
            if can_rescale {
                self.scale_up(runtime, copy.id);
            } else {
                self.scale_down(runtime, copy.id);
            }
        }

        // Opaque ASTC goes to BC1 rather than BC3 when it is re-compressed (the Vulkan runtime
        // decides). The guest data is already there when an image is first used.
        const MAX_SCAN_BYTES: u64 = 64 * MIB;
        if is_pixel_format_astc(new_info.format) && runtime.use_opaque_astc_format() {
            let scan_bytes = calculate_guest_size_in_bytes(&new_info);
            if scan_bytes <= MAX_SCAN_BYTES {
                new_info.astc_opaque = astc_gpu_data_looks_opaque(
                    &gpu_memory,
                    gpu_addr,
                    scan_bytes as usize,
                    &mut self.astc_scan_buffer,
                );
                if new_info.astc_opaque {
                    self.astc_opaque_images += 1;
                } else {
                    self.astc_alpha_images += 1;
                }
            }
        }
        let new_image = runtime.new_image(&new_info, gpu_addr, cpu_addr);
        let new_image_id = self.slot_images.insert(new_image);
        self.slot_images[new_image_id].load_tick = self.modification_tick;
        if self.slot_images[new_image_id].out_of_memory() {
            // Left out of the cache: lookups see no image (a null view) and make it again once
            // the collector has freed memory.
            runtime.destroy_image(self.slot_images.take(new_image_id));
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
                log_error!(
                    "No memory for the {}x{}x{} image at {:#x} (format {:?}); skipping it",
                    new_info.size.width,
                    new_info.size.height,
                    new_info.size.depth,
                    gpu_addr,
                    new_info.format
                );
            }
            return ImageId::default();
        }
        if can_rescale
            && (self.slot_images[new_image_id].flags & ImageFlagBits::CompactLayers).any()
        {
            can_rescale = false;
            for copy in &join_copies_to_do {
                self.scale_down(runtime, copy.id);
            }
        }

        let new_image = &mut self.slot_images[new_image_id];
        new_image.allocation_tick = self.frame_tick;
        self.images_created += 1;
        self.churn.created += 1;
        self.churn.joins += u64::from(!self.join_overlap_ids.is_empty());

        if !gpu_memory.is_continuous_range(new_image.gpu_addr, new_image.guest_size_bytes as usize)
        {
            new_image.flags |= ImageFlagBits::NonContiguous;
            if new_info.is_sparse {
                new_image.flags |= ImageFlagBits::Sparse;
            }
        }

        for overlap_id in std::mem::take(&mut self.join_ignore_textures) {
            let overlap = &self.slot_images[overlap_id];
            // Remapped images no longer describe the current guest memory. Discard their GPU
            // contents rather than downloading them through the replacement mapping.
            if (overlap.flags & ImageFlagBits::GpuModified).any()
                && (overlap.flags & ImageFlagBits::Remapped).none()
            {
                log_error!("Unimplemented: an ignored overlap that the GPU modified");
            }
            if (overlap.flags & ImageFlagBits::Tracked).any() {
                self.untrack_image(overlap_id);
            }
            self.unregister_image(overlap_id);
            self.delete_image(runtime, overlap_id, false);
        }

        join_copies_to_do.sort_by_key(|copy| self.slot_images[copy.id].modification_tick);

        for aliased_id in std::mem::take(&mut self.join_right_aliased_ids) {
            let (new_image, aliased) = self.slot_images.get_two_mut(new_image_id, aliased_id);
            let alias_index = new_image.aliased_images.len();
            note_sampling_change();
            if !add_image_alias(new_image, aliased, new_image_id, aliased_id) {
                continue;
            }
            self.join_alias_indices.insert(aliased_id, alias_index);
            new_image.flags |= ImageFlagBits::Alias;
        }
        for aliased_id in std::mem::take(&mut self.join_left_aliased_ids) {
            let (new_image, aliased) = self.slot_images.get_two_mut(new_image_id, aliased_id);
            let alias_index = new_image.aliased_images.len();
            note_sampling_change();
            if !add_image_alias(aliased, new_image, aliased_id, new_image_id) {
                continue;
            }
            self.join_alias_indices.insert(aliased_id, alias_index);
            new_image.flags |= ImageFlagBits::Alias;
        }
        for aliased_id in std::mem::take(&mut self.join_bad_overlap_ids) {
            let (mark_aliased, mark_new) = {
                let (new_image, aliased) = self.slot_images.get_two_mut(new_image_id, aliased_id);
                aliased.overlapping_images.push(new_image_id);
                new_image.overlapping_images.push(aliased_id);
                let mark_aliased = aliased.info.resources.levels == 1
                    && aliased.info.block.depth == 0
                    && aliased.overlapping_images.len() > 1;
                if mark_aliased {
                    aliased.flags |= ImageFlagBits::BadOverlap;
                }
                let mark_new = new_image.info.resources.levels == 1
                    && new_image.info.block.depth == 0
                    && new_image.overlapping_images.len() > 1;
                if mark_new {
                    new_image.flags |= ImageFlagBits::BadOverlap;
                }
                (mark_aliased, mark_new)
            };
            if mark_aliased {
                self.bad_overlap_ids.insert(aliased_id, ());
            }
            if mark_new {
                self.bad_overlap_ids.insert(new_image_id, ());
            }
        }

        // Copies run oldest first. When one of them writes the whole image, the upload from guest
        // memory and the alias copies before it would be overwritten whole: neither is made. Ocarina
        // of Time resizes a shadow map every frame in parts of Kokiri Forest, at the same address:
        // each size is a new depth target and a new texture, both copied from older sizes, and their
        // uploads took up to 17% of the GPU back thread there. Only at 1x: a rescaled copy's extent is
        // the scaled guest mip size, which can fall short of the host mip (a 5 px wide image at 2x:
        // host mip 1 is 5 px, the copy 4).
        let mut first_copy = 0;
        let mut copied_whole = false;
        let new_image = &self.slot_images[new_image_id];
        let can_replace_upload = (!can_rescale || new_image.info.resources.levels == 1)
            && (new_image.flags & ImageFlagBits::CompactLayers).none();
        if can_replace_upload {
            for index in (0..join_copies_to_do.len()).rev() {
                let Some(aliased) = self.join_alias_copy(&join_copies_to_do[index], new_image_id)
                else {
                    continue;
                };
                let aliased = &new_image.aliased_images[aliased];
                if copies_write_whole_image(
                    new_image,
                    &self.slot_images[aliased.id],
                    &aliased.copies,
                ) {
                    first_copy = index;
                    copied_whole = true;
                    break;
                }
            }
        }
        // The copies from overlaps the GPU wrote can each write a part of it, together all of it:
        // Mario Kart World renders each layer of its shadow map and colour arrays as a target of its
        // own, then samples the array, and the upload under those copies took 13-31 ms an array.
        if can_replace_upload && !copied_whole && new_info.num_samples == 1 {
            let slice_count = whole_image_slice_count(&new_info);
            if slice_count != 0 {
                let mut written = vec![0u8; slice_count];
                for copy in &join_copies_to_do {
                    let overlap = &self.slot_images[copy.id];
                    if copy.is_alias
                        || (overlap.flags & ImageFlagBits::GpuModified).none()
                        || overlap.info.num_samples != 1
                    {
                        continue;
                    }
                    let base =
                        new_image.try_find_base(overlap.gpu_addr).expect("the overlap's base");
                    mark_subresources_written_whole(
                        new_image,
                        overlap,
                        &make_shrink_image_copies(&new_info, &overlap.info, base, 1, 0),
                        &mut written,
                    );
                }
                copied_whole = written.iter().all(|&whole| whole != 0);
            }
        }
        // A new render target that the clear binding it overwrites whole (every channel, the whole
        // image) needs no upload from guest memory first: Ocarina of Time creates ~4 such targets a
        // frame outdoors, and uploading them was ~15% of the GPU back thread.
        let overwritten_by_clear = self.clearing_render_targets
            && join_copies_to_do.is_empty()
            && maxwell3d.is_some_and(|maxwell3d| {
                self.clear_writes_whole(maxwell3d, &new_info, gpu_addr, CLEAR_ANY_SLOT)
            });
        if overwritten_by_clear {
            // Stays CpuModified: UpdateRenderTargets' PrepareImage drops the upload only when
            // IsFullClear agrees the clear covers the whole image, and uploads it otherwise. The
            // clear writes it whole (ClearWritesWhole), so a pooled image is not marked as such any
            // more. A whole clear that does not land after its invalidate (a view that failed to
            // create, a clear with no layers or an empty rectangle) leaves the previous pixels, with
            // or without the pool: not covered.
            let new_image = &mut self.slot_images[new_image_id];
            new_image.recycled = false;
            runtime.transition_image_layout(new_image);
        } else if copied_whole {
            // The copies write it whole.
            let new_image = &mut self.slot_images[new_image_id];
            new_image.recycled = false;
            // What RefreshContents does, without the upload.
            new_image.flags &= !ImageFlagBits::CpuModified;
            if (new_image.flags & ImageFlagBits::Tracked).none() {
                self.track_image(new_image_id);
            }
            runtime.transition_image_layout(&mut self.slot_images[new_image_id]);
        } else {
            if (new_image.flags & ImageFlagBits::CpuModified).any() {
                self.write_back_bad_overlaps(runtime, new_image_id);
            }
            // TODO: Only upload what we need
            self.refresh_contents(runtime, new_image_id);
        }

        if can_rescale {
            self.scale_up(runtime, new_image_id);
        } else {
            self.scale_down(runtime, new_image_id);
        }

        for (index, copy_object) in join_copies_to_do.iter().enumerate() {
            let overlap_tick = self.slot_images[copy_object.id].modification_tick;
            if copy_object.is_alias {
                if index < first_copy {
                    continue;
                }
                let Some(aliased) = self.join_alias_copy(copy_object, new_image_id) else {
                    continue;
                };
                let aliased = self.slot_images[new_image_id].aliased_images[aliased].clone();
                self.copy_image(runtime, new_image_id, aliased.id, aliased.copies);
                set_modification_tick(&mut self.slot_images, new_image_id, overlap_tick);
                continue;
            }
            if (self.slot_images[copy_object.id].flags & ImageFlagBits::GpuModified).any() {
                self.slot_images[new_image_id].flags |= ImageFlagBits::GpuModified;
                self.track_gpu_modified_image(new_image_id);
                self.arm_image_read_traps(new_image_id);
                let overlap = &self.slot_images[copy_object.id];
                let new_image = &self.slot_images[new_image_id];
                let resolution = &settings::values.resolution_info;
                let base = new_image.try_find_base(overlap.gpu_addr).expect("the overlap's base");
                let up_scale = if can_rescale { resolution.up_scale } else { 1 };
                let down_shift = if can_rescale { resolution.down_shift } else { 0 };
                let copies =
                    make_shrink_image_copies(&new_info, &overlap.info, base, up_scale, down_shift);
                if overlap.info.num_samples != new_image.info.num_samples {
                    runtime.copy_image_msaa(new_image, overlap, &copies);
                } else {
                    runtime.copy_image(new_image, overlap, &copies);
                }
                set_modification_tick(&mut self.slot_images, new_image_id, overlap_tick);
            }
            if (self.slot_images[copy_object.id].flags & ImageFlagBits::Tracked).any() {
                self.untrack_image(copy_object.id);
            }
            self.unregister_image(copy_object.id);
            self.delete_image(runtime, copy_object.id, false);
        }

        self.register_image(new_image_id);
        new_image_id
    }

    /// `find_image` of GetBlitImages
    fn find_blit_image(
        &mut self,
        runtime: &mut Runtime<'_>,
        info: &ImageInfo,
        addr: GPUVAddr,
        try_options: RelaxedOptions,
        try_padded: bool,
        x0: i32,
        x1: i32,
    ) -> ImageId {
        let exact = self.find_image(runtime, info, addr, try_options);
        if exact.is_valid()
            || !try_padded
            || get_format_type(info.format) != SurfaceType::ColorTexture
        {
            return exact;
        }
        let width = padded_blit_width(info, x0, x1);
        if width == info.size.width {
            return ImageId::default();
        }
        let mut narrow = *info;
        narrow.size.width = width;
        self.find_image(runtime, &narrow, addr, RelaxedOptions::RequireBlockLayout)
    }

    /// Return a blit image pair from the given guest blit parameters
    fn get_blit_images(
        &mut self,
        runtime: &mut Runtime<'_>,
        dst: &fermi_2d::Surface,
        src: &fermi_2d::Surface,
        copy: &fermi_2d::Config,
    ) -> Option<BlitImages> {
        let find_options = RelaxedOptions::Samples;
        let dst_addr = dst.address();
        let src_addr = src.address();
        let mut dst_info = ImageInfo::from_fermi_2d(dst);
        let mut src_info = ImageInfo::from_fermi_2d(src);
        let can_be_depth_blit =
            dst_info.format == src_info.format && copy.filter == fermi_2d::Filter::Point;
        let mut dst_id;
        let mut src_id;
        let mut try_options = find_options;
        if can_be_depth_blit {
            try_options |= RelaxedOptions::Format;
        }
        let try_padded = src_addr != dst_addr
            && Self::use_padded_target_widths()
            && copy.filter == fermi_2d::Filter::Point;
        loop {
            self.has_deleted_images = false;
            src_id = self.find_blit_image(
                runtime,
                &src_info,
                src_addr,
                try_options,
                try_padded,
                copy.src_x0,
                copy.src_x1,
            );
            dst_id = self.find_blit_image(
                runtime,
                &dst_info,
                dst_addr,
                try_options,
                try_padded,
                copy.dst_x0,
                copy.dst_x1,
            );
            if !copy.must_accelerate {
                let gpu_modified = |id: ImageId| {
                    id.is_valid() && (self.slot_images[id].flags & ImageFlagBits::GpuModified).any()
                };
                if !gpu_modified(src_id) && !gpu_modified(dst_id) {
                    return None;
                }
            }
            // C++ leaves this block with `continue` and `break`, which both go to the loop's condition.
            'body: {
                if src_id.is_valid() && self.slot_images[src_id].info.num_samples > 1 {
                    let find_options = find_options | RelaxedOptions::ForceBrokenViews;
                    src_id = self.find_or_insert_image(
                        runtime,
                        None,
                        &src_info,
                        src_addr,
                        find_options,
                        None,
                    );
                    dst_id = self.find_or_insert_image(
                        runtime,
                        None,
                        &dst_info,
                        dst_addr,
                        find_options,
                        None,
                    );
                    break 'body;
                }
                if can_be_depth_blit {
                    let image_base = |id: ImageId| -> Option<&ImageBase> {
                        if id.is_valid() { Some(&self.slot_images[id]) } else { None }
                    };
                    deduce_blit_images(
                        &mut dst_info,
                        &mut src_info,
                        image_base(dst_id),
                        image_base(src_id),
                    );
                    if get_format_type(dst_info.format) != get_format_type(src_info.format) {
                        break 'body;
                    }
                }
                if !src_id.is_valid() {
                    src_id = self.insert_image(
                        runtime,
                        None,
                        &src_info,
                        src_addr,
                        RelaxedOptions::default(),
                    );
                }
                if !dst_id.is_valid() {
                    dst_id = self.insert_image(
                        runtime,
                        None,
                        &dst_info,
                        dst_addr,
                        RelaxedOptions::default(),
                    );
                }
            }
            if !self.has_deleted_images {
                break;
            }
        }
        if !src_id.is_valid() || !dst_id.is_valid() {
            return None;
        }
        let src_image = &self.slot_images[src_id];
        let dst_image = &self.slot_images[dst_id];
        if ((src_image.flags | dst_image.flags) & ImageFlagBits::CompactLayers).any() {
            return None;
        }
        let native_bgr = runtime.has_native_bgr();
        if get_format_type(dst_info.format) != get_format_type(dst_image.info.format)
            || get_format_type(src_info.format) != get_format_type(src_image.info.format)
            || !is_view_compatible(dst_info.format, dst_image.info.format, false, native_bgr)
            || !is_view_compatible(src_info.format, src_image.info.format, false, native_bgr)
        {
            // Make sure the images match the expected format.
            loop {
                self.has_deleted_images = false;
                let options = RelaxedOptions::default();
                src_id =
                    self.find_or_insert_image(runtime, None, &src_info, src_addr, options, None);
                dst_id =
                    self.find_or_insert_image(runtime, None, &dst_info, dst_addr, options, None);
                if !self.has_deleted_images {
                    break;
                }
            }
            if !src_id.is_valid() || !dst_id.is_valid() {
                return None;
            }
            if ((self.slot_images[src_id].flags | self.slot_images[dst_id].flags)
                & ImageFlagBits::CompactLayers)
                .any()
            {
                return None;
            }
        }
        Some(BlitImages {
            dst_id,
            src_id,
            dst_format: dst_info.format,
            src_format: src_info.format,
        })
    }

    fn find_dma_image(
        &mut self,
        _runtime: &mut Runtime<'_>,
        info: &ImageInfo,
        gpu_addr: GPUVAddr,
    ) -> ImageId {
        let size = calculate_guest_size_in_bytes(info) as usize;
        let Some(cpu_addr) = self.image_cpu_address(gpu_addr, size) else {
            return ImageId::default();
        };
        for existing_image_id in self.images_in_region(cpu_addr, size) {
            let existing_image = &self.slot_images[existing_image_id];
            let excluded = ImageFlagBits::Remapped | ImageFlagBits::CompactLayers;
            if (existing_image.flags & excluded).any() {
                continue;
            }
            let existing = &existing_image.info;
            if info.r#type == ImageType::Linear || existing.r#type == ImageType::Linear {
                let strict_size = (existing_image.flags & ImageFlagBits::Strong).any();
                if existing_image.gpu_addr == gpu_addr
                    && existing.r#type == info.r#type
                    && existing.pitch() == info.pitch()
                    && is_pitch_linear_same_size(existing, info, strict_size)
                    && is_view_compatible(existing.format, info.format, false, true)
                {
                    return existing_image_id;
                }
            } else if is_sub_copy(info, existing_image, gpu_addr) {
                return existing_image_id;
            }
        }
        ImageId::default()
    }

    /// Prepare an image for a DMA copy: the level and layer at `base_addr`.
    fn prepare_dma_image(
        &mut self,
        runtime: &mut Runtime<'_>,
        dst_id: ImageId,
        base_addr: GPUVAddr,
        mark_as_modified: bool,
    ) -> (u32, u32) {
        // As in BlitImage: land a parked deferred clear before the DMA write, but only when the
        // write happens (mark_as_modified); a read-only access writes nothing.
        if mark_as_modified {
            runtime.flush_deferred_clear();
        }
        let base = self.slot_images[dst_id].try_find_base(base_addr);
        self.prepare_image(runtime, dst_id, mark_as_modified, false);
        self.touch_image(dst_id);
        let base = base.expect("dma_image_id found it");
        (base.level as u32, base.layer as u32)
    }

    /// Marks the image as used in this frame.
    fn touch_image(&mut self, image_id: ImageId) {
        let image = &mut self.slot_images[image_id];
        if image.last_lru_tick != self.frame_tick {
            image.last_lru_tick = self.frame_tick;
            self.lru_cache.touch(image.lru_index, self.frame_tick);
        }
    }

    /// Marks the images backing cached image views as used in the current frame (used on
    /// cross-frame `RenderImageCache` hits so LRU eviction stays accurate).
    pub fn touch_cached_views(&mut self, views: &[ImageViewInOut]) {
        for view in views {
            let id = view.id;
            if id.is_valid() && id != NULL_IMAGE_VIEW_ID {
                let image_view = &self.slot_image_views[id];
                if !image_view.is_buffer() && image_view.image_id.is_valid() {
                    self.touch_image(image_view.image_id);
                }
            }
        }
    }

    /// Find or create a sampler from a guest descriptor sampler
    fn find_sampler(
        &mut self,
        runtime: &mut Runtime<'_>,
        config: &TSCEntry,
        _compute: bool,
    ) -> SamplerId {
        if config.raw.iter().all(|&value| value == 0) {
            return NULL_SAMPLER_ID;
        }
        if let Some(&id) = self.channel_state().samplers.get(config) {
            return id;
        }
        let id = self.slot_samplers.insert(runtime.new_sampler(config));
        self.channel_state_mut().samplers.insert(*config, id);
        id
    }

    /// Find or create an image view for the given color buffer index
    fn find_color_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        index: usize,
    ) -> ImageViewId {
        let mut pending = PendingRenderTarget::default();
        let cached = self.find_color_buffer_pending(runtime, maxwell3d, index, &mut pending);
        if cached.is_valid() {
            return cached;
        }
        if pending.image_id.is_valid() {
            self.finalize_pending_render_target(runtime, &pending)
        } else {
            ImageViewId::default()
        }
    }

    fn find_color_buffer_pending(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        index: usize,
        pending: &mut PendingRenderTarget,
    ) -> ImageViewId {
        let regs = &maxwell3d.regs;
        if index >= regs.rt_control.count() as usize {
            return ImageViewId::default();
        }
        let rt = &regs.rt[index];
        let gpu_addr = rt.address();
        if gpu_addr == 0 {
            return ImageViewId::default();
        }
        if rt.format == nx2_gpu::formats::RenderTargetFormat::NONE {
            return ImageViewId::default();
        }
        let mut info = ImageInfo::from_render_target(rt, regs.anti_alias_samples_mode);
        self.clip_padded_target(maxwell3d, &mut info);
        self.find_render_target_pending(runtime, maxwell3d, &info, gpu_addr, pending)
    }

    /// Whether render targets padded to whole GOBs are looked up at their clip's width: in one title
    /// (texture_cache.h:6982-6985), which is left out.
    const fn use_padded_target_widths() -> bool {
        false
    }

    fn clip_padded_target(&self, maxwell3d: &Maxwell3D, info: &mut ImageInfo) {
        if !Self::use_padded_target_widths() {
            return;
        }
        let clip = &maxwell3d.regs.surface_clip;
        info.size.width = padded_target_width(info, clip.x() + clip.width());
    }

    /// Find or create an image view for the depth buffer
    fn find_depth_buffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
    ) -> ImageViewId {
        let mut pending = PendingRenderTarget::default();
        let cached = self.find_depth_buffer_pending(runtime, maxwell3d, &mut pending);
        if cached.is_valid() {
            return cached;
        }
        if pending.image_id.is_valid() {
            self.finalize_pending_render_target(runtime, &pending)
        } else {
            ImageViewId::default()
        }
    }

    fn find_depth_buffer_pending(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        pending: &mut PendingRenderTarget,
    ) -> ImageViewId {
        let regs = &maxwell3d.regs;
        self.depth_target_padded = false;
        if regs.zeta_enable == 0 {
            return ImageViewId::default();
        }
        let gpu_addr = regs.zeta.address();
        if gpu_addr == 0 {
            return ImageViewId::default();
        }
        let mut info =
            ImageInfo::from_zeta(&regs.zeta, &regs.zeta_size, regs.anti_alias_samples_mode);
        self.depth_target_padded = is_padded_square(&info);
        // Ocarina of Time draws its shadow maps into depth targets padded to whole GOBs (800x793) and
        // samples them as the square texture they are (793x793). The padding is not part of the
        // image: the surface clip bounds rendering, so a clip inside the square never reaches it.
        // One image then serves both, instead of two with a copy for each new size.
        let clip_right = regs.surface_clip.x() + regs.surface_clip.width();
        if self.depth_target_padded && clip_right <= info.size.height {
            info.size.width = info.size.height;
        } else if !self.depth_target_padded {
            self.clip_padded_target(maxwell3d, &mut info);
        }
        self.find_render_target_pending(runtime, maxwell3d, &info, gpu_addr, pending)
    }

    fn find_render_target_pending(
        &mut self,
        runtime: &mut Runtime<'_>,
        maxwell3d: &Maxwell3D,
        info: &ImageInfo,
        gpu_addr: GPUVAddr,
        pending: &mut PendingRenderTarget,
    ) -> ImageViewId {
        const MAX_RENDER_TARGET_SIZE: u32 = 32768;
        const MAX_RENDER_TARGET_LAYERS: i32 = 2048;
        if info.size.width == 0
            || info.size.height == 0
            || info.size.width > MAX_RENDER_TARGET_SIZE
            || info.size.height > MAX_RENDER_TARGET_SIZE
            || info.resources.layers > MAX_RENDER_TARGET_LAYERS
        {
            log_error!(
                "Ignoring {}x{} render target with {} layers at {:#x}",
                info.size.width,
                info.size.height,
                info.resources.layers,
                gpu_addr
            );
            return ImageViewId::default();
        }
        let gpu_memory = self.gpu_memory();
        let host_serial = gpu_memory.host_pointer_serial();
        let uses_native_tiling = gpu_memory.uses_native_tiling();
        let rt_layer_override = self.active_rt_layer_override;
        let rt_cache_idx = (((gpu_addr >> 8)
            ^ (gpu_addr >> 16)
            ^ ((info.format as u64) << 3)
            ^ (((rt_layer_override + 1) as i64 as u64) << 7))
            & (RENDER_TARGET_VIEW_CACHE_SIZE as u64 - 1)) as usize;
        let cached = &self.rt_view_cache[rt_cache_idx];
        if cached.view_id.is_valid()
            && cached.gpu_memory == Some(gpu_memory.get_id())
            && cached.host_serial == host_serial
            && cached.structure_serial == self.image_structure_serial
            && cached.view_removal_serial == self.image_view_removal_serial
            && cached.gpu_addr == gpu_addr
            && cached.format == info.format
            && cached.r#type == info.r#type
            && cached.resources == info.resources
            && cached.size == info.size
            && (if info.r#type == ImageType::Linear {
                cached.pitch == info.pitch()
            } else {
                cached.block == info.block
            })
            && cached.layer_stride == info.layer_stride
            && cached.num_samples == info.num_samples
            && cached.tile_width_spacing == info.tile_width_spacing
            && cached.rt_layer_override == rt_layer_override
            && cached.uses_native_tiling == uses_native_tiling
            && cached.maxwell_gob_layout == info.maxwell_gob_layout
            && cached.rescaleable == info.rescaleable
            && cached.downscaleable == info.downscaleable
        {
            let cached_view = &self.slot_image_views[cached.view_id];
            let cached_image = &self.slot_images[cached_view.image_id];
            let excluded = ImageFlagBits::Remapped | ImageFlagBits::CompactLayers;
            if (cached_image.flags & excluded).none()
                && cached_image.aliased_images.is_empty()
                && cached_image.overlapping_images.is_empty()
            {
                return cached.view_id;
            }
        }
        let mut image_id;
        let mut delete_state = self.has_deleted_images;
        loop {
            self.has_deleted_images = false;
            image_id = self.find_or_insert_image(
                runtime,
                Some(maxwell3d),
                info,
                gpu_addr,
                RelaxedOptions::default(),
                None,
            );
            delete_state |= self.has_deleted_images;
            if !self.has_deleted_images {
                break;
            }
        }
        self.has_deleted_images = delete_state;
        if !image_id.is_valid() {
            // No attachment rather than the null view: it has no render target view, and a
            // framebuffer made with it hands the driver a null handle (AMD: access violation).
            return ImageViewId::default();
        }
        let image = &self.slot_images[image_id];
        if (image.flags & ImageFlagBits::CompactLayers).any() {
            return ImageViewId::default();
        }
        let mut view_type = render_target_image_view_type(info);
        let mut base = if image.info.r#type == ImageType::Linear {
            SubresourceBase { level: 0, layer: 0 }
        } else {
            image.try_find_base(gpu_addr).expect("the render target's base")
        };
        let mut layers = if image.info.r#type == ImageType::E3D {
            info.size.depth as i32
        } else {
            info.resources.layers
        };
        if rt_layer_override >= 0 && layers > 1 {
            let selected_layer = rt_layer_override.min(layers - 1);
            base.layer += selected_layer;
            layers = 1;
            if image.info.r#type != ImageType::E3D {
                view_type = ImageViewType::E2D;
            }
        }
        let range = SubresourceRange { base, extent: SubresourceExtent { levels: 1, layers } };
        *pending = PendingRenderTarget {
            image_id,
            view_info: ImageViewInfo::new(view_type, info.format, range),
            info: *info,
            gpu_addr,
            rt_cache_idx,
            rt_layer_override,
            uses_native_tiling,
            can_cache: true,
        };
        ImageViewId::default()
    }

    fn finalize_pending_render_target(
        &mut self,
        runtime: &mut Runtime<'_>,
        pending: &PendingRenderTarget,
    ) -> ImageViewId {
        let view_id =
            self.find_or_emplace_image_view(runtime, pending.image_id, &pending.view_info);
        let image = &self.slot_images[pending.image_id];
        let excluded =
            ImageFlagBits::Remapped | ImageFlagBits::CompactLayers | ImageFlagBits::Unbacked;
        if pending.can_cache
            && view_id.is_valid()
            && (image.flags & excluded).none()
            && image.aliased_images.is_empty()
            && image.overlapping_images.is_empty()
        {
            let gpu_memory = self.gpu_memory();
            let info = &pending.info;
            let linear = info.r#type == ImageType::Linear;
            self.rt_view_cache[pending.rt_cache_idx] = RenderTargetViewCacheEntry {
                gpu_memory: Some(gpu_memory.get_id()),
                host_serial: gpu_memory.host_pointer_serial(),
                structure_serial: self.image_structure_serial,
                view_removal_serial: self.image_view_removal_serial,
                gpu_addr: pending.gpu_addr,
                format: info.format,
                r#type: info.r#type,
                resources: info.resources,
                size: info.size,
                pitch: if linear { info.pitch() } else { 0 },
                block: if linear { Extent3D::default() } else { info.block },
                layer_stride: info.layer_stride,
                num_samples: info.num_samples,
                tile_width_spacing: info.tile_width_spacing,
                rt_layer_override: pending.rt_layer_override,
                uses_native_tiling: pending.uses_native_tiling,
                maxwell_gob_layout: info.maxwell_gob_layout,
                rescaleable: info.rescaleable,
                downscaleable: info.downscaleable,
                view_id,
            };
        }
        view_id
    }

    /// `ForEachImageInRegion`: the images with guest memory in a device range, in the order C++ goes over them.
    pub(super) fn images_in_region(&mut self, cpu_addr: DAddr, size: usize) -> Vec<ImageId> {
        let mut images = Vec::new();
        let mut maps = Vec::new();
        for page in Self::pages(cpu_addr, size) {
            let Some(map_ids) = self.page_table.get(&page) else { continue };
            for &map_id in map_ids {
                let map = &mut self.slot_map_views[map_id];
                if map.picked {
                    continue;
                }
                if !map.overlaps(cpu_addr, size) {
                    continue;
                }
                map.picked = true;
                maps.push(map_id);
                let image = &mut self.slot_images[map.image_id];
                if (image.flags & ImageFlagBits::Picked).any() {
                    continue;
                }
                image.flags |= ImageFlagBits::Picked;
                images.push(map.image_id);
            }
        }
        for &image_id in &images {
            self.slot_images[image_id].flags &= !ImageFlagBits::Picked;
        }
        for map_id in maps {
            self.slot_map_views[map_id].picked = false;
        }
        images
    }

    /// `ForEachImageInRegionGPU`
    pub(super) fn images_in_region_gpu(
        &mut self,
        as_id: usize,
        gpu_addr: GPUVAddr,
        size: usize,
    ) -> Vec<ImageId> {
        let Some(storage_id) = self.get_storage_id(as_id) else { return Vec::new() };
        self.images_in_gpu_page_table(storage_id * 2, gpu_addr, size)
    }

    /// `ForEachSparseImageInRegion`
    pub(super) fn sparse_images_in_region(
        &mut self,
        as_id: usize,
        gpu_addr: GPUVAddr,
        size: usize,
    ) -> Vec<ImageId> {
        let Some(storage_id) = self.get_storage_id(as_id) else { return Vec::new() };
        self.images_in_gpu_page_table(storage_id * 2 + 1, gpu_addr, size)
    }

    /// The images of `gpu_page_table_storage[table]` in a range of its address space.
    fn images_in_gpu_page_table(
        &mut self,
        table: usize,
        gpu_addr: GPUVAddr,
        size: usize,
    ) -> Vec<ImageId> {
        let mut images = Vec::new();
        for page in Self::pages(gpu_addr, size) {
            let Some(image_ids) = self.gpu_page_table_storage[table].get(&page) else { continue };
            for &image_id in image_ids {
                let image = &mut self.slot_images[image_id];
                if (image.flags & ImageFlagBits::Picked).any() {
                    continue;
                }
                if !image.overlaps_gpu(gpu_addr, size) {
                    continue;
                }
                image.flags |= ImageFlagBits::Picked;
                images.push(image_id);
            }
        }
        for &image_id in &images {
            self.slot_images[image_id].flags &= !ImageFlagBits::Picked;
        }
        images
    }

    /// `ForEachSparseSegment`: the parts of the image's memory, as (GPU address, device address, size).
    pub(super) fn sparse_segments(&self, image_id: ImageId) -> Vec<(GPUVAddr, DAddr, usize)> {
        let gpu_memory = self.gpu_memory();
        let image = &self.slot_images[image_id];
        gpu_memory
            .get_submapped_range(image.gpu_addr, image.guest_size_bytes as usize)
            .into_iter()
            .filter_map(|(gpu_addr, size)| {
                let cpu_addr = gpu_memory.gpu_to_cpu_address(gpu_addr);
                if cpu_addr.is_none() {
                    static LOGGED: std::sync::atomic::AtomicU32 =
                        std::sync::atomic::AtomicU32::new(0);
                    if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                        log_warning!(
                            "Skipping sparse texture segment {:#x}+{:#x}: no device address",
                            gpu_addr,
                            size
                        );
                    }
                }
                Some((gpu_addr, cpu_addr?, size))
            })
            .collect()
    }

    /// Find or create an image view in the given image with the passed parameters
    fn find_or_emplace_image_view(
        &mut self,
        runtime: &mut Runtime<'_>,
        image_id: ImageId,
        info: &ImageViewInfo,
    ) -> ImageViewId {
        let image_view_id = self.slot_images[image_id].find_view(info);
        if image_view_id.is_valid() {
            if (self.slot_image_views[image_view_id].flags & ImageViewFlagBits::CreationFailed)
                .none()
            {
                return image_view_id;
            }
            self.drop_image_view(runtime, image_view_id);
        }
        let view = runtime.new_image_view(info, image_id, &self.slot_images[image_id]);
        let image_view_id = self.slot_image_views.insert(view);
        self.slot_images[image_id].insert_view(info, image_view_id);
        image_view_id
    }

    /// Register image in the page table
    fn register_image(&mut self, image_id: ImageId) {
        self.image_structure_serial += 1;
        let image = &mut self.slot_images[image_id];
        debug_assert!(
            (image.flags & ImageFlagBits::Registered).none(),
            "Trying to register an already registered image"
        );
        image.flags |= ImageFlagBits::Registered;
        image.channel = self.current_channel_id;
        image.address_space = self.current_address_space;
        self.total_used_memory += Self::image_memory_bytes(image);
        image.lru_index = self.lru_cache.insert(image_id, self.frame_tick);
        image.last_lru_tick = self.frame_tick;
        let (gpu_addr, cpu_addr) = (image.gpu_addr, image.cpu_addr);
        let guest_size_bytes = image.guest_size_bytes;
        let is_sparse = (image.flags & ImageFlagBits::Sparse).any();

        let gpu_page_table = self.channel_state().gpu_page_table;
        let sparse_page_table = self.channel_state().sparse_page_table;
        for page in Self::pages(gpu_addr, guest_size_bytes as usize) {
            self.gpu_page_table_storage[gpu_page_table].entry(page).or_default().push(image_id);
        }
        if !is_sparse {
            let map_id =
                self.insert_map_view(gpu_addr, cpu_addr, guest_size_bytes as usize, image_id);
            self.slot_images[image_id].map_view_id = map_id;
            return;
        }
        let mut sparse_maps = Vec::new();
        for (gpu_addr, cpu_addr, size) in self.sparse_segments(image_id) {
            sparse_maps.push(self.insert_map_view(gpu_addr, cpu_addr, size, image_id));
        }
        self.sparse_views.insert(image_id, sparse_maps);
        for page in Self::pages(gpu_addr, guest_size_bytes as usize) {
            self.gpu_page_table_storage[sparse_page_table].entry(page).or_default().push(image_id);
        }
    }

    /// Puts a range of an image's guest memory into the page table.
    fn insert_map_view(
        &mut self,
        gpu_addr: GPUVAddr,
        cpu_addr: DAddr,
        size: usize,
        image_id: ImageId,
    ) -> ImageMapId {
        let map_id =
            self.slot_map_views.insert(ImageMapView::new(gpu_addr, cpu_addr, size, image_id));
        self.page_filter.mark(cpu_addr, size as u64);
        for page in Self::pages(cpu_addr, size) {
            self.page_table.entry(page).or_default().push(map_id);
        }
        map_id
    }

    /// Logs an image UnregisterImage finds missing from a page of its page table.
    fn report_missing_image_page(&self, image_id: ImageId, page: u64) {
        use std::fmt::Write;
        let image = &self.slot_images[image_id];
        let mut spaces = String::new();
        for (id, space) in &self.address_spaces {
            let _ = write!(spaces, " {}->{}", id, space.storage_id);
        }
        let mut holders = String::new();
        for (index, table) in self.gpu_page_table_storage.iter().enumerate() {
            let Some(image_ids) = table.get(&page) else { continue };
            let sparse = if index % 2 == 0 { "" } else { "s" };
            let has_image = if image_ids.contains(&image_id) { "+image" } else { "" };
            let _ = write!(holders, " {}{}{}", index / 2, sparse, has_image);
        }
        let info = &image.info;
        log_error!(
            "Unregistering image {} at {:#x}+{:#x} (type {:?} format {:?} {}x{}x{} levels {} \
             layers {} flags {:?}): page {:#x} is missing; registered on channel {} address \
             space {}, now channel {} address space {}; address space->storage:{}; tables \
             holding the page:{}",
            image_id.index,
            image.gpu_addr,
            image.guest_size_bytes,
            info.r#type,
            info.format,
            info.size.width,
            info.size.height,
            info.size.depth,
            info.resources.levels,
            info.resources.layers,
            image.flags,
            page << TEXTURE_PAGEBITS,
            image.channel,
            image.address_space,
            self.current_channel_id,
            self.current_address_space,
            spaces,
            if holders.is_empty() { " none" } else { &holders }
        );
    }

    /// `clear_page_table` of UnregisterImage
    fn clear_gpu_page_table(
        &mut self,
        table: usize,
        image_id: ImageId,
        gpu_addr: GPUVAddr,
        size: usize,
        reported_missing_page: &mut bool,
    ) {
        for page in Self::pages(gpu_addr, size) {
            let Some(image_ids) = self.gpu_page_table_storage[table].get_mut(&page) else {
                if !std::mem::replace(reported_missing_page, true) {
                    self.report_missing_image_page(image_id, page);
                }
                debug_assert!(
                    false,
                    "Unregistering unregistered page={:#x}",
                    page << TEXTURE_PAGEBITS
                );
                continue;
            };
            let Some(index) = image_ids.iter().position(|&id| id == image_id) else {
                debug_assert!(
                    false,
                    "Unregistering unregistered image in page={:#x}",
                    page << TEXTURE_PAGEBITS
                );
                continue;
            };
            image_ids.remove(index);
        }
    }

    /// Unregister image from the page table
    fn unregister_image(&mut self, image_id: ImageId) {
        self.image_structure_serial += 1;
        let image = &mut self.slot_images[image_id];
        debug_assert!(
            (image.flags & ImageFlagBits::Registered).any(),
            "Trying to unregister an already registered image"
        );
        image.flags &= !ImageFlagBits::Registered;
        image.flags &= !ImageFlagBits::BadOverlap;
        self.lru_cache.free(image.lru_index);
        let (gpu_addr, cpu_addr) = (image.gpu_addr, image.cpu_addr);
        let size = image.guest_size_bytes as usize;
        let map_id = image.map_view_id;
        let address_space = image.address_space;
        let is_sparse = (image.flags & ImageFlagBits::Sparse).any();
        let storage_id = self.get_storage_id(address_space).expect("the image's address space");
        let mut reported = false;
        self.clear_gpu_page_table(storage_id * 2, image_id, gpu_addr, size, &mut reported);
        if !is_sparse {
            for page in Self::pages(cpu_addr, size) {
                let Some(image_map_ids) = self.page_table.get_mut(&page) else {
                    debug_assert!(
                        false,
                        "Unregistering unregistered page={:#x}",
                        page << TEXTURE_PAGEBITS
                    );
                    continue;
                };
                let Some(index) = image_map_ids.iter().position(|&id| id == map_id) else {
                    debug_assert!(
                        false,
                        "Unregistering unregistered image in page={:#x}",
                        page << TEXTURE_PAGEBITS
                    );
                    continue;
                };
                image_map_ids.remove(index);
            }
            self.slot_map_views.erase(map_id);
            return;
        }
        self.clear_gpu_page_table(storage_id * 2 + 1, image_id, gpu_addr, size, &mut reported);
        let sparse_maps = self.sparse_views.remove(&image_id).expect("a registered sparse image");
        for map_view_id in sparse_maps {
            let map_range = &self.slot_map_views[map_view_id];
            for page in Self::pages(map_range.cpu_addr, map_range.size) {
                let Some(image_map_ids) = self.page_table.get_mut(&page) else {
                    debug_assert!(
                        false,
                        "Unregistering unregistered page={:#x}",
                        page << TEXTURE_PAGEBITS
                    );
                    continue;
                };
                let slot_map_views = &self.slot_map_views;
                image_map_ids.retain(|&id| slot_map_views[id].image_id != image_id);
            }
            // C++ sets `picked` on the maps it takes out here; each is erased below or in a later round.
            self.slot_map_views.erase(map_view_id);
        }
    }

    /// The device ranges of a registered sparse image.
    fn sparse_map_ranges(&self, image_id: ImageId) -> Vec<(DAddr, usize)> {
        self.sparse_views[&image_id]
            .iter()
            .map(|&map_view_id| {
                let map = &self.slot_map_views[map_view_id];
                (map.cpu_addr, map.size)
            })
            .collect()
    }

    /// Track CPU reads and writes for image
    fn track_image(&mut self, image_id: ImageId) {
        let image = &mut self.slot_images[image_id];
        debug_assert!((image.flags & ImageFlagBits::Tracked).none());
        image.flags |= ImageFlagBits::Tracked;
        let gpu_modified = (image.flags & ImageFlagBits::GpuModified).any();
        let (cpu_addr, size) = (image.cpu_addr, image.guest_size_bytes);
        // Marked before the pages trap: a new image is tracked (and uploaded) before RegisterImage
        // marks it, and RasterizerVulkan::OnCPUWrite skips the texture cache on unmarked pages.
        if (image.flags & ImageFlagBits::Sparse).none() {
            if cpu_addr < !(1u64 << 40) {
                self.page_filter.mark(cpu_addr, size);
                self.device_memory.update_pages_cached_count(cpu_addr, size as usize, 1);
                if gpu_modified {
                    self.arm_read_traps(cpu_addr, size);
                }
            }
            return;
        }
        let ranges = if (image.flags & ImageFlagBits::Registered).any() {
            self.sparse_map_ranges(image_id)
        } else {
            self.sparse_segments(image_id)
                .into_iter()
                .map(|(_, cpu_addr, size)| (cpu_addr, size))
                .collect()
        };
        for (cpu_addr, size) in ranges {
            self.page_filter.mark(cpu_addr, size as u64);
            self.device_memory.update_pages_cached_count(cpu_addr, size, 1);
            if gpu_modified {
                self.arm_read_traps(cpu_addr, size as u64);
            }
        }
    }

    /// Stop tracking CPU reads and writes for image
    fn untrack_image(&mut self, image_id: ImageId) {
        let image = &mut self.slot_images[image_id];
        debug_assert!((image.flags & ImageFlagBits::Tracked).any());
        image.flags &= !ImageFlagBits::Tracked;
        let (cpu_addr, size) = (image.cpu_addr, image.guest_size_bytes);
        if (image.flags & ImageFlagBits::Sparse).none() {
            if cpu_addr < !(1u64 << 40) {
                self.device_memory.update_pages_cached_count(cpu_addr, size as usize, -1);
                self.forget_read_traps(cpu_addr, size);
            }
            return;
        }
        debug_assert!((image.flags & ImageFlagBits::Registered).any());
        for (cpu_addr, size) in self.sparse_map_ranges(image_id) {
            self.device_memory.update_pages_cached_count(cpu_addr, size, -1);
            self.forget_read_traps(cpu_addr, size as u64);
        }
    }

    /// Delete image from the cache
    ///
    /// Left out: marking what the GPU wrote as in the native GOB order, for the hinted textures of single titles
    /// (texture_cache.h:7646-7722).
    fn delete_image(
        &mut self,
        runtime: &mut Runtime<'_>,
        image_id: ImageId,
        immediate_delete: bool,
    ) {
        self.clear_rt_history(image_id);
        self.untrack_gpu_modified_image(image_id);
        self.image_structure_serial += 1;
        self.images_deleted += 1;
        self.churn.deleted += 1;
        nx2_fast_draw::break_(nx2_fast_draw::Reason::Invalidation, 0);
        // Drop every decode still queued for it, whatever IsDecoding says: an image re-decoded while
        // a decode was in flight has two, and the first to finish clears the flag. A decode left
        // behind was uploaded into the next image to take this slot (another texture's data: garbage
        // textures, and a staging overrun when that image was smaller).
        for async_decode in &self.async_decodes {
            if async_decode.image_id == image_id {
                async_decode.cancelled.store(true, Ordering::Relaxed);
            }
        }
        let image = &self.slot_images[image_id];
        // The slot can be reused before the next chunk. Return any staging at the current GPU tick
        // so already-recorded chunks can finish reading it.
        let mut index = 0;
        while index < self.unswizzle_queue.len() {
            if self.unswizzle_queue[index].image_id != image_id {
                index += 1;
                continue;
            }
            let mut task = self.unswizzle_queue.remove(index).expect("in the queue");
            if let Some(staging_buffer) = &mut task.staging_buffer {
                runtime.free_deferred_staging_buffer(staging_buffer);
            }
            if self.free_guard.unswizzle_dropped < 8 {
                log_warning!(
                    "Free guard: async unswizzle of image {:#x} dropped with the image ({} of \
                     {} bytes read)",
                    image.gpu_addr,
                    task.current_offset,
                    task.total_size
                );
            }
            self.free_guard.unswizzle_dropped += 1;
        }
        let scaled_bytes =
            if image.has_scaled() { Self::get_scaled_image_size_bytes(image) } else { 0 };
        self.total_used_memory = self.total_used_memory.wrapping_sub(scaled_bytes);
        // TickFrame sets the total from the driver, which can be under the sum of these estimates.
        self.total_used_memory =
            self.total_used_memory.saturating_sub(Self::image_memory_bytes(image));
        let freed_bytes = scaled_bytes + Self::image_allocation_bytes(image);
        let gpu_addr = image.gpu_addr;
        let Some(&alloc_id) = self.image_allocs_table.get(&gpu_addr) else {
            debug_assert!(
                false,
                "Trying to delete an image alloc that does not exist in address {gpu_addr:#x}"
            );
            return;
        };
        let alloc_images = &self.slot_image_allocs[alloc_id].images;
        let Some(alloc_image_index) = alloc_images.iter().position(|&id| id == image_id) else {
            debug_assert!(false, "Trying to delete an image that does not exist");
            return;
        };
        debug_assert!((image.flags & ImageFlagBits::Tracked).none(), "Image was not untracked");
        debug_assert!(
            (image.flags & ImageFlagBits::Registered).none(),
            "Image was not unregistered"
        );
        let image_view_ids = image.image_view_ids.clone();
        let alternate_image_view_ids = image.alternate_image_view_ids.clone();
        let aliased_ids: Vec<ImageId> = image.aliased_images.iter().map(|alias| alias.id).collect();
        let overlapping_images = image.overlapping_images.clone();

        // Mark render targets dirty only if a deleted view was bound as one.
        let mut any_rt_dirty = false;
        for views in [&image_view_ids, &alternate_image_view_ids] {
            if views.is_empty() {
                continue;
            }
            any_rt_dirty |= self.unbind_render_target_views(views);
            self.remove_image_view_references(views);
            self.evict_image_view_tic_slots(views);
            self.remove_framebuffers(runtime, views);
        }
        if any_rt_dirty {
            self.mark_render_targets_flag();
            self.has_a2b10g10r10_color_rt = false;
        }

        for alias_id in aliased_ids {
            let other_image = &mut self.slot_images[alias_id];
            let count = other_image.aliased_images.len();
            other_image.aliased_images.retain(|other_alias| other_alias.id != image_id);
            let num_removed_aliases = count - other_image.aliased_images.len();
            other_image.check_alias_state();
            debug_assert!(
                num_removed_aliases == 1,
                "Invalid number of removed aliases: {num_removed_aliases}"
            );
        }
        for overlap_id in overlapping_images {
            let other_image = &mut self.slot_images[overlap_id];
            let count = other_image.overlapping_images.len();
            other_image.overlapping_images.retain(|&other_overlap_id| other_overlap_id != image_id);
            let num_removed_overlaps = count - other_image.overlapping_images.len();
            other_image.check_bad_overlap_state();
            debug_assert!(
                num_removed_overlaps == 1,
                "Invalid number of removed overlaps: {num_removed_overlaps}"
            );
        }
        for image_view_id in image_view_ids.into_iter().chain(alternate_image_view_ids) {
            let view = self.slot_image_views.take(image_view_id);
            if !immediate_delete {
                self.sentenced_image_view.push(view);
            }
            self.image_view_removal_serial += 1;
        }
        let delete_tick = runtime.current_tick();
        let slot_images = &mut self.slot_images;
        let retained = retain_pending_image_downloads(
            image_id,
            || slot_images.take(image_id),
            &mut self.uncommitted_downloads,
            &mut self.committed_downloads,
            delete_tick,
        );
        if let Some(retained) = retained {
            self.retained_image_keepers
                .push_back(RetainedImageKeeper { tick: delete_tick, image: retained });
            self.free_guard.retained_held += 1;
        } else {
            let mut image = self.slot_images.take(image_id);
            if immediate_delete {
                runtime.destroy_image(image);
            } else {
                // Destroyed once the host GPU is past its last use: its host image may be reused.
                image.allow_pooling();
                self.gpu_sentenced_images.push_back(GpuSentencedImage {
                    tick: delete_tick,
                    bytes: freed_bytes,
                    image,
                });
                self.gpu_sentenced_bytes += freed_bytes;
            }
        }

        let alloc_images = &mut self.slot_image_allocs[alloc_id].images;
        alloc_images.remove(alloc_image_index);
        if alloc_images.is_empty() {
            self.image_allocs_table.remove(&gpu_addr);
            self.slot_image_allocs.erase(alloc_id);
        }
        self.churn.invalidations += 1;
        self.has_deleted_images = true;
    }

    /// Binds a view to a slot of the bound channel's TIC table, keeping the per-view index of slots.
    fn bind_image_view_tic_slot(&mut self, index: u32, view_id: ImageViewId, compute: bool) {
        let table = self.image_table_mut(compute);
        let old_id = std::mem::replace(&mut table.bound_ids[index as usize], view_id);
        if old_id == view_id {
            return;
        }
        let entry = ImageViewTicSlot { channel: self.current_channel_id, index, compute };
        if old_id != NULL_IMAGE_VIEW_ID && old_id != CORRUPT_ID {
            if let Some(old) = self.image_view_tic_slots.get_mut(old_id.index as usize) {
                if let Some(i) = old.slots.iter().position(|&slot| slot == entry) {
                    old.slots.swap_remove(i);
                }
            }
        }
        if view_id == NULL_IMAGE_VIEW_ID || view_id == CORRUPT_ID {
            return;
        }
        if view_id.index as usize >= self.image_view_tic_slots.len() {
            self.image_view_tic_slots
                .resize(view_id.index as usize + 1, ImageViewTicSlots::default());
        }
        let tracked = &mut self.image_view_tic_slots[view_id.index as usize];
        if tracked.overflowed {
            return;
        }
        if tracked.slots.contains(&entry) {
            return;
        }
        if tracked.slots.len() >= ImageViewTicSlots::MAX_TRACKED_SLOTS {
            // Prune stale entries left behind by table moves or full invalidations before overflowing.
            let active_channel_ids = &self.active_channel_ids;
            let channel_storage = &self.channel_storage;
            tracked.slots.retain(|slot| {
                if !active_channel_ids.contains(&slot.channel) {
                    return false;
                }
                let channel = &channel_storage[slot.channel];
                let table = if slot.compute {
                    &channel.compute_image_table
                } else {
                    &channel.graphics_image_table
                };
                table.bound_ids.get(slot.index as usize) == Some(&view_id)
            });
            if tracked.slots.len() >= ImageViewTicSlots::MAX_TRACKED_SLOTS {
                tracked.overflowed = true;
                tracked.slots.clear();
                return;
            }
        }
        tracked.slots.push(entry);
    }

    /// Evicts removed views from the TIC tables' slots that hold them.
    fn evict_image_view_tic_slots(&mut self, removed_views: &[ImageViewId]) {
        let mut fallback_invalidate = false;
        for &removed in removed_views {
            let Some(tracked) = self.image_view_tic_slots.get_mut(removed.index as usize) else {
                continue;
            };
            if tracked.overflowed {
                fallback_invalidate = true;
            } else {
                for slot in &tracked.slots {
                    if !self.active_channel_ids.contains(&slot.channel) {
                        continue;
                    }
                    let channel_info = &mut self.channel_storage[slot.channel];
                    let table = if slot.compute {
                        &mut channel_info.compute_image_table
                    } else {
                        &mut channel_info.graphics_image_table
                    };
                    table.evict_index(slot.index, removed);
                }
            }
            tracked.slots.clear();
            tracked.overflowed = false;
        }
        if fallback_invalidate {
            for &channel in &self.active_channel_ids {
                let channel_info = &mut self.channel_storage[channel];
                if cfg!(debug_assertions) && ENABLE_VALIDATION {
                    channel_info.graphics_image_table.live_bound_ids().fill(CORRUPT_ID);
                    channel_info.compute_image_table.live_bound_ids().fill(CORRUPT_ID);
                }
                channel_info.graphics_image_table.invalidate();
                channel_info.compute_image_table.invalidate();
            }
        }
    }

    /// Remove image views references from the cache
    fn remove_image_view_references(&mut self, removed_views: &[ImageViewId]) {
        for removed in removed_views {
            let Some(refs) = self.image_view_descriptors.remove(removed) else { continue };
            for (channel, descriptor) in refs {
                // The channel may be gone, or its entry point to another view since.
                if !self.active_channel_ids.contains(&channel) {
                    continue;
                }
                let image_views = &mut self.channel_storage[channel].image_views;
                if image_views.get(&descriptor) == Some(removed) {
                    image_views.remove(&descriptor);
                }
            }
        }
    }

    /// Removes one view, so that its next lookup creates it anew.
    fn drop_image_view(&mut self, runtime: &mut Runtime<'_>, image_view_id: ImageViewId) {
        let image_id = self.slot_image_views[image_view_id].image_id;
        let dropped = [image_view_id];
        self.mark_render_targets_dirty();
        for id in &mut self.render_targets.color_buffer_ids {
            if *id == image_view_id {
                *id = ImageViewId::default();
            }
        }
        if self.render_targets.depth_buffer_id == image_view_id {
            self.render_targets.depth_buffer_id = ImageViewId::default();
        }
        self.remove_image_view_references(&dropped);
        if let Some(tracked) = self.image_view_tic_slots.get_mut(image_view_id.index as usize) {
            tracked.slots.clear();
            tracked.overflowed = false;
        }
        self.remove_framebuffers(runtime, &dropped);
        let view = self.slot_image_views.take(image_view_id);
        self.sentenced_image_view.push(view);
        self.image_view_removal_serial += 1;
        let image: &mut ImageBase = &mut self.slot_images[image_id];
        if let Some(index) = image.image_view_ids.iter().position(|&id| id == image_view_id) {
            image.image_view_ids.remove(index);
            image.image_view_infos.remove(index);
        } else if let Some(index) =
            image.alternate_image_view_ids.iter().position(|&id| id == image_view_id)
        {
            image.alternate_image_view_ids.remove(index);
            image.alternate_image_view_infos.remove(index);
        }
        for &channel in &self.active_channel_ids {
            self.channel_storage[channel].graphics_image_table.invalidate();
            self.channel_storage[channel].compute_image_table.invalidate();
        }
        nx2_fast_draw::break_(nx2_fast_draw::Reason::Invalidation, 0);
    }

    /// Makes the bound render targets whose view failed to create again.
    fn retry_failed_render_targets(&mut self, runtime: &mut Runtime<'_>, maxwell3d: &Maxwell3D) {
        self.has_failed_render_target = false;
        let mut failed_ids: Vec<ImageViewId> = Vec::new();
        let bound = self.render_targets.color_buffer_ids;
        for id in bound.into_iter().chain([self.render_targets.depth_buffer_id]) {
            if !id.is_valid()
                || (self.slot_image_views[id].flags & ImageViewFlagBits::CreationFailed).none()
            {
                continue;
            }
            if !failed_ids.contains(&id) {
                failed_ids.push(id);
            }
        }
        if failed_ids.is_empty() {
            return;
        }
        // Dropping nulls every slot that holds one of these views, so bind them all again afterwards:
        // the lookup creates the views anew.
        for id in failed_ids {
            self.drop_image_view(runtime, id);
        }
        for index in 0..NUM_RT {
            let view_id = self.find_color_buffer(runtime, maxwell3d, index);
            self.bind_render_target(index, view_id);
        }
        let view_id = self.find_depth_buffer(runtime, maxwell3d);
        self.bind_render_target(NUM_RT, view_id);
    }

    fn mark_render_targets_dirty(&mut self) {
        if self.current_channel_id == UNSET_CHANNEL {
            return;
        }
        self.channel_state_mut().dirty = RenderTargetsDirty {
            render_targets: true,
            color_buffers: [true; NUM_RT],
            zeta_buffer: true,
        };
    }

    /// Remove framebuffers using the given image views from the cache
    fn remove_framebuffers(&mut self, runtime: &mut Runtime<'_>, removed_views: &[ImageViewId]) {
        runtime.flush_deferred_clear();
        for &removed_view in removed_views {
            let Some(keys) = self.view_framebuffers.remove(&removed_view) else { continue };
            for key in keys {
                let Some(framebuffer_id) = self.framebuffers.remove(&key) else { continue };
                debug_assert!(framebuffer_id.is_valid());
                if framebuffer_id == self.last_framebuffer_id {
                    self.last_framebuffer_id = FramebufferId::default();
                    self.last_framebuffer_serial = 0;
                }
                let framebuffer = self.slot_framebuffers.take(framebuffer_id);
                self.sentenced_framebuffers.push(framebuffer);
                for color_id in key.color_buffer_ids {
                    if color_id != removed_view {
                        self.detach_framebuffer_view(color_id, &key);
                    }
                }
                if key.depth_buffer_id != removed_view {
                    self.detach_framebuffer_view(key.depth_buffer_id, &key);
                }
            }
        }
    }

    /// `detach_view` of RemoveFramebuffers
    fn detach_framebuffer_view(&mut self, view_id: ImageViewId, key: &RenderTargets) {
        if !view_id.is_valid() {
            return;
        }
        let Some(list) = self.view_framebuffers.get_mut(&view_id) else { return };
        if let Some(i) = list.iter().position(|other| other == key) {
            list.swap_remove(i);
        }
        if list.is_empty() {
            self.view_framebuffers.remove(&view_id);
        }
    }

    /// Track 4 KiB device pages covered by a currently GPU-modified image in the active bitmap.
    fn track_gpu_modified_image(&mut self, image_id: ImageId) {
        if self.gpu_modified_ranges.contains_key(&image_id) {
            return;
        }
        let image = &self.slot_images[image_id];
        if (image.flags & ImageFlagBits::Sparse).none() {
            if image.cpu_addr < !(1u64 << 40) && image.guest_size_bytes > 0 {
                let first = image.cpu_addr >> 12;
                let last =
                    image.cpu_addr.wrapping_add(image.guest_size_bytes).wrapping_sub(1) >> 12;
                self.gpu_modified_page_counts.add_range(
                    &self.gpu_modified_page_filter,
                    first,
                    last,
                );
                self.gpu_modified_ranges.insert(image_id, ModifiedRanges::One(first, last));
            }
            return;
        }
        let segs: Vec<(DAddr, usize)> = if (image.flags & ImageFlagBits::Registered).any() {
            self.sparse_map_ranges(image_id)
        } else {
            self.sparse_segments(image_id)
                .into_iter()
                .map(|(_, cpu_addr, size)| (cpu_addr, size))
                .collect()
        };
        let mut ranges = Vec::with_capacity(segs.len());
        for (cpu_addr, size) in segs {
            if size > 0 {
                let first = cpu_addr >> 12;
                let last = cpu_addr.wrapping_add(size as u64).wrapping_sub(1) >> 12;
                ranges.push((first, last));
            }
        }
        if ranges.is_empty() {
            return;
        }
        for &(first, last) in &ranges {
            self.gpu_modified_page_counts.add_range(&self.gpu_modified_page_filter, first, last);
        }
        self.gpu_modified_ranges.insert(image_id, ModifiedRanges::Many(ranges));
    }

    /// Release 4 KiB device page refs when an image is downloaded, invalidated, or deleted.
    fn untrack_gpu_modified_image(&mut self, image_id: ImageId) {
        let Some(ranges) = self.gpu_modified_ranges.remove(&image_id) else {
            return;
        };
        match ranges {
            ModifiedRanges::One(first, last) => {
                self.gpu_modified_page_counts.sub_range(
                    &self.gpu_modified_page_filter,
                    first,
                    last,
                );
            }
            ModifiedRanges::Many(ranges) => {
                for (first, last) in ranges {
                    self.gpu_modified_page_counts.sub_range(
                        &self.gpu_modified_page_filter,
                        first,
                        last,
                    );
                }
            }
        }
    }

    /// Mark an image as modified from the GPU (`texture_cache.h:8155-8197`).
    fn mark_modification(&mut self, image_id: ImageId) {
        let (
            was_modified,
            previous_tick,
            mut gains_coverage,
            forced_flushed,
            native_tiling,
            cpu_addr,
            cpu_addr_end,
            gpu_addr,
            guest_size_bytes,
            address_space,
            non_contiguous,
            overlapping,
        ) = {
            let image = &mut self.slot_images[image_id];
            let was_modified = (image.flags & ImageFlagBits::GpuModified).any();
            image.flags |= ImageFlagBits::GpuModified;
            let previous_tick = image.modification_tick;
            let gains_coverage = !image.gpu_written
                || !image.cpu_replaced_layers.is_empty()
                || !image.cpu_replaced_ranges.is_empty();
            image.gpu_written = true;
            image.cpu_replaced_layers.clear();
            image.cpu_replaced_ranges.clear();
            image.storage_written_levels = 0;
            (
                was_modified,
                previous_tick,
                gains_coverage,
                image.info.forced_flushed,
                image.info.native_tiling,
                image.cpu_addr,
                image.cpu_addr_end,
                image.gpu_addr,
                image.guest_size_bytes,
                image.address_space,
                (image.flags & ImageFlagBits::NonContiguous).any(),
                image.overlapping_images.clone(),
            )
        };
        self.track_gpu_modified_image(image_id);
        if !was_modified || forced_flushed {
            self.arm_image_read_traps(image_id);
        }
        self.modification_tick += 1;
        set_modification_tick(&mut self.slot_images, image_id, self.modification_tick);
        if (!gains_coverage && overlapping.is_empty()) || !uses_hinted_maxwell_gob() {
            return;
        }
        let all_format_gob = uses_all_format_hinted_maxwell_gob();
        for other_id in overlapping {
            let (other_native, other_is_3d, other_cpu_addr, other_cpu_end, newer_maxwell) = {
                let other = &self.slot_images[other_id];
                (
                    other.info.native_tiling,
                    other.info.r#type == ImageType::E3D,
                    other.cpu_addr,
                    other.cpu_addr_end,
                    is_newer_maxwell_write(other, previous_tick),
                )
            };
            if native_tiling == other_native {
                continue;
            }
            gains_coverage |= newer_maxwell;
            if !all_format_gob
                && !other_is_3d
                && (other_cpu_addr < cpu_addr || other_cpu_end > cpu_addr_end)
            {
                continue;
            }
            self.invalidate_xenoblade_gob_views(other_id);
        }
        if gains_coverage
            && native_tiling
            && !all_format_gob
            && address_space == self.current_address_space
            && !non_contiguous
        {
            self.invalidate_gob_views_for_native_write(
                gpu_addr,
                guest_size_bytes as usize,
                &[],
                false,
            );
        }
    }

    /// Synchronize image aliases, copying data if needed
    fn synchronize_aliases(&mut self, runtime: &mut Runtime<'_>, image_id: ImageId) {
        let image = &self.slot_images[image_id];
        // Nothing aliased was modified after this image: skip walking its (possibly long) alias list
        // for every draw that samples it (~7% of the GPU back thread in DK Bananza's open areas).
        if image.newest_alias_tick <= image.modification_tick {
            debug_assert!(image.aliased_images.iter().all(|alias| {
                self.slot_images[alias.id].modification_tick <= image.modification_tick
            }));
            return;
        }
        let mut aliased_images: Vec<AliasedImage> = Vec::new();
        let mut any_rescaled = (image.flags & ImageFlagBits::Rescaled).any();
        let mut any_modified = (image.flags & ImageFlagBits::GpuModified).any();
        let mut most_recent_tick = image.modification_tick;
        for aliased in &image.aliased_images {
            let aliased_image = &self.slot_images[aliased.id];
            if image.modification_tick < aliased_image.modification_tick {
                most_recent_tick = most_recent_tick.max(aliased_image.modification_tick);
                aliased_images.push(aliased.clone());
                any_rescaled |= (aliased_image.flags & ImageFlagBits::Rescaled).any();
                any_modified |= (aliased_image.flags & ImageFlagBits::GpuModified).any();
            }
        }
        if aliased_images.is_empty() {
            // Newer aliases were deleted since: skip the walk until one is modified again.
            let image = &mut self.slot_images[image_id];
            image.newest_alias_tick = image.modification_tick;
            note_sampling_change();
            return;
        }
        let can_rescale = self.image_can_rescale(image_id);
        if any_rescaled {
            if can_rescale {
                self.scale_up(runtime, image_id);
            } else {
                self.scale_down(runtime, image_id);
            }
        }
        set_modification_tick(&mut self.slot_images, image_id, most_recent_tick);
        let image = &mut self.slot_images[image_id];
        image.newest_alias_tick = most_recent_tick;
        note_sampling_change();
        image.storage_written_levels = 0;
        if any_modified {
            image.flags |= ImageFlagBits::GpuModified;
            self.track_gpu_modified_image(image_id);
            self.arm_image_read_traps(image_id);
        }
        aliased_images.sort_by_key(|aliased| self.slot_images[aliased.id].modification_tick);
        let resolution = &settings::values.resolution_info;
        for aliased in aliased_images {
            if resolution.active && any_rescaled {
                if can_rescale {
                    self.scale_up(runtime, aliased.id);
                } else {
                    self.scale_down(runtime, aliased.id);
                }
            }
            self.copy_image(runtime, image_id, aliased.id, aliased.copies);
        }
    }

    /// Prepare an image to be used
    pub fn prepare_image(
        &mut self,
        runtime: &mut Runtime<'_>,
        image_id: ImageId,
        is_modification: bool,
        invalidate: bool,
    ) {
        if let Some(prepare_log) = &mut self.prepare_log {
            prepare_log.push(image_id);
            if self.prepare_log_dry {
                return;
            }
        }
        if is_modification
            && !invalidate
            && !self.async_overlap_downloads.is_empty()
            && self.writeback_would_reload(&WrittenImage::new(&self.slot_images[image_id]))
        {
            // Its write-back landing would reload it, but not once the GPU has written to it: a
            // partial render now would keep guest memory's stale bytes where it doesn't draw. Land
            // the write-backs first (they mark it for the upload below).
            self.finish_async_overlap_downloads(runtime, true);
        }
        if invalidate {
            let clear_history = {
                let image = &mut self.slot_images[image_id];
                let was_cpu_modified = (image.flags & ImageFlagBits::CpuModified).any();
                if was_cpu_modified {
                    image.first_written_frame = 0;
                }
                image.flags &= !(ImageFlagBits::CpuModified | ImageFlagBits::GpuModified);
                was_cpu_modified
            };
            if clear_history {
                self.clear_rt_history(image_id);
            }
            let needs_track = (self.slot_images[image_id].flags & ImageFlagBits::Tracked).none();
            self.untrack_gpu_modified_image(image_id);
            if needs_track {
                self.track_image(image_id);
            }
        } else {
            self.refresh_contents(runtime, image_id);
            if !self.slot_images[image_id].aliased_images.is_empty() {
                self.synchronize_aliases(runtime, image_id);
            }
        }
        if is_modification {
            let image = &self.slot_images[image_id];
            if (image.flags & ImageFlagBits::SparseTiles).any()
                && image.sparse_tiles_share_zero_block()
            {
                // The render would write the zeroed block all empty blocks share: each gets memory
                // of its own first, and the parts that hold data are loaded again.
                let gpu_addr = image.gpu_addr;
                if self.back_sparse_tiles_whole(runtime, image_id) {
                    self.slot_images[image_id].dirty_ranges.clear();
                    self.refresh_sparse_tiles(runtime, image_id);
                    self.clear_rt_history(image_id);
                } else {
                    log_error!(
                        "Sparse tiled image {:#x}: out of memory backing it whole, the GPU \
                         write lands in the shared zeroed block",
                        gpu_addr
                    );
                }
            }
            let image = &self.slot_images[image_id];
            if (image.flags & ImageFlagBits::SparseLayers).any() {
                let layers: Vec<u32> = (0..image.info.resources.layers as u32).collect();
                // Layers over the image's memory cap stay unbacked (logged once).
                self.bind_sparse_layers(runtime, image_id, &layers);
            }
            let image = &mut self.slot_images[image_id];
            if (image.flags & ImageFlagBits::UnwrittenSparse).any()
                && (image.flags & ImageFlagBits::Remapped).none()
            {
                // The GPU renders into it: these writes are lost, later uses get a backed image.
                log_warning!(
                    "GPU write into unwritten sparse image {:#x}; replacing it",
                    image.gpu_addr
                );
                crate::nx2::nx2_sparse_mark_written(
                    &runtime.sparse_regions,
                    image.gpu_addr,
                    image.guest_size_bytes,
                );
                image.flags |= ImageFlagBits::CpuModified | ImageFlagBits::Remapped;
                self.clear_rt_history(image_id);
                note_sampling_change();
                nx2_fast_draw::break_(nx2_fast_draw::Reason::Invalidation, 0);
            }
            self.mark_modification(image_id);
            let record_history = {
                let image = &mut self.slot_images[image_id];
                if self.drawing_render_targets && image.first_written_frame == 0 {
                    image.first_written_frame = self.frame_tick + 1;
                    true
                } else {
                    false
                }
            };
            if record_history {
                self.record_rt_history(image_id);
            }
        }
        self.touch_image(image_id);
    }

    /// Prepare an image view to be used
    pub(super) fn prepare_image_view(
        &mut self,
        runtime: &mut Runtime<'_>,
        image_view_id: ImageViewId,
        is_modification: bool,
        invalidate: bool,
    ) {
        if !prepares_image(&self.slot_image_views, image_view_id) {
            return;
        }
        let image_id = self.slot_image_views[image_view_id].image_id;
        self.prepare_image(runtime, image_id, is_modification, invalidate);
    }

    /// Execute copies from one image to the other, even if they are incompatible
    fn copy_image(
        &mut self,
        runtime: &mut Runtime<'_>,
        dst_id: ImageId,
        src_id: ImageId,
        mut copies: Vec<ImageCopy>,
    ) {
        let dst = &self.slot_images[dst_id];
        let src = &self.slot_images[src_id];
        if ((dst.flags | src.flags) & ImageFlagBits::UnwrittenSparse).any() {
            return;
        }
        if ((src.flags | dst.flags) & ImageFlagBits::CompactLayers).any()
            && src.info.format != dst.info.format
        {
            return;
        }
        if dst.info.astc_opaque != src.info.astc_opaque {
            // BC1 and BC3 blocks differ in size, so the host can't copy between them; both hold the
            // same guest data, which is uploaded from guest memory instead.
            return;
        }
        // As in BlitImage: land a parked deferred clear before the copy overwrites the image.
        runtime.flush_deferred_clear();
        let resolution = &settings::values.resolution_info;
        let is_rescaled = (src.flags & ImageFlagBits::Rescaled).any();
        if is_rescaled {
            debug_assert!((dst.flags & ImageFlagBits::Rescaled).any());
            let both_2d = src.info.r#type == ImageType::E2D && dst.info.r#type == ImageType::E2D;
            for copy in &mut copies {
                copy.src_offset.x = resolution.scale_up_s32(copy.src_offset.x);
                copy.dst_offset.x = resolution.scale_up_s32(copy.dst_offset.x);
                copy.extent.width = resolution.scale_up(copy.extent.width);
                if both_2d {
                    copy.src_offset.y = resolution.scale_up_s32(copy.src_offset.y);
                    copy.dst_offset.y = resolution.scale_up_s32(copy.dst_offset.y);
                    copy.extent.height = resolution.scale_up(copy.extent.height);
                }
            }
        }
        // HAS_EMULATED_COPIES, for OpenGL, is left out (texture_cache.h:8387-8391).
        if get_format_type(src.info.format) == get_format_type(dst.info.format) {
            runtime.copy_image(dst, src, &copies);
            return;
        }
        if dst.info.r#type != ImageType::E2D || src.info.r#type != ImageType::E2D {
            log_error!("Unimplemented: a copy between formats of images that are not 2D");
        }
        if runtime.should_reinterpret(dst, src) {
            runtime.reinterpret_image(dst, src, &copies);
            return;
        }
        let (dst_info_format, src_info_format) = (dst.info.format, src.info.format);
        for copy in make_image_copy_layers(&copies) {
            if copy.dst_subresource.num_layers != 1
                || copy.src_subresource.num_layers != 1
                || copy.src_offset != Offset3D::default()
                || copy.dst_offset != Offset3D::default()
            {
                log_error!("Unimplemented: a conversion of layers or of a part of an image");
            }

            let dst_base = SubresourceBase {
                level: copy.dst_subresource.base_level,
                layer: copy.dst_subresource.base_layer,
            };
            let src_base = SubresourceBase {
                level: copy.src_subresource.base_level,
                layer: copy.src_subresource.base_layer,
            };
            let extent = SubresourceExtent { levels: 1, layers: 1 };
            let dst_range = SubresourceRange { base: dst_base, extent };
            let src_range = SubresourceRange { base: src_base, extent };
            let mut dst_format = get_alias_conversion_format(dst_info_format, src_info_format);
            let src_format = get_alias_conversion_format(src_info_format, dst_info_format);
            if get_format_type(src_info_format) == SurfaceType::DepthStencil
                && get_format_type(dst_format) == SurfaceType::ColorTexture
                && bytes_per_block(dst_format) == 4
            {
                dst_format = PixelFormat::A8B8G8R8_UNORM;
            }
            let dst_view_info = ImageViewInfo::new(ImageViewType::E2D, dst_format, dst_range);
            let src_view_info = ImageViewInfo::new(ImageViewType::E2D, src_format, src_range);
            let (dst_framebuffer_id, dst_view_id) =
                self.render_target_from_image(runtime, dst_id, &dst_view_info);
            let src_view_id = self.find_or_emplace_image_view(runtime, src_id, &src_view_info);
            let dst_framebuffer = &self.slot_framebuffers[dst_framebuffer_id];
            let dst_view = &self.slot_image_views[dst_view_id];
            let src_view = &self.slot_image_views[src_view_id];
            let expected_size = Extent3D {
                width: dst_view.size.width.min(src_view.size.width),
                height: dst_view.size.height.min(src_view.size.height),
                depth: dst_view.size.depth.min(src_view.size.depth),
            };
            let scaled_extent = if is_rescaled {
                Extent3D {
                    width: resolution.scale_up(expected_size.width),
                    height: resolution.scale_up(expected_size.height),
                    depth: expected_size.depth,
                }
            } else {
                expected_size
            };
            if copy.extent != scaled_extent {
                log_error!("Unimplemented: a conversion that is not of the whole level");
            }

            runtime.convert_image(dst_framebuffer, dst_view, src_view);
        }
    }

    /// Bind an image view as render target, downloading resources preemtively if needed. `index` is a colour slot, or
    /// NUM_RT for the depth target.
    fn bind_render_target(&mut self, index: usize, new_id: ImageViewId) {
        let old_id = match index {
            NUM_RT => self.render_targets.depth_buffer_id,
            index => self.render_targets.color_buffer_ids[index],
        };
        if old_id == new_id {
            return;
        }
        if new_id.is_valid() {
            let old_view = &self.slot_image_views[new_id];
            if (old_view.flags & ImageViewFlagBits::CreationFailed).any() {
                self.has_failed_render_target = true;
            }
            let excluded = ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels;
            if (old_view.flags & ImageViewFlagBits::PreemtiveDownload).any()
                && (self.slot_images[old_view.image_id].flags & excluded).none()
            {
                self.uncommitted_downloads.push(PendingDownload::new(true, 0, old_view.image_id));
            }
        }
        match index {
            NUM_RT => self.render_targets.depth_buffer_id = new_id,
            index => self.render_targets.color_buffer_ids[index] = new_id,
        }
    }

    /// Create a render target from a given image and image view parameters
    fn render_target_from_image(
        &mut self,
        runtime: &mut Runtime<'_>,
        image_id: ImageId,
        view_info: &ImageViewInfo,
    ) -> (FramebufferId, ImageViewId) {
        let view_id = self.find_or_emplace_image_view(runtime, image_id, view_info);
        let image = &self.slot_images[image_id];
        let is_rescaled = (image.flags & ImageFlagBits::Rescaled).any();
        let is_color = get_format_type(image.info.format) == SurfaceType::ColorTexture;
        let color_view_id = if is_color { view_id } else { ImageViewId::default() };
        let depth_view_id = if is_color { ImageViewId::default() } else { view_id };
        let mut extent = mip_size(image.info.size, view_info.range.base.level as u32);
        if is_rescaled {
            let resolution = &settings::values.resolution_info;
            extent.width = resolution.scale_up(extent.width);
            if image.info.r#type == ImageType::E2D {
                extent.height = resolution.scale_up(extent.height);
            }
        }
        let (samples_x, samples_y) = samples_log2(image.info.num_samples as i32);
        let mut key = RenderTargets {
            depth_buffer_id: depth_view_id,
            size: Extent2D { width: extent.width >> samples_x, height: extent.height >> samples_y },
            is_rescaled,
            ..Default::default()
        };
        key.color_buffer_ids[0] = color_view_id;
        (self.get_framebuffer_id(runtime, &key), view_id)
    }

    /// Returns true if the current clear parameters clear the whole image of a given image view, bound at `slot`
    fn is_full_clear(&self, maxwell3d: &Maxwell3D, id: ImageViewId, slot: u32) -> bool {
        if !id.is_valid() {
            return true;
        }
        let image_view = &self.slot_image_views[id];
        let image = &self.slot_images[image_view.image_id];
        let size = image_view.size;
        if image.info.resources.levels > 1
            || image.info.resources.layers > 1
            || (image.info.r#type == ImageType::E3D && image.info.size.depth > 1)
        {
            // Images with multiple resources can't be cleared in a single call, and a multi-slice 3D
            // target's clear writes only the slices bound.
            return false;
        }
        // Make sure the clear writes the target's one layer, covers all texels in it, and writes
        // every channel or aspect of it: a clear of one colour target, of some channels, or of depth
        // alone does not replace what the other bound targets hold. The area is the surface clip's
        // and the scissor's (ClearCovers), not the smallest bound attachment's, which the host clamps
        // the clear to (ClearWritesWhole checks that one).
        let regs = &maxwell3d.regs;
        clear_writes_first_layer(regs, self.clear_layer_count)
            && Self::clear_covers(maxwell3d, size.width, size.height)
            && clear_writes_target(regs, image.info.format, image_view.gpu_addr, slot)
    }

    /// Whether the clear being bound writes every byte of an image of `info` at `gpu_addr`, bound at `slot`.
    fn clear_writes_whole(
        &self,
        maxwell3d: &Maxwell3D,
        info: &ImageInfo,
        gpu_addr: GPUVAddr,
        slot: u32,
    ) -> bool {
        let single_slice = info.r#type == ImageType::E2D
            || (info.r#type == ImageType::E3D && info.size.depth == 1);
        if !single_slice
            || info.resources.levels != 1
            || info.resources.layers != 1
            || info.num_samples != 1
        {
            return false;
        }
        let regs = &maxwell3d.regs;
        if !clear_writes_first_layer(regs, self.clear_layer_count) {
            return false;
        }
        let width = info.size.width;
        let height = info.size.height;
        if !Self::clear_covers(maxwell3d, width, height) {
            return false;
        }
        // The clear covers the framebuffer's render area, the smallest bound target.
        for rt in regs.rt.iter().take((regs.rt_control.count() as usize).min(NUM_RT)) {
            if rt.address() != 0
                && rt.format != nx2_gpu::formats::RenderTargetFormat::NONE
                && (rt.width < width || rt.height < height)
            {
                return false;
            }
        }
        if regs.zeta_enable != 0
            && regs.zeta.address() != 0
            && (regs.zeta_size.width < width || regs.zeta_size.height < height)
        {
            return false;
        }
        clear_writes_target(regs, info.format, gpu_addr, slot)
    }

    /// After a clear bound its render targets: those it writes whole hold nothing older.
    pub(super) fn note_cleared_whole(&mut self, maxwell3d: &Maxwell3D) {
        // A clear that writes all of a target replaces its contents: write-backs noted before it are
        // no newer than what it holds (OverlapHasNewerData's smaller newer write-backs).
        let color_buffer_ids = self.render_targets.color_buffer_ids;
        let slots = (0..).zip(color_buffer_ids);
        for (slot, id) in slots.chain([(CLEAR_DEPTH_SLOT, self.render_targets.depth_buffer_id)]) {
            if !prepares_image(&self.slot_image_views, id) {
                continue;
            }
            let image_id = self.slot_image_views[id].image_id;
            let image = &self.slot_images[image_id];
            if self.clear_writes_whole(maxwell3d, &image.info, image.gpu_addr, slot) {
                let image = &mut self.slot_images[image_id];
                image.load_tick = image.modification_tick;
            }
        }
    }

    /// Whether the clear's area covers `width` x `height` texels.
    fn clear_covers(maxwell3d: &Maxwell3D, width: u32, height: u32) -> bool {
        let regs = &maxwell3d.regs;
        // The render area is the surface clip's size.
        if regs.surface_clip.width() < width || regs.surface_clip.height() < height {
            return false;
        }
        if regs.clear_control.use_scissor() == 0 {
            return true;
        }
        // With a lower-left window origin, the clear's scissor is flipped around the surface clip's
        // height (GetScissorState).
        let scissor = &regs.scissor_test[0];
        let lower_left = regs.window_origin.mode() != window_origin::Mode::UpperLeft;
        let clip_height = regs.surface_clip.height() as i32;
        let min_y = scissor.min_y() as i32;
        let max_y = scissor.max_y() as i32;
        let top = if lower_left { clip_height - max_y } else { min_y };
        let bottom = if lower_left { clip_height - min_y } else { max_y };
        scissor.min_x() == 0 && top <= 0 && scissor.max_x() >= width && bottom >= height as i32
    }

    /// Create channel state.
    pub fn create_channel(&mut self, bind_id: i32, gpu_memory: &Arc<MemoryManager>) {
        self.setup_create_channel(bind_id, gpu_memory);
        let channel = self.channel_map[&bind_id];
        let storage_id =
            self.get_storage_id(gpu_memory.get_id()).expect("the channel's address space");
        let this_state = &mut self.channel_storage[channel];
        this_state.gpu_page_table = storage_id * 2;
        this_state.sparse_page_table = storage_id * 2 + 1;
    }

    /// `OnGPUASRegister`: the page tables of a new address space.
    pub(super) fn on_gpuas_register(&mut self, _map_id: usize) {
        self.gpu_page_table_storage.push(TextureCacheGPUMap::default());
        self.gpu_page_table_storage.push(TextureCacheGPUMap::default());
    }
}
