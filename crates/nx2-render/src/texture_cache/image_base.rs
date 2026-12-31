//! `video_core/texture_cache/image_base` (.h and.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use std::ops::DerefMut;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cache_types::{GPUVAddr, VAddr};
use crate::common::div_ceil::div_ceil;
use crate::common::slot_vector::SlotVector;
use crate::flag_enum;
use crate::surface::{default_block_height, default_block_width};
use crate::texture_cache::image_info::ImageInfo;
use crate::texture_cache::image_view_info::ImageViewInfo;
use crate::texture_cache::types::{
    Extent2D, Extent3D, ImageCopy, ImageId, ImageMapId, ImageType, ImageViewId, MAX_MIP_LEVELS,
    Offset3D, RelaxedOptions, SubresourceBase, SubresourceLayers, SubresourceRange,
};
use crate::texture_cache::util::{
    calculate_converted_size_bytes, calculate_guest_size_in_bytes, calculate_mip_level_offsets,
    calculate_slice_offsets, calculate_slice_subresources, calculate_unswizzled_size_bytes,
    find_subresource, mip_size,
};

flag_enum! {
    pub struct ImageFlagBits: u32 {
        /// Upload can be accelerated in the GPU
        AcceleratedUpload = 1 << 0,
        /// Guest format is not supported natively and it has to be converted
        Converted = 1 << 1,
        /// Contents have been modified from the CPU
        CpuModified = 1 << 2,
        /// Contents have been modified from the GPU
        GpuModified = 1 << 3,
        /// Writes and reads are being hooked from the CPU JIT
        Tracked = 1 << 4,
        /// Exists in the image table, the dimensions are can be trusted
        Strong = 1 << 5,
        /// True when the image is registered
        Registered = 1 << 6,
        /// Temporary flag to mark the image as picked
        Picked = 1 << 7,
        /// Image has been remapped.
        Remapped = 1 << 8,
        /// Image has non continuous submemory.
        Sparse = 1 << 9,

        // Garbage Collection Flags
        /// This image overlaps other but doesn't fit, has higher garbage collection priority
        BadOverlap = 1 << 10,
        /// This image has aliases and has priority on garbage collection
        Alias = 1 << 11,
        /// Protected from low-tier GC as it is costly to load back.
        CostlyLoad = 1 << 12,

        // Rescaler
        Rescaled = 1 << 13,
        CheckingRescalable = 1 << 14,
        IsRescalable = 1 << 15,

        AsynchronousDecode = 1 << 16,
        /// Is currently being decoded asynchronously.
        IsDecoding = 1 << 17,
        /// Host image has no memory (too big to back); never upload/download.
        Unbacked = 1 << 18,
        /// The host image keeps only mip levels >= host_level_offset (its decoded copy would not fit
        /// in VRAM); uploads skip the rest, downloads are never done.
        TrimmedLevels = 1 << 19,
        /// Cleared to zero blocks before its first asynchronous decode.
        ZeroFilled = 1 << 20,
        /// Over Switch 2 sparse blocks nobody wrote: all zeros, so the host image has no memory
        /// (Unbacked) until the first write, which makes a backed image replace it.
        UnwrittenSparse = 1 << 21,
        /// A large array over Switch 2 sparse blocks: unbacked, each layer gets device memory when
        /// something is written to it (Image::BindLayers) and only those layers are uploaded.
        SparseLayers = 1 << 22,
        /// A large single image over Switch 2 sparse blocks: unbacked, each host sparse block gets
        /// device memory when the guest memory under it can hold data (Image::BindTiles), and only
        /// the parts written are uploaded.
        SparseTiles = 1 << 23,
        /// Its own address space mapped it to more than one device range when it was made (with
        /// Sparse only when the texture says so).
        NonContiguous = 1 << 24,
        GuestReplacedContents = 1 << 25,
        CompactLayers = 1 << 26,
        /// A large array over the dense limit that the allocator backed anyway (a unified-memory device
        /// has nowhere else to put it): its layers are uploaded as they are written like the sparse
        /// ones, where a full upload of it is over a gigabyte.
        StreamedLayers = 1 << 27,
    }
}

/// A layer is found by its offset from the image's start, which an image the guest mapped in more
/// than one piece does not have: its writes upload whole.
pub fn layers_by_offset(flags: ImageFlagBits) -> bool {
    (flags & ImageFlagBits::NonContiguous).none()
}

/// A large array the allocator admitted over the dense limit streams the layers it is written to,
/// as the sparse ones do, unless the host holds it in a format the guest did not write.
pub fn uploads_admitted_layers(flags: ImageFlagBits) -> bool {
    let excluded = ImageFlagBits::Converted
        | ImageFlagBits::Unbacked
        | ImageFlagBits::Sparse
        | ImageFlagBits::Remapped;
    (flags & ImageFlagBits::StreamedLayers).any() && (flags & excluded).none()
}

#[derive(Clone, Debug, Default)]
pub struct AliasedImage {
    pub copies: Vec<ImageCopy>,
    pub id: ImageId,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NullImageParams;

/// Every draw reads the fields up to the first ones of `info` for each image that it samples: they lie in one cache line.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub struct ImageBase {
    pub flags: ImageFlagBits,
    pub last_lru_tick: u64,
    pub lru_index: usize,
    pub aliased_images: Vec<AliasedImage>,
    pub info: ImageInfo,

    pub guest_size_bytes: u64,
    pub unswizzled_size_bytes: u32,
    pub converted_size_bytes: u32,
    pub scale_rating: u32,
    /// Guest mip level held by host mip 0 (see TrimmedLevels).
    pub host_level_offset: u32,
    /// Large layered images uploaded by layer: one bit per layer written since the last upload
    /// while CpuModified. Empty while CpuModified means the whole image.
    pub dirty_layers: Vec<u64>,
    /// SparseTiles images: the guest byte ranges (offset, size) written since the last upload while
    /// CpuModified. Empty while CpuModified means all of it that can hold data.
    pub dirty_ranges: Vec<(u64, u64)>,
    /// Layers / guest byte ranges replaced by guest CPU writes while gpu_written remained true
    /// (UploadsByLayer / SparseTiles). Survive RefreshContents because host uploads read guest
    /// memory without rewriting it; cleared on MarkModification or when gpu_written is cleared.
    pub cpu_replaced_layers: Vec<u64>,
    pub cpu_replaced_ranges: Vec<(u64, u64)>,
    pub scale_tick: u64,
    pub has_scaled: bool,

    /// The channel and GPU address space whose page table RegisterImage put the image in.
    pub channel: usize,
    pub address_space: usize,

    /// The host image came from the image pool (NX2EMU_IMAGE_POOL) and still holds its previous
    /// user's contents: cleared at the image's first definition (its first refresh, or the join's
    /// clear or copies that write it whole). A refresh whose definition throws keeps it set.
    pub recycled: bool,

    pub gpu_addr: GPUVAddr,
    pub cpu_addr: VAddr,
    pub cpu_addr_end: VAddr,

    /// Set through SetModificationTick.
    pub modification_tick: u64,
    /// At least the newest modification_tick among aliased_images (raised when an alias's tick is
    /// set or an alias is added): SynchronizeAliases has nothing to do while it is not newer.
    pub newest_alias_tick: u64,
    /// The cache's modification counter when the image took its contents from guest memory or
    /// other images (made, or uploaded again), or a clear replaced all of them: write-backs noted
    /// after it are bytes it holds older copies of, unless it rendered over them itself (which the
    /// cache can't tell from a render elsewhere in it).
    pub load_tick: u64,
    /// frame_tick + 1 of the first frame a render pass other than a clear wrote it, or 0.
    pub first_written_frame: u64,
    /// True while this image has an active entry in `TextureCache::rt_history`.
    pub in_rt_history: bool,
    pub xenoblade_gob_view: bool,
    /// The GPU wrote this image (MarkModification). Unlike GpuModified, a flush back to guest
    /// memory keeps it: those bytes stay in this image's GOB order.
    pub gpu_written: bool,
    /// Levels whose every layer a shader last wrote through a storage view. Any other GPU write
    /// (render pass, clear, copy, alias copy) and an upload from guest memory clear them.
    pub storage_written_levels: u32,

    pub mip_level_offsets: [u32; MAX_MIP_LEVELS],

    pub image_view_infos: Vec<ImageViewInfo>,
    pub image_view_ids: Vec<ImageViewId>,
    pub alternate_image_view_infos: Vec<ImageViewInfo>,
    pub alternate_image_view_ids: Vec<ImageViewId>,

    pub slice_offsets: Vec<u32>,
    pub slice_subresources: Vec<SubresourceBase>,

    pub overlapping_images: Vec<ImageId>,
    pub map_view_id: ImageMapId,
}

const _: () = assert!(
    std::mem::offset_of!(ImageBase, info) + std::mem::offset_of!(ImageInfo, resources) <= 64
);

/// Returns the base layer and mip level offset
const fn layer_mip_offset(diff: u64, layer_stride: u32) -> (u64, u64) {
    if layer_stride == 0 {
        (0, diff)
    } else {
        (diff / layer_stride as u64, diff % layer_stride as u64)
    }
}

const fn validate_layers(layers: &SubresourceLayers, info: &ImageInfo) -> bool {
    layers.base_level < info.resources.levels
        && layers.base_layer + layers.num_layers <= info.resources.layers
}

fn validate_copy(copy: &ImageCopy, dst: &ImageInfo, src: &ImageInfo) -> bool {
    let src_size = mip_size(src.size, copy.src_subresource.base_level as u32);
    let dst_size = mip_size(dst.size, copy.dst_subresource.base_level as u32);
    if !validate_layers(&copy.src_subresource, src) {
        return false;
    }
    if !validate_layers(&copy.dst_subresource, dst) {
        return false;
    }
    let fits = |offset: Offset3D, size: Extent3D| {
        (offset.x as u32).wrapping_add(copy.extent.width) <= size.width
            && (offset.y as u32).wrapping_add(copy.extent.height) <= size.height
            && (offset.z as u32).wrapping_add(copy.extent.depth) <= size.depth
    };
    fits(copy.src_offset, src_size) && fits(copy.dst_offset, dst_size)
}

impl ImageBase {
    /// `ImageBase(const NullImageParams&)`
    pub fn null() -> Self {
        Self {
            info: ImageInfo::default(),
            guest_size_bytes: 0,
            unswizzled_size_bytes: 0,
            converted_size_bytes: 0,
            scale_rating: 0,
            host_level_offset: 0,
            dirty_layers: Vec::new(),
            dirty_ranges: Vec::new(),
            cpu_replaced_layers: Vec::new(),
            cpu_replaced_ranges: Vec::new(),
            scale_tick: 0,
            has_scaled: false,
            channel: 0,
            address_space: 0,
            flags: ImageFlagBits::CpuModified,
            recycled: false,
            gpu_addr: 0,
            cpu_addr: 0,
            cpu_addr_end: 0,
            modification_tick: 0,
            newest_alias_tick: 0,
            load_tick: 0,
            first_written_frame: 0,
            in_rt_history: false,
            xenoblade_gob_view: false,
            gpu_written: false,
            storage_written_levels: 0,
            lru_index: usize::MAX,
            last_lru_tick: !0,
            mip_level_offsets: [0; MAX_MIP_LEVELS],
            image_view_infos: Vec::new(),
            image_view_ids: Vec::new(),
            alternate_image_view_infos: Vec::new(),
            alternate_image_view_ids: Vec::new(),
            slice_offsets: Vec::new(),
            slice_subresources: Vec::new(),
            aliased_images: Vec::new(),
            overlapping_images: Vec::new(),
            map_view_id: ImageMapId::default(),
        }
    }

    pub fn new(info: &ImageInfo, gpu_addr: GPUVAddr, cpu_addr: VAddr) -> Self {
        let guest_size_bytes = calculate_guest_size_in_bytes(info);
        let mut image = Self {
            info: *info,
            guest_size_bytes,
            unswizzled_size_bytes: calculate_unswizzled_size_bytes(info),
            converted_size_bytes: calculate_converted_size_bytes(info),
            gpu_addr,
            cpu_addr,
            cpu_addr_end: cpu_addr + guest_size_bytes,
            mip_level_offsets: calculate_mip_level_offsets(info),
            ..Self::null()
        };
        if info.r#type == ImageType::E3D {
            image.slice_offsets = calculate_slice_offsets(info);
            image.slice_subresources = calculate_slice_subresources(info);
        }
        image
    }

    pub fn try_find_base(&self, other_addr: GPUVAddr) -> Option<SubresourceBase> {
        if other_addr < self.gpu_addr {
            // Subresource address can't be lower than the base
            return None;
        }
        let diff = other_addr - self.gpu_addr;
        if diff >= self.guest_size_bytes {
            // This can happen when two CPU addresses are used for different GPU addresses
            return None;
        }
        if self.info.r#type != ImageType::E3D {
            let (layer, mip_offset) = layer_mip_offset(diff, self.info.layer_stride);
            let levels = (self.info.resources.levels as usize).min(MAX_MIP_LEVELS);
            let level = self.mip_level_offsets[..levels]
                .iter()
                .position(|&offset| u64::from(offset) == mip_offset)?;
            if layer >= self.info.resources.layers as u64 {
                return None;
            }
            Some(SubresourceBase { level: level as i32, layer: layer as i32 })
        } else {
            // TODO: Consider using binary_search after a threshold
            let index = self.slice_offsets.iter().position(|&offset| u64::from(offset) == diff)?;
            Some(self.slice_subresources[index])
        }
    }

    pub fn find_view(&self, view_info: &ImageViewInfo) -> ImageViewId {
        self.image_view_infos
            .iter()
            .position(|candidate| candidate == view_info)
            .map_or_else(ImageViewId::default, |index| self.image_view_ids[index])
    }

    pub fn insert_view(&mut self, view_info: &ImageViewInfo, image_view_id: ImageViewId) {
        self.image_view_infos.push(*view_info);
        self.image_view_ids.push(image_view_id);
    }

    pub fn is_safe_gpu_copy(&self) -> bool {
        // Skip images that were not modified from the GPU
        if (self.flags & ImageFlagBits::GpuModified).none() {
            return false;
        }
        // Skip images that .are. modified from the CPU
        // We don't want to write sensitive data from the guest
        if (self.flags & ImageFlagBits::CpuModified).any() {
            return false;
        }
        true
    }

    pub const fn overlaps(&self, overlap_cpu_addr: VAddr, overlap_size: usize) -> bool {
        let overlap_end = overlap_cpu_addr.wrapping_add(overlap_size as u64);
        self.cpu_addr < overlap_end && overlap_cpu_addr < self.cpu_addr_end
    }

    pub const fn overlaps_gpu(&self, overlap_gpu_addr: GPUVAddr, overlap_size: usize) -> bool {
        let overlap_end = overlap_gpu_addr.wrapping_add(overlap_size as u64);
        let gpu_addr_end = self.gpu_addr + self.guest_size_bytes;
        self.gpu_addr < overlap_end && overlap_gpu_addr < gpu_addr_end
    }

    pub fn check_bad_overlap_state(&mut self) {
        if (self.flags & ImageFlagBits::BadOverlap).none() {
            return;
        }
        if !self.overlapping_images.is_empty() {
            return;
        }
        self.flags &= !ImageFlagBits::BadOverlap;
    }

    pub fn check_alias_state(&mut self) {
        if (self.flags & ImageFlagBits::Alias).none() {
            return;
        }
        if !self.aliased_images.is_empty() {
            return;
        }
        self.flags &= !ImageFlagBits::Alias;
    }

    pub const fn has_scaled(&self) -> bool {
        self.has_scaled
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ImageMapView {
    pub gpu_addr: GPUVAddr,
    pub cpu_addr: VAddr,
    pub size: usize,
    pub image_id: ImageId,
    pub picked: bool,
}

impl ImageMapView {
    pub const fn new(gpu_addr: GPUVAddr, cpu_addr: VAddr, size: usize, image_id: ImageId) -> Self {
        Self { gpu_addr, cpu_addr, size, image_id, picked: false }
    }

    pub const fn overlaps(&self, overlap_cpu_addr: VAddr, overlap_size: usize) -> bool {
        let overlap_end = overlap_cpu_addr.wrapping_add(overlap_size as u64);
        let cpu_addr_end = self.cpu_addr + self.size as u64;
        self.cpu_addr < overlap_end && overlap_cpu_addr < cpu_addr_end
    }

    pub const fn overlaps_gpu(&self, overlap_gpu_addr: GPUVAddr, overlap_size: usize) -> bool {
        let overlap_end = overlap_gpu_addr.wrapping_add(overlap_size as u64);
        let gpu_addr_end = self.gpu_addr + self.size as u64;
        self.gpu_addr < overlap_end && overlap_gpu_addr < gpu_addr_end
    }
}

#[derive(Clone, Debug, Default)]
pub struct ImageAllocBase {
    pub images: Vec<ImageId>,
}

fn level_mask(range: &SubresourceRange) -> u32 {
    let levels = (range.extent.levels as u32).min(32);
    let mask = if levels >= 32 { !0 } else { (1u32 << levels) - 1 };
    if range.base.level >= 32 { 0 } else { mask << range.base.level }
}

/// Records a shader's storage write through `range`, given the levels written before it: a write
/// over every layer adds its levels, a partial one keeps what the other layers held.
pub fn note_storage_write(image: &mut ImageBase, levels_before: u32, range: &SubresourceRange) {
    let every_layer = range.base.layer == 0 && range.extent.layers >= image.info.resources.layers;
    image.storage_written_levels = levels_before | if every_layer { level_mask(range) } else { 0 };
}

/// Whether every level `range` covers holds a shader's storage writes and nothing newer.
pub fn holds_storage_writes(image: &ImageBase, range: &SubresourceRange) -> bool {
    let mask = level_mask(range);
    (image.flags & ImageFlagBits::GpuModified).any()
        && (image.flags & ImageFlagBits::CpuModified).none()
        && mask != 0
        && image.storage_written_levels & mask == mask
}

pub fn add_image_alias(
    lhs: &mut ImageBase,
    rhs: &mut ImageBase,
    lhs_id: ImageId,
    rhs_id: ImageId,
) -> bool {
    const OPTIONS: RelaxedOptions = RelaxedOptions::Size.union(RelaxedOptions::Format);
    debug_assert!(lhs.info.r#type == rhs.info.r#type);
    let base = if lhs.info.r#type == ImageType::Linear {
        Some(SubresourceBase { level: 0, layer: 0 })
    } else {
        // We are passing relaxed formats as an option, having broken views/bgr or not won't matter
        let broken_views = false;
        let native_bgr = true;
        find_subresource(&rhs.info, lhs, rhs.gpu_addr, OPTIONS, broken_views, native_bgr)
    };
    let Some(base) = base else {
        eprintln!("Image alias should have been flipped");
        return false;
    };
    let lhs_format = lhs.info.format;
    let rhs_format = rhs.info.format;
    let lhs_block = Extent2D {
        width: default_block_width(lhs_format),
        height: default_block_height(lhs_format),
    };
    let rhs_block = Extent2D {
        width: default_block_width(rhs_format),
        height: default_block_height(rhs_format),
    };
    let is_lhs_compressed = lhs_block.width > 1 || lhs_block.height > 1;
    let is_rhs_compressed = rhs_block.width > 1 || rhs_block.height > 1;
    let lhs_mips = lhs.info.resources.levels;
    let rhs_mips = rhs.info.resources.levels;
    let num_mips = (lhs_mips - base.level).min(rhs_mips);
    let mut lhs_alias = AliasedImage { copies: Vec::new(), id: rhs_id };
    let mut rhs_alias = AliasedImage { copies: Vec::new(), id: lhs_id };
    lhs_alias.copies.reserve(num_mips.max(0) as usize);
    rhs_alias.copies.reserve(num_mips.max(0) as usize);
    for mip_level in 0..num_mips {
        let mut lhs_size = mip_size(lhs.info.size, (base.level + mip_level) as u32);
        let mut rhs_size = mip_size(rhs.info.size, mip_level as u32);
        if is_lhs_compressed {
            lhs_size.width = div_ceil(lhs_size.width, lhs_block.width);
            lhs_size.height = div_ceil(lhs_size.height, lhs_block.height);
        }
        if is_rhs_compressed {
            rhs_size.width = div_ceil(rhs_size.width, rhs_block.width);
            rhs_size.height = div_ceil(rhs_size.height, rhs_block.height);
        }
        let copy_size = Extent3D {
            width: lhs_size.width.min(rhs_size.width),
            height: lhs_size.height.min(rhs_size.height),
            depth: lhs_size.depth.min(rhs_size.depth),
        };
        if copy_size.width == 0 || copy_size.height == 0 {
            eprintln!("Copy size is smaller than block size. Mip cannot be aliased.");
            continue;
        }
        let is_lhs_3d = lhs.info.r#type == ImageType::E3D;
        let is_rhs_3d = rhs.info.r#type == ImageType::E3D;
        let lhs_offset = Offset3D { x: 0, y: 0, z: 0 };
        let rhs_offset = Offset3D { x: 0, y: 0, z: if is_rhs_3d { base.layer } else { 0 } };
        let lhs_layers = if is_lhs_3d { 1 } else { lhs.info.resources.layers - base.layer };
        let rhs_layers = if is_rhs_3d { 1 } else { rhs.info.resources.layers };
        let num_layers = lhs_layers.min(rhs_layers);
        let lhs_subresource =
            SubresourceLayers { base_level: mip_level, base_layer: 0, num_layers };
        let rhs_subresource = SubresourceLayers {
            base_level: base.level + mip_level,
            base_layer: if is_rhs_3d { 0 } else { base.layer },
            num_layers,
        };
        let to_lhs_copy = ImageCopy {
            src_subresource: lhs_subresource,
            dst_subresource: rhs_subresource,
            src_offset: lhs_offset,
            dst_offset: rhs_offset,
            extent: copy_size,
        };
        lhs_alias.copies.push(to_lhs_copy);
        let to_rhs_copy = ImageCopy {
            src_subresource: rhs_subresource,
            dst_subresource: lhs_subresource,
            src_offset: rhs_offset,
            dst_offset: lhs_offset,
            extent: copy_size,
        };
        rhs_alias.copies.push(to_rhs_copy);
        debug_assert!(validate_copy(&to_lhs_copy, &lhs.info, &rhs.info), "Invalid RHS to LHS copy");
        debug_assert!(validate_copy(&to_rhs_copy, &rhs.info, &lhs.info), "Invalid LHS to RHS copy");
    }
    debug_assert!(lhs_alias.copies.is_empty() == rhs_alias.copies.is_empty());
    if lhs_alias.copies.is_empty() {
        return false;
    }
    lhs.aliased_images.push(lhs_alias);
    rhs.aliased_images.push(rhs_alias);
    lhs.newest_alias_tick = lhs.newest_alias_tick.max(rhs.modification_tick);
    rhs.newest_alias_tick = rhs.newest_alias_tick.max(lhs.modification_tick);
    lhs.flags &= !ImageFlagBits::IsRescalable;
    rhs.flags &= !ImageFlagBits::IsRescalable;
    true
}

/// Bumped whenever an image may start to need PrepareImage before it is sampled: marked CPU
/// modified, aliased, or a newer alias written (SamplingChangesImage). Views checked to need no
/// preparation stay so while it is the same.
pub static SAMPLING_CHANGE_SERIAL: AtomicU64 = AtomicU64::new(0);

pub fn note_sampling_change() {
    SAMPLING_CHANGE_SERIAL.fetch_add(1, Ordering::Relaxed);
}

/// Sets an image's modification tick and raises its aliases' newest_alias_tick to it.
pub fn set_modification_tick<Image: DerefMut<Target = ImageBase>>(
    images: &mut SlotVector<Image>,
    image_id: ImageId,
    tick: u64,
) {
    let image = &mut images[image_id];
    image.flags &= !ImageFlagBits::GuestReplacedContents;
    image.modification_tick = tick;
    if image.aliased_images.is_empty() {
        return;
    }
    note_sampling_change();
    let aliased_images = std::mem::take(&mut images[image_id].aliased_images);
    for alias in &aliased_images {
        let newest = &mut images[alias.id].newest_alias_tick;
        *newest = (*newest).max(tick);
    }
    images[image_id].aliased_images = aliased_images;
}
