//! `video_core/texture_cache/types.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::common::slot_vector::SlotId;
use crate::flag_enum;

pub const NUM_RT: usize = 8;
pub const MAX_MIP_LEVELS: usize = 16;

pub const CORRUPT_ID: SlotId = SlotId::new(0xffff_fffe);

pub type ImageId = SlotId;
pub type ImageMapId = SlotId;
pub type ImageViewId = SlotId;
pub type ImageAllocId = SlotId;
pub type SamplerId = SlotId;
pub type FramebufferId = SlotId;

/// Fake image ID for null image views
pub const NULL_IMAGE_ID: ImageId = SlotId::new(0);
/// Image view ID for null descriptors
pub const NULL_IMAGE_VIEW_ID: ImageViewId = SlotId::new(0);
/// Sampler ID for bugged sampler ids
pub const NULL_SAMPLER_ID: SamplerId = SlotId::new(0);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum ImageType {
    #[default]
    E1D,
    E2D,
    E3D,
    Linear,
    Buffer,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum ImageViewType {
    #[default]
    E1D,
    E2D,
    Cube,
    E3D,
    E1DArray,
    E2DArray,
    CubeArray,
    Rect,
    Buffer,
}
pub const NUM_IMAGE_VIEW_TYPES: usize = 9;

flag_enum! {
    pub struct RelaxedOptions: u32 {
        Size = 1 << 0,
        Format = 1 << 1,
        Samples = 1 << 2,
        ForceBrokenViews = 1 << 3,
        RequireBlockLayout = 1 << 4,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct Offset2D {
    pub x: i32,
    pub y: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct Offset3D {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct Region2D {
    pub start: Offset2D,
    pub end: Offset2D,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct Extent2D {
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct Extent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubresourceLayers {
    pub base_level: i32,
    pub base_layer: i32,
    pub num_layers: i32,
}

impl Default for SubresourceLayers {
    fn default() -> Self {
        Self { base_level: 0, base_layer: 0, num_layers: 1 }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct SubresourceBase {
    pub level: i32,
    pub layer: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct SubresourceExtent {
    pub levels: i32,
    pub layers: i32,
}

impl Default for SubresourceExtent {
    fn default() -> Self {
        Self { levels: 1, layers: 1 }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct SubresourceRange {
    pub base: SubresourceBase,
    pub extent: SubresourceExtent,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageCopy {
    pub src_subresource: SubresourceLayers,
    pub dst_subresource: SubresourceLayers,
    pub src_offset: Offset3D,
    pub dst_offset: Offset3D,
    pub extent: Extent3D,
}

/// A rectangle of one mip level, in texels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LevelRect {
    pub level: i32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferImageCopy {
    pub buffer_offset: usize,
    pub buffer_size: usize,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub image_subresource: SubresourceLayers,
    pub image_offset: Offset3D,
    pub image_extent: Extent3D,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferCopy {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwizzleParameters {
    pub num_tiles: Extent3D,
    pub block: Extent3D,
    pub buffer_offset: usize,
    pub level: i32,
}
