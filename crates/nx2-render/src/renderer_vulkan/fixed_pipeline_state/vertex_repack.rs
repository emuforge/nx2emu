//! The part of `video_core/renderer_vulkan/vertex_repack.h` (upstream reference) that the pipelines use. The rest is with the buffer
//! cache, which repacks.
//
// SPDX-License-Identifier: GPL-3.0-or-later

pub use crate::renderer_vulkan::vk_buffer_cache::{
    static_vertex_repack_enabled, vertex_repack_enabled, vertex_repack_mask,
};

#[must_use]
pub const fn repacked_vertex_offset(mask: u32, binding: u32, offset: u32) -> u32 {
    offset + if mask & (1 << binding) != 0 && offset >= 65 { 3 } else { 0 }
}

#[must_use]
pub const fn repacked_vertex_stride(mask: u32, binding: u32, stride: u32) -> u32 {
    if mask & (1 << binding) != 0 { 72 } else { stride }
}
