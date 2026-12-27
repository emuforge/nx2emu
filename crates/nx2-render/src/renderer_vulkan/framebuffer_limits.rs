// SPDX-License-Identifier: GPL-3.0-or-later

//! `video_core/renderer_vulkan/framebuffer_limits.h` (upstream reference).

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FramebufferSize {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
}

/// Draws without attachments take their size from the surface clip, which games leave at 32768x32768. Apple GPUs allow 16384,
/// and Metal loses the device on a larger framebuffer.
#[must_use]
pub fn clamp_framebuffer_size(size: FramebufferSize, max: FramebufferSize) -> FramebufferSize {
    FramebufferSize {
        width: size.width.min(max.width).max(1),
        height: size.height.min(max.height).max(1),
        layers: size.layers.min(max.layers).max(1),
    }
}
