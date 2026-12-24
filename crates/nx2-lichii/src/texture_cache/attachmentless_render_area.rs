//! `video_core/texture_cache/attachmentless_render_area.h` of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::texture_cache::types::Extent2D;

/// A guest scissor coordinate scaled to the host resolution as the Vulkan rasterizer scales the
/// host scissors (GetScissorState): times up_scale, shifted down by down_shift, odd products
/// rounded outward when scaling down, never to 0 from a value that was not. The product and the
/// shift are unsigned, as they always were there.
pub fn scale_scissor_coordinate(value: i32, up_scale: u32, down_shift: u32) -> i32 {
    if value == 0 {
        return 0;
    }
    let product = (value as u32).wrapping_mul(up_scale);
    let mut accumulated = 0;
    if (up_scale >> down_shift) == 0 {
        accumulated = product as i32 % 2;
    }
    let converted = (product >> down_shift) as i32;
    if value < 0 {
        (converted.wrapping_sub(accumulated)).min(-1)
    } else {
        (converted.wrapping_add(accumulated)).max(1)
    }
}

/// The part of a guest scissor that bounds the framebuffer.
#[derive(Clone, Copy, Debug, Default)]
pub struct GuestScissor {
    pub enable: bool,
    pub min_x: u32,
    pub max_x: u32,
    pub min_y: u32,
    pub max_y: u32,
}

/// What the framebuffer of a pass without attachments depends on.
#[derive(Clone, Copy, Debug, Default)]
pub struct AttachmentlessState {
    /// The surface clip's, scaled
    pub size: Extent2D,
    /// Viewports and scissors are flipped by the surface clip's height
    pub lower_left: bool,
    /// The guest scissors apply (viewport_scale_offset_enabled)
    pub viewport_transform: bool,
    pub up_scale: u32,
    pub down_shift: u32,
}

/// The framebuffer a pass without attachments needs, for a host that pays for the render area
/// (a tiled GPU: Apple's through MoltenVK).
///
/// Nothing is stored in such a pass, so only rasterisation needs the area, and the scissors bound
/// it: fragments, and with them storage writes and queries, come only from inside them. So the
/// size is cut to the host scissors the draw can use (`scissors`: the first, or all when a shader
/// picks the viewport), rounded up to a power of two so that a scissor that moves a little keeps
/// the framebuffer, and the render pass, it had.
///
/// It stays the surface clip's when the scissors do not bound the draw: one off (then only the
/// viewport does) or inverted, the viewport transform off (the rasterizer then sets every host
/// scissor to the surface clip), or a lower-left origin (scissors flipped by the clip's height).
pub fn attachmentless_render_area(
    state: &AttachmentlessState,
    scissors: &[GuestScissor],
) -> Extent2D {
    if state.lower_left || !state.viewport_transform || scissors.is_empty() {
        return state.size;
    }
    let mut width = 1u32;
    let mut height = 1u32;
    for scissor in scissors {
        if !scissor.enable || scissor.max_x < scissor.min_x || scissor.max_y < scissor.min_y {
            return state.size;
        }
        // Where the host scissor ends: its scaled offset plus its scaled extent.
        let end = |min: u32, max: u32| {
            let offset = scale_scissor_coordinate(min as i32, state.up_scale, state.down_shift);
            let extent =
                scale_scissor_coordinate((max - min) as i32, state.up_scale, state.down_shift);
            offset.wrapping_add(extent) as u32
        };
        width = width.max(end(scissor.min_x, scissor.max_x));
        height = height.max(end(scissor.min_y, scissor.max_y));
    }
    Extent2D {
        width: width.next_power_of_two().min(state.size.width.max(1)),
        height: height.next_power_of_two().min(state.size.height.max(1)),
    }
}

/// The size an attachment-less pass's framebuffer gets on an update of the render targets, from
/// `full` (the surface clip's) and `needed` (what this call needs: AttachmentlessRenderArea for a
/// draw its scissors bound, `full` for anything else, such as a clear or DrawTexture).
///
/// Without the cut (`cut` false, a host that does not pay for the render area) it is what it
/// always was: the full size when the targets changed, the current one otherwise. With it, the
/// size follows what is needed when the targets changed and only grows while they do not: no call
/// gets a framebuffer smaller than it needs, and draws that need different sizes cost one growth,
/// not a new framebuffer and render pass each.
pub fn next_attachmentless_size(
    cut: bool,
    targets_changed: bool,
    current: Extent2D,
    full: Extent2D,
    needed: Extent2D,
) -> Extent2D {
    if !cut {
        return if targets_changed { full } else { current };
    }
    if targets_changed {
        return needed;
    }
    Extent2D {
        width: current.width.max(needed.width),
        height: current.height.max(needed.height),
    }
}
