//! `video_core/texture_cache/clear_targets.h` of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::maxwell_3d::{NUM_RENDER_TARGETS, Regs, RtControlMap, window_origin};
use crate::surface::{PixelFormat, SurfaceType, get_format_type};

/// The slot of the depth target, after the colour targets' slots.
pub const CLEAR_DEPTH_SLOT: u32 = NUM_RENDER_TARGETS as u32;
/// A target not known by slot: it is identified by its address alone.
pub const CLEAR_ANY_SLOT: u32 = !0;

/// Whether the clear set up in `regs`, writing `layer_count` layers, writes the first layer of
/// what is bound: clear_surface.layer 0 and at least one layer.
pub fn clear_writes_first_layer(regs: &Regs, layer_count: u32) -> bool {
    regs.clear_surface.layer() == 0 && layer_count != 0
}

/// Whether the clear set up in `regs` writes every channel or aspect of the bound target at
/// `gpu_addr`, of `format`, bound at `slot` (a colour slot, CLEAR_DEPTH_SLOT, or CLEAR_ANY_SLOT).
/// - A colour target is written only if it is the one the clear names (clear_surface.RT, mapped
///   to itself) with R, G, B and A all set. A format with fewer channels cleared with only its
///   own channels set is written whole too, but is not counted as written: a known conservative
///   case, which only keeps its upload.
/// - A depth target needs Z, a stencil one S with a full stencil mask, and a combined one both.
///   The mask is full when its 8 bits are set. A mask of 0 is not: OpenGL's clear honours it and
///   writes no stencil bits (Vulkan's clears the whole stencil then, a host quirk this does not
///   rely on; there it costs only an upload the clear overwrites).
/// It says nothing about the area the clear covers.
pub fn clear_writes_target(regs: &Regs, format: PixelFormat, gpu_addr: u64, slot: u32) -> bool {
    let surface = regs.clear_surface;
    let depth_slot = slot == CLEAR_DEPTH_SLOT || slot == CLEAR_ANY_SLOT;
    let is_depth_target =
        depth_slot && regs.zeta_enable != 0 && regs.zeta.address() == gpu_addr;
    let stencil_mask = regs.stencil_front_mask;
    let full_stencil = surface.s() != 0 && (stencil_mask & 0xFF) == 0xFF;
    match get_format_type(format) {
        SurfaceType::ColorTexture => {
            let index = surface.rt();
            surface.r() != 0
                && surface.g() != 0
                && surface.b() != 0
                && surface.a() != 0
                && (slot == CLEAR_ANY_SLOT || slot == index)
                && index < NUM_RENDER_TARGETS as u32
                && index < regs.rt_control.count()
                && regs.rt_control.map(index as usize) == index
                && regs.rt[index as usize].address() == gpu_addr
        }
        SurfaceType::Depth => is_depth_target && surface.z() != 0,
        SurfaceType::Stencil => is_depth_target && full_stencil,
        SurfaceType::DepthStencil => is_depth_target && surface.z() != 0 && full_stencil,
        _ => false,
    }
}

/// Whether the clear set up in `regs` covers all of a `width` x `height` target, judged from the
/// guest's registers (not the host's possibly rescaled rect): the surface clip spans the target
/// (as TextureCache::ClearCovers), a scissor, when the clear uses it, is off or spans it, and no
/// clear rect or viewport clip narrows it. Smaller attachments bound with it are not seen here.
/// A clear rect or viewport clip is never counted as covering: a known conservative case.
pub fn clear_covers_target(regs: &Regs, width: u32, height: u32) -> bool {
    // The render area is the surface clip's size.
    if regs.surface_clip.width() < width
        || regs.surface_clip.height() < height
        || regs.clear_control.use_clear_rect() != 0
        || regs.clear_control.use_viewport_clip0() != 0
    {
        return false;
    }
    let scissor = regs.scissor_test[0];
    if regs.clear_control.use_scissor() == 0 || scissor.enable == 0 {
        return true;
    }
    // A lower left origin flips the scissor's rows within the surface clip (as GetScissorState).
    let lower_left = regs.window_origin.mode() != window_origin::Mode::UpperLeft;
    let clip_height = i64::from(regs.surface_clip.height());
    let (low, high) = (i64::from(scissor.min_y()), i64::from(scissor.max_y()));
    let min_y = if lower_left { clip_height - high } else { low };
    let max_y = if lower_left { clip_height - low } else { high };
    scissor.min_x() == 0 && scissor.max_x() >= width && min_y <= 0 && max_y >= i64::from(height)
}

/// Whether a host render area (rescaled: `(size * up_scale) >> down_shift`) spans a `width` x
/// `height` target. A smaller attachment bound with the target narrows the render area, and the
/// clear with it, where the guest's registers still cover the target.
pub const fn render_area_covers_target(
    area_width: u32,
    area_height: u32,
    width: u32,
    height: u32,
    up_scale: u32,
    down_shift: u32,
) -> bool {
    area_width >= (width * up_scale) >> down_shift
        && area_height >= (height * up_scale) >> down_shift
}
