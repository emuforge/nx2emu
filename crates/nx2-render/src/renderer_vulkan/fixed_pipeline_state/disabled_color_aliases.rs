//! `video_core/renderer_vulkan/disabled_color_aliases.h` (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use nx2_gpu::engines::maxwell_3d::regs::{NUM_RENDER_TARGETS, Regs};
use nx2_gpu::formats::RenderTargetFormat;

#[must_use]
pub fn disabled_color_aliases(regs: &Regs) -> u8 {
    let count = (regs.rt_control.count() as usize).min(regs.rt.len());
    let mut disabled = 0;
    for i in 0..count {
        let mask = &regs.color_mask[if regs.color_mask_common != 0 { 0 } else { i }];
        if mask.r() == 0 && mask.g() == 0 && mask.b() == 0 && mask.a() == 0 {
            disabled |= 1u8 << i;
        }
    }
    if disabled == 0 || count < 2 {
        return 0;
    }
    // The Vulkan backend binds RTs positionally. Don't infer the writer for a remapped MRT.
    if (0..count).any(|i| regs.rt_control.map(i) as usize != i) {
        return 0;
    }
    let mut unused = 0;
    for i in 0..count {
        let a = &regs.rt[i];
        if disabled & (1 << i) == 0 || a.address() == 0 || a.format == RenderTargetFormat::NONE {
            continue;
        }
        for j in 0..count {
            // Keep all writers, or the first slot if the entire group is disabled.
            if j >= i && disabled & (1 << j) != 0 {
                continue;
            }
            let b = &regs.rt[j];
            // FindRenderTargetView derives the mip from the address, and the layer range
            // from the address and shape. Overlapping ranges alone are not duplicates.
            if a.address() == b.address()
                && a.format == b.format
                && a.width == b.width
                && a.height == b.height
                && a.depth() == b.depth()
                && a.volume() == b.volume()
                && a.base_layer == b.base_layer
                && a.array_pitch == b.array_pitch
                && a.tile_mode.raw == b.tile_mode.raw
            {
                unused |= 1 << i;
                break;
            }
        }
    }
    unused
}

#[must_use]
pub fn draw_color_formats(regs: &Regs) -> [u8; NUM_RENDER_TARGETS] {
    let unused = disabled_color_aliases(regs);
    std::array::from_fn(|i| {
        let format =
            if unused & (1 << i) != 0 { RenderTargetFormat::NONE } else { regs.rt[i].format };
        format.0 as u8
    })
}

#[must_use]
pub fn can_keep_draw_color_formats(regs: &Regs, cached: &[u8; NUM_RENDER_TARGETS]) -> bool {
    draw_color_formats(regs) == *cached
}
