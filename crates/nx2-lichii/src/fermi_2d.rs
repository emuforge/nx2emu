//! What the texture cache uses of `video_core/engines/fermi_2d.h` of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use crate::cache_types::GPUVAddr;
use crate::gpu::RenderTargetFormat;
use crate::register_enum;

register_enum! {
    pub struct Origin {
        Center = 0,
        Corner = 1,
    }
}

register_enum! {
    pub struct Filter {
        Point = 0,
        Bilinear = 1,
    }
}

register_enum! {
    pub struct Operation {
        SrcCopyAnd = 0,
        ROPAnd = 1,
        Blend = 2,
        SrcCopy = 3,
        ROP = 4,
        SrcCopyPremult = 5,
        BlendPremult = 6,
        // Not a hardware operation: a copy that decodes sRGB-encoded values to linear, for the
        // nx2 upscale fallback standing in for a program that decodes its output.
        SrcCopySrgbToLinear = 7,
    }
}

register_enum! {
    pub struct MemoryLayout {
        BlockLinear = 0,
        Pitch = 1,
    }
}

/// Ten registers of the class, in their order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Surface {
    pub format: RenderTargetFormat,
    pub linear: MemoryLayout,
    /// block_width, block_height and block_depth
    pub raw: u32,
    pub depth: u32,
    pub layer: u32,
    pub pitch: u32,
    pub width: u32,
    pub height: u32,
    pub addr_upper: u32,
    pub addr_lower: u32,
}

impl Surface {
    pub const NUM_WORDS: usize = 10;

    /// The surface whose first register is `words[0]`.
    pub fn from_registers(words: &[u32]) -> Self {
        Self {
            format: RenderTargetFormat(words[0]),
            linear: MemoryLayout(words[1]),
            raw: words[2],
            depth: words[3],
            layer: words[4],
            pitch: words[5],
            width: words[6],
            height: words[7],
            addr_upper: words[8],
            addr_lower: words[9],
        }
    }
    pub const fn block_width(&self) -> u32 {
        self.raw & 0xf
    }
    pub const fn block_height(&self) -> u32 {
        (self.raw >> 4) & 0xf
    }
    pub const fn block_depth(&self) -> u32 {
        (self.raw >> 8) & 0xf
    }
    pub const fn address(&self) -> GPUVAddr {
        (self.addr_upper as u64) << 32 | self.addr_lower as u64
    }
}

/// `Fermi2D::Config`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Config {
    pub operation: Operation,
    pub filter: Filter,
    pub must_accelerate: bool,
    pub dst_x0: i32,
    pub dst_y0: i32,
    pub dst_x1: i32,
    pub dst_y1: i32,
    pub src_x0: i32,
    pub src_y0: i32,
    pub src_x1: i32,
    pub src_y1: i32,
}
