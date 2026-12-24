//! The operands of accelerated copies, of `video_core/engines/maxwell_dma.h` of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use crate::cache_types::GPUVAddr;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct Origin {
    pub raw: u32,
}

impl Origin {
    pub const fn x(self) -> u32 {
        self.raw & 0xffff
    }
    pub const fn y(self) -> u32 {
        self.raw >> 16
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageCopy {
    pub length_x: u32,
    pub length_y: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct BlockSize {
    pub raw: u32,
}

impl BlockSize {
    pub const fn width(self) -> u32 {
        self.raw & 0xf
    }
    pub const fn height(self) -> u32 {
        (self.raw >> 4) & 0xf
    }
    pub const fn depth(self) -> u32 {
        (self.raw >> 8) & 0xf
    }
    pub const fn gob_height(self) -> u32 {
        (self.raw >> 12) & 0xf
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Parameters {
    pub block_size: BlockSize,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub layer: u32,
    pub origin: Origin,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum RemapKind {
    #[default]
    Identity = 0,
    /// 4x1B byte rotate right: dst=(W,X,Y,Z), converting D24_UNORM_S8_UINT -> S8_UINT_D24_UNORM.
    RotateRight1 = 1,
    /// 4x1B byte rotate left: dst=(Y,Z,W,X), converting S8_UINT_D24_UNORM -> D24_UNORM_S8_UINT.
    RotateLeft1 = 2,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageOperand {
    pub bytes_per_pixel: u32,
    pub params: Parameters,
    pub address: GPUVAddr,
    pub remap: RemapKind,
    pub origin_x: Option<u32>,
    pub origin_y: Option<u32>,
}

impl ImageOperand {
    /// `OriginX()`; the field `origin_x` overrides the register.
    pub fn origin_x(&self) -> u32 {
        self.origin_x.unwrap_or(self.params.origin.x())
    }
    /// `OriginY()`; the field `origin_y` overrides the register.
    pub fn origin_y(&self) -> u32 {
        self.origin_y.unwrap_or(self.params.origin.y())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferOperand {
    pub pitch: u32,
    pub width: u32,
    pub height: u32,
    pub address: GPUVAddr,
}
