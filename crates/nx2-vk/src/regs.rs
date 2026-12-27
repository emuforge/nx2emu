//! The registers of the 3D engine that targets and clears need, by their byte offsets in NVIDIA's class headers
//! (`clc597.h` and its successors in open-gpu-doc).

use ash::vk;
use nx2_types::GpuVa;

use crate::tiles::Tiles;

/// Reads registers. One that is not there is zero.
#[derive(Clone, Copy)]
pub struct Regs<'a>(pub &'a [u32]);

/// Where an image's pixels lie, and how many.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Surface {
    /// Its address.
    pub at: GpuVa,
    /// The number of its format.
    pub format: u32,
    /// Width in samples. In a linear image: bytes from one row to the next.
    pub width: u32,
    /// Height in samples.
    pub height: u32,
    /// Layers of an array, or slices of a volume.
    pub layers: u32,
    /// It is a volume.
    pub volume: bool,
    /// How its pixels lie in memory. Of a linear one, `pitch` is the same as `width`.
    pub tiles: Tiles,
    /// The layer that counts as the first.
    pub first_layer: u32,
}

/// Pixels from `left` and `top` up to `right` and `bottom`, which are outside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    /// The first column.
    pub left: u32,
    /// The first row.
    pub top: u32,
    /// The column behind the last.
    pub right: u32,
    /// The row behind the last.
    pub bottom: u32,
}

impl Rect {
    /// What both have in common.
    pub fn and(self, other: Self) -> Self {
        Self {
            left: self.left.max(other.left),
            top: self.top.max(other.top),
            right: self.right.min(other.right),
            bottom: self.bottom.min(other.bottom),
        }
    }
    /// Whether there is no pixel in it.
    pub fn is_empty(self) -> bool {
        self.left >= self.right || self.top >= self.bottom
    }
    /// The same for Vulkan.
    pub fn vulkan(self) -> vk::Rect2D {
        vk::Rect2D {
            offset: vk::Offset2D { x: self.left as i32, y: self.top as i32 },
            extent: vk::Extent2D { width: self.width(), height: self.height() },
        }
    }
    /// Its width.
    pub fn width(self) -> u32 {
        self.right - self.left
    }
    /// Its height.
    pub fn height(self) -> u32 {
        self.bottom - self.top
    }
}

/// `CLEAR_SURFACE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClearFlags(pub u32);

impl ClearFlags {
    /// The depth.
    pub fn depth(self) -> bool {
        self.0 & 1 != 0
    }
    /// The stencil.
    pub fn stencil(self) -> bool {
        self.0 & 2 != 0
    }
    /// Red, green, blue and alpha, a bit each from bit 0.
    pub fn channels(self) -> u32 {
        self.0 >> 2 & 0xf
    }
    /// Which colour target.
    pub fn target(self) -> u32 {
        self.0 >> 6 & 0xf
    }
    /// The first layer.
    pub fn layer(self) -> u32 {
        self.0 >> 10 & 0xffff
    }
}

/// Two numbers of 16 bits: the low half and the high half.
pub fn halves(word: u32) -> (u32, u32) {
    (word & 0xffff, word >> 16)
}

impl Regs<'_> {
    /// The register at an offset.
    pub fn get(self, offset: usize) -> u32 {
        self.0.get(offset / 4).copied().unwrap_or(0)
    }

    /// A register that holds a float.
    pub fn float(self, offset: usize) -> f32 {
        f32::from_bits(self.get(offset))
    }

    /// The address in two registers, the high half first.
    pub fn address(self, offset: usize) -> GpuVa {
        GpuVa(u64::from(self.get(offset)) << 32 | u64::from(self.get(offset + 4)))
    }

    /// A register for the size of blocks, with those for the distance of layers and for the width.
    fn tiles(size: u32, layer: u32, width: u32) -> Tiles {
        Tiles {
            height: size >> 4 & 7,
            depth: size >> 8 & 7,
            layer: u64::from(layer) << 2,
            pitch: if size >> 12 & 1 != 0 { width } else { 0 },
            wide: 0,
            old: false,
        }
    }

    /// Colour target `index` (0 to 7). `None` when its format is 0, which turns it off.
    pub fn colour(self, index: u32) -> Option<Surface> {
        let at = 0x800 + index as usize * 0x40;
        let format = self.get(at + 0x10);
        let tiles = self.get(at + 0x14);
        (format != 0).then(|| Surface {
            at: self.address(at),
            format,
            width: self.get(at + 8),
            height: self.get(at + 0xc),
            layers: (self.get(at + 0x18) & 0xffff).max(1),
            volume: tiles >> 16 & 1 != 0,
            tiles: Self::tiles(tiles, self.get(at + 0x1c), self.get(at + 8)),
            first_layer: self.get(at + 0x20) & 0xffff,
        })
    }

    /// The depth target. `None` when it is turned off.
    pub fn depth(self) -> Option<Surface> {
        let tiles = self.get(0xfec);
        let layers = self.get(0x1230);
        let volume = tiles >> 16 & 1 != 0;
        let single = !volume && layers >> 16 & 1 != 0;
        (self.get(0x1538) & 1 != 0).then(|| Surface {
            at: self.address(0xfe0),
            format: self.get(0xfe8),
            width: self.get(0x1228),
            height: self.get(0x122c),
            layers: if single { 1 } else { (layers & 0xffff).max(1) },
            volume,
            tiles: Self::tiles(tiles, self.get(0xff0), self.get(0x1228)),
            first_layer: self.get(0x179c) & 0xffff,
        })
    }

    /// How samples lie in a pixel. 0 is one sample.
    pub fn samples(self) -> u32 {
        self.get(0x15d0) & 0xf
    }

    /// The colour of a clear, as it is in the registers.
    pub fn clear_colour(self) -> [u32; 4] {
        [0xd80, 0xd84, 0xd88, 0xd8c].map(|offset| self.get(offset))
    }

    /// The depth of a clear.
    pub fn clear_depth(self) -> f32 {
        f32::from_bits(self.get(0xd90))
    }

    /// The stencil of a clear, and which of its bits are written.
    pub fn clear_stencil(self) -> (u32, u32) {
        let respect = self.get(0x10f8) & 1 != 0;
        let mask = if respect { self.get(0x139c) & 0xff } else { 0xff };
        (self.get(0xda0) & 0xff, mask)
    }

    /// The part of a target of `width` x `height` that a clear writes.
    ///
    /// That the surface clip counts is the reference reading. How a clear treats a lower left origin is a guess: the upstream reference turns
    /// the scissor around, and it knows no clear rectangle.
    pub fn clear_rect(self, width: u32, height: u32) -> Rect {
        let control = self.get(0x10f8);
        let (x, clip_width) = halves(self.get(0xff4));
        let (y, clip_height) = halves(self.get(0xff8));
        let mut rect = Rect { left: 0, top: 0, right: width, bottom: height }.and(Rect {
            left: x,
            top: y,
            right: x + clip_width,
            bottom: y + clip_height,
        });
        if control >> 4 & 1 != 0 {
            let (left, right) = halves(self.get(0xd6c));
            let (top, bottom) = halves(self.get(0xd70));
            rect = rect.and(Rect { left, top, right, bottom });
        }
        if control >> 8 & 1 != 0 && self.get(0xe00) & 1 != 0 {
            let (left, right) = halves(self.get(0xe04));
            let (mut top, mut bottom) = halves(self.get(0xe08));
            if self.get(0x13ac) & 1 != 0 {
                (top, bottom) =
                    (clip_height.saturating_sub(bottom), clip_height.saturating_sub(top));
            }
            rect = rect.and(Rect { left, top, right, bottom });
        }
        if control >> 12 & 1 != 0 {
            let (left, w) = halves(self.get(0xc00));
            let (top, h) = halves(self.get(0xc04));
            rect = rect.and(Rect { left, top, right: left + w, bottom: top + h });
        }
        rect
    }
}
