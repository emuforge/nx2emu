//! `video_core/engines/fermi_2d` (.h,.cpp) (upstream reference): the 2D class, which copies between surfaces.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Left out: the traces (fermi_2d.cpp:67-90, 197-200).
#![allow(missing_docs, non_upper_case_globals, reason = "the names are those of the C++ file")]

use bytemuck::{Pod, Zeroable};

use crate::classes::Class;
use crate::engines::maxwell_3d::regs::S64;
use crate::engines::sw_blitter::converter::bytes_per_pixel;
use crate::formats::RenderTargetFormat;
use crate::gpu::Context;
use crate::log;
use crate::memory_manager::GPUVAddr;
use crate::textures::decoders::calculate_size;

macro_rules! register_enum {
    ($(#[$doc:meta])* $name:ident { $($(#[$value_doc:meta])* $value:ident = $number:expr,)* }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
        #[repr(transparent)]
        pub struct $name(pub u32);
        impl $name {
            $($(#[$value_doc])* pub const $value: Self = Self($number);)*
        }
    };
}

register_enum! { Origin {
    Center = 0,
    Corner = 1,
} }

register_enum! { Filter {
    Point = 0,
    Bilinear = 1,
} }

register_enum! { Operation {
    SrcCopyAnd = 0,
    ROPAnd = 1,
    Blend = 2,
    SrcCopy = 3,
    ROP = 4,
    SrcCopyPremult = 5,
    BlendPremult = 6,
    /// Not a hardware operation: a copy that decodes sRGB-encoded values to linear.
    SrcCopySrgbToLinear = 7,
} }

register_enum! { MemoryLayout {
    BlockLinear = 0,
    Pitch = 1,
} }

/// `Fermi2D::Surface`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct Surface {
    pub format: RenderTargetFormat,
    pub linear: MemoryLayout,
    /// block_width, block_height and block_depth.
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
    #[must_use]
    pub const fn block_width(&self) -> u32 {
        self.raw & 0xf
    }
    #[must_use]
    pub const fn block_height(&self) -> u32 {
        self.raw >> 4 & 0xf
    }
    #[must_use]
    pub const fn block_depth(&self) -> u32 {
        self.raw >> 8 & 0xf
    }
    #[must_use]
    pub const fn address(&self) -> GPUVAddr {
        (self.addr_upper as u64) << 32 | self.addr_lower as u64
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct PixelsFromMemory {
    pub block_shape: u32,
    pub corral_size: u32,
    pub safe_overlap: u32,
    pub sample_mode: u32,
    pub pad: [u32; 8],
    pub dst_x0: i32,
    pub dst_y0: i32,
    pub dst_width: i32,
    pub dst_height: i32,
    pub du_dx: S64,
    pub dv_dy: S64,
    pub src_x0: S64,
    pub src_y0: S64,
}

impl PixelsFromMemory {
    #[must_use]
    pub const fn origin(&self) -> Origin {
        Origin(self.sample_mode & 1)
    }
    #[must_use]
    pub const fn filter(&self) -> Filter {
        Filter(self.sample_mode >> 4 & 1)
    }
}

pub const NUM_REGS: usize = 0x258;

/// The registers that a copy takes. The others are words without a name.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Regs {
    pub words_0: [u32; 0x80],
    pub dst: Surface,
    pub pixels_from_cpu_index_wrap: u32,
    pub kind2d_check_enable: u32,
    pub src: Surface,
    pub words_96: [u32; 0xe],
    /// Bit 0.
    pub clip_enable: u32,
    pub words_a5: [u32; 6],
    pub operation: Operation,
    pub words_ac: [u32; 0x174],
    pub pixels_from_memory: PixelsFromMemory,
    pub words_238: [u32; 0x20],
}

const _: () = {
    assert!(size_of::<Regs>() == NUM_REGS * 4);
    assert!(std::mem::offset_of!(Regs, dst) == 0x200);
    assert!(std::mem::offset_of!(Regs, src) == 0x230);
    assert!(std::mem::offset_of!(Regs, clip_enable) == 0x290);
    assert!(std::mem::offset_of!(Regs, operation) == 0x2ac);
    assert!(std::mem::offset_of!(Regs, pixels_from_memory) == 0x880);
};

/// `FERMI2D_REG_INDEX(dst)`: first word of the destination surface registers.
pub(crate) const DST_FIRST: usize = 0x80;
/// Number of 32-bit registers in `Surface`.
pub(crate) const DST_WORDS: usize = size_of::<Surface>() / size_of::<u32>();
/// `FERMI2D_REG_INDEX(pixels_from_memory.src_y0) + 1`: this register starts the copy.
pub(crate) const SRC_Y0_HIGH: usize = 0x237;

/// Computes the exact destination range written by a Fermi2D blit (`dma_pusher.cpp:1363-1384`).
/// Returns `None` when the format is unknown and `dst.address() != 0` (caller falls back to unplaced).
#[must_use]
pub(crate) fn dst_write_range(dst: &Surface) -> Option<(GPUVAddr, u64)> {
    let addr = dst.address();
    if addr == 0 {
        return Some((0, 0));
    }
    let bpp = bytes_per_pixel(dst.format)?;
    let size = if dst.linear == MemoryLayout::Pitch {
        u64::from(dst.pitch) * u64::from(dst.height)
    } else {
        calculate_size(
            true,
            bpp,
            dst.width,
            dst.height,
            dst.depth.max(1),
            dst.block_height(),
            dst.block_depth(),
        ) as u64
    };
    Some((addr, size))
}

/// `Fermi2D::Config`.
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

/// `Fermi2D`.
pub struct Fermi2D {
    pub regs: Box<Regs>,
}

impl Default for Fermi2D {
    fn default() -> Self {
        let mut regs = Box::new(<Regs as Zeroable>::zeroed());
        // Nvidia's OpenGL driver seems to assume these values
        regs.src.depth = 1;
        regs.dst.depth = 1;
        Self { regs }
    }
}

impl Regs {
    #[must_use]
    pub fn reg_array(&self) -> &[u32] {
        bytemuck::cast_slice(bytemuck::bytes_of(self))
    }
    pub fn reg_array_mut(&mut self) -> &mut [u32] {
        bytemuck::cast_slice_mut(bytemuck::bytes_of_mut(self))
    }
}

impl Context<'_> {
    /// `Fermi2D::CallMethod`.
    pub(crate) fn fermi_2d_call_method(&mut self, method: usize, method_argument: u32) {
        let Some(register) = self.channel.engines.fermi_2d.regs.reg_array_mut().get_mut(method)
        else {
            return log::error(format_args!("the 2D engine has no register {method:#x}"));
        };
        *register = method_argument;
        if method == SRC_Y0_HIGH {
            self.fermi_2d_blit();
        }
    }

    /// `Fermi2D::Blit`.
    fn fermi_2d_blit(&mut self) {
        self.shared.counts.blits += 1;
        let regs = *self.channel.engines.fermi_2d.regs;
        for (is_other, what) in [
            (regs.operation != Operation::SrcCopy, "Operation is not copy"),
            (regs.src.layer != 0, "Source layer is not zero"),
            (regs.dst.layer != 0, "Destination layer is not zero"),
            (regs.clip_enable & 1 != 0, "Clipped blit enabled"),
        ] {
            if is_other {
                log::error(format_args!("the 2D engine: {what}"));
            }
        }

        let args = &regs.pixels_from_memory;
        const NULL_DERIVATIVE: i64 = 1 << 32;
        let mut src = regs.src;
        // The byte size below drives both the delegation decision and the pitch alignment arithmetic. Guessing it for a
        // format that is not known makes a pitch linear copy read past the end of the source: such a blit is refused.
        let Some(src_bytes_per_pixel) = bytes_per_pixel(src.format) else {
            return log::error(format_args!(
                "the 2D engine: undecodable source format {:#x}, skipping the blit",
                src.format.0
            ));
        };
        let dst = regs.dst;
        let dst_bytes_per_pixel = bytes_per_pixel(dst.format).unwrap_or(4);
        let is_empty = |surface: &Surface, bytes_per_pixel: u32| match surface.linear {
            MemoryLayout::Pitch => surface.pitch < bytes_per_pixel,
            _ => surface.width == 0,
        };
        if src.height == 0
            || dst.height == 0
            || is_empty(&src, src_bytes_per_pixel)
            || is_empty(&dst, dst_bytes_per_pixel)
        {
            return;
        }
        let delegate_to_gpu = src.width > 512
            && src.height > 512
            && src_bytes_per_pixel <= 8
            && src.format != dst.format;

        let (du_dx, dv_dy) = (args.du_dx.value(), args.dv_dy.value());
        let mut src_x = args.src_x0.value();
        let mut src_y = args.src_y0.value();
        if args.origin() == Origin::Corner {
            src_x = src_x.wrapping_sub((du_dx >> 33) << 32);
            src_y = src_y.wrapping_sub((dv_dy >> 33) << 32);
        }

        let end = |start: i64, step: i64, size: i32| {
            (start.wrapping_add(step.wrapping_mul(i64::from(size))) >> 32) as i32
        };
        let mut config = Config {
            operation: regs.operation,
            filter: args.filter(),
            must_accelerate: du_dx != NULL_DERIVATIVE
                || dv_dy != NULL_DERIVATIVE
                || delegate_to_gpu,
            dst_x0: args.dst_x0,
            dst_y0: args.dst_y0,
            dst_x1: args.dst_x0.wrapping_add(args.dst_width),
            dst_y1: args.dst_y0.wrapping_add(args.dst_height),
            src_x0: (src_x >> 32) as i32,
            src_y0: (src_y >> 32) as i32,
            src_x1: end(src_x, du_dx, args.dst_width),
            src_y1: end(src_y, dv_dy, args.dst_height),
        };

        let need_align_to_pitch = src.linear == MemoryLayout::Pitch
            && src.width.cast_signed() == config.src_x1
            && config.src_x1 > (src.pitch / src_bytes_per_pixel).cast_signed()
            && config.src_x0 > 0;
        if need_align_to_pitch {
            let src_x0 = config.src_x0.cast_unsigned();
            let address = src.address() + u64::from(src_x0.wrapping_mul(src_bytes_per_pixel));
            src.addr_upper = (address >> 32) as u32;
            src.addr_lower = address as u32;
            src.width -= src_x0;
            config.src_x1 -= config.src_x0;
            config.src_x0 = 0;
        }

        self.flush_caching();
        let is_done = self.render(Class::Twod, |renderer, state| {
            renderer.accelerate_surface_copy(state, &src, &dst, &config)
        });
        if !is_done && let Some(Some((at, size))) = self.software_blit(&src, &dst, &config) {
            self.flush_caching();
            self.with_renderer(Class::Twod, |renderer, state| {
                renderer.mark_native_layout(state, at, size);
            });
        }
    }
}
