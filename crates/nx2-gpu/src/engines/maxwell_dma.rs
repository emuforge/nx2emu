//! `video_core/engines/maxwell_dma` (.h,.cpp) (upstream reference): the copy class, which moves memory between the two layouts.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Left out:
// - `WritesOfLaunch` (maxwell_dma.cpp:106-192), which only the front half of the split graphics thread asks;
// - the traces (221-259).
#![allow(missing_docs, non_camel_case_types, reason = "the names are those of the C++ file")]

use bytemuck::{Pod, Zeroable};

use crate::cache_types::CacheType;
use crate::classes::Class;
use crate::gpu::Context;
use crate::log;
use crate::memory_manager::{GPUVAddr, Order, is_pitch_kind};
use crate::query_cache::types::{QueryPropertiesFlags, QueryType};
use crate::renderer::Copy2d;
use crate::textures::decoders::{
    GOB_SIZE_X, GOB_SIZE_Y, calculate_size, swizzle_subrect, unswizzle_subrect,
};

/// Who writes, for what is not understood.
const WHO: &str = "a copy of the copy engine";

/// `Tegra::DMA::Origin`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(transparent)]
pub struct Origin {
    pub raw: u32,
}

impl Origin {
    #[must_use]
    pub const fn x(self) -> u32 {
        self.raw & 0xffff
    }
    #[must_use]
    pub const fn y(self) -> u32 {
        self.raw >> 16
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageCopy {
    pub length_x: u32,
    pub length_y: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(transparent)]
pub struct BlockSize {
    pub raw: u32,
}

impl BlockSize {
    #[must_use]
    pub const fn width(self) -> u32 {
        self.raw & 0xf
    }
    #[must_use]
    pub const fn height(self) -> u32 {
        self.raw >> 4 & 0xf
    }
    #[must_use]
    pub const fn depth(self) -> u32 {
        self.raw >> 8 & 0xf
    }
    #[must_use]
    pub const fn gob_height(self) -> u32 {
        self.raw >> 12 & 0xf
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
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
    /// `OriginX()`: the field, or the register's.
    #[must_use]
    pub fn origin_x(&self) -> u32 {
        self.origin_x.unwrap_or(self.params.origin.x())
    }
    /// `OriginY()`: the field, or the register's.
    #[must_use]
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct PackedGPUVAddr {
    pub upper: u32,
    pub lower: u32,
}

impl PackedGPUVAddr {
    #[must_use]
    pub const fn address(self) -> GPUVAddr {
        ((self.upper & 0xff) as u64) << 32 | self.lower as u64
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct Semaphore {
    pub address: PackedGPUVAddr,
    pub payload: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(transparent)]
pub struct LaunchDMA {
    pub raw: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SemaphoreType {
    NONE,
    RELEASE_ONE_WORD_SEMAPHORE,
    RELEASE_FOUR_WORD_SEMAPHORE,
    /// No type that is known.
    Other,
}

impl LaunchDMA {
    #[must_use]
    pub const fn semaphore_type(self) -> SemaphoreType {
        match self.raw >> 3 & 3 {
            0 => SemaphoreType::NONE,
            1 => SemaphoreType::RELEASE_ONE_WORD_SEMAPHORE,
            2 => SemaphoreType::RELEASE_FOUR_WORD_SEMAPHORE,
            _ => SemaphoreType::Other,
        }
    }
    #[must_use]
    pub const fn interrupt_type(self) -> u32 {
        self.raw >> 5 & 3
    }
    /// `src_memory_layout == PITCH`.
    #[must_use]
    pub const fn is_src_pitch(self) -> bool {
        self.raw >> 7 & 1 != 0
    }
    /// `dst_memory_layout == PITCH`.
    #[must_use]
    pub const fn is_dst_pitch(self) -> bool {
        self.raw >> 8 & 1 != 0
    }
    #[must_use]
    pub const fn multi_line_enable(self) -> bool {
        self.raw >> 9 & 1 != 0
    }
    #[must_use]
    pub const fn remap_enable(self) -> bool {
        self.raw >> 10 & 1 != 0
    }
}

/// `RemapConst::Swizzle`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Swizzle(pub u32);

impl Swizzle {
    pub const SRC_X: Self = Self(0);
    pub const SRC_Y: Self = Self(1);
    pub const SRC_Z: Self = Self(2);
    pub const SRC_W: Self = Self(3);
    pub const CONST_A: Self = Self(4);
    pub const CONST_B: Self = Self(5);
    pub const NO_WRITE: Self = Self(6);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct RemapConst {
    pub remap_consta_value: u32,
    pub remap_constb_value: u32,
    pub components: u32,
}

impl RemapConst {
    /// `dst_x`, `dst_y`, `dst_z` and `dst_w`.
    #[must_use]
    pub const fn dst(&self) -> [Swizzle; 4] {
        let raw = self.components;
        [Swizzle(raw & 7), Swizzle(raw >> 4 & 7), Swizzle(raw >> 8 & 7), Swizzle(raw >> 12 & 7)]
    }
    #[must_use]
    pub const fn component_size_minus_one(&self) -> u32 {
        self.components >> 16 & 3
    }
    #[must_use]
    pub const fn num_src_components_minus_one(&self) -> u32 {
        self.components >> 20 & 3
    }
    #[must_use]
    pub const fn num_dst_components_minus_one(&self) -> u32 {
        self.components >> 24 & 3
    }

    /// The bytes that a pixel of a remapped copy has.
    const fn bytes_per_pixel(&self) -> u32 {
        (self.num_dst_components_minus_one() + 1) * (self.component_size_minus_one() + 1)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AcceleratedRemap {
    pub bytes_per_pixel: u32,
    pub kind: RemapKind,
}

/// `ClassifyAcceleratedRemap`: what a renderer can do of a remap, which is either an identity component copy of 1/2/4/8/16
/// bytes, or a 4x1B byte rotation (D24S8 <-> S8D24).
#[must_use]
pub fn classify_accelerated_remap(remap: &RemapConst) -> Option<AcceleratedRemap> {
    let num_src = remap.num_src_components_minus_one() + 1;
    let num_dst = remap.num_dst_components_minus_one() + 1;
    if num_src != num_dst {
        return None;
    }
    let comp_size = remap.component_size_minus_one() + 1;
    let swizzles = remap.dst();
    let is_identity = (0..num_dst).all(|i| swizzles[i as usize].0 == i);
    let bytes_per_pixel = num_dst * comp_size;
    if is_identity {
        return matches!(bytes_per_pixel, 1 | 2 | 4 | 8 | 16)
            .then_some(AcceleratedRemap { bytes_per_pixel, kind: RemapKind::Identity });
    }
    if comp_size == 1 && num_dst == 4 {
        let kind = match swizzles {
            [Swizzle::SRC_W, Swizzle::SRC_X, Swizzle::SRC_Y, Swizzle::SRC_Z] => {
                RemapKind::RotateRight1
            }
            [Swizzle::SRC_Y, Swizzle::SRC_Z, Swizzle::SRC_W, Swizzle::SRC_X] => {
                RemapKind::RotateLeft1
            }
            _ => return None,
        };
        return Some(AcceleratedRemap { bytes_per_pixel: 4, kind });
    }
    None
}

/// `ApplyAcceleratedRemapRows`: a 4-byte cyclic remap in place, across linear rows.
fn apply_accelerated_remap_rows(
    dst: &mut [u8],
    width_pixels: u32,
    height: u32,
    pitch: u32,
    kind: RemapKind,
) {
    let row_bytes = width_pixels as usize * 4;
    if kind == RemapKind::Identity || row_bytes == 0 || (pitch as usize) < row_bytes {
        return;
    }
    for row in dst.chunks_mut(pitch as usize).take(height as usize) {
        let Some(row) = row.get_mut(..row_bytes) else { break };
        for pixel in row.as_chunks_mut::<4>().0 {
            let word = u32::from_le_bytes(*pixel);
            let word = match kind {
                RemapKind::RotateRight1 => word.rotate_left(8),
                _ => word.rotate_right(8),
            };
            *pixel = word.to_le_bytes();
        }
    }
}

/// `RegisterCount`.
pub const NUM_REGS: usize = 0x800;

/// The registers that a copy takes. The others are words without a name.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Regs {
    pub words_0: [u32; 0x90],
    pub semaphore: Semaphore,
    pub words_93: [u32; 0x2d],
    pub launch_dma: LaunchDMA,
    pub words_c1: [u32; 0x3f],
    pub offset_in: PackedGPUVAddr,
    pub offset_out: PackedGPUVAddr,
    pub pitch_in: i32,
    pub pitch_out: i32,
    pub line_length_in: u32,
    pub line_count: u32,
    pub words_108: [u32; 0xb8],
    pub remap_const: RemapConst,
    pub dst_params: Parameters,
    pub word_1c9: u32,
    pub src_params: Parameters,
    pub word_1d0: u32,
    pub src_origin_x: u32,
    pub src_origin_y: u32,
    pub dst_origin_x: u32,
    pub dst_origin_y: u32,
    pub words_1d5: [u32; 0x62b],
}

const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<Regs>() == NUM_REGS * 4);
    assert!(offset_of!(Regs, semaphore) == 0x240);
    assert!(offset_of!(Regs, launch_dma) == LAUNCH_DMA * 4);
    assert!(offset_of!(Regs, offset_in) == 0x400);
    assert!(offset_of!(Regs, offset_out) == 0x408);
    assert!(offset_of!(Regs, pitch_in) == 0x410);
    assert!(offset_of!(Regs, line_count) == 0x41c);
    assert!(offset_of!(Regs, remap_const) == 0x700);
    assert!(offset_of!(Regs, dst_params) == 0x70c);
    assert!(offset_of!(Regs, src_params) == 0x728);
    assert!(offset_of!(Regs, src_origin_x) == SRC_X * 4);
    assert!(offset_of!(Regs, dst_origin_x) == DST_X * 4);
};

/// `LaunchDmaMethod`.
pub(crate) const LAUNCH_DMA: usize = 0x300 / 4;
const DST_ORIGIN_PACKED: usize = (0x70c + 20) / 4;

/// Ranges written by a `MaxwellDMA` launch (`MaxwellDMA::LaunchWrites`, maxwell_dma.cpp:106-192).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LaunchWrites {
    pub destination: (GPUVAddr, u64),
    pub semaphore: (GPUVAddr, u64),
}

/// Computes exact destination and semaphore byte ranges written by `LaunchDMA`
/// (`MaxwellDMA::WritesOfLaunch`, maxwell_dma.cpp:106-192).
#[must_use]
pub(crate) fn writes_of_launch(regs: &Regs) -> LaunchWrites {
    let mut writes = LaunchWrites::default();
    let launch = regs.launch_dma;
    match launch.semaphore_type() {
        SemaphoreType::RELEASE_ONE_WORD_SEMAPHORE => {
            writes.semaphore = (regs.semaphore.address.address(), 4);
        }
        SemaphoreType::RELEASE_FOUR_WORD_SEMAPHORE => {
            writes.semaphore = (regs.semaphore.address.address(), 16);
        }
        SemaphoreType::NONE | SemaphoreType::Other => {}
    }
    let in_addr = regs.offset_in.address();
    let out_addr = regs.offset_out.address();
    let pitch_out = regs.pitch_out;
    let length = regs.line_length_in;
    let lines = regs.line_count;
    let remap = regs.remap_const;
    let dst = regs.dst_params;
    let src = regs.src_params;
    let effective_src_x = if regs.src_origin_x != 0 { regs.src_origin_x } else { src.origin.x() };
    let effective_dst_x = if regs.dst_origin_x != 0 { regs.dst_origin_x } else { dst.origin.x() };
    let remapping = launch.remap_enable();
    let base_bpp = if !remapping { 1 } else { remap.bytes_per_pixel() };
    let bpp_shift =
        |values: &[u32]| values.iter().fold(4_u32, |shift, &v| shift.min(v.trailing_zeros()));
    if launch.multi_line_enable() {
        let src_pitch = launch.is_src_pitch();
        let dst_pitch = launch.is_dst_pitch();
        if !dst_pitch {
            let shift = if !remapping {
                if src_pitch {
                    bpp_shift(&[dst.width, length, effective_dst_x, out_addr as u32])
                } else {
                    bpp_shift(&[
                        src.width,
                        dst.width,
                        length,
                        effective_src_x,
                        effective_dst_x,
                        in_addr as u32,
                        out_addr as u32,
                    ])
                }
            } else {
                0
            };
            let size = calculate_size(
                true,
                base_bpp << shift,
                dst.width >> shift,
                dst.height,
                dst.depth,
                dst.block_size.height(),
                dst.block_size.depth(),
            ) as u64;
            writes.destination = (out_addr, size);
        } else if !src_pitch {
            let pitch = i64::from(pitch_out).unsigned_abs();
            let row = pitch.max(u64::from(length) * u64::from(base_bpp));
            writes.destination = (out_addr, row * u64::from(lines));
        } else if lines != 0 && length != 0 {
            let last = i64::from(lines - 1) * i64::from(pitch_out);
            let span = last.unsigned_abs();
            let start = if last < 0 { out_addr.wrapping_sub(span) } else { out_addr };
            writes.destination = (start, span + u64::from(length));
        }
    } else if length != 0 {
        if remapping && remap.dst()[0] == Swizzle::CONST_A {
            writes.destination = (out_addr, u64::from(length) * 4);
        } else {
            let begin = out_addr & !0x1ff;
            let end = (out_addr + u64::from(length)).next_multiple_of(0x200);
            writes.destination = (begin, end - begin);
        }
    }
    writes
}
const SRC_ORIGIN_PACKED: usize = (0x728 + 20) / 4;
const SRC_X: usize = 0x744 / 4;
const SRC_Y: usize = 0x748 / 4;
const DST_X: usize = 0x74c / 4;
const DST_Y: usize = 0x750 / 4;

impl Regs {
    #[must_use]
    pub fn reg_array(&self) -> &[u32] {
        bytemuck::cast_slice(bytemuck::bytes_of(self))
    }
    pub fn reg_array_mut(&mut self) -> &mut [u32] {
        bytemuck::cast_slice_mut(bytemuck::bytes_of_mut(self))
    }

    /// `WriteRegister`: the origins of 16 bits in one register and the ones of 32 bits stay the same. `false` when there is no
    /// such register.
    pub(crate) fn write_register(&mut self, method: usize, value: u32) -> bool {
        let registers = self.reg_array_mut();
        let Some(register) = registers.get_mut(method) else { return false };
        *register = value;
        let packed = match method {
            DST_ORIGIN_PACKED | SRC_ORIGIN_PACKED => {
                let x = if method == DST_ORIGIN_PACKED { DST_X } else { SRC_X };
                registers[x] = value & 0xffff;
                registers[x + 1] = value >> 16;
                return true;
            }
            SRC_X | SRC_Y => SRC_ORIGIN_PACKED,
            DST_X | DST_Y => DST_ORIGIN_PACKED,
            _ => return true,
        };
        registers[packed] = if matches!(method, SRC_X | DST_X) {
            registers[packed] & 0xffff_0000 | value & 0xffff
        } else {
            registers[packed] & 0xffff | value << 16
        };
        true
    }

    /// `SyncLegacyOrigins`: for states of before there were origins of 32 bits.
    pub(crate) fn sync_legacy_origins(&mut self) {
        let registers = self.reg_array_mut();
        for (x, y, packed) in [(DST_X, DST_Y, DST_ORIGIN_PACKED), (SRC_X, SRC_Y, SRC_ORIGIN_PACKED)]
        {
            if registers[x] == 0 && registers[y] == 0 && registers[packed] != 0 {
                registers[x] = registers[packed] & 0xffff;
                registers[y] = registers[packed] >> 16;
            }
        }
    }
}

/// `MaxwellDMA`.
pub struct MaxwellDMA {
    pub regs: Box<Regs>,
}

impl Default for MaxwellDMA {
    fn default() -> Self {
        Self { regs: Box::new(<Regs as Zeroable>::zeroed()) }
    }
}

/// The power of two bytes a swizzling copy moves per element.
fn bpp_shift(values: &[u32]) -> u32 {
    values.iter().fold(4, |shift, value| shift.min(value.trailing_zeros()))
}

/// `convert_linear_2_blocklinear_addr`.
const fn convert_linear_2_blocklinear_addr(address: u64) -> u64 {
    (address & !0x1f0)
        | ((address & 0x40) >> 2)
        | ((address & 0x10) << 1)
        | ((address & 0x180) >> 1)
        | ((address & 0x20) << 3)
}

const fn line_address(start: GPUVAddr, line: u32, pitch: i32) -> GPUVAddr {
    start.wrapping_add_signed(line as i64 * pitch as i64)
}

fn unimplemented_if(is_other: bool, what: &str) {
    if is_other {
        log::error(format_args!("the copy engine: {what}"));
    }
}

fn surface_size(params: &Parameters, bytes_per_pixel: u32, width: u32) -> usize {
    let (height, depth) = (params.block_size.height(), params.block_size.depth());
    calculate_size(true, bytes_per_pixel, width, params.height, params.depth, height, depth)
}

impl Context<'_> {
    /// `MaxwellDMA::CallMethod`.
    pub(crate) fn maxwell_dma_call_method(&mut self, method: usize, method_argument: u32) {
        if !self.channel.engines.maxwell_dma.regs.write_register(method, method_argument) {
            return log::error(format_args!("the copy engine has no register {method:#x}"));
        }
        if method == LAUNCH_DMA {
            self.maxwell_dma_launch();
        }
    }

    /// `MaxwellDMA::Launch`.
    fn maxwell_dma_launch(&mut self) {
        self.shared.counts.copies += 1;
        self.shared.counts.linear += 1;
        let regs = *self.channel.engines.maxwell_dma.regs;
        let launch = regs.launch_dma;
        unimplemented_if(launch.interrupt_type() != 0, "a launch asks for an interrupt");
        // A renderer that is not written after the reference gets the whole launch, and what follows is for what it leaves.
        if !self.shared.renderer.is_rasterizer()
            && self.render(Class::Copy, |renderer, state| renderer.copy(state, Copy2d::Copy))
        {
            return self.maxwell_dma_release_semaphore(&regs);
        }
        if launch.multi_line_enable() {
            self.flush_caching();
            match (launch.is_src_pitch(), launch.is_dst_pitch()) {
                (false, false) => self.copy_block_linear_to_block_linear(&regs),
                (true, true) => {
                    for line in 0..regs.line_count {
                        let source_line =
                            line_address(regs.offset_in.address(), line, regs.pitch_in);
                        let dest_line =
                            line_address(regs.offset_out.address(), line, regs.pitch_out);
                        self.copy_block(dest_line, source_line, regs.line_length_in as usize, WHO);
                    }
                }
                (false, true) => self.copy_block_linear_to_pitch(&regs),
                (true, false) => self.copy_pitch_to_block_linear(&regs),
            }
        } else {
            self.maxwell_dma_launch_line(&regs);
        }
        self.maxwell_dma_release_semaphore(&regs);
    }

    /// The part of `Launch` for a single line.
    fn maxwell_dma_launch_line(&mut self, regs: &Regs) {
        let (offset_in, offset_out) = (regs.offset_in.address(), regs.offset_out.address());
        let line_length_in = regs.line_length_in;
        if regs.launch_dma.remap_enable() && regs.remap_const.dst()[0] == Swizzle::CONST_A {
            let component_size = regs.remap_const.component_size_minus_one() + 1;
            let value = regs.remap_const.remap_consta_value;
            unimplemented_if(component_size == 3, "a fill of components of 3 bytes");
            if component_size == 4 {
                self.render(Class::Copy, |renderer, state| {
                    renderer.buffer_clear(state, offset_out, u64::from(line_length_in), value)
                });
            }
            let mut data = value.to_le_bytes().repeat(line_length_in as usize);
            data.truncate(line_length_in as usize * component_size as usize);
            return self.write_block_unsafe(offset_out, &data, Order::Copy, WHO);
        }
        self.flush_caching();
        let memory = self.gpu_memory();
        let is_src_pitch = is_pitch_kind(memory.get_page_kind(offset_in));
        let is_dst_pitch = is_pitch_kind(memory.get_page_kind(offset_out));
        if is_src_pitch != is_dst_pitch {
            unimplemented_if(offset_in % 16 != 0, "a line from between blocks of 16 bytes");
            unimplemented_if(offset_out % 16 != 0, "a line to between blocks of 16 bytes");
            for offset in (0..line_length_in).step_by(16) {
                // The last step copies only what is left of the line: a block linear 16-byte unit stays contiguous, so a
                // partial one is its first bytes.
                let size = (line_length_in - offset).min(16) as usize;
                let mut from = offset_in + u64::from(offset);
                let mut to = offset_out + u64::from(offset);
                if is_src_pitch {
                    to = convert_linear_2_blocklinear_addr(to);
                } else {
                    from = convert_linear_2_blocklinear_addr(from);
                }
                self.copy_cached(from, to, size);
            }
            return;
        }
        let is_done = self.render(Class::Copy, |renderer, state| {
            renderer.buffer_copy(state, offset_in, offset_out, u64::from(line_length_in))
        });
        if !is_done {
            self.copy_cached(offset_in, offset_out, line_length_in as usize);
        }
    }

    /// `GpuGuestMemoryScoped<u8, SafeReadCachedWrite>` whose address is changed after it was read.
    fn copy_cached(&mut self, from: GPUVAddr, to: GPUVAddr, size: usize) {
        let mut data = vec![0; size];
        self.read_block(from, &mut data, CacheType::ALL);
        self.write_block_cached(to, &data, Order::Copy, WHO);
    }

    /// `NativeTilingAt`: whether block linear data of a range is in the native (Switch 2) order.
    ///
    /// An image the texture cache reads in the Maxwell GOB order is written in that order too, and so is memory no image covers
    /// yet in a title whose hinted textures all take that order.
    fn native_tiling_at(&mut self, address: GPUVAddr, size: usize) -> bool {
        !self.with_renderer(Class::Copy, |renderer, state| {
            renderer.uses_maxwell_gob_layout(state, address, size)
        })
    }

    fn mark_native_layout(&mut self, address: GPUVAddr, size: usize) {
        self.flush_caching();
        self.with_renderer(Class::Copy, |renderer, state| {
            renderer.mark_native_layout(state, address, size);
        });
    }

    fn copy_block_linear_to_pitch(&mut self, regs: &Regs) {
        let is_remapping = regs.launch_dma.remap_enable();
        let remap_info = if is_remapping {
            classify_accelerated_remap(&regs.remap_const)
        } else {
            Some(AcceleratedRemap { bytes_per_pixel: 1, kind: RemapKind::Identity })
        };
        let src_params = regs.src_params;
        let src_address = regs.offset_in.address();
        let dst_operand = BufferOperand {
            pitch: regs.pitch_out.unsigned_abs(),
            width: regs.line_length_in,
            height: regs.line_count,
            address: regs.offset_out.address(),
        };
        if let Some(remap) = remap_info
            && regs.pitch_out > 0
        {
            let src_operand = ImageOperand {
                bytes_per_pixel: remap.bytes_per_pixel,
                params: src_params,
                address: src_address,
                remap: remap.kind,
                origin_x: Some(regs.src_origin_x),
                origin_y: Some(regs.src_origin_y),
            };
            let copy_info = ImageCopy { length_x: regs.line_length_in, length_y: regs.line_count };
            if self.render(Class::Copy, |renderer, state| {
                renderer.image_to_buffer(state, &copy_info, &src_operand, &dst_operand)
            }) {
                return;
            }
        }

        let block_size = src_params.block_size;
        unimplemented_if(block_size.width() != 0, "a source with blocks wider than one");
        unimplemented_if(block_size.depth() != 0, "a source with blocks deeper than one");
        unimplemented_if(block_size.depth() == 0 && src_params.depth != 1, "a source with layers");

        // Deswizzle the input and copy it over.
        let base_bpp = if is_remapping { regs.remap_const.bytes_per_pixel() } else { 1 };
        let mut width = src_params.width;
        let mut x_elements = regs.line_length_in;
        let mut x_offset = regs.src_origin_x;
        let y_offset = regs.src_origin_y;
        let mut shift = 0;
        if !is_remapping {
            shift = bpp_shift(&[width, x_elements, x_offset, src_address as u32]);
            width >>= shift;
            x_elements >>= shift;
            x_offset >>= shift;
        }
        let bytes_per_pixel = base_bpp << shift;
        let height = src_params.height;
        if x_offset >= width || y_offset >= height {
            return log::error(format_args!(
                "Skipping DMA copy with origin outside the source surface"
            ));
        }
        x_elements = x_elements.min(width - x_offset);
        let src_size = surface_size(&src_params, bytes_per_pixel, width);
        let dst_size = dst_operand.pitch.wrapping_mul(regs.line_count) as usize;

        // Before the read below, which can flush a GPU-written image and clear what this checks.
        let src_native = self.native_tiling_at(src_address, src_size);
        let mut source = std::mem::take(&mut self.shared.dma_src_scratch);
        source.resize(src_size, 0);
        self.read_block(src_address, &mut source[..src_size], CacheType::ALL);
        let overwrite_whole = x_elements.wrapping_mul(bytes_per_pixel) == dst_operand.pitch
            && regs.line_count <= height.saturating_sub(y_offset)
            && src_params.depth <= 1;
        self.cached_write_overwrite(
            dst_operand.address,
            dst_size,
            false,
            overwrite_whole,
            WHO,
            |to| {
                unswizzle_subrect(
                    to,
                    &source[..src_size],
                    bytes_per_pixel,
                    width,
                    height,
                    src_params.depth,
                    x_offset,
                    y_offset,
                    x_elements,
                    regs.line_count,
                    block_size.height(),
                    block_size.depth(),
                    dst_operand.pitch,
                    src_native,
                );
                if let Some(remap) = remap_info {
                    let remap_lines = regs.line_count.min(height - y_offset);
                    let pitch = dst_operand.pitch;
                    apply_accelerated_remap_rows(to, x_elements, remap_lines, pitch, remap.kind);
                }
            },
        );
        if source.capacity() <= 32 << 20 {
            self.shared.dma_src_scratch = source;
        }
    }

    fn copy_pitch_to_block_linear(&mut self, regs: &Regs) {
        let dst_params = regs.dst_params;
        let block_size = dst_params.block_size;
        unimplemented_if(block_size.width() != 0, "Block width is not one");
        unimplemented_if(dst_params.layer != 0, "a copy to a layer");

        let is_remapping = regs.launch_dma.remap_enable();
        let accelerated = if is_remapping {
            classify_accelerated_remap(&regs.remap_const)
        } else {
            Some(AcceleratedRemap { bytes_per_pixel: 1, kind: RemapKind::Identity })
        };
        let (src_addr, dst_addr) = (regs.offset_in.address(), regs.offset_out.address());
        if let Some(remap) = accelerated
            && remap.kind == RemapKind::Identity
            && regs.pitch_in > 0
        {
            let dst_operand = ImageOperand {
                bytes_per_pixel: remap.bytes_per_pixel,
                params: dst_params,
                address: dst_addr,
                remap: RemapKind::Identity,
                origin_x: Some(regs.dst_origin_x),
                origin_y: Some(regs.dst_origin_y),
            };
            let src_operand = BufferOperand {
                pitch: regs.pitch_in.cast_unsigned(),
                width: regs.line_length_in,
                height: regs.line_count,
                address: src_addr,
            };
            let copy_info = ImageCopy { length_x: regs.line_length_in, length_y: regs.line_count };
            if self.render(Class::Copy, |renderer, state| {
                renderer.buffer_to_image(state, &copy_info, &src_operand, &dst_operand)
            }) {
                return;
            }
        }

        let base_bpp = if is_remapping { regs.remap_const.bytes_per_pixel() } else { 1 };
        let mut width = dst_params.width;
        let mut x_elements = regs.line_length_in;
        let mut x_offset = regs.dst_origin_x;
        let y_offset = regs.dst_origin_y;
        let mut shift = 0;
        if !is_remapping {
            shift = bpp_shift(&[width, x_elements, x_offset, dst_addr as u32]);
            width >>= shift;
            x_elements >>= shift;
            x_offset >>= shift;
        }
        let bytes_per_pixel = base_bpp << shift;
        let height = dst_params.height;
        if x_offset >= width || y_offset >= height {
            return log::error(format_args!(
                "Skipping DMA copy with origin outside the destination surface"
            ));
        }
        x_elements = x_elements.min(width - x_offset);
        let dst_size = surface_size(&dst_params, bytes_per_pixel, width);
        let Ok(pitch_in) = u32::try_from(regs.pitch_in) else {
            // The reference size of the source wraps with a negative pitch.
            return log::error(format_args!("a copy from lines with the pitch {}", regs.pitch_in));
        };
        let src_size = pitch_in as usize * regs.line_count as usize;

        let dst_native = self.native_tiling_at(dst_addr, dst_size);
        let covers_full_surface = x_offset == 0
            && y_offset == 0
            && x_elements >= width
            && regs.line_count >= height
            && dst_params.depth <= 1;
        let overwrite_whole = covers_full_surface
            && width.wrapping_mul(bytes_per_pixel).is_multiple_of(GOB_SIZE_X)
            && height.is_multiple_of(GOB_SIZE_Y << block_size.height());
        let mut source = std::mem::take(&mut self.shared.dma_src_scratch);
        source.resize(src_size, 0);
        self.read_block(src_addr, &mut source[..src_size], CacheType::ALL);
        self.cached_write_overwrite(
            dst_addr,
            dst_size,
            !covers_full_surface,
            overwrite_whole,
            WHO,
            |to| {
                swizzle_subrect(
                    to,
                    &source[..src_size],
                    bytes_per_pixel,
                    width,
                    height,
                    dst_params.depth,
                    x_offset,
                    y_offset,
                    x_elements,
                    regs.line_count,
                    block_size.height(),
                    block_size.depth(),
                    pitch_in,
                    dst_native,
                );
            },
        );
        if source.capacity() <= 32 << 20 {
            self.shared.dma_src_scratch = source;
        }
        if dst_native {
            self.mark_native_layout(dst_addr, dst_size);
        }
    }

    fn copy_block_linear_to_block_linear(&mut self, regs: &Regs) {
        let (src, dst) = (regs.src_params, regs.dst_params);
        unimplemented_if(src.block_size.width() != 0, "a source with blocks wider than one");

        let is_remapping = regs.launch_dma.remap_enable();
        let base_bpp = if is_remapping { regs.remap_const.bytes_per_pixel() } else { 1 };
        let (src_address, dst_address) = (regs.offset_in.address(), regs.offset_out.address());
        let (mut src_width, mut dst_width) = (src.width, dst.width);
        let mut x_elements = regs.line_length_in;
        let (mut src_x_offset, mut dst_x_offset) = (regs.src_origin_x, regs.dst_origin_x);
        let (src_y_offset, dst_y_offset) = (regs.src_origin_y, regs.dst_origin_y);
        let mut shift = 0;
        if !is_remapping {
            shift = bpp_shift(&[
                src_width,
                dst_width,
                x_elements,
                src_x_offset,
                dst_x_offset,
                src_address as u32,
                dst_address as u32,
            ]);
            src_width >>= shift;
            dst_width >>= shift;
            x_elements >>= shift;
            src_x_offset >>= shift;
            dst_x_offset >>= shift;
        }

        let bytes_per_pixel = base_bpp << shift;
        if src_x_offset >= src_width
            || src_y_offset >= src.height
            || dst_x_offset >= dst_width
            || dst_y_offset >= dst.height
        {
            return log::error(format_args!(
                "Skipping DMA copy with origin outside the block-linear surface"
            ));
        }
        x_elements = x_elements.min(src_width - src_x_offset).min(dst_width - dst_x_offset);
        let src_size = surface_size(&src, bytes_per_pixel, src_width);
        let dst_size = surface_size(&dst, bytes_per_pixel, dst_width);

        let pitch = x_elements.wrapping_mul(bytes_per_pixel);
        let mid_size = pitch.wrapping_mul(regs.line_count) as usize;
        let mut intermediate = std::mem::take(&mut self.shared.dma_mid_scratch);
        intermediate.resize(mid_size, 0);

        // Before the reads below, which can flush GPU-written images and clear what this checks.
        let src_native = self.native_tiling_at(src_address, src_size);
        let dst_native = self.native_tiling_at(dst_address, dst_size);
        let mut source = std::mem::take(&mut self.shared.dma_src_scratch);
        source.resize(src_size, 0);
        self.read_block(src_address, &mut source[..src_size], CacheType::ALL);
        self.cached_write(dst_address, dst_size, true, WHO, |to| {
            unswizzle_subrect(
                &mut intermediate[..mid_size],
                &source[..src_size],
                bytes_per_pixel,
                src_width,
                src.height,
                src.depth,
                src_x_offset,
                src_y_offset,
                x_elements,
                regs.line_count,
                src.block_size.height(),
                src.block_size.depth(),
                pitch,
                src_native,
            );
            swizzle_subrect(
                to,
                &intermediate[..mid_size],
                bytes_per_pixel,
                dst_width,
                dst.height,
                dst.depth,
                dst_x_offset,
                dst_y_offset,
                x_elements,
                regs.line_count,
                dst.block_size.height(),
                dst.block_size.depth(),
                pitch,
                dst_native,
            );
        });
        if source.capacity() <= 32 << 20 {
            self.shared.dma_src_scratch = source;
        }
        if intermediate.capacity() <= 32 << 20 {
            self.shared.dma_mid_scratch = intermediate;
        }
        if dst_native {
            self.mark_native_layout(dst_address, dst_size);
        }
    }

    /// `MaxwellDMA::ReleaseSemaphore`.
    fn maxwell_dma_release_semaphore(&mut self, regs: &Regs) {
        let flags = match regs.launch_dma.semaphore_type() {
            SemaphoreType::NONE => return,
            SemaphoreType::RELEASE_ONE_WORD_SEMAPHORE => QueryPropertiesFlags::IsAFence,
            SemaphoreType::RELEASE_FOUR_WORD_SEMAPHORE => {
                QueryPropertiesFlags::IsAFence | QueryPropertiesFlags::HasTimeout
            }
            SemaphoreType::Other => {
                return log::error(format_args!("the copy engine: Unknown semaphore type: 3"));
            }
        };
        let Semaphore { address, payload } = regs.semaphore;
        self.query(Class::Copy, address.address(), QueryType::Payload, flags, payload, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_kinds_of_origins_stay_the_same() {
        let mut regs = MaxwellDMA::default().regs;
        assert!(regs.write_register(DST_ORIGIN_PACKED, 0x0003_0002));
        assert_eq!((regs.dst_origin_x, regs.dst_origin_y), (2, 3));
        assert!(regs.write_register(SRC_X, 7) && regs.write_register(SRC_Y, 9));
        assert_eq!(regs.src_params.origin, Origin { raw: 0x0009_0007 });
        assert!(!regs.write_register(NUM_REGS, 0));
    }

    #[test]
    fn a_remap_is_a_plain_copy_or_a_rotation() {
        let remap = |components| RemapConst { components, ..RemapConst::default() };
        let plain = classify_accelerated_remap(&remap(0x0330_3210));
        assert_eq!(plain, Some(AcceleratedRemap { bytes_per_pixel: 4, kind: RemapKind::Identity }));
        let right = classify_accelerated_remap(&remap(0x0330_2103));
        assert_eq!(right.map(|remap| remap.kind), Some(RemapKind::RotateRight1));
        let mut row = [1, 2, 3, 4, 5, 6];
        apply_accelerated_remap_rows(&mut row, 1, 1, 6, RemapKind::RotateRight1);
        assert_eq!(row, [4, 1, 2, 3, 5, 6]);
        assert_eq!(classify_accelerated_remap(&remap(0x0330_0000)), None);
    }
}
