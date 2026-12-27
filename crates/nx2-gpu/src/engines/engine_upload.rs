//! `video_core/engines/engine_upload` (.h,.cpp) (upstream reference): data that comes in a command list and goes to memory. Three
//! classes have it, each with the same registers from 0x60 on.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// `UploadedRange` (engine_upload.cpp:32-46) is `uploaded` in split/front.rs.
#![allow(missing_docs, reason = "the names are those of the C++ file")]

use bytemuck::{Pod, Zeroable};

use crate::cache_types::CacheType;
use crate::classes::Class;
use crate::gpu::Context;
use crate::memory_manager::{GPUVAddr, Order};
use crate::textures::decoders::{calculate_size, swizzle_subrect};

/// Where [`Registers`] are in each class.
const UPLOAD: usize = 0x60;
/// Who writes, for what is not understood.
const WHO: &str = "an upload";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct Dest {
    pub address_high: u32,
    pub address_low: u32,
    pub pitch: u32,
    pub raw_block: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub layer: u32,
    pub x: u32,
    pub y: u32,
}

impl Dest {
    #[must_use]
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
    #[must_use]
    pub const fn block_width(&self) -> u32 {
        self.raw_block & 0xf
    }
    #[must_use]
    pub const fn block_height(&self) -> u32 {
        self.raw_block >> 4 & 0xf
    }
    #[must_use]
    pub const fn block_depth(&self) -> u32 {
        self.raw_block >> 8 & 0xf
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct Registers {
    pub line_length_in: u32,
    pub line_count: u32,
    pub dest: Dest,
}

impl Registers {
    pub(crate) fn of(words: &[u32]) -> Self {
        *bytemuck::from_bytes(bytemuck::cast_slice(&words[UPLOAD..UPLOAD + size_of::<Self>() / 4]))
    }
}

/// `Upload::State`. Its `native_partial` is always on, as all channels are native.
#[derive(Clone, Debug, Default)]
pub struct State {
    flushed_offset: usize,
    write_offset: usize,
    copy_size: usize,
    inner_buffer: Vec<u8>,
    /// Persistent scratch buffer reused across flushes so uploads do not allocate per call.
    flush_scratch: Vec<u8>,
    is_linear: bool,
}

/// The power of two bytes a swizzled upload moves per element (ProcessData).
fn swizzle_bpp_shift(regs: &Registers) -> u32 {
    [regs.dest.width, regs.line_length_in, regs.dest.x, regs.dest.address() as u32]
        .into_iter()
        .fold(4, |shift, value| shift.min(value.trailing_zeros()))
}

/// `UploadedRange` (engine_upload.cpp:31-45): exact destination range written by an upload,
/// covering both linear and block-linear layouts.
#[must_use]
pub(crate) fn uploaded_range(regs: &Registers, is_linear: bool) -> (GPUVAddr, u64) {
    let address = regs.dest.address();
    if is_linear {
        if regs.line_count == 0 || regs.line_length_in == 0 {
            return (0, 0);
        }
        let before = u64::from(regs.dest.pitch) * u64::from(regs.line_count - 1);
        return (address, before + u64::from(regs.line_length_in));
    }
    let bpp_shift = swizzle_bpp_shift(regs);
    let size = calculate_size(
        true,
        1 << bpp_shift,
        regs.dest.width >> bpp_shift,
        regs.dest.height,
        regs.dest.depth,
        regs.dest.block_height(),
        regs.dest.block_depth(),
    ) as u64;
    (address, size)
}

impl State {
    /// `CanFastLinearBatch`.
    pub(crate) const fn can_fast_linear_batch(&self, regs: &Registers) -> bool {
        self.is_linear && regs.line_count == 1
    }

    fn process_exec(&mut self, regs: &Registers, is_linear: bool) {
        self.write_offset = 0;
        self.flushed_offset = 0;
        // The product of two u32 registers can wrap; an upload that large cannot be buffered.
        let size = u64::from(regs.line_length_in) * u64::from(regs.line_count);
        self.copy_size = u32::try_from(size).unwrap_or(0) as usize;
        self.inner_buffer.clear();
        self.inner_buffer.resize(self.copy_size, 0);
        self.is_linear = is_linear;
    }
}

impl Context<'_> {
    fn upload(&mut self, class: Class) -> (&mut State, Registers) {
        let engines = &mut self.channel.engines;
        match class {
            Class::Threed => (&mut engines.maxwell_3d.upload_state, engines.maxwell_3d.regs.upload),
            Class::Compute => {
                (&mut engines.kepler_compute.upload_state, engines.kepler_compute.regs.upload)
            }
            _ => {
                let memory = &mut engines.kepler_memory;
                (&mut memory.upload_state, Registers::of(&memory.regs))
            }
        }
    }

    /// `State::ProcessExec`.
    pub(crate) fn upload_process_exec(&mut self, class: Class, is_linear: bool) {
        self.shared.counts.uploads += 1;
        let (state, regs) = self.upload(class);
        state.process_exec(&regs, is_linear);
    }

    /// `State::ProcessData` of one word.
    pub(crate) fn upload_process_data(&mut self, class: Class, data: u32, is_last_call: bool) {
        let (state, regs) = self.upload(class);
        let sub_copy_size = (state.copy_size - state.write_offset).min(4);
        state.inner_buffer[state.write_offset..][..sub_copy_size]
            .copy_from_slice(&data.to_le_bytes()[..sub_copy_size]);
        state.write_offset += sub_copy_size;
        if !is_last_call {
            return;
        }
        let (flushed_offset, write_offset) = (state.flushed_offset, state.write_offset);
        if sub_copy_size == 0 && flushed_offset == write_offset {
            // Nothing arrived since every received word was written: writing again changes nothing.
            return;
        }
        // Only what was received: an upload cut short leaves the rest of its destination alone.
        state.flushed_offset = write_offset;
        if state.is_linear && regs.line_count == 1 {
            if write_offset > flushed_offset {
                let mut scratch = std::mem::take(&mut state.flush_scratch);
                scratch.clear();
                scratch.extend_from_slice(&state.inner_buffer[flushed_offset..write_offset]);
                let address = regs.dest.address() + flushed_offset as u64;
                self.accelerate_inline_to_memory(class, address, &scratch);
                self.upload(class).0.flush_scratch = scratch;
            }
            return;
        }
        let mut scratch = std::mem::take(&mut state.flush_scratch);
        scratch.clear();
        scratch.extend_from_slice(&state.inner_buffer[..write_offset]);
        self.upload_process_bytes(class, &scratch);
        self.upload(class).0.flush_scratch = scratch;
    }

    /// `State::ProcessData` of several words.
    ///
    /// `inner_buffer` holds every word received so far that a later write may read (native bulk writes
    /// copy theirs in; a whole upload written straight from the command list is never read back), and
    /// writes from it cover only [0, `write_offset`): a later call that writes from it (a switch of mode
    /// between calls, or a final single word) never writes bytes that were not received.
    pub(crate) fn upload_process_data_words(&mut self, class: Class, data: &[u32]) {
        const { assert!(cfg!(target_endian = "little"), "the console's order of bytes") };
        let read_buffer: &[u8] = bytemuck::cast_slice(data);
        let (state, regs) = self.upload(class);
        let (flushed_offset, write_offset) = (state.flushed_offset, state.write_offset);
        let copy_size = state.copy_size;
        let count = read_buffer.len().min(copy_size - write_offset);
        if state.is_linear && regs.line_count == 1 {
            // Words that earlier single-word calls left in inner_buffer go first, so a bulk call never
            // moves flushed_offset past bytes that were not written.
            let has_pending = write_offset > flushed_offset;
            let mut pending = if has_pending {
                let mut scratch = std::mem::take(&mut state.flush_scratch);
                scratch.clear();
                scratch.extend_from_slice(&state.inner_buffer[flushed_offset..write_offset]);
                Some(scratch)
            } else {
                None
            };
            state.inner_buffer[write_offset..][..count].copy_from_slice(&read_buffer[..count]);
            state.write_offset += count;
            state.flushed_offset = state.write_offset;
            let address = regs.dest.address();
            if let Some(scratch) = pending.take() {
                self.accelerate_inline_to_memory(class, address + flushed_offset as u64, &scratch);
                self.upload(class).0.flush_scratch = scratch;
            }
            if count != 0 {
                let address = address + write_offset as u64;
                self.accelerate_inline_to_memory(class, address, &read_buffer[..count]);
            }
            return;
        }
        if write_offset == 0 && read_buffer.len() >= copy_size {
            // The whole upload in one call: write it straight from the command list. inner_buffer is
            // not read again before the next exec (write_offset and flushed_offset are at the end).
            state.write_offset = copy_size;
            state.flushed_offset = copy_size;
            return self.upload_process_bytes(class, &read_buffer[..copy_size]);
        }
        // Part of the upload: a call may stop at the end of a command list, and single-word calls may
        // come before or after it. Collect the words, and write the upload once they are all here.
        state.inner_buffer[write_offset..][..count].copy_from_slice(&read_buffer[..count]);
        state.write_offset += count;
        // Complete and not written yet: also when single words that were not a last call completed it,
        // and this call brings nothing more it can use.
        if state.write_offset == copy_size && flushed_offset != copy_size {
            state.flushed_offset = copy_size;
            let mut scratch = std::mem::take(&mut state.flush_scratch);
            scratch.clear();
            scratch.extend_from_slice(&state.inner_buffer[..copy_size]);
            self.upload_process_bytes(class, &scratch);
            self.upload(class).0.flush_scratch = scratch;
        }
    }

    fn upload_process_bytes(&mut self, class: Class, read_buffer: &[u8]) {
        if read_buffer.is_empty() {
            return;
        }
        let (state, regs) = self.upload(class);
        let address = regs.dest.address();
        // The registers are read live, and the buffer was sized at exec: never read past it.
        let needed = u64::from(regs.line_length_in) * u64::from(regs.line_count);
        if state.is_linear {
            // Each line, as far as the buffer holds it: a partial last line writes its received bytes.
            let line_length = regs.line_length_in as usize;
            if line_length == 0 {
                return;
            }
            let lines = read_buffer.chunks(line_length).take(regs.line_count as usize);
            for (line, data) in lines.enumerate() {
                let dest_line = address + line as u64 * u64::from(regs.dest.pitch);
                self.accelerate_inline_to_memory(class, dest_line, data);
            }
        } else {
            if (read_buffer.len() as u64) < needed {
                return;
            }
            let bpp_shift = swizzle_bpp_shift(&regs);
            let width = regs.dest.width >> bpp_shift;
            let x_elements = regs.line_length_in >> bpp_shift;
            let x_offset = regs.dest.x >> bpp_shift;
            let bytes_per_pixel = 1 << bpp_shift;
            let (block_height, block_depth) = (regs.dest.block_height(), regs.dest.block_depth());
            let dst_size = calculate_size(
                true,
                bytes_per_pixel,
                width,
                regs.dest.height,
                regs.dest.depth,
                block_height,
                block_depth,
            );
            self.cached_write(address, dst_size, true, WHO, |tmp| {
                swizzle_subrect(
                    tmp,
                    read_buffer,
                    bytes_per_pixel,
                    width,
                    regs.dest.height,
                    regs.dest.depth,
                    x_offset,
                    regs.dest.y,
                    x_elements,
                    regs.line_count,
                    block_height,
                    block_depth,
                    regs.line_length_in,
                    true,
                );
            });
        }
    }

    /// `GpuGuestMemoryScoped<u8, SafeReadCachedWrite>`, or with `UnsafeReadCachedWrite`: reads a range, changes it and writes it
    /// back.
    pub(crate) fn cached_write(
        &mut self,
        at: GPUVAddr,
        size: usize,
        is_safe: bool,
        who: &str,
        change: impl FnOnce(&mut [u8]),
    ) {
        self.cached_write_overwrite(at, size, is_safe, false, who, change);
    }

    /// Like [`Self::cached_write`], reusing a persistent scratch buffer and skipping the initial
    /// guest memory readback when `overwrite_whole` guarantees `change` writes every byte of `0..size`.
    pub(crate) fn cached_write_overwrite(
        &mut self,
        at: GPUVAddr,
        size: usize,
        is_safe: bool,
        overwrite_whole: bool,
        who: &str,
        change: impl FnOnce(&mut [u8]),
    ) {
        const MAX_KEEP_SCRATCH: usize = 32 << 20;
        let mut data = std::mem::take(&mut self.shared.dma_dst_scratch);
        data.resize(size, 0);
        // One that is not written after the reference has to be asked for the destination too: see `Renderer::copy`.
        if is_safe || !self.shared.renderer.is_rasterizer() {
            self.read_block(at, &mut data[..size], CacheType::ALL);
        } else if !overwrite_whole {
            self.read_block_unsafe(at, &mut data[..size]);
        }
        change(&mut data[..size]);
        self.write_block_cached(at, &data[..size], Order::Copy, who);
        if data.capacity() <= MAX_KEEP_SCRATCH {
            self.shared.dma_dst_scratch = data;
        }
    }

    /// `RasterizerInterface::AccelerateInlineToMemory`: data of the list goes to memory, in order with the work before it.
    pub(crate) fn accelerate_inline_to_memory(&mut self, class: Class, at: GPUVAddr, data: &[u8]) {
        if self.shared.renderer.is_rasterizer() {
            self.render(class, |renderer, state| {
                renderer.accelerate_inline_to_memory(state, at, data);
            });
        } else {
            self.shared.write(self.channel.space, at, data, WHO);
        }
    }
}
