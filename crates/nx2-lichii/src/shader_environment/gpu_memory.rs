//! What the shader cache and the pipelines ask of `Tegra::MemoryManager` (`video_core/memory_manager.h` of Lichii),
//! answered by the front end's [`EngineState`] and the device memory, as the buffer cache does.
//!
//! `ReadBlock` first has the caches write back what the host GPU wrote. They are the rasterizer's, which gives a function
//! for it with each lookup of a pipeline.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use nx2_gpu::EngineState;
use nx2_types::GpuVa;

use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::buffer_cache::gpu_memory;
use crate::cache_types::{DAddr, GPUVAddr};

/// `RasterizerInterface::FlushRegion`
pub type FlushRegion<'a> = &'a mut dyn FnMut(DAddr, usize);

pub struct MemoryManager<'a> {
    pub state: &'a dyn EngineState,
    pub device_memory: &'a MaxwellDeviceMemoryManager,
    pub flush: FlushRegion<'a>,
}

impl MemoryManager<'_> {
    const ADDRESS_SPACE_SIZE: u64 = 1 << 40;

    #[must_use]
    pub fn is_within_gpu_address_range(&self, address: GPUVAddr) -> bool {
        address < Self::ADDRESS_SPACE_SIZE
    }

    #[must_use]
    pub fn gpu_to_cpu_address(&self, address: GPUVAddr) -> Option<DAddr> {
        gpu_memory::gpu_to_cpu_address(self.state, address)
    }

    /// `IsFullyMappedRange`
    #[must_use]
    pub fn is_fully_mapped_range(&self, address: GPUVAddr, size: usize) -> bool {
        let mut done = 0;
        while done < size as u64 {
            match self.state.translate(GpuVa(address + done)) {
                Some((_, bytes)) if bytes != 0 => done += bytes,
                _ => return false,
            }
        }
        true
    }

    /// `GetSubmappedDeviceRange`
    #[must_use]
    pub fn get_submapped_device_range(&self, address: GPUVAddr, size: u64) -> Vec<(DAddr, usize)> {
        gpu_memory::get_submapped_device_range(self.state, address, size)
    }

    /// `FlushRegion`: does nothing for a range that runs past the end of the address space.
    pub fn flush_region(&mut self, address: GPUVAddr, size: usize) {
        if address.checked_add(size as u64).is_none_or(|end| end > Self::ADDRESS_SPACE_SIZE) {
            return;
        }
        for (begin, bytes) in self.get_submapped_device_range(address, size as u64) {
            (self.flush)(begin, bytes);
        }
    }

    /// `ReadBlock`: what is not mapped reads as zero.
    pub fn read_block(&mut self, address: GPUVAddr, dest: &mut [u8]) {
        self.flush_region(address, dest.len());
        self.read_block_unsafe(address, dest);
    }

    /// `ReadBlockUnsafe`: as memory is, without what only the host GPU has.
    pub fn read_block_unsafe(&self, address: GPUVAddr, dest: &mut [u8]) {
        let mut done = 0;
        while done < dest.len() {
            let at = GpuVa(address + done as u64);
            let left = dest.len() - done;
            match self.state.translate(at) {
                Some((from, bytes)) => {
                    let amount = left.min(bytes.max(1) as usize);
                    self.device_memory.read_block_unsafe(from.0, &mut dest[done..done + amount]);
                    done += amount;
                }
                None => {
                    let amount = left.min(self.state.gap(at).max(1) as usize);
                    dest[done..done + amount].fill(0);
                    done += amount;
                }
            }
        }
    }

    /// `Read<u32>`
    #[must_use]
    pub fn read_u32(&self, address: GPUVAddr) -> u32 {
        gpu_memory::read_u32(self.state, self.device_memory, address)
    }

    /// `Read<u64>`
    #[must_use]
    pub fn read_u64(&self, address: GPUVAddr) -> u64 {
        gpu_memory::read_u64(self.state, self.device_memory, address)
    }

    /// `HostPointerSerial` and `MapSerial`: a mapping's memory never moves here, so they are one.
    #[must_use]
    pub fn map_serial(&self) -> u64 {
        gpu_memory::map_serial(self.state)
    }

    /// `GetID`
    #[must_use]
    pub fn get_id(&self) -> usize {
        gpu_memory::get_id(self.state)
    }
}
