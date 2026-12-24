//! What the buffer cache asks of `video_core/memory_manager` (.h, .cpp) of Lichii, answered by the
//! front end's [`EngineState`].
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use nx2_gpu::EngineState;
use nx2_types::GpuVa;

use super::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::cache_types::{DAddr, GPUVAddr};

const PAGE_BITS: u64 = 12;
const PAGE_SIZE: u64 = 1 << PAGE_BITS;

/// `GpuToCpuAddress(gpu_addr)`
#[must_use]
pub fn gpu_to_cpu_address(state: &dyn EngineState, gpu_addr: GPUVAddr) -> Option<DAddr> {
    state.translate(GpuVa(gpu_addr)).map(|(at, _)| at.0)
}

/// `GpuToCpuAddress(addr, size)`: the first page of the range that has memory.
#[must_use]
pub fn gpu_to_cpu_address_in(
    state: &dyn EngineState,
    addr: GPUVAddr,
    size: usize,
) -> Option<DAddr> {
    let mut page_addr = addr >> PAGE_BITS << PAGE_BITS;
    let end = (addr + size as u64 + PAGE_SIZE - 1) >> PAGE_BITS << PAGE_BITS;
    while page_addr < end {
        if let Some(at) = gpu_to_cpu_address(state, page_addr) {
            return Some(at);
        }
        page_addr += state.gap(GpuVa(page_addr)).max(1).div_ceil(PAGE_SIZE) * PAGE_SIZE;
    }
    None
}

/// `MaxContinuousRange`
#[must_use]
pub fn max_continuous_range(state: &dyn EngineState, gpu_addr: GPUVAddr, size: usize) -> usize {
    let mut result = 0u64;
    let mut expected = None;
    while result < size as u64 {
        let Some((at, bytes)) = state.translate(GpuVa(gpu_addr + result)) else { break };
        if bytes == 0 || expected.is_some_and(|expected| expected != at.0) {
            break;
        }
        expected = Some(at.0 + bytes);
        result += bytes;
    }
    result.min(size as u64) as usize
}

/// `GetSubmappedDeviceRange`: in the order of the graphics addresses, joined where memory goes on.
#[must_use]
pub fn get_submapped_device_range(
    state: &dyn EngineState,
    gpu_addr: GPUVAddr,
    size: u64,
) -> Vec<(DAddr, usize)> {
    let mut result: Vec<(DAddr, usize)> = Vec::new();
    let mut offset = 0;
    let mut joins = false;
    while offset < size {
        let at = GpuVa(gpu_addr + offset);
        let Some((address, bytes)) = state.translate(at) else {
            joins = false;
            offset += state.gap(at).max(1);
            continue;
        };
        let bytes = bytes.max(1).min(size - offset);
        match result.last_mut() {
            Some(last) if joins && last.0 + last.1 as u64 == address.0 => last.1 += bytes as usize,
            _ => result.push((address.0, bytes as usize)),
        }
        joins = true;
        offset += bytes;
    }
    result
}

/// `GetMemoryLayoutSize`: how far the page kind goes on, up to `max_size`.
#[must_use]
pub fn get_memory_layout_size(
    state: &dyn EngineState,
    gpu_addr: GPUVAddr,
    max_size: usize,
) -> usize {
    if state.translate(GpuVa(gpu_addr)).is_none() {
        return 0;
    }
    let kind = state.page_kind(GpuVa(gpu_addr));
    let mut end = (gpu_addr & !(PAGE_SIZE - 1)) + PAGE_SIZE;
    while end - gpu_addr < max_size as u64
        && state.translate(GpuVa(end)).is_some()
        && state.page_kind(GpuVa(end)) == kind
    {
        end += PAGE_SIZE;
    }
    ((end - gpu_addr) as usize).min(max_size)
}

/// `Read<T>`: what is not mapped reads as zero.
#[must_use]
pub fn read<const N: usize>(
    state: &dyn EngineState,
    device_memory: &MaxwellDeviceMemoryManager,
    addr: GPUVAddr,
) -> [u8; N] {
    let mut out = [0; N];
    let mut done = 0;
    while done < N {
        let at = GpuVa(addr + done as u64);
        if let Some((address, bytes)) = state.translate(at) {
            let amount = (N - done).min(bytes.max(1) as usize);
            device_memory.read_block_unsafe(address.0, &mut out[done..done + amount]);
            done += amount;
        } else {
            done += (state.gap(at).max(1) as usize).min(N - done);
        }
    }
    out
}

#[must_use]
pub fn read_u64(
    state: &dyn EngineState,
    device_memory: &MaxwellDeviceMemoryManager,
    addr: GPUVAddr,
) -> u64 {
    u64::from_le_bytes(read(state, device_memory, addr))
}

#[must_use]
pub fn read_u32(
    state: &dyn EngineState,
    device_memory: &MaxwellDeviceMemoryManager,
    addr: GPUVAddr,
) -> u32 {
    u32::from_le_bytes(read(state, device_memory, addr))
}

/// `MapSerial`
#[must_use]
pub fn map_serial(state: &dyn EngineState) -> u64 {
    state.mappings().changes
}

/// `GetID`
#[must_use]
pub fn get_id(state: &dyn EngineState) -> usize {
    state.mappings().space as usize
}
