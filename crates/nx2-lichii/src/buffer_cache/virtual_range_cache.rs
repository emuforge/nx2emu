//! `video_core/buffer_cache/virtual_range_cache` (.h) of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use nx2_gpu::EngineState;

use super::gpu_memory;
use crate::cache_types::{DAddr, GPUVAddr};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualSegment {
    pub gpu_addr: GPUVAddr,
    pub device_addr: DAddr,
    pub size: u32,
}

pub type VirtualSegments = Vec<VirtualSegment>;

struct Entry {
    segments: VirtualSegments,
    as_id: usize,
    gpu_addr: GPUVAddr,
    size: u32,
}

struct DeferredUnmap {
    as_id: usize,
    gpu_addr: GPUVAddr,
    size: u64,
}

#[derive(Default)]
struct Deferred {
    unmaps: Vec<DeferredUnmap>,
    overflow: bool,
}

#[derive(Default)]
pub struct VirtualRangeCache {
    entries: HashMap<u64, Entry>,
    deferred: Mutex<Deferred>,
    has_deferred: AtomicBool,
}

impl VirtualRangeCache {
    pub const MAX_ENTRIES: usize = 8192;
    pub const MAX_DEFERRED: usize = 4096;

    /// The segments of a range when it has more than one. Fewer than two means that it needs no
    /// splitting: one segment may then cover more than the range asked for.
    pub fn query(
        &mut self,
        memory: &dyn EngineState,
        gpu_addr: GPUVAddr,
        size: u32,
    ) -> &VirtualSegments {
        if self.has_deferred.load(Ordering::Acquire) {
            self.apply_deferred();
        }
        if self.entries.len() > Self::MAX_ENTRIES {
            self.entries.clear();
        }
        let as_id = gpu_memory::get_id(memory);
        let key = Self::make_key(as_id, gpu_addr);
        // Titles bind one address with several sizes. Keep the walk of the longest: its prefixes
        // are contiguous too.
        let is_cached = self.entries.get(&key).is_some_and(|cached| {
            cached.as_id == as_id
                && cached.gpu_addr == gpu_addr
                && (cached.size == size || (cached.segments.len() == 1 && size < cached.size))
        });
        if !is_cached {
            let entry = Self::walk(memory, as_id, gpu_addr, size);
            self.entries.insert(key, entry);
        }
        &self.entries[&key].segments
    }

    fn walk(memory: &dyn EngineState, as_id: usize, gpu_addr: GPUVAddr, size: u32) -> Entry {
        let mut segments = VirtualSegments::new();
        let mut expected = gpu_addr;
        // Joined where device memory goes on, so a hole shows as a sum that is too small: the
        // pieces after it are looked up at the wrong address and do not match.
        for (range_addr, range_size) in
            gpu_memory::get_submapped_device_range(memory, gpu_addr, u64::from(size))
        {
            let is_there = gpu_memory::gpu_to_cpu_address(memory, expected) == Some(range_addr);
            if !is_there || range_size == 0 || range_addr == 0 || range_size > u32::MAX as usize {
                break;
            }
            segments.push(VirtualSegment {
                gpu_addr: expected,
                device_addr: range_addr,
                size: range_size as u32,
            });
            expected += range_size as u64;
        }
        if expected != gpu_addr + u64::from(size) {
            segments.clear();
        }
        Entry { segments, as_id, gpu_addr, size }
    }

    pub fn unmap(&self, as_id: usize, gpu_addr: GPUVAddr, size: u64) {
        if size == 0 {
            return;
        }
        {
            let mut deferred = self.deferred.lock().unwrap_or_else(PoisonError::into_inner);
            match deferred.unmaps.last_mut() {
                Some(last) if last.as_id == as_id && last.gpu_addr + last.size == gpu_addr => {
                    last.size += size;
                }
                _ if deferred.unmaps.len() >= Self::MAX_DEFERRED => {
                    deferred.unmaps.clear();
                    deferred.overflow = true;
                }
                _ => deferred.unmaps.push(DeferredUnmap { as_id, gpu_addr, size }),
            }
        }
        self.has_deferred.store(true, Ordering::Release);
    }

    const fn make_key(as_id: usize, gpu_addr: GPUVAddr) -> u64 {
        ((as_id as u64) << 48) ^ gpu_addr
    }

    fn apply_deferred(&mut self) {
        let pending = {
            let mut deferred = self.deferred.lock().unwrap_or_else(PoisonError::into_inner);
            self.has_deferred.store(false, Ordering::Release);
            std::mem::take(&mut *deferred)
        };
        if pending.overflow {
            self.entries.clear();
            return;
        }
        if pending.unmaps.is_empty() || self.entries.is_empty() {
            return;
        }
        self.entries.retain(|_, entry| {
            let entry_end = entry.gpu_addr + u64::from(entry.size);
            !pending.unmaps.iter().any(|unmap| {
                unmap.as_id == entry.as_id
                    && entry.gpu_addr < unmap.gpu_addr + unmap.size
                    && unmap.gpu_addr < entry_end
            })
        });
    }
}
