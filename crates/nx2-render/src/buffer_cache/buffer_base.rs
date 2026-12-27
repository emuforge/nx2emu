//! `video_core/buffer_cache/buffer_base` (.h) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

type DAddr = u64;
type VAddr = u64;

const PICKED: u32 = 1 << 0;
const CACHED_WRITES: u32 = 1 << 1;
const PREEMTIVE_DOWNLOAD: u32 = 1 << 2;

/// Tag for creating null buffers with no storage or size
#[derive(Clone, Copy, Debug, Default)]
pub struct NullBufferParams;

/// Range tracking buffer container.
///
/// It keeps track of the modified CPU and GPU ranges on a CPU page granularity, notifying the given
/// rasterizer about state changes in the tracking behavior of the buffer.
///
/// The buffer size and address is forcefully aligned to CPU page boundaries.
#[derive(Debug)]
pub struct BufferBase {
    pub cpu_addr_cached: DAddr,
    cpu_addr: VAddr,
    flags: u32,
    stream_score: i32,
    lru_id: usize,
    size_bytes: usize,
    write_tick: u64,
    lru_tick: u64,
    creation_id: u64,
}

impl BufferBase {
    pub const BASE_PAGE_BITS: u64 = 16;
    pub const BASE_PAGE_SIZE: u64 = 1 << Self::BASE_PAGE_BITS;

    #[must_use]
    pub fn new(cpu_addr: VAddr, size_bytes: u64) -> Self {
        Self {
            cpu_addr_cached: cpu_addr,
            cpu_addr,
            size_bytes: size_bytes as usize,
            ..Self::new_null(NullBufferParams)
        }
    }

    #[must_use]
    pub fn new_null(_: NullBufferParams) -> Self {
        Self {
            cpu_addr_cached: 0,
            cpu_addr: 0,
            flags: 0,
            stream_score: 0,
            lru_id: usize::MAX,
            size_bytes: 0,
            write_tick: 0,
            lru_tick: !0,
            creation_id: 0,
        }
    }

    /// Mark buffer as picked
    pub fn pick(&mut self) {
        self.flags |= PICKED;
    }

    pub fn mark_preemtive_download(&mut self) {
        self.flags |= PREEMTIVE_DOWNLOAD;
    }

    /// Unmark buffer as picked
    pub fn unpick(&mut self) {
        self.flags &= !PICKED;
    }

    /// Increases the likeliness of this being a stream buffer
    pub fn increase_stream_score(&mut self, score: i32) {
        self.stream_score += score;
    }

    /// Returns the likeliness of this being a stream buffer
    #[must_use]
    pub fn stream_score(&self) -> i32 {
        self.stream_score
    }

    /// Returns true when vaddr -> vaddr+size is fully contained in the buffer
    #[must_use]
    pub fn is_in_bounds(&self, addr: VAddr, size: u64) -> bool {
        addr >= self.cpu_addr && addr + size <= self.cpu_addr + self.size_bytes as u64
    }

    /// Returns true if the buffer has been marked as picked
    #[must_use]
    pub fn is_picked(&self) -> bool {
        self.flags & PICKED != 0
    }

    /// Returns true when the buffer has pending cached writes
    #[must_use]
    pub fn has_cached_writes(&self) -> bool {
        self.flags & CACHED_WRITES != 0
    }

    #[must_use]
    pub fn is_preemtive_download(&self) -> bool {
        self.flags & PREEMTIVE_DOWNLOAD != 0
    }

    /// Returns the base CPU address of the buffer
    #[must_use]
    pub fn cpu_addr(&self) -> VAddr {
        self.cpu_addr
    }

    /// Returns the offset relative to the given CPU address. `is_in_bounds` is true for it.
    #[must_use]
    pub fn offset(&self, other_cpu_addr: VAddr) -> u32 {
        other_cpu_addr.wrapping_sub(self.cpu_addr) as u32
    }

    #[must_use]
    pub fn get_lru_id(&self) -> usize {
        self.lru_id
    }

    pub fn set_lru_id(&mut self, lru_id: usize) {
        self.lru_id = lru_id;
    }

    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.size_bytes
    }

    #[must_use]
    pub fn get_write_tick(&self) -> u64 {
        self.write_tick
    }

    pub fn set_write_tick(&mut self, write_tick: u64) {
        self.write_tick = write_tick;
    }

    #[must_use]
    pub fn get_lru_tick(&self) -> u64 {
        self.lru_tick
    }

    pub fn set_lru_tick(&mut self, lru_tick: u64) {
        self.lru_tick = lru_tick;
    }

    #[must_use]
    pub fn get_creation_id(&self) -> u64 {
        self.creation_id
    }

    pub fn set_creation_id(&mut self, id: u64) {
        self.creation_id = id;
    }
}
