//! `video_core/nx2_fast_draw` (.h,.cpp) (upstream reference), which is in nx2-gpu, as the engines end the reuse of draws.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

pub use nx2_gpu::nx2_fast_draw::*;

use crate::cache_types::{DAddr, GPUVAddr};
use crate::memory_manager::MemoryManager;

impl SpansMemory for MemoryManager {
    fn mappings(&self) -> (usize, u64) {
        (self.get_id(), self.map_serial())
    }

    fn get_submapped_device_range(&self, address: GPUVAddr, size: usize) -> Vec<(DAddr, usize)> {
        Self::get_submapped_device_range(self, address, size)
    }
}
