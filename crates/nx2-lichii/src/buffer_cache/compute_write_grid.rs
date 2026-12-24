//! `video_core/buffer_cache/compute_write_grid` (.h) of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::cache_types::GPUVAddr;

/// `LaunchParams::ConstBufferConfig`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConstBufferConfig {
    pub address: GPUVAddr,
    pub size: u32,
}

/// What the buffer cache reads of the compute engine for the dispatch being made. The C++ asks the
/// engine it keeps a pointer to; the rasterizer sets it here before each dispatch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputeLaunch {
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub const_buffer_enable_mask: u32,
    pub const_buffer_config: [ConstBufferConfig; 8],
    pub indirect_compute: Option<GPUVAddr>,
    pub indirect_list_slot: Option<u32>,
}

/// The group counts of the dispatch being made, if the CPU knows them. An indirect dispatch's come
/// from GPU memory, and a list slot's QMD grid holds placeholders, so the write bounds that depend
/// on the grid are unknown for both.
#[must_use]
pub fn compute_write_grid(engine: &ComputeLaunch) -> Option<[u32; 3]> {
    if engine.indirect_compute.is_some() || engine.indirect_list_slot.is_some() {
        return None;
    }
    Some(engine.grid_dim)
}
