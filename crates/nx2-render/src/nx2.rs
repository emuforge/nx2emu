//! `video_core/nx2.h` (upstream reference), what the texture cache asks of the sparse regions (nx2.h:300-503).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! The regions are in nx2-gpu, where the services fill them. C++ has them once for the process, and here they are of a
//! console: `TextureCacheRuntime::sparse_regions`.

pub use nx2_gpu::sparse_regions::{SPARSE_TILE_SIZE as NX2_SPARSE_TILE_SIZE, SparseRegions};

/// The parts of [gpu_address, +size), which lies in one sparse region, that can hold data, as (offset from gpu_address, size).
#[must_use]
pub fn nx2_sparse_data_ranges(
    regions: &SparseRegions,
    gpu_address: u64,
    size: u64,
) -> Vec<(u64, u64)> {
    regions.sparse_data_ranges(gpu_address, size)
}

/// True when [gpu_address, +size) lies in one sparse region.
#[must_use]
pub fn nx2_in_sparse_region(regions: &SparseRegions, gpu_address: u64, size: u64) -> bool {
    regions.in_sparse_region(gpu_address, size)
}

/// The GPU renders into [gpu_address, +size): its blocks count as written.
pub fn nx2_sparse_mark_written(regions: &SparseRegions, gpu_address: u64, size: u64) {
    regions.sparse_mark_written(gpu_address, size);
}

/// True when [gpu_address, +size) lies in one sparse region and none of it has been written.
#[must_use]
pub fn nx2_sparse_unwritten(regions: &SparseRegions, gpu_address: u64, size: u64) -> bool {
    regions.sparse_unwritten(gpu_address, size)
}
