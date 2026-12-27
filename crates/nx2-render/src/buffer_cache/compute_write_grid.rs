//! `video_core/buffer_cache/compute_write_grid` (.h) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::cache_types::GPUVAddr;
use crate::kepler_compute::{KeplerCompute, LaunchParams};

/// What the buffer cache reads of the compute engine for the dispatch being made. The C++ asks the
/// engine it keeps a pointer to; the rasterizer sets it here before each dispatch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputeLaunch {
    pub launch_description: LaunchParams,
    pub indirect_compute: Option<GPUVAddr>,
    pub indirect_list_slot: Option<u32>,
}

impl From<&KeplerCompute> for ComputeLaunch {
    fn from(engine: &KeplerCompute) -> Self {
        Self {
            launch_description: engine.launch_description,
            indirect_compute: engine.get_indirect_compute_address(),
            indirect_list_slot: engine.get_indirect_list_slot(),
        }
    }
}

/// The group counts of the dispatch being made, if the CPU knows them. An indirect dispatch's come
/// from GPU memory, and a list slot's QMD grid holds placeholders, so the write bounds that depend
/// on the grid are unknown for both.
#[must_use]
pub fn compute_write_grid(engine: &ComputeLaunch) -> Option<[u32; 3]> {
    if engine.indirect_compute.is_some() || engine.indirect_list_slot.is_some() {
        return None;
    }
    let qmd = &engine.launch_description;
    Some([qmd.grid_dim_x(), qmd.grid_dim_y(), qmd.grid_dim_z()])
}
