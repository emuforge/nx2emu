//! `video_core/rasterizer_interface.h` of Lichii.
//!
//! There is one rasterizer, so its functions are those of `RasterizerVulkan` itself and not of a trait: what is here are the
//! types of the interface.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use nx2_types::{COUNTER_HZ, Clock};

pub use crate::buffer_cache::nx2_async_readback::RasterizerDownloadArea;
use crate::buffer_cache::nx2_async_readback::G_READ_DOWNLOADS;
use crate::cache_types::DAddr;
use crate::renderer_vulkan::vk_rasterizer::RasterizerVulkan;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadCallbackStage {
    Prepare,
    Build,
    Complete,
    /// The shader precache running before the game starts (programs built / total).
    /// Last, so the values of the others stay as frontends that know only those expect.
    Warm,
}
pub type DiskResourceLoadCallback = Box<dyn FnMut(LoadCallbackStage, usize, usize) + Send>;

/// What a fence runs once the host GPU has passed it (`std::function<void()>`). The C++ functions capture the rasterizer or
/// a cache of it by pointer. These get the rasterizer as an argument.
pub type Operation = Box<dyn FnMut(&mut RasterizerVulkan) + Send>;
/// `FenceManager::OperationList`.
pub type OperationList = Vec<Operation>;

thread_local! {
    /// Set while the query cache signals the fence that writes a fence-flagged report, so the fence
    /// manager makes that fence even when it is empty (FenceManager::SignalFence).
    pub static G_SIGNALING_QUERY_REPORT_FENCE: Cell<bool> = const { Cell::new(false) };
}

/// Switch 2, from the GPU thread's front: where a GPU-written command list's words are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuWrittenList {
    /// Neither: the caller drains, flushes the page and notes it synced
    Unknown,
    /// `out` (within one 4 KiB page) is filled from the copy made after its writer
    Copied,
    /// Guest memory holds the page: no GPU work wrote it since it was flushed
    Synced,
    /// Draws write the page: ask again with `past_sync` once the split's back ran the work
    /// before the last host-level wait (GpuSplit::WaitForSync)
    NeedsSync,
    /// Only with `pending_tick`: the copy is not done yet, `*pending_tick` is the host GPU
    /// tick that completes it. Ask again once IsGpuTickDone(*pending_tick).
    Pending,
}

/// `VideoCore::ReadDownloadsMayCover`. The bitmap of the pages that may hold GPU writes (`Tegra::Nx2MayBeGpuWritten`) is not
/// asked: it only saves a look into the buffer cache.
#[must_use]
pub fn read_downloads_may_cover(_addr: DAddr, _size: u64) -> bool {
    G_READ_DOWNLOADS.load(Ordering::Acquire) != 0
}

/// What the renderer asks of `Tegra::GPU`.
#[derive(Clone)]
pub struct Gpu {
    clock: Arc<dyn Clock>,
}

impl Gpu {
    #[must_use]
    pub fn new(clock: Arc<dyn Clock>) -> Self {
        Self { clock }
    }

    /// `GetTicks`: nanoseconds, as an Ampere GPU counts them.
    #[must_use]
    pub fn get_ticks(&self) -> u64 {
        self.clock.ticks() * (1_000_000_000 / COUNTER_HZ)
    }
}
