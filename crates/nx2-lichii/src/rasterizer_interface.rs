//! `video_core/rasterizer_interface.h` of Lichii.
//!
//! There is one rasterizer, so its functions are those of `RasterizerVulkan` itself and not of a trait: what is here are the
//! types of the interface.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use std::cell::Cell;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nx2_gpu::nx2::Semaphores;
use nx2_types::{COUNTER_HZ, Clock};

use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::buffer_cache::nx2_async_readback::G_READ_DOWNLOADS;
pub use crate::buffer_cache::nx2_async_readback::RasterizerDownloadArea;
use crate::cache_types::{DAddr, DEVICE_PAGESIZE};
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

/// The guest CPU's writes to pages that a cache holds (`GPUDirtyMemoryManager` and `GPU::applying_writes`).
#[derive(Default)]
struct CpuWrites {
    /// Taken from the memory's tracker, and not shown to `RasterizerVulkan::on_cpu_write` yet.
    written: Vec<(DAddr, u64)>,
    /// Collected: into GPU-written pages, to be applied at the next `invalidate_gpu_cache`.
    pending: Vec<(DAddr, u64)>,
    /// Gathered, and being applied to the caches.
    applying: Vec<(DAddr, u64)>,
}

impl CpuWrites {
    fn take(&mut self, device_memory: &MaxwellDeviceMemoryManager) {
        device_memory.take_all_written(|page| self.written.push((page, DEVICE_PAGESIZE)));
    }
}

/// What the renderer asks of `Tegra::GPU`.
///
/// The guest's writes do not call the renderer when they trap: the tracker notes their pages, and
/// `RasterizerVulkan::note_cpu_writes` takes them before the next command.
#[derive(Clone)]
pub struct Gpu {
    clock: Arc<dyn Clock>,
    writes: Arc<Mutex<CpuWrites>>,
    /// `Nx2MirrorShadow` and `Nx2SemaphoreWaiters`: the front's, which gives them with `set_semaphores`.
    semaphores: Arc<Mutex<Arc<Semaphores>>>,
}

impl Gpu {
    #[must_use]
    pub fn new(clock: Arc<dyn Clock>) -> Self {
        Self { clock, writes: Arc::default(), semaphores: Arc::default() }
    }

    /// `GetTicks`: nanoseconds, as an Ampere GPU counts them.
    #[must_use]
    pub fn get_ticks(&self) -> u64 {
        self.clock.ticks() * (1_000_000_000 / COUNTER_HZ)
    }

    pub fn set_semaphores(&self, semaphores: Arc<Semaphores>) {
        *self.semaphores.lock().unwrap_or_else(PoisonError::into_inner) = semaphores;
    }

    #[must_use]
    pub fn semaphores(&self) -> Arc<Semaphores> {
        self.semaphores.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn writes(&self) -> MutexGuard<'_, CpuWrites> {
        self.writes.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The next page the guest wrote that `on_cpu_write` has not seen. It stays visible to `for_each_pending_cpu_write`
    /// until `noted_written`.
    #[must_use]
    pub fn next_written(&self, device_memory: &MaxwellDeviceMemoryManager) -> Option<(DAddr, u64)> {
        let mut writes = self.writes();
        if writes.written.is_empty() {
            writes.take(device_memory);
        }
        writes.written.last().copied()
    }

    /// `on_cpu_write` saw the write that `next_written` gave: a write into GPU-written memory is collected.
    pub fn noted_written(&self, range: (DAddr, u64), collect: bool) {
        let mut writes = self.writes();
        writes.written.retain(|written| *written != range);
        if collect {
            writes.pending.push(range);
        }
    }

    /// `GPUDirtyMemoryManager::Gather`: the collected writes. They stay pending until `applied`.
    #[must_use]
    pub fn gather(&self) -> Vec<(DAddr, u64)> {
        let mut writes = self.writes();
        let gathered = std::mem::take(&mut writes.pending);
        writes.applying.extend_from_slice(&gathered);
        gathered
    }

    pub fn applied(&self, gathered: &[(DAddr, u64)]) {
        self.writes().applying.retain(|range| !gathered.contains(range));
    }

    /// `ForEachPendingCpuWrite`
    pub fn for_each_pending_cpu_write(
        &self,
        device_memory: &MaxwellDeviceMemoryManager,
        callback: &mut dyn FnMut(DAddr, usize),
    ) {
        let mut writes = self.writes();
        writes.take(device_memory);
        for &(address, size) in writes.written.iter().chain(&writes.pending).chain(&writes.applying)
        {
            callback(address, size as usize);
        }
    }

    /// `HasPendingCPUWrites`
    #[must_use]
    pub fn has_pending_cpu_writes(
        &self,
        device_memory: &MaxwellDeviceMemoryManager,
        addr: DAddr,
        size: u64,
    ) -> bool {
        let mut found = false;
        self.for_each_pending_cpu_write(device_memory, &mut |address, bytes| {
            found |= address < addr + size && addr < address + bytes as u64;
        });
        found
    }
}
