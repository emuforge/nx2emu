//! `video_core/nx2_async_readback` (.h) and `video_core/rasterizer_download_area` (.h) (upstream reference).
//!
//! The per-second totals of NX2EMU_GPU_PROFILE and the checks of NX2EMU_READ_CHECK and
//! NX2EMU_DMA_READ_VERIFY are not here.
//!
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

use crate::cache_types::{DAddr, VAddr};

/// Who wrote a read download to guest memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Landing {
    /// The guest thread whose read waited for it
    Reader,
    /// A write to guest memory from the GPU's side over its bytes
    GpuSideWrite,
    /// Whichever thread found the host GPU had run it, before a read waited
    Completed,
}

thread_local! {
    /// Set on a guest thread while a read writes its downloads to guest memory.
    pub static T_READING: Cell<bool> = const { Cell::new(false) };
    /// Set on the fence thread while it writes a released fence's downloads with a cache lock held.
    /// Reads before that fence are done.
    pub static T_FINISHED_READS_ONLY: Cell<bool> = const { Cell::new(false) };
    /// Set on the render thread of the split, which resolves its read downloads in order.
    pub static T_PLAYS_READ_DOWNLOADS: Cell<bool> = const { Cell::new(false) };
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RasterizerDownloadArea {
    pub start_address: VAddr,
    pub end_address: VAddr,
    pub preemtive: bool,
    /// What guest memory lacks there is on its way for an earlier read: nothing to flush, only to
    /// wait for (`finish_read`).
    pub in_flight: bool,
}

/// Downloads for guest CPU reads that are submitted but not yet written to guest memory. While
/// there are any, a write to guest memory from the GPU's side first finishes those it overlaps.
pub static G_READ_DOWNLOADS: AtomicU32 = AtomicU32::new(0);

/// What [`DownloadLanding`] publishes.
struct DownloadLandingState {
    /// Odd while a landing is published.
    sequence: AtomicU64,
    begin: AtomicU64,
    end: AtomicU64,
    waits: AtomicU64,
}

impl DownloadLandingState {
    const fn new() -> Self {
        Self {
            sequence: AtomicU64::new(0),
            begin: AtomicU64::new(0),
            end: AtomicU64::new(0),
            waits: AtomicU64::new(0),
        }
    }
}

static STATES: [DownloadLandingState; 2] =
    [DownloadLandingState::new(), DownloadLandingState::new()];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    BufferCache,
    TextureCache,
}

/// A cache writing downloaded GPU bytes to guest memory [begin, end). A guest core collects a
/// write and stores its bytes right after, without the cache's lock: a write collected in the
/// landing's range stores its bytes once the landing has ended (`wait_for`).
///
/// Each side fences between its store and its load: either the download finds the write, or the
/// write finds the landing. Each source publishes one landing at a time.
pub struct DownloadLanding {
    state: &'static DownloadLandingState,
}

impl DownloadLanding {
    #[must_use]
    pub fn new(begin: DAddr, end: DAddr, source: Source) -> Self {
        let state = &STATES[source as usize];
        state.begin.store(begin, Ordering::Relaxed);
        state.end.store(end, Ordering::Relaxed);
        state.sequence.fetch_add(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        Self { state }
    }

    /// `Await`: a guest CPU write of [addr, addr + size) was collected; returns once its bytes may
    /// be stored.
    pub fn wait_for(addr: DAddr, size: u64) {
        for source in &STATES {
            let sequence = source.sequence.load(Ordering::SeqCst);
            if sequence & 1 != 0 {
                Self::wait(source, sequence, addr, size);
            }
        }
    }

    /// Writes that waited for a landing so far.
    #[must_use]
    pub fn waits() -> u64 {
        STATES.iter().map(|source| source.waits.load(Ordering::Relaxed)).sum()
    }

    fn wait(source: &DownloadLandingState, sequence: u64, addr: DAddr, size: u64) {
        let begin = source.begin.load(Ordering::Relaxed);
        let end = source.end.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        // Ended (its writes come first, and the landings after it found this write), or it writes
        // elsewhere.
        if source.sequence.load(Ordering::Acquire) != sequence
            || addr >= end
            || addr + size <= begin
        {
            return;
        }
        source.waits.fetch_add(1, Ordering::Relaxed);
        while source.sequence.load(Ordering::Acquire) == sequence {
            std::thread::yield_now();
        }
    }
}

impl Drop for DownloadLanding {
    fn drop(&mut self) {
        self.state.sequence.fetch_add(1, Ordering::Release);
    }
}
