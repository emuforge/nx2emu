//! `video_core/fence_manager` (.h) of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! The class template is written once, for the Vulkan rasterizer. The C++ class has references to the rasterizer and its
//! caches, and is a field of the rasterizer: here the functions that reach them take the rasterizer in place of `self`.
//!
//! In C++ a thread of the manager (`ReleaseThreadFunc`, fence_manager.h:502 to 620) waits for the host GPU and runs what a
//! fence delayed. It works on the caches, which only the owner of the rasterizer can reach here. So `release_batch` does the
//! same work in the same order on the thread that has the rasterizer: whenever it signals, kicks or waits. Where C++ asks
//! whether that thread sleeps, this asks whether fences are left. **Nobody runs a delayed operation while that thread does
//! nothing.** Before it sleeps it has to call [`FenceManager::wait_pending_fences`] while
//! [`FenceManager::has_pending_fences`]: a guest that waits for a syncpoint hangs otherwise.
//!
//! Left out: the split's `skip_buffer_half`, `FencedHold` and `HoldUncommitted`; `SetFenceThreadSleepHookForTest`,
//! `StopFenceThread` and the thread itself; `TryReleasePendingFences` and `ShouldWait` (fence_manager.h:472 to 500 and 622 to
//! 626), which only a renderer without that thread has; and `SignalSyncPoint` (fence_manager.h:222 to 233), whose
//! syncpoints are the front end's: its check of the number belongs there.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::buffer_cache::nx2_async_readback::T_FINISHED_READS_ONLY;
use crate::buffer_cache::nx2_fast_draw::{self, Reason};
use crate::delayed_destruction_ring::DelayedDestructionRing;
use crate::rasterizer_interface::{G_SIGNALING_QUERY_REPORT_FENCE, Operation, OperationList};
use crate::renderer_vulkan::vk_fence_manager::Fence;
use crate::renderer_vulkan::vk_master_semaphore::{MasterSemaphore, nx2_profile};
use crate::renderer_vulkan::vk_query_cache::QueryContext;
use crate::renderer_vulkan::vk_rasterizer::RasterizerVulkan;
use crate::renderer_vulkan::{vk_buffer_cache, vk_texture_cache};
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_wrapper::log_info;

pub struct FenceBase {
    is_stubbed: bool,
}

impl FenceBase {
    #[must_use]
    pub const fn new(is_stubbed: bool) -> Self {
        Self { is_stubbed }
    }

    #[must_use]
    pub const fn is_stubbed(&self) -> bool {
        self.is_stubbed
    }
}

/// `Settings::GpuFenceBehavior`
#[expect(dead_code, reason = "the settings that are not the default")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum GpuFenceBehavior {
    Default,
    Immediate,
    Balanced,
    Accurate,
}
/// `settings.h:631`
const GPU_FENCE_BEHAVIOR: GpuFenceBehavior = GpuFenceBehavior::Default;
/// `Settings::IsGPULevelHigh()`: follows `Settings::gpu_accuracy` (default `High`) with
/// `EDEN_NX2_GPU_LEVEL_HIGH=0|1` as an optional override.
#[inline]
pub(crate) fn is_gpu_level_high() -> bool {
    crate::common::settings::is_gpu_level_high()
}

/// Whether a fence runs its operation only once the host GPU has passed it.
///
/// A fence that writes a fence-flagged query report is never skipped as empty: a skipped
/// fence runs its operation at once, before the host GPU has run the work the report
/// follows, and Ocarina of Time then reads a wrong report (white flashes on leaves and walls
/// at low GPU accuracy).
pub(crate) fn delay_by_setting() -> bool {
    G_SIGNALING_QUERY_REPORT_FENCE.get()
        || match GPU_FENCE_BEHAVIOR {
            GpuFenceBehavior::Default => is_gpu_level_high(),
            GpuFenceBehavior::Balanced | GpuFenceBehavior::Accurate => true,
            GpuFenceBehavior::Immediate => false,
        }
}

/// A function of the buffer cache with its runtime and what that reaches
macro_rules! buffers {
    ($rasterizer:expr, $function:ident()) => {
        $rasterizer.buffer_cache.$function(&mut vk_buffer_cache::Runtime {
            this: &mut $rasterizer.buffer_cache_runtime,
            memory_allocator: &$rasterizer.memory_allocator,
            scheduler: Some(&mut $rasterizer.scheduler),
            state_tracker: Some(&mut $rasterizer.state_tracker),
            staging_pool: Some(&mut $rasterizer.staging_pool),
            guest_descriptor_queue: &mut $rasterizer.guest_descriptor_queue,
            compute_pass_descriptor_queue: Some(&mut $rasterizer.compute_pass_descriptor_queue),
            descriptor_pool: Some(&mut $rasterizer.descriptor_pool),
        })
    };
}

/// A function of the texture cache with its runtime and what that reaches
macro_rules! textures {
    ($rasterizer:expr, $function:ident()) => {
        $rasterizer.texture_cache.$function(&mut vk_texture_cache::Runtime {
            this: &mut $rasterizer.texture_cache_runtime,
            scheduler: &mut $rasterizer.scheduler,
            state_tracker: &mut $rasterizer.state_tracker,
            memory_allocator: &$rasterizer.memory_allocator,
            staging_pool: &mut $rasterizer.staging_pool,
            blit_image: &mut $rasterizer.blit_image,
            render_pass_cache: &mut $rasterizer.render_pass_cache,
            descriptor_pool: &mut $rasterizer.descriptor_pool,
            compute_pass_descriptor_queue: &mut $rasterizer.compute_pass_descriptor_queue,
            // Committing and popping downloads writes guest memory and never reads it.
            flush: None,
        })
    };
}

/// A function of the query cache with its runtime and what that reaches
macro_rules! queries {
    ($rasterizer:expr, $function:ident()) => {{
        let skip_buf = $rasterizer.fence_manager.skip_buffer_half;
        $rasterizer.query_cache.$function(
            &mut $rasterizer.query_cache_runtime,
            &mut QueryContext {
                device_memory: &$rasterizer.device_memory,
                buffer_cache: (!skip_buf).then_some(&mut $rasterizer.buffer_cache),
                buffer_cache_runtime: (!skip_buf).then_some(&mut $rasterizer.buffer_cache_runtime),
                device: &$rasterizer.device,
                memory_allocator: &$rasterizer.memory_allocator,
                state_tracker: &mut $rasterizer.state_tracker,
                scheduler: &mut $rasterizer.scheduler,
                staging_pool: &mut $rasterizer.staging_pool,
                guest_descriptor_queue: &mut $rasterizer.guest_descriptor_queue,
                compute_pass_descriptor_queue: &mut $rasterizer.compute_pass_descriptor_queue,
                descriptor_pool: &mut $rasterizer.descriptor_pool,
                gpu: &$rasterizer.gpu,
                maxwell3d: None,
                uncommitted_operations: &mut $rasterizer.fence_manager.uncommitted_operations,
            },
        )
    }};
}

const TEXTURE_FLUSHES: u8 = 1;
const BUFFER_FLUSHES: u8 = 2;
const MAX_SPARE_OPERATION_LISTS: usize = 32;

#[derive(Clone, Copy, Default)]
struct CacheFlushes {
    /// Downloads to wait for: the fence must reach the host GPU
    should_flush: bool,
    /// TEXTURE_FLUSHES, BUFFER_FLUSHES: the caches that committed downloads
    committed: u8,
}

struct Released {
    fence: Fence,
    operations: OperationList,
    flushes: u8,
}

/// `FenceManager::NoteFenceDecision`'s statics
struct FenceDecisions {
    counts: [u64; 6],
    since: Instant,
}

struct FenceWatcherState {
    pending_ticks: VecDeque<u64>,
    watched_tick: u64,
    generation: u64,
    stop: bool,
}

pub(crate) struct FenceWatcher {
    state: Mutex<FenceWatcherState>,
    cv: Condvar,
    watched_hint: AtomicU64,
}

impl FenceWatcher {
    fn new() -> Self {
        Self {
            state: Mutex::new(FenceWatcherState {
                pending_ticks: VecDeque::new(),
                watched_tick: u64::MAX,
                generation: 0,
                stop: false,
            }),
            cv: Condvar::new(),
            watched_hint: AtomicU64::new(u64::MAX),
        }
    }

    fn push(&self, tick: u64) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.pending_ticks.push_back(tick);
        self.cv.notify_one();
    }

    /// Registers a host GPU timeline tick that the front thread is waiting on so
    /// `GPUFencingThread` waits on the Vulkan timeline semaphore and wakes the front via
    /// `MasterSemaphore::refresh` -> `Semaphores::on_gpu_tick` the instant the GPU finishes it.
    #[inline]
    pub(crate) fn watch_tick(&self, tick: u64) {
        if self.watched_hint.load(Ordering::Relaxed) <= tick {
            return;
        }
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if tick < guard.watched_tick {
            guard.watched_tick = tick;
            self.watched_hint.store(tick, Ordering::Release);
            self.cv.notify_one();
        }
    }

    fn clear_completed_watch(&self, known_gpu_tick: u64) {
        if self.watched_hint.load(Ordering::Relaxed) > known_gpu_tick {
            return;
        }
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.watched_tick <= known_gpu_tick {
            guard.watched_tick = u64::MAX;
            self.watched_hint.store(u64::MAX, Ordering::Release);
        }
    }

    fn pop_n(&self, count: usize) {
        if count == 0 {
            return;
        }
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        for _ in 0..count {
            if guard.pending_ticks.pop_front().is_none() {
                break;
            }
        }
        guard.generation = guard.generation.wrapping_add(1);
        self.cv.notify_all();
    }
}

#[derive(Default)]
struct FencedTrackState {
    /// Split-ring entry start positions for posted fence/query/sync packets in `render_follower`
    /// not yet played by `"GPURender"`.
    posted: VecDeque<u64>,
    /// Earliest split-ring position among operations currently sitting in `uncommitted_operations`.
    uncommitted_min: Option<u64>,
    /// Earliest split-ring position for each queued fence in `fences` (strict FIFO order).
    pending: VecDeque<Option<u64>>,
}

/// Per-fence split-ring landing tracker (`FencedHold` in Lichii `gpu_split.cpp:888-960`):
/// advances `oldest` as each individual fence retires instead of waiting for the entire pipeline
/// to drain to zero fences in flight.
pub(crate) struct FencedTrack {
    state: Mutex<FencedTrackState>,
    back_entry_pos: Arc<AtomicU64>,
    oldest: Arc<AtomicU64>,
}

impl FencedTrack {
    fn new() -> Self {
        Self {
            state: Mutex::new(FencedTrackState::default()),
            back_entry_pos: Arc::new(AtomicU64::new(0)),
            oldest: Arc::new(AtomicU64::new(u64::MAX)),
        }
    }

    #[must_use]
    pub(crate) fn back_entry_pos_flag(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.back_entry_pos)
    }

    #[must_use]
    pub(crate) fn oldest_flag(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.oldest)
    }

    fn update_oldest(&self, state: &FencedTrackState) -> bool {
        let next = [
            state.posted.front().copied(),
            state.uncommitted_min,
            state.pending.iter().flatten().copied().min(),
        ]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(u64::MAX);
        let prev = self.oldest.swap(next, Ordering::Release);
        next > prev
    }

    /// `GPUBack`: records the current split entry start position before posting a fence, sync op,
    /// or query report onto `"GPURender"`.
    pub(crate) fn push_posted(&self) {
        let tag = self.back_entry_pos.load(Ordering::Relaxed);
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.posted.push_back(tag);
        let _ = self.update_oldest(&state);
    }

    /// `"GPURender"`: atomically transfers a played posted `SyncOperation` or non-fence
    /// `QueryReport` from `posted` into `uncommitted_min`.
    pub(crate) fn pop_posted_to_uncommitted(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(tag) = state.posted.pop_front() {
            state.uncommitted_min = Some(state.uncommitted_min.map_or(tag, |cur| cur.min(tag)));
            let _ = self.update_oldest(&state);
        }
    }

    /// `GPUBack`: tags a lent `sync_operation` with the current split entry start position.
    pub(crate) fn note_uncommitted(&self) {
        let tag = self.back_entry_pos.load(Ordering::Relaxed);
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.uncommitted_min = Some(state.uncommitted_min.map_or(tag, |cur| cur.min(tag)));
        let _ = self.update_oldest(&state);
    }

    /// Pops one posted fence tag that ran immediately (e.g. skipped empty fence).
    pub(crate) fn pop_posted(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = state.posted.pop_front();
        self.update_oldest(&state)
    }

    /// Marks an inline fence (and all previously uncommitted operations) as landed.
    pub(crate) fn complete_inline(&self, from_posted: bool) -> bool {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if from_posted {
            let _ = state.posted.pop_front();
        }
        state.uncommitted_min = None;
        self.update_oldest(&state)
    }

    /// Marks all uncommitted operations run inline by `run_inline` as landed.
    pub(crate) fn clear_uncommitted(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.uncommitted_min = None;
        self.update_oldest(&state)
    }

    /// Commits a queued fence into `pending`, folding in `uncommitted_min` and either the posted
    /// tag (`from_posted`) or the current `GPUBack` entry position (`tag_from_back`).
    pub(crate) fn push_pending(&self, from_posted: bool, tag_from_back: bool) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let own = if from_posted {
            state.posted.pop_front()
        } else if tag_from_back {
            Some(self.back_entry_pos.load(Ordering::Relaxed))
        } else {
            None
        };
        let combined = match (state.uncommitted_min.take(), own) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        state.pending.push_back(combined);
        let _ = self.update_oldest(&state);
    }

    /// Retires `count` completed fences from the front of `pending` after their callbacks have run.
    pub(crate) fn pop_pending(&self, count: usize) -> bool {
        if count == 0 {
            return false;
        }
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        for _ in 0..count {
            if state.pending.pop_front().is_none() {
                break;
            }
        }
        self.update_oldest(&state)
    }

    /// Drops any stranded posted tags during follower teardown.
    pub(crate) fn clear_posted(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.posted.clear();
        let _ = self.update_oldest(&state);
    }
}

pub struct FenceManager {
    fences: VecDeque<Fence>,
    pub uncommitted_operations: OperationList,
    pending_operations: VecDeque<OperationList>,
    /// Lists that ran, kept with their capacity for the next fences (a list grew
    /// from 64 operations at most fences: ~30 a fence at Ocarina of Time's water, in bursts).
    spare_operations: Vec<OperationList>,
    /// Per fence: the caches that committed downloads
    pending_flushes: VecDeque<u8>,
    /// Empty fences skipped since the last one made
    skipped_fences: u32,
    decisions: Option<FenceDecisions>,
    delayed_destruction_ring: DelayedDestructionRing<Fence, 8>,
    watcher: Arc<FenceWatcher>,
    release_thread: Option<JoinHandle<()>>,
    /// Set by `GPURender` while playing a posted fence (`vk_rasterizer.cpp:2092`): `GPUBack`
    /// already verified no buffer downloads are uncommitted or queued, so `GPURender` never
    /// touches `BufferCache`.
    pub(crate) skip_buffer_half: bool,
    /// Lock-free count of fences currently in `fences` (read from `GPUBack` without draining).
    pending_count: Arc<AtomicUsize>,
    /// Lock-free count of fences in `fences` carrying `BUFFER_FLUSHES` (read from `GPUBack` and
    /// `GPUFencingThread` to decide whether fence work can run on `GPURender`).
    pending_buffer_flushes: Arc<AtomicUsize>,
    /// Lock-free count of operations queued in `uncommitted_operations`.
    uncommitted_count: Arc<AtomicUsize>,
    /// Per-fence split-ring landing tracker (`FencedHold`).
    fenced_track: FencedTrack,
}

impl FenceManager {
    #[must_use]
    pub fn new(_device: &Arc<Device>) -> Self {
        Self {
            fences: VecDeque::new(),
            uncommitted_operations: OperationList::new(),
            pending_operations: VecDeque::new(),
            spare_operations: Vec::new(),
            pending_flushes: VecDeque::new(),
            skipped_fences: 0,
            decisions: None,
            delayed_destruction_ring: DelayedDestructionRing::default(),
            watcher: Arc::new(FenceWatcher::new()),
            release_thread: None,
            skip_buffer_half: false,
            pending_count: Arc::new(AtomicUsize::new(0)),
            pending_buffer_flushes: Arc::new(AtomicUsize::new(0)),
            uncommitted_count: Arc::new(AtomicUsize::new(0)),
            fenced_track: FencedTrack::new(),
        }
    }

    /// Shared per-fence split-ring tracker.
    #[must_use]
    pub(crate) const fn fenced_track(&self) -> &FencedTrack {
        &self.fenced_track
    }

    /// Shared handle to `FenceWatcher` so front-thread tick waits wake immediately on GPU completion.
    #[must_use]
    pub(crate) fn watcher(&self) -> Arc<FenceWatcher> {
        Arc::clone(&self.watcher)
    }

    /// Starts the dedicated `GPUFencingThread` (`ReleaseThreadFunc`, `fence_manager.h:502-620`)
    /// that waits on the host GPU timeline semaphore and runs `wake_release` to drain completed
    /// fences even while the main GPU thread is idle (preventing guest syncpoint hangs).
    pub fn start_release_thread(
        &mut self,
        master: Arc<MasterSemaphore>,
        wake_release: Arc<dyn Fn() + Send + Sync>,
    ) {
        if self.release_thread.is_some() {
            return;
        }
        let watcher = Arc::clone(&self.watcher);
        let handle = std::thread::Builder::new()
            .name("GPUFencingThread".to_owned())
            .spawn(move || {
                nx2_types::affinity::pin_cpu_core(0);
                loop {
                    let (fence_tick, watched_tick, generation) = {
                        let mut guard =
                            watcher.state.lock().unwrap_or_else(PoisonError::into_inner);
                        while !guard.stop
                            && guard.pending_ticks.is_empty()
                            && guard.watched_tick == u64::MAX
                        {
                            guard = watcher.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
                        }
                        if guard.stop {
                            return;
                        }
                        (guard.pending_ticks.front().copied(), guard.watched_tick, guard.generation)
                    };
                    if watched_tick != u64::MAX
                        && fence_tick.is_none_or(|f| f != 0 && watched_tick < f)
                    {
                        if master.is_free(watched_tick) {
                            watcher.clear_completed_watch(master.known_gpu_tick());
                            continue;
                        }
                        if watched_tick >= master.current_tick() {
                            // Front already requested a render flush; wait briefly for GPURender
                            // to submit `watched_tick` before blocking on `vkWaitSemaphores`.
                            let mut spins = 0u32;
                            while watched_tick >= master.current_tick() && spins < 20 {
                                let guard =
                                    watcher.state.lock().unwrap_or_else(PoisonError::into_inner);
                                if guard.stop {
                                    return;
                                }
                                let (guard, _) = watcher
                                    .cv
                                    .wait_timeout(guard, Duration::from_micros(50))
                                    .unwrap_or_else(PoisonError::into_inner);
                                if guard.stop {
                                    return;
                                }
                                spins += 1;
                            }
                            if watched_tick >= master.current_tick() {
                                let mut guard =
                                    watcher.state.lock().unwrap_or_else(PoisonError::into_inner);
                                if guard.watched_tick == watched_tick {
                                    guard.watched_tick = u64::MAX;
                                    watcher.watched_hint.store(u64::MAX, Ordering::Release);
                                }
                                continue;
                            }
                        }
                        master.wait(watched_tick);
                        watcher.clear_completed_watch(master.known_gpu_tick());
                        continue;
                    }
                    let Some(tick) = fence_tick else {
                        continue;
                    };
                    if tick != 0 {
                        // Allow `scheduler.defer_flush()`'s batching window to coalesce bursts of
                        // query-report fences before forcing a submit: wait briefly for GPURender
                        // to submit naturally (or for GPUFront to request a flush), then wake
                        // GPURender only if `tick` is still unsubmitted.
                        if tick >= master.current_tick() {
                            let mut already_popped = false;
                            let mut wait_slices = 0u32;
                            while tick >= master.current_tick() {
                                {
                                    let guard = watcher
                                        .state
                                        .lock()
                                        .unwrap_or_else(PoisonError::into_inner);
                                    if guard.stop {
                                        return;
                                    }
                                    if guard.generation != generation {
                                        already_popped = true;
                                        break;
                                    }
                                    let (guard, _) = watcher
                                        .cv
                                        .wait_timeout(guard, Duration::from_micros(50))
                                        .unwrap_or_else(PoisonError::into_inner);
                                    if guard.stop {
                                        return;
                                    }
                                    if guard.generation != generation {
                                        already_popped = true;
                                        break;
                                    }
                                }
                                wait_slices = wait_slices.saturating_add(1);
                                if wait_slices == 4 || (wait_slices > 4 && wait_slices % 8 == 0) {
                                    wake_release();
                                }
                            }
                            if already_popped {
                                continue;
                            }
                        }
                        master.wait(tick);
                        watcher.clear_completed_watch(master.known_gpu_tick());
                    }
                    wake_release();
                    // Park briefly until `GPURender` / `GPUBack` pops the signaled fence(s)
                    // instead of busy-spinning on `pending_ticks[0]` while `GPURender` finishes
                    // its current packet.
                    let mut guard = watcher.state.lock().unwrap_or_else(PoisonError::into_inner);
                    if !guard.stop
                        && guard.generation == generation
                        && (guard.watched_tick == u64::MAX || guard.watched_tick >= tick)
                    {
                        let (g, _) = watcher
                            .cv
                            .wait_timeout(guard, Duration::from_micros(250))
                            .unwrap_or_else(PoisonError::into_inner);
                        guard = g;
                    }
                    if guard.stop {
                        return;
                    }
                }
            })
            .expect("spawn GPUFencingThread");
        self.release_thread = Some(handle);
    }

    /// Signals `GPUFencingThread` to exit and returns its join handle so the caller can join it
    /// after dropping the renderer lock (avoiding lock-order deadlock during shutdown).
    pub fn signal_stop_and_take_thread(&mut self) -> Option<JoinHandle<()>> {
        {
            let mut guard = self.watcher.state.lock().unwrap_or_else(PoisonError::into_inner);
            guard.stop = true;
            self.watcher.cv.notify_all();
        }
        self.release_thread.take()
    }

    /// Called by `GPUFencingThread`: submits any deferred flush holding back the front fence,
    /// then drains every fence the host GPU has already signaled.
    pub fn flush_unsubmitted_and_release(rasterizer: &mut RasterizerVulkan) {
        if let Some(front) = rasterizer.fence_manager.fences.front()
            && !front.is_stubbed()
            && front.wait_tick() >= rasterizer.scheduler.current_tick()
        {
            Self::submit_deferred_work(rasterizer);
        }
        Self::release_signaled(rasterizer);
    }

    /// Notify the fence manager about a new frame
    pub fn tick_frame(&mut self) {
        self.delayed_destruction_ring.tick();
    }

    /// Whether a fence was made whose operations did not run yet. Lock-free so `GPUBack` can
    /// check without draining `GPURender`.
    #[must_use]
    pub fn has_pending_fences(&self) -> bool {
        self.pending_count.load(Ordering::Acquire) != 0
    }

    /// Whether any queued fence carries `BUFFER_FLUSHES` that require `BufferCache` on `GPUBack`.
    #[must_use]
    pub fn has_pending_buffer_flushes(&self) -> bool {
        self.pending_buffer_flushes.load(Ordering::Acquire) != 0
    }

    /// Shared lock-free counter of queued fences (for `VulkanRenderer::has_pending_fences`).
    #[must_use]
    pub fn pending_count_flag(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.pending_count)
    }

    /// Shared lock-free counter of queued fences with `BUFFER_FLUSHES`.
    #[must_use]
    pub fn pending_buffer_flushes_flag(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.pending_buffer_flushes)
    }

    /// Shared lock-free counter of operations queued in `uncommitted_operations`.
    #[must_use]
    pub fn uncommitted_count_flag(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.uncommitted_count)
    }

    /// Publishes the current `uncommitted_operations.len()` to `uncommitted_count`.
    #[inline]
    pub fn sync_uncommitted_count(&self) {
        self.uncommitted_count.store(self.uncommitted_operations.len(), Ordering::Release);
    }

    // Unlike other fences, this one doesn't
    pub fn signal_ordering(rasterizer: &mut RasterizerVulkan) {
        Self::release_signaled(rasterizer);
        if !rasterizer.fence_manager.skip_buffer_half {
            rasterizer.buffer_cache.accumulate_flushes();
        }
    }

    pub fn signal_reference(rasterizer: &mut RasterizerVulkan) {
        Self::signal_fence(rasterizer, Box::new(|_| {}));
    }

    pub fn sync_operation(&mut self, func: Operation) {
        self.uncommitted_operations.push(func);
        self.uncommitted_count.store(self.uncommitted_operations.len(), Ordering::Release);
        if !self.skip_buffer_half {
            self.fenced_track.note_uncommitted();
        }
    }

    pub fn sync_operation_posted(&mut self, func: Operation) {
        self.uncommitted_operations.push(func);
        self.uncommitted_count.store(self.uncommitted_operations.len(), Ordering::Release);
        self.fenced_track.pop_posted_to_uncommitted();
    }

    pub fn signal_fence(rasterizer: &mut RasterizerVulkan, func: Operation) {
        Self::signal_fence_impl(rasterizer, func, false);
    }

    /// `forced_wait`: the fence of wait_pending_fences(true), whose caller blocks until `func` runs.
    /// It is always delayed: with fences that run their operation at once (Immediate, or Default
    /// below High accuracy) `func` ran inside this call, so the forced wait returned without
    /// waiting for anything, and the code after it read GPU results the host GPU had not made yet
    /// (Fire Emblem: Fortune's Weave drew its lit scene black for a frame whenever the GPU ran
    /// behind). Delayed, `func` runs once this fence and every fence before
    /// it have retired. Only the forced waits pay for it (about 20 a second in that title).
    fn signal_fence_impl(
        rasterizer: &mut RasterizerVulkan,
        mut func: Operation,
        forced_wait: bool,
    ) {
        let from_posted = std::mem::take(&mut rasterizer.playing_posted_fence_packet);
        let delay_by_setting = delay_by_setting();
        let delay_fence = delay_by_setting || forced_wait;
        Self::release_signaled(rasterizer);
        let CacheFlushes { mut should_flush, committed: committed_flushes } =
            Self::commit_cache_flushes(rasterizer);
        if nx2_profile::enabled() {
            Self::note_fence_decision(rasterizer, delay_fence, committed_flushes);
        }
        if !delay_fence && committed_flushes == 0 && Self::skip_empty_fence(rasterizer) {
            func(rasterizer);
            if from_posted && rasterizer.fence_manager.fenced_track.pop_posted() {
                rasterizer.gpu.semaphores().wake_if_waiting();
            }
            rasterizer.invalidate_gpu_cache();
            return;
        }
        rasterizer.fence_manager.skipped_fences = 0;
        should_flush |=
            rasterizer.query_cache.has_uncommitted_flushes(&mut rasterizer.query_cache_runtime);
        queries!(rasterizer, commit_async_flushes());
        if !should_flush
            && committed_flushes == 0
            && !forced_wait
            && let Some(mut inline_ops) = rasterizer.fence_manager.take_inline_operations()
        {
            queries!(rasterizer, pop_async_flushes());
            for operation in &mut inline_ops {
                operation(rasterizer);
            }
            func(rasterizer);
            if rasterizer.fence_manager.fenced_track.complete_inline(from_posted) {
                rasterizer.gpu.semaphores().wake_if_waiting();
            }
            nx2_fast_draw::break_(Reason::Fence, 0);
            rasterizer.fence_manager.keep_spare(inline_ops);
            rasterizer.invalidate_gpu_cache();
            return;
        }
        let mut new_fence = Fence::new(!should_flush);
        let mut func = Some(func);
        let manager = &mut rasterizer.fence_manager;
        if delay_fence {
            manager.uncommitted_operations.extend(func.take());
        }
        let operations = manager.take_uncommitted();
        manager.pending_operations.push_back(operations);
        manager.pending_flushes.push_back(committed_flushes);
        let tag_from_back = !manager.skip_buffer_half;
        manager.fenced_track.push_pending(from_posted, tag_from_back);
        new_fence.queue(&mut rasterizer.scheduler, &mut rasterizer.state_tracker);
        let wait_tick = if new_fence.is_stubbed() { 0 } else { new_fence.wait_tick() };
        // Run after the fence is in the queue where C++ runs it before, under the lock: it gets the whole rasterizer here,
        // whose lists have to match.
        rasterizer.fence_manager.fences.push_back(new_fence);
        rasterizer.fence_manager.pending_count.fetch_add(1, Ordering::Release);
        if committed_flushes & BUFFER_FLUSHES != 0 {
            rasterizer.fence_manager.pending_buffer_flushes.fetch_add(1, Ordering::Release);
        }
        rasterizer.fence_manager.watcher.push(wait_tick);
        if let Some(mut func) = func {
            func(rasterizer);
        }
        if should_flush {
            rasterizer.flush_commands();
        }
        // A forced wait's caller submits the deferred work itself right after this returns.
        // Stubbed fences on an empty queue already returned inline above; flush only if the
        // deferred batching window has elapsed so rapid query-report fences still batch together
        // (idle hooks and forced waits always flush before parking or blocking).
        if delay_by_setting {
            rasterizer.scheduler.flush_deferred_if_due(&mut rasterizer.state_tracker);
        }
        rasterizer.invalidate_gpu_cache();
    }

    pub fn kick_pending_fences(rasterizer: &mut RasterizerVulkan) {
        Self::release_signaled(rasterizer);
        let has_cache_flushes = Self::has_cache_flushes(rasterizer);
        if !delay_by_setting() && !has_cache_flushes && Self::run_inline(rasterizer) {
            return;
        }
        let has_uncommitted_ops = !rasterizer.fence_manager.uncommitted_operations.is_empty();
        if has_cache_flushes || has_uncommitted_ops {
            Self::signal_reference(rasterizer);
        }
        Self::submit_deferred_work(rasterizer);
    }

    pub fn wait_pending_fences(rasterizer: &mut RasterizerVulkan, force: bool) {
        Self::release_signaled(rasterizer);
        if !force {
            return;
        }
        // Fast path when fences are not delayed by setting and nothing is queued or pending a GPU flush.
        if !delay_by_setting()
            && !Self::has_cache_flushes(rasterizer)
            && Self::run_inline(rasterizer)
        {
            return;
        }
        let wait_finished = Arc::new(AtomicBool::new(false));
        let finished = Arc::clone(&wait_finished);
        Self::signal_fence_impl(
            rasterizer,
            Box::new(move |_| finished.store(true, Ordering::Relaxed)),
            true,
        );
        // The fence's commands can be held back by a deferred flush that only this thread
        // submits.
        Self::submit_deferred_work(rasterizer);
        while !wait_finished.load(Ordering::Relaxed) {
            assert!(Self::release_batch(rasterizer, true), "the fence of a forced wait is gone");
        }
    }

    /// Submits work whose submission the backend deferred (called before blocking on a fence).
    fn submit_deferred_work(rasterizer: &mut RasterizerVulkan) {
        rasterizer.scheduler.flush_deferred(&mut rasterizer.state_tracker);
    }

    /// The operations to run at once, when no fence is left that they would have to come after
    fn take_inline_operations(&mut self) -> Option<OperationList> {
        self.fences.is_empty().then(|| self.take_uncommitted())
    }

    /// Takes `uncommitted_operations`, and puts a spare list in its place.
    fn take_uncommitted(&mut self) -> OperationList {
        let next = self.spare_operations.pop().unwrap_or_else(|| OperationList::with_capacity(64));
        self.uncommitted_count.store(0, Ordering::Release);
        std::mem::replace(&mut self.uncommitted_operations, next)
    }

    fn keep_spare(&mut self, mut operations: OperationList) {
        operations.clear();
        if operations.capacity() != 0 && self.spare_operations.len() < MAX_SPARE_OPERATION_LISTS {
            self.spare_operations.push(operations);
        }
    }

    /// What `KickPendingFences` and `WaitPendingFences` do in place of a fence. Whether they could.
    fn run_inline(rasterizer: &mut RasterizerVulkan) -> bool {
        let Some(mut inline_ops) = rasterizer.fence_manager.take_inline_operations() else {
            return false;
        };
        for operation in &mut inline_ops {
            operation(rasterizer);
        }
        if rasterizer.fence_manager.fenced_track.clear_uncommitted() {
            rasterizer.gpu.semaphores().wake_if_waiting();
        }
        nx2_fast_draw::break_(Reason::Fence, 0);
        rasterizer.fence_manager.keep_spare(inline_ops);
        Self::submit_deferred_work(rasterizer);
        rasterizer.invalidate_gpu_cache();
        true
    }

    /// Releases every fence that the host GPU has passed, without waiting.
    pub(crate) fn release_signaled(rasterizer: &mut RasterizerVulkan) {
        while Self::release_batch(rasterizer, false) {}
    }

    /// A turn of `ReleaseThreadFunc`'s loop. `false` when there is no fence, or without `wait` when the host GPU has not
    /// passed the first one.
    ///
    /// Every fence the host GPU has already passed is released together: Switch 2 titles
    /// signal thousands a second and the host GPU completes them in bursts.
    /// EDEN_NX2_FENCE_BATCH=0: one fence at a time (for comparisons).
    fn release_batch(rasterizer: &mut RasterizerVulkan, wait: bool) -> bool {
        static MAX_BATCH: LazyLock<usize> =
            LazyLock::new(|| match std::env::var("EDEN_NX2_FENCE_BATCH") {
                Ok(value) if value.starts_with('0') => 1,
                _ => 64,
            });
        let RasterizerVulkan { fence_manager, scheduler, state_tracker, .. } = rasterizer;
        if fence_manager.skip_buffer_half
            && fence_manager.pending_flushes.front().is_some_and(|&f| f & BUFFER_FLUSHES != 0)
        {
            return false;
        }
        let Some(front) = fence_manager.fences.front() else {
            return false;
        };
        if !front.is_stubbed() {
            if wait {
                front.wait(scheduler, state_tracker);
            } else if !front.is_signaled(scheduler) {
                // Only the wait asks the host GPU in C++. Nobody else does while this thread has no work.
                scheduler.get_master_semaphore().refresh();
                if !front.is_signaled(scheduler) {
                    return false;
                }
            }
        }
        let mut batch = Vec::new();
        batch.extend(fence_manager.take_front());
        while batch.len() < *MAX_BATCH
            && !(fence_manager.skip_buffer_half
                && fence_manager.pending_flushes.front().is_some_and(|&f| f & BUFFER_FLUSHES != 0))
            && fence_manager
                .fences
                .front()
                .is_some_and(|fence| fence.is_stubbed() || fence.is_signaled(scheduler))
        {
            batch.extend(fence_manager.take_front());
        }
        fence_manager.watcher.pop_n(batch.len());
        nx2_fast_draw::break_(Reason::Fence, 0);
        T_FINISHED_READS_ONLY.set(true);
        for _ in batch.iter().filter(|released| released.flushes & TEXTURE_FLUSHES != 0) {
            textures!(rasterizer, pop_async_flushes());
        }
        if !rasterizer.fence_manager.skip_buffer_half {
            for _ in batch.iter().filter(|released| released.flushes & BUFFER_FLUSHES != 0) {
                buffers!(rasterizer, pop_async_flushes());
            }
        }
        T_FINISHED_READS_ONLY.set(false);
        // Queries and operations keep their per-fence order.
        let batch_len = batch.len();
        for released in &mut batch {
            queries!(rasterizer, pop_async_flushes());
            for operation in &mut released.operations {
                operation(rasterizer);
            }
            released.operations.clear();
        }
        if rasterizer.fence_manager.fenced_track.pop_pending(batch_len) {
            rasterizer.gpu.semaphores().wake_if_waiting();
        }
        nx2_fast_draw::break_(Reason::Fence, 0);
        let manager = &mut rasterizer.fence_manager;
        for released in batch {
            manager.keep_spare(released.operations);
            manager.delayed_destruction_ring.push(released.fence);
        }
        true
    }

    fn take_front(&mut self) -> Option<Released> {
        let fence = self.fences.pop_front()?;
        let operations = self.pending_operations.pop_front()?;
        let flushes = self.pending_flushes.pop_front()?;
        self.pending_count.fetch_sub(1, Ordering::Release);
        if flushes & BUFFER_FLUSHES != 0 {
            self.pending_buffer_flushes.fetch_sub(1, Ordering::Release);
        }
        Some(Released { fence, operations, flushes })
    }

    /// Commits the texture and buffer caches' downloads for a new fence (the query cache's are
    /// committed once a fence is made).
    fn commit_cache_flushes(rasterizer: &mut RasterizerVulkan) -> CacheFlushes {
        let mut flushes = CacheFlushes {
            should_flush: rasterizer.texture_cache.has_uncommitted_flushes(),
            committed: 0,
        };
        if rasterizer.texture_cache.has_async_flush_work() {
            textures!(rasterizer, commit_async_flushes());
            flushes.committed |= TEXTURE_FLUSHES;
        }
        if !rasterizer.fence_manager.skip_buffer_half
            && rasterizer.buffer_cache.has_uncommitted_flushes()
        {
            buffers!(rasterizer, commit_async_flushes());
            flushes.should_flush = true;
            flushes.committed |= BUFFER_FLUSHES;
        }
        flushes
    }

    /// `has_cache_flushes` of `KickPendingFences`
    fn has_cache_flushes(rasterizer: &mut RasterizerVulkan) -> bool {
        Self::has_query_fence_work(rasterizer)
            || rasterizer.texture_cache.has_uncommitted_flushes()
            || rasterizer.texture_cache.has_async_flush_work()
            || (!rasterizer.fence_manager.skip_buffer_half
                && rasterizer.buffer_cache.has_uncommitted_flushes())
    }

    /// With the GPU profile on: why fences are made rather than skipped, logged every 5 s.
    /// Called before skip_empty_fence, which it mirrors without changing its state.
    fn note_fence_decision(
        rasterizer: &mut RasterizerVulkan,
        delay_fence: bool,
        committed_flushes: u8,
    ) {
        // 5: would be skipped
        let reason = if delay_fence {
            0
        } else if committed_flushes != 0 {
            1
        } else if rasterizer.fence_manager.skipped_fences >= 64 {
            2
        } else if Self::has_query_fence_work(rasterizer) {
            3
        } else if rasterizer.fence_manager.uncommitted_operations.is_empty() {
            5
        } else {
            4
        };
        let now = Instant::now();
        let decisions = rasterizer
            .fence_manager
            .decisions
            .get_or_insert(FenceDecisions { counts: [0; 6], since: now });
        decisions.counts[reason] += 1;
        let window = (now - decisions.since).as_secs_f64();
        if window < 5.0 {
            return;
        }
        let counts = decisions.counts.map(|count| count as f64 / window);
        log_info!(
            "Fence decisions/s: {:.0} made (delayed fences {:.0}, committed flushes {:.0}, 64-skip cap {:.0}, query cache fence work {:.0}, uncommitted operations {:.0}), {:.0} skipped",
            counts[..5].iter().sum::<f64>(),
            counts[0],
            counts[1],
            counts[2],
            counts[3],
            counts[4],
            counts[5]
        );
        *decisions = FenceDecisions { counts: [0; 6], since: now };
    }

    fn has_query_fence_work(rasterizer: &mut RasterizerVulkan) -> bool {
        rasterizer.query_cache.has_pending_fence_work(&mut rasterizer.query_cache_runtime)
    }

    /// Whether a fence with no downloads would do nothing, so need not be made: with fast GPU
    /// fences its callback runs at once anyway, and most of the per-dispatch fences of Switch 2
    /// titles have no queries or queued operations either. One in 64 is still made, so
    /// the operations fences carry along (query slot cleanup) keep running.
    fn skip_empty_fence(rasterizer: &mut RasterizerVulkan) -> bool {
        if rasterizer.fence_manager.skipped_fences >= 64
            || Self::has_query_fence_work(rasterizer)
            || !rasterizer.fence_manager.uncommitted_operations.is_empty()
        {
            return false;
        }
        rasterizer.fence_manager.skipped_fences += 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fenced_track_advances_per_fence_while_newer_fences_remain_in_flight() {
        let track = FencedTrack::new();
        let back_pos = track.back_entry_pos_flag();
        let oldest = track.oldest_flag();
        assert_eq!(oldest.load(Ordering::Acquire), u64::MAX);

        // Entry [100, 101) posts a non-fence report; entry [120, 121) posts a fence.
        back_pos.store(100, Ordering::Relaxed);
        track.push_posted();
        assert_eq!(oldest.load(Ordering::Acquire), 100);

        back_pos.store(120, Ordering::Relaxed);
        track.push_posted();
        assert_eq!(oldest.load(Ordering::Acquire), 100);

        // Entry [200, 201) posts a second fence before GPURender has played the first.
        back_pos.store(200, Ordering::Relaxed);
        track.push_posted();
        assert_eq!(oldest.load(Ordering::Acquire), 100);

        // GPURender plays [100, 101) into uncommitted, then [120, 121) into pending fence #1.
        track.pop_posted_to_uncommitted();
        assert_eq!(oldest.load(Ordering::Acquire), 100);
        track.push_pending(true, false);
        assert_eq!(oldest.load(Ordering::Acquire), 100);

        // GPURender plays [200, 201) into pending fence #2.
        track.push_pending(true, false);
        assert_eq!(oldest.load(Ordering::Acquire), 100);

        // Fence #1 retires while fence #2 is still in flight: oldest immediately advances to 200.
        assert!(track.pop_pending(1));
        assert_eq!(oldest.load(Ordering::Acquire), 200);

        // Fence #2 retires: oldest advances to u64::MAX.
        assert!(track.pop_pending(1));
        assert_eq!(oldest.load(Ordering::Acquire), u64::MAX);
    }
}
