//! `video_core/renderer_vulkan/vk_scheduler` (.h and.cpp) (upstream reference), with `frame_pacer.h` in [`frame_pacer`],
//! `fragment_barrier_state.h` in [`fragment_barrier_state`] and `common/dkb_frame_trace.h` in [`dkb_frame_trace`].
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! What the worker thread owns lies in [`WorkerState`], which recorded commands hold in place of C++'s `this`.
//! `state_tracker` is an argument where a function changes it, or belongs to a render pass request; ending a pass does not.

use std::collections::{BTreeMap, VecDeque};
use std::panic::{AssertUnwindSafe, Location, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ash::vk;

use self::command_chunk::CommandChunk;
use self::dkb_frame_trace::{RateLimit, timestamp_delta};
use self::fragment_barrier_state::FragmentBarrierState;
use self::frame_pacer::FramePacer;
use crate::query_cache::types::QueryType;
use crate::renderer_vulkan::upload_batch::{Group, UploadBatch};
use crate::renderer_vulkan::vk_buffer_arena::ArenaPlayer;
use crate::renderer_vulkan::vk_command_pool::CommandPool;
use crate::renderer_vulkan::vk_graphics_pipeline::GraphicsPipeline;
use crate::renderer_vulkan::vk_master_semaphore::{MasterSemaphore, WaitSource, nx2_profile};
use crate::renderer_vulkan::vk_query_cache::QuerySegments;
use crate::renderer_vulkan::vk_render_pass_cache::RenderPassCache;
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::renderer_vulkan::vk_texture_cache::Framebuffer;
use crate::surface::PixelFormat;
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_wrapper::{
    self as vkw, CommandBuffer, PIPELINE_STAGE_GRAPHICS_COMPUTE, log_info, log_warning,
};

/// `video_core/renderer_vulkan/frame_pacer.h`
pub mod frame_pacer {
    use std::time::{Duration, Instant};

    /// The schedule Frame Pacing Mode holds presents to. Its targets count game frames: each game
    /// frame takes one `1 / target_fps` slot, and the presents that show it (the frames generated for it
    /// and the frame itself) share that slot evenly.
    pub struct FramePacer {
        frame_interval: Duration,
        start_time: Instant,
        last_target_fps: f64,
        max_frames: u64,
        frames: f64,
    }

    impl Default for FramePacer {
        fn default() -> Self {
            Self {
                frame_interval: Duration::ZERO,
                start_time: Instant::now(),
                last_target_fps: 0.0,
                max_frames: 0,
                frames: 0.0,
            }
        }
    }

    impl FramePacer {
        /// When the present may go, or `None` when it is late and goes at once.
        pub fn next(
            &mut self,
            now: Instant,
            target_fps: f64,
            game_frame_presents: u32,
        ) -> Option<Instant> {
            if self.last_target_fps != target_fps {
                self.frame_interval = Duration::from_nanos((1e9 / target_fps) as u64);
                self.max_frames = (0.1 * target_fps) as u64;
                self.last_target_fps = target_fps;
                self.frames = 0.0;
                self.start_time = now;
            }
            self.frames += 1.0 / f64::from(game_frame_presents);
            let target_time = self.start_time
                + Duration::from_nanos(
                    (self.frame_interval.as_nanos() as f64 * self.frames) as u64,
                );
            if target_time >= now {
                return Some(target_time);
            }
            if self.frames > self.max_frames as f64 {
                self.frames = 0.0;
                self.start_time = now;
            }
            None
        }
    }
}

/// `video_core/renderer_vulkan/fragment_barrier_state.h`
pub mod fragment_barrier_state {
    #[derive(Clone, Copy, Debug, Default)]
    pub struct FragmentBarrierState {
        pending: bool,
    }

    impl FragmentBarrierState {
        pub fn defer(&mut self, render_pass_active: bool) {
            self.pending = render_pass_active;
        }

        #[must_use]
        pub fn pending(&self) -> bool {
            self.pending
        }

        pub fn reset(&mut self) {
            self.pending = false;
        }
    }
}

/// `common/dkb_frame_trace.h`
pub mod dkb_frame_trace {
    use std::sync::LazyLock;
    use std::time::{Duration, Instant};

    fn is_one(name: &str) -> bool {
        std::env::var(name).is_ok_and(|value| value == "1")
    }

    pub fn enabled() -> bool {
        static ENABLED: LazyLock<bool> = LazyLock::new(|| is_one("NX2EMU_FRAME_TRACE"));
        *ENABLED
    }

    /// `NX2EMU_GPU_SITES=1` with `NX2EMU_FRAME_TRACE=1`: the Vulkan scheduler timestamps every recorded
    /// command of the sampled frame for the `Frame trace gpu_sites` report. Off by default because thousands
    /// of timestamps make that frame slower.
    pub fn gpu_sites_enabled() -> bool {
        static ENABLED: LazyLock<bool> = LazyLock::new(|| enabled() && is_one("NX2EMU_GPU_SITES"));
        *ENABLED
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub struct RateLimit {
        pub next: Option<Instant>,
    }

    impl RateLimit {
        pub fn ready(&mut self, now: Instant) -> bool {
            if self.next.is_some_and(|next| now < next) {
                return false;
            }
            self.next = Some(now + Duration::from_secs(1));
            true
        }
    }

    #[must_use]
    pub const fn timestamp_delta(begin: u64, end: u64, valid_bits: u32) -> u64 {
        if valid_bits == 0 || valid_bits > 64 {
            return 0;
        }
        let mask = if valid_bits == 64 { u64::MAX } else { (1 << valid_bits) - 1 };
        end.wrapping_sub(begin) & mask
    }
}

/// `Settings::SpeedLimitEnabled()`: `use_speed_limit`, `settings.h:219`
const SPEED_LIMIT_ENABLED: bool = true;

static G_PROFILE_SUBMITS: AtomicU64 = AtomicU64::new(0);
static G_PROFILE_RENDERPASSES: AtomicU64 = AtomicU64::new(0);
static G_PROFILE_FINISHES: AtomicU64 = AtomicU64::new(0);
static G_PROFILE_SKIPPED_FLUSHES: AtomicU64 = AtomicU64::new(0);
static G_PROFILE_FINISH_NS: AtomicU64 = AtomicU64::new(0);
static G_PROFILE_WINDOW_START: AtomicU64 = AtomicU64::new(0);
/// By kind (render pass ends, submits, in-frame copies), then by recording site.
static G_PROFILE_ENDS: Mutex<BTreeMap<&'static str, BTreeMap<String, u64>>> =
    Mutex::new(BTreeMap::new());

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A path without its folders.
fn file_name(file: &'static str) -> &'static str {
    file.rsplit(['/', '\\']).next().unwrap_or(file)
}

fn count_profile_site(kind: &'static str, location: &'static Location<'static>, amount: u64) {
    if !nx2_profile::enabled() {
        return;
    }
    let site = format!("{}:{}", file_name(location.file()), location.line());
    *lock(&G_PROFILE_ENDS).entry(kind).or_default().entry(site).or_default() += amount;
}

fn count_render_pass_end(location: &'static Location<'static>) {
    count_profile_site("Render pass ends", location, 1);
}

fn report_submit_counts() {
    let now = nx2_profile::now();
    let start = G_PROFILE_WINDOW_START.load(Ordering::Relaxed);
    let claim = || {
        G_PROFILE_WINDOW_START
            .compare_exchange(start, now, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    };
    if start == 0 {
        claim();
        return;
    }
    if now - start < 10_000_000_000 || !claim() {
        return;
    }
    let seconds = (now - start) as f64 / 1e9;
    let take = |counter: &AtomicU64| counter.swap(0, Ordering::SeqCst) as f64;
    log_info!(
        "Scheduler per second: {:.0} submits, {:.0} empty flushes skipped, {:.0} render passes, {:.0} finishes \
         waiting {:.1} ms",
        take(&G_PROFILE_SUBMITS) / seconds,
        take(&G_PROFILE_SKIPPED_FLUSHES) / seconds,
        take(&G_PROFILE_RENDERPASSES) / seconds,
        take(&G_PROFILE_FINISHES) / seconds,
        take(&G_PROFILE_FINISH_NS) / 1e6 / seconds
    );
    MasterSemaphore::report_wait_samples(seconds);
    let kinds = std::mem::take(&mut *lock(&G_PROFILE_ENDS));
    for (kind, sites) in &kinds {
        let mut ends: Vec<(u64, &str)> =
            sites.iter().map(|(site, &count)| (count, site.as_str())).collect();
        ends.sort_unstable_by(|a, b| b.cmp(a));
        for (count, site) in ends.iter().take(16) {
            log_info!("{kind} {:.0}/s at {site}", *count as f64 / seconds);
        }
    }
}

/// `Scheduler::Command`, `TypedCommand` and `CommandChunk`.
mod command_chunk {
    use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};

    use super::WorkerState;
    use crate::vulkan_common::vulkan_wrapper::CommandBuffer;

    const DATA_SIZE: usize = 0x8000;

    /// `alignas(std::max_align_t) std::array<u8, 0x8000>`
    #[repr(C, align(16))]
    struct Data([u8; DATA_SIZE]);

    /// The base class. The function stands for its virtual `Execute` and destructor, which always follow each other.
    struct Command {
        next: *mut Command,
        execute: unsafe fn(*mut Command, CommandBuffer, &WorkerState),
    }

    #[repr(C)]
    struct TypedCommand<P> {
        base: Command,
        command: P,
    }

    /// # Safety
    /// `command` is a `TypedCommand<F>` in a chunk that was not run yet.
    unsafe fn run<F: FnOnce(CommandBuffer)>(
        command: *mut Command,
        cmdbuf: CommandBuffer,
        _worker: &WorkerState,
    ) {
        // SAFETY: as the caller says. It is not read again.
        let command = unsafe { command.cast::<TypedCommand<F>>().read() };
        (command.command)(cmdbuf);
    }

    /// # Safety
    /// `command` is a `TypedCommand<F>` in a chunk that was not run yet.
    unsafe fn run_with_worker<F: FnOnce(CommandBuffer, &WorkerState)>(
        command: *mut Command,
        cmdbuf: CommandBuffer,
        worker: &WorkerState,
    ) {
        // SAFETY: as the caller says. It is not read again.
        let command = unsafe { command.cast::<TypedCommand<F>>().read() };
        (command.command)(cmdbuf, worker);
    }

    /// An array in the chunk.
    struct Span<T> {
        items: *const T,
        len: usize,
    }

    impl<T> Span<T> {
        /// # Safety
        /// The array is still in its chunk.
        unsafe fn get<'a>(&self) -> &'a [T] {
            // SAFETY: as the caller says.
            unsafe { std::slice::from_raw_parts(self.items, self.len) }
        }
    }

    /// # Safety
    /// As for [`run`], with the array still in the chunk.
    unsafe fn run_with_span<T, F: FnOnce(CommandBuffer, &[T])>(
        command: *mut Command,
        cmdbuf: CommandBuffer,
        _worker: &WorkerState,
    ) {
        // SAFETY: as the caller says. It is not read again.
        let (span, command) =
            unsafe { command.cast::<TypedCommand<(Span<T>, F)>>().read() }.command;
        // SAFETY: the chunk is reused after all of its commands have run.
        command(cmdbuf, unsafe { span.get() });
    }

    /// # Safety
    /// As for [`run_with_span`].
    unsafe fn run_with_two_spans<T1, T2, F: FnOnce(CommandBuffer, &[T1], &[T2])>(
        command: *mut Command,
        cmdbuf: CommandBuffer,
        _worker: &WorkerState,
    ) {
        // SAFETY: as the caller says. It is not read again.
        let (span1, span2, command) =
            unsafe { command.cast::<TypedCommand<(Span<T1>, Span<T2>, F)>>().read() }.command;
        // SAFETY: the chunk is reused after all of its commands have run.
        let (span1, span2) = unsafe { (span1.get(), span2.get()) };
        command(cmdbuf, span1, span2);
    }

    pub struct CommandChunk {
        first: *mut Command,
        last: *mut Command,
        command_offset: usize,
        submit: bool,
        data: *mut Data,
    }

    // SAFETY: the chunk owns its data, and every command and array in it is `Send`: `record` and the others ask for it.
    unsafe impl Send for CommandChunk {}

    impl CommandChunk {
        #[must_use]
        pub fn new() -> Self {
            let layout = Layout::new::<Data>();
            // SAFETY: the layout has a size.
            let data = unsafe { alloc_zeroed(layout) }.cast::<Data>();
            if data.is_null() {
                handle_alloc_error(layout);
            }
            Self {
                first: std::ptr::null_mut(),
                last: std::ptr::null_mut(),
                command_offset: 0,
                submit: false,
                data,
            }
        }

        pub fn execute_all(&mut self, cmdbuf: CommandBuffer, worker: &WorkerState) {
            let mut command = self.first;
            while !command.is_null() {
                // SAFETY: the list goes through the commands of this chunk, each of which is run once: it is forgotten below.
                unsafe {
                    let Command { next, execute } = *command;
                    execute(command, cmdbuf, worker);
                    command = next;
                }
            }
            self.submit = false;
            self.command_offset = 0;
            self.first = std::ptr::null_mut();
            self.last = std::ptr::null_mut();
        }

        /// Puts a command at `offset`, where it has room, and at the end of the list.
        fn place<P>(
            &mut self,
            offset: usize,
            command: P,
            execute: unsafe fn(*mut Command, CommandBuffer, &WorkerState),
        ) {
            const { assert!(align_of::<TypedCommand<P>>() <= align_of::<Data>()) };
            // SAFETY: the callers have checked that the command lies in the data, at its alignment.
            let current = unsafe { self.data.cast::<u8>().add(offset) }.cast::<TypedCommand<P>>();
            let base = Command { next: std::ptr::null_mut(), execute };
            // SAFETY: as above.
            unsafe { current.write(TypedCommand { base, command }) };
            let current = current.cast::<Command>();
            if self.last.is_null() {
                self.first = current;
            } else {
                // SAFETY: the last command is in this chunk.
                unsafe { (*self.last).next = current };
            }
            self.last = current;
        }

        /// Puts an array at `offset`, where it has room.
        fn place_items<T: Copy>(&mut self, offset: usize, items: &[T]) -> Span<T> {
            const { assert!(align_of::<T>() <= align_of::<Data>()) };
            // SAFETY: the callers have checked that the array lies in the data, at its alignment.
            unsafe {
                let to = self.data.cast::<u8>().add(offset).cast::<T>();
                to.copy_from_nonoverlapping(items.as_ptr(), items.len());
                Span { items: to, len: items.len() }
            }
        }

        /// Gives the command back when the chunk has no room for it.
        pub fn record<F>(&mut self, command: F) -> Result<(), F>
        where
            F: FnOnce(CommandBuffer) + Send + 'static,
        {
            const { assert!(size_of::<TypedCommand<F>>() < DATA_SIZE, "Lambda is too large") };

            self.command_offset =
                self.command_offset.next_multiple_of(align_of::<TypedCommand<F>>());
            if self.command_offset > DATA_SIZE - size_of::<TypedCommand<F>>() {
                return Err(command);
            }
            self.place(self.command_offset, command, run::<F>);
            self.command_offset += size_of::<TypedCommand<F>>();
            Ok(())
        }

        /// Gives the command back when the chunk has no room for it; passes `&WorkerState` at
        /// execution time without cloning `Arc<WorkerState>` into the chunk.
        pub fn record_with_worker<F>(&mut self, command: F) -> Result<(), F>
        where
            F: FnOnce(CommandBuffer, &WorkerState) + Send + 'static,
        {
            const { assert!(size_of::<TypedCommand<F>>() < DATA_SIZE, "Lambda is too large") };

            self.command_offset =
                self.command_offset.next_multiple_of(align_of::<TypedCommand<F>>());
            if self.command_offset > DATA_SIZE - size_of::<TypedCommand<F>>() {
                return Err(command);
            }
            self.place(self.command_offset, command, run_with_worker::<F>);
            self.command_offset += size_of::<TypedCommand<F>>();
            Ok(())
        }

        pub fn record_with_span<T, F>(&mut self, items: &[T], command: F) -> Result<(), F>
        where
            T: Copy + Send + 'static,
            F: FnOnce(CommandBuffer, &[T]) + Send + 'static,
        {
            type Typed<T, F> = TypedCommand<(Span<T>, F)>;
            let cmd_off = self.command_offset.next_multiple_of(align_of::<Typed<T, F>>());
            let arr_off = (cmd_off + size_of::<Typed<T, F>>()).next_multiple_of(align_of::<T>());
            let arr_bytes = size_of_val(items);
            if arr_off > DATA_SIZE || arr_bytes > DATA_SIZE - arr_off {
                return Err(command);
            }
            let span = self.place_items(arr_off, items);
            self.place(cmd_off, (span, command), run_with_span::<T, F>);
            self.command_offset = arr_off + arr_bytes;
            Ok(())
        }

        pub fn record_with_two_spans<T1, T2, F>(
            &mut self,
            items1: &[T1],
            items2: &[T2],
            command: F,
        ) -> Result<(), F>
        where
            T1: Copy + Send + 'static,
            T2: Copy + Send + 'static,
            F: FnOnce(CommandBuffer, &[T1], &[T2]) + Send + 'static,
        {
            type Typed<T1, T2, F> = TypedCommand<(Span<T1>, Span<T2>, F)>;
            let cmd_off = self.command_offset.next_multiple_of(align_of::<Typed<T1, T2, F>>());
            let arr1_off =
                (cmd_off + size_of::<Typed<T1, T2, F>>()).next_multiple_of(align_of::<T1>());
            let arr1_bytes = size_of_val(items1);
            if arr1_off > DATA_SIZE || arr1_bytes > DATA_SIZE - arr1_off {
                return Err(command);
            }
            let arr2_off = (arr1_off + arr1_bytes).next_multiple_of(align_of::<T2>());
            let arr2_bytes = size_of_val(items2);
            if arr2_off > DATA_SIZE || arr2_bytes > DATA_SIZE - arr2_off {
                return Err(command);
            }
            let span1 = self.place_items(arr1_off, items1);
            let span2 = self.place_items(arr2_off, items2);
            self.place(cmd_off, (span1, span2, command), run_with_two_spans::<T1, T2, F>);
            self.command_offset = arr2_off + arr2_bytes;
            Ok(())
        }

        pub fn mark_submit(&mut self) {
            self.submit = true;
        }

        #[must_use]
        pub fn empty(&self) -> bool {
            self.command_offset == 0
        }

        #[must_use]
        pub fn has_submit(&self) -> bool {
            self.submit
        }
    }

    impl Drop for CommandChunk {
        /// Frees the data. What commands that never ran hold is not dropped, as in C++.
        fn drop(&mut self) {
            // SAFETY: allocated in `new` with this layout.
            unsafe { dealloc(self.data.cast(), Layout::new::<Data>()) };
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FrameMark {
    #[default]
    None,
    Start,
    End,
    Both,
}

const TRACE_MAX_SUBMISSIONS: u32 = 512;
const TRACE_MAX_WORK: u32 = 4096;
const TRACE_MAX_SITES: u32 = 32768;
/// A Metal counter sample buffer holds at most 4096 timestamps; MoltenVK emulates larger
/// pools with timestamps that do not measure the GPU.
const TRACE_MAX_PASSES: u32 = 4096;

#[derive(Clone, Copy, Default)]
struct ShaderUse {
    hash: u64,
    stage: u32,
}

#[derive(Clone, Copy, Default)]
struct SubmissionTrace {
    tick: u64,
    draw_attempts: u32,
    dispatch_attempts: u32,
    num_shaders: u32,
    untracked_uses: u32,
    shaders: [ShaderUse; 32],
}

#[derive(Clone, Copy, Default)]
struct WorkTrace {
    hash: u64,
    fragment_hash: u64,
    /// Dispatch grid, or vertex and instance counts of a draw; zero when indirect.
    size: [u32; 3],
}

#[derive(Clone, Copy, Default)]
struct SiteTrace {
    file: Option<&'static str>,
    line: u32,
    submission: u32,
}

#[derive(Clone, Copy, Default)]
struct PassShaders {
    hash: u64,
    fragment_hash: u64,
    stage: u32,
}

#[derive(Clone, Copy, Default)]
struct PassTrace {
    submission: u32,
    draws: u32,
    dispatches: u32,
    extent: vk::Extent2D,
    num_shaders: u32,
    untracked_uses: u32,
    shaders: [PassShaders; 4],
}

struct GpuBusySample {
    ms: f64,
    taken: Instant,
}

/// A timestamp of a query pool, and whether it is available.
type QueryResult = [u64; 2];

/// What only the worker thread touches.
struct WorkerData {
    command_pool: CommandPool,
    current_cmdbuf: CommandBuffer,
    current_upload_cmdbuf: CommandBuffer,
    upload_cmdbuf_active: bool,
    upload_cmdbuf_has_writes: bool,

    trace_work: SubmissionTrace,
    trace_submissions: Vec<SubmissionTrace>,
    trace_work_items: Vec<WorkTrace>,
    trace_work_count: u32,
    trace_site_items: Vec<SiteTrace>,
    trace_site_count: u32,
    trace_pass_items: Vec<PassTrace>,
    /// What each sampled submission recorded after its last render pass ended.
    trace_pass_tails: Vec<PassTrace>,
    trace_pass: PassTrace,
    trace_pass_count: u32,
    trace_gpu_rate: RateLimit,
    trace_gpu_tick: u64,
    trace_frame_end: u64,
    trace_sample_frame: u64,
    trace_gpu_count: u32,
    trace_gpu_skipped: u64,
    trace_gpu_sampling: bool,
    trace_gpu_pending: bool,
    trace_gpu_failed: bool,
    trace_frame_mark: FrameMark,
    /// The pending sample covers exactly one frame, so its busy time can be shown.
    trace_gpu_publish: bool,
}

/// Lightweight lock-free-from-`Inner` submission watcher shared with `Side` / `Pictures`.
/// Holds zero Vulkan handles so `Pictures` outliving `VulkanRenderer` never keeps `VkDevice` alive.
#[derive(Default)]
pub struct SubmitWatch {
    state: Mutex<(u64, bool)>,
    cv: Condvar,
}

impl SubmitWatch {
    pub fn note_submitted(&self, tick: u64) {
        let mut guard = lock(&self.state);
        if tick > guard.0 {
            guard.0 = tick;
            self.cv.notify_all();
        }
    }

    pub fn close(&self) {
        let mut guard = lock(&self.state);
        guard.1 = true;
        self.cv.notify_all();
    }

    /// Waits without touching the renderer lock until `VulkanWorker` has actually invoked
    /// `vkQueueSubmit` for `tick` (or the renderer closed, or 500 ms elapsed).
    pub fn wait_queue_submitted(&self, tick: u64) {
        if tick == 0 {
            return;
        }
        let mut guard = lock(&self.state);
        if guard.1 || guard.0 >= tick {
            return;
        }
        let deadline = Instant::now() + Duration::from_millis(500);
        while !guard.1 && guard.0 < tick {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let (next, _) =
                self.cv.wait_timeout(guard, remaining).unwrap_or_else(PoisonError::into_inner);
            guard = next;
        }
    }
}

/// What recorded commands reach of the scheduler when the worker thread runs them.
pub struct WorkerState {
    device: Arc<Device>,
    master_semaphore: Arc<MasterSemaphore>,
    submit_mutex: Arc<Mutex<()>>,
    graphics_pipeline_missing: AtomicBool,
    trace_gpu_recording: AtomicBool,
    trace_query_pool: vkw::QueryPool,
    trace_work_pool: vkw::QueryPool,
    trace_site_pool: vkw::QueryPool,
    trace_pass_pool: vkw::QueryPool,
    trace_timestamp_bits: u32,
    trace_timestamp_period: f32,
    gpu_busy: Mutex<Option<GpuBusySample>>,
    on_submit: Mutex<Option<Box<dyn FnMut() + Send>>>,
    submit_watch: Arc<SubmitWatch>,
    data: Mutex<WorkerData>,
}

fn timestamp_pool(device: &Device, count: u32) -> Result<vkw::QueryPool, vk::Result> {
    device.get_logical().create_query_pool(
        &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(count),
    )
}

impl WorkerState {
    fn new(
        device: &Arc<Device>,
        master_semaphore: &Arc<MasterSemaphore>,
        submit_mutex: &Arc<Mutex<()>>,
    ) -> Self {
        // The submission timestamps also feed the performance overlay's GPU %, so they exist
        // without NX2EMU_FRAME_TRACE; nothing is written to them until a sample is asked for.
        let physical = device.get_physical();
        let family = device.get_graphics_family() as usize;
        let mut this = Self {
            device: Arc::clone(device),
            master_semaphore: Arc::clone(master_semaphore),
            submit_mutex: Arc::clone(submit_mutex),
            graphics_pipeline_missing: AtomicBool::new(false),
            trace_gpu_recording: AtomicBool::new(false),
            trace_query_pool: vkw::QueryPool::default(),
            trace_work_pool: vkw::QueryPool::default(),
            trace_site_pool: vkw::QueryPool::default(),
            trace_pass_pool: vkw::QueryPool::default(),
            trace_timestamp_bits: physical.get_queue_family_properties()[family]
                .timestamp_valid_bits,
            trace_timestamp_period: physical.get_properties().limits.timestamp_period,
            gpu_busy: Mutex::new(None),
            on_submit: Mutex::new(None),
            submit_watch: Arc::new(SubmitWatch::default()),
            data: Mutex::new(WorkerData {
                command_pool: CommandPool::new(device),
                current_cmdbuf: CommandBuffer::default(),
                current_upload_cmdbuf: CommandBuffer::default(),
                upload_cmdbuf_active: false,
                upload_cmdbuf_has_writes: false,
                trace_work: SubmissionTrace::default(),
                trace_submissions: Vec::new(),
                trace_work_items: Vec::new(),
                trace_work_count: 0,
                trace_site_items: Vec::new(),
                trace_site_count: 0,
                trace_pass_items: Vec::new(),
                trace_pass_tails: Vec::new(),
                trace_pass: PassTrace::default(),
                trace_pass_count: 0,
                trace_gpu_rate: RateLimit::default(),
                trace_gpu_tick: 0,
                trace_frame_end: 0,
                trace_sample_frame: 0,
                trace_gpu_count: 0,
                trace_gpu_skipped: 0,
                trace_gpu_sampling: false,
                trace_gpu_pending: false,
                trace_gpu_failed: false,
                trace_frame_mark: FrameMark::None,
                trace_gpu_publish: false,
            }),
        };
        if this.trace_timestamp_bits != 0
            && this.trace_timestamp_bits <= 64
            && this.trace_timestamp_period > 0.0
        {
            if let Err(error) = this.create_trace_pools() {
                log_warning!("GPU timestamp unavailable: {error}");
            }
        } else if dkb_frame_trace::enabled() {
            log_info!(
                "GPU timestamp unsupported: valid_bits={} period_ns={}",
                this.trace_timestamp_bits,
                this.trace_timestamp_period
            );
        }
        this
    }

    fn create_trace_pools(&mut self) -> Result<(), vk::Result> {
        let data = self.data.get_mut().unwrap_or_else(PoisonError::into_inner);
        self.trace_query_pool = timestamp_pool(&self.device, TRACE_MAX_SUBMISSIONS * 2)?;
        data.trace_submissions.resize(TRACE_MAX_SUBMISSIONS as usize, SubmissionTrace::default());
        if dkb_frame_trace::enabled() {
            self.trace_work_pool = timestamp_pool(&self.device, TRACE_MAX_WORK * 2)?;
            data.trace_work_items.resize(TRACE_MAX_WORK as usize, WorkTrace::default());
            self.trace_pass_pool = timestamp_pool(&self.device, TRACE_MAX_PASSES)?;
            data.trace_pass_items.resize(TRACE_MAX_PASSES as usize, PassTrace::default());
            data.trace_pass_tails.resize(TRACE_MAX_SUBMISSIONS as usize, PassTrace::default());
        }
        if dkb_frame_trace::gpu_sites_enabled() {
            self.trace_site_pool = timestamp_pool(&self.device, TRACE_MAX_SITES + 1)?;
            data.trace_site_items.resize(TRACE_MAX_SITES as usize + 1, SiteTrace::default());
        }
        Ok(())
    }

    /// Whether the bound graphics pipeline failed to build, so the draws
    /// recorded after it must be dropped instead of reaching the driver without a pipeline.
    pub fn set_graphics_pipeline_missing(&self, missing: bool) {
        self.graphics_pipeline_missing.store(missing, Ordering::Relaxed);
    }

    #[must_use]
    pub fn graphics_pipeline_missing(&self) -> bool {
        self.graphics_pipeline_missing.load(Ordering::Relaxed)
    }

    /// Returns the lightweight submission watcher (holds zero Vulkan handles).
    #[must_use]
    pub fn submit_watch(&self) -> Arc<SubmitWatch> {
        Arc::clone(&self.submit_watch)
    }

    fn note_queue_submitted(&self, tick: u64) {
        self.submit_watch.note_submitted(tick);
    }

    fn trace_gpu_recording(&self) -> bool {
        self.trace_gpu_recording.load(Ordering::Relaxed)
    }

    /// Worker thread, inside a recorded command: timestamps one draw or dispatch of a sampled
    /// submission. A draw passes its vertex and fragment hashes, a dispatch its compute hash.
    pub fn trace_gpu_work(
        &self,
        cmdbuf: CommandBuffer,
        hash: u64,
        fragment_hash: u64,
        size: [u32; 3],
        work: impl FnOnce(),
    ) {
        if !self.trace_gpu_recording() || self.trace_work_pool.is_null() {
            work();
            return;
        }
        let query = {
            let mut data = lock(&self.data);
            let count = data.trace_work_count;
            if count == TRACE_MAX_WORK {
                drop(data);
                work();
                return;
            }
            data.trace_work_items[count as usize] = WorkTrace { hash, fragment_hash, size };
            data.trace_work_count += 1;
            count * 2
        };
        cmdbuf.write_timestamp(
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            *self.trace_work_pool,
            query,
        );
        work();
        cmdbuf.write_timestamp(
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            *self.trace_work_pool,
            query + 1,
        );
    }

    fn new_command_buffer(&self, data: &mut WorkerData) -> CommandBuffer {
        let cmdbuf = CommandBuffer::new(
            data.command_pool.commit(&self.master_semaphore),
            self.device.get_dispatch_loader(),
        );
        cmdbuf
            .begin(
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .expect("vkBeginCommandBuffer");
        cmdbuf
    }

    fn allocate_worker_command_buffer(&self) {
        let data = &mut *lock(&self.data);
        data.current_cmdbuf = self.new_command_buffer(data);
        data.upload_cmdbuf_active = false;
        data.upload_cmdbuf_has_writes = false;
        if self.trace_query_pool.is_some()
            && !data.trace_gpu_failed
            && (data.trace_gpu_pending || data.trace_gpu_sampling)
        {
            self.trace_gpu_submission(data);
        }
    }

    fn current_cmdbuf(&self) -> CommandBuffer {
        lock(&self.data).current_cmdbuf
    }

    fn ensure_upload_command_buffer(&self, has_writes: bool) -> CommandBuffer {
        self.ensure_upload_command_buffer_locked(&mut lock(&self.data), has_writes)
    }

    fn ensure_upload_command_buffer_locked(
        &self,
        data: &mut WorkerData,
        has_writes: bool,
    ) -> CommandBuffer {
        if !data.upload_cmdbuf_active {
            data.current_upload_cmdbuf = self.new_command_buffer(data);
            data.upload_cmdbuf_active = true;
        }
        if has_writes {
            data.upload_cmdbuf_has_writes = true;
        }
        data.current_upload_cmdbuf
    }

    fn trace_shader(data: &mut WorkerData, hash: u64, stage: u32) {
        if hash == 0 {
            return;
        }
        let trace_work = &mut data.trace_work;
        let num_shaders = trace_work.num_shaders as usize;
        if trace_work.shaders[..num_shaders]
            .iter()
            .any(|shader| shader.hash == hash && shader.stage == stage)
        {
            return;
        }
        if num_shaders == trace_work.shaders.len() {
            trace_work.untracked_uses += 1;
            return;
        }
        trace_work.shaders[num_shaders] = ShaderUse { hash, stage };
        trace_work.num_shaders += 1;
    }

    fn trace_graphics_pipeline(&self, hashes: &[u64; 6]) {
        if !self.trace_gpu_recording() {
            return;
        }
        let data = &mut *lock(&self.data);
        data.trace_work.draw_attempts += 1;
        for (stage, &hash) in hashes.iter().enumerate() {
            Self::trace_shader(data, hash, stage as u32);
        }
        data.trace_pass.draws += 1;
        if let Some(vertex) = hashes[..5].iter().position(|&hash| hash != 0) {
            Self::trace_pass_shaders(data, hashes[vertex], vertex as u32, hashes[5]);
        }
    }

    fn trace_compute_pipeline(&self, hash: u64) {
        if !self.trace_gpu_recording() {
            return;
        }
        let data = &mut *lock(&self.data);
        data.trace_work.dispatch_attempts += 1;
        Self::trace_shader(data, hash, 6);
        data.trace_pass.dispatches += 1;
        Self::trace_pass_shaders(data, hash, 6, 0);
    }

    fn trace_pass_shaders(data: &mut WorkerData, hash: u64, stage: u32, fragment_hash: u64) {
        let trace_pass = &mut data.trace_pass;
        let num_shaders = trace_pass.num_shaders as usize;
        if trace_pass.shaders[..num_shaders]
            .iter()
            .any(|shaders| shaders.hash == hash && shaders.fragment_hash == fragment_hash)
        {
            return;
        }
        if num_shaders == trace_pass.shaders.len() {
            trace_pass.untracked_uses += 1;
            return;
        }
        trace_pass.shaders[num_shaders] = PassShaders { hash, fragment_hash, stage };
        trace_pass.num_shaders += 1;
    }

    /// Worker thread, just before a render pass of a sampled submission ends: timestamps it and
    /// keeps what was recorded since the previous pass ended.
    fn trace_pass_end(&self, cmdbuf: CommandBuffer, extent: vk::Extent2D) {
        if !self.trace_gpu_recording() || self.trace_pass_pool.is_null() {
            return;
        }
        let data = &mut *lock(&self.data);
        if data.trace_pass_count == TRACE_MAX_PASSES {
            return;
        }
        data.trace_pass.submission = data.trace_gpu_count;
        data.trace_pass.extent = extent;
        data.trace_pass_items[data.trace_pass_count as usize] = data.trace_pass;
        cmdbuf.write_timestamp(
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            *self.trace_pass_pool,
            data.trace_pass_count,
        );
        data.trace_pass_count += 1;
        data.trace_pass = PassTrace::default();
    }

    /// The first timestamps of a pool, each with its availability.
    fn query_results(&self, pool: vk::QueryPool, count: u32) -> (vk::Result, Vec<QueryResult>) {
        let mut results = vec![QueryResult::default(); count as usize];
        // SAFETY: the bytes of numbers, which may hold any bits.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                results.as_mut_ptr().cast::<u8>(),
                size_of_val(results.as_slice()),
            )
        };
        let result = self.device.get_logical().get_query_results(
            pool,
            0,
            count,
            bytes,
            size_of::<QueryResult>() as u64,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
        );
        (result, results)
    }

    fn to_ms(&self, begin: u64, end: u64) -> f64 {
        self.ticks_to_ms(timestamp_delta(begin, end, self.trace_timestamp_bits))
    }

    fn ticks_to_ms(&self, ticks: u64) -> f64 {
        ticks as f64 * f64::from(self.trace_timestamp_period) / 1e6
    }

    /// Logs the sampled frame's GPU time by render pass (the 16 most expensive). Each pass is
    /// timed from the end of the one before it, so compute and copies between them count with it.
    /// MoltenVK samples timestamps only at Metal encoder boundaries, so this is the finest split
    /// it gives.
    fn report_pass_times(
        &self,
        data: &mut WorkerData,
        submission_begin: &[u64],
        submission_end: &[u64],
    ) {
        if self.trace_pass_pool.is_null() {
            return;
        }
        let count = std::mem::take(&mut data.trace_pass_count);
        let results = if count == 0 {
            Vec::new()
        } else {
            let (result, results) = self.query_results(*self.trace_pass_pool, count);
            if result != vk::Result::SUCCESS {
                return;
            }
            results
        };
        struct Segment<'a> {
            ms: f64,
            pass: &'a PassTrace,
            tail: bool,
        }
        let mut segments = Vec::new();
        let mut total_ms = 0.0;
        let mut next = 0;
        for submission in 0..submission_end.len() {
            let mut previous = submission_begin[submission];
            while next < count as usize
                && data.trace_pass_items[next].submission as usize == submission
            {
                let [timestamp, available] = results[next];
                let pass = &data.trace_pass_items[next];
                next += 1;
                if available == 0 {
                    continue;
                }
                let ms = self.to_ms(previous, timestamp);
                segments.push(Segment { ms, pass, tail: false });
                total_ms += ms;
                previous = timestamp;
            }
            let ms = self.to_ms(previous, submission_end[submission]);
            segments.push(Segment { ms, pass: &data.trace_pass_tails[submission], tail: true });
            total_ms += ms;
        }
        segments.sort_by(|a, b| b.ms.total_cmp(&a.ms));
        log_info!(
            "Frame trace gpu_passes renderer_frame={} passes={count}{} timed_ms={total_ms:.3}",
            data.trace_sample_frame,
            if count == TRACE_MAX_PASSES { " (full)" } else { "" }
        );
        for Segment { ms, pass, tail } in segments.iter().take(16) {
            let mut shaders = String::new();
            for shader in &pass.shaders[..pass.num_shaders as usize] {
                if !shaders.is_empty() {
                    shaders.push(',');
                }
                shaders += &format!("s{}:{:016x}", shader.stage, shader.hash);
                if shader.fragment_hash != 0 {
                    shaders += &format!("+s5:{:016x}", shader.fragment_hash);
                }
            }
            let what = if *tail {
                "after the last pass".to_string()
            } else {
                format!("pass {}x{}", pass.extent.width, pass.extent.height)
            };
            log_info!(
                "Frame trace gpu_pass {ms:.3}ms submission={} {what} draws={} dispatches={} shaders={shaders} \
                 untracked_uses={}",
                pass.submission,
                pass.draws,
                pass.dispatches,
                pass.untracked_uses
            );
        }
    }

    fn report_work_times(&self, data: &mut WorkerData) {
        let count = std::mem::take(&mut data.trace_work_count);
        if count == 0 {
            return;
        }
        let (result, results) = self.query_results(*self.trace_work_pool, count * 2);
        if result != vk::Result::SUCCESS {
            return;
        }
        #[derive(Clone, Copy, Default)]
        struct Totals {
            total_ms: f64,
            max_ms: f64,
            count: u32,
            max_size: [u32; 3],
        }
        let mut by_shaders: BTreeMap<(u64, u64), Totals> = BTreeMap::new();
        let mut total_ms = 0.0;
        for (item, result) in data.trace_work_items.iter().zip(results.chunks_exact(2)) {
            if result[0][1] == 0 || result[1][1] == 0 {
                continue;
            }
            let ms = self.to_ms(result[0][0], result[1][0]);
            let totals = by_shaders.entry((item.hash, item.fragment_hash)).or_default();
            totals.total_ms += ms;
            totals.count += 1;
            if ms > totals.max_ms {
                totals.max_ms = ms;
                totals.max_size = item.size;
            }
            total_ms += ms;
        }
        let mut sorted: Vec<((u64, u64), Totals)> = by_shaders.into_iter().collect();
        sorted.sort_by(|a, b| b.1.total_ms.total_cmp(&a.1.total_ms));
        sorted.truncate(8);
        let mut slowest = String::new();
        for ((hash, fragment_hash), totals) in &sorted {
            slowest += &if *fragment_hash == 0 {
                format!(" s6:{hash:016x}")
            } else {
                format!(" s1:{hash:016x}+s5:{fragment_hash:016x}")
            };
            slowest += &format!(
                "={:.3}ms/{}x(max {:.3}ms size {}x{}x{})",
                totals.total_ms,
                totals.count,
                totals.max_ms,
                totals.max_size[0],
                totals.max_size[1],
                totals.max_size[2]
            );
        }
        log_info!(
            "Frame trace gpu_work renderer_frame={} timed={count} timed_sum_ms={total_ms:.3} slowest:{slowest}",
            data.trace_sample_frame
        );
    }

    /// Worker thread, run by a marker: writes its timestamp while a sampled submission records.
    fn trace_site(&self, cmdbuf: CommandBuffer, file: &'static str, line: u32) {
        if !self.trace_gpu_recording() || self.trace_site_pool.is_null() {
            return;
        }
        let data = &mut *lock(&self.data);
        if data.trace_site_count > TRACE_MAX_SITES {
            return;
        }
        // One query past the sites marks where commands stop having markers (no file), so
        // every traced site keeps only its own time.
        let (file, line) =
            if data.trace_site_count == TRACE_MAX_SITES { (None, 0) } else { (Some(file), line) };
        data.trace_site_items[data.trace_site_count as usize] =
            SiteTrace { file, line, submission: data.trace_gpu_count };
        cmdbuf.write_timestamp(
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            *self.trace_site_pool,
            data.trace_site_count,
        );
        data.trace_site_count += 1;
    }

    /// Logs the sampled frame's GPU time by recording site (the 25 most expensive), given each
    /// submission's begin and end timestamps.
    fn report_site_times(
        &self,
        data: &WorkerData,
        submission_begin: &[u64],
        submission_end: &[u64],
    ) {
        let count = data.trace_site_count;
        if count == 0 || submission_begin.is_empty() {
            return;
        }
        let (result, results) = self.query_results(*self.trace_site_pool, count);
        if result != vk::Result::SUCCESS {
            return;
        }
        #[derive(Clone, Copy, Default)]
        struct Totals {
            ms: f64,
            max_ms: f64,
            count: u32,
        }
        // Keyed by file name and line. Line 0 is the submission start entry.
        type SiteKey = (&'static str, u32);
        const AFTER_THE_LIMIT: SiteKey = ("(after the marker limit)", 0);
        let mut by_site: BTreeMap<SiteKey, Totals> = BTreeMap::new();
        let mut total_ms = 0.0;
        let mut add = |site: SiteKey, ms: f64| {
            let totals = by_site.entry(site).or_default();
            totals.ms += ms;
            totals.max_ms = totals.max_ms.max(ms);
            totals.count += 1;
            total_ms += ms;
        };
        let count = count as usize;
        let mut previous_submission = u32::MAX;
        for i in 0..count {
            let site = data.trace_site_items[i];
            let submission = site.submission as usize;
            if submission >= submission_end.len() || results[i][1] == 0 {
                continue;
            }
            if site.submission != previous_submission {
                // Upload command buffer and anything before the first marker of the submission.
                let ms = self.to_ms(submission_begin[submission], results[i][0]);
                add(("(submission start/uploads)", 0), ms);
                previous_submission = site.submission;
            }
            let next_in_submission = i + 1 < count
                && data.trace_site_items[i + 1].submission == site.submission
                && results[i + 1][1] != 0;
            let end =
                if next_in_submission { results[i + 1][0] } else { submission_end[submission] };
            let ms = self.to_ms(results[i][0], end);
            add(site.file.map_or(AFTER_THE_LIMIT, |file| (file_name(file), site.line)), ms);
        }
        // Submissions after the one that ran out of markers have none: all of their time goes to the
        // same entry.
        let full = count > TRACE_MAX_SITES as usize;
        if full {
            let first = data.trace_site_items[TRACE_MAX_SITES as usize].submission as usize + 1;
            for s in first..submission_end.len() {
                add(AFTER_THE_LIMIT, self.to_ms(submission_begin[s], submission_end[s]));
            }
        }
        let mut sorted: Vec<(SiteKey, Totals)> = by_site.into_iter().collect();
        sorted.sort_by(|a, b| b.1.ms.total_cmp(&a.1.ms));
        log_info!(
            "Frame trace gpu_sites renderer_frame={} markers={count}{} attributed_ms={total_ms:.3} sites={}",
            data.trace_sample_frame,
            if full { " (full)" } else { "" },
            sorted.len()
        );
        for ((file, line), totals) in sorted.iter().take(25) {
            let site = if *line == 0 { (*file).to_string() } else { format!("{file}:{line}") };
            log_info!(
                "Frame trace gpu_site {:.3}ms {}x max {:.3}ms {site}",
                totals.ms,
                totals.count,
                totals.max_ms
            );
        }
    }

    fn trace_gpu_submission(&self, data: &mut WorkerData) {
        if data.trace_gpu_pending && !self.report_gpu_submissions(data) {
            return;
        }
        if !data.trace_gpu_sampling || data.trace_gpu_count == TRACE_MAX_SUBMISSIONS {
            return;
        }
        let trace_cmdbuf = self.ensure_upload_command_buffer_locked(data, false);
        trace_cmdbuf.reset_query_pool(*self.trace_query_pool, data.trace_gpu_count * 2, 2);
        if data.trace_gpu_count == 0 && self.trace_work_pool.is_some() {
            // Draws are timed inside render passes, where queries cannot be reset.
            trace_cmdbuf.reset_query_pool(*self.trace_work_pool, 0, TRACE_MAX_WORK * 2);
        }
        if data.trace_gpu_count == 0 && self.trace_site_pool.is_some() {
            trace_cmdbuf.reset_query_pool(*self.trace_site_pool, 0, TRACE_MAX_SITES + 1);
            data.trace_site_count = 0;
        }
        if data.trace_gpu_count == 0 && self.trace_pass_pool.is_some() {
            trace_cmdbuf.reset_query_pool(*self.trace_pass_pool, 0, TRACE_MAX_PASSES);
            data.trace_pass_count = 0;
            data.trace_pass = PassTrace::default();
        }
        trace_cmdbuf.write_timestamp(
            vk::PipelineStageFlags::TOP_OF_PIPE,
            *self.trace_query_pool,
            data.trace_gpu_count * 2,
        );
        self.trace_gpu_recording.store(true, Ordering::Relaxed);
    }

    /// The first half of `TraceGpuSubmission`: reads the pending sample. False where C++ returns, as its results are not
    /// there yet.
    fn report_gpu_submissions(&self, data: &mut WorkerData) -> bool {
        self.master_semaphore.refresh();
        if !self.master_semaphore.is_free(data.trace_gpu_tick) {
            return false;
        }
        let count = data.trace_gpu_count as usize;
        let (result, results) =
            self.query_results(*self.trace_query_pool, data.trace_gpu_count * 2);
        if result == vk::Result::NOT_READY {
            return false;
        }
        if result != vk::Result::SUCCESS {
            log_warning!("GPU timestamp disabled: query result {}", result.as_raw());
            data.trace_gpu_failed = true;
            return false;
        }
        let bits = self.trace_timestamp_bits;
        let mut total_ms = 0.0;
        let mut slowest = [(0.0_f64, 0_usize); 4];
        // Each submission's start and end, in ticks after the first one started.
        let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(count);
        for (i, result) in results.chunks_exact(2).enumerate() {
            if result[0][1] == 0 || result[1][1] == 0 {
                return false;
            }
            let ticks = timestamp_delta(result[0][0], result[1][0], bits);
            let duration_ms = self.ticks_to_ms(ticks);
            total_ms += duration_ms;
            if duration_ms >= 10.0 && duration_ms > slowest[3].0 {
                slowest[3] = (duration_ms, i);
                slowest.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
            }
            let start = timestamp_delta(results[0][0], result[0][0], bits);
            intervals.push((start, start + ticks));
        }
        // Busy time is the union of the submissions: idle gaps between them are not counted,
        // and overlapping submissions are counted once.
        intervals.sort_unstable();
        let mut busy_ticks = 0;
        let (mut busy_start, mut busy_end) = intervals[0];
        for &(start, end) in &intervals {
            if start > busy_end {
                busy_ticks += busy_end - busy_start;
                busy_start = start;
            }
            busy_end = busy_end.max(end);
        }
        busy_ticks += busy_end - busy_start;
        let busy_ms = self.ticks_to_ms(busy_ticks);
        if data.trace_gpu_publish && data.trace_gpu_skipped == 0 {
            *lock(&self.gpu_busy) = Some(GpuBusySample { ms: busy_ms, taken: Instant::now() });
        }
        let span_ms = if data.trace_gpu_skipped == 0 {
            self.to_ms(results[0][0], results[count * 2 - 1][0])
        } else {
            -1.0
        };
        if dkb_frame_trace::enabled() {
            log_info!(
                "Frame trace gpu_frame renderer_frame={} last_submission_tick={} gpu_frame_span_ms={span_ms:.3} \
                 gpu_submission_sum_ms={total_ms:.3} gpu_busy_ms={busy_ms:.3} measured_submissions={} \
                 dropped_submissions={} valid_bits={bits} period_ns={}",
                data.trace_sample_frame,
                data.trace_gpu_tick,
                data.trace_gpu_count,
                data.trace_gpu_skipped,
                self.trace_timestamp_period
            );
        }
        for &(duration_ms, index) in &slowest {
            if duration_ms < 10.0 || !dkb_frame_trace::enabled() {
                continue;
            }
            let work = &data.trace_submissions[index];
            let shaders: Vec<String> = work.shaders[..work.num_shaders as usize]
                .iter()
                .map(|shader| format!("s{}:{:016x}", shader.stage, shader.hash))
                .collect();
            log_info!(
                "Frame trace gpu_submission renderer_frame={} tick={} gpu_ms={duration_ms:.3} draw_attempts={} \
                 dispatch_attempts={} shaders={} untracked_uses={}",
                data.trace_sample_frame,
                work.tick,
                work.draw_attempts,
                work.dispatch_attempts,
                shaders.join(","),
                work.untracked_uses
            );
        }
        self.report_work_times(data);
        if data.trace_gpu_skipped == 0 {
            let submission_begin: Vec<u64> = results.iter().step_by(2).map(|r| r[0]).collect();
            let submission_end: Vec<u64> =
                results.iter().skip(1).step_by(2).map(|r| r[0]).collect();
            self.report_site_times(data, &submission_begin, &submission_end);
            self.report_pass_times(data, &submission_begin, &submission_end);
        }
        data.trace_site_count = 0;
        data.trace_pass_count = 0;
        data.trace_gpu_tick = 0;
        data.trace_gpu_count = 0;
        data.trace_gpu_skipped = 0;
        data.trace_gpu_pending = false;
        data.trace_gpu_rate.next = Some(Instant::now() + Duration::from_secs(1));
        true
    }

    /// The command that `Scheduler::SubmitExecution` records.
    fn submit(
        &self,
        cmdbuf: CommandBuffer,
        signal_semaphore: vk::Semaphore,
        wait_semaphore: vk::Semaphore,
        signal_value: u64,
    ) {
        let mut upload_handle = vk::CommandBuffer::null();
        {
            let data = &mut *lock(&self.data);
            if data.upload_cmdbuf_active {
                let upload_cmdbuf = data.current_upload_cmdbuf;
                if data.upload_cmdbuf_has_writes {
                    let write_barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                        );
                    upload_cmdbuf.pipeline_barrier_memory(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::DependencyFlags::empty(),
                        &write_barrier,
                    );
                }
                upload_cmdbuf.end().expect("vkEndCommandBuffer");
                upload_handle = *upload_cmdbuf;
                data.upload_cmdbuf_active = false;
                data.upload_cmdbuf_has_writes = false;
            }
            if self.trace_gpu_recording() {
                cmdbuf.write_timestamp(
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    *self.trace_query_pool,
                    data.trace_gpu_count * 2 + 1,
                );
                let index = data.trace_gpu_count as usize;
                data.trace_gpu_tick = signal_value;
                data.trace_work.tick = signal_value;
                data.trace_submissions[index] = data.trace_work;
                if self.trace_pass_pool.is_some() {
                    data.trace_pass.submission = data.trace_gpu_count;
                    data.trace_pass_tails[index] = data.trace_pass;
                }
                data.trace_gpu_count += 1;
                self.trace_gpu_recording.store(false, Ordering::Relaxed);
            } else if data.trace_gpu_sampling {
                data.trace_gpu_skipped += 1;
            }
            if self.trace_work_pool.is_some() {
                data.trace_work = SubmissionTrace::default();
                data.trace_pass = PassTrace::default();
            }
        }
        cmdbuf.end().expect("vkEndCommandBuffer");

        if let Some(on_submit) = &mut *lock(&self.on_submit) {
            on_submit();
        }

        let _submit = lock(&self.submit_mutex);
        match self.master_semaphore.submit_queue(
            cmdbuf,
            upload_handle,
            signal_semaphore,
            wait_semaphore,
            signal_value,
        ) {
            vk::Result::SUCCESS => self.note_queue_submitted(signal_value),
            vk::Result::ERROR_DEVICE_LOST => {
                self.note_queue_submitted(signal_value);
                self.device.report_loss();
            }
            result => panic!("vkQueueSubmit: {result}"),
        }
        let data = &mut *lock(&self.data);
        if data.trace_frame_end != 0 {
            if data.trace_gpu_sampling {
                data.trace_gpu_pending = true;
                data.trace_gpu_sampling = false;
                // A start mark while sampling means the end mark was lost: the sample spans
                // more than one frame.
                data.trace_gpu_publish = data.trace_frame_mark != FrameMark::Start;
            }
            if self.trace_query_pool.is_some()
                && !data.trace_gpu_failed
                && !data.trace_gpu_pending
                && data.trace_frame_mark != FrameMark::End
                && data.trace_gpu_rate.ready(Instant::now())
            {
                data.trace_sample_frame = data.trace_frame_end + 1;
                data.trace_gpu_sampling = true;
            }
            data.trace_frame_end = 0;
        }
    }
}

/// What `queue_mutex` guards.
#[derive(Default)]
struct WorkQueue {
    work_queue: VecDeque<CommandChunk>,
    /// The worker is waiting for work
    worker_waiting: bool,
    /// Threads waiting for `work_queue` to be empty
    empty_waiters: u32,
    /// `std::stop_token` of the worker
    stop: bool,
}

/// What the recording thread and the worker hand to each other.
#[derive(Default)]
struct Work {
    queue_mutex: Mutex<WorkQueue>,
    work_cv: Condvar,
    empty_cv: Condvar,
    execution_mutex: Mutex<()>,
    /// `chunk_reserve`, with its `reserve_mutex`
    chunk_reserve: Mutex<Vec<CommandChunk>>,
}

struct State {
    renderpass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    render_area: vk::Extent2D,
    graphics_pipeline: *const GraphicsPipeline,
    is_rescaling: bool,
    rescaling_defined: bool,
    mesh_layout: bool,
    needs_state_enable_refresh: bool,
    descriptor_buffer_chunk: u32,
    descriptor_buffer_bound: bool,
    rescaling_words_valid: bool,
    rescaling_words_stages: vk::ShaderStageFlags,
    rescaling_words: [u32; 6],
    bindless_graphics_bound: bool,
    bindless_compute_bound: bool,
    bindless_graphics_bda: u64,
    bindless_compute_bda: u64,
}

#[derive(Clone, Copy)]
struct DeferredClear {
    framebuffer: *const Framebuffer,
    color_clear_mask: u32,
    color_values: [vk::ClearValue; 8],
    depth_stencil: bool,
    depth_stencil_value: vk::ClearValue,
}

impl Default for DeferredClear {
    fn default() -> Self {
        Self {
            framebuffer: std::ptr::null(),
            color_clear_mask: 0,
            color_values: [vk::ClearValue::default(); 8],
            depth_stencil: false,
            depth_stencil_value: vk::ClearValue::default(),
        }
    }
}

/// A command `hoist` places at an earlier point of the command buffer.
pub type HoistedCommand = Box<dyn FnOnce(CommandBuffer) + Send>;
type HoistSlot = Arc<Mutex<Vec<HoistedCommand>>>;

/// `GpuSplit::RenderThreadOn()` (gpu_split.cpp:162): the setting `render_thread` (settings.h:795), which is on by default, or
/// NX2EMU_RENDER_FOLLOWER. Without the split no such thread starts, and what is left of it is the buffer arena.
fn render_thread_on() -> bool {
    render_switch("NX2EMU_RENDER_FOLLOWER")
}

/// `GpuSplit::RenderSwitch`: on unless the variable begins with 0
fn render_switch(name: &str) -> bool {
    std::env::var(name).map_or(true, |value| !value.starts_with('0'))
}

/// The scheduler abstracts command buffer and fence management with an interface that's able to do
/// OpenGL-like operations on Vulkan command buffers.
pub struct Scheduler {
    pub submit_mutex: Arc<Mutex<()>>,

    last_flush: Option<Instant>,
    next_idle_gpu_check: Option<Instant>,
    flush_pending: Arc<AtomicBool>,
    split_active: bool,
    /// `open_hoist_slot`'s slot, while `hoist` may still add to it (only the recording thread
    /// touches it: it is dropped before its chunk goes to the worker).
    hoist_slot: Option<HoistSlot>,
    /// `render_pass_serial` of the pass the slot precedes
    hoist_pass_serial: u64,
    /// `record_serial` right after the slot was recorded
    hoist_record_serial: u64,
    /// The pass after the slot has not begun yet
    hoist_awaits_pass: bool,
    /// Commands recorded
    record_serial: u64,
    /// `record_serial` at the last flush or finish
    submitted_serial: u64,
    recording_chunk: u64,

    device: Arc<Device>,
    render_recorders: bool,
    buffer_arena: bool,
    /// What plays the commands of the buffer cache runtime's [`BufferArena`](super::vk_buffer_arena::BufferArena).
    pub(super) arena_player: Option<Box<ArenaPlayer>>,
    /// Whether it has queued commands (`BufferArena::pending`)
    pub(super) arena_pending: bool,

    master_semaphore: Arc<MasterSemaphore>,
    fragment_barrier: FragmentBarrierState,
    render_pass_has_stores: bool,
    render_pass_used_xfb: bool,
    compute_writes_pending: bool,
    render_pass_serial: u64,

    upload_batch: UploadBatch,
    uploads_pending: bool,

    gpu_busy_marks: AtomicU32,

    query_cache: Option<QuerySegments>,
    /// A framebuffer takes the variants of its render pass from here, which C++ reaches through the framebuffer.
    render_pass_cache: RenderPassCache,

    deferred_clear: DeferredClear,

    /// There is always one, except while `dispatch_work` changes it.
    chunk: Option<CommandChunk>,

    state: State,
    recording_epoch: u64,

    num_renderpass_images: u32,
    renderpass_images: [vk::Image; 9],
    renderpass_image_ranges: [vk::ImageSubresourceRange; 9],

    worker: Arc<WorkerState>,
    work: Arc<Work>,
    worker_thread: Option<JoinHandle<()>>,

    frame_pacer: FramePacer,
}

// SAFETY: the pointers in it are the framebuffer of a deferred clear and the bound pipeline. Both belong to the caches of the
// rasterizer, which has the scheduler too and moves between threads with it.
unsafe impl Send for Scheduler {}

impl Scheduler {
    #[must_use]
    pub fn new(device: &Arc<Device>, state_tracker: &mut StateTracker) -> Self {
        let master_semaphore = Arc::new(MasterSemaphore::new(device));
        let submit_mutex = Arc::new(Mutex::new(()));
        let worker = Arc::new(WorkerState::new(device, &master_semaphore, &submit_mutex));
        let render_recorders = render_thread_on() && Self::device_supports_render_follower(device);
        let mut this = Self {
            submit_mutex,
            last_flush: None,
            next_idle_gpu_check: None,
            flush_pending: Arc::new(AtomicBool::new(false)),
            split_active: false,
            hoist_slot: None,
            hoist_pass_serial: 0,
            hoist_record_serial: 0,
            hoist_awaits_pass: false,
            record_serial: 0,
            submitted_serial: 0,
            recording_chunk: 0,
            device: Arc::clone(device),
            render_recorders,
            buffer_arena: render_recorders && render_switch("NX2EMU_BUFFER_ARENA"),
            arena_player: None,
            arena_pending: false,
            master_semaphore,
            fragment_barrier: FragmentBarrierState::default(),
            render_pass_has_stores: false,
            render_pass_used_xfb: false,
            compute_writes_pending: false,
            render_pass_serial: 0,
            upload_batch: UploadBatch::default(),
            uploads_pending: false,
            gpu_busy_marks: AtomicU32::new(0),
            query_cache: None,
            render_pass_cache: RenderPassCache::new(device),
            deferred_clear: DeferredClear::default(),
            chunk: None,
            state: State {
                renderpass: vk::RenderPass::null(),
                framebuffer: vk::Framebuffer::null(),
                render_area: vk::Extent2D::default(),
                graphics_pipeline: std::ptr::null(),
                is_rescaling: false,
                rescaling_defined: false,
                mesh_layout: false,
                needs_state_enable_refresh: false,
                descriptor_buffer_chunk: 0,
                descriptor_buffer_bound: false,
                rescaling_words_valid: false,
                rescaling_words_stages: vk::ShaderStageFlags::empty(),
                rescaling_words: [0; 6],
                bindless_graphics_bound: false,
                bindless_compute_bound: false,
                bindless_graphics_bda: 0,
                bindless_compute_bda: 0,
            },
            recording_epoch: 0,
            num_renderpass_images: 0,
            renderpass_images: [vk::Image::null(); 9],
            renderpass_image_ranges: [vk::ImageSubresourceRange::default(); 9],
            worker,
            work: Arc::default(),
            worker_thread: None,
            frame_pacer: FramePacer::default(),
        };

        this.acquire_new_chunk();
        this.worker.allocate_worker_command_buffer();
        let (work, worker) = (Arc::clone(&this.work), Arc::clone(&this.worker));
        this.worker_thread = Some(
            std::thread::Builder::new()
                .name("VulkanWorker".into())
                .spawn(move || {
                    nx2_types::affinity::pin_vulkan_worker();
                    // An exception that leaves a thread ends the program in C++.
                    if catch_unwind(AssertUnwindSafe(|| Self::worker_thread(&work, &worker)))
                        .is_err()
                    {
                        std::process::abort();
                    }
                })
                .expect("the Vulkan worker thread"),
        );
        this
    }

    #[must_use]
    pub fn device_supports_render_follower(device: &Device) -> bool {
        device.get_driver_id() != vk::DriverId::AMD_PROPRIETARY
            && !device.is_molten_vk()
            && device.is_host_query_reset_supported()
    }

    /// Every entry point: plays the buffer commands this thread queued (`BufferArena`), so they keep their place before what
    /// follows. C++ waits for the draw packet that the render thread records first, which without the split there is not.
    pub fn join_recorders(&mut self) {
        if self.arena_pending {
            ArenaPlayer::play_pending(self);
        }
    }

    #[must_use]
    pub fn render_recorders_enabled(&self) -> bool {
        self.render_recorders
    }

    #[must_use]
    pub fn buffer_arena_enabled(&self) -> bool {
        self.buffer_arena
    }

    /// What the worker thread has of the scheduler, for a recorded command to hold.
    #[must_use]
    pub fn worker_state(&self) -> Arc<WorkerState> {
        Arc::clone(&self.worker)
    }

    /// The render pass cache that deferred clears take their render passes from, shared with the rasterizer's.
    pub fn set_render_pass_cache(&mut self, render_pass_cache: &RenderPassCache) {
        self.render_pass_cache = render_pass_cache.clone();
    }

    /// Sends the current execution context to the GPU.
    #[track_caller]
    pub fn flush(&mut self, state_tracker: &mut StateTracker) -> u64 {
        self.flush_semaphores(state_tracker, vk::Semaphore::null(), vk::Semaphore::null())
    }

    /// `Flush(signal_semaphore, wait_semaphore)`
    #[track_caller]
    pub fn flush_semaphores(
        &mut self,
        state_tracker: &mut StateTracker,
        signal_semaphore: vk::Semaphore,
        wait_semaphore: vk::Semaphore,
    ) -> u64 {
        self.join_recorders();
        let location = Location::caller();
        if self.state.renderpass != vk::RenderPass::null() {
            count_render_pass_end(location);
        }
        count_profile_site("Submits", location, 1);
        // When flushing, we only send data to the worker thread; no waiting is necessary.
        let signal_value = self.submit_execution(state_tracker, signal_semaphore, wait_semaphore);
        self.allocate_new_context();
        self.submitted_serial = self.record_serial;
        self.last_flush = Some(Instant::now());
        self.flush_pending.store(false, Ordering::Release);
        signal_value
    }

    /// Counts buffer copies recorded into the frame's command buffer, by site (GPU profile).
    #[track_caller]
    pub fn count_copy(copies: u64) {
        count_profile_site("In-frame copies", Location::caller(), copies);
    }

    /// Counts an upload that waits in the batch until the next recorded command (GPU profile).
    #[track_caller]
    pub fn count_batched_upload() {
        count_profile_site("Batched uploads", Location::caller(), 1);
    }

    /// Counts a flush skipped because nothing was recorded (GPU profile).
    pub fn count_skipped_flush() {
        if nx2_profile::enabled() {
            G_PROFILE_SKIPPED_FLUSHES.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn count_profile_site(
        kind: &'static str,
        location: &'static Location<'static>,
        amount: u64,
    ) {
        count_profile_site(kind, location, amount);
    }

    /// Enables or disables deferred submission batching for the split GPU back thread.
    pub const fn set_split_active(&mut self, active: bool) {
        self.split_active = active;
    }

    /// Whether a deferred submission is waiting to be flushed.
    #[must_use]
    pub fn has_flush_pending(&self) -> bool {
        self.flush_pending.load(Ordering::Acquire)
    }

    /// Shared handle to the deferred-flush flag for lock-free checks from `GPUBack` and front.
    #[must_use]
    pub fn flush_pending_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.flush_pending)
    }

    #[inline]
    fn fence_flush_interval_us() -> i64 {
        const DEFAULT_FENCE_FLUSH_US: i64 = 100;
        static INTERVAL_US: LazyLock<i64> = LazyLock::new(|| {
            std::env::var("NX2EMU_FENCE_FLUSH_US")
                .ok()
                .and_then(|value| value.parse::<i64>().ok())
                .unwrap_or(DEFAULT_FENCE_FLUSH_US)
        });
        *INTERVAL_US
    }

    /// On the split GPU thread, a fence or a command list copy submits only if the last
    /// submission is older than a window; otherwise it goes with the next one. True when the flush
    /// was deferred.
    pub fn defer_flush(&mut self) -> bool {
        self.join_recorders();
        let interval_us = Self::fence_flush_interval_us();
        if interval_us <= 0 || !self.split_active {
            return false;
        }
        let within_window = self
            .last_flush
            .is_some_and(|last| last.elapsed() < Duration::from_micros(interval_us as u64));
        if !within_window {
            return false;
        }
        self.flush_pending.store(true, Ordering::Release);
        true
    }

    /// Submits deferred work (the split's back, from its idle hook).
    pub fn flush_deferred(&mut self, state_tracker: &mut StateTracker) {
        self.join_recorders();
        if self.flush_pending.load(Ordering::Acquire) {
            self.flush(state_tracker);
        }
    }

    /// Remaining duration before a pending deferred submission becomes due, or `None` when no
    /// deferred submission is queued (`Some(Duration::ZERO)` when already due).
    #[inline]
    #[must_use]
    pub fn deferred_flush_remaining(&self) -> Option<Duration> {
        if !self.flush_pending.load(Ordering::Acquire) {
            return None;
        }
        let interval_us = Self::fence_flush_interval_us();
        if interval_us <= 0 {
            return Some(Duration::ZERO);
        }
        let target = Duration::from_micros(interval_us as u64);
        Some(match self.last_flush {
            None => Duration::ZERO,
            Some(last) => target.saturating_sub(last.elapsed()),
        })
    }

    /// Whether a deferred submission exists and its batching window has elapsed.
    #[inline]
    #[must_use]
    pub fn is_deferred_flush_due(&self) -> bool {
        self.deferred_flush_remaining() == Some(Duration::ZERO)
    }

    /// Submits deferred work only if the deferred batching window has elapsed.
    pub fn flush_deferred_if_due(&mut self, state_tracker: &mut StateTracker) {
        if self.is_deferred_flush_due() {
            self.join_recorders();
            if self.flush_pending.load(Ordering::Acquire) {
                self.flush(state_tracker);
            }
        }
    }

    /// Whether the last submit is old enough, the GPU has completed it, and work is waiting
    /// outside a render pass. Called by the recording thread before starting a draw or dispatch,
    /// or after recording list copies.
    pub fn idle_gpu_awaits_work(&mut self, _pass_ending: bool) -> bool {
        // Keep an idle GPU fed without chopping high-draw-count frames into 50+ micro-submits/frame.
        const AGE: Duration = Duration::from_micros(400);
        // Never chop an active render pass (upstream `vk_scheduler.cpp:285`). A deferred clear
        // belongs to the next pass.
        if self.state.renderpass != vk::RenderPass::null()
            || !self.deferred_clear.framebuffer.is_null()
            || !self.recorded_since_submit()
        {
            return false;
        }
        let now = Instant::now();
        if self.last_flush.is_some_and(|last_flush| now - last_flush < AGE)
            || self.next_idle_gpu_check.is_some_and(|next| now < next)
        {
            return false;
        }
        // Rate-limit refresh attempts while the GPU stays busy.
        self.next_idle_gpu_check = Some(now + AGE);
        let last_submitted = self.current_tick() - 1;
        if !self.is_free(last_submitted) {
            self.master_semaphore.refresh();
        }
        self.is_free(last_submitted)
    }

    /// Threads other than the split's back: waits until tick is submitted. False only when the back thread
    /// is not running, so nothing will submit it: the caller then submits it itself.
    ///
    /// Without the split no such thread runs, so this is the answer of `vk_scheduler.cpp:312`.
    #[must_use]
    pub fn wait_submitted(&self, tick: u64) -> bool {
        self.is_submitted(tick)
    }

    /// Whether everything up to tick has been handed to the worker for submission.
    #[must_use]
    pub fn is_submitted(&self, tick: u64) -> bool {
        tick < self.master_semaphore.current_tick()
    }

    /// Sends the current execution context to the GPU and waits for it to complete.
    #[track_caller]
    pub fn finish(&mut self, state_tracker: &mut StateTracker) {
        self.finish_semaphores(state_tracker, vk::Semaphore::null(), vk::Semaphore::null());
    }

    /// `Finish(signal_semaphore, wait_semaphore)`
    #[track_caller]
    pub fn finish_semaphores(
        &mut self,
        state_tracker: &mut StateTracker,
        signal_semaphore: vk::Semaphore,
        wait_semaphore: vk::Semaphore,
    ) {
        self.join_recorders();
        let location = Location::caller();
        if self.state.renderpass != vk::RenderPass::null() {
            count_render_pass_end(location);
        }
        count_profile_site("Submits", location, 1);
        // When finishing, we need to wait for the submission to have executed on the device.
        let presubmit_tick = self.current_tick();
        let profile = nx2_profile::enabled();
        let start = if profile { nx2_profile::now() } else { 0 };
        self.submit_execution(state_tracker, signal_semaphore, wait_semaphore);
        self.wait(state_tracker, presubmit_tick);
        self.allocate_new_context();
        self.submitted_serial = self.record_serial;
        self.last_flush = Some(Instant::now());
        self.flush_pending.store(false, Ordering::Release);
        if profile {
            G_PROFILE_FINISHES.fetch_add(1, Ordering::Relaxed);
            G_PROFILE_FINISH_NS.fetch_add(nx2_profile::now() - start, Ordering::Relaxed);
        }
    }

    /// Waits for the worker thread to finish executing everything. After this function returns it's
    /// safe to touch worker resources.
    pub fn wait_worker(&mut self) {
        self.join_recorders();
        self.dispatch_work();

        // Ensure the queue is drained.
        {
            let mut queue = lock(&self.work.queue_mutex);
            if !queue.work_queue.is_empty() {
                queue.empty_waiters += 1;
                while !queue.work_queue.is_empty() {
                    queue = self.work.empty_cv.wait(queue).unwrap_or_else(PoisonError::into_inner);
                }
                queue.empty_waiters -= 1;
            }
        }

        // Now wait for execution to finish.
        drop(lock(&self.work.execution_mutex));
    }

    /// Keeps the worker from executing chunks while the lock is held. Take it before `submit_mutex`.
    #[must_use]
    pub fn pause_worker(&mut self) -> MutexGuard<'_, ()> {
        self.join_recorders();
        lock(&self.work.execution_mutex)
    }

    /// GPU thread, once per present: the frame-end mark this present gets. `NX2EMU_FRAME_TRACE`
    /// marks every present; otherwise only the two presents after `request_gpu_busy_sample`.
    #[must_use]
    pub fn next_frame_mark(&mut self) -> FrameMark {
        self.join_recorders();
        if dkb_frame_trace::enabled() {
            return FrameMark::Both;
        }
        let marks = self.gpu_busy_marks.load(Ordering::Relaxed);
        if marks == 0
            || self
                .gpu_busy_marks
                .compare_exchange(marks, marks - 1, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return FrameMark::None;
        }
        if marks == 2 { FrameMark::Start } else { FrameMark::End }
    }

    pub fn mark_frame_end(&mut self, frame: u64, mark: FrameMark) {
        self.join_recorders();
        let worker = self.worker_state();
        self.record(move |_cmdbuf| {
            let mut data = lock(&worker.data);
            data.trace_frame_end = frame;
            data.trace_frame_mark = mark;
        });
    }

    /// Any thread: asks for one host GPU timestamp sample of the frame after the next present.
    pub fn request_gpu_busy_sample(&self) {
        self.gpu_busy_marks.store(2, Ordering::Relaxed);
    }

    /// Host GPU busy time of the last sampled frame, `None` when none was taken in 3 s.
    #[must_use]
    pub fn gpu_busy_ms(&self) -> Option<f64> {
        lock(&self.worker.gpu_busy)
            .as_ref()
            .filter(|gpu_busy| gpu_busy.taken.elapsed() <= Duration::from_secs(3))
            .map(|gpu_busy| gpu_busy.ms)
    }

    #[inline(always)]
    #[must_use]
    pub fn has_trace_work_pool(&self) -> bool {
        !self.worker.trace_work_pool.is_null()
    }

    #[inline(always)]
    pub fn trace_graphics_pipeline(&mut self, hashes: &[u64; 6]) {
        if self.worker.trace_work_pool.is_null() {
            return;
        }
        self.join_recorders();
        let hashes = *hashes;
        self.record_with_worker(move |_cmdbuf, worker| worker.trace_graphics_pipeline(&hashes));
    }

    #[inline(always)]
    pub fn trace_compute_pipeline(&mut self, hash: u64) {
        if self.worker.trace_work_pool.is_null() {
            return;
        }
        self.join_recorders();
        self.record_with_worker(move |_cmdbuf, worker| worker.trace_compute_pipeline(hash));
    }

    /// Call outside a render pass, right before requesting one: leaves a slot at this point of the
    /// command buffer. While the pass that begins next stays the active one, `hoist` runs commands
    /// at the slot, before that pass, so they need not end it.
    pub fn open_hoist_slot(&mut self) {
        self.join_recorders();
        self.hoist_slot = None;
        self.hoist_awaits_pass = false;
        if self.state.renderpass != vk::RenderPass::null() {
            return;
        }
        let slot = HoistSlot::default();
        let commands = Arc::clone(&slot);
        self.record(move |cmdbuf| {
            for command in std::mem::take(&mut *lock(&commands)) {
                command(cmdbuf);
            }
        });
        // Assigned after `record`: a full chunk makes it dispatch, which drops the previous slot.
        self.hoist_slot = Some(slot);
        self.hoist_record_serial = self.record_serial;
        self.hoist_awaits_pass = true;
    }

    /// Drops the slot: what is recorded next may write what a hoisted command would read.
    pub fn close_hoist_slot(&mut self) {
        self.join_recorders();
        self.hoist_slot = None;
    }

    /// Whether a draw to `framebuffer` continues the active render pass instead of beginning one.
    fn continues_active_pass(&self, framebuffer: &Framebuffer) -> bool {
        // A draw continues the active pass whenever the same framebuffer and area are bound. The
        // render-pass *variant* (a deferred clear's loadOp=CLEAR form) is only meaningful at begin -
        // loadOps are applied once, and the base/variant passes are render-pass-compatible (only
        // loadOp/storeOp differ). Comparing the exact handle here made every draw after a deferred
        // clear restart the pass and re-LOAD what was just CLEARed (~118 MB of attachment traffic per
        // world-target turn). The framebuffer handle already fixes the attachment structure and key,
        // so it is the correct identity to compare.
        let render_area = framebuffer.render_area();
        self.state.renderpass != vk::RenderPass::null()
            && framebuffer.handle() == self.state.framebuffer
            && render_area.width == self.state.render_area.width
            && render_area.height == self.state.render_area.height
    }

    /// Whether a command can run at the slot instead of here: the pass that began after the slot
    /// is still the active one, a draw to `framebuffer` continues it, and nothing that drops the
    /// slot happened (the pass ended, a draw in it writes buffers or images or captures transform
    /// feedback, or the slot's commands went to the worker thread). The caller answers for the
    /// command not reading what that pass renders.
    #[must_use]
    pub fn can_hoist(&mut self, framebuffer: &Framebuffer) -> bool {
        self.join_recorders();
        self.hoist_slot.is_some()
            && !self.hoist_awaits_pass
            && self.render_pass_serial == self.hoist_pass_serial
            && !std::ptr::eq(self.deferred_clear.framebuffer, framebuffer)
            && self.continues_active_pass(framebuffer)
    }

    /// Runs `command` at the slot. Only right after `can_hoist` returned true.
    pub fn hoist(&mut self, command: impl FnOnce(CommandBuffer) + Send + 'static) {
        let slot = self.hoist_slot.as_ref().expect("a hoist slot");
        lock(slot).push(Box::new(command));
    }

    /// Whether a slot is open at all (cheap; `can_hoist` decides for a given draw).
    #[must_use]
    pub fn has_hoist_slot(&mut self) -> bool {
        self.join_recorders();
        self.hoist_slot.is_some()
    }

    /// Sends currently recorded work to the worker thread.
    pub fn dispatch_work(&mut self) {
        self.join_recorders();
        // The worker runs the slot's commands from here on.
        self.hoist_slot = None;
        if self.uploads_pending {
            // The worker must receive everything recorded so far.
            self.flush_uploads(Location::caller());
        }
        if let Some(chunk) = self.chunk.take_if(|chunk| !chunk.empty()) {
            // Waking the worker is a system call (~2% of the GPU thread at one dispatch per 8
            // draws): skip it while the worker is still busy, it pops the queue before waiting.
            let wake = {
                let mut queue = lock(&self.work.queue_mutex);
                queue.work_queue.push_back(chunk);
                queue.worker_waiting
            };
            if wake {
                self.work.work_cv.notify_one();
            }
            self.acquire_new_chunk();
        }
    }

    /// Identifies commands the recording thread still owns, not the Vulkan submission tick.
    #[must_use]
    pub fn recording_chunk(&self) -> u64 {
        self.recording_chunk
    }

    /// Consecutive in-order staging uploads share barriers until their destinations overlap,
    /// a source depends on a pending copy, or the batch is full. Call outside a render pass.
    pub fn record_upload(&mut self, src: vk::Buffer, dst: vk::Buffer, copies: &[vk::BufferCopy]) {
        self.join_recorders();
        // Check each region so even a single upload larger than the capacity stays bounded, and
        // overlapping regions within that upload cannot enter the same batch.
        for copy in copies {
            let region = std::slice::from_ref(copy);
            if self.uploads_pending && !self.upload_batch.can_add(src, dst, region) {
                self.flush_uploads(Location::caller());
            }
            self.upload_batch.add(src, dst, region);
            self.uploads_pending = true;
        }
    }

    /// Records pending uploads before another command, worker handoff, or submission tick.
    /// `location` is the command that needs them first.
    fn flush_uploads(&mut self, location: &'static Location<'static>) {
        // A batch is recorded at the first command after its uploads: on MoltenVK one blit encoder.
        count_profile_site("Upload batches recorded before", location, 1);
        self.uploads_pending = false;
        let mut batch = std::mem::take(&mut self.upload_batch);
        self.record_with_two_arrays_at(
            &batch.copies,
            &batch.groups,
            |cmdbuf: CommandBuffer, copies: &[vk::BufferCopy], groups: &[Group]| {
                UploadBatch::record(cmdbuf, copies, groups);
            },
            location,
        );
        batch.copies.clear();
        batch.groups.clear();
        self.upload_batch = batch;
    }

    /// Begins a render pass for the given framebuffer, optionally with clear values.
    fn begin_render_pass_impl(
        &mut self,
        framebuffer: &Framebuffer,
        renderpass: vk::RenderPass,
        clear_values: &[vk::ClearValue],
    ) {
        if nx2_profile::enabled() {
            G_PROFILE_RENDERPASSES.fetch_add(1, Ordering::Relaxed);
        }
        let framebuffer_handle = framebuffer.handle();
        let render_area = framebuffer.render_area();
        self.render_pass_serial += 1;
        if self.hoist_awaits_pass {
            self.hoist_awaits_pass = false;
            if self.record_serial == self.hoist_record_serial && !self.uploads_pending {
                self.hoist_pass_serial = self.render_pass_serial;
            } else {
                // Something else was recorded, or an upload batched, between the slot and this pass.
                self.hoist_slot = None;
            }
        }
        self.state.renderpass = renderpass;
        self.state.framebuffer = framebuffer_handle;
        self.state.render_area = render_area;

        let clear_value_count = clear_values.len().min(9);
        let mut values = [vk::ClearValue::default(); 9];
        values[..clear_value_count].copy_from_slice(&clear_values[..clear_value_count]);
        let after_compute = std::mem::take(&mut self.compute_writes_pending);
        self.record(move |cmdbuf| {
            let mut renderpass_bi = vk::RenderPassBeginInfo::default()
                .render_pass(renderpass)
                .framebuffer(framebuffer_handle)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: render_area,
                });
            if clear_value_count != 0 {
                renderpass_bi = renderpass_bi.clear_values(&values[..clear_value_count]);
            }
            if after_compute {
                // Draws read compute output as indirect arguments, vertices and resources; nothing
                // else orders those reads after the dispatch.
                let compute_to_graphics = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
                cmdbuf.pipeline_barrier_memory(
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::ALL_GRAPHICS,
                    vk::DependencyFlags::empty(),
                    &compute_to_graphics,
                );
            }
            cmdbuf.begin_render_pass(&renderpass_bi, vk::SubpassContents::INLINE);
        });
        self.num_renderpass_images = framebuffer.num_images();
        self.renderpass_images = *framebuffer.images();
        self.renderpass_image_ranges = *framebuffer.image_ranges();
        framebuffer.mark_resolve_shadows_up_to_date();
    }

    /// If a deferred clear is pending.
    fn realize_deferred_clear(&mut self) {
        if self.deferred_clear.framebuffer.is_null() {
            return;
        }
        let dc = std::mem::take(&mut self.deferred_clear);
        // SAFETY: as in C++, the texture cache calls `flush_deferred_clear` before the framebuffer can move or go.
        let framebuffer = unsafe { &*dc.framebuffer };

        let mut clear_values = [vk::ClearValue::default(); 9];
        let mut count = 0;
        let base = framebuffer.render_pass_key_base();
        for (color_format, color_value) in base.color_formats.iter().zip(&dc.color_values) {
            if *color_format == PixelFormat::Invalid {
                continue;
            }
            clear_values[count] = *color_value;
            count += 1;
        }
        if base.depth_format != PixelFormat::Invalid {
            clear_values[count] = dc.depth_stencil_value;
            count += 1;
        }
        let color_discard_mask =
            if framebuffer.discards_msaa_color() { dc.color_clear_mask } else { 0 };
        let depth_stencil_discard = dc.depth_stencil && framebuffer.discards_msaa_depth_stencil();
        let renderpass = framebuffer.render_pass_variant(
            &mut self.render_pass_cache,
            dc.color_clear_mask,
            dc.depth_stencil,
            color_discard_mask,
            depth_stencil_discard,
        );
        self.end_render_pass();
        self.begin_render_pass_impl(framebuffer, renderpass, &clear_values[..count]);
    }

    /// Realizes a deferred clear of another framebuffer.
    fn realize_other_deferred_clear(&mut self, framebuffer: &Framebuffer) {
        if !self.deferred_clear.framebuffer.is_null()
            && !std::ptr::eq(self.deferred_clear.framebuffer, framebuffer)
        {
            self.realize_deferred_clear();
            self.end_render_pass();
        }
    }

    /// Defers a full-attachment color clear so it becomes the next render pass.
    pub fn defer_color_clear(
        &mut self,
        state_tracker: &mut StateTracker,
        framebuffer: &Framebuffer,
        rt_slot: u32,
        value: vk::ClearValue,
    ) -> bool {
        self.join_recorders();
        if self.is_render_pass_active() {
            return false;
        }
        self.realize_other_deferred_clear(framebuffer);
        self.deferred_clear.framebuffer = framebuffer;
        self.deferred_clear.color_clear_mask |= 1 << rt_slot;
        self.deferred_clear.color_values[rt_slot as usize] = value;
        true
    }

    /// Defers a full depth/stencil clear so it becomes the next render pass.
    pub fn defer_depth_stencil_clear(
        &mut self,
        state_tracker: &mut StateTracker,
        framebuffer: &Framebuffer,
        value: vk::ClearValue,
    ) -> bool {
        self.join_recorders();
        if self.is_render_pass_active() {
            return false;
        }
        self.realize_other_deferred_clear(framebuffer);
        self.deferred_clear.framebuffer = framebuffer;
        self.deferred_clear.depth_stencil = true;
        self.deferred_clear.depth_stencil_value = value;
        true
    }

    /// Realizes any pending deferred clear before its framebuffer can be moved or freed.
    pub fn flush_deferred_clear(&mut self) {
        self.join_recorders();
        if self.deferred_clear.framebuffer.is_null() {
            return;
        }
        self.realize_deferred_clear();
        self.end_render_pass();
    }

    /// Requests to begin a renderpass.
    #[track_caller]
    pub fn request_renderpass(
        &mut self,
        state_tracker: &mut StateTracker,
        framebuffer: &Framebuffer,
    ) {
        self.join_recorders();
        if std::ptr::eq(self.deferred_clear.framebuffer, framebuffer) {
            self.realize_deferred_clear();
            return;
        }
        let renderpass = framebuffer.render_pass();
        if self.continues_active_pass(framebuffer) {
            return;
        }
        if self.state.renderpass != vk::RenderPass::null() {
            count_render_pass_end(Location::caller());
        }
        // Ends any active pass and realizes a deferred clear
        self.end_render_pass();
        self.begin_render_pass_impl(framebuffer, renderpass, &[]);
    }

    /// Requests the current execution context to be able to execute operations only allowed outside
    /// of a renderpass.
    #[track_caller]
    pub fn request_outside_render_pass_operation_context(&mut self) {
        self.request_outside_render_pass_operation_context_at(Location::caller());
    }

    /// The same with the place that asks
    pub(super) fn request_outside_render_pass_operation_context_at(
        &mut self,
        location: &'static Location<'static>,
    ) {
        self.join_recorders();
        if self.state.renderpass != vk::RenderPass::null() {
            count_render_pass_end(location);
        }
        self.end_render_pass();
    }

    pub fn defer_fragment_barrier(&mut self) {
        self.join_recorders();
        self.fragment_barrier.defer(self.state.renderpass != vk::RenderPass::null());
    }

    #[must_use]
    pub fn has_fragment_barrier(&mut self) -> bool {
        self.join_recorders();
        self.fragment_barrier.pending()
    }

    pub fn note_render_pass_stores(&mut self) {
        self.join_recorders();
        self.render_pass_has_stores = true;
        // A draw that writes buffers or images: a command hoisted over it could read them too
        // early.
        self.hoist_slot = None;
    }

    #[must_use]
    pub fn render_pass_has_stores(&mut self) -> bool {
        self.join_recorders();
        self.render_pass_has_stores
    }

    #[must_use]
    pub fn render_pass_used_xfb(&mut self) -> bool {
        self.join_recorders();
        self.render_pass_used_xfb
    }

    /// A dispatch was recorded: the next render pass must see what it wrote.
    pub fn note_compute_writes(&mut self) {
        self.join_recorders();
        self.compute_writes_pending = true;
    }

    /// Returns true when a render pass is currently active in the scheduler state.
    #[must_use]
    pub fn is_render_pass_active(&mut self) -> bool {
        self.join_recorders();
        self.state.renderpass != vk::RenderPass::null()
    }

    /// Without playing what is queued, for the buffer cache's side (`BufferArena::SideScope` in C++).
    #[must_use]
    pub fn has_active_render_pass_no_join(&self) -> bool {
        self.state.renderpass != vk::RenderPass::null()
    }

    #[must_use]
    pub fn is_between_render_passes(&mut self) -> bool {
        self.join_recorders();
        self.state.renderpass == vk::RenderPass::null() && self.deferred_clear.framebuffer.is_null()
    }

    /// Changes whenever a render pass begins or ends.
    #[must_use]
    pub fn render_pass_serial(&mut self) -> u64 {
        self.join_recorders();
        self.render_pass_serial
    }

    /// The graphics pipeline bound in the current command buffer, if the scheduler knows it.
    #[must_use]
    pub fn bound_graphics_pipeline(&mut self) -> *const GraphicsPipeline {
        self.join_recorders();
        self.state.graphics_pipeline
    }

    /// Update the pipeline to the current execution context.
    pub fn update_graphics_pipeline(
        &mut self,
        state_tracker: &mut StateTracker,
        pipeline: *const GraphicsPipeline,
    ) -> bool {
        self.join_recorders();
        // SAFETY: as in C++, the pipeline is null or one of the pipeline cache's, which it keeps.
        let extended = unsafe { pipeline.as_ref() }
            .map(|pipeline: &GraphicsPipeline| pipeline.uses_extended_dynamic_state());
        if self.state.graphics_pipeline == pipeline {
            if extended == Some(true) && self.state.needs_state_enable_refresh {
                state_tracker.invalidate_state_enable_flag();
                self.state.needs_state_enable_refresh = false;
            }
            return false;
        }

        self.state.graphics_pipeline = pipeline;

        match extended {
            None => {}
            Some(false) => self.state.needs_state_enable_refresh = true,
            Some(true) => {
                if self.state.needs_state_enable_refresh {
                    state_tracker.invalidate_state_enable_flag();
                    self.state.needs_state_enable_refresh = false;
                }
            }
        }

        true
    }

    /// Update the rescaling state. Returns true if the state has to be updated.
    pub fn update_rescaling(&mut self, is_rescaling: bool, mesh_layout: bool) -> bool {
        self.join_recorders();
        if self.state.rescaling_defined
            && is_rescaling == self.state.is_rescaling
            && mesh_layout == self.state.mesh_layout
        {
            return false;
        }
        self.state.rescaling_defined = true;
        self.state.is_rescaling = is_rescaling;
        self.state.mesh_layout = mesh_layout;
        true
    }

    /// Update the rescaling push-constant words. Returns true if `PushConstants` must be emitted.
    pub fn update_rescaling_words(
        &mut self,
        stages: vk::ShaderStageFlags,
        words: &[u32; 6],
        overwrites_offset_zero: bool,
    ) -> bool {
        self.join_recorders();
        if overwrites_offset_zero {
            self.state.rescaling_words_valid = false;
            return true;
        }
        if self.state.rescaling_words_valid
            && self.state.rescaling_words_stages == stages
            && self.state.rescaling_words == *words
        {
            return false;
        }
        self.state.rescaling_words_valid = true;
        self.state.rescaling_words_stages = stages;
        self.state.rescaling_words = *words;
        true
    }

    /// Returns true when the descriptor buffer chunk has to be bound into the command buffer.
    pub fn update_descriptor_buffer_chunk(&mut self, descriptor_chunk: u32) -> bool {
        self.join_recorders();
        if self.state.descriptor_buffer_bound
            && descriptor_chunk == self.state.descriptor_buffer_chunk
        {
            return false;
        }
        self.state.descriptor_buffer_bound = true;
        self.state.descriptor_buffer_chunk = descriptor_chunk;
        true
    }

    /// Marks the global bindless Set 0 and cached draw-table BDAs as disturbed (e.g. when a legacy
    /// pipeline or internal compute/blit pass binds its own descriptor set).
    pub fn invalidate_bindless(&mut self) {
        self.state.bindless_graphics_bound = false;
        self.state.bindless_compute_bound = false;
        self.state.bindless_graphics_bda = 0;
        self.state.bindless_compute_bda = 0;
    }

    /// Updates bindless graphics state. Returns `(needs_bind_set0, needs_push_bda)`.
    pub fn update_bindless_graphics(&mut self, bda: u64) -> (bool, bool) {
        self.join_recorders();
        let bind_set = !self.state.bindless_graphics_bound;
        let push_bda = bda != 0 && (bind_set || self.state.bindless_graphics_bda != bda);
        self.state.bindless_graphics_bound = true;
        if bda != 0 {
            self.state.bindless_graphics_bda = bda;
        }
        (bind_set, push_bda)
    }

    /// Updates bindless compute state. Returns `(needs_bind_set0, needs_push_bda)`.
    pub fn update_bindless_compute(&mut self, bda: u64) -> (bool, bool) {
        self.join_recorders();
        let bind_set = !self.state.bindless_compute_bound;
        let push_bda = bda != 0 && (bind_set || self.state.bindless_compute_bda != bda);
        self.state.bindless_compute_bound = true;
        if bda != 0 {
            self.state.bindless_compute_bda = bda;
        }
        (bind_set, push_bda)
    }

    /// Marks that the active render pass has enabled transform feedback.
    pub fn note_transform_feedback(&mut self) {
        self.render_pass_used_xfb = true;
    }

    /// Assigns the query cache.
    pub fn set_query_cache(&mut self, query_cache: QuerySegments) {
        self.query_cache = Some(query_cache);
    }

    /// Registers a callback to perform on queue submission.
    pub fn register_on_submit(&mut self, func: Box<dyn FnMut() + Send>) {
        *lock(&self.worker.on_submit) = Some(func);
    }

    fn worker_thread(work: &Work, worker: &WorkerState) {
        // `common/thread.cpp` sets this thread's nice value and binds it to processors (pin_gpu_threads, `settings.h:862`):
        // that belongs to the app, which places all threads together.
        loop {
            let chunk = {
                let mut queue = lock(&work.queue_mutex);

                // Wait for work.
                let mut chunk = loop {
                    // If we've been asked to stop, we're done.
                    if queue.stop {
                        return;
                    }
                    if let Some(chunk) = queue.work_queue.pop_front() {
                        if queue.empty_waiters != 0 && queue.work_queue.is_empty() {
                            work.empty_cv.notify_all();
                        }
                        break chunk;
                    }
                    queue.worker_waiting = true;
                    queue = work.work_cv.wait(queue).unwrap_or_else(PoisonError::into_inner);
                };
                queue.worker_waiting = false;

                // Exchange lock ownership so that we take the execution lock before
                // the queue lock goes out of scope. This allows us to force execution
                // to complete in the next step.
                let execution = lock(&work.execution_mutex);
                drop(queue);

                // Perform the work, tracking whether the chunk was a submission
                // before executing.
                let has_submit = chunk.has_submit();
                chunk.execute_all(worker.current_cmdbuf(), worker);

                // If the chunk was a submission, reallocate the command buffer.
                if has_submit {
                    worker.allocate_worker_command_buffer();
                }
                drop(execution);
                chunk
            };

            // Recycle the chunk back to the reserve.
            lock(&work.chunk_reserve).push(chunk);
        }
    }

    /// `NX2EMU_GPU_SITES`: before each recorded command, a marker that timestamps it in
    /// sampled submissions, so the frame's GPU time can be split by the code that recorded it.
    fn record_site_marker(&mut self, location: &'static Location<'static>) {
        self.record_with_worker_in_chunk(move |cmdbuf, worker| {
            worker.trace_site(cmdbuf, location.file(), location.line());
        });
    }

    /// What every kind of `Record` does first.
    fn before_record(&mut self, location: &'static Location<'static>) {
        self.join_recorders();
        if self.uploads_pending {
            // Pending uploads precede every other recorded command, including upload-buffer work.
            self.flush_uploads(location);
        }
        self.record_serial += 1;
        if dkb_frame_trace::gpu_sites_enabled() {
            self.record_site_marker(location);
        }
    }

    fn chunk(&mut self) -> &mut CommandChunk {
        self.chunk.as_mut().expect("a chunk")
    }

    fn record_in_chunk<T>(&mut self, command: T)
    where
        T: FnOnce(CommandBuffer) + Send + 'static,
    {
        if let Err(command) = self.chunk().record(command) {
            self.dispatch_work();
            // A command is smaller than an empty chunk.
            let _ = self.chunk().record(command);
        }
    }

    fn record_with_worker_in_chunk<T>(&mut self, command: T)
    where
        T: FnOnce(CommandBuffer, &WorkerState) + Send + 'static,
    {
        if let Err(command) = self.chunk().record_with_worker(command) {
            self.dispatch_work();
            // A command is smaller than an empty chunk.
            let _ = self.chunk().record_with_worker(command);
        }
    }

    /// Send work to a separate thread; the caller's place labels it in `NX2EMU_GPU_SITES`'s `gpu_site` log.
    #[track_caller]
    pub fn record<T>(&mut self, command: T)
    where
        T: FnOnce(CommandBuffer) + Send + 'static,
    {
        self.before_record(Location::caller());
        self.record_in_chunk(command);
    }

    /// Send work to the worker thread with `&WorkerState` passed directly (avoids cloning
    /// `Arc<WorkerState>` into the command chunk on every draw).
    #[track_caller]
    pub fn record_with_worker<T>(&mut self, command: T)
    where
        T: FnOnce(CommandBuffer, &WorkerState) + Send + 'static,
    {
        self.before_record(Location::caller());
        self.record_with_worker_in_chunk(command);
    }

    /// Send work that writes into the upload command buffer to the worker thread.
    #[track_caller]
    pub fn record_upload_buffer<T>(&mut self, command: T)
    where
        T: FnOnce(CommandBuffer) + Send + 'static,
    {
        self.record_with_worker(move |_cmdbuf, worker| {
            command(worker.ensure_upload_command_buffer(true));
        });
    }

    /// Send work to a separate thread with both the main and upload command buffers.
    #[track_caller]
    pub fn record_with_upload_buffer<T>(&mut self, command: T)
    where
        T: FnOnce(CommandBuffer, CommandBuffer) + Send + 'static,
    {
        self.record_with_worker(move |cmdbuf, worker| {
            command(cmdbuf, worker.ensure_upload_command_buffer(true));
        });
    }

    /// Record a command alongside a trivially-copyable array allocated inline inside the chunk.
    ///
    /// `command` gets the array when it runs, where C++ has it built by a function that gets the array.
    #[track_caller]
    pub fn record_with_array<T, F>(&mut self, items: &[T], command: F)
    where
        T: Copy + Send + 'static,
        F: FnOnce(CommandBuffer, &[T]) + Send + 'static,
    {
        self.before_record(Location::caller());
        let mut command = command;
        if size_of_val(items) <= 0x4000 {
            command = match self.chunk().record_with_span(items, command) {
                Ok(()) => return,
                Err(command) => command,
            };
            self.dispatch_work();
            command = match self.chunk().record_with_span(items, command) {
                Ok(()) => return,
                Err(command) => command,
            };
        }
        let fallback = items.to_vec();
        self.record_in_chunk(move |cmdbuf| command(cmdbuf, &fallback));
    }

    /// Record a command alongside two trivially-copyable arrays allocated inline inside the chunk.
    #[track_caller]
    pub fn record_with_two_arrays<T1, T2, F>(&mut self, items1: &[T1], items2: &[T2], command: F)
    where
        T1: Copy + Send + 'static,
        T2: Copy + Send + 'static,
        F: FnOnce(CommandBuffer, &[T1], &[T2]) + Send + 'static,
    {
        self.record_with_two_arrays_at(items1, items2, command, Location::caller());
    }

    fn record_with_two_arrays_at<T1, T2, F>(
        &mut self,
        items1: &[T1],
        items2: &[T2],
        mut command: F,
        location: &'static Location<'static>,
    ) where
        T1: Copy + Send + 'static,
        T2: Copy + Send + 'static,
        F: FnOnce(CommandBuffer, &[T1], &[T2]) + Send + 'static,
    {
        self.before_record(location);
        if size_of_val(items1) + size_of_val(items2) <= 0x4000 {
            command = match self.chunk().record_with_two_spans(items1, items2, command) {
                Ok(()) => return,
                Err(command) => command,
            };
            self.dispatch_work();
            command = match self.chunk().record_with_two_spans(items1, items2, command) {
                Ok(()) => return,
                Err(command) => command,
            };
        }
        let (fb1, fb2) = (items1.to_vec(), items2.to_vec());
        self.record_in_chunk(move |cmdbuf| command(cmdbuf, &fb1, &fb2));
    }

    /// Whether anything was recorded since the last flush or finish, or waits to be: batched
    /// uploads and a deferred clear reach the command buffer only at the next record or submit.
    #[must_use]
    pub fn recorded_since_submit(&mut self) -> bool {
        self.join_recorders();
        self.record_serial != self.submitted_serial
            || self.uploads_pending
            || !self.deferred_clear.framebuffer.is_null()
    }

    /// Whether the recording thread submitted `tick` within 20 ms.
    #[must_use]
    pub fn wait_for_submission(&self, tick: u64) -> bool {
        let deadline = Instant::now() + Duration::from_millis(20);
        while tick >= self.master_semaphore.current_tick() {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
        true
    }

    /// Whether any lent `BufferArena` commands are waiting to be flushed.
    #[must_use]
    #[inline]
    pub const fn has_pending_arena(&self) -> bool {
        self.arena_pending
    }

    /// Flushes any pending lent `BufferArena` commands before `GPUBack` begins collecting unlent
    /// packets so `ArenaPlayer::queued` and `ArenaClock` never run out of order.
    pub fn flush_pending_arena(&mut self) {
        if self.arena_pending {
            self.join_recorders();
            ArenaPlayer::play_pending(self);
        }
    }

    /// Plays an unlent packet's collected `BufferArena` commands on `GPURender` (`PlayCollected`).
    pub fn play_collected_arena(
        &mut self,
        commands: &crate::buffer_cache::command_arena::CommandArena,
        stamp: u64,
        ensure_vertex_mask: u32,
    ) {
        self.flush_pending_arena();
        self.join_recorders();
        ArenaPlayer::play_collected(self, commands, stamp, ensure_vertex_mask);
    }

    /// Extends a collected packet's mapped `ArenaClock` stamp after a mid-configure flush.
    pub fn extend_collected_stamp(&mut self, stamp: u64) {
        ArenaPlayer::extend_collected_stamp(self, stamp);
    }

    /// Rebinds vertex/index geometry if a command buffer flush occurred after `play_collected_arena`.
    pub fn rebind_collected_geometry(&mut self, ensure_vertex_mask: u32, is_indexed: bool) {
        self.join_recorders();
        ArenaPlayer::rebind_geometry_if_new_command_buffer(self, ensure_vertex_mask, is_indexed);
    }

    /// Returns the current command buffer tick.
    #[must_use]
    pub fn current_tick(&self) -> u64 {
        self.master_semaphore.current_tick()
    }

    /// Returns the last tick the GPU is known to have reached.
    #[must_use]
    pub fn known_gpu_tick(&self) -> u64 {
        self.master_semaphore.known_gpu_tick()
    }

    /// Changes whenever recorded command buffer state may have been reset (`invalidate_state`, the
    /// end of a render pass), so a binding recorded at the same epoch is still bound.
    #[must_use]
    pub fn recording_epoch(&mut self) -> u64 {
        self.join_recorders();
        self.recording_epoch
    }

    /// Returns true when a tick has been triggered by the GPU.
    #[must_use]
    pub fn is_free(&self, tick: u64) -> bool {
        self.master_semaphore.is_free(tick)
    }

    pub fn wait(&mut self, state_tracker: &mut StateTracker, tick: u64) {
        if tick == 0 {
            return;
        }
        if tick >= self.master_semaphore.current_tick() {
            self.flush(state_tracker);
        }
        self.master_semaphore.wait(tick);
    }

    /// `Wait(tick, target_fps, may_flush, game_frame_presents)`
    ///
    /// Waits for the swapchain image's previous GPU use, optionally pacing frames. The async
    /// present thread passes `may_flush = false`: flushing from there records
    /// into the current chunk while that thread does (corrupt command buffers, crashes). They
    /// wait for the recording thread to submit the tick instead, and give up after 20 ms (it may
    /// be waiting for them).
    /// `target_fps` paces presents in game frames; `game_frame_presents` is how many presents show the
    /// current one (see [`FramePacer`]).
    pub fn wait_paced(
        &mut self,
        state_tracker: &mut StateTracker,
        tick: u64,
        target_fps: f64,
        may_flush: bool,
        game_frame_presents: u32,
    ) {
        let trace = dkb_frame_trace::enabled() && target_fps > 0.0;
        let trace_start = Instant::now();
        if tick > 0 {
            let sample = self.master_semaphore.begin_wait_sample(tick);
            let can_wait = may_flush || self.wait_for_submission(tick);
            if can_wait {
                self.wait(state_tracker, tick);
            }
            self.master_semaphore.end_wait_sample_timed_out(
                sample,
                tick,
                WaitSource::Swapchain,
                !can_wait,
            );
        }
        let trace_waited = Instant::now();
        let ms = |time: Duration| time.as_secs_f64() * 1e3;
        let mut trace_requested_ms = 0.0;
        let mut trace_sleep_ms = 0.0;
        let mut trace_slept_ms = 0.0;
        if SPEED_LIMIT_ENABLED && target_fps > 0.0 {
            let now = Instant::now();
            if let Some(target_time) = self.frame_pacer.next(now, target_fps, game_frame_presents) {
                const SPIN_TAIL: Duration = Duration::from_millis(1);
                let sleep_time = target_time - now;
                trace_requested_ms = ms(sleep_time);
                if sleep_time > SPIN_TAIL * 2 {
                    trace_sleep_ms = ms(sleep_time - SPIN_TAIL);
                    let sleep_start = Instant::now();
                    std::thread::sleep(sleep_time - SPIN_TAIL);
                    trace_slept_ms = ms(sleep_start.elapsed());
                }
                while Instant::now() < target_time {
                    std::thread::yield_now();
                }
            }
        }
        if trace {
            thread_local! {
                static RATE: std::cell::Cell<RateLimit> = std::cell::Cell::default();
            }
            let end = Instant::now();
            let mut rate = RATE.get();
            if rate.ready(end) {
                log_info!(
                    "Frame trace host_pace target_fps={target_fps} enabled={SPEED_LIMIT_ENABLED} may_flush={may_flush} \
                     cpu_wait_wall_ms={:.3} pace_requested_ms={trace_requested_ms:.3} \
                     sleep_requested_ms={trace_sleep_ms:.3} sleep_actual_wall_ms={trace_slept_ms:.3} \
                     pace_actual_wall_ms={:.3}",
                    ms(trace_waited - trace_start),
                    ms(end - trace_waited)
                );
            }
            RATE.set(rate);
        }
    }

    /// Returns the master timeline semaphore.
    #[must_use]
    pub fn get_master_semaphore(&self) -> &Arc<MasterSemaphore> {
        &self.master_semaphore
    }

    fn submit_execution(
        &mut self,
        state_tracker: &mut StateTracker,
        signal_semaphore: vk::Semaphore,
        wait_semaphore: vk::Semaphore,
    ) -> u64 {
        if self.uploads_pending {
            // Keep the copies in the tick that protects their staging regions and buffer lifetimes.
            self.flush_uploads(Location::caller());
        }
        if nx2_profile::enabled() {
            G_PROFILE_SUBMITS.fetch_add(1, Ordering::Relaxed);
            report_submit_counts();
        }
        self.end_pending_operations();
        self.invalidate_state(state_tracker);

        let signal_value = self.master_semaphore.next_tick();
        let worker = self.worker_state();
        self.record(move |cmdbuf| {
            worker.submit(cmdbuf, signal_semaphore, wait_semaphore, signal_value);
        });
        self.chunk().mark_submit();
        self.dispatch_work();
        signal_value
    }

    fn allocate_new_context(&mut self) {
        // Enable counters once again. These are disabled when a command buffer is finished.
    }

    /// Invalidates current command buffer state except for render passes
    pub fn invalidate_state(&mut self, state_tracker: &mut StateTracker) {
        self.join_recorders();
        self.recording_epoch += 1;
        self.state.graphics_pipeline = std::ptr::null();
        self.state.rescaling_defined = false;
        self.state.rescaling_words_valid = false;
        self.state.descriptor_buffer_bound = false;
        self.state.bindless_graphics_bound = false;
        self.state.bindless_compute_bound = false;
        self.state.bindless_graphics_bda = 0;
        self.state.bindless_compute_bda = 0;
        state_tracker.invalidate_command_buffer_state();
    }

    fn end_pending_operations(&mut self) {
        // Pause, don't reset: a submission can land between a guest's counter reset and its report,
        // and resetting here would drop the samples counted so far (the report then reads too low).
        // Tests submit compute passes with no query cache.
        if let Some(query_cache) = self.query_cache.clone() {
            query_cache.counter_close(self, QueryType::ZPassPixelCount64);
        }
        self.end_render_pass();
    }

    fn end_render_pass(&mut self) {
        self.realize_deferred_clear();
        if self.state.renderpass == vk::RenderPass::null() {
            return;
        }
        self.hoist_slot = None;
        self.recording_epoch += 1;
        // Compute dispatches or internal passes between render passes may push constants with
        // incompatible pipeline layouts, disturbing both graphics rescaling words and down_factor.
        self.state.rescaling_defined = false;
        self.state.rescaling_words_valid = false;
        self.state.bindless_graphics_bound = false;
        self.state.bindless_graphics_bda = 0;
        self.fragment_barrier.reset();
        self.render_pass_has_stores = false;
        self.render_pass_serial += 1;

        // Tests run the scheduler without a query cache.
        if let Some(query_cache) = self.query_cache.clone() {
            query_cache.counter_close(self, QueryType::StreamingByteCount);
            query_cache.counter_disable(self, QueryType::ZPassPixelCount64);
            query_cache.notify_segment_end(self);
        }

        let worker = self.worker_state();
        let render_area = self.state.render_area;
        let num_images = self.num_renderpass_images as usize;
        let images = self.renderpass_images;
        let ranges = self.renderpass_image_ranges;
        let has_transform_feedback =
            self.render_pass_used_xfb && self.device.is_ext_transform_feedback_supported();
        self.record(move |cmdbuf| {
            let mut barriers = [vk::ImageMemoryBarrier::default(); 9];
            for ((barrier, &image), &range) in
                barriers.iter_mut().zip(&images).zip(&ranges).take(num_images)
            {
                let is_color = range.aspect_mask.intersects(vk::ImageAspectFlags::COLOR);
                let is_depth_stencil = range
                    .aspect_mask
                    .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);

                let src_access = if is_color {
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                } else if is_depth_stencil {
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                } else {
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                };

                *barrier = vk::ImageMemoryBarrier::default()
                    .src_access_mask(src_access)
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    )
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range);
            }
            worker.trace_pass_end(cmdbuf, render_area);
            cmdbuf.end_render_pass();
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                PIPELINE_STAGE_GRAPHICS_COMPUTE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers[..num_images],
            );
            if has_transform_feedback {
                let xfb_output_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT)
                    .dst_access_mask(
                        vk::AccessFlags::VERTEX_ATTRIBUTE_READ | vk::AccessFlags::TRANSFER_READ,
                    );
                cmdbuf.pipeline_barrier_memory(
                    vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT,
                    vk::PipelineStageFlags::VERTEX_INPUT | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &xfb_output_barrier,
                );
            }
        });

        self.state.renderpass = vk::RenderPass::null();
        self.num_renderpass_images = 0;
        self.render_pass_used_xfb = false;
    }

    fn acquire_new_chunk(&mut self) {
        self.recording_chunk += 1;

        // If we don't have anything reserved, we need to make a new chunk.
        // Otherwise, we can just take from the reserve.
        let reserved = lock(&self.work.chunk_reserve).pop();
        self.chunk = Some(reserved.unwrap_or_else(CommandChunk::new));
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        // The buffer arena is gone before the scheduler in C++, and what it queued with it.
        self.arena_pending = false;
        let traced = self.worker.trace_query_pool.is_some();
        if traced {
            self.wait_worker();
        }
        lock(&self.work.queue_mutex).stop = true;
        self.work.work_cv.notify_all();
        if let Some(worker_thread) = self.worker_thread.take() {
            let _ = worker_thread.join();
        }
        let trace_gpu_tick = lock(&self.worker.data).trace_gpu_tick;
        if traced && trace_gpu_tick != 0 {
            self.master_semaphore.wait(trace_gpu_tick);
        }
    }
}
