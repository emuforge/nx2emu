//! `video_core/renderer_vulkan/vk_master_semaphore` (.h and .cpp) of Lichii, and in [`vk_wait_stall`] its `vk_wait_stall.h`.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! `Common::Nx2Activity` and `Tegra::Nx2PendingWake`, which this tells about ticks in C++, wake the threads of the split and the
//! overlay: they are left out with `GpuSplit`, and so are the zones of `Nx2Profile`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ash::vk;
use nx2_gpu::nx2::Semaphores;

use self::vk_wait_stall::WaitStall;
use crate::vulkan_common::vulkan_device::{Device, settings};
use crate::vulkan_common::vulkan_wrapper::{self as vkw, log_error, log_info, log_warning};

/// `video_core/renderer_vulkan/vk_wait_stall.h`
pub mod vk_wait_stall {
    use std::time::{Duration, Instant};

    /// How long a wait for the GPU runs before it is logged. Windows ends a device that does not answer
    /// in about 2 s (TDR), so a stall logged at 1 s is in the log before the loss.
    pub const WAIT_STALL_LOG_AFTER: Duration = Duration::from_millis(1000);

    /// One wait for a GPU tick, polled by the waiting thread each time its slice ends: reports once
    /// when the wait passes `WAIT_STALL_LOG_AFTER`, and once more with the total when it ends.
    pub struct WaitStall {
        began: Instant,
        reported: bool,
    }

    impl WaitStall {
        #[must_use]
        pub fn new(began: Instant) -> Self {
            Self { began, reported: false }
        }

        /// True the first time the wait has run for `WAIT_STALL_LOG_AFTER`.
        pub fn poll(&mut self, now: Instant) -> bool {
            if self.reported || now - self.began < WAIT_STALL_LOG_AFTER {
                return false;
            }
            self.reported = true;
            true
        }

        /// The total time of a wait that was reported; nothing for one that was not.
        #[must_use]
        pub fn end(&self, now: Instant) -> Option<Duration> {
            self.reported.then(|| now - self.began)
        }

        #[must_use]
        pub fn elapsed(&self, now: Instant) -> Duration {
            now - self.began
        }
    }
}

/// `VideoCommon::Nx2Profile`: whether `EDEN_NX2_GPU_PROFILE` asks for counts, and its clock.
pub mod nx2_profile {
    use std::sync::LazyLock;
    use std::time::Instant;

    static ENABLED: LazyLock<bool> = LazyLock::new(|| {
        std::env::var("EDEN_NX2_GPU_PROFILE")
            .is_ok_and(|value| !value.is_empty() && !value.starts_with('0'))
    });
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);

    pub fn enabled() -> bool {
        *ENABLED
    }

    /// Nanoseconds. Never 0, which stands for "not yet" with its users.
    pub fn now() -> u64 {
        START.elapsed().as_nanos() as u64 + 1
    }
}

const FENCE_RESERVE_SIZE: usize = 8;

/// Timeline waits wake this often to read the counter again and check the watchdog.
const WAIT_SLICE_NS: u64 = 250_000_000;

#[derive(Clone, Copy, Default)]
struct WaitTotals {
    waits: u64,
    submit_ns: i64,
    completion_ns: i64,
    unattributed: u64,
    unattributed_ns: i64,
    timeouts: u64,
    timeout_ns: i64,
}

const NO_TOTALS: WaitTotals = WaitTotals {
    waits: 0,
    submit_ns: 0,
    completion_ns: 0,
    unattributed: 0,
    unattributed_ns: 0,
    timeouts: 0,
    timeout_ns: 0,
};

static WAIT_TOTALS: Mutex<[WaitTotals; WaitSource::Count as usize]> =
    Mutex::new([NO_TOTALS; WaitSource::Count as usize]);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn steady_ns() -> i64 {
    nx2_profile::now() as i64
}

/// `EDEN_NX2_GPU_WATCHDOG=<seconds>`, at least 30; any other value means 45.
fn watchdog_from_environment() -> Duration {
    let Ok(value) = std::env::var("EDEN_NX2_GPU_WATCHDOG") else {
        return Duration::ZERO;
    };
    let seconds: u32 = value.parse().unwrap_or(45);
    Duration::from_secs(u64::from(seconds.max(30)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitSource {
    GuestRead,
    GpuSideWrite,
    Swapchain,
    Count,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WaitSample {
    begin_ns: i64,
    already_accepted: bool,
}

/// An atomic on its own cache line.
#[repr(align(64))]
struct Aligned<T>(T);

type Waitable = (u64, vkw::Fence);

/// What the thread that waits for submitted fences shares with the others.
struct Shared {
    /// Current known GPU tick.
    ///
    /// On their own cache lines: the GPU thread reads `current_tick` several times a draw, while
    /// threads refreshing `gpu_tick` would otherwise make each of those reads miss.
    gpu_tick: Aligned<AtomicU64>,
    /// Queue for the fences to be waited on by the wait thread.
    wait_queue: Mutex<VecDeque<Waitable>>,
    wait_cv: Condvar,
    /// Holds available fences for submission.
    free_queue: Mutex<VecDeque<vkw::Fence>>,
    /// `gpu_tick.wait` and `gpu_tick.notify_one`, which atomics do not have here.
    tick_mutex: Mutex<()>,
    tick_cv: Condvar,
    /// `Nx2PendingWake`: wakes `Front` immediately when `gpu_tick` advances past a pending copy tick.
    semaphores: OnceLock<Arc<Semaphores>>,
    /// `std::stop_token` of both threads.
    stop: AtomicBool,
}

struct AcceptanceStamp {
    tick: AtomicU64,
    ns: AtomicI64,
}

pub struct MasterSemaphore {
    device: Arc<Device>,
    /// Timeline semaphore.
    semaphore: Arc<vkw::Semaphore>,
    shared: Arc<Shared>,
    /// Current logical tick.
    current_tick: Aligned<AtomicU64>,
    /// Debug thread to workaround validation layer bugs.
    debug_thread: Option<JoinHandle<()>>,
    /// Helper thread that waits for submitted fences.
    wait_thread: Option<JoinHandle<()>>,
    /// `EDEN_NX2_GPU_WATCHDOG`: how long a timeline wait may see no progress on submitted work
    /// before the process ends; zero leaves it off.
    watchdog: Duration,
    /// Latest tick the driver accepted a submission for.
    accepted_tick: AtomicU64,
    recent_acceptances: [AcceptanceStamp; 256],
    accepted_ns: AtomicI64,
    /// Latest accepted submission that signals for a present.
    present_tick: AtomicU64,
    present_ns: AtomicI64,
    present_submits: AtomicU64,
}

const WAIT_STAGE_MASK: vk::PipelineStageFlags = vk::PipelineStageFlags::from_raw(
    vk::PipelineStageFlags::VERTEX_SHADER.as_raw()
        | vk::PipelineStageFlags::FRAGMENT_SHADER.as_raw()
        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT.as_raw(),
);

impl MasterSemaphore {
    #[must_use]
    pub fn new(device: &Arc<Device>) -> Self {
        let mut this = Self {
            device: Arc::clone(device),
            semaphore: Arc::default(),
            shared: Arc::new(Shared {
                gpu_tick: Aligned(AtomicU64::new(0)),
                wait_queue: Mutex::default(),
                wait_cv: Condvar::new(),
                free_queue: Mutex::default(),
                tick_mutex: Mutex::new(()),
                tick_cv: Condvar::new(),
                semaphores: OnceLock::new(),
                stop: AtomicBool::new(false),
            }),
            current_tick: Aligned(AtomicU64::new(1)),
            debug_thread: None,
            wait_thread: None,
            watchdog: watchdog_from_environment(),
            accepted_tick: AtomicU64::new(0),
            recent_acceptances: std::array::from_fn(|_| AcceptanceStamp {
                tick: AtomicU64::new(0),
                ns: AtomicI64::new(0),
            }),
            accepted_ns: AtomicI64::new(0),
            present_tick: AtomicU64::new(0),
            present_ns: AtomicI64::new(0),
            present_submits: AtomicU64::new(0),
        };
        if !device.has_timeline_semaphore() {
            let fence_ci = vk::FenceCreateInfo::default();
            lock(&this.shared.free_queue).extend(
                (0..FENCE_RESERVE_SIZE)
                    .map(|_| device.get_logical().create_fence(&fence_ci).expect("vkCreateFence")),
            );
            let shared = Arc::clone(&this.shared);
            this.wait_thread = Some(
                std::thread::Builder::new()
                    .name("VulkanFences".into())
                    .spawn(move || Self::wait_thread(&shared))
                    .expect("the thread that waits for fences"),
            );
            return this;
        }

        let mut semaphore_type_ci = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let semaphore_ci = vk::SemaphoreCreateInfo::default().push_next(&mut semaphore_type_ci);
        this.semaphore = Arc::new(
            device.get_logical().create_semaphore_ci(&semaphore_ci).expect("vkCreateSemaphore"),
        );
        if !this.watchdog.is_zero() {
            log_info!(
                "EDEN_NX2_GPU_WATCHDOG: closing after {} s without GPU progress",
                this.watchdog.as_secs()
            );
        }

        if !settings::RENDERER_DEBUG {
            return this;
        }
        // Validation layers have a bug where they fail to track resource usage when using timeline
        // semaphores and synchronizing with GetSemaphoreCounterValue. To workaround this issue, have
        // a separate thread waiting for each timeline semaphore value.
        let (semaphore, shared) = (Arc::clone(&this.semaphore), Arc::clone(&this.shared));
        this.debug_thread = Some(
            std::thread::Builder::new()
                .name("VulkanDebugWait".into())
                .spawn(move || {
                    let mut counter = 0;
                    while !shared.stop.load(Ordering::Acquire) {
                        if semaphore.wait(counter, 10_000_000).expect("vkWaitSemaphores") {
                            counter += 1;
                        }
                    }
                })
                .expect("the thread that waits for each tick"),
        );
        this
    }

    /// Registers the front-end `Semaphores` so GPU tick advances wake waiting command-list reads
    /// immediately (`Semaphores::on_gpu_tick`).
    pub fn set_semaphores(&self, semaphores: Arc<Semaphores>) {
        let _ = self.shared.semaphores.set(semaphores);
    }

    /// Returns the current logical tick.
    #[must_use]
    pub fn current_tick(&self) -> u64 {
        self.current_tick.0.load(Ordering::Acquire)
    }

    /// Returns the last known GPU tick.
    #[must_use]
    pub fn known_gpu_tick(&self) -> u64 {
        self.shared.gpu_tick.0.load(Ordering::Acquire)
    }

    /// Returns true when a tick has been hit by the GPU.
    #[must_use]
    pub fn is_free(&self, tick: u64) -> bool {
        self.known_gpu_tick() >= tick
    }

    /// Advance to the logical tick and return the old one
    pub fn next_tick(&self) -> u64 {
        self.current_tick.0.fetch_add(1, Ordering::Release)
    }

    /// Refresh the known GPU tick
    #[track_caller]
    pub fn refresh(&self) {
        if self.semaphore.is_null() {
            // If we don't support timeline semaphores, there's nothing to refresh
            return;
        }

        loop {
            let this_tick = self.shared.gpu_tick.0.load(Ordering::Acquire);
            let counter = match self.semaphore.get_counter() {
                Ok(counter) => counter,
                Err(vk::Result::ERROR_DEVICE_LOST) => self.device.report_loss(),
                Err(result) => panic!("vkGetSemaphoreCounterValue: {result}"),
            };
            // Unchanged: no store, which would take the cache line from the threads reading it.
            if counter <= this_tick {
                return;
            }
            if self
                .shared
                .gpu_tick
                .0
                .compare_exchange_weak(this_tick, counter, Ordering::Release, Ordering::Relaxed)
                .is_ok()
            {
                if let Some(semaphores) = self.shared.semaphores.get() {
                    semaphores.on_gpu_tick(counter);
                }
                return;
            }
        }
    }

    /// Waits for a tick to be hit on the GPU
    #[track_caller]
    pub fn wait(&self, tick: u64) {
        if self.semaphore.is_null() {
            // Fast check: already reached the requested tick?
            if self.is_free(tick) {
                return;
            }

            let mut guard = lock(&self.shared.tick_mutex);
            while !self.is_free(tick) {
                guard = self.shared.tick_cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
            }
            return;
        }

        // No need to wait if the GPU is ahead of the tick
        if self.is_free(tick) {
            return;
        }

        // Update the GPU tick and try again
        self.refresh();

        if self.is_free(tick) {
            return;
        }

        // Wait in slices: a driver that kills the channel may neither signal the timeline nor
        // return VK_ERROR_DEVICE_LOST from the wait (NVIDIA 580 after Xid 69 on Pascal, #2396).
        let mut last_known = self.known_gpu_tick();
        let mut last_progress = Instant::now();
        let mut stall = WaitStall::new(last_progress);
        let known_at_start = last_known;
        loop {
            match self.semaphore.wait(tick, WAIT_SLICE_NS) {
                Ok(true) => break,
                Ok(false) => {}
                Err(vk::Result::ERROR_DEVICE_LOST) => self.device.report_loss(),
                Err(result) => {
                    // The panic ends the process; say why first.
                    log_error!("Waiting for GPU tick {tick} failed: {result}");
                    panic!("vkWaitSemaphores: {result}");
                }
            }
            self.refresh();
            if self.is_free(tick) {
                break;
            }
            let now = Instant::now();
            if stall.poll(now) {
                self.log_stall(tick, known_at_start, stall.elapsed(now));
            }
            let known = self.known_gpu_tick();
            // Only accepted work counts: a tick still waiting to be submitted is not a GPU stall.
            if known != last_known || tick > self.accepted_tick.load(Ordering::Acquire) {
                last_known = known;
                last_progress = now;
                continue;
            }
            if !self.watchdog.is_zero() && now - last_progress >= self.watchdog {
                self.report_unresponsive(tick, now - last_progress);
            }
        }
        if let Some(total) = stall.end(Instant::now()) {
            self.refresh();
            log_warning!(
                "GPU wait for tick {tick} ended after {} ms; GPU now at tick {}",
                total.as_millis(),
                self.known_gpu_tick()
            );
        }

        self.refresh();
    }

    #[must_use]
    pub fn begin_wait_sample(&self, tick: u64) -> WaitSample {
        if !nx2_profile::enabled() || self.is_free(tick) {
            return WaitSample::default();
        }
        let already_accepted = self.accepted_tick.load(Ordering::Acquire) >= tick;
        WaitSample { begin_ns: steady_ns(), already_accepted }
    }

    pub fn end_wait_sample(&self, sample: WaitSample, tick: u64, source: WaitSource) {
        self.end_wait_sample_timed_out(sample, tick, source, false);
    }

    /// `EndWaitSample` with its last argument.
    pub fn end_wait_sample_timed_out(
        &self,
        sample: WaitSample,
        tick: u64,
        source: WaitSource,
        timed_out: bool,
    ) {
        if sample.begin_ns == 0 {
            return;
        }
        let end_ns = steady_ns();
        let elapsed_ns = end_ns - sample.begin_ns;
        let mut accepted_at = sample.begin_ns;
        if !timed_out && !sample.already_accepted {
            let stamp = &self.recent_acceptances[tick as usize % self.recent_acceptances.len()];
            if stamp.tick.load(Ordering::SeqCst) == tick {
                accepted_at = stamp.ns.load(Ordering::SeqCst);
                if stamp.tick.load(Ordering::SeqCst) != tick {
                    accepted_at = 0;
                }
            } else {
                accepted_at = 0;
            }
        }

        let mut wait_totals = lock(&WAIT_TOTALS);
        let totals = &mut wait_totals[source as usize];
        totals.waits += 1;
        if timed_out {
            totals.timeouts += 1;
            totals.timeout_ns += elapsed_ns;
        } else if accepted_at == 0 || accepted_at > end_ns {
            totals.unattributed += 1;
            totals.unattributed_ns += elapsed_ns;
        } else {
            let submit_ns = accepted_at.max(sample.begin_ns) - sample.begin_ns;
            totals.submit_ns += submit_ns;
            totals.completion_ns += elapsed_ns - submit_ns;
        }
    }

    pub fn report_wait_samples(seconds: f64) {
        let window =
            std::mem::replace(&mut *lock(&WAIT_TOTALS), [NO_TOTALS; WaitSource::Count as usize]);
        const NAMES: [&str; WaitSource::Count as usize] =
            ["guest readback", "GPU-side readback", "swapchain reuse"];
        let ms_per_second = |ns: i64| ns as f64 / 1e6 / seconds;
        for (name, totals) in NAMES.iter().zip(&window) {
            if totals.waits == 0 {
                continue;
            }
            log_info!(
                "Vulkan tick waits ({name}): {:.1}/s, pre-accept {:.2} ms/s, post-accept {:.2} ms/s, \
                 unattributed {:.1}/s ({:.2} ms/s), submission timeouts {:.1}/s ({:.2} ms/s)",
                totals.waits as f64 / seconds,
                ms_per_second(totals.submit_ns),
                ms_per_second(totals.completion_ns),
                totals.unattributed as f64 / seconds,
                ms_per_second(totals.unattributed_ns),
                totals.timeouts as f64 / seconds,
                ms_per_second(totals.timeout_ns)
            );
        }
    }

    /// Submits the device graphics queue, updating the tick as necessary
    pub fn submit_queue(
        &self,
        cmdbuf: vkw::CommandBuffer,
        upload_cmdbuf: vk::CommandBuffer,
        signal_semaphore: vk::Semaphore,
        wait_semaphore: vk::Semaphore,
        host_tick: u64,
    ) -> vk::Result {
        let result = if self.semaphore.is_some() {
            self.submit_queue_timeline(
                cmdbuf,
                upload_cmdbuf,
                signal_semaphore,
                wait_semaphore,
                host_tick,
            )
        } else {
            self.submit_queue_fence(
                cmdbuf,
                upload_cmdbuf,
                signal_semaphore,
                wait_semaphore,
                host_tick,
            )
        };
        if result == vk::Result::SUCCESS {
            let now = steady_ns();
            if nx2_profile::enabled() {
                let stamp =
                    &self.recent_acceptances[host_tick as usize % self.recent_acceptances.len()];
                stamp.tick.store(0, Ordering::SeqCst);
                stamp.ns.store(now, Ordering::SeqCst);
                stamp.tick.store(host_tick, Ordering::SeqCst);
            }
            self.accepted_ns.store(now, Ordering::Relaxed);
            self.accepted_tick.store(host_tick, Ordering::Release);
            if signal_semaphore != vk::Semaphore::null() {
                self.present_ns.store(now, Ordering::Relaxed);
                self.present_tick.store(host_tick, Ordering::Relaxed);
                self.present_submits.fetch_add(1, Ordering::Relaxed);
            }
        }
        result
    }

    fn submit_queue_timeline(
        &self,
        cmdbuf: vkw::CommandBuffer,
        upload_cmdbuf: vk::CommandBuffer,
        signal_semaphore: vk::Semaphore,
        wait_semaphore: vk::Semaphore,
        host_tick: u64,
    ) -> vk::Result {
        let timeline_semaphore = **self.semaphore;
        let has_upload = upload_cmdbuf != vk::CommandBuffer::null();
        let num_signal_semaphores = if signal_semaphore != vk::Semaphore::null() { 2 } else { 1 };
        let num_wait_semaphores = usize::from(wait_semaphore != vk::Semaphore::null());

        if self.device.has_synchronization2() {
            let cmdbuffer_infos = [
                vk::CommandBufferSubmitInfo::default().command_buffer(upload_cmdbuf),
                vk::CommandBufferSubmitInfo::default().command_buffer(*cmdbuf),
            ];
            let signal_infos = [
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(timeline_semaphore)
                    .value(host_tick)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(signal_semaphore)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            ];
            let wait_infos = [Self::wait_info(wait_semaphore)];
            let mut submit_info2 = vk::SubmitInfo2::default()
                .command_buffer_infos(&cmdbuffer_infos[usize::from(!has_upload)..])
                .signal_semaphore_infos(&signal_infos[..num_signal_semaphores]);
            if num_wait_semaphores != 0 {
                submit_info2 = submit_info2.wait_semaphore_infos(&wait_infos);
            }
            return self.device.get_graphics_queue().submit2(&[submit_info2], vk::Fence::null());
        }

        let signal_values = [host_tick, 0];
        let signal_semaphores = [timeline_semaphore, signal_semaphore];
        let cmdbuffers = [upload_cmdbuf, *cmdbuf];
        let wait_semaphores = [wait_semaphore];
        let wait_masks = [WAIT_STAGE_MASK];
        // dummy for binary wait
        let wait_zero = [0];
        let mut timeline_si = vk::TimelineSemaphoreSubmitInfo::default()
            .signal_semaphore_values(&signal_values[..num_signal_semaphores]);
        // Pointers must be null when the count is zero (best-practices)
        if num_wait_semaphores != 0 {
            timeline_si = timeline_si.wait_semaphore_values(&wait_zero);
        }
        let mut submit_info = vk::SubmitInfo::default()
            .push_next(&mut timeline_si)
            .command_buffers(&cmdbuffers[usize::from(!has_upload)..])
            .signal_semaphores(&signal_semaphores[..num_signal_semaphores]);
        if num_wait_semaphores != 0 {
            submit_info =
                submit_info.wait_semaphores(&wait_semaphores).wait_dst_stage_mask(&wait_masks);
        }

        self.device.get_graphics_queue().submit(&[submit_info], vk::Fence::null())
    }

    fn wait_info(wait_semaphore: vk::Semaphore) -> vk::SemaphoreSubmitInfo<'static> {
        vk::SemaphoreSubmitInfo::default()
            .semaphore(wait_semaphore)
            .stage_mask(vk::PipelineStageFlags2::from_raw(u64::from(WAIT_STAGE_MASK.as_raw())))
    }

    fn submit_queue_fence(
        &self,
        cmdbuf: vkw::CommandBuffer,
        upload_cmdbuf: vk::CommandBuffer,
        signal_semaphore: vk::Semaphore,
        wait_semaphore: vk::Semaphore,
        host_tick: u64,
    ) -> vk::Result {
        let has_upload = upload_cmdbuf != vk::CommandBuffer::null();
        let has_signal = signal_semaphore != vk::Semaphore::null();
        let has_wait = wait_semaphore != vk::Semaphore::null();
        let (fence, result);
        if self.device.has_synchronization2() {
            let cmdbuffer_infos = [
                vk::CommandBufferSubmitInfo::default().command_buffer(upload_cmdbuf),
                vk::CommandBufferSubmitInfo::default().command_buffer(*cmdbuf),
            ];
            let signal_infos = [vk::SemaphoreSubmitInfo::default()
                .semaphore(signal_semaphore)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let wait_infos = [Self::wait_info(wait_semaphore)];
            let mut submit_info2 = vk::SubmitInfo2::default()
                .command_buffer_infos(&cmdbuffer_infos[usize::from(!has_upload)..]);
            if has_wait {
                submit_info2 = submit_info2.wait_semaphore_infos(&wait_infos);
            }
            if has_signal {
                submit_info2 = submit_info2.signal_semaphore_infos(&signal_infos);
            }

            fence = self.get_free_fence();
            result = self.device.get_graphics_queue().submit2(&[submit_info2], *fence);
        } else {
            let wait_semaphores = [wait_semaphore];
            let wait_masks = [WAIT_STAGE_MASK];
            let signal_semaphores = [signal_semaphore];
            let cmdbuffers = [upload_cmdbuf, *cmdbuf];
            let mut submit_info =
                vk::SubmitInfo::default().command_buffers(&cmdbuffers[usize::from(!has_upload)..]);
            if has_wait {
                submit_info =
                    submit_info.wait_semaphores(&wait_semaphores).wait_dst_stage_mask(&wait_masks);
            }
            if has_signal {
                submit_info = submit_info.signal_semaphores(&signal_semaphores);
            }

            fence = self.get_free_fence();
            result = self.device.get_graphics_queue().submit(&[submit_info], *fence);
        }

        if result == vk::Result::SUCCESS {
            lock(&self.shared.wait_queue).push_back((host_tick, fence));
            self.shared.wait_cv.notify_one();
        }

        result
    }

    fn wait_thread(shared: &Shared) {
        while !shared.stop.load(Ordering::Acquire) {
            let (host_tick, fence) = {
                let mut wait_queue = lock(&shared.wait_queue);
                loop {
                    if shared.stop.load(Ordering::Acquire) {
                        return;
                    }
                    if let Some(waitable) = wait_queue.pop_front() {
                        break waitable;
                    }
                    wait_queue =
                        shared.wait_cv.wait(wait_queue).unwrap_or_else(PoisonError::into_inner);
                }
            };

            let _ = fence.wait(u64::MAX);
            fence.reset_fence().expect("vkResetFences");

            {
                let mut free_queue = lock(&shared.free_queue);
                free_queue.push_front(fence);
                let _guard = lock(&shared.tick_mutex);
                shared.gpu_tick.0.store(host_tick, Ordering::Release);
            }
            shared.tick_cv.notify_all();
            if let Some(semaphores) = shared.semaphores.get() {
                semaphores.on_gpu_tick(host_tick);
            }
        }
    }

    /// Milliseconds since a moment, or -1 when it has not come.
    fn ago_ms(now: i64, ns: &AtomicI64) -> i64 {
        let value = ns.load(Ordering::Acquire);
        if value == 0 { -1 } else { (now - value) / 1_000_000 }
    }

    /// Logs a timeline wait that has run for `WAIT_STALL_LOG_AFTER`, with the submit state around it.
    fn log_stall(&self, tick: u64, known_at_start: u64, elapsed: Duration) {
        let now = steady_ns();
        log_warning!(
            "GPU wait for tick {tick} has run {} ms; GPU at tick {} (was {known_at_start} when the wait \
             began), current tick {}, last accepted submit tick {} ({} ms ago), last submit that signals a \
             present tick {} ({} ms ago, {} so far)",
            elapsed.as_millis(),
            self.known_gpu_tick(),
            self.current_tick(),
            self.accepted_tick.load(Ordering::Acquire),
            Self::ago_ms(now, &self.accepted_ns),
            self.present_tick.load(Ordering::Acquire),
            Self::ago_ms(now, &self.present_ns),
            self.present_submits.load(Ordering::Acquire)
        );
    }

    /// Logs the stall and ends the process (`EDEN_NX2_GPU_WATCHDOG`).
    fn report_unresponsive(&self, tick: u64, stalled: Duration) -> ! {
        let now = steady_ns();
        log_error!(
            "GPU unresponsive: tick {tick} not reached after {} s without progress; GPU at tick {}, last \
             accepted submit tick {} ({} ms ago), last present submit tick {} ({} ms ago, {} present submits)",
            stalled.as_secs(),
            self.known_gpu_tick(),
            self.accepted_tick.load(Ordering::Acquire),
            Self::ago_ms(now, &self.accepted_ns),
            self.present_tick.load(Ordering::Acquire),
            Self::ago_ms(now, &self.present_ns),
            self.present_submits.load(Ordering::Acquire)
        );
        self.device.report_unresponsive()
    }

    fn get_free_fence(&self) -> vkw::Fence {
        if let Some(fence) = lock(&self.shared.free_queue).pop_back() {
            return fence;
        }
        self.device
            .get_logical()
            .create_fence(&vk::FenceCreateInfo::default())
            .expect("vkCreateFence")
    }
}

impl Drop for MasterSemaphore {
    /// The two `std::jthread`s ask their thread to stop and join it.
    fn drop(&mut self) {
        {
            let _guard = lock(&self.shared.wait_queue);
            self.shared.stop.store(true, Ordering::Release);
        }
        self.shared.wait_cv.notify_all();
        for thread in [self.wait_thread.take(), self.debug_thread.take()].into_iter().flatten() {
            let _ = thread.join();
        }
    }
}
