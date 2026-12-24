//! `video_core/shader_jobs` (.h and .cpp) of Lichii. The large stack for Apple's threads (shader_jobs.cpp:25-88) is the
//! stack size of every worker here.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::shader_environment::ShaderError;
use crate::shader_environment::log::log_error;

/// NeedNow: a draw or dispatch waits for it. Soon: bound but not drawn yet, or a boot build of a
/// used pipeline. Background: prebuild, precache, relowering, migration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum ShaderJobPriority {
    NeedNow,
    Soon,
    #[default]
    Background,
}
pub const NUM_SHADER_JOB_PRIORITIES: usize = 3;

impl ShaderJobPriority {
    fn from_u8(value: u8) -> Self {
        [Self::NeedNow, Self::Soon, Self::Background][usize::from(value)]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ShaderJobStatus {
    /// Waiting for a CPU worker, or for the memory budget
    Queued,
    /// CPU stage running (translation, emission)
    Cpu,
    /// CPU stage finished, waiting for a driver worker or the budget
    DriverQueued,
    /// Driver stage running (vkCreate*Pipelines)
    Driver,
    Done,
    Cancelled,
    Failed,
}

impl ShaderJobStatus {
    fn from_u8(value: u8) -> Self {
        const ALL: [ShaderJobStatus; 7] = [
            ShaderJobStatus::Queued,
            ShaderJobStatus::Cpu,
            ShaderJobStatus::DriverQueued,
            ShaderJobStatus::Driver,
            ShaderJobStatus::Done,
            ShaderJobStatus::Cancelled,
            ShaderJobStatus::Failed,
        ];
        ALL[usize::from(value)]
    }

    fn is_final(self) -> bool {
        matches!(self, Self::Done | Self::Cancelled | Self::Failed)
    }

    fn is_queued(self) -> bool {
        matches!(self, Self::Queued | Self::DriverQueued)
    }
}

pub type ShaderDriverStage = Box<dyn FnOnce() -> Result<(), ShaderError> + Send>;
pub type ShaderCpuStage = Box<
    dyn FnOnce(&mut ShaderJobContext<'_>) -> Result<Option<ShaderDriverStage>, ShaderError> + Send,
>;

/// One unit of shader work. The CPU stage returns the driver stage, so whatever the CPU stage
/// owned is dropped before the driver compile starts. A job without a CPU stage starts in the
/// driver queue with `driver`.
#[derive(Default)]
pub struct ShaderJob {
    pub priority: ShaderJobPriority,
    /// Estimated bytes each stage holds while it runs.
    pub cpu_bytes: u64,
    pub driver_bytes: u64,
    pub cpu: Option<ShaderCpuStage>,
    pub driver: Option<ShaderDriverStage>,
}

#[derive(Default)]
struct ShaderJobBatchState {
    pending: Mutex<usize>,
    condition: Condvar,
    stop: AtomicBool,
}

/// What C++ guards with the scheduler's mutex, or leaves to the thread running a stage.
#[derive(Default)]
struct Work {
    job: ShaderJob,
    exception: Option<ShaderError>,
    /// Which queue holds the live entry
    queued_priority: ShaderJobPriority,
    /// Counted in the in-flight bytes now
    held_bytes: u64,
    reported_cpu_bytes: Option<u64>,
    submitted: Option<Instant>,
    stage_begin: Option<Instant>,
    stalled_since: Option<Instant>,
    started: bool,
}

struct ShaderJobState {
    /// Waiters lock only this mutex; the scheduler sets a final status under it.
    mutex: Mutex<()>,
    condition: Condvar,
    status: AtomicU8,
    priority: AtomicU8,
    stop: AtomicBool,
    batch: Option<Arc<ShaderJobBatchState>>,
    work: Mutex<Work>,
}

impl ShaderJobState {
    fn status(&self) -> ShaderJobStatus {
        ShaderJobStatus::from_u8(self.status.load(Ordering::SeqCst))
    }
    fn set_status(&self, status: ShaderJobStatus) {
        self.status.store(status as u8, Ordering::SeqCst);
    }
    fn priority(&self) -> ShaderJobPriority {
        ShaderJobPriority::from_u8(self.priority.load(Ordering::SeqCst))
    }
    fn stop_requested(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
            || self.batch.as_ref().is_some_and(|batch| batch.stop.load(Ordering::Relaxed))
    }
    fn work(&self) -> MutexGuard<'_, Work> {
        self.work.lock().expect("a job's work")
    }
}

/// Waiting on a handle needs no scheduler, so it also works once the scheduler is gone.
#[derive(Clone, Default)]
pub struct ShaderJobHandle {
    state: Option<Arc<ShaderJobState>>,
}

impl ShaderJobHandle {
    fn state(&self) -> &Arc<ShaderJobState> {
        self.state.as_ref().expect("a handle of a job")
    }

    /// `operator bool`
    #[must_use]
    pub fn is_some(&self) -> bool {
        self.state.is_some()
    }

    #[must_use]
    pub fn status(&self) -> ShaderJobStatus {
        self.state().status()
    }

    #[must_use]
    pub fn priority(&self) -> ShaderJobPriority {
        self.state().priority()
    }

    /// Done, Cancelled or Failed.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.status().is_final()
    }

    pub fn wait(&self) {
        let state = self.state();
        let mut guard = state.mutex.lock().expect("a job");
        while !self.ready() {
            guard = state.condition.wait(guard).expect("a job");
        }
    }

    /// Whether the job reached a final state within `timeout`.
    pub fn wait_for(&self, timeout: Duration) -> bool {
        let state = self.state();
        let guard = state.mutex.lock().expect("a job");
        let waited = state.condition.wait_timeout_while(guard, timeout, |()| !self.ready());
        drop(waited.expect("a job"));
        self.ready()
    }

    /// What a stage failed with, once the job failed.
    #[must_use]
    pub fn exception(&self) -> Option<ShaderError> {
        if self.ready() { self.state().work().exception.clone() } else { None }
    }
}

/// Jobs submitted together, e.g. one boot load, to be waited for and cancelled together without
/// touching the scheduler's other jobs.
#[derive(Clone)]
pub struct ShaderJobBatch {
    state: Arc<ShaderJobBatchState>,
}

impl ShaderJobBatch {
    /// Waits until every job submitted with this batch has reached a final state.
    pub fn wait(&self) {
        let mut pending = self.state.pending.lock().expect("a batch");
        while *pending != 0 {
            pending = self.state.condition.wait(pending).expect("a batch");
        }
    }

    #[must_use]
    pub fn idle(&self) -> bool {
        *self.state.pending.lock().expect("a batch") == 0
    }

    #[must_use]
    pub fn stop_requested(&self) -> bool {
        self.state.stop.load(Ordering::Relaxed)
    }
}

/// By the job's priority at the time.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShaderJobPriorityStats {
    /// Now in either queue
    pub queued: u64,
    /// Now in either stage
    pub running: u64,
    pub done: u64,
    pub cancelled: u64,
    pub failed: u64,
    /// Submission to the first stage's start, over started jobs
    pub queue_wait_ns: u64,
    pub max_queue_wait_ns: u64,
    pub cpu_run_ns: u64,
    pub driver_run_ns: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ShaderJobStats {
    pub priorities: [ShaderJobPriorityStats; NUM_SHADER_JOB_PRIORITIES],
    /// Stage starts the budget held back
    pub budget_stalls: u64,
    /// Time they were held back
    pub budget_stall_ns: u64,
    pub budget_bytes: u64,
    pub in_flight_bytes: u64,
    pub peak_in_flight_bytes: u64,
    /// Over the CPU stages that reported their size: their estimates and the reported sizes.
    pub estimated_cpu_bytes: u64,
    pub reported_cpu_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct ShaderJobConfig {
    pub cpu_threads: usize,
    pub driver_threads: usize,
    /// Zero means default_shader_job_budget().
    pub memory_budget: u64,
    /// A Background job queued this long takes every other pick from the Soon jobs submitted
    /// after it.
    pub background_aging: Duration,
    /// Worker threads are named <name>Cpu and <name>Driver.
    pub name: String,
}

impl Default for ShaderJobConfig {
    fn default() -> Self {
        Self {
            cpu_threads: 1,
            driver_threads: 1,
            memory_budget: 0,
            background_aging: Duration::from_secs(2),
            name: "ShaderJobs".into(),
        }
    }
}

/// `Common::GetMemInfo().TotalPhysicalMemory`; 0 where it can't be told.
#[must_use]
pub fn total_physical_memory() -> u64 {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let line = text.lines().find_map(|line| line.strip_prefix("MemTotal:"));
    let kilobytes = line.and_then(|line| line.split_whitespace().next()?.parse::<u64>().ok());
    kilobytes.unwrap_or(0) * 1024
}

/// An eighth of physical memory, at least 512 MiB.
#[must_use]
pub fn default_shader_job_budget() -> u64 {
    (total_physical_memory() / 8).max(512 << 20)
}

type JobPtr = Arc<ShaderJobState>;
type Queue = [VecDeque<JobPtr>; NUM_SHADER_JOB_PRIORITIES];

/// What the scheduler's mutex guards.
#[derive(Default)]
struct State {
    /// Entries go stale on promotion, cancellation or a stage start and are skipped when reached.
    cpu_queue: Queue,
    driver_queue: Queue,
    stopping: bool,
    /// A worker waits for in-flight bytes to drop.
    budget_held: bool,
    /// The queue's last Soon or Background pick was an aged Background job ahead of Soon jobs.
    cpu_aged_last: bool,
    driver_aged_last: bool,
    stats: ShaderJobStats,
}

struct Inner {
    budget: u64,
    background_aging: Duration,
    mutex: Mutex<State>,
    cpu_condition: Condvar,
    driver_condition: Condvar,
}

/// Runs shader jobs on two pools, CPU workers for the CPU stage and driver workers for the driver
/// stage, each taking the highest priority stage first. In-flight bytes are the estimates of the
/// stages now running. A Soon or Background stage starts only while they stay within the budget,
/// or when nothing else is in flight; a NeedNow stage always starts.
///
/// The workers share `inner`, as they may not borrow the scheduler.
pub struct ShaderJobScheduler {
    inner: Arc<Inner>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

fn nanoseconds(duration: Duration) -> u64 {
    duration.as_nanos() as u64
}

/// The stages of a finished job. They are dropped after the scheduler's mutex is released.
type Dead = Vec<ShaderJob>;

/// The driver's compiler recurses deeply for large programs.
const LARGE_STACK_SIZE: usize = 32 << 20;

impl ShaderJobScheduler {
    #[must_use]
    pub fn new(config: &ShaderJobConfig) -> Self {
        let budget =
            if config.memory_budget != 0 { config.memory_budget } else { default_shader_job_budget() };
        let inner = Arc::new(Inner {
            budget,
            background_aging: config.background_aging,
            mutex: Mutex::default(),
            cpu_condition: Condvar::new(),
            driver_condition: Condvar::new(),
        });
        inner.lock().stats.budget_bytes = budget;
        let mut threads = Vec::new();
        let mut start = |name: String, driver: bool| {
            let inner = inner.clone();
            let builder = std::thread::Builder::new().name(name).stack_size(LARGE_STACK_SIZE);
            threads.push(builder.spawn(move || inner.worker(driver)).expect("a shader worker"));
        };
        for _ in 0..config.cpu_threads.max(1) {
            start(format!("{}Cpu", config.name), false);
        }
        for _ in 0..config.driver_threads.max(1) {
            start(format!("{}Driver", config.name), true);
        }
        Self { inner, threads: Mutex::new(threads) }
    }

    /// A job submitted after shutdown, or with a stopped batch, is cancelled at once.
    pub fn submit(&self, job: ShaderJob, batch: Option<&ShaderJobBatch>) -> ShaderJobHandle {
        self.inner.submit(job, batch)
    }

    #[must_use]
    pub fn create_batch(&self) -> ShaderJobBatch {
        ShaderJobBatch { state: Arc::default() }
    }

    /// Raises a job's priority, wherever it is queued or running. A lower priority is ignored.
    pub fn promote(&self, handle: &ShaderJobHandle, priority: ShaderJobPriority) {
        let job = handle.state();
        let mut state = self.inner.lock();
        let status = job.status();
        let old_priority = job.priority();
        if status.is_final() || priority >= old_priority {
            return;
        }
        let queued = status.is_queued();
        let stats = &mut state.stats.priorities;
        if queued {
            stats[old_priority as usize].queued -= 1;
            stats[priority as usize].queued += 1;
        } else {
            stats[old_priority as usize].running -= 1;
            stats[priority as usize].running += 1;
        }
        job.priority.store(priority as u8, Ordering::SeqCst);
        if !queued {
            return;
        }
        let driver = status == ShaderJobStatus::DriverQueued;
        job.work().queued_priority = priority;
        state.queue(driver)[priority as usize].push_back(job.clone());
        // A worker the budget holds back may now take it.
        self.inner.condition(driver).notify_all();
    }

    /// A queued job is cancelled at once. A running CPU stage sees stop_requested() and no driver
    /// stage follows it; a running driver stage completes.
    pub fn cancel(&self, handle: &ShaderJobHandle) {
        let job = handle.state();
        let mut dead = Dead::new();
        let mut state = self.inner.lock();
        job.stop.store(true, Ordering::Relaxed);
        if job.status().is_queued() {
            self.inner.finish(&mut state, job, ShaderJobStatus::Cancelled, &mut dead);
        }
        drop(state);
    }

    /// Cancels the job only while it is queued, before or after its CPU stage, and returns the
    /// status it was queued in; nothing when a stage of it is running or it has ended.
    pub fn cancel_queued(&self, handle: &ShaderJobHandle) -> Option<ShaderJobStatus> {
        let job = handle.state();
        let mut dead = Dead::new();
        let mut state = self.inner.lock();
        let status = job.status();
        if !status.is_queued() {
            return None;
        }
        job.stop.store(true, Ordering::Relaxed);
        self.inner.finish(&mut state, job, ShaderJobStatus::Cancelled, &mut dead);
        drop(state);
        Some(status)
    }

    /// cancel() for every job of the batch, now and later submitted.
    pub fn cancel_batch(&self, batch: &ShaderJobBatch) {
        let mut dead = Dead::new();
        let mut state = self.inner.lock();
        batch.state.stop.store(true, Ordering::Relaxed);
        let of_batch = |job: &&JobPtr| {
            job.batch.as_ref().is_some_and(|of| Arc::ptr_eq(of, &batch.state))
                && job.status().is_queued()
        };
        let queues = state.cpu_queue.iter().chain(&state.driver_queue).flatten();
        let jobs: Vec<JobPtr> = queues.filter(of_batch).cloned().collect();
        for job in jobs {
            // A promoted job has a second entry.
            if job.status().is_queued() {
                self.inner.finish(&mut state, &job, ShaderJobStatus::Cancelled, &mut dead);
            }
        }
        drop(state);
    }

    /// Promotes the job to NeedNow and runs its queued stages on the calling thread, or waits for
    /// the worker running them.
    pub fn run_or_wait(&self, handle: &ShaderJobHandle) {
        self.promote(handle, ShaderJobPriority::NeedNow);
        let job = handle.state();
        let mut state = self.inner.lock();
        if job.status() == ShaderJobStatus::Cpu {
            drop(state);
            {
                let mut guard = job.mutex.lock().expect("a job");
                while job.status() == ShaderJobStatus::Cpu {
                    guard = job.condition.wait(guard).expect("a job");
                }
            }
            state = self.inner.lock();
        }
        match job.status() {
            ShaderJobStatus::Queued => {
                state.start_stage(job, false, Instant::now());
                drop(state);
                self.inner.run_cpu(job, true);
            }
            ShaderJobStatus::DriverQueued => {
                state.start_stage(job, true, Instant::now());
                drop(state);
                self.inner.run_driver(job);
            }
            _ => {
                drop(state);
                handle.wait();
            }
        }
    }

    /// Promotes work for workers, then waits within timeout without running stages on the caller.
    pub fn wait_for(&self, handle: &ShaderJobHandle, timeout: Duration) -> bool {
        if handle.ready() || timeout.is_zero() {
            return handle.ready();
        }
        let begin = Instant::now();
        self.promote(handle, ShaderJobPriority::NeedNow);
        match timeout.checked_sub(begin.elapsed()) {
            Some(left) if !left.is_zero() => handle.wait_for(left),
            _ => handle.ready(),
        }
    }

    /// Cancels the queued jobs and joins the workers once their running stages end. A CPU stage
    /// that ends during shutdown gets no driver stage.
    pub fn shutdown(&self) {
        let mut dead = Dead::new();
        {
            let mut state = self.inner.lock();
            state.stopping = true;
            for driver in [false, true] {
                for index in 0..NUM_SHADER_JOB_PRIORITIES {
                    for job in std::mem::take(&mut state.queue(driver)[index]) {
                        if job.status().is_queued() {
                            let cancelled = ShaderJobStatus::Cancelled;
                            self.inner.finish(&mut state, &job, cancelled, &mut dead);
                        }
                    }
                }
            }
        }
        self.inner.cpu_condition.notify_all();
        self.inner.driver_condition.notify_all();
        let joining = std::mem::take(&mut *self.threads.lock().expect("the shader workers"));
        for thread in joining {
            // A stage's panic is caught in it, so a worker ends without one.
            let _ = thread.join();
        }
    }

    #[must_use]
    pub fn stats(&self) -> ShaderJobStats {
        self.inner.lock().stats
    }
}

impl Drop for ShaderJobScheduler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl State {
    fn queue(&mut self, driver: bool) -> &mut Queue {
        if driver { &mut self.driver_queue } else { &mut self.cpu_queue }
    }

    fn start_stage(&mut self, job: &JobPtr, driver: bool, now: Instant) {
        let work = &mut *job.work();
        let counters = &mut self.stats.priorities[job.priority() as usize];
        counters.queued -= 1;
        counters.running += 1;
        if !work.started {
            work.started = true;
            let wait = work.submitted.map_or(0, |submitted| nanoseconds(now - submitted));
            counters.queue_wait_ns += wait;
            counters.max_queue_wait_ns = counters.max_queue_wait_ns.max(wait);
        }
        if let Some(since) = work.stalled_since.take() {
            self.stats.budget_stall_ns += nanoseconds(now - since);
        }
        work.held_bytes = if driver { work.job.driver_bytes } else { work.job.cpu_bytes };
        self.stats.in_flight_bytes += work.held_bytes;
        self.stats.peak_in_flight_bytes =
            self.stats.peak_in_flight_bytes.max(self.stats.in_flight_bytes);
        job.set_status(if driver { ShaderJobStatus::Driver } else { ShaderJobStatus::Cpu });
        work.stage_begin = Some(now);
    }
}

/// `catch (...)` around a stage
fn guarded<T>(stage: impl FnOnce() -> Result<T, ShaderError>) -> Result<T, ShaderError> {
    catch_unwind(AssertUnwindSafe(stage)).unwrap_or_else(|panic| {
        let text = panic.downcast_ref::<String>().map(String::as_str);
        let text = text.or_else(|| panic.downcast_ref::<&str>().copied());
        Err(ShaderError::Runtime(text.unwrap_or("unknown exception").to_owned()))
    })
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.mutex.lock().expect("the shader jobs")
    }

    fn condition(&self, driver: bool) -> &Condvar {
        if driver { &self.driver_condition } else { &self.cpu_condition }
    }

    fn submit(&self, job: ShaderJob, batch: Option<&ShaderJobBatch>) -> ShaderJobHandle {
        let driver = job.cpu.is_none();
        let priority = job.priority;
        let state = Arc::new(ShaderJobState {
            mutex: Mutex::new(()),
            condition: Condvar::new(),
            status: AtomicU8::new(ShaderJobStatus::Queued as u8),
            priority: AtomicU8::new(priority as u8),
            stop: AtomicBool::new(false),
            batch: batch.map(|batch| batch.state.clone()),
            work: Mutex::new(Work {
                job,
                queued_priority: priority,
                submitted: Some(Instant::now()),
                ..Work::default()
            }),
        });
        let mut dead = Dead::new();
        {
            let mut shared = self.lock();
            if let Some(batch) = &state.batch {
                *batch.pending.lock().expect("a batch") += 1;
            }
            shared.stats.priorities[priority as usize].queued += 1;
            if shared.stopping || state.stop_requested() {
                self.finish(&mut shared, &state, ShaderJobStatus::Cancelled, &mut dead);
                drop(shared);
                return ShaderJobHandle { state: Some(state) };
            }
            state.set_status(if driver {
                ShaderJobStatus::DriverQueued
            } else {
                ShaderJobStatus::Queued
            });
            shared.queue(driver)[priority as usize].push_back(state.clone());
        }
        self.condition(driver).notify_one();
        ShaderJobHandle { state: Some(state) }
    }

    fn worker(&self, driver: bool) {
        let mut state = self.lock();
        loop {
            let job = loop {
                if state.stopping {
                    return;
                }
                if let Some(job) = self.pick(&mut state, driver, Instant::now()) {
                    break job;
                }
                state = self.condition(driver).wait(state).expect("the shader jobs");
            };
            state.start_stage(&job, driver, Instant::now());
            drop(state);
            if driver {
                self.run_driver(&job);
            } else {
                self.run_cpu(&job, false);
            }
            drop(job);
            state = self.lock();
        }
    }

    fn pick(&self, state: &mut State, driver: bool, now: Instant) -> Option<JobPtr> {
        let queued = if driver { ShaderJobStatus::DriverQueued } else { ShaderJobStatus::Queued };
        let aged_last = if driver { state.driver_aged_last } else { state.cpu_aged_last };
        let queue = state.queue(driver);
        // The live entry at the front of a priority's queue, with when it was submitted
        let mut front = |priority: ShaderJobPriority| -> Option<Instant> {
            let entries = &mut queue[priority as usize];
            while let Some(entry) = entries.front() {
                let work = entry.work();
                if entry.status() == queued && work.queued_priority == priority {
                    return work.submitted;
                }
                drop(work);
                entries.pop_front();
            }
            None
        };
        let mut aged = aged_last;
        let priority = if front(ShaderJobPriority::NeedNow).is_some() {
            ShaderJobPriority::NeedNow
        } else {
            let soon = front(ShaderJobPriority::Soon);
            let background = front(ShaderJobPriority::Background);
            // An aged Background job ahead of the Soon jobs takes every other pick, so a backlog
            // doesn't hold back the Soon jobs submitted after it.
            aged = match (background, soon) {
                (Some(background), Some(soon)) => {
                    !aged_last && now - background >= self.background_aging && background < soon
                }
                _ => false,
            };
            match (background, soon) {
                (Some(_), _) if aged => ShaderJobPriority::Background,
                (_, Some(_)) => ShaderJobPriority::Soon,
                (Some(_), None) => ShaderJobPriority::Background,
                (None, None) => return None,
            }
        };
        let job = queue[priority as usize].front()?.clone();
        {
            let mut work = job.work();
            let bytes = if driver { work.job.driver_bytes } else { work.job.cpu_bytes };
            if job.priority() != ShaderJobPriority::NeedNow
                && state.stats.in_flight_bytes != 0
                && state.stats.in_flight_bytes + bytes > self.budget
            {
                if work.stalled_since.is_none() {
                    work.stalled_since = Some(now);
                    state.stats.budget_stalls += 1;
                }
                state.budget_held = true;
                return None;
            }
        }
        *(if driver { &mut state.driver_aged_last } else { &mut state.cpu_aged_last }) = aged;
        state.queue(driver)[priority as usize].pop_front();
        Some(job)
    }

    fn run_cpu(&self, job: &JobPtr, run_driver_here: bool) {
        let stage = job.work().job.cpu.take().expect("a CPU stage");
        // The stage is consumed, so its captures go before the driver stage can start.
        let result = guarded(|| stage(&mut ShaderJobContext { scheduler: self, job }));
        if let Err(error) = &result {
            log_error!("Shader job CPU stage failed: {error}");
        }
        let mut dead = Dead::new();
        let mut run_driver = false;
        {
            let mut state = self.lock();
            {
                let work = job.work();
                let ran = work.stage_begin.map_or(0, |begin| nanoseconds(begin.elapsed()));
                state.stats.priorities[job.priority() as usize].cpu_run_ns += ran;
                if let Some(reported) = work.reported_cpu_bytes {
                    state.stats.estimated_cpu_bytes += work.job.cpu_bytes;
                    state.stats.reported_cpu_bytes += reported;
                }
            }
            self.release_bytes(&mut state, job);
            match result {
                Err(error) => {
                    job.work().exception = Some(error);
                    self.finish(&mut state, job, ShaderJobStatus::Failed, &mut dead);
                }
                Ok(None) => {
                    let status = if job.stop_requested() {
                        ShaderJobStatus::Cancelled
                    } else {
                        ShaderJobStatus::Done
                    };
                    self.finish(&mut state, job, status, &mut dead);
                }
                Ok(driver) if state.stopping || job.stop_requested() => {
                    dead.push(ShaderJob { driver, ..ShaderJob::default() });
                    self.finish(&mut state, job, ShaderJobStatus::Cancelled, &mut dead);
                }
                Ok(driver) => {
                    job.work().job.driver = driver;
                    let counters = &mut state.stats.priorities[job.priority() as usize];
                    counters.running -= 1;
                    counters.queued += 1;
                    if run_driver_here {
                        state.start_stage(job, true, Instant::now());
                        run_driver = true;
                    } else {
                        {
                            let _guard = job.mutex.lock().expect("a job");
                            job.set_status(ShaderJobStatus::DriverQueued);
                        }
                        let priority = job.priority();
                        job.work().queued_priority = priority;
                        state.driver_queue[priority as usize].push_back(job.clone());
                        self.driver_condition.notify_one();
                        // Wakes a run_or_wait caller waiting out the CPU stage, so it runs the
                        // driver stage itself instead of waiting behind the driver pool.
                        job.condition.notify_all();
                    }
                }
            }
        }
        if run_driver {
            self.run_driver(job);
        }
    }

    fn run_driver(&self, job: &JobPtr) {
        let stage = job.work().job.driver.take();
        let result = guarded(|| stage.map_or(Ok(()), |stage| stage()));
        if let Err(error) = &result {
            log_error!("Shader job driver stage failed: {error}");
        }
        let mut dead = Dead::new();
        let mut state = self.lock();
        let ran = job.work().stage_begin.map_or(0, |begin| nanoseconds(begin.elapsed()));
        state.stats.priorities[job.priority() as usize].driver_run_ns += ran;
        self.release_bytes(&mut state, job);
        let status = if result.is_err() { ShaderJobStatus::Failed } else { ShaderJobStatus::Done };
        job.work().exception = result.err();
        self.finish(&mut state, job, status, &mut dead);
        drop(state);
    }

    fn finish(
        &self,
        state: &mut State,
        job: &JobPtr,
        status: ShaderJobStatus,
        dead: &mut Dead,
    ) {
        let counters = &mut state.stats.priorities[job.priority() as usize];
        if job.status().is_queued() {
            counters.queued -= 1;
        } else {
            counters.running -= 1;
        }
        match status {
            ShaderJobStatus::Done => counters.done += 1,
            ShaderJobStatus::Cancelled => counters.cancelled += 1,
            _ => counters.failed += 1,
        }
        self.release_bytes(state, job);
        {
            let work = &mut *job.work();
            dead.push(ShaderJob {
                cpu: work.job.cpu.take(),
                driver: work.job.driver.take(),
                ..ShaderJob::default()
            });
        }
        if let Some(batch) = &job.batch {
            let mut pending = batch.pending.lock().expect("a batch");
            *pending -= 1;
            if *pending == 0 {
                batch.condition.notify_all();
            }
        }
        {
            let _guard = job.mutex.lock().expect("a job");
            job.set_status(status);
        }
        job.condition.notify_all();
    }

    fn release_bytes(&self, state: &mut State, job: &JobPtr) {
        let held = std::mem::take(&mut job.work().held_bytes);
        if held == 0 {
            return;
        }
        state.stats.in_flight_bytes -= held;
        self.wake_held_workers(state);
    }

    fn wake_held_workers(&self, state: &mut State) {
        if !std::mem::take(&mut state.budget_held) {
            return;
        }
        self.cpu_condition.notify_all();
        self.driver_condition.notify_all();
    }
}

/// Calls `function` with every index below `count`, as NeedNow jobs that the calling thread helps
/// run, and returns once every call returned. Calls cancelled by a shutdown are left out.
pub fn parallel_for(
    scheduler: &ShaderJobScheduler,
    count: usize,
    function: &(dyn Fn(usize) + Sync),
) {
    // SAFETY: every job has ended when this function returns: run_or_wait below runs each one or
    // waits for it, and a job that ended has dropped its stages. So nothing uses `function` later.
    let function: &'static (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(function) };
    let handles: Vec<ShaderJobHandle> = (0..count)
        .map(|index| {
            scheduler.submit(
                ShaderJob {
                    priority: ShaderJobPriority::NeedNow,
                    cpu: Some(Box::new(move |_| {
                        function(index);
                        Ok(None)
                    })),
                    ..ShaderJob::default()
                },
                None,
            )
        })
        .collect();
    // Workers take NeedNow jobs oldest first, so the calling thread runs from the newest: it waits
    // only for calls already running.
    for handle in handles.iter().rev() {
        scheduler.run_or_wait(handle);
    }
}

/// Given to a CPU stage while it runs.
pub struct ShaderJobContext<'a> {
    scheduler: &'a Inner,
    job: &'a JobPtr,
}

impl ShaderJobContext<'_> {
    /// The job or its batch was cancelled; the stage may return early.
    #[must_use]
    pub fn stop_requested(&self) -> bool {
        self.job.stop_requested()
    }

    /// Replaces the CPU stage's estimate with its measured size.
    pub fn report_cpu_bytes(&mut self, bytes: u64) {
        let mut state = self.scheduler.lock();
        let held = {
            let mut work = self.job.work();
            work.reported_cpu_bytes = Some(bytes);
            std::mem::replace(&mut work.held_bytes, bytes)
        };
        state.stats.in_flight_bytes = state.stats.in_flight_bytes - held + bytes;
        state.stats.peak_in_flight_bytes =
            state.stats.peak_in_flight_bytes.max(state.stats.in_flight_bytes);
        if bytes < held {
            self.scheduler.wake_held_workers(&mut state);
        }
    }

    /// Replaces the driver stage's estimate, e.g. once the SPIR-V size is known.
    pub fn set_driver_bytes(&mut self, bytes: u64) {
        self.job.work().job.driver_bytes = bytes;
    }
}
