//! `video_core/renderer_vulkan/pipeline_build` (.h) (upstream reference).
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use crate::shader_cache::shader_jobs::{
    ShaderJob, ShaderJobHandle, ShaderJobPriority, ShaderJobScheduler,
};
use crate::shader_environment::ShaderError;
use crate::shader_environment::log::{log_error, log_info};

/// Bytes of translated IR that pipelines hold until their job emits the SPIR-V. The scheduler
/// counts a job's bytes only while one of its stages runs, so a pipeline whose IR doesn't fit
/// beside the queued IR emits its SPIR-V where it was translated instead.
pub struct QueuedIrBudget {
    budget: u64,
    queued: Arc<AtomicU64>,
    logged: AtomicBool,
}

/// `QueuedIrBudget::Reservation`
pub struct Reservation {
    queued: Arc<AtomicU64>,
    bytes: u64,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.queued.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

impl QueuedIrBudget {
    #[must_use]
    pub fn new(budget: u64) -> Self {
        Self { budget, queued: Arc::default(), logged: AtomicBool::new(false) }
    }

    /// None when `bytes` don't fit beside the IR queued now
    pub fn try_reserve(&self, bytes: u64) -> Option<Reservation> {
        let mut current = self.queued.load(Ordering::Relaxed);
        loop {
            if bytes > self.budget - current.min(self.budget) {
                if !self.logged.swap(true, Ordering::Relaxed) {
                    log_info!(
                        "{} MiB of IR waits for SPIR-V emission: pipelines past {} MiB emit theirs \
                         where they were translated",
                        current >> 20,
                        self.budget >> 20
                    );
                }
                return None;
            }
            match self.queued.compare_exchange_weak(
                current,
                current + bytes,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(Reservation { queued: Arc::clone(&self.queued), bytes }),
                Err(now) => current = now,
            }
        }
    }
}

/// Where a pipeline is built. Without jobs it is built in its constructor.
#[derive(Clone, Default)]
pub struct PipelineBuildQueue {
    /// A Soon job of this scheduler, whose CPU stage is the pipeline's deferred SPIR-V emission if
    /// it has one, and whose driver stage builds it. The estimates are the job's.
    pub jobs: Option<Arc<ShaderJobScheduler>>,
    pub cpu_bytes: u64,
    pub driver_bytes: u64,
    /// Left for `build`, the driver stage of the job that translated it
    pub owner_builds: bool,
}

/// What a pipeline's build runs. It fails where C++ throws.
pub type BuildTask = Box<dyn FnOnce() -> Result<(), ShaderError> + Send>;

struct State {
    task: Mutex<Option<BuildTask>>,
    failed: AtomicBool,
    claimed: AtomicBool,
    complete: AtomicBool,
    mutex: Mutex<()>,
    condition: Condvar,
}

impl State {
    fn take_task(&self) -> Option<BuildTask> {
        self.task.lock().unwrap_or_else(PoisonError::into_inner).take()
    }

    fn run(&self) {
        if self.claimed.swap(true, Ordering::SeqCst) {
            return;
        }
        if let Some(task) = self.take_task() {
            match catch_unwind(AssertUnwindSafe(task)) {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    self.failed.store(true, Ordering::Relaxed);
                    log_error!("Graphics pipeline worker failed: {error}");
                }
                Err(_) => {
                    self.failed.store(true, Ordering::Relaxed);
                    log_error!("Graphics pipeline worker failed with an unknown exception");
                }
            }
        }
        self.complete();
    }

    /// Ends a build that never ran, as failed
    fn fail(&self) {
        if self.claimed.swap(true, Ordering::SeqCst) {
            return;
        }
        self.failed.store(true, Ordering::Relaxed);
        drop(self.take_task());
        self.complete();
    }

    fn complete(&self) {
        let _lock = self.mutex.lock().unwrap_or_else(PoisonError::into_inner);
        self.complete.store(true, Ordering::Release);
        self.condition.notify_all();
    }
}

pub struct PipelineBuild {
    state: Arc<State>,
    jobs: Option<Arc<ShaderJobScheduler>>,
    handle: ShaderJobHandle,
    owner_builds: bool,
}

impl PipelineBuild {
    /// With jobs, `emit` is the CPU stage that runs before `task`
    #[must_use]
    pub fn new(queue: &PipelineBuildQueue, task: BuildTask, emit: Option<BuildTask>) -> Self {
        let state = Arc::new(State {
            task: Mutex::new(Some(task)),
            failed: AtomicBool::new(false),
            claimed: AtomicBool::new(false),
            complete: AtomicBool::new(false),
            mutex: Mutex::new(()),
            condition: Condvar::new(),
        });
        let mut handle = ShaderJobHandle::default();
        if let Some(jobs) = &queue.jobs {
            let mut job = ShaderJob {
                priority: ShaderJobPriority::Soon,
                cpu_bytes: queue.cpu_bytes,
                driver_bytes: queue.driver_bytes,
                ..Default::default()
            };
            let shared = Arc::clone(&state);
            if let Some(emit) = emit {
                job.cpu = Some(Box::new(move |_| {
                    match catch_unwind(AssertUnwindSafe(emit)) {
                        Ok(Ok(())) => {}
                        Ok(Err(error)) => {
                            log_error!("Graphics pipeline emission failed: {error}");
                            shared.fail();
                            return Ok(None);
                        }
                        Err(_) => {
                            log_error!("Graphics pipeline emission failed");
                            shared.fail();
                            return Ok(None);
                        }
                    }
                    Ok(Some(Box::new(move || {
                        shared.run();
                        Ok(())
                    })))
                }));
            } else {
                job.driver = Some(Box::new(move || {
                    shared.run();
                    Ok(())
                }));
            }
            handle = jobs.submit(job, None);
        } else if !queue.owner_builds {
            state.run();
        }
        Self { state, jobs: queue.jobs.clone(), handle, owner_builds: queue.owner_builds }
    }

    #[must_use]
    pub fn is_built(&self) -> bool {
        self.state.complete.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn failed(&self) -> bool {
        self.is_built() && self.state.failed.load(Ordering::Relaxed)
    }

    /// Builds it on this thread (`owner_builds`)
    pub fn build(&self) {
        self.state.run();
    }

    pub fn wait(&self, may_build: bool) {
        if let Some(jobs) = &self.jobs {
            if self.is_built() {
                return;
            }
            // A draw waits for it. Its deferred emission is never run here.
            if may_build {
                jobs.run_or_wait(&self.handle);
            } else {
                jobs.promote(&self.handle, ShaderJobPriority::NeedNow);
                self.handle.wait();
            }
            // Cancelled when the scheduler shut down
            self.state.fail();
            return;
        }
        if may_build {
            self.state.run();
        }
        let mut lock = self.state.mutex.lock().unwrap_or_else(PoisonError::into_inner);
        while !self.is_built() {
            lock = self.state.condition.wait(lock).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Waits up to `timeout` for the build, without running it on this thread. The worker sets
    /// `complete` under the mutex before notifying, so the wakeup cannot be lost.
    /// Returns true when the pipeline is built.
    pub fn wait_for(&self, timeout: Duration) -> bool {
        if let Some(jobs) = &self.jobs
            && !self.is_built()
        {
            jobs.promote(&self.handle, ShaderJobPriority::NeedNow);
        }
        let lock = self.state.mutex.lock().unwrap_or_else(PoisonError::into_inner);
        drop(
            self.state
                .condition
                .wait_timeout_while(lock, timeout, |()| !self.is_built())
                .unwrap_or_else(PoisonError::into_inner),
        );
        self.is_built()
    }
}

impl Drop for PipelineBuild {
    fn drop(&mut self) {
        if let Some(jobs) = &self.jobs {
            // Nothing needs a pipeline that goes: a build still queued is dropped.
            jobs.cancel(&self.handle);
            self.handle.wait();
        } else if !self.owner_builds {
            self.wait(true);
        }
    }
}
