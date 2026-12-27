//! `video_core/renderer_vulkan/vk_pipeline_cache_prebuild.h` (upstream reference).
//!
//! What the jobs reach through `this` in C++ lies in an `Arc`.
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::shader_cache::shader_jobs::{
    ShaderJob, ShaderJobBatch, ShaderJobHandle, ShaderJobPriority, ShaderJobScheduler,
    ShaderJobStatus,
};

/// Wall times of driver builds (vkCreate*Pipelines), counted in the ranges that tell a pipeline the
/// driver's own cache held (a few milliseconds) from one it compiled (tens to thousands)
#[derive(Clone, Copy, Debug, Default)]
pub struct DriverBuildTimes {
    counts: [usize; 3],
    total_ms: f64,
    longest_ms: f64,
}

impl DriverBuildTimes {
    pub fn add(&mut self, elapsed: Duration) {
        let ms = elapsed.as_secs_f64() * 1e3;
        self.counts[if ms < 10.0 {
            0
        } else if ms < 100.0 {
            1
        } else {
            2
        }] += 1;
        self.total_ms += ms;
        self.longest_ms = self.longest_ms.max(ms);
    }

    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "{} under 10 ms, {} 10-100 ms, {} over 100 ms ({:.1} s in all, longest {:.1} ms)",
            self.counts[0],
            self.counts[1],
            self.counts[2],
            self.total_ms / 1000.0,
            self.longest_ms
        )
    }
}

/// What a [`ScheduledPrebuild`] builds: `Build` and `Failed` of its `Pipeline`
pub trait Prebuilt: Send + 'static {
    fn build(&self);
    fn failed(&self) -> bool;
}

/// Translates a pipeline on a CPU worker, unbuilt (None when it doesn't translate). Its
/// `build` runs on a driver worker, and it is dropped when it `failed`.
pub type Translate<P> = Box<dyn FnOnce() -> Option<Box<P>> + Send>;

/// What became of the builds once every one has ended
#[derive(Clone, Copy, Debug, Default)]
pub struct Outcome {
    pub built: usize,
    pub failed: usize,
    /// Taken by a lookup while still queued or building
    pub taken_unfinished: usize,
    /// Built, and no lookup has taken them yet
    pub unclaimed: usize,
    pub driver_builds: DriverBuildTimes,
}

struct Entry<P> {
    job: ShaderJobHandle,
    /// Under the lock of [`Shared::state`] in C++, a lock of its own here
    pipeline: Arc<Mutex<Option<Box<P>>>>,
}

struct State<K, P> {
    /// Builds added and not translated yet
    translating: usize,
    after_translations: Option<Box<dyn FnOnce() + Send>>,
    built: usize,
    failed: usize,
    taken_unfinished: usize,
    driver_builds: DriverBuildTimes,
    stopped: bool,
    entries: HashMap<K, Entry<P>>,
}

struct Shared<K, P> {
    state: Mutex<State<K, P>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<K, P> Shared<K, P> {
    fn state(&self) -> MutexGuard<'_, State<K, P>> {
        lock(&self.state)
    }

    fn translated(&self) {
        let done = {
            let mut state = self.state();
            state.translating -= 1;
            if state.translating != 0 {
                return;
            }
            state.after_translations.take()
        };
        if let Some(done) = done {
            done();
        }
    }
}

/// Calls `Translated` however the translation ends
struct TranslatedGuard<K: 'static, P: 'static>(Arc<Shared<K, P>>);
impl<K, P> Drop for TranslatedGuard<K, P> {
    fn drop(&mut self) {
        self.0.translated();
    }
}

/// Shader cache v2: cached pipelines built in the background as Background jobs of one batch. A
/// lookup of one still queued drops it, so the caller builds it as it builds any pipeline it lacks
/// (without holding its thread where the draw allows); one a worker is building is waited for.
pub struct ScheduledPrebuild<K: 'static, P: 'static> {
    jobs: Arc<ShaderJobScheduler>,
    batch: ShaderJobBatch,
    shared: Arc<Shared<K, P>>,
}

impl<K: Eq + Hash + Send + 'static, P: Prebuilt> ScheduledPrebuild<K, P> {
    #[must_use]
    pub fn new(jobs: &Arc<ShaderJobScheduler>) -> Self {
        Self {
            jobs: Arc::clone(jobs),
            batch: jobs.create_batch(),
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    translating: 0,
                    after_translations: None,
                    built: 0,
                    failed: 0,
                    taken_unfinished: 0,
                    driver_builds: DriverBuildTimes::default(),
                    stopped: false,
                    entries: HashMap::new(),
                }),
            }),
        }
    }

    /// Submits the build of a pipeline, unless one of its key is queued. Gives its job.
    pub fn add(
        &self,
        key: K,
        cpu_bytes: u64,
        driver_bytes: u64,
        translate: Translate<P>,
    ) -> Option<ShaderJobHandle> {
        let mut state = self.shared.state();
        if state.stopped || state.entries.contains_key(&key) {
            return None;
        }
        state.translating += 1;
        let slot = Arc::new(Mutex::new(None));
        let (shared, pipeline_slot) = (Arc::clone(&self.shared), Arc::clone(&slot));
        let job = self.jobs.submit(
            ShaderJob {
                priority: ShaderJobPriority::Background,
                cpu_bytes,
                driver_bytes,
                cpu: Some(Box::new(move |context| {
                    let pipeline = {
                        // Dropped after the translation's own state
                        let _translated = TranslatedGuard(Arc::clone(&shared));
                        if context.stop_requested() {
                            return Ok(None);
                        }
                        translate()
                    };
                    let Some(pipeline) = pipeline else {
                        shared.state().failed += 1;
                        return Ok(None);
                    };
                    Ok(Some(Box::new(move || {
                        let begin = Instant::now();
                        pipeline.build();
                        let elapsed = begin.elapsed();
                        let mut state = shared.state();
                        state.driver_builds.add(elapsed);
                        if pipeline.failed() {
                            state.failed += 1;
                            return Ok(());
                        }
                        state.built += 1;
                        *lock(&pipeline_slot) = Some(pipeline);
                        Ok(())
                    })))
                })),
                ..Default::default()
            },
            Some(&self.batch),
        );
        state.entries.insert(key, Entry { job: job.clone(), pipeline: slot });
        Some(job)
    }

    /// The pipeline of `key`, waited for while a worker builds it (`waited` gets how long); None
    /// when there is none, it didn't build, or it was still queued (then dropped)
    pub fn take(&self, key: &K, waited: Option<&mut Option<Duration>>) -> Option<Box<P>> {
        let entry = self.shared.state().entries.remove(key)?;
        let unfinished = !entry.job.ready();
        if unfinished && let Some(cancelled) = self.jobs.cancel_queued(&entry.job) {
            if cancelled == ShaderJobStatus::Queued {
                self.shared.translated();
            }
            self.shared.state().taken_unfinished += 1;
            return None;
        }
        let begin = Instant::now();
        self.jobs.run_or_wait(&entry.job);
        if unfinished {
            self.shared.state().taken_unfinished += 1;
            if let Some(waited) = waited {
                *waited = Some(begin.elapsed());
            }
        }
        lock(&entry.pipeline).take()
    }

    /// Returns None while the job is pending, leaving it registered for a later lookup.
    /// `Some(None)` means the key is absent or its build did not succeed.
    #[must_use]
    pub fn try_take_ready(&self, key: &K) -> Option<Option<Box<P>>> {
        let mut state = self.shared.state();
        let Some(entry) = state.entries.get(key) else {
            return Some(None);
        };
        if !entry.job.ready() {
            return None;
        }
        let entry = state.entries.remove(key)?;
        Some(lock(&entry.pipeline).take())
    }

    /// Nonblocking lookup used when the caller will build `key` live if not ready: returns the
    /// built pipeline when ready, otherwise cancels any pending job and drops the entry without
    /// waiting so a duplicate build is not retained unclaimed.
    #[must_use]
    pub fn take_if_ready_or_cancel(&self, key: &K) -> Option<Box<P>> {
        let entry = self.shared.state().entries.remove(key)?;
        if entry.job.ready() {
            return lock(&entry.pipeline).take();
        }
        if let Some(cancelled) = self.jobs.cancel_queued(&entry.job) {
            if cancelled == ShaderJobStatus::Queued {
                self.shared.translated();
            }
        } else {
            self.jobs.cancel(&entry.job);
        }
        self.shared.state().taken_unfinished += 1;
        None
    }

    /// Calls `done` once every build added so far was translated, on the thread that translated
    /// the last one, or now when none is left. Never once `stop` returned.
    pub fn after_translations(&self, done: Box<dyn FnOnce() + Send>) {
        {
            let mut state = self.shared.state();
            if state.translating != 0 {
                state.after_translations = Some(done);
                return;
            }
        }
        done();
    }

    /// The outcome once every build has ended, else nothing
    #[must_use]
    pub fn finished(&self) -> Option<Outcome> {
        if !self.batch.idle() {
            return None;
        }
        let state = self.shared.state();
        Some(Outcome {
            built: state.built,
            failed: state.failed,
            taken_unfinished: state.taken_unfinished,
            unclaimed: state
                .entries
                .values()
                .filter(|entry| lock(&entry.pipeline).is_some())
                .count(),
            driver_builds: state.driver_builds,
        })
    }

    /// The batch of the builds, to cancel them without waiting
    #[must_use]
    pub const fn batch(&self) -> &ShaderJobBatch {
        &self.batch
    }
}

impl<K: 'static, P: 'static> ScheduledPrebuild<K, P> {
    /// Cancels the builds and drops every pipeline once the running ones end
    pub fn stop(&self) {
        self.shared.state().after_translations = None;
        self.jobs.cancel_batch(&self.batch);
        self.batch.wait();
        let dropped = {
            let mut state = self.shared.state();
            state.stopped = true;
            std::mem::take(&mut state.entries)
        };
        drop(dropped);
    }
}

impl<K: 'static, P: 'static> Drop for ScheduledPrebuild<K, P> {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The skipped cached records the prebuild takes, from `skipped` in the order of the log: the
/// newest first (the log appends, so its end is what recent sessions recorded), at most `limit`.
#[must_use]
pub fn newest_first<R>(mut skipped: Vec<R>, limit: usize) -> Vec<R> {
    skipped.reverse();
    skipped.truncate(limit);
    skipped
}
