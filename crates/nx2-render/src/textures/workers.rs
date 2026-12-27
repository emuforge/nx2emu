//! `video_core/textures/workers` (.h and.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use std::sync::{Condvar, LazyLock, Mutex, PoisonError};

use crate::common::thread_worker::ThreadWorker;

pub fn get_thread_workers() -> &'static ThreadWorker {
    // A quarter of the hardware threads (at least 2). Half took ~3.5 cores from the emulated
    // CPU cores and the GPU thread on an 8-core laptop when textures were thrashing; with an
    // eighth (2) both threads stayed saturated and streamed textures arrived seconds late (shown
    // as placeholders), while 4 cost no frame rate.
    static WORKERS: LazyLock<ThreadWorker> = LazyLock::new(|| {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        ThreadWorker::new((threads / 4).max(2), "ImageTranscode")
    });
    &WORKERS
}

/// `std::latch`
pub struct Latch {
    count: Mutex<usize>,
    condition: Condvar,
}

impl Latch {
    pub const fn new(count: usize) -> Self {
        Self { count: Mutex::new(count), condition: Condvar::new() }
    }
    pub fn count_down(&self, n: usize) {
        let mut count = self.count.lock().unwrap_or_else(PoisonError::into_inner);
        *count -= n;
        if *count == 0 {
            self.condition.notify_all();
        }
    }
    pub fn wait(&self) {
        let mut count = self.count.lock().unwrap_or_else(PoisonError::into_inner);
        while *count != 0 {
            count = self.condition.wait(count).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

struct CountDown<'a>(&'a Latch);
impl Drop for CountDown<'_> {
    fn drop(&mut self) {
        self.0.count_down(1);
    }
}
struct Wait<'a>(&'a Latch);
impl Drop for Wait<'_> {
    fn drop(&mut self) {
        self.0.wait();
    }
}

/// Queues `work` on `pool`, which has to count `completed` down when it is done with what it borrows.
///
/// # Safety
///
/// What `work` borrows has to live until `completed` was waited for.
pub unsafe fn try_queue_borrowed<'a>(
    pool: &ThreadWorker,
    completed: &'a Latch,
    work: impl FnOnce() + Send + 'a,
) -> bool {
    let task: Box<dyn FnOnce(&mut ()) + Send + 'a> = Box::new(move |_: &mut ()| {
        let _count_down = CountDown(completed);
        work();
    });
    // SAFETY: only the lifetime changes; the caller waits for `completed` while the borrows live.
    let task: Box<dyn FnOnce(&mut ()) + Send + 'static> = unsafe { std::mem::transmute(task) };
    pool.try_queue_work(task)
}

/// `SCOPE_EXIT { workers.WaitForRequests(); }`
pub struct WaitForRequests<'a>(pub &'a ThreadWorker);
impl Drop for WaitForRequests<'_> {
    fn drop(&mut self) {
        self.0.wait_for_requests();
    }
}

/// `QueueWork` for work that borrows.
///
/// # Safety
///
/// What `work` borrows has to live until `pool.wait_for_requests()` has returned.
pub unsafe fn queue_borrowed<'a>(pool: &ThreadWorker, work: impl FnOnce() + Send + 'a) {
    let task: Box<dyn FnOnce(&mut ()) + Send + 'a> = Box::new(move |_: &mut ()| work());
    // SAFETY: only the lifetime changes; the caller waits while the borrows live.
    let task: Box<dyn FnOnce(&mut ()) + Send + 'static> = unsafe { std::mem::transmute(task) };
    pool.queue_work(task);
}

/// The most helpers a parallel loop queues.
pub const MAX_HELPERS: usize = 7;

/// Runs `run` on this thread and, while `more(queued)` says so, on the texture workers at once. util.cpp and
/// texture_cache.h write these lines out at each parallel loop.
pub fn run_with_helpers(more: impl Fn(usize) -> bool, run: &(dyn Fn() + Sync)) {
    let helpers = Latch::new(MAX_HELPERS);
    let mut queued = 0;
    let workers = get_thread_workers();
    let wait = Wait(&helpers);
    while queued < MAX_HELPERS
        && more(queued)
        // SAFETY: `wait` waits for the helpers before `run` and `helpers` go.
        && unsafe { try_queue_borrowed(workers, &helpers, || run()) }
    {
        queued += 1;
    }
    helpers.count_down(MAX_HELPERS - queued);
    run();
    drop(wait);
}

/// An output that the threads of a parallel loop write apart from each other.
pub struct SharedOutput {
    data: *mut u8,
    size: usize,
}

// SAFETY: `slice` asks its callers for parts that do not overlap.
unsafe impl Sync for SharedOutput {}
// SAFETY: as above.
unsafe impl Send for SharedOutput {}

impl SharedOutput {
    pub fn new(output: &mut [u8]) -> Self {
        Self { data: output.as_mut_ptr(), size: output.len() }
    }

    /// # Safety
    ///
    /// The output has to be borrowed for as long, and no other part in use overlaps this one.
    pub unsafe fn slice<'a>(&self, offset: usize, size: usize) -> &'a mut [u8] {
        assert!(offset <= self.size && size <= self.size - offset);
        // SAFETY: within the output; the caller answers for the rest.
        unsafe { std::slice::from_raw_parts_mut(self.data.add(offset), size) }
    }
}
