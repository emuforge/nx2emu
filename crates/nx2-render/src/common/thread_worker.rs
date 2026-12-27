//! `common/thread_worker.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! Thread priorities and placement on cores are left to the system. The worker without state has `()` as its state.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

type Task<StateType> = Box<dyn FnOnce(&mut StateType) + Send>;

struct Shared<StateType> {
    requests: Mutex<VecDeque<Task<StateType>>>,
    condition: Condvar,
    wait_condition: Condvar,
    work_scheduled: AtomicUsize,
    work_done: AtomicUsize,
    workers_stopped: AtomicUsize,
    workers_queued: usize,
    stop: AtomicBool,
}

impl<StateType> Shared<StateType> {
    fn lock(&self) -> MutexGuard<'_, VecDeque<Task<StateType>>> {
        self.requests.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

pub struct StatefulThreadWorker<StateType: 'static> {
    shared: Arc<Shared<StateType>>,
    threads: Vec<JoinHandle<()>>,
}

pub type ThreadWorker = StatefulThreadWorker<()>;

impl<StateType: 'static> StatefulThreadWorker<StateType> {
    pub fn new_with_state(
        num_workers: usize,
        name: &str,
        func: impl Fn() -> StateType + Send + Sync + 'static,
    ) -> Self {
        let shared = Arc::new(Shared {
            requests: Mutex::new(VecDeque::new()),
            condition: Condvar::new(),
            wait_condition: Condvar::new(),
            work_scheduled: AtomicUsize::new(0),
            work_done: AtomicUsize::new(0),
            workers_stopped: AtomicUsize::new(0),
            workers_queued: num_workers,
            stop: AtomicBool::new(false),
        });
        let func = Arc::new(func);
        let threads = (0..num_workers)
            .map(|_| {
                let shared = Arc::clone(&shared);
                let func = Arc::clone(&func);
                std::thread::Builder::new()
                    .name(name.to_owned())
                    .spawn(move || Self::run(&shared, &*func))
                    .expect("a worker thread")
            })
            .collect();
        Self { shared, threads }
    }

    fn run(shared: &Shared<StateType>, func: &(impl Fn() -> StateType + ?Sized)) {
        let mut state = func();
        while !shared.stop.load(Ordering::Acquire) {
            let task = {
                let mut requests = shared.lock();
                if requests.is_empty() {
                    shared.wait_condition.notify_all();
                }
                while requests.is_empty() && !shared.stop.load(Ordering::Acquire) {
                    requests =
                        shared.condition.wait(requests).unwrap_or_else(PoisonError::into_inner);
                }
                if shared.stop.load(Ordering::Acquire) {
                    break;
                }
                requests.pop_front()
            };
            if let Some(task) = task {
                task(&mut state);
            }
            // Draining an executed task includes releasing its captured resources.
            shared.work_done.fetch_add(1, Ordering::AcqRel);
        }
        {
            let _requests = shared.lock();
            shared.workers_stopped.fetch_add(1, Ordering::AcqRel);
        }
        shared.wait_condition.notify_all();
    }

    pub fn queue_work(&self, work: impl FnOnce(&mut StateType) + Send + 'static) {
        {
            let mut requests = self.shared.lock();
            requests.push_back(Box::new(work));
            self.shared.work_scheduled.fetch_add(1, Ordering::AcqRel);
        }
        self.shared.condition.notify_one();
    }

    pub fn try_queue_work(&self, work: Task<StateType>) -> bool {
        {
            let mut requests = self.shared.lock();
            let scheduled = self.shared.work_scheduled.load(Ordering::Acquire);
            let done = self.shared.work_done.load(Ordering::Acquire);
            if scheduled.wrapping_sub(done) >= self.shared.workers_queued {
                return false;
            }
            requests.push_back(work);
            self.shared.work_scheduled.fetch_add(1, Ordering::AcqRel);
        }
        self.shared.condition.notify_one();
        true
    }

    pub fn wait_for_requests(&self) {
        let shared = &self.shared;
        let mut requests = shared.lock();
        while shared.workers_stopped.load(Ordering::Acquire) < shared.workers_queued
            && shared.work_done.load(Ordering::Acquire)
                < shared.work_scheduled.load(Ordering::Acquire)
        {
            requests = shared.wait_condition.wait(requests).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

impl ThreadWorker {
    pub fn new(num_workers: usize, name: &str) -> Self {
        Self::new_with_state(num_workers, name, || ())
    }
}

impl<StateType: 'static> Drop for StatefulThreadWorker<StateType> {
    fn drop(&mut self) {
        {
            let _requests = self.shared.lock();
            self.shared.stop.store(true, Ordering::Release);
        }
        self.shared.condition.notify_all();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}
