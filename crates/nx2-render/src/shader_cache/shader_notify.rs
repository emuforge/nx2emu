//! `video_core/shader_notify` (.h and.cpp) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};

const TIME_TO_STOP_REPORTING: Duration = Duration::from_secs(2);

/// Shared with the workers. What only `shaders_building` uses is behind a lock, as the reader is not the owner here.
#[derive(Debug, Default)]
pub struct ShaderNotify {
    num_building: AtomicI32,
    num_complete: AtomicI32,
    report: Mutex<Report>,
}

#[derive(Debug, Default)]
struct Report {
    base: i32,
    num_when_completed: i32,
    /// `completed` and `complete_time`
    complete_time: Option<Instant>,
}

impl ShaderNotify {
    #[must_use]
    pub fn shaders_building(&self) -> i32 {
        let now_complete = self.num_complete.load(Ordering::Relaxed);
        let now_building = self.num_building.load(Ordering::Relaxed);
        let mut report = self.report.lock().expect("the report's numbers");
        if now_complete == now_building {
            match report.complete_time {
                Some(since) if now_complete == report.num_when_completed => {
                    if since.elapsed() > TIME_TO_STOP_REPORTING {
                        report.base = now_complete;
                        report.complete_time = None;
                    }
                }
                _ => {
                    report.num_when_completed = now_complete;
                    report.complete_time = Some(Instant::now());
                }
            }
        }
        now_building - report.base
    }

    /// Builds started and not done yet (shaders_building counts all since the last idle moment).
    #[must_use]
    pub fn shaders_left(&self) -> i32 {
        self.num_building.load(Ordering::Relaxed) - self.num_complete.load(Ordering::Relaxed)
    }

    /// Total shader builds completed so far in this session.
    #[must_use]
    pub fn completed(&self) -> u64 {
        self.num_complete.load(Ordering::Relaxed).max(0) as u64
    }

    pub fn mark_shader_complete(&self) {
        self.num_complete.fetch_add(1, Ordering::SeqCst);
    }

    pub fn mark_shader_building(&self) {
        self.num_building.fetch_add(1, Ordering::SeqCst);
    }
}
