//! `video_core/query_cache/frame_trace` (.h) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Request,
    Write,
    Discard,
    HostResult,
    CpuCondition,
    VulkanCondition,
    Count,
}

const EVENTS: usize = Event::Count as usize;

/// `DkbFrameTrace::Enabled`.
pub fn enabled() -> bool {
    static ENABLED: LazyLock<bool> =
        LazyLock::new(|| std::env::var("NX2EMU_FRAME_TRACE").is_ok_and(|on| on == "1"));
    *ENABLED
}

/// The number of this event when it is to be told, and 0 otherwise.
pub fn sample(event: Event) -> u64 {
    if !enabled() {
        return 0;
    }
    static COUNTS: [AtomicU64; EVENTS] = [const { AtomicU64::new(0) }; EVENTS];
    static RATES: Mutex<[Option<Instant>; EVENTS]> = Mutex::new([None; EVENTS]);
    let count = COUNTS[event as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if count <= 64 {
        return count;
    }
    if count % 1024 != 0 {
        return 0;
    }
    let mut rates = RATES.lock().unwrap_or_else(PoisonError::into_inner);
    let (now, last) = (Instant::now(), &mut rates[event as usize]);
    if last.is_none_or(|last| now - last >= Duration::from_secs(1)) {
        *last = Some(now);
        return count;
    }
    0
}
