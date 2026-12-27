//! `video_core/texture_cache/host_memory_limit.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

/// Commit the texture cache leaves to the rest of the process and the system.
pub const HOST_COMMIT_RESERVE: u64 = 2 << 30;

/// The cache is not shrunk below this for host memory: a scene needs about this much, and under
/// it the collector only deletes and decodes the same textures again.
pub const MIN_HOST_CRITICAL_MEMORY: u64 = 3 << 30;

/// The most device memory the texture cache may hold before it collects in earnest, as host
/// memory allows it. `device_usage` is the device memory in use now and `commit_room` the commit this
/// process can still take: their sum is what the cache would hold with all of it.
pub fn host_critical_memory(device_usage: u64, commit_room: u64) -> u64 {
    let limit = device_usage.saturating_add(commit_room);
    limit.saturating_sub(HOST_COMMIT_RESERVE).max(MIN_HOST_CRITICAL_MEMORY)
}
