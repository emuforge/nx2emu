//! `video_core/texture_cache/eviction_age.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

/// Frames an image must go unused before the collector deletes it while the device has room. The
/// collector's thresholds sit under what a scene can use, and deleting images unused for 10 frames
/// there made about 42 images again every frame.
pub const MIN_EVICTION_AGE: u64 = 150;

/// Frames since its last use before the collector may delete an image. `mode_age` is the age the
/// collector's mode asks for; it applies as is only when memory is short: an image could not be
/// made, no limit is known (0), or the usage has reached `limit` (the room the driver's budget,
/// its margins and the host's commit leave). `override_age` (NX2EMU_TC_MIN_AGE) raises the age
/// only while there is room, so a stale override can't stop eviction when memory is short.
pub fn eviction_age(
    mode_age: u64,
    override_age: u64,
    usage: u64,
    limit: u64,
    out_of_memory: bool,
) -> u64 {
    if out_of_memory || limit == 0 || usage >= limit {
        return mode_age;
    }
    mode_age.max(MIN_EVICTION_AGE).max(override_age)
}

/// How far the budget RetentionBudget follows may rise at each budget check (every 30 frames).
pub const RETENTION_BUDGET_RISE: u64 = 16 << 20;

/// The driver budget the retention limit is taken from: the lowest one read lately. It follows
/// a drop at once and a rise by RETENTION_BUDGET_RISE per check (about 1 GiB in 2000 frames).
/// `held` is the last value (0 before the first check), `budget` the one read now.
pub fn retention_budget(held: u64, budget: u64) -> u64 {
    if held == 0 || budget <= held {
        return budget;
    }
    budget.min(held + RETENTION_BUDGET_RISE)
}
