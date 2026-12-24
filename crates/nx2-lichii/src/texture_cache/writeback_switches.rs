//! `video_core/texture_cache/writeback_switches.h` of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! In C++ `WritebackDefault` is true for three titles, by their program IDs (writeback_switches.h:14-31). Those are left out,
//! as all that is there for one game, so it is false for every title. What it switches is all written.

/// Titles whose collector and join write-backs and stale-page uploads are on: they sample
/// GPU-written images the collector would drop, which otherwise show recycled host memory.
pub const fn writeback_default() -> bool {
    false
}

pub const fn any_writeback_on() -> bool {
    writeback_default()
}

pub const fn upload_stale() -> bool {
    writeback_default()
}
