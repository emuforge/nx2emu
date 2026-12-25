//! `video_core/texture_cache/writeback_switches.h` of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! Collector/join write-backs and stale-page uploads are enabled game-agnostically by default so
//! GPU-written images evicted or overlapped before resampling retain their contents instead of
//! showing recycled host memory. `EDEN_NX2_WRITEBACK=0` disables them.

use std::sync::OnceLock;

/// Whether collector/join write-backs and stale-page uploads are enabled.
#[must_use]
pub fn writeback_default() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("EDEN_NX2_WRITEBACK").is_ok_and(|value| value.starts_with('0'))
    })
}

#[must_use]
pub fn any_writeback_on() -> bool {
    writeback_default()
}

#[must_use]
pub fn upload_stale() -> bool {
    writeback_default()
}
