//! `video_core/texture_cache/writeback_switches.h` of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! Collector/join write-backs and stale-page uploads default to `false` to match Lichii's
//! default behavior (downloading and CPU-swizzling every evicted or overlapped `BadOverlap`
//! render target costs >50% of `GPURender` CPU time on titles with rotating render targets).
//! `EDEN_NX2_WRITEBACK=1` enables them explicitly.

use std::sync::OnceLock;

/// Whether collector/join write-backs and stale-page uploads are enabled.
#[must_use]
pub fn writeback_default() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("EDEN_NX2_WRITEBACK")
            .is_ok_and(|value| !value.is_empty() && !value.starts_with('0'))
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
