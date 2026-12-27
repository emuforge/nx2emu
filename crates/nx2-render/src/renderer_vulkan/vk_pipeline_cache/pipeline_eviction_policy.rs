//! `video_core/renderer_vulkan/pipeline_eviction_policy.h` (upstream reference).
//
// SPDX-License-Identifier: GPL-3.0-or-later

/// Built graphics pipelines kept when the memory query fails.
pub const DEFAULT_KEPT_PIPELINES: usize = 4096;

/// Host memory one built graphics pipeline holds, rounded up: building OoT's 12,900 cached
/// pipelines at boot added 3.4 GiB of committed memory (~0.27 MiB each, NVIDIA).
pub const PIPELINE_BYTES: u64 = 300 * 1024;

/// Built graphics pipelines kept on a machine with `total_memory` bytes of RAM before unused ones
/// are destroyed: as many as fit in a quarter of it (8 GiB: 6,990; 32 GiB: 27,962). A failed
/// memory query (`total_memory` 0) gives `DEFAULT_KEPT_PIPELINES`.
#[must_use]
pub const fn kept_pipelines_for_memory(total_memory: u64) -> usize {
    if total_memory == 0 {
        return DEFAULT_KEPT_PIPELINES;
    }
    (total_memory / 4 / PIPELINE_BYTES) as usize
}

/// Without a kept limit (`kept` 0, Android), prebuilt pipelines no draw has used stay up to this
/// budget (~0.9 GB of driver memory): evicting them throws the prebuild away (OoT: 1174 of 1346
/// evicted on the title screen, 684 rebuilt in 10 s on entering the field).
pub const MAX_UNUSED_PREBUILT_PIPELINES: usize = 2000;

/// Cached pipelines the background prebuild may hold built until a draw takes them: what the kept
/// limit leaves past the `boot_built` pipelines the boot builds, or `MAX_UNUSED_PREBUILT_PIPELINES`
/// without a kept limit.
#[must_use]
pub const fn prebuild_limit(kept: usize, boot_built: usize) -> usize {
    if kept == 0 {
        return MAX_UNUSED_PREBUILT_PIPELINES;
    }
    kept.saturating_sub(boot_built)
}

/// Whether a boot load starts the background prebuild before waiting for its boot builds, so the
/// two run together. With a precache it starts after it, as its jobs would queue ahead of the
/// precache's. Where reading the driver pipeline cache during a build crashes (Intel's Windows
/// driver), it starts after the load's driver cache saves, which then run with no build in flight:
/// otherwise those builds reach the file only at a clean close.
#[must_use]
pub const fn prebuild_starts_with_boot_builds(
    precache: bool,
    cache_read_races_builds: bool,
) -> bool {
    !precache && !cache_read_races_builds
}

/// Picks which unused pipelines to destroy so that at most `kept` stay built.
/// - `last_uses`: frame each candidate was last used (0 for a prebuilt one no draw has used).
///   Candidates are built pipelines old enough to evict and not the current one.
/// - `built`: built graphics pipelines in the cache, candidates included.
/// - `kept`: how many built pipelines to keep.
///
/// Returns indices into `last_uses`, least recently used first (ties in input order): only as
/// many as it takes to get back to `kept`, or every candidate when that is not enough.
#[must_use]
pub fn pipelines_to_evict(last_uses: &[u64], built: usize, kept: usize) -> Vec<usize> {
    if built <= kept {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..last_uses.len()).collect();
    order.sort_by_key(|&index| last_uses[index]);
    order.truncate(built - kept);
    order
}
