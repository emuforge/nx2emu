//! `video_core/texture_cache/host_mip_limits.h` (upstream reference).
//!
//! SPDX-License-Identifier: GPL-3.0-or-later

// Host limits only. Do not change guest mip offsets or array-layer stride.
pub fn host_mip_level_count(width: u32, height: u32, depth: u32, requested: u32) -> u32 {
    let full = u32::BITS - width.max(height).max(depth).max(1).leading_zeros();
    requested.clamp(1, full)
}

pub const fn is_host_mip_level(level: i32, levels: u32) -> bool {
    level >= 0 && (level as u32) < levels
}

pub fn append_host_mip_entries<T: Copy>(
    entries: &[T],
    output: &mut Vec<T>,
    levels: u32,
    level: impl Fn(&T) -> i32,
) {
    for entry in entries {
        if is_host_mip_level(level(entry), levels) {
            output.push(*entry);
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostMipRange {
    pub base: i32,
    pub count: i32,
}

pub fn limit_host_mip_range(base: i32, count: i32, levels: u32) -> HostMipRange {
    let limit = i64::from(levels.max(1));
    let first = i64::from(base).clamp(0, limit - 1);
    let last = (i64::from(base) + i64::from(count)).clamp(first + 1, limit);
    HostMipRange { base: first as i32, count: (last - first) as i32 }
}
