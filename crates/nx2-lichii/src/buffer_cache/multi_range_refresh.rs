//! `video_core/buffer_cache/multi_range_refresh` (.h) of Lichii.
//!
//! SPDX-License-Identifier: GPL-3.0-or-later

use super::buffer_cache_base::{BufferId, MultiRangeSegment};
use crate::renderer_vulkan::vk_buffer_cache::Runtime;

pub fn invalidate_multi_range_segments(segments: &mut [MultiRangeSegment], deleted: BufferId) {
    for segment in segments {
        if segment.buffer_id == deleted {
            segment.buffer_id = BufferId::default();
        }
    }
}

pub fn multi_range_segments_live(
    segments: &[MultiRangeSegment],
    is_live: impl Fn(BufferId) -> bool,
) -> bool {
    segments.iter().all(|segment| segment.buffer_id.is_valid() && is_live(segment.buffer_id))
}

/// `cache` is what the two functions of the C++ reach by reference.
pub fn refresh_multi_range_segments<C>(
    segments: &mut [MultiRangeSegment],
    cache: &mut C,
    is_live: impl Fn(&C, BufferId) -> bool,
    mut resolve: impl FnMut(&mut C, u64, u32) -> BufferId,
) -> bool {
    // Finding a later segment can merge away an earlier one. Retry only a bounded number of times.
    for _pass in 0..16 {
        for segment in segments.iter_mut() {
            if !segment.buffer_id.is_valid() || !is_live(cache, segment.buffer_id) {
                segment.buffer_id = resolve(cache, segment.device_addr, segment.size);
            }
        }
        if multi_range_segments_live(segments, |id| is_live(cache, id)) {
            return true;
        }
    }
    false
}

pub fn bind_fresh_multi_range_storage(
    runtime: &mut Runtime<'_>,
    key: u64,
    is_written: bool,
) -> bool {
    // Submission ticks are not content versions: several writes can share a tick, and graphics
    // writes do not update it. Sparse aliases need no copy; gathered fallbacks must be refreshed.
    runtime.invalidate_multi_range(key);
    runtime.bind_multi_range_storage_buffer(key, is_written)
}
