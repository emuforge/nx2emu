//! `video_core/buffer_cache/multi_range_refresh` (.h) (upstream reference).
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

/// `segments` gives the segments out of `cache`, which the two other functions reach too: `resolve`
/// may delete a buffer, which takes it out of the segments.
pub fn refresh_multi_range_segments<C>(
    cache: &mut C,
    segments: impl for<'a> Fn(&'a mut C) -> &'a mut Vec<MultiRangeSegment>,
    is_live: impl Fn(&C, BufferId) -> bool,
    mut resolve: impl FnMut(&mut C, u64, u32) -> BufferId,
) -> bool {
    // Finding a later segment can merge away an earlier one. Retry only a bounded number of times.
    for _pass in 0..16 {
        for index in 0..segments(cache).len() {
            let segment = segments(cache)[index];
            if !segment.buffer_id.is_valid() || !is_live(cache, segment.buffer_id) {
                let buffer_id = resolve(cache, segment.device_addr, segment.size);
                segments(cache)[index].buffer_id = buffer_id;
            }
        }
        let current = segments(cache).clone();
        if multi_range_segments_live(&current, |id| is_live(cache, id)) {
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
