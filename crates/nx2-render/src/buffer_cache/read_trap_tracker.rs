//! `video_core/buffer_cache/read_trap_tracker` (.h) (upstream reference).
//!
//! SPDX-License-Identifier: GPL-3.0-or-later

use super::range_sets::RangeSet;

type DAddr = u64;

#[derive(Default)]
pub struct ReadTrapTracker {
    ranges: RangeSet,
}

impl ReadTrapTracker {
    /// Arms this page-aligned range. Calls `arm(address, size)` for each part that was not armed
    /// yet, the parts the core must be notified of, and returns whether there was any.
    pub fn arm(&mut self, address: DAddr, size: u64, mut arm: impl FnMut(DAddr, u64)) -> bool {
        let end = address + size;
        let mut next = address;
        let mut any = false;
        self.ranges.for_each_in_range(address, size, |lower, upper| {
            if lower > next {
                arm(next, lower - next);
                any = true;
            }
            next = next.max(upper);
        });
        if next < end {
            arm(next, end - next);
            any = true;
        }
        if any {
            self.ranges.add(address, size);
        }
        any
    }

    /// A CPU read consumes the core's trap; unmapping also forgets the range.
    pub fn subtract(&mut self, address: DAddr, size: u64) {
        self.ranges.subtract(address, size);
    }
}
