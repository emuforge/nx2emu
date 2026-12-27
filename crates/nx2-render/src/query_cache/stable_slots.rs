//! `video_core/query_cache/stable_slots` (.h) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/// Append-only storage for the query cache's queries and banks: elements live in segments of `FIRST_SEGMENT`,
/// 2 * `FIRST_SEGMENT`, 4 * `FIRST_SEGMENT`, ... elements, each allocated once, and nothing an index leads to ever moves.
///
/// In C++ the fencing thread reads elements while the recording thread appends. Here both have the rasterizer's lock, so the
/// addresses and the count are no atomics.
pub struct StableSlots<T, const FIRST_SEGMENT: usize = 256> {
    segments: Vec<Vec<T>>,
    count: usize,
}

impl<T, const FIRST_SEGMENT: usize> Default for StableSlots<T, FIRST_SEGMENT> {
    fn default() -> Self {
        assert!(FIRST_SEGMENT.is_power_of_two(), "FIRST_SEGMENT must be a power of two");
        Self { segments: Vec::new(), count: 0 }
    }
}

impl<T, const FIRST_SEGMENT: usize> StableSlots<T, FIRST_SEGMENT> {
    pub fn size(&self) -> usize {
        self.count
    }

    /// The new element is at index size() - 1 once this returns.
    pub fn emplace_back(&mut self, element: T) -> &mut T {
        let index = self.count;
        let (segment, offset) = Self::locate(index);
        if segment == self.segments.len() {
            self.segments.push(Vec::with_capacity(FIRST_SEGMENT << segment));
        }
        debug_assert_eq!(self.segments[segment].len(), offset);
        self.segments[segment].push(element);
        self.count = index + 1;
        &mut self.segments[segment][offset]
    }

    /// Segment k holds the indices [FIRST_SEGMENT * (2^k - 1), FIRST_SEGMENT * (2^(k+1) - 1)).
    const fn locate(index: usize) -> (usize, usize) {
        let segment = (index / FIRST_SEGMENT + 1).ilog2() as usize;
        (segment, index - FIRST_SEGMENT * ((1 << segment) - 1))
    }
}

impl<T, const FIRST_SEGMENT: usize> std::ops::Index<usize> for StableSlots<T, FIRST_SEGMENT> {
    type Output = T;
    fn index(&self, index: usize) -> &T {
        let (segment, offset) = Self::locate(index);
        &self.segments[segment][offset]
    }
}

impl<T, const FIRST_SEGMENT: usize> std::ops::IndexMut<usize> for StableSlots<T, FIRST_SEGMENT> {
    fn index_mut(&mut self, index: usize) -> &mut T {
        let (segment, offset) = Self::locate(index);
        &mut self.segments[segment][offset]
    }
}
