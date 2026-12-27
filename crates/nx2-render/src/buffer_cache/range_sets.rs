//! `common/range_sets` (.h,.inc) (upstream reference): `RangeSet`.
//!
//! SPDX-License-Identifier: GPL-2.0-or-later

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    lower: u64,
    upper: u64,
}

/// Sorted, disjoint, non-touching ranges.
#[derive(Clone, Debug, Default)]
pub struct RangeSet {
    m_ranges: Vec<Range>,
}

impl RangeSet {
    #[must_use]
    pub const fn new() -> Self {
        Self { m_ranges: Vec::new() }
    }

    fn first_ending_after(&self, address: u64) -> usize {
        self.m_ranges.partition_point(|range| range.upper <= address)
    }

    pub fn add(&mut self, base_address: u64, size: u64) {
        let end_address = base_address.wrapping_add(size);
        if end_address <= base_address {
            return;
        }
        let first = self.m_ranges.partition_point(|range| range.upper < base_address);
        if first == self.m_ranges.len() {
            self.m_ranges.push(Range { lower: base_address, upper: end_address });
            return;
        }
        let last =
            first + self.m_ranges[first..].partition_point(|range| range.lower <= end_address);
        if first == last {
            self.m_ranges.insert(first, Range { lower: base_address, upper: end_address });
            return;
        }
        let upper = self.m_ranges[last - 1].upper.max(end_address);
        let range = &mut self.m_ranges[first];
        range.lower = range.lower.min(base_address);
        range.upper = upper;
        self.m_ranges.drain(first + 1..last);
    }

    pub fn subtract(&mut self, base_address: u64, size: u64) {
        let end_address = base_address.wrapping_add(size);
        if end_address <= base_address || self.m_ranges.is_empty() {
            return;
        }
        let first = self.first_ending_after(base_address);
        let last =
            first + self.m_ranges[first..].partition_point(|range| range.lower < end_address);
        if first == last {
            return;
        }
        let left_lower = self.m_ranges[first].lower;
        let right_upper = self.m_ranges[last - 1].upper;
        let keep_left = left_lower < base_address;
        let keep_right = end_address < right_upper;
        if keep_left && keep_right && last - first == 1 {
            self.m_ranges[first].upper = base_address;
            self.m_ranges.insert(last, Range { lower: end_address, upper: right_upper });
            return;
        }
        let mut erase_from = first;
        let mut erase_to = last;
        if keep_left {
            self.m_ranges[first].upper = base_address;
            erase_from += 1;
        }
        if keep_right {
            erase_to -= 1;
            self.m_ranges[erase_to].lower = end_address;
        }
        self.m_ranges.drain(erase_from..erase_to);
    }

    pub fn clear(&mut self) {
        self.m_ranges.clear();
    }

    #[must_use]
    pub fn empty(&self) -> bool {
        self.m_ranges.is_empty()
    }

    /// Whether any range overlaps [base_address, base_address + size): one lookup.
    #[must_use]
    pub fn intersects(&self, base_address: u64, size: u64) -> bool {
        if self.m_ranges.is_empty() || size == 0 {
            return false;
        }
        let end_address = base_address.wrapping_add(size);
        self.m_ranges
            .get(self.first_ending_after(base_address))
            .is_some_and(|range| range.lower < end_address)
    }

    pub fn for_each(&self, mut func: impl FnMut(u64, u64)) {
        for range in &self.m_ranges {
            func(range.lower, range.upper);
        }
    }

    pub fn for_each_in_range(&self, base_address: u64, size: u64, mut func: impl FnMut(u64, u64)) {
        let start_address = base_address;
        let end_address = start_address.wrapping_add(size);
        if end_address <= start_address || self.m_ranges.is_empty() {
            return;
        }
        for range in &self.m_ranges[self.first_ending_after(start_address)..] {
            if range.lower >= end_address {
                break;
            }
            func(range.lower.max(start_address), range.upper.min(end_address));
        }
    }

    /// `for_each_in_range` as a list, for bodies that change what holds the set.
    #[must_use]
    pub fn ranges_in(&self, base_address: u64, size: u64) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        self.for_each_in_range(base_address, size, |lower, upper| out.push((lower, upper)));
        out
    }

    /// `for_each` as a list.
    #[must_use]
    pub fn ranges(&self) -> Vec<(u64, u64)> {
        self.m_ranges.iter().map(|range| (range.lower, range.upper)).collect()
    }
}
