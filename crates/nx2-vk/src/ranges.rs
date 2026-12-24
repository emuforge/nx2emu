//! A set of bytes, kept as ranges that do not touch.

use std::collections::BTreeMap;
use std::ops::Range;

/// The set. Each entry is a start and its end.
#[derive(Clone, Debug, Default)]
pub struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    /// Adds the bytes of `range`.
    pub fn add(&mut self, range: Range<u64>) {
        if range.is_empty() {
            return;
        }
        let (mut start, mut end) = (range.start, range.end);
        // Those that touch it from either side become part of it.
        while let Some((&first, &last)) = self.0.range(..=end).next_back() {
            if last < start {
                break;
            }
            self.0.remove(&first);
            start = start.min(first);
            end = end.max(last);
        }
        self.0.insert(start, end);
    }

    /// All of them, in order.
    pub fn all(&self) -> impl Iterator<Item = Range<u64>> {
        self.0.iter().map(|(&start, &end)| start..end)
    }

    /// Takes the bytes of `range` out.
    pub fn remove(&mut self, range: Range<u64>) {
        for part in self.within(range.clone()) {
            let (&first, &last) =
                self.0.range(..=part.start).next_back().expect("a part is in an entry");
            self.0.remove(&first);
            if first < part.start {
                self.0.insert(first, part.start);
            }
            if part.end < last {
                self.0.insert(part.end, last);
            }
        }
    }

    /// The parts of `range` that are in the set, in order.
    pub fn within(&self, range: Range<u64>) -> Vec<Range<u64>> {
        if range.is_empty() {
            return Vec::new();
        }
        let before = self.0.range(..=range.start).next_back();
        let after = self.0.range(range.start + 1..range.end.max(range.start + 1));
        before
            .into_iter()
            .chain(after)
            .map(|(&start, &end)| start.max(range.start)..end.min(range.end))
            .filter(|part| part.start < part.end)
            .collect()
    }

    /// The parts of `range` that are not in the set, in order.
    pub fn missing(&self, range: Range<u64>) -> Vec<Range<u64>> {
        let mut at = range.start;
        let mut out = Vec::new();
        for part in self.within(range.clone()) {
            if at < part.start {
                out.push(at..part.start);
            }
            at = part.end;
        }
        if at < range.end {
            out.push(at..range.end);
        }
        out
    }

    /// Whether it has no bytes.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether any byte of `range` is in the set.
    pub fn any(&self, range: Range<u64>) -> bool {
        // The last one that starts before the end has the highest end of these.
        let last = self.0.range(..range.end).next_back();
        !range.is_empty() && last.is_some_and(|(_, &end)| end > range.start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_of_ranges_holds_the_same_bytes_as_a_list_of_flags() {
        let mut flags = [false; 200];
        let mut set = Ranges::default();
        let mut random = 1u32;
        let mut next = |limit: u32| {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            u64::from((random >> 8) % limit)
        };
        for step in 0..4000 {
            let start = next(200);
            let end = (start + next(30)).min(200);
            let add = next(2) == 0;
            if add {
                set.add(start..end);
            } else {
                set.remove(start..end);
            }
            flags[start as usize..end as usize].fill(add);

            let from = next(200);
            let to = (from + next(80)).min(200);
            let mut found = [false; 200];
            for part in set.within(from..to) {
                found[part.start as usize..part.end as usize].fill(true);
            }
            let mut absent = [false; 200];
            for part in set.missing(from..to) {
                absent[part.start as usize..part.end as usize].fill(true);
            }
            for at in 0..200 {
                let inside = (from..to).contains(&(at as u64));
                assert_eq!(found[at], inside && flags[at], "step {step}, byte {at}");
                assert_eq!(absent[at], inside && !flags[at], "step {step}, byte {at}");
            }
            assert_eq!(set.any(from..to), flags[from as usize..to as usize].contains(&true));
        }
        for ((_, end), (start, _)) in set.0.iter().zip(set.0.iter().skip(1)) {
            assert!(end < start, "two ranges touch");
        }
    }
}
