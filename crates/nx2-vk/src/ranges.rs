//! A set of bytes, kept as ranges that do not touch.

use std::collections::BTreeMap;
use std::ops::Range;

use nx2_types::PAGE_SIZE;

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

/// A set of bytes of memory with a bit for each page, as most questions are about pages that have none.
#[derive(Debug)]
pub struct Paged {
    set: Ranges,
    /// Whether a page has bytes of the set.
    pages: Vec<u64>,
}

impl Paged {
    pub fn new(size: u64) -> Self {
        let words = size.div_ceil(PAGE_SIZE).div_ceil(64);
        Self { set: Ranges::default(), pages: vec![0; words as usize] }
    }

    /// The words that have the bits of a range's pages, and those bits.
    fn words(range: &Range<u64>) -> impl Iterator<Item = (usize, u64)> + use<> {
        let pages = range.start / PAGE_SIZE..range.end.div_ceil(PAGE_SIZE);
        let words = if range.is_empty() { 0..0 } else { pages.start / 64..pages.end.div_ceil(64) };
        words.map(move |word| {
            let from = pages.start.max(word * 64) - word * 64;
            let to = pages.end.min((word + 1) * 64) - word * 64;
            (word as usize, u64::MAX << from & u64::MAX >> (64 - to))
        })
    }

    /// Whether a page of `range` has bytes of the set. There are none behind the end of memory.
    fn is_near(&self, range: &Range<u64>) -> bool {
        let mut words = Self::words(range);
        words.any(|(word, bits)| self.pages.get(word).is_some_and(|pages| pages & bits != 0))
    }

    pub fn add(&mut self, range: Range<u64>) {
        Self::words(&range).for_each(|(word, bits)| self.pages[word] |= bits);
        self.set.add(range);
    }

    pub fn remove(&mut self, range: Range<u64>) {
        if !self.is_near(&range) {
            return;
        }
        Self::words(&range).for_each(|(word, bits)| self.pages[word] &= !bits);
        // The pages at both ends can have other bytes.
        let ends = [range.start / PAGE_SIZE, (range.end - 1) / PAGE_SIZE];
        self.set.remove(range);
        for page in ends {
            if self.set.any(page * PAGE_SIZE..(page + 1) * PAGE_SIZE) {
                self.pages[page as usize / 64] |= 1 << (page % 64);
            }
        }
    }

    /// The set itself.
    pub fn set(&self) -> &Ranges {
        &self.set
    }

    pub fn within(&self, range: Range<u64>) -> Vec<Range<u64>> {
        if self.is_near(&range) { self.set.within(range) } else { Vec::new() }
    }

    pub fn missing(&self, range: Range<u64>) -> Vec<Range<u64>> {
        self.set.missing(range)
    }

    pub fn any(&self, range: Range<u64>) -> bool {
        self.is_near(&range) && self.set.any(range)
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

    #[test]
    fn a_set_with_pages_gives_the_same_answers_as_without() {
        const SIZE: u64 = 200 * PAGE_SIZE;
        let (mut plain, mut paged) = (Ranges::default(), Paged::new(SIZE));
        let mut random = 1u32;
        let mut next = |limit: u64| {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            u64::from(random >> 8) % limit
        };
        let mut found = [0; 2];
        for step in 0..20_000 {
            let mut range = || {
                // Ends at pages, near them and anywhere, and lengths from nothing to more than a word of bits.
                let start = next(200) * PAGE_SIZE
                    + [0, 1, PAGE_SIZE - 1, next(PAGE_SIZE)][next(4) as usize];
                let length = [next(4), next(3) * PAGE_SIZE, next(90 * PAGE_SIZE)][next(3) as usize];
                start..(start + length).min(SIZE)
            };
            let (changed, asked) = (range(), range());
            if step / 50 % 3 == 0 {
                plain.add(changed.clone());
                paged.add(changed);
            } else {
                plain.remove(changed.clone());
                paged.remove(changed);
            }
            assert_eq!(paged.any(asked.clone()), plain.any(asked.clone()), "step {step}");
            assert_eq!(paged.within(asked.clone()), plain.within(asked.clone()), "step {step}");
            assert_eq!(paged.missing(asked.clone()), plain.missing(asked.clone()), "step {step}");
            found[usize::from(plain.any(asked))] += 1;
            for page in 0..200 {
                let bytes = page * PAGE_SIZE..(page + 1) * PAGE_SIZE;
                assert_eq!(
                    paged.is_near(&bytes),
                    plain.any(bytes.clone()),
                    "step {step}, page {page}"
                );
            }
        }
        assert!(found[0] > 1000 && found[1] > 1000, "{found:?}");
        paged.add(SIZE - 8..SIZE);
        assert!(paged.any(SIZE - 1..SIZE + (1 << 30)) && !paged.any(SIZE..SIZE + (1 << 30)));
        assert_eq!(paged.within(SIZE - 4..SIZE + (1 << 30)).last(), Some(&(SIZE - 4..SIZE)));
    }
}
