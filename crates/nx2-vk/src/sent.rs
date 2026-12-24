//! What the card wrote and has copied for the processor since, but guest memory does not have yet.

use std::collections::BTreeMap;
use std::ops::Range;

/// Where some bytes of guest memory were copied to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Piece {
    end: u64,
    /// The number of the copy, and where the first byte is in it.
    copy: u64,
    offset: u64,
}

/// The copies. Each byte of guest memory is in one of them at most, in the last that was made of it.
#[derive(Debug)]
pub struct Sent<T> {
    /// By the address of their first byte.
    pieces: BTreeMap<u64, Piece>,
    /// Each copy with the bytes of it that still count.
    copies: BTreeMap<u64, (T, u64)>,
    next: u64,
    /// Copies of which no byte counts any more.
    pub done: Vec<T>,
}

impl<T> Default for Sent<T> {
    fn default() -> Self {
        Self { pieces: BTreeMap::new(), copies: BTreeMap::new(), next: 0, done: Vec::new() }
    }
}

impl<T> Sent<T> {
    pub fn len(&self) -> usize {
        self.copies.len()
    }

    /// Notes a copy of these bytes, which lie in it one behind the other.
    pub fn add(&mut self, copy: T, parts: impl IntoIterator<Item = Range<u64>>) {
        let number = self.next;
        self.next += 1;
        let mut offset = 0;
        self.copies.insert(number, (copy, 0));
        for part in parts.into_iter().filter(|part| !part.is_empty()) {
            self.cut(&part);
            let size = part.end - part.start;
            self.pieces.insert(part.start, Piece { end: part.end, copy: number, offset });
            self.copies.get_mut(&number).expect("it was just added").1 += size;
            offset += size;
        }
        self.drop_if_done(number);
    }

    fn drop_if_done(&mut self, number: u64) {
        if self.copies.get(&number).is_some_and(|(_, left)| *left == 0) {
            self.done.extend(self.copies.remove(&number).map(|(copy, _)| copy));
        }
    }

    /// The parts of a range that were copied, each with the copy and the place in it.
    pub fn within(&self, range: &Range<u64>) -> Vec<(Range<u64>, u64, u64)> {
        let first = self.pieces.range(..=range.start).next_back().map_or(range.start, |it| *it.0);
        self.pieces
            .range(first..range.end.max(first))
            .map(|(&start, piece)| {
                let part = start.max(range.start)..piece.end.min(range.end);
                (part.clone(), piece.copy, piece.offset + part.start.wrapping_sub(start))
            })
            .filter(|(part, ..)| part.start < part.end)
            .collect()
    }

    /// The copy of a number that [`Sent::within`] gave.
    pub fn copy(&mut self, number: u64) -> Option<&mut T> {
        self.copies.get_mut(&number).map(|(copy, _)| copy)
    }

    /// The bytes of a range do not count any more.
    pub fn cut(&mut self, range: &Range<u64>) {
        if self.pieces.is_empty() {
            return;
        }
        for (part, copy, _) in self.within(range) {
            let (&start, &piece) =
                self.pieces.range(..=part.start).next_back().expect("a part is in a piece");
            self.pieces.remove(&start);
            if start < part.start {
                self.pieces.insert(start, Piece { end: part.start, ..piece });
            }
            if part.end < piece.end {
                let offset = piece.offset + part.end - start;
                self.pieces.insert(part.end, Piece { offset, ..piece });
            }
            if let Some((_, left)) = self.copies.get_mut(&copy) {
                *left -= part.end - part.start;
            }
            self.drop_if_done(copy);
        }
    }

    /// Forgets the oldest copy.
    pub fn drop_oldest(&mut self) {
        let Some((number, (copy, _))) = self.copies.pop_first() else { return };
        self.pieces.retain(|_, piece| piece.copy != number);
        self.done.push(copy);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_byte_is_in_the_last_copy_of_it() {
        let mut random = 1u32;
        let mut next = |limit: u32| {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            u64::from((random >> 8) % limit)
        };
        let mut sent = Sent::default();
        // For each byte the copy and the place in it.
        let mut model = [None; 300];
        for step in 0..5000u64 {
            let start = next(300);
            let range = start..(start + next(40)).min(300);
            let bytes = range.start as usize..range.end as usize;
            match next(8) {
                0..=3 => {
                    let second = range.end..(range.end + next(20)).min(300);
                    let all = [range.clone(), second.clone()];
                    sent.add(step, all.clone());
                    for (offset, at) in all.into_iter().flatten().enumerate() {
                        model[at as usize] = Some((step, offset as u64));
                    }
                }
                4..=6 => {
                    sent.cut(&range);
                    model[bytes].fill(None);
                }
                _ if sent.len() > 5 => {
                    let oldest = model.iter().flatten().map(|it| it.0).min();
                    sent.drop_oldest();
                    model
                        .iter_mut()
                        .filter(|it| it.map(|it| it.0) == oldest)
                        .for_each(|it| *it = None);
                }
                _ => {}
            }
            let mut found = [None; 300];
            for (part, number, offset) in sent.within(&(0..300)) {
                let copy = *sent.copy(number).unwrap();
                for at in part.clone() {
                    found[at as usize] = Some((copy, offset + at - part.start));
                }
            }
            assert_eq!(found, model, "step {step}");
            let mut left: Vec<_> = model.iter().flatten().map(|it| it.0).collect();
            left.sort_unstable();
            left.dedup();
            assert_eq!(sent.len(), left.len());
        }
        assert!(sent.done.len() > 1000);
    }
}
