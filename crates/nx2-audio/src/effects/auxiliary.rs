//! Effects that a game calculates itself: samples go into a ring in its memory and come back from another one.
//!
//! Before each ring lie two lists of numbers, the game's and the renderer's.

use super::{Effect, Place};
use crate::raw::{Guest, word};

/// The size of one list. In it: where to read, where to write, samples lost, and samples in all.
const LIST: u64 = 0x40;

/// A ring, for the channels of one frame.
struct Ring<'a> {
    guest: Guest<'a>,
    /// Its lists.
    lists: u64,
    /// Samples that fit in it.
    size: u32,
}

impl Ring<'_> {
    fn number(&self, at: u64) -> u32 {
        word(&self.guest.read(self.lists + at, 4), 0)
    }

    fn set(&self, at: u64, value: u32) {
        self.guest.write(self.lists + at, &value.to_le_bytes());
    }

    /// The pieces of a run of samples: their addresses and how many there are.
    fn pieces(&self, start: u32, count: usize) -> impl Iterator<Item = (u64, usize)> {
        let (size, data) = (self.size, self.lists + 2 * LIST);
        let first = ((size - start) as usize).min(count);
        let pieces = [(start, first), (0, count - first)];
        pieces.into_iter().map(move |(at, count)| (data + u64::from(at) * 4, count))
    }

    /// Where a channel begins, when it can be in the ring.
    fn start(&self, at: u32, channel: u32, samples: usize) -> Option<u32> {
        let start = at.checked_add(channel * samples as u32)?;
        (self.lists != 0 && samples as u32 <= self.size && start <= self.size).then_some(start)
    }

    fn write(&self, at: u32, channel: u32, line: &[i32]) {
        let Some(start) = self.start(at, channel, line.len()) else { return };
        let mut rest = line;
        for (address, count) in self.pieces(start, line.len()) {
            let (now, later) = rest.split_at(count);
            let data: Vec<u8> = now.iter().flat_map(|sample| sample.to_le_bytes()).collect();
            self.guest.write(address, &data);
            rest = later;
        }
    }

    fn read(&self, at: u32, channel: u32, line: &mut [i32]) {
        let Some(start) = self.start(at, channel, line.len()) else { return line.fill(0) };
        let mut rest = line;
        for (address, count) in self.pieces(start, rest.len()) {
            let (now, later) = rest.split_at_mut(count);
            let data = self.guest.read(address, count * 4);
            for (sample, raw) in now.iter_mut().zip(data.as_chunks::<4>().0) {
                *sample = i32::from_le_bytes(*raw);
            }
            rest = later;
        }
    }

    /// Where a list says to go on.
    fn place(&self, at: u64) -> u32 {
        self.number(at)
    }
}

const READ: u64 = 0;
const WRITE: u64 = 4;
const LOST: u64 = 8;
const TOTAL: u64 = 0xc;

pub(super) fn run(effect: &Effect, place: &mut Place) {
    let (guest, size) = (place.guest, word(&effect.numbers, 0x38));
    let [send, back] = effect.rings.map(|lists| Ring { guest, lists, size });
    if send.lists == 0 || back.lists == 0 {
        return;
    }
    let count = word(&effect.numbers, 0x30).min(24);
    let samples = place.lines.samples;
    let [to, from] = [send.place(LIST + WRITE), back.place(LIST + READ)];
    for channel in 0..count {
        let [input, output] = [0, 0x18].map(|at| effect.buffer(place, at + channel as usize));
        if !effect.on {
            place.lines.copy(input, output);
            continue;
        }
        send.write(to, channel, &place.lines.get(input)[..samples]);
        if let Some(line) = place.lines.get_mut(output) {
            back.read(from, channel, line);
        }
    }
    if !effect.on {
        for ring in [send, back] {
            [READ, WRITE, TOTAL].iter().for_each(|at| ring.set(LIST + at, 0));
        }
        return;
    }
    let step = count * samples as u32;
    for (ring, at, now) in [(&send, WRITE, to), (&back, READ, from)] {
        // The base goes on only when the last channel was in the ring.
        if count > 0 && ring.start(now, count - 1, samples).is_some() && size > 0 {
            ring.set(LIST + at, now.wrapping_add(step) % size);
        }
    }
}

/// Samples only go out, and the lists count what the game missed.
pub(super) fn capture(effect: &Effect, place: &mut Place) {
    let ring =
        Ring { guest: place.guest, lists: effect.rings[0], size: word(&effect.numbers, 0x38) };
    let count = word(&effect.numbers, 0x30).min(24);
    if ring.lists == 0 || count == 0 {
        return;
    }
    if !effect.on {
        return [READ, WRITE, TOTAL].iter().for_each(|at| ring.set(LIST + at, 0));
    }
    let samples = place.lines.samples;
    let at = ring.place(LIST + WRITE);
    for channel in 0..count {
        let input = effect.buffer(place, channel as usize);
        ring.write(at, channel, &place.lines.get(input)[..samples]);
    }
    if ring.size == 0 || ring.start(at, count - 1, samples).is_none() {
        return;
    }
    let step = count * samples as u32;
    let [total, seen] = [LIST + TOTAL, TOTAL].map(|at| ring.number(at));
    let ahead = total.wrapping_sub(seen);
    if ahead >= ring.size {
        let [lost, told] = [LIST + LOST, LOST].map(|at| ring.number(at));
        let more = lost.wrapping_add(step);
        let turned = more.wrapping_sub(told) < lost.wrapping_sub(told);
        ring.set(LIST + LOST, if turned { told.wrapping_sub(1) } else { more });
    }
    ring.set(LIST + WRITE, at.wrapping_add(step) % ring.size);
    let more = total.wrapping_add(step);
    let turned = more.wrapping_sub(seen) < ahead;
    ring.set(LIST + TOTAL, if turned { seen.wrapping_sub(1) } else { more });
}
