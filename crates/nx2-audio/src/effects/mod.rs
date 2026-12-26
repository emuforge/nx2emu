//! Effects of a mix.

mod auxiliary;
mod compressor;
mod delay;
mod i3dl2;
mod limiter;
mod reverb;
mod ring;

use crate::filter::{Kept, Weights, filter};
use crate::fixed::Fixed;
use crate::lines::{Line, Lines, MOST_SAMPLES, Precision};
use crate::raw::{Guest, floats, half, halves, long, word};

pub(crate) type Q14 = Fixed<14>;

/// The channels of an effect: front left and right, center, low, back left and right.
const CENTER: usize = 2;
const LOW: usize = 3;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
enum Usage {
    #[default]
    Nothing,
    New,
    On,
    Off,
}

/// What an effect does with new numbers.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
enum Change {
    /// It begins anew.
    #[default]
    Begin,
    /// It goes on with other numbers.
    Go,
    Nothing,
}

impl Change {
    fn read(raw: u8) -> Self {
        match raw {
            0 => Self::Begin,
            1 => Self::Go,
            _ => Self::Nothing,
        }
    }
}

/// What an effect keeps from frame to frame.
#[derive(Debug, Default)]
enum State {
    #[default]
    Nothing,
    Delay(Box<delay::Delay>),
    Reverb(Box<reverb::Reverb>),
    I3dl2(Box<i3dl2::I3dl2>),
    Filter(Box<[Kept; 6]>),
    Limiter(limiter::Limiter),
    Compressor(compressor::Compressor),
}

/// What an effect is given in a frame.
pub(crate) struct Place<'a> {
    pub lines: &'a mut Lines,
    /// The first buffer of its mix.
    pub first: usize,
    pub guest: Guest<'a>,
    pub precision: Precision,
    pub revision: u32,
}

#[derive(Default, Debug)]
pub(crate) struct Effect {
    kind: u8,
    on: bool,
    usage: Usage,
    change: Change,
    mix: usize,
    order: usize,
    numbers: Vec<u8>,
    state: State,
    /// The rings of the game, for the effects that hand it samples.
    rings: [u64; 2],
}

impl Effect {
    pub const SIZE: usize = 0xc0;
    const MIXER: u8 = 1;
    const AUX: u8 = 2;
    const DELAY: u8 = 3;
    const REVERB: u8 = 4;
    const I3DL2: u8 = 5;
    const FILTER: u8 = 6;
    const LIMITER: u8 = 7;
    const CAPTURE: u8 = 8;
    const COMPRESSOR: u8 = 9;

    pub fn update(&mut self, raw: &[u8], revision: u32) {
        if self.kind != raw[0] {
            *self = Self { kind: raw[0], ..Self::default() };
        }
        let new = raw[1] != 0;
        let mut numbers = raw[0x20..].to_vec();
        let counted = [Self::DELAY, Self::REVERB, Self::I3DL2].contains(&self.kind);
        let mut change = Change::read(numbers[self.change_at(revision)]);
        if counted {
            let valid = |count: i16| [1, 2, 4, 6].contains(&count);
            if !valid(half(&numbers, 0xc)) {
                return;
            }
            let said = valid(half(&numbers, 0xe));
            if !said {
                numbers.copy_within(0xc..0xe, 0xe);
            }
            // A change that no frame has taken yet stays.
            if !said || self.change != Change::Nothing {
                change = self.change;
            }
        }
        if new && self.kind != 0 {
            self.usage = Usage::New;
            if counted || self.kind == Self::LIMITER {
                change = Change::Begin;
            }
            // The rings lie behind two lists of numbers: the game's and the renderer's.
            self.rings = [long(&numbers, 0x40), long(&numbers, 0x50)];
        }
        self.change = change;
        self.on = raw[2] != 0;
        (self.mix, self.order) = (word(raw, 4) as usize, word(raw, 0x18) as usize);
        self.numbers = numbers;
    }

    /// Where the numbers of each kind say what to do with them.
    fn change_at(&self, revision: u32) -> usize {
        match self.kind {
            Self::DELAY | Self::COMPRESSOR => 0x34,
            Self::REVERB | Self::LIMITER => 0x40,
            Self::I3DL2 => 0x48,
            Self::FILTER if revision >= 9 => 0x25,
            Self::FILTER => 0x17,
            _ => 0,
        }
    }

    /// The mix that it belongs to, and its place there.
    pub fn place(&self) -> Option<(usize, usize)> {
        (self.kind != 0).then_some((self.mix, self.order))
    }

    /// Whether it is in use or let go of, and what the limiter measured.
    pub fn status(&self, active: bool, size: usize) -> Vec<u8> {
        let used = match self.usage {
            Usage::New => true,
            Usage::Off => false,
            Usage::On | Usage::Nothing => active,
        };
        let mut status = vec![0; size];
        status[0] = if used { 3 } else { 4 };
        if let State::Limiter(limiter) = &self.state
            && let Some(measured) = status.get_mut(0x10..0x40)
        {
            let values = limiter.loudest.iter().chain(&limiter.quietest);
            for (out, value) in measured.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                *out = value.to_le_bytes();
            }
        }
        status
    }

    pub fn run(&mut self, place: &mut Place) {
        let on = self.on;
        match self.kind {
            Self::MIXER if on => {
                for n in 0..word(&self.numbers, 0x90).min(24) as usize {
                    let [from, to] = [n, 0x18 + n].map(|at| self.buffer(place, at));
                    let [volume] = floats(&self.numbers, 0x30 + n * 4);
                    place.lines.mix(from, to, volume, place.precision);
                }
            }
            Self::AUX => auxiliary::run(self, place),
            Self::CAPTURE => auxiliary::capture(self, place),
            Self::FILTER => self.filter(place),
            Self::DELAY | Self::REVERB | Self::I3DL2 | Self::LIMITER | Self::COMPRESSOR => {
                self.whole(place);
            }
            _ => {}
        }
        self.usage = if on { Usage::On } else { Usage::Off };
        self.change = Change::Nothing;
    }

    fn buffer(&self, place: &Place, at: usize) -> usize {
        place.first + usize::from(self.numbers[at])
    }

    fn filter(&mut self, place: &mut Place) {
        let new = place.revision >= 9;
        let count = self.numbers[if new { 0x24 } else { 0x16 }].min(6);
        let weights = if new {
            Weights::cut(floats(&self.numbers, 0x10), floats(&self.numbers, 0x1c))
        } else {
            Weights::Whole(halves(&self.numbers, 0xc), halves(&self.numbers, 0x12))
        };
        // Up to version 5, new numbers cleared what the filter kept.
        let begin = self.change == Change::Begin
            || self.change == Change::Go && place.revision < 6
            || !matches!(self.state, State::Filter(_));
        if begin && self.on {
            self.state = State::Filter(Box::default());
        }
        for n in 0..usize::from(count) {
            let [from, to] = [n, 6 + n].map(|at| self.buffer(place, at));
            place.lines.copy(from, to);
            if self.on
                && let State::Filter(kept) = &mut self.state
                && let Some(line) = place.lines.get_mut(to)
            {
                filter(line, weights, &mut kept[n], place.revision < 7);
            }
        }
    }

    /// The effects that work on all channels at once.
    fn whole(&mut self, place: &mut Place) {
        let count = half(&self.numbers, 0xe);
        if ![1, 2, 4, 6].contains(&count) {
            return;
        }
        let count = count as usize;
        let mut from: Vec<_> = (0..count).map(|n| self.buffer(place, n)).collect();
        let mut to: Vec<_> = (0..count).map(|n| self.buffer(place, 6 + n)).collect();
        let counted = [Self::DELAY, Self::REVERB, Self::I3DL2].contains(&self.kind);
        if counted && place.revision < 11 && count == 6 {
            // The old order: front, back, center, low.
            for at in [&mut from, &mut to] {
                at.swap(2, 4);
                at.swap(3, 5);
            }
        }
        if !self.on {
            from.iter().zip(&to).for_each(|(from, to)| place.lines.copy(*from, *to));
            return;
        }
        self.renew(place.revision);
        let mut lines: Vec<Line> = from.iter().map(|at| place.lines.get(*at)).collect();
        let samples = place.lines.samples;
        let numbers = &self.numbers;
        match &mut self.state {
            State::Delay(delay) => delay.run(numbers, &mut lines, samples),
            State::Reverb(reverb) => reverb.run(numbers, &mut lines, samples),
            State::I3dl2(reverb) => reverb.run(&mut lines, samples),
            State::Limiter(limiter) => limiter.run(numbers, &mut lines, samples),
            State::Compressor(compressor) => compressor.run(numbers, &mut lines, samples),
            State::Nothing | State::Filter(_) => return,
        }
        to.iter().zip(&lines).for_each(|(at, line)| place.lines.set(*at, line));
    }

    /// Begins anew or takes new numbers.
    fn renew(&mut self, revision: u32) {
        let numbers = &self.numbers;
        match (&mut self.state, self.change) {
            (State::Nothing, _) | (_, Change::Begin) => {
                self.state = match self.kind {
                    Self::DELAY => State::Delay(Box::new(delay::Delay::new(numbers))),
                    Self::REVERB => {
                        State::Reverb(Box::new(reverb::Reverb::new(numbers, revision >= 3)))
                    }
                    Self::I3DL2 => State::I3dl2(Box::new(i3dl2::I3dl2::new(numbers))),
                    Self::LIMITER => State::Limiter(limiter::Limiter::new(numbers)),
                    _ => State::Compressor(compressor::Compressor::new(numbers)),
                }
            }
            (_, Change::Nothing) => {}
            (State::Delay(delay), Change::Go) => delay.set(numbers),
            (State::Reverb(reverb), Change::Go) => reverb.set(numbers),
            (State::I3dl2(reverb), Change::Go) => reverb.set(numbers),
            (State::Compressor(compressor), Change::Go) => compressor.set(numbers),
            (State::Limiter(_) | State::Filter(_), Change::Go) => {}
        }
        if self.kind == Self::LIMITER
            && let State::Limiter(limiter) = &mut self.state
            && std::mem::take(&mut self.numbers[0x42]) != 0
        {
            limiter.forget();
        }
    }
}

/// The samples of one moment, of all channels.
fn moment<const N: usize>(lines: &[Line], at: usize) -> [i32; N] {
    std::array::from_fn(|channel| lines[channel][at])
}

const _: () = assert!(MOST_SAMPLES == 240);
