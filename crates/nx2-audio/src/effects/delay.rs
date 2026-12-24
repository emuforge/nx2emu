//! The delay: each channel is repeated, and can go over to the ones next to it.

use super::Q14;
use super::ring::MOST;
use crate::fixed::Fixed;
use crate::lines::Line;
use crate::raw::{half, word};

/// Which channels hear which: `S` for the same one, `N` for one next to it.
const S: u8 = 1;
const N: u8 = 2;
/// The same one, without the loss that the others have.
const L: u8 = 3;
const FOUR: [[u8; 6]; 6] = [
    [S, N, N, 0, 0, 0],
    [N, S, 0, N, 0, 0],
    [N, 0, S, N, 0, 0],
    [0, N, N, S, 0, 0],
    [0; 6],
    [0; 6],
];
const SIX: [[u8; 6]; 6] = [
    [S, 0, N, 0, N, 0],
    [0, S, N, 0, 0, N],
    [N, N, S, 0, 0, 0],
    [0, 0, 0, L, 0, 0],
    [N, 0, 0, 0, S, N],
    [0, N, 0, 0, N, S],
];

#[derive(Debug)]
pub(super) struct Delay {
    lines: Vec<(Vec<Q14>, usize)>,
    /// How much of a channel comes back in it, and in those next to it.
    same: Q14,
    next: Q14,
    /// How much of the last sample stays, so that each round is duller.
    stays: Q14,
    last: [Q14; 6],
}

fn number(numbers: &[u8], at: usize) -> Q14 {
    Fixed(i64::from(word(numbers, at) as i32))
}

impl Delay {
    pub fn new(numbers: &[u8]) -> Self {
        let rate = number(numbers, 0x18);
        let most = Fixed::<32>::from_f32(0.064).0 as i128
            * i128::from(rate.floor())
            * i128::from(word(numbers, 0x10));
        let time = Q14::from_int(word(numbers, 0x14) as i32) * (rate / Q14::from_int(1000));
        let length = time.floor().min((most >> 32) as i64).clamp(1, MOST) as usize;
        let channels = half(numbers, 0xe) as usize;
        let mut delay = Self {
            lines: vec![(vec![Q14::default(); length], 0); channels],
            same: Q14::default(),
            next: Q14::default(),
            stays: Q14::default(),
            last: Default::default(),
        };
        delay.set(numbers);
        delay
    }

    pub fn set(&mut self, numbers: &[u8]) {
        let back = number(numbers, 0x20) * 0.979_980_47;
        let over = number(numbers, 0x2c);
        let channels = self.lines.len();
        self.same = if channels == 1 { back } else { back * (Q14::from_int(1) - over) };
        self.next = if channels > 2 { Fixed(over.0 >> 1) } else { over } * back;
        self.stays = number(numbers, 0x30) * 0.949_951_2;
    }

    pub fn run(&mut self, numbers: &[u8], lines: &mut [Line], samples: usize) {
        let [volume, plain, wet, dry] = [0x1c, 0x20, 0x24, 0x28].map(|at| number(numbers, at));
        let heard = if lines.len() == 6 { &SIX } else { &FOUR };
        let goes_in = Q14::from_int(1) - self.stays;
        for n in 0..samples {
            let mut old = [Q14::default(); 6];
            for (old, (line, at)) in old.iter_mut().zip(&self.lines) {
                *old = line[*at];
            }
            for (channel, out) in lines.iter_mut().enumerate() {
                let input = Q14::from_int(out[n].wrapping_mul(64));
                let back = old.iter().zip(heard).fold(Q14::default(), |sum, (sample, row)| {
                    let gain = match row[channel] {
                        S => self.same,
                        N => self.next,
                        L => plain,
                        _ => return sum,
                    };
                    sum + *sample * gain
                });
                let new = input * volume + back;
                self.last[channel] = new * goes_in + self.last[channel] * self.stays;
                let (line, at) = &mut self.lines[channel];
                line[*at] = self.last[channel];
                *at = (*at + 1) % line.len();
                out[n] = (input * dry + old[channel] * wet).floor() as i32 / 64;
            }
        }
    }
}
