//! What the two reverbs share: a delay, and how four of them are heard on up to six channels.

use super::{CENTER, LOW, Q14};

/// The longest delay that is made, in samples. No game asks for more than a small part of it.
pub(super) const MOST: i64 = 1 << 22;

/// A delay: samples go in at one place and come out at another.
#[derive(Default, Debug)]
pub(super) struct Ring {
    data: Vec<Q14>,
    /// Both places go back to 0 here.
    pub end: usize,
    pub input: usize,
    pub output: usize,
    /// The delay now, and the longest one.
    pub delay: i32,
    pub longest: i32,
    pub gain: Q14,
}

impl Ring {
    pub fn new(delay: i64) -> Self {
        let delay = delay.clamp(0, MOST);
        Self {
            data: vec![Q14::default(); delay as usize + 1],
            end: delay as usize,
            delay: delay as i32,
            longest: delay as i32,
            ..Self::default()
        }
    }

    pub fn read(&self) -> Q14 {
        self.data[self.output]
    }

    pub fn write(&mut self, sample: Q14) {
        self.data[self.input] = sample;
        self.input = self.after(self.input);
    }

    /// Goes on with what is read.
    pub fn go_on(&mut self) {
        self.output = self.after(self.output);
    }

    fn after(&self, at: usize) -> usize {
        if at + 1 >= self.end { 0 } else { at + 1 }
    }

    /// A sample that went in a while ago. `round` is after how many places the ring begins again.
    pub fn tap(&self, ago: i32, round: i32) -> Q14 {
        let at = self.input as i64 - (i64::from(ago) + 1);
        let at = if at < 0 { at + i64::from(round) } else { at };
        usize::try_from(at).ok().and_then(|at| self.data.get(at)).copied().unwrap_or_default()
    }
}

/// How each of four delays gets the others' sound.
pub(super) fn cross(from: [Q14; 4], add: Q14) -> [Q14; 4] {
    let [a, b, c, d] = from;
    [c + b + add, -a - d + add, a - d + add, b - c + add]
}

/// Which delay a channel hears. The center has a delay of its own.
pub(super) fn heard(from: [Q14; 4], channels: usize, center: impl FnOnce(Q14) -> Q14) -> [Q14; 6] {
    let [a, b, c, d] = from;
    let mut all = [a, b, c, d, Q14::default(), Q14::default()];
    if channels == 6 {
        all = [a, b, c - d, d, c, d];
        all[CENTER] = center(all[CENTER] * 0.5);
        all[LOW] = d;
    }
    all
}

/// 10 to the power of a number that is not above 0.
pub(super) fn power_of_ten(value: f32) -> f32 {
    if value >= 0. {
        1.
    } else if value <= -5.3 {
        0.
    } else {
        10_f32.powf(value)
    }
}

pub(super) fn radians(degrees: f32) -> f32 {
    degrees * std::f32::consts::PI / 180.
}
