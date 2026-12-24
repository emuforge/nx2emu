//! The limiter: it hears loud sound a moment before it plays it, and turns it down.

use crate::fixed::Fixed;
use crate::lines::Line;
use crate::raw::{float, half, number};

type Q15 = Fixed<15>;

#[derive(Debug, Default)]
pub(super) struct Limiter {
    channels: Vec<Channel>,
    /// What a game can ask for: the loudest sample, and how far the volume went down.
    pub loudest: [f32; 6],
    pub quietest: [f32; 6],
}

#[derive(Debug)]
struct Channel {
    level: Q15,
    gain: Q15,
    /// The sound that it has heard and not played.
    ahead: Vec<Q15>,
    at: usize,
}

/// 1 / value to about 8 bits, as the console's processor estimates it.
fn estimate(value: f64) -> f64 {
    let steps = (value * 512.) as i32;
    let near = 1. / ((f64::from(steps) + 0.5) / 512.);
    f64::from((256. * near + 0.5) as i32) / 256.
}

impl Limiter {
    pub fn new(numbers: &[u8]) -> Self {
        /// A second. Games look ahead for some milliseconds.
        const MOST: i32 = 48_000;
        let ahead = number(numbers, 0x3c).clamp(1, MOST) as usize;
        let channel = || Channel {
            level: Q15::default(),
            gain: Q15::from_int(1),
            ahead: vec![Q15::default(); ahead],
            at: 0,
        };
        let channels = std::iter::repeat_with(channel).take(half(numbers, 0xe) as usize).collect();
        Self { channels, loudest: [0.; 6], quietest: [1.; 6] }
    }

    /// Begins to measure anew.
    pub fn forget(&mut self) {
        (self.loudest, self.quietest) = ([0.; 6], [1.; 6]);
    }

    pub fn run(&mut self, numbers: &[u8], lines: &mut [Line], samples: usize) {
        let [attack, release, threshold, volume, out_volume] =
            [0x24, 0x28, 0x2c, 0x30, 0x34].map(|at| float(numbers, at));
        let measures = numbers[0x41] != 0;
        let refines = numbers[0x43] != 1;
        for (n, (line, channel)) in lines.iter_mut().zip(&mut self.channels).enumerate() {
            let ahead = (number(numbers, 0x38).max(1) as usize).min(channel.ahead.len());
            for out in &mut line[..samples] {
                let sample = Fixed::<15>(i64::from(*out)) * volume;
                let loud = if sample.0 < 0 { -sample } else { sample };
                let speed = if loud > channel.level { attack } else { release };
                channel.level += Q15::from_f32(((loud - channel.level) * speed).to_f32());
                let level = channel.level;
                let mut inverse = Q15::from_f64(estimate(level.to_f64()));
                if refines {
                    let two = Q15::from_int(2);
                    inverse = two - level * (two - level * inverse);
                }
                let wanted = if level > Q15::from_f32(threshold) {
                    Q15::from_f32(threshold) * inverse
                } else {
                    Q15::from_int(1)
                };
                let speed = if wanted < channel.gain { attack } else { release };
                channel.gain += (wanted - channel.gain) * speed;
                let place = channel.at.min(ahead - 1);
                let old = std::mem::replace(&mut channel.ahead[place], sample);
                channel.at = (place + 1) % ahead;
                let sound = old * channel.gain * out_volume * Q15::from_int(32768);
                *out = sound.round().clamp(i32::MIN.into(), i32::MAX.into()) as i32;
                if measures {
                    self.loudest[n] = self.loudest[n].max(loud.to_f32());
                    self.quietest[n] = self.quietest[n].min(channel.gain.to_f32());
                }
            }
        }
    }
}
