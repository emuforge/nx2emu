//! The compressor: loud sound becomes less loud, by the power of all channels together.
//!
//! What it does is the reference formula, whose own names for most of these numbers are only their offsets.

use crate::fixed::Fixed;
use crate::lines::Line;
use crate::raw::float;

#[derive(Debug)]
pub(super) struct Compressor {
    power: f32,
    /// The gain that was wanted last, and the one that it is at.
    wanted: f32,
    gain: f32,
    /// Below the first level nothing happens, and above the second one all of it.
    levels: [f32; 2],
    knee: f32,
    volume: f32,
}

#[allow(clippy::approx_constant, reason = "the numbers of the base, which are cut")]
/// Decibels as a factor. Whole powers of two are lost in it, as in the base.
fn factor(decibels: f32) -> f32 {
    let power = decibels / 20. * 3.3219;
    2_f32.powf((power - power.trunc()) * 0.69315)
}

impl Compressor {
    pub fn new(numbers: &[u8]) -> Self {
        let mut new =
            Self { power: 0., wanted: 1., gain: 1., levels: [0.; 2], knee: 0., volume: 0. };
        new.set(numbers);
        new
    }

    pub fn set(&mut self, numbers: &[u8]) {
        let [threshold, ratio, volume] = [0x14, 0x18, 0x30].map(|at| float(numbers, at));
        let part = 1. / ratio;
        let more = if numbers[0x35] != 0 { threshold * 0.5 * (part - 1.) - 3. } else { 0. };
        self.volume = factor(volume + more);
        self.knee = (1. - part) / 6.;
        self.levels = [threshold - 1.5, threshold + 1.5];
    }

    pub fn run(&mut self, numbers: &[u8], lines: &mut [Line], samples: usize) {
        let [threshold, ratio, follow, down, up] =
            [0x14, 0x18, 0x24, 0x28, 0x2c].map(|at| float(numbers, at));
        let before = self.power;
        for n in 0..samples {
            let power = lines.iter().fold(0., |sum, line| {
                let sample = Fixed::<15>::from_int(line[n]);
                sum + (sample * sample).to_f32()
            });
            self.power += follow * (power / lines.len() as f32 - before);
            let (mut level, mut wanted) = (-100., 0.);
            if f64::from(self.power) >= 1.0e-10 {
                (level, wanted) = (self.power.log10() * 10., 1.);
            }
            if level >= self.levels[0] {
                let over = level - self.levels[0];
                wanted = factor(if level >= self.levels[1] {
                    ((1. / ratio) - 1.) * (level - threshold)
                } else {
                    over * over * -self.knee
                });
            }
            let mut speed = down;
            let mut now = wanted;
            let change = self.wanted - wanted;
            if change <= 0.08 {
                speed = up;
                if change >= -0.08 && (self.gain - wanted).abs() >= 0.001 {
                    now = self.wanted;
                }
            }
            self.wanted = now;
            self.gain += (wanted - self.gain) * speed;
            for line in lines.iter_mut() {
                line[n] = (line[n] as f32 * self.gain * self.volume) as i32;
            }
        }
    }
}
