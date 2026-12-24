//! The reverb of the I3DL2 guideline: twenty early echoes, and four delays that feed each other.

use super::ring::{Ring, cross, heard, power_of_ten, radians};
use super::{LOW, Q14, moment};
use crate::lines::Line;
use crate::raw::{float, word};

const SHORTEST: [f32; 4] = [5., 6., 13., 14.];
const LONGEST: [f32; 4] = [45.704_2, 82.781_7, 149.938_3, 271.575_8];
const SPREADS: [[f32; 4]; 2] = [[17., 13., 9., 7.], [19., 11., 10., 6.]];
/// Times of the early echoes, as parts of the time that they take together, and their volumes.
const EARLY: [(f32, f32); 20] = [
    (0.017_136, 0.67096),
    (0.059_154, 0.61027),
    (0.161_733, 1.),
    (0.390_186, 0.3568),
    (0.425_262, 0.68361),
    (0.455_411, 0.65978),
    (0.689_737, 0.51939),
    (0.745_91, 0.24712),
    (0.833_844, 0.45945),
    (0.859_502, 0.45021),
    (0., 0.64196),
    (0.075_024, 0.54879),
    (0.168_788, 0.92925),
    (0.299_901, 0.3827),
    (0.337_443, 0.72867),
    (0.371_903, 0.69794),
    (0.599_011, 0.5464),
    (0.716_741, 0.24563),
    (0.817_859, 0.45214),
    (0.851_664, 0.44042),
];
/// Where each early echo is heard, for 1, 2, 4 and 6 channels.
const HEARD: [[usize; 20]; 4] = [
    [0; 20],
    [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1],
    [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0, 3, 3, 3],
    [2, 0, 0, 1, 1, 1, 1, 4, 4, 4, 1, 1, 1, 0, 0, 0, 0, 5, 5, 5],
];

#[derive(Debug)]
pub(super) struct I3dl2 {
    early: Ring,
    center: Ring,
    delays: [Ring; 4],
    spreads: [[Ring; 4]; 2],
    spread_gains: [f32; 2],
    times: [i32; 20],
    late: i32,
    early_gain: f32,
    late_gain: f32,
    dry: f32,
    /// A low pass before all: its last sample, how much of that stays, and how much of the new one goes in.
    low: [f32; 3],
    /// A filter in each delay: its numbers and what it keeps.
    filters: [[f32; 3]; 4],
    kept: [f32; 4],
}

impl I3dl2 {
    pub fn new(numbers: &[u8]) -> Self {
        let rate = Self::rate(numbers);
        let ring = |time: f32| Ring::new((Q14::from_f32(time) * rate).floor());
        let mut reverb = Self {
            early: ring(400.),
            center: ring(5.),
            delays: LONGEST.map(ring),
            spreads: SPREADS.map(|times| times.map(ring)),
            spread_gains: [0.; 2],
            times: [0; 20],
            late: 0,
            early_gain: 0.,
            late_gain: 0.,
            dry: 0.,
            low: [0.; 3],
            filters: [[0.; 3]; 4],
            kept: [0.; 4],
        };
        let longest = |ring: &mut Ring| ring.input = ring.delay as usize;
        [&mut reverb.early, &mut reverb.center].into_iter().for_each(longest);
        reverb.delays.iter_mut().chain(reverb.spreads.iter_mut().flatten()).for_each(longest);
        reverb.set(numbers);
        reverb
    }

    /// Samples in a millisecond.
    fn rate(numbers: &[u8]) -> Q14 {
        Q14::from_f32(word(numbers, 0x14).min(96_000) as f32 / 1000.)
    }

    #[allow(clippy::approx_constant, reason = "a number of the base, which is cut")]
    pub fn set(&mut self, numbers: &[u8]) {
        let number = |at| float(numbers, at);
        let per_ms = Self::rate(numbers);
        let rate = word(numbers, 0x14) as f32;
        let gain = |more: f32| {
            power_of_ten(Q14::from_f32((number(0x28) + more).min(5000.) / 2000.).to_f32())
        };
        self.dry = number(0x44);
        self.early_gain = gain(number(0x2c));
        self.late_gain = gain(number(0x30));
        let high = Q14::from_f32(power_of_ten(number(0x18) / 2000.));
        let reference = number(0x1c);
        (self.low[1], self.low[2]) = if high >= Q14::from_int(1) {
            (0., 1.)
        } else {
            let angle = radians(reference * 256. / rate);
            let a = Q14::from_f32(1. - high.to_f32());
            let b = Q14::from_int(2) + Q14::from_f32(-angle.cos()) * (high * 2.);
            let c = (b.to_f32().powf(2.) + a.to_f32().powf(2.) * -4.).sqrt();
            let stays = ((b - Q14::from_f32(c)) / (a * 2.)).to_f32().min(0.99723);
            (stays, 1. - stays)
        };
        let [first, after] = [number(0x38), number(0x3c)];
        let samples = |time: f32| (Q14::from_f32(time) * per_ms).round() as i32;
        self.late = samples((first + after) * 1000.);
        let spread = number(0x34) * 0.6 * 0.01;
        self.spread_gains = [spread, spread * -0.9];
        for n in 0..4 {
            let part = number(0x40) / 100.;
            let wanted = samples(SHORTEST[n] + part * (LONGEST[n] - SHORTEST[n]));
            let ring = &mut self.delays[n];
            if (0..=ring.longest).contains(&wanted) {
                ring.delay = wanted;
                ring.input = (ring.output + wanted as usize) % (ring.longest as usize + 1);
            }
            let length = ring.delay + self.spreads[0][n].delay + self.spreads[1][n].delay;
            let a = length as f32 * -60. / (number(0x20) * rate);
            let b = a / number(0x24);
            let angle = radians(reference * 0.5 * 128. / rate);
            let c = angle.cos() / angle.sin();
            let d = power_of_ten((b - a) / 40.);
            let e = power_of_ten((b + a) / 40.) * 0.7071;
            self.filters[n] =
                [(c * d + 1.) * e / (c + d), (1. - c * d) * e / (c + d), (c - d) / (c + d)];
        }
        let time = (after * 0.9998 + 0.02) * 1000.;
        for (at, (part, _)) in self.times.iter_mut().zip(EARLY) {
            *at = samples(first * 1000. + time * part).min(self.early.longest);
        }
    }

    pub fn run(&mut self, lines: &mut [Line], samples: usize) {
        match lines.len() {
            1 => self.each::<1>(lines, samples, &HEARD[0]),
            2 => self.each::<2>(lines, samples, &HEARD[1]),
            4 => self.each::<4>(lines, samples, &HEARD[2]),
            _ => self.each::<6>(lines, samples, &HEARD[3]),
        }
    }

    fn each<const N: usize>(&mut self, lines: &mut [Line], samples: usize, at: &[usize; 20]) {
        let round = self.early.longest + 1;
        for n in 0..samples {
            let input = moment::<N>(lines, n);
            let late = self.early.tap(self.late, round);
            let mut out = [Q14::default(); 6];
            for ((time, (_, volume)), at) in self.times.iter().zip(EARLY).zip(at) {
                let echo = self.early.tap(*time, round) * volume;
                out[*at] += echo;
                if N == 6 {
                    out[LOW] += echo;
                }
            }
            let sum = input.iter().fold(Q14::default(), |sum, sample| sum + Q14::from_int(*sample));
            let [last, stays, new] = self.low;
            self.low[0] = (sum * new + Q14::from_f32(last * stays)).to_f32();
            self.early.write(Q14::from_f32(self.low[0]));
            self.early.go_on();

            let filtered = std::array::from_fn(|i| {
                let [now, before, keep] = self.filters[i];
                let sample = self.delays[i].read();
                let out = sample * now + Q14::from_f32(self.kept[i]);
                self.kept[i] = (out * keep + sample * before).to_f32();
                out
            });
            let mixed = cross(filtered, late * self.late_gain);
            let after = std::array::from_fn(|i| {
                let mut sample = mixed[i];
                for (rings, gain) in self.spreads.iter_mut().zip(self.spread_gains) {
                    let ring = &mut rings[i];
                    let new = sample - ring.read() * gain;
                    ring.write(new);
                    sample = ring.read() + new * gain;
                    ring.go_on();
                }
                self.delays[i].write(sample);
                self.delays[i].go_on();
                sample
            });
            let after = heard(after, N, |sample| {
                self.center.write(sample);
                let old = self.center.read();
                self.center.go_on();
                old
            });
            for (channel, line) in lines.iter_mut().enumerate() {
                let dry = Q14::from_f32(self.dry * input[channel] as f32);
                let sound = out[channel] * self.early_gain + after[channel] + dry;
                line[n] = sound.to_f32().clamp(-8_388_600., 8_388_600.) as i32;
            }
        }
    }
}
