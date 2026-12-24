//! The reverb with early echoes and four delays that feed each other.

use super::ring::{Ring, cross, heard, power_of_ten, radians};
use super::{LOW, Q14, moment};
use crate::lines::Line;
use crate::raw::word;

const DELAYS: [f32; 4] = [53.953_247, 79.192_566, 116.238_77, 170.615_3];
const SPREADS: [f32; 4] = [7., 9., 13., 17.];

/// Times of the early echoes, and of the late sound after them, for each kind of room.
const EARLY: [[f32; 11]; 5] = [
    [0., 3.5, 2.799988, 3.899963, 2.699951, 13.399963, 7.899963, 8.399963, 9.899963, 12., 12.5],
    [
        0., 11.799988, 5.5, 11.199951, 10.399963, 38.099976, 22.199951, 29.599976, 21.199951,
        24.799988, 40.,
    ],
    [0., 41.5, 20.5, 41.299988, 0., 29.5, 33.799988, 45.199_95, 46.799988, 0., 50.],
    [
        33.099976, 43.299988, 22.799988, 37.899963, 14.899963, 35.299988, 17.899963, 34.199_95, 0.,
        43.299988, 50.,
    ],
    [0.; 11],
];
const EARLY_GAINS: [[f32; 10]; 5] = [
    [
        0.699951, 0.679993, 0.699951, 0.679993, 0.699951, 0.679993, 0.699951, 0.679993, 0.679993,
        0.679993,
    ],
    [
        0.699951, 0.679993, 0.699951, 0.679993, 0.699951, 0.679993, 0.679993, 0.679993, 0.679993,
        0.679993,
    ],
    [0.5, 0.699951, 0.699951, 0.679993, 0.5, 0.679993, 0.679993, 0.699951, 0.679993, 0.],
    [
        0.929993, 0.919983, 0.869995, 0.859985, 0.939941, 0.809998, 0.799988, 0.769958, 0.759949,
        0.649963,
    ],
    [0.; 10],
];
const LATE: [[f32; 4]; 5] = [
    [53.953247, 79.192566, 116.238_77, 130.615_3],
    [53.953247, 79.192566, 116.238_77, 170.615_3],
    [5., 10., 5., 10.],
    [47.029_97, 71., 103., 170.],
    [53.953247, 79.192566, 116.238_77, 170.615_3],
];
const LATE_SPREADS: [[f32; 4]; 5] =
    [[7., 9., 13., 17.], [7., 9., 13., 17.], [1.; 4], [7., 7., 13., 9.], [7., 9., 13., 17.]];

/// Where each early echo is heard, for 1, 2, 4 and 6 channels.
const HEARD: [[usize; 10]; 4] = [
    [0; 10],
    [0, 0, 1, 1, 0, 1, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 1, 2, 2, 3, 3],
    [0, 0, 1, 1, 2, 2, 4, 4, 5, 5],
];

#[derive(Debug)]
pub(super) struct Reverb {
    before: Ring,
    center: Ring,
    times: [i32; 10],
    gains: [Q14; 10],
    late: i32,
    spreads: [Ring; 4],
    delays: [Ring; 4],
    /// What of a delay's sound comes back, and how much of the last one stays in it.
    back: [Q14; 4],
    stays: [Q14; 4],
    last: [Q14; 4],
}

/// A quarter of the way, so that a change is not heard as a jump.
fn nearer(now: Q14, wanted: Q14) -> Q14 {
    now + (wanted - now) / Q14::from_int(4)
}

impl Reverb {
    pub fn new(numbers: &[u8], long: bool) -> Self {
        let rate = Self::rate(numbers);
        let ring = |time: f32| Ring::new((Q14::from_f32(time) * rate).floor());
        let mut reverb = Self {
            before: ring(if long { 350. } else { 150. }),
            center: ring(5.),
            times: [0; 10],
            gains: Default::default(),
            late: 0,
            spreads: SPREADS.map(ring),
            delays: DELAYS.map(ring),
            back: Default::default(),
            stays: Default::default(),
            last: Default::default(),
        };
        reverb.set(numbers);
        reverb
    }

    /// Samples in a millisecond.
    fn rate(numbers: &[u8]) -> Q14 {
        Self::number(numbers, 0x10).clamp(Q14::default(), Q14::from_int(96))
    }

    fn number(numbers: &[u8], at: usize) -> Q14 {
        crate::fixed::Fixed(i64::from(word(numbers, at) as i32))
    }

    pub fn set(&mut self, numbers: &[u8]) {
        let one = Q14::from_int(1);
        let number = |at| Self::number(numbers, at);
        let rate = Self::rate(numbers).max(one);
        let [early, late] = [0x14, 0x20].map(|at| word(numbers, at).min(4) as usize);
        let wait = number(0x1c).max(Q14::default());
        let samples = |time: Q14, most: i32| ((time * rate).round() as i32).clamp(0, most);

        for (n, time) in self.times.iter_mut().enumerate() {
            let wanted = samples(wait + Q14::from_f32(EARLY[early][n]), self.before.longest);
            let old = *time - 1;
            *time = old + (wanted - old) / 4 + 1;
            let wanted = number(0x18) * EARLY_GAINS[early][n];
            self.gains[n] = nearer(self.gains[n], wanted.clamp(Q14::default(), one));
        }
        if crate::raw::half(numbers, 0xe) == 2 {
            self.gains[4] = self.gains[4] * 0.5;
            self.gains[5] = self.gains[5] * 0.5;
        }
        let wanted = samples(wait + Q14::from_f32(EARLY[early][10]), self.before.longest);
        self.late += (wanted - self.late) / 4;

        let angle = Q14::from_f32(radians((Q14::from_f32(1280.) / rate).to_f32()).cos());
        for n in 0..4 {
            let both = [(&mut self.delays[n], LATE), (&mut self.spreads[n], LATE_SPREADS)];
            for (ring, times) in both {
                let wanted = samples(Q14::from_f32(times[late][n]), ring.longest);
                ring.delay += (wanted - ring.delay) / 4;
                ring.end = ring.delay.max(1) as usize - 1;
            }
            let color = number(0x30).clamp(Q14::default(), one);
            let spread = &mut self.spreads[n];
            spread.gain = nearer(spread.gain, Q14::from_f32(0.599_975_6) * (one - color));

            let decay = number(0x28);
            let decay = if decay.0 <= 0 { Q14::from_f32(0.0001) } else { decay };
            let length = Q14::from_int(self.delays[n].longest) + Q14::from_int(spread.longest);
            let loss = length * Q14::from_int(-3) / (decay * rate);
            let high = number(0x2c);
            let high = if high.to_f32() < 0.001 { Q14::from_f32(0.001) } else { high };
            let high = if high.to_f32() > 0.999 { Q14::from_f32(0.999) } else { high };
            let (stays, comes) = if high.to_f32() > 0.9949 {
                (Q14::default(), one)
            } else {
                let more = ((1. / high.to_f32()) - 1.) * 2. / 100.;
                let e = (Q14::from_f32(more) * (loss / Q14::from_int(10))).to_f32();
                let e = power_of_ten(e).clamp(0.0001, 1.);
                let f = (1. - e).max(0.0001);
                let g = 2. - angle.to_f32() * e * 2.;
                let h = (g * g - f * f * 4.).max(0.).sqrt();
                let stays = Q14::from_f32((g - h) / (f * 2.));
                (stays, one - stays)
            };
            self.stays[n] = nearer(self.stays[n], stays);
            let back = Q14::from_f32(power_of_ten((loss / Q14::from_int(1000)).to_f32()));
            self.back[n] = nearer(self.back[n], back * comes * 0.707_092_3);
            self.last[n] = Q14::default();
        }
    }

    pub fn run(&mut self, numbers: &[u8], lines: &mut [Line], samples: usize) {
        let channels = lines.len();
        let heard_at = &HEARD[[0, 1, 1, 2, 2, 3][channels - 1]];
        let [late, base, wet, dry] = [0x24, 0x34, 0x38, 0x3c].map(|at| Self::number(numbers, at));
        let count = self.before.delay;
        for n in 0..samples {
            let input = moment_of(lines, n);
            let mut out = [Q14::default(); 6];
            for ((time, gain), at) in self.times.iter().zip(self.gains).zip(heard_at) {
                let echo = self.before.tap(*time, count) * gain;
                out[*at] += echo;
                if channels == 6 {
                    out[LOW] += echo;
                }
            }
            if channels == 6 {
                out[LOW] = out[LOW] * 0.2;
            }
            let sum = input.iter().fold(Q14::default(), |sum, sample| sum + Q14::from_int(*sample));
            self.before.write(sum * Q14::from_int(64) * base);
            for i in 0..4 {
                self.last[i] = self.last[i] * self.stays[i] + self.delays[i].read() * self.back[i];
            }
            let mixed = cross(self.last, self.before.tap(self.late, count) * late);
            let after = std::array::from_fn(|i| {
                let (spread, delay) = (&mut self.spreads[i], &mut self.delays[i]);
                let old = spread.read();
                let new = mixed[i] - old * spread.gain;
                spread.go_on();
                spread.write(new);
                let sample = old + new * spread.gain;
                delay.go_on();
                delay.write(sample);
                sample
            });
            let after = heard(after, channels, |sample| {
                let old = self.center.read();
                self.center.go_on();
                self.center.write(sample);
                old
            });
            for (channel, line) in lines.iter_mut().enumerate() {
                let sound = (out[channel] + after[channel]) * wet / Q14::from_int(64);
                line[n] = (Q14::from_int(input[channel]) * dry + sound).round() as i32;
            }
        }
    }
}

fn moment_of(lines: &[Line], at: usize) -> [i32; 6] {
    let mut all = [0; 6];
    match lines.len() {
        1 => all[..1].copy_from_slice(&moment::<1>(lines, at)),
        2 => all[..2].copy_from_slice(&moment::<2>(lines, at)),
        4 => all[..4].copy_from_slice(&moment::<4>(lines, at)),
        _ => all = moment(lines, at),
    }
    all
}
