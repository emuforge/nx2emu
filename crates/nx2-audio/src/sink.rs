//! Where the final mix goes: to a device, or into a ring in the game's memory.

use crate::fixed::Fixed;
use crate::lines::{Line, Lines, MOST_SAMPLES};
use crate::raw::{Guest, floats, long, word};

/// Sound for a device: 5 ms at 48 kHz.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    /// The device's name, as the game has it.
    pub name: String,
    /// How many channels there are: front left and right, center, low, back left and right.
    pub channels: usize,
    /// 240 samples for each channel, those of one moment next to each other.
    pub samples: Vec<i16>,
}

#[derive(Default, Debug)]
pub(crate) struct Sink {
    kind: u8,
    used: bool,
    name: String,
    /// The buffers of the final mix that it takes.
    inputs: Vec<usize>,
    /// How six channels become two.
    fold: Option<[f32; 4]>,
    upsamplers: Vec<Upsampler>,
    /// Address and size of a ring, where the next samples go, and that place in the last two frames.
    ring: (u64, u32),
    at: u32,
    before: [u32; 2],
}

impl Sink {
    pub const SIZE: usize = 0x140;
    const DEVICE: u8 = 1;
    const RING: u8 = 2;

    /// Returns where the samples of a ring end that the game can take.
    pub fn update(&mut self, raw: &[u8]) -> u32 {
        if self.kind != raw[0] {
            *self = Self { kind: raw[0], ..Self::default() };
        }
        let used = raw[1] != 0;
        let changed = self.used != used;
        self.used = used;
        let raw = &raw[0x20..];
        let inputs = |count: usize, at: usize| {
            raw[at..].iter().take(count.min(6)).map(|input| usize::from(*input)).collect()
        };
        match self.kind {
            Self::DEVICE => {
                if changed {
                    let end = raw[..0x100].iter().position(|c| *c == 0).unwrap_or(0x100);
                    self.name = String::from_utf8_lossy(&raw[..end]).into_owned();
                    self.inputs = inputs(word(raw, 0x100) as usize, 0x104);
                }
                self.fold = (raw[0x10b] != 0).then(|| floats(raw, 0x10c));
                0
            }
            Self::RING => {
                if changed {
                    self.ring = (long(raw, 0), word(raw, 8));
                    self.inputs = inputs(word(raw, 0xc) as usize, 0x1c);
                }
                self.before[0]
            }
            _ => 0,
        }
    }

    /// `channels` is how many the host has.
    pub fn device(&mut self, lines: &mut Lines, first: usize, channels: usize) -> Option<Output> {
        if !self.used || self.kind != Self::DEVICE {
            return None;
        }
        if let Some(volumes) = self.fold.filter(|_| channels == 2 && self.inputs.len() == 6) {
            fold(lines, &std::array::from_fn(|n| first + self.inputs[n]), volumes);
        }
        let count = self.inputs.len();
        self.upsamplers.resize_with(count, Upsampler::default);
        let mut samples = vec![0; count * MOST_SAMPLES];
        for (channel, input) in self.inputs.iter().enumerate() {
            let mut line = lines.get(first + input);
            if lines.samples != MOST_SAMPLES {
                line = self.upsamplers[channel].run(&line[..lines.samples]);
            }
            for (out, sample) in samples.iter_mut().skip(channel).step_by(count).zip(line) {
                *out = cut(sample);
            }
        }
        Some(Output { name: self.name.clone(), channels: count, samples })
    }

    pub fn ring(&mut self, lines: &Lines, first: usize, guest: Guest) {
        let (address, size) = self.ring;
        if !self.used || self.kind != Self::RING || size == 0 {
            return;
        }
        let bytes = lines.samples as u32 * 2;
        let mut at = self.at;
        for input in &self.inputs {
            let line = lines.get(first + input);
            let samples = line[..lines.samples].iter();
            let data: Vec<u8> = samples.flat_map(|sample| cut(*sample).to_le_bytes()).collect();
            guest.write(address.wrapping_add(at.into()), &data);
            at += bytes;
            if at >= size {
                at = 0;
            }
        }
        self.before = [self.before[1], self.at];
        self.at = (self.at + self.inputs.len() as u32 * bytes) % size;
    }
}

fn cut(sample: i32) -> i16 {
    sample.clamp(i16::MIN.into(), i16::MAX.into()) as i16
}

/// Six channels become two, and the others silent.
pub(crate) fn fold(lines: &mut Lines, at: &[usize; 6], volumes: [f32; 4]) {
    let volumes = volumes.map(Fixed::<16>::from_f32);
    let from = at.map(|at| lines.get(at));
    let mut out = [[0; MOST_SAMPLES]; 6];
    for side in 0..2 {
        for (n, out) in out[side].iter_mut().enumerate() {
            let inputs = [from[side][n], from[2][n], from[3][n], from[4 + side][n]];
            let parts = inputs.iter().zip(volumes);
            let sum = parts.fold(0_i64, |sum, (input, volume)| {
                sum.wrapping_add(i64::from(*input).wrapping_mul(volume.0))
            });
            *out = Fixed::<16>(sum).round() as i32;
        }
    }
    at.iter().zip(&out).for_each(|(at, line)| lines.set(*at, line));
}

/// Makes 48 kHz of less, with a window of 20 samples.
#[derive(Default, Debug)]
pub(crate) struct Upsampler {
    /// The last samples, the newest one at the end.
    last: [i32; 20],
    step: usize,
}

/// Half of the window for each place between two samples, by sixths.
const WINDOWS: [[f32; 10]; 5] = [
    [
        0.953_765_87,
        -0.128_723_14,
        0.060_028_076,
        -0.032_470_703,
        0.017_669_678,
        -0.009_124_756,
        0.004_272_461,
        -0.001_739_502,
        0.000_579_834,
        -0.000_091_552_734,
    ],
    [
        0.823_089_6,
        -0.191_619_87,
        0.093_444_824,
        -0.050_903_32,
        0.027_557_373,
        -0.014_038_086,
        0.006_469_726_6,
        -0.002_532_959,
        0.000_793_457_03,
        -0.000_122_070_31,
    ],
    [
        0.629_882_8,
        -0.192_749_02,
        0.097_259_52,
        -0.053_192_14,
        0.028_625_488,
        -0.014_373_779,
        0.006_500_244,
        -0.002_471_923_8,
        0.000_732_421_9,
        -0.000_091_552_734,
    ],
    [
        0.405_731_2,
        -0.146_881_1,
        0.076_019_29,
        -0.041_656_494,
        0.022_216_797,
        -0.011_016_846,
        0.004_852_295,
        -0.001_770_019_5,
        0.000_488_281_25,
        -0.000_030_517_578,
    ],
    [
        0.185_424_8,
        -0.075_164_795,
        0.039_672_85,
        -0.021_728_516,
        0.011_474_609,
        -0.005_584_717,
        0.002_410_888_7,
        -0.000_823_974_6,
        0.000_213_623_05,
        0.,
    ],
];

impl Upsampler {
    pub fn run(&mut self, input: &[i32]) -> Line {
        // For each sample that comes out: whether one goes in, and the place between two, in sixths.
        let steps: &[(bool, usize)] = match input.len() {
            40 => &[(true, 0), (false, 1), (false, 2), (false, 3), (false, 4), (false, 5)],
            80 => &[(true, 0), (false, 2), (false, 4)],
            _ => &[(true, 0), (false, 4), (true, 2)],
        };
        let mut input = input.iter();
        let mut out = [0; MOST_SAMPLES];
        for out in &mut out {
            let (takes, place) = steps[self.step];
            if takes {
                self.last.rotate_left(1);
                self.last[19] = input.next().copied().unwrap_or(0);
            }
            *out = if place == 0 { self.last[9] } else { self.between(place) };
            self.step = (self.step + 1) % steps.len();
        }
        out
    }

    fn between(&self, place: usize) -> i32 {
        let (before, after) = self.last.split_at(10);
        let weigh = |sample: &i32, weight: f32| {
            i64::from(sample.wrapping_shl(8)).wrapping_mul(Fixed::<15>::from_f32(weight).0)
        };
        let before = before.iter().rev().zip(WINDOWS[place - 1]);
        let after = after.iter().zip(WINDOWS[5 - place]);
        let sum = before.chain(after).fold(0_i64, |sum, (s, w)| sum.wrapping_add(weigh(s, w)));
        (sum as u64 >> 23) as i32
    }
}
