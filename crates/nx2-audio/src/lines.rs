//! The buffers that sound is mixed in, and the plain steps on them: volume, mixing, and the end of a click.

use crate::fixed::Fixed;

/// The samples of 5 ms at 48 kHz, the most that a frame has.
pub(crate) const MOST_SAMPLES: usize = 240;
/// One channel of a frame.
pub(crate) type Line = [i32; MOST_SAMPLES];

/// How exact volumes are: 15 bits after the point in old versions of the interface, 23 in newer ones.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Precision {
    Q15,
    Q23,
}

/// The buffers of one frame. A number that a game made up and that none of them has is ignored.
pub(crate) struct Lines {
    lines: Vec<Line>,
    pub samples: usize,
}

impl Lines {
    pub fn new(count: usize, samples: usize) -> Self {
        Self { lines: vec![[0; MOST_SAMPLES]; count], samples: samples.min(MOST_SAMPLES) }
    }

    pub fn clear(&mut self) {
        self.lines.iter_mut().for_each(|line| line.fill(0));
    }

    /// A copy, as the same buffer can be read and written in one step.
    pub fn get(&self, at: usize) -> Line {
        self.lines.get(at).copied().unwrap_or([0; MOST_SAMPLES])
    }

    pub fn get_mut(&mut self, at: usize) -> Option<&mut [i32]> {
        Some(&mut self.lines.get_mut(at)?[..self.samples])
    }

    pub fn set(&mut self, at: usize, line: &Line) {
        if let Some(out) = self.lines.get_mut(at) {
            *out = *line;
        }
    }

    pub fn copy(&mut self, from: usize, to: usize) {
        if from != to {
            let line = self.get(from);
            self.set(to, &line);
        }
    }

    pub fn mix(&mut self, from: usize, to: usize, volume: f32, precision: Precision) {
        if volume == 0. {
            return;
        }
        let input = self.get(from);
        if let Some(out) = self.get_mut(to) {
            match precision {
                Precision::Q15 => mix_ramp::<15>(out, &input, volume, 0.),
                Precision::Q23 => mix_ramp::<23>(out, &input, volume, 0.),
            };
        }
    }

    /// Mixes while the volume goes from one value to another, and returns the last sample that was added.
    pub fn mix_ramp(
        &mut self,
        [from, to]: [usize; 2],
        [before, volume]: [f32; 2],
        precision: Precision,
    ) -> i32 {
        let ramp = (volume - before) / self.samples as f32;
        if before == 0. && ramp == 0. {
            return 0;
        }
        let input = self.get(from);
        let Some(out) = self.get_mut(to) else { return 0 };
        match precision {
            Precision::Q15 => mix_ramp::<15>(out, &input, before, ramp),
            Precision::Q23 => mix_ramp::<23>(out, &input, before, ramp),
        }
    }

    /// Changes the volume of a buffer, which goes from one value to another.
    pub fn volume(&mut self, at: usize, [before, volume]: [f32; 2], precision: Precision) {
        let ramp = (volume - before) / self.samples as f32;
        let Some(line) = self.get_mut(at) else { return };
        if ramp == 0. && before == 1. {
            return;
        }
        match precision {
            Precision::Q15 => volume_ramp::<15>(line, before, ramp),
            Precision::Q23 => volume_ramp::<23>(line, before, ramp),
        }
    }

    /// Lets the last sample of voices that stopped fade away, so that there is no click.
    pub fn fade(&mut self, at: usize, left: &mut i32, decay: i64) {
        let Some(line) = self.get_mut(at) else { return };
        if *left == 0 {
            return;
        }
        let sign = if *left > 0 { 1 } else { -1 };
        let mut sample = left.wrapping_abs();
        for out in line {
            sample = ((i64::from(sample) * decay) >> 15) as i32;
            *out = out.wrapping_add(sign * sample);
        }
        *left = sign * sample;
    }
}

fn mix_ramp<const Q: u32>(out: &mut [i32], input: &[i32], volume: f32, ramp: f32) -> i32 {
    let mut volume = Fixed::<Q>::from_f32(volume);
    let ramp = Fixed::<Q>::from_f32(ramp);
    let mut sample = Fixed::<Q>::default();
    for (out, input) in out.iter_mut().zip(input) {
        sample = Fixed(i64::from(*input).wrapping_mul(volume.0));
        *out = (Fixed::<Q>::from_int(*out) + sample).round() as i32;
        volume += ramp;
    }
    sample.round() as i32
}

fn volume_ramp<const Q: u32>(line: &mut [i32], volume: f32, ramp: f32) {
    let mut volume = Fixed::<Q>::from_f32(volume);
    let ramp = Fixed::<Q>::from_f32(ramp);
    for sample in line {
        *sample = Fixed::<Q>(i64::from(*sample).wrapping_mul(volume.0)).round() as i32;
        volume += ramp;
    }
}
