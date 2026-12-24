//! From the rate of a voice's data to that of the renderer.

use crate::fixed::Fixed;
use crate::tables::{EIGHT_FAST, EIGHT_NEAR, EIGHT_SLOW, FOUR_FAST, FOUR_NEAR, FOUR_SLOW};

pub(crate) type Q15 = Fixed<15>;

/// How many samples go into one.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) enum Quality {
    #[default]
    Four,
    Eight,
    /// The nearest one.
    One,
}

impl Quality {
    pub fn read(raw: u8) -> Self {
        match raw {
            1 => Self::Eight,
            2 => Self::One,
            _ => Self::Four,
        }
    }

    /// How many samples before the first new one are needed.
    pub fn before(self) -> usize {
        if self == Self::Eight { 8 } else { 4 }
    }
}

/// Fills `out`. `fraction` is the place between two samples of the input, and goes on from frame to frame.
pub(crate) fn resample(
    out: &mut [i32],
    input: &[i16],
    ratio: Q15,
    fraction: &mut Q15,
    quality: Quality,
) {
    if ratio.0 <= 0 {
        return;
    }
    let pick = |slow: &'static [f32], near: &'static [f32], fast: &'static [f32]| {
        if ratio <= Q15::from_f32(1.) {
            slow
        } else if ratio < Q15::from_f32(1.3) {
            near
        } else {
            fast
        }
    };
    let mut at = 0;
    for out in out {
        let input = input.get(at..).unwrap_or_default();
        let place = (fraction.0 >> 8) as usize;
        *out = match quality {
            Quality::One => {
                let next = usize::from(fraction.0 >= 1 << 14);
                input.get(next).map_or(0, |sample| i32::from(*sample))
            }
            Quality::Four => weigh::<4>(input, pick(&FOUR_SLOW, &FOUR_NEAR, &FOUR_FAST), place),
            Quality::Eight => weigh::<8>(input, pick(&EIGHT_SLOW, &EIGHT_NEAR, &EIGHT_FAST), place),
        };
        *fraction += ratio;
        at += fraction.floor() as usize;
        fraction.0 &= (1 << 15) - 1;
    }
}

/// Each product is cut to 8 bits after the point before they are added.
fn weigh<const N: usize>(input: &[i16], table: &[f32], place: usize) -> i32 {
    let row = &table[place * N..][..N];
    let products = input.iter().zip(row);
    let sum: i64 = products.map(|(sample, w)| Fixed::<8>::from_f32(f32::from(*sample) * w).0).sum();
    (sum >> 8) as i32
}
