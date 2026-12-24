//! The filter with two poles and two zeros that voices and mixes have.

/// Its numbers: three for what comes in, two for what went out.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) enum Weights {
    #[default]
    Off,
    /// With 14 bits after the point.
    Whole([i16; 3], [i16; 2]),
    Float([f32; 3], [f32; 2]),
}

impl Weights {
    /// As effects have them: the numbers of a game, cut to 14 bits after the point.
    pub fn cut(b: [f32; 3], a: [f32; 2]) -> Self {
        let cut = |value: f32| (value * 16384.).clamp(-32768., 32767.) as i16;
        Self::Whole(b.map(cut), a.map(cut))
    }
}

/// What a filter keeps from frame to frame.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Kept {
    float: [f64; 4],
    whole: [i64; 2],
}

/// Filters a buffer. `whole` is for old versions of the interface, which calculate with whole numbers.
pub(crate) fn filter(line: &mut [i32], weights: Weights, kept: &mut Kept, whole: bool) {
    let (b, a) = match weights {
        Weights::Off => return,
        Weights::Whole(b, a) if whole => return filter_whole(line, b, a, &mut kept.whole),
        Weights::Whole(b, a) => {
            let wide = |value: i16| f64::from(value) / 16384.;
            (b.map(wide), a.map(wide))
        }
        Weights::Float(b, a) => (b.map(f64::from), a.map(f64::from)),
    };
    let s = &mut kept.float;
    for sample in line {
        let input = f64::from(*sample);
        let out = input * b[0] + s[0] * b[1] + s[1] * b[2] + s[2] * a[0] + s[3] * a[1];
        *sample = out as i32;
        *s = [input, s[0], out, s[2]];
    }
}

fn filter_whole(line: &mut [i32], b: [i16; 3], a: [i16; 2], s: &mut [i64; 2]) {
    let (b, a) = (b.map(i64::from), a.map(i64::from));
    for sample in line {
        let input = i64::from(*sample);
        let out = (input * b[0]).wrapping_add(s[0]);
        let out = (out.wrapping_add(1 << 13) >> 14).clamp(i32::MIN.into(), i32::MAX.into());
        *sample = out as i32;
        s[0] = s[1].wrapping_add(b[1] * input).wrapping_add(a[0] * out);
        s[1] = (b[2] * input).wrapping_add(a[1] * out);
    }
}
