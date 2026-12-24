//! Pixels out of ASTC blocks, for cards that cannot read them.
//!
//! Only blocks with colours of 8 bits (the LDR profile). The base is Lichii's `video_core/textures/astc.cpp`, which began as
//! FasTC (The University of North Carolina at Chapel Hill, Apache-2.0). Names and sections are those of the Khronos Data
//! Format Specification, "ASTC Compressed Texture Image Formats".

/// The largest block has 12 x 12 pixels.
const MOST: usize = 144;

/// What is in the digit of a number, next to its bits.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Digit {
    None,
    Trit,
    Quint,
}

/// How numbers are packed, from few values to many. Weights use the first 12.
const PACKINGS: [(Digit, u32); 21] = [
    (Digit::None, 1),
    (Digit::Trit, 0),
    (Digit::None, 2),
    (Digit::Quint, 0),
    (Digit::Trit, 1),
    (Digit::None, 3),
    (Digit::Quint, 1),
    (Digit::Trit, 2),
    (Digit::None, 4),
    (Digit::Quint, 2),
    (Digit::Trit, 3),
    (Digit::None, 5),
    (Digit::Quint, 3),
    (Digit::Trit, 4),
    (Digit::None, 6),
    (Digit::Quint, 4),
    (Digit::Trit, 5),
    (Digit::None, 7),
    (Digit::Quint, 5),
    (Digit::Trit, 6),
    (Digit::None, 8),
];

fn packed_bits((digit, bits): (Digit, u32), count: u32) -> u32 {
    bits * count
        + match digit {
            Digit::None => 0,
            Digit::Trit => (8 * count).div_ceil(5),
            Digit::Quint => (7 * count).div_ceil(3),
        }
}

/// The five trits in 8 bits.
fn trits(t: u32) -> [u32; 5] {
    let bit = |value: u32, at: u32| value >> at & 1;
    let (c, t3, t4) = if t >> 2 & 7 == 7 {
        (t >> 5 << 2 | t & 3, 2, 2)
    } else if t >> 5 & 3 == 3 {
        (t & 0x1f, t >> 7, 2)
    } else {
        (t & 0x1f, t >> 5 & 3, t >> 7)
    };
    let (t0, t1, t2) = if c & 3 == 3 {
        (bit(c, 3) << 1 | bit(c, 2) & !bit(c, 3), bit(c, 4), 2)
    } else if c >> 2 & 3 == 3 {
        (c & 3, 2, 2)
    } else {
        (bit(c, 1) << 1 | bit(c, 0) & !bit(c, 1), c >> 2 & 3, bit(c, 4))
    };
    [t0, t1, t2, t3, t4]
}

/// The three quints in 7 bits.
fn quints(q: u32) -> [u32; 3] {
    let bit = |at: u32| q >> at & 1;
    if q >> 1 & 3 == 3 && q >> 5 & 3 == 0 {
        return [4, 4, bit(0) << 2 | (bit(4) & !bit(0)) << 1 | bit(3) & !bit(0)];
    }
    let (c, q2) = if q >> 1 & 3 == 3 {
        ((q >> 3 & 3) << 3 | (!(q >> 5) & 3) << 1 | bit(0), 4)
    } else {
        (q & 0x1f, q >> 5 & 3)
    };
    if c & 7 == 5 { [c >> 3 & 3, 4, q2] } else { [c & 7, c >> 3 & 3, q2] }
}

/// Takes `out.len()` numbers from the low end of `bits` on: the digit and the bits of each.
fn numbers(mut bits: u128, (digit, count): (Digit, u32), out: &mut [(u32, u32)]) {
    let mut take = |count: u32| {
        let value = (bits & ((1 << count) - 1)) as u32;
        bits >>= count;
        value
    };
    match digit {
        Digit::None => out.iter_mut().for_each(|out| *out = (0, take(count))),
        // The bits of the digits lie between the other bits.
        Digit::Trit => {
            for out in out.chunks_mut(5) {
                let (mut low, mut t, mut at) = ([0; 5], 0, 0);
                for (low, more) in low.iter_mut().zip([2, 2, 1, 2, 1]) {
                    *low = take(count);
                    t |= take(more) << at;
                    at += more;
                }
                out.iter_mut().zip(trits(t)).zip(low).for_each(|((out, t), low)| *out = (t, low));
            }
        }
        Digit::Quint => {
            for out in out.chunks_mut(3) {
                let (mut low, mut q, mut at) = ([0; 3], 0, 0);
                for (low, more) in low.iter_mut().zip([3, 2, 2]) {
                    *low = take(count);
                    q |= take(more) << at;
                    at += more;
                }
                out.iter_mut().zip(quints(q)).zip(low).for_each(|((out, q), low)| *out = (q, low));
            }
        }
    }
}

/// Repeats the `from` bits of a number until there are `to`.
fn repeat(value: u32, from: u32, to: u32) -> u32 {
    let (mut all, mut have) = (value, from);
    while have < to {
        all = all << from | value;
        have += from;
    }
    all >> (have - to)
}

/// A part of an endpoint's colour, from 0 to 255.
fn colour_value((digit, bits): (Digit, u32), (d, m): (u32, u32)) -> u32 {
    let (a, x) = (if m & 1 != 0 { 0x1ff } else { 0 }, m >> 1);
    let (b, c) = match (digit, bits) {
        (Digit::None, _) => return repeat(m, bits, 8),
        (Digit::Trit, 1) => (0, 204),
        (Digit::Trit, 2) => (x << 8 | x << 4 | x << 2 | x << 1, 93),
        (Digit::Trit, 3) => (x << 7 | x << 2 | x, 44),
        (Digit::Trit, 4) => (x << 6 | x, 22),
        (Digit::Trit, 5) => (x << 5 | x >> 2, 11),
        (Digit::Trit, _) => (x << 4 | x >> 4, 5),
        (Digit::Quint, 1) => (0, 113),
        (Digit::Quint, 2) => (x << 8 | x << 3 | x << 2, 54),
        (Digit::Quint, 3) => (x << 7 | x << 1 | x >> 1, 26),
        (Digit::Quint, 4) => (x << 6 | x >> 1, 13),
        (Digit::Quint, _) => (x << 5 | x >> 3, 6),
    };
    a & 0x80 | ((d * c + b) ^ a) >> 2
}

/// A weight, from 0 to 64.
fn weight_value((digit, bits): (Digit, u32), (d, m): (u32, u32)) -> u32 {
    let (a, x) = (if m & 1 != 0 { 0x7f } else { 0 }, m >> 1);
    let spread = |b: u32, c: u32| a & 0x20 | ((d * c + b) ^ a) >> 2;
    let value = match (digit, bits) {
        (Digit::None, _) => repeat(m, bits, 6),
        (Digit::Trit, 0) => [0, 32, 63][d as usize],
        (Digit::Trit, 1) => spread(0, 50),
        (Digit::Trit, 2) => spread(x << 6 | x << 2 | x, 23),
        (Digit::Trit, _) => spread(x << 5 | x, 11),
        (Digit::Quint, 0) => [0, 16, 32, 47, 63][d as usize],
        (Digit::Quint, 1) => spread(0, 28),
        (Digit::Quint, _) => spread(x << 6 | x << 1, 13),
    };
    value + u32::from(value > 32)
}

/// The grid of weights.
struct Grid {
    width: u32,
    height: u32,
    packing: (Digit, u32),
    /// Two weights for each point.
    dual: bool,
}

impl Grid {
    /// From the 11 bits of the block mode. `None` for those that are reserved.
    fn new(mode: u32) -> Option<Self> {
        let bits = |from: u32, count: u32| mode >> from & ((1 << count) - 1);
        let (a, b) = (bits(5, 2), bits(7, 2));
        if mode & 0xf == 0 || mode & 3 == 0 && mode & 0x1c0 == 0x1c0 {
            return None;
        }
        let (range, is_small, [width, height]) = if mode & 3 != 0 {
            let size = match bits(2, 2) {
                0 => [b + 4, a + 2],
                1 => [b + 8, a + 2],
                2 => [a + 2, b + 8],
                _ if b & 2 == 0 => [a + 2, (b & 1) + 6],
                _ => [(b & 1) + 2, a + 2],
            };
            (bits(0, 2) << 1 | bits(4, 1), false, size)
        } else {
            let range = bits(2, 2) << 1 | bits(4, 1);
            match b {
                0 => (range, false, [12, a + 2]),
                1 => (range, false, [a + 2, 12]),
                2 => (range, true, [a + 6, bits(9, 2) + 6]),
                _ if a & 1 == 0 => (range, false, [6, 10]),
                _ => (range, false, [10, 6]),
            }
        };
        let is_fine = !is_small && bits(9, 1) != 0;
        let packing = PACKINGS[range as usize - 2 + if is_fine { 6 } else { 0 }];
        Some(Self { width, height, packing, dual: !is_small && bits(10, 1) != 0 })
    }

    fn count(&self) -> u32 {
        self.width * self.height * if self.dual { 2 } else { 1 }
    }
}

/// The part of a block that each pixel belongs to.
fn part(seed: u32, parts: u32, is_small: bool, [x, y]: [u32; 2]) -> usize {
    let mut p = seed + (parts - 1) * 1024;
    p ^= p >> 15;
    p = p.wrapping_sub(p << 17);
    p = p.wrapping_add(p << 7);
    p = p.wrapping_add(p << 4);
    p ^= p >> 5;
    p = p.wrapping_add(p << 16);
    p ^= p >> 7;
    p ^= p >> 3;
    p ^= p << 6;
    p ^= p >> 17;
    let (first, second) = (if seed & 2 != 0 { 4 } else { 5 }, if parts == 3 { 6 } else { 5 });
    let shifts = if seed & 1 != 0 { [first, second] } else { [second, first] };
    let [x, y] = if is_small { [x * 2, y * 2] } else { [x, y] };
    let sums = [0, 1, 2, 3].map(|number| {
        let square = |at: u32| (p >> at & 0xf).pow(2);
        let step = [square(number * 8) >> shifts[0], square(number * 8 + 4) >> shifts[1]];
        let sum = step[0] * x + step[1] * y + (p >> (14 - 4 * number));
        if number < parts { sum & 0x3f } else { 0 }
    });
    // The first of the largest.
    (0..4).rev().max_by_key(|&number| sums[number]).unwrap_or(0)
}

/// The two colours that weights lie between.
fn endpoints(mode: u32, v: &[i32]) -> [[i32; 4]; 2] {
    let contract = |[r, g, b, a]: [i32; 4]| [(r + b) >> 1, (g + b) >> 1, b, a];
    // A base with one bit more, and an offset with a sign.
    let offset = |base: i32, offset: i32| {
        let base_of = offset & 0x80 | base >> 1;
        let offset = offset >> 1 & 0x3f;
        (base_of, if offset & 0x20 != 0 { offset - 0x40 } else { offset })
    };
    let clamp = |colour: [i32; 4]| colour.map(|value| value.clamp(0, 255));
    match mode {
        0 => [[v[0], v[0], v[0], 255], [v[1], v[1], v[1], 255]],
        1 => {
            let low = v[0] >> 2 | v[1] & 0xc0;
            let high = (low + (v[1] & 0x3f)).min(255);
            [[low, low, low, 255], [high, high, high, 255]]
        }
        4 => [[v[0], v[0], v[0], v[2]], [v[1], v[1], v[1], v[3]]],
        5 => {
            let ((l, more), (a, alpha)) = (offset(v[0], v[1]), offset(v[2], v[3]));
            let high = l + more;
            [clamp([l, l, l, a]), clamp([high, high, high, a + alpha])]
        }
        6 | 10 => {
            let low = [0, 1, 2].map(|i| (v[i] * v[3]) >> 8);
            let [from, to] = if mode == 10 { [v[4], v[5]] } else { [255; 2] };
            [[low[0], low[1], low[2], from], [v[0], v[1], v[2], to]]
        }
        8 | 12 => {
            let [from, to] = if mode == 12 { [v[6], v[7]] } else { [255; 2] };
            let (low, high) = ([v[0], v[2], v[4], from], [v[1], v[3], v[5], to]);
            if v[1] + v[3] + v[5] >= v[0] + v[2] + v[4] {
                [low, high]
            } else {
                [contract(high), contract(low)]
            }
        }
        _ => {
            let pairs = [0, 2, 4].map(|i| offset(v[i], v[i + 1]));
            let (a, alpha) = if mode == 13 { offset(v[6], v[7]) } else { (255, 0) };
            let [r, g, b] = pairs.map(|(base, _)| base);
            let [red, green, blue] = pairs.map(|(base, more)| base + more);
            let (low, high) = ([r, g, b, a], [red, green, blue, a + alpha]);
            if pairs.iter().map(|(_, more)| more).sum::<i32>() >= 0 {
                [clamp(low), clamp(high)]
            } else {
                [clamp(contract(high)), clamp(contract(low))]
            }
        }
    }
}

/// Decodes a block of `size` pixels, row after row. `None` for what the profile has no colours for: reserved modes, and
/// colours with more range.
fn block(bytes: [u8; 16], size: [u32; 2]) -> Option<[[u8; 4]; MOST]> {
    let block = u128::from_le_bytes(bytes);
    let field = |from: u32, count: u32| (block >> from & ((1 << count) - 1)) as u32;
    if field(0, 9) == 0x1fc {
        // One colour, of which the upper 8 bits are used.
        return (field(9, 3) == 6).then_some([[bytes[9], bytes[11], bytes[13], bytes[15]]; MOST]);
    }
    let grid = Grid::new(field(0, 11))?;
    let (count, parts) = (grid.count(), field(11, 2) + 1);
    let weight_bits = packed_bits(grid.packing, count);
    if grid.width > size[0]
        || grid.height > size[1]
        || count > 64
        || !(24..=96).contains(&weight_bits)
        || parts == 4 && grid.dual
    {
        return None;
    }

    // The colours end where the weights begin, but for what is left of the modes, and the part that has the second weights.
    let mut end = 128 - weight_bits;
    let (mut modes, start) = ([field(13, 4); 4], if parts == 1 { 17 } else { 29 });
    if parts > 1 {
        let mode = field(23, 6);
        modes = [mode >> 2; 4];
        if mode & 3 != 0 {
            let more = parts * 3 - 4;
            end -= more;
            let rest = mode >> 2 | field(end, more) << 4;
            for (number, mode_of) in (0..parts).zip(&mut modes) {
                let class = (mode & 3) - 1 + (rest >> number & 1);
                *mode_of = class << 2 | rest >> (parts + 2 * number) & 3;
            }
        }
    }
    let modes = &modes[..parts as usize];
    if modes.iter().any(|mode| matches!(mode, 2 | 3 | 7 | 11 | 14 | 15)) {
        return None;
    }
    let mut second = 4;
    if grid.dual {
        end -= 2;
        second = field(end, 2) as usize;
    }
    let values: u32 = modes.iter().map(|mode| ((mode >> 2) + 1) * 2).sum();
    if values > 18 || end < start + (13 * values).div_ceil(5) {
        return None;
    }
    let space = end - start;
    let packing = *PACKINGS.iter().rfind(|&&packing| packed_bits(packing, values) <= space)?;
    let mut raw = [(0, 0); 64];
    let colours = block >> start & ((1 << space) - 1);
    numbers(colours, packing, &mut raw[..values as usize]);
    let mut colours = [0; 18];
    for (colour, raw) in colours.iter_mut().zip(raw) {
        *colour = colour_value(packing, raw) as i32;
    }
    let (mut ends, mut from) = ([[[0; 4]; 2]; 4], 0);
    for (ends, &mode) in ends.iter_mut().zip(modes) {
        *ends = endpoints(mode, &colours[from..]);
        from += (mode as usize / 4 + 1) * 2;
    }

    // Weights lie from the top down.
    let weights = block.reverse_bits() & ((1 << weight_bits) - 1);
    numbers(weights, grid.packing, &mut raw[..count as usize]);
    let planes = if grid.dual { 2 } else { 1 };
    let point = |plane: u32, at: u32| {
        let raw = raw[..count as usize].get((at * planes + plane) as usize);
        raw.map_or(0, |&raw| weight_value(grid.packing, raw))
    };
    // The place of a pixel in the grid: the point before it, and sixteenths.
    let place = |at: u32, size: u32, points: u32| {
        let place = ((1024 + size / 2) / (size - 1) * at * (points - 1) + 32) >> 6;
        (place >> 4, place & 0xf)
    };
    let mut pixels = [[0; 4]; MOST];
    for (at, pixel) in (0..size[0] * size[1]).zip(&mut pixels) {
        let [x, y] = [at % size[0], at / size[0]];
        let (left, across) = place(x, size[0], grid.width);
        let (top, down) = place(y, size[1], grid.height);
        let first = top * grid.width + left;
        let both = (across * down + 8) >> 4;
        let weight = |plane: u32| {
            let next = first + grid.width;
            (point(plane, first) * (16 + both - across - down)
                + point(plane, first + 1) * (across - both)
                + point(plane, next) * (down - both)
                + point(plane, next + 1) * both
                + 8)
                >> 4
        };
        let weights = [weight(0), if grid.dual { weight(1) } else { 0 }];
        let part = match parts {
            1 => 0,
            _ => part(field(13, 10), parts, size[0] * size[1] < 32, [x, y]),
        };
        for (channel, value) in pixel.iter_mut().enumerate() {
            let weight = weights[usize::from(channel == second)];
            let [low, high] = ends[part].map(|end| end[channel] as u32 * 0x101);
            let wide = (low * (64 - weight) + high * weight + 32) / 64;
            *value = ((wide * 255 + 0x8000) >> 16) as u8;
        }
    }
    Some(pixels)
}

/// Decodes `blocks`, row after row, to the pixels of a picture, with 4 bytes each. It gives the number of blocks without
/// colours, which are zeros.
pub fn decode(blocks: &[u8], size: [u32; 2], [width, height]: [u32; 2], to: &mut [u8]) -> u32 {
    let row = width.div_ceil(size[0]) as usize;
    let line = width as usize * 4;
    // A row of blocks, and the rows of its pixels.
    let rows = |blocks: &[u8], to: &mut [u8]| {
        let mut bad = 0;
        for (blocks, to) in blocks.chunks(row * 16).zip(to.chunks_mut(line * size[1] as usize)) {
            for (number, bytes) in blocks.as_chunks::<16>().0.iter().enumerate() {
                let pixels = block(*bytes, size).unwrap_or_else(|| {
                    bad += 1;
                    [[0; 4]; MOST]
                });
                let left = number * size[0] as usize * 4;
                let bytes = (line - left).min(size[0] as usize * 4);
                for (to, from) in to.chunks_mut(line).zip(pixels.chunks(size[0] as usize)) {
                    to[left..left + bytes].copy_from_slice(&from.as_flattened()[..bytes]);
                }
            }
        }
        bad
    };
    let count = height.div_ceil(size[1]) as usize;
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(8);
    // Threads take longer to start than a small picture takes.
    if count * row < 4096 || threads == 1 {
        return rows(blocks, to);
    }
    let each = count.div_ceil(threads);
    std::thread::scope(|scope| {
        let parts =
            blocks.chunks(each * row * 16).zip(to.chunks_mut(each * line * size[1] as usize));
        let parts: Vec<_> = parts.map(|(from, to)| scope.spawn(|| rows(from, to))).collect();
        parts.into_iter().map(|part| part.join().expect("decoding does not panic")).sum()
    })
}

#[cfg(test)]
mod tests {
    use super::decode;

    /// For each size the CRC-32 of the pixels of the blocks below. Lichii's decoder gives the same pixels for each of these
    /// blocks that has colours of 8 bits. The others are zeros here.
    const PIXELS: [([u32; 2], u32); 14] = [
        ([4, 4], 0xd2076bdf),
        ([5, 4], 0x0fc3865d),
        ([5, 5], 0x437f8402),
        ([6, 5], 0x983f7246),
        ([6, 6], 0x98d0aa4b),
        ([8, 5], 0x0998afee),
        ([8, 6], 0x2168e689),
        ([8, 8], 0xf48ab21b),
        ([10, 5], 0xa7c31657),
        ([10, 6], 0x13e8541c),
        ([10, 8], 0x792e29ba),
        ([10, 10], 0x08223581),
        ([12, 10], 0x6923e13a),
        ([12, 12], 0x318a2624),
    ];

    /// Blocks of random bits.
    fn blocks() -> Vec<u8> {
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        (0..65536).flat_map(|_| [next(), next()]).flat_map(u64::to_le_bytes).collect()
    }

    fn crc32(bytes: &[u8]) -> u32 {
        !bytes.iter().fold(u32::MAX, |crc, &byte| {
            (0..8).fold(crc ^ u32::from(byte), |crc, _| (crc >> 1) ^ ((crc & 1) * 0xedb8_8320))
        })
    }

    #[test]
    fn random_blocks_have_the_pixels_of_lichiis_decoder() {
        for (size, expected) in PIXELS {
            let (width, height) = (size[0] * 64, size[1] * 1024);
            let mut to = vec![0; (width * height * 4) as usize];
            decode(&blocks(), size, [width, height], &mut to);
            assert_eq!(crc32(&to), expected, "{size:?}");
        }
    }

    #[test]
    fn a_picture_ends_inside_of_a_block() {
        // One colour for each block: 1, 2 and so on in all four parts.
        let blocks: Vec<u8> = (1..=6u8)
            .flat_map(|value| {
                let mut block = [0xff; 16];
                block[..2].copy_from_slice(&[0xfc, 0xfd]);
                block[8..].fill(value);
                block
            })
            .collect();
        let mut to = vec![0; 13 * 9 * 4];
        assert_eq!(decode(&blocks, [6, 5], [13, 9], &mut to), 0);
        for (at, pixel) in to.as_chunks::<4>().0.iter().enumerate() {
            let value = (at / 13 / 5 * 3 + at % 13 / 6 + 1) as u8;
            assert_eq!(*pixel, [value; 4], "{at}");
        }
    }
}
