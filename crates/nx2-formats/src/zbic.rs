//! ZBIC: Zstandard whose FSE tables are described in another way. Written from `docs/hw/zbic.md` and RFC 8878.
//!
//! A frame is made into a Zstandard frame, table by table, and unpacked as that.

use std::io::Read;

use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};

use crate::bytes::{Fault, Result, check};

const WRONG: &str = "a ZBIC frame that is wrong";
const ENDS: &str = "a ZBIC frame that ends too early";
const TABLE: &str = "a ZBIC table that is wrong";
/// The most bytes of a block (RFC 8878, 3.1.1.2.4).
const MAX_BLOCK: usize = 128 << 10;
/// The largest window of a frame that does not come in one piece, as for a container's files.
const MAX_WINDOW: u64 = 128 << 20;
/// What a table may have at most: the logarithm of its total, and the highest symbol (RFC 8878, 3.1.1.3.2.1 and 4.2.1).
type Limits = (u32, usize);
const WEIGHTS: Limits = (6, 11);
/// Of the literals lengths, the offsets and the match lengths, with the place of each mode in its byte.
const SEQUENCES: [(u32, Limits); 3] = [(6, (9, 35)), (4, (8, 31)), (2, (9, 52))];

/// Unpacks a frame that has exactly the bytes of `out`.
pub(crate) fn unpack(packed: &[u8], out: &mut [u8]) -> Result<()> {
    let (frame, checksum) = standard(packed)?;
    let mut frame = &frame[..];
    let mut decoder = FrameDecoder::new();
    decoder.set_max_window_size(MAX_WINDOW.max(out.len() as u64));
    let wrong = |_| Fault::Damaged(WRONG);
    decoder.init(&mut frame).map_err(wrong)?;
    let mut at = 0;
    loop {
        // Few bytes at a time, so that a frame which holds more than it should is not unpacked to its end.
        let part = BlockDecodingStrategy::UptoBytes(1 << 20);
        let done = decoder.decode_blocks(&mut frame, part).map_err(wrong)?;
        at += decoder.read(&mut out[at..]).map_err(|_| Fault::Damaged(WRONG))?;
        check(decoder.can_collect() == 0, "a ZBIC frame that holds more than it should")?;
        if done {
            break;
        }
    }
    check(at == out.len(), "a ZBIC frame that holds less than it should")?;
    check(
        checksum.is_none_or(|sum| sum == xxh64(out) as u32),
        "the checksum of a ZBIC frame does not match",
    )
}

/// What is left to read of a part of the frame.
struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(count).ok_or(Fault::Damaged(ENDS))?;
        self.0 = rest;
        Ok(taken)
    }
    /// A number of up to 8 bytes.
    fn number(&mut self, count: usize) -> Result<u64> {
        let bytes = self.take(count)?.iter().rev();
        Ok(bytes.fold(0, |number, byte| number << 8 | u64::from(*byte)))
    }
}

/// The same frame as Zstandard has it, and its checksum.
fn standard(packed: &[u8]) -> Result<(Vec<u8>, Option<u32>)> {
    let mut from = Bytes(packed);
    check(from.take(4)? == b"ZBIC", "packed data that is no ZBIC frame")?;
    let mut to = Vec::with_capacity(packed.len() + packed.len() / 64);
    to.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd]);
    let descriptor = from.take(1)?[0];
    let single = usize::from(descriptor >> 5 & 1);
    let size = [single, 2, 4, 8][usize::from(descriptor >> 6)];
    let dictionary = [0, 1, 2, 4][usize::from(descriptor & 3)];
    to.push(descriptor);
    to.extend_from_slice(from.take(1 - single + dictionary + size)?);
    loop {
        let header = from.number(3)?;
        let (kind, size) = (header >> 1 & 3, (header >> 3) as usize);
        check(size <= MAX_BLOCK || kind == 1, WRONG)?;
        let place = to.len();
        to.extend_from_slice(&header.to_le_bytes()[..3]);
        match kind {
            0 => to.extend_from_slice(from.take(size)?),
            1 => to.extend_from_slice(from.take(1)?),
            2 => {
                block(Bytes(from.take(size)?), &mut to)?;
                let size = to.len() - place - 3;
                check(size <= MAX_BLOCK, "a ZBIC block that is too large for Zstandard")?;
                let header = header & 7 | (size as u64) << 3;
                to[place..place + 3].copy_from_slice(&header.to_le_bytes()[..3]);
            }
            _ => return Err(Fault::Damaged(WRONG)),
        }
        if header & 1 != 0 {
            break;
        }
    }
    let checksum = if descriptor & 4 != 0 { Some(from.number(4)? as u32) } else { None };
    to.extend(checksum.iter().flat_map(|sum| sum.to_le_bytes()));
    check(from.0.is_empty(), "bytes after the end of a ZBIC frame")?;
    Ok((to, checksum))
}

/// A compressed block without its header: literals, then sequences.
fn block(mut from: Bytes<'_>, to: &mut Vec<u8>) -> Result<()> {
    literals(&mut from, to)?;
    let first = from.0.first().copied().unwrap_or(0);
    let count = from.take(match first {
        0..128 => 1,
        128..255 => 2,
        255 => 3,
    })?;
    to.extend_from_slice(count);
    if !matches!(count, [0] | [128, 0]) {
        let modes = from.take(1)?[0];
        to.push(modes);
        for (place, limits) in SEQUENCES {
            match modes >> place & 3 {
                1 => to.extend_from_slice(from.take(1)?),
                2 => write_table(&read_table(&mut from, limits)?, to),
                _ => {}
            }
        }
    }
    to.extend_from_slice(from.0);
    Ok(())
}

/// The literals section with its header (RFC 8878, 3.1.1.3.1).
fn literals(from: &mut Bytes<'_>, to: &mut Vec<u8>) -> Result<()> {
    /// The bytes of the header, and the bits of each of its two sizes.
    const FORMS: [(usize, u32); 4] = [(3, 10), (3, 10), (4, 14), (5, 18)];
    let first = *from.0.first().ok_or(Fault::Damaged(ENDS))?;
    let (kind, form) = (first & 3, usize::from(first >> 2 & 3));
    if kind < 2 {
        let (bytes, shift) = [(1, 3), (2, 4), (1, 3), (3, 4)][form];
        let size = Bytes(from.0).number(bytes)? >> shift;
        to.extend_from_slice(from.take(bytes + if kind == 0 { size as usize } else { 1 })?);
        return Ok(());
    }
    let (bytes, bits) = FORMS[form];
    let sizes = Bytes(from.0).number(bytes)? >> 4;
    let (size, packed) = (sizes & ((1 << bits) - 1), (sizes >> bits) as usize);
    if kind == 3 || from.0.get(bytes).is_none_or(|tree| *tree >= 128) {
        // The tree of an earlier block, or one whose weights are not packed.
        to.extend_from_slice(from.take(bytes + packed)?);
        return Ok(());
    }
    from.take(bytes)?;
    let mut streams = Bytes(from.take(packed)?);
    let tree = streams.take(1)?[0];
    let mut weights = Bytes(streams.take(tree.into())?);
    let mut description = Vec::new();
    write_table(&read_table(&mut weights, WEIGHTS)?, &mut description);
    description.extend_from_slice(weights.0);
    check(description.len() < 128, "a ZBIC tree that is too large for Zstandard")?;

    let packed = (1 + description.len() + streams.0.len()) as u64;
    // The first form is for one stream, and has no larger one.
    let last = if form == 0 { 0 } else { 3 };
    let form = (form..=last).find(|form| size.max(packed) >> FORMS[*form].1 == 0);
    let form = form.ok_or(Fault::Damaged("ZBIC literals that are too large for Zstandard"))?;
    let (bytes, bits) = FORMS[form];
    let header = 2 | (form as u64) << 2 | size << 4 | packed << (4 + bits);
    to.extend_from_slice(&header.to_le_bytes()[..bytes]);
    to.push(description.len() as u8);
    to.extend_from_slice(&description);
    to.extend_from_slice(streams.0);
    Ok(())
}

/// The logarithm of a table's total, and the probability of each symbol, where -1 is "less than 1".
type Table = (u32, Vec<i32>);

/// Numbers of different ranges in one large number. The register is filled as the writer expects it.
struct Values<'a> {
    register: u64,
    /// The last one is next.
    left: &'a [u8],
}

impl Values<'_> {
    fn fill(&mut self) {
        while self.register < 1 << 40
            && let Some((byte, left)) = self.left.split_last()
        {
            self.register = self.register << 8 | u64::from(*byte);
            self.left = left;
        }
    }
    fn below(&mut self, limit: u32) -> u32 {
        let limit = u64::from(limit);
        let value = self.register % limit;
        self.register /= limit;
        self.fill();
        value as u32
    }
    /// Takes the sums between two that are known: the middle one, then the upper half, then the lower one.
    fn between(&mut self, sums: &mut [u32], from: usize, to: usize) {
        if to - from > 1 {
            let (middle, low, high) = (usize::midpoint(from, to), sums[from], sums[to]);
            sums[middle] = low + if low == high { 0 } else { self.below(high - low + 1) };
            self.between(sums, middle, to);
            self.between(sums, from, middle);
        }
    }
}

fn read_table(from: &mut Bytes<'_>, (max_log, max_symbol): Limits) -> Result<Table> {
    let first = from.take(1)?[0];
    // Something always follows a table.
    check(from.0.len() > usize::from(first & 0x7f), TABLE)?;
    let mut values = Values { register: 0, left: from.take((first & 0x7f).into())? };
    values.fill();
    // Each probability is stored with this added, so that none is below 0.
    let added = u32::from(first >> 7);
    let highest = values.below(52) as usize + 1;
    let log = values.below(8) + 5;
    check(highest <= max_symbol && log <= max_log, TABLE)?;
    let mut sums = [0; 65];
    let end = (highest + 1).next_power_of_two();
    sums[end] = values.below(1 << log) + 1 + added * (highest as u32 + 1);
    values.between(&mut sums, 0, end);
    let pairs = sums[..highest + 2].windows(2);
    let table: Vec<_> = pairs.map(|two| (two[1] - two[0]) as i32 - added as i32).collect();
    let total: u32 = table.iter().map(|p| p.unsigned_abs()).sum();
    check(total == 1 << log && values.left.is_empty(), TABLE)?;
    Ok((log, table))
}

/// Writes a table as Zstandard has it (RFC 8878, 4.1.1).
fn write_table((log, table): &Table, to: &mut Vec<u8>) {
    let (mut bits, mut count) = (u64::from(log - 5), 4);
    let mut write = |value: u32, size: u32, to: &mut Vec<u8>| {
        bits |= u64::from(value) << count;
        count += size;
        while count >= 8 {
            to.push(bits as u8);
            (bits, count) = (bits >> 8, count - 8);
        }
    };
    let mut left = 1_u32 << log;
    let mut symbols = table.iter().copied();
    while left > 0
        && let Some(probability) = symbols.next()
    {
        // One of 0 to `most`. The lowest ones take a bit less.
        let (value, most) = ((probability + 1) as u32, left + 1);
        let size = u32::BITS - most.leading_zeros();
        let short = (1 << size) - 1 - most;
        let half = 1 << (size - 1);
        if value < short {
            write(value, size - 1, to);
        } else {
            write(if value < half { value } else { value + short }, size, to);
        }
        left -= probability.unsigned_abs();
        if probability == 0 {
            let mut more = symbols.clone().take_while(|p| *p == 0).count();
            symbols.by_ref().take(more).for_each(drop);
            while more >= 3 {
                write(3, 2, to);
                more -= 3;
            }
            write(more as u32, 2, to);
        }
    }
    write(0, 7, to);
}

/// XXH64 with a seed of 0. A frame has its low half.
fn xxh64(data: &[u8]) -> u64 {
    const P: [u64; 5] = [
        0x9e37_79b1_85eb_ca87,
        0xc2b2_ae3d_27d4_eb4f,
        0x1656_67b1_9e37_79f9,
        0x85eb_ca77_c2b2_ae63,
        0x27d4_eb2f_1656_67c5,
    ];
    let mix = |sum: u64, word: u64| {
        sum.wrapping_add(word.wrapping_mul(P[1])).rotate_left(31).wrapping_mul(P[0])
    };
    let (stripes, rest) = data.as_chunks::<32>();
    let mut hash = P[4];
    if !stripes.is_empty() {
        let mut sums = [P[0].wrapping_add(P[1]), P[1], 0, P[0].wrapping_neg()];
        for stripe in stripes {
            for (sum, word) in sums.iter_mut().zip(stripe.as_chunks().0) {
                *sum = mix(*sum, u64::from_le_bytes(*word));
            }
        }
        let turned = [1, 7, 12, 18].iter().zip(sums).map(|(by, sum)| sum.rotate_left(*by));
        hash = turned.fold(0, u64::wrapping_add);
        for sum in sums {
            hash = (hash ^ mix(0, sum)).wrapping_mul(P[0]).wrapping_add(P[3]);
        }
    }
    hash = hash.wrapping_add(data.len() as u64);
    let (words, rest) = rest.as_chunks::<8>();
    for word in words {
        hash ^= mix(0, u64::from_le_bytes(*word));
        hash = hash.rotate_left(27).wrapping_mul(P[0]).wrapping_add(P[3]);
    }
    let (halves, rest) = rest.as_chunks::<4>();
    for half in halves {
        hash ^= u64::from(u32::from_le_bytes(*half)).wrapping_mul(P[0]);
        hash = hash.rotate_left(23).wrapping_mul(P[1]).wrapping_add(P[2]);
    }
    for byte in rest {
        hash = (hash ^ u64::from(*byte).wrapping_mul(P[4])).rotate_left(11).wrapping_mul(P[0]);
    }
    hash = (hash ^ hash >> 33).wrapping_mul(P[1]);
    hash = (hash ^ hash >> 29).wrapping_mul(P[2]);
    hash ^ hash >> 32
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURES: [(&str, &[u8], &[u8]); 4] = [
        ("raw", include_bytes!("../tests/zbic/raw.zbic"), include_bytes!("../tests/zbic/raw.zst")),
        (
            "small",
            include_bytes!("../tests/zbic/small.zbic"),
            include_bytes!("../tests/zbic/small.zst"),
        ),
        (
            "checksum",
            include_bytes!("../tests/zbic/checksum.zbic"),
            include_bytes!("../tests/zbic/checksum.zst"),
        ),
        (
            "mixed",
            include_bytes!("../tests/zbic/mixed.zbic"),
            include_bytes!("../tests/zbic/mixed.zst"),
        ),
    ];

    fn data(standard: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 << 20);
        FrameDecoder::new().decode_all_to_vec(standard, &mut out).expect("a Zstandard frame");
        out
    }

    fn random() -> impl FnMut(usize) -> usize {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        move |below| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 16) as usize % below
        }
    }

    fn table(description: &[u8]) -> Result<Table> {
        read_table(&mut Bytes(description), (12, 52))
    }

    /// The lines of the file: a description, the logarithm and the probabilities.
    fn tables() -> Vec<(Vec<u8>, Table)> {
        let lines =
            include_str!("../tests/zbic/tables.txt").lines().filter(|l| !l.starts_with('#'));
        lines
            .map(|line| {
                let parts: Vec<_> = line.split(' ').collect();
                let bytes = (0..parts[0].len()).step_by(2);
                let bytes =
                    bytes.map(|at| u8::from_str_radix(&parts[0][at..at + 2], 16).expect("hex"));
                let numbers = parts[2].split(',').map(|p| p.parse().expect("a number"));
                (bytes.collect(), (parts[1].parse().expect("a number"), numbers.collect()))
            })
            .collect()
    }

    #[test]
    fn descriptions_of_tables() {
        let all = tables();
        assert_eq!(all.len(), 120);
        for (mut bytes, expected) in all {
            assert!(table(&bytes).is_err(), "nothing follows it");
            bytes.push(0);
            assert_eq!(table(&bytes).expect("a table"), expected);
        }
        let example = [0x85, 0x23, 0xeb, 0x20, 0xbe, 0x14, 0];
        let small = |limits| read_table(&mut Bytes(&example), limits);
        assert!(small((5, 4)).is_ok() && small((4, 4)).is_err() && small((5, 3)).is_err());
    }

    /// Reads a table as RFC 8878, 4.1.1 describes it, and says how many bytes it has.
    fn read_standard(bytes: &[u8]) -> (Table, usize) {
        let mut at = 0;
        let mut bits = |count: u32| {
            let value = (0..count).fold(0, |value, n| {
                let bit = at + n as usize;
                value | u32::from(bytes[bit / 8] >> (bit % 8) & 1) << n
            });
            at += count as usize;
            value
        };
        let log = bits(4) + 5;
        let (mut left, mut table) = (1_u32 << log, Vec::new());
        while left > 0 {
            // `left + 2` values: as many as are missing to a power of two are a bit shorter.
            let size = (left + 2).next_power_of_two().ilog2();
            let short = (1 << size) - (left + 2);
            let mut value = bits(size - 1);
            if value >= short {
                value += bits(1) << (size - 1);
                value -= if value >> (size - 1) == 1 { short } else { 0 };
            }
            table.push(value as i32 - 1);
            left -= if value == 0 { 1 } else { value - 1 };
            while value == 1 {
                let more = bits(2);
                table.extend((0..more).map(|_| 0));
                value = if more == 3 { 1 } else { 0 };
            }
        }
        ((log, table), at.div_ceil(8))
    }

    #[test]
    fn tables_as_zstandard_has_them() {
        for (_, expected) in tables() {
            let mut out = Vec::new();
            write_table(&expected, &mut out);
            let size = out.len();
            out.push(0xff);
            assert_eq!(read_standard(&out), (expected, size));
        }
    }

    /// Two symbols and a total of 32 need about 19 bits. The rest of 12 bytes is left over.
    #[test]
    fn a_description_that_is_too_long_is_refused() {
        let mut random = random();
        let mut found = 0;
        for _ in 0..200_000 {
            let mut bytes = [0; 14];
            bytes[1..13].fill_with(|| random(256) as u8);
            let mut values = Values { register: 0, left: &bytes[1..13] };
            values.fill();
            if [52, 8, 32].map(|limit| values.below(limit)) == [0, 0, 31] {
                bytes[0] = 12;
                assert!(table(&bytes).is_err());
                found += 1;
            }
        }
        assert!(found > 0);
    }

    #[test]
    fn a_table_is_written_as_in_zstandard() {
        let mut out = Vec::new();
        write_table(&(5, vec![1, 0, 0, 0, 0, 0, 30, -1]), &mut out);
        // Worked out from RFC 8878, 4.1.1: the total of 32. 2 of 0 to 33, where those below 30 take 5 bits. 1 of 0 to 32, and
        // 3 + 1 more zeros. 31 of 0 to 32, where those below 31 take 5 bits and it takes 6. 0 of 0 to 2, where 0 takes 1 bit.
        let fields = [(0, 4), (2, 5), (1, 5), (3, 2), (1, 2), (31, 6), (0, 1)];
        let (mut bits, mut at) = (0_u32, 0);
        for (value, size) in fields {
            bits |= value << at;
            at += size;
        }
        assert_eq!(out, bits.to_le_bytes()[..4]);
    }

    #[test]
    fn frames() {
        for (name, packed, zstd) in FIXTURES {
            let data = data(zstd);
            let mut out = vec![0; data.len()];
            unpack(packed, &mut out).expect(name);
            assert!(out == data, "{name}");
            for size in [data.len() - 1, data.len() + 1] {
                assert!(unpack(packed, &mut vec![0; size]).is_err(), "{name}");
            }
            assert!(unpack(&[packed, &[0]].concat(), &mut out).is_err(), "{name}");
            assert!(unpack(zstd, &mut out).is_err(), "{name}");
        }
    }

    #[test]
    fn a_frame_that_is_cut_off_is_refused() {
        for (name, packed, _) in FIXTURES {
            for at in 0..packed.len() {
                assert!(standard(&packed[..at]).is_err(), "{name}, {at}");
            }
        }
    }

    /// Changed bytes give an error or some data, and with a checksum the right data or an error.
    #[test]
    fn frames_with_random_changes() {
        let mut random = random();
        for (name, packed, zstd) in FIXTURES {
            let data = data(zstd);
            let mut out = vec![0; data.len()];
            for _ in 0..if packed.len() < 1000 { 48_000 } else { 2_000 } {
                let mut changed = packed.to_vec();
                for _ in 0..=random(3) {
                    // Half of them near the start, where the headers and the tables are.
                    let most = if random(2) == 0 { packed.len().min(200) } else { packed.len() };
                    changed[random(most)] ^= 1 << random(8);
                }
                let good = unpack(&changed, &mut out).is_ok();
                assert!(!good || name != "checksum" || out == data, "wrong data without an error");
            }
        }
    }
}
