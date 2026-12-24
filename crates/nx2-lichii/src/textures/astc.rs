//! `video_core/textures/astc` (.h and .cpp) of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! SPDX-FileCopyrightText: 2016 The University of North Carolina at Chapel Hill
//! SPDX-License-Identifier: Apache-2.0
//!
//! Please send all BUG REPORTS to <pavel@cs.unc.edu>.
//! <http://gamma.cs.unc.edu/FasTC/>
//!
//! The C++ asserts that fail for a malformed block of a game, in front of `FillError` and in the value decoders, are
//! left out: a release build of C++ has none.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::common::alignment::divide_up;
use crate::textures::workers::{
    WaitForRequests, get_thread_workers, queue_borrowed, run_with_helpers,
};

struct InputBitStream<'a> {
    data: &'a [u8],
    cur_byte: usize,
    next_bit: usize,
    bits_read: usize,
}

impl<'a> InputBitStream<'a> {
    const fn new(data: &'a [u8], start_offset: usize) -> Self {
        Self { data, cur_byte: 0, next_bit: start_offset % 8, bits_read: 0 }
    }

    const fn get_bits_read(&self) -> usize {
        self.bits_read
    }

    const fn read_bit(&mut self) -> u32 {
        if self.bits_read >= self.data.len() * 8 {
            return 0;
        }
        let bit = (self.data[self.cur_byte] >> self.next_bit) & 1;
        self.next_bit += 1;
        while self.next_bit >= 8 {
            self.next_bit -= 8;
            self.cur_byte += 1;
        }
        self.bits_read += 1;
        bit as u32
    }

    const fn read_bits(&mut self, n_bits: u32) -> u32 {
        let mut ret = 0;
        let mut i = 0;
        while i < n_bits {
            ret |= (self.read_bit() & 1) << i;
            i += 1;
        }
        ret
    }
}

struct OutputBitStream<'a> {
    data: &'a mut [u8],
    cur_byte: usize,
    num_bits: usize,
    bits_written: usize,
    next_bit: usize,
}

impl<'a> OutputBitStream<'a> {
    const fn new(data: &'a mut [u8], bits: usize, start_offset: usize) -> Self {
        Self { data, cur_byte: 0, num_bits: bits, bits_written: 0, next_bit: start_offset % 8 }
    }

    const fn get_bits_written(&self) -> usize {
        self.bits_written
    }

    fn write_bits_r(&mut self, val: u32, n_bits: u32) {
        for i in 0..n_bits {
            self.write_bit(((val >> (n_bits - i - 1)) & 1) != 0);
        }
    }

    fn write_bits(&mut self, val: u32, n_bits: u32) {
        for i in 0..n_bits {
            self.write_bit(((val >> i) & 1) != 0);
        }
    }

    fn write_bit(&mut self, b: bool) {
        // C++ never counts `bits_written` up and relies on its callers for the end; the slice ends here.
        if self.bits_written >= self.num_bits || self.cur_byte >= self.data.len() {
            return;
        }

        let mask = 1u32 << self.next_bit;
        self.next_bit += 1;

        // clear the bit
        self.data[self.cur_byte] &= !mask as u8;

        // Write the bit, if necessary
        if b {
            self.data[self.cur_byte] |= mask as u8;
        }

        // Next byte?
        if self.next_bit >= 8 {
            self.cur_byte += 1;
            self.next_bit = 0;
        }
    }
}

/// `Bits<u32>`: `at` is `operator[]` and `range` is `operator()`.
#[derive(Clone, Copy)]
struct Bits(u32);

impl Bits {
    const fn at(self, bit_pos: u32) -> u32 {
        (self.0 >> bit_pos) & 1
    }

    const fn range(self, mut start: u32, mut end: u32) -> u32 {
        if start == end {
            return self.at(start);
        } else if start > end {
            let t = start;
            start = end;
            end = t;
        }

        let mask = (1u32 << (end - start + 1)) - 1;
        (self.0 >> start) & mask
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IntegerEncoding {
    JustBits,
    Quint,
    Trit,
}

/// `value` is the union of `quint_value` and `trit_value`.
#[derive(Clone, Copy)]
struct IntegerEncodedValue {
    encoding: IntegerEncoding,
    num_bits: u32,
    bit_value: u32,
    value: u32,
}

impl IntegerEncodedValue {
    const fn new(encoding: IntegerEncoding, num_bits: u32) -> Self {
        Self { encoding, num_bits, bit_value: 0, value: 0 }
    }

    const fn matches_encoding(&self, other: &Self) -> bool {
        self.encoding as u32 == other.encoding as u32 && self.num_bits == other.num_bits
    }

    /// Returns the number of bits required to encode num_vals values.
    const fn get_bit_length(&self, num_vals: u32) -> u32 {
        let mut total_bits = self.num_bits * num_vals;
        match self.encoding {
            IntegerEncoding::Trit => total_bits += (num_vals * 8 + 4) / 5,
            IntegerEncoding::Quint => total_bits += (num_vals * 7 + 2) / 3,
            IntegerEncoding::JustBits => {}
        }
        total_bits
    }
}

/// Returns a new instance of this struct that corresponds to the
/// can take no more than mav_value values
const fn create_encoding(mut mav_value: u32) -> IntegerEncodedValue {
    while mav_value > 0 {
        let check = mav_value + 1;

        // Is mav_value a power of two?
        if (check & (check - 1)) == 0 {
            return IntegerEncodedValue::new(IntegerEncoding::JustBits, mav_value.count_ones());
        }

        // Is mav_value of the type 3*2^n - 1?
        if (check % 3 == 0) && ((check / 3) & ((check / 3) - 1)) == 0 {
            return IntegerEncodedValue::new(IntegerEncoding::Trit, (check / 3 - 1).count_ones());
        }

        // Is mav_value of the type 5*2^n - 1?
        if (check % 5 == 0) && ((check / 5) & ((check / 5) - 1)) == 0 {
            return IntegerEncodedValue::new(IntegerEncoding::Quint, (check / 5 - 1).count_ones());
        }

        // Apparently it can't be represented with a bounded integer sequence...
        // just iterate.
        mav_value -= 1;
    }
    IntegerEncodedValue::new(IntegerEncoding::JustBits, 0)
}

const fn make_encoded_values() -> [IntegerEncodedValue; 256] {
    let mut encodings = [IntegerEncodedValue::new(IntegerEncoding::JustBits, 0); 256];
    let mut i = 0;
    while i < encodings.len() {
        encodings[i] = create_encoding(i as u32);
        i += 1;
    }
    encodings
}

static ASTC_ENCODINGS_VALUES: [IntegerEncodedValue; 256] = make_encoded_values();

/// `boost::container::static_vector<IntegerEncodedValue, 256>`
struct IntegerEncodedVector {
    values: [IntegerEncodedValue; 256],
    len: usize,
}

impl IntegerEncodedVector {
    const fn new() -> Self {
        Self {
            values: [IntegerEncodedValue::new(IntegerEncoding::JustBits, 0); 256],
            len: 0,
        }
    }
    fn push_back(&mut self, value: IntegerEncodedValue) {
        self.values[self.len] = value;
        self.len += 1;
    }
    fn as_slice(&self) -> &[IntegerEncodedValue] {
        &self.values[..self.len]
    }
}

fn decode_trit_block(
    bits: &mut InputBitStream,
    result: &mut IntegerEncodedVector,
    n_bits_per_value: u32,
) {
    // Implement the algorithm in section C.2.12
    let mut m = [0u32; 5];
    let mut t = [0u32; 5];
    let mut t_bits;

    // Read the trit encoded block according to
    // table C.2.14
    m[0] = bits.read_bits(n_bits_per_value);
    t_bits = bits.read_bits(2);
    m[1] = bits.read_bits(n_bits_per_value);
    t_bits |= bits.read_bits(2) << 2;
    m[2] = bits.read_bits(n_bits_per_value);
    t_bits |= bits.read_bit() << 4;
    m[3] = bits.read_bits(n_bits_per_value);
    t_bits |= bits.read_bits(2) << 5;
    m[4] = bits.read_bits(n_bits_per_value);
    t_bits |= bits.read_bit() << 7;

    let c;

    let tb = Bits(t_bits);
    if tb.range(2, 4) == 7 {
        c = (tb.range(5, 7) << 2) | tb.range(0, 1);
        t[4] = 2;
        t[3] = 2;
    } else {
        c = tb.range(0, 4);
        if tb.range(5, 6) == 3 {
            t[4] = 2;
            t[3] = tb.at(7);
        } else {
            t[4] = tb.at(7);
            t[3] = tb.range(5, 6);
        }
    }

    let cb = Bits(c);
    if cb.range(0, 1) == 3 {
        t[2] = 2;
        t[1] = cb.at(4);
        t[0] = (cb.at(3) << 1) | (cb.at(2) & !cb.at(3));
    } else if cb.range(2, 3) == 3 {
        t[2] = 2;
        t[1] = 2;
        t[0] = cb.range(0, 1);
    } else {
        t[2] = cb.at(4);
        t[1] = cb.range(2, 3);
        t[0] = (cb.at(1) << 1) | (cb.at(0) & !cb.at(1));
    }

    for i in 0..5 {
        let mut val = IntegerEncodedValue::new(IntegerEncoding::Trit, n_bits_per_value);
        val.bit_value = m[i];
        val.value = t[i];
        result.push_back(val);
    }
}

fn decode_quint_block(
    bits: &mut InputBitStream,
    result: &mut IntegerEncodedVector,
    n_bits_per_value: u32,
) {
    // Implement the algorithm in section C.2.12
    let mut m = [0u32; 3];
    let mut q = [0u32; 3];
    let mut q_bits;

    // Read the trit encoded block according to
    // table C.2.15
    m[0] = bits.read_bits(n_bits_per_value);
    q_bits = bits.read_bits(3);
    m[1] = bits.read_bits(n_bits_per_value);
    q_bits |= bits.read_bits(2) << 3;
    m[2] = bits.read_bits(n_bits_per_value);
    q_bits |= bits.read_bits(2) << 5;

    let qb = Bits(q_bits);
    if qb.range(1, 2) == 3 && qb.range(5, 6) == 0 {
        q[0] = 4;
        q[1] = 4;
        q[2] = (qb.at(0) << 2) | ((qb.at(4) & !qb.at(0)) << 1) | (qb.at(3) & !qb.at(0));
    } else {
        let c;
        if qb.range(1, 2) == 3 {
            q[2] = 4;
            c = (qb.range(3, 4) << 3) | ((!qb.range(5, 6) & 3) << 1) | qb.at(0);
        } else {
            q[2] = qb.range(5, 6);
            c = qb.range(0, 4);
        }

        let cb = Bits(c);
        if cb.range(0, 2) == 5 {
            q[1] = 4;
            q[0] = cb.range(3, 4);
        } else {
            q[1] = cb.range(3, 4);
            q[0] = cb.range(0, 2);
        }
    }

    for i in 0..3 {
        let mut val = IntegerEncodedValue::new(IntegerEncoding::Quint, n_bits_per_value);
        val.bit_value = m[i];
        val.value = q[i];
        result.push_back(val);
    }
}

/// Fills result with the values that are encoded in the given
/// bitstream. We must know beforehand what the maximum possible
/// value is, and how many values we're decoding.
fn decode_integer_sequence(
    result: &mut IntegerEncodedVector,
    bits: &mut InputBitStream,
    max_range: u32,
    n_values: u32,
) {
    // Determine encoding parameters
    let mut val = ASTC_ENCODINGS_VALUES[max_range as usize];

    // Start decoding
    let mut n_vals_decoded = 0;
    while n_vals_decoded < n_values {
        match val.encoding {
            IntegerEncoding::Quint => {
                decode_quint_block(bits, result, val.num_bits);
                n_vals_decoded += 3;
            }
            IntegerEncoding::Trit => {
                decode_trit_block(bits, result, val.num_bits);
                n_vals_decoded += 5;
            }
            IntegerEncoding::JustBits => {
                val.bit_value = bits.read_bits(val.num_bits);
                result.push_back(val);
                n_vals_decoded += 1;
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct TexelWeightParams {
    width: u32,
    height: u32,
    dual_plane: bool,
    max_weight: u32,
    error: bool,
    void_extent_ldr: bool,
    void_extent_hdr: bool,
}

impl TexelWeightParams {
    fn get_packed_bit_size(&self) -> u32 {
        // How many indices do we have?
        let mut n_idxs = self.height * self.width;
        if self.dual_plane {
            n_idxs *= 2;
        }

        ASTC_ENCODINGS_VALUES[self.max_weight as usize].get_bit_length(n_idxs)
    }

    const fn get_num_weight_values(&self) -> u32 {
        let mut ret = self.width * self.height;
        if self.dual_plane {
            ret *= 2;
        }
        ret
    }
}

fn decode_block_info(strm: &mut InputBitStream) -> TexelWeightParams {
    let mut params = TexelWeightParams::default();

    // Read the entire block mode all at once
    let mode_bits = strm.read_bits(11);

    // Does this match the void extent block mode?
    if (mode_bits & 0x01FF) == 0x1FC {
        if (mode_bits & 0x200) != 0 {
            params.void_extent_hdr = true;
        } else {
            params.void_extent_ldr = true;
        }

        // Next two bits must be one.
        if (mode_bits & 0x400) == 0 || strm.read_bit() == 0 {
            params.error = true;
        }

        return params;
    }

    // First check if the last four bits are zero
    if (mode_bits & 0xF) == 0 {
        params.error = true;
        return params;
    }

    // If the last two bits are zero, then if bits
    // [6-8] are all ones, this is also reserved.
    if (mode_bits & 0x3) == 0 && (mode_bits & 0x1C0) == 0x1C0 {
        params.error = true;
        return params;
    }

    // Otherwise, there is no error... Figure out the layout
    // of the block mode. Layout is determined by a number
    // between 0 and 9 corresponding to table C.2.8 of the
    // ASTC spec.
    let layout;

    if (mode_bits & 0x1) != 0 || (mode_bits & 0x2) != 0 {
        // layout is in [0-4]
        if (mode_bits & 0x8) != 0 {
            // layout is in [2-4]
            if (mode_bits & 0x4) != 0 {
                // layout is in [3-4]
                layout = if (mode_bits & 0x100) != 0 { 4 } else { 3 };
            } else {
                layout = 2;
            }
        } else {
            // layout is in [0-1]
            layout = if (mode_bits & 0x4) != 0 { 1 } else { 0 };
        }
    } else {
        // layout is in [5-9]
        if (mode_bits & 0x100) != 0 {
            // layout is in [7-9]
            if (mode_bits & 0x80) != 0 {
                // layout is in [7-8]
                debug_assert!((mode_bits & 0x40) == 0);
                layout = if (mode_bits & 0x20) != 0 { 8 } else { 7 };
            } else {
                layout = 9;
            }
        } else {
            // layout is in [5-6]
            layout = if (mode_bits & 0x80) != 0 { 6 } else { 5 };
        }
    }

    debug_assert!(layout < 10);

    // Determine R
    let mut r = u32::from((mode_bits & 0x10) != 0);
    if layout < 5 {
        r |= (mode_bits & 0x3) << 1;
    } else {
        r |= (mode_bits & 0xC) >> 1;
    }
    debug_assert!(2 <= r && r <= 7);

    // Determine width & height
    let a = (mode_bits >> 5) & 0x3;
    match layout {
        0 => {
            let b = (mode_bits >> 7) & 0x3;
            params.width = b + 4;
            params.height = a + 2;
        }
        1 => {
            let b = (mode_bits >> 7) & 0x3;
            params.width = b + 8;
            params.height = a + 2;
        }
        2 => {
            let b = (mode_bits >> 7) & 0x3;
            params.width = a + 2;
            params.height = b + 8;
        }
        3 => {
            let b = (mode_bits >> 7) & 0x1;
            params.width = a + 2;
            params.height = b + 6;
        }
        4 => {
            let b = (mode_bits >> 7) & 0x1;
            params.width = b + 2;
            params.height = a + 2;
        }
        5 => {
            params.width = 12;
            params.height = a + 2;
        }
        6 => {
            params.width = a + 2;
            params.height = 12;
        }
        7 => {
            params.width = 6;
            params.height = 10;
        }
        8 => {
            params.width = 10;
            params.height = 6;
        }
        9 => {
            let b = (mode_bits >> 9) & 0x3;
            params.width = a + 6;
            params.height = b + 6;
        }
        _ => {
            params.error = true;
        }
    }

    // Determine whether or not we're using dual planes
    // and/or high precision layouts.
    let d = (layout != 9) && (mode_bits & 0x400) != 0;
    let h = (layout != 9) && (mode_bits & 0x200) != 0;

    let max_weights: [u32; 6] = if h { [9, 11, 15, 19, 23, 31] } else { [1, 2, 3, 4, 5, 7] };
    params.max_weight = max_weights[(r - 2) as usize];

    params.dual_plane = d;

    params
}

/// Replicates low num_bits such that [(to_bit - 1):(to_bit - 1 - from_bit)]
/// is the same as [(num_bits - 1):0] and repeats all the way down.
const fn replicate(val: u32, mut num_bits: u32, to_bit: u32) -> u32 {
    if num_bits == 0 || to_bit == 0 {
        return 0;
    }
    let v = val & ((1 << num_bits) - 1);
    let mut res = v;
    let mut reslen = num_bits;
    while reslen < to_bit {
        let mut comp = 0;
        if num_bits > to_bit - reslen {
            let newshift = to_bit - reslen;
            comp = num_bits - newshift;
            num_bits = newshift;
        }
        res <<= num_bits;
        res |= v >> comp;
        reslen += num_bits;
    }
    res
}

const fn num_replicate_entries(num_bits: u32) -> usize {
    1usize << num_bits
}

const fn make_replicate_table<const ENTRIES: usize>(num_bits: u32, to_bit: u32) -> [u32; ENTRIES] {
    assert!(ENTRIES == num_replicate_entries(num_bits));
    let mut table = [0; ENTRIES];
    let mut value = 0;
    while value < ENTRIES {
        table[value] = replicate(value as u32, num_bits, to_bit);
        value += 1;
    }
    table
}

static REPLICATE_BYTE_TO_16_TABLE: [u32; 256] = make_replicate_table(8, 16);
fn replicate_byte_to_16(value: usize) -> u32 {
    REPLICATE_BYTE_TO_16_TABLE[value]
}

const REPLICATE_BIT_TO_7_TABLE: [u32; 2] = make_replicate_table(1, 7);
const fn replicate_bit_to_7(value: usize) -> u32 {
    REPLICATE_BIT_TO_7_TABLE[value]
}

const REPLICATE_BIT_TO_9_TABLE: [u32; 2] = make_replicate_table(1, 9);
const fn replicate_bit_to_9(value: usize) -> u32 {
    REPLICATE_BIT_TO_9_TABLE[value]
}

static REPLICATE_1_BIT_TO_8_TABLE: [u32; 2] = make_replicate_table(1, 8);
static REPLICATE_2_BIT_TO_8_TABLE: [u32; 4] = make_replicate_table(2, 8);
static REPLICATE_3_BIT_TO_8_TABLE: [u32; 8] = make_replicate_table(3, 8);
static REPLICATE_4_BIT_TO_8_TABLE: [u32; 16] = make_replicate_table(4, 8);
static REPLICATE_5_BIT_TO_8_TABLE: [u32; 32] = make_replicate_table(5, 8);
static REPLICATE_6_BIT_TO_8_TABLE: [u32; 64] = make_replicate_table(6, 8);
static REPLICATE_7_BIT_TO_8_TABLE: [u32; 128] = make_replicate_table(7, 8);
static REPLICATE_8_BIT_TO_8_TABLE: [u32; 256] = make_replicate_table(8, 8);
/// Use a precompiled table with the most common usages, if it's not in the expected range, fallback
/// to the runtime implementation
fn fast_replicate_to_8(value: u32, num_bits: u32) -> u32 {
    let index = value as usize;
    match num_bits {
        1 => REPLICATE_1_BIT_TO_8_TABLE[index],
        2 => REPLICATE_2_BIT_TO_8_TABLE[index],
        3 => REPLICATE_3_BIT_TO_8_TABLE[index],
        4 => REPLICATE_4_BIT_TO_8_TABLE[index],
        5 => REPLICATE_5_BIT_TO_8_TABLE[index],
        6 => REPLICATE_6_BIT_TO_8_TABLE[index],
        7 => REPLICATE_7_BIT_TO_8_TABLE[index],
        8 => REPLICATE_8_BIT_TO_8_TABLE[index],
        _ => replicate(value, num_bits, 8),
    }
}

const REPLICATE_1_BIT_TO_6_TABLE: [u32; 2] = make_replicate_table(1, 6);
const REPLICATE_2_BIT_TO_6_TABLE: [u32; 4] = make_replicate_table(2, 6);
const REPLICATE_3_BIT_TO_6_TABLE: [u32; 8] = make_replicate_table(3, 6);
const REPLICATE_4_BIT_TO_6_TABLE: [u32; 16] = make_replicate_table(4, 6);
const REPLICATE_5_BIT_TO_6_TABLE: [u32; 32] = make_replicate_table(5, 6);
const fn fast_replicate_to_6(value: u32, num_bits: u32) -> u32 {
    let index = value as usize;
    match num_bits {
        1 => REPLICATE_1_BIT_TO_6_TABLE[index],
        2 => REPLICATE_2_BIT_TO_6_TABLE[index],
        3 => REPLICATE_3_BIT_TO_6_TABLE[index],
        4 => REPLICATE_4_BIT_TO_6_TABLE[index],
        5 => REPLICATE_5_BIT_TO_6_TABLE[index],
        _ => replicate(value, num_bits, 6),
    }
}

type ChannelType = i16;

/// The components are A, R, G and B.
#[derive(Clone, Copy)]
struct Pixel {
    bit_depth: [u8; 4],
    color: [ChannelType; 4],
}

impl Default for Pixel {
    fn default() -> Self {
        Self { bit_depth: [8; 4], color: [0; 4] }
    }
}

impl Pixel {
    const fn new(a: u32, r: u32, g: u32, b: u32) -> Self {
        Self::with_bit_depth(a, r, g, b, 8)
    }

    const fn with_bit_depth(a: u32, r: u32, g: u32, b: u32, bit_depth: u32) -> Self {
        Self {
            bit_depth: [bit_depth as u8; 4],
            color: [a as ChannelType, r as ChannelType, g as ChannelType, b as ChannelType],
        }
    }

    /// The constructor where C++ hands it `int`s.
    const fn from_int(a: i32, r: i32, g: i32, b: i32) -> Self {
        Self::new(a as u32, r as u32, g as u32, b as u32)
    }

    /// Changes the depth of each pixel. This scales the values to
    /// the appropriate bit depth by either truncating the least
    /// significant bits when going from larger to smaller bit depth
    /// or by repeating the most significant bits when going from
    /// smaller to larger bit depths.
    fn change_bit_depth(&mut self) {
        for i in 0..4 {
            self.color[i] = Self::change_bit_depth_channel(self.color[i], self.bit_depth[i]);
            self.bit_depth[i] = 8;
        }
    }

    fn convert_channel_to_float(channel: ChannelType, bit_depth: u8) -> f32 {
        let denominator = ((1 << bit_depth) - 1) as f32;
        f32::from(channel) / denominator
    }

    /// Changes the bit depth of a single component. See the comment
    /// above for how we do this.
    fn change_bit_depth_channel(val: ChannelType, old_depth: u8) -> ChannelType {
        debug_assert!(old_depth <= 8);

        if old_depth == 8 {
            // Do nothing
            val
        } else if old_depth == 0 {
            (1 << 8) - 1
        } else if 8 > old_depth {
            fast_replicate_to_8(val as u32, u32::from(old_depth)) as ChannelType
        } else {
            // oldDepth > newDepth
            let bits_wasted = old_depth - 8;
            let v = i32::from(val as u16);
            let v = ((v + (1 << (bits_wasted - 1))) >> bits_wasted) as u16;
            v.min((1 << 8) - 1) as ChannelType
        }
    }

    const fn a(&self) -> ChannelType {
        self.color[0]
    }
    const fn r(&self) -> ChannelType {
        self.color[1]
    }
    const fn g(&self) -> ChannelType {
        self.color[2]
    }
    const fn b(&self) -> ChannelType {
        self.color[3]
    }
    const fn component(&self, idx: usize) -> ChannelType {
        self.color[idx]
    }

    const fn get_bit_depth(&self) -> [u8; 4] {
        self.bit_depth
    }

    /// Take all of the components, transform them to their 8-bit variants,
    /// and then pack each channel into an R8G8B8A8 32-bit integer. We assume
    /// that the architecture is little-endian, so the alpha channel will end
    /// up in the most-significant byte.
    fn pack(&self) -> u32 {
        let mut eight_bit = *self;
        eight_bit.change_bit_depth();

        let mut r = 0u32;
        r |= eight_bit.a() as u32;
        r <<= 8;
        r |= eight_bit.b() as u32;
        r <<= 8;
        r |= eight_bit.g() as u32;
        r <<= 8;
        r |= eight_bit.r() as u32;
        r
    }

    /// Clamps the pixel to the range [0,255]
    fn clamp_byte(&mut self) {
        for color in &mut self.color {
            *color = (*color).clamp(0, 255);
        }
    }

    const fn make_opaque(&mut self) {
        self.color[0] = 255;
    }
}

fn decode_color_values(
    out: &mut [u32; 32],
    data: &[u8],
    modes: &[u32; 4],
    n_partitions: u32,
    n_bits_for_color_data: u32,
) {
    // First figure out how many color values we have
    let mut n_values = 0;
    for i in 0..n_partitions as usize {
        n_values += ((modes[i] >> 2) + 1) << 1;
    }

    // Then based on the number of values and the remaining number of bits,
    // figure out the max value for each of them...
    let mut range = 256u32;
    loop {
        range -= 1;
        if range == 0 {
            break;
        }
        let val = ASTC_ENCODINGS_VALUES[range as usize];
        let bit_length = val.get_bit_length(n_values);
        if bit_length <= n_bits_for_color_data {
            // Find the smallest possible range that matches the given encoding
            loop {
                range -= 1;
                if range == 0 {
                    break;
                }
                let newval = ASTC_ENCODINGS_VALUES[range as usize];
                if !newval.matches_encoding(&val) {
                    break;
                }
            }

            // Return to last matching range.
            range += 1;
            break;
        }
    }

    // We now have enough to decode our integer sequence.
    let mut decoded_color_values = IntegerEncodedVector::new();

    let mut color_stream = InputBitStream::new(data, 0);
    decode_integer_sequence(&mut decoded_color_values, &mut color_stream, range, n_values);

    // Once we have the decoded values, we need to dequantize them to the 0-255 range
    // This procedure is outlined in ASTC spec C.2.13
    let mut out_idx = 0;
    for val in decoded_color_values.as_slice() {
        // Have we already decoded all that we need?
        if out_idx >= n_values as usize {
            break;
        }

        let bitlen = val.num_bits;
        let bitval = val.bit_value;

        let mut b = 0;
        let mut c = 0;
        let mut d = 0;
        // A is just the lsb replicated 9 times.
        let a = replicate_bit_to_9((bitval & 1) as usize);

        match val.encoding {
            // Replicate bits
            IntegerEncoding::JustBits => {
                out[out_idx] = fast_replicate_to_8(bitval, bitlen);
                out_idx += 1;
            }

            // Use algorithm in C.2.13
            IntegerEncoding::Trit => {
                d = val.value;

                match bitlen {
                    1 => {
                        c = 204;
                    }
                    2 => {
                        c = 93;
                        // B = b000b0bb0
                        let x = (bitval >> 1) & 1;
                        b = (x << 8) | (x << 4) | (x << 2) | (x << 1);
                    }
                    3 => {
                        c = 44;
                        // B = cb000cbcb
                        let cb = (bitval >> 1) & 3;
                        b = (cb << 7) | (cb << 2) | cb;
                    }
                    4 => {
                        c = 22;
                        // B = dcb000dcb
                        let dcb = (bitval >> 1) & 7;
                        b = (dcb << 6) | dcb;
                    }
                    5 => {
                        c = 11;
                        // B = edcb000ed
                        let edcb = (bitval >> 1) & 0xF;
                        b = (edcb << 5) | (edcb >> 2);
                    }
                    6 => {
                        c = 5;
                        // B = fedcb000f
                        let fedcb = (bitval >> 1) & 0x1F;
                        b = (fedcb << 4) | (fedcb >> 4);
                    }
                    // Unsupported trit encoding for color values!
                    _ => {}
                }
            }

            IntegerEncoding::Quint => {
                d = val.value;

                match bitlen {
                    1 => {
                        c = 113;
                    }
                    2 => {
                        c = 54;
                        // B = b0000bb00
                        let x = (bitval >> 1) & 1;
                        b = (x << 8) | (x << 3) | (x << 2);
                    }
                    3 => {
                        c = 26;
                        // B = cb0000cbc
                        let cb = (bitval >> 1) & 3;
                        b = (cb << 7) | (cb << 1) | (cb >> 1);
                    }
                    4 => {
                        c = 13;
                        // B = dcb0000dc
                        let dcb = (bitval >> 1) & 7;
                        b = (dcb << 6) | (dcb >> 1);
                    }
                    5 => {
                        c = 6;
                        // B = edcb0000e
                        let edcb = (bitval >> 1) & 0xF;
                        b = (edcb << 5) | (edcb >> 3);
                    }
                    // Unsupported quint encoding for color values!
                    _ => {}
                }
            }
        }

        if val.encoding != IntegerEncoding::JustBits {
            let mut t = d * c + b;
            t ^= a;
            t = (a & 0x80) | (t >> 2);
            out[out_idx] = t;
            out_idx += 1;
        }
    }

    // Make sure that each of our values is in the proper range...
    for value in &out[..n_values as usize] {
        debug_assert!(*value <= 255);
    }
}

const fn unquantize_texel_weight(val: &IntegerEncodedValue) -> u32 {
    let bitval = val.bit_value;
    let bitlen = val.num_bits;

    let a = replicate_bit_to_7((bitval & 1) as usize);
    let mut b = 0;
    let mut c = 0;
    let mut d = 0;

    let mut result = 0;
    match val.encoding {
        IntegerEncoding::JustBits => {
            result = fast_replicate_to_6(bitval, bitlen);
        }

        IntegerEncoding::Trit => {
            d = val.value;
            debug_assert!(d < 3);

            match bitlen {
                0 => {
                    let results = [0, 32, 63];
                    result = results[d as usize];
                }
                1 => {
                    c = 50;
                }
                2 => {
                    c = 23;
                    let x = (bitval >> 1) & 1;
                    b = (x << 6) | (x << 2) | x;
                }
                3 => {
                    c = 11;
                    let cb = (bitval >> 1) & 3;
                    b = (cb << 5) | cb;
                }
                _ => debug_assert!(false, "Invalid trit encoding for texel weight"),
            }
        }

        IntegerEncoding::Quint => {
            d = val.value;
            debug_assert!(d < 5);

            match bitlen {
                0 => {
                    let results = [0, 16, 32, 47, 63];
                    result = results[d as usize];
                }
                1 => {
                    c = 28;
                }
                2 => {
                    c = 13;
                    let x = (bitval >> 1) & 1;
                    b = (x << 6) | (x << 1);
                }
                _ => debug_assert!(false, "Invalid quint encoding for texel weight"),
            }
        }
    }

    if !matches!(val.encoding, IntegerEncoding::JustBits) && bitlen > 0 {
        // Decode the value...
        result = d * c + b;
        result ^= a;
        result = (a & 0x20) | (result >> 2);
    }

    debug_assert!(result < 64);

    // Change from [0,63] to [0,64]
    if result > 32 {
        result += 1;
    }

    result
}

fn unquantize_texel_weights(
    out: &mut [[u32; 144]; 2],
    weights: &IntegerEncodedVector,
    params: &TexelWeightParams,
    block_width: u32,
    block_height: u32,
) {
    let mut weight_idx = 0;
    let mut unquantized = [[0u32; 144]; 2];

    let weights = weights.as_slice();
    let mut itr = 0;
    while itr != weights.len() {
        unquantized[0][weight_idx] = unquantize_texel_weight(&weights[itr]);

        if params.dual_plane {
            itr += 1;
            if itr == weights.len() {
                break;
            }
            unquantized[1][weight_idx] = unquantize_texel_weight(&weights[itr]);
        }

        weight_idx += 1;
        if weight_idx >= (params.width * params.height) as usize {
            break;
        }
        itr += 1;
    }

    // Do infill if necessary (Section C.2.18) ...
    let ds = (1024 + (block_width / 2)) / (block_width - 1);
    let dt = (1024 + (block_height / 2)) / (block_height - 1);

    let plane_scale = if params.dual_plane { 2 } else { 1 };
    for plane in 0..plane_scale {
        for t in 0..block_height {
            for s in 0..block_width {
                let cs = ds * s;
                let ct = dt * t;

                let gs = (cs * (params.width - 1) + 32) >> 6;
                let gt = (ct * (params.height - 1) + 32) >> 6;

                let js = gs >> 4;
                let fs = gs & 0xF;

                let jt = gt >> 4;
                let ft = gt & 0x0F;

                let w11 = (fs * ft + 8) >> 4;
                let w10 = ft - w11;
                let w01 = fs - w11;
                let w00 = 16 - fs - ft + w11;

                let v0 = js + jt * params.width;

                let find_texel = |tidx: u32| {
                    if tidx < params.width * params.height {
                        unquantized[plane][tidx as usize]
                    } else {
                        0
                    }
                };

                let p00 = find_texel(v0);
                let p01 = find_texel(v0 + 1);
                let p10 = find_texel(v0 + params.width);
                let p11 = find_texel(v0 + params.width + 1);

                out[plane][(t * block_width + s) as usize] =
                    (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 8) >> 4;
            }
        }
    }
}

/// Transfers a bit as described in C.2.14. C++ takes a and b as references; they are `v[a]` and `v[b]`.
fn bit_transfer_signed(v: &mut [i32], a: usize, b: usize) {
    v[b] >>= 1;
    v[b] |= v[a] & 0x80;
    v[a] >>= 1;
    v[a] &= 0x3F;
    if (v[a] & 0x20) != 0 {
        v[a] -= 0x40;
    }
}

/// Adds more precision to the blue channel as described
/// in C.2.14
const fn blue_contract(a: i32, r: i32, g: i32, b: i32) -> Pixel {
    // The casts to s16 are in Pixel.
    Pixel::from_int(a, (r + b) >> 1, (g + b) >> 1, b)
}

/// Partition selection functions as specified in
/// C.2.21
const fn hash52(mut p: u32) -> u32 {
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
    p
}

fn select_partition(
    mut seed: i32,
    mut x: i32,
    mut y: i32,
    mut z: i32,
    partition_count: i32,
    small_block: bool,
) -> u32 {
    if 1 == partition_count {
        return 0;
    }

    if small_block {
        x <<= 1;
        y <<= 1;
        z <<= 1;
    }

    seed += (partition_count - 1) * 1024;

    let rnum = hash52(seed as u32);
    let mut seed1 = (rnum & 0xF) as u8;
    let mut seed2 = ((rnum >> 4) & 0xF) as u8;
    let mut seed3 = ((rnum >> 8) & 0xF) as u8;
    let mut seed4 = ((rnum >> 12) & 0xF) as u8;
    let mut seed5 = ((rnum >> 16) & 0xF) as u8;
    let mut seed6 = ((rnum >> 20) & 0xF) as u8;
    let mut seed7 = ((rnum >> 24) & 0xF) as u8;
    let mut seed8 = ((rnum >> 28) & 0xF) as u8;
    let mut seed9 = ((rnum >> 18) & 0xF) as u8;
    let mut seed10 = ((rnum >> 22) & 0xF) as u8;
    let mut seed11 = ((rnum >> 26) & 0xF) as u8;
    let mut seed12 = (((rnum >> 30) | (rnum << 2)) & 0xF) as u8;

    seed1 *= seed1;
    seed2 *= seed2;
    seed3 *= seed3;
    seed4 *= seed4;
    seed5 *= seed5;
    seed6 *= seed6;
    seed7 *= seed7;
    seed8 *= seed8;
    seed9 *= seed9;
    seed10 *= seed10;
    seed11 *= seed11;
    seed12 *= seed12;

    let sh1;
    let sh2;
    if (seed & 1) != 0 {
        sh1 = if (seed & 2) != 0 { 4 } else { 5 };
        sh2 = if partition_count == 3 { 6 } else { 5 };
    } else {
        sh1 = if partition_count == 3 { 6 } else { 5 };
        sh2 = if (seed & 2) != 0 { 4 } else { 5 };
    }
    let sh3 = if (seed & 0x10) != 0 { sh1 } else { sh2 };

    seed1 >>= sh1;
    seed2 >>= sh2;
    seed3 >>= sh1;
    seed4 >>= sh2;
    seed5 >>= sh1;
    seed6 >>= sh2;
    seed7 >>= sh1;
    seed8 >>= sh2;
    seed9 >>= sh3;
    seed10 >>= sh3;
    seed11 >>= sh3;
    seed12 >>= sh3;

    let sum = |sx: u8, sy: u8, sz: u8, offset: u32| {
        ((i32::from(sx) * x + i32::from(sy) * y + i32::from(sz) * z) as u32).wrapping_add(offset)
            as i32
    };
    let mut a = sum(seed1, seed2, seed11, rnum >> 14);
    let mut b = sum(seed3, seed4, seed12, rnum >> 10);
    let mut c = sum(seed5, seed6, seed9, rnum >> 6);
    let mut d = sum(seed7, seed8, seed10, rnum >> 2);

    a &= 0x3F;
    b &= 0x3F;
    c &= 0x3F;
    d &= 0x3F;

    if partition_count < 4 {
        d = 0;
    }
    if partition_count < 3 {
        c = 0;
    }

    if a >= b && a >= c && a >= d {
        return 0;
    } else if b >= c && b >= d {
        return 1;
    } else if c >= d {
        return 2;
    }
    3
}

fn select_2d_partition(seed: i32, x: i32, y: i32, partition_count: i32, small_block: bool) -> u32 {
    select_partition(seed, x, y, 0, partition_count, small_block)
}

const fn is_hdr_color_endpoint_mode(cem: u32) -> bool {
    matches!(cem, 2 | 3 | 7 | 11 | 14 | 15)
}

const fn sign_extend(value: i32, nbits: u32) -> i32 {
    let sign_bit = 1 << (nbits - 1);
    (value ^ sign_bit) - sign_bit
}

#[derive(Clone, Copy, Default)]
struct HDREndpointRGB {
    r0: i32,
    g0: i32,
    b0: i32,
    r1: i32,
    g1: i32,
    b1: i32,
}

/// The outputs are returned, in the struct that the other mode uses.
fn decode_hdr_endpoint_mode7(v0: u32, v1: u32, v2: u32, v3: u32) -> HDREndpointRGB {
    let modeval = ((v0 & 0xC0) >> 6) | ((v1 & 0x80) >> 5) | ((v2 & 0x80) >> 4);

    let majcomp;
    let mode: u32;
    if (modeval & 0xC) != 0xC {
        majcomp = modeval >> 2;
        mode = modeval & 3;
    } else if modeval != 0xF {
        majcomp = modeval & 3;
        mode = 4;
    } else {
        majcomp = 0;
        mode = 5;
    }

    let mut red = (v0 & 0x3f) as i32;
    let mut green = (v1 & 0x1f) as i32;
    let mut blue = (v2 & 0x1f) as i32;
    let mut scale = (v3 & 0x1f) as i32;

    let x0 = ((v1 >> 6) & 1) as i32;
    let x1 = ((v1 >> 5) & 1) as i32;
    let x2 = ((v2 >> 6) & 1) as i32;
    let x3 = ((v2 >> 5) & 1) as i32;
    let x4 = ((v3 >> 7) & 1) as i32;
    let x5 = ((v3 >> 6) & 1) as i32;
    let x6 = ((v3 >> 5) & 1) as i32;

    let ohm = 1u32 << mode;
    if (ohm & 0x30) != 0 {
        green |= x0 << 6;
    }
    if (ohm & 0x3A) != 0 {
        green |= x1 << 5;
    }
    if (ohm & 0x30) != 0 {
        blue |= x2 << 6;
    }
    if (ohm & 0x3A) != 0 {
        blue |= x3 << 5;
    }
    if (ohm & 0x3D) != 0 {
        scale |= x6 << 5;
    }
    if (ohm & 0x2D) != 0 {
        scale |= x5 << 6;
    }
    if (ohm & 0x04) != 0 {
        scale |= x4 << 7;
    }
    if (ohm & 0x3B) != 0 {
        red |= x4 << 6;
    }
    if (ohm & 0x04) != 0 {
        red |= x3 << 6;
    }
    if (ohm & 0x10) != 0 {
        red |= x5 << 7;
    }
    if (ohm & 0x0F) != 0 {
        red |= x2 << 7;
    }
    if (ohm & 0x05) != 0 {
        red |= x1 << 8;
    }
    if (ohm & 0x0A) != 0 {
        red |= x0 << 8;
    }
    if (ohm & 0x05) != 0 {
        red |= x0 << 9;
    }
    if (ohm & 0x02) != 0 {
        red |= x6 << 9;
    }
    if (ohm & 0x01) != 0 {
        red |= x3 << 10;
    }
    if (ohm & 0x02) != 0 {
        red |= x5 << 10;
    }

    const SHAMTS: [i32; 6] = [1, 1, 2, 3, 4, 5];
    let shamt = SHAMTS[mode as usize];
    red <<= shamt;
    green <<= shamt;
    blue <<= shamt;
    scale <<= shamt;

    if mode != 5 {
        green = red - green;
        blue = red - blue;
    }

    if majcomp == 1 {
        std::mem::swap(&mut red, &mut green);
    }
    if majcomp == 2 {
        std::mem::swap(&mut red, &mut blue);
    }

    HDREndpointRGB {
        r1: red.clamp(0, 0xFFF),
        g1: green.clamp(0, 0xFFF),
        b1: blue.clamp(0, 0xFFF),

        r0: (red - scale).clamp(0, 0xFFF),
        g0: (green - scale).clamp(0, 0xFFF),
        b0: (blue - scale).clamp(0, 0xFFF),
    }
}

fn decode_hdr_endpoint_mode11(
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    v4: u32,
    v5: u32,
) -> HDREndpointRGB {
    let majcomp = ((v4 & 0x80) >> 7) | ((v5 & 0x80) >> 6);
    if majcomp == 3 {
        return HDREndpointRGB {
            r0: (v0 << 4) as i32,
            g0: (v2 << 4) as i32,
            b0: ((v4 & 0x7f) << 5) as i32,
            r1: (v1 << 4) as i32,
            g1: (v3 << 4) as i32,
            b1: ((v5 & 0x7f) << 5) as i32,
        };
    }

    let mode = ((v1 & 0x80) >> 7) | ((v2 & 0x80) >> 6) | ((v3 & 0x80) >> 5);
    let mut va = (v0 | ((v1 & 0x40) << 2)) as i32;
    let mut vb0 = (v2 & 0x3f) as i32;
    let mut vb1 = (v3 & 0x3f) as i32;
    let mut vc = (v1 & 0x3f) as i32;
    let mut vd0 = (v4 & 0x7f) as i32;
    let mut vd1 = (v5 & 0x7f) as i32;

    const DBITSTAB: [u32; 8] = [7, 6, 7, 6, 5, 6, 5, 6];
    vd0 = sign_extend(vd0, DBITSTAB[mode as usize]);
    vd1 = sign_extend(vd1, DBITSTAB[mode as usize]);

    let x0 = ((v2 >> 6) & 1) as i32;
    let x1 = ((v3 >> 6) & 1) as i32;
    let x2 = ((v4 >> 6) & 1) as i32;
    let x3 = ((v5 >> 6) & 1) as i32;
    let x4 = ((v4 >> 5) & 1) as i32;
    let x5 = ((v5 >> 5) & 1) as i32;

    let ohm = 1u32 << mode;
    if (ohm & 0xA4) != 0 {
        va |= x0 << 9;
    }
    if (ohm & 0x08) != 0 {
        va |= x2 << 9;
    }
    if (ohm & 0x50) != 0 {
        va |= x4 << 9;
    }
    if (ohm & 0x50) != 0 {
        va |= x5 << 10;
    }
    if (ohm & 0xA0) != 0 {
        va |= x1 << 10;
    }
    if (ohm & 0xC0) != 0 {
        va |= x2 << 11;
    }
    if (ohm & 0x04) != 0 {
        vc |= x1 << 6;
    }
    if (ohm & 0xE8) != 0 {
        vc |= x3 << 6;
    }
    if (ohm & 0x20) != 0 {
        vc |= x2 << 7;
    }
    if (ohm & 0x5B) != 0 {
        vb0 |= x0 << 6;
    }
    if (ohm & 0x5B) != 0 {
        vb1 |= x1 << 6;
    }
    if (ohm & 0x12) != 0 {
        vb0 |= x2 << 7;
    }
    if (ohm & 0x12) != 0 {
        vb1 |= x3 << 7;
    }

    let shamt = (mode as i32 >> 1) ^ 3;
    va <<= shamt;
    vb0 <<= shamt;
    vb1 <<= shamt;
    vc <<= shamt;
    vd0 <<= shamt;
    vd1 <<= shamt;

    let mut result = HDREndpointRGB {
        r1: va.clamp(0, 0xFFF),
        g1: (va - vb0).clamp(0, 0xFFF),
        b1: (va - vb1).clamp(0, 0xFFF),

        r0: (va - vc).clamp(0, 0xFFF),
        g0: (va - vb0 - vc - vd0).clamp(0, 0xFFF),
        b0: (va - vb1 - vc - vd1).clamp(0, 0xFFF),
    };

    if majcomp == 1 {
        std::mem::swap(&mut result.r0, &mut result.g0);
        std::mem::swap(&mut result.r1, &mut result.g1);
    } else if majcomp == 2 {
        std::mem::swap(&mut result.r0, &mut result.b0);
        std::mem::swap(&mut result.r1, &mut result.b1);
    }
    result
}

/// `READ_UINT_VALUES`
fn read_uint_values<const N: usize>(color_values: &mut &[u32]) -> [u32; N] {
    let v = std::array::from_fn(|i| color_values[i]);
    *color_values = &color_values[N..];
    v
}

/// `READ_INT_VALUES`
fn read_int_values<const N: usize>(color_values: &mut &[u32]) -> [i32; N] {
    read_uint_values::<N>(color_values).map(|v| v as i32)
}

/// Section C.2.14
fn compute_endpoints(
    ep1: &mut Pixel,
    ep2: &mut Pixel,
    color_values: &mut &[u32],
    color_endpoint_mode: u32,
) {
    match color_endpoint_mode {
        0 => {
            let v = read_uint_values::<2>(color_values);
            *ep1 = Pixel::new(0xFF, v[0], v[0], v[0]);
            *ep2 = Pixel::new(0xFF, v[1], v[1], v[1]);
        }

        1 => {
            let v = read_uint_values::<2>(color_values);
            let l0 = (v[0] >> 2) | (v[1] & 0xC0);
            let l1 = (l0 + (v[1] & 0x3F)).min(0xFF);
            *ep1 = Pixel::new(0xFF, l0, l0, l0);
            *ep2 = Pixel::new(0xFF, l1, l1, l1);
        }

        4 => {
            let v = read_uint_values::<4>(color_values);
            *ep1 = Pixel::new(v[2], v[0], v[0], v[0]);
            *ep2 = Pixel::new(v[3], v[1], v[1], v[1]);
        }

        5 => {
            let mut v = read_int_values::<4>(color_values);
            bit_transfer_signed(&mut v, 1, 0);
            bit_transfer_signed(&mut v, 3, 2);
            *ep1 = Pixel::from_int(v[2], v[0], v[0], v[0]);
            *ep2 = Pixel::from_int(v[2] + v[3], v[0] + v[1], v[0] + v[1], v[0] + v[1]);
            ep1.clamp_byte();
            ep2.clamp_byte();
        }

        6 => {
            let v = read_uint_values::<4>(color_values);
            *ep1 = Pixel::new(0xFF, v[0] * v[3] >> 8, v[1] * v[3] >> 8, v[2] * v[3] >> 8);
            *ep2 = Pixel::new(0xFF, v[0], v[1], v[2]);
        }

        8 => {
            let v = read_uint_values::<6>(color_values);
            if v[1] + v[3] + v[5] >= v[0] + v[2] + v[4] {
                *ep1 = Pixel::new(0xFF, v[0], v[2], v[4]);
                *ep2 = Pixel::new(0xFF, v[1], v[3], v[5]);
            } else {
                let v = v.map(|v| v as i32);
                *ep1 = blue_contract(0xFF, v[1], v[3], v[5]);
                *ep2 = blue_contract(0xFF, v[0], v[2], v[4]);
            }
        }

        9 => {
            let mut v = read_int_values::<6>(color_values);
            bit_transfer_signed(&mut v, 1, 0);
            bit_transfer_signed(&mut v, 3, 2);
            bit_transfer_signed(&mut v, 5, 4);
            if v[1] + v[3] + v[5] >= 0 {
                *ep1 = Pixel::from_int(0xFF, v[0], v[2], v[4]);
                *ep2 = Pixel::from_int(0xFF, v[0] + v[1], v[2] + v[3], v[4] + v[5]);
            } else {
                *ep1 = blue_contract(0xFF, v[0] + v[1], v[2] + v[3], v[4] + v[5]);
                *ep2 = blue_contract(0xFF, v[0], v[2], v[4]);
            }
            ep1.clamp_byte();
            ep2.clamp_byte();
        }

        10 => {
            let v = read_uint_values::<6>(color_values);
            *ep1 = Pixel::new(v[4], v[0] * v[3] >> 8, v[1] * v[3] >> 8, v[2] * v[3] >> 8);
            *ep2 = Pixel::new(v[5], v[0], v[1], v[2]);
        }

        12 => {
            let v = read_uint_values::<8>(color_values);
            if v[1] + v[3] + v[5] >= v[0] + v[2] + v[4] {
                *ep1 = Pixel::new(v[6], v[0], v[2], v[4]);
                *ep2 = Pixel::new(v[7], v[1], v[3], v[5]);
            } else {
                let v = v.map(|v| v as i32);
                *ep1 = blue_contract(v[7], v[1], v[3], v[5]);
                *ep2 = blue_contract(v[6], v[0], v[2], v[4]);
            }
        }

        13 => {
            let mut v = read_int_values::<8>(color_values);
            bit_transfer_signed(&mut v, 1, 0);
            bit_transfer_signed(&mut v, 3, 2);
            bit_transfer_signed(&mut v, 5, 4);
            bit_transfer_signed(&mut v, 7, 6);
            if v[1] + v[3] + v[5] >= 0 {
                *ep1 = Pixel::from_int(v[6], v[0], v[2], v[4]);
                *ep2 = Pixel::from_int(v[7] + v[6], v[0] + v[1], v[2] + v[3], v[4] + v[5]);
            } else {
                *ep1 = blue_contract(v[6] + v[7], v[0] + v[1], v[2] + v[3], v[4] + v[5]);
                *ep2 = blue_contract(v[6], v[0], v[2], v[4]);
            }
            ep1.clamp_byte();
            ep2.clamp_byte();
        }

        2 => {
            let v = read_uint_values::<2>(color_values);
            let y0;
            let y1;
            if v[1] >= v[0] {
                y0 = v[0] << 4;
                y1 = v[1] << 4;
            } else {
                y0 = (v[1] << 4) + 8;
                y1 = (v[0] << 4) - 8;
            }
            *ep1 = Pixel::new(0x780, y0, y0, y0);
            *ep2 = Pixel::new(0x780, y1, y1, y1);
        }

        3 => {
            let v = read_uint_values::<2>(color_values);
            let y0;
            let d;
            if (v[0] & 0x80) != 0 {
                y0 = ((v[1] & 0xE0) << 4) | ((v[0] & 0x7F) << 2);
                d = (v[1] & 0x1F) << 2;
            } else {
                y0 = ((v[1] & 0xF0) << 4) | ((v[0] & 0x7F) << 1);
                d = (v[1] & 0x0F) << 1;
            }
            let y1 = (y0 + d).min(0xFFF);
            *ep1 = Pixel::new(0x780, y0, y0, y0);
            *ep2 = Pixel::new(0x780, y1, y1, y1);
        }

        7 => {
            let v = read_uint_values::<4>(color_values);
            let rgb = decode_hdr_endpoint_mode7(v[0], v[1], v[2], v[3]);
            *ep1 = Pixel::from_int(0x780, rgb.r0, rgb.g0, rgb.b0);
            *ep2 = Pixel::from_int(0x780, rgb.r1, rgb.g1, rgb.b1);
        }

        11 => {
            let v = read_uint_values::<6>(color_values);
            let rgb = decode_hdr_endpoint_mode11(v[0], v[1], v[2], v[3], v[4], v[5]);
            *ep1 = Pixel::from_int(0x780, rgb.r0, rgb.g0, rgb.b0);
            *ep2 = Pixel::from_int(0x780, rgb.r1, rgb.g1, rgb.b1);
        }

        14 => {
            let v = read_uint_values::<8>(color_values);
            let rgb = decode_hdr_endpoint_mode11(v[0], v[1], v[2], v[3], v[4], v[5]);
            *ep1 = Pixel::from_int(v[6] as i32, rgb.r0, rgb.g0, rgb.b0);
            *ep2 = Pixel::from_int(v[7] as i32, rgb.r1, rgb.g1, rgb.b1);
        }

        15 => {
            let v = read_uint_values::<8>(color_values);
            let rgb = decode_hdr_endpoint_mode11(v[0], v[1], v[2], v[3], v[4], v[5]);
            let mode = ((v[6] >> 7) & 1) | ((v[7] >> 6) & 2);
            let mut a6 = (v[6] & 0x7F) as i32;
            let mut a7 = (v[7] & 0x7F) as i32;
            let alpha0;
            let alpha1;
            if mode == 3 {
                alpha0 = a6 << 5;
                alpha1 = a7 << 5;
            } else {
                a6 |= (a7 << (mode + 1)) & 0x780;
                a7 &= 0x3Fi32 >> mode;
                a7 ^= 0x20i32 >> mode;
                a7 -= 0x20i32 >> mode;
                a6 <<= 4 - mode;
                a7 <<= 4 - mode;
                a7 += a6;
                alpha0 = a6;
                alpha1 = a7.clamp(0, 0xFFF);
            }
            *ep1 = Pixel::from_int(alpha0, rgb.r0, rgb.g0, rgb.b0);
            *ep2 = Pixel::from_int(alpha1, rgb.r1, rgb.g1, rgb.b1);
        }

        _ => debug_assert!(false, "Unsupported color endpoint mode"),
    }
}

fn fill_void_extent_ldr(
    strm: &mut InputBitStream,
    out_buf: &mut [u32],
    block_width: u32,
    block_height: u32,
) {
    // Don't actually care about the void extent, just read the bits...
    for _ in 0..4 {
        strm.read_bits(13);
    }

    // Decode the RGBA components and renormalize them to the range [0, 255]
    let r = strm.read_bits(16);
    let g = strm.read_bits(16);
    let b = strm.read_bits(16);
    let a = strm.read_bits(16);

    let rgba = (r >> 8) | (g & 0xFF00) | (b & 0xFF00) << 8 | (a & 0xFF00) << 16;

    out_buf[..(block_width * block_height) as usize].fill(rgba);
}

const fn half_to_float(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h & 0x7C00) >> 10) as u32;
    let mut mant = (h & 0x3FF) as u32;
    let bits;
    if exp == 0 {
        if mant == 0 {
            bits = sign;
        } else {
            let mut e = 127 - 15 + 1;
            while (mant & 0x400) == 0 {
                mant <<= 1;
                e -= 1;
            }
            mant &= 0x3FF;
            bits = sign | ((e as u32) << 23) | (mant << 13);
        }
    } else if exp == 0x1F {
        bits = sign | 0x7F80_0000 | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    f32::from_bits(bits)
}

fn half_to_clamped_byte(half_bits: u16) -> u16 {
    let value = half_to_float(half_bits);
    let clamped = value.clamp(0.0, 1.0);
    (clamped * 255.0 + 0.5) as u16
}

fn fill_error(out_buf: &mut [u32], block_width: u32, block_height: u32) {
    out_buf[..(block_width * block_height) as usize].fill(0x0000_0000);
}

fn decompress_block(
    in_buf: &[u8; 16],
    block_width: u32,
    block_height: u32,
    out_buf: &mut [u32; 12 * 12],
) {
    let mut strm = InputBitStream::new(in_buf, 0);
    let weight_params = decode_block_info(&mut strm);

    // Was there an error?
    if weight_params.error {
        // Invalid block mode
        fill_error(out_buf, block_width, block_height);
        return;
    }

    if weight_params.void_extent_ldr {
        fill_void_extent_ldr(&mut strm, out_buf, block_width, block_height);
        return;
    }

    if weight_params.void_extent_hdr {
        // HDR void extent blocks are unsupported!
        fill_error(out_buf, block_width, block_height);
        return;
    }

    if weight_params.width > block_width {
        // Texel weight grid width should be smaller than block width
        fill_error(out_buf, block_width, block_height);
        return;
    }

    if weight_params.height > block_height {
        // Texel weight grid height should be smaller than block height
        fill_error(out_buf, block_width, block_height);
        return;
    }

    if weight_params.get_num_weight_values() > 64 {
        // Too many weights in the weight grid
        fill_error(out_buf, block_width, block_height);
        return;
    }

    // Read num partitions
    let n_partitions = strm.read_bits(2) + 1;
    debug_assert!(n_partitions <= 4);

    if n_partitions == 4 && weight_params.dual_plane {
        // Dual plane mode is incompatible with four partition blocks
        fill_error(out_buf, block_width, block_height);
        return;
    }

    // Based on the number of partitions, read the color endpoint mode for
    // each partition.

    // Determine partitions, partition index, and color endpoint modes
    let partition_index;
    let mut color_endpoint_mode = [0u32; 4];

    // Define color data.
    let mut color_endpoint_data = [0u8; 16];
    let mut color_endpoint_stream = OutputBitStream::new(&mut color_endpoint_data, 16 * 8, 0);

    // Read extra config data...
    let mut base_cem = 0;
    if n_partitions == 1 {
        color_endpoint_mode[0] = strm.read_bits(4);
        partition_index = 0;
    } else {
        partition_index = strm.read_bits(10);
        base_cem = strm.read_bits(6);
    }
    let base_mode = base_cem & 3;

    // Remaining bits are color endpoint data...
    let n_weight_bits = weight_params.get_packed_bit_size();
    if n_weight_bits < 24 || n_weight_bits > 96 {
        // Invalid weight bit count
        fill_error(out_buf, block_width, block_height);
        return;
    }
    let mut remaining_bits = 128 - n_weight_bits as i32 - strm.get_bits_read() as i32;

    // Consider extra bits prior to texel data...
    let mut extra_cem_bits = 0;
    if base_mode != 0 {
        match n_partitions {
            2 => extra_cem_bits += 2,
            3 => extra_cem_bits += 5,
            4 => extra_cem_bits += 8,
            _ => debug_assert!(false),
        }
    }
    remaining_bits -= extra_cem_bits as i32;

    // Do we have a dual plane situation?
    let mut plane_selector_bits = 0;
    if weight_params.dual_plane {
        plane_selector_bits = 2;
    }
    remaining_bits -= plane_selector_bits as i32;

    // Read color data...
    let color_data_bits = remaining_bits as u32;
    while remaining_bits > 0 {
        let nb = remaining_bits.min(8) as u32;
        let b = strm.read_bits(nb);
        color_endpoint_stream.write_bits(b, nb);
        remaining_bits -= 8;
    }

    // Read the plane selection bits
    let plane_idx = strm.read_bits(plane_selector_bits);

    // Read the rest of the CEM
    if base_mode != 0 {
        let extra_cem = strm.read_bits(extra_cem_bits);
        let mut cem = (extra_cem << 6) | base_cem;
        cem >>= 2;

        let mut c = [false; 4];
        for i in 0..n_partitions as usize {
            c[i] = (cem & 1) != 0;
            cem >>= 1;
        }

        let mut m = [0u8; 4];
        for i in 0..n_partitions as usize {
            m[i] = (cem & 3) as u8;
            cem >>= 2;
            debug_assert!(m[i] <= 3);
        }

        for i in 0..n_partitions as usize {
            color_endpoint_mode[i] = base_mode;
            if !c[i] {
                color_endpoint_mode[i] -= 1;
            }
            color_endpoint_mode[i] <<= 2;
            color_endpoint_mode[i] |= u32::from(m[i]);
        }
    } else if n_partitions > 1 {
        let cem = base_cem >> 2;
        for i in 0..n_partitions as usize {
            color_endpoint_mode[i] = cem;
        }
    }

    // Make sure everything up till here is sane.
    for i in 0..n_partitions as usize {
        debug_assert!(color_endpoint_mode[i] < 16);
    }

    // Decode both color data and texel weight data
    let mut color_values = [0u32; 32]; // Four values, two endpoints, four maximum partitions
    decode_color_values(
        &mut color_values,
        &color_endpoint_data,
        &color_endpoint_mode,
        n_partitions,
        color_data_bits,
    );

    let mut endpoints = [[Pixel::default(); 2]; 4];
    let mut color_values_ptr = &color_values[..];
    for i in 0..n_partitions as usize {
        let [ep1, ep2] = &mut endpoints[i];
        compute_endpoints(ep1, ep2, &mut color_values_ptr, color_endpoint_mode[i]);
    }

    // Read the texel weight data..
    let mut texel_weight_data = *in_buf;

    // Reverse everything
    for i in 0..8 {
        // Taken from http://graphics.stanford.edu/~seander/bithacks.html#ReverseByteWith64Bits
        let reverse_byte = |b: u8| {
            (((u64::from(b).wrapping_mul(0x80_2008_02) & 0x08_8442_2110)
                .wrapping_mul(0x01_0101_0101))
                >> 32) as u8
        };
        let a = reverse_byte(texel_weight_data[i]);
        let b = reverse_byte(texel_weight_data[15 - i]);

        texel_weight_data[i] = b;
        texel_weight_data[15 - i] = a;
    }

    // Make sure that higher non-texel bits are set to zero
    let clear_byte_start = ((weight_params.get_packed_bit_size() >> 3) + 1) as usize;
    if clear_byte_start > 0 && clear_byte_start <= texel_weight_data.len() {
        texel_weight_data[clear_byte_start - 1] &=
            ((1u32 << (weight_params.get_packed_bit_size() % 8)) - 1) as u8;
        texel_weight_data[clear_byte_start..].fill(0);
    }

    let mut texel_weight_values = IntegerEncodedVector::new();

    let mut weight_stream = InputBitStream::new(&texel_weight_data, 0);

    decode_integer_sequence(
        &mut texel_weight_values,
        &mut weight_stream,
        weight_params.max_weight,
        weight_params.get_num_weight_values(),
    );

    // Blocks can be at most 12x12, so we can have as many as 144 weights
    let mut weights = [[0u32; 144]; 2];
    unquantize_texel_weights(
        &mut weights,
        &texel_weight_values,
        &weight_params,
        block_width,
        block_height,
    );

    // Now that we have endpoints and weights, we can interpolate and generate
    // the proper decoding...
    // The endpoints don't change per texel: expand them once per partition and channel.
    #[derive(Clone, Copy, Default)]
    struct ChannelEndpoints {
        c0: u32,
        c1: u32,
        is_hdr: bool,
    }
    let mut channel_endpoints = [[ChannelEndpoints::default(); 4]; 4];
    for part in 0..n_partitions as usize {
        for c in 0..4 {
            let c0 = endpoints[part][0].component(c) as u32;
            let c1 = endpoints[part][1].component(c) as u32;
            let is_hdr = is_hdr_color_endpoint_mode(color_endpoint_mode[part])
                && !(color_endpoint_mode[part] == 14 && c == 0);
            channel_endpoints[part][c] = if is_hdr {
                ChannelEndpoints { c0: c0 << 4, c1: c1 << 4, is_hdr: true }
            } else {
                ChannelEndpoints {
                    c0: replicate_byte_to_16(c0 as usize),
                    c1: replicate_byte_to_16(c1 as usize),
                    is_hdr: false,
                }
            };
        }
    }
    // Pixel::Pack puts the components A, R, G, B at these bits.
    const COMPONENT_SHIFT: [u32; 4] = [24, 0, 8, 16];
    let small_block = (block_height * block_width) < 32;
    for j in 0..block_height {
        for i in 0..block_width {
            let partition = if n_partitions == 1 {
                0
            } else {
                select_2d_partition(
                    partition_index as i32,
                    i as i32,
                    j as i32,
                    n_partitions as i32,
                    small_block,
                )
            };
            debug_assert!(partition < n_partitions);

            let mut packed = 0u32;
            for c in 0..4u32 {
                let ep = &channel_endpoints[partition as usize][c as usize];
                let mut plane = 0;
                if weight_params.dual_plane && ((plane_idx + 1) & 3) == c {
                    plane = 1;
                }
                let weight = weights[plane][(j * block_width + i) as usize];
                let c_ = (ep.c0 * (64 - weight) + ep.c1 * weight + 32) / 64;

                let value;
                if ep.is_hdr {
                    let e = (c_ & 0xF800) >> 11;
                    let m = c_ & 0x7FF;
                    let mt = if m < 512 {
                        3 * m
                    } else if m >= 1536 {
                        5 * m - 2048
                    } else {
                        4 * m - 512
                    };
                    let cf = (e << 10) + (mt >> 3);
                    let half_bits = if cf >= 0x7C00 { 0x7BFF } else { cf as u16 };
                    value = u32::from(half_to_clamped_byte(half_bits));
                } else {
                    // Exactly floor(255 * (C / 65536.0) + 0.5): C * 255 fits a double without
                    // rounding, so this integer form gives the same byte (65535 gives 255 too).
                    value = (c_ * 255 + 32768) >> 16;
                }
                packed |= (value & 0xFF) << COMPONENT_SHIFT[c as usize];
            }

            out_buf[(j * block_width + i) as usize] = packed;
        }
    }
}

/// Fast path for LDR blocks. It returns false for every block it does not cover (void extents,
/// HDR endpoints, reserved or malformed encodings), which then takes DecompressBlock. Both give
/// the same bytes: whole trit and quint groups are read as there, including unused bits.
#[cfg(target_arch = "x86_64")]
mod fast_ldr {
    use std::arch::x86_64::*;
    use std::sync::LazyLock;

    use super::{
        ASTC_ENCODINGS_VALUES, InputBitStream, IntegerEncodedValue, IntegerEncoding, Pixel,
        compute_endpoints, decode_block_info, hash52, make_encoded_values, replicate,
        unquantize_texel_weight,
    };

    #[derive(Clone, Copy, Default)]
    struct Mode {
        width: u8,
        height: u8,
        weight_bits: u8, // Total for both planes. Zero: not covered here.
        count: u8,       // Weights in both planes
        max_weight: u8,
        dual: bool,
    }

    fn make_modes() -> [Mode; 2048] {
        let mut modes = [Mode::default(); 2048];
        for (i, mode) in modes.iter_mut().enumerate() {
            let mut block = [0u8; 16];
            block[0] = i as u8;
            block[1] = (i >> 8) as u8;
            let mut strm = InputBitStream::new(&block, 0);
            let params = decode_block_info(&mut strm);
            if params.error
                || params.void_extent_ldr
                || params.void_extent_hdr
                || params.get_num_weight_values() > 64
            {
                continue;
            }
            let bits = params.get_packed_bit_size();
            if bits < 24 || bits > 96 {
                continue;
            }
            *mode = Mode {
                width: params.width as u8,
                height: params.height as u8,
                weight_bits: bits as u8,
                count: params.get_num_weight_values() as u8,
                max_weight: params.max_weight as u8,
                dual: params.dual_plane,
            };
        }
        modes
    }
    static MODES: LazyLock<[Mode; 2048]> = LazyLock::new(make_modes);

    /// Five trits (two bits each) for every 8-bit group, ASTC C.2.12.
    const fn make_trits() -> [u16; 256] {
        let mut table = [0u16; 256];
        let mut t_bits = 0u32;
        while t_bits < 256 {
            let mut t = [0u32; 5];
            let c;
            if ((t_bits >> 2) & 7) == 7 {
                c = ((t_bits >> 5) << 2) | (t_bits & 3);
                t[4] = 2;
                t[3] = 2;
            } else {
                c = t_bits & 0x1F;
                if ((t_bits >> 5) & 3) == 3 {
                    t[4] = 2;
                    t[3] = t_bits >> 7;
                } else {
                    t[4] = t_bits >> 7;
                    t[3] = (t_bits >> 5) & 3;
                }
            }
            let c0 = c & 1;
            let c1 = (c >> 1) & 1;
            let c2 = (c >> 2) & 1;
            let c3 = (c >> 3) & 1;
            if (c & 3) == 3 {
                t[2] = 2;
                t[1] = (c >> 4) & 1;
                t[0] = (c3 << 1) | (c2 & !c3);
            } else if ((c >> 2) & 3) == 3 {
                t[2] = 2;
                t[1] = 2;
                t[0] = c & 3;
            } else {
                t[2] = (c >> 4) & 1;
                t[1] = (c >> 2) & 3;
                t[0] = (c1 << 1) | (c0 & !c1);
            }
            table[t_bits as usize] =
                (t[0] | (t[1] << 2) | (t[2] << 4) | (t[3] << 6) | (t[4] << 8)) as u16;
            t_bits += 1;
        }
        table
    }
    static TRITS: [u16; 256] = make_trits();

    /// Three quints (three bits each) for every 7-bit group.
    const fn make_quints() -> [u16; 128] {
        let mut table = [0u16; 128];
        let mut q_bits = 0u32;
        while q_bits < 128 {
            let mut q = [0u32; 3];
            let q0 = q_bits & 1;
            let q3 = (q_bits >> 3) & 1;
            let q4 = (q_bits >> 4) & 1;
            if ((q_bits >> 1) & 3) == 3 && ((q_bits >> 5) & 3) == 0 {
                q[0] = 4;
                q[1] = 4;
                q[2] = (q0 << 2) | ((q4 & !q0) << 1) | (q3 & !q0);
            } else {
                let c;
                if ((q_bits >> 1) & 3) == 3 {
                    q[2] = 4;
                    c = (((q_bits >> 3) & 3) << 3) | ((!(q_bits >> 5) & 3) << 1) | q0;
                } else {
                    q[2] = (q_bits >> 5) & 3;
                    c = q_bits & 0x1F;
                }
                if (c & 7) == 5 {
                    q[1] = 4;
                    q[0] = (c >> 3) & 3;
                } else {
                    q[1] = (c >> 3) & 3;
                    q[0] = c & 7;
                }
            }
            table[q_bits as usize] = (q[0] | (q[1] << 3) | (q[2] << 6)) as u16;
            q_bits += 1;
        }
        table
    }
    static QUINTS: [u16; 128] = make_quints();

    const fn encoding_id(encoding: IntegerEncoding, bits: u32) -> usize {
        encoding as usize * 9 + bits as usize
    }

    /// `static_cast<IntegerEncoding>`
    const fn integer_encoding(value: usize) -> IntegerEncoding {
        match value {
            0 => IntegerEncoding::JustBits,
            1 => IntegerEncoding::Quint,
            _ => IntegerEncoding::Trit,
        }
    }

    /// Encoding of the endpoint values, by value count and available bits. Zero: none fits.
    const MAX_COLOR_VALUES: usize = 18;
    const fn make_color_encodings() -> [[u8; 112]; MAX_COLOR_VALUES + 1] {
        let encodings = make_encoded_values();
        let mut table = [[0u8; 112]; MAX_COLOR_VALUES + 1];
        let mut range = 1;
        while range < 256 {
            let val = encodings[range];
            if range > 1 && val.matches_encoding(&encodings[range - 1]) {
                range += 1;
                continue;
            }
            let mut n = 1;
            while n <= MAX_COLOR_VALUES {
                let mut bits = val.get_bit_length(n as u32) as usize;
                while bits < 112 {
                    table[n][bits] = encoding_id(val.encoding, val.num_bits) as u8;
                    bits += 1;
                }
                n += 1;
            }
            range += 1;
        }
        table
    }
    static COLOR_ENCODINGS: [[u8; 112]; MAX_COLOR_VALUES + 1] = make_color_encodings();

    /// Unquantized endpoint for each encoding, indexed by (trit or quint << bits) | bits, C.2.13.
    const fn make_color_values() -> [[u8; 256]; 27] {
        const fn trit_b(n: u32, v: u32) -> u32 {
            match n {
                2 => (v << 8) | (v << 4) | (v << 2) | (v << 1),
                3 => (v << 7) | (v << 2) | v,
                4 => (v << 6) | v,
                5 => (v << 5) | (v >> 2),
                6 => (v << 4) | (v >> 4),
                _ => 0,
            }
        }
        const fn quint_b(n: u32, v: u32) -> u32 {
            match n {
                2 => (v << 8) | (v << 3) | (v << 2),
                3 => (v << 7) | (v << 1) | (v >> 1),
                4 => (v << 6) | (v >> 1),
                5 => (v << 5) | (v >> 3),
                _ => 0,
            }
        }
        const TRIT_C: [u32; 7] = [0, 204, 93, 44, 22, 11, 5];
        const QUINT_C: [u32; 6] = [0, 113, 54, 26, 13, 6];
        let mut table = [[0u8; 256]; 27];
        let mut bits = 1u32;
        while bits <= 8 {
            let mut m = 0u32;
            while m < (1 << bits) {
                table[encoding_id(IntegerEncoding::JustBits, bits)][m as usize] =
                    replicate(m, bits, 8) as u8;
                let a = if (m & 1) != 0 { 0x1FF } else { 0 };
                let x = m >> 1;
                if bits <= 6 {
                    let mut d = 0;
                    while d < 3 {
                        let t = (d * TRIT_C[bits as usize] + trit_b(bits, x)) ^ a;
                        table[encoding_id(IntegerEncoding::Trit, bits)]
                            [((d << bits) | m) as usize] = ((a & 0x80) | (t >> 2)) as u8;
                        d += 1;
                    }
                }
                if bits <= 5 {
                    let mut d = 0;
                    while d < 5 {
                        let t = (d * QUINT_C[bits as usize] + quint_b(bits, x)) ^ a;
                        table[encoding_id(IntegerEncoding::Quint, bits)]
                            [((d << bits) | m) as usize] = ((a & 0x80) | (t >> 2)) as u8;
                        d += 1;
                    }
                }
                m += 1;
            }
            bits += 1;
        }
        table
    }
    static COLOR_VALUES: [[u8; 256]; 27] = make_color_values();

    /// Weights 0-64 by maximum weight, same index.
    const fn make_weight_values() -> [[u8; 32]; 32] {
        const MAXIMA: [usize; 12] = [1, 2, 3, 4, 5, 7, 9, 11, 15, 19, 23, 31];
        let encodings = make_encoded_values();
        let mut table = [[0u8; 32]; 32];
        let mut k = 0;
        while k < MAXIMA.len() {
            let max = MAXIMA[k];
            let mut val: IntegerEncodedValue = encodings[max];
            let mut i = 0u32;
            while i as usize <= max {
                val.bit_value = i & ((1 << val.num_bits) - 1);
                val.value = i >> val.num_bits;
                table[max][i as usize] = unquantize_texel_weight(&val) as u8;
                i += 1;
            }
            k += 1;
        }
        table
    }
    static WEIGHT_VALUES: [[u8; 32]; 32] = make_weight_values();

    /// Weight grid position for each texel of an axis, C.2.18: whole part and sixteenths.
    #[derive(Clone, Copy)]
    struct Axis {
        index: [u8; 16],
        fraction: [u8; 16],
    }
    const SIZES: [usize; 6] = [4, 5, 6, 8, 10, 12];
    const fn make_axes() -> [[Axis; 13]; 13] {
        let mut table = [[Axis { index: [0; 16], fraction: [0; 16] }; 13]; 13];
        let mut k = 0;
        while k < SIZES.len() {
            let size = SIZES[k];
            let d = (1024 + size / 2) / (size - 1);
            let mut grid = 2;
            while grid <= size {
                let mut i = 0;
                while i < size {
                    let g = (d * i * (grid - 1) + 32) >> 6;
                    table[size][grid].index[i] = (g >> 4) as u8;
                    table[size][grid].fraction[i] = (g & 0xF) as u8;
                    i += 1;
                }
                grid += 1;
            }
            k += 1;
        }
        table
    }
    static AXES: [[Axis; 13]; 13] = make_axes();
    // A grid as large as the block holds each texel's own weight.
    const _: () = {
        let axes = make_axes();
        let mut k = 0;
        while k < SIZES.len() {
            let size = SIZES[k];
            let mut i = 0;
            while i < size {
                assert!(axes[size][size].index[i] as usize == i);
                assert!(axes[size][size].fraction[i] == 0);
                i += 1;
            }
            k += 1;
        }
    };

    #[derive(Clone, Copy)]
    struct Bits128 {
        lo: u64,
        hi: u64,
    }

    impl Bits128 {
        const fn new(bytes: [u8; 16]) -> Self {
            let value = u128::from_le_bytes(bytes);
            Self { lo: value as u64, hi: (value >> 64) as u64 }
        }
        /// 1 to 63 bits
        const fn take(&mut self, n: u32) -> u64 {
            let value = self.lo & ((1u64 << n) - 1);
            self.skip(n);
            value
        }
        const fn skip(&mut self, n: u32) {
            self.lo = (self.lo >> n) | (self.hi << (64 - n));
            self.hi >>= n;
        }
        const fn keep(&mut self, n: u32) {
            if n < 64 {
                self.lo &= (1u64 << n) - 1;
                self.hi = 0;
            } else if n < 128 {
                self.hi &= (1u64 << (n - 64)) - 1;
            }
        }
    }

    /// Reads whole groups, so out needs room for four values past count.
    fn decode_values(
        mut bits: Bits128,
        encoding: IntegerEncoding,
        num_bits: u32,
        count: usize,
        values: &[u8],
        out: &mut [u8],
    ) {
        let mask = (1u64 << num_bits) - 1;
        let n = num_bits;
        match encoding {
            IntegerEncoding::JustBits => {
                for value in &mut out[..count] {
                    *value = values[bits.take(num_bits) as usize];
                }
            }
            IntegerEncoding::Trit => {
                for i in (0..count).step_by(5) {
                    let v = bits.take(num_bits * 5 + 8);
                    let t_bits = ((v >> n) & 3)
                        | (((v >> (2 * n + 2)) & 3) << 2)
                        | (((v >> (3 * n + 4)) & 1) << 4)
                        | (((v >> (4 * n + 5)) & 3) << 5)
                        | (((v >> (5 * n + 7)) & 1) << 7);
                    let t = u64::from(TRITS[t_bits as usize]);
                    let out = &mut out[i..i + 5];
                    out[0] = values[(((t & 3) << n) | (v & mask)) as usize];
                    out[1] = values[((((t >> 2) & 3) << n) | ((v >> (n + 2)) & mask)) as usize];
                    out[2] = values[((((t >> 4) & 3) << n) | ((v >> (2 * n + 4)) & mask)) as usize];
                    out[3] = values[((((t >> 6) & 3) << n) | ((v >> (3 * n + 5)) & mask)) as usize];
                    out[4] = values[(((t >> 8) << n) | ((v >> (4 * n + 7)) & mask)) as usize];
                }
            }
            IntegerEncoding::Quint => {
                for i in (0..count).step_by(3) {
                    let v = bits.take(num_bits * 3 + 7);
                    let q_bits = ((v >> n) & 7)
                        | (((v >> (2 * n + 3)) & 3) << 3)
                        | (((v >> (3 * n + 5)) & 3) << 5);
                    let q = u64::from(QUINTS[q_bits as usize]);
                    let out = &mut out[i..i + 3];
                    out[0] = values[(((q & 7) << n) | (v & mask)) as usize];
                    out[1] = values[((((q >> 3) & 7) << n) | ((v >> (n + 3)) & mask)) as usize];
                    out[2] = values[(((q >> 6) << n) | ((v >> (2 * n + 5)) & mask)) as usize];
                }
            }
        }
    }

    /// `_mm_loadu_si128` of the first 16 bytes.
    #[target_feature(enable = "sse4.1")]
    fn load(bytes: &[u8]) -> __m128i {
        let bytes = &bytes[..16];
        // SAFETY: `bytes` has 16 bytes.
        unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
    }

    /// `_mm_storeu_si128` to the first 16 bytes.
    #[target_feature(enable = "sse4.1")]
    fn store(bytes: &mut [u8], v: __m128i) {
        let bytes = &mut bytes[..16];
        // SAFETY: `bytes` has 16 bytes.
        unsafe { _mm_storeu_si128(bytes.as_mut_ptr().cast(), v) };
    }

    #[target_feature(enable = "sse4.1")]
    fn reverse_bits(mut v: __m128i) -> __m128i {
        let nibble = _mm_set1_epi8(0xF);
        let low = _mm_setr_epi8(0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15);
        let high = _mm_slli_epi16::<4>(low);
        v = _mm_shuffle_epi8(
            v,
            _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
        );
        _mm_or_si128(
            _mm_shuffle_epi8(high, _mm_and_si128(v, nibble)),
            _mm_shuffle_epi8(low, _mm_and_si128(_mm_srli_epi16::<4>(v), nibble)),
        )
    }

    /// Bilinear weight infill, C.2.18. Rows are written 16 bytes at a time.
    #[target_feature(enable = "sse4.1")]
    fn infill(
        grid: &[u8],
        grid_width: usize,
        grid_height: usize,
        bw: usize,
        bh: usize,
        out: &mut [u8],
    ) {
        let xs = &AXES[bw][grid_width];
        let ys = &AXES[bh][grid_height];
        let left = load(&xs.index);
        let right = _mm_add_epi8(left, _mm_set1_epi8(1));
        let fs = load(&xs.fraction);
        let round = _mm_set1_epi16(8);
        for t in 0..bh {
            let row = &grid[usize::from(ys.index[t]) * grid_width..];
            let g0 = load(row);
            let g1 = load(&row[grid_width..]);
            let ft = _mm_set1_epi8(ys.fraction[t] as i8);
            // w11 = (fs * ft + 8) >> 4 is at most 14; the four weights add up to 16.
            let zero = _mm_setzero_si128();
            let product = |f: __m128i| {
                _mm_srli_epi16::<4>(_mm_add_epi16(
                    _mm_maddubs_epi16(f, _mm_unpacklo_epi8(ft, zero)),
                    round,
                ))
            };
            let w11 = _mm_packus_epi16(
                product(_mm_unpacklo_epi8(fs, zero)),
                product(_mm_unpackhi_epi8(fs, zero)),
            );
            let w10 = _mm_sub_epi8(ft, w11);
            let w01 = _mm_sub_epi8(fs, w11);
            let w00 = _mm_sub_epi8(_mm_sub_epi8(_mm_set1_epi8(16), fs), w10);
            let p00 = _mm_shuffle_epi8(g0, left);
            let p01 = _mm_shuffle_epi8(g0, right);
            let p10 = _mm_shuffle_epi8(g1, left);
            let p11 = _mm_shuffle_epi8(g1, right);
            let lo = _mm_add_epi16(
                _mm_maddubs_epi16(_mm_unpacklo_epi8(p00, p01), _mm_unpacklo_epi8(w00, w01)),
                _mm_maddubs_epi16(_mm_unpacklo_epi8(p10, p11), _mm_unpacklo_epi8(w10, w11)),
            );
            let hi = _mm_add_epi16(
                _mm_maddubs_epi16(_mm_unpackhi_epi8(p00, p01), _mm_unpackhi_epi8(w00, w01)),
                _mm_maddubs_epi16(_mm_unpackhi_epi8(p10, p11), _mm_unpackhi_epi8(w10, w11)),
            );
            store(
                &mut out[t * bw..],
                _mm_packus_epi16(
                    _mm_srli_epi16::<4>(_mm_add_epi16(lo, round)),
                    _mm_srli_epi16::<4>(_mm_add_epi16(hi, round)),
                ),
            );
        }
    }

    /// SelectPartition for a whole block. Only the low six bits of each sum matter.
    #[target_feature(enable = "sse4.1")]
    fn partitions(seed: u32, count: u32, bw: usize, bh: usize, out: &mut [u8]) {
        let scale = if bw * bh < 32 { 2 } else { 1 };
        let rnum = hash52(seed + (count - 1) * 1024);
        let square = |shift: usize| {
            let v = (rnum >> shift) & 0xF;
            v * v
        };
        let mut sh1 = if (seed & 2) != 0 { 4 } else { 5 };
        let mut sh2 = if count == 3 { 6 } else { 5 };
        if (seed & 1) == 0 {
            std::mem::swap(&mut sh1, &mut sh2);
        }
        let x0 = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
        let x1 = _mm_setr_epi16(8, 9, 10, 11, 12, 13, 14, 15);
        let low = _mm_set1_epi16(0xFF);
        let six = _mm_set1_epi8(0x3F);
        let mut sums = [_mm_setzero_si128(); 4];
        let mut steps = [_mm_setzero_si128(); 4];
        for i in 0..4 {
            let dx = _mm_set1_epi16(((square(i * 8) >> sh1) * scale) as i16);
            let dy = (square(i * 8 + 4) >> sh2) * scale;
            let x = _mm_packus_epi16(
                _mm_and_si128(_mm_mullo_epi16(x0, dx), low),
                _mm_and_si128(_mm_mullo_epi16(x1, dx), low),
            );
            // Offsets are rnum >> 14, 10, 6 and 2.
            sums[i] = _mm_add_epi8(x, _mm_set1_epi8((rnum >> (14 - 4 * i)) as i8));
            steps[i] = _mm_set1_epi8(dy as i8);
        }
        let use2 = _mm_set1_epi8(if count >= 3 { 0x3F } else { 0 });
        let use3 = _mm_set1_epi8(if count >= 4 { 0x3F } else { 0 });
        for y in 0..bh {
            let a = _mm_and_si128(sums[0], six);
            let b = _mm_and_si128(sums[1], six);
            let c = _mm_and_si128(sums[2], use2);
            let d = _mm_and_si128(sums[3], use3);
            let cd = _mm_max_epu8(c, d);
            let bcd = _mm_max_epu8(b, cd);
            let not0 = _mm_cmpgt_epi8(bcd, a);
            let not1 = _mm_cmpgt_epi8(cd, b);
            let not2 = _mm_cmpgt_epi8(d, c);
            // 0, 1, 2 or 3: each mask that holds after the previous ones adds one.
            let m1 = _mm_and_si128(not0, not1);
            let m2 = _mm_and_si128(m1, not2);
            let index =
                _mm_sub_epi8(_mm_setzero_si128(), _mm_add_epi8(not0, _mm_add_epi8(m1, m2)));
            store(&mut out[y * bw..], index);
            for i in 0..4 {
                sums[i] = _mm_add_epi8(sums[i], steps[i]);
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub fn decode(in_: &[u8; 16], bw: u32, bh: u32, out: &mut [u32; 12 * 12]) -> bool {
        let block = Bits128::new(*in_);
        let low = block.lo as u32;
        let mode = MODES[(low & 0x7FF) as usize];
        if mode.weight_bits == 0 || u32::from(mode.width) > bw || u32::from(mode.height) > bh {
            return false;
        }
        let (bw, bh) = (bw as usize, bh as usize);
        let weight_bits = u32::from(mode.weight_bits);
        let parts = ((low >> 11) & 3) + 1;
        if parts == 4 && mode.dual {
            return false;
        }

        // Endpoint modes. Bits between the endpoint values and the weights hold the plane
        // selector, then the rest of the endpoint modes.
        const HDR_MODES: u32 =
            (1 << 2) | (1 << 3) | (1 << 7) | (1 << 11) | (1 << 14) | (1 << 15);
        let mut endpoint_modes = [0u32; 4];
        let mut start = 17u32;
        let mut count = 0u32;
        let mut color_bits = 128 - weight_bits as i32 - if mode.dual { 2 } else { 0 };
        if parts == 1 {
            let cem = (low >> 13) & 0xF;
            endpoint_modes[0] = cem;
            if ((HDR_MODES >> cem) & 1) != 0 {
                return false;
            }
            count = ((cem >> 2) + 1) * 2;
        } else {
            start = 29;
            let base_cem = (low >> 23) & 0x3F;
            let base = base_cem & 3;
            let mut cem = base_cem >> 2;
            if base != 0 {
                let extra_bits = parts * 3 - 4;
                let offset = 128 - weight_bits - extra_bits;
                color_bits -= extra_bits as i32;
                let mut tail = block;
                if offset >= 64 {
                    tail = Bits128 { lo: block.hi, hi: 0 };
                }
                if (offset & 63) != 0 {
                    tail.skip(offset & 63);
                }
                cem |= ((tail.lo & ((1 << extra_bits) - 1)) as u32) << 4;
            }
            for i in 0..parts {
                let m = if base == 0 {
                    cem
                } else {
                    ((base - 1 + ((cem >> i) & 1)) << 2) | ((cem >> (parts + 2 * i)) & 3)
                };
                endpoint_modes[i as usize] = m;
                if ((HDR_MODES >> m) & 1) != 0 {
                    return false;
                }
                count += ((m >> 2) + 1) * 2;
            }
        }
        color_bits -= start as i32;
        if count as usize > MAX_COLOR_VALUES || color_bits < ((13 * count + 4) / 5) as i32 {
            return false;
        }

        let mut colors = [0u8; MAX_COLOR_VALUES + 4];
        {
            let mut bits = block;
            bits.skip(start);
            bits.keep(color_bits as u32);
            let id = usize::from(COLOR_ENCODINGS[count as usize][color_bits as usize]);
            decode_values(
                bits,
                integer_encoding(id / 9),
                (id % 9) as u32,
                count as usize,
                &COLOR_VALUES[id],
                &mut colors,
            );
        }
        // R0 R1 G0 G1 B0 B1 A0 A1
        let mut endpoints = [[0u8; 8]; 4];
        let mut wide = [0u32; 8];
        let mut next = &colors[..];
        for i in 0..parts as usize {
            let n = (((endpoint_modes[i] >> 2) + 1) * 2) as usize;
            for j in 0..n {
                wide[j] = u32::from(next[j]);
            }
            next = &next[n..];
            let mut values = &wide[..];
            let mut e0 = Pixel::default();
            let mut e1 = Pixel::default();
            compute_endpoints(&mut e0, &mut e1, &mut values, endpoint_modes[i]);
            for c in 0..4 {
                // Pixel keeps A, R, G, B.
                endpoints[i][c * 2] = e0.component((c + 1) & 3) as u8;
                endpoints[i][c * 2 + 1] = e1.component((c + 1) & 3) as u8;
            }
        }

        // Weights are stored from the top bit down. Both stores below may run past a row or grid.
        // Zero the unused lanes when the last group has fewer than four texels.
        let mut weights = [[0u8; 144 + 16]; 2];
        {
            let mut reversed = [0u8; 16];
            store(&mut reversed, reverse_bits(load(in_)));
            let mut bits = Bits128::new(reversed);
            bits.keep(weight_bits);
            let encoding = ASTC_ENCODINGS_VALUES[usize::from(mode.max_weight)];
            let full = usize::from(mode.width) == bw && usize::from(mode.height) == bh;
            // Infill reads up to one row and 16 bytes past the last row, with zero weight.
            let mut grid = [[0u8; 64 + 32]; 2];
            let first: &mut [u8] =
                if full && !mode.dual { &mut weights[0] } else { &mut grid[0] };
            let count = usize::from(mode.count);
            decode_values(
                bits,
                encoding.encoding,
                encoding.num_bits,
                count,
                &WEIGHT_VALUES[usize::from(mode.max_weight)],
                first,
            );
            if mode.dual {
                let even = _mm_set1_epi16(0xFF);
                for i in (0..count).step_by(32) {
                    let a = load(&grid[0][i..]);
                    let b = load(&grid[0][i + 16..]);
                    store(
                        &mut grid[0][i / 2..],
                        _mm_packus_epi16(_mm_and_si128(a, even), _mm_and_si128(b, even)),
                    );
                    store(
                        &mut grid[1][i / 2..],
                        _mm_packus_epi16(_mm_srli_epi16::<8>(a), _mm_srli_epi16::<8>(b)),
                    );
                }
            }
            let planes = if mode.dual { 2 } else { 1 };
            for plane in 0..planes {
                if !full {
                    infill(
                        &grid[plane],
                        usize::from(mode.width),
                        usize::from(mode.height),
                        bw,
                        bh,
                        &mut weights[plane],
                    );
                } else if mode.dual {
                    weights[plane][..32].copy_from_slice(&grid[plane][..32]);
                }
            }
        }

        let mut partition = [0u8; 144 + 16];
        if parts > 1 {
            partitions((low >> 13) & 0x3FF, parts, bw, bh, &mut partition);
        }
        let mut second_plane = _mm_setzero_si128();
        if mode.dual {
            let offset = start as usize + color_bits as usize;
            let channel = ((u32::from(in_[offset / 8]) | (u32::from(in_[offset / 8 + 1]) << 8))
                >> (offset % 8))
                & 3;
            second_plane = _mm_set1_epi64x((0xFFFFu64 << (channel * 16)) as i64);
        }

        // With 8-bit endpoints and S = e0 * (64 - w) + e1 * w, DecompressBlock's 16-bit
        // interpolation and rounding equal (S + 32 - (S >> 13)) >> 6 for every S up to 255 * 64.
        let texels = bw * bh;
        let sixty_four = _mm_set1_epi8(64);
        let interpolate = |ends: __m128i, w: __m128i| {
            let s = _mm_maddubs_epi16(ends, w);
            _mm_srli_epi16::<6>(_mm_add_epi16(
                _mm_sub_epi16(s, _mm_srli_epi16::<13>(s)),
                _mm_set1_epi16(32),
            ))
        };
        let pair0 = _mm_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3);
        let pair1 = _mm_add_epi8(pair0, _mm_set1_epi8(4));
        let load_ends = |index: usize| _mm_cvtsi64_si128(i64::from_le_bytes(endpoints[index]));
        let mut ends0 = load_ends(0);
        ends0 = _mm_unpacklo_epi64(ends0, ends0);
        let mut ends1 = ends0;
        let weight_pairs = |w: &[u8]| {
            let v = _mm_cvtsi32_si128(i32::from_le_bytes([w[0], w[1], w[2], w[3]]));
            _mm_unpacklo_epi8(_mm_sub_epi8(sixty_four, v), v)
        };
        for i in (0..texels).step_by(4) {
            let w = weight_pairs(&weights[0][i..i + 4]);
            let mut w0 = _mm_shuffle_epi8(w, pair0);
            let mut w1 = _mm_shuffle_epi8(w, pair1);
            if mode.dual {
                let v = weight_pairs(&weights[1][i..i + 4]);
                w0 = _mm_blendv_epi8(w0, _mm_shuffle_epi8(v, pair0), second_plane);
                w1 = _mm_blendv_epi8(w1, _mm_shuffle_epi8(v, pair1), second_plane);
            }
            if parts > 1 {
                let load = |a: usize, b: usize| {
                    _mm_unpacklo_epi64(
                        load_ends(usize::from(partition[a])),
                        load_ends(usize::from(partition[b])),
                    )
                };
                // The last group of a 5-wide block may run past it: rows leave valid indices there.
                ends0 = load(i, i + 1);
                ends1 = load(i + 2, i + 3);
            }
            let packed = _mm_packus_epi16(interpolate(ends0, w0), interpolate(ends1, w1));
            let out = &mut out[i..i + 4];
            // SAFETY: `out` has 16 bytes.
            unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), packed) };
        }
        true
    }
}

/// Void extent blocks hold one color. The reserved and HDR forms decode to zero, as in FillError.
fn solid_block(in_: &[u8; 16]) -> Option<u32> {
    let mode = u32::from(in_[0]) | u32::from(in_[1]) << 8;
    if (mode & 0x1FF) != 0x1FC {
        return None;
    }
    let ldr = (mode & 0xE00) == 0xC00;
    Some(if ldr { u32::from_le_bytes([in_[9], in_[11], in_[13], in_[15]]) } else { 0 })
}

/// The same bytes as DecompressBlock.
fn decompress_block_fast(in_: &[u8; 16], bw: u32, bh: u32, out: &mut [u32; 12 * 12]) {
    if let Some(color) = solid_block(in_) {
        out[..bw as usize * bh as usize].fill(color);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("sse4.1") {
        // SAFETY: the CPU has SSE4.1.
        if unsafe { fast_ldr::decode(in_, bw, bh, out) } {
            return;
        }
    }
    decompress_block(in_, bw, bh, out);
}

pub fn decompress(
    data: &[u8],
    width: u32,
    height: u32,
    depth: u32,
    block_width: u32,
    block_height: u32,
    output: &mut [u8],
) {
    let rows = divide_up(height, block_height) as usize;
    let cols = divide_up(width, block_width) as usize;
    let row_size = width as usize * 4;
    let plane_size = row_size * height as usize;
    if plane_size == 0 || depth == 0 {
        return;
    }
    // A short span ends here and not on a worker.
    let data = &data[..rows * cols * depth as usize * 16];
    let output = &mut output[..plane_size * depth as usize];

    let workers = get_thread_workers();

    for (z, plane) in output.chunks_exact_mut(plane_size).enumerate() {
        // Also when queueing a row panics: the rows already queued use the caller's buffers.
        let _wait = WaitForRequests(workers);
        // Each part of `plane` is one row of blocks; the last can have fewer lines.
        for (y_index, out_rows) in plane.chunks_mut(row_size * block_height as usize).enumerate() {
            let decompress_stride = move || {
                for x_index in 0..cols {
                    let block_index = (z * rows * cols) + (y_index * cols) + x_index;
                    let x = x_index * block_width as usize;

                    let mut block = [0u8; 16];
                    block.copy_from_slice(&data[block_index * 16..][..16]);

                    // Blocks can be at most 12x12
                    let mut uncomp_data = [0u32; 12 * 12];
                    decompress_block_fast(&block, block_width, block_height, &mut uncomp_data);

                    let decomp_width = (block_width as usize).min(width as usize - x);
                    // chunks_mut has min(block_height, height - y) lines here.
                    for (h, line) in out_rows.chunks_exact_mut(row_size).enumerate() {
                        let texels = &uncomp_data[h * block_width as usize..][..decomp_width];
                        for (out, texel) in
                            line[x * 4..][..decomp_width * 4].chunks_exact_mut(4).zip(texels)
                        {
                            out.copy_from_slice(&texel.to_le_bytes());
                        }
                    }
                }
            };
            // SAFETY: `_wait` waits for the rows while `data` and `output` are borrowed here.
            unsafe { queue_borrowed(workers, decompress_stride) };
        }
    }
}

/// What IsOpaque needs from a block's 11 mode bits, which are all DecodeBlockInfo reads (a void
/// extent block also needs bits 10 and 11 set, checked per block).
#[derive(Clone, Copy, Default)]
struct BlockModeInfo {
    error: bool,
    void_extent: bool,
    void_extent_hdr: bool,
    dual_plane: bool,
    weight_bits: u16,
}

fn make_block_mode_infos() -> [BlockModeInfo; 2048] {
    let mut infos = [BlockModeInfo::default(); 2048];
    for (mode, info) in infos.iter_mut().enumerate() {
        // Bit 11 set, so a void extent mode decodes without its reserved-bit error.
        let mut block = [0u8; 16];
        block[0] = mode as u8;
        block[1] = ((mode >> 8) | 0x8) as u8;
        let mut strm = InputBitStream::new(&block, 0);
        let params = decode_block_info(&mut strm);
        info.void_extent = params.void_extent_ldr || params.void_extent_hdr;
        info.void_extent_hdr = params.void_extent_hdr;
        info.error = params.error && !info.void_extent;
        info.dual_plane = params.dual_plane;
        info.weight_bits = if info.error || info.void_extent {
            0
        } else {
            params.get_packed_bit_size() as u16
        };
    }
    infos
}

fn is_opaque_range(
    data: &[u8],
    mode_infos: &[BlockModeInfo; 2048],
    stop: Option<&AtomicBool>,
) -> bool {
    // Endpoint modes with an alpha channel: LDR luminance+alpha (4, 5), RGB scale + two alpha
    // (10), LDR RGBA (12, 13) and HDR RGBA (14, 15).
    const ALPHA_MODES: u32 =
        (1 << 4) | (1 << 5) | (1 << 10) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 15);
    for (index, block) in data.chunks_exact(16).enumerate() {
        let offset = index * 16;
        if let Some(stop) = stop
            && (offset & 1023) == 0
            && stop.load(Ordering::Relaxed)
        {
            return false;
        }
        let low = u32::from_le_bytes([block[0], block[1], block[2], block[3]]);
        let info = &mode_infos[(low & 0x7FF) as usize];
        if info.error {
            continue; // decodes to the opaque error colour
        }
        if info.void_extent {
            if (low & 0xC00) != 0xC00 {
                continue; // reserved bits clear: the error colour too
            }
            // One RGBA16 colour in bits 64-127: UNORM16, or FP16 for HDR.
            let alpha = u32::from(block[14]) | (u32::from(block[15]) << 8);
            if alpha != (if info.void_extent_hdr { 0x3C00 } else { 0xFFFF }) {
                return false;
            }
            continue;
        }
        let partitions = ((low >> 11) & 3) + 1;
        if partitions == 4 && info.dual_plane {
            continue;
        }
        if partitions == 1 {
            if ((ALPHA_MODES >> ((low >> 13) & 0xF)) & 1) != 0 {
                return false;
            }
            continue;
        }
        // Bits 13-22 are the partition index.
        let base_cem = (low >> 23) & 0x3F;
        let base_mode = base_cem & 3;
        if base_mode == 0 {
            if ((ALPHA_MODES >> (base_cem >> 2)) & 1) != 0 {
                return false;
            }
            continue;
        }
        // The rest of the per-partition modes sit just below the weights (DecompressBlock).
        let weight_bits = u32::from(info.weight_bits);
        if weight_bits < 24 || weight_bits > 96 {
            continue;
        }
        let extra_bits = match partitions {
            2 => 2,
            3 => 5,
            _ => 8,
        };
        let extra_offset = 128 - weight_bits - extra_bits;
        let mut extra = 0;
        for bit in 0..extra_bits {
            let position = extra_offset + bit;
            extra |= u32::from((block[(position / 8) as usize] >> (position % 8)) & 1) << bit;
        }
        let mut cem = ((extra << 6) | base_cem) >> 2;
        let classes = cem;
        cem >>= partitions;
        for i in 0..partitions {
            let class = if ((classes >> i) & 1) != 0 { 0 } else { 1 };
            let mode = ((base_mode - class) << 2) | ((cem >> (2 * i)) & 3);
            if ((ALPHA_MODES >> mode) & 1) != 0 {
                return false;
            }
        }
    }
    true
}

/// True if no 16-byte block across all 16-byte-aligned `spans` decodes to alpha below 1.
pub fn is_opaque_spans(spans: &[&[u8]]) -> bool {
    // Decoding each block's mode bit by bit took ~12% of title 1's long frames, where every
    // new ASTC texture is scanned (its title screen streams them in by the thousand).
    static MODE_INFOS: LazyLock<[BlockModeInfo; 2048]> = LazyLock::new(make_block_mode_infos);
    let mode_infos: &[BlockModeInfo; 2048] = &MODE_INFOS;
    const PARALLEL_MIN_BYTES: usize = 128 * 1024;
    const CHUNK_BYTES: usize = 64 * 1024;

    let mut total_bytes = 0;
    for s in spans {
        total_bytes += s.len() & !15;
    }
    if total_bytes < 16 {
        return true;
    }
    if total_bytes < PARALLEL_MIN_BYTES {
        for s in spans {
            if !is_opaque_range(s, mode_infos, None) {
                return false;
            }
        }
        return true;
    }

    // Quick probe before waking worker threads or faulting every page of a large image:
    // check the first up to 16 blocks plus 7 evenly-spaced blocks across the mapped spans.
    // Non-opaque textures (BC3) bail out in microseconds instead of scanning tens of MiB.
    for s in spans {
        let aligned = s.len() & !15;
        if aligned != 0 {
            if !is_opaque_range(&s[..aligned.min(256)], mode_infos, None) {
                return false;
            }
            break;
        }
    }
    let total_blocks = total_bytes / 16;
    const NUM_PROBES: usize = 8;
    for probe in 1..NUM_PROBES {
        let target_byte = ((probe * total_blocks) / NUM_PROBES) * 16;
        let mut acc = 0;
        for s in spans {
            let aligned = s.len() & !15;
            if target_byte < acc + aligned {
                let off = target_byte - acc;
                if !is_opaque_range(&s[off..off + 16], mode_infos, None) {
                    return false;
                }
                break;
            }
            acc += aligned;
        }
    }

    let mut chunks: Vec<&[u8]> = Vec::with_capacity(total_bytes / CHUNK_BYTES + spans.len() + 1);
    for s in spans {
        let aligned = s.len() & !15;
        for off in (0..aligned).step_by(CHUNK_BYTES) {
            chunks.push(&s[off..off + CHUNK_BYTES.min(aligned - off)]);
        }
    }
    if chunks.len() <= 1 {
        return chunks.is_empty() || is_opaque_range(chunks[0], mode_infos, None);
    }

    let next_chunk = AtomicUsize::new(0);
    let found_alpha = AtomicBool::new(false);
    let scan = || {
        loop {
            if found_alpha.load(Ordering::Relaxed) {
                return;
            }
            let idx = next_chunk.fetch_add(1, Ordering::Relaxed);
            if idx >= chunks.len() {
                return;
            }
            if !is_opaque_range(chunks[idx], mode_infos, Some(&found_alpha)) {
                found_alpha.store(true, Ordering::Relaxed);
                return;
            }
        }
    };
    run_with_helpers(|queued| queued + 1 < chunks.len(), &scan);
    !found_alpha.load(Ordering::Relaxed)
}

/// True if no 16-byte block in `data` decodes to alpha below 1.
pub fn is_opaque(data: &[u8]) -> bool {
    is_opaque_spans(&[data])
}
