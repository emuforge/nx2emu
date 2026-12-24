//! `externals/bc_decoder/bc_decoder` (.h and .cpp) of Lichii.
//!
//! SPDX-License-Identifier: MPL-2.0
//! Copyright © 2022 Skyline Team and Contributors (https://github.com/skyline-emu/)
//! Copyright 2019 The SwiftShader Authors. All Rights Reserved.
//!
//! This BCn Decoder is directly derivative of Swiftshader's BCn Decoder found at:
//! https://github.com/google/swiftshader/blob/d070309f7d154d6764cbd514b1a5c8bfcef61d06/src/Device/BC_Decoder.cpp

const BLOCK_WIDTH: usize = 4;
const BLOCK_HEIGHT: usize = 4;

fn read_u64(src: &[u8]) -> u64 {
    let mut bytes = [0; 8];
    bytes.copy_from_slice(&src[..8]);
    u64::from_le_bytes(bytes)
}

/// `BC_color::Color`
#[derive(Clone, Copy)]
struct Color565 {
    c: [i32; 4],
}

impl Color565 {
    const fn new() -> Self {
        Self { c: [0, 0, 0, 0xFF00_0000u32 as i32] }
    }
    const fn extract565(&mut self, c565: u32) {
        self.c[0] = (((c565 & 0x0000_001F) << 3) | ((c565 & 0x0000_001C) >> 2)) as i32;
        self.c[1] = (((c565 & 0x0000_07E0) >> 3) | ((c565 & 0x0000_0600) >> 9)) as i32;
        self.c[2] = (((c565 & 0x0000_F800) >> 8) | ((c565 & 0x0000_E000) >> 13)) as i32;
    }
    const fn pack8888(&self) -> u32 {
        let c = &self.c;
        (((c[0] & 0xFF) << 16) | ((c[1] & 0xFF) << 8) | (c[2] & 0xFF) | c[3]) as u32
    }
    const fn clear_alpha(&mut self) {
        self.c[3] = 0;
    }
    fn mul(self, factor: i32) -> Self {
        Self { c: self.c.map(|c| c * factor) }
    }
    fn div(self, factor: i32) -> Self {
        Self { c: self.c.map(|c| c / factor) }
    }
    fn shr(self, shift: i32) -> Self {
        Self { c: self.c.map(|c| c >> shift) }
    }
    fn add(self, obj: Self) -> Self {
        Self { c: std::array::from_fn(|i| self.c[i] + obj.c[i]) }
    }
}

/// `BC_color`
struct BcColor {
    c0: u16,
    c1: u16,
    idx: u32,
}

impl BcColor {
    fn new(src: &[u8]) -> Self {
        let data = read_u64(src);
        Self { c0: data as u16, c1: (data >> 16) as u16, idx: (data >> 32) as u32 }
    }

    fn decode(
        &self,
        dst: &mut [u8],
        x: usize,
        y: usize,
        dst_w: usize,
        dst_h: usize,
        dst_pitch: usize,
        dst_bpp: usize,
        has_alpha_channel: bool,
        has_separate_alpha: bool,
    ) {
        let mut c = [Color565::new(); 4];
        c[0].extract565(u32::from(self.c0));
        c[1].extract565(u32::from(self.c1));
        if has_separate_alpha || self.c0 > self.c1 {
            c[2] = c[0].mul(2).add(c[1]).div(3);
            c[3] = c[1].mul(2).add(c[0]).div(3);
        } else {
            c[2] = c[0].add(c[1]).shr(1);
            if has_alpha_channel {
                c[3].clear_alpha();
            }
        }

        let mut j = 0;
        while j < BLOCK_HEIGHT && (y + j) < dst_h {
            let mut dst_offset = j * dst_pitch;
            let mut idx_offset = j * BLOCK_HEIGHT;
            let mut i = 0;
            while i < BLOCK_WIDTH && (x + i) < dst_w {
                dst[dst_offset..dst_offset + 4]
                    .copy_from_slice(&c[self.get_idx(idx_offset)].pack8888().to_le_bytes());
                i += 1;
                idx_offset += 1;
                dst_offset += dst_bpp;
            }
            j += 1;
        }
    }

    const fn get_idx(&self, i: usize) -> usize {
        let offset = i << 1; // 2 bytes per index
        ((self.idx & (0x3 << offset)) >> offset) as usize
    }
}

/// `BC_channel`
struct BcChannel {
    data: u64,
}

impl BcChannel {
    fn new(src: &[u8]) -> Self {
        Self { data: read_u64(src) }
    }

    fn decode(
        &self,
        dst: &mut [u8],
        x: usize,
        y: usize,
        dst_w: usize,
        dst_h: usize,
        dst_pitch: usize,
        dst_bpp: usize,
        channel: usize,
        is_signed: bool,
    ) {
        let mut c = [0i32; 8];

        if is_signed {
            c[0] = i32::from((self.data & 0xFF) as u8 as i8);
            c[1] = i32::from(((self.data & 0xFF00) >> 8) as u8 as i8);
        } else {
            c[0] = i32::from((self.data & 0xFF) as u8);
            c[1] = i32::from(((self.data & 0xFF00) >> 8) as u8);
        }

        if c[0] > c[1] {
            for i in 2..8 {
                c[i] = ((8 - i as i32) * c[0] + (i as i32 - 1) * c[1]) / 7;
            }
        } else {
            for i in 2..6 {
                c[i] = ((6 - i as i32) * c[0] + (i as i32 - 1) * c[1]) / 5;
            }
            c[6] = if is_signed { -128 } else { 0 };
            c[7] = if is_signed { 127 } else { 255 };
        }

        let mut j = 0;
        while j < BLOCK_HEIGHT && (y + j) < dst_h {
            let mut i = 0;
            while i < BLOCK_WIDTH && (x + i) < dst_w {
                dst[channel + (i * dst_bpp) + (j * dst_pitch)] =
                    c[self.get_idx((j * BLOCK_HEIGHT) + i)] as u8;
                i += 1;
            }
            j += 1;
        }
    }

    const fn get_idx(&self, i: usize) -> usize {
        let offset = i * 3 + 16;
        ((self.data & (0x7u64 << offset)) >> offset) as usize
    }
}

/// `BC_alpha`
struct BcAlpha {
    data: u64,
}

impl BcAlpha {
    fn new(src: &[u8]) -> Self {
        Self { data: read_u64(src) }
    }

    fn decode(
        &self,
        dst: &mut [u8],
        x: usize,
        y: usize,
        dst_w: usize,
        dst_h: usize,
        dst_pitch: usize,
        dst_bpp: usize,
    ) {
        let mut row = 3; // Write only to alpha (channel 3)
        let mut j = 0;
        while j < BLOCK_HEIGHT && (y + j) < dst_h {
            let mut dst_row = row;
            let mut i = 0;
            while i < BLOCK_WIDTH && (x + i) < dst_w {
                dst[dst_row] = self.get_alpha(j * BLOCK_HEIGHT + i);
                i += 1;
                dst_row += dst_bpp;
            }
            j += 1;
            row += dst_pitch;
        }
    }

    const fn get_alpha(&self, i: usize) -> u8 {
        let offset = i << 2;
        let alpha = ((self.data & (0xFu64 << offset)) >> offset) as i32;
        (alpha | (alpha << 4)) as u8
    }
}

mod bc6h {
    use self::Channel::{B, G, R};
    use self::DataType::{EP0, EP1, EP2, EP3, End, Mode, Partition};
    use super::read_u64;

    const MAX_PARTITIONS: usize = 64;

    #[rustfmt::skip]
    static PARTITION_TABLE2: [[u8; 16]; MAX_PARTITIONS] = [
        [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1],
        [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1],
        [0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1],
        [0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0],
        [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1],
        [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0],
        [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0],
        [0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        [0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0],
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
        [0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0],
        [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0],
        [0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0],
        [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1],
        [0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1],
        [0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0],
        [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1],
        [0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1],
        [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0],
        [0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1],
        [0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0],
        [0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1],
        [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1],
        [0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1],
        [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],
        [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1],
    ];

    #[rustfmt::skip]
    static ANCHOR_TABLE2: [u8; MAX_PARTITIONS] = [
        0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
        0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
        0xf, 0x2, 0x8, 0x2, 0x2, 0x8, 0x8, 0xf,
        0x2, 0x8, 0x2, 0x2, 0x8, 0x8, 0x2, 0x2,
        0xf, 0xf, 0x6, 0x8, 0x2, 0x8, 0xf, 0xf,
        0x2, 0x8, 0x2, 0x2, 0x2, 0xf, 0xf, 0x6,
        0x6, 0x2, 0x6, 0x8, 0xf, 0xf, 0x2, 0x2,
        0xf, 0xf, 0xf, 0xf, 0xf, 0x2, 0x2, 0xf,
    ];

    /// 1.0f in half-precision floating point format
    const HALF_FLOAT1: u16 = 0x3C00;

    /// The channels r, g, b and a. Each assignment in C++ sets a to 1.0.
    #[derive(Clone, Copy)]
    struct Color {
        channel: [u16; 4],
    }
    const COLOR_SIZE: usize = 8;

    impl Color {
        const fn new() -> Self {
            Self { channel: [0, 0, 0, HALF_FLOAT1] }
        }
        fn write(&self, dst: &mut [u8], offset: usize) {
            for (i, channel) in self.channel.iter().enumerate() {
                dst[offset + i * 2..offset + i * 2 + 2].copy_from_slice(&channel.to_le_bytes());
            }
        }
    }

    const fn extend_sign(val: i32, size: usize) -> i32 {
        // Suppose we have a 2-bit integer being stored in 4 bit variable:
        //    x = 0b00AB
        //
        // In order to sign extend x, we need to turn the 0s into A's:
        //    x_extend = 0bAAAB
        //
        // We can do that by flipping A in x then subtracting 0b0010 from x.
        // Suppose A is 1:
        //    x       = 0b001B
        //    x_flip  = 0b000B
        //    x_minus = 0b111B
        // Since A is flipped to 0, subtracting the mask sets it and all the bits above it to 1.
        // And if A is 0:
        //    x       = 0b000B
        //    x_flip  = 0b001B
        //    x_minus = 0b000B
        // We unset the bit we flipped, and touch no other bit
        let mask = (1u32 << (size - 1)) as u16 as i32;
        (val ^ mask) - mask
    }

    const RGBF_CHANNELS: usize = 3;
    #[derive(Clone, Copy)]
    struct RGBf {
        channel: [u16; RGBF_CHANNELS],
        size: [usize; RGBF_CHANNELS],
        is_signed: bool,
    }

    impl RGBf {
        const fn new() -> Self {
            Self { channel: [0; RGBF_CHANNELS], size: [0; RGBF_CHANNELS], is_signed: false }
        }

        fn extend_sign(&mut self) {
            for i in 0..RGBF_CHANNELS {
                self.channel[i] = extend_sign(i32::from(self.channel[i]), self.size[i]) as u16;
            }
        }

        /// Assuming this is the delta, take the base-endpoint and transform this into
        /// a proper endpoint.
        ///
        /// The final computed endpoint is truncated to the base-endpoint's size;
        fn resolve_delta(&mut self, base: Self) {
            for i in 0..RGBF_CHANNELS {
                self.size[i] = base.size[i];
                self.channel[i] = ((i32::from(base.channel[i]) + i32::from(self.channel[i]))
                    & ((1 << base.size[i]) - 1)) as u16;
            }

            // Per the spec:
            // "For signed formats, the results of the delta calculation must be sign
            // extended as well."
            if self.is_signed {
                self.extend_sign();
            }
        }

        fn unquantize(&mut self) {
            if self.is_signed {
                self.unquantize_signed();
            } else {
                self.unquantize_unsigned();
            }
        }

        fn unquantize_unsigned(&mut self) {
            for i in 0..RGBF_CHANNELS {
                if self.size[i] >= 15 || self.channel[i] == 0 {
                    continue;
                } else if u32::from(self.channel[i]) == ((1u32 << self.size[i]) - 1) {
                    self.channel[i] = 0xFFFF;
                } else {
                    // Need 32 bits to avoid overflow
                    let tmp = u32::from(self.channel[i]);
                    self.channel[i] = ((tmp << 16).wrapping_add(0x8000) >> self.size[i]) as u16;
                }
                self.size[i] = 16;
            }
        }

        fn unquantize_signed(&mut self) {
            for i in 0..RGBF_CHANNELS {
                if self.size[i] >= 16 || self.channel[i] == 0 {
                    continue;
                }

                let mut value = self.channel[i] as i16;
                let mut result;
                let sign_bit = value < 0;
                if sign_bit {
                    value = value.wrapping_neg();
                }

                if i32::from(value) >= ((1 << (self.size[i] - 1)) - 1) {
                    result = 0x7FFF;
                } else {
                    // Need 32 bits to avoid overflow
                    let tmp = i32::from(value);
                    result = ((tmp << 15) + 0x4000) >> (self.size[i] - 1);
                }

                if sign_bit {
                    result = -result;
                }

                self.channel[i] = result as u16;
                self.size[i] = 16;
            }
        }
    }

    struct Data {
        low64: u64,
        high64: u64,
    }

    impl Data {
        /// Consumes the lowest N bits from from low64 and high64 where N is:
        ///      abs(MSB - LSB)
        /// MSB and LSB come from the block description of the BC6h spec and specify
        /// the location of the bits in the returned bitstring.
        ///
        /// If MSB < LSB, then the bits are reversed. Otherwise, the bitstring is read and
        /// shifted without further modification.
        fn consume_bits(&mut self, mut msb: u32, mut lsb: u32) -> u32 {
            let reversed = msb < lsb;
            if reversed {
                std::mem::swap(&mut msb, &mut lsb);
            }
            debug_assert!(msb - lsb + 1 < u32::BITS);

            let num_bits = msb - lsb + 1;
            let mask = (1u32 << num_bits) - 1;
            // Read the low N bits
            let mut bits = self.low64 as u32 & mask;

            self.low64 >>= num_bits;
            // Put the low N bits of high64 into the high 64-N bits of low64
            self.low64 |= (self.high64 & u64::from(mask)) << (u64::BITS - num_bits);
            self.high64 >>= num_bits;

            if reversed {
                let mut tmp = 0;
                for _ in 0..num_bits {
                    tmp <<= 1;
                    tmp |= bits & 1;
                    bits >>= 1;
                }

                bits = tmp;
            }

            bits << lsb
        }
    }

    struct IndexInfo {
        value: u64,
        num_bits: i32,
    }

    /// Interpolates between two endpoints, then does a final unquantization step
    fn interpolate(e0: RGBf, e1: RGBf, index: &IndexInfo, is_signed: bool) -> Color {
        static WEIGHTS3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
        static WEIGHTS4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
        let weights: &[u32] = if index.num_bits == 3 { &WEIGHTS3 } else { &WEIGHTS4 };
        let mut color = Color::new();
        let e0_weight = 64 - weights[index.value as usize] as i32;
        let e1_weight = weights[index.value as usize] as i32;

        for i in 0..RGBF_CHANNELS {
            let mut e0_channel = i32::from(e0.channel[i]);
            let mut e1_channel = i32::from(e1.channel[i]);

            if is_signed {
                e0_channel = extend_sign(e0_channel, 16);
                e1_channel = extend_sign(e1_channel, 16);
            }

            let e0_value = e0_channel * e0_weight;
            let e1_value = e1_channel * e1_weight;

            let mut tmp = ((e0_value + e1_value + 32) >> 6) as u32;

            // Need to unquantize value to limit it to the legal range of half-precision
            // floats. We do this by scaling by 31/32 or 31/64 depending on if the value
            // is signed or unsigned.
            if is_signed {
                tmp = if (tmp & 0x8000_0000) != 0 {
                    ((tmp.wrapping_neg() * 31) >> 5) | 0x8000
                } else {
                    (tmp * 31) >> 5
                };
                // Don't return -0.0f, just normalize it to 0.0f.
                if tmp == 0x8000 {
                    tmp = 0;
                }
            } else {
                tmp = (tmp * 31) >> 6;
            }

            color.channel[i] = tmp as u16;
        }

        color
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum DataType {
        // Endpoints
        EP0 = 0,
        EP1 = 1,
        EP2 = 2,
        EP3 = 3,
        Mode,
        Partition,
        End,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Channel {
        R = 0,
        G = 1,
        B = 2,
        None,
    }

    /// `delta_bits` is `DeltaBits::channel`.
    #[derive(Clone, Copy)]
    struct ModeDesc {
        number: i32,
        has_delta: bool,
        partition_count: usize,
        endpoint_bits: usize,
        delta_bits: [usize; 3],
    }

    impl ModeDesc {
        const fn new() -> Self {
            Self {
                number: -1,
                has_delta: false,
                partition_count: 0,
                endpoint_bits: 0,
                delta_bits: [0; 3],
            }
        }
    }

    #[derive(Clone, Copy)]
    struct BlockDesc {
        type_: DataType,
        channel: Channel,
        msb: u32,
        lsb: u32,
        mode_desc: ModeDesc,
    }

    const fn desc(type_: DataType, channel: Channel, msb: u32, lsb: u32) -> BlockDesc {
        BlockDesc { type_, channel, msb, lsb, mode_desc: ModeDesc::new() }
    }
    const fn mode(
        msb: u32,
        lsb: u32,
        number: i32,
        has_delta: bool,
        partition_count: usize,
        endpoint_bits: usize,
        delta_bits: [usize; 3],
    ) -> BlockDesc {
        BlockDesc {
            type_: Mode,
            channel: Channel::None,
            msb,
            lsb,
            mode_desc: ModeDesc { number, has_delta, partition_count, endpoint_bits, delta_bits },
        }
    }
    const END: BlockDesc = desc(End, Channel::None, 0, 0);

    /// Turns a legal mode into an index into the BlockDesc table.
    /// Illegal or reserved modes return -1.
    const fn mode_to_index(mode: u8) -> i32 {
        if mode <= 3 {
            return mode as i32;
        } else if (mode & 0x2) != 0 {
            if mode <= 18 {
                // Turns 6 into 4, 7 into 5, 10 into 6, etc.
                return (mode / 2) as i32 + 1 + (mode & 0x1) as i32;
            } else if mode == 22 || mode == 26 || mode == 30 {
                // Turns 22 into 11, 26 into 12, etc.
                return (mode / 4) as i32 + 6;
            }
        }

        -1
    }

    // Returns a description of the bitfields for each mode from the LSB
    // to the MSB before the index data starts.
    //
    // The numbers come from the BC6h block description. Each BlockDesc in the
    //   {Type, Channel, MSB, LSB}
    //   * Type describes which endpoint this is, or if this is a mode, a partition
    //     number, or the end of the block description.
    //   * Channel describes one of the 3 color channels within an endpoint
    //   * MSB and LSB specificy:
    //      * The size of the bitfield being read
    //      * The position of the bitfield within the variable it is being read to
    //      * If the bitfield is stored in reverse bit order
    //     If MSB < LSB then the bitfield is stored in reverse order. The size of
    //     the bitfield is abs(MSB-LSB+1). And the position of the bitfield within
    //     the variable is min(LSB, MSB).
    //
    // Invalid or reserved modes return an empty list.
    const NUM_BLOCKS: usize = 14;
    /// The largest number of descriptions within a block.
    const MAX_BLOCK_DESC_INDEX: usize = 26;
    #[rustfmt::skip]
    static BLOCK_DESCS: [[BlockDesc; MAX_BLOCK_DESC_INDEX]; NUM_BLOCKS] = [
        // Mode 0, Index 0
        [
            mode(1, 0, 0, true, 2, 10, [5, 5, 5]), desc(EP2, G, 4, 4), desc(EP2, B, 4, 4),
            desc(EP3, B, 4, 4), desc(EP0, R, 9, 0), desc(EP0, G, 9, 0), desc(EP0, B, 9, 0),
            desc(EP1, R, 4, 0), desc(EP3, G, 4, 4), desc(EP2, G, 3, 0), desc(EP1, G, 4, 0),
            desc(EP3, B, 0, 0), desc(EP3, G, 3, 0), desc(EP1, B, 4, 0), desc(EP3, B, 1, 1),
            desc(EP2, B, 3, 0), desc(EP2, R, 4, 0), desc(EP3, B, 2, 2), desc(EP3, R, 4, 0),
            desc(EP3, B, 3, 3), desc(Partition, Channel::None, 4, 0), END, END, END, END, END,
        ],
        // Mode 1, Index 1
        [
            mode(1, 0, 1, true, 2, 7, [6, 6, 6]), desc(EP2, G, 5, 5), desc(EP3, G, 5, 4),
            desc(EP0, R, 6, 0), desc(EP3, B, 1, 0), desc(EP2, B, 4, 4), desc(EP0, G, 6, 0),
            desc(EP2, B, 5, 5), desc(EP3, B, 2, 2), desc(EP2, G, 4, 4), desc(EP0, B, 6, 0),
            desc(EP3, B, 3, 3), desc(EP3, B, 5, 5), desc(EP3, B, 4, 4), desc(EP1, R, 5, 0),
            desc(EP2, G, 3, 0), desc(EP1, G, 5, 0), desc(EP3, G, 3, 0), desc(EP1, B, 5, 0),
            desc(EP2, B, 3, 0), desc(EP2, R, 5, 0), desc(EP3, R, 5, 0),
            desc(Partition, Channel::None, 4, 0), END, END, END,
        ],
        // Mode 2, Index 2
        [
            mode(4, 0, 2, true, 2, 11, [5, 4, 4]), desc(EP0, R, 9, 0), desc(EP0, G, 9, 0),
            desc(EP0, B, 9, 0), desc(EP1, R, 4, 0), desc(EP0, R, 10, 10), desc(EP2, G, 3, 0),
            desc(EP1, G, 3, 0), desc(EP0, G, 10, 10), desc(EP3, B, 0, 0), desc(EP3, G, 3, 0),
            desc(EP1, B, 3, 0), desc(EP0, B, 10, 10), desc(EP3, B, 1, 1), desc(EP2, B, 3, 0),
            desc(EP2, R, 4, 0), desc(EP3, B, 2, 2), desc(EP3, R, 4, 0), desc(EP3, B, 3, 3),
            desc(Partition, Channel::None, 4, 0), END, END, END, END, END, END,
        ],
        // Mode 3, Index 3
        [
            mode(4, 0, 3, false, 1, 10, [0, 0, 0]), desc(EP0, R, 9, 0), desc(EP0, G, 9, 0),
            desc(EP0, B, 9, 0), desc(EP1, R, 9, 0), desc(EP1, G, 9, 0), desc(EP1, B, 9, 0), END,
            END, END, END, END, END, END, END, END, END, END, END, END, END, END, END, END, END,
            END,
        ],
        // Mode 6, Index 4
        [
            mode(4, 0, 6, true, 2, 11, [4, 5, 4]), desc(EP0, R, 9, 0), desc(EP0, G, 9, 0),
            desc(EP0, B, 9, 0), desc(EP1, R, 3, 0), desc(EP0, R, 10, 10), desc(EP3, G, 4, 4),
            desc(EP2, G, 3, 0), desc(EP1, G, 4, 0), desc(EP0, G, 10, 10), desc(EP3, G, 3, 0),
            desc(EP1, B, 3, 0), desc(EP0, B, 10, 10), desc(EP3, B, 1, 1), desc(EP2, B, 3, 0),
            desc(EP2, R, 3, 0), desc(EP3, B, 0, 0), desc(EP3, B, 2, 2), desc(EP3, R, 3, 0),
            desc(EP2, G, 4, 4), desc(EP3, B, 3, 3), desc(Partition, Channel::None, 4, 0), END, END,
            END, END,
        ],
        // Mode 7, Index 5
        [
            mode(4, 0, 7, true, 1, 11, [9, 9, 9]), desc(EP0, R, 9, 0), desc(EP0, G, 9, 0),
            desc(EP0, B, 9, 0), desc(EP1, R, 8, 0), desc(EP0, R, 10, 10), desc(EP1, G, 8, 0),
            desc(EP0, G, 10, 10), desc(EP1, B, 8, 0), desc(EP0, B, 10, 10), END, END, END, END, END,
            END, END, END, END, END, END, END, END, END, END, END,
        ],
        // Mode 10, Index 6
        [
            mode(4, 0, 10, true, 2, 11, [4, 4, 5]), desc(EP0, R, 9, 0), desc(EP0, G, 9, 0),
            desc(EP0, B, 9, 0), desc(EP1, R, 3, 0), desc(EP0, R, 10, 10), desc(EP2, B, 4, 4),
            desc(EP2, G, 3, 0), desc(EP1, G, 3, 0), desc(EP0, G, 10, 10), desc(EP3, B, 0, 0),
            desc(EP3, G, 3, 0), desc(EP1, B, 4, 0), desc(EP0, B, 10, 10), desc(EP2, B, 3, 0),
            desc(EP2, R, 3, 0), desc(EP3, B, 1, 1), desc(EP3, B, 2, 2), desc(EP3, R, 3, 0),
            desc(EP3, B, 4, 4), desc(EP3, B, 3, 3), desc(Partition, Channel::None, 4, 0), END, END,
            END, END,
        ],
        // Mode 11, Index 7
        [
            mode(4, 0, 11, true, 1, 12, [8, 8, 8]), desc(EP0, R, 9, 0), desc(EP0, G, 9, 0),
            desc(EP0, B, 9, 0), desc(EP1, R, 7, 0), desc(EP0, R, 10, 11), desc(EP1, G, 7, 0),
            desc(EP0, G, 10, 11), desc(EP1, B, 7, 0), desc(EP0, B, 10, 11), END, END, END, END, END,
            END, END, END, END, END, END, END, END, END, END, END,
        ],
        // Mode 14, Index 8
        [
            mode(4, 0, 14, true, 2, 9, [5, 5, 5]), desc(EP0, R, 8, 0), desc(EP2, B, 4, 4),
            desc(EP0, G, 8, 0), desc(EP2, G, 4, 4), desc(EP0, B, 8, 0), desc(EP3, B, 4, 4),
            desc(EP1, R, 4, 0), desc(EP3, G, 4, 4), desc(EP2, G, 3, 0), desc(EP1, G, 4, 0),
            desc(EP3, B, 0, 0), desc(EP3, G, 3, 0), desc(EP1, B, 4, 0), desc(EP3, B, 1, 1),
            desc(EP2, B, 3, 0), desc(EP2, R, 4, 0), desc(EP3, B, 2, 2), desc(EP3, R, 4, 0),
            desc(EP3, B, 3, 3), desc(Partition, Channel::None, 4, 0), END, END, END, END, END,
        ],
        // Mode 15, Index 9
        [
            mode(4, 0, 15, true, 1, 16, [4, 4, 4]), desc(EP0, R, 9, 0), desc(EP0, G, 9, 0),
            desc(EP0, B, 9, 0), desc(EP1, R, 3, 0), desc(EP0, R, 10, 15), desc(EP1, G, 3, 0),
            desc(EP0, G, 10, 15), desc(EP1, B, 3, 0), desc(EP0, B, 10, 15), END, END, END, END, END,
            END, END, END, END, END, END, END, END, END, END, END,
        ],
        // Mode 18, Index 10
        [
            mode(4, 0, 18, true, 2, 8, [6, 5, 5]), desc(EP0, R, 7, 0), desc(EP3, G, 4, 4),
            desc(EP2, B, 4, 4), desc(EP0, G, 7, 0), desc(EP3, B, 2, 2), desc(EP2, G, 4, 4),
            desc(EP0, B, 7, 0), desc(EP3, B, 3, 3), desc(EP3, B, 4, 4), desc(EP1, R, 5, 0),
            desc(EP2, G, 3, 0), desc(EP1, G, 4, 0), desc(EP3, B, 0, 0), desc(EP3, G, 3, 0),
            desc(EP1, B, 4, 0), desc(EP3, B, 1, 1), desc(EP2, B, 3, 0), desc(EP2, R, 5, 0),
            desc(EP3, R, 5, 0), desc(Partition, Channel::None, 4, 0), END, END, END, END, END,
        ],
        // Mode 22, Index 11
        [
            mode(4, 0, 22, true, 2, 8, [5, 6, 5]), desc(EP0, R, 7, 0), desc(EP3, B, 0, 0),
            desc(EP2, B, 4, 4), desc(EP0, G, 7, 0), desc(EP2, G, 5, 5), desc(EP2, G, 4, 4),
            desc(EP0, B, 7, 0), desc(EP3, G, 5, 5), desc(EP3, B, 4, 4), desc(EP1, R, 4, 0),
            desc(EP3, G, 4, 4), desc(EP2, G, 3, 0), desc(EP1, G, 5, 0), desc(EP3, G, 3, 0),
            desc(EP1, B, 4, 0), desc(EP3, B, 1, 1), desc(EP2, B, 3, 0), desc(EP2, R, 4, 0),
            desc(EP3, B, 2, 2), desc(EP3, R, 4, 0), desc(EP3, B, 3, 3),
            desc(Partition, Channel::None, 4, 0), END, END, END,
        ],
        // Mode 26, Index 12
        [
            mode(4, 0, 26, true, 2, 8, [5, 5, 6]), desc(EP0, R, 7, 0), desc(EP3, B, 1, 1),
            desc(EP2, B, 4, 4), desc(EP0, G, 7, 0), desc(EP2, B, 5, 5), desc(EP2, G, 4, 4),
            desc(EP0, B, 7, 0), desc(EP3, B, 5, 5), desc(EP3, B, 4, 4), desc(EP1, R, 4, 0),
            desc(EP3, G, 4, 4), desc(EP2, G, 3, 0), desc(EP1, G, 4, 0), desc(EP3, B, 0, 0),
            desc(EP3, G, 3, 0), desc(EP1, B, 5, 0), desc(EP2, B, 3, 0), desc(EP2, R, 4, 0),
            desc(EP3, B, 2, 2), desc(EP3, R, 4, 0), desc(EP3, B, 3, 3),
            desc(Partition, Channel::None, 4, 0), END, END, END,
        ],
        // Mode 30, Index 13
        [
            mode(4, 0, 30, false, 2, 6, [0, 0, 0]), desc(EP0, R, 5, 0), desc(EP3, G, 4, 4),
            desc(EP3, B, 0, 0), desc(EP3, B, 1, 1), desc(EP2, B, 4, 4), desc(EP0, G, 5, 0),
            desc(EP2, G, 5, 5), desc(EP2, B, 5, 5), desc(EP3, B, 2, 2), desc(EP2, G, 4, 4),
            desc(EP0, B, 5, 0), desc(EP3, G, 5, 5), desc(EP3, B, 3, 3), desc(EP3, B, 5, 5),
            desc(EP3, B, 4, 4), desc(EP1, R, 5, 0), desc(EP2, G, 3, 0), desc(EP1, G, 5, 0),
            desc(EP3, G, 3, 0), desc(EP1, B, 5, 0), desc(EP2, B, 3, 0), desc(EP2, R, 5, 0),
            desc(EP3, R, 5, 0), desc(Partition, Channel::None, 4, 0), END,
        ],
    ];

    pub struct Block {
        low64: u64,
        high64: u64,
    }

    impl Block {
        pub fn new(src: &[u8]) -> Self {
            Self { low64: read_u64(src), high64: read_u64(&src[8..]) }
        }

        pub fn decode(
            &self,
            dst: &mut [u8],
            dst_x: usize,
            dst_y: usize,
            dst_width: usize,
            dst_height: usize,
            dst_pitch: usize,
            dst_bpp: usize,
            is_signed: bool,
        ) {
            let mut data = Data { low64: self.low64, high64: self.high64 };
            debug_assert!(dst_bpp == COLOR_SIZE);

            let mode = if (data.low64 & 0x2) == 0 {
                data.consume_bits(1, 0) as u8
            } else {
                data.consume_bits(4, 0) as u8
            };

            let block_index = mode_to_index(mode);
            // Handle illegal or reserved mode
            if block_index == -1 {
                let mut y = 0;
                while y < 4 && y + dst_y < dst_height {
                    let mut x = 0;
                    while x < 4 && x + dst_x < dst_width {
                        Color::new().write(dst, COLOR_SIZE * x + dst_pitch * y);
                        x += 1;
                    }
                    y += 1;
                }
                return;
            }
            let block_desc = &BLOCK_DESCS[block_index as usize];

            let mut e = [RGBf::new(); 4];
            for endpoint in &mut e {
                endpoint.is_signed = is_signed;
            }

            let mut partition = 0u32;
            let mut mode_desc = ModeDesc::new();
            let mut index = 0;
            while block_desc[index].type_ != End {
                let desc = &block_desc[index];

                match desc.type_ {
                    Mode => {
                        mode_desc = desc.mode_desc;
                        debug_assert!(mode_desc.number == i32::from(mode));

                        e[0].size = [mode_desc.endpoint_bits; RGBF_CHANNELS];
                        for i in 0..RGBF_CHANNELS {
                            let size = if mode_desc.has_delta {
                                mode_desc.delta_bits[i]
                            } else {
                                mode_desc.endpoint_bits
                            };
                            e[1].size[i] = size;
                            e[2].size[i] = size;
                            e[3].size[i] = size;
                        }
                    }
                    Partition => {
                        partition |= data.consume_bits(desc.msb, desc.lsb);
                    }
                    EP0 | EP1 | EP2 | EP3 => {
                        e[desc.type_ as usize].channel[desc.channel as usize] |=
                            data.consume_bits(desc.msb, desc.lsb) as u16;
                    }
                    End => unreachable!("the loop ends there"),
                }
                index += 1;
            }

            let endpoints = mode_desc.partition_count * 2;
            // Sign extension
            if is_signed {
                for endpoint in &mut e[..endpoints] {
                    endpoint.extend_sign();
                }
            } else if mode_desc.has_delta {
                // Don't sign-extend the base endpoint in an unsigned format.
                for endpoint in &mut e[1..endpoints] {
                    endpoint.extend_sign();
                }
            }

            // Turn the deltas into endpoints
            if mode_desc.has_delta {
                let base = e[0];
                for endpoint in &mut e[1..endpoints] {
                    endpoint.resolve_delta(base);
                }
            }

            for endpoint in &mut e[..endpoints] {
                endpoint.unquantize();
            }

            // Get the indices, calculate final colors, and output
            for y in 0..4 {
                for x in 0..4 {
                    let pixel_num = x + y * 4;
                    let num_bits;
                    let is_anchor;
                    let mut first_endpoint = 0;
                    // Bc6H can have either 1 or 2 petitions depending on the mode.
                    // The number of petitions affects the number of indices with implicit
                    // leading 0 bits and the number of bits per index.
                    if mode_desc.partition_count == 1 {
                        num_bits = 4;
                        // There's an implicit leading 0 bit for the first idx
                        is_anchor = pixel_num == 0;
                    } else {
                        num_bits = 3;
                        // There are 2 indices with implicit leading 0-bits.
                        is_anchor = (pixel_num == 0)
                            || (pixel_num == usize::from(ANCHOR_TABLE2[partition as usize]));
                        first_endpoint =
                            usize::from(PARTITION_TABLE2[partition as usize][pixel_num]) * 2;
                    }

                    let value =
                        data.consume_bits(num_bits as u32 - u32::from(is_anchor) - 1, 0);
                    let idx = IndexInfo { value: u64::from(value), num_bits };

                    // Don't exit the loop early, we need to consume these index bits regardless if
                    // we actually output them or not.
                    if (y + dst_y >= dst_height) || (x + dst_x >= dst_width) {
                        continue;
                    }

                    let color =
                        interpolate(e[first_endpoint], e[first_endpoint + 1], &idx, is_signed);
                    color.write(dst, dst_bpp * x + dst_pitch * y);
                }
            }
        }
    }
}

mod bc7 {
    // https://www.khronos.org/registry/OpenGL/extensions/ARB/ARB_texture_compression_bptc.txt
    // https://docs.microsoft.com/en-us/windows/win32/direct3d11/bc7-format

    use super::read_u64;

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Bitfield {
        offset: i32,
        count: i32,
    }

    impl Bitfield {
        const fn then(self, bits: i32) -> Self {
            Self { offset: self.offset + self.count, count: bits }
        }
    }

    struct Mode {
        idx: i32, // Mode index
        ns: i32,  // Number of subsets in each partition
        pb: i32,  // Partition bits
        rb: i32,  // Rotation bits
        isb: i32, // Index selection bits
        cb: i32,  // Color bits
        ab: i32,  // Alpha bits
        epb: i32, // Endpoint P-bits
        spb: i32, // Shared P-bits
        ib: i32,  // Primary index bits per element
        ibc: i32, // Primary index bits total
        ib2: i32, // Secondary index bits per element
    }

    impl Mode {
        const fn num_colors(&self) -> i32 {
            self.ns * 2
        }
        const fn partition(&self) -> Bitfield {
            Bitfield { offset: self.idx + 1, count: self.pb }
        }
        const fn rotation(&self) -> Bitfield {
            self.partition().then(self.rb)
        }
        const fn index_selection(&self) -> Bitfield {
            self.rotation().then(self.isb)
        }
        const fn red(&self, idx: i32) -> Bitfield {
            self.index_selection().then(self.cb * idx).then(self.cb)
        }
        const fn green(&self, idx: i32) -> Bitfield {
            self.red(self.num_colors() - 1).then(self.cb * idx).then(self.cb)
        }
        const fn blue(&self, idx: i32) -> Bitfield {
            self.green(self.num_colors() - 1).then(self.cb * idx).then(self.cb)
        }
        const fn alpha(&self, idx: i32) -> Bitfield {
            self.blue(self.num_colors() - 1).then(self.ab * idx).then(self.ab)
        }
        const fn endpoint_p_bit(&self, idx: i32) -> Bitfield {
            self.alpha(self.num_colors() - 1).then(self.epb * idx).then(self.epb)
        }
        const fn shared_p_bit0(&self) -> Bitfield {
            self.endpoint_p_bit(self.num_colors() - 1).then(self.spb)
        }
        const fn shared_p_bit1(&self) -> Bitfield {
            self.shared_p_bit0().then(self.spb)
        }
        const fn primary_index(&self, offset: i32, count: i32) -> Bitfield {
            self.shared_p_bit1().then(offset).then(count)
        }
        const fn secondary_index(&self, offset: i32, count: i32) -> Bitfield {
            self.shared_p_bit1().then(self.ibc + offset).then(count)
        }
    }

    const fn mode(v: [i32; 12]) -> Mode {
        Mode {
            idx: v[0],
            ns: v[1],
            pb: v[2],
            rb: v[3],
            isb: v[4],
            cb: v[5],
            ab: v[6],
            epb: v[7],
            spb: v[8],
            ib: v[9],
            ibc: v[10],
            ib2: v[11],
        }
    }

    static MODES: [Mode; 9] = [
        //    IDX NS PB RB ISB CB AB EPB SPB IB IBC IB2
        mode([0, 3, 4, 0, 0, 4, 0, 1, 0, 3, 45, 0]),
        mode([1, 2, 6, 0, 0, 6, 0, 0, 1, 3, 46, 0]),
        mode([2, 3, 6, 0, 0, 5, 0, 0, 0, 2, 29, 0]),
        mode([3, 2, 6, 0, 0, 7, 0, 1, 0, 2, 30, 0]),
        mode([4, 1, 0, 2, 1, 5, 6, 0, 0, 2, 31, 3]),
        mode([5, 1, 0, 2, 0, 7, 8, 0, 0, 2, 31, 2]),
        mode([6, 1, 0, 0, 0, 7, 7, 1, 0, 4, 63, 0]),
        mode([7, 2, 6, 0, 0, 5, 5, 1, 0, 2, 30, 0]),
        mode([-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    ];

    const MAX_PARTITIONS: usize = 64;
    const MAX_SUBSETS: usize = 3;

    #[rustfmt::skip]
    static PARTITION_TABLE2: [[u8; 16]; MAX_PARTITIONS] = [
        [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1],
        [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1],
        [0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1],
        [0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0],
        [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1],
        [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0],
        [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0],
        [0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        [0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0],
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
        [0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0],
        [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0],
        [0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0],
        [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1],
        [0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1],
        [0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0],
        [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1],
        [0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1],
        [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0],
        [0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1],
        [0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0],
        [0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1],
        [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1],
        [0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1],
        [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],
        [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1],
    ];

    #[rustfmt::skip]
    static PARTITION_TABLE3: [[u8; 16]; MAX_PARTITIONS] = [
        [0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 1, 2, 2, 2, 2],
        [0, 0, 0, 1, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 2, 1],
        [0, 0, 0, 0, 2, 0, 0, 1, 2, 2, 1, 1, 2, 2, 1, 1],
        [0, 2, 2, 2, 0, 0, 2, 2, 0, 0, 1, 1, 0, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2],
        [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 2, 2],
        [0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
        [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2],
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
        [0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2],
        [0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2],
        [0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2],
        [0, 0, 1, 1, 0, 1, 1, 2, 1, 1, 2, 2, 1, 2, 2, 2],
        [0, 0, 1, 1, 2, 0, 0, 1, 2, 2, 0, 0, 2, 2, 2, 0],
        [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 2, 1, 1, 2, 2],
        [0, 1, 1, 1, 0, 0, 1, 1, 2, 0, 0, 1, 2, 2, 0, 0],
        [0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2],
        [0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 1, 1],
        [0, 1, 1, 1, 0, 1, 1, 1, 0, 2, 2, 2, 0, 2, 2, 2],
        [0, 0, 0, 1, 0, 0, 0, 1, 2, 2, 2, 1, 2, 2, 2, 1],
        [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 2, 0, 1, 2, 2],
        [0, 0, 0, 0, 1, 1, 0, 0, 2, 2, 1, 0, 2, 2, 1, 0],
        [0, 1, 2, 2, 0, 1, 2, 2, 0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 1, 2, 0, 0, 1, 2, 1, 1, 2, 2, 2, 2, 2, 2],
        [0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 2, 1, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 2, 1],
        [0, 0, 2, 2, 1, 1, 0, 2, 1, 1, 0, 2, 0, 0, 2, 2],
        [0, 1, 1, 0, 0, 1, 1, 0, 2, 0, 0, 2, 2, 2, 2, 2],
        [0, 0, 1, 1, 0, 1, 2, 2, 0, 1, 2, 2, 0, 0, 1, 1],
        [0, 0, 0, 0, 2, 0, 0, 0, 2, 2, 1, 1, 2, 2, 2, 1],
        [0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 2, 2, 2],
        [0, 2, 2, 2, 0, 0, 2, 2, 0, 0, 1, 2, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 0, 1, 2, 0, 0, 2, 2, 0, 2, 2, 2],
        [0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0],
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0],
        [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
        [0, 1, 2, 0, 2, 0, 1, 2, 1, 2, 0, 1, 0, 1, 2, 0],
        [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2, 0, 0, 1, 1],
        [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 1, 1],
        [0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2],
        [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 2, 1, 2, 1, 2, 1],
        [0, 0, 2, 2, 1, 1, 2, 2, 0, 0, 2, 2, 1, 1, 2, 2],
        [0, 0, 2, 2, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 1, 1],
        [0, 2, 2, 0, 1, 2, 2, 1, 0, 2, 2, 0, 1, 2, 2, 1],
        [0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 0, 1, 0, 1],
        [0, 0, 0, 0, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1],
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2],
        [0, 2, 2, 2, 0, 1, 1, 1, 0, 2, 2, 2, 0, 1, 1, 1],
        [0, 0, 0, 2, 1, 1, 1, 2, 0, 0, 0, 2, 1, 1, 1, 2],
        [0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2],
        [0, 2, 2, 2, 0, 1, 1, 1, 0, 1, 1, 1, 0, 2, 2, 2],
        [0, 0, 0, 2, 1, 1, 1, 2, 1, 1, 1, 2, 0, 0, 0, 2],
        [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 2, 2],
        [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 1, 2],
        [0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 2, 2, 2, 2, 2, 2],
        [0, 0, 2, 2, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2],
        [0, 0, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 0, 0, 2, 2],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2],
        [0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1],
        [0, 2, 2, 2, 1, 2, 2, 2, 0, 2, 2, 2, 1, 2, 2, 2],
        [0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        [0, 1, 1, 1, 2, 0, 1, 1, 2, 2, 0, 1, 2, 2, 2, 0],
    ];

    #[rustfmt::skip]
    static ANCHOR_TABLE2: [u8; MAX_PARTITIONS] = [
        0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
        0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
        0xf, 0x2, 0x8, 0x2, 0x2, 0x8, 0x8, 0xf,
        0x2, 0x8, 0x2, 0x2, 0x8, 0x8, 0x2, 0x2,
        0xf, 0xf, 0x6, 0x8, 0x2, 0x8, 0xf, 0xf,
        0x2, 0x8, 0x2, 0x2, 0x2, 0xf, 0xf, 0x6,
        0x6, 0x2, 0x6, 0x8, 0xf, 0xf, 0x2, 0x2,
        0xf, 0xf, 0xf, 0xf, 0xf, 0x2, 0x2, 0xf,
    ];

    #[rustfmt::skip]
    static ANCHOR_TABLE3A: [u8; MAX_PARTITIONS] = [
        0x3, 0x3, 0xf, 0xf, 0x8, 0x3, 0xf, 0xf,
        0x8, 0x8, 0x6, 0x6, 0x6, 0x5, 0x3, 0x3,
        0x3, 0x3, 0x8, 0xf, 0x3, 0x3, 0x6, 0xa,
        0x5, 0x8, 0x8, 0x6, 0x8, 0x5, 0xf, 0xf,
        0x8, 0xf, 0x3, 0x5, 0x6, 0xa, 0x8, 0xf,
        0xf, 0x3, 0xf, 0x5, 0xf, 0xf, 0xf, 0xf,
        0x3, 0xf, 0x5, 0x5, 0x5, 0x8, 0x5, 0xa,
        0x5, 0xa, 0x8, 0xd, 0xf, 0xc, 0x3, 0x3,
    ];

    #[rustfmt::skip]
    static ANCHOR_TABLE3B: [u8; MAX_PARTITIONS] = [
        0xf, 0x8, 0x8, 0x3, 0xf, 0xf, 0x3, 0x8,
        0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0x8,
        0xf, 0x8, 0xf, 0x3, 0xf, 0x8, 0xf, 0x8,
        0x3, 0xf, 0x6, 0xa, 0xf, 0xf, 0xa, 0x8,
        0xf, 0x3, 0xf, 0xa, 0xa, 0x8, 0x9, 0xa,
        0x6, 0xf, 0x8, 0xf, 0x3, 0x6, 0x6, 0x8,
        0xf, 0x3, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
        0xf, 0xf, 0xf, 0xf, 0x3, 0xf, 0xf, 0x8,
    ];

    /// `Color::RGB`. The operators compute with 32 bits and keep the low eight.
    #[derive(Clone, Copy, Default)]
    struct Rgb {
        b: u8,
        g: u8,
        r: u8,
    }

    impl Rgb {
        fn map(self, f: impl Fn(i32) -> i32) -> Self {
            Self {
                b: f(i32::from(self.b)) as u8,
                g: f(i32::from(self.g)) as u8,
                r: f(i32::from(self.r)) as u8,
            }
        }
        fn shl(self, shift: i32) -> Self {
            self.map(|c| c << shift)
        }
        fn shr(self, shift: i32) -> Self {
            self.map(|c| c >> shift)
        }
        fn or_bits(self, bits: i32) -> Self {
            self.map(|c| c | bits)
        }
        const fn or(self, rhs: Self) -> Self {
            Self { b: self.b | rhs.b, g: self.g | rhs.g, r: self.r | rhs.r }
        }
    }

    #[derive(Clone, Copy, Default)]
    struct Color {
        rgb: Rgb,
        a: u8,
    }
    const COLOR_SIZE: usize = 4;

    impl Color {
        fn write(&self, dst: &mut [u8], offset: usize) {
            dst[offset..offset + COLOR_SIZE]
                .copy_from_slice(&[self.rgb.b, self.rgb.g, self.rgb.r, self.a]);
        }
    }

    struct IndexInfo {
        value: u64,
        num_bits: i32,
    }

    pub struct Block {
        // Assumes little-endian
        low: u64,
        high: u64,
    }

    impl Block {
        pub fn new(src: &[u8]) -> Self {
            Self { low: read_u64(src), high: read_u64(&src[8..]) }
        }

        /// A field without bits can start at bit 64 or 128, where the shift does not matter.
        const fn get(&self, bf: Bitfield) -> u64 {
            let mask = (1u64 << bf.count) - 1;
            if bf.offset + bf.count <= 64 {
                return self.low.wrapping_shr(bf.offset as u32) & mask;
            }
            if bf.offset >= 64 {
                return self.high.wrapping_shr((bf.offset - 64) as u32) & mask;
            }
            ((self.low >> bf.offset) | (self.high << (64 - bf.offset))) & mask
        }

        fn mode(&self) -> &'static Mode {
            if (self.low & 0b0000_0001) != 0 {
                return &MODES[0];
            }
            if (self.low & 0b0000_0010) != 0 {
                return &MODES[1];
            }
            if (self.low & 0b0000_0100) != 0 {
                return &MODES[2];
            }
            if (self.low & 0b0000_1000) != 0 {
                return &MODES[3];
            }
            if (self.low & 0b0001_0000) != 0 {
                return &MODES[4];
            }
            if (self.low & 0b0010_0000) != 0 {
                return &MODES[5];
            }
            if (self.low & 0b0100_0000) != 0 {
                return &MODES[6];
            }
            if (self.low & 0b1000_0000) != 0 {
                return &MODES[7];
            }
            &MODES[8] // Invalid mode
        }

        fn interpolate(e0: u8, e1: u8, index: &IndexInfo) -> u8 {
            static WEIGHTS2: [u16; 4] = [0, 21, 43, 64];
            static WEIGHTS3: [u16; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
            static WEIGHTS4: [u16; 16] =
                [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
            let weights: &[u16] = match index.num_bits {
                2 => &WEIGHTS2,
                3 => &WEIGHTS3,
                _ => &WEIGHTS4,
            };
            let weight = weights[index.value as usize];
            (((64 - weight) * u16::from(e0) + weight * u16::from(e1) + 32) >> 6) as u8
        }

        pub fn decode(
            &self,
            dst: &mut [u8],
            dst_x: usize,
            dst_y: usize,
            dst_width: usize,
            dst_height: usize,
            dst_pitch: usize,
        ) {
            let mode = self.mode();

            if mode.idx < 0 {
                // Invalid mode:
                let mut y = 0;
                while y < 4 && y + dst_y < dst_height {
                    let mut x = 0;
                    while x < 4 && x + dst_x < dst_width {
                        Color::default().write(dst, COLOR_SIZE * x + dst_pitch * y);
                        x += 1;
                    }
                    y += 1;
                }
                return;
            }

            let mut subsets = [[Color::default(); 2]; MAX_SUBSETS];

            for i in 0..mode.ns {
                let subset = &mut subsets[i as usize];
                for (end, color) in subset.iter_mut().enumerate() {
                    let idx = i * 2 + end as i32;
                    color.rgb.r = self.get(mode.red(idx)) as u8;
                    color.rgb.g = self.get(mode.green(idx)) as u8;
                    color.rgb.b = self.get(mode.blue(idx)) as u8;
                    color.a = if mode.ab > 0 { self.get(mode.alpha(idx)) as u8 } else { 255 };
                }
            }

            if mode.spb > 0 {
                let pbit0 = self.get(mode.shared_p_bit0()) as i32;
                let pbit1 = self.get(mode.shared_p_bit1()) as i32;
                subsets[0][0].rgb = subsets[0][0].rgb.shl(1).or_bits(pbit0);
                subsets[0][1].rgb = subsets[0][1].rgb.shl(1).or_bits(pbit0);
                subsets[1][0].rgb = subsets[1][0].rgb.shl(1).or_bits(pbit1);
                subsets[1][1].rgb = subsets[1][1].rgb.shl(1).or_bits(pbit1);
            }

            if mode.epb > 0 {
                for i in 0..mode.ns {
                    let subset = &mut subsets[i as usize];
                    let pbit0 = self.get(mode.endpoint_p_bit(i * 2)) as i32;
                    let pbit1 = self.get(mode.endpoint_p_bit(i * 2 + 1)) as i32;
                    subset[0].rgb = subset[0].rgb.shl(1).or_bits(pbit0);
                    subset[1].rgb = subset[1].rgb.shl(1).or_bits(pbit1);
                    if mode.ab > 0 {
                        subset[0].a = ((i32::from(subset[0].a) << 1) | pbit0) as u8;
                        subset[1].a = ((i32::from(subset[1].a) << 1) | pbit1) as u8;
                    }
                }
            }

            let color_bits = mode.cb + mode.spb + mode.epb;
            let alpha_bits = mode.ab + mode.spb + mode.epb;

            for i in 0..mode.ns {
                for color in &mut subsets[i as usize] {
                    color.rgb = color.rgb.shl(8 - color_bits);
                    color.rgb = color.rgb.or(color.rgb.shr(color_bits));

                    if mode.ab > 0 {
                        color.a = (i32::from(color.a) << (8 - alpha_bits)) as u8;
                        color.a = (i32::from(color.a) | (i32::from(color.a) >> alpha_bits)) as u8;
                    }
                }
            }

            let mut color_index_bit_offset = 0;
            let mut alpha_index_bit_offset = 0;
            for y in 0..4usize {
                for x in 0..4usize {
                    let texel_idx = y * 4 + x;
                    let partition_idx = self.get(mode.partition()) as usize;
                    debug_assert!(partition_idx < MAX_PARTITIONS);
                    let subset_idx = Self::subset_index(mode, partition_idx, texel_idx);
                    debug_assert!(subset_idx < MAX_SUBSETS);
                    let subset = &subsets[subset_idx];

                    let anchor_idx = Self::anchor_index(mode, partition_idx, subset_idx);
                    let is_anchor = anchor_idx == texel_idx;
                    let color_idx = self.color_index(mode, is_anchor, &mut color_index_bit_offset);
                    let alpha_idx = self.alpha_index(mode, is_anchor, &mut alpha_index_bit_offset);

                    if y + dst_y >= dst_height || x + dst_x >= dst_width {
                        // Don't be tempted to skip early at the loops:
                        // The calls to colorIndex() and alphaIndex() adjust bit
                        // offsets that need to be carefully tracked.
                        continue;
                    }

                    // Note: We flip r and b channels past this point as the texture storage is BGR while the output is RGB
                    let mut output = Color {
                        rgb: Rgb {
                            r: Self::interpolate(subset[0].rgb.b, subset[1].rgb.b, &color_idx),
                            g: Self::interpolate(subset[0].rgb.g, subset[1].rgb.g, &color_idx),
                            b: Self::interpolate(subset[0].rgb.r, subset[1].rgb.r, &color_idx),
                        },
                        a: Self::interpolate(subset[0].a, subset[1].a, &alpha_idx),
                    };

                    match self.get(mode.rotation()) {
                        1 => std::mem::swap(&mut output.a, &mut output.rgb.b),
                        2 => std::mem::swap(&mut output.a, &mut output.rgb.g),
                        3 => std::mem::swap(&mut output.a, &mut output.rgb.r),
                        _ => {}
                    }

                    output.write(dst, COLOR_SIZE * x + dst_pitch * y);
                }
            }
        }

        fn subset_index(mode: &Mode, partition_idx: usize, texel_index: usize) -> usize {
            match mode.ns {
                2 => usize::from(PARTITION_TABLE2[partition_idx][texel_index]),
                3 => usize::from(PARTITION_TABLE3[partition_idx][texel_index]),
                _ => 0,
            }
        }

        fn anchor_index(mode: &Mode, partition_idx: usize, subset_idx: usize) -> usize {
            // ARB_texture_compression_bptc states:
            // "In partition zero, the anchor index is always index zero.
            // In other partitions, the anchor index is specified by tables
            // Table.A2 and Table.A3.""
            // Note: This is really confusing - I believe they meant subset instead
            // of partition here.
            match subset_idx {
                1 => usize::from(if mode.ns == 2 {
                    ANCHOR_TABLE2[partition_idx]
                } else {
                    ANCHOR_TABLE3A[partition_idx]
                }),
                2 => usize::from(ANCHOR_TABLE3B[partition_idx]),
                _ => 0,
            }
        }

        fn color_index(
            &self,
            mode: &Mode,
            is_anchor: bool,
            index_bit_offset: &mut i32,
        ) -> IndexInfo {
            // ARB_texture_compression_bptc states:
            // "The index value for interpolating color comes from the secondary
            // index for the texel if the format has an index selection bit and its
            // value is one and from the primary index otherwise.""
            let idx = self.get(mode.index_selection());
            debug_assert!(idx <= 1);
            let secondary = idx == 1;
            self.read_index(mode, secondary, is_anchor, index_bit_offset)
        }

        fn alpha_index(
            &self,
            mode: &Mode,
            is_anchor: bool,
            index_bit_offset: &mut i32,
        ) -> IndexInfo {
            // ARB_texture_compression_bptc states:
            // "The alpha index comes from the secondary index if the block has a
            // secondary index and the block either doesn't have an index selection
            // bit or that bit is zero and the primary index otherwise."
            let idx = self.get(mode.index_selection());
            debug_assert!(idx <= 1);
            let secondary = (mode.ib2 != 0) && (idx == 0);
            self.read_index(mode, secondary, is_anchor, index_bit_offset)
        }

        /// The lines that `colorIndex` and `alphaIndex` share.
        fn read_index(
            &self,
            mode: &Mode,
            secondary: bool,
            is_anchor: bool,
            index_bit_offset: &mut i32,
        ) -> IndexInfo {
            let num_bits = if secondary { mode.ib2 } else { mode.ib };
            let num_read_bits = num_bits - i32::from(is_anchor);
            let value = self.get(if secondary {
                mode.secondary_index(*index_bit_offset, num_read_bits)
            } else {
                mode.primary_index(*index_bit_offset, num_read_bits)
            });
            *index_bit_offset += num_read_bits;
            IndexInfo { value, num_bits }
        }
    }
}

const R8_BPP: usize = 1; // The amount of bytes per pixel in R8
const R8G8_BPP: usize = 2; // The amount of bytes per pixel in R8G8
const R8G8B8A8_BPP: usize = 4; // The amount of bytes per pixel in R8G8B8A8
const R16G16B16A16_BPP: usize = 8; // The amount of bytes per pixel in R16G16B16

/// Decodes a BC1 encoded image to R8G8B8A8
pub fn decode_bc1(src: &[u8], dst: &mut [u8], x: usize, y: usize, width: usize, height: usize) {
    let color = BcColor::new(src);
    let pitch = R8G8B8A8_BPP * width;
    color.decode(dst, x, y, width, height, pitch, R8G8B8A8_BPP, true, false);
}

/// Decodes a BC2 encoded image to R8G8B8A8
pub fn decode_bc2(src: &[u8], dst: &mut [u8], x: usize, y: usize, width: usize, height: usize) {
    let alpha = BcAlpha::new(src);
    let color = BcColor::new(&src[8..]);
    let pitch = R8G8B8A8_BPP * width;
    color.decode(dst, x, y, width, height, pitch, R8G8B8A8_BPP, false, true);
    alpha.decode(dst, x, y, width, height, pitch, R8G8B8A8_BPP);
}

/// Decodes a BC3 encoded image to R8G8B8A8
pub fn decode_bc3(src: &[u8], dst: &mut [u8], x: usize, y: usize, width: usize, height: usize) {
    let alpha = BcChannel::new(src);
    let color = BcColor::new(&src[8..]);
    let pitch = R8G8B8A8_BPP * width;
    color.decode(dst, x, y, width, height, pitch, R8G8B8A8_BPP, false, true);
    alpha.decode(dst, x, y, width, height, pitch, R8G8B8A8_BPP, 3, false);
}

/// Decodes a BC4 encoded image to R8
pub fn decode_bc4(
    src: &[u8],
    dst: &mut [u8],
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    is_signed: bool,
) {
    let red = BcChannel::new(src);
    let pitch = R8_BPP * width;
    red.decode(dst, x, y, width, height, pitch, R8_BPP, 0, is_signed);
}

/// Decodes a BC5 encoded image to R8G8
pub fn decode_bc5(
    src: &[u8],
    dst: &mut [u8],
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    is_signed: bool,
) {
    let red = BcChannel::new(src);
    let green = BcChannel::new(&src[8..]);
    let pitch = R8G8_BPP * width;
    red.decode(dst, x, y, width, height, pitch, R8G8_BPP, 0, is_signed);
    green.decode(dst, x, y, width, height, pitch, R8G8_BPP, 1, is_signed);
}

/// Decodes a BC6 encoded image to R16G16B16A16
pub fn decode_bc6(
    src: &[u8],
    dst: &mut [u8],
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    is_signed: bool,
) {
    let block = bc6h::Block::new(src);
    let pitch = R16G16B16A16_BPP * width;
    block.decode(dst, x, y, width, height, pitch, R16G16B16A16_BPP, is_signed);
}

/// Decodes a BC7 encoded image to R8G8B8A8
pub fn decode_bc7(src: &[u8], dst: &mut [u8], x: usize, y: usize, width: usize, height: usize) {
    let block = bc7::Block::new(src);
    let pitch = R8G8B8A8_BPP * width;
    block.decode(dst, x, y, width, height, pitch);
}
