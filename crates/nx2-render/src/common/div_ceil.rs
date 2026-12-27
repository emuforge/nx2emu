//! `common/div_ceil.h` (upstream reference).
//!
//! SPDX-License-Identifier: GPL-2.0-or-later

/// Ceiled integer division.
pub const fn div_ceil(number: u32, divisor: u32) -> u32 {
    number.wrapping_add(divisor).wrapping_sub(1) / divisor
}

/// Ceiled integer division, of 64 bits.
pub const fn div_ceil_u64(number: u64, divisor: u64) -> u64 {
    number.wrapping_add(divisor).wrapping_sub(1) / divisor
}

/// Ceiled integer division with logarithmic divisor in base 2
pub const fn div_ceil_log2(value: u32, alignment_log2: u32) -> u32 {
    value.wrapping_add(1 << alignment_log2).wrapping_sub(1) >> alignment_log2
}
