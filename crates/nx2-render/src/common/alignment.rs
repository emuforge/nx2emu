//! `common/alignment.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-FileCopyrightText: 2014 Jannik Vogel <email@jannikvogel.de>
//! SPDX-License-Identifier: GPL-3.0-or-later AND CC0-1.0
//!
//! The templates are written for `u32`, `u64` and `usize`.

macro_rules! alignment {
    ($($t:ident),*) => {$(
        pub mod $t {
            pub const fn align_up(value: $t, size: usize) -> $t {
                let modulo = value % size as $t;
                let value = value - modulo;
                if modulo == 0 { value } else { value.wrapping_add(size as $t) }
            }
            pub const fn align_up_log2(value: $t, align_log2: usize) -> $t {
                (((value as u64).wrapping_add((1u64 << align_log2) - 1)) >> align_log2 << align_log2) as $t
            }
            pub const fn align_down(value: $t, size: usize) -> $t {
                value - value % size as $t
            }
            pub const fn is_aligned(value: $t, alignment: usize) -> bool {
                value & (alignment as $t).wrapping_sub(1) == 0
            }
            pub const fn divide_up(x: $t, y: $t) -> $t {
                (x + (y - 1)) / y
            }
        }
    )*};
}

alignment!(u32, u64, usize);

pub use self::u32::{align_down, align_up, align_up_log2, divide_up, is_aligned};
