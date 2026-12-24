//! `video_core/compatible_formats` (.h and .cpp) of Lichii.
//!
//! SPDX-License-Identifier: GPL-2.0-or-later

use crate::surface::{MAX_PIXEL_FORMAT, PixelFormat};

type Table = [[u64; 2]; MAX_PIXEL_FORMAT];

// Compatibility table taken from Table 3.X.2 in:
// https://www.khronos.org/registry/OpenGL/extensions/ARB/ARB_texture_view.txt
const VIEW_CLASS_128_BITS: &[PixelFormat] = &[
    PixelFormat::R32G32B32A32_FLOAT,
    PixelFormat::R32G32B32A32_UINT,
    PixelFormat::R32G32B32A32_SINT,
];

const VIEW_CLASS_96_BITS: &[PixelFormat] = &[
    PixelFormat::R32G32B32_FLOAT,
];

const VIEW_CLASS_64_BITS: &[PixelFormat] = &[
    PixelFormat::R32G32_FLOAT,
    PixelFormat::R32G32_UINT,
    PixelFormat::R32G32_SINT,
    PixelFormat::R16G16B16A16_FLOAT,
    PixelFormat::R16G16B16A16_UNORM,
    PixelFormat::R16G16B16A16_SNORM,
    PixelFormat::R16G16B16A16_UINT,
    PixelFormat::R16G16B16A16_SINT,
];

// TODO: How should we handle 48 bits?
const VIEW_CLASS_32_BITS: &[PixelFormat] = &[
    PixelFormat::R16G16_FLOAT,
    PixelFormat::B10G11R11_FLOAT,
    PixelFormat::R32_FLOAT,
    PixelFormat::A2B10G10R10_UNORM,
    PixelFormat::R16G16_UINT,
    PixelFormat::R32_UINT,
    PixelFormat::R16G16_SINT,
    PixelFormat::R32_SINT,
    PixelFormat::A8B8G8R8_UNORM,
    PixelFormat::R16G16_UNORM,
    PixelFormat::A8B8G8R8_SNORM,
    PixelFormat::R16G16_SNORM,
    PixelFormat::A8B8G8R8_SRGB,
    PixelFormat::E5B9G9R9_FLOAT,
    PixelFormat::B8G8R8A8_UNORM,
    PixelFormat::B8G8R8A8_SRGB,
    PixelFormat::A8B8G8R8_UINT,
    PixelFormat::A8B8G8R8_SINT,
    PixelFormat::A2B10G10R10_UINT,
];

const VIEW_CLASS_32_BITS_NO_BGR: &[PixelFormat] = &[
    PixelFormat::R16G16_FLOAT,
    PixelFormat::B10G11R11_FLOAT,
    PixelFormat::R32_FLOAT,
    PixelFormat::A2B10G10R10_UNORM,
    PixelFormat::R16G16_UINT,
    PixelFormat::R32_UINT,
    PixelFormat::R16G16_SINT,
    PixelFormat::R32_SINT,
    PixelFormat::A8B8G8R8_UNORM,
    PixelFormat::R16G16_UNORM,
    PixelFormat::A8B8G8R8_SNORM,
    PixelFormat::R16G16_SNORM,
    PixelFormat::A8B8G8R8_SRGB,
    PixelFormat::E5B9G9R9_FLOAT,
    PixelFormat::A8B8G8R8_UINT,
    PixelFormat::A8B8G8R8_SINT,
    PixelFormat::A2B10G10R10_UINT,
];

// TODO: How should we handle 24 bits?
const VIEW_CLASS_16_BITS: &[PixelFormat] = &[
    PixelFormat::R16_FLOAT,
    PixelFormat::R8G8_UINT,
    PixelFormat::R16_UINT,
    PixelFormat::R16_SINT,
    PixelFormat::R8G8_UNORM,
    PixelFormat::R16_UNORM,
    PixelFormat::R8G8_SNORM,
    PixelFormat::R16_SNORM,
    PixelFormat::R8G8_SINT,
];

const VIEW_CLASS_8_BITS: &[PixelFormat] = &[
    PixelFormat::R8_UINT,
    PixelFormat::R8_UNORM,
    PixelFormat::R8_SINT,
    PixelFormat::R8_SNORM,
];

const VIEW_CLASS_RGTC1_RED: &[PixelFormat] = &[
    PixelFormat::BC4_UNORM,
    PixelFormat::BC4_SNORM,
];

const VIEW_CLASS_RGTC2_RG: &[PixelFormat] = &[
    PixelFormat::BC5_UNORM,
    PixelFormat::BC5_SNORM,
];

const VIEW_CLASS_BPTC_UNORM: &[PixelFormat] = &[
    PixelFormat::BC7_UNORM,
    PixelFormat::BC7_SRGB,
];

const VIEW_CLASS_BPTC_FLOAT: &[PixelFormat] = &[
    PixelFormat::BC6H_SFLOAT,
    PixelFormat::BC6H_UFLOAT,
];

const VIEW_CLASS_ASTC_4X4_RGBA: &[PixelFormat] = &[
    PixelFormat::ASTC_2D_4X4_UNORM,
    PixelFormat::ASTC_2D_4X4_SRGB,
];

const VIEW_CLASS_ASTC_5X4_RGBA: &[PixelFormat] = &[
    PixelFormat::ASTC_2D_5X4_UNORM,
    PixelFormat::ASTC_2D_5X4_SRGB,
];

const VIEW_CLASS_ASTC_5X5_RGBA: &[PixelFormat] = &[
    PixelFormat::ASTC_2D_5X5_UNORM,
    PixelFormat::ASTC_2D_5X5_SRGB,
];

const VIEW_CLASS_ASTC_6X5_RGBA: &[PixelFormat] = &[
    PixelFormat::ASTC_2D_6X5_UNORM,
    PixelFormat::ASTC_2D_6X5_SRGB,
];

const VIEW_CLASS_ASTC_6X6_RGBA: &[PixelFormat] = &[
    PixelFormat::ASTC_2D_6X6_UNORM,
    PixelFormat::ASTC_2D_6X6_SRGB,
];

const VIEW_CLASS_ASTC_8X5_RGBA: &[PixelFormat] = &[
    PixelFormat::ASTC_2D_8X5_UNORM,
    PixelFormat::ASTC_2D_8X5_SRGB,
];

const VIEW_CLASS_ASTC_8X8_RGBA: &[PixelFormat] = &[
    PixelFormat::ASTC_2D_8X8_UNORM,
    PixelFormat::ASTC_2D_8X8_SRGB,
];

const VIEW_CLASS_ASTC_10X5_RGBA: &[PixelFormat] = &[
    PixelFormat::ASTC_2D_10X5_UNORM,
    PixelFormat::ASTC_2D_10X5_SRGB,
];

const VIEW_CLASS_ASTC_10X6_RGBA: &[PixelFormat] = &[
    PixelFormat::ASTC_2D_10X6_UNORM,
    PixelFormat::ASTC_2D_10X6_SRGB,
];

const VIEW_CLASS_ASTC_10X8_RGBA: &[PixelFormat] = &[
    PixelFormat::ASTC_2D_10X8_UNORM,
    PixelFormat::ASTC_2D_10X8_SRGB,
];

const VIEW_CLASS_ASTC_10X10_RGBA: &[PixelFormat] = &[
    PixelFormat::ASTC_2D_10X10_UNORM,
    PixelFormat::ASTC_2D_10X10_SRGB,
];

const VIEW_CLASS_ASTC_12X10_RGBA: &[PixelFormat] = &[
    PixelFormat::ASTC_2D_12X10_UNORM,
    PixelFormat::ASTC_2D_12X10_SRGB,
];

const VIEW_CLASS_ASTC_12X12_RGBA: &[PixelFormat] = &[
    PixelFormat::ASTC_2D_12X12_UNORM,
    PixelFormat::ASTC_2D_12X12_SRGB,
];

// Compatibility table taken from Table 4.X.1 in:
// https://www.khronos.org/registry/OpenGL/extensions/ARB/ARB_copy_image.txt
const COPY_CLASS_128_BITS: &[PixelFormat] = &[
    PixelFormat::R32G32B32A32_UINT,
    PixelFormat::R32G32B32A32_FLOAT,
    PixelFormat::R32G32B32A32_SINT,
    PixelFormat::BC2_UNORM,
    PixelFormat::BC2_SRGB,
    PixelFormat::BC3_UNORM,
    PixelFormat::BC3_SRGB,
    PixelFormat::BC5_UNORM,
    PixelFormat::BC5_SNORM,
    PixelFormat::BC7_UNORM,
    PixelFormat::BC7_SRGB,
    PixelFormat::BC6H_SFLOAT,
    PixelFormat::BC6H_UFLOAT,
];

const COPY_CLASS_64_BITS: &[PixelFormat] = &[
    PixelFormat::R16G16B16A16_FLOAT,
    PixelFormat::R16G16B16A16_UINT,
    PixelFormat::R16G16B16A16_UNORM,
    PixelFormat::R16G16B16A16_SNORM,
    PixelFormat::R16G16B16A16_SINT,
    PixelFormat::R32G32_UINT,
    PixelFormat::R32G32_FLOAT,
    PixelFormat::R32G32_SINT,
    PixelFormat::BC1_RGBA_UNORM,
    PixelFormat::BC1_RGBA_SRGB,
];

const fn enable(table: &mut Table, format_a: usize, format_b: usize) {
    table[format_a][format_b / 64] |= 1 << (format_b % 64);
    table[format_b][format_a / 64] |= 1 << (format_a % 64);
}

const fn enable_range(table: &mut Table, range: &[PixelFormat]) {
    let mut a = 0;
    while a < range.len() {
        let mut b = a;
        while b < range.len() {
            enable(table, range[a] as usize, range[b] as usize);
            b += 1;
        }
        a += 1;
    }
}

const fn is_supported(table: &Table, format_a: PixelFormat, format_b: PixelFormat) -> bool {
    let a = format_a as usize;
    let b = format_b as usize;
    (table[a][b / 64] >> (b % 64)) & 1 != 0
}

const fn make_view_table() -> Table {
    let mut view = [[0; 2]; MAX_PIXEL_FORMAT];
    let mut i = 0;
    while i < MAX_PIXEL_FORMAT {
        // Identity is allowed
        enable(&mut view, i, i);
        i += 1;
    }
    enable_range(&mut view, VIEW_CLASS_128_BITS);
    enable_range(&mut view, VIEW_CLASS_96_BITS);
    enable_range(&mut view, VIEW_CLASS_64_BITS);
    enable_range(&mut view, VIEW_CLASS_16_BITS);
    enable_range(&mut view, VIEW_CLASS_8_BITS);
    enable_range(&mut view, VIEW_CLASS_RGTC1_RED);
    enable_range(&mut view, VIEW_CLASS_RGTC2_RG);
    enable_range(&mut view, VIEW_CLASS_BPTC_UNORM);
    enable_range(&mut view, VIEW_CLASS_BPTC_FLOAT);
    enable_range(&mut view, VIEW_CLASS_ASTC_4X4_RGBA);
    enable_range(&mut view, VIEW_CLASS_ASTC_5X4_RGBA);
    enable_range(&mut view, VIEW_CLASS_ASTC_5X5_RGBA);
    enable_range(&mut view, VIEW_CLASS_ASTC_6X5_RGBA);
    enable_range(&mut view, VIEW_CLASS_ASTC_6X6_RGBA);
    enable_range(&mut view, VIEW_CLASS_ASTC_8X5_RGBA);
    enable_range(&mut view, VIEW_CLASS_ASTC_8X8_RGBA);
    enable_range(&mut view, VIEW_CLASS_ASTC_10X5_RGBA);
    enable_range(&mut view, VIEW_CLASS_ASTC_10X6_RGBA);
    enable_range(&mut view, VIEW_CLASS_ASTC_10X8_RGBA);
    enable_range(&mut view, VIEW_CLASS_ASTC_10X10_RGBA);
    enable_range(&mut view, VIEW_CLASS_ASTC_12X10_RGBA);
    enable_range(&mut view, VIEW_CLASS_ASTC_12X12_RGBA);
    view
}

const fn make_copy_table() -> Table {
    let mut copy = make_view_table();
    enable_range(&mut copy, COPY_CLASS_128_BITS);
    enable_range(&mut copy, COPY_CLASS_64_BITS);
    copy
}

const fn make_native_bgr_view_table() -> Table {
    let mut copy = make_view_table();
    enable_range(&mut copy, VIEW_CLASS_32_BITS);
    copy
}

const fn make_non_native_bgr_view_table() -> Table {
    let mut copy = make_view_table();
    enable_range(&mut copy, VIEW_CLASS_32_BITS_NO_BGR);
    copy
}

const fn make_native_bgr_copy_table() -> Table {
    let mut copy = make_copy_table();
    enable_range(&mut copy, VIEW_CLASS_32_BITS);
    copy
}

const fn make_non_native_bgr_copy_table() -> Table {
    let mut copy = make_copy_table();
    enable_range(&mut copy, VIEW_CLASS_32_BITS);
    copy
}

pub fn is_view_compatible(
    format_a: PixelFormat,
    format_b: PixelFormat,
    broken_views: bool,
    native_bgr: bool,
) -> bool {
    if format_a == format_b {
        return true;
    }
    if broken_views {
        // If format views are broken, only accept formats that are identical.
        return format_a == format_b;
    }
    static BGR_TABLE: Table = make_native_bgr_view_table();
    static NO_BGR_TABLE: Table = make_non_native_bgr_view_table();
    is_supported(if native_bgr { &BGR_TABLE } else { &NO_BGR_TABLE }, format_a, format_b)
}

pub fn is_copy_compatible(format_a: PixelFormat, format_b: PixelFormat, native_bgr: bool) -> bool {
    if format_a == format_b {
        return true;
    }
    static BGR_TABLE: Table = make_native_bgr_copy_table();
    static NO_BGR_TABLE: Table = make_non_native_bgr_copy_table();
    is_supported(if native_bgr { &BGR_TABLE } else { &NO_BGR_TABLE }, format_a, format_b)
}
