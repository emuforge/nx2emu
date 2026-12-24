//! `video_core/textures/texture` (.h and .cpp) of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! The bit fields of the two descriptors are methods with the fields' names. They are hashed by their words, and not with
//! CityHash64.

use crate::common::settings::{self, AnisotropyMode};
use crate::register_enum;

register_enum! {
    pub struct TextureFormat {
        R32G32B32A32 = 0x01,
        R32G32B32 = 0x02,
        R16G16B16A16 = 0x03,
        R32G32 = 0x04,
        R32B24G8 = 0x05,
        ETC2_RGB = 0x06,
        X8B8G8R8 = 0x07,
        A8B8G8R8 = 0x08,
        A2B10G10R10 = 0x09,
        ETC2_RGB_PTA = 0x0a,
        ETC2_RGBA = 0x0b,
        R16G16 = 0x0c,
        G8R24 = 0x0d,
        G24R8 = 0x0e,
        R32 = 0x0f,
        BC6H_S16 = 0x10,
        BC6H_U16 = 0x11,
        A4B4G4R4 = 0x12,
        A5B5G5R1 = 0x13,
        A1B5G5R5 = 0x14,
        B5G6R5 = 0x15,
        B6G5R5 = 0x16,
        BC7U = 0x17,
        G8R8 = 0x18,
        EAC = 0x19,
        EACX2 = 0x1a,
        R16 = 0x1b,
        Y8_VIDEO = 0x1c,
        R8 = 0x1d,
        G4R4 = 0x1e,
        R1 = 0x1f,
        E5B9G9R9 = 0x20,
        B10G11R11 = 0x21,
        G8B8G8R8 = 0x22,
        B8G8R8G8 = 0x23,
        DXT1 = 0x24,
        DXT23 = 0x25,
        DXT45 = 0x26,
        DXN1 = 0x27,
        DXN2 = 0x28,
        Z24S8 = 0x29,
        X8Z24 = 0x2a,
        S8Z24 = 0x2b,
        X4V4Z24__COV4R4V = 0x2c,
        X4V4Z24__COV8R8V = 0x2d,
        V8Z24__COV4R12V = 0x2e,
        Z32 = 0x2f,
        Z32_X24S8 = 0x30,
        X8Z24_X20V4S8__COV4R4V = 0x31,
        X8Z24_X20V4S8__COV8R8V = 0x32,
        Z32_X20V4X8__COV4R4V = 0x33,
        Z32_X20V4X8__COV8R8V = 0x34,
        Z32_X20V4S8__COV4R4V = 0x35,
        Z32_X20V4S8__COV8R8V = 0x36,
        X8Z24_X16V8S8__COV4R12V = 0x37,
        Z32_X16V8X8__COV4R12V = 0x38,
        Z32_X16V8S8__COV4R12V = 0x39,
        Z16 = 0x3a,
        V8Z24__COV8R24V = 0x3b,
        X8Z24_X16V8S8__COV8R24V = 0x3c,
        Z32_X16V8X8__COV8R24V = 0x3d,
        Z32_X16V8S8__COV8R24V = 0x3e,
        ASTC_2D_4X4 = 0x40,
        ASTC_2D_5X5 = 0x41,
        ASTC_2D_6X6 = 0x42,
        ASTC_2D_8X8 = 0x44,
        ASTC_2D_10X10 = 0x45,
        ASTC_2D_12X12 = 0x46,
        ASTC_2D_5X4 = 0x50,
        ASTC_2D_6X5 = 0x51,
        ASTC_2D_8X6 = 0x52,
        ASTC_2D_10X8 = 0x53,
        ASTC_2D_12X10 = 0x54,
        ASTC_2D_8X5 = 0x55,
        ASTC_2D_10X5 = 0x56,
        ASTC_2D_10X6 = 0x57,
    }
}

register_enum! {
    pub struct TextureType {
        Texture1D = 0,
        Texture2D = 1,
        Texture3D = 2,
        TextureCubemap = 3,
        Texture1DArray = 4,
        Texture2DArray = 5,
        Texture1DBuffer = 6,
        Texture2DNoMipmap = 7,
        TextureCubeArray = 8,
    }
}

register_enum! {
    pub struct TICHeaderVersion {
        OneDBuffer = 0,
        PitchColorKey = 1,
        Pitch = 2,
        BlockLinear = 3,
        BlockLinearColorKey = 4,
    }
}

register_enum! {
    pub struct ComponentType {
        SNORM = 1,
        UNORM = 2,
        SINT = 3,
        UINT = 4,
        SNORM_FORCE_FP16 = 5,
        UNORM_FORCE_FP16 = 6,
        FLOAT = 7,
    }
}

register_enum! {
    pub struct SwizzleSource {
        Zero = 0,
        R = 2,
        G = 3,
        B = 4,
        A = 5,
        OneInt = 6,
        OneFloat = 7,
    }
}

register_enum! {
    pub struct MsaaMode {
        Msaa1x1 = 0,
        Msaa2x1 = 1,
        Msaa2x2 = 2,
        Msaa4x2 = 3,
        Msaa4x2_D3D = 4,
        Msaa2x1_D3D = 5,
        Msaa4x4 = 6,
        Msaa2x2_VC4 = 8,
        Msaa2x2_VC12 = 9,
        Msaa4x2_VC8 = 10,
        Msaa4x2_VC24 = 11,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct TextureHandle {
    pub raw: u32,
}

impl TextureHandle {
    pub const fn new(raw: u32) -> Self {
        Self { raw }
    }
    pub const fn tic_id(self) -> u32 {
        self.raw & 0xf_ffff
    }
    pub const fn tsc_id(self) -> u32 {
        self.raw >> 20
    }
}

pub const fn texture_pair(raw: u32, via_header_index: bool) -> (u32, u32) {
    if via_header_index {
        (raw, raw)
    } else {
        let handle = TextureHandle::new(raw);
        (handle.tic_id(), handle.tsc_id())
    }
}

/// `TextureHeaderIndex` without `byte_offsets`: C++ reads the index of one title, by its program ID, as a byte offset
/// (UsesHeaderByteOffsetHandles and TextureHeaderIndex, texture.h:178-193). That is left out.
pub const fn texture_header_index(index: u32, _limit: u32) -> u32 {
    index
}

macro_rules! bit_fields {
    ($($word:expr, $offset:expr, $bits:expr, $name:ident;)*) => {
        $(pub const fn $name(&self) -> u32 {
            (self.word($word) >> $offset) & ((1u64 << $bits) - 1) as u32
        })*
    };
}

macro_rules! enum_fields {
    ($($word:expr, $offset:expr, $bits:expr, $name:ident: $type:ident;)*) => {
        $(pub const fn $name(&self) -> $type {
            $type((self.word($word) >> $offset) & ((1u64 << $bits) - 1) as u32)
        })*
    };
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct TICEntry {
    pub raw: [u64; 4],
}

impl TICEntry {
    pub const fn word(&self, index: usize) -> u32 {
        (self.raw[index / 2] >> (index % 2 * 32)) as u32
    }

    /// `Assign` of a bit field.
    pub const fn assign(&mut self, word: usize, offset: u32, bits: u32, value: u32) {
        let shift = (word % 2) as u32 * 32 + offset;
        let mask = ((1u64 << bits) - 1) << shift;
        self.raw[word / 2] = self.raw[word / 2] & !mask | ((value as u64) << shift) & mask;
    }

    enum_fields! {
        0, 0, 7, format: TextureFormat;
        0, 7, 3, r_type: ComponentType;
        0, 10, 3, g_type: ComponentType;
        0, 13, 3, b_type: ComponentType;
        0, 16, 3, a_type: ComponentType;
        0, 19, 3, x_source: SwizzleSource;
        0, 22, 3, y_source: SwizzleSource;
        0, 25, 3, z_source: SwizzleSource;
        0, 28, 3, w_source: SwizzleSource;
        2, 21, 3, header_version: TICHeaderVersion;
        4, 23, 4, texture_type: TextureType;
        7, 8, 4, msaa_mode: MsaaMode;
    }

    bit_fields! {
        1, 0, 32, address_low;
        2, 0, 16, address_high;
        2, 16, 5, layer_base_3_7;
        2, 24, 1, load_store_hint;
        2, 25, 4, view_coherency_hash;
        2, 29, 3, layer_base_8_10;
        3, 0, 3, block_width;
        3, 3, 3, block_height;
        3, 6, 3, block_depth;
        3, 10, 3, tile_width_spacing;
        3, 0, 16, pitch_high;
        3, 26, 1, use_header_opt_control;
        3, 27, 1, depth_texture;
        3, 28, 4, max_mip_level;
        3, 0, 16, buffer_high_width_minus_one;
        4, 0, 16, width_minus_one;
        4, 16, 3, layer_base_0_2;
        4, 22, 1, srgb_conversion;
        4, 29, 3, border_size;
        4, 0, 16, buffer_low_width_minus_one;
        5, 0, 16, height_minus_1;
        5, 16, 14, depth_minus_1;
        5, 30, 1, is_sparse;
        5, 31, 1, normalized_coords;
        6, 6, 13, mip_lod_bias;
        6, 27, 3, max_anisotropy;
        7, 0, 4, res_min_mip_level;
        7, 4, 4, res_max_mip_level;
        7, 12, 12, min_lod_clamp;
    }

    pub const fn assign_layer_base_0_2(&mut self, value: u32) {
        self.assign(4, 16, 3, value);
    }
    pub const fn assign_layer_base_3_7(&mut self, value: u32) {
        self.assign(2, 16, 5, value);
    }
    pub const fn assign_layer_base_8_10(&mut self, value: u32) {
        self.assign(2, 29, 3, value);
    }

    pub const fn address(&self) -> u64 {
        (self.address_high() as u64) << 32 | self.address_low() as u64
    }

    pub const fn pitch(&self) -> u32 {
        // The pitch value is 21 bits, and is 32B aligned.
        self.pitch_high() << 5
    }

    pub const fn width(&self) -> u32 {
        if self.header_version().0 != TICHeaderVersion::OneDBuffer.0 {
            return self.width_minus_one() + 1;
        }
        (self.buffer_high_width_minus_one() << 16 | self.buffer_low_width_minus_one())
            .wrapping_add(1)
    }

    pub const fn height(&self) -> u32 {
        self.height_minus_1() + 1
    }

    pub const fn depth(&self) -> u32 {
        self.depth_minus_1() + 1
    }

    pub const fn base_layer(&self) -> u32 {
        self.layer_base_0_2() | self.layer_base_3_7() << 3 | self.layer_base_8_10() << 8
    }

    pub const fn is_block_linear(&self) -> bool {
        matches!(
            self.header_version(),
            TICHeaderVersion::BlockLinear | TICHeaderVersion::BlockLinearColorKey
        )
    }

    pub const fn is_pitch_linear(&self) -> bool {
        matches!(self.header_version(), TICHeaderVersion::Pitch | TICHeaderVersion::PitchColorKey)
    }

    pub const fn is_buffer(&self) -> bool {
        self.header_version().0 == TICHeaderVersion::OneDBuffer.0
    }
}

register_enum! {
    pub struct WrapMode {
        Wrap = 0,
        Mirror = 1,
        ClampToEdge = 2,
        Border = 3,
        Clamp = 4,
        MirrorOnceClampToEdge = 5,
        MirrorOnceBorder = 6,
        MirrorOnceClampOGL = 7,
    }
}

register_enum! {
    pub struct DepthCompareFunc {
        Never = 0,
        Less = 1,
        Equal = 2,
        LessEqual = 3,
        Greater = 4,
        NotEqual = 5,
        GreaterEqual = 6,
        Always = 7,
    }
}

register_enum! {
    pub struct TextureFilter {
        Nearest = 1,
        Linear = 2,
    }
}

register_enum! {
    pub struct TextureMipmapFilter {
        None = 1,
        Nearest = 2,
        Linear = 3,
    }
}

register_enum! {
    pub struct SamplerReduction {
        WeightedAverage = 0,
        Min = 1,
        Max = 2,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Anisotropy {
    Default,
    Filter2x,
    Filter4x,
    Filter8x,
    Filter16x,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct TSCEntry {
    pub raw: [u64; 4],
}

impl TSCEntry {
    pub const fn word(&self, index: usize) -> u32 {
        (self.raw[index / 2] >> (index % 2 * 32)) as u32
    }

    /// `Assign` of a bit field.
    pub const fn assign(&mut self, word: usize, offset: u32, bits: u32, value: u32) {
        let shift = (word % 2) as u32 * 32 + offset;
        let mask = ((1u64 << bits) - 1) << shift;
        self.raw[word / 2] = self.raw[word / 2] & !mask | ((value as u64) << shift) & mask;
    }

    enum_fields! {
        0, 0, 3, wrap_u: WrapMode;
        0, 3, 3, wrap_v: WrapMode;
        0, 6, 3, wrap_p: WrapMode;
        0, 10, 3, depth_compare_func: DepthCompareFunc;
        1, 0, 2, mag_filter: TextureFilter;
        1, 4, 2, min_filter: TextureFilter;
        1, 6, 2, mipmap_filter: TextureMipmapFilter;
        1, 10, 2, reduction_filter: SamplerReduction;
    }

    bit_fields! {
        0, 9, 1, depth_compare_enabled;
        0, 13, 1, srgb_conversion;
        0, 20, 3, max_anisotropy_field;
        1, 8, 1, cubemap_anisotropy;
        1, 9, 1, cubemap_interface_filtering;
        1, 12, 13, mip_lod_bias;
        1, 25, 1, float_coord_normalization;
        1, 26, 5, trilin_opt;
        2, 0, 12, min_lod_clamp;
        2, 12, 12, max_lod_clamp;
        2, 24, 8, srgb_border_color_r;
        3, 12, 8, srgb_border_color_g;
        3, 20, 8, srgb_border_color_b;
    }

    pub const fn assign_mag_filter(&mut self, value: TextureFilter) {
        self.assign(1, 0, 2, value.0);
    }
    pub const fn assign_min_filter(&mut self, value: TextureFilter) {
        self.assign(1, 4, 2, value.0);
    }
    pub const fn assign_mipmap_filter(&mut self, value: TextureMipmapFilter) {
        self.assign(1, 6, 2, value.0);
    }
    pub const fn assign_cubemap_anisotropy(&mut self, value: u32) {
        self.assign(1, 8, 1, value);
    }

    pub fn border_color(&self) -> [f32; 4] {
        std::array::from_fn(|index| f32::from_bits(self.word(4 + index)))
    }

    pub fn srgb_border_color(&self) -> [f32; 4] {
        [
            srgb_to_linear(self.srgb_border_color_r()),
            srgb_to_linear(self.srgb_border_color_g()),
            srgb_to_linear(self.srgb_border_color_b()),
            f32::from_bits(self.word(7)),
        ]
    }

    /// `MaxAnisotropy()`. The bit field `max_anisotropy` is [`TSCEntry::max_anisotropy_field`].
    pub fn max_anisotropy(&self) -> f32 {
        let is_suitable_mipmap_filter = self.mipmap_filter() != TextureMipmapFilter::None;
        let has_regular_lods = self.min_lod_clamp() == 0 && self.max_lod_clamp() >= 256;
        let is_bilinear_filter = self.min_filter() == TextureFilter::Linear
            && self.reduction_filter() == SamplerReduction::WeightedAverage;
        if self.max_anisotropy_field() == 0
            && (!is_suitable_mipmap_filter
                || !has_regular_lods
                || !is_bilinear_filter
                || self.depth_compare_enabled() != 0)
        {
            return 1.0;
        }

        let mut added_anisotropic = 0i32;
        let anisotropic_settings = settings::values.max_anisotropy;
        match anisotropic_settings {
            AnisotropyMode::Default
            | AnisotropyMode::X2
            | AnisotropyMode::X4
            | AnisotropyMode::X8
            | AnisotropyMode::X16 => added_anisotropic = anisotropic_settings as i32 - 1,
            AnisotropyMode::Automatic => {
                let resolution_info = &settings::values.resolution_info;
                let resolution_scale = resolution_info.up_scale >> resolution_info.down_shift;
                if resolution_scale > 1 {
                    added_anisotropic = (resolution_scale - 1) as i32;
                }
            }
        }
        (1u32 << (self.max_anisotropy_field() as i32 + added_anisotropic)) as f32
    }

    pub fn min_lod(&self) -> f32 {
        self.min_lod_clamp() as f32 / 256.0
    }

    pub fn max_lod(&self) -> f32 {
        self.max_lod_clamp() as f32 / 256.0
    }

    pub fn lod_bias(&self) -> f32 {
        // Sign extend the 13-bit value.
        const MASK: u32 = 1 << (13 - 1);
        ((self.mip_lod_bias() ^ MASK).wrapping_sub(MASK)) as i32 as f32 / 256.0
    }
}

fn srgb_to_linear(value: u32) -> f32 {
    let encoded = value as f32 / 255.0;
    if encoded <= 0.04045 {
        return encoded / 12.92;
    }
    ((encoded + 0.055) / 1.055).powf(2.4)
}
