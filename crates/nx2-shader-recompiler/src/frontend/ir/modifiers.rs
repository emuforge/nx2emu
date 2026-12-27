//! IR instruction flag modifiers (ported from upstream `frontend/ir/modifiers.h`).

use crate::shader_info::{ImageFormat, TextureType};

/// Floating-point denorm flush / NaN propagation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum FmzMode {
    #[default]
    DontCare = 0,
    FTZ = 1,
    FMZ = 2,
    None = 3,
}

impl FmzMode {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 3 {
            0 => Self::DontCare,
            1 => Self::FTZ,
            2 => Self::FMZ,
            _ => Self::None,
        }
    }
}

/// Floating-point rounding mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum FpRounding {
    #[default]
    DontCare = 0,
    RN = 1,
    RM = 2,
    RP = 3,
    RZ = 4,
}

impl FpRounding {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::RN,
            2 => Self::RM,
            3 => Self::RP,
            4 => Self::RZ,
            _ => Self::DontCare,
        }
    }
}

/// Floating-point instruction control flags packed into `Inst::flags: u32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FpControl {
    pub no_contraction: bool,
    pub rounding: FpRounding,
    pub fmz_mode: FmzMode,
}

impl FpControl {
    /// Packs into the `u32` flags word.
    #[must_use]
    pub const fn to_raw(self) -> u32 {
        (self.no_contraction as u32)
            | ((self.rounding as u32) << 8)
            | ((self.fmz_mode as u32) << 16)
    }

    /// Unpacks from the `u32` flags word.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self {
            no_contraction: (raw & 0xff) != 0,
            rounding: FpRounding::from_u8(((raw >> 8) & 0xff) as u8),
            fmz_mode: FmzMode::from_u8(((raw >> 16) & 0xff) as u8),
        }
    }
}

/// Bit-packed texture and image instruction metadata stored in `Inst::flags: u32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TextureInstInfo {
    pub raw: u32,
}

impl TextureInstInfo {
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self { raw }
    }

    #[must_use]
    pub const fn descriptor_index(self) -> u32 {
        self.raw & 0xffff
    }
    pub fn set_descriptor_index(&mut self, value: u32) {
        self.raw = (self.raw & !0xffff) | (value & 0xffff);
    }

    #[must_use]
    pub const fn ty(self) -> TextureType {
        TextureType::from_raw((self.raw >> 16) & 7)
    }
    pub fn set_ty(&mut self, value: TextureType) {
        self.raw = (self.raw & !(7 << 16)) | (((value as u32) & 7) << 16);
    }

    #[must_use]
    pub const fn is_depth(self) -> bool {
        ((self.raw >> 19) & 1) != 0
    }
    pub fn set_is_depth(&mut self, value: bool) {
        self.raw = (self.raw & !(1 << 19)) | ((value as u32) << 19);
    }

    /// Alias of bit 19 for storage image instructions.
    #[must_use]
    pub const fn image_byte_address(self) -> bool {
        ((self.raw >> 19) & 1) != 0
    }
    pub fn set_image_byte_address(&mut self, value: bool) {
        self.raw = (self.raw & !(1 << 19)) | ((value as u32) << 19);
    }

    #[must_use]
    pub const fn has_bias(self) -> bool {
        ((self.raw >> 20) & 1) != 0
    }
    pub fn set_has_bias(&mut self, value: bool) {
        self.raw = (self.raw & !(1 << 20)) | ((value as u32) << 20);
    }

    /// Alias of bit 20 for storage image instructions.
    #[must_use]
    pub const fn image_coherent(self) -> bool {
        ((self.raw >> 20) & 1) != 0
    }
    pub fn set_image_coherent(&mut self, value: bool) {
        self.raw = (self.raw & !(1 << 20)) | ((value as u32) << 20);
    }

    #[must_use]
    pub const fn has_lod_clamp(self) -> bool {
        ((self.raw >> 21) & 1) != 0
    }
    pub fn set_has_lod_clamp(&mut self, value: bool) {
        self.raw = (self.raw & !(1 << 21)) | ((value as u32) << 21);
    }

    #[must_use]
    pub const fn relaxed_precision(self) -> bool {
        ((self.raw >> 22) & 1) != 0
    }
    pub fn set_relaxed_precision(&mut self, value: bool) {
        self.raw = (self.raw & !(1 << 22)) | ((value as u32) << 22);
    }

    #[must_use]
    pub const fn gather_component(self) -> u32 {
        (self.raw >> 23) & 3
    }
    pub fn set_gather_component(&mut self, value: u32) {
        self.raw = (self.raw & !(3 << 23)) | ((value & 3) << 23);
    }

    #[must_use]
    pub const fn num_derivatives(self) -> u32 {
        (self.raw >> 25) & 3
    }
    pub fn set_num_derivatives(&mut self, value: u32) {
        self.raw = (self.raw & !(3 << 25)) | ((value & 3) << 25);
    }

    #[must_use]
    pub const fn image_format(self) -> ImageFormat {
        ImageFormat::from_raw((self.raw >> 27) & 7)
    }
    pub fn set_image_format(&mut self, value: ImageFormat) {
        self.raw = (self.raw & !(7 << 27)) | (((value as u32) & 7) << 27);
    }

    #[must_use]
    pub const fn ndv_is_active(self) -> bool {
        ((self.raw >> 30) & 1) != 0
    }
    pub fn set_ndv_is_active(&mut self, value: bool) {
        self.raw = (self.raw & !(1 << 30)) | ((value as u32) << 30);
    }

    /// Only meaningful for sampled-texture opcodes.
    #[must_use]
    pub const fn is_integer(self) -> bool {
        ((self.raw >> 31) & 1) != 0
    }
    pub fn set_is_integer(&mut self, value: bool) {
        self.raw = (self.raw & !(1 << 31)) | ((value as u32) << 31);
    }
}
