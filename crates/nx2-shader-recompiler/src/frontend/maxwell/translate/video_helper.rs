//! Video instruction operand extraction helpers for Maxwell translators.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/video_helper.{h,cpp}`.

use crate::frontend::ir::{IREmitter, U32};

/// Element width for Maxwell SIMD video instructions (`VADD`, `VMAD`, `VMNMX`, `VSETP`, etc.).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum VideoWidth {
    Byte = 0,
    Unknown = 1,
    Short = 2,
    Word = 3,
}

impl VideoWidth {
    /// Decodes a 2-bit raw video width field.
    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::Byte,
            1 => Self::Unknown,
            2 => Self::Short,
            _ => Self::Word,
        }
    }
}

/// Extracts a byte, short, or full 32-bit word operand for video instructions.
pub fn extract_video_operand_value(
    ir: &mut IREmitter<'_>,
    value: U32,
    width: VideoWidth,
    selector: u32,
    is_signed: bool,
) -> U32 {
    match width {
        VideoWidth::Byte | VideoWidth::Unknown => {
            let offset = ir.imm32(selector * 8);
            let count = ir.imm32(8);
            ir.bit_field_extract(value, offset, count, is_signed)
        }
        VideoWidth::Short => {
            let offset = ir.imm32(selector * 16);
            let count = ir.imm32(16);
            ir.bit_field_extract(value, offset, count, is_signed)
        }
        VideoWidth::Word => value,
    }
}

/// Resolves the effective video source width (immediates are always 16-bit short format).
#[inline]
pub const fn get_video_source_width(width: VideoWidth, is_immediate: bool) -> VideoWidth {
    if is_immediate { VideoWidth::Short } else { width }
}
