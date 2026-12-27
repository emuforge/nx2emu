//! Byte-addressed storage image format helper (ported from upstream `byte_addressed_image.h`).

use crate::shader_info::TexturePixelFormat;

/// Returns true for 32-bit color formats that can be accessed as byte-addressed images.
#[must_use]
pub const fn is_byte_addressed_32bit_color_format(format: TexturePixelFormat) -> bool {
    matches!(
        format,
        TexturePixelFormat::R32_UINT
            | TexturePixelFormat::R32_SINT
            | TexturePixelFormat::R32_FLOAT
            | TexturePixelFormat::R16G16_UNORM
            | TexturePixelFormat::R16G16_FLOAT
            | TexturePixelFormat::R16G16_UINT
            | TexturePixelFormat::R16G16_SINT
            | TexturePixelFormat::R16G16_SNORM
            | TexturePixelFormat::A8B8G8R8_UNORM
            | TexturePixelFormat::A8B8G8R8_SNORM
            | TexturePixelFormat::A8B8G8R8_SINT
            | TexturePixelFormat::A8B8G8R8_UINT
    )
}
