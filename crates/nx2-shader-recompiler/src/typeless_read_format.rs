//! Typeless storage image read format resolution (ported from upstream `typeless_read_format.h`).

use crate::shader_info::TexturePixelFormat;

/// True for formats that SPIR-V declares only with `StorageImageExtendedFormats`.
#[must_use]
pub const fn is_extended_storage_format(format: TexturePixelFormat) -> bool {
    !matches!(
        format,
        TexturePixelFormat::A8B8G8R8_UNORM
            | TexturePixelFormat::A8B8G8R8_SNORM
            | TexturePixelFormat::A8B8G8R8_UINT
            | TexturePixelFormat::A8B8G8R8_SINT
            | TexturePixelFormat::R16G16B16A16_FLOAT
            | TexturePixelFormat::R16G16B16A16_UINT
            | TexturePixelFormat::R16G16B16A16_SINT
            | TexturePixelFormat::R32G32B32A32_FLOAT
            | TexturePixelFormat::R32G32B32A32_UINT
            | TexturePixelFormat::R32G32B32A32_SINT
            | TexturePixelFormat::R32_FLOAT
            | TexturePixelFormat::R32_UINT
            | TexturePixelFormat::R32_SINT
    )
}

/// Resolves the storage image format a typeless image read declares on hosts without
/// formatless storage image reads.
#[must_use]
pub const fn typeless_read_format(
    bound: TexturePixelFormat,
    extended_formats: bool,
) -> Option<TexturePixelFormat> {
    let format = match bound {
        TexturePixelFormat::A8B8G8R8_SRGB => TexturePixelFormat::A8B8G8R8_UNORM,
        TexturePixelFormat::R16G16B16X16_FLOAT => TexturePixelFormat::R16G16B16A16_FLOAT,
        TexturePixelFormat::A8B8G8R8_UNORM
        | TexturePixelFormat::A8B8G8R8_SNORM
        | TexturePixelFormat::A8B8G8R8_UINT
        | TexturePixelFormat::A8B8G8R8_SINT
        | TexturePixelFormat::A2B10G10R10_UNORM
        | TexturePixelFormat::A2B10G10R10_UINT
        | TexturePixelFormat::B10G11R11_FLOAT
        | TexturePixelFormat::R16G16B16A16_FLOAT
        | TexturePixelFormat::R16G16B16A16_UNORM
        | TexturePixelFormat::R16G16B16A16_SNORM
        | TexturePixelFormat::R16G16B16A16_UINT
        | TexturePixelFormat::R16G16B16A16_SINT
        | TexturePixelFormat::R32G32B32A32_FLOAT
        | TexturePixelFormat::R32G32B32A32_UINT
        | TexturePixelFormat::R32G32B32A32_SINT
        | TexturePixelFormat::R32G32_FLOAT
        | TexturePixelFormat::R32G32_UINT
        | TexturePixelFormat::R32G32_SINT
        | TexturePixelFormat::R16G16_FLOAT
        | TexturePixelFormat::R16G16_UNORM
        | TexturePixelFormat::R16G16_SNORM
        | TexturePixelFormat::R16G16_UINT
        | TexturePixelFormat::R16G16_SINT
        | TexturePixelFormat::R8G8_UNORM
        | TexturePixelFormat::R8G8_SNORM
        | TexturePixelFormat::R8G8_UINT
        | TexturePixelFormat::R8G8_SINT
        | TexturePixelFormat::R32_FLOAT
        | TexturePixelFormat::R32_UINT
        | TexturePixelFormat::R32_SINT
        | TexturePixelFormat::R16_FLOAT
        | TexturePixelFormat::R16_UNORM
        | TexturePixelFormat::R16_SNORM
        | TexturePixelFormat::R16_UINT
        | TexturePixelFormat::R16_SINT
        | TexturePixelFormat::R8_UNORM
        | TexturePixelFormat::R8_SNORM
        | TexturePixelFormat::R8_UINT
        | TexturePixelFormat::R8_SINT => bound,
        _ => return None,
    };
    if is_extended_storage_format(format) && !extended_formats {
        return None;
    }
    Some(format)
}
