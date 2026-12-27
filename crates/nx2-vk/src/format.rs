//! Formats of render targets, by the numbers of the 3D class (`SET_COLOR_TARGET_FORMAT`, `SET_ZT_FORMAT`).
//!
//! The base is the reference table (`video_core/surface.cpp`).

use ash::vk;

/// How a shader sees the numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Numbers {
    /// Floats, also for normalized formats.
    Float,
    /// Signed integers.
    Sint,
    /// Unsigned integers.
    Uint,
}

/// A colour format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Colour {
    /// What the image is made with. A picture is shown and copied with this, so that sRGB bytes stay as they are.
    pub image: vk::Format,
    /// What it is drawn to with.
    pub view: vk::Format,
    /// Its numbers.
    pub numbers: Numbers,
}

/// A colour format by its number. `None` when it is not known.
pub fn colour(number: u32) -> Option<Colour> {
    use Numbers::{Float, Sint, Uint};
    use vk::Format as F;
    let (image, numbers) = match number {
        0xc0 | 0xc3 => (F::R32G32B32A32_SFLOAT, Float),
        0xc1 | 0xc4 => (F::R32G32B32A32_SINT, Sint),
        0xc2 | 0xc5 => (F::R32G32B32A32_UINT, Uint),
        0xc6 => (F::R16G16B16A16_UNORM, Float),
        0xc7 => (F::R16G16B16A16_SNORM, Float),
        0xc8 => (F::R16G16B16A16_SINT, Sint),
        0xc9 => (F::R16G16B16A16_UINT, Uint),
        0xca | 0xce => (F::R16G16B16A16_SFLOAT, Float),
        0xcb => (F::R32G32_SFLOAT, Float),
        0xcc => (F::R32G32_SINT, Sint),
        0xcd => (F::R32G32_UINT, Uint),
        0xcf | 0xd0 | 0xe6 | 0xe7 => (F::B8G8R8A8_UNORM, Float),
        0xd1 => (F::A2B10G10R10_UNORM_PACK32, Float),
        0xd2 => (F::A2B10G10R10_UINT_PACK32, Uint),
        0xd5 | 0xd6 | 0xf9 | 0xfa => (F::R8G8B8A8_UNORM, Float),
        0xd7 => (F::R8G8B8A8_SNORM, Float),
        0xd8 => (F::R8G8B8A8_SINT, Sint),
        0xd9 => (F::R8G8B8A8_UINT, Uint),
        0xda => (F::R16G16_UNORM, Float),
        0xdb => (F::R16G16_SNORM, Float),
        0xdc => (F::R16G16_SINT, Sint),
        0xdd => (F::R16G16_UINT, Uint),
        0xde => (F::R16G16_SFLOAT, Float),
        0xdf => (F::A2R10G10B10_UNORM_PACK32, Float),
        0xe0 => (F::B10G11R11_UFLOAT_PACK32, Float),
        0xe3 => (F::R32_SINT, Sint),
        0xe4 => (F::R32_UINT, Uint),
        0xe5 => (F::R32_SFLOAT, Float),
        0xe8 => (F::R5G6B5_UNORM_PACK16, Float),
        0xe9 | 0xf8 => (F::A1R5G5B5_UNORM_PACK16, Float),
        0xea => (F::R8G8_UNORM, Float),
        0xeb => (F::R8G8_SNORM, Float),
        0xec => (F::R8G8_SINT, Sint),
        0xed => (F::R8G8_UINT, Uint),
        0xee => (F::R16_UNORM, Float),
        0xef => (F::R16_SNORM, Float),
        0xf0 => (F::R16_SINT, Sint),
        0xf1 => (F::R16_UINT, Uint),
        0xf2 => (F::R16_SFLOAT, Float),
        0xf3 => (F::R8_UNORM, Float),
        0xf4 => (F::R8_SNORM, Float),
        0xf5 => (F::R8_SINT, Sint),
        0xf6 => (F::R8_UINT, Uint),
        _ => return None,
    };
    let view = match number {
        0xd0 | 0xe7 => F::B8G8R8A8_SRGB,
        0xd6 | 0xfa => F::R8G8B8A8_SRGB,
        _ => image,
    };
    Some(Colour { image, view, numbers })
}

/// The numbers of all known colour formats.
pub fn colours() -> impl Iterator<Item = u32> {
    (0xc0..=0xff).filter(|&number| colour(number).is_some())
}

/// The formats a depth target can be made with, the closest first. A format of 24 bits is not on every card, and 32-bit
/// floats hold each of its values. Empty when the number is not known.
pub fn depth(number: u32) -> &'static [vk::Format] {
    use vk::Format as F;
    match number {
        0x0a => &[F::D32_SFLOAT],
        0x13 => &[F::D16_UNORM],
        0x14 | 0x16 => &[F::D24_UNORM_S8_UINT, F::D32_SFLOAT_S8_UINT],
        0x15 => &[F::X8_D24_UNORM_PACK32, F::D32_SFLOAT],
        0x17 => &[F::S8_UINT],
        0x19 => &[F::D32_SFLOAT_S8_UINT],
        _ => &[],
    }
}

/// The same bytes with colours in sRGB.
pub fn srgb(format: vk::Format) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match format {
        F::R8G8B8A8_UNORM => F::R8G8B8A8_SRGB,
        F::B8G8R8A8_UNORM => F::B8G8R8A8_SRGB,
        F::BC1_RGBA_UNORM_BLOCK => F::BC1_RGBA_SRGB_BLOCK,
        F::BC2_UNORM_BLOCK => F::BC2_SRGB_BLOCK,
        F::BC3_UNORM_BLOCK => F::BC3_SRGB_BLOCK,
        F::BC7_UNORM_BLOCK => F::BC7_SRGB_BLOCK,
        _ => return None,
    })
}

/// Whether its colours are in sRGB.
pub fn is_srgb(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        format,
        F::R8G8B8A8_SRGB
            | F::B8G8R8A8_SRGB
            | F::BC1_RGBA_SRGB_BLOCK
            | F::BC2_SRGB_BLOCK
            | F::BC3_SRGB_BLOCK
            | F::BC7_SRGB_BLOCK
    )
}

/// The width and height of a block of an ASTC format.
fn astc(format: vk::Format) -> Option<[u32; 2]> {
    use vk::Format as F;
    Some(match format {
        F::ASTC_4X4_UNORM_BLOCK => [4, 4],
        F::ASTC_5X4_UNORM_BLOCK => [5, 4],
        F::ASTC_5X5_UNORM_BLOCK => [5, 5],
        F::ASTC_6X5_UNORM_BLOCK => [6, 5],
        F::ASTC_6X6_UNORM_BLOCK => [6, 6],
        F::ASTC_8X5_UNORM_BLOCK => [8, 5],
        F::ASTC_8X6_UNORM_BLOCK => [8, 6],
        F::ASTC_8X8_UNORM_BLOCK => [8, 8],
        F::ASTC_10X5_UNORM_BLOCK => [10, 5],
        F::ASTC_10X6_UNORM_BLOCK => [10, 6],
        F::ASTC_10X8_UNORM_BLOCK => [10, 8],
        F::ASTC_10X10_UNORM_BLOCK => [10, 10],
        F::ASTC_12X10_UNORM_BLOCK => [12, 10],
        F::ASTC_12X12_UNORM_BLOCK => [12, 12],
        _ => return None,
    })
}

/// The width and height in pixels of a block of a compressed format. 1 for others.
pub fn block(format: vk::Format) -> [u32; 2] {
    if (vk::Format::BC1_RGB_UNORM_BLOCK..=vk::Format::BC7_SRGB_BLOCK).contains(&format) {
        [4, 4]
    } else {
        astc(format).unwrap_or([1, 1])
    }
}

/// The format that views of an image name. ASTC is decoded.
pub fn on_card(format: vk::Format) -> vk::Format {
    if is_decoded(format) { vk::Format::R8G8B8A8_UNORM } else { format }
}

/// The same for an image that was encoded again, as BC7.
pub fn encoded(format: vk::Format) -> vk::Format {
    match format {
        vk::Format::R8G8B8A8_UNORM => vk::Format::BC7_UNORM_BLOCK,
        vk::Format::R8G8B8A8_SRGB => vk::Format::BC7_SRGB_BLOCK,
        other => other,
    }
}

/// Whether the card's image has other bytes than the console's.
pub fn is_decoded(format: vk::Format) -> bool {
    astc(format).is_some()
}

/// The aspects of a format.
pub fn aspects(format: vk::Format) -> vk::ImageAspectFlags {
    use vk::Format as F;
    match format {
        F::D16_UNORM | F::X8_D24_UNORM_PACK32 | F::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
        F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        F::S8_UINT => vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// Bytes of a pixel, or of a block of a compressed format, of `aspect` when it is copied to a buffer.
pub fn pixel_bytes(format: vk::Format, aspect: vk::ImageAspectFlags) -> u32 {
    use vk::Format as F;
    if aspect == vk::ImageAspectFlags::STENCIL {
        return 1;
    }
    match format {
        F::BC1_RGBA_UNORM_BLOCK | F::BC4_UNORM_BLOCK | F::BC4_SNORM_BLOCK => 8,
        F::BC2_UNORM_BLOCK
        | F::BC3_UNORM_BLOCK
        | F::BC5_UNORM_BLOCK
        | F::BC5_SNORM_BLOCK
        | F::BC6H_UFLOAT_BLOCK
        | F::BC6H_SFLOAT_BLOCK
        | F::BC7_UNORM_BLOCK => 16,
        format if is_decoded(format) => 16,
        F::R32G32B32A32_SFLOAT | F::R32G32B32A32_SINT | F::R32G32B32A32_UINT => 16,
        F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_SINT
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SFLOAT
        | F::R32G32_SFLOAT
        | F::R32G32_SINT
        | F::R32G32_UINT => 8,
        F::R5G6B5_UNORM_PACK16
        | F::B5G6R5_UNORM_PACK16
        | F::A1R5G5B5_UNORM_PACK16
        | F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R8G8_SINT
        | F::R8G8_UINT
        | F::R16_UNORM
        | F::R16_SNORM
        | F::R16_SINT
        | F::R16_UINT
        | F::R16_SFLOAT
        | F::D16_UNORM => 2,
        F::R8_UNORM | F::R8_SNORM | F::R8_SINT | F::R8_UINT => 1,
        _ => 4,
    }
}
