//! Textures and samplers, as the entries of the console's two tables describe them.
//!
//! The base is Lichii's `video_core/textures/texture.h` with its table of formats.

use ash::vk;
use nx2_gpu::EngineState;
use nx2_shader::{TexelKind, TextureKind};
use nx2_types::GpuVa;

use crate::buffers::Buffers;
use crate::format;
use crate::gpu::{Error, Gpu, Named};
use crate::record::Recorder;
use crate::regs::Regs;
use crate::tiles::Tiles;

/// An entry of either table.
pub type Entry = [u32; 8];

/// Which table, by the register with its address. The highest index is in the register behind that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    Textures = 0x1574,
    Samplers = 0x155c,
}

/// What a texture's image is made with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// The image's format and the view's.
    Colour(vk::Format, vk::Format),
    /// The number of a depth format, and whether the stencil is seen in place of the depth.
    Depth(u32, bool),
}

/// A texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Texture {
    /// The address of its layer 0.
    pub at: GpuVa,
    pub format: Format,
    pub kind: TextureKind,
    pub texels: TexelKind,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    /// How many levels the image has, the first that is seen, and how many are.
    pub levels: u32,
    pub first_level: u32,
    pub seen_levels: u32,
    pub swizzle: [vk::ComponentSwizzle; 4],
    pub tiles: Tiles,
}

/// The two tables' indices in a handle. With `linked`, both are the whole handle.
pub fn indices(handle: u32, linked: bool) -> [u32; 2] {
    if linked { [handle, handle] } else { [handle & 0xf_ffff, handle >> 20] }
}

/// Reads an entry. `None` when the table does not have it.
pub fn entry(
    state: &dyn EngineState,
    recorder: &mut Recorder,
    buffers: &mut Buffers,
    table: Table,
    index: u32,
) -> Result<Option<Entry>, Error> {
    let regs = Regs(state.registers());
    if index > regs.get(table as usize + 8) {
        return Ok(None);
    }
    let at = GpuVa(regs.address(table as usize).0 + u64::from(index) * 32);
    let Some((from, left)) = state.translate(at) else { return Ok(None) };
    if left < 32 || !buffers.has(from, 32) {
        return Ok(None);
    }
    let mut bytes = [0; 32];
    buffers.read(recorder, from, &mut bytes)?;
    let mut words = [0; 8];
    for (word, bytes) in words.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*bytes);
    }
    Ok(Some(words))
}

fn colour(number: u32, component: u32, srgb: bool) -> Option<(vk::Format, vk::Format)> {
    use vk::Format as F;
    let none = F::UNDEFINED;
    let component = match component {
        1 => 0,
        2 => 1,
        3 => 2,
        4 => 3,
        7 => 4,
        _ => return None,
    };
    // Signed and unsigned parts of 1, signed and unsigned integers, and floats.
    let of = |list: [F; 5]| list[component];
    let format = match number {
        0x01 => {
            of([none, none, F::R32G32B32A32_SINT, F::R32G32B32A32_UINT, F::R32G32B32A32_SFLOAT])
        }
        0x03 => of([
            F::R16G16B16A16_SNORM,
            F::R16G16B16A16_UNORM,
            F::R16G16B16A16_SINT,
            F::R16G16B16A16_UINT,
            F::R16G16B16A16_SFLOAT,
        ]),
        0x04 => of([none, none, F::R32G32_SINT, F::R32G32_UINT, F::R32G32_SFLOAT]),
        0x08 => {
            of([F::R8G8B8A8_SNORM, F::R8G8B8A8_UNORM, F::R8G8B8A8_SINT, F::R8G8B8A8_UINT, none])
        }
        0x09 => of([none, F::A2B10G10R10_UNORM_PACK32, none, F::A2B10G10R10_UINT_PACK32, none]),
        0x0c => {
            of([F::R16G16_SNORM, F::R16G16_UNORM, F::R16G16_SINT, F::R16G16_UINT, F::R16G16_SFLOAT])
        }
        0x0f => of([none, none, F::R32_SINT, F::R32_UINT, F::R32_SFLOAT]),
        0x10 => of([none, none, none, none, F::BC6H_SFLOAT_BLOCK]),
        0x11 => of([none, none, none, none, F::BC6H_UFLOAT_BLOCK]),
        0x15 => of([none, F::B5G6R5_UNORM_PACK16, none, none, none]),
        0x17 => of([none, F::BC7_UNORM_BLOCK, none, none, none]),
        0x18 => of([F::R8G8_SNORM, F::R8G8_UNORM, F::R8G8_SINT, F::R8G8_UINT, none]),
        0x1b => of([F::R16_SNORM, F::R16_UNORM, F::R16_SINT, F::R16_UINT, F::R16_SFLOAT]),
        0x1d => of([F::R8_SNORM, F::R8_UNORM, F::R8_SINT, F::R8_UINT, none]),
        0x20 => of([none, none, none, none, F::E5B9G9R9_UFLOAT_PACK32]),
        0x21 => of([none, none, none, none, F::B10G11R11_UFLOAT_PACK32]),
        0x24 => of([none, F::BC1_RGBA_UNORM_BLOCK, none, none, none]),
        0x25 => of([none, F::BC2_UNORM_BLOCK, none, none, none]),
        0x26 => of([none, F::BC3_UNORM_BLOCK, none, none, none]),
        0x27 => of([F::BC4_SNORM_BLOCK, F::BC4_UNORM_BLOCK, none, none, none]),
        0x28 => of([F::BC5_SNORM_BLOCK, F::BC5_UNORM_BLOCK, none, none, none]),
        _ => {
            let astc = format::ASTC.iter().find(|(known, ..)| *known == number);
            of([none, astc.map_or(none, |(_, format, _)| *format), none, none, none])
        }
    };
    let view = format::on_card(format);
    let view = if srgb { format::srgb(view).unwrap_or(view) } else { view };
    (format != none).then_some((format, view))
}

impl Texture {
    /// What an entry says. The error is what is not supported.
    pub fn new(words: &Entry) -> Result<Self, String> {
        let bits = |word: usize, from: u32, count: u32| words[word] >> from & ((1 << count) - 1);
        let number = bits(0, 0, 7);
        let types = [7, 10, 13, 16].map(|from| bits(0, from, 3));
        let sources = [19, 22, 25, 28].map(|from| bits(0, from, 3));
        let (hint, version) = (bits(2, 24, 1) != 0, bits(2, 21, 3));
        let kind = match bits(4, 23, 4) {
            _ if version == 0 => TextureKind::Buffer,
            0 => TextureKind::D1,
            1 | 7 => TextureKind::D2,
            2 => TextureKind::D3,
            3 => TextureKind::Cube,
            4 => TextureKind::D1Array,
            5 => TextureKind::D2Array,
            6 => TextureKind::Buffer,
            8 => TextureKind::CubeArray,
            other => return Err(format!("textures of kind {other}")),
        };
        if matches!(kind, TextureKind::Buffer | TextureKind::D1 | TextureKind::D1Array) {
            return Err(format!("textures of kind {kind:?}"));
        }
        if version > 4 {
            return Err(format!("texture headers of version {version}"));
        }
        if bits(7, 8, 4) != 0 {
            return Err("textures with several samples".to_owned());
        }
        // Which of the first two parts is the depth.
        let depth = match number {
            0x2b | 0x0d => Some((0x16, 0)),
            0x29 | 0x0e => Some((0x14, 1)),
            0x2a => Some((0x15, 0)),
            0x2f => Some((0x0a, 0)),
            0x30 | 0x05 => Some((0x19, 0)),
            0x3a => Some((0x13, 0)),
            _ => None,
        };
        let is_integer = |source: u32| {
            let kind = types[(source - 2) as usize];
            match kind {
                3 => TexelKind::Sint,
                4 => TexelKind::Uint,
                _ => TexelKind::Float,
            }
        };
        let first = sources.into_iter().find(|source| (2..=5).contains(source)).unwrap_or(2);
        let texels = is_integer(first);
        let format = if let Some((number, part)) = depth {
            Format::Depth(number, first - 2 != part)
        } else {
            let (image, view) = colour(number, types[0], bits(4, 22, 1) != 0)
                .ok_or_else(|| format!("textures of format {number:#x} with parts {types:?}"))?;
            Format::Colour(image, view)
        };
        let swizzle = sources.map(|source| {
            use vk::ComponentSwizzle as S;
            match source {
                0 => S::ZERO,
                6 | 7 => S::ONE,
                // A depth or a stencil has one part.
                source if depth.is_some() => {
                    if source == first {
                        S::R
                    } else {
                        S::ZERO
                    }
                }
                3 => S::G,
                4 => S::B,
                5 => S::A,
                _ => S::R,
            }
        });
        let volume = kind == TextureKind::D3;
        let deep = bits(5, 16, 14) + 1;
        // The fields for the first layer are not zero here, but the address already is the view's own. After Lichii.
        let layers = match kind {
            TextureKind::Cube | TextureKind::CubeArray => deep * 6,
            _ => deep,
        };
        let levels = bits(3, 28, 4) + 1;
        let first_level = bits(7, 0, 4).min(levels - 1);
        let is_bc7 = number == 0x17;
        let tiles = if version == 1 || version == 2 {
            Tiles { pitch: bits(3, 0, 16) << 5, ..Tiles::default() }
        } else {
            Tiles {
                height: bits(3, 3, 3),
                depth: bits(3, 6, 3),
                wide: bits(3, 10, 3),
                // That these have the first Switch's order is what Lichii found.
                old: hint && (kind == TextureKind::CubeArray || !volume && is_bc7),
                ..Tiles::default()
            }
        };
        Ok(Self {
            at: GpuVa(u64::from(bits(2, 0, 16)) << 32 | u64::from(words[1])),
            format,
            kind,
            texels,
            width: bits(4, 0, 16) + 1,
            height: bits(5, 0, 16) + 1,
            layers,
            levels,
            first_level,
            seen_levels: bits(7, 4, 4).clamp(first_level, levels - 1) - first_level + 1,
            swizzle,
            tiles,
        })
    }
}

impl Texture {
    /// Whether a program can see it as `kind`. After Lichii.
    pub fn can_be(&self, kind: TextureKind) -> bool {
        use TextureKind as K;
        match (self.kind, kind) {
            (K::D2 | K::D2Array, K::D2 | K::D2Array) => true,
            (K::Cube | K::CubeArray, K::Cube | K::CubeArray) => true,
            (K::D2Array, K::Cube | K::CubeArray) => self.layers >= 6 && self.width == self.height,
            (own, kind) => own == kind,
        }
    }
}

/// What makes two samplers the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerKey {
    pub words: Entry,
    /// The program compares with a depth.
    pub compares: bool,
    /// The format can be filtered.
    pub filters: bool,
}

/// Makes a sampler. With it, what of the entry is left out.
pub fn sampler(gpu: &Gpu, key: &SamplerKey) -> Result<(vk::Sampler, Vec<&'static str>), Error> {
    let words = key.words;
    let bits = |word: usize, from: u32, count: u32| words[word] >> from & ((1 << count) - 1);
    let mut missing = Vec::new();
    let linear = |value: u32| {
        if value == 2 && key.filters { vk::Filter::LINEAR } else { vk::Filter::NEAREST }
    };
    let (mag, min, levels) = (bits(1, 0, 2), bits(1, 4, 2), bits(1, 6, 2));
    let mut wrap = |value: u32| {
        use vk::SamplerAddressMode as M;
        match value {
            0 => M::REPEAT,
            1 => M::MIRRORED_REPEAT,
            2 => M::CLAMP_TO_EDGE,
            3 => M::CLAMP_TO_BORDER,
            // Lichii's reading: the border has a part in it only with a filter.
            4 if mag == 2 => M::CLAMP_TO_BORDER,
            4 => M::CLAMP_TO_EDGE,
            other => {
                if other != 5 {
                    missing.push("a texture that is mirrored once and has a border");
                }
                M::MIRROR_CLAMP_TO_EDGE
            }
        }
    };
    let modes = [0, 3, 6].map(|from| wrap(bits(0, from, 3)));
    let border = [4, 5, 6, 7].map(|at| f32::from_bits(words[at]));
    let has_border = modes.contains(&vk::SamplerAddressMode::CLAMP_TO_BORDER);
    let colour = match border {
        [0.0, 0.0, 0.0, 0.0] => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        [0.0, 0.0, 0.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        [1.0, 1.0, 1.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        _ => {
            if has_border {
                missing.push("a border of another colour than black and white");
            }
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK
        }
    };
    if bits(1, 10, 2) != 0 {
        missing.push("a sampler that takes the least or the most");
    }
    let signed = (bits(1, 12, 13) as i32) << 19 >> 19;
    let lod = |value: u32| value as f32 / 256.0;
    let (least, most) = match levels {
        // Vulkan has no filter without levels. This is what its specification names in place of it.
        1 => (0.0, 0.25),
        _ => (lod(bits(2, 0, 12)), lod(bits(2, 12, 12))),
    };
    let limits = gpu.limits;
    let sideways = (1u32 << bits(0, 20, 3)).min(16) as f32;
    let filters = linear(mag) == vk::Filter::LINEAR && linear(min) == vk::Filter::LINEAR;
    let sideways = if filters { sideways.min(limits.max_sampler_anisotropy) } else { 1.0 };
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(linear(mag))
        .min_filter(linear(min))
        .mipmap_mode(if levels == 3 && key.filters {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        })
        .address_mode_u(modes[0])
        .address_mode_v(modes[1])
        .address_mode_w(modes[2])
        .mip_lod_bias(
            (signed as f32 / 256.0)
                .clamp(-limits.max_sampler_lod_bias, limits.max_sampler_lod_bias),
        )
        .anisotropy_enable(sideways > 1.0)
        .max_anisotropy(sideways)
        .compare_enable(key.compares)
        .compare_op(vk::CompareOp::from_raw(bits(0, 10, 3) as i32))
        .min_lod(least)
        .max_lod(most.max(least))
        .border_color(colour);
    // SAFETY: the features for these modes are on, and the numbers are inside of the limits.
    let sampler = unsafe { gpu.device.create_sampler(&info, None) }.named("vkCreateSampler")?;
    Ok((sampler, missing))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_layer_of_a_header_adds_no_layers() {
        // 256 x 128 of R8G8B8A8, with 32 in the field for the first layer.
        let words = [0x58d2_4908, 0x1000, 0x64_0081, 0x20, 0x8000_00ff | 1 << 23, 0x7f, 0, 0];
        let texture = Texture::new(&words).unwrap();
        assert_eq!((texture.width, texture.height, texture.layers), (256, 128, 1));
        assert_eq!((texture.at, texture.kind), (GpuVa(0x81_0000_1000), TextureKind::D2));
    }
}
