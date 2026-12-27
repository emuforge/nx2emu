//! Textures and samplers, as the entries of the console's two tables describe them.
//!
//! The base is the reference `video_core/textures/texture.h` with its table of formats.

use std::sync::Arc;

use ash::vk;
use nx2_gpu::{EngineState, ShaderStage};
use nx2_shader::{TexelKind, TextureKind};
use nx2_types::{GpuVa, PAddr};

use crate::buffers::Buffers;
use crate::gpu::{Error, Gpu, Named};
use crate::record::Recorder;
use crate::regs::Regs;
use crate::sparse::Place;
use crate::targets::Index;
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
    /// The format in memory, and the view's.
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

/// Where an entry is, and its words. `None` when the table does not have it.
pub fn entry(
    state: &dyn EngineState,
    recorder: &mut Recorder,
    buffers: &mut Buffers,
    table: Table,
    index: u32,
) -> Result<Option<(PAddr, Entry)>, Error> {
    let Some(from) = entry_at(state, buffers, table, index) else { return Ok(None) };
    Ok(Some((from, buffers.words(recorder, from)?)))
}

/// Where an entry is in memory. `None` when the table does not have it.
pub fn entry_at(
    state: &dyn EngineState,
    buffers: &Buffers,
    table: Table,
    index: u32,
) -> Option<PAddr> {
    let regs = Regs(state.registers());
    if index > regs.get(table as usize + 8) {
        return None;
    }
    let at = GpuVa(regs.address(table as usize).0 + u64::from(index) * 32);
    let (from, left) = state.translate(at)?;
    (left >= 32 && buffers.has(from, 32)).then_some(from)
}

/// A word of a constant buffer. `None` when it is not in the buffer or not in memory.
pub fn word(
    state: &dyn EngineState,
    recorder: &mut Recorder,
    buffers: &mut Buffers,
    (stage, bank, offset): (ShaderStage, u32, u32),
) -> Result<Option<u32>, Error> {
    let Some((at, size)) = state.constant_buffer(stage, bank) else { return Ok(None) };
    if offset.checked_add(4).is_none_or(|end| end > size) {
        return Ok(None);
    }
    let Some((from, left)) = state.translate(GpuVa(at.0 + u64::from(offset))) else {
        return Ok(None);
    };
    if left < 4 || !buffers.has(from, 4) {
        return Ok(None);
    }
    let words = buffers.words(recorder, PAddr(from.0 & !31))?;
    Ok(Some(words[(from.0 as usize & 31) / 4]))
}

/// What the image of a handle depends on, but for memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Name {
    space: u32,
    /// Both tables, with their highest indices.
    tables: [u32; 6],
    handle: u32,
    linked: bool,
    kind: TextureKind,
    /// As a texture, whether it is compared, and as an image, whether it is written.
    pub used: Used,
}

/// How a program uses what a handle names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Used {
    Texture { compares: bool },
    Image { is_written: bool },
}

impl Name {
    pub fn new(
        state: &dyn EngineState,
        (handle, linked): (u32, bool),
        kind: TextureKind,
        used: Used,
    ) -> Self {
        let regs = Regs(state.registers());
        let table = |table: Table| [0, 4, 8].map(|more| regs.get(table as usize + more));
        let ([a, b, c], [d, e, f]) = (table(Table::Textures), table(Table::Samplers));
        let tables = [a, b, c, d, e, f];
        Self { space: state.mappings().space, tables, handle, linked, kind, used }
    }
}

/// Where an entry is, the stamp of its page, and the entry.
pub type Read = (PAddr, u64, Entry);

/// What a handle named, for as long as nothing of this changes.
pub struct Known {
    /// The mappings' number.
    pub changes: u64,
    /// How often images were dropped.
    pub dropped: u64,
    pub texture: Read,
    pub sampler: Option<Read>,
    pub index: Index,
    /// The place of an image with memory in parts, as that can get another one under the same name.
    pub place: Option<Arc<Place>>,
    pub view: vk::ImageView,
    pub through: vk::Sampler,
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
        0x40 => of([none, F::ASTC_4X4_UNORM_BLOCK, none, none, none]),
        0x41 => of([none, F::ASTC_5X5_UNORM_BLOCK, none, none, none]),
        0x42 => of([none, F::ASTC_6X6_UNORM_BLOCK, none, none, none]),
        0x44 => of([none, F::ASTC_8X8_UNORM_BLOCK, none, none, none]),
        0x45 => of([none, F::ASTC_10X10_UNORM_BLOCK, none, none, none]),
        0x46 => of([none, F::ASTC_12X12_UNORM_BLOCK, none, none, none]),
        0x50 => of([none, F::ASTC_5X4_UNORM_BLOCK, none, none, none]),
        0x51 => of([none, F::ASTC_6X5_UNORM_BLOCK, none, none, none]),
        0x52 => of([none, F::ASTC_8X6_UNORM_BLOCK, none, none, none]),
        0x53 => of([none, F::ASTC_10X8_UNORM_BLOCK, none, none, none]),
        0x54 => of([none, F::ASTC_12X10_UNORM_BLOCK, none, none, none]),
        0x55 => of([none, F::ASTC_8X5_UNORM_BLOCK, none, none, none]),
        0x56 => of([none, F::ASTC_10X5_UNORM_BLOCK, none, none, none]),
        0x57 => of([none, F::ASTC_10X6_UNORM_BLOCK, none, none, none]),
        _ => none,
    };
    let shown = crate::format::on_card(format);
    let view = if srgb { crate::format::srgb(shown).unwrap_or(shown) } else { shown };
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
        // The fields for the first layer are not zero here, but the address already is the view's own. after the reference.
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
                // That these have the first Switch's order is what the upstream reference found.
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
    /// Whether a program can see it as `kind`. after the reference.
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
    /// The least or the most of texels can be taken from the format.
    pub reduces: bool,
    /// What the border is seen through, when the sampler has one.
    pub border: Option<Border>,
}

/// What a border colour depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Border {
    /// The view's format is sRGB, and the sampler has a colour of its own for that.
    is_srgb: bool,
    is_integer: bool,
    /// The view's format, for cards and formats that need it.
    format: vk::Format,
    /// The view's channels, for cards that need them.
    swizzle: Option<[vk::ComponentSwizzle; 4]>,
}

/// A field of an entry.
fn bits(words: &Entry, word: usize, from: u32, count: u32) -> u32 {
    words[word] >> from & ((1 << count) - 1)
}

fn wraps(words: &Entry) -> [u32; 3] {
    [0, 3, 6].map(|from| bits(words, 0, from, 3))
}

/// The reference reading: the fourth way has a part of the border in it only with a filter.
fn has_border(words: &Entry) -> bool {
    wraps(words).iter().any(|&wrap| wrap == 3 || wrap == 4 && bits(words, 1, 0, 2) == 2)
}

impl SamplerKey {
    /// The sampler of an entry for a view, whose texels are `texels`. Without a view, nothing is seen through it.
    pub fn new(
        gpu: &Gpu,
        words: Entry,
        compares: bool,
        seen: Option<(&crate::targets::View, TexelKind)>,
    ) -> Self {
        let mut key = Self { words, compares, filters: false, reduces: false, border: None };
        let Some((view, texels)) = seen else { return key };
        let is_integer = texels != TexelKind::Float;
        let can = |feature| !is_integer && gpu.supports(view.format, feature);
        key.filters = can(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);
        // With a comparison there is nothing else than the average.
        key.reduces = gpu.reduces
            && !compares
            && bits(&words, 1, 10, 2) != 0
            && can(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_MINMAX);
        key.border = gpu.borders.filter(|_| has_border(&words)).map(|borders| {
            use vk::Format as F;
            let needs_format = !borders.without_format
                || matches!(view.format, F::B5G6R5_UNORM_PACK16 | F::B5G5R5A1_UNORM_PACK16);
            let own = [
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::B,
                vk::ComponentSwizzle::A,
            ];
            Border {
                is_srgb: crate::format::is_srgb(view.format) && bits(&words, 0, 13, 1) != 0,
                is_integer,
                format: if needs_format { view.format } else { F::UNDEFINED },
                swizzle: Some(view.swizzle)
                    .filter(|&all| borders.swizzles && !borders.from_image && all != own),
            }
        });
        key
    }

    /// The bits of the border's channels.
    fn colour(&self) -> [u32; 4] {
        let words = &self.words;
        let plain = [words[4], words[5], words[6], words[7]];
        if !self.border.is_some_and(|border| border.is_srgb) {
            return plain;
        }
        let linear = |value: u32| {
            let value = value as f32 / 255.0;
            let value =
                if value <= 0.04045 { value / 12.92 } else { ((value + 0.055) / 1.055).powf(2.4) };
            value.to_bits()
        };
        let [r, g, b] = [(2, 24), (3, 12), (3, 20)].map(|(word, from)| bits(words, word, from, 8));
        [linear(r), linear(g), linear(b), plain[3]]
    }

    /// Whether it needs a colour that is not one of Vulkan's own.
    pub fn is_custom(&self) -> bool {
        let Some(border) = self.border else { return false };
        fixed_border(self.colour(), border.is_integer).is_none()
    }
}

/// One of the border colours that every card has.
fn fixed_border(colour: [u32; 4], is_integer: bool) -> Option<vk::BorderColor> {
    use vk::BorderColor as B;
    let one = if is_integer { 1 } else { 1f32.to_bits() };
    let [black, opaque, white] = if is_integer {
        [B::INT_TRANSPARENT_BLACK, B::INT_OPAQUE_BLACK, B::INT_OPAQUE_WHITE]
    } else {
        [B::FLOAT_TRANSPARENT_BLACK, B::FLOAT_OPAQUE_BLACK, B::FLOAT_OPAQUE_WHITE]
    };
    match colour {
        [0, 0, 0, 0] => Some(black),
        [0, 0, 0, a] if a == one => Some(opaque),
        all if all == [one; 4] => Some(white),
        _ => None,
    }
}

/// Makes a sampler. With it, what of the entry is left out. `is_full` says that there are as many with a border colour of
/// their own as there can be.
pub fn sampler(
    gpu: &Gpu,
    key: &SamplerKey,
    is_full: bool,
) -> Result<(vk::Sampler, Vec<&'static str>), Error> {
    let words = &key.words;
    let bits = |word: usize, from: u32, count: u32| bits(words, word, from, count);
    let mut missing = Vec::new();
    let linear = |value: u32| {
        if value == 2 && key.filters { vk::Filter::LINEAR } else { vk::Filter::NEAREST }
    };
    let (mag, min, levels) = (bits(1, 0, 2), bits(1, 4, 2), bits(1, 6, 2));
    let modes = wraps(words).map(|value| {
        use vk::SamplerAddressMode as M;
        match value {
            0 => M::REPEAT,
            1 => M::MIRRORED_REPEAT,
            2 => M::CLAMP_TO_EDGE,
            3 => M::CLAMP_TO_BORDER,
            4 if mag == 2 => M::CLAMP_TO_BORDER,
            4 => M::CLAMP_TO_EDGE,
            other => {
                if other != 5 {
                    missing.push("a texture that is mirrored once and has a border");
                }
                M::MIRROR_CLAMP_TO_EDGE
            }
        }
    });
    let colour = key.colour();
    let is_integer = key.border.is_some_and(|border| border.is_integer);
    let mut fixed = fixed_border(colour, is_integer);
    if fixed.is_none() && has_border(words) && (key.border.is_none() || is_full) {
        missing.push("a border of another colour than black and white");
    }
    if key.border.is_none() || is_full {
        fixed = fixed.or(fixed_border([0; 4], is_integer));
    }
    let mut custom = vk::SamplerCustomBorderColorCreateInfoEXT::default()
        .custom_border_color(vk::ClearColorValue { uint32: colour })
        .format(key.border.map_or(vk::Format::UNDEFINED, |border| border.format));
    let mut mapping = vk::SamplerBorderColorComponentMappingCreateInfoEXT::default();
    let mut reduction = vk::SamplerReductionModeCreateInfo::default();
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
    let custom_colour = if is_integer {
        vk::BorderColor::INT_CUSTOM_EXT
    } else {
        vk::BorderColor::FLOAT_CUSTOM_EXT
    };
    let mut info = vk::SamplerCreateInfo::default()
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
        .border_color(fixed.unwrap_or(custom_colour));
    if fixed.is_none() {
        info = info.push_next(&mut custom);
    }
    if let Some([r, g, b, a]) = key.border.and_then(|border| border.swizzle) {
        mapping = mapping.components(vk::ComponentMapping { r, g, b, a });
        info = info.push_next(&mut mapping);
    }
    match bits(1, 10, 2) {
        1 if key.reduces => reduction.reduction_mode = vk::SamplerReductionMode::MIN,
        2 if key.reduces => reduction.reduction_mode = vk::SamplerReductionMode::MAX,
        0 => {}
        _ => missing.push("a sampler that takes the least or the most of these texels"),
    }
    if key.reduces {
        info = info.push_next(&mut reduction);
    }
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
