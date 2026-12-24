//! What the 3D engine's registers say about a draw beside its programs, as Vulkan has it.
//!
//! The numbers are those of NVIDIA's class headers. Most have two sets of them, from Direct3D and from OpenGL. How depth
//! ranges, the origin and depth bias are read is Lichii's (`renderer_vulkan/vk_rasterizer.cpp`).

use ash::vk;

use crate::regs::{Regs, halves};

/// State that is set for each draw, and is not part of a pipeline.
#[derive(Clone, Debug, PartialEq)]
pub struct Fixed {
    pub topology: vk::PrimitiveTopology,
    pub restart: bool,
    /// Left, top, width, height, and the least and the greatest depth.
    pub viewport: [f32; 6],
    pub scissor: vk::Rect2D,
    /// Depths go from -w to w, and not from 0.
    pub from_minus_one: bool,
    pub depth_clamp: bool,
    pub discard: bool,
    pub polygons: vk::PolygonMode,
    pub cull: vk::CullModeFlags,
    pub front: vk::FrontFace,
    pub last_provokes: bool,
    /// Constant, clamp and slope.
    pub bias: Option<[f32; 3]>,
    pub depth_test: Option<vk::CompareOp>,
    /// Only with a test.
    pub depth_write: bool,
    /// The front and the back.
    pub stencil: Option<[Stencil; 2]>,
    pub blend_constants: [f32; 4],
    pub blends: Vec<Blend>,
}

impl Fixed {
    /// Whether a draw can change the depth and stencil target.
    pub fn writes_depth(&self) -> bool {
        let keeps = |side: &Stencil| {
            side.write_mask == 0
                || [side.fail, side.depth_fail, side.pass]
                    .iter()
                    .all(|op| *op == vk::StencilOp::KEEP)
        };
        self.depth_write || self.stencil.is_some_and(|sides| !sides.iter().all(keeps))
    }
}

/// The stencil test of one side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stencil {
    pub fail: vk::StencilOp,
    pub depth_fail: vk::StencilOp,
    pub pass: vk::StencilOp,
    pub compare: vk::CompareOp,
    pub reference: u32,
    pub compare_mask: u32,
    pub write_mask: u32,
}

/// What happens to a colour on its way into a target.
#[derive(Clone, Copy, Debug)]
pub struct Blend {
    pub on: bool,
    pub equation: vk::ColorBlendEquationEXT,
    pub mask: vk::ColorComponentFlags,
}

impl PartialEq for Blend {
    fn eq(&self, other: &Self) -> bool {
        let parts = |blend: &Self| {
            let e = blend.equation;
            let factors = [
                e.src_color_blend_factor,
                e.dst_color_blend_factor,
                e.src_alpha_blend_factor,
                e.dst_alpha_blend_factor,
            ];
            (blend.on, blend.mask, factors, [e.color_blend_op, e.alpha_blend_op])
        };
        parts(self) == parts(other)
    }
}

/// A register whose number has no known meaning: its name, and the number.
pub type Unknown = (&'static str, u32);

pub fn compare(number: u32) -> Result<vk::CompareOp, Unknown> {
    match number {
        1..=8 => Ok(vk::CompareOp::from_raw(number as i32 - 1)),
        0x200..=0x207 => Ok(vk::CompareOp::from_raw(number as i32 - 0x200)),
        _ => Err(("comparison", number)),
    }
}

fn stencil_op(number: u32) -> Result<vk::StencilOp, Unknown> {
    use vk::StencilOp as S;
    Ok(match number {
        1 | 0x1e00 => S::KEEP,
        2 | 0 => S::ZERO,
        3 | 0x1e01 => S::REPLACE,
        4 | 0x1e02 => S::INCREMENT_AND_CLAMP,
        5 | 0x1e03 => S::DECREMENT_AND_CLAMP,
        6 | 0x150a => S::INVERT,
        7 | 0x8507 => S::INCREMENT_AND_WRAP,
        8 | 0x8508 => S::DECREMENT_AND_WRAP,
        _ => return Err(("stencil operation", number)),
    })
}

fn blend_op(number: u32) -> Result<vk::BlendOp, Unknown> {
    use vk::BlendOp as B;
    Ok(match number {
        1 | 0x8006 => B::ADD,
        2 | 0x800a => B::SUBTRACT,
        3 | 0x800b => B::REVERSE_SUBTRACT,
        4 | 0x8007 => B::MIN,
        5 | 0x8008 => B::MAX,
        _ => return Err(("blend equation", number)),
    })
}

fn blend_factor(number: u32) -> Result<vk::BlendFactor, Unknown> {
    use vk::BlendFactor as B;
    Ok(match number {
        0x1 | 0x4000 => B::ZERO,
        0x2 | 0x4001 => B::ONE,
        0x3 | 0x4300 => B::SRC_COLOR,
        0x4 | 0x4301 => B::ONE_MINUS_SRC_COLOR,
        0x5 | 0x4302 => B::SRC_ALPHA,
        0x6 | 0x4303 => B::ONE_MINUS_SRC_ALPHA,
        0x7 | 0x4304 => B::DST_ALPHA,
        0x8 | 0x4305 => B::ONE_MINUS_DST_ALPHA,
        0x9 | 0x4306 => B::DST_COLOR,
        0xa | 0x4307 => B::ONE_MINUS_DST_COLOR,
        0xb | 0x4308 => B::SRC_ALPHA_SATURATE,
        0xe | 0xc001 => B::CONSTANT_COLOR,
        0xf | 0xc002 => B::ONE_MINUS_CONSTANT_COLOR,
        0x10 | 0xc900 => B::SRC1_COLOR,
        0x11 | 0xc901 => B::ONE_MINUS_SRC1_COLOR,
        0x12 | 0xc902 => B::SRC1_ALPHA,
        0x13 | 0xc903 => B::ONE_MINUS_SRC1_ALPHA,
        0xc003 => B::CONSTANT_ALPHA,
        0xc004 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => return Err(("blend factor", number)),
    })
}

/// The format of a vertex attribute, by the size and the type in its register. `None` when no such format is known.
pub fn attribute(number: u32) -> Option<vk::Format> {
    use vk::Format as F;
    // By type: SNORM, UNORM, SINT, UINT, USCALED, SSCALED, FLOAT.
    const NO: F = F::UNDEFINED;
    let formats = match number >> 21 & 0x3f {
        0x01 => {
            [NO, NO, F::R32G32B32A32_SINT, F::R32G32B32A32_UINT, NO, NO, F::R32G32B32A32_SFLOAT]
        }
        0x02 => [NO, NO, F::R32G32B32_SINT, F::R32G32B32_UINT, NO, NO, F::R32G32B32_SFLOAT],
        0x03 => [
            F::R16G16B16A16_SNORM,
            F::R16G16B16A16_UNORM,
            F::R16G16B16A16_SINT,
            F::R16G16B16A16_UINT,
            F::R16G16B16A16_USCALED,
            F::R16G16B16A16_SSCALED,
            F::R16G16B16A16_SFLOAT,
        ],
        0x04 => [NO, NO, F::R32G32_SINT, F::R32G32_UINT, NO, NO, F::R32G32_SFLOAT],
        0x05 => [
            F::R16G16B16_SNORM,
            F::R16G16B16_UNORM,
            F::R16G16B16_SINT,
            F::R16G16B16_UINT,
            F::R16G16B16_USCALED,
            F::R16G16B16_SSCALED,
            F::R16G16B16_SFLOAT,
        ],
        0x0a | 0x33 => [
            F::R8G8B8A8_SNORM,
            F::R8G8B8A8_UNORM,
            F::R8G8B8A8_SINT,
            F::R8G8B8A8_UINT,
            F::R8G8B8A8_USCALED,
            F::R8G8B8A8_SSCALED,
            NO,
        ],
        0x0f => [
            F::R16G16_SNORM,
            F::R16G16_UNORM,
            F::R16G16_SINT,
            F::R16G16_UINT,
            F::R16G16_USCALED,
            F::R16G16_SSCALED,
            F::R16G16_SFLOAT,
        ],
        0x12 => [NO, NO, F::R32_SINT, F::R32_UINT, NO, NO, F::R32_SFLOAT],
        0x13 => [
            F::R8G8B8_SNORM,
            F::R8G8B8_UNORM,
            F::R8G8B8_SINT,
            F::R8G8B8_UINT,
            F::R8G8B8_USCALED,
            F::R8G8B8_SSCALED,
            NO,
        ],
        0x18 | 0x32 => [
            F::R8G8_SNORM,
            F::R8G8_UNORM,
            F::R8G8_SINT,
            F::R8G8_UINT,
            F::R8G8_USCALED,
            F::R8G8_SSCALED,
            NO,
        ],
        0x1b => [
            F::R16_SNORM,
            F::R16_UNORM,
            F::R16_SINT,
            F::R16_UINT,
            F::R16_USCALED,
            F::R16_SSCALED,
            F::R16_SFLOAT,
        ],
        0x1d | 0x34 => {
            [F::R8_SNORM, F::R8_UNORM, F::R8_SINT, F::R8_UINT, F::R8_USCALED, F::R8_SSCALED, NO]
        }
        0x30 => [
            F::A2B10G10R10_SNORM_PACK32,
            F::A2B10G10R10_UNORM_PACK32,
            F::A2B10G10R10_SINT_PACK32,
            F::A2B10G10R10_UINT_PACK32,
            F::A2B10G10R10_USCALED_PACK32,
            F::A2B10G10R10_SSCALED_PACK32,
            NO,
        ],
        0x31 => [NO, NO, NO, NO, NO, NO, F::B10G11R11_UFLOAT_PACK32],
        _ => return None,
    };
    let kind = (number >> 27 & 7).checked_sub(1)?;
    let format = formats[kind as usize];
    let is_bgra = number >> 31 != 0;
    let format = match (is_bgra, format) {
        (false, format) => format,
        (true, F::R8G8B8A8_UNORM) => F::B8G8R8A8_UNORM,
        (true, F::A2B10G10R10_UNORM_PACK32) => F::A2R10G10B10_UNORM_PACK32,
        (true, _) => NO,
    };
    (format != NO).then_some(format)
}

fn flipped(front: vk::FrontFace) -> vk::FrontFace {
    if front == vk::FrontFace::CLOCKWISE {
        vk::FrontFace::COUNTER_CLOCKWISE
    } else {
        vk::FrontFace::CLOCKWISE
    }
}

fn viewport(regs: Regs<'_>, clip: vk::Rect2D, lower_left: bool) -> [f32; 6] {
    let (width, height) = (clip.extent.width as f32, clip.extent.height as f32);
    if regs.get(0x192c) == 0 {
        let (x, y) = (clip.offset.x as f32, clip.offset.y as f32);
        let (y, height) = if lower_left { (y + height, -height) } else { (y, height) };
        return [x, y, width, height, 0.0, 1.0];
    }
    let [scale_x, scale_y, scale_z, x, y, z] =
        [0, 1, 2, 3, 4, 5].map(|i| regs.float(0xa00 + i * 4));
    let (mut top, mut high) = (y - scale_y, scale_y * 2.0);
    if lower_left {
        top += height;
        high = -high;
    }
    // The swizzle of y is "negative y".
    if regs.get(0xa18) >> 4 & 7 == 3 {
        top += high;
        high = -high;
    }
    let below = if regs.get(0xd7c) == 0 { scale_z } else { 0.0 };
    let or_one = |value: f32| if value == 0.0 { 1.0 } else { value };
    [
        x - scale_x,
        top,
        or_one(scale_x * 2.0),
        or_one(high),
        (z - below).clamp(0.0, 1.0),
        (z + scale_z).clamp(0.0, 1.0),
    ]
}

fn scissor(regs: Regs<'_>, clip_height: u32, lower_left: bool) -> vk::Rect2D {
    if regs.get(0xe00) & 1 == 0 {
        let extent = vk::Extent2D { width: i32::MAX as u32, height: i32::MAX as u32 };
        return vk::Rect2D { offset: vk::Offset2D::default(), extent };
    }
    let (left, right) = halves(regs.get(0xe04));
    let (mut top, mut bottom) = halves(regs.get(0xe08));
    if lower_left {
        (top, bottom) = (clip_height.saturating_sub(bottom), clip_height.saturating_sub(top));
    }
    vk::Rect2D {
        offset: vk::Offset2D { x: left as i32, y: top as i32 },
        extent: vk::Extent2D {
            width: right.saturating_sub(left),
            height: bottom.saturating_sub(top),
        },
    }
}

/// How target `index` is blended to.
fn blend(regs: Regs<'_>, index: usize) -> Result<Blend, Unknown> {
    let mask = regs.get(if regs.get(0xf90) & 1 != 0 { 0x1a00 } else { 0x1a00 + index * 4 });
    let mask = (0..4).filter(|i| mask >> (i * 4) & 1 != 0).fold(0, |all, i| all | 1 << i);
    let mask = vk::ColorComponentFlags::from_raw(mask);
    let on = regs.get(0x1360 + index * 4) & 1 != 0;
    let mut equation = vk::ColorBlendEquationEXT::default();
    if on {
        // The shared one has a register between the two alpha factors.
        let (at, alpha_target) =
            if regs.get(0x12e4) & 1 != 0 { (0x1e00 + index * 0x20, 0x18) } else { (0x133c, 0x1c) };
        let of = |offset| regs.get(at + offset);
        equation = equation
            .color_blend_op(blend_op(of(4))?)
            .src_color_blend_factor(blend_factor(of(8))?)
            .dst_color_blend_factor(blend_factor(of(0xc))?);
        equation = if of(0) & 1 != 0 {
            equation
                .alpha_blend_op(blend_op(of(0x10))?)
                .src_alpha_blend_factor(blend_factor(of(0x14))?)
                .dst_alpha_blend_factor(blend_factor(of(alpha_target))?)
        } else {
            equation
                .alpha_blend_op(equation.color_blend_op)
                .src_alpha_blend_factor(equation.src_color_blend_factor)
                .dst_alpha_blend_factor(equation.dst_color_blend_factor)
        };
    }
    Ok(Blend { on, equation, mask })
}

/// The front and the back of the stencil test.
fn stencil(regs: Regs<'_>) -> Result<[Stencil; 2], Unknown> {
    let side = |at: usize, [reference, compare_mask, write_mask]: [usize; 3]| {
        Ok(Stencil {
            fail: stencil_op(regs.get(at))?,
            depth_fail: stencil_op(regs.get(at + 4))?,
            pass: stencil_op(regs.get(at + 8))?,
            compare: compare(regs.get(at + 0xc))?,
            reference: regs.get(reference) & 0xff,
            compare_mask: regs.get(compare_mask) & 0xff,
            write_mask: regs.get(write_mask) & 0xff,
        })
    };
    let front = side(0x1384, [0x1394, 0x1398, 0x139c])?;
    let has_two = regs.get(0x1594) & 1 != 0;
    Ok([front, if has_two { side(0x1598, [0xf54, 0xf5c, 0xf58])? } else { front }])
}

impl Fixed {
    /// Takes the state from the registers. `clip` is the surface clip, and `colours` how many colour targets there are.
    pub fn new(
        regs: Regs<'_>,
        topology: vk::PrimitiveTopology,
        restart: bool,
        clip: vk::Rect2D,
        colours: usize,
    ) -> Result<Self, Unknown> {
        use vk::PrimitiveTopology as T;
        let lower_left = regs.get(0x13ac) & 1 != 0;
        let front = match regs.get(0x191c) {
            0x900 => vk::FrontFace::CLOCKWISE,
            0x901 => vk::FrontFace::COUNTER_CLOCKWISE,
            other => return Err(("front face", other)),
        };
        let cull = match (regs.get(0x1918) & 1, regs.get(0x1920)) {
            (0, _) => vk::CullModeFlags::NONE,
            (_, 0x404) => vk::CullModeFlags::FRONT,
            (_, 0x405) => vk::CullModeFlags::BACK,
            (_, 0x408) => vk::CullModeFlags::FRONT_AND_BACK,
            (_, other) => return Err(("cull face", other)),
        };
        let polygons = match regs.get(0xdac) {
            0x1b00 => vk::PolygonMode::POINT,
            0x1b01 => vk::PolygonMode::LINE,
            0x1b02 => vk::PolygonMode::FILL,
            other => return Err(("polygon mode", other)),
        };
        let bias = match topology {
            T::POINT_LIST => 0xdc0,
            T::LINE_LIST | T::LINE_STRIP => 0xdc4,
            _ => 0xdc8,
        };
        let bias = regs.get(bias) & 1 != 0;
        let has_depth = regs.get(0x12cc) & 1 != 0;
        // Passthrough, all planes, and only those of depth.
        let clips_depth = matches!(regs.get(0x193c) >> 11 & 7, 1 | 3 | 5);
        Ok(Self {
            topology,
            restart,
            viewport: viewport(regs, clip, lower_left),
            scissor: scissor(regs, clip.extent.height, lower_left),
            from_minus_one: regs.get(0xd7c) == 0,
            depth_clamp: !clips_depth,
            discard: regs.get(0x37c) & 1 == 0,
            polygons,
            cull,
            front: if regs.get(0x13ac) >> 4 & 1 != 0 { flipped(front) } else { front },
            last_provokes: regs.get(0x1684) & 1 != 0,
            bias: bias.then(|| [regs.float(0x15bc) / 2.0, regs.float(0x187c), regs.float(0x156c)]),
            depth_test: has_depth.then(|| compare(regs.get(0x130c))).transpose()?,
            depth_write: has_depth && regs.get(0x12cc) & 1 != 0 && regs.get(0x12e8) & 1 != 0,
            stencil: (regs.get(0x1380) & 1 != 0).then(|| stencil(regs)).transpose()?,
            blend_constants: [0, 1, 2, 3].map(|i| regs.float(0x131c + i * 4)),
            blends: (0..colours).map(|index| blend(regs, index)).collect::<Result<_, _>>()?,
        })
    }
}

/// Registers that change a draw and are not followed yet: a name for each that is on.
pub fn missing(regs: Regs<'_>) -> impl Iterator<Item = &'static str> {
    let on = |offset, name| (regs.get(offset) & 1 != 0).then_some(name);
    [
        on(0x12ec, "the alpha test"),
        on(0x19bc, "the depth bounds test"),
        on(0x19c4, "logic operations"),
        on(0x166c, "stippled lines"),
        on(0x168c, "stippled polygons"),
        on(0x153c, "alpha to coverage"),
    ]
    .into_iter()
    .flatten()
}
