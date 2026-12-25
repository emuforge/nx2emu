//! Bridge between `nx2-lichii` shader environments/pipeline cache and the 1:1 Lichii
//! `nx2-shader-lichii` shader recompiler (`frontend::maxwell`, `ir_opt`, `backend::spirv`).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use nx2_shader_lichii as sr;

use super::shader_info::{
    Attribute, AttributeType, Bindings, CompareFunction, ConstantBufferDescriptor,
    HostTranslateInfo, ImageBufferDescriptor, ImageDescriptor, ImageFormat, Info, InputTopology,
    Interpolation, MeshInfo, Profile, ReplaceConstant, RuntimeInfo, Stage, StorageBufferDescriptor,
    StorageWriteExtent, TessPrimitive, TessSpacing, TextureBufferDescriptor, TextureDescriptor,
    TexturePixelFormat, TextureType, TransformFeedbackVarying, VaryingState,
};
use super::{Environment, OutputTopology, ProgramHeader, ShaderError, ShaderResult};
use crate::common::settings::{self, ResolutionScalingInfo};
use crate::surface::PixelFormat;

/// `Shader::IR::Program` wrapper holding summary metadata alongside the Lichii SSA IR program.
#[derive(Clone, Debug, Default)]
pub struct Program {
    pub info: Info,
    pub stage: Stage,
    pub workgroup_size: [u32; 3],
    pub output_topology: OutputTopology,
    pub output_vertices: u32,
    pub invocations: u32,
    pub local_memory_size: u32,
    pub shared_memory_size: u32,
    pub is_geometry_passthrough: bool,
    pub mesh: MeshInfo,
    /// Full Lichii SSA IR program (`None` for summary-only `StageCache` entries).
    pub body: Option<Arc<sr::frontend::ir::program::Program>>,
}

impl Program {
    /// Approximate heap bytes retained by the IR arena, matching Lichii's `IrBytes`.
    #[must_use]
    pub fn ir_bytes(&self) -> u64 {
        let Some(body) = &self.body else {
            return 0;
        };
        let bytes = body.arena.insts.len() * size_of::<sr::frontend::ir::value::Inst>()
            + body.arena.blocks.len() * size_of::<sr::frontend::ir::basic_block::Block>()
            + body.syntax_list.len()
                * size_of::<sr::frontend::ir::abstract_syntax_list::AbstractSyntaxNode>()
            + (body.blocks.len() + body.post_order_blocks.len())
                * size_of::<sr::frontend::ir::value::BlockRef>();
        (size_of::<sr::frontend::ir::program::Program>() + bytes) as u64
    }
}

fn cfg_start_offset(env: &dyn Environment) -> u32 {
    if env.shader_stage() == Stage::Compute {
        env.start_address()
    } else {
        env.start_address() + sr::program_header::ProgramHeader::SIZE_BYTES as u32
    }
}

fn to_lichii_sph(sph: &ProgramHeader) -> sr::program_header::ProgramHeader {
    let mut words = [0u32; 20];
    words.copy_from_slice(&sph.raw[..20]);
    sr::program_header::ProgramHeader::from_words(words)
}

fn to_lichii_stage(stage: Stage) -> sr::stage::Stage {
    match stage {
        Stage::VertexB => sr::stage::Stage::VertexB,
        Stage::TessellationControl => sr::stage::Stage::TessellationControl,
        Stage::TessellationEval => sr::stage::Stage::TessellationEval,
        Stage::Geometry => sr::stage::Stage::Geometry,
        Stage::Fragment => sr::stage::Stage::Fragment,
        Stage::Compute => sr::stage::Stage::Compute,
        Stage::VertexA => sr::stage::Stage::VertexA,
        Stage::Task => sr::stage::Stage::Task,
        Stage::Mesh => sr::stage::Stage::Mesh,
    }
}

fn from_lichii_stage(stage: sr::stage::Stage) -> Stage {
    match stage {
        sr::stage::Stage::VertexB => Stage::VertexB,
        sr::stage::Stage::TessellationControl => Stage::TessellationControl,
        sr::stage::Stage::TessellationEval => Stage::TessellationEval,
        sr::stage::Stage::Geometry => Stage::Geometry,
        sr::stage::Stage::Fragment => Stage::Fragment,
        sr::stage::Stage::Compute => Stage::Compute,
        sr::stage::Stage::VertexA => Stage::VertexA,
        sr::stage::Stage::Task => Stage::Task,
        sr::stage::Stage::Mesh => Stage::Mesh,
    }
}

fn to_lichii_output_topology(topo: OutputTopology) -> sr::program_header::OutputTopology {
    sr::program_header::OutputTopology::from_raw(topo.0)
}

fn from_lichii_output_topology(topo: sr::program_header::OutputTopology) -> OutputTopology {
    OutputTopology(topo as u32)
}

fn to_lichii_texture_type(ty: TextureType) -> sr::shader_info::TextureType {
    match ty {
        TextureType::Color1D => sr::shader_info::TextureType::Color1D,
        TextureType::ColorArray1D => sr::shader_info::TextureType::ColorArray1D,
        TextureType::Color2D => sr::shader_info::TextureType::Color2D,
        TextureType::ColorArray2D => sr::shader_info::TextureType::ColorArray2D,
        TextureType::Color3D => sr::shader_info::TextureType::Color3D,
        TextureType::ColorCube => sr::shader_info::TextureType::ColorCube,
        TextureType::ColorArrayCube => sr::shader_info::TextureType::ColorArrayCube,
        TextureType::Buffer => sr::shader_info::TextureType::Buffer,
        TextureType::Color2DRect => sr::shader_info::TextureType::Color2DRect,
    }
}

fn from_lichii_texture_type(ty: sr::shader_info::TextureType) -> TextureType {
    match ty {
        sr::shader_info::TextureType::Color1D => TextureType::Color1D,
        sr::shader_info::TextureType::ColorArray1D => TextureType::ColorArray1D,
        sr::shader_info::TextureType::Color2D => TextureType::Color2D,
        sr::shader_info::TextureType::ColorArray2D => TextureType::ColorArray2D,
        sr::shader_info::TextureType::Color3D => TextureType::Color3D,
        sr::shader_info::TextureType::ColorCube => TextureType::ColorCube,
        sr::shader_info::TextureType::ColorArrayCube => TextureType::ColorArrayCube,
        sr::shader_info::TextureType::Buffer => TextureType::Buffer,
        sr::shader_info::TextureType::Color2DRect => TextureType::Color2DRect,
    }
}

fn from_lichii_image_format(fmt: sr::shader_info::ImageFormat) -> ImageFormat {
    match fmt {
        sr::shader_info::ImageFormat::Typeless => ImageFormat::Typeless,
        sr::shader_info::ImageFormat::R8_UINT => ImageFormat::R8_UINT,
        sr::shader_info::ImageFormat::R8_SINT => ImageFormat::R8_SINT,
        sr::shader_info::ImageFormat::R16_UINT => ImageFormat::R16_UINT,
        sr::shader_info::ImageFormat::R16_SINT => ImageFormat::R16_SINT,
        sr::shader_info::ImageFormat::R32_UINT => ImageFormat::R32_UINT,
        sr::shader_info::ImageFormat::R32G32_UINT => ImageFormat::R32G32_UINT,
        sr::shader_info::ImageFormat::R32G32B32A32_UINT => ImageFormat::R32G32B32A32_UINT,
    }
}

fn from_lichii_interpolation(interp: sr::shader_info::Interpolation) -> Interpolation {
    match interp {
        sr::shader_info::Interpolation::Smooth => Interpolation::Smooth,
        sr::shader_info::Interpolation::Flat => Interpolation::Flat,
        sr::shader_info::Interpolation::NoPerspective => Interpolation::NoPerspective,
    }
}

fn to_lichii_replace_constant(rc: ReplaceConstant) -> sr::shader_info::ReplaceConstant {
    match rc {
        ReplaceConstant::BaseInstance => sr::shader_info::ReplaceConstant::BaseInstance,
        ReplaceConstant::BaseVertex => sr::shader_info::ReplaceConstant::BaseVertex,
        ReplaceConstant::DrawID => sr::shader_info::ReplaceConstant::DrawID,
    }
}

fn to_lichii_texture_pixel_format(fmt: TexturePixelFormat) -> sr::shader_info::TexturePixelFormat {
    use sr::shader_info::TexturePixelFormat as Tpf;
    match PixelFormat::from_number(fmt.0) {
        PixelFormat::A8B8G8R8_UNORM => Tpf::A8B8G8R8_UNORM,
        PixelFormat::A8B8G8R8_SNORM => Tpf::A8B8G8R8_SNORM,
        PixelFormat::A8B8G8R8_SINT => Tpf::A8B8G8R8_SINT,
        PixelFormat::A8B8G8R8_UINT => Tpf::A8B8G8R8_UINT,
        PixelFormat::R5G6B5_UNORM => Tpf::R5G6B5_UNORM,
        PixelFormat::B5G6R5_UNORM => Tpf::B5G6R5_UNORM,
        PixelFormat::A1R5G5B5_UNORM => Tpf::A1R5G5B5_UNORM,
        PixelFormat::A2B10G10R10_UNORM => Tpf::A2B10G10R10_UNORM,
        PixelFormat::A2B10G10R10_UINT => Tpf::A2B10G10R10_UINT,
        PixelFormat::A2R10G10B10_UNORM => Tpf::A2R10G10B10_UNORM,
        PixelFormat::A1B5G5R5_UNORM => Tpf::A1B5G5R5_UNORM,
        PixelFormat::A5B5G5R1_UNORM => Tpf::A5B5G5R1_UNORM,
        PixelFormat::R8_UNORM => Tpf::R8_UNORM,
        PixelFormat::R8_SNORM => Tpf::R8_SNORM,
        PixelFormat::R8_SINT => Tpf::R8_SINT,
        PixelFormat::R8_UINT => Tpf::R8_UINT,
        PixelFormat::R16G16B16A16_FLOAT => Tpf::R16G16B16A16_FLOAT,
        PixelFormat::R16G16B16A16_UNORM => Tpf::R16G16B16A16_UNORM,
        PixelFormat::R16G16B16A16_SNORM => Tpf::R16G16B16A16_SNORM,
        PixelFormat::R16G16B16A16_SINT => Tpf::R16G16B16A16_SINT,
        PixelFormat::R16G16B16A16_UINT => Tpf::R16G16B16A16_UINT,
        PixelFormat::B10G11R11_FLOAT => Tpf::B10G11R11_FLOAT,
        PixelFormat::R32G32B32A32_UINT => Tpf::R32G32B32A32_UINT,
        PixelFormat::BC1_RGBA_UNORM => Tpf::BC1_RGBA_UNORM,
        PixelFormat::BC2_UNORM => Tpf::BC2_UNORM,
        PixelFormat::BC3_UNORM => Tpf::BC3_UNORM,
        PixelFormat::BC4_UNORM => Tpf::BC4_UNORM,
        PixelFormat::BC4_SNORM => Tpf::BC4_SNORM,
        PixelFormat::BC5_UNORM => Tpf::BC5_UNORM,
        PixelFormat::BC5_SNORM => Tpf::BC5_SNORM,
        PixelFormat::BC7_UNORM => Tpf::BC7_UNORM,
        PixelFormat::BC6H_UFLOAT => Tpf::BC6H_UFLOAT,
        PixelFormat::BC6H_SFLOAT => Tpf::BC6H_SFLOAT,
        PixelFormat::ASTC_2D_4X4_UNORM => Tpf::ASTC_2D_4X4_UNORM,
        PixelFormat::B8G8R8A8_UNORM => Tpf::B8G8R8A8_UNORM,
        PixelFormat::R32G32B32A32_FLOAT => Tpf::R32G32B32A32_FLOAT,
        PixelFormat::R32G32B32A32_SINT => Tpf::R32G32B32A32_SINT,
        PixelFormat::R32G32_FLOAT => Tpf::R32G32_FLOAT,
        PixelFormat::R32G32_SINT => Tpf::R32G32_SINT,
        PixelFormat::R32_FLOAT => Tpf::R32_FLOAT,
        PixelFormat::R16_FLOAT => Tpf::R16_FLOAT,
        PixelFormat::R16_UNORM => Tpf::R16_UNORM,
        PixelFormat::R16_SNORM => Tpf::R16_SNORM,
        PixelFormat::R16_UINT => Tpf::R16_UINT,
        PixelFormat::R16_SINT => Tpf::R16_SINT,
        PixelFormat::R16G16_UNORM => Tpf::R16G16_UNORM,
        PixelFormat::R16G16_FLOAT => Tpf::R16G16_FLOAT,
        PixelFormat::R16G16_UINT => Tpf::R16G16_UINT,
        PixelFormat::R16G16_SINT => Tpf::R16G16_SINT,
        PixelFormat::R16G16_SNORM => Tpf::R16G16_SNORM,
        PixelFormat::R32G32B32_FLOAT => Tpf::R32G32B32_FLOAT,
        PixelFormat::A8B8G8R8_SRGB => Tpf::A8B8G8R8_SRGB,
        PixelFormat::R8G8_UNORM => Tpf::R8G8_UNORM,
        PixelFormat::R8G8_SNORM => Tpf::R8G8_SNORM,
        PixelFormat::R8G8_SINT => Tpf::R8G8_SINT,
        PixelFormat::R8G8_UINT => Tpf::R8G8_UINT,
        PixelFormat::R32G32_UINT => Tpf::R32G32_UINT,
        PixelFormat::R16G16B16X16_FLOAT => Tpf::R16G16B16X16_FLOAT,
        PixelFormat::R32_UINT => Tpf::R32_UINT,
        PixelFormat::R32_SINT => Tpf::R32_SINT,
        PixelFormat::ASTC_2D_8X8_UNORM => Tpf::ASTC_2D_8X8_UNORM,
        PixelFormat::ASTC_2D_8X5_UNORM => Tpf::ASTC_2D_8X5_UNORM,
        PixelFormat::ASTC_2D_5X4_UNORM => Tpf::ASTC_2D_5X4_UNORM,
        PixelFormat::B8G8R8A8_SRGB => Tpf::B8G8R8A8_SRGB,
        PixelFormat::BC1_RGBA_SRGB => Tpf::BC1_RGBA_SRGB,
        PixelFormat::BC2_SRGB => Tpf::BC2_SRGB,
        PixelFormat::BC3_SRGB => Tpf::BC3_SRGB,
        PixelFormat::BC7_SRGB => Tpf::BC7_SRGB,
        PixelFormat::A4B4G4R4_UNORM => Tpf::A4B4G4R4_UNORM,
        PixelFormat::G4R4_UNORM => Tpf::G4R4_UNORM,
        PixelFormat::ASTC_2D_4X4_SRGB => Tpf::ASTC_2D_4X4_SRGB,
        PixelFormat::ASTC_2D_8X8_SRGB => Tpf::ASTC_2D_8X8_SRGB,
        PixelFormat::ASTC_2D_8X5_SRGB => Tpf::ASTC_2D_8X5_SRGB,
        PixelFormat::ASTC_2D_5X4_SRGB => Tpf::ASTC_2D_5X4_SRGB,
        PixelFormat::ASTC_2D_5X5_UNORM => Tpf::ASTC_2D_5X5_UNORM,
        PixelFormat::ASTC_2D_5X5_SRGB => Tpf::ASTC_2D_5X5_SRGB,
        PixelFormat::ASTC_2D_10X8_UNORM => Tpf::ASTC_2D_10X8_UNORM,
        PixelFormat::ASTC_2D_10X8_SRGB => Tpf::ASTC_2D_10X8_SRGB,
        PixelFormat::ASTC_2D_6X6_UNORM => Tpf::ASTC_2D_6X6_UNORM,
        PixelFormat::ASTC_2D_6X6_SRGB => Tpf::ASTC_2D_6X6_SRGB,
        PixelFormat::ASTC_2D_10X6_UNORM => Tpf::ASTC_2D_10X6_UNORM,
        PixelFormat::ASTC_2D_10X6_SRGB => Tpf::ASTC_2D_10X6_SRGB,
        PixelFormat::ASTC_2D_10X5_UNORM => Tpf::ASTC_2D_10X5_UNORM,
        PixelFormat::ASTC_2D_10X5_SRGB => Tpf::ASTC_2D_10X5_SRGB,
        PixelFormat::ASTC_2D_10X10_UNORM => Tpf::ASTC_2D_10X10_UNORM,
        PixelFormat::ASTC_2D_10X10_SRGB => Tpf::ASTC_2D_10X10_SRGB,
        PixelFormat::ASTC_2D_12X10_UNORM => Tpf::ASTC_2D_12X10_UNORM,
        PixelFormat::ASTC_2D_12X10_SRGB => Tpf::ASTC_2D_12X10_SRGB,
        PixelFormat::ASTC_2D_12X12_UNORM => Tpf::ASTC_2D_12X12_UNORM,
        PixelFormat::ASTC_2D_12X12_SRGB => Tpf::ASTC_2D_12X12_SRGB,
        PixelFormat::ASTC_2D_8X6_UNORM => Tpf::ASTC_2D_8X6_UNORM,
        PixelFormat::ASTC_2D_8X6_SRGB => Tpf::ASTC_2D_8X6_SRGB,
        PixelFormat::ASTC_2D_6X5_UNORM => Tpf::ASTC_2D_6X5_UNORM,
        PixelFormat::ASTC_2D_6X5_SRGB => Tpf::ASTC_2D_6X5_SRGB,
        PixelFormat::E5B9G9R9_FLOAT => Tpf::E5B9G9R9_FLOAT,
        PixelFormat::D32_FLOAT => Tpf::D32_FLOAT,
        PixelFormat::D16_UNORM => Tpf::D16_UNORM,
        PixelFormat::X8_D24_UNORM => Tpf::X8_D24_UNORM,
        PixelFormat::S8_UINT => Tpf::S8_UINT,
        PixelFormat::D24_UNORM_S8_UINT => Tpf::D24_UNORM_S8_UINT,
        PixelFormat::S8_UINT_D24_UNORM => Tpf::S8_UINT_D24_UNORM,
        PixelFormat::D32_FLOAT_S8_UINT => Tpf::D32_FLOAT_S8_UINT,
        _ => Tpf::A8B8G8R8_UNORM,
    }
}

fn from_lichii_texture_pixel_format(
    fmt: sr::shader_info::TexturePixelFormat,
) -> TexturePixelFormat {
    use sr::shader_info::TexturePixelFormat as Tpf;
    let pf = match fmt {
        Tpf::A8B8G8R8_UNORM => PixelFormat::A8B8G8R8_UNORM,
        Tpf::A8B8G8R8_SNORM => PixelFormat::A8B8G8R8_SNORM,
        Tpf::A8B8G8R8_SINT => PixelFormat::A8B8G8R8_SINT,
        Tpf::A8B8G8R8_UINT => PixelFormat::A8B8G8R8_UINT,
        Tpf::R5G6B5_UNORM => PixelFormat::R5G6B5_UNORM,
        Tpf::B5G6R5_UNORM => PixelFormat::B5G6R5_UNORM,
        Tpf::A1R5G5B5_UNORM => PixelFormat::A1R5G5B5_UNORM,
        Tpf::A2B10G10R10_UNORM => PixelFormat::A2B10G10R10_UNORM,
        Tpf::A2B10G10R10_UINT => PixelFormat::A2B10G10R10_UINT,
        Tpf::A2R10G10B10_UNORM => PixelFormat::A2R10G10B10_UNORM,
        Tpf::A1B5G5R5_UNORM => PixelFormat::A1B5G5R5_UNORM,
        Tpf::A5B5G5R1_UNORM => PixelFormat::A5B5G5R1_UNORM,
        Tpf::R8_UNORM => PixelFormat::R8_UNORM,
        Tpf::R8_SNORM => PixelFormat::R8_SNORM,
        Tpf::R8_SINT => PixelFormat::R8_SINT,
        Tpf::R8_UINT => PixelFormat::R8_UINT,
        Tpf::R16G16B16A16_FLOAT => PixelFormat::R16G16B16A16_FLOAT,
        Tpf::R16G16B16A16_UNORM => PixelFormat::R16G16B16A16_UNORM,
        Tpf::R16G16B16A16_SNORM => PixelFormat::R16G16B16A16_SNORM,
        Tpf::R16G16B16A16_SINT => PixelFormat::R16G16B16A16_SINT,
        Tpf::R16G16B16A16_UINT => PixelFormat::R16G16B16A16_UINT,
        Tpf::B10G11R11_FLOAT => PixelFormat::B10G11R11_FLOAT,
        Tpf::R32G32B32A32_UINT => PixelFormat::R32G32B32A32_UINT,
        Tpf::BC1_RGBA_UNORM => PixelFormat::BC1_RGBA_UNORM,
        Tpf::BC2_UNORM => PixelFormat::BC2_UNORM,
        Tpf::BC3_UNORM => PixelFormat::BC3_UNORM,
        Tpf::BC4_UNORM => PixelFormat::BC4_UNORM,
        Tpf::BC4_SNORM => PixelFormat::BC4_SNORM,
        Tpf::BC5_UNORM => PixelFormat::BC5_UNORM,
        Tpf::BC5_SNORM => PixelFormat::BC5_SNORM,
        Tpf::BC7_UNORM => PixelFormat::BC7_UNORM,
        Tpf::BC6H_UFLOAT => PixelFormat::BC6H_UFLOAT,
        Tpf::BC6H_SFLOAT => PixelFormat::BC6H_SFLOAT,
        Tpf::ASTC_2D_4X4_UNORM => PixelFormat::ASTC_2D_4X4_UNORM,
        Tpf::B8G8R8A8_UNORM => PixelFormat::B8G8R8A8_UNORM,
        Tpf::R32G32B32A32_FLOAT => PixelFormat::R32G32B32A32_FLOAT,
        Tpf::R32G32B32A32_SINT => PixelFormat::R32G32B32A32_SINT,
        Tpf::R32G32_FLOAT => PixelFormat::R32G32_FLOAT,
        Tpf::R32G32_SINT => PixelFormat::R32G32_SINT,
        Tpf::R32_FLOAT => PixelFormat::R32_FLOAT,
        Tpf::R16_FLOAT => PixelFormat::R16_FLOAT,
        Tpf::R16_UNORM => PixelFormat::R16_UNORM,
        Tpf::R16_SNORM => PixelFormat::R16_SNORM,
        Tpf::R16_UINT => PixelFormat::R16_UINT,
        Tpf::R16_SINT => PixelFormat::R16_SINT,
        Tpf::R16G16_UNORM => PixelFormat::R16G16_UNORM,
        Tpf::R16G16_FLOAT => PixelFormat::R16G16_FLOAT,
        Tpf::R16G16_UINT => PixelFormat::R16G16_UINT,
        Tpf::R16G16_SINT => PixelFormat::R16G16_SINT,
        Tpf::R16G16_SNORM => PixelFormat::R16G16_SNORM,
        Tpf::R32G32B32_FLOAT => PixelFormat::R32G32B32_FLOAT,
        Tpf::A8B8G8R8_SRGB => PixelFormat::A8B8G8R8_SRGB,
        Tpf::R8G8_UNORM => PixelFormat::R8G8_UNORM,
        Tpf::R8G8_SNORM => PixelFormat::R8G8_SNORM,
        Tpf::R8G8_SINT => PixelFormat::R8G8_SINT,
        Tpf::R8G8_UINT => PixelFormat::R8G8_UINT,
        Tpf::R32G32_UINT => PixelFormat::R32G32_UINT,
        Tpf::R16G16B16X16_FLOAT => PixelFormat::R16G16B16X16_FLOAT,
        Tpf::R32_UINT => PixelFormat::R32_UINT,
        Tpf::R32_SINT => PixelFormat::R32_SINT,
        Tpf::ASTC_2D_8X8_UNORM => PixelFormat::ASTC_2D_8X8_UNORM,
        Tpf::ASTC_2D_8X5_UNORM => PixelFormat::ASTC_2D_8X5_UNORM,
        Tpf::ASTC_2D_5X4_UNORM => PixelFormat::ASTC_2D_5X4_UNORM,
        Tpf::B8G8R8A8_SRGB => PixelFormat::B8G8R8A8_SRGB,
        Tpf::BC1_RGBA_SRGB => PixelFormat::BC1_RGBA_SRGB,
        Tpf::BC2_SRGB => PixelFormat::BC2_SRGB,
        Tpf::BC3_SRGB => PixelFormat::BC3_SRGB,
        Tpf::BC7_SRGB => PixelFormat::BC7_SRGB,
        Tpf::A4B4G4R4_UNORM => PixelFormat::A4B4G4R4_UNORM,
        Tpf::G4R4_UNORM => PixelFormat::G4R4_UNORM,
        Tpf::ASTC_2D_4X4_SRGB => PixelFormat::ASTC_2D_4X4_SRGB,
        Tpf::ASTC_2D_8X8_SRGB => PixelFormat::ASTC_2D_8X8_SRGB,
        Tpf::ASTC_2D_8X5_SRGB => PixelFormat::ASTC_2D_8X5_SRGB,
        Tpf::ASTC_2D_5X4_SRGB => PixelFormat::ASTC_2D_5X4_SRGB,
        Tpf::ASTC_2D_5X5_UNORM => PixelFormat::ASTC_2D_5X5_UNORM,
        Tpf::ASTC_2D_5X5_SRGB => PixelFormat::ASTC_2D_5X5_SRGB,
        Tpf::ASTC_2D_10X8_UNORM => PixelFormat::ASTC_2D_10X8_UNORM,
        Tpf::ASTC_2D_10X8_SRGB => PixelFormat::ASTC_2D_10X8_SRGB,
        Tpf::ASTC_2D_6X6_UNORM => PixelFormat::ASTC_2D_6X6_UNORM,
        Tpf::ASTC_2D_6X6_SRGB => PixelFormat::ASTC_2D_6X6_SRGB,
        Tpf::ASTC_2D_10X6_UNORM => PixelFormat::ASTC_2D_10X6_UNORM,
        Tpf::ASTC_2D_10X6_SRGB => PixelFormat::ASTC_2D_10X6_SRGB,
        Tpf::ASTC_2D_10X5_UNORM => PixelFormat::ASTC_2D_10X5_UNORM,
        Tpf::ASTC_2D_10X5_SRGB => PixelFormat::ASTC_2D_10X5_SRGB,
        Tpf::ASTC_2D_10X10_UNORM => PixelFormat::ASTC_2D_10X10_UNORM,
        Tpf::ASTC_2D_10X10_SRGB => PixelFormat::ASTC_2D_10X10_SRGB,
        Tpf::ASTC_2D_12X10_UNORM => PixelFormat::ASTC_2D_12X10_UNORM,
        Tpf::ASTC_2D_12X10_SRGB => PixelFormat::ASTC_2D_12X10_SRGB,
        Tpf::ASTC_2D_12X12_UNORM => PixelFormat::ASTC_2D_12X12_UNORM,
        Tpf::ASTC_2D_12X12_SRGB => PixelFormat::ASTC_2D_12X12_SRGB,
        Tpf::ASTC_2D_8X6_UNORM => PixelFormat::ASTC_2D_8X6_UNORM,
        Tpf::ASTC_2D_8X6_SRGB => PixelFormat::ASTC_2D_8X6_SRGB,
        Tpf::ASTC_2D_6X5_UNORM => PixelFormat::ASTC_2D_6X5_UNORM,
        Tpf::ASTC_2D_6X5_SRGB => PixelFormat::ASTC_2D_6X5_SRGB,
        Tpf::E5B9G9R9_FLOAT => PixelFormat::E5B9G9R9_FLOAT,
        Tpf::D32_FLOAT => PixelFormat::D32_FLOAT,
        Tpf::D16_UNORM => PixelFormat::D16_UNORM,
        Tpf::X8_D24_UNORM => PixelFormat::X8_D24_UNORM,
        Tpf::S8_UINT => PixelFormat::S8_UINT,
        Tpf::D24_UNORM_S8_UINT => PixelFormat::D24_UNORM_S8_UINT,
        Tpf::S8_UINT_D24_UNORM => PixelFormat::S8_UINT_D24_UNORM,
        Tpf::D32_FLOAT_S8_UINT => PixelFormat::D32_FLOAT_S8_UINT,
    };
    TexturePixelFormat(pf as u32)
}

fn to_lichii_varying_state(state: &VaryingState) -> sr::varying_state::VaryingState {
    sr::varying_state::VaryingState { mask: state.mask }
}

fn from_lichii_varying_state(state: &sr::varying_state::VaryingState) -> VaryingState {
    VaryingState { mask: state.mask }
}

fn from_lichii_storage_write_extent(
    ext: sr::storage_write_extent::StorageWriteExtent,
) -> StorageWriteExtent {
    StorageWriteExtent {
        bounded: ext.bounded,
        guarded: ext.guarded,
        const_end: ext.const_end,
        local_stride: ext.local_stride,
        group_stride: ext.group_stride,
        guard_const: ext.guard_const,
        guard_local_stride: ext.guard_local_stride,
        guard_group_stride: ext.guard_group_stride,
    }
}

fn from_lichii_mesh_info(mesh: &sr::shader_info::MeshInfo) -> MeshInfo {
    MeshInfo {
        payload_words: mesh.payload_words,
        max_vertices: mesh.max_vertices,
        max_primitives: mesh.max_primitives,
        topology: mesh.topology,
        vertex_lines: mesh.vertex_lines.clone(),
        primitive_lines: mesh.primitive_lines.clone(),
    }
}

fn to_lichii_mesh_info(mesh: &MeshInfo) -> sr::shader_info::MeshInfo {
    sr::shader_info::MeshInfo {
        payload_words: mesh.payload_words,
        max_vertices: mesh.max_vertices,
        max_primitives: mesh.max_primitives,
        topology: mesh.topology,
        vertex_lines: mesh.vertex_lines.clone(),
        primitive_lines: mesh.primitive_lines.clone(),
    }
}

fn from_lichii_info(src: &sr::shader_info::Info) -> Info {
    let mut legacy_stores_mapping = BTreeMap::new();
    for (&k, &v) in &src.legacy_stores_mapping {
        legacy_stores_mapping.insert(Attribute(k as u64), Attribute(v as u64));
    }
    Info {
        is_task: src.is_task,
        is_mesh: src.is_mesh,
        uses_workgroup_id: src.uses_workgroup_id,
        uses_local_invocation_id: src.uses_local_invocation_id,
        uses_invocation_id: src.uses_invocation_id,
        uses_invocation_info: src.uses_invocation_info,
        uses_sample_id: src.uses_sample_id,
        uses_is_helper_invocation: src.uses_is_helper_invocation,
        uses_subgroup_invocation_id: src.uses_subgroup_invocation_id,
        uses_subgroup_shuffles: src.uses_subgroup_shuffles,
        uses_quad_shuffles: src.uses_quad_shuffles,
        uses_patches: src.uses_patches,
        interpolation: std::array::from_fn(|i| from_lichii_interpolation(src.interpolation[i])),
        loads: from_lichii_varying_state(&src.loads),
        stores: from_lichii_varying_state(&src.stores),
        indexed_stores: from_lichii_varying_state(&src.indexed_stores),
        passthrough: from_lichii_varying_state(&src.passthrough),
        legacy_stores_mapping,
        loads_indexed_attributes: src.loads_indexed_attributes,
        stores_frag_color: src.stores_frag_color,
        frag_color_components: src.frag_color_components,
        stores_sample_mask: src.stores_sample_mask,
        stores_frag_depth: src.stores_frag_depth,
        stores_tess_level_outer: src.stores_tess_level_outer,
        stores_tess_level_inner: src.stores_tess_level_inner,
        stores_indexed_attributes: src.stores_indexed_attributes,
        position_on_far_plane: src.position_on_far_plane,
        stores_global_memory: src.stores_global_memory,
        uses_local_memory: src.uses_local_memory,
        uses_derivatives: src.uses_derivatives,
        uses_subgroup_vote: src.uses_subgroup_vote,
        demoted_conditional_barrier: src.demoted_conditional_barrier,
        orders_warp_shared_memory: src.orders_warp_shared_memory,
        uses_barrier_vote: src.uses_barrier_vote,
        uses_subgroup_mask: src.uses_subgroup_mask,
        uses_fswzadd: src.uses_fswzadd,
        uses_global_memory: src.uses_global_memory,
        requires_coherent_global_memory: src.requires_coherent_global_memory,
        requires_coherent_image_memory: src.requires_coherent_image_memory,
        binds_unmapped_pointer_word: src.binds_unmapped_pointer_word,
        uses_cooperative_matrix: src.uses_cooperative_matrix,
        native_global_bounds: src.native_global_bounds,
        uses_rescaling_uniform: src.uses_rescaling_uniform,
        uses_cbuf_indirect: src.uses_cbuf_indirect,
        uses_render_area: src.uses_render_area,
        constant_buffer_mask: src.constant_buffer_mask,
        constant_buffer_used_sizes: src.constant_buffer_used_sizes,
        nvn_buffer_base: src.nvn_buffer_base,
        nvn_buffer_used: src.nvn_buffer_used,
        requires_layer_emulation: src.requires_layer_emulation,
        emulated_layer: Attribute(src.emulated_layer as u64),
        used_clip_distances: src.used_clip_distances,
        constant_buffer_descriptors: src
            .constant_buffer_descriptors
            .iter()
            .map(|d| ConstantBufferDescriptor { index: d.index, count: d.count })
            .collect(),
        storage_buffers_descriptors: src
            .storage_buffers_descriptors
            .iter()
            .map(|d| StorageBufferDescriptor {
                cbuf_index: d.cbuf_index,
                cbuf_offset: d.cbuf_offset,
                count: d.count,
                is_written: d.is_written,
                indirect_offset: d.indirect_offset,
                write_extent: from_lichii_storage_write_extent(d.write_extent),
                is_bindless_cbuf: d.is_bindless_cbuf,
            })
            .collect(),
        texture_buffer_descriptors: src
            .texture_buffer_descriptors
            .iter()
            .map(|d| TextureBufferDescriptor {
                has_secondary: d.has_secondary,
                cbuf_index: d.cbuf_index,
                cbuf_offset: d.cbuf_offset,
                shift_left: d.shift_left,
                secondary_cbuf_index: d.secondary_cbuf_index,
                secondary_cbuf_offset: d.secondary_cbuf_offset,
                secondary_shift_left: d.secondary_shift_left,
                count: d.count,
                size_shift: d.size_shift,
                handle_program: d.handle_program,
            })
            .collect(),
        image_buffer_descriptors: src
            .image_buffer_descriptors
            .iter()
            .map(|d| ImageBufferDescriptor {
                format: from_lichii_image_format(d.format),
                is_written: d.is_written,
                is_read: d.is_read,
                is_integer: d.is_integer,
                cbuf_index: d.cbuf_index,
                cbuf_offset: d.cbuf_offset,
                count: d.count,
                size_shift: d.size_shift,
                handle_program: d.handle_program,
            })
            .collect(),
        texture_descriptors: src
            .texture_descriptors
            .iter()
            .map(|d| TextureDescriptor {
                type_: from_lichii_texture_type(d.ty),
                is_depth: d.is_depth,
                is_multisample: d.is_multisample,
                is_integer: d.is_integer,
                has_secondary: d.has_secondary,
                cbuf_index: d.cbuf_index,
                cbuf_offset: d.cbuf_offset,
                shift_left: d.shift_left,
                secondary_cbuf_index: d.secondary_cbuf_index,
                secondary_cbuf_offset: d.secondary_cbuf_offset,
                secondary_shift_left: d.secondary_shift_left,
                count: d.count,
                size_shift: d.size_shift,
                handle_program: d.handle_program,
                is_descriptor_array: d.is_descriptor_array,
                handle_is_pointer_word: d.handle_is_pointer_word,
            })
            .collect(),
        handle_programs: src.handle_programs.clone(),
        image_descriptors: src
            .image_descriptors
            .iter()
            .map(|d| ImageDescriptor {
                type_: from_lichii_texture_type(d.ty),
                format: from_lichii_image_format(d.format),
                is_written: d.is_written,
                is_read: d.is_read,
                is_integer: d.is_integer,
                cbuf_index: d.cbuf_index,
                cbuf_offset: d.cbuf_offset,
                count: d.count,
                size_shift: d.size_shift,
                is_byte_addressed: d.is_byte_addressed,
                handle_program: d.handle_program,
                read_format: d.read_format.map(from_lichii_texture_pixel_format),
            })
            .collect(),
    }
}

fn from_lichii_program(inner: sr::frontend::ir::program::Program) -> Program {
    Program {
        info: from_lichii_info(&inner.info),
        stage: from_lichii_stage(inner.stage),
        workgroup_size: inner.workgroup_size,
        output_topology: from_lichii_output_topology(inner.output_topology),
        output_vertices: inner.output_vertices,
        invocations: inner.invocations,
        local_memory_size: inner.local_memory_size,
        shared_memory_size: inner.shared_memory_size,
        is_geometry_passthrough: inner.is_geometry_passthrough,
        mesh: from_lichii_mesh_info(&inner.mesh),
        body: Some(Arc::new(inner)),
    }
}

fn sync_from_body(program: &mut Program) {
    if let Some(body) = program.body.as_deref() {
        program.info = from_lichii_info(&body.info);
        program.stage = from_lichii_stage(body.stage);
        program.workgroup_size = body.workgroup_size;
        program.output_topology = from_lichii_output_topology(body.output_topology);
        program.output_vertices = body.output_vertices;
        program.invocations = body.invocations;
        program.local_memory_size = body.local_memory_size;
        program.shared_memory_size = body.shared_memory_size;
        program.is_geometry_passthrough = body.is_geometry_passthrough;
        program.mesh = from_lichii_mesh_info(&body.mesh);
    }
}

fn to_lichii_host_info(
    host_info: &HostTranslateInfo,
) -> sr::host_translate_info::HostTranslateInfo {
    let ResolutionScalingInfo { up_scale, down_shift, up_factor, down_factor, active, .. } =
        settings::values.resolution_info;
    sr::host_translate_info::HostTranslateInfo {
        min_ssbo_alignment: host_info.min_ssbo_alignment,
        max_per_stage_descriptor_sampled_images: host_info.max_per_stage_descriptor_sampled_images,
        max_per_stage_resources: host_info.max_per_stage_resources,
        max_per_stage_descriptor_storage_buffers: host_info
            .max_per_stage_descriptor_storage_buffers,
        max_per_stage_descriptor_samplers: host_info.max_per_stage_descriptor_samplers,
        max_descriptor_set_samplers: host_info.max_descriptor_set_samplers,
        max_descriptor_set_uniform_buffers: host_info.max_descriptor_set_uniform_buffers,
        max_descriptor_set_uniform_buffers_dynamic: host_info
            .max_descriptor_set_uniform_buffers_dynamic,
        max_descriptor_set_storage_buffers: host_info.max_descriptor_set_storage_buffers,
        max_descriptor_set_storage_buffers_dynamic: host_info
            .max_descriptor_set_storage_buffers_dynamic,
        max_descriptor_set_sampled_images: host_info.max_descriptor_set_sampled_images,
        max_descriptor_set_storage_images: host_info.max_descriptor_set_storage_images,
        max_descriptor_set_input_attachments: host_info.max_descriptor_set_input_attachements,
        max_compute_shared_memory_size: host_info.max_compute_shared_memory_size,
        support_float64: host_info.support_float64,
        support_float16: host_info.support_float16,
        support_int64: host_info.support_int64,
        needs_demote_reorder: host_info.needs_demote_reorder,
        support_snorm_render_buffer: host_info.support_snorm_render_buffer,
        support_viewport_index_layer: host_info.support_viewport_index_layer,
        support_viewport_mask: host_info.support_viewport_mask,
        support_geometry_shader_passthrough: host_info.support_geometry_shader_passthrough,
        support_conditional_barrier: host_info.support_conditional_barrier,
        single_lane_geometry_subgroups: host_info.single_lane_geometry_subgroups,
        support_byte_addressed_r16: host_info.support_byte_addressed_r16,
        support_handle_table_arrays: host_info.support_handle_table_arrays,
        needs_lrz_disable: host_info.needs_lrz_disable,
        needs_typeless_read_formats: host_info.needs_typeless_read_formats,
        support_storage_image_extended_formats: host_info.support_storage_image_extended_formats,
        resolution_info: sr::host_translate_info::ResolutionInfo {
            active,
            up_scale,
            down_shift,
            up_factor,
            down_factor,
        },
        renderer_debug: false,
    }
}

fn to_lichii_profile(profile: &Profile) -> sr::profile::Profile {
    sr::profile::Profile {
        supported_spirv: profile.supported_spirv,
        unified_descriptor_binding: profile.unified_descriptor_binding,
        separate_texture_arrays: profile.separate_texture_arrays,
        support_descriptor_aliasing: profile.support_descriptor_aliasing,
        support_int8: profile.support_int8,
        support_uniform_and_storage_buffer_8bit: profile.support_uniform_and_storage_buffer_8bit,
        support_storage_buffer_8bit: profile.support_storage_buffer_8bit,
        support_int16: profile.support_int16,
        support_uniform_and_storage_buffer_16bit: profile.support_uniform_and_storage_buffer_16bit,
        support_storage_buffer_16bit: profile.support_storage_buffer_16bit,
        support_int64: profile.support_int64,
        support_vertex_instance_id: profile.support_vertex_instance_id,
        support_float_controls: profile.support_float_controls,
        support_separate_denorm_behavior: profile.support_separate_denorm_behavior,
        support_separate_rounding_mode: profile.support_separate_rounding_mode,
        support_fp16_denorm_preserve: profile.support_fp16_denorm_preserve,
        support_fp16_rounding_rte: profile.support_fp16_rounding_rte,
        fp16_float_controls_shared_with_fp64: profile.fp16_float_controls_shared_with_fp64,
        fp16_float_controls_independent_of_fp32: profile.fp16_float_controls_independent_of_fp32,
        support_fp64_rounding_rte: profile.support_fp64_rounding_rte,
        support_fp64_denorm_preserve: profile.support_fp64_denorm_preserve,
        support_fp32_denorm_preserve: profile.support_fp32_denorm_preserve,
        support_fp16_denorm_flush: profile.support_fp16_denorm_flush,
        support_fp32_denorm_flush: profile.support_fp32_denorm_flush,
        support_fp16_signed_zero_nan_preserve: profile.support_fp16_signed_zero_nan_preserve,
        support_fp32_signed_zero_nan_preserve: profile.support_fp32_signed_zero_nan_preserve,
        support_fp64_signed_zero_nan_preserve: profile.support_fp64_signed_zero_nan_preserve,
        support_explicit_workgroup_layout: profile.support_explicit_workgroup_layout,
        support_workgroup_layout_8bit_access: profile.support_workgroup_layout_8bit_access,
        support_workgroup_layout_16bit_access: profile.support_workgroup_layout_16bit_access,
        support_shader_quad_control: profile.support_shader_quad_control,
        support_maximal_reconvergence: profile.support_maximal_reconvergence,
        support_quad_shuffles: profile.support_quad_shuffles,
        support_vote: profile.support_vote,
        support_shuffle_relative: profile.support_shuffle_relative,
        supported_subgroup_stages: profile.supported_subgroup_stages,
        support_viewport_index_layer_non_geometry: profile
            .support_viewport_index_layer_non_geometry,
        support_viewport_mask: profile.support_viewport_mask,
        support_typeless_image_loads: profile.support_typeless_image_loads,
        support_demote_to_helper_invocation: profile.support_demote_to_helper_invocation,
        support_int64_atomics: profile.support_int64_atomics,
        support_shared_int64_atomics: profile.support_shared_int64_atomics,
        support_derivative_control: profile.support_derivative_control,
        support_geometry_shader_passthrough: profile.support_geometry_shader_passthrough,
        support_native_ndc: profile.support_native_ndc,
        support_scaled_attributes: profile.support_scaled_attributes,
        support_multi_viewport: profile.support_multi_viewport,
        support_geometry_streams: profile.support_geometry_streams,
        support_sampled_image_array_nonuniform_indexing: profile
            .support_sampled_image_array_nonuniform_indexing,
        support_storage_image_array_nonuniform_indexing: profile
            .support_storage_image_array_nonuniform_indexing,
        support_uniform_texel_buffer_array_nonuniform_indexing: profile
            .support_uniform_texel_buffer_array_nonuniform_indexing,
        support_storage_texel_buffer_array_nonuniform_indexing: profile
            .support_storage_texel_buffer_array_nonuniform_indexing,
        select_global_memory_buffer: profile.select_global_memory_buffer,
        route_single_candidates: profile.route_single_candidates,
        warp_size_potentially_larger_than_guest: profile.warp_size_potentially_larger_than_guest,
        lower_left_origin_mode: profile.lower_left_origin_mode,
        need_declared_frag_colors: profile.need_declared_frag_colors,
        need_gather_subpixel_offset: profile.need_gather_subpixel_offset,
        has_broken_spirv_clamp: profile.has_broken_spirv_clamp,
        has_broken_spirv_position_input: profile.has_broken_spirv_position_input,
        has_broken_unsigned_image_offsets: profile.has_broken_unsigned_image_offsets,
        has_broken_signed_operations: profile.has_broken_signed_operations,
        has_broken_fp16_float_controls: profile.has_broken_fp16_float_controls,
        max_compute_shared_memory_size: profile.max_compute_shared_memory_size,
        has_broken_fp32_denorm_flush: profile.has_broken_fp32_denorm_flush,
        ignore_nan_fp_comparisons: profile.ignore_nan_fp_comparisons,
        has_broken_spirv_subgroup_mask_vector_extract_dynamic: profile
            .has_broken_spirv_subgroup_mask_vector_extract_dynamic,
        has_broken_spirv_subgroup_shuffle: profile.has_broken_spirv_subgroup_shuffle,
        has_broken_spirv_fragment_shuffle: profile.has_broken_spirv_fragment_shuffle,
        support_cooperative_hmma: profile.support_cooperative_hmma,
        support_cooperative_hmma_16x16x16: false,
        support_cooperative_hmma_8x8x8: false,
        support_cooperative_hmma_8x16x16: false,
        software_hmma_through_shared_memory: false,
        max_subgroup_size: profile.max_subgroup_size,
        has_broken_robust: profile.has_broken_robust,
        has_broken_global_memory_search_call: profile.has_broken_global_memory_search_call,
        has_broken_mesh_user_sgprs: profile.has_broken_mesh_user_sgprs,
        min_ssbo_alignment: profile.min_ssbo_alignment,
        max_user_clip_distances: profile.max_user_clip_distances,
        fix_bloom_effects: false,
        disable_shader_loop_safety_checks: false,
    }
}

fn to_lichii_attribute_type(ty: AttributeType) -> sr::runtime_info::AttributeType {
    match ty {
        AttributeType::Float => sr::runtime_info::AttributeType::Float,
        AttributeType::SignedInt => sr::runtime_info::AttributeType::SignedInt,
        AttributeType::UnsignedInt => sr::runtime_info::AttributeType::UnsignedInt,
        AttributeType::SignedScaled => sr::runtime_info::AttributeType::SignedScaled,
        AttributeType::UnsignedScaled => sr::runtime_info::AttributeType::UnsignedScaled,
        AttributeType::Disabled => sr::runtime_info::AttributeType::Disabled,
    }
}

fn to_lichii_compare_function(func: CompareFunction) -> sr::runtime_info::CompareFunction {
    match func {
        CompareFunction::Never => sr::runtime_info::CompareFunction::Never,
        CompareFunction::Less => sr::runtime_info::CompareFunction::Less,
        CompareFunction::Equal => sr::runtime_info::CompareFunction::Equal,
        CompareFunction::LessThanEqual => sr::runtime_info::CompareFunction::LessThanEqual,
        CompareFunction::Greater => sr::runtime_info::CompareFunction::Greater,
        CompareFunction::NotEqual => sr::runtime_info::CompareFunction::NotEqual,
        CompareFunction::GreaterThanEqual => sr::runtime_info::CompareFunction::GreaterThanEqual,
        CompareFunction::Always => sr::runtime_info::CompareFunction::Always,
    }
}

fn to_lichii_tess_primitive(p: TessPrimitive) -> sr::runtime_info::TessPrimitive {
    match p {
        TessPrimitive::Isolines => sr::runtime_info::TessPrimitive::Isolines,
        TessPrimitive::Triangles => sr::runtime_info::TessPrimitive::Triangles,
        TessPrimitive::Quads => sr::runtime_info::TessPrimitive::Quads,
    }
}

fn to_lichii_tess_spacing(s: TessSpacing) -> sr::runtime_info::TessSpacing {
    match s {
        TessSpacing::Equal => sr::runtime_info::TessSpacing::Equal,
        TessSpacing::FractionalOdd => sr::runtime_info::TessSpacing::FractionalOdd,
        TessSpacing::FractionalEven => sr::runtime_info::TessSpacing::FractionalEven,
    }
}

fn to_lichii_input_topology(t: InputTopology) -> sr::runtime_info::InputTopology {
    match t {
        InputTopology::Points => sr::runtime_info::InputTopology::Points,
        InputTopology::Lines => sr::runtime_info::InputTopology::Lines,
        InputTopology::LinesAdjacency => sr::runtime_info::InputTopology::LinesAdjacency,
        InputTopology::Triangles => sr::runtime_info::InputTopology::Triangles,
        InputTopology::TrianglesAdjacency => sr::runtime_info::InputTopology::TrianglesAdjacency,
    }
}

fn to_lichii_runtime_info(rt: &RuntimeInfo) -> sr::runtime_info::RuntimeInfo {
    let mut legacy_map = BTreeMap::new();
    for (&k, &v) in &rt.previous_stage_legacy_stores_mapping {
        if let (Some(lk), Some(lv)) = (
            sr::frontend::ir::attribute::Attribute::try_from_u32(k.0 as u32),
            sr::frontend::ir::attribute::Attribute::try_from_u32(v.0 as u32),
        ) {
            legacy_map.insert(lk, lv);
        }
    }
    let mut xfb_varyings = [sr::runtime_info::TransformFeedbackVarying::default(); 256];
    for (dst, &TransformFeedbackVarying { buffer, stream, stride, offset, components }) in
        xfb_varyings.iter_mut().zip(rt.xfb_varyings.iter())
    {
        *dst = sr::runtime_info::TransformFeedbackVarying {
            buffer,
            stream,
            stride,
            offset,
            components,
        };
    }
    sr::runtime_info::RuntimeInfo {
        generic_input_types: std::array::from_fn(|i| {
            to_lichii_attribute_type(rt.generic_input_types[i])
        }),
        previous_stage_stores: to_lichii_varying_state(&rt.previous_stage_stores),
        per_primitive_generics: rt.per_primitive_generics,
        per_primitive_flat: rt.per_primitive_flat,
        primitive_id_location: rt.primitive_id_location,
        mesh_primitive_id_base: rt.mesh_primitive_id_base,
        noperspective_outputs: rt.noperspective_outputs,
        scaled_noperspective_inputs: rt.scaled_noperspective_inputs,
        previous_stage_legacy_stores_mapping: legacy_map,
        convert_depth_mode: rt.convert_depth_mode,
        force_early_z: rt.force_early_z,
        quantize_frag_depth_d24: rt.quantize_frag_depth_d24,
        tess_primitive: to_lichii_tess_primitive(rt.tess_primitive),
        tess_spacing: to_lichii_tess_spacing(rt.tess_spacing),
        tess_clockwise: rt.tess_clockwise,
        input_topology: to_lichii_input_topology(rt.input_topology),
        fixed_state_point_size: rt.fixed_state_point_size,
        alpha_test_func: rt.alpha_test_func.map(to_lichii_compare_function),
        alpha_test_reference: rt.alpha_test_reference,
        y_negate: rt.y_negate,
        xfb_varyings,
        xfb_count: rt.xfb_count,
        color_output_types: std::array::from_fn(|i| {
            to_lichii_attribute_type(rt.color_output_types[i])
        }),
        dual_source_blend: rt.dual_source_blend,
        mesh_as_compute: rt.mesh_as_compute,
        mesh_output_binding: rt.mesh_output_binding,
        mesh_task_payload_binding: rt.mesh_task_payload_binding,
        mesh_task_offsets_binding: rt.mesh_task_offsets_binding,
        mesh_task_args_binding: rt.mesh_task_args_binding,
        mesh_task_payload_stride: rt.mesh_task_payload_stride,
    }
}

fn to_lichii_bindings(b: &Bindings) -> sr::backend::bindings::Bindings {
    sr::backend::bindings::Bindings {
        unified: b.unified,
        uniform_buffer: b.uniform_buffer,
        storage_buffer: b.storage_buffer,
        texture: b.texture,
        image: b.image,
        texture_scaling_index: b.texture_scaling_index,
        image_scaling_index: b.image_scaling_index,
        separate_texture: b.separate_texture,
    }
}

fn copy_from_lichii_bindings(dst: &mut Bindings, src: sr::backend::bindings::Bindings) {
    dst.unified = src.unified;
    dst.uniform_buffer = src.uniform_buffer;
    dst.storage_buffer = src.storage_buffer;
    dst.texture = src.texture;
    dst.image = src.image;
    dst.texture_scaling_index = src.texture_scaling_index;
    dst.image_scaling_index = src.image_scaling_index;
    dst.separate_texture = src.separate_texture;
}

fn convert_sr_error(err: sr::exception::ShaderError) -> ShaderError {
    match err {
        sr::exception::ShaderError::LogicError(m) => ShaderError::Logic(m),
        sr::exception::ShaderError::RuntimeError(m)
        | sr::exception::ShaderError::InvalidArgument(m) => ShaderError::Runtime(m),
        sr::exception::ShaderError::NotImplemented(m) => ShaderError::NotImplemented(m),
    }
}

/// Adapter implementing `nx2_shader_lichii::environment::Environment` over `nx2-lichii`'s
/// `Environment` trait, preserving exact `ShaderError` variants across panic unwinding.
struct EnvBridge<'a> {
    env: &'a mut dyn Environment,
    sph: sr::program_header::ProgramHeader,
    mesh_primitive_header: sr::program_header::ProgramHeader,
    caches: sr::environment::EnvironmentCaches,
    error: RefCell<Option<ShaderError>>,
}

impl<'a> EnvBridge<'a> {
    fn new(env: &'a mut dyn Environment) -> Self {
        let sph = to_lichii_sph(env.sph());
        let mesh_primitive_header = to_lichii_sph(env.mesh_primitive_header());
        Self {
            env,
            sph,
            mesh_primitive_header,
            caches: sr::environment::EnvironmentCaches::default(),
            error: RefCell::new(None),
        }
    }

    fn unwrap_or_abort<T>(&self, res: ShaderResult<T>) -> T {
        match res {
            Ok(v) => v,
            Err(err) => {
                let msg = err.to_string();
                let mut slot = self.error.borrow_mut();
                if slot.is_none() {
                    *slot = Some(err);
                }
                drop(slot);
                sr::exception::throw_runtime_error(msg)
            }
        }
    }

    fn take_error(&self) -> Option<ShaderError> {
        self.error.borrow_mut().take()
    }
}

impl sr::environment::Environment for EnvBridge<'_> {
    fn read_instruction(&mut self, address: u32) -> u64 {
        let res = self.env.read_instruction(address);
        self.unwrap_or_abort(res)
    }

    fn translate_program_address(&self, address: u32) -> u32 {
        let res = self.env.translate_program_address(address);
        self.unwrap_or_abort(res)
    }

    fn is_native_program(&self) -> bool {
        self.env.is_native_program()
    }

    fn is_cbuf_storage_buffer_pointer(&mut self, index: u32, offset: u32) -> bool {
        let res = self.env.is_cbuf_storage_buffer_pointer(index, offset);
        self.unwrap_or_abort(res)
    }

    fn is_cbuf_indirect_storage_buffer_pointer(
        &mut self,
        index: u32,
        offset: u32,
        indirect: u32,
    ) -> bool {
        let res = self.env.is_cbuf_indirect_storage_buffer_pointer(index, offset, indirect);
        self.unwrap_or_abort(res)
    }

    fn null_storage_pointer_slots(&self) -> Vec<(u32, u32)> {
        self.env.null_storage_pointer_slots()
    }

    fn mapped_storage_pointer_keys(&self) -> Vec<u64> {
        self.env.mapped_storage_pointer_keys()
    }

    fn read_cbuf_value(&mut self, cbuf_index: u32, cbuf_offset: u32) -> u32 {
        let res = self.env.read_cbuf_value(cbuf_index, cbuf_offset);
        self.unwrap_or_abort(res)
    }

    fn read_texture_type(&mut self, raw_handle: u32) -> sr::shader_info::TextureType {
        let res = self.env.read_texture_type(raw_handle);
        to_lichii_texture_type(self.unwrap_or_abort(res))
    }

    fn read_texture_pixel_format(
        &mut self,
        raw_handle: u32,
    ) -> sr::shader_info::TexturePixelFormat {
        let res = self.env.read_texture_pixel_format(raw_handle);
        to_lichii_texture_pixel_format(self.unwrap_or_abort(res))
    }

    fn is_texture_pixel_format_integer(&mut self, raw_handle: u32) -> bool {
        let res = self.env.is_texture_pixel_format_integer(raw_handle);
        self.unwrap_or_abort(res)
    }

    fn read_viewport_transform_state(&mut self) -> u32 {
        self.env.read_viewport_transform_state()
    }

    fn texture_bound_buffer(&self) -> u32 {
        self.env.texture_bound_buffer()
    }

    fn texture_bound_buffer_is_register(&self) -> Option<bool> {
        self.env.texture_bound_buffer_is_register()
    }

    fn local_memory_size(&self) -> u32 {
        self.env.local_memory_size()
    }

    fn local_memory_high_size(&mut self) -> u32 {
        let res = self.env.local_memory_high_size();
        self.unwrap_or_abort(res)
    }

    fn shared_memory_size(&self) -> u32 {
        self.env.shared_memory_size()
    }

    fn workgroup_size(&self) -> [u32; 3] {
        self.env.workgroup_size()
    }

    fn has_hle_macro_state(&self) -> bool {
        self.env.has_hle_macro_state()
    }

    fn has_native_instructions(&self) -> bool {
        self.env.has_native_instructions()
    }

    fn get_replace_const_buffer(
        &mut self,
        bank: u32,
        offset: u32,
    ) -> Option<sr::shader_info::ReplaceConstant> {
        self.env.get_replace_const_buffer(bank, offset).map(to_lichii_replace_constant)
    }

    fn dump(&mut self, _pipeline_hash: u64, _shader_hash: u64) {}

    fn sph(&self) -> &sr::program_header::ProgramHeader {
        &self.sph
    }

    fn gp_passthrough_mask(&self) -> &[u32; 8] {
        self.env.gp_passthrough_mask()
    }

    fn shader_stage(&self) -> sr::stage::Stage {
        to_lichii_stage(self.env.shader_stage())
    }

    fn start_address(&self) -> u32 {
        self.env.start_address()
    }

    fn is_proprietary_driver(&self) -> bool {
        self.env.is_proprietary_driver()
    }

    fn mesh_registers(&self) -> &[u32; 3] {
        self.env.mesh_registers()
    }

    fn mesh_primitive_header(&self) -> &sr::program_header::ProgramHeader {
        &self.mesh_primitive_header
    }

    fn caches_mut(&mut self) -> &mut sr::environment::EnvironmentCaches {
        &mut self.caches
    }
}

fn run_with_bridge<T>(
    env: &mut dyn Environment,
    f: impl FnOnce(&mut EnvBridge<'_>) -> T,
) -> ShaderResult<T> {
    let mut bridge = EnvBridge::new(env);
    let result = sr::exception::catch_shader_error(|| f(&mut bridge));
    if let Some(err) = bridge.take_error() {
        return Err(err);
    }
    result.map_err(convert_sr_error)
}

/// `Shader::Maxwell::TranslateProgram`
pub fn translate_program(
    env: &mut dyn Environment,
    host_info: &HostTranslateInfo,
) -> ShaderResult<Program> {
    let start_offset = cfg_start_offset(env);
    let exits_to_dispatcher = env.shader_stage() == Stage::VertexA;
    let lichii_host = to_lichii_host_info(host_info);
    let inner = run_with_bridge(env, |bridge| {
        let loc = sr::frontend::maxwell::Location::new(start_offset);
        let cfg = sr::frontend::maxwell::Cfg::new(bridge, loc, exits_to_dispatcher);
        sr::frontend::maxwell::translate_program(bridge, &cfg, &lichii_host)
    })?;
    Ok(from_lichii_program(inner))
}

/// `Shader::Optimization::LimitPipelineSampledTextureArrays`
pub fn limit_pipeline_sampled_texture_arrays(
    programs: &mut [&mut Program],
    host_info: &HostTranslateInfo,
) -> ShaderResult<()> {
    let lichii_host = to_lichii_host_info(host_info);
    let mut inners: Vec<sr::frontend::ir::program::Program> = programs
        .iter_mut()
        .map(|p| {
            let arc = p
                .body
                .as_mut()
                .ok_or_else(|| ShaderError::Logic("Limiting a program without IR".to_owned()))?;
            Ok(Arc::make_mut(arc).clone())
        })
        .collect::<ShaderResult<_>>()?;
    sr::exception::catch_shader_error(|| {
        let mut refs: Vec<&mut sr::frontend::ir::program::Program> = inners.iter_mut().collect();
        sr::ir_opt::limit_pipeline_sampled_texture_arrays(&mut refs, &lichii_host);
    })
    .map_err(convert_sr_error)?;
    for (program, inner) in programs.iter_mut().zip(inners) {
        program.body = Some(Arc::new(inner));
        sync_from_body(program);
    }
    Ok(())
}

/// `Shader::Optimization::LimitSharedStageSampledTextureArrays`
pub fn limit_shared_stage_sampled_texture_arrays(
    programs: &mut [&mut Program],
    host_info: &HostTranslateInfo,
    auxiliary_resources: u32,
) -> ShaderResult<()> {
    let lichii_host = to_lichii_host_info(host_info);
    let mut inners: Vec<sr::frontend::ir::program::Program> = programs
        .iter_mut()
        .map(|p| {
            let arc = p
                .body
                .as_mut()
                .ok_or_else(|| ShaderError::Logic("Limiting a program without IR".to_owned()))?;
            Ok(Arc::make_mut(arc).clone())
        })
        .collect::<ShaderResult<_>>()?;
    sr::exception::catch_shader_error(|| {
        let mut refs: Vec<&mut sr::frontend::ir::program::Program> = inners.iter_mut().collect();
        sr::ir_opt::limit_shared_stage_sampled_texture_arrays(
            &mut refs,
            &lichii_host,
            auxiliary_resources,
        );
    })
    .map_err(convert_sr_error)?;
    for (program, inner) in programs.iter_mut().zip(inners) {
        program.body = Some(Arc::new(inner));
        sync_from_body(program);
    }
    Ok(())
}

/// `Shader::Optimization::HasBrokenPattern`
#[must_use]
pub fn has_broken_pattern(program: &Program) -> bool {
    program.body.as_deref().is_some_and(sr::ir_opt::has_broken_pattern)
}

/// `Shader::Maxwell::Flow::CFG::HasLocalMemoryAccesses`
pub fn has_local_memory_accesses(env: &mut dyn Environment) -> ShaderResult<bool> {
    let start_offset = cfg_start_offset(env);
    let exits_to_dispatcher = env.shader_stage() == Stage::VertexA;
    run_with_bridge(env, |bridge| {
        let loc = sr::frontend::maxwell::Location::new(start_offset);
        let cfg = sr::frontend::maxwell::Cfg::new(bridge, loc, exits_to_dispatcher);
        cfg.has_local_memory_accesses()
    })
}

/// `Shader::Maxwell::TrimGeometryPassthrough`
pub fn trim_geometry_passthrough(
    program: &mut Program,
    previous_stores: &VaryingState,
) -> ShaderResult<()> {
    let arc = program
        .body
        .as_mut()
        .ok_or_else(|| ShaderError::Logic("Trimming geometry passthrough without IR".to_owned()))?;
    let inner = Arc::make_mut(arc);
    let lichii_stores = to_lichii_varying_state(previous_stores);
    sr::exception::catch_shader_error(|| {
        sr::frontend::maxwell::trim_geometry_passthrough(inner, &lichii_stores);
    })
    .map_err(convert_sr_error)?;
    sync_from_body(program);
    Ok(())
}

/// `Shader::Optimization::SharedMemoryBoundsPass`
pub fn shared_memory_bounds_pass(
    program: &mut Program,
    max_shared_memory: u32,
) -> ShaderResult<()> {
    let arc = program
        .body
        .as_mut()
        .ok_or_else(|| ShaderError::Logic("Bounding shared memory without IR".to_owned()))?;
    let inner = Arc::make_mut(arc);
    sr::exception::catch_shader_error(|| {
        sr::ir_opt::shared_memory_bounds_pass(inner, max_shared_memory);
    })
    .map_err(convert_sr_error)?;
    inner.shared_memory_size = max_shared_memory;
    sync_from_body(program);
    Ok(())
}

/// `Shader::Backend::SPIRV::EmitMeshEmulationVertex`
pub fn emit_mesh_emulation_vertex(
    profile: &Profile,
    mesh: &MeshInfo,
    binding: u32,
    args_binding: u32,
    convert_depth: bool,
    point_size: f32,
    primitive_id_location: u32,
) -> ShaderResult<Vec<u32>> {
    let lichii_profile = to_lichii_profile(profile);
    let lichii_mesh = to_lichii_mesh_info(mesh);
    sr::exception::catch_shader_error(|| {
        sr::backend::spirv::emit_mesh_emulation_vertex(
            &lichii_profile,
            &lichii_mesh,
            binding,
            args_binding,
            convert_depth,
            point_size,
            primitive_id_location,
        )
    })
    .map_err(convert_sr_error)
}

/// `Shader::Backend::SPIRV::EmitMeshEmulationDistribution`
pub fn emit_mesh_emulation_distribution(profile: &Profile) -> ShaderResult<Vec<u32>> {
    let lichii_profile = to_lichii_profile(profile);
    sr::exception::catch_shader_error(|| {
        sr::backend::spirv::emit_mesh_emulation_distribution(&lichii_profile)
    })
    .map_err(convert_sr_error)
}

/// `Shader::Maxwell::MergeDualVertexPrograms`
pub fn merge_dual_vertex_programs(
    vertex_a: &mut Program,
    vertex_b: &mut Program,
    env_vertex_b: &mut dyn Environment,
    host_info: &HostTranslateInfo,
) -> ShaderResult<Program> {
    let arc_a = vertex_a
        .body
        .as_mut()
        .ok_or_else(|| ShaderError::Logic("Merging VertexA without IR".to_owned()))?;
    let arc_b = vertex_b
        .body
        .as_mut()
        .ok_or_else(|| ShaderError::Logic("Merging VertexB without IR".to_owned()))?;
    let inner_a = Arc::make_mut(arc_a);
    let inner_b = Arc::make_mut(arc_b);
    let lichii_host = to_lichii_host_info(host_info);
    let merged = run_with_bridge(env_vertex_b, |bridge| {
        sr::frontend::maxwell::merge_dual_vertex_programs(inner_a, inner_b, bridge, &lichii_host)
    })?;
    Ok(from_lichii_program(merged))
}

/// `Shader::Maxwell::GenerateGeometryPassthrough`
pub fn generate_geometry_passthrough(
    host_info: &HostTranslateInfo,
    source_program: &Program,
    output_topology: OutputTopology,
) -> ShaderResult<Program> {
    let src = source_program.body.as_deref().ok_or_else(|| {
        ShaderError::Logic("Generating geometry passthrough without source IR".to_owned())
    })?;
    let lichii_host = to_lichii_host_info(host_info);
    let lichii_topo = to_lichii_output_topology(output_topology);
    let generated = sr::exception::catch_shader_error(|| {
        sr::frontend::maxwell::generate_geometry_passthrough(&lichii_host, src, lichii_topo)
    })
    .map_err(convert_sr_error)?;
    Ok(from_lichii_program(generated))
}

/// `Shader::Maxwell::ConvertLegacyToGeneric`
pub fn convert_legacy_to_generic(program: &mut Program, runtime_info: &RuntimeInfo) {
    let Some(arc) = program.body.as_mut() else {
        return;
    };
    let inner = Arc::make_mut(arc);
    let lichii_rt = to_lichii_runtime_info(runtime_info);
    let _ = sr::exception::catch_shader_error(|| {
        sr::frontend::maxwell::convert_legacy_to_generic(inner, &lichii_rt);
    });
    sync_from_body(program);
}

/// `Shader::Backend::SPIRV::EmitSPIRV` for mutable `Program` (compute pipelines, zero IR clone
/// when uniquely owned; updates `program.info.uses_cooperative_matrix` 1:1 with Lichii).
pub fn emit_spirv_mut(
    profile: &Profile,
    runtime_info: &RuntimeInfo,
    program: &mut Program,
    bindings: &mut Bindings,
) -> ShaderResult<Vec<u32>> {
    let arc = program
        .body
        .as_mut()
        .ok_or_else(|| ShaderError::Logic("Emitting a program's summary".to_owned()))?;
    let inner = Arc::make_mut(arc);
    // Propagate any outer pipeline-cache adjustments (e.g. geometry output pruning, shared memory clamp).
    inner.info.stores.mask = program.info.stores.mask;
    inner.shared_memory_size = program.shared_memory_size;
    let lichii_profile = to_lichii_profile(profile);
    let lichii_rt = to_lichii_runtime_info(runtime_info);
    let mut lichii_bindings = to_lichii_bindings(bindings);
    let spirv = sr::exception::catch_shader_error(|| {
        sr::backend::spirv::emit_spirv(&lichii_profile, &lichii_rt, inner, &mut lichii_bindings)
    })
    .map_err(convert_sr_error)?;
    copy_from_lichii_bindings(bindings, lichii_bindings);
    program.info.uses_cooperative_matrix = inner.info.uses_cooperative_matrix;
    Ok(spirv)
}

/// `Shader::Backend::SPIRV::EmitSPIRV` for shared `Program` references (graphics pipelines).
pub fn emit_spirv(
    profile: &Profile,
    runtime_info: &RuntimeInfo,
    program: &Program,
    bindings: &mut Bindings,
) -> ShaderResult<Vec<u32>> {
    let body = program
        .body
        .as_deref()
        .ok_or_else(|| ShaderError::Logic("Emitting a program's summary".to_owned()))?;
    let mut inner = body.clone();
    // Propagate any outer pipeline-cache adjustments (e.g. geometry output pruning, shared memory clamp).
    inner.info.stores.mask = program.info.stores.mask;
    inner.shared_memory_size = program.shared_memory_size;
    let lichii_profile = to_lichii_profile(profile);
    let lichii_rt = to_lichii_runtime_info(runtime_info);
    let mut lichii_bindings = to_lichii_bindings(bindings);
    let spirv = sr::exception::catch_shader_error(|| {
        sr::backend::spirv::emit_spirv(
            &lichii_profile,
            &lichii_rt,
            &mut inner,
            &mut lichii_bindings,
        )
    })
    .map_err(convert_sr_error)?;
    copy_from_lichii_bindings(bindings, lichii_bindings);
    Ok(spirv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader_environment::EnvironmentBase;
    use crate::shader_environment::capture::{
        Instruction, NativeLoweringInputs, lower_native_program, make_lowered_native_code,
    };

    struct TestComputeEnv {
        base: EnvironmentBase,
        code: Vec<u64>,
    }

    impl Environment for TestComputeEnv {
        fn code(&self) -> &[u64] {
            &self.code
        }
        fn read_instruction(&mut self, address: u32) -> ShaderResult<u64> {
            self.code
                .get(address as usize / size_of::<u64>())
                .copied()
                .ok_or_else(|| ShaderError::Runtime(format!("out of bounds {address:#x}")))
        }
        fn is_cbuf_storage_buffer_pointer(&mut self, _: u32, _: u32) -> ShaderResult<bool> {
            Ok(false)
        }
        fn is_cbuf_indirect_storage_buffer_pointer(
            &mut self,
            _: u32,
            _: u32,
            _: u32,
        ) -> ShaderResult<bool> {
            Ok(false)
        }
        fn null_storage_pointer_slots(&self) -> Vec<(u32, u32)> {
            Vec::new()
        }
        fn mapped_storage_pointer_keys(&self) -> Vec<u64> {
            Vec::new()
        }
        fn read_cbuf_value(&mut self, _: u32, _: u32) -> ShaderResult<u32> {
            Ok(0)
        }
        fn read_texture_type(&mut self, _: u32) -> ShaderResult<TextureType> {
            Ok(TextureType::Color2D)
        }
        fn read_texture_pixel_format(&mut self, _: u32) -> ShaderResult<TexturePixelFormat> {
            Ok(TexturePixelFormat(0))
        }
        fn read_viewport_transform_state(&mut self) -> u32 {
            1
        }
        fn texture_bound_buffer(&self) -> u32 {
            0
        }
        fn local_memory_size(&self) -> u32 {
            0
        }
        fn local_memory_high_size(&mut self) -> ShaderResult<u32> {
            Ok(0)
        }
        fn shared_memory_size(&self) -> u32 {
            0
        }
        fn workgroup_size(&self) -> [u32; 3] {
            [32, 1, 1]
        }
        fn has_hle_macro_state(&self) -> bool {
            false
        }
        fn get_replace_const_buffer(&mut self, _: u32, _: u32) -> Option<ReplaceConstant> {
            None
        }
        fn base(&self) -> &EnvironmentBase {
            &self.base
        }
    }

    #[test]
    fn native_ampere_compute_lowers_translates_and_emits_spirv() {
        // Unconditional Ampere EXIT (`opcode = 0x94d`, `PT = 7`, condition `PT = 7`).
        let native = [Instruction { words: [0x0000_794d, 0, 0x0380_0000, 0] }];
        let inputs = NativeLoweringInputs {
            geometry: false,
            stage: Stage::Compute,
            native_code_address: 0x1000,
        };
        let lowered = lower_native_program(&native, &inputs);
        assert!(lowered.is_ok(), "lowering failed: {}", lowered.error);

        let sph = ProgramHeader::default();
        let packed = make_lowered_native_code(&native, &sph, 0, &[], &lowered);
        let mut env = TestComputeEnv {
            base: EnvironmentBase {
                sph,
                stage: Stage::Compute,
                start_address: sr::program_header::ProgramHeader::SIZE_BYTES as u32,
                is_proprietary_driver: true,
                ..EnvironmentBase::default()
            },
            code: packed.code,
        };

        assert!(!has_local_memory_accesses(&mut env).expect("cfg local memory check"));

        let mut host_info = HostTranslateInfo::default();
        host_info.apply_descriptor_limit_policy();
        let mut program = translate_program(&mut env, &host_info).expect("translate_program");
        assert_eq!(program.stage, Stage::Compute);
        assert_eq!(program.workgroup_size, [32, 1, 1]);

        let profile = Profile {
            supported_spirv: 0x0001_0500,
            unified_descriptor_binding: true,
            ..Profile::default()
        };
        let mut bindings = Bindings::default();
        let spirv = emit_spirv_mut(&profile, &RuntimeInfo::default(), &mut program, &mut bindings)
            .expect("emit_spirv_mut");
        assert!(spirv.len() > 5);
        assert_eq!(spirv[0], 0x0723_0203, "valid SPIR-V magic word");
    }
}
