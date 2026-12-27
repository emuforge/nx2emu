//! Shader metadata, descriptors, and handle-program evaluator
//! (ported from upstream `shader_info.h`).

use std::collections::BTreeMap;

use crate::frontend::ir::attribute::Attribute;
use crate::frontend::ir::ty::Type;
use crate::storage_write_extent::StorageWriteExtent;
use crate::varying_state::VaryingState;

/// Constant buffer entries replaced with draw-parameter built-ins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ReplaceConstant {
    BaseInstance = 0,
    BaseVertex = 1,
    DrawID = 2,
}

/// Texture dimension and layout class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u32)]
pub enum TextureType {
    #[default]
    Color1D = 0,
    ColorArray1D = 1,
    Color2D = 2,
    ColorArray2D = 3,
    Color3D = 4,
    ColorCube = 5,
    ColorArrayCube = 6,
    Buffer = 7,
    Color2DRect = 8,
}

impl TextureType {
    /// Decodes a 3-bit / 4-bit raw texture type value.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            0 => Self::Color1D,
            1 => Self::ColorArray1D,
            2 => Self::Color2D,
            3 => Self::ColorArray2D,
            4 => Self::Color3D,
            5 => Self::ColorCube,
            6 => Self::ColorArrayCube,
            7 => Self::Buffer,
            8 => Self::Color2DRect,
            _ => Self::Color2D,
        }
    }
}

pub const NUM_TEXTURE_TYPES: u32 = 9;

/// Guest texture pixel formats recognized by the shader recompiler.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u32)]
pub enum TexturePixelFormat {
    #[default]
    A8B8G8R8_UNORM,
    A8B8G8R8_SNORM,
    A8B8G8R8_SINT,
    A8B8G8R8_UINT,
    R5G6B5_UNORM,
    B5G6R5_UNORM,
    A1R5G5B5_UNORM,
    A2B10G10R10_UNORM,
    A2B10G10R10_UINT,
    A2R10G10B10_UNORM,
    A1B5G5R5_UNORM,
    A5B5G5R1_UNORM,
    R8_UNORM,
    R8_SNORM,
    R8_SINT,
    R8_UINT,
    R16G16B16A16_FLOAT,
    R16G16B16A16_UNORM,
    R16G16B16A16_SNORM,
    R16G16B16A16_SINT,
    R16G16B16A16_UINT,
    B10G11R11_FLOAT,
    R32G32B32A32_UINT,
    BC1_RGBA_UNORM,
    BC2_UNORM,
    BC3_UNORM,
    BC4_UNORM,
    BC4_SNORM,
    BC5_UNORM,
    BC5_SNORM,
    BC7_UNORM,
    BC6H_UFLOAT,
    BC6H_SFLOAT,
    ASTC_2D_4X4_UNORM,
    B8G8R8A8_UNORM,
    R32G32B32A32_FLOAT,
    R32G32B32A32_SINT,
    R32G32_FLOAT,
    R32G32_SINT,
    R32_FLOAT,
    R16_FLOAT,
    R16_UNORM,
    R16_SNORM,
    R16_UINT,
    R16_SINT,
    R16G16_UNORM,
    R16G16_FLOAT,
    R16G16_UINT,
    R16G16_SINT,
    R16G16_SNORM,
    R32G32B32_FLOAT,
    A8B8G8R8_SRGB,
    R8G8_UNORM,
    R8G8_SNORM,
    R8G8_SINT,
    R8G8_UINT,
    R32G32_UINT,
    R16G16B16X16_FLOAT,
    R32_UINT,
    R32_SINT,
    ASTC_2D_8X8_UNORM,
    ASTC_2D_8X5_UNORM,
    ASTC_2D_5X4_UNORM,
    B8G8R8A8_SRGB,
    BC1_RGBA_SRGB,
    BC2_SRGB,
    BC3_SRGB,
    BC7_SRGB,
    A4B4G4R4_UNORM,
    G4R4_UNORM,
    ASTC_2D_4X4_SRGB,
    ASTC_2D_8X8_SRGB,
    ASTC_2D_8X5_SRGB,
    ASTC_2D_5X4_SRGB,
    ASTC_2D_5X5_UNORM,
    ASTC_2D_5X5_SRGB,
    ASTC_2D_10X8_UNORM,
    ASTC_2D_10X8_SRGB,
    ASTC_2D_6X6_UNORM,
    ASTC_2D_6X6_SRGB,
    ASTC_2D_10X6_UNORM,
    ASTC_2D_10X6_SRGB,
    ASTC_2D_10X5_UNORM,
    ASTC_2D_10X5_SRGB,
    ASTC_2D_10X10_UNORM,
    ASTC_2D_10X10_SRGB,
    ASTC_2D_12X10_UNORM,
    ASTC_2D_12X10_SRGB,
    ASTC_2D_12X12_UNORM,
    ASTC_2D_12X12_SRGB,
    ASTC_2D_8X6_UNORM,
    ASTC_2D_8X6_SRGB,
    ASTC_2D_6X5_UNORM,
    ASTC_2D_6X5_SRGB,
    E5B9G9R9_FLOAT,
    D32_FLOAT,
    D16_UNORM,
    X8_D24_UNORM,
    S8_UINT,
    D24_UNORM_S8_UINT,
    S8_UINT_D24_UNORM,
    D32_FLOAT_S8_UINT,
}

/// Storage image / surface format used by image instructions.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u32)]
pub enum ImageFormat {
    #[default]
    Typeless = 0,
    R8_UINT = 1,
    R8_SINT = 2,
    R16_UINT = 3,
    R16_SINT = 4,
    R32_UINT = 5,
    R32G32_UINT = 6,
    R32G32B32A32_UINT = 7,
}

impl ImageFormat {
    /// Decodes a 3-bit image format value.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        match raw & 7 {
            0 => Self::Typeless,
            1 => Self::R8_UINT,
            2 => Self::R8_SINT,
            3 => Self::R16_UINT,
            4 => Self::R16_SINT,
            5 => Self::R32_UINT,
            6 => Self::R32G32_UINT,
            _ => Self::R32G32B32A32_UINT,
        }
    }
}

/// Fragment shader attribute interpolation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Interpolation {
    #[default]
    Smooth,
    Flat,
    NoPerspective,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ConstantBufferDescriptor {
    pub index: u32,
    pub count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StorageBufferDescriptor {
    pub cbuf_index: u32,
    pub cbuf_offset: u32,
    pub count: u32,
    pub is_written: bool,
    /// When not `u32::MAX`, the buffer pointer is read from memory at this offset from the
    /// constant buffer pointer, which is bound as its own descriptor.
    pub indirect_offset: u32,
    /// How far the program's stores reach past the pointer (unbounded unless proven).
    pub write_extent: StorageWriteExtent,
    /// When true, the constant buffer holds an Ampere bindless cbuf descriptor (`cx[URn][offset]`).
    pub is_bindless_cbuf: bool,
}

impl Default for StorageBufferDescriptor {
    fn default() -> Self {
        Self {
            cbuf_index: 0,
            cbuf_offset: 0,
            count: 0,
            is_written: false,
            indirect_offset: u32::MAX,
            write_extent: StorageWriteExtent::default(),
            is_bindless_cbuf: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextureBufferDescriptor {
    pub has_secondary: bool,
    pub cbuf_index: u32,
    pub cbuf_offset: u32,
    pub shift_left: u32,
    pub secondary_cbuf_index: u32,
    pub secondary_cbuf_offset: u32,
    pub secondary_shift_left: u32,
    pub count: u32,
    pub size_shift: u32,
    pub handle_program: u32,
}

impl Default for TextureBufferDescriptor {
    fn default() -> Self {
        Self {
            has_secondary: false,
            cbuf_index: 0,
            cbuf_offset: 0,
            shift_left: 0,
            secondary_cbuf_index: 0,
            secondary_cbuf_offset: 0,
            secondary_shift_left: 0,
            count: 0,
            size_shift: 0,
            handle_program: u32::MAX,
        }
    }
}

pub type TextureBufferDescriptors = Vec<TextureBufferDescriptor>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImageBufferDescriptor {
    pub format: ImageFormat,
    pub is_written: bool,
    pub is_read: bool,
    pub is_integer: bool,
    pub cbuf_index: u32,
    pub cbuf_offset: u32,
    pub count: u32,
    pub size_shift: u32,
    pub handle_program: u32,
}

impl Default for ImageBufferDescriptor {
    fn default() -> Self {
        Self {
            format: ImageFormat::Typeless,
            is_written: false,
            is_read: false,
            is_integer: false,
            cbuf_index: 0,
            cbuf_offset: 0,
            count: 0,
            size_shift: 0,
            handle_program: u32::MAX,
        }
    }
}

pub type ImageBufferDescriptors = Vec<ImageBufferDescriptor>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextureDescriptor {
    pub ty: TextureType,
    pub is_depth: bool,
    pub is_multisample: bool,
    pub is_integer: bool,
    pub has_secondary: bool,
    pub cbuf_index: u32,
    pub cbuf_offset: u32,
    pub shift_left: u32,
    pub secondary_cbuf_index: u32,
    pub secondary_cbuf_offset: u32,
    pub secondary_shift_left: u32,
    pub count: u32,
    pub size_shift: u32,
    pub handle_program: u32,
    pub is_descriptor_array: bool,
    pub handle_is_pointer_word: bool,
}

impl Default for TextureDescriptor {
    fn default() -> Self {
        Self {
            ty: TextureType::Color1D,
            is_depth: false,
            is_multisample: false,
            is_integer: false,
            has_secondary: false,
            cbuf_index: 0,
            cbuf_offset: 0,
            shift_left: 0,
            secondary_cbuf_index: 0,
            secondary_cbuf_offset: 0,
            secondary_shift_left: 0,
            count: 0,
            size_shift: 0,
            handle_program: u32::MAX,
            is_descriptor_array: false,
            handle_is_pointer_word: false,
        }
    }
}

pub type TextureDescriptors = Vec<TextureDescriptor>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImageDescriptor {
    pub ty: TextureType,
    pub format: ImageFormat,
    pub is_written: bool,
    pub is_read: bool,
    pub is_integer: bool,
    pub cbuf_index: u32,
    pub cbuf_offset: u32,
    pub count: u32,
    pub size_shift: u32,
    pub is_byte_addressed: bool,
    pub handle_program: u32,
    pub read_format: Option<TexturePixelFormat>,
}

impl Default for ImageDescriptor {
    fn default() -> Self {
        Self {
            ty: TextureType::Color1D,
            format: ImageFormat::Typeless,
            is_written: false,
            is_read: false,
            is_integer: false,
            cbuf_index: 0,
            cbuf_offset: 0,
            count: 0,
            size_shift: 0,
            is_byte_addressed: false,
            handle_program: u32::MAX,
            read_format: None,
        }
    }
}

pub type ImageDescriptors = Vec<ImageDescriptor>;

/// Switch 2 (NVN) task and mesh stage buffer layout metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MeshInfo {
    /// Task output region / mesh input region, in 32-bit words.
    pub payload_words: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// `SET_MESH_SHADER_A` output topology (0 = points, 1 = lines, 4 = triangles).
    pub topology: u32,
    pub vertex_lines: Vec<u32>,
    pub primitive_lines: Vec<u32>,
}

impl MeshInfo {
    /// Vertex indices per primitive, which is also its byte count in the map region.
    #[must_use]
    pub const fn primitive_vertices(&self) -> u32 {
        match self.topology {
            0 => 1,
            1 => 2,
            _ => 3,
        }
    }
}

/// Complete shader usage and descriptor metadata collected by `CollectShaderInfoPass` and passes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Info {
    pub is_task: bool,
    pub is_mesh: bool,
    pub uses_workgroup_id: bool,
    pub uses_local_invocation_id: bool,
    pub uses_invocation_id: bool,
    pub uses_invocation_info: bool,
    pub uses_sample_id: bool,
    pub uses_is_helper_invocation: bool,
    pub uses_subgroup_invocation_id: bool,
    pub uses_subgroup_shuffles: bool,
    pub uses_quad_shuffles: bool,
    pub uses_patches: [bool; 30],

    pub interpolation: [Interpolation; 32],
    pub loads: VaryingState,
    pub stores: VaryingState,
    pub indexed_stores: VaryingState,
    pub passthrough: VaryingState,

    pub legacy_stores_mapping: BTreeMap<Attribute, Attribute>,

    pub loads_indexed_attributes: bool,

    pub stores_frag_color: [bool; 8],
    /// Components (bit 0 = R ... bit 3 = A) of each render target written by the fragment shader.
    pub frag_color_components: [u8; 8],
    pub stores_sample_mask: bool,
    pub stores_frag_depth: bool,

    pub stores_tess_level_outer: bool,
    pub stores_tess_level_inner: bool,

    pub stores_indexed_attributes: bool,
    /// Vertex shader stores one value to position z and w (far plane z/w = 1).
    pub position_on_far_plane: bool,

    pub stores_global_memory: bool,
    pub uses_local_memory: bool,

    pub uses_fp16: bool,
    pub uses_fp64: bool,
    pub uses_fp16_denorms_flush: bool,
    pub uses_fp16_denorms_preserve: bool,
    pub uses_fp32_denorms_flush: bool,
    pub uses_fp32_denorms_preserve: bool,
    pub uses_int8: bool,
    pub uses_int16: bool,
    pub uses_int64: bool,
    pub uses_image_1d: bool,
    pub uses_sampled_1d: bool,
    pub uses_sparse_residency: bool,
    pub uses_demote_to_helper_invocation: bool,
    pub uses_subgroup_vote: bool,
    pub demoted_conditional_barrier: bool,
    pub orders_warp_shared_memory: bool,
    pub uses_barrier_vote: bool,
    pub uses_subgroup_mask: bool,
    pub uses_fswzadd: bool,
    pub uses_derivatives: bool,
    pub uses_typeless_image_reads: bool,
    pub uses_typeless_image_writes: bool,
    pub uses_image_buffers: bool,
    pub uses_shared_increment: bool,
    pub uses_shared_decrement: bool,
    pub uses_global_increment: bool,
    pub uses_global_decrement: bool,
    pub uses_atomic_f32_add: bool,
    pub uses_atomic_f16x2_add: bool,
    pub uses_atomic_f16x2_min: bool,
    pub uses_atomic_f16x2_max: bool,
    pub uses_atomic_f32x2_add: bool,
    pub uses_atomic_f32x2_min: bool,
    pub uses_atomic_f32x2_max: bool,
    pub uses_atomic_s32_min: bool,
    pub uses_atomic_s32_max: bool,
    pub uses_int64_bit_atomics: bool,
    pub uses_global_memory: bool,
    pub requires_coherent_global_memory: bool,
    pub requires_coherent_image_memory: bool,
    pub binds_unmapped_pointer_word: bool,
    pub uses_cooperative_matrix: bool,
    pub native_global_bounds: bool,
    pub uses_atomic_image_u32: bool,
    pub uses_shadow_lod: bool,
    pub uses_rescaling_uniform: bool,
    pub uses_cbuf_indirect: bool,
    pub uses_render_area: bool,

    pub used_constant_buffer_types: Type,
    pub used_storage_buffer_types: Type,
    pub used_indirect_cbuf_types: Type,

    pub constant_buffer_mask: u32,
    pub constant_buffer_used_sizes: [u32; Self::MAX_CBUFS],
    pub nvn_buffer_base: u32,
    /// 16-bit mask of used NVN storage buffer slots.
    pub nvn_buffer_used: u16,

    pub requires_layer_emulation: bool,
    pub emulated_layer: Attribute,

    pub used_clip_distances: u32,

    pub constant_buffer_descriptors: Vec<ConstantBufferDescriptor>,
    pub storage_buffers_descriptors: Vec<StorageBufferDescriptor>,
    pub texture_buffer_descriptors: TextureBufferDescriptors,
    pub image_buffer_descriptors: ImageBufferDescriptors,
    pub texture_descriptors: TextureDescriptors,
    /// Stack-machine programs that compute texture/image handles per draw.
    pub handle_programs: Vec<Vec<u32>>,
    pub image_descriptors: ImageDescriptors,
}

impl Info {
    pub const MAX_INDIRECT_CBUFS: usize = 14;
    pub const MAX_CBUFS: usize = 18;
    pub const MAX_SSBOS: usize = 64;

    /// Returns whether NVN storage buffer slot `index` (`0..16`) is used.
    #[must_use]
    pub const fn nvn_buffer_used_at(&self, index: u32) -> bool {
        index < 16 && ((self.nvn_buffer_used >> index) & 1) != 0
    }

    /// Marks NVN storage buffer slot `index` (`0..16`) as used.
    pub fn set_nvn_buffer_used(&mut self, index: u32) {
        if index < 16 {
            self.nvn_buffer_used |= 1u16 << index;
        }
    }
}

impl Default for Info {
    fn default() -> Self {
        Self {
            is_task: false,
            is_mesh: false,
            uses_workgroup_id: false,
            uses_local_invocation_id: false,
            uses_invocation_id: false,
            uses_invocation_info: false,
            uses_sample_id: false,
            uses_is_helper_invocation: false,
            uses_subgroup_invocation_id: false,
            uses_subgroup_shuffles: false,
            uses_quad_shuffles: false,
            uses_patches: [false; 30],
            interpolation: [Interpolation::Smooth; 32],
            loads: VaryingState::default(),
            stores: VaryingState::default(),
            indexed_stores: VaryingState::default(),
            passthrough: VaryingState::default(),
            legacy_stores_mapping: BTreeMap::new(),
            loads_indexed_attributes: false,
            stores_frag_color: [false; 8],
            frag_color_components: [0; 8],
            stores_sample_mask: false,
            stores_frag_depth: false,
            stores_tess_level_outer: false,
            stores_tess_level_inner: false,
            stores_indexed_attributes: false,
            position_on_far_plane: false,
            stores_global_memory: false,
            uses_local_memory: false,
            uses_fp16: false,
            uses_fp64: false,
            uses_fp16_denorms_flush: false,
            uses_fp16_denorms_preserve: false,
            uses_fp32_denorms_flush: false,
            uses_fp32_denorms_preserve: false,
            uses_int8: false,
            uses_int16: false,
            uses_int64: false,
            uses_image_1d: false,
            uses_sampled_1d: false,
            uses_sparse_residency: false,
            uses_demote_to_helper_invocation: false,
            uses_subgroup_vote: false,
            demoted_conditional_barrier: false,
            orders_warp_shared_memory: false,
            uses_barrier_vote: false,
            uses_subgroup_mask: false,
            uses_fswzadd: false,
            uses_derivatives: false,
            uses_typeless_image_reads: false,
            uses_typeless_image_writes: false,
            uses_image_buffers: false,
            uses_shared_increment: false,
            uses_shared_decrement: false,
            uses_global_increment: false,
            uses_global_decrement: false,
            uses_atomic_f32_add: false,
            uses_atomic_f16x2_add: false,
            uses_atomic_f16x2_min: false,
            uses_atomic_f16x2_max: false,
            uses_atomic_f32x2_add: false,
            uses_atomic_f32x2_min: false,
            uses_atomic_f32x2_max: false,
            uses_atomic_s32_min: false,
            uses_atomic_s32_max: false,
            uses_int64_bit_atomics: false,
            uses_global_memory: false,
            requires_coherent_global_memory: false,
            requires_coherent_image_memory: false,
            binds_unmapped_pointer_word: false,
            uses_cooperative_matrix: false,
            native_global_bounds: false,
            uses_atomic_image_u32: false,
            uses_shadow_lod: false,
            uses_rescaling_uniform: false,
            uses_cbuf_indirect: false,
            uses_render_area: false,
            used_constant_buffer_types: Type::VOID,
            used_storage_buffer_types: Type::VOID,
            used_indirect_cbuf_types: Type::VOID,
            constant_buffer_mask: 0,
            constant_buffer_used_sizes: [0; Self::MAX_CBUFS],
            nvn_buffer_base: 0,
            nvn_buffer_used: 0,
            requires_layer_emulation: false,
            emulated_layer: Attribute::PrimitiveId,
            used_clip_distances: 0,
            constant_buffer_descriptors: Vec::new(),
            storage_buffers_descriptors: Vec::new(),
            texture_buffer_descriptors: Vec::new(),
            image_buffer_descriptors: Vec::new(),
            texture_descriptors: Vec::new(),
            handle_programs: Vec::new(),
            image_descriptors: Vec::new(),
        }
    }
}

/// Trait implemented by descriptor structs that carry a `count` field.
pub trait DescriptorCount {
    fn descriptor_count(&self) -> u32;
}

impl DescriptorCount for ConstantBufferDescriptor {
    fn descriptor_count(&self) -> u32 {
        self.count
    }
}
impl DescriptorCount for StorageBufferDescriptor {
    fn descriptor_count(&self) -> u32 {
        self.count
    }
}
impl DescriptorCount for TextureBufferDescriptor {
    fn descriptor_count(&self) -> u32 {
        self.count
    }
}
impl DescriptorCount for ImageBufferDescriptor {
    fn descriptor_count(&self) -> u32 {
        self.count
    }
}
impl DescriptorCount for TextureDescriptor {
    fn descriptor_count(&self) -> u32 {
        self.count
    }
}
impl DescriptorCount for ImageDescriptor {
    fn descriptor_count(&self) -> u32 {
        self.count
    }
}

/// Sums `desc.count` across a slice of descriptors.
#[must_use]
pub fn num_descriptors<D: DescriptorCount>(descriptors: &[D]) -> u32 {
    descriptors.iter().map(DescriptorCount::descriptor_count).sum()
}

pub const SEPARATE_TEXTURE_ARRAY_MIN: u32 = 64;
pub const SEPARATE_TEXTURE_ARRAY_MAX: u32 = 4096;

/// Returns true if a sampled texture array is placed in descriptor set 1 when
/// `Profile::separate_texture_arrays` is enabled.
#[must_use]
pub const fn is_separate_texture_array(desc: &TextureDescriptor) -> bool {
    desc.count >= SEPARATE_TEXTURE_ARRAY_MIN && desc.count <= SEPARATE_TEXTURE_ARRAY_MAX
}

/// Counts sampled texture array elements placed in descriptor set 1.
#[must_use]
pub fn num_separate_texture_elements(info: &Info) -> u32 {
    info.texture_descriptors.iter().filter(|d| is_separate_texture_array(d)).map(|d| d.count).sum()
}

/// Stack-machine operations for draw-time texture/image handle computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum HandleOp {
    Immediate = 0,
    Cbuf = 1,
    CbufDynamic = 2,
    Storage = 3,
    Add = 4,
    Sub = 5,
    Mul = 6,
    And = 7,
    Or = 8,
    Xor = 9,
    Shl = 10,
    Shr = 11,
    Sar = 12,
    Neg = 13,
    Not = 14,
    UMin = 15,
    UMax = 16,
    SMin = 17,
    SMax = 18,
    SLt = 19,
    SLe = 20,
    SGt = 21,
    SGe = 22,
    ULt = 23,
    ULe = 24,
    UGt = 25,
    UGe = 26,
    Eq = 27,
    Ne = 28,
    LAnd = 29,
    LOr = 30,
    LXor = 31,
    LNot = 32,
    Select = 33,
    Tee = 34,
    Load = 35,
    Index = 36,
}

impl HandleOp {
    #[must_use]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Immediate),
            1 => Some(Self::Cbuf),
            2 => Some(Self::CbufDynamic),
            3 => Some(Self::Storage),
            4 => Some(Self::Add),
            5 => Some(Self::Sub),
            6 => Some(Self::Mul),
            7 => Some(Self::And),
            8 => Some(Self::Or),
            9 => Some(Self::Xor),
            10 => Some(Self::Shl),
            11 => Some(Self::Shr),
            12 => Some(Self::Sar),
            13 => Some(Self::Neg),
            14 => Some(Self::Not),
            15 => Some(Self::UMin),
            16 => Some(Self::UMax),
            17 => Some(Self::SMin),
            18 => Some(Self::SMax),
            19 => Some(Self::SLt),
            20 => Some(Self::SLe),
            21 => Some(Self::SGt),
            22 => Some(Self::SGe),
            23 => Some(Self::ULt),
            24 => Some(Self::ULe),
            25 => Some(Self::UGt),
            26 => Some(Self::UGe),
            27 => Some(Self::Eq),
            28 => Some(Self::Ne),
            29 => Some(Self::LAnd),
            30 => Some(Self::LOr),
            31 => Some(Self::LXor),
            32 => Some(Self::LNot),
            33 => Some(Self::Select),
            34 => Some(Self::Tee),
            35 => Some(Self::Load),
            36 => Some(Self::Index),
            _ => None,
        }
    }
}

/// Evaluates a handle program over constant-buffer and storage-buffer words.
pub fn evaluate_handle_program<ReadCbuf, ReadStorage>(
    code: &[u32],
    mut read_cbuf: ReadCbuf,
    mut read_storage: ReadStorage,
    element: u32,
) -> Option<u32>
where
    ReadCbuf: FnMut(u32, u32) -> u32,
    ReadStorage: FnMut(u32, u32) -> u32,
{
    let mut stack = [0u32; 64];
    let mut slots = [0u32; 256];
    let mut written_slots = [0u64; 4];
    let mut size: usize = 0;

    let mut pc = 0usize;
    while pc < code.len() {
        let op = HandleOp::from_u32(code[pc])?;
        pc += 1;
        let next_operand = |pc: &mut usize| -> u32 {
            if *pc < code.len() {
                let v = code[*pc];
                *pc += 1;
                v
            } else {
                0
            }
        };
        let pop = |stack: &[u32; 64], size: &mut usize| -> u32 {
            if *size > 0 {
                *size -= 1;
                stack[*size]
            } else {
                0
            }
        };
        let push = |stack: &mut [u32; 64], size: &mut usize, value: u32| {
            if *size < stack.len() {
                stack[*size] = value;
                *size += 1;
            }
        };

        match op {
            HandleOp::Immediate => {
                let v = next_operand(&mut pc);
                push(&mut stack, &mut size, v);
            }
            HandleOp::Cbuf => {
                let index = next_operand(&mut pc);
                let offset = next_operand(&mut pc);
                push(&mut stack, &mut size, read_cbuf(index, offset));
            }
            HandleOp::CbufDynamic => {
                let index = next_operand(&mut pc);
                let offset = pop(&stack, &mut size);
                push(&mut stack, &mut size, read_cbuf(index, offset));
            }
            HandleOp::Storage => {
                let binding = next_operand(&mut pc);
                let offset = pop(&stack, &mut size);
                push(&mut stack, &mut size, read_storage(binding, offset));
            }
            HandleOp::Neg | HandleOp::Not | HandleOp::LNot => {
                let a = pop(&stack, &mut size);
                let res = match op {
                    HandleOp::Neg => 0u32.wrapping_sub(a),
                    HandleOp::Not => !a,
                    _ => u32::from(a == 0),
                };
                push(&mut stack, &mut size, res);
            }
            HandleOp::Tee => {
                let slot = next_operand(&mut pc) as usize;
                if slot < slots.len() && size > 0 {
                    slots[slot] = stack[size - 1];
                    written_slots[slot >> 6] |= 1u64 << (slot & 63);
                }
            }
            HandleOp::Load => {
                let slot = next_operand(&mut pc) as usize;
                let has =
                    slot < slots.len() && (written_slots[slot >> 6] & (1u64 << (slot & 63))) != 0;
                push(&mut stack, &mut size, if has { slots[slot] } else { 0 });
            }
            HandleOp::Index => {
                push(&mut stack, &mut size, element);
            }
            HandleOp::Select => {
                let false_val = pop(&stack, &mut size);
                let true_val = pop(&stack, &mut size);
                let cond = pop(&stack, &mut size);
                push(&mut stack, &mut size, if cond != 0 { true_val } else { false_val });
            }
            _ => {
                let b = pop(&stack, &mut size);
                let a = pop(&stack, &mut size);
                let sa = a as i32;
                let sb = b as i32;
                let res = match op {
                    HandleOp::Add => a.wrapping_add(b),
                    HandleOp::Sub => a.wrapping_sub(b),
                    HandleOp::Mul => a.wrapping_mul(b),
                    HandleOp::And => a & b,
                    HandleOp::Or => a | b,
                    HandleOp::Xor => a ^ b,
                    HandleOp::Shl => {
                        if b >= 32 {
                            0
                        } else {
                            a << b
                        }
                    }
                    HandleOp::Shr => {
                        if b >= 32 {
                            0
                        } else {
                            a >> b
                        }
                    }
                    HandleOp::Sar => (sa >> if b >= 32 { 31 } else { b }) as u32,
                    HandleOp::UMin => a.min(b),
                    HandleOp::UMax => a.max(b),
                    HandleOp::SMin => sa.min(sb) as u32,
                    HandleOp::SMax => sa.max(sb) as u32,
                    HandleOp::SLt => u32::from(sa < sb),
                    HandleOp::SLe => u32::from(sa <= sb),
                    HandleOp::SGt => u32::from(sa > sb),
                    HandleOp::SGe => u32::from(sa >= sb),
                    HandleOp::ULt => u32::from(a < b),
                    HandleOp::ULe => u32::from(a <= b),
                    HandleOp::UGt => u32::from(a > b),
                    HandleOp::UGe => u32::from(a >= b),
                    HandleOp::Eq => u32::from(a == b),
                    HandleOp::Ne => u32::from(a != b),
                    HandleOp::LAnd => u32::from(a != 0 && b != 0),
                    HandleOp::LOr => u32::from(a != 0 || b != 0),
                    HandleOp::LXor => u32::from((a != 0) != (b != 0)),
                    _ => return None,
                };
                push(&mut stack, &mut size, res);
            }
        }
    }
    if size != 1 {
        return None;
    }
    Some(stack[0])
}

/// Visits every constant-buffer access of a handle program.
pub fn for_each_handle_program_cbuf<F: FnMut(u32, u32, u32)>(code: &[u32], mut on_cbuf: F) {
    let mut pc = 0usize;
    while pc < code.len() {
        let Some(op) = HandleOp::from_u32(code[pc]) else {
            break;
        };
        pc += 1;
        match op {
            HandleOp::Immediate | HandleOp::Storage | HandleOp::Tee | HandleOp::Load => {
                pc += 1;
            }
            HandleOp::Cbuf => {
                if pc + 1 < code.len() {
                    let index = code[pc];
                    let offset = code[pc + 1];
                    on_cbuf(index, offset, offset + 4);
                }
                pc += 2;
            }
            HandleOp::CbufDynamic => {
                if pc < code.len() {
                    on_cbuf(code[pc], 0, u32::MAX);
                }
                pc += 1;
            }
            _ => {}
        }
    }
}

/// Visits every storage-buffer binding read by a handle program.
pub fn for_each_handle_program_storage<F: FnMut(u32)>(code: &[u32], mut on_storage: F) {
    let mut pc = 0usize;
    while pc < code.len() {
        let Some(op) = HandleOp::from_u32(code[pc]) else {
            break;
        };
        pc += 1;
        match op {
            HandleOp::Immediate | HandleOp::Tee | HandleOp::Load => {
                pc += 1;
            }
            HandleOp::Storage => {
                if pc < code.len() {
                    on_storage(code[pc]);
                }
                pc += 1;
            }
            HandleOp::Cbuf => {
                pc += 2;
            }
            HandleOp::CbufDynamic => {
                pc += 1;
            }
            _ => {}
        }
    }
}
