//! SPIR-V module emission context, resource declarations, and helper routines
//! (ported from upstream `spirv_emit_context.{h,cpp}`).

use std::collections::{HashMap, HashSet};
use std::ops::{Deref, DerefMut, Index};

use crate::backend::bindings::Bindings;
use crate::backend::nvn_storage_descriptor::uses_nvn_storage_descriptor;
use crate::backend::sirit::{Id, Module, spv, valid_id};
use crate::backend::spirv::emit_context_get_set::{emit_get_cbuf_u32, emit_get_cbuf_u32x2};
use crate::backend::spirv::emit_spirv::{
    MESH_EMULATION_BASE_OFFSET, MESH_EMULATION_RENDER_AREA_OFFSET, NUM_IMAGE_SCALING_WORDS,
    RESCALING_LAYOUT_DOWN_FACTOR_OFFSET, RESCALING_LAYOUT_IMAGES_OFFSET,
    RESCALING_LAYOUT_WORDS_OFFSET,
};
use crate::exception::{throw_invalid_argument, throw_not_implemented};
use crate::frontend::ir::{
    Attribute, InstRef, IrArena, NUM_GENERICS, Opcode, Program, Type, Value,
};
use crate::profile::Profile;
use crate::runtime_info::{AttributeType, InputTopology, RuntimeInfo};
use crate::shader_info::{
    ImageDescriptor, ImageFormat, Info, Interpolation, MeshInfo, TextureDescriptor,
    TexturePixelFormat, TextureType, is_separate_texture_array,
};
use crate::stage::Stage;

/// 1-indexed scalar/vector SPIR-V type bundle (`[1]` = scalar, `[2..=4]` = vec2..vec4).
#[derive(Debug, Clone, Copy, Default)]
pub struct VectorTypes {
    defs: [Id; 4],
}

impl VectorTypes {
    /// Defines scalar + vec2/vec3/vec4 types and attaches debug names.
    pub fn define(&mut self, sirit_ctx: &mut Module, base_type: Id, name: &str) {
        self.defs[0] = sirit_ctx.name(base_type, name);
        for (i, slot) in self.defs.iter_mut().enumerate().skip(1) {
            let vec_ty = sirit_ctx.type_vector(base_type, (i + 1) as u32);
            *slot = sirit_ctx.name(vec_ty, &format!("{name}x{}", i + 1));
        }
    }
}

impl Index<usize> for VectorTypes {
    type Output = Id;

    fn index(&self, size: usize) -> &Self::Output {
        &self.defs[size - 1]
    }
}

/// Sampled texture descriptor variable and associated SPIR-V types.
#[derive(Debug, Clone, Copy, Default)]
pub struct TextureDefinition {
    pub id: Id,
    pub sampled_type: Id,
    pub pointer_type: Id,
    pub image_type: Id,
    pub count: u32,
    pub is_multisample: bool,
    pub is_integer: bool,
}

/// Sampled texel buffer descriptor variable.
#[derive(Debug, Clone, Copy, Default)]
pub struct TextureBufferDefinition {
    pub id: Id,
    pub count: u32,
}

/// Storage texel buffer descriptor variable and associated SPIR-V types.
#[derive(Debug, Clone, Copy, Default)]
pub struct ImageBufferDefinition {
    pub id: Id,
    pub image_type: Id,
    pub pointer_type: Id,
    pub count: u32,
    pub is_integer: bool,
    pub is_signed: bool,
}

/// Storage image descriptor variable and associated SPIR-V types.
#[derive(Debug, Clone, Copy, Default)]
pub struct ImageDefinition {
    pub id: Id,
    pub image_type: Id,
    pub pointer_type: Id,
    pub count: u32,
    pub is_integer: bool,
    pub is_signed: bool,
    pub has_read_format: bool,
}

/// Aliased uniform buffer variable or pointer IDs per element type.
#[derive(Debug, Clone, Copy, Default)]
pub struct UniformDefinitions {
    pub u8: Id,
    pub s8: Id,
    pub u16: Id,
    pub s16: Id,
    pub u32: Id,
    pub f32: Id,
    pub u32x2: Id,
    pub u32x4: Id,
}

/// Storage buffer struct pointer and element pointer types for one element type.
#[derive(Debug, Clone, Copy, Default)]
pub struct StorageTypeDefinition {
    pub array: Id,
    pub element: Id,
}

/// Storage buffer pointer type bundles across all aliased element types.
#[derive(Debug, Clone, Copy, Default)]
pub struct StorageTypeDefinitions {
    pub u8: StorageTypeDefinition,
    pub s8: StorageTypeDefinition,
    pub u16: StorageTypeDefinition,
    pub s16: StorageTypeDefinition,
    pub u32: StorageTypeDefinition,
    pub u64: StorageTypeDefinition,
    pub f32: StorageTypeDefinition,
    pub u32x2: StorageTypeDefinition,
    pub u32x4: StorageTypeDefinition,
}

/// Aliased storage buffer variable IDs per element type.
#[derive(Debug, Clone, Copy, Default)]
pub struct StorageDefinitions {
    pub u8: Id,
    pub s8: Id,
    pub u16: Id,
    pub s16: Id,
    pub u32: Id,
    pub f32: Id,
    pub u64: Id,
    pub u32x2: Id,
    pub u32x4: Id,
}

/// Conversion applied when loading a generic input attribute as `f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InputGenericLoadOp {
    #[default]
    None,
    Bitcast,
    SToF,
    UToF,
}

/// Declared generic input variable metadata.
#[derive(Debug, Clone, Copy, Default)]
pub struct InputGenericInfo {
    pub id: Id,
    pub pointer_type: Id,
    pub component_type: Id,
    pub load_op: InputGenericLoadOp,
}

/// Declared generic output component-slice metadata (supporting XFB splitting).
#[derive(Debug, Clone, Copy, Default)]
pub struct GenericElementInfo {
    pub id: Id,
    pub first_element: u32,
    pub num_components: u32,
}

/// SPIR-V types used by cooperative-matrix HMMA lowering.
#[derive(Debug, Clone, Copy)]
pub struct CooperativeHmmaTypes {
    pub float16: Id,
    pub float16x2: Id,
    pub matrix_a: Id,
    pub matrix_b: Id,
    pub matrix_c: Id,
    /// The fp32 accumulator of 8x8 tiles, unset for other shapes.
    pub matrix_f32: Id,
    /// The type multiply-adds return.
    pub product: Id,
    /// Rows of A and the accumulator (8 for transposed 8x16x16 products, 16 otherwise).
    pub rows: u32,
}

impl Default for CooperativeHmmaTypes {
    fn default() -> Self {
        Self {
            float16: Id::INVALID,
            float16x2: Id::INVALID,
            matrix_a: Id::INVALID,
            matrix_b: Id::INVALID,
            matrix_c: Id::INVALID,
            matrix_f32: Id::INVALID,
            product: Id::INVALID,
            rows: 16,
        }
    }
}

/// 32-bit global atomics on untracked addresses, routed to the holding storage buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum GlobalAtomic {
    IAdd = 0,
    SMin = 1,
    UMin = 2,
    SMax = 3,
    UMax = 4,
    Inc = 5,
    Dec = 6,
    And = 7,
    Or = 8,
    Xor = 9,
    Exchange = 10,
    AddF32 = 11,
}

impl GlobalAtomic {
    pub const COUNT: usize = 12;

    const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::IAdd),
            1 => Some(Self::SMin),
            2 => Some(Self::UMin),
            3 => Some(Self::SMax),
            4 => Some(Self::UMax),
            5 => Some(Self::Inc),
            6 => Some(Self::Dec),
            7 => Some(Self::And),
            8 => Some(Self::Or),
            9 => Some(Self::Xor),
            10 => Some(Self::Exchange),
            11 => Some(Self::AddF32),
            _ => None,
        }
    }
}

/// Routed global memory helper function IDs for one candidate-buffer set.
#[derive(Debug, Clone, Copy, Default)]
pub struct GlobalMemoryFunctions {
    pub load_u32: Id,
    pub load_u32x2: Id,
    pub load_u32x4: Id,
    pub write_u32: Id,
    pub write_u32x2: Id,
    pub write_u32x4: Id,
    pub atomics: [Id; GlobalAtomic::COUNT],
    pub compare_exchange_u32: Id,
    pub write_u16: Id,
}

/// Output variable target for a mesh shader attribute line.
#[derive(Debug, Clone, Copy, Default)]
pub struct MeshLineTarget {
    /// Arrayed output variable.
    pub variable: Id,
    /// Vector element, or `u32::MAX` for a scalar output.
    pub element: u32,
    /// Bitcast the stage buffer word to `f32`.
    pub is_float: bool,
}

/// Complete state for emitting one SPIR-V shader module from an IR [`Program`].
pub struct EmitContext<'a> {
    pub module: Module,
    pub profile: &'a Profile,
    pub runtime_info: &'a RuntimeInfo,
    pub requires_coherent_global_memory: bool,
    pub requires_coherent_image_memory: bool,
    /// Set when HMMA lowers to cooperative matrices, which need the Vulkan memory model.
    pub vulkan_memory_model: bool,
    pub stage: Stage,

    pub void_id: Id,
    pub u1: Id,
    pub u8_id: Id,
    pub s8_id: Id,
    pub u16_id: Id,
    pub s16_id: Id,
    pub u64_id: Id,
    pub f32: VectorTypes,
    pub u32: VectorTypes,
    pub s32: VectorTypes,
    pub f16: VectorTypes,
    pub f64: VectorTypes,

    pub true_value: Id,
    pub false_value: Id,
    pub u32_zero_value: Id,
    pub f32_zero_value: Id,

    pub uniform_types: UniformDefinitions,
    pub storage_types: StorageTypeDefinitions,

    pub private_u32: Id,

    pub shared_u8: Id,
    pub shared_u16: Id,
    pub shared_u32: Id,
    pub shared_u64: Id,
    pub shared_u32x2: Id,
    pub shared_u32x4: Id,

    pub input_f32: Id,
    pub input_u32: Id,
    pub input_s32: Id,

    pub output_f32: Id,
    pub output_u32: Id,

    pub image_buffer_type: Id,
    pub image_u32: Id,

    pub cbufs: [UniformDefinitions; Info::MAX_CBUFS],
    pub ssbos: [StorageDefinitions; Info::MAX_SSBOS],
    pub texture_buffers: Vec<TextureBufferDefinition>,
    pub image_buffers: Vec<ImageBufferDefinition>,
    pub textures: Vec<TextureDefinition>,
    pub images: Vec<ImageDefinition>,

    pub workgroup_id: Id,
    pub local_invocation_id: Id,
    pub invocation_id: Id,
    pub patch_vertices_in: Id,
    pub sample_id: Id,
    pub is_helper_invocation: Id,
    pub subgroup_local_invocation_id: Id,
    pub subgroup_mask_eq: Id,
    pub subgroup_mask_lt: Id,
    pub subgroup_mask_le: Id,
    pub subgroup_mask_gt: Id,
    pub subgroup_mask_ge: Id,
    pub instance_id: Id,
    pub instance_index: Id,
    pub base_instance: Id,
    pub vertex_id: Id,
    pub vertex_index: Id,
    pub draw_index: Id,
    pub base_vertex: Id,
    pub front_face: Id,
    pub point_coord: Id,
    pub tess_coord: Id,
    pub clip_distances: Id,
    pub layer: Id,
    pub viewport_index: Id,
    pub viewport_mask: Id,
    pub primitive_id: Id,

    pub fswzadd_lut_a: Id,
    pub fswzadd_lut_b: Id,

    pub indexed_load_func: Id,
    pub indexed_store_func: Id,

    pub rescaling_uniform_constant: Id,
    pub rescaling_push_constants: Id,
    pub rescaling_textures_type: Id,
    pub rescaling_images_type: Id,
    pub rescaling_textures_member_index: u32,
    pub rescaling_images_member_index: u32,
    pub rescaling_downfactor_member_index: u32,
    pub mesh_base_member_index: u32,
    pub texture_rescaling_index: u32,
    pub image_rescaling_index: u32,

    pub render_area_push_constant: Id,
    pub render_area_member_index: u32,

    pub local_memory: Id,

    pub uses_explicit_workgroup_layout: bool,
    pub shared_memory_u8: Id,
    pub shared_memory_u16: Id,
    pub shared_memory_u32: Id,
    pub shared_memory_u64: Id,
    pub shared_memory_u32x2: Id,
    pub shared_memory_u32x4: Id,

    pub shared_memory_u32_type: Id,

    pub shared_store_u8_func: Id,
    pub shared_store_u16_func: Id,
    pub increment_cas_shared: Id,
    pub barrier_vote_func: Id,
    pub voted_barrier_func: Id,
    pub increment_cas_ssbo: Id,
    pub decrement_cas_shared: Id,
    pub decrement_cas_ssbo: Id,
    pub f32_add_cas: Id,
    pub f16x2_add_cas: Id,
    pub f16x2_min_cas: Id,
    pub f16x2_max_cas: Id,
    pub f32x2_add_cas: Id,
    pub f32x2_min_cas: Id,
    pub f32x2_max_cas: Id,

    pub write_storage_cas_loop_func: Id,

    /// Element 0 routes among every bound storage buffer; elements 1.. route among
    /// `Program::global_memory_routes`.
    pub global_memory_functions: Vec<GlobalMemoryFunctions>,
    pub global_memory_route: HashMap<InstRef, u32>,

    pub need_input_position_indirect: bool,
    pub input_position: Id,
    pub input_generics: [InputGenericInfo; 32],
    /// Screen-linear fragment inputs read through perspective interpolation, times FragCoord.w.
    pub noperspective_as_smooth_inputs: [bool; 32],

    pub output_point_size: Id,
    pub output_position: Id,
    pub output_generics: [[GenericElementInfo; 4]; 32],

    pub output_tess_level_outer: Id,
    pub output_tess_level_inner: Id,
    pub patches: [Id; 30],

    pub frag_color: [Id; 8],
    pub sample_mask: Id,
    pub frag_depth: Id,

    pub software_matrix_functions: [Id; 2],
    pub cooperative_hmma: Option<CooperativeHmmaTypes>,
    pub tensor_scratch_word: Option<u32>,
    pub tensor_scratch_warps: u32,
    pub tensor_subgroup_id: Id,
    pub hmma_chained_results: HashSet<InstRef>,
    pub hmma_result_matrices: HashMap<InstRef, Id>,
    pub hmma_operand_sources: HashMap<InstRef, [Option<InstRef>; 2]>,
    pub hmma_operand_matrices: HashMap<InstRef, [Id; 2]>,
    pub hmma_pairs: HashMap<InstRef, InstRef>,
    pub hmma_paired_results: HashMap<InstRef, Id>,
    pub hmma_pair_seconds: HashSet<InstRef>,
    pub software_hmma_stage: Id,
    pub native_half_rounding: bool,
    pub interfaces: Vec<Id>,

    // Task and mesh shader state.
    pub mesh_payload: Id,
    pub mesh_payload_u32: Id,
    pub mesh_attributes: Id,
    pub mesh_map: Id,
    pub mesh_primitive_count: Id,
    pub mesh_shared_u32: Id,
    pub mesh_primitive_indices: Id,
    pub mesh_cull_primitive: Id,
    pub mesh_point_size: Id,
    pub mesh_info: MeshInfo,
    pub mesh_threads: u32,
    pub mesh_attribute_words: u32,
    pub mesh_map_bytes: u32,
    pub mesh_primitive_base: u32,
    pub mesh_vertex_targets: Vec<MeshLineTarget>,
    pub mesh_primitive_targets: Vec<MeshLineTarget>,
    /// Set by `task_epilogue` when `OpEmitMeshTasksEXT` already terminated the current block.
    pub emitted_mesh_tasks_terminator: bool,
    pub mesh_output_buffer: Id,
    pub mesh_output_u32: Id,
    pub mesh_task_payload_buffer: Id,
    pub mesh_task_offsets_buffer: Id,
    pub mesh_task_args_buffer: Id,
    pub mesh_task_lookup: Id,
    pub mesh_group_index: Id,
    pub compute_mesh_prologue: Id,
    pub mesh_num_workgroups: Id,

    pub load_const_func_u8: Id,
    pub load_const_func_u16: Id,
    pub load_const_func_u32: Id,
    pub load_const_func_f32: Id,
    pub load_const_func_u32x2: Id,
    pub load_const_func_u32x4: Id,

    pub non_uniform_ids: HashSet<u32>,
    pub uses_nonuniform_sampled_image: bool,
    pub uses_nonuniform_storage_image: bool,
    pub uses_nonuniform_uniform_texel_buffer: bool,
    pub uses_nonuniform_storage_texel_buffer: bool,

    u32_constants: HashMap<u32, Id>,
    f32_constants: HashMap<u32, Id>,
}

impl Deref for EmitContext<'_> {
    type Target = Module;

    fn deref(&self) -> &Self::Target {
        &self.module
    }
}

impl DerefMut for EmitContext<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.module
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CasOperation {
    Increment,
    Decrement,
    FPAdd,
    FPMin,
    FPMax,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StorageSampled {
    Float,
    Unsigned,
    Signed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UniformField {
    U8,
    S8,
    U16,
    S16,
    U32,
    F32,
    U32x2,
    U32x4,
}

impl UniformDefinitions {
    const fn get(&self, field: UniformField) -> Id {
        match field {
            UniformField::U8 => self.u8,
            UniformField::S8 => self.s8,
            UniformField::U16 => self.u16,
            UniformField::S16 => self.s16,
            UniformField::U32 => self.u32,
            UniformField::F32 => self.f32,
            UniformField::U32x2 => self.u32x2,
            UniformField::U32x4 => self.u32x4,
        }
    }

    fn set(&mut self, field: UniformField, id: Id) {
        match field {
            UniformField::U8 => self.u8 = id,
            UniformField::S8 => self.s8 = id,
            UniformField::U16 => self.u16 = id,
            UniformField::S16 => self.s16 = id,
            UniformField::U32 => self.u32 = id,
            UniformField::F32 => self.f32 = id,
            UniformField::U32x2 => self.u32x2 = id,
            UniformField::U32x4 => self.u32x4 = id,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StorageField {
    U8,
    S8,
    U16,
    S16,
    U32,
    F32,
    U64,
    U32x2,
    U32x4,
}

impl StorageDefinitions {
    const fn get(&self, field: StorageField) -> Id {
        match field {
            StorageField::U8 => self.u8,
            StorageField::S8 => self.s8,
            StorageField::U16 => self.u16,
            StorageField::S16 => self.s16,
            StorageField::U32 => self.u32,
            StorageField::F32 => self.f32,
            StorageField::U64 => self.u64,
            StorageField::U32x2 => self.u32x2,
            StorageField::U32x4 => self.u32x4,
        }
    }

    fn set(&mut self, field: StorageField, id: Id) {
        match field {
            StorageField::U8 => self.u8 = id,
            StorageField::S8 => self.s8 = id,
            StorageField::U16 => self.u16 = id,
            StorageField::S16 => self.s16 = id,
            StorageField::U32 => self.u32 = id,
            StorageField::F32 => self.f32 = id,
            StorageField::U64 => self.u64 = id,
            StorageField::U32x2 => self.u32x2 = id,
            StorageField::U32x4 => self.u32x4 = id,
        }
    }
}

impl StorageTypeDefinitions {
    fn set(&mut self, field: StorageField, def: StorageTypeDefinition) {
        match field {
            StorageField::U8 => self.u8 = def,
            StorageField::S8 => self.s8 = def,
            StorageField::U16 => self.u16 = def,
            StorageField::S16 => self.s16 = def,
            StorageField::U32 => self.u32 = def,
            StorageField::F32 => self.f32 = def,
            StorageField::U64 => self.u64 = def,
            StorageField::U32x2 => self.u32x2 = def,
            StorageField::U32x4 => self.u32x4 = def,
        }
    }
}

fn image_type_sampled(ctx: &mut EmitContext<'_>, desc: &TextureDescriptor) -> Id {
    let format = spv::ImageFormat::Unknown;
    let ty = if desc.is_integer { ctx.u32[1] } else { ctx.f32[1] };
    let depth = u32::from(desc.is_depth);
    let ms = desc.is_multisample;
    match desc.ty {
        TextureType::Color1D => {
            ctx.module.type_image(ty, spv::Dim::Dim1D, depth, false, false, 1, format)
        }
        TextureType::ColorArray1D => {
            ctx.module.type_image(ty, spv::Dim::Dim1D, depth, true, false, 1, format)
        }
        TextureType::Color2D | TextureType::Color2DRect => {
            ctx.module.type_image(ty, spv::Dim::Dim2D, depth, false, ms, 1, format)
        }
        TextureType::ColorArray2D => {
            ctx.module.type_image(ty, spv::Dim::Dim2D, depth, true, ms, 1, format)
        }
        TextureType::Color3D => {
            ctx.module.type_image(ty, spv::Dim::Dim3D, depth, false, false, 1, format)
        }
        TextureType::ColorCube => {
            ctx.module.type_image(ty, spv::Dim::Cube, depth, false, false, 1, format)
        }
        TextureType::ColorArrayCube => {
            ctx.module.type_image(ty, spv::Dim::Cube, depth, true, false, 1, format)
        }
        TextureType::Buffer => {
            throw_invalid_argument(format!("Invalid texture type {:?}", desc.ty))
        }
    }
}

fn get_image_format(format: ImageFormat) -> spv::ImageFormat {
    match format {
        ImageFormat::Typeless => spv::ImageFormat::Unknown,
        ImageFormat::R8_UINT => spv::ImageFormat::R8ui,
        ImageFormat::R8_SINT => spv::ImageFormat::R8i,
        ImageFormat::R16_UINT => spv::ImageFormat::R16ui,
        ImageFormat::R16_SINT => spv::ImageFormat::R16i,
        ImageFormat::R32_UINT => spv::ImageFormat::R32ui,
        ImageFormat::R32G32_UINT => spv::ImageFormat::Rg32ui,
        ImageFormat::R32G32B32A32_UINT => spv::ImageFormat::Rgba32ui,
    }
}

fn get_read_format(format: TexturePixelFormat) -> spv::ImageFormat {
    match format {
        TexturePixelFormat::A8B8G8R8_UNORM => spv::ImageFormat::Rgba8,
        TexturePixelFormat::A8B8G8R8_SNORM => spv::ImageFormat::Rgba8Snorm,
        TexturePixelFormat::A8B8G8R8_UINT => spv::ImageFormat::Rgba8ui,
        TexturePixelFormat::A8B8G8R8_SINT => spv::ImageFormat::Rgba8i,
        TexturePixelFormat::A2B10G10R10_UNORM => spv::ImageFormat::Rgb10A2,
        TexturePixelFormat::A2B10G10R10_UINT => spv::ImageFormat::Rgb10a2ui,
        TexturePixelFormat::B10G11R11_FLOAT => spv::ImageFormat::R11fG11fB10f,
        TexturePixelFormat::R16G16B16A16_FLOAT => spv::ImageFormat::Rgba16f,
        TexturePixelFormat::R16G16B16A16_UNORM => spv::ImageFormat::Rgba16,
        TexturePixelFormat::R16G16B16A16_SNORM => spv::ImageFormat::Rgba16Snorm,
        TexturePixelFormat::R16G16B16A16_UINT => spv::ImageFormat::Rgba16ui,
        TexturePixelFormat::R16G16B16A16_SINT => spv::ImageFormat::Rgba16i,
        TexturePixelFormat::R32G32B32A32_FLOAT => spv::ImageFormat::Rgba32f,
        TexturePixelFormat::R32G32B32A32_UINT => spv::ImageFormat::Rgba32ui,
        TexturePixelFormat::R32G32B32A32_SINT => spv::ImageFormat::Rgba32i,
        TexturePixelFormat::R32G32_FLOAT => spv::ImageFormat::Rg32f,
        TexturePixelFormat::R32G32_UINT => spv::ImageFormat::Rg32ui,
        TexturePixelFormat::R32G32_SINT => spv::ImageFormat::Rg32i,
        TexturePixelFormat::R16G16_FLOAT => spv::ImageFormat::Rg16f,
        TexturePixelFormat::R16G16_UNORM => spv::ImageFormat::Rg16,
        TexturePixelFormat::R16G16_SNORM => spv::ImageFormat::Rg16Snorm,
        TexturePixelFormat::R16G16_UINT => spv::ImageFormat::Rg16ui,
        TexturePixelFormat::R16G16_SINT => spv::ImageFormat::Rg16i,
        TexturePixelFormat::R8G8_UNORM => spv::ImageFormat::Rg8,
        TexturePixelFormat::R8G8_SNORM => spv::ImageFormat::Rg8Snorm,
        TexturePixelFormat::R8G8_UINT => spv::ImageFormat::Rg8ui,
        TexturePixelFormat::R8G8_SINT => spv::ImageFormat::Rg8i,
        TexturePixelFormat::R32_FLOAT => spv::ImageFormat::R32f,
        TexturePixelFormat::R32_UINT => spv::ImageFormat::R32ui,
        TexturePixelFormat::R32_SINT => spv::ImageFormat::R32i,
        TexturePixelFormat::R16_FLOAT => spv::ImageFormat::R16f,
        TexturePixelFormat::R16_UNORM => spv::ImageFormat::R16,
        TexturePixelFormat::R16_SNORM => spv::ImageFormat::R16Snorm,
        TexturePixelFormat::R16_UINT => spv::ImageFormat::R16ui,
        TexturePixelFormat::R16_SINT => spv::ImageFormat::R16i,
        TexturePixelFormat::R8_UNORM => spv::ImageFormat::R8,
        TexturePixelFormat::R8_SNORM => spv::ImageFormat::R8Snorm,
        TexturePixelFormat::R8_UINT => spv::ImageFormat::R8ui,
        TexturePixelFormat::R8_SINT => spv::ImageFormat::R8i,
        _ => throw_invalid_argument(format!("Invalid typeless read format {format:?}")),
    }
}

fn storage_format(desc: &ImageDescriptor) -> spv::ImageFormat {
    match desc.read_format {
        Some(rf) => get_read_format(rf),
        None => get_image_format(desc.format),
    }
}

const fn needs_extended_formats(format: spv::ImageFormat) -> bool {
    matches!(
        format,
        spv::ImageFormat::Rg32f
            | spv::ImageFormat::Rg16f
            | spv::ImageFormat::R11fG11fB10f
            | spv::ImageFormat::R16f
            | spv::ImageFormat::Rgba16
            | spv::ImageFormat::Rgb10A2
            | spv::ImageFormat::Rg16
            | spv::ImageFormat::Rg8
            | spv::ImageFormat::R16
            | spv::ImageFormat::R8
            | spv::ImageFormat::Rgba16Snorm
            | spv::ImageFormat::Rg16Snorm
            | spv::ImageFormat::Rg8Snorm
            | spv::ImageFormat::R16Snorm
            | spv::ImageFormat::R8Snorm
            | spv::ImageFormat::Rg32i
            | spv::ImageFormat::Rg16i
            | spv::ImageFormat::Rg8i
            | spv::ImageFormat::R16i
            | spv::ImageFormat::R8i
            | spv::ImageFormat::Rgb10a2ui
            | spv::ImageFormat::Rg32ui
            | spv::ImageFormat::Rg16ui
            | spv::ImageFormat::Rg8ui
            | spv::ImageFormat::R16ui
            | spv::ImageFormat::R8ui
    )
}

const fn is_1d(ty: TextureType) -> bool {
    matches!(ty, TextureType::Color1D | TextureType::ColorArray1D)
}

fn image_type_storage(ctx: &mut EmitContext<'_>, desc: &ImageDescriptor, sampled_type: Id) -> Id {
    let format = storage_format(desc);
    match desc.ty {
        TextureType::Color1D => {
            ctx.module.type_image(sampled_type, spv::Dim::Dim1D, 0, false, false, 2, format)
        }
        TextureType::ColorArray1D => {
            ctx.module.type_image(sampled_type, spv::Dim::Dim1D, 0, true, false, 2, format)
        }
        TextureType::Color2D => {
            ctx.module.type_image(sampled_type, spv::Dim::Dim2D, 0, false, false, 2, format)
        }
        TextureType::ColorArray2D => {
            ctx.module.type_image(sampled_type, spv::Dim::Dim2D, 0, true, false, 2, format)
        }
        TextureType::Color3D => {
            ctx.module.type_image(sampled_type, spv::Dim::Dim3D, 0, false, false, 2, format)
        }
        TextureType::Buffer => throw_not_implemented("Image buffer"),
        _ => throw_invalid_argument(format!("Invalid texture type {:?}", desc.ty)),
    }
}

const fn storage_sampled_of(
    format: ImageFormat,
    read_format: Option<TexturePixelFormat>,
    view_is_integer: bool,
) -> StorageSampled {
    match format {
        ImageFormat::Typeless => {}
        ImageFormat::R8_SINT | ImageFormat::R16_SINT => return StorageSampled::Signed,
        _ => return StorageSampled::Unsigned,
    }
    if let Some(rf) = read_format {
        match rf {
            TexturePixelFormat::A8B8G8R8_SINT
            | TexturePixelFormat::R16G16B16A16_SINT
            | TexturePixelFormat::R32G32B32A32_SINT
            | TexturePixelFormat::R32G32_SINT
            | TexturePixelFormat::R16G16_SINT
            | TexturePixelFormat::R8G8_SINT
            | TexturePixelFormat::R32_SINT
            | TexturePixelFormat::R16_SINT
            | TexturePixelFormat::R8_SINT => return StorageSampled::Signed,
            TexturePixelFormat::A8B8G8R8_UINT
            | TexturePixelFormat::A2B10G10R10_UINT
            | TexturePixelFormat::R16G16B16A16_UINT
            | TexturePixelFormat::R32G32B32A32_UINT
            | TexturePixelFormat::R32G32_UINT
            | TexturePixelFormat::R16G16_UINT
            | TexturePixelFormat::R8G8_UINT
            | TexturePixelFormat::R32_UINT
            | TexturePixelFormat::R16_UINT
            | TexturePixelFormat::R8_UINT => return StorageSampled::Unsigned,
            _ => {}
        }
    }
    if view_is_integer { StorageSampled::Unsigned } else { StorageSampled::Float }
}

fn storage_sampled_type(ctx: &EmitContext<'_>, sampled: StorageSampled) -> Id {
    match sampled {
        StorageSampled::Signed => ctx.s32[1],
        StorageSampled::Unsigned => ctx.u32[1],
        StorageSampled::Float => ctx.f32[1],
    }
}

fn define_variable(
    ctx: &mut EmitContext<'_>,
    ty: Id,
    builtin: Option<spv::BuiltIn>,
    storage_class: spv::StorageClass,
    initializer: Option<Id>,
) -> Id {
    let pointer_type = ctx.module.type_pointer(storage_class, ty);
    let id = ctx.module.add_global_variable(pointer_type, storage_class, initializer);
    if let Some(bi) = builtin {
        ctx.module.decorate(id, spv::Decoration::BuiltIn, &[bi as u32]);
    }
    ctx.interfaces.push(id);
    id
}

const fn num_vertices(input_topology: InputTopology) -> u32 {
    input_topology.vertices()
}

fn define_input(
    ctx: &mut EmitContext<'_>,
    mut ty: Id,
    per_invocation: bool,
    builtin: Option<spv::BuiltIn>,
) -> Id {
    match ctx.stage {
        Stage::TessellationControl | Stage::TessellationEval if per_invocation => {
            let c32 = ctx.const_u32(32);
            ty = ctx.module.type_array(ty, c32);
        }
        Stage::Geometry if per_invocation => {
            let n = ctx.const_u32(num_vertices(ctx.runtime_info.input_topology));
            ty = ctx.module.type_array(ty, n);
        }
        _ => {}
    }
    define_variable(ctx, ty, builtin, spv::StorageClass::Input, None)
}

fn define_output(
    ctx: &mut EmitContext<'_>,
    mut ty: Id,
    invocations: Option<u32>,
    builtin: Option<spv::BuiltIn>,
    initializer: Option<Id>,
) -> Id {
    if let Some(inv) = invocations
        && ctx.stage == Stage::TessellationControl
    {
        let inv_c = ctx.const_u32(inv);
        ty = ctx.module.type_array(ty, inv_c);
    }
    define_variable(ctx, ty, builtin, spv::StorageClass::Output, initializer)
}

fn define_generic_output(ctx: &mut EmitContext<'_>, index: usize, invocations: Option<u32>) {
    const SWIZZLE: &str = "xyzw";
    let base_attr_index = Attribute::Generic0X.as_usize() + index * 4;
    let mut element: u32 = 0;
    while element < 4 {
        let remainder = 4 - element;
        let xfb_varying_index = base_attr_index + element as usize;
        let xfb_varying = if xfb_varying_index < ctx.runtime_info.xfb_count as usize {
            let v = ctx.runtime_info.xfb_varyings[xfb_varying_index];
            (v.components > 0).then_some(v)
        } else {
            None
        };
        let num_components = xfb_varying.map_or(remainder, |v| v.components);

        let ty = ctx.f32[num_components as usize];
        let id = define_output(ctx, ty, invocations, None, None);
        ctx.module.decorate(id, spv::Decoration::Location, &[index as u32]);
        if element > 0 {
            ctx.module.decorate(id, spv::Decoration::Component, &[element]);
        }
        if let Some(xfb) = xfb_varying {
            ctx.module.decorate(id, spv::Decoration::XfbBuffer, &[xfb.buffer]);
            ctx.module.decorate(id, spv::Decoration::XfbStride, &[xfb.stride]);
            ctx.module.decorate(id, spv::Decoration::Offset, &[xfb.offset]);
            if ctx.stage == Stage::Geometry && xfb.stream != 0 {
                ctx.module.decorate(id, spv::Decoration::Stream, &[xfb.stream]);
            }
        }
        if num_components < 4 || element > 0 {
            let subswizzle = &SWIZZLE[element as usize..(element + num_components) as usize];
            ctx.module.name(id, &format!("out_attr{index}_{subswizzle}"));
        } else {
            ctx.module.name(id, &format!("out_attr{index}"));
        }
        let elem_info = GenericElementInfo { id, first_element: element, num_components };
        for c in element..(element + num_components) {
            ctx.output_generics[index][c as usize] = elem_info;
        }
        element += num_components;
    }
}

fn get_attribute_type(ctx: &mut EmitContext<'_>, ty: AttributeType) -> Id {
    match ty {
        AttributeType::Float => ctx.f32[4],
        AttributeType::SignedInt => {
            let s32 = ctx.module.type_int(32, true);
            ctx.module.type_vector(s32, 4)
        }
        AttributeType::UnsignedInt => ctx.u32[4],
        AttributeType::SignedScaled => {
            if ctx.profile.support_scaled_attributes {
                ctx.f32[4]
            } else {
                let s32 = ctx.module.type_int(32, true);
                ctx.module.type_vector(s32, 4)
            }
        }
        AttributeType::UnsignedScaled => {
            if ctx.profile.support_scaled_attributes {
                ctx.f32[4]
            } else {
                ctx.u32[4]
            }
        }
        AttributeType::Disabled => throw_invalid_argument(format!("Invalid attribute type {ty:?}")),
    }
}

fn get_attribute_info(ctx: &mut EmitContext<'_>, ty: AttributeType, id: Id) -> InputGenericInfo {
    match ty {
        AttributeType::Float => InputGenericInfo {
            id,
            pointer_type: ctx.input_f32,
            component_type: ctx.f32[1],
            load_op: InputGenericLoadOp::None,
        },
        AttributeType::UnsignedInt => InputGenericInfo {
            id,
            pointer_type: ctx.input_u32,
            component_type: ctx.u32[1],
            load_op: InputGenericLoadOp::Bitcast,
        },
        AttributeType::SignedInt => {
            let s32 = ctx.module.type_int(32, true);
            InputGenericInfo {
                id,
                pointer_type: ctx.input_s32,
                component_type: s32,
                load_op: InputGenericLoadOp::Bitcast,
            }
        }
        AttributeType::SignedScaled => {
            if ctx.profile.support_scaled_attributes {
                InputGenericInfo {
                    id,
                    pointer_type: ctx.input_f32,
                    component_type: ctx.f32[1],
                    load_op: InputGenericLoadOp::None,
                }
            } else {
                let s32 = ctx.module.type_int(32, true);
                InputGenericInfo {
                    id,
                    pointer_type: ctx.input_s32,
                    component_type: s32,
                    load_op: InputGenericLoadOp::SToF,
                }
            }
        }
        AttributeType::UnsignedScaled => {
            if ctx.profile.support_scaled_attributes {
                InputGenericInfo {
                    id,
                    pointer_type: ctx.input_f32,
                    component_type: ctx.f32[1],
                    load_op: InputGenericLoadOp::None,
                }
            } else {
                InputGenericInfo {
                    id,
                    pointer_type: ctx.input_u32,
                    component_type: ctx.u32[1],
                    load_op: InputGenericLoadOp::UToF,
                }
            }
        }
        AttributeType::Disabled => InputGenericInfo::default(),
    }
}

const fn stage_name(stage: Stage) -> &'static str {
    match stage {
        Stage::VertexA => "vs_a",
        Stage::VertexB => "vs",
        Stage::TessellationControl => "tcs",
        Stage::TessellationEval => "tes",
        Stage::Geometry => "gs",
        Stage::Fragment => "fs",
        Stage::Compute => "cs",
        Stage::Task => "ts",
        Stage::Mesh => "ms",
    }
}

fn define_const_buffers(
    ctx: &mut EmitContext<'_>,
    info: &Info,
    field: UniformField,
    mut binding: u32,
    ty: Id,
    type_char: char,
    element_size: u32,
) {
    let count_c = ctx.const_u32(65536 / element_size);
    let array_type = ctx.module.type_array(ty, count_c);
    ctx.module.decorate(array_type, spv::Decoration::ArrayStride, &[element_size]);

    let struct_type = ctx.module.type_struct(&[array_type]);
    let sname = format!("{}_cbuf_block_{}{}", stage_name(ctx.stage), type_char, element_size * 8);
    ctx.module.name(struct_type, &sname);
    ctx.module.decorate(struct_type, spv::Decoration::Block, &[]);
    ctx.module.member_name(struct_type, 0, "data");
    ctx.module.member_decorate(struct_type, 0, spv::Decoration::Offset, &[0]);

    let struct_pointer_type = ctx.module.type_pointer(spv::StorageClass::Uniform, struct_type);
    let uniform_type = ctx.module.type_pointer(spv::StorageClass::Uniform, ty);
    ctx.uniform_types.set(field, uniform_type);

    for desc in &info.constant_buffer_descriptors {
        let id =
            ctx.module.add_global_variable(struct_pointer_type, spv::StorageClass::Uniform, None);
        ctx.module.decorate(id, spv::Decoration::Binding, &[binding]);
        ctx.module.decorate(id, spv::Decoration::DescriptorSet, &[0]);
        ctx.module.name(id, &format!("c{}", desc.index));
        for i in 0..desc.count {
            ctx.cbufs[(desc.index + i) as usize].set(field, id);
        }
        if ctx.profile.supported_spirv >= 0x0001_0400 {
            ctx.interfaces.push(id);
        }
        binding += desc.count;
    }
}

fn define_ssbos(
    ctx: &mut EmitContext<'_>,
    field: StorageField,
    info: &Info,
    mut binding: u32,
    ty: Id,
    stride: u32,
) {
    let array_type = ctx.module.type_runtime_array(ty);
    ctx.module.decorate(array_type, spv::Decoration::ArrayStride, &[stride]);

    let struct_type = ctx.module.type_struct(&[array_type]);
    ctx.module.decorate(struct_type, spv::Decoration::Block, &[]);
    ctx.module.member_decorate(struct_type, 0, spv::Decoration::Offset, &[0]);
    if info.requires_coherent_global_memory {
        ctx.module.member_decorate(struct_type, 0, spv::Decoration::Coherent, &[]);
    }

    let struct_pointer = ctx.module.type_pointer(spv::StorageClass::StorageBuffer, struct_type);
    let elem_pointer = ctx.module.type_pointer(spv::StorageClass::StorageBuffer, ty);
    ctx.storage_types
        .set(field, StorageTypeDefinition { array: struct_pointer, element: elem_pointer });

    let mut index: usize = 0;
    for desc in &info.storage_buffers_descriptors {
        let id =
            ctx.module.add_global_variable(struct_pointer, spv::StorageClass::StorageBuffer, None);
        ctx.module.decorate(id, spv::Decoration::Binding, &[binding]);
        ctx.module.decorate(id, spv::Decoration::DescriptorSet, &[0]);
        ctx.module.name(id, &format!("ssbo{index}"));
        if ctx.profile.supported_spirv >= 0x0001_0400 {
            ctx.interfaces.push(id);
        }
        for i in 0..desc.count as usize {
            ctx.ssbos[index + i].set(field, id);
        }
        index += desc.count as usize;
        binding += desc.count;
    }
}

fn cas_function(ctx: &mut EmitContext<'_>, operation: CasOperation, value_type: Id) -> Id {
    let func_type = ctx.module.type_function(value_type, &[value_type, value_type]);
    let func = ctx.module.op_function(value_type, spv::function_control::MASK_NONE, func_type);
    let op_a = ctx.module.op_function_parameter(value_type);
    let op_b = ctx.module.op_function_parameter(value_type);
    ctx.module.add_new_label();
    let u1 = ctx.u1;
    let u32_zero = ctx.u32_zero_value;
    let result = match operation {
        CasOperation::Increment => {
            let pred = ctx.module.op_u_greater_than_equal(u1, op_a, op_b);
            let one = ctx.module.constant(value_type, 1u32);
            let incr = ctx.module.op_i_add(value_type, op_a, one);
            ctx.module.op_select(value_type, pred, u32_zero, incr)
        }
        CasOperation::Decrement => {
            let zero = ctx.module.constant(value_type, 0u32);
            let lhs = ctx.module.op_i_equal(u1, op_a, zero);
            let rhs = ctx.module.op_u_greater_than(u1, op_a, op_b);
            let pred = ctx.module.op_logical_or(u1, lhs, rhs);
            let one = ctx.module.constant(value_type, 1u32);
            let decr = ctx.module.op_i_sub(value_type, op_a, one);
            ctx.module.op_select(value_type, pred, op_b, decr)
        }
        CasOperation::FPAdd => ctx.op_f_add(value_type, op_a, op_b),
        CasOperation::FPMin => ctx.op_n_min(value_type, op_a, op_b),
        CasOperation::FPMax => ctx.op_n_max(value_type, op_a, op_b),
    };
    ctx.module.op_return_value(result);
    ctx.module.op_function_end();
    func
}

fn cas_loop(
    ctx: &mut EmitContext<'_>,
    operation: CasOperation,
    array_pointer: Id,
    element_pointer: Id,
    value_type: Id,
    scope: spv::Scope,
) -> Id {
    let is_shared = scope == spv::Scope::Workgroup;
    let is_struct = !is_shared || ctx.uses_explicit_workgroup_layout;
    let cas_func = cas_function(ctx, operation, value_type);
    let zero = ctx.u32_zero_value;
    let scope_id = ctx.const_u32(scope as u32);
    let u32_1 = ctx.u32[1];
    let f32_2 = ctx.f32[2];
    let u1 = ctx.u1;

    let loop_header = ctx.module.op_label();
    let continue_block = ctx.module.op_label();
    let merge_block = ctx.module.op_label();
    let func_type = if is_shared {
        ctx.module.type_function(value_type, &[u32_1, value_type])
    } else {
        ctx.module.type_function(value_type, &[u32_1, value_type, array_pointer])
    };

    let func = ctx.module.op_function(value_type, spv::function_control::MASK_NONE, func_type);
    let index = ctx.module.op_function_parameter(u32_1);
    let op_b = ctx.module.op_function_parameter(value_type);
    let base = if is_shared {
        ctx.shared_memory_u32
    } else {
        ctx.module.op_function_parameter(array_pointer)
    };
    ctx.module.add_new_label();
    // Each attempt expects the word the previous compare-exchange returned so losing invocations
    // never stall on a stale plain reload.
    let fn_u32_ptr = ctx.module.type_pointer(spv::StorageClass::Function, u32_1);
    let expected_var = ctx.module.add_local_variable(fn_u32_ptr, spv::StorageClass::Function, None);
    let word_pointer = if is_struct {
        ctx.module.op_access_chain(element_pointer, base, &[zero, index])
    } else {
        ctx.module.op_access_chain(element_pointer, base, &[index])
    };
    let initial = if is_shared {
        ctx.load_shared(u32_1, word_pointer)
    } else {
        ctx.module.op_load(u32_1, word_pointer, &[])
    };
    ctx.module.op_store(expected_var, initial, &[]);
    ctx.module.op_branch(loop_header);
    ctx.module.add_label(loop_header);

    ctx.module.op_loop_merge(merge_block, continue_block, spv::loop_control::MASK_NONE, &[]);
    ctx.module.op_branch(continue_block);

    ctx.module.add_label(continue_block);
    let packed_half = value_type == f32_2;
    let is_u32 = value_type == u32_1;
    let from_word = |ctx: &mut EmitContext<'_>, word: Id| -> Id {
        if packed_half {
            ctx.op_unpack_half_2x16(f32_2, word)
        } else if is_u32 {
            word
        } else {
            ctx.module.op_bitcast(value_type, word)
        }
    };
    let expected = ctx.module.op_load(u32_1, expected_var, &[]);
    let unpacked = from_word(ctx, expected);
    let new_value = ctx.module.op_function_call(value_type, cas_func, &[unpacked, op_b]);
    let new_word = if packed_half {
        ctx.op_pack_half_2x16(u32_1, new_value)
    } else if is_u32 {
        new_value
    } else {
        ctx.module.op_bitcast(u32_1, new_value)
    };
    let atomic_res = ctx.module.op_atomic_compare_exchange(
        u32_1,
        word_pointer,
        scope_id,
        zero,
        zero,
        new_word,
        expected,
    );
    ctx.module.op_store(expected_var, atomic_res, &[]);
    let success = ctx.module.op_i_equal(u1, atomic_res, expected);
    ctx.module.op_branch_conditional(success, merge_block, loop_header);

    ctx.module.add_label(merge_block);
    let final_val = from_word(ctx, atomic_res);
    ctx.module.op_return_value(final_val);
    ctx.module.op_function_end();
    func
}

fn desc_name(stage: Stage, cbuf_index: u32, cbuf_offset: u32, count: u32, prefix: &str) -> String {
    if count > 1 {
        format!("{}_{prefix}{cbuf_index}_{cbuf_offset:02x}x{count}", stage_name(stage))
    } else {
        format!("{}_{prefix}{cbuf_index}_{cbuf_offset:02x}", stage_name(stage))
    }
}

fn desc_type(ctx: &mut EmitContext<'_>, sampled_type: Id, pointer_type: Id, count: u32) -> Id {
    if count > 1 {
        let count_c = ctx.const_u32(count);
        let array_type = ctx.module.type_array(sampled_type, count_c);
        ctx.module.type_pointer(spv::StorageClass::UniformConstant, array_type)
    } else {
        pointer_type
    }
}

fn global_atomic_kind_of(op: Opcode) -> Option<GlobalAtomic> {
    match op {
        Opcode::GlobalAtomicIAdd32 => Some(GlobalAtomic::IAdd),
        Opcode::GlobalAtomicSMin32 => Some(GlobalAtomic::SMin),
        Opcode::GlobalAtomicUMin32 => Some(GlobalAtomic::UMin),
        Opcode::GlobalAtomicSMax32 => Some(GlobalAtomic::SMax),
        Opcode::GlobalAtomicUMax32 => Some(GlobalAtomic::UMax),
        Opcode::GlobalAtomicInc32 => Some(GlobalAtomic::Inc),
        Opcode::GlobalAtomicDec32 => Some(GlobalAtomic::Dec),
        Opcode::GlobalAtomicAnd32 => Some(GlobalAtomic::And),
        Opcode::GlobalAtomicOr32 => Some(GlobalAtomic::Or),
        Opcode::GlobalAtomicXor32 => Some(GlobalAtomic::Xor),
        Opcode::GlobalAtomicExchange32 => Some(GlobalAtomic::Exchange),
        Opcode::GlobalAtomicAddF32 => Some(GlobalAtomic::AddF32),
        _ => None,
    }
}

struct GlobalRoute {
    candidates: Vec<u32>,
    route: Id,
    route_base: Id,
}

#[derive(Default)]
struct GlobalRouteUses {
    accesses: [bool; 3],
    write_u16: bool,
    atomics: [bool; GlobalAtomic::COUNT],
    compare_exchange: bool,
}

impl<'a> EmitContext<'a> {
    /// Creates and initializes a SPIR-V emission context, declaring all module types,
    /// constants, interfaces, descriptors, and helper functions.
    pub fn new(
        profile: &'a Profile,
        runtime_info: &'a RuntimeInfo,
        program: &Program,
        bindings: &mut Bindings,
        vulkan_memory_model: bool,
    ) -> Self {
        let mut ctx = Self {
            module: Module::new(profile.supported_spirv),
            profile,
            runtime_info,
            requires_coherent_global_memory: program.info.requires_coherent_global_memory,
            requires_coherent_image_memory: program.info.requires_coherent_image_memory,
            vulkan_memory_model,
            stage: program.stage,

            void_id: Id::INVALID,
            u1: Id::INVALID,
            u8_id: Id::INVALID,
            s8_id: Id::INVALID,
            u16_id: Id::INVALID,
            s16_id: Id::INVALID,
            u64_id: Id::INVALID,
            f32: VectorTypes::default(),
            u32: VectorTypes::default(),
            s32: VectorTypes::default(),
            f16: VectorTypes::default(),
            f64: VectorTypes::default(),

            true_value: Id::INVALID,
            false_value: Id::INVALID,
            u32_zero_value: Id::INVALID,
            f32_zero_value: Id::INVALID,

            uniform_types: UniformDefinitions::default(),
            storage_types: StorageTypeDefinitions::default(),

            private_u32: Id::INVALID,
            shared_u8: Id::INVALID,
            shared_u16: Id::INVALID,
            shared_u32: Id::INVALID,
            shared_u64: Id::INVALID,
            shared_u32x2: Id::INVALID,
            shared_u32x4: Id::INVALID,
            input_f32: Id::INVALID,
            input_u32: Id::INVALID,
            input_s32: Id::INVALID,
            output_f32: Id::INVALID,
            output_u32: Id::INVALID,
            image_buffer_type: Id::INVALID,
            image_u32: Id::INVALID,

            cbufs: [UniformDefinitions::default(); Info::MAX_CBUFS],
            ssbos: [StorageDefinitions::default(); Info::MAX_SSBOS],
            texture_buffers: Vec::new(),
            image_buffers: Vec::new(),
            textures: Vec::new(),
            images: Vec::new(),

            workgroup_id: Id::INVALID,
            local_invocation_id: Id::INVALID,
            invocation_id: Id::INVALID,
            patch_vertices_in: Id::INVALID,
            sample_id: Id::INVALID,
            is_helper_invocation: Id::INVALID,
            subgroup_local_invocation_id: Id::INVALID,
            subgroup_mask_eq: Id::INVALID,
            subgroup_mask_lt: Id::INVALID,
            subgroup_mask_le: Id::INVALID,
            subgroup_mask_gt: Id::INVALID,
            subgroup_mask_ge: Id::INVALID,
            instance_id: Id::INVALID,
            instance_index: Id::INVALID,
            base_instance: Id::INVALID,
            vertex_id: Id::INVALID,
            vertex_index: Id::INVALID,
            draw_index: Id::INVALID,
            base_vertex: Id::INVALID,
            front_face: Id::INVALID,
            point_coord: Id::INVALID,
            tess_coord: Id::INVALID,
            clip_distances: Id::INVALID,
            layer: Id::INVALID,
            viewport_index: Id::INVALID,
            viewport_mask: Id::INVALID,
            primitive_id: Id::INVALID,

            fswzadd_lut_a: Id::INVALID,
            fswzadd_lut_b: Id::INVALID,

            indexed_load_func: Id::INVALID,
            indexed_store_func: Id::INVALID,

            rescaling_uniform_constant: Id::INVALID,
            rescaling_push_constants: Id::INVALID,
            rescaling_textures_type: Id::INVALID,
            rescaling_images_type: Id::INVALID,
            rescaling_textures_member_index: 0,
            rescaling_images_member_index: 0,
            rescaling_downfactor_member_index: 0,
            mesh_base_member_index: 0,
            texture_rescaling_index: bindings.texture_scaling_index,
            image_rescaling_index: bindings.image_scaling_index,

            render_area_push_constant: Id::INVALID,
            render_area_member_index: 0,

            local_memory: Id::INVALID,

            uses_explicit_workgroup_layout: false,
            shared_memory_u8: Id::INVALID,
            shared_memory_u16: Id::INVALID,
            shared_memory_u32: Id::INVALID,
            shared_memory_u64: Id::INVALID,
            shared_memory_u32x2: Id::INVALID,
            shared_memory_u32x4: Id::INVALID,
            shared_memory_u32_type: Id::INVALID,

            shared_store_u8_func: Id::INVALID,
            shared_store_u16_func: Id::INVALID,
            increment_cas_shared: Id::INVALID,
            barrier_vote_func: Id::INVALID,
            voted_barrier_func: Id::INVALID,
            increment_cas_ssbo: Id::INVALID,
            decrement_cas_shared: Id::INVALID,
            decrement_cas_ssbo: Id::INVALID,
            f32_add_cas: Id::INVALID,
            f16x2_add_cas: Id::INVALID,
            f16x2_min_cas: Id::INVALID,
            f16x2_max_cas: Id::INVALID,
            f32x2_add_cas: Id::INVALID,
            f32x2_min_cas: Id::INVALID,
            f32x2_max_cas: Id::INVALID,

            write_storage_cas_loop_func: Id::INVALID,

            global_memory_functions: Vec::new(),
            global_memory_route: HashMap::new(),

            need_input_position_indirect: false,
            input_position: Id::INVALID,
            input_generics: [InputGenericInfo::default(); 32],
            noperspective_as_smooth_inputs: [false; 32],

            output_point_size: Id::INVALID,
            output_position: Id::INVALID,
            output_generics: [[GenericElementInfo::default(); 4]; 32],

            output_tess_level_outer: Id::INVALID,
            output_tess_level_inner: Id::INVALID,
            patches: [Id::INVALID; 30],

            frag_color: [Id::INVALID; 8],
            sample_mask: Id::INVALID,
            frag_depth: Id::INVALID,

            software_matrix_functions: [Id::INVALID; 2],
            cooperative_hmma: None,
            tensor_scratch_word: None,
            tensor_scratch_warps: 0,
            tensor_subgroup_id: Id::INVALID,
            hmma_chained_results: HashSet::new(),
            hmma_result_matrices: HashMap::new(),
            hmma_operand_sources: HashMap::new(),
            hmma_operand_matrices: HashMap::new(),
            hmma_pairs: HashMap::new(),
            hmma_paired_results: HashMap::new(),
            hmma_pair_seconds: HashSet::new(),
            software_hmma_stage: Id::INVALID,
            native_half_rounding: false,
            interfaces: Vec::new(),

            mesh_payload: Id::INVALID,
            mesh_payload_u32: Id::INVALID,
            mesh_attributes: Id::INVALID,
            mesh_map: Id::INVALID,
            mesh_primitive_count: Id::INVALID,
            mesh_shared_u32: Id::INVALID,
            mesh_primitive_indices: Id::INVALID,
            mesh_cull_primitive: Id::INVALID,
            mesh_point_size: Id::INVALID,
            mesh_info: MeshInfo::default(),
            mesh_threads: 0,
            mesh_attribute_words: 0,
            mesh_map_bytes: 0,
            mesh_primitive_base: 0,
            mesh_vertex_targets: Vec::new(),
            mesh_primitive_targets: Vec::new(),
            emitted_mesh_tasks_terminator: false,
            mesh_output_buffer: Id::INVALID,
            mesh_output_u32: Id::INVALID,
            mesh_task_payload_buffer: Id::INVALID,
            mesh_task_offsets_buffer: Id::INVALID,
            mesh_task_args_buffer: Id::INVALID,
            mesh_task_lookup: Id::INVALID,
            mesh_group_index: Id::INVALID,
            compute_mesh_prologue: Id::INVALID,
            mesh_num_workgroups: Id::INVALID,

            load_const_func_u8: Id::INVALID,
            load_const_func_u16: Id::INVALID,
            load_const_func_u32: Id::INVALID,
            load_const_func_f32: Id::INVALID,
            load_const_func_u32x2: Id::INVALID,
            load_const_func_u32x4: Id::INVALID,

            non_uniform_ids: HashSet::new(),
            uses_nonuniform_sampled_image: false,
            uses_nonuniform_storage_image: false,
            uses_nonuniform_uniform_texel_buffer: false,
            uses_nonuniform_storage_texel_buffer: false,

            u32_constants: HashMap::new(),
            f32_constants: HashMap::new(),
        };

        let is_unified = profile.unified_descriptor_binding;
        ctx.module.add_capability(spv::Capability::Shader);
        ctx.define_common_types(&program.info);
        ctx.define_common_constants();
        ctx.define_interfaces(program);
        ctx.define_mesh(program);
        ctx.define_local_memory(program);
        ctx.define_shared_memory(program);
        ctx.define_shared_memory_functions(program);
        ctx.define_barrier_vote_functions(program);

        if is_unified {
            ctx.define_constant_buffers(&program.info, &mut bindings.unified);
            ctx.define_constant_buffer_indirect_functions(&program.info);
            ctx.define_storage_buffers(&program.info, &mut bindings.unified);
            ctx.define_texture_buffers(&program.info, &mut bindings.unified);
            ctx.define_image_buffers(&program.info, &mut bindings.unified);
            ctx.define_textures(
                &program.info,
                &mut bindings.unified,
                &mut bindings.separate_texture,
                &mut bindings.texture_scaling_index,
            );
            ctx.define_images(
                &program.info,
                &mut bindings.unified,
                &mut bindings.image_scaling_index,
            );
        } else {
            ctx.define_constant_buffers(&program.info, &mut bindings.uniform_buffer);
            ctx.define_constant_buffer_indirect_functions(&program.info);
            ctx.define_storage_buffers(&program.info, &mut bindings.storage_buffer);
            ctx.define_texture_buffers(&program.info, &mut bindings.texture);
            ctx.define_image_buffers(&program.info, &mut bindings.image);
            ctx.define_textures(
                &program.info,
                &mut bindings.texture,
                &mut bindings.separate_texture,
                &mut bindings.texture_scaling_index,
            );
            ctx.define_images(
                &program.info,
                &mut bindings.image,
                &mut bindings.image_scaling_index,
            );
        }

        ctx.define_attribute_mem_access(&program.info);
        ctx.define_write_storage_cas_loop_function(&program.info);
        ctx.define_global_memory_functions(program);
        ctx.define_mesh_emulation_output();
        ctx.define_compute_mesh_prologue();
        ctx.define_rescaling_input(&program.info);
        ctx.define_render_area(&program.info);
        ctx
    }

    /// Returns whether this stage has subgroup operations.
    #[must_use]
    pub const fn supports_subgroups(&self) -> bool {
        let stage = if self.runtime_info.mesh_as_compute { Stage::Compute } else { self.stage };
        self.profile.supports_subgroup_stage(stage)
    }

    /// Returns the cached `u32` scalar constant ID.
    pub fn const_u32(&mut self, value: u32) -> Id {
        if let Some(&id) = self.u32_constants.get(&value) {
            return id;
        }
        let ty = self.u32[1];
        let id = self.module.constant(ty, value);
        self.u32_constants.insert(value, id);
        id
    }

    /// Returns a `uvec2` constant composite.
    pub fn const_u32x2(&mut self, e1: u32, e2: u32) -> Id {
        let c1 = self.const_u32(e1);
        let c2 = self.const_u32(e2);
        let ty = self.u32[2];
        self.module.constant_composite(ty, &[c1, c2])
    }

    /// Returns a `uvec3` constant composite.
    pub fn const_u32x3(&mut self, e1: u32, e2: u32, e3: u32) -> Id {
        let c1 = self.const_u32(e1);
        let c2 = self.const_u32(e2);
        let c3 = self.const_u32(e3);
        let ty = self.u32[3];
        self.module.constant_composite(ty, &[c1, c2, c3])
    }

    /// Returns a `uvec4` constant composite.
    pub fn const_u32x4(&mut self, e1: u32, e2: u32, e3: u32, e4: u32) -> Id {
        let c1 = self.const_u32(e1);
        let c2 = self.const_u32(e2);
        let c3 = self.const_u32(e3);
        let c4 = self.const_u32(e4);
        let ty = self.u32[4];
        self.module.constant_composite(ty, &[c1, c2, c3, c4])
    }

    /// Returns a signed `i32` scalar constant ID.
    pub fn sconst_i32(&mut self, value: i32) -> Id {
        let ty = self.s32[1];
        self.module.constant(ty, value)
    }

    /// Returns an `ivec2` constant composite.
    pub fn sconst_i32x2(&mut self, e1: i32, e2: i32) -> Id {
        let c1 = self.sconst_i32(e1);
        let c2 = self.sconst_i32(e2);
        let ty = self.s32[2];
        self.module.constant_composite(ty, &[c1, c2])
    }

    /// Returns an `ivec3` constant composite.
    pub fn sconst_i32x3(&mut self, e1: i32, e2: i32, e3: i32) -> Id {
        let c1 = self.sconst_i32(e1);
        let c2 = self.sconst_i32(e2);
        let c3 = self.sconst_i32(e3);
        let ty = self.s32[3];
        self.module.constant_composite(ty, &[c1, c2, c3])
    }

    /// Returns an `ivec4` constant composite.
    pub fn sconst_i32x4(&mut self, e1: i32, e2: i32, e3: i32, e4: i32) -> Id {
        let c1 = self.sconst_i32(e1);
        let c2 = self.sconst_i32(e2);
        let c3 = self.sconst_i32(e3);
        let c4 = self.sconst_i32(e4);
        let ty = self.s32[4];
        self.module.constant_composite(ty, &[c1, c2, c3, c4])
    }

    /// Returns the cached `f32` scalar constant ID (keyed by bit pattern).
    pub fn const_f32(&mut self, value: f32) -> Id {
        let bits = value.to_bits();
        if let Some(&id) = self.f32_constants.get(&bits) {
            return id;
        }
        let ty = self.f32[1];
        let id = self.module.constant(ty, value);
        self.f32_constants.insert(bits, id);
        id
    }

    /// Resolves an IR [`Value`] (instruction result or immediate) to its SPIR-V [`Id`].
    pub fn def(&mut self, arena: &IrArena, value: Value) -> Id {
        if !value.is_immediate(arena) {
            let inst_ref = value.inst_recursive(arena);
            return Id::new(arena.inst(inst_ref).definition());
        }
        let resolved = value.resolve(arena);
        match resolved {
            Value::Void => Id::INVALID,
            Value::U1(v) => {
                if v {
                    self.true_value
                } else {
                    self.false_value
                }
            }
            Value::U32(v) => self.const_u32(v),
            Value::U64(v) => {
                let u64_ty = self.u64_id;
                self.module.constant(u64_ty, v)
            }
            Value::F32(v) => self.const_f32(v),
            Value::F64(v) => {
                let f64_ty = self.f64[1];
                self.module.constant(f64_ty, v)
            }
            other => throw_not_implemented(format!("Immediate type {:?}", other.ty(arena))),
        }
    }

    /// Returns the bit offset within a 32-bit word for an 8-bit byte offset.
    pub fn bit_offset8(&mut self, arena: &IrArena, offset: Value) -> Id {
        if offset.is_immediate(arena) {
            return self.const_u32((offset.u32(arena) % 4) * 8);
        }
        let u32_1 = self.u32[1];
        let off = self.def(arena, offset);
        let c3 = self.const_u32(3);
        let c24 = self.const_u32(24);
        let shifted = self.module.op_shift_left_logical(u32_1, off, c3);
        self.module.op_bitwise_and(u32_1, shifted, c24)
    }

    /// Returns the bit offset within a 32-bit word for a 16-bit byte offset.
    pub fn bit_offset16(&mut self, arena: &IrArena, offset: Value) -> Id {
        if offset.is_immediate(arena) {
            return self.const_u32(((offset.u32(arena) / 2) % 2) * 16);
        }
        let u32_1 = self.u32[1];
        let off = self.def(arena, offset);
        let c3 = self.const_u32(3);
        let c16 = self.const_u32(16);
        let shifted = self.module.op_shift_left_logical(u32_1, off, c3);
        self.module.op_bitwise_and(u32_1, shifted, c16)
    }

    /// Workgroup memory load, adding Vulkan memory model non-private visibility operands when needed.
    pub fn load_shared(&mut self, result_type: Id, pointer: Id) -> Id {
        if !self.vulkan_memory_model {
            return self.module.op_load(result_type, pointer, &[]);
        }
        let access = self.shared_memory_access(spv::memory_access::MAKE_POINTER_VISIBLE);
        self.module.op_load(result_type, pointer, &access)
    }

    /// Workgroup memory store, adding Vulkan memory model non-private availability operands when needed.
    pub fn store_shared(&mut self, pointer: Id, object: Id) {
        if !self.vulkan_memory_model {
            self.module.op_store(pointer, object, &[]);
            return;
        }
        let access = self.shared_memory_access(spv::memory_access::MAKE_POINTER_AVAILABLE);
        self.module.op_store(pointer, object, &access);
    }

    /// Returns the memory access operand pair for workgroup accesses under the Vulkan memory model.
    pub fn shared_memory_access(&mut self, availability: u32) -> [u32; 2] {
        let scope_id = self.const_u32(spv::Scope::Workgroup as u32);
        [availability | spv::memory_access::NON_PRIVATE_POINTER, scope_id.value]
    }

    /// Returns barrier memory semantics, adding MakeAvailable/MakeVisible under the Vulkan memory model.
    pub fn barrier_semantics(&mut self, mut semantics: u32) -> Id {
        if self.vulkan_memory_model {
            semantics |=
                spv::memory_semantics::MAKE_AVAILABLE | spv::memory_semantics::MAKE_VISIBLE;
        }
        self.const_u32(semantics)
    }

    /// Returns workgroup memory semantics of a guest barrier.
    pub fn guest_barrier_semantics(&mut self) -> Id {
        let mut semantics =
            spv::memory_semantics::ACQUIRE_RELEASE | spv::memory_semantics::WORKGROUP_MEMORY;
        if self.requires_coherent_global_memory {
            semantics |= spv::memory_semantics::UNIFORM_MEMORY;
        }
        if self.requires_coherent_image_memory {
            semantics |= spv::memory_semantics::IMAGE_MEMORY;
        }
        self.barrier_semantics(semantics)
    }

    /// Returns a pointer to the shared word used by conditional barrier voting.
    pub fn barrier_vote_word(&mut self, offset: Id) -> Id {
        let u32_1 = self.u32[1];
        let c2 = self.const_u32(2);
        let index = self.module.op_shift_right_logical(u32_1, offset, c2);
        let ptr_ty = self.shared_u32;
        let smem = self.shared_memory_u32;
        if self.uses_explicit_workgroup_layout {
            let zero = self.u32_zero_value;
            self.module.op_access_chain(ptr_ty, smem, &[zero, index])
        } else {
            self.module.op_access_chain(ptr_ty, smem, &[index])
        }
    }

    /// Returns the routed global memory helper function set for `inst`.
    #[must_use]
    pub fn global_memory_functions_of(&self, inst: InstRef) -> &GlobalMemoryFunctions {
        let idx = self.global_memory_route.get(&inst).map_or(0, |&route| route as usize + 1);
        &self.global_memory_functions[idx]
    }

    const fn uses_mesh_push_constants(&self) -> bool {
        self.runtime_info.mesh_as_compute || self.runtime_info.mesh_primitive_id_base
    }

    fn define_common_types(&mut self, info: &Info) {
        self.void_id = self.module.type_void();

        let bool_ty = self.module.type_bool();
        self.u1 = self.module.name(bool_ty, "u1");

        let f32_base = self.module.type_float(32);
        self.f32.define(&mut self.module, f32_base, "f32");
        let u32_base = self.module.type_int(32, false);
        self.u32.define(&mut self.module, u32_base, "u32");
        let s32_base = self.module.type_int(32, true);
        self.s32.define(&mut self.module, s32_base, "s32");

        let priv_u32 = self.module.type_pointer(spv::StorageClass::Private, self.u32[1]);
        self.private_u32 = self.module.name(priv_u32, "private_u32");

        let in_f32 = self.module.type_pointer(spv::StorageClass::Input, self.f32[1]);
        self.input_f32 = self.module.name(in_f32, "input_f32");
        let in_u32 = self.module.type_pointer(spv::StorageClass::Input, self.u32[1]);
        self.input_u32 = self.module.name(in_u32, "input_u32");
        let in_s32_ty = self.module.type_int(32, true);
        let in_s32 = self.module.type_pointer(spv::StorageClass::Input, in_s32_ty);
        self.input_s32 = self.module.name(in_s32, "input_s32");

        let out_f32 = self.module.type_pointer(spv::StorageClass::Output, self.f32[1]);
        self.output_f32 = self.module.name(out_f32, "output_f32");
        let out_u32 = self.module.type_pointer(spv::StorageClass::Output, self.u32[1]);
        self.output_u32 = self.module.name(out_u32, "output_u32");

        if info.uses_int8 && self.profile.support_int8 {
            self.module.add_capability(spv::Capability::Int8);
            let u8_ty = self.module.type_int(8, false);
            self.u8_id = self.module.name(u8_ty, "u8");
            let s8_ty = self.module.type_int(8, true);
            self.s8_id = self.module.name(s8_ty, "s8");
        }
        if info.uses_int16 && self.profile.support_int16 {
            self.module.add_capability(spv::Capability::Int16);
            let u16_ty = self.module.type_int(16, false);
            self.u16_id = self.module.name(u16_ty, "u16");
            let s16_ty = self.module.type_int(16, true);
            self.s16_id = self.module.name(s16_ty, "s16");
        }
        if info.uses_int64 && self.profile.support_int64 {
            self.module.add_capability(spv::Capability::Int64);
            let u64_ty = self.module.type_int(64, false);
            self.u64_id = self.module.name(u64_ty, "u64");
        }
        if info.uses_fp16 {
            self.module.add_capability(spv::Capability::Float16);
            let f16_base = self.module.type_float(16);
            self.f16.define(&mut self.module, f16_base, "f16");
        }
        if info.uses_fp64 {
            self.module.add_capability(spv::Capability::Float64);
            let f64_base = self.module.type_float(64);
            self.f64.define(&mut self.module, f64_base, "f64");
        }
    }

    fn define_common_constants(&mut self) {
        self.true_value = self.module.constant_true(self.u1);
        self.false_value = self.module.constant_false(self.u1);
        self.u32_zero_value = self.const_u32(0);
        self.f32_zero_value = self.const_f32(0.0);
    }

    fn define_interfaces(&mut self, program: &Program) {
        self.define_inputs(program);
        self.define_outputs(program);
    }

    fn define_local_memory(&mut self, program: &Program) {
        if program.local_memory_size == 0 {
            return;
        }
        let num_elements = program.local_memory_size.div_ceil(4);
        let element_type = self.module.type_struct(&[self.u32[1]]);
        let len_c = self.const_u32(num_elements);
        let ty = self.module.type_array(element_type, len_c);
        let pointer = self.module.type_pointer(spv::StorageClass::Private, ty);
        self.local_memory =
            self.module.add_global_variable(pointer, spv::StorageClass::Private, None);
        if self.profile.supported_spirv >= 0x0001_0400 {
            self.interfaces.push(self.local_memory);
        }
    }

    fn define_shared_memory(&mut self, program: &Program) {
        self.uses_explicit_workgroup_layout = self.profile.support_explicit_workgroup_layout
            && (!program.info.uses_int8 || self.profile.support_workgroup_layout_8bit_access)
            && (!program.info.uses_int16 || self.profile.support_workgroup_layout_16bit_access);
        if program.shared_memory_size == 0 {
            return;
        }
        if self.uses_explicit_workgroup_layout {
            let shared_size = program.shared_memory_size;
            let make = |ctx: &mut Self, element_type: Id, element_size: u32| -> (Id, Id, Id) {
                let num_elements = shared_size.div_ceil(element_size);
                let len_c = ctx.const_u32(num_elements);
                let array_type = ctx.module.type_array(element_type, len_c);
                ctx.module.decorate(array_type, spv::Decoration::ArrayStride, &[element_size]);

                let struct_type = ctx.module.type_struct(&[array_type]);
                ctx.module.member_decorate(struct_type, 0, spv::Decoration::Offset, &[0]);
                ctx.module.decorate(struct_type, spv::Decoration::Block, &[]);

                let pointer = ctx.module.type_pointer(spv::StorageClass::Workgroup, struct_type);
                let element_pointer =
                    ctx.module.type_pointer(spv::StorageClass::Workgroup, element_type);
                let variable =
                    ctx.module.add_global_variable(pointer, spv::StorageClass::Workgroup, None);
                ctx.module.decorate(variable, spv::Decoration::Aliased, &[]);
                if ctx.profile.supported_spirv >= 0x0001_0400 {
                    ctx.interfaces.push(variable);
                }
                (variable, element_pointer, pointer)
            };

            self.module.add_extension("SPV_KHR_workgroup_memory_explicit_layout");
            self.module.add_capability(spv::Capability::WorkgroupMemoryExplicitLayoutKHR);
            if program.info.uses_int8 && self.profile.support_int8 {
                self.module
                    .add_capability(spv::Capability::WorkgroupMemoryExplicitLayout8BitAccessKHR);
                let (var, elem, _) = make(self, self.u8_id, 1);
                self.shared_memory_u8 = var;
                self.shared_u8 = elem;
            }
            if program.info.uses_int16 && self.profile.support_int16 {
                self.module
                    .add_capability(spv::Capability::WorkgroupMemoryExplicitLayout16BitAccessKHR);
                let (var, elem, _) = make(self, self.u16_id, 2);
                self.shared_memory_u16 = var;
                self.shared_u16 = elem;
            }
            if program.info.uses_int64 && self.profile.support_int64 {
                let (var, elem, _) = make(self, self.u64_id, 8);
                self.shared_memory_u64 = var;
                self.shared_u64 = elem;
            }
            let (var, elem, ptr) = make(self, self.u32[1], 4);
            self.shared_memory_u32 = var;
            self.shared_u32 = elem;
            self.shared_memory_u32_type = ptr;
            let (var, elem, _) = make(self, self.u32[2], 8);
            self.shared_memory_u32x2 = var;
            self.shared_u32x2 = elem;
            let (var, elem, _) = make(self, self.u32[4], 16);
            self.shared_memory_u32x4 = var;
            self.shared_u32x4 = elem;
            return;
        }

        let num_elements = program.shared_memory_size.div_ceil(4);
        let len_c = self.const_u32(num_elements);
        let ty = self.module.type_array(self.u32[1], len_c);
        self.shared_memory_u32_type = self.module.type_pointer(spv::StorageClass::Workgroup, ty);
        self.shared_u32 = self.module.type_pointer(spv::StorageClass::Workgroup, self.u32[1]);
        self.shared_memory_u32 = self.module.add_global_variable(
            self.shared_memory_u32_type,
            spv::StorageClass::Workgroup,
            None,
        );
        if self.profile.supported_spirv >= 0x0001_0400 {
            self.interfaces.push(self.shared_memory_u32);
        }

        let func_type = self.module.type_function(self.void_id, &[self.u32[1], self.u32[1]]);
        let make_function = |ctx: &mut Self, mask: u32, size: u32| -> Id {
            let u32_1 = ctx.u32[1];
            let u1 = ctx.u1;
            let loop_header = ctx.module.op_label();
            let continue_block = ctx.module.op_label();
            let merge_block = ctx.module.op_label();

            let func =
                ctx.module.op_function(ctx.void_id, spv::function_control::MASK_NONE, func_type);
            let offset = ctx.module.op_function_parameter(u32_1);
            let insert_value = ctx.module.op_function_parameter(u32_1);
            ctx.module.add_new_label();
            let fn_u32 = ctx.module.type_pointer(spv::StorageClass::Function, u32_1);
            let expected_var =
                ctx.module.add_local_variable(fn_u32, spv::StorageClass::Function, None);
            let c2 = ctx.const_u32(2);
            let c3 = ctx.const_u32(3);
            let mask_c = ctx.const_u32(mask);
            let count = ctx.const_u32(size);
            let word_offset = ctx.module.op_shift_right_arithmetic(u32_1, offset, c2);
            let shift_offset = ctx.module.op_shift_left_logical(u32_1, offset, c3);
            let bit_offset = ctx.module.op_bitwise_and(u32_1, shift_offset, mask_c);
            let word_pointer =
                ctx.module.op_access_chain(ctx.shared_u32, ctx.shared_memory_u32, &[word_offset]);
            let initial = ctx.load_shared(u32_1, word_pointer);
            ctx.module.op_store(expected_var, initial, &[]);
            ctx.module.op_branch(loop_header);

            ctx.module.add_label(loop_header);
            ctx.module.op_loop_merge(
                merge_block,
                continue_block,
                spv::loop_control::MASK_NONE,
                &[],
            );
            ctx.module.op_branch(continue_block);

            ctx.module.add_label(continue_block);
            let old_value = ctx.module.op_load(u32_1, expected_var, &[]);
            let new_value =
                ctx.module.op_bit_field_insert(u32_1, old_value, insert_value, bit_offset, count);
            let c1 = ctx.const_u32(1);
            let zero = ctx.u32_zero_value;
            let atomic_res = ctx.module.op_atomic_compare_exchange(
                u32_1,
                word_pointer,
                c1,
                zero,
                zero,
                new_value,
                old_value,
            );
            ctx.module.op_store(expected_var, atomic_res, &[]);
            let success = ctx.module.op_i_equal(u1, atomic_res, old_value);
            ctx.module.op_branch_conditional(success, merge_block, loop_header);

            ctx.module.add_label(merge_block);
            ctx.module.op_return();
            ctx.module.op_function_end();
            func
        };
        if program.info.uses_int8 {
            self.shared_store_u8_func = make_function(self, 24, 8);
        }
        if program.info.uses_int16 {
            self.shared_store_u16_func = make_function(self, 16, 16);
        }
    }

    fn define_barrier_vote_functions(&mut self, program: &Program) {
        if !program.info.uses_barrier_vote {
            return;
        }
        let workgroup = self.const_u32(spv::Scope::Workgroup as u32);
        let u32_1 = self.u32[1];
        let u1 = self.u1;
        let zero = self.u32_zero_value;

        let begin = |ctx: &mut Self, num_params: usize| -> (Id, Vec<Id>) {
            let types = vec![u32_1; num_params];
            let fty = ctx.module.type_function(ctx.void_id, &types);
            let func = ctx.module.op_function(ctx.void_id, spv::function_control::MASK_NONE, fty);
            let mut params = Vec::with_capacity(num_params);
            for _ in 0..num_params {
                params.push(ctx.module.op_function_parameter(u32_1));
            }
            ctx.module.add_new_label();
            (func, params)
        };
        let together = |ctx: &mut Self, offset: Id, size: Id| -> Id {
            let ptr = ctx.barrier_vote_word(offset);
            let count = ctx.module.op_atomic_load(u32_1, ptr, workgroup, zero);
            let rem = ctx.module.op_u_mod(u32_1, count, size);
            ctx.module.op_i_equal(u1, rem, zero)
        };

        // voted_barrier_func
        {
            let (func, args) = begin(self, 2);
            self.voted_barrier_func = func;
            let cond = together(self, args[0], args[1]);
            let wait_label = self.module.op_label();
            let order_label = self.module.op_label();
            let merge_label = self.module.op_label();
            self.module.op_selection_merge(merge_label, spv::selection_control::MASK_NONE);
            self.module.op_branch_conditional(cond, wait_label, order_label);
            self.module.add_label(wait_label);
            let guest_sem = self.guest_barrier_semantics();
            self.module.op_control_barrier(workgroup, workgroup, guest_sem);
            self.module.op_branch(merge_label);
            self.module.add_label(order_label);
            let guest_sem2 = self.guest_barrier_semantics();
            self.module.op_memory_barrier(workgroup, guest_sem2);
            self.module.op_branch(merge_label);
            self.module.add_label(merge_label);
            self.module.op_return();
            self.module.op_function_end();
        }
        // barrier_vote_func
        {
            let (func, args) = begin(self, 3);
            self.barrier_vote_func = func;
            let cond = together(self, args[0], args[1]);
            let vote_label = self.module.op_label();
            let merge_label = self.module.op_label();
            let semantics = self.barrier_semantics(
                spv::memory_semantics::ACQUIRE_RELEASE | spv::memory_semantics::WORKGROUP_MEMORY,
            );
            self.module.op_selection_merge(merge_label, spv::selection_control::MASK_NONE);
            self.module.op_branch_conditional(cond, vote_label, merge_label);
            self.module.add_label(vote_label);
            self.module.op_control_barrier(workgroup, workgroup, semantics);
            let vote_ptr = self.barrier_vote_word(args[0]);
            self.module.op_atomic_i_add(u32_1, vote_ptr, workgroup, zero, args[2]);
            self.module.op_control_barrier(workgroup, workgroup, semantics);
            self.module.op_branch(merge_label);
            self.module.add_label(merge_label);
            self.module.op_return();
            self.module.op_function_end();
        }
    }

    fn define_shared_memory_functions(&mut self, program: &Program) {
        if program.info.uses_shared_increment {
            self.increment_cas_shared = cas_loop(
                self,
                CasOperation::Increment,
                self.shared_memory_u32_type,
                self.shared_u32,
                self.u32[1],
                spv::Scope::Workgroup,
            );
        }
        if program.info.uses_shared_decrement {
            self.decrement_cas_shared = cas_loop(
                self,
                CasOperation::Decrement,
                self.shared_memory_u32_type,
                self.shared_u32,
                self.u32[1],
                spv::Scope::Workgroup,
            );
        }
    }

    fn define_attribute_mem_access(&mut self, info: &Info) {
        if info.loads_indexed_attributes {
            let is_array = matches!(
                self.stage,
                Stage::TessellationControl | Stage::TessellationEval | Stage::Geometry
            );
            let end_block = self.module.op_label();
            let default_label = self.module.op_label();

            let f32_1 = self.f32[1];
            let u32_1 = self.u32[1];
            let func_type_load = if is_array {
                self.module.type_function(f32_1, &[u32_1, u32_1])
            } else {
                self.module.type_function(f32_1, &[u32_1])
            };
            let func =
                self.module.op_function(f32_1, spv::function_control::MASK_NONE, func_type_load);
            let offset = self.module.op_function_parameter(u32_1);
            let vertex =
                if is_array { self.module.op_function_parameter(u32_1) } else { Id::INVALID };

            self.module.add_new_label();
            let c2 = self.const_u32(2);
            let c3 = self.const_u32(3);
            let base_index = self.module.op_shift_right_arithmetic(u32_1, offset, c2);
            let masked_index = self.module.op_bitwise_and(u32_1, base_index, c3);
            let compare_index = self.module.op_shift_right_arithmetic(u32_1, base_index, c2);
            let mut literals = Vec::new();
            let mut labels = Vec::new();
            if info.loads.any_component(Attribute::PositionX) {
                literals.push(Attribute::PositionX.as_u32() >> 2);
                labels.push(self.module.op_label());
            }
            let base_attribute_value = Attribute::Generic0X.as_u32() >> 2;
            for index in 0..NUM_GENERICS {
                if !info.loads.any_generic(index) {
                    continue;
                }
                literals.push(base_attribute_value + index as u32);
                labels.push(self.module.op_label());
            }
            self.module.op_selection_merge(end_block, spv::selection_control::MASK_NONE);
            self.module.op_switch(compare_index, default_label, &literals, &labels);
            self.module.add_label(default_label);
            let zero_f = self.const_f32(0.0);
            self.module.op_return_value(zero_f);
            let mut label_index = 0usize;
            if info.loads.any_component(Attribute::PositionX) {
                self.module.add_label(labels[label_index]);
                let pointer = if self.need_input_position_indirect {
                    if is_array {
                        self.module.op_access_chain(
                            self.input_f32,
                            self.input_position,
                            &[vertex, self.u32_zero_value, masked_index],
                        )
                    } else {
                        self.module.op_access_chain(
                            self.input_f32,
                            self.input_position,
                            &[self.u32_zero_value, masked_index],
                        )
                    }
                } else if is_array {
                    self.module.op_access_chain(
                        self.input_f32,
                        self.input_position,
                        &[vertex, masked_index],
                    )
                } else {
                    self.module.op_access_chain(
                        self.input_f32,
                        self.input_position,
                        &[masked_index],
                    )
                };
                let result = self.module.op_load(f32_1, pointer, &[]);
                self.module.op_return_value(result);
                label_index += 1;
            }
            for index in 0..NUM_GENERICS {
                if !info.loads.any_generic(index) {
                    continue;
                }
                self.module.add_label(labels[label_index]);
                let generic = self.input_generics[index];
                if !valid_id(generic.id) {
                    let z = self.const_f32(0.0);
                    self.module.op_return_value(z);
                    label_index += 1;
                    continue;
                }
                let pointer = if is_array {
                    self.module.op_access_chain(
                        generic.pointer_type,
                        generic.id,
                        &[vertex, masked_index],
                    )
                } else {
                    self.module.op_access_chain(generic.pointer_type, generic.id, &[masked_index])
                };
                let value = self.module.op_load(generic.component_type, pointer, &[]);
                let result = match generic.load_op {
                    InputGenericLoadOp::Bitcast => self.module.op_bitcast(f32_1, value),
                    InputGenericLoadOp::SToF => self.module.op_convert_s_to_f(f32_1, value),
                    InputGenericLoadOp::UToF => self.module.op_convert_u_to_f(f32_1, value),
                    InputGenericLoadOp::None => value,
                };
                self.module.op_return_value(result);
                label_index += 1;
            }
            self.module.add_label(end_block);
            self.module.op_unreachable();
            self.module.op_function_end();
            self.indexed_load_func = func;
        }

        if info.stores_indexed_attributes {
            let end_block = self.module.op_label();
            let default_label = self.module.op_label();
            let f32_1 = self.f32[1];
            let u32_1 = self.u32[1];

            let func_type_store = self.module.type_function(self.void_id, &[u32_1, f32_1]);
            let func = self.module.op_function(
                self.void_id,
                spv::function_control::MASK_NONE,
                func_type_store,
            );
            let offset = self.module.op_function_parameter(u32_1);
            let store_value = self.module.op_function_parameter(f32_1);
            self.module.add_new_label();
            let c2 = self.const_u32(2);
            let c3 = self.const_u32(3);
            let base_index = self.module.op_shift_right_arithmetic(u32_1, offset, c2);
            let masked_index = self.module.op_bitwise_and(u32_1, base_index, c3);
            let compare_index = self.module.op_shift_right_arithmetic(u32_1, base_index, c2);

            let indexed_position = info.indexed_stores.any_component(Attribute::PositionX)
                && info.stores.any_component(Attribute::PositionX);
            let indexed_generic = |index: usize| {
                info.indexed_stores.any_generic(index) && info.stores.any_generic(index)
            };
            let indexed_clip_distances =
                info.indexed_stores.clip_distances() && info.stores.clip_distances();

            let mut literals = Vec::new();
            let mut labels = Vec::new();
            if indexed_position {
                literals.push(Attribute::PositionX.as_u32() >> 2);
                labels.push(self.module.op_label());
            }
            let base_attribute_value = Attribute::Generic0X.as_u32() >> 2;
            for index in 0..NUM_GENERICS {
                if !indexed_generic(index) {
                    continue;
                }
                literals.push(base_attribute_value + index as u32);
                labels.push(self.module.op_label());
            }
            if indexed_clip_distances {
                if self.profile.max_user_clip_distances >= 4 {
                    literals.push(Attribute::ClipDistance0.as_u32() >> 2);
                    labels.push(self.module.op_label());
                }
                if self.profile.max_user_clip_distances >= 8 {
                    literals.push(Attribute::ClipDistance4.as_u32() >> 2);
                    labels.push(self.module.op_label());
                }
            }
            self.module.op_selection_merge(end_block, spv::selection_control::MASK_NONE);
            self.module.op_switch(compare_index, default_label, &literals, &labels);
            self.module.add_label(default_label);
            self.module.op_return();
            let mut label_index = 0usize;
            if indexed_position {
                self.module.add_label(labels[label_index]);
                let pointer = self.module.op_access_chain(
                    self.output_f32,
                    self.output_position,
                    &[masked_index],
                );
                self.module.op_store(pointer, store_value, &[]);
                self.module.op_return();
                label_index += 1;
            }
            for index in 0..NUM_GENERICS {
                if !indexed_generic(index) {
                    continue;
                }
                if self.output_generics[index][0].num_components != 4 {
                    throw_not_implemented("Physical stores and transform feedbacks");
                }
                self.module.add_label(labels[label_index]);
                let generic_id = self.output_generics[index][0].id;
                let pointer =
                    self.module.op_access_chain(self.output_f32, generic_id, &[masked_index]);
                self.module.op_store(pointer, store_value, &[]);
                self.module.op_return();
                label_index += 1;
            }
            if indexed_clip_distances {
                if self.profile.max_user_clip_distances >= 4 {
                    self.module.add_label(labels[label_index]);
                    let pointer = self.module.op_access_chain(
                        self.output_f32,
                        self.clip_distances,
                        &[masked_index],
                    );
                    self.module.op_store(pointer, store_value, &[]);
                    self.module.op_return();
                    label_index += 1;
                }
                if self.profile.max_user_clip_distances >= 8 {
                    self.module.add_label(labels[label_index]);
                    let c4 = self.const_u32(4);
                    let fixed_index = self.module.op_i_add(u32_1, masked_index, c4);
                    let pointer = self.module.op_access_chain(
                        self.output_f32,
                        self.clip_distances,
                        &[fixed_index],
                    );
                    self.module.op_store(pointer, store_value, &[]);
                    self.module.op_return();
                }
            }
            self.module.add_label(end_block);
            self.module.op_unreachable();
            self.module.op_function_end();
            self.indexed_store_func = func;
        }
    }

    fn define_write_storage_cas_loop_function(&mut self, info: &Info) {
        let direct_int8 = self.profile.support_int8
            && self.profile.support_storage_buffer_8bit
            && self.profile.support_descriptor_aliasing;
        let direct_int16 = self.profile.support_int16
            && self.profile.support_storage_buffer_16bit
            && self.profile.support_descriptor_aliasing;
        if (direct_int8 || !info.uses_int8) && (direct_int16 || !info.uses_int16) {
            return;
        }

        self.module.add_capability(spv::Capability::VariablePointersStorageBuffer);

        let u32_1 = self.u32[1];
        let u1 = self.u1;
        let ptr_type = self.module.type_pointer(spv::StorageClass::StorageBuffer, u32_1);
        let func_type = self.module.type_function(self.void_id, &[ptr_type, u32_1, u32_1, u32_1]);
        let func =
            self.module.op_function(self.void_id, spv::function_control::MASK_NONE, func_type);
        let pointer = self.module.op_function_parameter(ptr_type);
        let value = self.module.op_function_parameter(u32_1);
        let bit_offset = self.module.op_function_parameter(u32_1);
        let bit_count = self.module.op_function_parameter(u32_1);

        self.module.add_new_label();
        let fn_u32 = self.module.type_pointer(spv::StorageClass::Function, u32_1);
        let expected_var =
            self.module.add_local_variable(fn_u32, spv::StorageClass::Function, None);
        let initial = self.module.op_load(u32_1, pointer, &[]);
        self.module.op_store(expected_var, initial, &[]);
        let scope_device = self.const_u32(1);
        let ordering_relaxed = self.u32_zero_value;
        let body_label = self.module.op_label();
        let continue_label = self.module.op_label();
        let endloop_label = self.module.op_label();
        let beginloop_label = self.module.op_label();
        self.module.op_branch(beginloop_label);

        self.module.add_label(beginloop_label);
        self.module.op_loop_merge(endloop_label, continue_label, spv::loop_control::MASK_NONE, &[]);
        self.module.op_branch(body_label);

        self.module.add_label(body_label);
        let expected_value = self.module.op_load(u32_1, expected_var, &[]);
        let desired_value =
            self.module.op_bit_field_insert(u32_1, expected_value, value, bit_offset, bit_count);
        let actual_value = self.module.op_atomic_compare_exchange(
            u32_1,
            pointer,
            scope_device,
            ordering_relaxed,
            ordering_relaxed,
            desired_value,
            expected_value,
        );
        self.module.op_store(expected_var, actual_value, &[]);
        let store_successful = self.module.op_i_equal(u1, expected_value, actual_value);
        self.module.op_branch_conditional(store_successful, endloop_label, continue_label);

        self.module.add_label(endloop_label);
        self.module.op_return();

        self.module.add_label(continue_label);
        self.module.op_branch(beginloop_label);

        self.module.op_function_end();
        self.write_storage_cas_loop_func = func;
    }

    fn emit_global_route_search(
        &mut self,
        arena: &IrArena,
        info: &Info,
        buffers: &[u32],
        addr: Id,
    ) -> GlobalRoute {
        let u64_ty = self.u64_id;
        let u32_1 = self.u32[1];
        let u32_2 = self.u32[2];
        let u1 = self.u1;
        let zero = self.u32_zero_value;
        let ssbo_align_mask = !self.profile.min_ssbo_alignment.wrapping_sub(1);
        let ssbo_align_low_mask = self.profile.min_ssbo_alignment.wrapping_sub(1) as u32;

        let base_address = |ctx: &mut Self, index: usize| -> Id {
            let ssbo = info.storage_buffers_descriptors[index];
            let words = emit_get_cbuf_u32x2(
                ctx,
                arena,
                Value::U32(ssbo.cbuf_index),
                Value::U32(ssbo.cbuf_offset),
            );
            if ssbo.is_bindless_cbuf {
                let raw = ctx.module.op_bitcast(u64_ty, words);
                let mask_c = ctx.module.constant(u64_ty, 0x0000_1fff_ffff_ffffu64);
                let masked = ctx.module.op_bitwise_and(u64_ty, raw, mask_c);
                let c4 = ctx.const_u32(4);
                let decoded = ctx.module.op_shift_left_logical(u64_ty, masked, c4);
                let align_c = ctx.module.constant(u64_ty, ssbo_align_mask);
                return ctx.module.op_bitwise_and(u64_ty, decoded, align_c);
            }
            if ssbo.indirect_offset == u32::MAX {
                let raw = ctx.module.op_bitcast(u64_ty, words);
                let align_c = ctx.module.constant(u64_ty, ssbo_align_mask);
                return ctx.module.op_bitwise_and(u64_ty, raw, align_c);
            }
            let Some(holder_index) = info.storage_buffers_descriptors.iter().position(|desc| {
                desc.cbuf_index == ssbo.cbuf_index
                    && desc.cbuf_offset == ssbo.cbuf_offset
                    && desc.indirect_offset == u32::MAX
            }) else {
                return ctx.module.constant(u64_ty, u64::MAX);
            };
            let holder_low = ctx.module.op_composite_extract(u32_1, words, &[0]);
            let low_mask_c = ctx.const_u32(ssbo_align_low_mask);
            let low_off = ctx.module.op_bitwise_and(u32_1, holder_low, low_mask_c);
            let ind_c = ctx.const_u32(ssbo.indirect_offset);
            let byte = ctx.module.op_i_add(u32_1, low_off, ind_c);
            let c2 = ctx.const_u32(2);
            let word_index = ctx.module.op_shift_right_logical(u32_1, byte, c2);
            let storage = ctx.ssbos[holder_index].u32;
            let elem_ty = ctx.storage_types.u32.element;
            let p0 = ctx.module.op_access_chain(elem_ty, storage, &[zero, word_index]);
            let w0 = ctx.module.op_load(u32_1, p0, &[]);
            let c1 = ctx.const_u32(1);
            let next_word = ctx.module.op_i_add(u32_1, word_index, c1);
            let p1 = ctx.module.op_access_chain(elem_ty, storage, &[zero, next_word]);
            let w1 = ctx.module.op_load(u32_1, p1, &[]);
            let pointer_words = ctx.module.op_composite_construct(u32_2, &[w0, w1]);
            let raw = ctx.module.op_bitcast(u64_ty, pointer_words);
            let align_c = ctx.module.constant(u64_ty, ssbo_align_mask);
            ctx.module.op_bitwise_and(u64_ty, raw, align_c)
        };

        let mut candidates = Vec::new();
        let mut bases = Vec::new();
        let mut route = self.const_u32(u32::MAX);
        let mut route_base = self.module.constant(u64_ty, 0u64);
        if info.native_global_bounds {
            let mut best_distance = self.module.constant(u64_ty, u64::MAX);
            for &index in buffers {
                let base = base_address(self, index as usize);
                let distance = self.module.op_i_sub(u64_ty, addr, base);
                let ge = self.module.op_u_greater_than_equal(u1, addr, base);
                let lt = self.module.op_u_less_than(u1, distance, best_distance);
                let better = self.module.op_logical_and(u1, ge, lt);
                best_distance = self.module.op_select(u64_ty, better, distance, best_distance);
                let idx_c = self.const_u32(index);
                route = self.module.op_select(u32_1, better, idx_c, route);
                route_base = self.module.op_select(u64_ty, better, base, route_base);
                candidates.push(index);
                bases.push(base);
            }
        } else {
            let mut holds = Vec::new();
            for &index in buffers {
                let ssbo = &info.storage_buffers_descriptors[index as usize];
                if !uses_nvn_storage_descriptor(info, ssbo) {
                    continue;
                }
                let ssbo_addr = base_address(self, index as usize);
                let size = emit_get_cbuf_u32(
                    self,
                    arena,
                    Value::U32(ssbo.cbuf_index),
                    Value::U32(ssbo.cbuf_offset + 8),
                );
                let size_u64 = self.module.op_u_convert(u64_ty, size);
                let ssbo_end = self.module.op_i_add(u64_ty, ssbo_addr, size_u64);
                let ge = self.module.op_u_greater_than_equal(u1, addr, ssbo_addr);
                let lt = self.module.op_u_less_than(u1, addr, ssbo_end);
                holds.push(self.module.op_logical_and(u1, ge, lt));
                candidates.push(index);
                bases.push(ssbo_addr);
            }
            for i in (0..holds.len()).rev() {
                let cand_c = self.const_u32(candidates[i]);
                route = self.module.op_select(u32_1, holds[i], cand_c, route);
                route_base = self.module.op_select(u64_ty, holds[i], bases[i], route_base);
            }
        }
        GlobalRoute { candidates, route, route_base }
    }

    fn emit_global_element_ptr(&mut self, pointer_type: Id, ssbo: Id, index: Id) -> Id {
        let zero = self.u32_zero_value;
        let pointer = self.module.op_access_chain(pointer_type, ssbo, &[zero, index]);
        if self.non_uniform_ids.contains(&ssbo.value) {
            self.module.decorate(pointer, spv::Decoration::NonUniform, &[]);
            self.non_uniform_ids.insert(pointer.value);
        }
        pointer
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_global_route_body<F>(
        &mut self,
        arena: &IrArena,
        info: &Info,
        buffers: &[u32],
        selects_all_buffers: bool,
        search_function: Id,
        ssbo_field: StorageField,
        addr: Id,
        type_def: StorageTypeDefinition,
        shift: u32,
        result_type: Id,
        fallback: Id,
        mut callback: F,
    ) -> Id
    where
        F: FnMut(&mut Self, Id, Id, Id) -> Id,
    {
        let header_label = self.module.add_new_label();
        let u32_1 = self.u32[1];
        let u32_2 = self.u32[2];
        let u32_3 = self.u32[3];
        let u64_ty = self.u64_id;
        let u1 = self.u1;

        let found_route = if selects_all_buffers && valid_id(search_function) {
            let mut candidates = Vec::new();
            for &index in buffers {
                if info.native_global_bounds
                    || uses_nvn_storage_descriptor(
                        info,
                        &info.storage_buffers_descriptors[index as usize],
                    )
                {
                    candidates.push(index);
                }
            }
            let result = self.module.op_function_call(u32_3, search_function, &[addr]);
            let route = self.module.op_composite_extract(u32_1, result, &[0]);
            let base_words = self.module.op_vector_shuffle(u32_2, result, result, &[1, 2]);
            let route_base = self.module.op_bitcast(u64_ty, base_words);
            GlobalRoute { candidates, route, route_base }
        } else {
            self.emit_global_route_search(arena, info, buffers, addr)
        };

        let GlobalRoute { candidates, route, route_base } = found_route;
        let has_value = result_type != self.void_id;

        if selects_all_buffers {
            if candidates.is_empty() {
                return fallback;
            }
            let diff = self.module.op_i_sub(u64_ty, addr, route_base);
            let offset = self.module.op_u_convert(u32_1, diff);
            let shift_c = self.const_u32(shift);
            let ssbo_index = self.module.op_shift_right_logical(u32_1, offset, shift_c);
            let merge_label = self.module.op_label();
            let mut literals = Vec::with_capacity(candidates.len());
            let mut labels = Vec::with_capacity(candidates.len());
            for &candidate in &candidates {
                literals.push(candidate);
                labels.push(self.module.op_label());
            }
            self.module.op_selection_merge(merge_label, spv::selection_control::MASK_NONE);
            self.module.op_switch(route, merge_label, &literals, &labels);
            let mut phi_operands = Vec::new();
            if has_value {
                phi_operands.reserve((candidates.len() + 1) * 2);
                phi_operands.push(fallback);
                phi_operands.push(header_label);
            }
            for (i, &candidate) in candidates.iter().enumerate() {
                self.module.add_label(labels[i]);
                let ssbo_id = self.ssbos[candidate as usize].get(ssbo_field);
                let ptr = self.emit_global_element_ptr(type_def.element, ssbo_id, ssbo_index);
                let res = callback(self, ptr, ssbo_id, ssbo_index);
                self.module.op_branch(merge_label);
                if has_value {
                    phi_operands.push(res);
                    phi_operands.push(labels[i]);
                }
            }
            self.module.add_label(merge_label);
            return if has_value {
                self.module.op_phi(result_type, &phi_operands)
            } else {
                Id::INVALID
            };
        }

        let mut value = fallback;
        let mut predecessor = header_label;
        for &candidate in &candidates {
            let cand_c = self.const_u32(candidate);
            let routed = self.module.op_i_equal(u1, route, cand_c);
            let then_label = self.module.op_label();
            let merge_label = self.module.op_label();
            self.module.op_selection_merge(merge_label, spv::selection_control::MASK_NONE);
            self.module.op_branch_conditional(routed, then_label, merge_label);
            self.module.add_label(then_label);
            let ssbo_id = self.ssbos[candidate as usize].get(ssbo_field);
            let diff = self.module.op_i_sub(u64_ty, addr, route_base);
            let ssbo_offset = self.module.op_u_convert(u32_1, diff);
            let shift_c = self.const_u32(shift);
            let ssbo_index = self.module.op_shift_right_logical(u32_1, ssbo_offset, shift_c);
            let ptr = self.emit_global_element_ptr(type_def.element, ssbo_id, ssbo_index);
            let res = callback(self, ptr, ssbo_id, ssbo_index);
            self.module.op_branch(merge_label);
            self.module.add_label(merge_label);
            if has_value {
                value = self.module.op_phi(result_type, &[res, then_label, value, predecessor]);
            }
            predecessor = merge_label;
        }
        value
    }

    fn define_global_memory_functions(&mut self, program: &Program) {
        let info = &program.info;
        if !self.profile.select_global_memory_buffer || self.profile.route_single_candidates {
            self.global_memory_functions
                .resize(program.global_memory_routes.len() + 1, GlobalMemoryFunctions::default());
            if !self.profile.select_global_memory_buffer {
                self.global_memory_route = program.global_memory_route.clone();
            } else {
                for (&inst, &route) in &program.global_memory_route {
                    if program.global_memory_routes[route as usize].len() == 1 {
                        self.global_memory_route.insert(inst, route);
                    }
                }
            }
        } else {
            self.global_memory_functions.resize(1, GlobalMemoryFunctions::default());
        }
        if !info.uses_global_memory || !self.profile.support_int64 {
            return;
        }

        let mut uses: Vec<GlobalRouteUses> =
            (0..self.global_memory_functions.len()).map(|_| GlobalRouteUses::default()).collect();
        for &block in &program.blocks {
            for inst_ref in program.arena.block_iter(block) {
                let route_idx =
                    self.global_memory_route.get(&inst_ref).map_or(0, |&r| r as usize + 1);
                let use_entry = &mut uses[route_idx];
                let op = program.arena.inst(inst_ref).op;
                match op {
                    Opcode::WriteGlobalU16 => use_entry.write_u16 = true,
                    Opcode::LoadGlobal32 | Opcode::WriteGlobal32 => use_entry.accesses[0] = true,
                    Opcode::LoadGlobal64 | Opcode::WriteGlobal64 => use_entry.accesses[1] = true,
                    Opcode::LoadGlobal128 | Opcode::WriteGlobal128 => use_entry.accesses[2] = true,
                    Opcode::GlobalAtomicCompareExchange32 => use_entry.compare_exchange = true,
                    other => {
                        if let Some(kind) = global_atomic_kind_of(other) {
                            use_entry.atomics[kind as usize] = true;
                        }
                    }
                }
            }
        }

        let has_routable_buffer = info
            .storage_buffers_descriptors
            .iter()
            .any(|desc| info.native_global_bounds || uses_nvn_storage_descriptor(info, desc));
        let every_buffer: Vec<u32> = (0..info.storage_buffers_descriptors.len() as u32).collect();
        let scope = self.const_u32(spv::Scope::Device as u32);
        let u64_ty = self.u64_id;
        let u32_1 = self.u32[1];
        let u32_2 = self.u32[2];
        let u32_3 = self.u32[3];
        let u32_4 = self.u32[4];
        let f32_1 = self.f32[1];
        let zero = self.u32_zero_value;

        let mut search_function = Id::INVALID;
        let num_routes = self.global_memory_functions.len();
        for route in 0..num_routes {
            let buffers: &[u32] =
                if route == 0 { &every_buffer } else { &program.global_memory_routes[route - 1] };
            let selects_all_buffers = self.profile.select_global_memory_buffer && route == 0;
            if self.profile.select_global_memory_buffer && route != 0 && buffers.len() != 1 {
                continue;
            }
            let use_entry = &uses[route];
            let all = route == 0;
            let words = !self.profile.support_descriptor_aliasing
                && (use_entry.accesses[1] || use_entry.accesses[2]);

            if selects_all_buffers
                && !self.profile.has_broken_global_memory_search_call
                && self.stage != Stage::Task
                && self.stage != Stage::Mesh
            {
                let fty = self.module.type_function(u32_3, &[u64_ty]);
                search_function =
                    self.module.op_function(u32_3, spv::function_control::DONT_INLINE, fty);
                let addr = self.module.op_function_parameter(u64_ty);
                self.module.add_new_label();
                let found = self.emit_global_route_search(&program.arena, info, buffers, addr);
                let base_words = self.module.op_bitcast(u32_2, found.route_base);
                let lo = self.module.op_composite_extract(u32_1, base_words, &[0]);
                let hi = self.module.op_composite_extract(u32_1, base_words, &[1]);
                let packed = self.module.op_composite_construct(u32_3, &[found.route, lo, hi]);
                self.module.op_return_value(packed);
                self.module.op_function_end();
            }

            let mut route_funcs = GlobalMemoryFunctions::default();

            let define_write = |ctx: &mut Self,
                                route_write_u32: Id,
                                ssbo_field: StorageField,
                                type_def: StorageTypeDefinition,
                                ty: Id,
                                shift: u32|
             -> Id {
                let function_type = ctx.module.type_function(ctx.void_id, &[u64_ty, ty]);
                let func_id = ctx.module.op_function(
                    ctx.void_id,
                    spv::function_control::MASK_NONE,
                    function_type,
                );
                let addr = ctx.module.op_function_parameter(u64_ty);
                let data = ctx.module.op_function_parameter(ty);
                if !ctx.profile.support_descriptor_aliasing && shift > 2 {
                    ctx.module.add_new_label();
                    let count = 1u32 << (shift - 2);
                    for i in 0..count {
                        let off_c = ctx.module.constant(u64_ty, u64::from(i) * 4);
                        let word_address = ctx.module.op_i_add(u64_ty, addr, off_c);
                        let word = ctx.module.op_composite_extract(u32_1, data, &[i]);
                        ctx.module.op_function_call(
                            ctx.void_id,
                            route_write_u32,
                            &[word_address, word],
                        );
                    }
                    ctx.module.op_return();
                    ctx.module.op_function_end();
                    return func_id;
                }
                if shift > 2 && ctx.profile.min_ssbo_alignment < (1u64 << shift) {
                    let count = 1u32 << (shift - 2);
                    let u32_td = ctx.storage_types.u32;
                    ctx.emit_global_route_body(
                        &program.arena,
                        info,
                        buffers,
                        selects_all_buffers,
                        search_function,
                        StorageField::U32,
                        addr,
                        u32_td,
                        2,
                        ctx.void_id,
                        Id::INVALID,
                        |ctx, _, ssbo_id, word_index| {
                            for i in 0..count {
                                let index = if i == 0 {
                                    word_index
                                } else {
                                    let ic = ctx.const_u32(i);
                                    ctx.module.op_i_add(u32_1, word_index, ic)
                                };
                                let ptr =
                                    ctx.emit_global_element_ptr(u32_td.element, ssbo_id, index);
                                let word = ctx.module.op_composite_extract(u32_1, data, &[i]);
                                ctx.module.op_store(ptr, word, &[]);
                            }
                            Id::INVALID
                        },
                    );
                    ctx.module.op_return();
                    ctx.module.op_function_end();
                    return func_id;
                }
                ctx.emit_global_route_body(
                    &program.arena,
                    info,
                    buffers,
                    selects_all_buffers,
                    search_function,
                    ssbo_field,
                    addr,
                    type_def,
                    shift,
                    ctx.void_id,
                    Id::INVALID,
                    |ctx, ssbo_pointer, _, _| {
                        ctx.module.op_store(ssbo_pointer, data, &[]);
                        Id::INVALID
                    },
                );
                ctx.module.op_return();
                ctx.module.op_function_end();
                func_id
            };

            let define_load = |ctx: &mut Self,
                               route_load_u32: Id,
                               ssbo_field: StorageField,
                               type_def: StorageTypeDefinition,
                               ty: Id,
                               shift: u32|
             -> Id {
                let function_type = ctx.module.type_function(ty, &[u64_ty]);
                let func_id =
                    ctx.module.op_function(ty, spv::function_control::MASK_NONE, function_type);
                let addr = ctx.module.op_function_parameter(u64_ty);
                if !ctx.profile.support_descriptor_aliasing && shift > 2 {
                    ctx.module.add_new_label();
                    let count = (1u32 << (shift - 2)) as usize;
                    let mut word_ids = [Id::INVALID; 4];
                    for (i, slot) in word_ids.iter_mut().enumerate().take(count) {
                        let off_c = ctx.module.constant(u64_ty, (i as u64) * 4);
                        let word_address = ctx.module.op_i_add(u64_ty, addr, off_c);
                        *slot = ctx.module.op_function_call(u32_1, route_load_u32, &[word_address]);
                    }
                    let composite = ctx.module.op_composite_construct(ty, &word_ids[..count]);
                    ctx.module.op_return_value(composite);
                    ctx.module.op_function_end();
                    return func_id;
                }
                if shift > 2 && ctx.profile.min_ssbo_alignment < (1u64 << shift) {
                    let count = (1u32 << (shift - 2)) as usize;
                    let u32_td = ctx.storage_types.u32;
                    let null_val = ctx.module.constant_null(ty);
                    let res = ctx.emit_global_route_body(
                        &program.arena,
                        info,
                        buffers,
                        selects_all_buffers,
                        search_function,
                        StorageField::U32,
                        addr,
                        u32_td,
                        2,
                        ty,
                        null_val,
                        |ctx, _, ssbo_id, word_index| {
                            let mut word_ids = [Id::INVALID; 4];
                            for (i, slot) in word_ids.iter_mut().enumerate().take(count) {
                                let index = if i == 0 {
                                    word_index
                                } else {
                                    let ic = ctx.const_u32(i as u32);
                                    ctx.module.op_i_add(u32_1, word_index, ic)
                                };
                                let ptr =
                                    ctx.emit_global_element_ptr(u32_td.element, ssbo_id, index);
                                *slot = ctx.module.op_load(u32_1, ptr, &[]);
                            }
                            ctx.module.op_composite_construct(ty, &word_ids[..count])
                        },
                    );
                    ctx.module.op_return_value(res);
                    ctx.module.op_function_end();
                    return func_id;
                }
                let null_val = ctx.module.constant_null(ty);
                let res = ctx.emit_global_route_body(
                    &program.arena,
                    info,
                    buffers,
                    selects_all_buffers,
                    search_function,
                    ssbo_field,
                    addr,
                    type_def,
                    shift,
                    ty,
                    null_val,
                    |ctx, ssbo_pointer, _, _| ctx.module.op_load(ty, ssbo_pointer, &[]),
                );
                ctx.module.op_return_value(res);
                ctx.module.op_function_end();
                func_id
            };

            if use_entry.write_u16
                && has_routable_buffer
                && self.profile.support_int16
                && self.profile.support_storage_buffer_16bit
                && self.profile.support_descriptor_aliasing
            {
                let u16_td = self.storage_types.u16;
                let u16_ty = self.u16_id;
                route_funcs.write_u16 =
                    define_write(self, Id::INVALID, StorageField::U16, u16_td, u16_ty, 1);
            }
            if all || use_entry.accesses[0] || words {
                let u32_td = self.storage_types.u32;
                route_funcs.load_u32 =
                    define_load(self, Id::INVALID, StorageField::U32, u32_td, u32_1, 2);
                route_funcs.write_u32 =
                    define_write(self, Id::INVALID, StorageField::U32, u32_td, u32_1, 2);
            }
            if all || use_entry.accesses[1] {
                let u32x2_td = self.storage_types.u32x2;
                route_funcs.load_u32x2 = define_load(
                    self,
                    route_funcs.load_u32,
                    StorageField::U32x2,
                    u32x2_td,
                    u32_2,
                    3,
                );
                route_funcs.write_u32x2 = define_write(
                    self,
                    route_funcs.write_u32,
                    StorageField::U32x2,
                    u32x2_td,
                    u32_2,
                    3,
                );
            }
            if all || use_entry.accesses[2] {
                let u32x4_td = self.storage_types.u32x4;
                route_funcs.load_u32x4 = define_load(
                    self,
                    route_funcs.load_u32,
                    StorageField::U32x4,
                    u32x4_td,
                    u32_4,
                    4,
                );
                route_funcs.write_u32x4 = define_write(
                    self,
                    route_funcs.write_u32,
                    StorageField::U32x4,
                    u32x4_td,
                    u32_4,
                    4,
                );
            }

            if has_routable_buffer {
                let u32_td = self.storage_types.u32;
                for (index, &used) in use_entry.atomics.iter().enumerate() {
                    if !used {
                        continue;
                    }
                    let Some(kind) = GlobalAtomic::from_index(index) else {
                        continue;
                    };
                    let ty = if kind == GlobalAtomic::AddF32 { f32_1 } else { u32_1 };
                    let fty = self.module.type_function(ty, &[u64_ty, ty]);
                    let func_id =
                        self.module.op_function(ty, spv::function_control::MASK_NONE, fty);
                    let addr = self.module.op_function_parameter(u64_ty);
                    let value = self.module.op_function_parameter(ty);
                    let null_val = self.module.constant_null(ty);
                    let res = self.emit_global_route_body(
                        &program.arena,
                        info,
                        buffers,
                        selects_all_buffers,
                        search_function,
                        StorageField::U32,
                        addr,
                        u32_td,
                        2,
                        ty,
                        null_val,
                        |ctx, pointer, ssbo, word| match kind {
                            GlobalAtomic::IAdd => {
                                ctx.module.op_atomic_i_add(u32_1, pointer, scope, zero, value)
                            }
                            GlobalAtomic::SMin => {
                                ctx.module.op_atomic_s_min(u32_1, pointer, scope, zero, value)
                            }
                            GlobalAtomic::UMin => {
                                ctx.module.op_atomic_u_min(u32_1, pointer, scope, zero, value)
                            }
                            GlobalAtomic::SMax => {
                                ctx.module.op_atomic_s_max(u32_1, pointer, scope, zero, value)
                            }
                            GlobalAtomic::UMax => {
                                ctx.module.op_atomic_u_max(u32_1, pointer, scope, zero, value)
                            }
                            GlobalAtomic::And => {
                                ctx.module.op_atomic_and(u32_1, pointer, scope, zero, value)
                            }
                            GlobalAtomic::Or => {
                                ctx.module.op_atomic_or(u32_1, pointer, scope, zero, value)
                            }
                            GlobalAtomic::Xor => {
                                ctx.module.op_atomic_xor(u32_1, pointer, scope, zero, value)
                            }
                            GlobalAtomic::Exchange => {
                                ctx.module.op_atomic_exchange(u32_1, pointer, scope, zero, value)
                            }
                            GlobalAtomic::Inc => {
                                let cas = ctx.increment_cas_ssbo;
                                ctx.module.op_function_call(u32_1, cas, &[word, value, ssbo])
                            }
                            GlobalAtomic::Dec => {
                                let cas = ctx.decrement_cas_ssbo;
                                ctx.module.op_function_call(u32_1, cas, &[word, value, ssbo])
                            }
                            GlobalAtomic::AddF32 => {
                                let cas = ctx.f32_add_cas;
                                ctx.module.op_function_call(f32_1, cas, &[word, value, ssbo])
                            }
                        },
                    );
                    self.module.op_return_value(res);
                    self.module.op_function_end();
                    route_funcs.atomics[index] = func_id;
                }
                if use_entry.compare_exchange {
                    let fty = self.module.type_function(u32_1, &[u64_ty, u32_1, u32_1]);
                    let func_id =
                        self.module.op_function(u32_1, spv::function_control::MASK_NONE, fty);
                    let address = self.module.op_function_parameter(u64_ty);
                    let comparator = self.module.op_function_parameter(u32_1);
                    let value = self.module.op_function_parameter(u32_1);
                    let res = self.emit_global_route_body(
                        &program.arena,
                        info,
                        buffers,
                        selects_all_buffers,
                        search_function,
                        StorageField::U32,
                        address,
                        u32_td,
                        2,
                        u32_1,
                        comparator,
                        |ctx, pointer, _, _| {
                            ctx.module.op_atomic_compare_exchange(
                                u32_1, pointer, scope, zero, zero, value, comparator,
                            )
                        },
                    );
                    self.module.op_return_value(res);
                    self.module.op_function_end();
                    route_funcs.compare_exchange_u32 = func_id;
                }
            }

            self.global_memory_functions[route] = route_funcs;
        }
    }

    fn define_rescaling_input(&mut self, info: &Info) {
        if self.uses_mesh_push_constants() {
            self.define_rescaling_input_push_constant(
                info.uses_render_area && self.profile.unified_descriptor_binding,
            );
            if info.uses_rescaling_uniform && !self.profile.unified_descriptor_binding {
                self.define_rescaling_input_uniform_constant();
            }
            return;
        }
        if !info.uses_rescaling_uniform {
            return;
        }
        if self.profile.unified_descriptor_binding {
            self.define_rescaling_input_push_constant(false);
        } else {
            self.define_rescaling_input_uniform_constant();
        }
    }

    fn define_rescaling_input_push_constant(&mut self, mesh_render_area: bool) {
        let mut members = Vec::with_capacity(5);
        let mut member_index: u32 = 0;

        let c4 = self.const_u32(4);
        self.rescaling_textures_type = self.module.type_array(self.u32[1], c4);
        self.module.decorate(self.rescaling_textures_type, spv::Decoration::ArrayStride, &[4]);
        members.push(self.rescaling_textures_type);
        self.rescaling_textures_member_index = member_index;
        member_index += 1;

        let c_img = self.const_u32(NUM_IMAGE_SCALING_WORDS);
        self.rescaling_images_type = self.module.type_array(self.u32[1], c_img);
        self.module.decorate(self.rescaling_images_type, spv::Decoration::ArrayStride, &[4]);
        members.push(self.rescaling_images_type);
        self.rescaling_images_member_index = member_index;
        member_index += 1;

        if self.stage != Stage::Compute {
            members.push(self.f32[1]);
            self.rescaling_downfactor_member_index = member_index;
            member_index += 1;
        }
        if mesh_render_area {
            members.push(self.f32[4]);
            self.render_area_member_index = member_index;
            member_index += 1;
        }
        if self.uses_mesh_push_constants() {
            members.push(self.u32[1]);
            self.mesh_base_member_index = member_index;
        }
        let push_constant_struct = self.module.type_struct(&members);
        self.module.decorate(push_constant_struct, spv::Decoration::Block, &[]);
        self.module.name(push_constant_struct, "ResolutionInfo");

        self.module.member_decorate(
            push_constant_struct,
            self.rescaling_textures_member_index,
            spv::Decoration::Offset,
            &[RESCALING_LAYOUT_WORDS_OFFSET],
        );
        self.module.member_name(
            push_constant_struct,
            self.rescaling_textures_member_index,
            "rescaling_textures",
        );

        self.module.member_decorate(
            push_constant_struct,
            self.rescaling_images_member_index,
            spv::Decoration::Offset,
            &[RESCALING_LAYOUT_IMAGES_OFFSET],
        );
        self.module.member_name(
            push_constant_struct,
            self.rescaling_images_member_index,
            "rescaling_images",
        );

        if self.stage != Stage::Compute {
            self.module.member_decorate(
                push_constant_struct,
                self.rescaling_downfactor_member_index,
                spv::Decoration::Offset,
                &[RESCALING_LAYOUT_DOWN_FACTOR_OFFSET],
            );
            self.module.member_name(
                push_constant_struct,
                self.rescaling_downfactor_member_index,
                "down_factor",
            );
        }
        if mesh_render_area {
            self.module.member_decorate(
                push_constant_struct,
                self.render_area_member_index,
                spv::Decoration::Offset,
                &[MESH_EMULATION_RENDER_AREA_OFFSET],
            );
            self.module.member_name(
                push_constant_struct,
                self.render_area_member_index,
                "render_area",
            );
        }
        if self.uses_mesh_push_constants() {
            self.module.member_decorate(
                push_constant_struct,
                self.mesh_base_member_index,
                spv::Decoration::Offset,
                &[MESH_EMULATION_BASE_OFFSET],
            );
            self.module.member_name(push_constant_struct, self.mesh_base_member_index, "mesh_base");
        }
        let pointer_type =
            self.module.type_pointer(spv::StorageClass::PushConstant, push_constant_struct);
        self.rescaling_push_constants =
            self.module.add_global_variable(pointer_type, spv::StorageClass::PushConstant, None);
        self.module.name(self.rescaling_push_constants, "rescaling_push_constants");
        if mesh_render_area {
            self.render_area_push_constant = self.rescaling_push_constants;
        }
        if self.profile.supported_spirv >= 0x0001_0400 {
            self.interfaces.push(self.rescaling_push_constants);
        }
    }

    fn define_rescaling_input_uniform_constant(&mut self) {
        let pointer_type =
            self.module.type_pointer(spv::StorageClass::UniformConstant, self.f32[4]);
        self.rescaling_uniform_constant =
            self.module.add_global_variable(pointer_type, spv::StorageClass::UniformConstant, None);
        self.module.decorate(self.rescaling_uniform_constant, spv::Decoration::Location, &[0]);
        if self.profile.supported_spirv >= 0x0001_0400 {
            self.interfaces.push(self.rescaling_uniform_constant);
        }
    }

    fn define_render_area(&mut self, info: &Info) {
        if !info.uses_render_area || self.uses_mesh_push_constants() {
            return;
        }
        if self.profile.unified_descriptor_binding {
            self.render_area_member_index = 0;
            let push_constant_struct = self.module.type_struct(&[self.f32[4]]);
            self.module.decorate(push_constant_struct, spv::Decoration::Block, &[]);
            self.module.name(push_constant_struct, "RenderAreaInfo");
            self.module.member_decorate(push_constant_struct, 0, spv::Decoration::Offset, &[0]);
            self.module.member_name(push_constant_struct, 0, "render_area");

            let pointer_type =
                self.module.type_pointer(spv::StorageClass::PushConstant, push_constant_struct);
            self.render_area_push_constant = self.module.add_global_variable(
                pointer_type,
                spv::StorageClass::PushConstant,
                None,
            );
            self.module.name(self.render_area_push_constant, "render_area_push_constants");
            if self.profile.supported_spirv >= 0x0001_0400 {
                self.interfaces.push(self.render_area_push_constant);
            }
        }
    }

    fn define_constant_buffers(&mut self, info: &Info, binding: &mut u32) {
        if info.constant_buffer_descriptors.is_empty() {
            return;
        }
        if !self.profile.support_descriptor_aliasing {
            define_const_buffers(self, info, UniformField::U32x4, *binding, self.u32[4], 'u', 16);
            for desc in &info.constant_buffer_descriptors {
                *binding += desc.count;
            }
            return;
        }
        let mut types = info.used_constant_buffer_types | info.used_indirect_cbuf_types;
        if types.intersects(Type::U8) {
            if self.profile.support_int8 && self.profile.support_uniform_and_storage_buffer_8bit {
                define_const_buffers(self, info, UniformField::U8, *binding, self.u8_id, 'u', 1);
                define_const_buffers(self, info, UniformField::S8, *binding, self.s8_id, 's', 1);
            } else {
                types |= Type::U32;
            }
        }
        if types.intersects(Type::U16) {
            if self.profile.support_int16 && self.profile.support_uniform_and_storage_buffer_16bit {
                define_const_buffers(self, info, UniformField::U16, *binding, self.u16_id, 'u', 2);
                define_const_buffers(self, info, UniformField::S16, *binding, self.s16_id, 's', 2);
            } else {
                types |= Type::U32;
            }
        }
        if types.intersects(Type::U32) {
            define_const_buffers(self, info, UniformField::U32, *binding, self.u32[1], 'u', 4);
        }
        if types.intersects(Type::F32) {
            define_const_buffers(self, info, UniformField::F32, *binding, self.f32[1], 'f', 4);
        }
        if types.intersects(Type::U32X2) {
            define_const_buffers(self, info, UniformField::U32x2, *binding, self.u32[2], 'u', 8);
        }
        *binding += info.constant_buffer_descriptors.len() as u32;
    }

    fn define_constant_buffer_indirect_functions(&mut self, info: &Info) {
        if !info.uses_cbuf_indirect {
            return;
        }
        let make_accessor = |ctx: &mut Self, buffer_type: Id, field: UniformField| -> Id {
            let u32_1 = ctx.u32[1];
            let func_type = ctx.module.type_function(buffer_type, &[u32_1, u32_1]);
            let func =
                ctx.module.op_function(buffer_type, spv::function_control::MASK_NONE, func_type);
            let binding = ctx.module.op_function_parameter(u32_1);
            let offset = ctx.module.op_function_parameter(u32_1);

            ctx.module.add_new_label();
            let merge_label = ctx.module.op_label();
            let uniform_type = ctx.uniform_types.get(field);

            let mut buf_labels = [Id::INVALID; Info::MAX_INDIRECT_CBUFS];
            let mut buf_literals = [0u32; Info::MAX_INDIRECT_CBUFS];
            for i in 0..Info::MAX_INDIRECT_CBUFS {
                buf_labels[i] = ctx.module.op_label();
                buf_literals[i] = i as u32;
            }
            ctx.module.op_selection_merge(merge_label, spv::selection_control::MASK_NONE);
            ctx.module.op_switch(binding, buf_labels[0], &buf_literals, &buf_labels);
            for (i, &label) in buf_labels.iter().enumerate() {
                ctx.module.add_label(label);
                let cbuf = ctx.cbufs[i].get(field);
                let access_chain =
                    ctx.module.op_access_chain(uniform_type, cbuf, &[ctx.u32_zero_value, offset]);
                let result = ctx.module.op_load(buffer_type, access_chain, &[]);
                ctx.module.op_return_value(result);
            }
            ctx.module.add_label(merge_label);
            ctx.module.op_unreachable();
            ctx.module.op_function_end();
            func
        };

        let mut types = info.used_indirect_cbuf_types;
        let supports_aliasing = self.profile.support_descriptor_aliasing;
        if supports_aliasing && types.intersects(Type::U8) {
            if self.profile.support_int8 && self.profile.support_uniform_and_storage_buffer_8bit {
                self.load_const_func_u8 = make_accessor(self, self.u8_id, UniformField::U8);
            } else {
                types |= Type::U32;
            }
        }
        if supports_aliasing && types.intersects(Type::U16) {
            if self.profile.support_int16 && self.profile.support_uniform_and_storage_buffer_16bit {
                self.load_const_func_u16 = make_accessor(self, self.u16_id, UniformField::U16);
            } else {
                types |= Type::U32;
            }
        }
        if supports_aliasing && types.intersects(Type::F32) {
            self.load_const_func_f32 = make_accessor(self, self.f32[1], UniformField::F32);
        }
        if supports_aliasing && types.intersects(Type::U32) {
            self.load_const_func_u32 = make_accessor(self, self.u32[1], UniformField::U32);
        }
        if supports_aliasing && types.intersects(Type::U32X2) {
            self.load_const_func_u32x2 = make_accessor(self, self.u32[2], UniformField::U32x2);
        }
        if !supports_aliasing || types.intersects(Type::U32X4) {
            self.load_const_func_u32x4 = make_accessor(self, self.u32[4], UniformField::U32x4);
        }
    }

    fn define_storage_buffers(&mut self, info: &Info, binding: &mut u32) {
        if info.storage_buffers_descriptors.is_empty() {
            return;
        }
        self.module.add_extension("SPV_KHR_storage_buffer_storage_class");

        let mut used_types = if self.profile.support_descriptor_aliasing {
            info.used_storage_buffer_types
        } else {
            Type::U32
        };
        used_types |= Type::U32;

        if self.profile.support_int8
            && self.profile.support_storage_buffer_8bit
            && used_types.intersects(Type::U8)
        {
            define_ssbos(self, StorageField::U8, info, *binding, self.u8_id, 1);
            define_ssbos(self, StorageField::S8, info, *binding, self.s8_id, 1);
        }
        if self.profile.support_int16
            && self.profile.support_storage_buffer_16bit
            && used_types.intersects(Type::U16)
        {
            define_ssbos(self, StorageField::U16, info, *binding, self.u16_id, 2);
            define_ssbos(self, StorageField::S16, info, *binding, self.s16_id, 2);
        }
        if used_types.intersects(Type::U32) {
            define_ssbos(self, StorageField::U32, info, *binding, self.u32[1], 4);
        }
        if used_types.intersects(Type::F32) {
            define_ssbos(self, StorageField::F32, info, *binding, self.f32[1], 4);
        }
        if used_types.intersects(Type::U64) {
            define_ssbos(self, StorageField::U64, info, *binding, self.u64_id, 8);
        }
        if used_types.intersects(Type::U32X2) {
            define_ssbos(self, StorageField::U32x2, info, *binding, self.u32[2], 8);
        }
        if used_types.intersects(Type::U32X4) {
            define_ssbos(self, StorageField::U32x4, info, *binding, self.u32[4], 16);
        }
        for desc in &info.storage_buffers_descriptors {
            *binding += desc.count;
        }
        let needs_function = info.uses_global_increment
            || info.uses_global_decrement
            || info.uses_atomic_f32_add
            || info.uses_atomic_f16x2_add
            || info.uses_atomic_f16x2_min
            || info.uses_atomic_f16x2_max
            || info.uses_atomic_f32x2_add
            || info.uses_atomic_f32x2_min
            || info.uses_atomic_f32x2_max;
        if needs_function {
            self.module.add_capability(spv::Capability::VariablePointersStorageBuffer);
        }
        let arr = self.storage_types.u32.array;
        let elem = self.storage_types.u32.element;
        if info.uses_global_increment {
            self.increment_cas_ssbo =
                cas_loop(self, CasOperation::Increment, arr, elem, self.u32[1], spv::Scope::Device);
        }
        if info.uses_global_decrement {
            self.decrement_cas_ssbo =
                cas_loop(self, CasOperation::Decrement, arr, elem, self.u32[1], spv::Scope::Device);
        }
        if info.uses_atomic_f32_add {
            self.f32_add_cas =
                cas_loop(self, CasOperation::FPAdd, arr, elem, self.f32[1], spv::Scope::Device);
        }
        if info.uses_atomic_f16x2_add {
            self.f16x2_add_cas =
                cas_loop(self, CasOperation::FPAdd, arr, elem, self.f16[2], spv::Scope::Device);
        }
        if info.uses_atomic_f16x2_min {
            self.f16x2_min_cas =
                cas_loop(self, CasOperation::FPMin, arr, elem, self.f16[2], spv::Scope::Device);
        }
        if info.uses_atomic_f16x2_max {
            self.f16x2_max_cas =
                cas_loop(self, CasOperation::FPMax, arr, elem, self.f16[2], spv::Scope::Device);
        }
        if info.uses_atomic_f32x2_add {
            self.f32x2_add_cas =
                cas_loop(self, CasOperation::FPAdd, arr, elem, self.f32[2], spv::Scope::Device);
        }
        if info.uses_atomic_f32x2_min {
            self.f32x2_min_cas =
                cas_loop(self, CasOperation::FPMin, arr, elem, self.f32[2], spv::Scope::Device);
        }
        if info.uses_atomic_f32x2_max {
            self.f32x2_max_cas =
                cas_loop(self, CasOperation::FPMax, arr, elem, self.f32[2], spv::Scope::Device);
        }
    }

    fn define_texture_buffers(&mut self, info: &Info, binding: &mut u32) {
        if info.texture_buffer_descriptors.is_empty() {
            return;
        }
        self.image_buffer_type = self.module.type_image(
            self.f32[1],
            spv::Dim::Buffer,
            0,
            false,
            false,
            1,
            spv::ImageFormat::Unknown,
        );
        let ty =
            self.module.type_pointer(spv::StorageClass::UniformConstant, self.image_buffer_type);
        self.texture_buffers.reserve(info.texture_buffer_descriptors.len());
        for desc in &info.texture_buffer_descriptors {
            if desc.count != 1 {
                throw_not_implemented("Array of texture buffers");
            }
            let id = self.module.add_global_variable(ty, spv::StorageClass::UniformConstant, None);
            self.module.decorate(id, spv::Decoration::Binding, &[*binding]);
            self.module.decorate(id, spv::Decoration::DescriptorSet, &[0]);
            let name =
                desc_name(self.stage, desc.cbuf_index, desc.cbuf_offset, desc.count, "texbuf");
            self.module.name(id, &name);
            self.texture_buffers.push(TextureBufferDefinition { id, count: desc.count });
            if self.profile.supported_spirv >= 0x0001_0400 {
                self.interfaces.push(id);
            }
            *binding += 1;
        }
    }

    fn define_image_buffers(&mut self, info: &Info, binding: &mut u32) {
        self.image_buffers.reserve(info.image_buffer_descriptors.len());
        for desc in &info.image_buffer_descriptors {
            let format = get_image_format(desc.format);
            let sampled = storage_sampled_of(desc.format, None, desc.is_integer);
            let sampled_type = storage_sampled_type(self, sampled);
            let image_type =
                self.module.type_image(sampled_type, spv::Dim::Buffer, 0, false, false, 2, format);
            self.module.add_capability(spv::Capability::ImageBuffer);
            if needs_extended_formats(format) {
                self.module.add_capability(spv::Capability::StorageImageExtendedFormats);
            }
            let pointer_type =
                self.module.type_pointer(spv::StorageClass::UniformConstant, image_type);
            let id = self.module.add_global_variable(
                pointer_type,
                spv::StorageClass::UniformConstant,
                None,
            );
            self.module.decorate(id, spv::Decoration::Binding, &[*binding]);
            self.module.decorate(id, spv::Decoration::DescriptorSet, &[0]);
            let name =
                desc_name(self.stage, desc.cbuf_index, desc.cbuf_offset, desc.count, "imgbuf");
            self.module.name(id, &name);
            if info.requires_coherent_image_memory {
                self.module.decorate(id, spv::Decoration::Coherent, &[]);
            }
            self.image_buffers.push(ImageBufferDefinition {
                id,
                image_type,
                pointer_type,
                count: desc.count,
                is_integer: sampled != StorageSampled::Float,
                is_signed: sampled == StorageSampled::Signed,
            });
            if self.profile.supported_spirv >= 0x0001_0400 {
                self.interfaces.push(id);
            }
            *binding += 1;
        }
    }

    fn define_textures(
        &mut self,
        info: &Info,
        binding: &mut u32,
        separate_binding: &mut u32,
        scaling_index: &mut u32,
    ) {
        self.textures.reserve(info.texture_descriptors.len());
        let graphics_stage = !matches!(self.stage, Stage::Compute | Stage::Task | Stage::Mesh);
        for desc in &info.texture_descriptors {
            let image_type = image_type_sampled(self, desc);
            if is_1d(desc.ty) {
                self.module.add_capability(spv::Capability::Sampled1D);
            }
            let sampled_type = self.module.type_sampled_image(image_type);
            let pointer_type =
                self.module.type_pointer(spv::StorageClass::UniformConstant, sampled_type);
            let d_type = desc_type(self, sampled_type, pointer_type, desc.count);
            let id =
                self.module.add_global_variable(d_type, spv::StorageClass::UniformConstant, None);
            let separate = self.profile.separate_texture_arrays
                && graphics_stage
                && is_separate_texture_array(desc);
            let bind = if separate {
                let b = *separate_binding;
                *separate_binding += 1;
                b
            } else {
                *binding
            };
            self.module.decorate(id, spv::Decoration::Binding, &[bind]);
            self.module.decorate(id, spv::Decoration::DescriptorSet, &[u32::from(separate)]);
            let name = desc_name(self.stage, desc.cbuf_index, desc.cbuf_offset, desc.count, "tex");
            self.module.name(id, &name);
            self.textures.push(TextureDefinition {
                id,
                sampled_type,
                pointer_type,
                image_type,
                count: desc.count,
                is_multisample: desc.is_multisample,
                is_integer: desc.is_integer,
            });
            if self.profile.supported_spirv >= 0x0001_0400 {
                self.interfaces.push(id);
            }
            if !separate {
                *binding += 1;
            }
            *scaling_index += 1;
        }
        if info.uses_atomic_image_u32 {
            self.image_u32 = self.module.type_pointer(spv::StorageClass::Image, self.u32[1]);
        }
    }

    fn define_images(&mut self, info: &Info, binding: &mut u32, scaling_index: &mut u32) {
        self.images.reserve(info.image_descriptors.len());
        for desc in &info.image_descriptors {
            let sampled = storage_sampled_of(desc.format, desc.read_format, desc.is_integer);
            let sampled_type = storage_sampled_type(self, sampled);
            let image_type = image_type_storage(self, desc, sampled_type);
            if needs_extended_formats(storage_format(desc)) {
                self.module.add_capability(spv::Capability::StorageImageExtendedFormats);
            }
            if is_1d(desc.ty) {
                self.module.add_capability(spv::Capability::Image1D);
            }
            let pointer_type =
                self.module.type_pointer(spv::StorageClass::UniformConstant, image_type);
            let id = self.module.add_global_variable(
                pointer_type,
                spv::StorageClass::UniformConstant,
                None,
            );
            self.module.decorate(id, spv::Decoration::Binding, &[*binding]);
            self.module.decorate(id, spv::Decoration::DescriptorSet, &[0]);
            let name = desc_name(self.stage, desc.cbuf_index, desc.cbuf_offset, desc.count, "img");
            self.module.name(id, &name);
            if info.requires_coherent_image_memory {
                self.module.decorate(id, spv::Decoration::Coherent, &[]);
            }
            self.images.push(ImageDefinition {
                id,
                image_type,
                pointer_type,
                count: desc.count,
                is_integer: sampled != StorageSampled::Float,
                is_signed: sampled == StorageSampled::Signed,
                has_read_format: desc.read_format.is_some(),
            });
            if self.profile.supported_spirv >= 0x0001_0400 {
                self.interfaces.push(id);
            }
            *binding += 1;
            *scaling_index += 1;
        }
    }

    fn define_inputs(&mut self, program: &Program) {
        let info = &program.info;
        let loads = &info.loads;

        if info.uses_workgroup_id {
            self.workgroup_id =
                define_input(self, self.u32[3], false, Some(spv::BuiltIn::WorkgroupId));
        }
        if info.uses_local_invocation_id {
            self.local_invocation_id =
                define_input(self, self.u32[3], false, Some(spv::BuiltIn::LocalInvocationId));
        }
        if info.uses_invocation_id || self.stage == Stage::TessellationControl {
            self.invocation_id =
                define_input(self, self.u32[1], false, Some(spv::BuiltIn::InvocationId));
        }
        if info.uses_invocation_info
            && matches!(self.stage, Stage::TessellationControl | Stage::TessellationEval)
        {
            self.patch_vertices_in =
                define_input(self, self.u32[1], false, Some(spv::BuiltIn::PatchVertices));
        }
        if info.uses_sample_id {
            self.sample_id = define_input(self, self.u32[1], false, Some(spv::BuiltIn::SampleId));
            if self.stage == Stage::Fragment {
                self.module.decorate(self.sample_id, spv::Decoration::Flat, &[]);
            }
        }
        if info.uses_is_helper_invocation {
            self.is_helper_invocation =
                define_input(self, self.u1, false, Some(spv::BuiltIn::HelperInvocation));
        }
        if info.uses_subgroup_mask && self.supports_subgroups() {
            self.subgroup_mask_eq =
                define_input(self, self.u32[4], false, Some(spv::BuiltIn::SubgroupEqMask));
            self.subgroup_mask_lt =
                define_input(self, self.u32[4], false, Some(spv::BuiltIn::SubgroupLtMask));
            self.subgroup_mask_le =
                define_input(self, self.u32[4], false, Some(spv::BuiltIn::SubgroupLeMask));
            self.subgroup_mask_gt =
                define_input(self, self.u32[4], false, Some(spv::BuiltIn::SubgroupGtMask));
            self.subgroup_mask_ge =
                define_input(self, self.u32[4], false, Some(spv::BuiltIn::SubgroupGeMask));
            if self.stage == Stage::Fragment {
                self.module.decorate(self.subgroup_mask_eq, spv::Decoration::Flat, &[]);
                self.module.decorate(self.subgroup_mask_lt, spv::Decoration::Flat, &[]);
                self.module.decorate(self.subgroup_mask_le, spv::Decoration::Flat, &[]);
                self.module.decorate(self.subgroup_mask_gt, spv::Decoration::Flat, &[]);
                self.module.decorate(self.subgroup_mask_ge, spv::Decoration::Flat, &[]);
            }
        }
        if (info.uses_fswzadd
            || info.uses_subgroup_invocation_id
            || info.uses_subgroup_shuffles
            || (self.profile.warp_size_potentially_larger_than_guest
                && (info.uses_subgroup_vote || info.uses_subgroup_mask)))
            && self.supports_subgroups()
        {
            self.module.add_capability(spv::Capability::GroupNonUniform);
            self.subgroup_local_invocation_id = define_input(
                self,
                self.u32[1],
                false,
                Some(spv::BuiltIn::SubgroupLocalInvocationId),
            );
            if self.stage == Stage::Fragment {
                self.module.decorate(self.subgroup_local_invocation_id, spv::Decoration::Flat, &[]);
            }
        }
        if info.uses_fswzadd {
            let f32_one = self.const_f32(1.0);
            let f32_minus_one = self.const_f32(-1.0);
            let f32_zero = self.const_f32(0.0);
            let f32_4 = self.f32[4];
            self.fswzadd_lut_a = self
                .module
                .constant_composite(f32_4, &[f32_minus_one, f32_one, f32_minus_one, f32_zero]);
            self.fswzadd_lut_b = self
                .module
                .constant_composite(f32_4, &[f32_minus_one, f32_minus_one, f32_one, f32_minus_one]);
        }
        if loads.get(Attribute::PrimitiveId)
            && self.stage == Stage::Fragment
            && self.runtime_info.primitive_id_location != u32::MAX
        {
            self.primitive_id = define_input(self, self.u32[1], false, None);
            self.module.decorate(
                self.primitive_id,
                spv::Decoration::Location,
                &[self.runtime_info.primitive_id_location],
            );
            self.module.decorate(self.primitive_id, spv::Decoration::Flat, &[]);
        } else if loads.get(Attribute::PrimitiveId) {
            self.primitive_id =
                define_input(self, self.u32[1], false, Some(spv::BuiltIn::PrimitiveId));
            if self.stage == Stage::Fragment {
                self.module.add_capability(spv::Capability::Geometry);
                self.module.decorate(self.primitive_id, spv::Decoration::Flat, &[]);
            }
        }
        if loads.get(Attribute::Layer) {
            self.module.add_capability(spv::Capability::Geometry);
            self.layer = define_input(self, self.u32[1], false, Some(spv::BuiltIn::Layer));
            self.module.decorate(self.layer, spv::Decoration::Flat, &[]);
        }
        let noperspective_as_smooth = self.stage == Stage::Fragment
            && self.runtime_info.scaled_noperspective_inputs
            && info.interpolation.contains(&Interpolation::NoPerspective);
        let quantized_frag_depth = self.stage == Stage::Fragment
            && info.stores_frag_depth
            && self.runtime_info.quantize_frag_depth_d24;
        if loads.any_component(Attribute::PositionX)
            || info.passthrough.any_component(Attribute::PositionX)
            || noperspective_as_smooth
            || quantized_frag_depth
        {
            let is_fragment = self.stage == Stage::Fragment;
            if !is_fragment && self.profile.has_broken_spirv_position_input {
                self.need_input_position_indirect = true;
                let input_position_struct = self.module.type_struct(&[self.f32[4]]);
                self.input_position = define_input(self, input_position_struct, true, None);
                self.module.member_decorate(
                    input_position_struct,
                    0,
                    spv::Decoration::BuiltIn,
                    &[spv::BuiltIn::Position as u32],
                );
                self.module.decorate(input_position_struct, spv::Decoration::Block, &[]);
            } else {
                let built_in =
                    if is_fragment { spv::BuiltIn::FragCoord } else { spv::BuiltIn::Position };
                self.input_position = define_input(self, self.f32[4], true, Some(built_in));
                if self.profile.support_geometry_shader_passthrough
                    && info.passthrough.any_component(Attribute::PositionX)
                {
                    self.module.decorate(self.input_position, spv::Decoration::PassthroughNV, &[]);
                }
            }
        }
        let define_draw_parameter = |ctx: &mut Self, builtin: spv::BuiltIn| -> Id {
            ctx.module.add_extension("SPV_KHR_shader_draw_parameters");
            ctx.module.add_capability(spv::Capability::DrawParameters);
            define_input(ctx, ctx.u32[1], true, Some(builtin))
        };
        if loads.get(Attribute::InstanceId) {
            if self.profile.support_vertex_instance_id {
                self.instance_id =
                    define_input(self, self.u32[1], true, Some(spv::BuiltIn::InstanceId));
                if loads.get(Attribute::BaseInstance) {
                    self.base_instance = define_draw_parameter(self, spv::BuiltIn::BaseInstance);
                }
            } else {
                self.instance_index =
                    define_input(self, self.u32[1], true, Some(spv::BuiltIn::InstanceIndex));
                self.base_instance = define_draw_parameter(self, spv::BuiltIn::BaseInstance);
            }
        } else if loads.get(Attribute::BaseInstance) {
            self.base_instance = define_draw_parameter(self, spv::BuiltIn::BaseInstance);
        }
        if loads.get(Attribute::VertexId) {
            if self.profile.support_vertex_instance_id {
                self.vertex_id =
                    define_input(self, self.u32[1], true, Some(spv::BuiltIn::VertexId));
                if loads.get(Attribute::BaseVertex) {
                    self.base_vertex = define_draw_parameter(self, spv::BuiltIn::BaseVertex);
                }
            } else {
                self.vertex_index =
                    define_input(self, self.u32[1], true, Some(spv::BuiltIn::VertexIndex));
                self.base_vertex = define_draw_parameter(self, spv::BuiltIn::BaseVertex);
            }
        } else if loads.get(Attribute::BaseVertex) {
            self.base_vertex = define_draw_parameter(self, spv::BuiltIn::BaseVertex);
        }
        if loads.get(Attribute::DrawID) {
            self.draw_index = define_draw_parameter(self, spv::BuiltIn::DrawIndex);
        }
        if loads.get(Attribute::FrontFace) {
            self.front_face = define_input(self, self.u1, true, Some(spv::BuiltIn::FrontFacing));
        }
        if loads.get(Attribute::PointSpriteS) || loads.get(Attribute::PointSpriteT) {
            self.point_coord =
                define_input(self, self.f32[2], true, Some(spv::BuiltIn::PointCoord));
        }
        if loads.get(Attribute::TessellationEvaluationPointU)
            || loads.get(Attribute::TessellationEvaluationPointV)
        {
            self.tess_coord = define_input(self, self.f32[3], false, Some(spv::BuiltIn::TessCoord));
        }
        for index in 0..NUM_GENERICS {
            let input_type = self.runtime_info.generic_input_types[index];
            if !self.runtime_info.previous_stage_stores.any_generic(index) {
                continue;
            }
            if !loads.any_generic(index) && !info.passthrough.any_generic(index) {
                continue;
            }
            if input_type == AttributeType::Disabled {
                continue;
            }
            let ty = get_attribute_type(self, input_type);
            let id = define_input(self, ty, true, None);
            self.module.decorate(id, spv::Decoration::Location, &[index as u32]);
            self.module.name(id, &format!("in_attr{index}"));
            self.input_generics[index] = get_attribute_info(self, input_type, id);

            if info.passthrough.any_generic(index)
                && self.profile.support_geometry_shader_passthrough
            {
                self.module.decorate(id, spv::Decoration::PassthroughNV, &[]);
            }
            if self.stage != Stage::Fragment {
                continue;
            }
            let is_integer =
                matches!(input_type, AttributeType::SignedInt | AttributeType::UnsignedInt);
            let is_per_prim = ((self.runtime_info.per_primitive_generics >> index) & 1) != 0;
            if is_per_prim && self.runtime_info.per_primitive_flat {
                self.module.decorate(id, spv::Decoration::Flat, &[]);
                continue;
            }
            if is_per_prim {
                self.module.add_extension("SPV_EXT_mesh_shader");
                self.module.add_capability(spv::Capability::MeshShadingEXT);
                self.module.decorate(id, spv::Decoration::PerPrimitiveEXT, &[]);
                if is_integer {
                    self.module.decorate(id, spv::Decoration::Flat, &[]);
                }
                continue;
            }
            if is_integer {
                self.module.decorate(id, spv::Decoration::Flat, &[]);
            } else {
                match info.interpolation[index] {
                    Interpolation::Smooth => {}
                    Interpolation::NoPerspective => {
                        if !self.runtime_info.scaled_noperspective_inputs {
                            self.module.decorate(id, spv::Decoration::NoPerspective, &[]);
                        } else {
                            self.noperspective_as_smooth_inputs[index] = true;
                        }
                    }
                    Interpolation::Flat => {
                        self.module.decorate(id, spv::Decoration::Flat, &[]);
                    }
                }
            }
        }
        if self.stage == Stage::TessellationEval {
            for (index, &used) in info.uses_patches.iter().enumerate() {
                if !used {
                    continue;
                }
                let id = define_input(self, self.f32[4], false, None);
                self.module.decorate(id, spv::Decoration::Patch, &[]);
                self.module.decorate(id, spv::Decoration::Location, &[index as u32]);
                self.patches[index] = id;
            }
        }
    }

    fn define_mesh(&mut self, program: &Program) {
        if !matches!(self.stage, Stage::Task | Stage::Mesh) {
            return;
        }
        let as_compute = self.runtime_info.mesh_as_compute;
        if !as_compute {
            self.module.add_extension("SPV_EXT_mesh_shader");
            self.module.add_capability(spv::Capability::MeshShadingEXT);
        }
        self.mesh_info = program.mesh.clone();
        self.mesh_threads = program.workgroup_size[0];
        let payload_class = if as_compute {
            spv::StorageClass::Workgroup
        } else {
            spv::StorageClass::TaskPayloadWorkgroupEXT
        };
        let payload_len = self.const_u32(self.mesh_info.payload_words.max(1));
        let payload_type = self.module.type_array(self.u32[1], payload_len);
        self.mesh_payload = define_variable(self, payload_type, None, payload_class, None);
        self.module.name(self.mesh_payload, "task_payload");
        self.mesh_payload_u32 = self.module.type_pointer(payload_class, self.u32[1]);
        if self.stage == Stage::Task {
            return;
        }

        let vertex_lines = self.mesh_info.vertex_lines.len() as u32;
        let primitive_lines = self.mesh_info.primitive_lines.len() as u32;
        self.mesh_primitive_base = self.mesh_info.max_vertices.div_ceil(32) * vertex_lines * 32;
        self.mesh_attribute_words = (self.mesh_primitive_base
            + self.mesh_info.max_primitives.div_ceil(32) * primitive_lines * 32)
            .max(1);
        self.mesh_map_bytes =
            4 + self.mesh_info.primitive_vertices() * self.mesh_info.max_primitives;
        self.mesh_shared_u32 = self.module.type_pointer(spv::StorageClass::Workgroup, self.u32[1]);

        let attr_len = self.const_u32(self.mesh_attribute_words);
        let attr_arr = self.module.type_array(self.u32[1], attr_len);
        self.mesh_attributes =
            define_variable(self, attr_arr, None, spv::StorageClass::Workgroup, None);
        self.module.name(self.mesh_attributes, "isbe_attributes");

        let map_len = self.const_u32(self.mesh_map_bytes);
        let map_arr = self.module.type_array(self.u32[1], map_len);
        self.mesh_map = define_variable(self, map_arr, None, spv::StorageClass::Workgroup, None);
        self.module.name(self.mesh_map, "isbe_map");

        self.mesh_primitive_count =
            define_variable(self, self.u32[1], None, spv::StorageClass::Workgroup, None);
        self.module.name(self.mesh_primitive_count, "isbe_primitive_count");

        if as_compute {
            return;
        }
        if self.profile.has_broken_mesh_user_sgprs {
            self.mesh_num_workgroups = define_variable(
                self,
                self.u32[3],
                Some(spv::BuiltIn::NumWorkgroups),
                spv::StorageClass::Input,
                None,
            );
        }

        let vertex_count = self.const_u32(self.mesh_info.max_vertices);
        let primitive_count = self.const_u32(self.mesh_info.max_primitives);
        let primitive_vertices = self.mesh_info.primitive_vertices();
        let idx_builtin = match primitive_vertices {
            1 => spv::BuiltIn::PrimitivePointIndicesEXT,
            2 => spv::BuiltIn::PrimitiveLineIndicesEXT,
            _ => spv::BuiltIn::PrimitiveTriangleIndicesEXT,
        };
        let idx_arr =
            self.module.type_array(self.u32[primitive_vertices as usize], primitive_count);
        self.mesh_primitive_indices =
            define_variable(self, idx_arr, Some(idx_builtin), spv::StorageClass::Output, None);
        let cull_struct = self.module.type_struct(&[self.u1]);
        self.module.decorate(cull_struct, spv::Decoration::Block, &[]);
        self.module.member_decorate(
            cull_struct,
            0,
            spv::Decoration::BuiltIn,
            &[spv::BuiltIn::CullPrimitiveEXT as u32],
        );
        self.module.member_decorate(cull_struct, 0, spv::Decoration::PerPrimitiveEXT, &[]);
        let cull_arr = self.module.type_array(cull_struct, primitive_count);
        self.mesh_cull_primitive =
            define_variable(self, cull_arr, None, spv::StorageClass::Output, None);
        self.module.decorate(self.mesh_cull_primitive, spv::Decoration::PerPrimitiveEXT, &[]);

        let mut generics = [[Id::INVALID; NUM_GENERICS]; 2];
        let mut primitive_layer = Id::INVALID;
        let mut primitive_viewport = Id::INVALID;
        let mut primitive_id_output = Id::INVALID;
        if primitive_vertices == 1 {
            let ps_arr = self.module.type_array(self.f32[1], vertex_count);
            self.mesh_point_size = define_variable(
                self,
                ps_arr,
                Some(spv::BuiltIn::PointSize),
                spv::StorageClass::Output,
                None,
            );
        }

        let vertex_lines_copy = self.mesh_info.vertex_lines.clone();
        let primitive_lines_copy = self.mesh_info.primitive_lines.clone();

        let mut make_target = |ctx: &mut Self, line: u32, per_primitive: bool| -> MeshLineTarget {
            let Some(attribute) = Attribute::try_from_u32(line) else {
                return MeshLineTarget::default();
            };
            if attribute.is_generic() {
                let index = attribute.generic_index() as usize;
                let slot = &mut generics[usize::from(per_primitive)][index];
                if !valid_id(*slot) {
                    let cnt = if per_primitive { primitive_count } else { vertex_count };
                    let arr = ctx.module.type_array(ctx.f32[4], cnt);
                    let var = define_variable(ctx, arr, None, spv::StorageClass::Output, None);
                    ctx.module.decorate(var, spv::Decoration::Location, &[index as u32]);
                    if per_primitive {
                        ctx.module.decorate(var, spv::Decoration::PerPrimitiveEXT, &[]);
                    }
                    *slot = var;
                }
                return MeshLineTarget {
                    variable: *slot,
                    element: attribute.generic_element(),
                    is_float: true,
                };
            }
            if per_primitive {
                let var_slot = match attribute {
                    Attribute::PrimitiveId => (&mut primitive_id_output, spv::BuiltIn::PrimitiveId),
                    Attribute::Layer => (&mut primitive_layer, spv::BuiltIn::Layer),
                    Attribute::ViewportIndex => {
                        (&mut primitive_viewport, spv::BuiltIn::ViewportIndex)
                    }
                    _ => return MeshLineTarget::default(),
                };
                if !valid_id(*var_slot.0) {
                    let arr = ctx.module.type_array(ctx.u32[1], primitive_count);
                    let var = define_variable(
                        ctx,
                        arr,
                        Some(var_slot.1),
                        spv::StorageClass::Output,
                        None,
                    );
                    ctx.module.decorate(var, spv::Decoration::PerPrimitiveEXT, &[]);
                    *var_slot.0 = var;
                }
                return MeshLineTarget {
                    variable: *var_slot.0,
                    element: u32::MAX,
                    is_float: false,
                };
            }
            match attribute {
                Attribute::PositionX
                | Attribute::PositionY
                | Attribute::PositionZ
                | Attribute::PositionW => {
                    if !valid_id(ctx.output_position) {
                        let arr = ctx.module.type_array(ctx.f32[4], vertex_count);
                        ctx.output_position = define_variable(
                            ctx,
                            arr,
                            Some(spv::BuiltIn::Position),
                            spv::StorageClass::Output,
                            None,
                        );
                    }
                    MeshLineTarget {
                        variable: ctx.output_position,
                        element: attribute.as_u32() - Attribute::PositionX.as_u32(),
                        is_float: true,
                    }
                }
                Attribute::PointSize => {
                    if !valid_id(ctx.mesh_point_size) {
                        let arr = ctx.module.type_array(ctx.f32[1], vertex_count);
                        ctx.mesh_point_size = define_variable(
                            ctx,
                            arr,
                            Some(spv::BuiltIn::PointSize),
                            spv::StorageClass::Output,
                            None,
                        );
                    }
                    MeshLineTarget {
                        variable: ctx.mesh_point_size,
                        element: u32::MAX,
                        is_float: true,
                    }
                }
                _ => MeshLineTarget::default(),
            }
        };

        for line in vertex_lines_copy {
            let t = make_target(self, line, false);
            self.mesh_vertex_targets.push(t);
        }
        for line in primitive_lines_copy {
            let t = make_target(self, line, true);
            self.mesh_primitive_targets.push(t);
        }
    }

    fn define_mesh_emulation_output(&mut self) {
        if !matches!(self.stage, Stage::Mesh | Stage::Task) || !self.runtime_info.mesh_as_compute {
            return;
        }
        self.module.add_extension("SPV_KHR_storage_buffer_storage_class");
        let mut struct_pointer = self.storage_types.u32.array;
        if !valid_id(struct_pointer) {
            let array_type = self.module.type_runtime_array(self.u32[1]);
            self.module.decorate(array_type, spv::Decoration::ArrayStride, &[4]);
            let struct_type = self.module.type_struct(&[array_type]);
            self.module.decorate(struct_type, spv::Decoration::Block, &[]);
            self.module.member_decorate(struct_type, 0, spv::Decoration::Offset, &[0]);
            struct_pointer =
                self.module.type_pointer(spv::StorageClass::StorageBuffer, struct_type);
        }
        let define = |ctx: &mut Self, binding: u32, name: &str| -> Id {
            let buffer = ctx.module.add_global_variable(
                struct_pointer,
                spv::StorageClass::StorageBuffer,
                None,
            );
            ctx.module.decorate(buffer, spv::Decoration::Binding, &[binding]);
            ctx.module.decorate(buffer, spv::Decoration::DescriptorSet, &[0]);
            ctx.module.name(buffer, name);
            if ctx.profile.supported_spirv >= 0x0001_0400 {
                ctx.interfaces.push(buffer);
            }
            buffer
        };
        self.mesh_output_u32 =
            self.module.type_pointer(spv::StorageClass::StorageBuffer, self.u32[1]);
        let has_task = self.runtime_info.mesh_task_payload_binding != u32::MAX;
        if has_task {
            self.mesh_task_payload_buffer = define(
                self,
                self.runtime_info.mesh_task_payload_binding,
                "mesh_emulation_task_payload",
            );
        }
        if self.stage == Stage::Task {
            return;
        }
        self.mesh_output_buffer =
            define(self, self.runtime_info.mesh_output_binding, "mesh_emulation_output");
        if has_task {
            self.mesh_task_offsets_buffer = define(
                self,
                self.runtime_info.mesh_task_offsets_binding,
                "mesh_emulation_task_offsets",
            );
            self.mesh_task_args_buffer =
                define(self, self.runtime_info.mesh_task_args_binding, "mesh_emulation_task_args");
            let priv_u32 = self.module.type_pointer(spv::StorageClass::Private, self.u32[1]);
            self.mesh_group_index =
                self.module.add_global_variable(priv_u32, spv::StorageClass::Private, None);
            self.module.name(self.mesh_group_index, "mesh_group_index");
            if self.profile.supported_spirv >= 0x0001_0400 {
                self.interfaces.push(self.mesh_group_index);
            }
            self.define_mesh_task_lookup();
        }
    }

    fn define_outputs(&mut self, program: &Program) {
        let info = &program.info;
        if matches!(self.stage, Stage::Task | Stage::Mesh) {
            return;
        }
        let invocations = Some(program.invocations);
        if self.runtime_info.convert_depth_mode
            || info.stores.any_component(Attribute::PositionX)
            || self.stage == Stage::VertexB
        {
            self.output_position =
                define_output(self, self.f32[4], invocations, Some(spv::BuiltIn::Position), None);
        }
        if info.stores.get(Attribute::PointSize)
            || self.runtime_info.fixed_state_point_size.is_some()
        {
            if self.stage == Stage::Fragment {
                throw_not_implemented("Storing PointSize in fragment stage");
            }
            self.output_point_size =
                define_output(self, self.f32[1], invocations, Some(spv::BuiltIn::PointSize), None);
        }
        if info.stores.clip_distances() {
            if self.stage == Stage::Fragment {
                throw_not_implemented("Storing ClipDistance in fragment stage");
            }
            if self.profile.max_user_clip_distances > 0 {
                let used = self.profile.max_user_clip_distances.min(8);
                let zeros = [self.f32_zero_value; 8];
                let used_c = self.const_u32(used);
                let ty = self.module.type_array(self.f32[1], used_c);
                let initializer = self.module.constant_composite(ty, &zeros[..used as usize]);
                self.clip_distances = define_output(
                    self,
                    ty,
                    invocations,
                    Some(spv::BuiltIn::ClipDistance),
                    Some(initializer),
                );
            }
        }
        if info.stores.get(Attribute::Layer)
            && (self.profile.support_viewport_index_layer_non_geometry
                || self.stage == Stage::Geometry)
        {
            if self.stage == Stage::Fragment {
                throw_not_implemented("Storing Layer in fragment stage");
            }
            self.layer =
                define_output(self, self.u32[1], invocations, Some(spv::BuiltIn::Layer), None);
        }
        if info.stores.get(Attribute::ViewportIndex)
            && (self.profile.support_viewport_index_layer_non_geometry
                || self.stage == Stage::Geometry)
        {
            if self.stage == Stage::Fragment {
                throw_not_implemented("Storing ViewportIndex in fragment stage");
            }
            self.viewport_index = define_output(
                self,
                self.u32[1],
                invocations,
                Some(spv::BuiltIn::ViewportIndex),
                None,
            );
        }
        if info.stores.get(Attribute::ViewportMask) && self.profile.support_viewport_mask {
            let c1 = self.const_u32(1);
            let arr = self.module.type_array(self.u32[1], c1);
            self.viewport_mask =
                define_output(self, arr, None, Some(spv::BuiltIn::ViewportMaskNV), None);
        }
        for index in 0..NUM_GENERICS {
            if info.stores.any_generic(index) {
                define_generic_output(self, index, invocations);
            }
        }
        match self.stage {
            Stage::TessellationControl => {
                if info.stores_tess_level_outer {
                    let c4 = self.const_u32(4);
                    let ty = self.module.type_array(self.f32[1], c4);
                    self.output_tess_level_outer =
                        define_output(self, ty, None, Some(spv::BuiltIn::TessLevelOuter), None);
                    self.module.decorate(self.output_tess_level_outer, spv::Decoration::Patch, &[]);
                }
                if info.stores_tess_level_inner {
                    let c2 = self.const_u32(2);
                    let ty = self.module.type_array(self.f32[1], c2);
                    self.output_tess_level_inner =
                        define_output(self, ty, None, Some(spv::BuiltIn::TessLevelInner), None);
                    self.module.decorate(self.output_tess_level_inner, spv::Decoration::Patch, &[]);
                }
                for (index, &used) in info.uses_patches.iter().enumerate() {
                    if !used {
                        continue;
                    }
                    let id = define_output(self, self.f32[4], None, None, None);
                    self.module.decorate(id, spv::Decoration::Patch, &[]);
                    self.module.decorate(id, spv::Decoration::Location, &[index as u32]);
                    self.patches[index] = id;
                }
            }
            Stage::Fragment => {
                for index in 0..8usize {
                    let need_dual_source = self.runtime_info.dual_source_blend && index <= 1;
                    if !need_dual_source
                        && !info.stores_frag_color[index]
                        && !self.profile.need_declared_frag_colors
                    {
                        continue;
                    }
                    let ty = get_attribute_type(self, self.runtime_info.color_output_types[index]);
                    self.frag_color[index] = define_output(self, ty, None, None, None);
                    if self.runtime_info.dual_source_blend && index <= 1 {
                        self.module.decorate(
                            self.frag_color[index],
                            spv::Decoration::Location,
                            &[0],
                        );
                        self.module.decorate(
                            self.frag_color[index],
                            spv::Decoration::Index,
                            &[index as u32],
                        );
                        let name = if index == 0 { "frag_color0" } else { "frag_color0_secondary" };
                        self.module.name(self.frag_color[index], name);
                    } else {
                        self.module.decorate(
                            self.frag_color[index],
                            spv::Decoration::Location,
                            &[index as u32],
                        );
                        self.module.name(self.frag_color[index], &format!("frag_color{index}"));
                    }
                }
                if info.stores_frag_depth {
                    self.frag_depth = define_output(self, self.f32[1], None, None, None);
                    self.module.decorate(
                        self.frag_depth,
                        spv::Decoration::BuiltIn,
                        &[spv::BuiltIn::FragDepth as u32],
                    );
                }
                if info.stores_sample_mask {
                    let c1 = self.const_u32(1);
                    let array_type = self.module.type_array(self.u32[1], c1);
                    self.sample_mask = define_output(self, array_type, None, None, None);
                    self.module.decorate(
                        self.sample_mask,
                        spv::Decoration::BuiltIn,
                        &[spv::BuiltIn::SampleMask as u32],
                    );
                }
            }
            _ => {}
        }
    }
}
