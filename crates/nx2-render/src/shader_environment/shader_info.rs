//! The types (upstream reference)'s shader recompiler that the pipelines read: `shader_recompiler/shader_info.h`, `varying_state.h`,
//! `storage_write_extent.h`, `runtime_info.h`, `profile.h`, `host_translate_info.h`, `stage.h`, `backend/bindings.h`, the
//! constants of `backend/spirv/emit_spirv.h`, and `video_core/shader_handle_program.h`.
//!
//! The recompiler itself is `crates/nx2-shader-recompiler`; `super::translate` bridges these types to it.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use std::collections::BTreeMap;

pub type GPUVAddr = u64;

/// `Shader::Stage`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum Stage {
    #[default]
    VertexB,
    TessellationControl,
    TessellationEval,
    Geometry,
    Fragment,

    Compute,

    VertexA,

    /// Switch 2 (NVN) task and mesh programs, bound in the vertex and tessellation slots while
    /// SET_MESH_CONTROL is enabled.
    Task,
    Mesh,
}
pub const MAX_STAGE_TYPES: u32 = 6;

impl Stage {
    #[must_use]
    pub fn from_u32(value: u32) -> Option<Self> {
        Some(match value {
            0 => Self::VertexB,
            1 => Self::TessellationControl,
            2 => Self::TessellationEval,
            3 => Self::Geometry,
            4 => Self::Fragment,
            5 => Self::Compute,
            6 => Self::VertexA,
            7 => Self::Task,
            8 => Self::Mesh,
            _ => return None,
        })
    }
}

#[must_use]
pub fn stage_from_index(index: usize) -> Stage {
    Stage::from_u32(index as u32).expect("StageFromIndex")
}

/// `Shader::IR::Attribute`: the word index of an attribute in the attribute memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Attribute(pub u64);

#[allow(non_upper_case_globals)]
impl Attribute {
    pub const PrimitiveId: Self = Self(24);
    pub const Layer: Self = Self(25);
    pub const ViewportIndex: Self = Self(26);
    pub const PointSize: Self = Self(27);
    pub const PositionX: Self = Self(28);
    pub const PositionY: Self = Self(29);
    pub const PositionZ: Self = Self(30);
    pub const PositionW: Self = Self(31);
    pub const Generic0X: Self = Self(32);
    pub const Generic31W: Self = Self(159);
    pub const ColorFrontDiffuseR: Self = Self(160);
    pub const ColorFrontSpecularR: Self = Self(164);
    pub const ColorBackDiffuseR: Self = Self(168);
    pub const ColorBackSpecularR: Self = Self(172);
    pub const ColorBackSpecularA: Self = Self(175);
    pub const ClipDistance0: Self = Self(176);
    pub const ClipDistance4: Self = Self(180);
    pub const PointSpriteS: Self = Self(184);
    pub const PointSpriteT: Self = Self(185);
    pub const FogCoordinate: Self = Self(186);
    pub const TessellationEvaluationPointU: Self = Self(188);
    pub const TessellationEvaluationPointV: Self = Self(189);
    pub const InstanceId: Self = Self(190);
    pub const VertexId: Self = Self(191);
    pub const FixedFncTexture0S: Self = Self(192);
    pub const FixedFncTexture9Q: Self = Self(231);
    pub const ViewportMask: Self = Self(232);
    pub const FrontFace: Self = Self(255);
    /// Implementation attributes
    pub const BaseInstance: Self = Self(256);
    pub const BaseVertex: Self = Self(257);
    pub const DrawID: Self = Self(258);

    /// `operator+`
    #[must_use]
    pub const fn plus(self, value: usize) -> Self {
        Self(self.0 + value as u64)
    }

    #[must_use]
    pub fn is_generic(self) -> bool {
        self >= Self::Generic0X && self <= Self::Generic31W
    }
}

/// `Shader::VaryingState`
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VaryingState {
    pub mask: [u64; 8],
}

impl VaryingState {
    pub fn set(&mut self, attribute: Attribute, state: bool) {
        let (word, bit) = (attribute.0 as usize / 64, attribute.0 % 64);
        self.mask[word] = self.mask[word] & !(1 << bit) | u64::from(state) << bit;
    }

    /// `operator[]`
    #[must_use]
    pub fn get(&self, attribute: Attribute) -> bool {
        self.mask[attribute.0 as usize / 64] >> (attribute.0 % 64) & 1 != 0
    }

    #[must_use]
    pub fn any_component(&self, base: Attribute) -> bool {
        (0..4).any(|component| self.get(base.plus(component)))
    }

    #[must_use]
    pub fn all_components(&self, base: Attribute) -> bool {
        (0..4).all(|component| self.get(base.plus(component)))
    }

    #[must_use]
    pub fn is_uniform(&self, base: Attribute) -> bool {
        self.any_component(base) == self.all_components(base)
    }

    #[must_use]
    pub fn generic_component(&self, index: usize, component: usize) -> bool {
        self.get(Attribute::Generic0X.plus(index * 4 + component))
    }

    #[must_use]
    pub fn generic(&self, index: usize) -> bool {
        (0..4).any(|component| self.generic_component(index, component))
    }

    #[must_use]
    pub fn clip_distances(&self) -> bool {
        self.any_component(Attribute::ClipDistance0) || self.any_component(Attribute::ClipDistance4)
    }

    #[must_use]
    pub fn legacy(&self) -> bool {
        self.any_component(Attribute::ColorFrontDiffuseR)
            || self.any_component(Attribute::ColorFrontSpecularR)
            || self.any_component(Attribute::ColorBackDiffuseR)
            || self.any_component(Attribute::ColorBackSpecularR)
            || self.fixed_function_texture()
            || self.get(Attribute::FogCoordinate)
    }

    #[must_use]
    pub fn fixed_function_texture(&self) -> bool {
        (0..10).any(|index| self.any_component(Attribute::FixedFncTexture0S.plus(index * 4)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ReplaceConstant {
    BaseInstance,
    BaseVertex,
    DrawID,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum TextureType {
    #[default]
    Color1D,
    ColorArray1D,
    Color2D,
    ColorArray2D,
    Color3D,
    ColorCube,
    ColorArrayCube,
    Buffer,
    Color2DRect,
}
pub const NUM_TEXTURE_TYPES: u32 = 9;

impl TextureType {
    #[must_use]
    pub fn from_u32(value: u32) -> Option<Self> {
        Some(match value {
            0 => Self::Color1D,
            1 => Self::ColorArray1D,
            2 => Self::Color2D,
            3 => Self::ColorArray2D,
            4 => Self::Color3D,
            5 => Self::ColorCube,
            6 => Self::ColorArrayCube,
            7 => Self::Buffer,
            8 => Self::Color2DRect,
            _ => return None,
        })
    }
}

/// `Shader::TexturePixelFormat`: the numbers are those of `PixelFormat` in `surface.h`, which the environment casts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct TexturePixelFormat(pub u32);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum ImageFormat {
    #[default]
    Typeless,
    R8_UINT,
    R8_SINT,
    R16_UINT,
    R16_SINT,
    R32_UINT,
    R32G32_UINT,
    R32G32B32A32_UINT,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Interpolation {
    #[default]
    Smooth,
    Flat,
    NoPerspective,
}

/// How far a program's stores and atomics to one storage buffer can reach, in bytes past the
/// pointer it reads from its constant buffer. Every store ends at or below
///
///   const_end + sum(local_stride[i] * local_id[i]) + sum(group_stride[i] * group_id[i])
///
/// for every invocation. The bound only holds while guard_* (in the same form) stays below 2^16.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StorageWriteExtent {
    /// False: the reach is not known (or the buffer is never written); take the whole binding.
    pub bounded: bool,
    /// Whether the bound needs the guard below.
    pub guarded: bool,
    pub const_end: u32,
    pub local_stride: [u32; 3],
    pub group_stride: [u32; 3],
    pub guard_const: u32,
    pub guard_local_stride: [u32; 3],
    pub guard_group_stride: [u32; 3],
}

/// Bytes a dispatch's stores can reach past the pointer, or `None` when unknown. grid is `None`
/// for an indirect dispatch, whose group count is read by the GPU.
#[must_use]
pub fn resolve_storage_write_extent(
    extent: &StorageWriteExtent,
    block: &[u32; 3],
    grid: Option<&[u32; 3]>,
) -> Option<u64> {
    if !extent.bounded {
        return None;
    }
    let evaluate = |constant: u64, local: &[u32; 3], group: &[u32; 3]| -> Option<u64> {
        // Anything past 2^62 bytes is as good as unknown, and stops the sum from overflowing.
        const LIMIT: u64 = 1 << 62;
        let mut total = constant;
        for i in 0..3 {
            if block[i] == 0 {
                return None;
            }
            let local_max = u64::from(block[i]) - 1;
            if local[i] != 0 && local_max != 0 {
                if local_max > LIMIT / u64::from(local[i]) {
                    return None;
                }
                total += u64::from(local[i]) * local_max;
            }
            if group[i] == 0 {
                continue;
            }
            let count = grid.map_or(0, |grid| grid[i]);
            if count == 0 {
                return None;
            }
            let group_max = u64::from(count) - 1;
            if group_max != 0 {
                if group_max > LIMIT / u64::from(group[i]) {
                    return None;
                }
                total += u64::from(group[i]) * group_max;
            }
            if total > LIMIT {
                return None;
            }
        }
        Some(total)
    };
    if extent.guarded {
        let guard = evaluate(
            u64::from(extent.guard_const),
            &extent.guard_local_stride,
            &extent.guard_group_stride,
        )?;
        if guard >= 0x10000 {
            return None;
        }
    }
    evaluate(u64::from(extent.const_end), &extent.local_stride, &extent.group_stride)
}

/// Widens an extent to also cover another (both bounds hold for each component's maximum).
pub fn merge_storage_write_extent(base: &mut StorageWriteExtent, other: &StorageWriteExtent) {
    if !base.bounded || !other.bounded {
        *base = StorageWriteExtent::default();
        return;
    }
    fn max3(lhs: &mut [u32; 3], rhs: &[u32; 3]) {
        for i in 0..3 {
            lhs[i] = lhs[i].max(rhs[i]);
        }
    }
    base.const_end = base.const_end.max(other.const_end);
    max3(&mut base.local_stride, &other.local_stride);
    max3(&mut base.group_stride, &other.group_stride);
    if other.guarded {
        if base.guarded {
            base.guard_const = base.guard_const.max(other.guard_const);
            max3(&mut base.guard_local_stride, &other.guard_local_stride);
            max3(&mut base.guard_group_stride, &other.guard_group_stride);
        } else {
            base.guarded = true;
            base.guard_const = other.guard_const;
            base.guard_local_stride = other.guard_local_stride;
            base.guard_group_stride = other.guard_group_stride;
        }
    }
}

/// What the templates over a descriptor list read of each descriptor. A field that a kind of descriptor lacks in C++ has the
/// value that its `if constexpr (requires ...)` branch would leave out.
pub trait Descriptor {
    fn count(&self) -> u32;
    fn cbuf_index(&self) -> u32;
    fn cbuf_offset(&self) -> u32;
    fn size_shift(&self) -> Option<u32> {
        None
    }
    fn handle_program(&self) -> u32 {
        !0
    }
    fn shift_left(&self) -> u32 {
        0
    }
    /// `(secondary_cbuf_index, secondary_cbuf_offset, secondary_shift_left)` when `has_secondary`
    fn secondary(&self) -> Option<(u32, u32, u32)> {
        None
    }
    fn handle_is_pointer_word(&self) -> bool {
        false
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ConstantBufferDescriptor {
    pub index: u32,
    pub count: u32,
}

impl Descriptor for ConstantBufferDescriptor {
    fn count(&self) -> u32 {
        self.count
    }
    fn cbuf_index(&self) -> u32 {
        self.index
    }
    fn cbuf_offset(&self) -> u32 {
        0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StorageBufferDescriptor {
    pub cbuf_index: u32,
    pub cbuf_offset: u32,
    pub count: u32,
    pub is_written: bool,
    /// When set, the buffer pointer is read from memory at this offset from the constant buffer
    /// pointer, which is bound as its own descriptor.
    pub indirect_offset: u32,
    /// How far the program's stores reach past the pointer (unbounded unless proven)
    pub write_extent: StorageWriteExtent,
    /// When set, the constant buffer holds an Ampere bindless cbuf descriptor (`cx[URn][offset]`):
    /// bits 0..44 = (gpu_va >> 4), bits 45..62 = (size >> 4).
    pub is_bindless_cbuf: bool,
}

impl Default for StorageBufferDescriptor {
    fn default() -> Self {
        Self {
            cbuf_index: 0,
            cbuf_offset: 0,
            count: 0,
            is_written: false,
            indirect_offset: !0,
            write_extent: StorageWriteExtent::default(),
            is_bindless_cbuf: false,
        }
    }
}

impl Descriptor for StorageBufferDescriptor {
    fn count(&self) -> u32 {
        self.count
    }
    fn cbuf_index(&self) -> u32 {
        self.cbuf_index
    }
    fn cbuf_offset(&self) -> u32 {
        self.cbuf_offset
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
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
    /// Index in Info::handle_programs when the handle is computed at draw time (read from a
    /// storage buffer), ~0 when it is the constant buffer word.
    pub handle_program: u32,
}
pub type TextureBufferDescriptors = Vec<TextureBufferDescriptor>;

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
            handle_program: !0,
        }
    }
}

impl Descriptor for TextureBufferDescriptor {
    fn count(&self) -> u32 {
        self.count
    }
    fn cbuf_index(&self) -> u32 {
        self.cbuf_index
    }
    fn cbuf_offset(&self) -> u32 {
        self.cbuf_offset
    }
    fn size_shift(&self) -> Option<u32> {
        Some(self.size_shift)
    }
    fn handle_program(&self) -> u32 {
        self.handle_program
    }
    fn shift_left(&self) -> u32 {
        self.shift_left
    }
    fn secondary(&self) -> Option<(u32, u32, u32)> {
        self.has_secondary.then_some((
            self.secondary_cbuf_index,
            self.secondary_cbuf_offset,
            self.secondary_shift_left,
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ImageBufferDescriptor {
    pub format: ImageFormat,
    pub is_written: bool,
    pub is_read: bool,
    pub is_integer: bool,
    pub cbuf_index: u32,
    pub cbuf_offset: u32,
    pub count: u32,
    pub size_shift: u32,
    /// As for TextureBufferDescriptor
    pub handle_program: u32,
}
pub type ImageBufferDescriptors = Vec<ImageBufferDescriptor>;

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
            handle_program: !0,
        }
    }
}

impl Descriptor for ImageBufferDescriptor {
    fn count(&self) -> u32 {
        self.count
    }
    fn cbuf_index(&self) -> u32 {
        self.cbuf_index
    }
    fn cbuf_offset(&self) -> u32 {
        self.cbuf_offset
    }
    fn size_shift(&self) -> Option<u32> {
        Some(self.size_shift)
    }
    fn handle_program(&self) -> u32 {
        self.handle_program
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TextureDescriptor {
    pub type_: TextureType,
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
    /// Index in Info::handle_programs when the handle is computed at draw time (read from a
    /// storage buffer), ~0 when it is the constant buffer word above. With a count above 1 the
    /// program computes the handle of each element (HandleOp::Index): a handle the shader reads
    /// from a table at an index only each invocation knows, the shader indexing the array.
    pub handle_program: u32,
    /// Whether the shader indexes the descriptor: an array, whose count the descriptor limits set
    /// (LimitSampledTextureArrays). It stays one when they cut it to a single element.
    pub is_descriptor_array: bool,
    /// Whether the constant buffer word above reaches the handle only as the address of a load:
    /// a pointer, never a texture handle, which binds no texture (see handle_is_storage_pointer)
    pub handle_is_pointer_word: bool,
}
pub type TextureDescriptors = Vec<TextureDescriptor>;

impl Default for TextureDescriptor {
    fn default() -> Self {
        Self {
            type_: TextureType::default(),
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
            handle_program: !0,
            is_descriptor_array: false,
            handle_is_pointer_word: false,
        }
    }
}

impl Descriptor for TextureDescriptor {
    fn count(&self) -> u32 {
        self.count
    }
    fn cbuf_index(&self) -> u32 {
        self.cbuf_index
    }
    fn cbuf_offset(&self) -> u32 {
        self.cbuf_offset
    }
    fn size_shift(&self) -> Option<u32> {
        Some(self.size_shift)
    }
    fn handle_program(&self) -> u32 {
        self.handle_program
    }
    fn shift_left(&self) -> u32 {
        self.shift_left
    }
    fn secondary(&self) -> Option<(u32, u32, u32)> {
        self.has_secondary.then_some((
            self.secondary_cbuf_index,
            self.secondary_cbuf_offset,
            self.secondary_shift_left,
        ))
    }
    fn handle_is_pointer_word(&self) -> bool {
        self.handle_is_pointer_word
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ImageDescriptor {
    pub type_: TextureType,
    pub format: ImageFormat,
    pub is_written: bool,
    pub is_read: bool,
    pub is_integer: bool,
    pub cbuf_index: u32,
    pub cbuf_offset: u32,
    pub count: u32,
    pub size_shift: u32,
    pub is_byte_addressed: bool,
    /// As for TextureBufferDescriptor
    pub handle_program: u32,
    /// Format a typeless read declares, and its storage view takes, on hosts without formatless
    /// storage image reads (see TypelessReadFormat)
    pub read_format: Option<TexturePixelFormat>,
}
pub type ImageDescriptors = Vec<ImageDescriptor>;

impl Default for ImageDescriptor {
    fn default() -> Self {
        Self {
            type_: TextureType::default(),
            format: ImageFormat::Typeless,
            is_written: false,
            is_read: false,
            is_integer: false,
            cbuf_index: 0,
            cbuf_offset: 0,
            count: 0,
            size_shift: 0,
            is_byte_addressed: false,
            handle_program: !0,
            read_format: None,
        }
    }
}

impl Descriptor for ImageDescriptor {
    fn count(&self) -> u32 {
        self.count
    }
    fn cbuf_index(&self) -> u32 {
        self.cbuf_index
    }
    fn cbuf_offset(&self) -> u32 {
        self.cbuf_offset
    }
    fn size_shift(&self) -> Option<u32> {
        Some(self.size_shift)
    }
    fn handle_program(&self) -> u32 {
        self.handle_program
    }
}

/// Switch 2 (NVN) task and mesh programs: the sizes their mesh registers set and, for mesh
/// programs, the attribute (Attribute index) held by each 128-byte line of a 32-element group
/// in the emulated stage buffer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MeshInfo {
    /// Task output region / mesh input region, in 32-bit words
    pub payload_words: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// SET_MESH_SHADER_A output topology (0 = points, 1 = lines, 4 = triangles)
    pub topology: u32,
    pub vertex_lines: Vec<u32>,
    pub primitive_lines: Vec<u32>,
}

impl MeshInfo {
    /// Vertex indices per primitive, which is also its byte count in the map region.
    #[must_use]
    pub fn primitive_vertices(&self) -> u32 {
        match self.topology {
            0 => 1,
            1 => 2,
            _ => 3,
        }
    }
}

/// `Shader::Info`. The fields that only the recompiler reads between its own passes are not here; `super::translate` names
/// those that the pipelines read and nx2-shader does not give.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Info {
    /// Switch 2 task program (Stage::Task)
    pub is_task: bool,
    /// Switch 2 mesh program (Stage::Mesh)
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
    /// The stores mask right after the header's output map replaced it, before direct stores are
    /// added back: what an indexed attribute store may write.
    pub indexed_stores: VaryingState,
    pub passthrough: VaryingState,

    pub legacy_stores_mapping: BTreeMap<Attribute, Attribute>,

    pub loads_indexed_attributes: bool,

    pub stores_frag_color: [bool; 8],
    /// Components (bit 0 = R ... bit 3 = A) of each render target the fragment shader writes
    pub frag_color_components: [u8; 8],
    pub stores_sample_mask: bool,
    pub stores_frag_depth: bool,

    pub stores_tess_level_outer: bool,
    pub stores_tess_level_inner: bool,

    pub stores_indexed_attributes: bool,
    /// The vertex shader stores one value to position z and w, putting every vertex on viewport
    /// 0's far plane (z / w = 1), the usual way to draw a sky
    pub position_on_far_plane: bool,

    pub stores_global_memory: bool,
    pub uses_local_memory: bool,

    pub uses_derivatives: bool,
    pub uses_subgroup_vote: bool,
    /// Set when a barrier in divergent control flow lost its execution barrier, see
    /// ConditionalBarrierPass.
    pub demoted_conditional_barrier: bool,
    /// Set when WarpSharedOrderPass ordered a shared load after stores with no barrier between: the
    /// program relies on its guest warp running in step.
    pub orders_warp_shared_memory: bool,
    /// Set when ConditionalBarrierPass made barriers wait only while the workgroup's branches agree
    pub uses_barrier_vote: bool,
    pub uses_subgroup_mask: bool,
    pub uses_fswzadd: bool,
    pub uses_global_memory: bool,
    pub requires_coherent_global_memory: bool,
    pub requires_coherent_image_memory: bool,
    /// A texture descriptor's handle word is a pointer the program doesn't bind as a storage
    /// buffer: the capture saw that pointer null or unmapped, and a capture with it mapped
    /// translates differently (a handle table instead of the word)
    pub binds_unmapped_pointer_word: bool,
    /// Set by the SPIR-V backend when HMMA runs on cooperative matrices, which need full subgroups
    pub uses_cooperative_matrix: bool,
    /// Native global accesses whose pointer is chosen at run time: every storage buffer descriptor
    /// is a candidate and its bound length (not an NVN size word) limits the range.
    pub native_global_bounds: bool,
    pub uses_rescaling_uniform: bool,
    pub uses_cbuf_indirect: bool,
    pub uses_render_area: bool,

    pub constant_buffer_mask: u32,
    pub constant_buffer_used_sizes: [u32; Info::MAX_CBUFS],
    pub nvn_buffer_base: u32,
    pub nvn_buffer_used: u16,

    pub requires_layer_emulation: bool,
    pub emulated_layer: Attribute,

    pub used_clip_distances: u32,

    pub constant_buffer_descriptors: Vec<ConstantBufferDescriptor>,
    pub storage_buffers_descriptors: Vec<StorageBufferDescriptor>,
    pub texture_buffer_descriptors: TextureBufferDescriptors,
    pub image_buffer_descriptors: ImageBufferDescriptors,
    pub texture_descriptors: TextureDescriptors,
    /// Texture handles the shader reads from storage buffers, as programs over constant buffer
    /// and storage buffer words (see evaluate_handle_program), evaluated for each draw.
    pub handle_programs: Vec<Vec<u32>>,
    pub image_descriptors: ImageDescriptors,
}

impl Info {
    pub const MAX_INDIRECT_CBUFS: usize = 14;
    pub const MAX_CBUFS: usize = 18;
    /// Native (Switch 2) programs take their storage buffers from raw pointers, as many as they
    /// read: complex foliage/instance culling pipelines can bind more than 32 storage buffers.
    pub const MAX_SSBOS: usize = 64;
}

#[must_use]
pub fn num_descriptors<D: Descriptor>(descriptors: &[D]) -> u32 {
    descriptors.iter().map(Descriptor::count).sum()
}

/// Vulkan graphics programs (Profile::separate_texture_arrays) keep sampled texture arrays of
/// this size in descriptor set 1, numbered from 0 in program order across the stages, apart from
/// every other binding in set 0. A large array is usually a title's whole texture table, the same
/// for many draws: its set is written once and bound again instead of being written into every
/// draw's set.
pub const SEPARATE_TEXTURE_ARRAY_MIN: u32 = 64;
pub const SEPARATE_TEXTURE_ARRAY_MAX: u32 = 4096;

#[must_use]
pub fn is_separate_texture_array(desc: &TextureDescriptor) -> bool {
    desc.count >= SEPARATE_TEXTURE_ARRAY_MIN && desc.count <= SEPARATE_TEXTURE_ARRAY_MAX
}

/// Texture elements a program keeps in set 1 (zero when it keeps none there).
#[must_use]
pub fn num_separate_texture_elements(info: &Info) -> u32 {
    let separate = info.texture_descriptors.iter().filter(|desc| is_separate_texture_array(desc));
    separate.map(|desc| desc.count).sum()
}

/// Operations of a handle program, a stack machine over 32-bit words. Operands follow the
/// operation code in the program; values are popped right operand first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum HandleOp {
    /// value
    Immediate,
    /// index, offset: the constant buffer word
    Cbuf,
    /// index: the word at the popped byte offset
    CbufDynamic,
    /// binding: the storage buffer word at the popped byte offset
    Storage,
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,
    Neg,
    Not,
    UMin,
    UMax,
    SMin,
    SMax,
    SLt,
    SLe,
    SGt,
    SGe,
    ULt,
    ULe,
    UGt,
    UGe,
    Eq,
    Ne,
    LAnd,
    LOr,
    LXor,
    LNot,
    /// condition, true value, false value
    Select,
    /// slot: keeps the top value in the slot (shared subexpressions)
    Tee,
    /// slot: the value kept there
    Load,
    /// the element of the descriptor array being computed (see TextureDescriptor)
    Index,
}

impl HandleOp {
    const ALL: [Self; 37] = [
        Self::Immediate,
        Self::Cbuf,
        Self::CbufDynamic,
        Self::Storage,
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::And,
        Self::Or,
        Self::Xor,
        Self::Shl,
        Self::Shr,
        Self::Sar,
        Self::Neg,
        Self::Not,
        Self::UMin,
        Self::UMax,
        Self::SMin,
        Self::SMax,
        Self::SLt,
        Self::SLe,
        Self::SGt,
        Self::SGe,
        Self::ULt,
        Self::ULe,
        Self::UGt,
        Self::UGe,
        Self::Eq,
        Self::Ne,
        Self::LAnd,
        Self::LOr,
        Self::LXor,
        Self::LNot,
        Self::Select,
        Self::Tee,
        Self::Load,
        Self::Index,
    ];

    #[must_use]
    pub fn from_u32(value: u32) -> Option<Self> {
        Self::ALL.get(value as usize).copied()
    }
}

/// Runs a handle program; read_cbuf(index, offset) and read_storage(binding, offset) return the
/// words it reads, and element is the descriptor array element computed (HandleOp::Index).
/// Returns nothing for a malformed program.
pub fn evaluate_handle_program(
    code: &[u32],
    mut read_cbuf: impl FnMut(u32, u32) -> u32,
    mut read_storage: impl FnMut(u32, u32) -> u32,
    element: u32,
) -> Option<u32> {
    struct Stack {
        words: [std::mem::MaybeUninit<u32>; 64],
        size: usize,
    }
    impl Stack {
        #[inline(always)]
        fn pop(&mut self) -> u32 {
            if self.size > 0 {
                self.size -= 1;
                // SAFETY: `words[..self.size]` was initialized by `push`.
                unsafe { self.words[self.size].assume_init() }
            } else {
                0
            }
        }
        #[inline(always)]
        fn push(&mut self, value: u32) {
            if self.size < self.words.len() {
                self.words[self.size].write(value);
                self.size += 1;
            }
        }
    }
    let mut stack = Stack { words: [const { std::mem::MaybeUninit::uninit() }; 64], size: 0 };
    let mut slots = [const { std::mem::MaybeUninit::<u32>::uninit() }; 256];
    let mut written_slots = [0u64; 4];
    let mut pc = 0;
    while pc < code.len() {
        let op = HandleOp::from_u32(code[pc]);
        pc += 1;
        let mut operand = || {
            if pc < code.len() {
                pc += 1;
                code[pc - 1]
            } else {
                0
            }
        };
        match op {
            Some(HandleOp::Immediate) => {
                let value = operand();
                stack.push(value);
                continue;
            }
            Some(HandleOp::Cbuf) => {
                let index = operand();
                let offset = operand();
                stack.push(read_cbuf(index, offset));
                continue;
            }
            Some(HandleOp::CbufDynamic) => {
                let index = operand();
                let offset = stack.pop();
                stack.push(read_cbuf(index, offset));
                continue;
            }
            Some(HandleOp::Storage) => {
                let binding = operand();
                let offset = stack.pop();
                stack.push(read_storage(binding, offset));
                continue;
            }
            Some(op @ (HandleOp::Neg | HandleOp::Not | HandleOp::LNot)) => {
                let a = stack.pop();
                stack.push(match op {
                    HandleOp::Neg => 0u32.wrapping_sub(a),
                    HandleOp::Not => !a,
                    _ => u32::from(a == 0),
                });
                continue;
            }
            Some(HandleOp::Tee) => {
                let slot = operand() as usize;
                if slot < slots.len() && stack.size > 0 {
                    // SAFETY: `stack.size > 0`, so `words[stack.size - 1]` was initialized.
                    let top = unsafe { stack.words[stack.size - 1].assume_init() };
                    slots[slot].write(top);
                    written_slots[slot >> 6] |= 1 << (slot & 63);
                }
                continue;
            }
            Some(HandleOp::Load) => {
                let slot = operand() as usize;
                let has = slot < slots.len() && written_slots[slot >> 6] >> (slot & 63) & 1 != 0;
                // SAFETY: `has` is true only after `Tee` initialized `slots[slot]`.
                stack.push(if has { unsafe { slots[slot].assume_init() } } else { 0 });
                continue;
            }
            Some(HandleOp::Index) => {
                stack.push(element);
                continue;
            }
            Some(HandleOp::Select) => {
                let false_value = stack.pop();
                let true_value = stack.pop();
                let condition = stack.pop();
                stack.push(if condition != 0 { true_value } else { false_value });
                continue;
            }
            _ => {}
        }
        let b = stack.pop();
        let a = stack.pop();
        let (sa, sb) = (a as i32, b as i32);
        stack.push(match op {
            Some(HandleOp::Add) => a.wrapping_add(b),
            Some(HandleOp::Sub) => a.wrapping_sub(b),
            Some(HandleOp::Mul) => a.wrapping_mul(b),
            Some(HandleOp::And) => a & b,
            Some(HandleOp::Or) => a | b,
            Some(HandleOp::Xor) => a ^ b,
            Some(HandleOp::Shl) => a.checked_shl(b).unwrap_or(0),
            Some(HandleOp::Shr) => a.checked_shr(b).unwrap_or(0),
            Some(HandleOp::Sar) => (sa >> b.min(31)) as u32,
            Some(HandleOp::UMin) => a.min(b),
            Some(HandleOp::UMax) => a.max(b),
            Some(HandleOp::SMin) => sa.min(sb) as u32,
            Some(HandleOp::SMax) => sa.max(sb) as u32,
            Some(HandleOp::SLt) => u32::from(sa < sb),
            Some(HandleOp::SLe) => u32::from(sa <= sb),
            Some(HandleOp::SGt) => u32::from(sa > sb),
            Some(HandleOp::SGe) => u32::from(sa >= sb),
            Some(HandleOp::ULt) => u32::from(a < b),
            Some(HandleOp::ULe) => u32::from(a <= b),
            Some(HandleOp::UGt) => u32::from(a > b),
            Some(HandleOp::UGe) => u32::from(a >= b),
            Some(HandleOp::Eq) => u32::from(a == b),
            Some(HandleOp::Ne) => u32::from(a != b),
            Some(HandleOp::LAnd) => u32::from(a != 0 && b != 0),
            Some(HandleOp::LOr) => u32::from(a != 0 || b != 0),
            Some(HandleOp::LXor) => u32::from((a != 0) != (b != 0)),
            _ => return None,
        });
    }
    // SAFETY: `stack.size == 1` guarantees `words[0]` was initialized by `push`.
    (stack.size == 1).then(|| unsafe { stack.words[0].assume_init() })
}

/// Visits every constant-buffer access of a handle program: calls `on_cbuf(index, begin, end)`
/// with `[offset, offset + 4)` for static Cbuf ops and `[0, ~0U)` for CbufDynamic ops.
pub fn for_each_handle_program_cbuf(code: &[u32], mut on_cbuf: impl FnMut(u32, u32, u32)) {
    let mut pc = 0;
    while pc < code.len() {
        let op = HandleOp::from_u32(code[pc]);
        pc += 1;
        match op {
            Some(HandleOp::Immediate | HandleOp::Storage | HandleOp::Tee | HandleOp::Load) => {
                pc += 1;
            }
            Some(HandleOp::Cbuf) => {
                if pc + 1 < code.len() {
                    on_cbuf(code[pc], code[pc + 1], code[pc + 1].wrapping_add(4));
                }
                pc += 2;
            }
            Some(HandleOp::CbufDynamic) => {
                if pc < code.len() {
                    on_cbuf(code[pc], 0, !0);
                }
                pc += 1;
            }
            _ => {}
        }
    }
}

/// Visits every storage-buffer binding read by a handle program (`HandleOp::Storage`).
pub fn for_each_handle_program_storage(code: &[u32], mut on_storage: impl FnMut(u32)) {
    let mut pc = 0;
    while pc < code.len() {
        let op = HandleOp::from_u32(code[pc]);
        pc += 1;
        match op {
            Some(HandleOp::Immediate | HandleOp::Tee | HandleOp::Load | HandleOp::CbufDynamic) => {
                pc += 1;
            }
            Some(HandleOp::Storage) => {
                if pc < code.len() {
                    on_storage(code[pc]);
                }
                pc += 1;
            }
            Some(HandleOp::Cbuf) => pc += 2,
            _ => {}
        }
    }
}

// runtime_info.h

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AttributeType {
    #[default]
    Float,
    SignedInt,
    UnsignedInt,
    SignedScaled,
    UnsignedScaled,
    Disabled,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InputTopology {
    #[default]
    Points,
    Lines,
    LinesAdjacency,
    Triangles,
    TrianglesAdjacency,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CompareFunction {
    #[default]
    Never,
    Less,
    Equal,
    LessThanEqual,
    Greater,
    NotEqual,
    GreaterThanEqual,
    Always,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TessPrimitive {
    #[default]
    Isolines,
    Triangles,
    Quads,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TessSpacing {
    #[default]
    Equal,
    FractionalOdd,
    FractionalEven,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransformFeedbackVarying {
    pub buffer: u32,
    pub stream: u32,
    pub stride: u32,
    pub offset: u32,
    pub components: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeInfo {
    pub generic_input_types: [AttributeType; 32],
    pub previous_stage_stores: VaryingState,
    /// Fragment stage after a mesh program: generic inputs it writes per primitive.
    pub per_primitive_generics: u32,
    /// Fragment stage after the mesh emulation's vertex shader: per_primitive_generics arrive
    /// flat from each primitive's own vertices instead of as PerPrimitiveEXT inputs.
    pub per_primitive_flat: bool,
    /// Fragment stage after the mesh emulation's vertex shader: PrimitiveId is the flat input at
    /// this generic location, not the built-in. ~0 when the mesh program writes no PrimitiveId.
    pub primitive_id_location: u32,
    pub mesh_primitive_id_base: bool,
    /// Last pre-rasterization stage: generic outputs the fragment stage reads screen-linear.
    /// They are written times Position.w and the fragment stage reads them perspective-correct
    /// times FragCoord.w, so clipping a primitive close to the camera interpolates them right.
    pub noperspective_outputs: u32,
    /// Fragment stage: the previous stage writes noperspective_outputs (not a mesh program).
    pub scaled_noperspective_inputs: bool,
    pub previous_stage_legacy_stores_mapping: BTreeMap<Attribute, Attribute>,

    pub convert_depth_mode: bool,
    pub force_early_z: bool,
    /// Fragment stage: the guest depth buffer is 24-bit UNORM but the host stores it as a float,
    /// so FragDepth is rounded to the 24-bit values the guest would store.
    pub quantize_frag_depth_d24: bool,

    pub tess_primitive: TessPrimitive,
    pub tess_spacing: TessSpacing,
    pub tess_clockwise: bool,

    pub input_topology: InputTopology,

    pub fixed_state_point_size: Option<f32>,
    pub alpha_test_func: Option<CompareFunction>,
    pub alpha_test_reference: f32,

    /// Static Y negate value
    pub y_negate: bool,

    /// Transform feedback state for each varying
    pub xfb_varyings: Vec<TransformFeedbackVarying>,
    pub xfb_count: u32,

    /// Output types for each color attachment
    pub color_output_types: [AttributeType; 8],

    /// Dual source blending
    pub dual_source_blend: bool,

    /// Mesh program on a device without VK_EXT_mesh_shader: emit it as a compute shader that
    /// writes its vertices and primitives to the storage buffer at mesh_output_binding.
    pub mesh_as_compute: bool,
    pub mesh_output_binding: u32,
    /// Mesh emulation with a task program (mesh_as_compute on both); ~0 when there is none.
    pub mesh_task_payload_binding: u32,
    pub mesh_task_offsets_binding: u32,
    pub mesh_task_args_binding: u32,
    /// payload buffer words per task workgroup
    pub mesh_task_payload_stride: u32,
}

impl Default for RuntimeInfo {
    fn default() -> Self {
        Self {
            generic_input_types: Default::default(),
            previous_stage_stores: VaryingState::default(),
            per_primitive_generics: 0,
            per_primitive_flat: false,
            primitive_id_location: !0,
            mesh_primitive_id_base: false,
            noperspective_outputs: 0,
            scaled_noperspective_inputs: false,
            previous_stage_legacy_stores_mapping: BTreeMap::new(),
            convert_depth_mode: false,
            force_early_z: false,
            quantize_frag_depth_d24: false,
            tess_primitive: TessPrimitive::default(),
            tess_spacing: TessSpacing::default(),
            tess_clockwise: false,
            input_topology: InputTopology::default(),
            fixed_state_point_size: None,
            alpha_test_func: None,
            alpha_test_reference: 0.0,
            y_negate: false,
            xfb_varyings: Vec::new(),
            xfb_count: 0,
            color_output_types: Default::default(),
            dual_source_blend: false,
            mesh_as_compute: false,
            mesh_output_binding: 0,
            mesh_task_payload_binding: !0,
            mesh_task_offsets_binding: !0,
            mesh_task_args_binding: !0,
            mesh_task_payload_stride: 0,
        }
    }
}

// profile.h

/// `Shader::Profile`. The comments of the fields are in profile.h.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Profile {
    pub supported_spirv: u32,
    pub unified_descriptor_binding: bool,
    /// Graphics stages put large sampled texture arrays in descriptor set 1
    /// (is_separate_texture_array).
    pub separate_texture_arrays: bool,
    /// Use PhysicalStorageBuffer BDA for all buffers and global Set 0 bindless arrays for images.
    pub bindless_bda: bool,
    pub support_descriptor_aliasing: bool,
    pub support_int8: bool,
    pub support_uniform_and_storage_buffer_8bit: bool,
    pub support_storage_buffer_8bit: bool,
    pub support_int16: bool,
    pub support_uniform_and_storage_buffer_16bit: bool,
    pub support_storage_buffer_16bit: bool,
    pub support_int64: bool,
    pub support_vertex_instance_id: bool,
    pub support_float_controls: bool,
    pub support_separate_denorm_behavior: bool,
    pub support_separate_rounding_mode: bool,
    pub support_fp16_denorm_preserve: bool,
    pub support_fp16_rounding_rte: bool,
    pub fp16_float_controls_shared_with_fp64: bool,
    pub fp16_float_controls_independent_of_fp32: bool,
    pub support_fp64_rounding_rte: bool,
    pub support_fp64_denorm_preserve: bool,
    pub support_fp32_denorm_preserve: bool,
    pub support_fp16_denorm_flush: bool,
    pub support_fp32_denorm_flush: bool,
    pub support_fp16_signed_zero_nan_preserve: bool,
    pub support_fp32_signed_zero_nan_preserve: bool,
    pub support_fp64_signed_zero_nan_preserve: bool,
    pub support_explicit_workgroup_layout: bool,
    pub support_workgroup_layout_8bit_access: bool,
    pub support_workgroup_layout_16bit_access: bool,
    pub support_shader_quad_control: bool,
    pub support_maximal_reconvergence: bool,
    pub support_quad_shuffles: bool,
    pub support_vote: bool,
    pub support_shuffle_relative: bool,
    pub supported_subgroup_stages: u32,
    pub support_viewport_index_layer_non_geometry: bool,
    pub support_viewport_mask: bool,
    pub support_typeless_image_loads: bool,
    pub support_demote_to_helper_invocation: bool,
    pub support_int64_atomics: bool,
    pub support_shared_int64_atomics: bool,
    pub support_derivative_control: bool,
    pub support_geometry_shader_passthrough: bool,
    pub support_native_ndc: bool,
    pub support_scaled_attributes: bool,
    pub support_multi_viewport: bool,
    pub support_geometry_streams: bool,
    pub support_sampled_image_array_nonuniform_indexing: bool,
    pub support_storage_image_array_nonuniform_indexing: bool,
    pub support_uniform_texel_buffer_array_nonuniform_indexing: bool,
    pub support_storage_texel_buffer_array_nonuniform_indexing: bool,
    pub select_global_memory_buffer: bool,
    pub route_single_candidates: bool,
    pub warp_size_potentially_larger_than_guest: bool,
    pub lower_left_origin_mode: bool,
    pub need_declared_frag_colors: bool,
    pub need_gather_subpixel_offset: bool,
    pub has_broken_spirv_clamp: bool,
    pub has_broken_spirv_position_input: bool,
    pub has_broken_unsigned_image_offsets: bool,
    pub has_broken_signed_operations: bool,
    pub has_broken_fp16_float_controls: bool,
    pub max_compute_shared_memory_size: u32,
    pub has_broken_fp32_denorm_flush: bool,
    pub ignore_nan_fp_comparisons: bool,
    pub has_broken_spirv_subgroup_mask_vector_extract_dynamic: bool,
    pub has_broken_spirv_subgroup_shuffle: bool,
    pub has_broken_spirv_fragment_shuffle: bool,
    pub max_subgroup_size: u32,
    pub has_broken_robust: bool,
    pub has_broken_global_memory_search_call: bool,
    pub has_broken_mesh_user_sgprs: bool,
    pub min_ssbo_alignment: u64,
    pub max_user_clip_distances: u32,
    pub support_cooperative_hmma: bool,
}

impl Default for Profile {
    fn default() -> Self {
        // The defaults of profile.h.
        Self {
            supported_spirv: 0x0001_0000,
            supported_subgroup_stages: 0x7f,
            unified_descriptor_binding: false,
            separate_texture_arrays: false,
            bindless_bda: false,
            support_descriptor_aliasing: false,
            support_int8: false,
            support_uniform_and_storage_buffer_8bit: false,
            support_storage_buffer_8bit: false,
            support_int16: false,
            support_uniform_and_storage_buffer_16bit: false,
            support_storage_buffer_16bit: false,
            support_int64: false,
            support_vertex_instance_id: false,
            support_float_controls: false,
            support_separate_denorm_behavior: false,
            support_separate_rounding_mode: false,
            support_fp16_denorm_preserve: false,
            support_fp16_rounding_rte: false,
            fp16_float_controls_shared_with_fp64: false,
            fp16_float_controls_independent_of_fp32: false,
            support_fp64_rounding_rte: false,
            support_fp64_denorm_preserve: false,
            support_fp32_denorm_preserve: false,
            support_fp16_denorm_flush: false,
            support_fp32_denorm_flush: false,
            support_fp16_signed_zero_nan_preserve: false,
            support_fp32_signed_zero_nan_preserve: false,
            support_fp64_signed_zero_nan_preserve: false,
            support_explicit_workgroup_layout: false,
            support_workgroup_layout_8bit_access: false,
            support_workgroup_layout_16bit_access: false,
            support_shader_quad_control: false,
            support_maximal_reconvergence: false,
            support_quad_shuffles: false,
            support_vote: false,
            support_shuffle_relative: false,
            support_viewport_index_layer_non_geometry: false,
            support_viewport_mask: false,
            support_typeless_image_loads: false,
            support_demote_to_helper_invocation: false,
            support_int64_atomics: false,
            support_shared_int64_atomics: false,
            support_derivative_control: false,
            support_geometry_shader_passthrough: false,
            support_native_ndc: false,
            support_scaled_attributes: false,
            support_multi_viewport: false,
            support_geometry_streams: false,
            support_sampled_image_array_nonuniform_indexing: false,
            support_storage_image_array_nonuniform_indexing: false,
            support_uniform_texel_buffer_array_nonuniform_indexing: false,
            support_storage_texel_buffer_array_nonuniform_indexing: false,
            select_global_memory_buffer: false,
            route_single_candidates: false,
            warp_size_potentially_larger_than_guest: false,
            lower_left_origin_mode: false,
            need_declared_frag_colors: false,
            need_gather_subpixel_offset: false,
            has_broken_spirv_clamp: false,
            has_broken_spirv_position_input: false,
            has_broken_unsigned_image_offsets: false,
            has_broken_signed_operations: false,
            has_broken_fp16_float_controls: false,
            max_compute_shared_memory_size: 0,
            has_broken_fp32_denorm_flush: false,
            ignore_nan_fp_comparisons: false,
            has_broken_spirv_subgroup_mask_vector_extract_dynamic: false,
            has_broken_spirv_subgroup_shuffle: false,
            has_broken_spirv_fragment_shuffle: false,
            max_subgroup_size: 0,
            has_broken_robust: false,
            has_broken_global_memory_search_call: false,
            has_broken_mesh_user_sgprs: false,
            min_ssbo_alignment: 0,
            max_user_clip_distances: 0,
            support_cooperative_hmma: false,
        }
    }
}

impl Profile {
    #[must_use]
    pub fn supports_subgroup_stage(&self, stage: Stage) -> bool {
        self.supported_subgroup_stages & 1 << stage as u32 != 0
    }
}

// host_translate_info.h

/// Misc information about the host
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostTranslateInfo {
    /// Minimum alignment supported by the device for SSBOs
    pub min_ssbo_alignment: u64,
    pub max_per_stage_descriptor_sampled_images: u32,
    pub max_per_stage_resources: u32,
    pub max_per_stage_descriptor_storage_buffers: u32,
    /// Maximum samplers per stage, which a combined image sampler (a texture) counts against too
    pub max_per_stage_descriptor_samplers: u32,
    pub max_descriptor_set_samplers: u32,
    pub max_descriptor_set_uniform_buffers: u32,
    pub max_descriptor_set_uniform_buffers_dynamic: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_descriptor_set_storage_buffers_dynamic: u32,
    pub max_descriptor_set_sampled_images: u32,
    pub max_descriptor_set_storage_images: u32,
    pub max_descriptor_set_input_attachements: u32,
    /// Zero when unknown
    pub max_compute_shared_memory_size: u32,
    pub support_float64: bool,
    pub support_float16: bool,
    pub support_int64: bool,
    pub needs_demote_reorder: bool,
    pub support_snorm_render_buffer: bool,
    /// True when the device supports gl_Layer in VS
    pub support_viewport_index_layer: bool,
    pub support_viewport_mask: bool,
    pub support_geometry_shader_passthrough: bool,
    /// True when the device supports barriers in conditional control flow
    pub support_conditional_barrier: bool,
    pub single_lane_geometry_subgroups: bool,
    pub support_byte_addressed_r16: bool,
    /// True when a handle read from a table at a per-invocation index may become a descriptor
    /// array of the table's entries
    pub support_handle_table_arrays: bool,
    /// True when fragment shaders must write depth to turn off LRZ
    pub needs_lrz_disable: bool,
    /// True when typeless image reads must declare a format (no formatless storage image reads)
    pub needs_typeless_read_formats: bool,
    pub support_storage_image_extended_formats: bool,
}

impl HostTranslateInfo {
    pub const DEFAULT_DESCRIPTOR_LIMIT: u32 = 1024;

    /// The properties that change which values translation reads from the environment, a bit
    /// each. A property that starts deciding such a pass is added at the end, so that the bits of
    /// the others stay.
    #[must_use]
    pub fn environment_read_properties(&self) -> u32 {
        let mut properties = 0;
        let mut bit = 1;
        for property in [
            self.support_float64,
            self.support_float16,
            self.support_int64,
            self.support_conditional_barrier,
            self.needs_demote_reorder,
            self.support_geometry_shader_passthrough,
            self.support_viewport_mask,
            self.single_lane_geometry_subgroups,
            self.support_snorm_render_buffer,
            self.support_handle_table_arrays,
        ] {
            properties |= if property { bit } else { 0 };
            bit <<= 1;
        }
        properties
    }

    pub fn apply_descriptor_limit_policy(&mut self) {
        if self.min_ssbo_alignment == 0 {
            self.min_ssbo_alignment = 1;
        }
        for limit in [
            &mut self.max_per_stage_descriptor_sampled_images,
            &mut self.max_per_stage_resources,
            &mut self.max_per_stage_descriptor_storage_buffers,
            &mut self.max_per_stage_descriptor_samplers,
            &mut self.max_descriptor_set_samplers,
            &mut self.max_descriptor_set_uniform_buffers,
            &mut self.max_descriptor_set_uniform_buffers_dynamic,
            &mut self.max_descriptor_set_storage_buffers,
            &mut self.max_descriptor_set_storage_buffers_dynamic,
            &mut self.max_descriptor_set_sampled_images,
            &mut self.max_descriptor_set_storage_images,
            &mut self.max_descriptor_set_input_attachements,
        ] {
            if *limit == 0 {
                *limit = Self::DEFAULT_DESCRIPTOR_LIMIT;
            }
        }
    }
}

/// `Shader::Backend::Bindings`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bindings {
    pub unified: u32,
    pub uniform_buffer: u32,
    pub storage_buffer: u32,
    pub texture: u32,
    pub image: u32,
    pub texture_scaling_index: u32,
    pub image_scaling_index: u32,
    /// Bindings in descriptor set 1 (Profile::separate_texture_arrays).
    pub separate_texture: u32,
}

/// `Shader::Backend::SPIRV`, from emit_spirv.h
pub mod spirv {
    use super::MeshInfo;

    pub const NUM_TEXTURE_SCALING_WORDS: usize = 4;
    pub const NUM_IMAGE_SCALING_WORDS: usize = 2;
    pub const NUM_TEXTURE_AND_IMAGE_SCALING_WORDS: usize =
        NUM_TEXTURE_SCALING_WORDS + NUM_IMAGE_SCALING_WORDS;

    #[derive(Clone, Copy, Debug, Default)]
    #[repr(C, align(16))]
    pub struct RescalingLayout {
        pub rescaling_textures: [u32; NUM_TEXTURE_SCALING_WORDS],
        pub rescaling_images: [u32; NUM_IMAGE_SCALING_WORDS],
        pub down_factor: u32,
    }
    #[derive(Clone, Copy, Debug, Default)]
    #[repr(C)]
    pub struct RenderAreaLayout {
        pub render_area: [f32; 4],
    }
    pub const RESCALING_LAYOUT_WORDS_OFFSET: u32 =
        std::mem::offset_of!(RescalingLayout, rescaling_textures) as u32;
    pub const RESCALING_LAYOUT_DOWN_FACTOR_OFFSET: u32 =
        std::mem::offset_of!(RescalingLayout, down_factor) as u32;
    pub const RENDERAREA_LAYOUT_OFFSET: u32 =
        std::mem::offset_of!(RenderAreaLayout, render_area) as u32;
    pub const MESH_EMULATION_RENDER_AREA_OFFSET: u32 = size_of::<RescalingLayout>() as u32;
    pub const MESH_EMULATION_BASE_OFFSET: u32 =
        MESH_EMULATION_RENDER_AREA_OFFSET + size_of::<RenderAreaLayout>() as u32;

    /// Index the emulation writes for every corner of an unused or invalid primitive. The vertex
    /// shader clips it before rasterization.
    pub const MESH_EMULATION_UNUSED_VERTEX: u32 = !0;

    /// Mesh emulation without VK_EXT_mesh_shader: one block per workgroup of max_vertices *
    /// vertex_lines words, then max_primitives * primitive_vertices() vertex indices, then
    /// max_primitives * primitive_lines words.
    #[must_use]
    pub fn mesh_emulation_block_words(mesh: &MeshInfo) -> u32 {
        mesh.max_vertices * mesh.vertex_lines.len() as u32
            + mesh.max_primitives * (mesh.primitive_vertices() + mesh.primitive_lines.len() as u32)
    }

    /// Mesh emulation with a task program: push constants of the distribution pass.
    #[derive(Clone, Copy, Debug, Default)]
    #[repr(C)]
    pub struct MeshEmulationDistributionConstants {
        /// task workgroups of the draw
        pub tasks: u32,
        /// words per task in the payload buffer (count at word 1)
        pub payload_words: u32,
        /// words of the output arena
        pub capacity_words: u32,
        /// output words per mesh workgroup
        pub block_words: u32,
        /// draw vertices per mesh workgroup
        pub vertices_per_group: u32,
        /// the device's maxComputeWorkGroupCount[0]
        pub max_groups: u32,
        /// this chunk's arguments; the first also holds the draw args
        pub args_base_words: u32,
    }
    /// Words of the distribution's argument buffer: vkCmdDispatchIndirect at 0, the mesh workgroups
    /// the tasks asked for at 3, vkCmdDrawIndirect at MESH_EMULATION_DRAW_ARGS_OFFSET, then the
    /// draw's first output word in the arena and its task count.
    pub const MESH_EMULATION_ARGS_REQUESTED: u32 = 3;
    pub const MESH_EMULATION_DRAW_ARGS_OFFSET: u32 = 16;
    pub const MESH_EMULATION_ARGS_BASE: u32 = 8;
    pub const MESH_EMULATION_ARGS_TASKS: u32 = 9;
    pub const MESH_EMULATION_ARGS_WORDS: u32 = 10;
}

// video_core/shader_handle_program.h

/// Bound constant buffer range passed to handle program evaluators.
/// When `inline_data` is there (for Maxwell3D::RootTables on bank 17), words are read from it
/// instead of guest GPU memory.
#[derive(Clone, Copy, Debug, Default)]
pub struct CbufBinding<'a> {
    pub address: GPUVAddr,
    pub size: u32,
    pub inline_data: Option<&'a [u8]>,
}

pub fn resolve_cbuf_word_address<'a>(
    mut cbuf_address: impl FnMut(u32) -> CbufBinding<'a>,
    index: u32,
    offset: u32,
    word_size: u32,
) -> GPUVAddr {
    let binding = cbuf_address(index);
    if binding.address == 0 || offset > binding.size || binding.size - offset < word_size {
        return 0;
    }
    binding.address + u64::from(offset)
}

/// `ReadCbufValue<u32>`
#[inline]
pub fn read_cbuf_value<'a>(
    mut cbuf_address: impl FnMut(u32) -> CbufBinding<'a>,
    index: u32,
    offset: u32,
    mut read_mem: impl FnMut(GPUVAddr) -> u32,
) -> u32 {
    let binding = cbuf_address(index);
    if offset > binding.size || binding.size - offset < 4 {
        return 0;
    }
    if let Some(inline_data) = binding.inline_data {
        let bytes = &inline_data[offset as usize..offset as usize + 4];
        return u32::from_le_bytes(bytes.try_into().expect("four bytes"));
    }
    if binding.address == 0 {
        return 0;
    }
    read_mem(binding.address + u64::from(offset))
}

/// `ReadCbufValue<u64>`
#[inline]
pub fn read_cbuf_value_u64<'a>(
    mut cbuf_address: impl FnMut(u32) -> CbufBinding<'a>,
    index: u32,
    offset: u32,
    mut read_mem: impl FnMut(GPUVAddr) -> u64,
) -> u64 {
    let binding = cbuf_address(index);
    if offset > binding.size || binding.size - offset < 8 {
        return 0;
    }
    if let Some(inline_data) = binding.inline_data {
        let bytes = &inline_data[offset as usize..offset as usize + 8];
        return u64::from_le_bytes(bytes.try_into().expect("eight bytes"));
    }
    if binding.address == 0 {
        return 0;
    }
    read_mem(binding.address + u64::from(offset))
}

/// The address of storage buffer `binding` of a shader as its descriptor in a constant buffer gives
/// it; 0 when it has none. storage_alignment is the host storage buffer offset alignment: storage
/// offsets in a handle program are relative to the buffer address aligned down to it, which is
/// also where the buffer cache binds the buffer. read_u64 reads guest memory.
#[inline]
pub fn storage_buffer_base<'a>(
    info: &Info,
    binding: u32,
    mut read_u64: impl FnMut(GPUVAddr) -> u64,
    mut cbuf_address: impl FnMut(u32) -> CbufBinding<'a>,
    storage_alignment: u64,
) -> GPUVAddr {
    let Some(descriptor) = info.storage_buffers_descriptors.get(binding as usize) else {
        return 0;
    };
    let mut base = read_cbuf_value_u64(
        &mut cbuf_address,
        descriptor.cbuf_index,
        descriptor.cbuf_offset,
        &mut read_u64,
    );
    if descriptor.is_bindless_cbuf {
        base = (base & 0x0000_1fff_ffff_ffff) << 4;
    }
    if base == 0 {
        return 0;
    }
    if descriptor.indirect_offset != !0 {
        // The table entry is read at its exact address. Only the buffer address it holds is
        // aligned down, as the shader does.
        base = read_u64(base + u64::from(descriptor.indirect_offset));
    }
    base & !(storage_alignment.max(1) - 1)
}

/// The texture handle a shader reads from a storage buffer, computed from the current constant
/// buffer and storage buffer words (Info::handle_programs), through page-cached read_u32 and
/// pre-resolved storage_base(binding). element is the descriptor array element, for a program
/// computing one handle per element. `EvaluateTextureHandle` is this with uncached reads.
#[inline]
pub fn evaluate_texture_handle_cached<'a>(
    info: &Info,
    program: u32,
    mut cbuf_address: impl FnMut(u32) -> CbufBinding<'a>,
    read_u32: impl Fn(GPUVAddr) -> u32,
    mut storage_base: impl FnMut(u32) -> GPUVAddr,
    element: u32,
) -> u32 {
    evaluate_handle_program(
        &info.handle_programs[program as usize],
        |index, offset| read_cbuf_value(&mut cbuf_address, index, offset, &read_u32),
        |binding, offset| {
            let base = storage_base(binding);
            if base != 0 { read_u32(base + u64::from(offset)) } else { 0 }
        },
        element,
    )
    .unwrap_or(0)
}

/// The handles of elements 0 to count - 1 of a descriptor array of handle program results, as
/// evaluate_texture_handle_cached computes each, passed to output(element, handle). The constant
/// buffer words and storage buffer addresses the program reads are read once for all the elements.
#[inline]
pub fn evaluate_texture_handles_cached<'a>(
    info: &Info,
    program: u32,
    mut cbuf_address: impl FnMut(u32) -> CbufBinding<'a>,
    read_u32: impl Fn(GPUVAddr) -> u32,
    mut storage_base: impl FnMut(u32) -> GPUVAddr,
    count: u32,
    mut output: impl FnMut(u32, u32),
) {
    let mut words = [const { std::mem::MaybeUninit::<(u32, u32, u32)>::uninit() }; 16];
    let mut num_words = 0usize;
    let mut bases = [const { std::mem::MaybeUninit::<u64>::uninit() }; Info::MAX_SSBOS];
    // One bit per binding read so far: native programs bind up to MAX_SSBOS storage buffers,
    // so the mask needs all 64 bits.
    const { assert!(Info::MAX_SSBOS <= 64) };
    let mut known_bases = 0u64;
    let mut read_cbuf = |index: u32, offset: u32| -> u32 {
        for word in &words[..num_words] {
            // SAFETY: `words[..num_words]` was initialized before `num_words` incremented.
            let (wi, wo, wv) = unsafe { word.assume_init() };
            if wi == index && wo == offset {
                return wv;
            }
        }
        let value = read_cbuf_value(&mut cbuf_address, index, offset, &read_u32);
        if num_words < words.len() {
            words[num_words].write((index, offset, value));
            num_words += 1;
        }
        value
    };
    let mut read_storage = |binding: u32, offset: u32| -> u32 {
        let index = binding as usize;
        if index >= bases.len() {
            return 0;
        }
        let base = if (known_bases >> binding) & 1 == 0 {
            let resolved = storage_base(binding);
            bases[index].write(resolved);
            known_bases |= 1 << binding;
            resolved
        } else {
            // SAFETY: bit `binding` in `known_bases` was set only after writing `bases[index]`.
            unsafe { bases[index].assume_init() }
        };
        if base != 0 { read_u32(base + u64::from(offset)) } else { 0 }
    };
    let code = &info.handle_programs[program as usize];
    for element in 0..count {
        let handle = evaluate_handle_program(code, &mut read_cbuf, &mut read_storage, element);
        output(element, handle.unwrap_or(0));
    }
}

/// Whether texture descriptor `desc`'s handle word (element `index`) is where a storage buffer of
/// the same program keeps its address. The translation falls back to such a word when the shader
/// loads the handle per invocation, which no draw-time evaluation can give. Its low bits then name
/// an unrelated texture, a different one whenever the game moves the buffer. Bind no texture for it
/// instead.
#[must_use]
pub fn handle_is_storage_pointer<D: Descriptor>(info: &Info, desc: &D, index: u32) -> bool {
    if desc.handle_program() != !0 {
        return false;
    }
    // The translation saw the word dereferenced, also when no storage buffer binds it (a
    // capture that saw the pointer null)
    if desc.handle_is_pointer_word() {
        return true;
    }
    if desc.secondary().is_some() {
        return false;
    }
    let offset = desc.cbuf_offset() + (index << desc.size_shift().unwrap_or(0));
    info.storage_buffers_descriptors.iter().any(|storage| {
        storage.cbuf_index == desc.cbuf_index()
            && offset >= storage.cbuf_offset
            && offset - storage.cbuf_offset < 8
    })
}

/// A texture handle no table holds: the texture cache binds its null view and sampler.
pub const NULL_TEXTURE_HANDLE: (u32, u32) = (!0, !0);
