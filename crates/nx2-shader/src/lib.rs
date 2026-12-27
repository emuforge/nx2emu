//! Shaders: the graphics processor's 128-bit instructions, translated to SPIR-V.
//!
//! [`translate`] is a pure function: the same input gives the same output, and it knows neither Vulkan nor guest memory.
//! What a program needs from its surroundings it asks an [`Environment`], whose answers are part of the cache's key.
#![forbid(unsafe_code)]

mod denormals;
pub mod eval;
mod handles;
pub mod ir;
pub mod isa;
pub mod lift;
mod meeting;
mod numbers;
mod pointers;
mod spirv;
mod structure;
mod together;

pub use spirv::Rescaling;

use std::fmt;

/// The stage a program is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs, reason = "the names say it")]
pub enum Stage {
    Vertex,
    TessellationControl,
    TessellationEvaluation,
    Geometry,
    Fragment,
    Task,
    Mesh,
    Compute,
}

/// A number of the sources of this crate. Translations of another version can be different.
pub const SOURCES: &str = env!("NX2_SHADER_SOURCES");

/// What kind of texture a handle names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[expect(missing_docs, reason = "the names say it")]
pub enum TextureKind {
    D1,
    D1Array,
    D2,
    D2Array,
    D2Rect,
    D3,
    Cube,
    CubeArray,
    Buffer,
}

impl TextureKind {
    /// How many coordinates it has, and whether there is a layer too.
    fn axes(self) -> (usize, bool) {
        match self {
            Self::D1 | Self::Buffer => (1, false),
            Self::D1Array => (1, true),
            Self::D2 | Self::D2Rect => (2, false),
            Self::D2Array => (2, true),
            Self::D3 | Self::Cube => (3, false),
            Self::CubeArray => (3, true),
        }
    }
}

/// What a texture's texels are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs, reason = "the names say it")]
pub enum TexelKind {
    Float,
    Sint,
    Uint,
}

/// How two floats are compared. Each is false where one of them is not a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs, reason = "the names say it")]
pub enum Comparison {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
}

/// What the first target's alpha has to be for a pixel to be drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AlphaTest {
    /// How it is compared.
    pub how: Comparison,
    /// The bits of the float that it is compared with.
    pub with: u32,
}

/// What a program can ask about the state it runs in. **Whoever implements it writes down each answer:** the
/// translation can be used again only where all of them are the same.
pub trait Environment {
    /// The 32-byte shader program header's words, for the graphics stages.
    fn header(&self) -> &[u32; 32];
    /// 16 bytes of the program at `offset`, or `None` behind its end.
    fn instruction(&mut self, offset: u32) -> Option<u128>;
    /// A word of a constant buffer, or `None` when it is not bound that far.
    fn constant(&mut self, bank: u32, offset: u32) -> Option<u32>;
    /// The texture that a handle names, or `None` when the handle is not valid.
    fn texture(&mut self, handle: u32) -> Option<(TextureKind, TexelKind)>;
    /// The same for a handle in a constant buffer. Whoever keeps translations should answer this one itself, and write
    /// down the kind: otherwise the handle's value is written down, and each other texture needs a new translation.
    fn texture_in(&mut self, bank: u32, offset: u32) -> Option<(TextureKind, TexelKind)> {
        let handle = self.constant(bank, offset)?;
        self.texture(handle)
    }
    /// Whether the 8 bytes at this place of a constant buffer are a graphics address that is mapped.
    fn is_pointer(&mut self, bank: u32, offset: u32) -> bool;
    /// Whether the 8 bytes at `indirect` inside the storage buffer pointed to by `(bank, offset)`
    /// are a mapped graphics address.
    fn is_indirect_pointer(&mut self, bank: u32, offset: u32, _indirect: u32) -> bool {
        self.is_pointer(bank, offset)
    }
    /// Whether the 8 bytes at this place of a constant buffer are currently null and should be bound as a
    /// fallback storage buffer when no mapped pointer reaches a global access.
    fn is_null_pointer(&mut self, _bank: u32, _offset: u32) -> bool {
        false
    }
    /// The workgroup's size and the bytes of shared and of local memory, for compute.
    fn compute(&self) -> ComputeSizes;
    /// The mesh registers: SET_MESH_SHADER_A, SET_MESH_SHADER_B and SET_MESH_INIT_SHADER.
    fn mesh(&self) -> [u32; 3];
    /// The header without a program that the geometry slot has when a mesh program writes attributes for whole primitives.
    fn primitive_header(&self) -> Option<[u32; 32]> {
        None
    }
    /// For a pixel program: whether a location is one of a primitive, from a mesh program's
    /// [`Translation::primitive_outputs`].
    fn is_of_primitive(&mut self, _location: u32) -> bool {
        false
    }
    /// For a pixel program: whether the vertex or mesh program writes a component, by [`Translation::outputs`]. One that it
    /// does not write is read as 0, and as 1 for w.
    fn is_written(&mut self, _location: u32, _component: u32) -> bool {
        true
    }
    /// What the vertex attribute at a location holds, by the vertex format that is bound. A host's shader has to have the
    /// same kind as the format.
    fn attribute(&mut self, _location: u32) -> TexelKind {
        TexelKind::Float
    }
    /// Whether the vertex attribute at a location is read from a buffer. One that is not is 0, 0, 0 and 1. after the reference.
    fn has_attribute(&mut self, _location: u32) -> bool {
        true
    }
    /// For a pixel program: depth and stencil are tested, and written, before it runs, whatever it does.
    fn tests_early(&self) -> bool {
        false
    }
    /// For a vertex program: the generic outputs that the pixel program has interpolated in proportion on the screen, a bit for
    /// each location. They are written times the position's w. That needs a pixel program with
    /// [`Environment::undoes_w`]. A corner behind the camera is then cut off without an error, as in the upstream reference.
    fn times_w(&self) -> u32 {
        0
    }
    /// For a pixel program: inputs in proportion on the screen come from [`Environment::times_w`].
    fn undoes_w(&self) -> bool {
        false
    }
    /// For a pixel program: the test of its first colour's alpha, or `None` when all pass.
    fn alpha_test(&self) -> Option<AlphaTest> {
        None
    }
    /// For a pixel program: its colours 0 and 1 are the two sources of the first target's blending.
    fn has_two_sources(&self) -> bool {
        false
    }
    /// The bits of the size of a point, for a vertex or mesh program that draws points and does not write a size itself.
    fn point_size(&self) -> Option<u32> {
        None
    }
    /// Whether `SR_Y_DIRECTION` is -1, and not 1.
    fn is_y_negated(&self) -> bool {
        false
    }
    /// What the colour target at an index holds, for the same reason.
    fn target(&mut self, _index: u32) -> TexelKind {
        TexelKind::Float
    }
    /// For a vertex program: whether its positions are pixels of the render area, as the viewport's transform is off.
    fn is_in_pixels(&mut self) -> bool {
        false
    }
    /// The constant buffer in which the console itself provides parameters to programs that copy to a whole render target. When
    /// there is one, reads of such a block give what follows from the render area's size, see
    /// [`Translation::reads_render_area`].
    fn blit_constants(&mut self) -> Option<u8> {
        None
    }
    /// Whether the pipeline uses OpenGL `[-1, 1]` NDC depth that must be converted to `[0, 1]`
    /// when the host lacks `VK_EXT_depth_clip_control`.
    fn converts_depth(&self) -> bool {
        false
    }
    /// For a pixel program: whether written `FragDepth` should be quantized to 24-bit UNORM.
    fn quantizes_frag_depth_d24(&self) -> bool {
        false
    }
}

/// Sizes that a compute launch sets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ComputeSizes {
    /// Invocations in a workgroup.
    pub workgroup: [u32; 3],
    /// Bytes of shared memory.
    pub shared: u32,
    /// Bytes of local memory for each invocation.
    pub local: u32,
}

/// What the host's graphics can do, as far as a translation depends on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[expect(clippy::struct_excessive_bools, reason = "each is one feature of the host")]
pub struct HostProfile {
    /// 16-bit floats in arithmetic.
    pub float16: bool,
    /// 8-bit integers in arithmetic.
    pub int8: bool,
    /// 64-bit atomics on buffers.
    pub int64_atomics: bool,
    /// Subgroups can be fixed at 32 invocations for the compute, task and mesh stages.
    pub subgroup32: bool,
    /// Descriptors can be indexed with a value that differs between invocations.
    pub nonuniform_indexing: bool,
    /// A place between two texels can belong to either of them. On the console, and on NVIDIA's cards, it is the second.
    pub blurred_edges: bool,
    /// Images can be read without naming their format.
    pub formatless_reads: bool,
    /// 32-bit floats can keep denormals (`shaderDenormPreserveFloat32`).
    pub denormals_kept: bool,
    /// 32-bit floats can flush denormals to zero (`shaderDenormFlushToZeroFloat32`).
    pub denormals_flushed: bool,
    /// 32-bit floats keep the sign of zero, infinities and what is not a number
    /// (`shaderSignedZeroInfNanPreserveFloat32`).
    pub special_floats_kept: bool,
    /// Small numbers, and roundings other than to the nearest, are those of the console in every bit. That takes many
    /// operations for each of the console's. Without it, a sum or a product is one operation of the host, roundings are to
    /// the nearest, and small numbers are zero in the whole program when any instruction says so (the upstream reference
    /// leaves that case to the host).
    pub exact_floats: bool,
    /// What a storage buffer's start has to be a multiple of, a power of two. 0 is 1.
    pub storage_alignment: u32,
    /// Task and mesh programs read their buffers by address, for drivers that lose the descriptor sets of these stages. See
    /// [`Translation::first_row`]. This needs `bufferDeviceAddress`.
    pub meshes_by_address: bool,
    /// Read all buffers via PhysicalStorageBuffer BDA and all textures/images via global bindless
    /// descriptor arrays (Set 0: Binding 0 samplers, Binding 1 sampled images, Binding 2 storage
    /// images) indexed by a draw-table BDA at push constant byte offset 48.
    pub bindless_bda: bool,
    /// First 16-byte row in the draw table belonging to this stage when [`Self::bindless_bda`] is true.
    pub bindless_first_row: u32,
    /// Cooperative matrices of 16-bit floats: rows, columns and inner size. `None` when there are none.
    pub cooperative_matrix: Option<[u32; 3]>,
    /// The host draws at another size than the console.
    pub rescaling: Option<Rescaling>,
    /// Where the push constants of [`Rescaling`] and of the render area begin, in bytes.
    pub push_constants_at: u32,
    /// Host supports `SPV_EXT_demote_to_helper_invocation`. When false, `KILL` emits `OpKill`.
    pub demote_to_helper: bool,
    /// Host supports OpenGL-style `BuiltIn::InstanceId` directly instead of `InstanceIndex - BaseInstance`.
    pub vertex_instance_id: bool,
    /// Host supports native OpenGL `[-1, 1]` NDC via `VK_EXT_depth_clip_control` (no shader conversion needed).
    pub native_ndc: bool,
    /// Host subgroup size may exceed 32 lanes (e.g. AMD Wave64), requiring 32-lane warp partitioning.
    pub warp_size_potentially_larger_than_guest: bool,
}

/// A resource that a translated program uses, in the order of its binding numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Resource {
    /// A constant buffer.
    ConstantBuffer {
        /// Its bank.
        bank: u32,
        /// Bytes used, from the start.
        size: u32,
    },
    /// Memory behind a pointer in a constant buffer. The binding starts at the pointer's address rounded down to
    /// [`HostProfile::storage_alignment`].
    StorageBuffer {
        /// The pointer's bank.
        bank: u32,
        /// The pointer's place.
        offset: u32,
        /// Whether it is written.
        written: bool,
    },
    /// Textures with their samplers, whose handles are in a constant buffer.
    Texture {
        /// The first handle's bank.
        bank: u32,
        /// The first handle's place.
        offset: u32,
        /// How many, for an array.
        count: u32,
        /// What it is.
        kind: TextureKind,
        /// Whether it is compared with a depth.
        depth: bool,
        /// Whether it is multisampled (`TLD.MS`).
        ms: bool,
    },
    /// Images that are read or written without a sampler.
    Image {
        /// The first handle's bank.
        bank: u32,
        /// The first handle's place.
        offset: u32,
        /// How many, for an array.
        count: u32,
        /// What it is.
        kind: TextureKind,
        /// Whether it is written.
        written: bool,
    },
}

/// A program for the host.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Translation {
    /// SPIR-V.
    pub spirv: Vec<u32>,
    /// What it uses. The binding number is the place in this list.
    pub resources: Vec<Resource>,
    /// Generic outputs, or colour outputs for the fragment stage: a bit for each component, four for each output.
    pub outputs: u128,
    /// With [`HostProfile::meshes_by_address`], the resources of a task or mesh program are no descriptors. They are rows of a
    /// table, from this one on, in the order of `resources`. A row has four words: the address that the descriptor would start at,
    /// in two, the size in bytes, and 0. A constant buffer has at least 16 bytes. The table's address is a multiple of 16, and is
    /// pushed twice, as words 0 and 1 and as words 2 and 3 of 32 bytes of push constants for both stages.
    pub first_row: Option<u32>,
    /// A pixel program reads the place inside of its point, which is `PointCoord`.
    pub reads_point: bool,
    /// Of a mesh program's outputs, those that a whole primitive has.
    pub primitive_outputs: u128,
    /// Generic inputs, in the same way.
    pub inputs: u128,
    /// The program is only right in subgroups of 32 invocations.
    pub needs_subgroup32: bool,
    /// The program reads the words of [`Rescaling`].
    pub reads_rescaling: bool,
    /// The program reads the size of the render area: four floats at
    /// [`HostProfile::push_constants_at`], its width, its height, 0 and
    /// 0. The words of [`Rescaling`] are at the same place, as in the upstream reference, so a program with both has wrong bits for its textures.
    pub reads_render_area: bool,
    /// Blocks that run in a loop with a switch, as their control flow has no structure. 0 when it has one.
    pub unstructured_blocks: u32,
    /// Whether the program requires coherent global memory (fences or strong-ordered global accesses).
    pub coherent_global: bool,
    /// Whether the program requires coherent image memory (fences or strong-ordered image accesses).
    pub coherent_image: bool,
    /// Whether the program uses native `SPV_KHR_cooperative_matrix`.
    pub uses_cooperative_matrix: bool,
}

/// Why a program cannot be translated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// An instruction that is not known or not written yet.
    Instruction {
        /// Where it is.
        offset: u32,
        /// Its bits.
        bits: u128,
        /// Its name, when that is known.
        name: Option<&'static str>,
        /// The bits of it that are not understood. Zero for an instruction that is only not written yet.
        unknown: u128,
    },
    /// Something else, in words.
    Other(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Instruction { offset, bits, name, unknown } => {
                let name = name.unwrap_or("an unknown instruction");
                write!(f, "{name} at {offset:#x} ({bits:032x}) is not supported")?;
                if *unknown != 0 {
                    write!(f, ": the bits {unknown:032x} are not understood")?;
                }
                Ok(())
            }
            Self::Other(what) => f.write_str(what),
        }
    }
}
impl std::error::Error for Error {}

/// A translation together with per-resource metadata needed by `nx2-render` (such as indirect
/// storage buffer offsets and draw-time texture handle programs) without changing [`Translation`]
/// or [`Resource`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DetailedTranslation {
    /// The translated program and its resources.
    pub translation: Translation,
    /// Indirect byte offset for each entry in `translation.resources` (`u32::MAX` unless an
    /// indirect `Resource::StorageBuffer`).
    pub resource_indirect_offsets: Vec<u32>,
    /// Index into `handle_programs` for each entry in `translation.resources` (`u32::MAX` unless
    /// a computed-handle `Resource::Texture` or `Resource::Image`).
    pub resource_handle_programs: Vec<u32>,
    /// Draw-time handle evaluation programs (`shader_info::HandleOp` bytecodes with final
    /// canonical SSBO binding indices).
    pub handle_programs: Vec<Vec<u32>>,
}

/// A lifted and pointer-resolved program, ready to be summarized or emitted to SPIR-V for any
/// pipeline state without re-decoding or re-lifting the guest bytecode.
#[derive(Clone, Debug)]
pub struct Prepared {
    stage: Stage,
    program: ir::Program,
    pointers: std::collections::BTreeMap<ir::Value, Vec<pointers::Pointer>>,
    layout: spirv::Layout,
    sizes: ComputeSizes,
}

impl Prepared {
    /// Emits SPIR-V for this prepared program under the given pipeline environment and host profile.
    pub fn emit(
        &self,
        set: u32,
        environment: &mut dyn Environment,
        host: &HostProfile,
    ) -> Result<Translation, Error> {
        Ok(self.emit_detailed(set, environment, host)?.translation)
    }

    /// Emits SPIR-V together with indirect storage-buffer offsets and handle programs (1:1 with `translation.resources`).
    pub fn emit_detailed(
        &self,
        set: u32,
        environment: &mut dyn Environment,
        host: &HostProfile,
    ) -> Result<DetailedTranslation, Error> {
        let kinds = spirv::Kinds::of(self.stage, &self.program, environment);
        let (translation, resource_indirect_offsets, resource_handle_programs, handle_programs) =
            spirv::write(
                &self.program,
                &self.pointers,
                self.stage,
                set,
                &kinds,
                (self.sizes, self.layout.clone()),
                host,
            )?;
        Ok(DetailedTranslation {
            translation,
            resource_indirect_offsets,
            resource_handle_programs,
            handle_programs,
        })
    }

    /// Whether this prepared program will emit native `SPV_KHR_cooperative_matrix` when the host
    /// advertises `cooperative_matrix: Some([16, 8, 16])`.
    #[must_use]
    pub fn can_use_cooperative_matrix(&self) -> bool {
        if self.stage != Stage::Compute
            || self.sizes.workgroup[0] == 0
            || !self.sizes.workgroup[0].is_multiple_of(32)
            || self.program.coherent_global
            || self.program.coherent_image
        {
            return false;
        }
        let mut has_f16 = false;
        let mut has_f32 = false;
        for block in &self.program.blocks {
            for &v in &block.instructions {
                match self.program.op(v) {
                    ir::Op::Fence { workgroup: false } => return false,
                    ir::Op::Hmma { f32_acc: false, .. } => has_f16 = true,
                    ir::Op::Hmma { f32_acc: true, .. } => has_f32 = true,
                    _ => {}
                }
            }
        }
        has_f16 && !has_f32
    }

    /// Computes metadata (`resources`, `inputs`, `outputs`, `needs_subgroup32`, etc.) without
    /// emitting SPIR-V words, for shader discovery (`translate_program`).
    pub fn summary(
        &self,
        environment: &mut dyn Environment,
        host: &HostProfile,
    ) -> Result<Translation, Error> {
        Ok(self.summary_detailed(environment, host)?.translation)
    }

    /// Computes metadata together with indirect storage-buffer offsets and handle programs (1:1 with `translation.resources`).
    pub fn summary_detailed(
        &self,
        environment: &mut dyn Environment,
        host: &HostProfile,
    ) -> Result<DetailedTranslation, Error> {
        let kinds = spirv::Kinds::of(self.stage, &self.program, environment);
        let (translation, resource_indirect_offsets, resource_handle_programs, handle_programs) =
            spirv::summarize(
                &self.program,
                &self.pointers,
                self.stage,
                &kinds,
                (self.sizes, self.layout.clone()),
                host,
            )?;
        Ok(DetailedTranslation {
            translation,
            resource_indirect_offsets,
            resource_handle_programs,
            handle_programs,
        })
    }
}

/// Lifts a program and resolves its global memory pointers once.
pub fn prepare(
    stage: Stage,
    environment: &mut dyn Environment,
    host: &HostProfile,
) -> Result<Prepared, Error> {
    if matches!(stage, Stage::TessellationControl | Stage::TessellationEvaluation | Stage::Geometry)
    {
        return Err(Error::Other(format!("{stage:?} shaders cannot be translated yet")));
    }
    let mut program = lift::lift(stage, environment, host.exact_floats)?;
    let pointers = pointers::find(&program, environment)?;
    handles::compile(&mut program, &pointers, host.storage_alignment)?;
    let layout = spirv::Layout::of(stage, environment)?;
    let sizes = environment.compute();
    Ok(Prepared { stage, program, pointers, layout, sizes })
}

/// Translates a program. All its bindings are in the descriptor set `set`, so each stage of a pipeline needs its own.
pub fn translate(
    stage: Stage,
    set: u32,
    environment: &mut dyn Environment,
    host: &HostProfile,
) -> Result<Translation, Error> {
    prepare(stage, environment, host)?.emit(set, environment, host)
}
