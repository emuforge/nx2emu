//! The intermediate form as SPIR-V 1.3, or 1.4 where mesh programs are involved.
//!
//! A value that another block uses goes through a variable of the function, and so does a phi. Structured control flow
//! does not keep which block dominates which, and every driver turns variables into values again.

use crate::denormals::Denormals;
use crate::eval::edge;
use crate::ir::{
    Atomic, Between, End, Function, Input, Op, Output, Program, Quad, Reduction, Rounding,
    Sampling, Space, Texture, Value, Vote,
};
use crate::numbers::{low_zeros, most, split};
use crate::pointers::Pointer;
use crate::structure::{Node, Target, following, structure};
use crate::{
    AlphaTest, ComputeSizes, Environment, Error, HostProfile, Resource, Stage, TexelKind,
    TextureKind, Translation,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

mod drawing;
mod mesh;
mod render_area;
mod rescaling;
mod tensor;
pub use mesh::Layout;
use render_area::BlitConstants;
pub use rescaling::Rescaling;

/// The numbers of SPIR-V's instructions and constants that are used here, with the specification's names.
#[expect(non_upper_case_globals, reason = "the specification's names")]
mod op {
    pub const Extension: u16 = 10;
    pub const ExtInstImport: u16 = 11;
    pub const ExtInst: u16 = 12;
    pub const MemoryModel: u16 = 14;
    pub const EntryPoint: u16 = 15;
    pub const ExecutionMode: u16 = 16;
    pub const Capability: u16 = 17;
    pub const TypeVoid: u16 = 19;
    pub const TypeBool: u16 = 20;
    pub const TypeInt: u16 = 21;
    pub const TypeFloat: u16 = 22;
    pub const TypeVector: u16 = 23;
    pub const ConstantComposite: u16 = 44;
    pub const TypeImage: u16 = 25;
    pub const TypeSampler: u16 = 26;
    pub const TypeSampledImage: u16 = 27;
    pub const SampledImage: u16 = 86;
    pub const ImageSampleImplicitLod: u16 = 87;
    pub const ImageSampleExplicitLod: u16 = 88;
    pub const ImageSampleDrefImplicitLod: u16 = 89;
    pub const ImageSampleDrefExplicitLod: u16 = 90;
    pub const ImageFetch: u16 = 95;
    pub const ImageGather: u16 = 96;
    pub const ImageDrefGather: u16 = 97;
    pub const ImageQuerySizeLod: u16 = 103;
    pub const ImageRead: u16 = 98;
    pub const ImageWrite: u16 = 99;
    pub const ImageQueryLod: u16 = 105;
    pub const ImageQueryLevels: u16 = 106;
    pub const Image: u16 = 100;
    pub const TypeArray: u16 = 28;
    pub const TypeRuntimeArray: u16 = 29;
    pub const TypeStruct: u16 = 30;
    pub const TypePointer: u16 = 32;
    pub const TypeFunction: u16 = 33;
    pub const ConstantTrue: u16 = 41;
    pub const ConstantFalse: u16 = 42;
    pub const Constant: u16 = 43;
    pub const Undef: u16 = 46;
    pub const Function: u16 = 54;
    pub const FunctionParameter: u16 = 55;
    pub const FunctionEnd: u16 = 56;
    pub const FunctionCall: u16 = 57;
    pub const Variable: u16 = 59;
    pub const Load: u16 = 61;
    pub const Store: u16 = 62;
    pub const AccessChain: u16 = 65;
    pub const Decorate: u16 = 71;
    pub const MemberDecorate: u16 = 72;
    pub const VectorExtractDynamic: u16 = 77;
    pub const VectorShuffle: u16 = 79;
    pub const CompositeConstruct: u16 = 80;
    pub const CompositeExtract: u16 = 81;
    pub const CompositeInsert: u16 = 82;
    pub const ImageQuerySize: u16 = 104;
    pub const FNegate: u16 = 127;
    pub const ArrayLength: u16 = 68;
    pub const ConvertFToU: u16 = 109;
    pub const ConvertFToS: u16 = 110;
    pub const ConvertSToF: u16 = 111;
    pub const ConvertUToF: u16 = 112;
    pub const Bitcast: u16 = 124;
    pub const IAdd: u16 = 128;
    pub const FAdd: u16 = 129;
    pub const ISub: u16 = 130;
    pub const FSub: u16 = 131;
    pub const IMul: u16 = 132;
    pub const FMul: u16 = 133;
    pub const UDiv: u16 = 134;
    pub const FDiv: u16 = 136;
    pub const UMulExtended: u16 = 151;
    pub const SMulExtended: u16 = 152;
    pub const IsNan: u16 = 156;
    pub const LogicalNotEqual: u16 = 165;
    pub const LogicalOr: u16 = 166;
    pub const LogicalAnd: u16 = 167;
    pub const LogicalNot: u16 = 168;
    pub const Select: u16 = 169;
    pub const IEqual: u16 = 170;
    pub const INotEqual: u16 = 171;
    pub const UGreaterThanEqual: u16 = 174;
    pub const ULessThan: u16 = 176;
    pub const SLessThan: u16 = 177;
    pub const FOrdEqual: u16 = 180;
    pub const FUnordNotEqual: u16 = 183;
    pub const FOrdLessThan: u16 = 184;
    pub const FOrdGreaterThan: u16 = 186;
    pub const FOrdLessThanEqual: u16 = 188;
    pub const FOrdGreaterThanEqual: u16 = 190;
    pub const ShiftRightLogical: u16 = 194;
    pub const ShiftRightArithmetic: u16 = 195;
    pub const ShiftLeftLogical: u16 = 196;
    pub const BitwiseOr: u16 = 197;
    pub const BitwiseXor: u16 = 198;
    pub const BitwiseAnd: u16 = 199;
    pub const Not: u16 = 200;
    pub const BitReverse: u16 = 204;
    pub const BitCount: u16 = 205;
    pub const ControlBarrier: u16 = 224;
    pub const MemoryBarrier: u16 = 225;
    pub const ImageTexelPointer: u16 = 60;
    pub const AtomicLoad: u16 = 227;
    pub const AtomicStore: u16 = 228;
    pub const AtomicExchange: u16 = 229;
    pub const AtomicCompareExchange: u16 = 230;
    pub const AtomicIAdd: u16 = 234;
    pub const AtomicSMin: u16 = 236;
    pub const AtomicUMin: u16 = 237;
    pub const AtomicSMax: u16 = 238;
    pub const AtomicUMax: u16 = 239;
    pub const AtomicAnd: u16 = 240;
    pub const AtomicOr: u16 = 241;
    pub const AtomicXor: u16 = 242;
    pub const Phi: u16 = 245;
    pub const LoopMerge: u16 = 246;
    pub const SelectionMerge: u16 = 247;
    pub const Label: u16 = 248;
    pub const Branch: u16 = 249;
    pub const BranchConditional: u16 = 250;
    pub const Switch: u16 = 251;
    pub const Kill: u16 = 252;
    pub const Return: u16 = 253;
    pub const ReturnValue: u16 = 254;
    pub const Unreachable: u16 = 255;
    pub const GroupNonUniformAll: u16 = 334;
    pub const GroupNonUniformAny: u16 = 335;
    pub const GroupNonUniformAllEqual: u16 = 336;
    pub const GroupNonUniformBallot: u16 = 339;
    pub const GroupNonUniformShuffle: u16 = 345;
    pub const GroupNonUniformIAdd: u16 = 349;
    pub const GroupNonUniformSMin: u16 = 353;
    pub const GroupNonUniformUMin: u16 = 354;
    pub const GroupNonUniformSMax: u16 = 356;
    pub const GroupNonUniformUMax: u16 = 357;
    pub const GroupNonUniformBitwiseAnd: u16 = 359;
    pub const GroupNonUniformBitwiseOr: u16 = 360;
    pub const GroupNonUniformBitwiseXor: u16 = 361;
    pub const GroupNonUniformQuadBroadcast: u16 = 365;
    pub const GroupNonUniformQuadSwap: u16 = 366;
    pub const EmitMeshTasks: u16 = 5294;
    pub const SetMeshOutputs: u16 = 5295;
    pub const DemoteToHelperInvocation: u16 = 5380;
    pub const TypeCooperativeMatrixKHR: u16 = 4456;
    pub const CooperativeMatrixMulAddKHR: u16 = 4459;
}

/// Storage classes.
const INPUT: u32 = 1;
const UNIFORM: u32 = 2;
const OUTPUT: u32 = 3;

/// Places of attributes, in bytes divided by 4. The second is not the console's: it is what the host counts from.
const INSTANCE: u8 = 190;
const FIRST_INSTANCE: u8 = 189;
const WORKGROUP: u32 = 4;
const PRIVATE: u32 = 6;
const PAYLOAD: u32 = 5402;
const FUNCTION: u32 = 7;
const STORAGE: u32 = 12;
const PUSHED: u32 = 9;
const BY_ADDRESS: u32 = 5349;
/// The rows of a mesh program are before those of its task program.
const TASK_ROW: u32 = 64;

type Id = u32;
type HmmaCacheEntry = ((u8, bool, Vec<Value>), Id);
type SampleCacheEntry = ((u16, Sampling, [i8; 3], Vec<Value>), Id, Id);

fn put(section: &mut Vec<u32>, code: u16, words: &[u32]) {
    section.push(((words.len() as u32 + 1) << 16) | u32::from(code));
    section.extend_from_slice(words);
}

/// A string's words: its bytes, a zero, and zeros up to a whole word.
fn text(text: &str) -> Vec<u32> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.resize((bytes.len() / 4 + 1) * 4, 0);
    bytes.as_chunks().0.iter().map(|&word| u32::from_le_bytes(word)).collect()
}

/// A construct that a branch can leave.
struct Construct {
    /// Where its end leads.
    follow: Vec<Target>,
    merge: Id,
    /// What passes through on its way further out.
    pending: BTreeSet<Target>,
    left: bool,
}

struct Writer<'a> {
    program: &'a Program,
    pointers: &'a BTreeMap<Value, Vec<Pointer>>,
    host: &'a HostProfile,
    stage: Stage,
    /// The descriptor set of all resources.
    set: u32,
    kinds: &'a Kinds,
    sizes: ComputeSizes,
    layout: Layout,
    next: Id,
    head: Vec<u32>,
    modes: Vec<u32>,
    decorations: Vec<u32>,
    globals: Vec<u32>,
    helpers: Vec<u32>,
    code: Vec<u32>,
    /// Types and constants by their words.
    shared: HashMap<(u16, Vec<u32>), Id>,
    extended: Id,
    main: Id,
    inputs: BTreeMap<u32, Id>,
    resources: Vec<Resource>,
    banks: BTreeMap<u8, Id>,
    buffers: BTreeMap<Pointer, Id>,
    /// The table with the buffers' addresses, for programs that have no descriptors, and each buffer's size in words.
    table: Option<Id>,
    sizes_of: HashMap<Id, Id>,
    /// The raw `uvec2` address words `(lo, hi)` of each buffer read by address (for branchless BDA routing).
    address_words_of: HashMap<Id, [Id; 2]>,
    /// What stands before the program's first block, and where.
    early: Vec<u32>,
    early_at: usize,
    /// The words of memory that is not global.
    words: BTreeMap<Space, Id>,
    /// Variables that no other list for the entry point has.
    others: Vec<Id>,
    position_out: Option<Id>,
    /// Textures by their number.
    textures: BTreeMap<u16, Id>,
    images: BTreeMap<u16, Id>,
    /// Inputs that come from attributes, by their place, with their type.
    attributes: BTreeMap<u8, (Id, Id)>,
    /// Outputs with their type.
    outputs: BTreeMap<(u32, u32), (Id, Id)>,
    /// Generic inputs and outputs, a bit for each component.
    used: [u128; 2],
    /// Of the outputs, those that a whole primitive has.
    for_primitives: u128,
    /// Where values are that other blocks use.
    variables: BTreeMap<Value, Id>,
    /// What the block that is written has so far.
    here: HashMap<Value, Id>,
    label: Id,
    constructs: Vec<Construct>,
    /// The number of the jump that is on its way out of several constructs. 0 is none.
    leaving: Id,
    /// A pixel program has inputs that a mesh program writes for whole primitives.
    reads_primitives: bool,
    /// Flush denormals with integer instructions, as the module's mode does not do it.
    flush_by_hand: bool,
    denormals: Denormals,
    /// The image and arguments of the load before this instruction, and the texel. Its components are loads of their own.
    texel: Option<((u16, Vec<Value>), Id)>,
    /// Last emitted multi-component texture sample result `(vec4_id, component_type)` in this block,
    /// shared across components of the same guest `TEX`/`TLD`/`TLD4`/`TXD` instruction.
    sample_cache: Option<SampleCacheEntry>,
    /// Per-block cache of `GLSL.std.450` `UnpackHalf2x16` results keyed by source `u32` SPIR-V id.
    unpack_half_cache: HashMap<Id, Id>,
    /// Bitmask of constant-buffer banks that have at least one dynamically indexed load.
    dynamic_cb_banks: u32,
    /// Storage buffer pointers that are written or atomically modified by this shader.
    written_ssbos: BTreeSet<Pointer>,
    /// Hoisted `(base_lo_aligned, base_hi)` constant-buffer loads for direct SSBO pointers in `self.early`.
    pointer_bases: HashMap<Pointer, (Id, Id)>,
    /// The number of the last meeting that a lane with more to do came to, and how often this one has met the others.
    meetings: Option<[Id; 2]>,
    /// The push constants of [`Rescaling`], and those with the render area's size.
    rescaling_words: Option<Id>,
    render_area: Option<Id>,
    reads_rescaling: bool,
    reads_render_area: bool,
    /// Unified 64-byte push constant block used when `host.bindless_bda` is true.
    unified_pushed: Option<Id>,
    /// Indices into `self.globals` of each resource's row-index `OpConstant` value word (1:1 with `self.resources`).
    bindless_row_consts: Vec<usize>,
    /// Indirect byte offset for each resource (1:1 with `self.resources`; `u32::MAX` unless an
    /// indirect `StorageBuffer`).
    resource_indirect_offsets: Vec<u32>,
    /// Handle program index for each resource (1:1 with `self.resources`; `u32::MAX` unless a
    /// computed-handle `Texture` or `Image`).
    resource_handle_programs: Vec<u32>,
    /// Global bindless sampler runtime array variable at `(Set 0, Binding 0)`.
    bindless_samplers: Option<Id>,
    /// Global bindless sampled-image runtime arrays at `(Set 0, Binding 1)`, keyed by `OpTypeImage` id.
    bindless_sampled_images: BTreeMap<Id, Id>,
    /// Global bindless storage-image runtime arrays at `(Set 0, Binding 2)`, keyed by `OpTypeImage` id.
    bindless_storage_images: BTreeMap<Id, Id>,
    /// In `bindless_bda` mode: `(img_val_id, samp_val_id)` loaded in `self.early` for each texture number.
    bindless_texture_slots: BTreeMap<u16, (Id, Id)>,
    /// In `bindless_bda` mode: `img_slot_id` loaded in `self.early` for each storage image number.
    bindless_image_slots: BTreeMap<u16, Id>,
    /// Read-only (`NonWritable`) buffer block struct types, keyed by `(array_op, words)`.
    read_only_blocks: HashMap<(u16, Vec<u32>), Id>,
    /// Reusable software HMMA helper functions keyed by `(depth, f32_acc)`.
    hmma_helpers: BTreeMap<(u8, bool), Id>,
    /// Last emitted HMMA vector result, shared across its output words.
    hmma_cache: Option<HmmaCacheEntry>,
    /// Whether this shader emits native `SPV_KHR_cooperative_matrix`.
    native_coop_matrix: bool,
}

/// What the inputs and outputs that the state decides hold.
#[derive(Default)]
pub struct Kinds {
    attributes: BTreeMap<u8, TexelKind>,
    targets: BTreeMap<u8, TexelKind>,
    /// Locations that a mesh program writes for whole primitives.
    of_primitives: BTreeSet<u8>,
    /// Places of components that a program reads and nothing writes.
    unwritten: BTreeSet<u8>,
    /// A vertex program's positions are pixels.
    position_is_in_pixels: bool,
    blit_constants: Option<BlitConstants>,
    /// Depth and stencil are tested before a pixel program runs.
    tests_early: bool,
    /// Locations that a vertex program writes times the position's w. 0 when it writes none of them, or no position.
    times_w: u32,
    /// A pixel program's inputs in proportion on the screen come from such outputs.
    undoes_w: bool,
    /// Of a colour that the pixel program has.
    alpha_test: Option<AlphaTest>,
    /// The first two colours are the sources of one target's blending.
    has_two_sources: bool,
    /// The bits of the size of a point that has no other.
    point_size: Option<u32>,
    is_y_negated: bool,
    /// Convert OpenGL `[-1, 1]` NDC depth to Vulkan `[0, 1]` when host lacks native NDC.
    converts_depth: bool,
    /// Quantize written fragment depth to 24-bit UNORM.
    quantizes_frag_depth_d24: bool,
}

impl Kinds {
    /// Asks for those that a program uses.
    pub fn of(stage: Stage, program: &Program, environment: &mut dyn Environment) -> Self {
        let is_pixel = stage == Stage::Fragment;
        let mut kinds = Self {
            tests_early: is_pixel && environment.tests_early(),
            undoes_w: is_pixel && environment.undoes_w(),
            has_two_sources: is_pixel && environment.has_two_sources(),
            point_size: environment
                .point_size()
                .filter(|_| matches!(stage, Stage::Vertex | Stage::Mesh)),
            is_y_negated: environment.is_y_negated(),
            position_is_in_pixels: stage == Stage::Vertex && environment.is_in_pixels(),
            blit_constants: BlitConstants::of(stage, program, environment),
            converts_depth: environment.converts_depth(),
            quantizes_frag_depth_d24: is_pixel && environment.quantizes_frag_depth_d24(),
            ..Self::default()
        };
        if kinds.has_two_sources {
            kinds.targets.extend([0, 1].map(|index| (index, environment.target(index.into()))));
        }
        let (mut written, mut has_position) = (0_u32, false);
        for &value in program.blocks.iter().flat_map(|block| &block.instructions) {
            match program.op(value) {
                Op::Attribute { place: place @ 32..160, .. } if stage == Stage::Vertex => {
                    let location = (place - 32) / 4;
                    if !environment.has_attribute(location.into()) {
                        kinds.unwritten.insert(place);
                        continue;
                    }
                    let ask = || environment.attribute(location.into());
                    kinds.attributes.entry(location).or_insert_with(ask);
                }
                Op::Attribute { place: place @ 32..160, .. } => {
                    let (location, component) = ((place - 32) / 4, (place - 32) % 4);
                    if !environment.is_written(location.into(), component.into()) {
                        kinds.unwritten.insert(place);
                    } else if environment.is_of_primitive(location.into()) {
                        kinds.of_primitives.insert(location);
                    }
                }
                Op::Export(Output::Attribute(28..=31)) => has_position = true,
                Op::Export(Output::Attribute(place @ 32..160)) => {
                    written |= 1 << ((place - 32) / 4)
                }
                Op::Export(Output::Color(place)) => {
                    let ask = || environment.target(u32::from(place / 4));
                    kinds.targets.entry(place / 4).or_insert_with(ask);
                }
                _ => {}
            }
        }
        // The w of a position that is not written is 1.
        if stage == Stage::Vertex && has_position {
            kinds.times_w = written & environment.times_w();
        }
        if is_pixel && kinds.targets.get(&0).is_none_or(|&kind| kind == TexelKind::Float) {
            kinds.alpha_test = environment.alpha_test();
        }
        kinds
    }
}

/// What a component of the position or an attribute is when a program does not write it: 0, 0, 0 and 1. after the reference.
fn unwritten(component: u32) -> u32 {
    if component == 3 { 1.0f32.to_bits() } else { 0 }
}

/// The instruction for an atomic operation that SPIR-V has as one, and 0 for the others.
fn simple_atomic(atomic: Atomic) -> u16 {
    match atomic {
        Atomic::Add => op::AtomicIAdd,
        Atomic::Min { signed: false } => op::AtomicUMin,
        Atomic::Min { signed: true } => op::AtomicSMin,
        Atomic::Max { signed: false } => op::AtomicUMax,
        Atomic::Max { signed: true } => op::AtomicSMax,
        Atomic::And => op::AtomicAnd,
        Atomic::Or => op::AtomicOr,
        Atomic::Xor => op::AtomicXor,
        Atomic::Exchange => op::AtomicExchange,
        Atomic::CompareExchange | Atomic::Increment | Atomic::Decrement | Atomic::FloatAdd => 0,
    }
}

/// Return tuple of `summarize` and `write`: `(translation, resource_indirect_offsets,
/// resource_handle_programs, resolved_handle_programs)`.
pub type SpirvOutput = (Translation, Vec<u32>, Vec<u32>, Vec<Vec<u32>>);

/// Canonical ordering shared by `summarize`, `patch_bindless_rows`, and `translate::collect_descriptors`.
fn resource_sort_key(
    resource: &Resource,
    indirect_offset: u32,
    handle_program: u32,
) -> (u8, u32, u32, bool, u32, Option<TextureKind>, bool, bool) {
    match *resource {
        Resource::ConstantBuffer { bank, .. } => (0, bank, 0, false, 0, None, false, false),
        Resource::StorageBuffer { bank, offset, .. } => {
            (1, bank, offset, indirect_offset != u32::MAX, indirect_offset, None, false, false)
        }
        Resource::Texture { bank, offset, kind: TextureKind::Buffer, .. } => (
            2,
            bank,
            offset,
            handle_program != u32::MAX,
            handle_program,
            Some(TextureKind::Buffer),
            false,
            false,
        ),
        Resource::Image { bank, offset, kind: TextureKind::Buffer, .. } => (
            3,
            bank,
            offset,
            handle_program != u32::MAX,
            handle_program,
            Some(TextureKind::Buffer),
            false,
            false,
        ),
        Resource::Texture { bank, offset, kind, depth, ms, .. } => {
            (4, bank, offset, handle_program != u32::MAX, handle_program, Some(kind), depth, ms)
        }
        Resource::Image { bank, offset, kind, .. } => {
            (5, bank, offset, handle_program != u32::MAX, handle_program, Some(kind), false, false)
        }
    }
}

/// Summarizes a program's resources and metadata without emitting SPIR-V instructions.
pub fn summarize(
    program: &Program,
    pointers: &BTreeMap<Value, Vec<Pointer>>,
    stage: Stage,
    kinds: &Kinds,
    (sizes, layout): (ComputeSizes, Layout),
    host: &HostProfile,
) -> Result<SpirvOutput, Error> {
    let is_mesh = matches!(stage, Stage::Task | Stage::Mesh);
    let samples = !program.textures.is_empty() || !program.images.is_empty();
    if !host.bindless_bda && (host.meshes_by_address && is_mesh) && samples {
        return Err(Error::Other("the host's task and mesh programs have no textures".into()));
    }
    if host.bindless_bda
        && (program.textures.iter().any(|t| t.kind == TextureKind::Buffer)
            || program.images.iter().any(|i| i.kind == TextureKind::Buffer))
    {
        return Err(Error::Other("bindless_bda does not support texel buffers".into()));
    }
    let ops = |mut is: Box<dyn FnMut(Op) -> bool>| {
        program
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|&value| is(program.op(value)))
    };
    let counts_lanes =
        ops(Box::new(|op| op.counts_lanes() && !(is_mesh && op == Op::Input(Input::Lane))));
    let needs_subgroup32 = counts_lanes && !stays_in_fours(program);
    let device_fences = ops(Box::new(|op| matches!(op, Op::Fence { workgroup: false })));
    if ops(Box::new(|op| op == Op::Input(Input::Convergence))) {
        return Err(Error::Other("the program looks into a convergence barrier".into()));
    }
    if ops(Box::new(|op| matches!(op, Op::ImageLoad { .. }))) && !host.formatless_reads {
        return Err(Error::Other("the host reads no image without its format".into()));
    }
    let mut ways = BTreeMap::new();
    for &value in program.blocks.iter().flat_map(|block| &block.instructions) {
        if let Op::Attribute { place: place @ 32..160, between, centroid } = program.op(value) {
            let input = (place - 32) / 4;
            if *ways.entry(input).or_insert((between, centroid)) != (between, centroid) {
                return Err(Error::Other(format!("input {input} is interpolated in two ways")));
            }
        }
    }
    let mut cbuf_sizes: BTreeMap<u8, u32> = BTreeMap::new();
    let mut ssbos: BTreeMap<Pointer, bool> = BTreeMap::new();
    let mut used_textures: BTreeSet<u16> = BTreeSet::new();
    let mut used_images: BTreeMap<u16, bool> = BTreeMap::new();
    let mut inputs = 0_u128;
    let mut outputs = 0_u128;
    let mut reads_point = false;
    let mut reads_rescaling = false;
    let mut reads_render_area = kinds.position_is_in_pixels;
    let rescalable = |kind: TextureKind| {
        matches!(kind, TextureKind::D2 | TextureKind::D2Array | TextureKind::D2Rect)
    };

    let mut note_cbuf = |bank: u8, known: Option<u32>| {
        let end = known.map_or(0x1_0000_u32, |off| (off & !3).saturating_add(4)).min(0x1_0000);
        let entry = cbuf_sizes.entry(bank).or_insert(0);
        *entry = (*entry).max(end);
    };

    for &value in program.blocks.iter().flat_map(|block| &block.instructions) {
        match program.op(value) {
            Op::LoadConstant { bank } => {
                if let Some(off) =
                    kinds.blit_constants.as_ref().and_then(|c| c.word(program, value))
                {
                    if matches!(off, 0 | 4 | 8 | 0xc | 0x10 | 0x14 | 0x58 | 0x5c) {
                        reads_render_area = true;
                    }
                } else {
                    let known = match program.op(program.arguments(value)[0]) {
                        Op::Const(off) => Some(off),
                        _ => None,
                    };
                    note_cbuf(bank, known);
                }
            }
            Op::Load { space: Space::Global, .. }
            | Op::Store { space: Space::Global, .. }
            | Op::Atomic { space: Space::Global, .. } => {
                let written = !matches!(program.op(value), Op::Load { .. });
                let addr = program.arguments(value)[0];
                if let Some(ptrs) = pointers.get(&addr) {
                    for &ptr in ptrs {
                        *ssbos.entry(ptr).or_insert(false) |= written;
                        if ptr.is_indirect() {
                            ssbos.entry(ptr.holder()).or_insert(false);
                        }
                        note_cbuf(ptr.bank, Some(ptr.offset));
                        note_cbuf(ptr.bank, Some(ptr.offset + 4));
                    }
                }
            }
            Op::Sample { texture, how, .. } => {
                used_textures.insert(texture);
                let kind = program.textures[usize::from(texture)].kind;
                if host.rescaling.is_some()
                    && (kind == TextureKind::D2Rect
                        || (matches!(how, Sampling::Texel | Sampling::TexelSample)
                            && rescalable(kind)))
                {
                    reads_rescaling = true;
                }
            }
            Op::TextureSize { texture, place } => {
                used_textures.insert(texture);
                if host.rescaling.is_some()
                    && place <= 1
                    && rescalable(program.textures[usize::from(texture)].kind)
                {
                    reads_rescaling = true;
                }
            }
            Op::TextureLevel { texture, .. } => {
                used_textures.insert(texture);
            }
            Op::ImageLoad { image, .. } => {
                used_images.entry(image).or_insert(false);
                if host.rescaling.is_some() && rescalable(program.images[usize::from(image)].kind) {
                    reads_rescaling = true;
                }
            }
            Op::ImageStore { image } | Op::ImageAtomic { image, .. } => {
                *used_images.entry(image).or_insert(false) = true;
            }
            Op::Attribute { place, .. } => {
                if (32..160).contains(&place) && !kinds.unwritten.contains(&place) {
                    inputs |= 1 << (place - 32);
                } else if matches!(place, 184 | 185) {
                    reads_point = true;
                } else if host.rescaling.is_some()
                    && stage == Stage::Fragment
                    && matches!(place, 28 | 29)
                {
                    reads_rescaling = true;
                }
            }
            Op::Export(Output::Attribute(place)) => {
                if (32..160).contains(&place) {
                    outputs |= 1 << (place - 32);
                } else if place == 27 && host.rescaling.is_some() {
                    reads_rescaling = true;
                }
            }
            Op::Export(Output::Color(place)) => {
                outputs |= 1 << place;
            }
            _ => {}
        }
    }
    if host.rescaling.is_some()
        && kinds.point_size.is_some()
        && matches!(stage, Stage::Vertex | Stage::Mesh)
    {
        reads_rescaling = true;
    }

    // Ensure every storage buffer referenced by a draw-time handle program is declared.
    for hp in &program.handle_programs {
        for &ptr in &hp.storage_refs {
            ssbos.entry(ptr).or_insert(false);
            if ptr.is_indirect() {
                ssbos.entry(ptr.holder()).or_insert(false);
            }
            note_cbuf(ptr.bank, Some(ptr.offset));
            note_cbuf(ptr.bank, Some(ptr.offset + 4));
        }
    }

    let mut keyed_resources: Vec<(Resource, u32, u32)> = Vec::new();
    for (bank, size) in cbuf_sizes {
        keyed_resources.push((
            Resource::ConstantBuffer { bank: bank.into(), size },
            u32::MAX,
            u32::MAX,
        ));
    }
    let mut sorted_ssbos: Vec<Pointer> = ssbos.keys().copied().collect();
    sorted_ssbos.sort_unstable_by_key(|p| (p.bank, p.offset, p.is_indirect(), p.indirect_offset));
    for &ptr in &sorted_ssbos {
        let written = ssbos[&ptr];
        keyed_resources.push((
            Resource::StorageBuffer { bank: ptr.bank.into(), offset: ptr.offset, written },
            ptr.indirect_offset,
            u32::MAX,
        ));
    }
    for number in used_textures {
        let t = program.textures[usize::from(number)];
        keyed_resources.push((
            Resource::Texture {
                bank: t.bank.into(),
                offset: t.offset.into(),
                count: 1,
                kind: t.kind,
                depth: t.depth,
                ms: t.ms,
            },
            u32::MAX,
            t.handle_program,
        ));
    }
    for (number, written) in used_images {
        let img = program.images[usize::from(number)];
        keyed_resources.push((
            Resource::Image {
                bank: img.bank.into(),
                offset: img.offset.into(),
                count: 1,
                kind: img.kind,
                written,
            },
            u32::MAX,
            img.handle_program,
        ));
    }
    keyed_resources.sort_unstable_by_key(|&(ref res, ind, hp)| resource_sort_key(res, ind, hp));
    let mut resources = Vec::with_capacity(keyed_resources.len());
    let mut resource_indirect_offsets = Vec::with_capacity(keyed_resources.len());
    let mut resource_handle_programs = Vec::with_capacity(keyed_resources.len());
    for (res, ind, hp) in keyed_resources {
        resources.push(res);
        resource_indirect_offsets.push(ind);
        resource_handle_programs.push(hp);
    }
    let resolved_handle_programs: Vec<Vec<u32>> = program
        .handle_programs
        .iter()
        .map(|hp| crate::handles::patch_storage_bindings(hp, &sorted_ssbos))
        .collect();
    let coherent_global = device_fences || program.coherent_global;
    let coherent_image = program.coherent_image;
    let has_f16_hmma = ops(Box::new(|op| matches!(op, Op::Hmma { f32_acc: false, .. })));
    let has_f32_hmma = ops(Box::new(|op| matches!(op, Op::Hmma { f32_acc: true, .. })));
    let uses_cooperative_matrix = host.cooperative_matrix == Some([16, 8, 16])
        && stage == Stage::Compute
        && sizes.workgroup[0] != 0
        && sizes.workgroup[0].is_multiple_of(32)
        && !coherent_global
        && !coherent_image
        && has_f16_hmma
        && !has_f32_hmma;

    let primitive_outputs = if stage == Stage::Mesh {
        let (mesh_out, prim_out) = layout.generic_outputs();
        outputs |= mesh_out;
        prim_out
    } else {
        0
    };

    Ok((
        Translation {
            spirv: Vec::new(),
            resources,
            outputs,
            first_row: (host.bindless_bda || (host.meshes_by_address && is_mesh)).then_some(
                if host.bindless_bda {
                    host.bindless_first_row
                } else if stage == Stage::Task {
                    TASK_ROW
                } else {
                    0
                },
            ),
            reads_point,
            primitive_outputs,
            inputs,
            needs_subgroup32,
            reads_rescaling,
            reads_render_area,
            unstructured_blocks: 0,
            coherent_global,
            coherent_image,
            uses_cooperative_matrix,
        },
        resource_indirect_offsets,
        resource_handle_programs,
        resolved_handle_programs,
    ))
}

/// Writes a program.
pub fn write(
    program: &Program,
    pointers: &BTreeMap<Value, Vec<Pointer>>,
    stage: Stage,
    set: u32,
    kinds: &Kinds,
    (sizes, layout): (ComputeSizes, Layout),
    host: &HostProfile,
) -> Result<SpirvOutput, Error> {
    let mut dynamic_cb_banks = 0u32;
    let mut written_ssbos = BTreeSet::new();
    for block in &program.blocks {
        for &value in &block.instructions {
            match program.op(value) {
                Op::LoadConstant { bank }
                    if !matches!(program.op(program.arguments(value)[0]), Op::Const(_))
                        && u32::from(bank) < 32 =>
                {
                    dynamic_cb_banks |= 1u32 << bank;
                }
                Op::Store { space: Space::Global, .. }
                | Op::Atomic { space: Space::Global, .. } => {
                    let addr = program.arguments(value)[0];
                    if let Some(ptrs) = pointers.get(&addr) {
                        written_ssbos.extend(ptrs.iter().copied());
                    }
                }
                _ => {}
            }
        }
    }
    let writer = Writer {
        program,
        pointers,
        host,
        stage,
        set,
        kinds,
        sizes,
        layout,
        next: 1,
        head: Vec::new(),
        modes: Vec::new(),
        decorations: Vec::new(),
        globals: Vec::new(),
        helpers: Vec::new(),
        code: Vec::new(),
        shared: HashMap::new(),
        extended: 0,
        main: 0,
        inputs: BTreeMap::new(),
        resources: Vec::new(),
        banks: BTreeMap::new(),
        buffers: BTreeMap::new(),
        table: None,
        sizes_of: HashMap::new(),
        address_words_of: HashMap::new(),
        early: Vec::new(),
        early_at: 0,
        variables: BTreeMap::new(),
        words: BTreeMap::new(),
        others: Vec::new(),
        position_out: None,
        textures: BTreeMap::new(),
        images: BTreeMap::new(),
        attributes: BTreeMap::new(),
        outputs: BTreeMap::new(),
        used: [0; 2],
        for_primitives: 0,
        here: HashMap::new(),
        label: 0,
        constructs: Vec::new(),
        leaving: 0,
        reads_primitives: !kinds.of_primitives.is_empty(),
        flush_by_hand: false,
        denormals: Denormals::new(program, stage),
        texel: None,
        sample_cache: None,
        unpack_half_cache: HashMap::new(),
        dynamic_cb_banks,
        written_ssbos,
        pointer_bases: HashMap::new(),
        meetings: None,
        rescaling_words: None,
        render_area: None,
        reads_rescaling: false,
        reads_render_area: false,
        unified_pushed: None,
        bindless_row_consts: Vec::new(),
        resource_indirect_offsets: Vec::new(),
        resource_handle_programs: Vec::new(),
        bindless_samplers: None,
        bindless_sampled_images: BTreeMap::new(),
        bindless_storage_images: BTreeMap::new(),
        bindless_texture_slots: BTreeMap::new(),
        bindless_image_slots: BTreeMap::new(),
        read_only_blocks: HashMap::new(),
        hmma_helpers: BTreeMap::new(),
        hmma_cache: None,
        native_coop_matrix: false,
    };
    writer.module()
}

/// Whether all that lanes do together is to read from the lane with their number xor 1, 2 or 3. Then a host's group of lanes can
/// have any size from four.
fn stays_in_fours(program: &Program) -> bool {
    let is_lane = |value: Value| program.op(value) == Op::Input(Input::Lane);
    let is_near = |value: Value| {
        let arguments = program.arguments(value);
        program.op(value) == Op::Xor
            && is_lane(arguments[0])
            && matches!(program.op(arguments[1]), Op::Const(0..=3))
    };
    program.blocks.iter().flat_map(|block| &block.instructions).all(|&value| {
        let arguments = program.arguments(value);
        match program.op(value) {
            Op::Shuffle => {
                is_near(arguments[1]) && !is_lane(arguments[0]) && !is_near(arguments[0])
            }
            Op::Input(Input::Lane) => true,
            op if op.counts_lanes() => false,
            _ => is_near(value) || !arguments.iter().any(|&one| is_lane(one) || is_near(one)),
        }
    })
}

impl Writer<'_> {
    fn id(&mut self) -> Id {
        self.next += 1;
        self.next - 1
    }

    fn global(&mut self, code: u16, words: &[u32]) -> Id {
        if let Some(&id) = self.shared.get(&(code, words.to_vec())) {
            return id;
        }
        let id = self.id();
        let mut all = vec![id];
        all.extend_from_slice(words);
        if (op::ConstantTrue..=op::ConstantComposite).contains(&code) || code == op::Undef {
            // A constant's or undef's type stands before its number.
            all.swap(0, 1);
        }
        put(&mut self.globals, code, &all);
        self.shared.insert((code, words.to_vec()), id);
        id
    }

    fn int(&mut self) -> Id {
        self.global(op::TypeInt, &[32, 0])
    }
    fn float(&mut self) -> Id {
        self.global(op::TypeFloat, &[32])
    }
    fn truth(&mut self) -> Id {
        self.global(op::TypeBool, &[])
    }
    fn number(&mut self, value: u32) -> Id {
        let int = self.int();
        self.global(op::Constant, &[int, value])
    }
    fn pointer(&mut self, class: u32, to: Id) -> Id {
        self.global(op::TypePointer, &[class, to])
    }

    /// An instruction with a result.
    fn emit(&mut self, code: u16, kind: Id, words: &[u32]) -> Id {
        let id = self.id();
        let mut all = vec![kind, id];
        all.extend_from_slice(words);
        put(&mut self.code, code, &all);
        id
    }
    fn plain(&mut self, code: u16, words: &[u32]) {
        put(&mut self.code, code, words);
    }
    fn on_ints(&mut self, code: u16, words: &[u32]) -> Id {
        let int = self.int();
        self.emit(code, int, words)
    }
    fn on_truths(&mut self, code: u16, words: &[u32]) -> Id {
        let truth = self.truth();
        self.emit(code, truth, words)
    }
    fn library(&mut self, kind: Id, function: u32, words: &[u32]) -> Id {
        let mut all = vec![self.extended, function];
        all.extend_from_slice(words);
        self.emit(op::ExtInst, kind, &all)
    }
    fn start(&mut self, label: Id) {
        put(&mut self.code, op::Label, &[label]);
        self.label = label;
    }
    fn branch(&mut self, to: Id) {
        self.plain(op::Branch, &[to]);
    }

    fn is_by_address(&self) -> bool {
        self.host.bindless_bda
            || (self.host.meshes_by_address && matches!(self.stage, Stage::Task | Stage::Mesh))
    }

    /// The first row of the program's resources in the table.
    fn first_row(&self) -> u32 {
        if self.host.bindless_bda {
            self.host.bindless_first_row
        } else if self.stage == Stage::Task {
            TASK_ROW
        } else {
            0
        }
    }

    /// Unified 64-byte PushConstant block for `bindless_bda` shaders:
    ///   offset  0: rescaling_textures: uint[4]
    ///   offset 16: rescaling_images:   uint[2]
    ///   offset 24: down_factor:        float
    ///   offset 32: render_area:        vec4<float>
    ///   offset 48: draw_table_bda:     uvec2
    pub(super) fn unified_pushed_var(&mut self) -> Id {
        if let Some(variable) = self.unified_pushed {
            return variable;
        }
        let (int, float) = (self.int(), self.float());
        let [textures, images] = [4u32, 2u32].map(|count| {
            let count = self.number(count);
            let array = self.id();
            put(&mut self.globals, op::TypeArray, &[array, int, count]);
            put(&mut self.decorations, op::Decorate, &[array, 6, 4]);
            array
        });
        let vec4_f = self.global(op::TypeVector, &[float, 4]);
        let uvec2 = self.global(op::TypeVector, &[int, 2]);
        let block = self.id();
        put(&mut self.globals, op::TypeStruct, &[block, textures, images, float, vec4_f, uvec2]);
        put(&mut self.decorations, op::Decorate, &[block, 2]);
        for (member, offset) in [(0u32, 0u32), (1, 16), (2, 24), (3, 32), (4, 48)] {
            put(&mut self.decorations, op::MemberDecorate, &[block, member, 35, offset]);
        }
        let variable = self.pushed(block);
        self.unified_pushed = Some(variable);
        variable
    }

    fn module(mut self) -> Result<SpirvOutput, Error> {
        let samples = !self.program.textures.is_empty() || !self.program.images.is_empty();
        if !self.host.bindless_bda && self.is_by_address() && samples {
            let text = "the host's task and mesh programs have no textures";
            return Err(Error::Other(text.into()));
        }
        if self.host.bindless_bda
            && (self.program.textures.iter().any(|t| t.kind == TextureKind::Buffer)
                || self.program.images.iter().any(|i| i.kind == TextureKind::Buffer))
        {
            return Err(Error::Other("bindless_bda does not support texel buffers".into()));
        }
        self.extended = self.id();
        self.main = self.id();
        let flushes: BTreeSet<bool> = self
            .program
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|&value| self.program.op(value).flushes())
            .collect();
        let ops = |mut is: Box<dyn FnMut(Op) -> bool>| {
            let blocks = self.program.blocks.iter();
            blocks.flat_map(|block| &block.instructions).any(|&value| is(self.program.op(value)))
        };
        // A mesh workgroup is one group of lanes, so a lane's number is its number in the workgroup.
        let is_mesh = matches!(self.stage, Stage::Task | Stage::Mesh);
        let counts_lanes =
            ops(Box::new(|op| op.counts_lanes() && !(is_mesh && op == Op::Input(Input::Lane))));
        let needs_subgroup32 = counts_lanes && !stays_in_fours(self.program);
        let device_fences = ops(Box::new(|op| matches!(op, Op::Fence { workgroup: false })));
        if ops(Box::new(|op| op == Op::Input(Input::Convergence))) {
            let text = "the program looks into a convergence barrier";
            return Err(Error::Other(text.into()));
        }
        let demotes = ops(Box::new(|op| op == Op::Discard));
        let quads = ops(Box::new(|op| matches!(op, Op::Quad(_))));
        let instances = ops(Box::new(|op| matches!(op, Op::Attribute { place: INSTANCE, .. })));
        let queries =
            ops(Box::new(|op| matches!(op, Op::TextureSize { .. } | Op::TextureLevel { .. })));
        let gathers = |op| matches!(op, Op::Sample { how: Sampling::Gather(_), .. });
        let has_rect = self.program.textures.iter().any(|t| t.kind == TextureKind::D2Rect);
        let queries = queries || has_rect || self.host.blurred_edges && ops(Box::new(gathers));
        let loads = ops(Box::new(|op| matches!(op, Op::ImageLoad { .. })));
        if loads && !self.host.formatless_reads {
            let text = "the host reads no image without its format";
            return Err(Error::Other(text.into()));
        }
        // Hosts interpolate all components of a location in one way.
        let mut ways = BTreeMap::new();
        for &value in self.program.blocks.iter().flat_map(|block| &block.instructions) {
            if let Op::Attribute { place: place @ 32..160, between, centroid } =
                self.program.op(value)
            {
                let input = (place - 32) / 4;
                if *ways.entry(input).or_insert((between, centroid)) != (between, centroid) {
                    let text = format!("input {input} is interpolated in two ways");
                    return Err(Error::Other(text));
                }
            }
        }
        let coherent_global = device_fences || self.program.coherent_global;
        let coherent_image = self.program.coherent_image;
        self.native_coop_matrix = self.uses_native_coop_matrix(coherent_global, coherent_image);
        let depth = ops(Box::new(|op| op == Op::Export(Output::Depth)));
        self.declare(&flushes, [counts_lanes, demotes, quads, depth, instances, queries]);

        let void = self.global(op::TypeVoid, &[]);
        let kind = self.global(op::TypeFunction, &[void]);
        // The body is a function where something follows it, so that lanes that ended early do that, too.
        let has_epilogue = is_mesh || self.has_drawing_epilogue();
        let body = if has_epilogue { self.id() } else { self.main };
        self.plain(op::Function, &[void, body, 0, kind]);
        let entry = self.id();
        self.start(entry);
        self.declare_variables();
        self.declare_outputs();
        self.early_at = self.code.len();
        if ops(Box::new(|op| op == Op::Meet)) {
            self.declare_meetings();
        }

        let mut unstructured_blocks = 0;
        if let Some(nodes) = structure(self.program) {
            if self.nodes(&nodes, &[])? {
                return Err(Error::Other("a way through the program has no end".into()));
            }
        } else {
            if counts_lanes {
                let text = "lanes work together in control flow without structure";
                return Err(Error::Other(text.into()));
            }
            unstructured_blocks = self.program.blocks.len() as u32;
            self.dispatch()?;
        }
        // Ensure every storage buffer (and its pointer constant buffer) referenced by a draw-time
        // handle program is declared, matching `summarize` even if dead-code elimination removed
        // the shader's own load.
        let handle_ptrs: Vec<Pointer> = self
            .program
            .handle_programs
            .iter()
            .flat_map(|hp| hp.storage_refs.iter().copied())
            .collect();
        for ptr in handle_ptrs {
            self.storage_var(ptr, false);
            if ptr.is_indirect() {
                self.storage_var(ptr.holder(), false);
            }
            self.ensure_constant_bank(ptr.bank, (ptr.offset & !3).saturating_add(8));
        }
        self.plain(op::FunctionEnd, &[]);
        let early = std::mem::take(&mut self.early);
        self.code.splice(self.early_at..self.early_at, early);
        if !self.host.bindless_bda
            && self.is_by_address()
            && self.resources.len() > TASK_ROW as usize
        {
            return Err(Error::Other("a task or mesh program has too many buffers".into()));
        }
        if self.host.bindless_bda {
            self.patch_bindless_rows();
        }
        if has_epilogue {
            let main = self.main;
            self.plain(op::Function, &[void, main, 0, kind]);
            let entry = self.id();
            self.start(entry);
            if is_mesh {
                self.prologue();
            }
            self.emit(op::FunctionCall, void, &[body]);
            if is_mesh {
                self.epilogue();
            } else {
                self.drawing_epilogue();
            }
            if self.stage != Stage::Task {
                self.plain(op::Return, &[]);
            }
            self.plain(op::FunctionEnd, &[]);
        }

        if coherent_global && self.is_by_address() {
            let int = self.int();
            let block = self.buffer_type(int, op::TypeRuntimeArray, 4, &[]);
            put(&mut self.decorations, op::MemberDecorate, &[block, 0, 23]);
        } else if coherent_global {
            for &variable in self.buffers.values() {
                put(&mut self.decorations, op::Decorate, &[variable, 23]);
            }
        }
        if coherent_image {
            if self.host.bindless_bda {
                for &variable in self.bindless_storage_images.values() {
                    put(&mut self.decorations, op::Decorate, &[variable, 23]);
                }
            } else {
                for &variable in self.images.values() {
                    put(&mut self.decorations, op::Decorate, &[variable, 23]);
                }
            }
        }
        let model = match self.stage {
            Stage::Vertex => 0,
            Stage::Fragment => 4,
            Stage::Task => 5364,
            Stage::Mesh => 5365,
            _ => 5,
        };
        let mut entry = vec![model, self.main];
        entry.extend(text("main"));
        entry.extend(self.inputs.values());
        entry.extend(self.attributes.values().map(|(variable, _)| variable));
        entry.extend(self.outputs.values().map(|(variable, _)| variable));
        // From version 1.4 on, an entry point lists all variables. The extension for mesh programs needs that version.
        let needs_mesh = is_mesh || self.reads_primitives;
        let needs_1_4 = needs_mesh || self.host.bindless_bda || self.native_coop_matrix;
        if needs_1_4 {
            entry.extend(&self.others);
        }
        let version = if needs_1_4 { 0x0001_0400 } else { 0x0001_0300 };
        put(&mut self.head, op::EntryPoint, &entry);
        let mut spirv = vec![0x0723_0203, version, 0, self.next, 0];
        for section in
            [&self.head, &self.modes, &self.decorations, &self.globals, &self.helpers, &self.code]
        {
            spirv.extend_from_slice(section);
        }
        let first_row = self.is_by_address().then(|| self.first_row());
        let uses_cooperative_matrix = self.native_coop_matrix;
        let mut sorted_ssbos: Vec<Pointer> = self
            .resources
            .iter()
            .zip(&self.resource_indirect_offsets)
            .filter_map(|(r, &ind)| match *r {
                Resource::StorageBuffer { bank, offset, .. } => {
                    Some(Pointer { bank: bank as u8, offset, indirect_offset: ind })
                }
                _ => None,
            })
            .collect();
        sorted_ssbos
            .sort_unstable_by_key(|p| (p.bank, p.offset, p.is_indirect(), p.indirect_offset));
        let resolved_handle_programs: Vec<Vec<u32>> = self
            .program
            .handle_programs
            .iter()
            .map(|hp| crate::handles::patch_storage_bindings(hp, &sorted_ssbos))
            .collect();
        Ok((
            Translation {
                spirv,
                first_row,
                resources: self.resources,
                unstructured_blocks,
                needs_subgroup32,
                inputs: self.used[0],
                outputs: self.used[1],
                primitive_outputs: self.for_primitives,
                reads_point: self.attributes.contains_key(&184),
                reads_rescaling: self.reads_rescaling,
                reads_render_area: self.reads_render_area,
                coherent_global,
                coherent_image,
                uses_cooperative_matrix,
            },
            self.resource_indirect_offsets,
            self.resource_handle_programs,
            resolved_handle_programs,
        ))
    }

    /// Barrier memory semantics; adds `MakeAvailable | MakeVisible` under the Vulkan memory model.
    fn barrier_semantics(&mut self, base: u32) -> Id {
        self.number(if self.native_coop_matrix { base | 0x6000 } else { base })
    }

    /// Waits for the whole workgroup. Acquires and releases, for buffers, shared memory, and images.
    fn wait(&mut self) {
        let (workgroup, how) = (self.number(2), self.barrier_semantics(0x948));
        self.plain(op::ControlBarrier, &[workgroup, workgroup, how]);
    }

    fn declare_meetings(&mut self) {
        let (int, zero) = (self.int(), self.number(0));
        let [last, own] = [WORKGROUP, PRIVATE].map(|class| {
            let kind = self.pointer(class, int);
            let variable = self.id();
            put(&mut self.globals, op::Variable, &[kind, variable, class]);
            variable
        });
        self.others.extend([last, own]);
        self.meetings = Some([last, own]);
        let (workgroup, relaxed) = (self.number(2), zero);
        self.plain(op::Store, &[own, zero]);
        self.plain(op::AtomicStore, &[last, workgroup, relaxed, zero]);
        self.wait();
    }

    /// Waits for the whole workgroup, and says whether one of its lanes has more to do. Those write the meeting's number before
    /// they wait. Behind it there is that number or, from lanes that are faster, a later one, and an earlier one if there are none.
    fn meet(&mut self, more: Id) -> Id {
        let [last, own] = self.meetings.expect("it was declared");
        let (int, zero, one, workgroup) =
            (self.int(), self.number(0), self.number(1), self.number(2));
        let before = self.emit(op::Load, int, &[own]);
        let number = self.on_ints(op::IAdd, &[before, one]);
        self.plain(op::Store, &[own, number]);
        let said = self.on_ints(op::Select, &[more, number, zero]);
        self.emit(op::AtomicUMax, int, &[last, workgroup, zero, said]);
        self.wait();
        let last = self.emit(op::AtomicLoad, int, &[last, workgroup, zero]);
        let nobody = self.on_truths(op::ULessThan, &[last, number]);
        self.on_truths(op::LogicalNot, &[nobody])
    }

    /// Capabilities and modes. The mode for denormals follows what the instructions say. Where they do not agree,
    /// somebody can see it and the floats have to be exact, or the host has no such mode, flushing is done by hand.
    fn declare(&mut self, flushes: &BTreeSet<bool>, uses: [bool; 6]) {
        let [counts_lanes, demotes, quads, depth, instances, queries] = uses;
        let mut capabilities = vec![1];
        let kinds = self.program.textures.iter().map(|texture| texture.kind);
        let kinds: Vec<TextureKind> = kinds.collect();
        if kinds.iter().any(|kind| matches!(kind, TextureKind::D1 | TextureKind::D1Array)) {
            capabilities.push(43);
        }
        if kinds.contains(&TextureKind::CubeArray) {
            capabilities.push(45);
        }
        if kinds.contains(&TextureKind::Buffer) {
            // SampledBuffer
            capabilities.push(46);
        }
        if queries {
            capabilities.push(50);
        }
        let images = &self.program.images;
        if images.iter().any(|image| matches!(image.kind, TextureKind::D1 | TextureKind::D1Array)) {
            capabilities.push(44);
        }
        if images.iter().any(|image| image.kind == TextureKind::Buffer) {
            // ImageBuffer
            capabilities.push(47);
        }
        let instructions = self.program.blocks.iter().flat_map(|block| &block.instructions);
        let uses = |wanted: fn(Op) -> bool| {
            instructions.clone().any(|&value| wanted(self.program.op(value)))
        };
        if uses(|op| matches!(op, Op::Sample { how: Sampling::GatherPtp { .. }, .. })) {
            // ImageGatherExtended (ConstOffsets)
            capabilities.push(25);
        }
        if uses(|op| matches!(op, Op::Export(Output::Attribute(176..=183)))) {
            // ClipDistance
            capabilities.push(32);
        }
        if uses(|op| op == Op::Input(Input::SampleId)) {
            // SampleRateShading
            capabilities.push(35);
        }
        let uses_frag_prim_or_layer = self.stage == Stage::Fragment
            && uses(|op| matches!(op, Op::Attribute { place: 24 | 25, .. }));
        if uses_frag_prim_or_layer {
            // Geometry capability for Fragment PrimitiveId / Layer BuiltIns
            capabilities.push(2);
        }
        let uses_viewport = uses(|op| {
            matches!(op, Op::Attribute { place: 26, .. } | Op::Export(Output::Attribute(26)))
        });
        if uses_viewport {
            // MultiViewport
            capabilities.push(57);
        }
        let uses_vs_layer_or_viewport = self.stage == Stage::Vertex
            && uses(|op| matches!(op, Op::Export(Output::Attribute(25 | 26))));
        if uses_vs_layer_or_viewport {
            // ShaderViewportIndexLayerEXT
            capabilities.push(5254);
        }
        // Without a format, for reads and for writes.
        if uses(|op| matches!(op, Op::ImageLoad { .. })) {
            capabilities.push(55);
        }
        if uses(|op| matches!(op, Op::ImageStore { .. })) {
            capabilities.push(56);
        }
        let demotes_ext = demotes && self.host.demote_to_helper;
        if demotes_ext {
            capabilities.push(5379);
        }
        let draw_parameters = instances && !self.host.vertex_instance_id;
        if draw_parameters {
            capabilities.push(4427);
        }
        if quads {
            capabilities.extend([61, 68]);
        }
        let is_mesh = matches!(self.stage, Stage::Task | Stage::Mesh);
        if is_mesh || self.reads_primitives {
            capabilities.push(5283);
        }
        if self.is_by_address() {
            capabilities.push(5347);
        }
        let uses_bindless_textures = self.host.bindless_bda && !self.program.textures.is_empty();
        let uses_bindless_images = self.host.bindless_bda && !self.program.images.is_empty();
        if uses_bindless_textures {
            // ShaderSampledImageArrayDynamicIndexing
            capabilities.push(22);
        }
        if uses_bindless_images {
            // ShaderStorageImageArrayDynamicIndexing
            capabilities.push(24);
        }
        if uses_bindless_textures || uses_bindless_images {
            // RuntimeDescriptorArray (SPV_EXT_descriptor_indexing)
            capabilities.push(5302);
        }
        if counts_lanes {
            // Groups: their numbers, votes, arithmetic, ballots and shuffles.
            capabilities.extend([61, 62, 63, 64, 65]);
            if self.host.warp_size_potentially_larger_than_guest {
                // GroupNonUniformClustered (67) for 32-lane clustered reductions on Wave64.
                capabilities.push(67);
            }
        }
        if self.native_coop_matrix {
            // Float16 (9), VulkanMemoryModel (5345), VulkanMemoryModelDeviceScope (5346), CooperativeMatrixKHR (6022).
            capabilities.extend([9, 5345, 5346, 6022]);
        }
        let mut modes: Vec<Vec<u32>> = Vec::new();
        let program = self.program;
        let mut values = program.blocks.iter().flat_map(|block| &block.instructions);
        let all_may_flush = values.all(|&value| {
            program.op(value).flushes() != Some(false) || self.denormals.may_flush(program, value)
        });
        let only_flushes = flushes.contains(&true) && (all_may_flush || !self.host.exact_floats);
        if only_flushes && self.host.denormals_flushed {
            capabilities.push(4465);
            modes.push(vec![4460, 32]);
        } else {
            self.flush_by_hand = flushes.contains(&true);
            if !flushes.is_empty() && self.host.denormals_kept {
                capabilities.push(4464);
                modes.push(vec![4459, 32]);
            }
        }
        if !flushes.is_empty() && self.host.special_floats_kept {
            capabilities.push(4466);
            modes.push(vec![4461, 32]);
        }
        let mut emitted_caps = BTreeSet::new();
        for &capability in &capabilities {
            if emitted_caps.insert(capability) {
                put(&mut self.head, op::Capability, &[capability]);
            }
        }
        if !modes.is_empty() {
            put(&mut self.head, op::Extension, &text("SPV_KHR_float_controls"));
        }
        if draw_parameters {
            put(&mut self.head, op::Extension, &text("SPV_KHR_shader_draw_parameters"));
        }
        if uses_vs_layer_or_viewport {
            put(&mut self.head, op::Extension, &text("SPV_EXT_shader_viewport_index_layer"));
        }
        if demotes_ext {
            put(&mut self.head, op::Extension, &text("SPV_EXT_demote_to_helper_invocation"));
        }
        if is_mesh || self.reads_primitives {
            put(&mut self.head, op::Extension, &text("SPV_EXT_mesh_shader"));
        }
        if self.is_by_address() {
            put(&mut self.head, op::Extension, &text("SPV_KHR_physical_storage_buffer"));
        }
        if uses_bindless_textures || uses_bindless_images {
            put(&mut self.head, op::Extension, &text("SPV_EXT_descriptor_indexing"));
        }
        if self.native_coop_matrix {
            put(&mut self.head, op::Extension, &text("SPV_KHR_cooperative_matrix"));
            put(&mut self.head, op::Extension, &text("SPV_KHR_vulkan_memory_model"));
        }
        let mut import = vec![self.extended];
        import.extend(text("GLSL.std.450"));
        put(&mut self.head, op::ExtInstImport, &import);
        let addresses = if self.is_by_address() { 5348 } else { 0 };
        let memory_model = if self.native_coop_matrix { 3 } else { 1 };
        put(&mut self.head, op::MemoryModel, &[addresses, memory_model]);
        let [x, y, z] = self.sizes.workgroup.map(|size| size.max(1));
        match self.stage {
            Stage::Compute => modes.push(vec![17, x, y, z]),
            Stage::Task => modes.push(vec![17, self.layout.threads, 1, 1]),
            Stage::Mesh => {
                modes.push(vec![17, self.layout.threads, 1, 1]);
                modes.extend(self.layout.modes());
            }
            // The first row is the upper one.
            Stage::Fragment => modes.push(vec![7]),
            _ => {}
        }
        if depth {
            modes.push(vec![12]);
        }
        if self.kinds.tests_early {
            modes.push(vec![9]);
        }
        for mode in modes {
            let mut words = vec![self.main];
            words.extend(mode);
            put(&mut self.modes, op::ExecutionMode, &words);
        }
    }

    /// The offset of a word in a constant buffer as a multiple of 16 that is not known, and a number.
    fn row_of(&self, load: Value) -> Option<(Value, u32)> {
        if !matches!(self.program.op(load), Op::LoadConstant { .. }) {
            return None;
        }
        let (start, more) = split(self.program, self.program.arguments(load)[0]);
        start.filter(|&start| low_zeros(self.program, start) >= 4).map(|start| (start, more))
    }

    fn declare_variables(&mut self) {
        let program = self.program;
        let mut home = vec![usize::MAX; program.instructions.len()];
        for (at, block) in program.blocks.iter().enumerate() {
            for &value in &block.instructions {
                home[value.index()] = at;
            }
        }
        let mut shared = BTreeSet::new();
        for (at, block) in program.blocks.iter().enumerate() {
            for &value in &block.instructions {
                if matches!(program.op(value), Op::Phi { .. }) {
                    shared.insert(value);
                    for (&argument, &from) in program.arguments(value).iter().zip(&block.from) {
                        if home[argument.index()] != from {
                            shared.insert(argument);
                        }
                    }
                } else {
                    let elsewhere = |v: &&Value| home[v.index()] != at;
                    shared.extend(program.arguments(value).iter().filter(elsewhere));
                    if let Some((start, _)) = self.row_of(value) {
                        shared.extend(Some(&start).filter(elsewhere));
                    }
                }
            }
            if let End::Branch(condition, ..) = block.end
                && home[condition.index()] != at
            {
                shared.insert(condition);
            }
        }
        // These stand in for other arguments.
        if let Some(constants) = &self.kinds.blit_constants {
            shared.extend(constants.without_bias.values());
        }
        shared.retain(|&value| !matches!(program.op(value), Op::Const(_) | Op::Bool(_)));
        let (int, truth) = (self.int(), self.truth());
        for value in shared {
            let kind = if program.op(value).is_truth() { truth } else { int };
            let kind = self.pointer(FUNCTION, kind);
            let variable = self.emit(op::Variable, kind, &[FUNCTION]);
            self.variables.insert(value, variable);
        }
        let kind = self.pointer(FUNCTION, int);
        self.leaving = self.emit(op::Variable, kind, &[FUNCTION]);
        let (leaving, zero) = (self.leaving, self.number(0));
        self.plain(op::Store, &[leaving, zero]);
    }

    fn value(&mut self, value: Value) -> Id {
        match self.program.op(value) {
            Op::Const(number) => return self.number(number),
            Op::Bool(truth) => {
                let code = if truth { op::ConstantTrue } else { op::ConstantFalse };
                let kind = self.truth();
                return self.global(code, &[kind]);
            }
            _ => {}
        }
        if let Some(&id) = self.here.get(&value) {
            return id;
        }
        let kind = if self.program.op(value).is_truth() { self.truth() } else { self.int() };
        let variable = self.variables[&value];
        let id = self.emit(op::Load, kind, &[variable]);
        self.here.insert(value, id);
        id
    }

    // Control flow. Each of these says whether the block that is open at its end can be reached.

    fn nodes(&mut self, nodes: &[Node], follow: &[Target]) -> Result<bool, Error> {
        for (at, node) in nodes.iter().enumerate() {
            let last = at + 1 == nodes.len();
            let open = match node {
                Node::Code(block) => {
                    self.block(*block)?;
                    true
                }
                Node::Edge(from, to) => {
                    self.edge(*from, *to);
                    true
                }
                Node::Exit => {
                    self.plain(op::Return, &[]);
                    false
                }
                Node::Jump(target) => {
                    let falls = last && follow.contains(target);
                    if !falls {
                        self.jump(*target)?;
                    }
                    falls
                }
                Node::If(block, yes, no) => {
                    let End::Branch(condition, ..) = self.program.blocks[*block].end else {
                        unreachable!("only a branch has two ways");
                    };
                    let follow = following(follow, last, None);
                    let condition = self.value(condition);
                    let [then, other, merge] = [self.id(), self.id(), self.id()];
                    self.plain(op::SelectionMerge, &[merge, 0]);
                    self.plain(op::BranchConditional, &[condition, then, other]);
                    let kept = self.here.clone();
                    let mut open = false;
                    for (label, nodes) in [(then, yes), (other, no)] {
                        self.start(label);
                        self.here.clone_from(&kept);
                        if self.nodes(nodes, &follow)? {
                            self.branch(merge);
                            open = true;
                        }
                    }
                    self.here.clear();
                    self.merge(merge, open)
                }
                Node::Before { block, body, leaves } => {
                    let follow = following(follow, last, Some(Target::Behind(*block)));
                    if *leaves {
                        self.can_leave(body, &follow)?
                    } else {
                        self.nodes(body, &follow)?
                    }
                }
                Node::Loop { block, body, turns } => {
                    let follow = following(follow, last, None);
                    let [head, inside, again, merge] = [self.id(), self.id(), self.id(), self.id()];
                    self.branch(head);
                    self.start(head);
                    self.here.clear();
                    self.plain(op::LoopMerge, &[merge, again, 0]);
                    self.branch(inside);
                    self.start(inside);
                    self.enter(&follow, merge);
                    // Only the body's end goes to `again`. Mesa 25.0's compiler for Intel merges an exit at that end into
                    // the loop's last instruction, and then a way back from elsewhere ends the loop.
                    let back = [Target::Again(*block)];
                    let open = if *turns {
                        self.can_leave(body, &back)?
                    } else {
                        self.nodes(body, &back)?
                    };
                    if open {
                        self.branch(again);
                    }
                    self.start(again);
                    self.branch(head);
                    self.leave(false)?
                }
            };
            if !open {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Nodes in a switch with one way, which can be left from inside of other constructs.
    fn can_leave(&mut self, nodes: &[Node], follow: &[Target]) -> Result<bool, Error> {
        let (merge, only, zero) = (self.id(), self.id(), self.number(0));
        self.enter(follow, merge);
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::Switch, &[zero, only]);
        self.start(only);
        let open = self.nodes(nodes, follow)?;
        if open {
            self.branch(merge);
        }
        self.leave(open)
    }

    fn merge(&mut self, label: Id, open: bool) -> bool {
        self.start(label);
        if !open {
            self.plain(op::Unreachable, &[]);
        }
        open
    }

    fn enter(&mut self, follow: &[Target], merge: Id) {
        let (follow, pending) = (follow.to_vec(), BTreeSet::new());
        self.constructs.push(Construct { follow, merge, pending, left: false });
    }

    /// Ends the innermost construct, and sends on what only passes through.
    fn leave(&mut self, open: bool) -> Result<bool, Error> {
        let construct = self.constructs.pop().expect("one was entered");
        self.here.clear();
        if !self.merge(construct.merge, open || construct.left || !construct.pending.is_empty()) {
            return Ok(false);
        }
        for target in construct.pending {
            let (int, truth, leaving) = (self.int(), self.truth(), self.leaving);
            let code = self.jump_number(target);
            let number = self.emit(op::Load, int, &[leaving]);
            let is_it = self.emit(op::IEqual, truth, &[number, code]);
            let (then, merge) = (self.id(), self.id());
            self.plain(op::SelectionMerge, &[merge, 0]);
            self.plain(op::BranchConditional, &[is_it, then, merge]);
            self.start(then);
            let zero = self.number(0);
            self.plain(op::Store, &[leaving, zero]);
            self.jump(target)?;
            self.start(merge);
        }
        if open || construct.left {
            return Ok(true);
        }
        self.plain(op::Unreachable, &[]);
        Ok(false)
    }

    fn jump_number(&mut self, target: Target) -> Id {
        self.number(match target {
            Target::Behind(block) => 2 * block as u32 + 1,
            Target::Again(block) => 2 * block as u32 + 2,
        })
    }

    fn jump(&mut self, target: Target) -> Result<(), Error> {
        let error = || Error::Other(format!("a jump to {target:?} is in no construct"));
        let construct = self.constructs.last_mut().ok_or_else(error)?;
        let merge = construct.merge;
        if construct.follow.contains(&target) {
            construct.left = true;
        } else {
            construct.pending.insert(target);
            let (leaving, code) = (self.leaving, self.jump_number(target));
            self.plain(op::Store, &[leaving, code]);
        }
        self.branch(merge);
        Ok(())
    }

    fn edge(&mut self, from: usize, to: usize) {
        let copies: Vec<(Value, Value)> = edge(self.program, from, to).collect();
        let copies: Vec<(Id, Id)> = copies
            .into_iter()
            .map(|(phi, argument)| (self.variables[&phi], self.value(argument)))
            .collect();
        for (variable, value) in copies {
            self.plain(op::Store, &[variable, value]);
        }
    }

    /// Every block as a case of a switch in a loop, for control flow without structure.
    fn dispatch(&mut self) -> Result<(), Error> {
        let int = self.int();
        let [head, inside, bad, chosen, again, merge] = [(); 6].map(|()| self.id());
        let labels: Vec<Id> = self.program.blocks.iter().map(|_| self.id()).collect();
        self.branch(head);
        self.start(head);
        self.plain(op::LoopMerge, &[merge, again, 0]);
        self.branch(inside);
        self.start(inside);
        let next = self.leaving;
        let number = self.emit(op::Load, int, &[next]);
        self.plain(op::SelectionMerge, &[chosen, 0]);
        let mut words = vec![number, bad];
        for (at, &label) in labels.iter().enumerate() {
            words.extend([at as u32, label]);
        }
        self.plain(op::Switch, &words);
        self.start(bad);
        self.plain(op::Unreachable, &[]);
        for (at, &label) in labels.iter().enumerate() {
            self.start(label);
            self.here.clear();
            self.block(at)?;
            match self.program.blocks[at].end {
                End::Exit => {
                    self.plain(op::Return, &[]);
                    continue;
                }
                End::Jump(to) => self.go(at, to),
                End::Branch(condition, yes, no) => {
                    let condition = self.value(condition);
                    let [then, other, merge] = [(); 3].map(|()| self.id());
                    self.plain(op::SelectionMerge, &[merge, 0]);
                    self.plain(op::BranchConditional, &[condition, then, other]);
                    let kept = self.here.clone();
                    for (label, to) in [(then, yes), (other, no)] {
                        self.start(label);
                        self.here.clone_from(&kept);
                        self.go(at, to);
                        self.branch(merge);
                    }
                    self.start(merge);
                }
            }
            self.branch(chosen);
        }
        self.start(chosen);
        self.branch(again);
        self.start(again);
        self.branch(head);
        self.start(merge);
        self.plain(op::Unreachable, &[]);
        Ok(())
    }

    fn go(&mut self, from: usize, to: usize) {
        self.edge(from, to);
        let (next, number) = (self.leaving, self.number(to as u32));
        self.plain(op::Store, &[next, number]);
    }

    // Instructions.

    fn block(&mut self, at: usize) -> Result<(), Error> {
        self.here.clear();
        self.texel = None;
        self.sample_cache = None;
        self.unpack_half_cache.clear();
        self.hmma_cache = None;
        let program = self.program;
        for &value in &program.blocks[at].instructions {
            let op = program.op(value);
            if matches!(op, Op::Phi { .. } | Op::Const(_) | Op::Bool(_)) {
                continue;
            }
            if !matches!(op, Op::ImageLoad { .. }) {
                self.texel = None;
            }
            if op.has_effect() || matches!(op, Op::Barrier | Op::Meet) {
                self.sample_cache = None;
            }
            if !matches!(op, Op::Hmma { .. }) {
                self.hmma_cache = None;
            }
            let id = self.instruction(value);
            let without_result = [Op::Barrier, Op::Discard].contains(&program.op(value))
                || matches!(
                    program.op(value),
                    Op::Store { .. } | Op::ImageStore { .. } | Op::Fence { .. } | Op::Export(_)
                );
            if without_result {
                continue;
            }
            self.here.insert(value, id);
            if let Some(&variable) = self.variables.get(&value) {
                self.plain(op::Store, &[variable, id]);
            }
        }
        Ok(())
    }

    /// A denormal as a zero with its sign.
    fn flushed(&mut self, bits: Id) -> Id {
        let (exponent, sign, zero) =
            (self.number(0x7f80_0000), self.number(0x8000_0000), self.number(0));
        let exponent = self.on_ints(op::BitwiseAnd, &[bits, exponent]);
        let small = self.on_truths(op::IEqual, &[exponent, zero]);
        let sign = self.on_ints(op::BitwiseAnd, &[bits, sign]);
        self.on_ints(op::Select, &[small, sign, bits])
    }

    /// The operation's sources as floats.
    fn floats(&mut self, value: Value) -> Vec<Id> {
        let flush = self.flush_by_hand && self.program.op(value).flushes() == Some(true);
        let float = self.float();
        let mut ids = Vec::new();
        for &argument in self.program.arguments(value) {
            let argument = self.float_source(argument);
            let mut bits = self.value(argument);
            if flush && !self.denormals.never(argument) {
                bits = self.flushed(bits);
            }
            ids.push(self.emit(op::Bitcast, float, &[bits]));
        }
        ids
    }

    /// A float result as bits.
    fn bits(&mut self, value: Value, float: Id) -> Id {
        let bits = self.on_ints(op::Bitcast, &[float]);
        let flush = self.flush_by_hand && self.program.op(value).flushes() == Some(true);
        if flush { self.flushed(bits) } else { bits }
    }

    fn exact(&mut self, id: Id) -> Id {
        put(&mut self.decorations, op::Decorate, &[id, 42]);
        id
    }

    /// A shift that is right for every amount.
    fn shifted(&mut self, code: u16, arguments: &[Id], by: Value) -> Id {
        let known = match self.program.op(by) {
            Op::Const(by) => Some(by),
            _ => None,
        };
        if known.is_some_and(|by| by < 32) {
            return self.on_ints(code, arguments);
        }
        if code == op::ShiftRightArithmetic {
            let (int, last) = (self.int(), self.number(31));
            let by = self.library(int, 38, &[arguments[1], last]);
            return self.on_ints(code, &[arguments[0], by]);
        }
        let (word, last, zero) = (self.number(32), self.number(31), self.number(0));
        let by = self.on_ints(op::BitwiseAnd, &[arguments[1], last]);
        let value = self.on_ints(code, &[arguments[0], by]);
        let fits = self.on_truths(op::ULessThan, &[arguments[1], word]);
        self.on_ints(op::Select, &[fits, value, zero])
    }

    fn instruction(&mut self, value: Value) -> Id {
        let program = self.program;
        let what = program.op(value);
        let float = self.float();
        if what.flushes().is_some() || what == Op::NotANumber {
            let x = self.floats(value);
            let truth = self.truth();
            let result = match what {
                Op::FloatEqual { .. } => return self.emit(op::FOrdEqual, truth, &x),
                Op::FloatLess { .. } => return self.emit(op::FOrdLessThan, truth, &x),
                Op::FloatLessEqual { .. } => return self.emit(op::FOrdLessThanEqual, truth, &x),
                Op::NotANumber => return self.emit(op::IsNan, truth, &x),
                Op::FloatAdd { .. } => {
                    let id = self.emit(op::FAdd, float, &x);
                    self.exact(id)
                }
                Op::FloatMul { .. } => {
                    let id = self.emit(op::FMul, float, &x);
                    self.exact(id)
                }
                Op::FloatFused { .. } => {
                    let id = self.library(float, 50, &x);
                    self.exact(id)
                }
                Op::FloatMin { .. } => self.library(float, 79, &x),
                Op::FloatMax { .. } => self.library(float, 80, &x),
                Op::FloatRound { to, .. } => {
                    let function = match to {
                        Rounding::Even => 2,
                        Rounding::Zero => 3,
                        Rounding::Down => 8,
                        Rounding::Up => 9,
                    };
                    self.library(float, function, &x)
                }
                Op::FloatFunction { function, .. } => self.function(function, x[0]),
                _ => unreachable!("{what:?} is no float operation"),
            };
            return self.bits(value, result);
        }
        let x: Vec<Id> = program.arguments(value).iter().map(|&value| self.value(value)).collect();
        match what {
            Op::Add => self.on_ints(op::IAdd, &x),
            Op::Sub => self.on_ints(op::ISub, &x),
            Op::Mul => self.on_ints(op::IMul, &x),
            Op::MulHigh { signed } => {
                let int = self.int();
                let both = self.global(op::TypeStruct, &[int, int]);
                let code = if signed { op::SMulExtended } else { op::UMulExtended };
                let both = self.emit(code, both, &x);
                self.on_ints(op::CompositeExtract, &[both, 1])
            }
            Op::And => self.on_ints(op::BitwiseAnd, &x),
            Op::Or => self.on_ints(op::BitwiseOr, &x),
            Op::Xor => self.on_ints(op::BitwiseXor, &x),
            Op::Not => self.on_ints(op::Not, &x),
            Op::ShiftLeft => self.shifted(op::ShiftLeftLogical, &x, program.arguments(value)[1]),
            Op::ShiftRight { signed } => {
                let code = if signed { op::ShiftRightArithmetic } else { op::ShiftRightLogical };
                self.shifted(code, &x, program.arguments(value)[1])
            }
            Op::Min { signed } | Op::Max { signed } => {
                let least = matches!(what, Op::Min { .. });
                let function = match (least, signed) {
                    (true, false) => 38,
                    (true, true) => 39,
                    (false, false) => 41,
                    (false, true) => 42,
                };
                let int = self.int();
                self.library(int, function, &x)
            }
            Op::CountOnes => self.on_ints(op::BitCount, &x),
            Op::Reverse => self.on_ints(op::BitReverse, &x),
            Op::HighestBit { signed } => {
                let int = self.int();
                self.library(int, if signed { 74 } else { 75 }, &x)
            }
            Op::Equal => self.on_truths(op::IEqual, &x),
            Op::Less { signed: false } => self.on_truths(op::ULessThan, &x),
            Op::Less { signed: true } => self.on_truths(op::SLessThan, &x),
            Op::Both => self.on_truths(op::LogicalAnd, &x),
            Op::Either => self.on_truths(op::LogicalOr, &x),
            Op::Differ => self.on_truths(op::LogicalNotEqual, &x),
            Op::Invert => self.on_truths(op::LogicalNot, &x),
            Op::Select => self.on_ints(op::Select, &x),
            Op::SelectBool => self.on_truths(op::Select, &x),
            Op::ToFloat { signed } => {
                let code = if signed { op::ConvertSToF } else { op::ConvertUToF };
                let id = self.emit(code, float, &x);
                self.on_ints(op::Bitcast, &[id])
            }
            Op::ToInteger { signed } => self.as_integer(signed, x[0]),
            Op::UnpackHalf { high } => {
                let pair = self.global(op::TypeVector, &[float, 2]);
                let unpacked = match self.unpack_half_cache.get(&x[0]).copied() {
                    Some(cached) => cached,
                    None => {
                        // GLSL.std.450 UnpackHalf2x16 = 62
                        let vec2 = self.library(pair, 62, &[x[0]]);
                        self.unpack_half_cache.insert(x[0], vec2);
                        vec2
                    }
                };
                let lane = self.emit(op::CompositeExtract, float, &[unpacked, u32::from(high)]);
                self.on_ints(op::Bitcast, &[lane])
            }
            Op::PackHalf2 => {
                let int = self.int();
                let pair = self.global(op::TypeVector, &[float, 2]);
                let lo = self.emit(op::Bitcast, float, &[x[0]]);
                let hi = self.emit(op::Bitcast, float, &[x[1]]);
                let vec2 = self.emit(op::CompositeConstruct, pair, &[lo, hi]);
                // GLSL.std.450 PackHalf2x16 = 58
                self.library(int, 58, &[vec2])
            }
            Op::Input(input) => match input {
                Input::Local(axis) => self.input(27, Some(axis)),
                Input::Group(axis) => self.input(26, Some(axis)),
                Input::Lane if matches!(self.stage, Stage::Task | Stage::Mesh) => {
                    self.input(29, None)
                }
                Input::Lane => {
                    let raw = self.input(41, None);
                    if self.host.warp_size_potentially_larger_than_guest {
                        let mask = self.number(31);
                        self.on_ints(op::BitwiseAnd, &[raw, mask])
                    } else {
                        raw
                    }
                }
                Input::HelperInvocation => {
                    let is_helper = self.input_bool(23);
                    let (all, none) = (self.number(!0), self.number(0));
                    self.on_ints(op::Select, &[is_helper, all, none])
                }
                Input::SampleId => self.input(18, None),
                Input::Quad => {
                    // Quads start at pixels with even numbers.
                    let [x, y] = [0, 1].map(|axis| {
                        let (int, float) = (self.int(), self.float());
                        let bits = self.attribute(28 + axis, what);
                        let place = self.emit(op::Bitcast, float, &[bits]);
                        let whole = self.emit(op::ConvertFToU, int, &[place]);
                        let one = self.number(1);
                        self.on_ints(op::BitwiseAnd, &[whole, one])
                    });
                    let one = self.number(1);
                    let y = self.on_ints(op::ShiftLeftLogical, &[y, one]);
                    self.on_ints(op::BitwiseOr, &[x, y])
                }
                Input::YDirection => {
                    let y = if self.kinds.is_y_negated { -1.0_f32 } else { 1.0 };
                    self.number(y.to_bits())
                }
                Input::Convergence => unreachable!("such a program is refused"),
            },
            Op::LoadConstant { bank } => {
                let constants = self.kinds.blit_constants.as_ref();
                if let Some(offset) = constants.and_then(|constants| constants.word(program, value))
                {
                    self.blit_constant(offset)
                } else if let Op::Const(offset) = program.op(program.arguments(value)[0]) {
                    let [row, word] = [offset / 16, offset / 4 % 4].map(|x| self.number(x));
                    self.load_constant(bank, row, word, (Some(offset), offset))
                } else if let Some((start, more)) = self.row_of(value) {
                    let most = most(program, program.arguments(value)[0], self.sizes.workgroup);
                    // The words of a row are found in the same way, so that the driver reads them together.
                    let (start, rows) = (self.value(start), self.number(more & !15));
                    let start = self.on_ints(op::IAdd, &[start, rows]);
                    let (four, word) = (self.number(4), self.number(more / 4 % 4));
                    let row = self.on_ints(op::ShiftRightLogical, &[start, four]);
                    self.load_constant(bank, row, word, (None, most))
                } else {
                    let most = most(program, program.arguments(value)[0], self.sizes.workgroup);
                    let [two, three, four] = [2, 3, 4].map(|x| self.number(x));
                    let row = self.on_ints(op::ShiftRightLogical, &[x[0], four]);
                    let word = self.on_ints(op::ShiftRightLogical, &[x[0], two]);
                    let word = self.on_ints(op::BitwiseAnd, &[word, three]);
                    self.load_constant(bank, row, word, (None, most))
                }
            }
            Op::Load { space, bytes, signed } => self.load(value, space, bytes, signed, &x),
            Op::Store { space, bytes } => self.store(value, space, bytes, &x),
            Op::Atomic { space, atomic } => self.atomic(value, space, atomic, &x),
            Op::Barrier => {
                self.wait();
                0
            }
            Op::Meet => self.meet(x[0]),
            Op::Fence { workgroup } => {
                let has_workgroup =
                    matches!(self.stage, Stage::Compute | Stage::Task | Stage::Mesh);
                let scope = self.number(if workgroup && has_workgroup { 2 } else { 1 });
                let how = self.barrier_semantics(if has_workgroup { 0x948 } else { 0x848 });
                self.plain(op::MemoryBarrier, &[scope, how]);
                0
            }
            Op::Vote(vote) => {
                let truth = self.truth();
                let no = self.global(op::ConstantFalse, &[truth]);
                self.when(value, x[1], truth, no, |writer| {
                    let group = writer.number(3);
                    if writer.host.warp_size_potentially_larger_than_guest {
                        let yes = writer.global(op::ConstantTrue, &[truth]);
                        let active = writer.warp_ballot(yes);
                        let ballot = writer.warp_ballot(x[0]);
                        let zero = writer.number(0);
                        match vote {
                            Vote::All => {
                                let masked = writer.on_ints(op::BitwiseAnd, &[ballot, active]);
                                writer.on_truths(op::IEqual, &[masked, active])
                            }
                            Vote::Any => {
                                let masked = writer.on_ints(op::BitwiseAnd, &[ballot, active]);
                                writer.on_truths(op::INotEqual, &[masked, zero])
                            }
                            Vote::Same => {
                                let diff = writer.on_ints(op::BitwiseXor, &[ballot, active]);
                                let all_true = writer.on_truths(op::IEqual, &[diff, zero]);
                                let all_false = writer.on_truths(op::IEqual, &[diff, active]);
                                writer.on_truths(op::LogicalOr, &[all_true, all_false])
                            }
                        }
                    } else {
                        let code = match vote {
                            Vote::All => op::GroupNonUniformAll,
                            Vote::Any => op::GroupNonUniformAny,
                            Vote::Same => op::GroupNonUniformAllEqual,
                        };
                        writer.emit(code, truth, &[group, x[0]])
                    }
                })
            }
            Op::SameWord => {
                let truth = self.truth();
                let no = self.global(op::ConstantFalse, &[truth]);
                self.when(value, x[1], truth, no, |writer| {
                    let group = writer.number(3);
                    writer.emit(op::GroupNonUniformAllEqual, truth, &[group, x[0]])
                })
            }
            Op::Reduce(reduction) => {
                let code = match reduction {
                    Reduction::Sum => op::GroupNonUniformIAdd,
                    Reduction::Min { signed: true } => op::GroupNonUniformSMin,
                    Reduction::Min { signed: false } => op::GroupNonUniformUMin,
                    Reduction::Max { signed: true } => op::GroupNonUniformSMax,
                    Reduction::Max { signed: false } => op::GroupNonUniformUMax,
                    Reduction::And => op::GroupNonUniformBitwiseAnd,
                    Reduction::Or => op::GroupNonUniformBitwiseOr,
                    Reduction::Xor => op::GroupNonUniformBitwiseXor,
                };
                let (int, zero) = (self.int(), self.number(0));
                self.when(value, x[1], int, zero, |writer| {
                    let group = writer.number(3);
                    if writer.host.warp_size_potentially_larger_than_guest {
                        let cluster = writer.number(32);
                        // GroupOperation::ClusteredReduce = 3
                        writer.on_ints(code, &[group, 3, x[0], cluster])
                    } else {
                        writer.on_ints(code, &[group, 0, x[0]])
                    }
                })
            }
            Op::Ballot => {
                let (int, zero) = (self.int(), self.number(0));
                self.when(value, x[1], int, zero, |writer| writer.warp_ballot(x[0]))
            }
            Op::Quad(quad) => {
                let (int, zero) = (self.int(), self.number(0));
                self.when(value, x[1], int, zero, |writer| {
                    let group = writer.number(3);
                    let (code, which) = match quad {
                        Quad::Across(which) => (op::GroupNonUniformQuadSwap, which - 1),
                        Quad::From(which) => (op::GroupNonUniformQuadBroadcast, which),
                    };
                    let which = writer.number(which.into());
                    writer.on_ints(code, &[group, x[0], which])
                })
            }
            Op::Attribute { place, .. } => {
                let bits = self.attribute(place, what);
                self.rescaled_position(place, bits)
            }
            Op::Sample { .. } => self.sample(value, what, &x),
            Op::TextureSize { texture, place } => {
                let size = self.texture_size(texture, place, x[0]);
                self.rescaled_size(texture, place, size)
            }
            Op::ImageLoad { image, component } => {
                let (int, zero) = (self.int(), self.number(0));
                let guard = *x.last().expect("a guard");
                let place = (image, program.arguments(value).to_vec());
                let texel = match self.texel.take() {
                    Some((last, texel)) if last == place => texel,
                    _ => {
                        let four = self.global(op::TypeVector, &[int, 4]);
                        let none =
                            self.global(op::ConstantComposite, &[four, zero, zero, zero, zero]);
                        self.when(value, guard, four, none, |writer| writer.image_load(image, &x))
                    }
                };
                self.texel = Some((place, texel));
                self.emit(op::CompositeExtract, int, &[texel, component.into()])
            }
            Op::ImageAtomic { image, atomic } => {
                let (int, zero) = (self.int(), self.number(0));
                let guard = *x.last().expect("a guard");
                self.when(value, guard, int, zero, |writer| writer.image_atomic(image, atomic, &x))
            }
            Op::ImageStore { image } => {
                let (int, zero) = (self.int(), self.number(0));
                let guard = *x.last().expect("a guard");
                self.when(value, guard, int, zero, |writer| {
                    writer.image_store(image, &x);
                    zero
                });
                0
            }
            Op::TextureLevel { texture, is_kept } => self.texture_level(texture, is_kept, &x),
            Op::Export(output) => {
                let (at, kind) = self.output(output);
                let from = program.arguments(value)[0];
                let from = if kind == float { self.float_source(from) } else { from };
                let bits = self.value(from);
                self.only_where(value, x[1], |writer| {
                    let int = writer.int();
                    let bits = match output {
                        Output::Attribute(27) => writer.rescaled_point_size(bits),
                        Output::Depth => writer.patch_frag_depth(bits),
                        _ => writer.position_from_pixels(output, bits),
                    };
                    let id =
                        if kind == int { bits } else { writer.emit(op::Bitcast, kind, &[bits]) };
                    writer.plain(op::Store, &[at, id]);
                });
                0
            }
            Op::Discard => {
                if self.host.demote_to_helper {
                    self.only_where(value, x[0], |writer| {
                        writer.plain(op::DemoteToHelperInvocation, &[]);
                    });
                } else {
                    // OpKill terminates the block, so always wrap it in a selection merge.
                    let (kill, merge) = (self.id(), self.id());
                    self.plain(op::SelectionMerge, &[merge, 0]);
                    self.plain(op::BranchConditional, &[x[0], kill, merge]);
                    self.start(kill);
                    self.plain(op::Kill, &[]);
                    self.start(merge);
                }
                0
            }
            Op::Shuffle => {
                let (int, zero) = (self.int(), self.number(0));
                self.when(value, x[2], int, zero, |writer| {
                    let group = writer.number(3);
                    let lane = if writer.host.warp_size_potentially_larger_than_guest {
                        let raw = writer.input(41, None);
                        let mask = writer.number(!31_u32);
                        let base = writer.on_ints(op::BitwiseAnd, &[raw, mask]);
                        writer.on_ints(op::IAdd, &[x[1], base])
                    } else {
                        x[1]
                    };
                    writer.on_ints(op::GroupNonUniformShuffle, &[group, x[0], lane])
                })
            }
            Op::Hmma { depth, f32_acc, word } => {
                let key = (depth, f32_acc, program.arguments(value).to_vec());
                let vec = match self.hmma_cache.take() {
                    Some((last, vec)) if last == key => vec,
                    _ => self.hmma(depth, f32_acc, &x),
                };
                self.hmma_cache = Some((key, vec));
                self.on_ints(op::CompositeExtract, &[vec, word.into()])
            }
            _ => unreachable!("{what:?} was handled before"),
        }
    }

    fn function(&mut self, function: Function, x: Id) -> Id {
        let float = self.float();
        // Whole turns are taken off first, which is exact. A product with a large angle is not.
        let turned = |writer: &mut Self| {
            let turn = writer.global(op::Constant, &[float, std::f32::consts::TAU.to_bits()]);
            let whole = writer.library(float, 2, &[x]);
            let rest = writer.emit(op::FSub, float, &[x, whole]);
            writer.emit(op::FMul, float, &[rest, turn])
        };
        match function {
            Function::Sin => {
                let x = turned(self);
                self.library(float, 13, &[x])
            }
            Function::Cos => {
                let x = turned(self);
                self.library(float, 14, &[x])
            }
            Function::Tanh => self.library(float, 21, &[x]),
            Function::Exp2 => self.library(float, 29, &[x]),
            Function::Log2 => self.library(float, 30, &[x]),
            Function::Root => self.library(float, 31, &[x]),
            Function::ReciprocalRoot => self.library(float, 32, &[x]),
            Function::Reciprocal => {
                let one = self.global(op::Constant, &[float, 0x3f80_0000]);
                self.emit(op::FDiv, float, &[one, x])
            }
        }
    }

    /// A conversion outside of what an integer holds has no defined result, so the limits are chosen after it.
    fn as_integer(&mut self, signed: bool, bits: Id) -> Id {
        let float = self.float();
        let x = self.emit(op::Bitcast, float, &[bits]);
        let limit = |value: f32| value.to_bits();
        let (low, high, least, most) = if signed {
            (limit(-2_147_483_648.0), limit(2_147_483_648.0), 0x8000_0000, 0x7fff_ffff)
        } else {
            (limit(0.0), limit(4_294_967_296.0), 0, !0)
        };
        let low = self.global(op::Constant, &[float, low]);
        let high = self.global(op::Constant, &[float, high]);
        let (least, most, zero) = (self.number(least), self.number(most), self.number(0));
        let above = self.on_truths(op::FOrdLessThanEqual, &[high, x]);
        let below = self.on_truths(op::FOrdLessThanEqual, &[x, low]);
        let nan = self.on_truths(op::IsNan, &[x]);
        let outside = self.on_truths(op::LogicalOr, &[above, below]);
        let outside = self.on_truths(op::LogicalOr, &[outside, nan]);
        let none = self.global(op::Constant, &[float, 0]);
        let safe = self.emit(op::Select, float, &[outside, none, x]);
        let code = if signed { op::ConvertFToS } else { op::ConvertFToU };
        let value = self.on_ints(code, &[safe]);
        let value = self.on_ints(op::Select, &[above, most, value]);
        let value = self.on_ints(op::Select, &[below, least, value]);
        self.on_ints(op::Select, &[nan, zero, value])
    }

    /// What the last argument, whether it happens, guards. It has no branch where it always happens.
    fn when(
        &mut self,
        value: Value,
        condition: Id,
        kind: Id,
        otherwise: Id,
        what: impl FnOnce(&mut Self) -> Id,
    ) -> Id {
        let last = self.program.arguments(value).last();
        if last.is_some_and(|&last| self.program.op(last) == Op::Bool(true)) {
            return what(self);
        }
        let (before, then, merge) = (self.label, self.id(), self.id());
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::BranchConditional, &[condition, then, merge]);
        self.start(then);
        let result = what(self);
        let end = self.label;
        self.branch(merge);
        self.start(merge);
        self.emit(op::Phi, kind, &[otherwise, before, result, end])
    }

    /// The same for what has no result.
    fn only_where(&mut self, value: Value, condition: Id, what: impl FnOnce(&mut Self)) {
        let last = self.program.arguments(value).last();
        if last.is_some_and(|&last| self.program.op(last) == Op::Bool(true)) {
            return what(self);
        }
        let (then, merge) = (self.id(), self.id());
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::BranchConditional, &[condition, then, merge]);
        self.start(then);
        what(self);
        self.branch(merge);
        self.start(merge);
    }

    /// 32-lane warp ballot, partitioning Wave64 subgroups when needed.
    fn warp_ballot(&mut self, pred: Id) -> Id {
        let int = self.int();
        let group = self.number(3);
        let vector = self.global(op::TypeVector, &[int, 4]);
        let bits = self.emit(op::GroupNonUniformBallot, vector, &[group, pred]);
        if self.host.warp_size_potentially_larger_than_guest {
            let raw = self.input(41, None);
            let five = self.number(5);
            let partition = self.on_ints(op::ShiftRightLogical, &[raw, five]);
            self.on_ints(op::VectorExtractDynamic, &[bits, partition])
        } else {
            self.on_ints(op::CompositeExtract, &[bits, 0])
        }
    }

    /// Applies `convert_depth_mode` and `quantize_frag_depth_d24` to a fragment depth value (as bits).
    fn patch_frag_depth(&mut self, bits: Id) -> Id {
        let convert = self.kinds.converts_depth && !self.host.native_ndc;
        let quantize = self.kinds.quantizes_frag_depth_d24;
        if !convert && !quantize {
            return bits;
        }
        let float = self.float();
        let mut depth = self.emit(op::Bitcast, float, &[bits]);
        if convert {
            let half = self.float_constant(0.5);
            depth = self.library(float, 50, &[depth, half, half]);
        }
        if quantize {
            // Exact port (upstream reference) emit_spirv_context_get_set.cpp::EmitSetFragDepth D24 quantization.
            let zero_f = self.float_constant(0.0);
            let one_f = self.float_constant(1.0);
            let half_f = self.float_constant(0.5);
            let max_unorm = self.float_constant(16_777_215.0);
            let scale_24 = self.float_constant(16_777_216.0);
            let max_v = self.library(float, 80, &[depth, zero_f]);
            let clamped = self.library(float, 79, &[max_v, one_f]);
            let prod = self.emit(op::FMul, float, &[clamped, max_unorm]);
            let guess = self.library(float, 2, &[prod]);
            let scaled = self.emit(op::FMul, float, &[clamped, scale_24]);
            let residual = self.emit(op::FSub, float, &[scaled, guess]);
            self.exact(residual);
            let residual_up = self.emit(op::FSub, float, &[residual, half_f]);
            self.exact(residual_up);
            let residual_down = self.emit(op::FAdd, float, &[residual, half_f]);
            self.exact(residual_down);
            let up = self.on_truths(op::FOrdGreaterThan, &[residual_up, clamped]);
            let down = self.on_truths(op::FOrdLessThan, &[residual_down, clamped]);
            let neg_one = self.emit(op::FNegate, float, &[one_f]);
            let down_step = self.emit(op::Select, float, &[down, neg_one, zero_f]);
            let step = self.emit(op::Select, float, &[up, one_f, down_step]);
            let rounded_num = self.emit(op::FAdd, float, &[guess, step]);
            let rounded = self.emit(op::FDiv, float, &[rounded_num, max_unorm]);
            let frag_z_bits = self.attribute(30, Op::Input(Input::Quad));
            let frag_z = self.emit(op::Bitcast, float, &[frag_z_bits]);
            let unchanged = self.on_truths(op::FOrdEqual, &[depth, frag_z]);
            depth = self.emit(op::Select, float, &[unchanged, depth, rounded]);
        }
        self.on_ints(op::Bitcast, &[depth])
    }

    /// A texture with its sampler, and the types of both and of the image alone.
    fn load_texture(&mut self, number: u16) -> (Id, Id) {
        let Texture { bank, offset, kind, texel, depth, ms, handle_program } =
            self.program.textures[usize::from(number)];
        let of = self.kind(texel);
        let dimension = match kind {
            TextureKind::D1 | TextureKind::D1Array => 0,
            TextureKind::D2 | TextureKind::D2Array | TextureKind::D2Rect => 1,
            TextureKind::D3 => 2,
            TextureKind::Cube | TextureKind::CubeArray => 3,
            TextureKind::Buffer => 5,
        };
        let words = [of, dimension, depth.into(), kind.axes().1.into(), ms.into(), 1, 0];
        let image = self.global(op::TypeImage, &words);
        if kind == TextureKind::Buffer {
            // Texel buffers are OpTypeImage (Dim=Buffer, Sampled=1), not OpTypeSampledImage.
            let variable = self.textures.get(&number).copied().unwrap_or_else(|| {
                let (bank, offset) = (bank.into(), offset.into());
                let resource = Resource::Texture { bank, offset, count: 1, kind, depth, ms };
                let variable = self.bind_with_meta(0, image, resource, u32::MAX, handle_program);
                self.textures.insert(number, variable);
                variable
            });
            let loaded = self.emit(op::Load, image, &[variable]);
            return (loaded, image);
        }
        let sampled = self.global(op::TypeSampledImage, &[image]);
        if self.host.bindless_bda {
            let (img_val, samp_val) =
                self.bindless_texture_slots.get(&number).copied().unwrap_or_else(|| {
                    let (bank, offset) = (bank.into(), offset.into());
                    let resource = Resource::Texture { bank, offset, count: 1, kind, depth, ms };
                    let row = self.load_draw_row_with_meta(resource, u32::MAX, handle_program);
                    let img_arr = self.bindless_image_array(image, 1);
                    let samp_arr = self.bindless_sampler_array();
                    let sampler_ty = self.global(op::TypeSampler, &[]);
                    let img_ptr_ty = self.pointer(0, image);
                    let samp_ptr_ty = self.pointer(0, sampler_ty);
                    std::mem::swap(&mut self.code, &mut self.early);
                    let img_slot = self.on_ints(op::CompositeExtract, &[row, 0]);
                    let samp_slot = self.on_ints(op::CompositeExtract, &[row, 1]);
                    let img_ptr = self.emit(op::AccessChain, img_ptr_ty, &[img_arr, img_slot]);
                    let samp_ptr = self.emit(op::AccessChain, samp_ptr_ty, &[samp_arr, samp_slot]);
                    let img_val = self.emit(op::Load, image, &[img_ptr]);
                    let samp_val = self.emit(op::Load, sampler_ty, &[samp_ptr]);
                    std::mem::swap(&mut self.code, &mut self.early);
                    self.bindless_texture_slots.insert(number, (img_val, samp_val));
                    (img_val, samp_val)
                });
            let combined = self.emit(op::SampledImage, sampled, &[img_val, samp_val]);
            return (combined, image);
        }
        let variable = self.textures.get(&number).copied().unwrap_or_else(|| {
            let (bank, offset) = (bank.into(), offset.into());
            let resource = Resource::Texture { bank, offset, count: 1, kind, depth, ms };
            let variable = self.bind_with_meta(0, sampled, resource, u32::MAX, handle_program);
            self.textures.insert(number, variable);
            variable
        });
        (self.emit(op::Load, sampled, &[variable]), image)
    }

    /// A component's bits. Components of the same guest sample share one emitted vector sample.
    fn sample(&mut self, value: Value, sample: Op, x: &[Id]) -> Id {
        const BIAS: u32 = 1;
        const LEVEL: u32 = 2;
        const GRAD: u32 = 4;
        const OFFSETS: u32 = 8;
        const CONST_OFFSETS: u32 = 32;
        const SAMPLE_OP: u32 = 64;
        let Op::Sample { texture: number, how, component, offsets } = sample else {
            unreachable!("only samples come here");
        };
        let Texture { kind, texel, depth, .. } = self.program.textures[usize::from(number)];
        let is_one = depth && !matches!(how, Sampling::Gather(_) | Sampling::GatherPtp { .. });
        let (int, float) = (self.int(), self.float());
        let key = (!is_one).then(|| (number, how, offsets, self.program.arguments(value).to_vec()));
        if let Some((cached_vec, cached_of)) = key.as_ref().and_then(|key| {
            self.sample_cache
                .as_ref()
                .filter(|(cached_key, _, _)| cached_key == key)
                .map(|&(_, vec_id, of_ty)| (vec_id, of_ty))
        }) {
            let extracted =
                self.emit(op::CompositeExtract, cached_of, &[cached_vec, component.into()]);
            return if cached_of == int {
                extracted
            } else {
                self.on_ints(op::Bitcast, &[extracted])
            };
        }
        let of = self.kind(texel);
        let (texture, image) = self.load_texture(number);
        let (axes, is_array) = kind.axes();
        let (place, rest) = x.split_at(axes + usize::from(is_array));
        let mut rest = rest.iter().copied();
        let is_texel = matches!(how, Sampling::Texel | Sampling::TexelSample);
        let mut parts = place.to_vec();
        let has_offsets = !is_texel || !self.rescale_texel(number, offsets, &mut parts);
        let mut rect_sizes = [0_u32; 2];
        if !is_texel {
            for (at, part) in parts.iter_mut().enumerate() {
                let code = if at < axes { op::Bitcast } else { op::ConvertUToF };
                *part = self.emit(code, float, &[*part]);
            }
            if kind == TextureKind::D2Rect {
                // Unnormalized rectangle coordinates: divide by guest texture dimensions.
                let first = self.number(0);
                for (at, part) in (0..2_u8).zip(&mut parts[..2]) {
                    let size = self.texture_size(number, at, first);
                    let size = self.rescaled_size(number, at, size);
                    let size = self.emit(op::ConvertUToF, float, &[size]);
                    rect_sizes[usize::from(at)] = size;
                    *part = self.emit(op::FDiv, float, &[*part, size]);
                }
            }
        }
        // Four texels at the middle of one begin with it. after the reference, a 512th of a texel makes sure of that.
        let is_flat = matches!(kind, TextureKind::D2 | TextureKind::D2Array | TextureKind::D2Rect);
        if self.host.blurred_edges
            && is_flat
            && matches!(how, Sampling::Gather(_) | Sampling::GatherPtp { .. })
        {
            let first = self.number(0);
            for (at, part) in (0..).zip(&mut parts[..2]) {
                let size = self.texture_size(number, at, first);
                let size = self.emit(op::ConvertUToF, float, &[size]);
                let little = self.global(op::Constant, &[float, (1.0f32 / 512.0).to_bits()]);
                let little = self.emit(op::FDiv, float, &[little, size]);
                *part = self.emit(op::FAdd, float, &[*part, little]);
            }
        }
        let axis = if is_texel { int } else { float };
        let place = if let [one] = parts[..] {
            one
        } else {
            let several = self.global(op::TypeVector, &[axis, parts.len() as u32]);
            self.emit(op::CompositeConstruct, several, &parts)
        };
        let mut options = Vec::new();
        let mut mask = 0;
        if how == Sampling::Gradient {
            mask |= GRAD;
            let build_grad = |writer: &mut Self, raw: Vec<Id>| -> Id {
                let mut grads: Vec<Id> =
                    raw.into_iter().map(|g| writer.emit(op::Bitcast, float, &[g])).collect();
                if kind == TextureKind::D2Rect {
                    for (at, g) in grads.iter_mut().enumerate().take(2) {
                        *g = writer.emit(op::FDiv, float, &[*g, rect_sizes[at]]);
                    }
                }
                if let [one] = grads[..] {
                    one
                } else {
                    let vec_ty = writer.global(op::TypeVector, &[float, grads.len() as u32]);
                    writer.emit(op::CompositeConstruct, vec_ty, &grads)
                }
            };
            let dpdx_raw: Vec<Id> = (0..axes).map(|_| rest.next().expect("dPdx")).collect();
            let dpdy_raw: Vec<Id> = (0..axes).map(|_| rest.next().expect("dPdy")).collect();
            options.push(build_grad(self, dpdx_raw));
            options.push(build_grad(self, dpdy_raw));
        } else if how == Sampling::TexelSample {
            let sample_idx = rest.next().expect("sample index");
            mask |= SAMPLE_OP;
            options.push(sample_idx);
        } else if matches!(how, Sampling::Bias | Sampling::Level | Sampling::Texel) {
            let level = rest.next().expect("a level");
            if !(how == Sampling::Texel && kind == TextureKind::Buffer) {
                mask |= if how == Sampling::Bias { BIAS } else { LEVEL };
                options.push(if is_texel {
                    level
                } else {
                    self.emit(op::Bitcast, float, &[level])
                });
            }
        }
        if let Sampling::GatherPtp { offsets: ptp, .. } = how {
            mask |= CONST_OFFSETS;
            let signed = self.kind(TexelKind::Sint);
            let ivec2 = self.global(op::TypeVector, &[signed, 2]);
            let four_u = self.number(4);
            let arr_ty = self.global(op::TypeArray, &[ivec2, four_u]);
            let taps: Vec<Id> = ptp
                .iter()
                .map(|&[dx, dy]| {
                    let x_c = self.global(op::Constant, &[signed, i32::from(dx) as u32]);
                    let y_c = self.global(op::Constant, &[signed, i32::from(dy) as u32]);
                    self.global(op::ConstantComposite, &[ivec2, x_c, y_c])
                })
                .collect();
            let ptp_const =
                self.global(op::ConstantComposite, &[arr_ty, taps[0], taps[1], taps[2], taps[3]]);
            options.push(ptp_const);
        } else if has_offsets && offsets != [0; 3] {
            mask |= OFFSETS;
            let signed = self.kind(TexelKind::Sint);
            let numbers: Vec<Id> = offsets[..axes]
                .iter()
                .map(|&offset| self.global(op::Constant, &[signed, i32::from(offset) as u32]))
                .collect();
            options.push(if let [one] = numbers[..] {
                one
            } else {
                let several = self.global(op::TypeVector, &[signed, axes as u32]);
                self.global(op::ConstantComposite, &[&[several], &numbers[..]].concat())
            });
        }
        let reference = depth.then(|| {
            let reference = rest.next().expect("a reference");
            self.emit(op::Bitcast, float, &[reference])
        });
        let (code, texture, more) = match (how, reference) {
            (Sampling::Automatic | Sampling::Bias, None) => {
                (op::ImageSampleImplicitLod, texture, None)
            }
            (Sampling::Automatic | Sampling::Bias, _) => {
                (op::ImageSampleDrefImplicitLod, texture, reference)
            }
            (Sampling::Level | Sampling::Gradient, None) => {
                (op::ImageSampleExplicitLod, texture, None)
            }
            (Sampling::Level | Sampling::Gradient, _) => {
                (op::ImageSampleDrefExplicitLod, texture, reference)
            }
            (Sampling::Texel | Sampling::TexelSample, _) => {
                let img = if kind == TextureKind::Buffer {
                    texture
                } else {
                    self.emit(op::Image, image, &[texture])
                };
                (op::ImageFetch, img, None)
            }
            (Sampling::Gather(of) | Sampling::GatherPtp { component: of, .. }, None) => {
                (op::ImageGather, texture, Some(self.number(of.into())))
            }
            (Sampling::Gather(_) | Sampling::GatherPtp { .. }, _) => {
                (op::ImageDrefGather, texture, reference)
            }
        };
        let mut words = vec![texture, place];
        words.extend(more);
        if mask != 0 {
            words.push(mask);
            words.extend(options);
        }
        // A comparison gives one value, and all others four.
        let value = if is_one {
            self.emit(code, float, &words)
        } else {
            let four = self.global(op::TypeVector, &[of, 4]);
            let vec_val = self.emit(code, four, &words);
            if let Some(key) = key {
                self.sample_cache = Some((key, vec_val, of));
            }
            self.emit(op::CompositeExtract, of, &[vec_val, component.into()])
        };
        if of == int { value } else { self.on_ints(op::Bitcast, &[value]) }
    }

    /// An image, the type of its components, and the place that the first arguments give.
    fn image(&mut self, number: u16, x: &[Id], is_read: bool) -> (Id, Id, Id) {
        let Texture { bank, offset, kind, texel, handle_program, .. } =
            self.program.images[usize::from(number)];
        let of = self.kind(texel);
        let (axes, is_array) = kind.axes();
        let dimension = match kind {
            TextureKind::D1 | TextureKind::D1Array => 0,
            TextureKind::D2 | TextureKind::D2Array | TextureKind::D2Rect => 1,
            TextureKind::D3 => 2,
            TextureKind::Cube | TextureKind::CubeArray => 3,
            TextureKind::Buffer => 5,
        };
        let blocks = &self.program.blocks;
        let uses = |wanted: fn(Op) -> Option<u16>| {
            let mut all = blocks.iter().flat_map(|block| &block.instructions);
            all.any(|&value| wanted(self.program.op(value)) == Some(number))
        };
        let has_atomics = uses(|op| match op {
            Op::ImageAtomic { image, .. } => Some(image),
            _ => None,
        });
        // Vulkan wants the format where there are atomics: R32ui, or R32i.
        let format = match texel {
            _ if !has_atomics => 0,
            TexelKind::Sint => 24,
            _ => 33,
        };
        let written = has_atomics
            || uses(|op| match op {
                Op::ImageStore { image } => Some(image),
                _ => None,
            });
        let image = self.global(op::TypeImage, &[of, dimension, 0, is_array.into(), 0, 2, format]);
        let variable = if self.host.bindless_bda {
            let img_slot = self.bindless_image_slots.get(&number).copied().unwrap_or_else(|| {
                let (bank, offset) = (bank.into(), offset.into());
                let resource = Resource::Image { bank, offset, count: 1, kind, written };
                let row = self.load_draw_row_with_meta(resource, u32::MAX, handle_program);
                std::mem::swap(&mut self.code, &mut self.early);
                let img_slot = self.on_ints(op::CompositeExtract, &[row, 0]);
                std::mem::swap(&mut self.code, &mut self.early);
                self.bindless_image_slots.insert(number, img_slot);
                img_slot
            });
            let img_arr = self.bindless_image_array(image, 2);
            let ptr_ty = self.pointer(0, image);
            let ptr = self.emit(op::AccessChain, ptr_ty, &[img_arr, img_slot]);
            self.images.insert(number, ptr);
            ptr
        } else {
            self.images.get(&number).copied().unwrap_or_else(|| {
                let (bank, offset) = (bank.into(), offset.into());
                let resource = Resource::Image { bank, offset, count: 1, kind, written };
                let variable = self.bind_with_meta(0, image, resource, u32::MAX, handle_program);
                self.images.insert(number, variable);
                variable
            })
        };
        let mut place = x[..axes + usize::from(is_array)].to_vec();
        if is_read {
            self.rescale_image_read(number, &mut place);
        }
        let place = if let [one] = place[..] {
            one
        } else {
            let int = self.int();
            let several = self.global(op::TypeVector, &[int, place.len() as u32]);
            self.emit(op::CompositeConstruct, several, &place)
        };
        (self.emit(op::Load, image, &[variable]), of, place)
    }

    /// The four components of a texel as words.
    fn image_load(&mut self, number: u16, x: &[Id]) -> Id {
        let (image, of, place) = self.image(number, x, true);
        let four = self.global(op::TypeVector, &[of, 4]);
        let texel = self.emit(op::ImageRead, four, &[image, place]);
        let int = self.int();
        let words = self.global(op::TypeVector, &[int, 4]);
        if of == int { texel } else { self.emit(op::Bitcast, words, &[texel]) }
    }

    fn image_atomic(&mut self, number: u16, atomic: Atomic, x: &[Id]) -> Id {
        let (_, of, place) = self.image(number, x, false);
        let variable = self.images[&number];
        let zero = self.number(0);
        let scope = self.number(1);
        let pointer = self.pointer(11, of);
        let at = self.emit(op::ImageTexelPointer, pointer, &[variable, place, zero]);
        let old = if atomic == Atomic::CompareExchange {
            let value = self.emit(op::Bitcast, of, &[x[x.len() - 3]]);
            let compare = self.emit(op::Bitcast, of, &[x[x.len() - 2]]);
            self.emit(op::AtomicCompareExchange, of, &[at, scope, zero, zero, value, compare])
        } else {
            let code = simple_atomic(atomic);
            let by = self.emit(op::Bitcast, of, &[x[x.len() - 2]]);
            if code != 0 {
                self.emit(code, of, &[at, scope, zero, by])
            } else {
                let by_u32 = x[x.len() - 2];
                self.until_kept_typed(at, of, scope, |writer, old_val| {
                    let old_u32 = if of == writer.int() {
                        old_val
                    } else {
                        writer.on_ints(op::Bitcast, &[old_val])
                    };
                    let next_u32 = writer.changed(atomic, old_u32, by_u32);
                    if of == writer.int() {
                        next_u32
                    } else {
                        writer.emit(op::Bitcast, of, &[next_u32])
                    }
                })
            }
        };
        if of == self.int() { old } else { self.on_ints(op::Bitcast, &[old]) }
    }

    fn image_store(&mut self, number: u16, x: &[Id]) {
        let (image, of, place) = self.image(number, x, false);
        let is_int = of == self.int();
        let parts: Vec<Id> = x[x.len() - 5..x.len() - 1]
            .iter()
            .map(|&part| if is_int { part } else { self.emit(op::Bitcast, of, &[part]) })
            .collect();
        let four = self.global(op::TypeVector, &[of, 4]);
        let texel = self.emit(op::CompositeConstruct, four, &parts);
        self.plain(op::ImageWrite, &[image, place, texel]);
    }

    fn texture_level(&mut self, number: u16, is_kept: bool, x: &[Id]) -> Id {
        let float = self.float();
        let (texture, _) = self.load_texture(number);
        let parts: Vec<Id> = x.iter().map(|&x| self.emit(op::Bitcast, float, &[x])).collect();
        let place = if let [one] = parts[..] {
            one
        } else {
            let several = self.global(op::TypeVector, &[float, parts.len() as u32]);
            self.emit(op::CompositeConstruct, several, &parts)
        };
        let two = self.global(op::TypeVector, &[float, 2]);
        let levels = self.emit(op::ImageQueryLod, two, &[texture, place]);
        let level = self.emit(op::CompositeExtract, float, &[levels, u32::from(!is_kept)]);
        self.on_ints(op::Bitcast, &[level])
    }

    fn texture_size(&mut self, number: u16, place: u8, level: Id) -> Id {
        let Texture { kind, ms, .. } = self.program.textures[usize::from(number)];
        let int = self.int();
        let (texture, image) = self.load_texture(number);
        let texture = if kind == TextureKind::Buffer {
            texture
        } else {
            self.emit(op::Image, image, &[texture])
        };
        if place == 3 {
            return if ms || kind == TextureKind::Buffer {
                self.number(1)
            } else {
                self.emit(op::ImageQueryLevels, int, &[texture])
            };
        }
        let (axes, is_array) = kind.axes();
        let is_cube = matches!(kind, TextureKind::Cube | TextureKind::CubeArray);
        let count = axes - usize::from(is_cube) + usize::from(is_array);
        let no_lod = ms || kind == TextureKind::Buffer;
        if count == 1 {
            return if no_lod {
                self.emit(op::ImageQuerySize, int, &[texture])
            } else {
                self.emit(op::ImageQuerySizeLod, int, &[texture, level])
            };
        }
        let several = self.global(op::TypeVector, &[int, count as u32]);
        let size = if no_lod {
            self.emit(op::ImageQuerySize, several, &[texture])
        } else {
            self.emit(op::ImageQuerySizeLod, several, &[texture, level])
        };
        self.emit(op::CompositeExtract, int, &[size, place.into()])
    }

    fn kind(&mut self, kind: TexelKind) -> Id {
        match kind {
            TexelKind::Float => self.float(),
            TexelKind::Uint => self.int(),
            TexelKind::Sint => self.global(op::TypeInt, &[32, 1]),
        }
    }

    /// A variable that another stage or a target is on the other side of.
    fn interface(&mut self, class: u32, kind: Id, decorations: &[(u32, u32)]) -> Id {
        self.interface_from(class, kind, decorations, None)
    }

    /// The same with the constant that is in it at first.
    fn interface_from(
        &mut self,
        class: u32,
        kind: Id,
        decorations: &[(u32, u32)],
        start: Option<Id>,
    ) -> Id {
        let kind = self.pointer(class, kind);
        let variable = self.id();
        let words: Vec<_> = [kind, variable, class].into_iter().chain(start).collect();
        put(&mut self.globals, op::Variable, &words);
        for &(decoration, number) in decorations {
            put(&mut self.decorations, op::Decorate, &[variable, decoration, number]);
        }
        variable
    }

    /// An attribute's bits. Each component of a generic one is a variable of its own, so that each can be interpolated in
    /// its own way and both sides match whatever they use.
    fn attribute(&mut self, place: u8, what: Op) -> Id {
        const LOCATION: u32 = 30;
        const COMPONENT: u32 = 31;
        const BUILT_IN: u32 = 11;
        if self.kinds.unwritten.contains(&place) {
            return self.number(unwritten(u32::from(place) % 4));
        }
        let (int, float) = (self.int(), self.float());
        let is_position = (28..=31).contains(&place);
        let is_point = matches!(place, 184 | 185);
        let key = if is_position { 28 } else { place & !u8::from(is_point) };
        let known = self.attributes.get(&key).copied();
        let (variable, kind) = known.unwrap_or_else(|| {
            let mut decorations = Vec::new();
            let kind = match place {
                32..160 => {
                    let component = u32::from(place - 32);
                    self.used[0] |= 1 << component;
                    decorations.push((LOCATION, component / 4));
                    decorations.push((COMPONENT, component % 4));
                    let location = (component / 4) as u8;
                    let of = self.kinds.attributes.get(&location).copied();
                    self.kind(of.unwrap_or(TexelKind::Float))
                }
                24 => {
                    decorations.push((BUILT_IN, 7));
                    int
                }
                25 => {
                    decorations.push((BUILT_IN, 9));
                    int
                }
                26 => {
                    decorations.push((BUILT_IN, 10));
                    int
                }
                28..=31 => {
                    decorations.push((BUILT_IN, 15));
                    self.global(op::TypeVector, &[float, 4])
                }
                184 | 185 => {
                    decorations.push((BUILT_IN, 16));
                    self.global(op::TypeVector, &[float, 2])
                }
                FIRST_INSTANCE | INSTANCE | 191 => {
                    let which = match place {
                        FIRST_INSTANCE => 4425,
                        INSTANCE if self.host.vertex_instance_id => 6,
                        INSTANCE => 43,
                        _ => 42,
                    };
                    decorations.push((BUILT_IN, which));
                    int
                }
                _ => {
                    decorations.push((BUILT_IN, 17));
                    self.truth()
                }
            };
            let variable = self.interface(INPUT, kind, &decorations);
            if self.stage == Stage::Fragment && matches!(place, 24..=26) {
                put(&mut self.decorations, op::Decorate, &[variable, 14]);
            }
            if let Op::Attribute { place: 32..160, between, centroid } = what
                && self.stage == Stage::Fragment
            {
                let of_primitive = self.kinds.of_primitives.contains(&((place - 32) / 4));
                if of_primitive {
                    put(&mut self.decorations, op::Decorate, &[variable, 5271]);
                }
                match between {
                    _ if of_primitive => {}
                    Between::Flat => put(&mut self.decorations, op::Decorate, &[variable, 14]),
                    Between::Screen if self.kinds.undoes_w => {}
                    Between::Screen => put(&mut self.decorations, op::Decorate, &[variable, 13]),
                    Between::Space => {}
                }
                if centroid && !of_primitive {
                    put(&mut self.decorations, op::Decorate, &[variable, 16]);
                }
            }
            self.attributes.insert(key, (variable, kind));
            (variable, kind)
        });
        let loaded = self.emit(op::Load, kind, &[variable]);
        if is_position || is_point {
            let number = self.emit(op::CompositeExtract, float, &[loaded, u32::from(place - key)]);
            return self.on_ints(op::Bitcast, &[number]);
        }
        if place == 255 {
            let (all, none) = (self.number(!0), self.number(0));
            return self.on_ints(op::Select, &[loaded, all, none]);
        }
        if place == INSTANCE && !self.host.vertex_instance_id {
            let first = self.attribute(FIRST_INSTANCE, what);
            return self.on_ints(op::ISub, &[loaded, first]);
        }
        if self.kinds.undoes_w
            && matches!(what, Op::Attribute { place: 32.., between: Between::Screen, .. })
            && !self.kinds.of_primitives.contains(&((place - 32) / 4))
        {
            return self.without_w(loaded);
        }
        if kind == int { loaded } else { self.on_ints(op::Bitcast, &[loaded]) }
    }

    /// Where an output goes, and its type.
    fn output(&mut self, output: Output) -> (Id, Id) {
        let (int, float) = (self.int(), self.float());
        // Which kind, and which component of it.
        let key = match output {
            Output::Attribute(place @ 28..=31) => (0, u32::from(place - 28)),
            Output::Attribute(27) => (1, 0),
            Output::Attribute(place @ 32..160) => (2, u32::from(place) - 32),
            Output::Attribute(25) => (5, 0),
            Output::Attribute(26) => (6, 0),
            Output::Attribute(place @ 176..=183) => (7, u32::from(place - 176)),
            Output::Attribute(place) => (2, u32::from(place).saturating_sub(32)),
            Output::Color(place) => (2, place.into()),
            Output::Depth => (3, 0),
            Output::Samples => (4, 0),
        };
        let name = (key.0, if key.0 == 2 { key.1 } else { 0 });
        let known = self.outputs.get(&name).copied();
        let (variable, kind) = known.unwrap_or_else(|| {
            let (kind, decorations) = match key.0 {
                0 => (self.global(op::TypeVector, &[float, 4]), vec![(11, 0)]),
                1 => (float, vec![(11, 1)]),
                2 => {
                    self.used[1] |= 1 << key.1;
                    let of = match output {
                        Output::Color(place) => self.kinds.targets.get(&(place / 4)).copied(),
                        _ => None,
                    };
                    let kind = self.kind(of.unwrap_or(TexelKind::Float));
                    let (location, component) = (key.1 / 4, key.1 % 4);
                    if self.kinds.has_two_sources && location < 2 {
                        // Both are of location 0, and the index says which of the two it is.
                        (kind, vec![(30, 0), (31, component), (32, location)])
                    } else {
                        (kind, vec![(30, location), (31, component)])
                    }
                }
                3 => (float, vec![(11, 22)]),
                4 => {
                    let one = self.number(1);
                    (self.global(op::TypeArray, &[int, one]), vec![(11, 20)])
                }
                5 => (int, vec![(11, 9)]),
                6 => (int, vec![(11, 10)]),
                _ => {
                    let eight = self.number(8);
                    (self.global(op::TypeArray, &[float, eight]), vec![(11, 3)])
                }
            };
            let start = match output {
                Output::Attribute(28..=31) => {
                    let parts = [0, 1, 2, 3]
                        .map(|part| self.global(op::Constant, &[float, unwritten(part)]));
                    let [x, y, z, w] = parts;
                    Some(self.global(op::ConstantComposite, &[kind, x, y, z, w]))
                }
                Output::Attribute(32..160) => {
                    Some(self.global(op::Constant, &[float, unwritten(key.1 % 4)]))
                }
                Output::Attribute(176..=183) => {
                    let z = self.global(op::Constant, &[float, 0]);
                    Some(self.global(op::ConstantComposite, &[kind, z, z, z, z, z, z, z, z]))
                }
                Output::Attribute(27) => {
                    let size = self.kinds.point_size;
                    size.map(|size| self.global(op::Constant, &[float, size]))
                }
                Output::Color(0..8) if self.kinds.has_two_sources && kind == float => {
                    Some(self.global(op::Constant, &[float, unwritten(key.1 % 4)]))
                }
                _ => None,
            };
            let variable = self.interface_from(OUTPUT, kind, &decorations, start);
            self.outputs.insert(name, (variable, kind));
            (variable, kind)
        });
        if !matches!(key.0, 0 | 4 | 7) {
            return (variable, kind);
        }
        let part = if matches!(key.0, 0 | 7) { float } else { int };
        let (kind, at) = (self.pointer(OUTPUT, part), self.number(key.1));
        (self.emit(op::AccessChain, kind, &[variable, at]), part)
    }

    /// A boolean built-in input (`HelperInvocation`, etc.).
    fn input_bool(&mut self, built_in: u32) -> Id {
        let truth = self.truth();
        let variable = if let Some(&variable) = self.inputs.get(&built_in) {
            variable
        } else {
            let kind = self.pointer(INPUT, truth);
            let variable = self.id();
            put(&mut self.globals, op::Variable, &[kind, variable, INPUT]);
            put(&mut self.decorations, op::Decorate, &[variable, 11, built_in]);
            self.inputs.insert(built_in, variable);
            variable
        };
        self.emit(op::Load, truth, &[variable])
    }

    /// An input, of three numbers where an axis is given.
    fn input(&mut self, built_in: u32, axis: Option<u8>) -> Id {
        let int = self.int();
        let vector = if axis.is_some() { self.global(op::TypeVector, &[int, 3]) } else { int };
        let variable = if let Some(&variable) = self.inputs.get(&built_in) {
            variable
        } else {
            let kind = self.pointer(INPUT, vector);
            let variable = self.id();
            put(&mut self.globals, op::Variable, &[kind, variable, INPUT]);
            put(&mut self.decorations, op::Decorate, &[variable, 11, built_in]);
            if self.stage == Stage::Fragment && matches!(built_in, 18 | 41) {
                // VUID-StandaloneSpirv-Flat-04744: integer Fragment inputs must be Flat.
                put(&mut self.decorations, op::Decorate, &[variable, 14]);
            }
            self.inputs.insert(built_in, variable);
            variable
        };
        let all = self.emit(op::Load, vector, &[variable]);
        match axis {
            Some(axis) => self.on_ints(op::CompositeExtract, &[all, axis.into()]),
            None => all,
        }
    }

    /// Global bindless sampler runtime array at `(Set 0, Binding 0)`.
    fn bindless_sampler_array(&mut self) -> Id {
        if let Some(variable) = self.bindless_samplers {
            return variable;
        }
        let sampler = self.global(op::TypeSampler, &[]);
        let array = self.global(op::TypeRuntimeArray, &[sampler]);
        let ptr_ty = self.pointer(0, array);
        let variable = self.id();
        put(&mut self.globals, op::Variable, &[ptr_ty, variable, 0]);
        put(&mut self.decorations, op::Decorate, &[variable, 34, 0]);
        put(&mut self.decorations, op::Decorate, &[variable, 33, 0]);
        self.others.push(variable);
        self.bindless_samplers = Some(variable);
        variable
    }

    /// Global bindless image runtime array at `(Set 0, Binding binding)` (1 = sampled, 2 = storage).
    fn bindless_image_array(&mut self, image_type: Id, binding: u32) -> Id {
        let map = if binding == 1 {
            &self.bindless_sampled_images
        } else {
            &self.bindless_storage_images
        };
        if let Some(&variable) = map.get(&image_type) {
            return variable;
        }
        let array = self.global(op::TypeRuntimeArray, &[image_type]);
        let ptr_ty = self.pointer(0, array);
        let variable = self.id();
        put(&mut self.globals, op::Variable, &[ptr_ty, variable, 0]);
        put(&mut self.decorations, op::Decorate, &[variable, 34, 0]);
        put(&mut self.decorations, op::Decorate, &[variable, 33, binding]);
        self.others.push(variable);
        if binding == 1 {
            self.bindless_sampled_images.insert(image_type, variable);
        } else {
            self.bindless_storage_images.insert(image_type, variable);
        }
        variable
    }

    /// Non-deduplicated `OpConstant %u32` placeholder for a resource's draw-table row index.
    fn next_bindless_row_const(&mut self) -> Id {
        let int = self.int();
        let id = self.id();
        put(&mut self.globals, op::Constant, &[int, id, 0]);
        self.bindless_row_consts.push(self.globals.len() - 1);
        id
    }

    /// Patches each resource's row-index `OpConstant` to match the reference canonical descriptor order:
    /// ConstantBuffers (by bank), StorageBuffers (by bank, offset), TextureBuffers, ImageBuffers,
    /// Textures (by bank, offset, kind, depth, ms), Images (by bank, offset, kind), offset by
    /// `bindless_first_row`.
    fn patch_bindless_rows(&mut self) {
        debug_assert_eq!(self.bindless_row_consts.len(), self.resources.len());
        debug_assert_eq!(self.resource_indirect_offsets.len(), self.resources.len());
        debug_assert_eq!(self.resource_handle_programs.len(), self.resources.len());
        let mut order: Vec<usize> = (0..self.resources.len()).collect();
        order.sort_unstable_by_key(|&idx| {
            resource_sort_key(
                &self.resources[idx],
                self.resource_indirect_offsets[idx],
                self.resource_handle_programs[idx],
            )
        });
        let mut row = self.host.bindless_first_row;
        for idx in order {
            self.globals[self.bindless_row_consts[idx]] = row;
            let count = match self.resources[idx] {
                Resource::Texture { count, .. } | Resource::Image { count, .. } => count,
                Resource::ConstantBuffer { .. } | Resource::StorageBuffer { .. } => 1,
            };
            row += count;
        }
    }

    /// Loads the PhysicalStorageBuffer table pointer once in `self.early`.
    fn table_ptr(&mut self) -> Id {
        if let Some(table) = self.table {
            return table;
        }
        let int = self.int();
        let (pair, four) =
            (self.global(op::TypeVector, &[int, 2]), self.global(op::TypeVector, &[int, 4]));
        let rows = self.buffer_type_ro(four, op::TypeRuntimeArray, 16, &[]);
        let address = if self.host.bindless_bda {
            let pushed = self.unified_pushed_var();
            let (kind, member) = (self.pointer(PUSHED, pair), self.number(4));
            let at = self.emit(op::AccessChain, kind, &[pushed, member]);
            self.emit(op::Load, pair, &[at])
        } else {
            let block = self.global(op::TypeStruct, &[four, four]);
            put(&mut self.decorations, op::Decorate, &[block, 2]);
            for member in 0..2 {
                let offset = [block, member, 35, 16 * member];
                put(&mut self.decorations, op::MemberDecorate, &offset);
            }
            let kind = self.pointer(PUSHED, block);
            let pushed = self.id();
            put(&mut self.globals, op::Variable, &[kind, pushed, PUSHED]);
            self.others.push(pushed);
            let (kind, zero) = (self.pointer(PUSHED, four), self.number(0));
            let words = self.emit(op::AccessChain, kind, &[pushed, zero]);
            let words = self.emit(op::Load, four, &[words]);
            // Mesa before 25.1 on Intel has pushed words two places further on: what is at 2 and 3 are the first ones.
            self.emit(op::VectorShuffle, pair, &[words, words, 2, 3])
        };
        let kind = self.pointer(BY_ADDRESS, rows);
        let table = self.emit(op::Bitcast, kind, &[address]);
        self.table = Some(table);
        table
    }

    /// Loads one 16-byte `uvec4` row from the draw table in `self.early` and registers `resource`.
    fn load_draw_row_with_meta(
        &mut self,
        resource: Resource,
        indirect_offset: u32,
        handle_program: u32,
    ) -> Id {
        const ALIGNED: u32 = 2;
        std::mem::swap(&mut self.code, &mut self.early);
        let int = self.int();
        let four = self.global(op::TypeVector, &[int, 4]);
        let table = self.table_ptr();
        let row_idx = if self.host.bindless_bda {
            self.next_bindless_row_const()
        } else {
            let row = self.first_row() + self.resources.len() as u32;
            self.number(row)
        };
        let (to_row, zero) = (self.pointer(BY_ADDRESS, four), self.number(0));
        let row = self.emit(op::AccessChain, to_row, &[table, zero, row_idx]);
        let row = self.emit(op::Load, four, &[row, ALIGNED, 16]);
        self.resources.push(resource);
        self.resource_indirect_offsets.push(indirect_offset);
        self.resource_handle_programs.push(handle_program);
        std::mem::swap(&mut self.code, &mut self.early);
        row
    }

    /// Where the next resource's address is, read before the program's first block: a pointer to `kind`.
    fn find(
        &mut self,
        kind: Id,
        resource: Resource,
        indirect_offset: u32,
        handle_program: u32,
    ) -> Id {
        let row = self.load_draw_row_with_meta(resource, indirect_offset, handle_program);
        std::mem::swap(&mut self.code, &mut self.early);
        let int = self.int();
        let pair = self.global(op::TypeVector, &[int, 2]);
        let addr_lo = self.on_ints(op::CompositeExtract, &[row, 0]);
        let addr_hi = self.on_ints(op::CompositeExtract, &[row, 1]);
        let address = self.emit(op::VectorShuffle, pair, &[row, row, 0, 1]);
        let kind = self.pointer(BY_ADDRESS, kind);
        let address = self.emit(op::Bitcast, kind, &[address]);
        let (bytes, two) = (self.on_ints(op::CompositeExtract, &[row, 2]), self.number(2));
        let words = self.on_ints(op::ShiftRightLogical, &[bytes, two]);
        self.sizes_of.insert(address, words);
        self.address_words_of.insert(address, [addr_lo, addr_hi]);
        std::mem::swap(&mut self.code, &mut self.early);
        address
    }

    /// A word of a buffer.
    fn read(&mut self, at: Id, is_buffer: bool) -> Id {
        let int = self.int();
        let aligned: &[u32] = if is_buffer && self.is_by_address() { &[at, 2, 4] } else { &[at] };
        self.emit(op::Load, int, aligned)
    }

    /// A variable for the next resource, with its descriptor set and binding.
    fn bind(&mut self, class: u32, kind: Id, resource: Resource) -> Id {
        self.bind_with_meta(class, kind, resource, u32::MAX, u32::MAX)
    }

    fn bind_with_meta(
        &mut self,
        class: u32,
        kind: Id,
        resource: Resource,
        indirect_offset: u32,
        handle_program: u32,
    ) -> Id {
        if self.is_by_address() {
            return self.find(kind, resource, indirect_offset, handle_program);
        }
        let kind = self.pointer(class, kind);
        let variable = self.id();
        put(&mut self.globals, op::Variable, &[kind, variable, class]);
        put(&mut self.decorations, op::Decorate, &[variable, 34, self.set]);
        let binding = self.resources.len() as u32;
        put(&mut self.decorations, op::Decorate, &[variable, 33, binding]);
        self.resources.push(resource);
        self.resource_indirect_offsets.push(indirect_offset);
        self.resource_handle_programs.push(handle_program);
        self.others.push(variable);
        variable
    }

    /// A struct with one member, for a buffer.
    fn buffer_type(&mut self, member: Id, code: u16, stride: u32, more: &[u32]) -> Id {
        let mut words = vec![member];
        words.extend_from_slice(more);
        let array_known = self.shared.contains_key(&(code, words.clone()));
        let array = self.global(code, &words);
        if !array_known {
            put(&mut self.decorations, op::Decorate, &[array, 6, stride]);
        }
        let block_known = self.shared.contains_key(&(op::TypeStruct, vec![array]));
        let block = self.global(op::TypeStruct, &[array]);
        if !block_known {
            put(&mut self.decorations, op::Decorate, &[block, 2]);
            put(&mut self.decorations, op::MemberDecorate, &[block, 0, 35, 0]);
        }
        block
    }

    /// A read-only (`NonWritable`) struct with one member, for `PhysicalStorageBuffer` draw tables
    /// and constant buffers so GPU drivers can use hardware constant/read-only caches and hoist
    /// loads out of loops.
    fn buffer_type_ro(&mut self, member: Id, code: u16, stride: u32, more: &[u32]) -> Id {
        let mut words = vec![member];
        words.extend_from_slice(more);
        let key = (code, words.clone());
        if let Some(&block) = self.read_only_blocks.get(&key) {
            return block;
        }
        let array_known = self.shared.contains_key(&key);
        let array = self.global(code, &words);
        if !array_known {
            put(&mut self.decorations, op::Decorate, &[array, 6, stride]);
        }
        let block = self.id();
        put(&mut self.globals, op::TypeStruct, &[block, array]);
        put(&mut self.decorations, op::Decorate, &[block, 2]);
        put(&mut self.decorations, op::MemberDecorate, &[block, 0, 35, 0]);
        // MemberDecorate NonWritable (24)
        put(&mut self.decorations, op::MemberDecorate, &[block, 0, 24]);
        self.read_only_blocks.insert(key, block);
        block
    }

    /// Ensures constant buffer `bank` is bound and tracks at least `end` bytes used.
    fn ensure_constant_bank(&mut self, bank: u8, end: u32) -> Id {
        const WHOLE: u32 = 0x1_0000;
        let int = self.int();
        let vector = self.global(op::TypeVector, &[int, 4]);
        let variable = if let Some(&variable) = self.banks.get(&bank) {
            variable
        } else {
            let count = self.number(WHOLE / 16);
            let block = if self.is_by_address() {
                self.buffer_type_ro(vector, op::TypeArray, 16, &[count])
            } else {
                self.buffer_type(vector, op::TypeArray, 16, &[count])
            };
            let resource = Resource::ConstantBuffer { bank: bank.into(), size: 0 };
            let variable = self.bind(UNIFORM, block, resource);
            self.banks.insert(bank, variable);
            variable
        };
        for resource in &mut self.resources {
            if let Resource::ConstantBuffer { bank: of, size } = resource
                && *of == u32::from(bank)
            {
                *size = (*size).max(end.min(WHOLE));
            }
        }
        variable
    }

    /// A word of a constant buffer, by its row of four words and its place there. `known` is the offset, where it is a number.
    /// `most` is as large as the offset can be.
    fn load_constant(
        &mut self,
        bank: u8,
        row: Id,
        word: Id,
        (known, most): (Option<u32>, u32),
    ) -> Id {
        const WHOLE: u32 = 0x1_0000;
        let int = self.int();
        let end = known.map_or(WHOLE, |offset| (offset & !3).saturating_add(4));
        let variable = self.ensure_constant_bank(bank, end);
        let class = if self.is_by_address() { BY_ADDRESS } else { UNIFORM };
        let kind = self.pointer(class, int);
        let zero = self.number(0);
        let read = |writer: &mut Self, row: Id| {
            let at = writer.emit(op::AccessChain, kind, &[variable, zero, row, word]);
            writer.read(at, true)
        };
        let is_by_address = self.is_by_address();
        let is_static_only_bank =
            u32::from(bank) < 32 && (self.dynamic_cb_banks & (1u32 << bank)) == 0;
        if (known.is_some() && end <= WHOLE && self.host.bindless_bda && is_static_only_bank)
            || ((end < WHOLE || most < WHOLE) && !is_by_address)
        {
            return read(self, row);
        }
        if let Some(&words) = self.sizes_of.get(&variable) {
            let at = if let Some(offset) = known {
                self.number(offset / 4)
            } else {
                let two = self.number(2);
                let at = self.on_ints(op::ShiftLeftLogical, &[row, two]);
                self.on_ints(op::BitwiseOr, &[at, word])
            };
            let inside = self.on_truths(op::ULessThan, &[at, words]);
            if self.host.bindless_bda {
                // In bindless BDA mode, unbound rows point to the 64 KiB zeroed null buffer and
                // every bound buffer has at least 4 valid bytes at offset 0, so clamping out-of-range
                // reads to (row=0, word=0) keeps dynamic CB loads completely branchless.
                let safe_row = self.on_ints(op::Select, &[inside, row, zero]);
                let safe_word = self.on_ints(op::Select, &[inside, word, zero]);
                let at_ptr =
                    self.emit(op::AccessChain, kind, &[variable, zero, safe_row, safe_word]);
                let value = self.read(at_ptr, true);
                return self.on_ints(op::Select, &[inside, value, zero]);
            }
            let (before, then, merge) = (self.label, self.id(), self.id());
            self.plain(op::SelectionMerge, &[merge, 0]);
            self.plain(op::BranchConditional, &[inside, then, merge]);
            self.start(then);
            let value = read(self, row);
            self.branch(merge);
            self.start(merge);
            return self.emit(op::Phi, int, &[zero, before, value, then]);
        }
        // Behind the largest buffer there is nothing, and the array has no such rows.
        let rows = self.number(WHOLE / 16);
        let inside = self.on_truths(op::ULessThan, &[row, rows]);
        let row = self.on_ints(op::Select, &[inside, row, zero]);
        let value = read(self, row);
        self.on_ints(op::Select, &[inside, value, zero])
    }

    /// Binds or looks up the storage buffer for `pointer` and marks it written if needed.
    fn storage_var(&mut self, pointer: Pointer, written: bool) -> Id {
        let int = self.int();
        let variable = if let Some(&variable) = self.buffers.get(&pointer) {
            variable
        } else {
            let read_only = !self.program.coherent_global && !self.written_ssbos.contains(&pointer);
            let block = if read_only && self.is_by_address() {
                self.buffer_type_ro(int, op::TypeRuntimeArray, 4, &[])
            } else {
                self.buffer_type(int, op::TypeRuntimeArray, 4, &[])
            };
            let resource = Resource::StorageBuffer {
                bank: pointer.bank.into(),
                offset: pointer.offset,
                written: false,
            };
            let variable =
                self.bind_with_meta(STORAGE, block, resource, pointer.indirect_offset, u32::MAX);
            if read_only && !self.is_by_address() {
                // Decorate NonWritable (24)
                put(&mut self.decorations, op::Decorate, &[variable, 24]);
            }
            self.buffers.insert(pointer, variable);
            variable
        };
        for (resource, &ind) in self.resources.iter_mut().zip(&self.resource_indirect_offsets) {
            if let Resource::StorageBuffer { bank: b, offset: o, written: w } = resource
                && (*b, *o, ind)
                    == (u32::from(pointer.bank), pointer.offset, pointer.indirect_offset)
            {
                *w |= written;
            }
        }
        variable
    }

    /// The storage buffer for `pointer`, the word index, the byte offset within the word,
    /// and whether the upper 32 bits match the base pointer (accounting for borrow from the low word).
    fn part_for(&mut self, pointer: Pointer, low: Id, high: Id, written: bool) -> ([Id; 3], Id) {
        let (bank, offset) = (pointer.bank, pointer.offset);
        let int = self.int();
        let variable = self.storage_var(pointer, written);
        let [row, word_lo, word_hi] =
            [offset / 16, offset / 4 % 4, (offset + 4) / 4 % 4].map(|x| self.number(x));
        let (base_lo, base_hi) = if pointer.is_indirect() {
            let holder = self.storage_var(pointer.holder(), false);
            let holder_lo = self.load_constant(bank, row, word_lo, (Some(offset), offset));
            let align_rem_mask = self.number(self.host.storage_alignment.max(1) - 1);
            let align_rem = self.on_ints(op::BitwiseAnd, &[holder_lo, align_rem_mask]);
            let ind = self.number(pointer.indirect_offset);
            let byte = self.on_ints(op::IAdd, &[align_rem, ind]);
            let (two, one, zero) = (self.number(2), self.number(1), self.number(0));
            let w0 = self.on_ints(op::ShiftRightLogical, &[byte, two]);
            let w1 = self.on_ints(op::IAdd, &[w0, one]);
            let class = if self.is_by_address() { BY_ADDRESS } else { STORAGE };
            let ptr_ty = self.pointer(class, int);
            let (lo, hi) = if self.is_by_address() {
                let end = self.sizes_of[&holder];
                let in_bounds = self.on_truths(op::ULessThan, &[w1, end]);
                let (before, then, merge) = (self.label, self.id(), self.id());
                self.plain(op::SelectionMerge, &[merge, 0]);
                self.plain(op::BranchConditional, &[in_bounds, then, merge]);
                self.start(then);
                let p0 = self.emit(op::AccessChain, ptr_ty, &[holder, zero, w0]);
                let lo = self.read(p0, true);
                let p1 = self.emit(op::AccessChain, ptr_ty, &[holder, zero, w1]);
                let hi = self.read(p1, true);
                self.branch(merge);
                self.start(merge);
                let lo = self.emit(op::Phi, int, &[zero, before, lo, then]);
                let hi = self.emit(op::Phi, int, &[zero, before, hi, then]);
                (lo, hi)
            } else {
                let p0 = self.emit(op::AccessChain, ptr_ty, &[holder, zero, w0]);
                let lo = self.read(p0, true);
                let p1 = self.emit(op::AccessChain, ptr_ty, &[holder, zero, w1]);
                let hi = self.read(p1, true);
                (lo, hi)
            };
            let mask = self.number(!(self.host.storage_alignment.max(1) - 1));
            (self.on_ints(op::BitwiseAnd, &[lo, mask]), hi)
        } else if let Some(&cached) = self.pointer_bases.get(&pointer) {
            cached
        } else {
            const WHOLE: u32 = 0x1_0000;
            let end = (offset & !3).saturating_add(8);
            let is_static_only_bank =
                u32::from(bank) < 32 && (self.dynamic_cb_banks & (1u32 << bank)) == 0;
            let can_hoist_early = (end <= WHOLE && self.host.bindless_bda && is_static_only_bank)
                || (end < WHOLE && !self.is_by_address());
            if can_hoist_early {
                self.ensure_constant_bank(bank, end);
                std::mem::swap(&mut self.code, &mut self.early);
                let lo = self.load_constant(bank, row, word_lo, (Some(offset), offset));
                let hi = self.load_constant(bank, row, word_hi, (Some(offset + 4), offset + 4));
                let mask = self.number(!(self.host.storage_alignment.max(1) - 1));
                let aligned_lo = self.on_ints(op::BitwiseAnd, &[lo, mask]);
                std::mem::swap(&mut self.code, &mut self.early);
                self.pointer_bases.insert(pointer, (aligned_lo, hi));
                (aligned_lo, hi)
            } else {
                let lo = self.load_constant(bank, row, word_lo, (Some(offset), offset));
                let hi = self.load_constant(bank, row, word_hi, (Some(offset + 4), offset + 4));
                let mask = self.number(!(self.host.storage_alignment.max(1) - 1));
                (self.on_ints(op::BitwiseAnd, &[lo, mask]), hi)
            }
        };
        let bytes = self.on_ints(op::ISub, &[low, base_lo]);
        let borrow = self.on_truths(op::ULessThan, &[low, base_lo]);
        let (zero, one) = (self.number(0), self.number(1));
        let borrow_u32 = self.on_ints(op::Select, &[borrow, one, zero]);
        let high_diff = self.on_ints(op::ISub, &[high, base_hi]);
        let high_ok = self.on_truths(op::IEqual, &[high_diff, borrow_u32]);
        let (two, three) = (self.number(2), self.number(3));
        let word = self.on_ints(op::ShiftRightLogical, &[bytes, two]);
        ([variable, word, self.on_ints(op::BitwiseAnd, &[bytes, three])], high_ok)
    }

    /// Checks whether `word` is inside `buffer` (using `sizes_of` in BDA mode, or `OpArrayLength`
    /// in SSBO mode when `exact_len` is true).
    fn buffer_in_bounds(&mut self, buffer: Id, word: Id, high_ok: Id, exact_len: bool) -> Id {
        if self.is_by_address() {
            let end = self.sizes_of[&buffer];
            let in_size = self.on_truths(op::ULessThan, &[word, end]);
            self.on_truths(op::LogicalAnd, &[high_ok, in_size])
        } else if exact_len {
            let end = self.on_ints(op::ArrayLength, &[buffer, 0]);
            let in_size = self.on_truths(op::ULessThan, &[word, end]);
            self.on_truths(op::LogicalAnd, &[high_ok, in_size])
        } else {
            high_ok
        }
    }

    /// Resolves bounds and global buffer addressing once before the conditional branch for a
    /// single-pointer global access or any non-global access.
    fn prepare_access(
        &mut self,
        access: Value,
        space: Space,
        low: Id,
        high: Id,
        when: Id,
        written: bool,
    ) -> (Id, Option<[Id; 3]>) {
        if space != Space::Global {
            let end = self.words_in(space).saturating_mul(4);
            let address = self.program.arguments(access)[0];
            if most(self.program, address, self.sizes.workgroup) < end {
                return (when, None);
            }
            let end = self.number(end);
            let inside = self.on_truths(op::ULessThan, &[low, end]);
            return (self.on_truths(op::LogicalAnd, &[inside, when]), None);
        }
        let address = self.program.arguments(access)[0];
        let pointer = self.pointers[&address][0];
        let (parts @ [buffer, word, _], high_ok) = self.part_for(pointer, low, high, written);
        let inside = self.buffer_in_bounds(buffer, word, high_ok, false);
        (self.on_truths(op::LogicalAnd, &[inside, when]), Some(parts))
    }

    /// Recursive helper for `route_global` producing strictly nested `SelectionMerge` blocks.
    fn route_step(
        &mut self,
        routes: &[Pointer],
        address: [Id; 2],
        written: bool,
        has_result: bool,
        body: &mut impl FnMut(&mut Self, [Id; 3]) -> Id,
    ) -> Id {
        let Some((&pointer, rest)) = routes.split_first() else {
            return if has_result { self.number(0) } else { 0 };
        };
        let (int, zero) = (self.int(), self.number(0));
        let (parts @ [buffer, word, _], high_ok) =
            self.part_for(pointer, address[0], address[1], written);
        let in_bounds = self.buffer_in_bounds(buffer, word, high_ok, true);
        let (before, hit, merge) = (self.label, self.id(), self.id());
        if rest.is_empty() {
            self.plain(op::SelectionMerge, &[merge, 0]);
            self.plain(op::BranchConditional, &[in_bounds, hit, merge]);
            self.start(hit);
            let hit_val = body(self, parts);
            let hit_end = self.label;
            self.branch(merge);
            self.start(merge);
            return if has_result {
                self.emit(op::Phi, int, &[zero, before, hit_val, hit_end])
            } else {
                0
            };
        }
        let miss = self.id();
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::BranchConditional, &[in_bounds, hit, miss]);
        self.start(hit);
        let hit_val = body(self, parts);
        let hit_end = self.label;
        self.branch(merge);
        self.start(miss);
        let miss_val = self.route_step(rest, address, written, has_result, body);
        let miss_end = self.label;
        self.branch(merge);
        self.start(merge);
        if has_result {
            self.emit(op::Phi, int, &[hit_val, hit_end, miss_val, miss_end])
        } else {
            0
        }
    }

    /// Runs `body` against the first matching storage buffer in `routes` (multi-pointer `Select`/`Phi`
    /// or dynamically-indexed pointer tables).
    ///
    /// In `PhysicalStorageBuffer` (BDA) mode, selects the matching buffer address and offset with
    /// flat `OpSelect` instructions and emits a single guarded access (avoiding deeply nested
    /// `SelectionMerge` chains that stall/hang NVIDIA's SPIR-V compiler).
    fn route_global(
        &mut self,
        routes: &[Pointer],
        address: [Id; 2],
        when: Id,
        written: bool,
        has_result: bool,
        mut body: impl FnMut(&mut Self, [Id; 3]) -> Id,
    ) -> Id {
        let (int, zero) = (self.int(), self.number(0));
        if self.is_by_address() {
            let truth = self.truth();
            let mut hit_any = self.global(op::ConstantFalse, &[truth]);
            let mut best_lo = zero;
            let mut best_hi = zero;
            let mut best_word = zero;
            let mut best_byte = zero;
            for &pointer in routes {
                let ([buffer, word, byte], high_ok) =
                    self.part_for(pointer, address[0], address[1], written);
                let in_bounds = self.buffer_in_bounds(buffer, word, high_ok, true);
                let not_hit = self.on_truths(op::LogicalNot, &[hit_any]);
                let take = self.on_truths(op::LogicalAnd, &[not_hit, in_bounds]);
                let [buf_lo, buf_hi] = self.address_words_of[&buffer];
                best_lo = self.on_ints(op::Select, &[take, buf_lo, best_lo]);
                best_hi = self.on_ints(op::Select, &[take, buf_hi, best_hi]);
                best_word = self.on_ints(op::Select, &[take, word, best_word]);
                best_byte = self.on_ints(op::Select, &[take, byte, best_byte]);
                hit_any = self.on_truths(op::LogicalOr, &[hit_any, in_bounds]);
            }
            let run_when = self.on_truths(op::LogicalAnd, &[when, hit_any]);
            let (before, then, merge) = (self.label, self.id(), self.id());
            self.plain(op::SelectionMerge, &[merge, 0]);
            self.plain(op::BranchConditional, &[run_when, then, merge]);
            self.start(then);
            let pair = self.global(op::TypeVector, &[int, 2]);
            let addr_pair = self.emit(op::CompositeConstruct, pair, &[best_lo, best_hi]);
            let block = self.buffer_type(int, op::TypeRuntimeArray, 4, &[]);
            let ptr_ty = self.pointer(BY_ADDRESS, block);
            let chosen = self.emit(op::Bitcast, ptr_ty, &[addr_pair]);
            let result = body(self, [chosen, best_word, best_byte]);
            let end = self.label;
            self.branch(merge);
            self.start(merge);
            return if has_result {
                self.emit(op::Phi, int, &[zero, before, result, end])
            } else {
                0
            };
        }
        let (before, then, merge) = (self.label, self.id(), self.id());
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::BranchConditional, &[when, then, merge]);
        self.start(then);
        let result = self.route_step(routes, address, written, has_result, &mut body);
        let end = self.label;
        self.branch(merge);
        self.start(merge);
        if has_result { self.emit(op::Phi, int, &[zero, before, result, end]) } else { 0 }
    }

    /// The word pointer and bit shift for a memory access, reusing precomputed global `parts`.
    fn word_at(&mut self, space: Space, low: Id, global: Option<[Id; 3]>) -> (Id, Id) {
        let int = self.int();
        let eight = self.number(8);
        if let Some([variable, word, byte]) = global {
            let zero = self.number(0);
            let before = self.on_ints(op::IMul, &[byte, eight]);
            let class = if self.is_by_address() { BY_ADDRESS } else { STORAGE };
            let kind = self.pointer(class, int);
            return (self.emit(op::AccessChain, kind, &[variable, zero, word]), before);
        }
        let class = class(space).expect("non-global space has a storage class");
        let variable = self.region(space);
        let (two, three) = (self.number(2), self.number(3));
        let word = self.on_ints(op::ShiftRightLogical, &[low, two]);
        let byte = self.on_ints(op::BitwiseAnd, &[low, three]);
        let before = self.on_ints(op::IMul, &[byte, eight]);
        let kind = self.pointer(class, int);
        (self.emit(op::AccessChain, kind, &[variable, word]), before)
    }

    /// The variable with the words of memory that is not global.
    fn region(&mut self, space: Space) -> Id {
        if let Some(&variable) = self.words.get(&space) {
            return variable;
        }
        let class = class(space).expect("global memory has no words of its own");
        let (int, count) = (self.int(), self.number(self.words_in(space)));
        let array = self.global(op::TypeArray, &[int, count]);
        let kind = self.pointer(class, array);
        let variable = self.id();
        put(&mut self.globals, op::Variable, &[kind, variable, class]);
        self.words.insert(space, variable);
        self.others.push(variable);
        variable
    }

    fn words_in(&self, space: Space) -> u32 {
        let bytes = match space {
            Space::Shared => self.sizes.shared,
            Space::Local => self.sizes.local,
            _ => return self.layout.words_in(space),
        };
        bytes.div_ceil(4).max(1)
    }

    fn load_body(
        &mut self,
        space: Space,
        bytes: u8,
        signed: bool,
        low: Id,
        global: Option<[Id; 3]>,
    ) -> Id {
        let (at, by) = self.word_at(space, low, global);
        let mut loaded = if space == Space::Shared && self.native_coop_matrix {
            let int = self.int();
            let scope = self.number(2);
            // MakePointerVisible (0x10) | NonPrivatePointer (0x20) at Workgroup scope.
            self.emit(op::Load, int, &[at, 0x30, scope])
        } else {
            self.read(at, space == Space::Global)
        };
        if bytes < 4 {
            let rest = self.number(32 - 8 * u32::from(bytes));
            loaded = self.on_ints(op::ShiftRightLogical, &[loaded, by]);
            loaded = self.on_ints(op::ShiftLeftLogical, &[loaded, rest]);
            let code = if signed { op::ShiftRightArithmetic } else { op::ShiftRightLogical };
            loaded = self.on_ints(code, &[loaded, rest]);
        }
        loaded
    }

    fn load(&mut self, value: Value, space: Space, bytes: u8, signed: bool, x: &[Id]) -> Id {
        if space == Space::Global {
            let address = self.program.arguments(value)[0];
            if self.pointers[&address].len() > 1 {
                let routes = self.pointers[&address].clone();
                return self.route_global(
                    &routes,
                    [x[0], x[1]],
                    x[2],
                    false,
                    true,
                    |writer, parts| writer.load_body(space, bytes, signed, x[0], Some(parts)),
                );
            }
        }
        let (int, zero) = (self.int(), self.number(0));
        let (when, global) = self.prepare_access(value, space, x[0], x[1], x[2], false);
        if space != Space::Global
            && self.program.op(self.program.arguments(value)[2]) == Op::Bool(true)
            && when == x[2]
        {
            return self.load_body(space, bytes, signed, x[0], global);
        }
        let (before, then, merge) = (self.label, self.id(), self.id());
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::BranchConditional, &[when, then, merge]);
        self.start(then);
        let loaded = self.load_body(space, bytes, signed, x[0], global);
        self.branch(merge);
        self.start(merge);
        self.emit(op::Phi, int, &[zero, before, loaded, then])
    }

    fn store_body(&mut self, space: Space, bytes: u8, low: Id, val: Id, global: Option<[Id; 3]>) {
        let (at, by) = self.word_at(space, low, global);
        if bytes == 4 && space == Space::Global && self.is_by_address() {
            self.plain(op::Store, &[at, val, 2, 4]);
        } else if bytes == 4 && space == Space::Shared && self.native_coop_matrix {
            let scope = self.number(2);
            // MakePointerAvailable (0x08) | NonPrivatePointer (0x20) at Workgroup scope.
            self.plain(op::Store, &[at, val, 0x28, scope]);
        } else if bytes == 4 {
            self.plain(op::Store, &[at, val]);
        } else {
            let mask = self.number((1 << (8 * u32::from(bytes))) - 1);
            let bits = self.on_ints(op::BitwiseAnd, &[val, mask]);
            let bits = self.on_ints(op::ShiftLeftLogical, &[bits, by]);
            let hole = self.on_ints(op::ShiftLeftLogical, &[mask, by]);
            let hole = self.on_ints(op::Not, &[hole]);
            if space == Space::Local {
                let int = self.int();
                let old = self.emit(op::Load, int, &[at]);
                let old = self.on_ints(op::BitwiseAnd, &[old, hole]);
                let new = self.on_ints(op::BitwiseOr, &[old, bits]);
                self.plain(op::Store, &[at, new]);
            } else {
                // Single CAS commit so concurrent readers never observe a transient zeroed sub-word.
                let scope = self.scope(space);
                self.until_kept(at, scope, |writer, old| {
                    let kept = writer.on_ints(op::BitwiseAnd, &[old, hole]);
                    writer.on_ints(op::BitwiseOr, &[kept, bits])
                });
            }
        }
    }

    fn store(&mut self, value: Value, space: Space, bytes: u8, x: &[Id]) -> Id {
        if space == Space::Global {
            let address = self.program.arguments(value)[0];
            if self.pointers[&address].len() > 1 {
                let routes = self.pointers[&address].clone();
                return self.route_global(
                    &routes,
                    [x[0], x[1]],
                    x[2],
                    true,
                    false,
                    |writer, parts| {
                        writer.store_body(space, bytes, x[0], x[3], Some(parts));
                        0
                    },
                );
            }
        }
        let (when, global) = self.prepare_access(value, space, x[0], x[1], x[2], true);
        if space != Space::Global
            && self.program.op(self.program.arguments(value)[2]) == Op::Bool(true)
            && when == x[2]
        {
            self.store_body(space, bytes, x[0], x[3], global);
            return 0;
        }
        let (then, merge) = (self.id(), self.id());
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::BranchConditional, &[when, then, merge]);
        self.start(then);
        self.store_body(space, bytes, x[0], x[3], global);
        self.branch(merge);
        self.start(merge);
        0
    }

    /// Who an atomic operation is for: the device, or the workgroup.
    fn scope(&mut self, space: Space) -> Id {
        self.number(if space == Space::Shared { 2 } else { 1 })
    }

    fn atomic_body(
        &mut self,
        space: Space,
        atomic: Atomic,
        x: &[Id],
        global: Option<[Id; 3]>,
    ) -> Id {
        let zero = self.number(0);
        let (at, _) = self.word_at(space, x[0], global);
        let scope = self.scope(space);
        let code = simple_atomic(atomic);
        if code != 0 {
            self.on_ints(code, &[at, scope, zero, x[3]])
        } else if atomic == Atomic::CompareExchange {
            self.on_ints(op::AtomicCompareExchange, &[at, scope, zero, zero, x[3], x[4]])
        } else {
            self.until_kept(at, scope, |writer, old| writer.changed(atomic, old, x[3]))
        }
    }

    fn atomic(&mut self, value: Value, space: Space, atomic: Atomic, x: &[Id]) -> Id {
        if space == Space::Global {
            let address = self.program.arguments(value)[0];
            if self.pointers[&address].len() > 1 {
                let routes = self.pointers[&address].clone();
                return self.route_global(
                    &routes,
                    [x[0], x[1]],
                    x[2],
                    true,
                    true,
                    |writer, parts| writer.atomic_body(space, atomic, x, Some(parts)),
                );
            }
        }
        let (int, zero) = (self.int(), self.number(0));
        let (when, global) = self.prepare_access(value, space, x[0], x[1], x[2], true);
        let (before, then, merge) = (self.label, self.id(), self.id());
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::BranchConditional, &[when, then, merge]);
        self.start(then);
        let old = self.atomic_body(space, atomic, x, global);
        let end = self.label;
        self.branch(merge);
        self.start(merge);
        self.emit(op::Phi, int, &[zero, before, old, end])
    }

    /// What an operation that Vulkan does not have leaves in memory.
    fn changed(&mut self, atomic: Atomic, old: Id, by: Id) -> Id {
        let (zero, one) = (self.number(0), self.number(1));
        match atomic {
            Atomic::Increment => {
                let more = self.on_ints(op::IAdd, &[old, one]);
                let below = self.on_truths(op::ULessThan, &[old, by]);
                self.on_ints(op::Select, &[below, more, zero])
            }
            Atomic::Decrement => {
                let less = self.on_ints(op::ISub, &[old, one]);
                // Zero less one is above everything.
                let inside = self.on_truths(op::ULessThan, &[less, by]);
                self.on_ints(op::Select, &[inside, less, by])
            }
            _ => {
                let float = self.float();
                let [a, b] = [old, by].map(|bits| self.emit(op::Bitcast, float, &[bits]));
                let sum = self.emit(op::FAdd, float, &[a, b]);
                self.exact(sum);
                self.on_ints(op::Bitcast, &[sum])
            }
        }
    }

    /// Tries until nobody else has changed the word in between. Gives what was there before.
    fn until_kept(&mut self, at: Id, scope: Id, new: impl FnOnce(&mut Self, Id) -> Id) -> Id {
        let int = self.int();
        self.until_kept_typed(at, int, scope, new)
    }

    /// Typed CAS loop that reuses the previous `OpAtomicCompareExchange` return value via `OpPhi`
    /// instead of re-loading inside the loop (prevents infinite spin on stale loads on AMD).
    fn until_kept_typed(
        &mut self,
        at: Id,
        ty: Id,
        scope: Id,
        new: impl FnOnce(&mut Self, Id) -> Id,
    ) -> Id {
        let zero = self.number(0);
        let initial = self.emit(op::AtomicLoad, ty, &[at, scope, zero]);
        let before = self.label;
        let [head, inside, again, merge] = [(); 4].map(|()| self.id());
        self.branch(head);
        self.start(head);
        let old = self.id();
        let found = self.id();
        put(&mut self.code, op::Phi, &[ty, old, initial, before, found, again]);
        self.plain(op::LoopMerge, &[merge, again, 0]);
        self.branch(inside);
        self.start(inside);
        let next = new(self, old);
        put(
            &mut self.code,
            op::AtomicCompareExchange,
            &[ty, found, at, scope, zero, zero, next, old],
        );
        let kept = self.on_truths(op::IEqual, &[found, old]);
        self.branch(again);
        self.start(again);
        self.plain(op::BranchConditional, &[kept, merge, head]);
        self.start(merge);
        old
    }
}

/// The storage class of memory that is not global.
fn class(space: Space) -> Option<u32> {
    match space {
        Space::Global => None,
        Space::Shared | Space::Lines | Space::Map => Some(WORKGROUP),
        Space::Payload => Some(PAYLOAD),
        Space::Local => Some(PRIVATE),
    }
}
