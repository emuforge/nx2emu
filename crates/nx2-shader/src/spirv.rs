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
    pub const CompositeConstruct: u16 = 80;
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
    pub const Function: u16 = 54;
    pub const FunctionEnd: u16 = 56;
    pub const FunctionCall: u16 = 57;
    pub const Variable: u16 = 59;
    pub const Load: u16 = 61;
    pub const Store: u16 = 62;
    pub const AccessChain: u16 = 65;
    pub const Decorate: u16 = 71;
    pub const MemberDecorate: u16 = 72;
    pub const VectorShuffle: u16 = 79;
    pub const CompositeExtract: u16 = 81;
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
    pub const ULessThan: u16 = 176;
    pub const SLessThan: u16 = 177;
    pub const FOrdEqual: u16 = 180;
    pub const FOrdNotEqual: u16 = 182;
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
    pointers: &'a BTreeMap<Value, Pointer>,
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
    /// The number of the last meeting that a lane with more to do came to, and how often this one has met the others.
    meetings: Option<[Id; 2]>,
    /// The push constants of [`Rescaling`], and those with the render area's size.
    rescaling_words: Option<Id>,
    render_area: Option<Id>,
    /// Unified 64-byte push constant block used when `host.bindless_bda` is true.
    unified_pushed: Option<Id>,
    /// Indices into `self.globals` of each resource's row-index `OpConstant` value word (1:1 with `self.resources`).
    bindless_row_consts: Vec<usize>,
    /// Global bindless sampler runtime array variable at `(Set 0, Binding 0)`.
    bindless_samplers: Option<Id>,
    /// Global bindless sampled-image runtime arrays at `(Set 0, Binding 1)`, keyed by `OpTypeImage` id.
    bindless_sampled_images: BTreeMap<Id, Id>,
    /// Global bindless storage-image runtime arrays at `(Set 0, Binding 2)`, keyed by `OpTypeImage` id.
    bindless_storage_images: BTreeMap<Id, Id>,
    /// In `bindless_bda` mode: `(img_slot_id, samp_slot_id)` loaded in `self.early` for each texture number.
    bindless_texture_slots: BTreeMap<u16, (Id, Id)>,
    /// In `bindless_bda` mode: `img_slot_id` loaded in `self.early` for each storage image number.
    bindless_image_slots: BTreeMap<u16, Id>,
    /// Read-only (`NonWritable`) buffer block struct types, keyed by `(array_op, words)`.
    read_only_blocks: HashMap<(u16, Vec<u32>), Id>,
    /// Bitmask of constant-buffer banks that have at least one dynamically indexed load.
    dynamic_cb_banks: u32,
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
        if is_pixel && kinds.targets.get(&0) == Some(&TexelKind::Float) {
            kinds.alpha_test = environment.alpha_test();
        }
        kinds
    }
}

/// What a component of the position or an attribute is when a program does not write it: 0, 0, 0 and 1. After Lichii.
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

/// Writes a program.
pub fn write(
    program: &Program,
    pointers: &BTreeMap<Value, Pointer>,
    stage: Stage,
    set: u32,
    kinds: &Kinds,
    (sizes, layout): (ComputeSizes, Layout),
    host: &HostProfile,
) -> Result<Translation, Error> {
    let mut dynamic_cb_banks = 0u32;
    for block in &program.blocks {
        for &value in &block.instructions {
            if let Op::LoadConstant { bank } = program.op(value)
                && !matches!(program.op(program.arguments(value)[0]), Op::Const(_))
                && u32::from(bank) < 32
            {
                dynamic_cb_banks |= 1u32 << bank;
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
        meetings: None,
        rescaling_words: None,
        render_area: None,
        unified_pushed: None,
        bindless_row_consts: Vec::new(),
        bindless_samplers: None,
        bindless_sampled_images: BTreeMap::new(),
        bindless_storage_images: BTreeMap::new(),
        bindless_texture_slots: BTreeMap::new(),
        bindless_image_slots: BTreeMap::new(),
        read_only_blocks: HashMap::new(),
        dynamic_cb_banks,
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
        if (op::ConstantTrue..=op::ConstantComposite).contains(&code) {
            // A constant's type stands before its number.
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

    fn module(mut self) -> Result<Translation, Error> {
        let samples = !self.program.textures.is_empty() || !self.program.images.is_empty();
        if !self.host.bindless_bda && self.is_by_address() && samples {
            let text = "the host's task and mesh programs have no textures";
            return Err(Error::Other(text.into()));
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
        let fences = ops(Box::new(|op| matches!(op, Op::Barrier | Op::Meet | Op::Fence { .. })));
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
        let queries = queries || self.host.blurred_edges && ops(Box::new(gathers));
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
        self.plain(op::FunctionEnd, &[]);
        let early = std::mem::take(&mut self.early);
        self.code.splice(self.early_at..self.early_at, early);
        if !self.host.bindless_bda && self.is_by_address() && self.resources.len() > TASK_ROW as usize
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

        if fences && self.is_by_address() {
            let int = self.int();
            let block = self.buffer_type(int, op::TypeRuntimeArray, 4, &[]);
            put(&mut self.decorations, op::MemberDecorate, &[block, 0, 23]);
        } else if fences {
            for &variable in self.buffers.values() {
                put(&mut self.decorations, op::Decorate, &[variable, 23]);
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
        let needs_1_4 = needs_mesh || self.host.bindless_bda;
        if needs_1_4 {
            entry.extend(&self.others);
        }
        let version = if needs_1_4 { 0x0001_0400 } else { 0x0001_0300 };
        put(&mut self.head, op::EntryPoint, &entry);
        let mut spirv = vec![0x0723_0203, version, 0, self.next, 0];
        for section in [&self.head, &self.modes, &self.decorations, &self.globals, &self.code] {
            spirv.extend_from_slice(section);
        }
        let first_row = self.is_by_address().then(|| self.first_row());
        Ok(Translation {
            spirv,
            first_row,
            resources: self.resources,
            unstructured_blocks,
            needs_subgroup32,
            inputs: self.used[0],
            outputs: self.used[1],
            primitive_outputs: self.for_primitives,
            reads_point: self.attributes.contains_key(&184),
            reads_rescaling: self.rescaling_words.is_some(),
            reads_render_area: self.render_area.is_some(),
        })
    }

    /// Waits for the whole workgroup. Acquires and releases, for buffers and shared memory.
    fn wait(&mut self) {
        let (workgroup, how) = (self.number(2), self.number(0x148));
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
        if queries {
            capabilities.push(50);
        }
        let images = &self.program.images;
        if images.iter().any(|image| matches!(image.kind, TextureKind::D1 | TextureKind::D1Array)) {
            capabilities.push(44);
        }
        let instructions = self.program.blocks.iter().flat_map(|block| &block.instructions);
        let uses = |wanted: fn(Op) -> bool| {
            instructions.clone().any(|&value| wanted(self.program.op(value)))
        };
        // Without a format, for reads and for writes.
        if uses(|op| matches!(op, Op::ImageLoad { .. })) {
            capabilities.push(55);
        }
        if uses(|op| matches!(op, Op::ImageStore { .. })) {
            capabilities.push(56);
        }
        if demotes {
            capabilities.push(5379);
        }
        if instances {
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
        let uses_bindless_images = self.host.bindless_bda
            && (!self.program.textures.is_empty() || !self.program.images.is_empty());
        if uses_bindless_images {
            // RuntimeDescriptorArray (SPV_EXT_descriptor_indexing)
            capabilities.push(5302);
        }
        if counts_lanes {
            // Groups: their numbers, votes, arithmetic, ballots and shuffles.
            capabilities.extend([61, 62, 63, 64, 65]);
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
        for &capability in &capabilities {
            put(&mut self.head, op::Capability, &[capability]);
        }
        if !modes.is_empty() {
            put(&mut self.head, op::Extension, &text("SPV_KHR_float_controls"));
        }
        if demotes {
            put(&mut self.head, op::Extension, &text("SPV_EXT_demote_to_helper_invocation"));
        }
        if is_mesh || self.reads_primitives {
            put(&mut self.head, op::Extension, &text("SPV_EXT_mesh_shader"));
        }
        if self.is_by_address() {
            put(&mut self.head, op::Extension, &text("SPV_KHR_physical_storage_buffer"));
        }
        if uses_bindless_images {
            put(&mut self.head, op::Extension, &text("SPV_EXT_descriptor_indexing"));
        }
        let mut import = vec![self.extended];
        import.extend(text("GLSL.std.450"));
        put(&mut self.head, op::ExtInstImport, &import);
        let addresses = if self.is_by_address() { 5348 } else { 0 };
        put(&mut self.head, op::MemoryModel, &[addresses, 1]);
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
        let program = self.program;
        for &value in &program.blocks[at].instructions {
            if matches!(program.op(value), Op::Phi { .. } | Op::Const(_) | Op::Bool(_)) {
                continue;
            }
            if !matches!(program.op(value), Op::ImageLoad { .. }) {
                self.texel = None;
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
            Op::Input(input) => match input {
                Input::Local(axis) => self.input(27, Some(axis)),
                Input::Group(axis) => self.input(26, Some(axis)),
                Input::Lane if matches!(self.stage, Stage::Task | Stage::Mesh) => {
                    self.input(29, None)
                }
                Input::Lane => self.input(41, None),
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
                let (scope, how) = (self.number(if workgroup { 2 } else { 1 }), self.number(0x948));
                self.plain(op::MemoryBarrier, &[scope, how]);
                0
            }
            Op::Vote(vote) => {
                let code = match vote {
                    Vote::All => op::GroupNonUniformAll,
                    Vote::Any => op::GroupNonUniformAny,
                    Vote::Same => op::GroupNonUniformAllEqual,
                };
                let truth = self.truth();
                let no = self.global(op::ConstantFalse, &[truth]);
                self.when(value, x[1], truth, no, |writer| {
                    let group = writer.number(3);
                    writer.emit(code, truth, &[group, x[0]])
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
                    writer.on_ints(code, &[group, 0, x[0]])
                })
            }
            Op::Ballot => {
                let (int, zero) = (self.int(), self.number(0));
                self.when(value, x[1], int, zero, |writer| {
                    let group = writer.number(3);
                    let vector = writer.global(op::TypeVector, &[int, 4]);
                    let bits = writer.emit(op::GroupNonUniformBallot, vector, &[group, x[0]]);
                    writer.on_ints(op::CompositeExtract, &[bits, 0])
                })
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
            Op::Sample { .. } => self.sample(what, &x),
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
                        _ => writer.position_from_pixels(output, bits),
                    };
                    let id =
                        if kind == int { bits } else { writer.emit(op::Bitcast, kind, &[bits]) };
                    writer.plain(op::Store, &[at, id]);
                });
                0
            }
            Op::Discard => {
                self.only_where(value, x[0], |writer| {
                    writer.plain(op::DemoteToHelperInvocation, &[]);
                });
                0
            }
            Op::Shuffle => {
                let (int, zero) = (self.int(), self.number(0));
                self.when(value, x[2], int, zero, |writer| {
                    let group = writer.number(3);
                    writer.on_ints(op::GroupNonUniformShuffle, &[group, x[0], x[1]])
                })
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

    /// A texture with its sampler, and the types of both and of the image alone.
    fn load_texture(&mut self, number: u16) -> (Id, Id) {
        let Texture { bank, offset, kind, texel, depth } =
            self.program.textures[usize::from(number)];
        let of = self.kind(texel);
        let dimension = match kind {
            TextureKind::D1 | TextureKind::D1Array => 0,
            TextureKind::D2 | TextureKind::D2Array => 1,
            TextureKind::D3 => 2,
            TextureKind::Cube | TextureKind::CubeArray => 3,
            TextureKind::Buffer => unreachable!("such a program is refused"),
        };
        let words = [of, dimension, depth.into(), kind.axes().1.into(), 0, 1, 0];
        let image = self.global(op::TypeImage, &words);
        let sampled = self.global(op::TypeSampledImage, &[image]);
        if self.host.bindless_bda {
            let (img_slot, samp_slot) =
                self.bindless_texture_slots.get(&number).copied().unwrap_or_else(|| {
                    let (bank, offset) = (bank.into(), offset.into());
                    let resource = Resource::Texture { bank, offset, count: 1, kind, depth };
                    let row = self.load_draw_row(resource);
                    std::mem::swap(&mut self.code, &mut self.early);
                    let img_slot = self.on_ints(op::CompositeExtract, &[row, 0]);
                    let samp_slot = self.on_ints(op::CompositeExtract, &[row, 1]);
                    std::mem::swap(&mut self.code, &mut self.early);
                    self.bindless_texture_slots.insert(number, (img_slot, samp_slot));
                    (img_slot, samp_slot)
                });
            let img_arr = self.bindless_image_array(image, 1);
            let samp_arr = self.bindless_sampler_array();
            let sampler_ty = self.global(op::TypeSampler, &[]);
            let img_ptr_ty = self.pointer(0, image);
            let samp_ptr_ty = self.pointer(0, sampler_ty);
            let img_ptr = self.emit(op::AccessChain, img_ptr_ty, &[img_arr, img_slot]);
            let samp_ptr = self.emit(op::AccessChain, samp_ptr_ty, &[samp_arr, samp_slot]);
            let img_val = self.emit(op::Load, image, &[img_ptr]);
            let samp_val = self.emit(op::Load, sampler_ty, &[samp_ptr]);
            let combined = self.emit(op::SampledImage, sampled, &[img_val, samp_val]);
            return (combined, image);
        }
        let variable = self.textures.get(&number).copied().unwrap_or_else(|| {
            let (bank, offset) = (bank.into(), offset.into());
            let resource = Resource::Texture { bank, offset, count: 1, kind, depth };
            let variable = self.bind(0, sampled, resource);
            self.textures.insert(number, variable);
            variable
        });
        (self.emit(op::Load, sampled, &[variable]), image)
    }

    /// A component's bits. Each component is a sample of its own, and drivers make one of those that are the same.
    fn sample(&mut self, sample: Op, x: &[Id]) -> Id {
        const BIAS: u32 = 1;
        const LEVEL: u32 = 2;
        const OFFSETS: u32 = 8;
        let Op::Sample { texture: number, how, component, offsets } = sample else {
            unreachable!("only samples come here");
        };
        let Texture { kind, texel, depth, .. } = self.program.textures[usize::from(number)];
        let (int, float) = (self.int(), self.float());
        let of = self.kind(texel);
        let (texture, image) = self.load_texture(number);
        let (axes, is_array) = kind.axes();
        let (place, rest) = x.split_at(axes + usize::from(is_array));
        let mut rest = rest.iter().copied();
        let is_texel = how == Sampling::Texel;
        let mut parts = place.to_vec();
        let has_offsets = !is_texel || !self.rescale_texel(number, offsets, &mut parts);
        if !is_texel {
            for (at, part) in parts.iter_mut().enumerate() {
                let code = if at < axes { op::Bitcast } else { op::ConvertUToF };
                *part = self.emit(code, float, &[*part]);
            }
        }
        // Four texels at the middle of one begin with it. After Lichii, a 512th of a texel makes sure of that.
        let is_flat = matches!(kind, TextureKind::D2 | TextureKind::D2Array);
        if self.host.blurred_edges && is_flat && matches!(how, Sampling::Gather(_)) {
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
        if matches!(how, Sampling::Bias | Sampling::Level | Sampling::Texel) {
            let level = rest.next().expect("a level");
            mask |= if how == Sampling::Bias { BIAS } else { LEVEL };
            options.push(if is_texel { level } else { self.emit(op::Bitcast, float, &[level]) });
        }
        if has_offsets && offsets != [0; 3] {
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
            (Sampling::Level, None) => (op::ImageSampleExplicitLod, texture, None),
            (Sampling::Level, _) => (op::ImageSampleDrefExplicitLod, texture, reference),
            (Sampling::Texel, _) => (op::ImageFetch, self.emit(op::Image, image, &[texture]), None),
            (Sampling::Gather(of), None) => {
                (op::ImageGather, texture, Some(self.number(of.into())))
            }
            (Sampling::Gather(_), _) => (op::ImageDrefGather, texture, reference),
        };
        let mut words = vec![texture, place];
        words.extend(more);
        if mask != 0 {
            words.push(mask);
            words.extend(options);
        }
        // A comparison gives one value, and all others four.
        let is_one = depth && !matches!(how, Sampling::Gather(_));
        let value = if is_one {
            self.emit(code, float, &words)
        } else {
            let four = self.global(op::TypeVector, &[of, 4]);
            let value = self.emit(code, four, &words);
            self.emit(op::CompositeExtract, of, &[value, component.into()])
        };
        if of == int { value } else { self.on_ints(op::Bitcast, &[value]) }
    }

    /// An image, the type of its components, and the place that the first arguments give.
    fn image(&mut self, number: u16, x: &[Id], is_read: bool) -> (Id, Id, Id) {
        let Texture { bank, offset, kind, texel, .. } = self.program.images[usize::from(number)];
        let of = self.kind(texel);
        let (axes, is_array) = kind.axes();
        let dimension = match kind {
            TextureKind::D1 | TextureKind::D1Array => 0,
            TextureKind::D2 | TextureKind::D2Array => 1,
            _ => 2,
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
                let row = self.load_draw_row(resource);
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
                let variable = self.bind(0, image, resource);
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
        let by = self.emit(op::Bitcast, of, &[x[x.len() - 2]]);
        let old = self.emit(simple_atomic(atomic), of, &[at, scope, zero, by]);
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
        let kind = self.program.textures[usize::from(number)].kind;
        let int = self.int();
        let (texture, image) = self.load_texture(number);
        let texture = self.emit(op::Image, image, &[texture]);
        if place == 3 {
            return self.emit(op::ImageQueryLevels, int, &[texture]);
        }
        let (axes, is_array) = kind.axes();
        let is_cube = matches!(kind, TextureKind::Cube | TextureKind::CubeArray);
        let count = axes - usize::from(is_cube) + usize::from(is_array);
        if count == 1 {
            return self.emit(op::ImageQuerySizeLod, int, &[texture, level]);
        }
        let several = self.global(op::TypeVector, &[int, count as u32]);
        let size = self.emit(op::ImageQuerySizeLod, several, &[texture, level]);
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
        if place == INSTANCE {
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
            Output::Attribute(place) => (2, u32::from(place) - 32),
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
                _ => {
                    let one = self.number(1);
                    (self.global(op::TypeArray, &[int, one]), vec![(11, 20)])
                }
            };
            let start = match output {
                Output::Attribute(28..=31) => {
                    let parts = [0, 1, 2, 3]
                        .map(|part| self.global(op::Constant, &[float, unwritten(part)]));
                    let [x, y, z, w] = parts;
                    Some(self.global(op::ConstantComposite, &[kind, x, y, z, w]))
                }
                Output::Attribute(32..) => {
                    Some(self.global(op::Constant, &[float, unwritten(key.1 % 4)]))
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
        if !matches!(key.0, 0 | 4) {
            return (variable, kind);
        }
        let part = if key.0 == 0 { float } else { int };
        let (kind, at) = (self.pointer(OUTPUT, part), self.number(key.1));
        (self.emit(op::AccessChain, kind, &[variable, at]), part)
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

    /// Patches each resource's row-index `OpConstant` to match Lichii's canonical descriptor order:
    /// ConstantBuffers (sorted by bank), StorageBuffers, Textures, Images, offset by `bindless_first_row`.
    fn patch_bindless_rows(&mut self) {
        debug_assert_eq!(self.bindless_row_consts.len(), self.resources.len());
        let mut cbs: Vec<(u32, usize)> = Vec::new();
        let mut ssbos: Vec<usize> = Vec::new();
        let mut textures: Vec<usize> = Vec::new();
        let mut images: Vec<usize> = Vec::new();
        for (idx, resource) in self.resources.iter().enumerate() {
            match *resource {
                Resource::ConstantBuffer { bank, .. } => cbs.push((bank, idx)),
                Resource::StorageBuffer { .. } => ssbos.push(idx),
                Resource::Texture { .. } => textures.push(idx),
                Resource::Image { .. } => images.push(idx),
            }
        }
        cbs.sort_unstable_by_key(|&(bank, _)| bank);
        let mut row = self.host.bindless_first_row;
        for (_, idx) in cbs {
            self.globals[self.bindless_row_consts[idx]] = row;
            row += 1;
        }
        for idx in ssbos.into_iter().chain(textures).chain(images) {
            self.globals[self.bindless_row_consts[idx]] = row;
            row += 1;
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
    fn load_draw_row(&mut self, resource: Resource) -> Id {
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
        std::mem::swap(&mut self.code, &mut self.early);
        row
    }

    /// Where the next resource's address is, read before the program's first block: a pointer to `kind`.
    fn find(&mut self, kind: Id, resource: Resource) -> Id {
        let row = self.load_draw_row(resource);
        std::mem::swap(&mut self.code, &mut self.early);
        let int = self.int();
        let pair = self.global(op::TypeVector, &[int, 2]);
        let address = self.emit(op::VectorShuffle, pair, &[row, row, 0, 1]);
        let kind = self.pointer(BY_ADDRESS, kind);
        let address = self.emit(op::Bitcast, kind, &[address]);
        let (bytes, two) = (self.on_ints(op::CompositeExtract, &[row, 2]), self.number(2));
        let words = self.on_ints(op::ShiftRightLogical, &[bytes, two]);
        self.sizes_of.insert(address, words);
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
        if self.is_by_address() {
            return self.find(kind, resource);
        }
        let kind = self.pointer(class, kind);
        let variable = self.id();
        put(&mut self.globals, op::Variable, &[kind, variable, class]);
        put(&mut self.decorations, op::Decorate, &[variable, 34, self.set]);
        let binding = self.resources.len() as u32;
        put(&mut self.decorations, op::Decorate, &[variable, 33, binding]);
        self.resources.push(resource);
        self.others.push(variable);
        variable
    }

    /// A struct with one member, for a buffer.
    fn buffer_type(&mut self, member: Id, code: u16, stride: u32, more: &[u32]) -> Id {
        let mut words = vec![member];
        words.extend_from_slice(more);
        let known = self.shared.contains_key(&(code, words.clone()));
        let array = self.global(code, &words);
        let block = self.global(op::TypeStruct, &[array]);
        if !known {
            put(&mut self.decorations, op::Decorate, &[array, 6, stride]);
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
        let end = known.map_or(WHOLE, |offset| (offset & !3).saturating_add(4));
        for resource in &mut self.resources {
            if let Resource::ConstantBuffer { bank: of, size } = resource
                && *of == u32::from(bank)
            {
                *size = (*size).max(end.min(WHOLE));
            }
        }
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
        let inside = if let Some(&words) = self.sizes_of.get(&variable) {
            let at = if let Some(offset) = known {
                self.number(offset / 4)
            } else {
                let two = self.number(2);
                let at = self.on_ints(op::ShiftLeftLogical, &[row, two]);
                self.on_ints(op::BitwiseOr, &[at, word])
            };
            self.on_truths(op::ULessThan, &[at, words])
        } else {
            // Behind the largest buffer there is nothing, and the array has no such rows.
            let rows = self.number(WHOLE / 16);
            self.on_truths(op::ULessThan, &[row, rows])
        };
        let row = self.on_ints(op::Select, &[inside, row, zero]);
        let value = read(self, row);
        self.on_ints(op::Select, &[inside, value, zero])
    }

    /// The storage buffer that an access is in, the number of the word, and that of the byte in it.
    fn part(&mut self, access: Value, low: Id, written: bool) -> [Id; 3] {
        let address = self.program.arguments(access)[0];
        let pointer @ (bank, offset) = self.pointers[&address];
        let int = self.int();
        let variable = if let Some(&variable) = self.buffers.get(&pointer) {
            variable
        } else {
            let block = self.buffer_type(int, op::TypeRuntimeArray, 4, &[]);
            let resource = Resource::StorageBuffer { bank: bank.into(), offset, written: false };
            let variable = self.bind(STORAGE, block, resource);
            self.buffers.insert(pointer, variable);
            variable
        };
        for resource in &mut self.resources {
            if let Resource::StorageBuffer { bank: b, offset: o, written: w } = resource
                && (*b, *o) == (u32::from(bank), offset)
            {
                *w |= written;
            }
        }
        let [row, word] = [offset / 16, offset / 4 % 4].map(|x| self.number(x));
        let base = self.load_constant(bank, row, word, (Some(offset), offset));
        let mask = self.number(!(self.host.storage_alignment.max(1) - 1));
        let base = self.on_ints(op::BitwiseAnd, &[base, mask]);
        let bytes = self.on_ints(op::ISub, &[low, base]);
        let (two, three) = (self.number(2), self.number(3));
        let word = self.on_ints(op::ShiftRightLogical, &[bytes, two]);
        [variable, word, self.on_ints(op::BitwiseAnd, &[bytes, three])]
    }

    /// The word of a storage buffer that an access is in, and the bits before the bytes that it means.
    fn place(&mut self, access: Value, low: Id, written: bool) -> (Id, Id) {
        let [variable, word, byte] = self.part(access, low, written);
        let (int, eight, zero) = (self.int(), self.number(8), self.number(0));
        let before = self.on_ints(op::IMul, &[byte, eight]);
        let class = if self.is_by_address() { BY_ADDRESS } else { STORAGE };
        let kind = self.pointer(class, int);
        (self.emit(op::AccessChain, kind, &[variable, zero, word]), before)
    }

    /// The same for each kind of memory.
    fn word(&mut self, access: Value, space: Space, low: Id, written: bool) -> (Id, Id) {
        let Some(class) = class(space) else { return self.place(access, low, written) };
        let int = self.int();
        let variable = self.region(space);
        let (two, three, eight) = (self.number(2), self.number(3), self.number(8));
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

    /// Whether an access happens. Behind the end of memory nothing does. For storage buffers the host sees to that, but not when
    /// they are read by address.
    fn reaches(&mut self, access: Value, space: Space, low: Id, when: Id) -> Id {
        let inside = if space != Space::Global {
            let end = self.words_in(space).saturating_mul(4);
            let address = self.program.arguments(access)[0];
            if most(self.program, address, self.sizes.workgroup) < end {
                return when;
            }
            let end = self.number(end);
            self.on_truths(op::ULessThan, &[low, end])
        } else if self.is_by_address() {
            let [buffer, word, _] = self.part(access, low, false);
            let end = self.sizes_of[&buffer];
            self.on_truths(op::ULessThan, &[word, end])
        } else {
            return when;
        };
        self.on_truths(op::LogicalAnd, &[inside, when])
    }

    fn load(&mut self, value: Value, space: Space, bytes: u8, signed: bool, x: &[Id]) -> Id {
        let (int, zero) = (self.int(), self.number(0));
        let when = self.reaches(value, space, x[0], x[2]);
        let (before, then, merge) = (self.label, self.id(), self.id());
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::BranchConditional, &[when, then, merge]);
        self.start(then);
        let (at, by) = self.word(value, space, x[0], false);
        let mut loaded = self.read(at, space == Space::Global);
        if bytes < 4 {
            let rest = self.number(32 - 8 * u32::from(bytes));
            loaded = self.on_ints(op::ShiftRightLogical, &[loaded, by]);
            loaded = self.on_ints(op::ShiftLeftLogical, &[loaded, rest]);
            let code = if signed { op::ShiftRightArithmetic } else { op::ShiftRightLogical };
            loaded = self.on_ints(code, &[loaded, rest]);
        }
        self.branch(merge);
        self.start(merge);
        self.emit(op::Phi, int, &[zero, before, loaded, then])
    }

    fn store(&mut self, value: Value, space: Space, bytes: u8, x: &[Id]) -> Id {
        let when = self.reaches(value, space, x[0], x[2]);
        let (then, merge) = (self.id(), self.id());
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::BranchConditional, &[when, then, merge]);
        self.start(then);
        let (at, by) = self.word(value, space, x[0], true);
        if bytes == 4 && space == Space::Global && self.is_by_address() {
            self.plain(op::Store, &[at, x[3], 2, 4]);
        } else if bytes == 4 {
            self.plain(op::Store, &[at, x[3]]);
        } else {
            let mask = self.number((1 << (8 * u32::from(bytes))) - 1);
            let bits = self.on_ints(op::BitwiseAnd, &[x[3], mask]);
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
                // Another invocation can write the word's other bytes at the same time, so each step leaves them alone.
                let (scope, relaxed) = (self.scope(space), self.number(0));
                self.on_ints(op::AtomicAnd, &[at, scope, relaxed, hole]);
                self.on_ints(op::AtomicOr, &[at, scope, relaxed, bits]);
            }
        }
        self.branch(merge);
        self.start(merge);
        0
    }

    /// Who an atomic operation is for: the device, or the workgroup.
    fn scope(&mut self, space: Space) -> Id {
        self.number(if space == Space::Shared { 2 } else { 1 })
    }

    fn atomic(&mut self, value: Value, space: Space, atomic: Atomic, x: &[Id]) -> Id {
        let (int, zero) = (self.int(), self.number(0));
        let when = self.reaches(value, space, x[0], x[2]);
        let (before, then, merge) = (self.label, self.id(), self.id());
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::BranchConditional, &[when, then, merge]);
        self.start(then);
        let (at, _) = self.word(value, space, x[0], true);
        let scope = self.scope(space);
        let code = simple_atomic(atomic);
        let old = if code != 0 {
            self.on_ints(code, &[at, scope, zero, x[3]])
        } else if atomic == Atomic::CompareExchange {
            self.on_ints(op::AtomicCompareExchange, &[at, scope, zero, zero, x[3], x[4]])
        } else {
            self.until_kept(at, scope, |writer, old| writer.changed(atomic, old, x[3]))
        };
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
        let zero = self.number(0);
        let [head, inside, again, merge] = [(); 4].map(|()| self.id());
        self.branch(head);
        self.start(head);
        self.plain(op::LoopMerge, &[merge, again, 0]);
        self.branch(inside);
        self.start(inside);
        let old = self.on_ints(op::AtomicLoad, &[at, scope, zero]);
        let new = new(self, old);
        let found = self.on_ints(op::AtomicCompareExchange, &[at, scope, zero, zero, new, old]);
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
