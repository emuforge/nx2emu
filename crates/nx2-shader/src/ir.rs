//! The intermediate form: values that are written once, in blocks.
//!
//! A value is 32 bits or a truth value. Floats are their bits, and 64-bit numbers are two values. What an operation
//! does is [`compute`], which folds constants and which the evaluator uses, so there is one definition of it.
use crate::{TexelKind, TextureKind};

/// The result of an instruction: its place in [`Program::instructions`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Value(pub u32);

impl Value {
    /// The place as an index.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// How a float is made whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rounding {
    /// To the nearest, and to the even one of two.
    Even,
    /// Down.
    Down,
    /// Up.
    Up,
    /// Towards zero.
    Zero,
}

/// A function that hardware approximates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs, reason = "the names say it")]
pub enum Function {
    /// Of an angle in turns.
    Cos,
    /// Of an angle in turns.
    Sin,
    Exp2,
    Log2,
    Reciprocal,
    ReciprocalRoot,
    Root,
    Tanh,
}

/// What a program is told by the launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Input {
    /// The place in the workgroup, on an axis.
    Local(u8),
    /// The workgroup's number, on an axis.
    Group(u8),
    /// The place in the group of 32 that runs together.
    Lane,
    /// The place among the four pixels that are drawn together: 1 is to the right, 2 is below.
    Quad,
    /// 1.0, or -1.0 where the state has y the other way round.
    YDirection,
    /// Whether this fragment invocation is a helper invocation (`SR_THREAD_KILL`).
    HelperInvocation,
    /// Multisample sample index (`PIXLD.MY_INDEX`).
    SampleId,
    /// A convergence barrier's contents. No value here has them, so a program may only pass them on.
    Convergence,
}

/// How a pixel shader's input comes from the triangle's corners.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Between {
    /// The value of one corner. Also for what does not come from corners.
    Flat,
    /// In proportion on the screen.
    Screen,
    /// In proportion in space.
    Space,
}

/// What a stage hands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Output {
    /// A word of the attributes, by its place in bytes divided by 4.
    Attribute(u8),
    /// A component of a colour, four for each target.
    Color(u8),
    /// The pixel's depth.
    Depth,
    /// The samples that are written.
    Samples,
}

/// Which of the four pixels a value is from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Quad {
    /// Across: 1 is the other column, 2 the other row, 3 both.
    Across(u8),
    /// The pixel with this number.
    From(u8),
}

/// How a texture is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sampling {
    /// The level comes from how the coordinates change between pixels.
    Automatic,
    /// The same, and an argument is added to it.
    Bias,
    /// An argument is the level.
    Level,
    /// Explicit coordinate derivatives (`dPdx`, `dPdy`) follow the coordinates.
    Gradient,
    /// The coordinates are a texel's whole numbers, and an argument is the level.
    Texel,
    /// Multisample texel fetch: coordinates followed by sample index.
    TexelSample,
    /// One component, with this number, of the four texels that a linear filter would mix.
    Gather(u8),
    /// Per-tap offset gather (`TLD4.PTP`) with four `(dx, dy)` constant offsets.
    GatherPtp {
        /// Color component to gather (`0..4`).
        component: u8,
        /// Signed `(dx, dy)` texel offsets for each of the four gather taps.
        offsets: [[i8; 2]; 4],
    },
}

/// A draw-time stack-machine program (matching `shader_info::HandleOp`) computing a texture or
/// image handle from constant buffer and storage buffer words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandleProgram {
    /// Encoded `HandleOp` words; `HandleOp::Storage` operands are placeholder indices into
    /// `storage_refs` until patched to final canonical SSBO descriptor indices.
    pub code: Vec<u32>,
    /// Storage buffer pointers referenced by `HandleOp::Storage` instructions in `code`.
    pub storage_refs: Vec<crate::pointers::Pointer>,
}

/// A texture/image handle whose expression could not be resolved directly to a constant buffer
/// during lifting and will be compiled into a [`HandleProgram`] after pointer analysis.
#[derive(Clone, Debug)]
pub struct DeferredHandle {
    /// Whether this handle is for a storage image (`true`) or a sampled texture (`false`).
    pub is_image: bool,
    /// Slot index in [`Program::images`] or [`Program::textures`].
    pub slot: u16,
    /// IR value producing the texture/image handle.
    pub handle: Value,
    /// Predicate guard under which the texture/image instruction executes.
    pub guard: Value,
    /// Byte offset of the instruction in guest shader code.
    pub offset: u32,
    /// Disassembled instruction label for diagnostics.
    pub label: String,
}

/// A texture that a program uses, by the place of its handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Texture {
    /// The handle's bank.
    pub bank: u8,
    /// The handle's place in it, in bytes.
    pub offset: u16,
    /// What it is.
    pub kind: TextureKind,
    /// What its texels are.
    pub texel: TexelKind,
    /// Whether it is compared with a depth.
    pub depth: bool,
    /// Whether it is multisampled (`TLD.MS`).
    pub ms: bool,
    /// Index into [`Program::handle_programs`] when the handle is computed at draw time, or
    /// `u32::MAX` for a direct constant-buffer handle.
    pub handle_program: u32,
}

/// Where memory is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Space {
    /// The graphics processor's addresses, of 64 bits.
    Global,
    /// Shared by a workgroup.
    Shared,
    /// Each invocation's own.
    Local,
    /// What a task program writes, and its mesh workgroups read.
    Payload,
    /// The lines with the attributes of a mesh program's vertices and primitives.
    Lines,
    /// A mesh program's map, which has a byte for each corner of a primitive. Here it has a word for each byte, and the number
    /// of primitives in the fourth.
    Map,
}

/// What an atomic operation leaves in memory. Its result is what was there before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs, reason = "the names say it")]
pub enum Atomic {
    Add,
    Min {
        signed: bool,
    },
    Max {
        signed: bool,
    },
    And,
    Or,
    Xor,
    Exchange,
    /// One more, and from the value on, zero.
    Increment,
    /// One less, and from zero or from above the value, the value.
    Decrement,
    /// A sum of floats, rounded to the nearest.
    FloatAdd,
    /// The value where memory holds what is compared.
    CompareExchange,
}

impl Atomic {
    /// What memory gets.
    pub fn apply(self, old: u32, value: u32, compare: u32) -> u32 {
        let pair = [old, value];
        match self {
            Self::Add => old.wrapping_add(value),
            Self::Min { signed } => compute(Op::Min { signed }, &pair),
            Self::Max { signed } => compute(Op::Max { signed }, &pair),
            Self::And => old & value,
            Self::Or => old | value,
            Self::Xor => old ^ value,
            Self::Exchange => value,
            Self::Increment => {
                if old >= value {
                    0
                } else {
                    old + 1
                }
            }
            Self::Decrement => {
                if old == 0 || old > value {
                    value
                } else {
                    old - 1
                }
            }
            Self::FloatAdd => compute(Op::FloatAdd { flush: false }, &pair),
            Self::CompareExchange => {
                if old == compare {
                    value
                } else {
                    old
                }
            }
        }
    }
}

/// How the words of several lanes become one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs, reason = "the names say it")]
pub enum Reduction {
    Sum,
    Min { signed: bool },
    Max { signed: bool },
    And,
    Or,
    Xor,
}

/// What lanes say together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs, reason = "the names say it")]
pub enum Vote {
    All,
    Any,
    /// All say the same.
    Same,
}

/// What an instruction does. `flush` means that denormal floats are zero, as sources and as the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs, reason = "the names say it")]
pub enum Op {
    Const(u32),
    Bool(bool),
    /// The value that the edge brings. The arguments are in the order of [`Block::from`].
    Phi {
        truth: bool,
    },

    Add,
    Sub,
    Mul,
    MulHigh {
        signed: bool,
    },
    And,
    Or,
    Xor,
    Not,
    /// By 32 and more, the result is zero.
    ShiftLeft,
    /// By 32 and more, the result is zero, or the sign in each bit.
    ShiftRight {
        signed: bool,
    },
    Min {
        signed: bool,
    },
    Max {
        signed: bool,
    },
    CountOnes,
    Reverse,
    /// The number of the highest one, or for a signed negative number of the highest zero. All ones when there is none.
    HighestBit {
        signed: bool,
    },
    Equal,
    Less {
        signed: bool,
    },

    Both,
    Either,
    Differ,
    Invert,
    /// The second argument where the first holds, and the third elsewhere.
    Select,
    SelectBool,

    FloatAdd {
        flush: bool,
    },
    FloatMul {
        flush: bool,
    },
    /// A product and a sum, rounded once.
    FloatFused {
        flush: bool,
    },
    /// A number wins over what is not a number, and -0 is less than 0.
    FloatMin {
        flush: bool,
    },
    FloatMax {
        flush: bool,
    },
    /// False when one of them is not a number, as the two after it.
    FloatEqual {
        flush: bool,
    },
    FloatLess {
        flush: bool,
    },
    FloatLessEqual {
        flush: bool,
    },
    NotANumber,
    FloatRound {
        to: Rounding,
        flush: bool,
    },
    FloatFunction {
        function: Function,
        flush: bool,
    },
    ToFloat {
        signed: bool,
    },
    /// Cuts the fraction off, and stops at the largest and the smallest number. Not a number gives zero.
    ToInteger {
        signed: bool,
    },
    /// Unpacks one 16-bit binary16 lane (`high == false` for low 16 bits, `true` for high 16 bits)
    /// of a 32-bit word into an IEEE-754 binary32 float (bits).
    UnpackHalf {
        high: bool,
    },
    /// Packs two IEEE-754 binary32 floats (bits: `[low, high]`) into a pair of binary16 halves
    /// using round-to-nearest-even.
    PackHalf2,

    Input(Input),
    /// A word of a constant buffer, at an offset in bytes whose lowest two bits do not count.
    LoadConstant {
        bank: u8,
    },
    /// Reads 1, 2 or 4 bytes. Arguments: address low, address high, and whether it happens. Zero where it does not.
    Load {
        space: Space,
        bytes: u8,
        signed: bool,
    },
    /// The same for a write, with the value as the fourth argument.
    Store {
        space: Space,
        bytes: u8,
    },
    /// The same for a word that is read and written at once, with what is compared as the fifth.
    Atomic {
        space: Space,
        atomic: Atomic,
    },
    /// Everybody in the workgroup waits here, and then sees what the others have written.
    Barrier,
    /// The same, and it says whether the argument holds for anybody.
    Meet,
    /// What was written before it can be seen before what is written after it.
    Fence {
        workgroup: bool,
    },
    /// Arguments: a truth value, and whether the lane takes part.
    Vote(Vote),
    /// Whether a word is the same in all lanes that take part. Arguments: the word, and whether this lane does.
    SameWord,
    /// A word of all lanes that take part, made into one. Arguments: the word, and whether this lane does.
    Reduce(Reduction),
    /// A bit for each lane whose first argument holds. The second says whether the lane takes part.
    Ballot,
    /// Another lane's value. Arguments: the value, the lane, and whether this one takes part.
    Shuffle,
    /// The same among four pixels. Arguments: the value, and whether this one takes part.
    Quad(Quad),
    /// A word of the attributes, by its place in bytes divided by 4.
    Attribute {
        place: u8,
        between: Between,
        /// At the middle of the part of the pixel that is covered.
        centroid: bool,
    },
    /// A component of a texture's value, by the texture's number in the program. Arguments: the coordinates, the layer as a
    /// whole number, the level or what is added to it, and what a depth is compared with. Each is there if it applies.
    Sample {
        texture: u16,
        how: Sampling,
        component: u8,
        /// Added to the coordinates, in texels.
        offsets: [i8; 3],
    },
    /// A texture's size at the level that is the argument, by the axis, with the layers behind the axes. 3 is the number
    /// of levels.
    TextureSize {
        texture: u16,
        place: u8,
    },
    /// Which level a sample would take, as a float, from how the coordinates differ in the neighbouring pixels. Arguments: the
    /// coordinates. With `is_kept`, one that the texture has, and otherwise the one that the size asks for.
    TextureLevel {
        texture: u16,
        is_kept: bool,
    },
    /// A component of a texel of an image, by the image's number in the program. Arguments: the coordinates and the layer as
    /// whole numbers, and whether it happens.
    ImageLoad {
        image: u16,
        component: u8,
    },
    /// Arguments: the same, with the four components before the last.
    ImageStore {
        image: u16,
    },
    /// Changes a texel with one component of 32 bits, and gives what was there. Arguments: as for [`Op::ImageLoad`], with the
    /// word before the last.
    ImageAtomic {
        image: u16,
        atomic: Atomic,
    },
    /// Arguments: the value, and whether it happens.
    Export(Output),
    /// Where the argument holds, the pixel is not drawn. It still runs on, as others may need its values.
    Discard,
    /// Warp-wide 16x8x{8,16} FP16 matrix multiply-accumulate (`HMMA`). Arguments: `a0..a3`,
    /// `b0..b1`, `c0..c1` (or `c0..c3` when `f32_acc` is true). Produces word `word` of D.
    Hmma {
        depth: u8,
        f32_acc: bool,
        word: u8,
    },
}

impl Op {
    /// Whether the result is a truth value.
    pub fn is_truth(self) -> bool {
        match self {
            Self::Phi { truth } => truth,
            Self::Bool(_)
            | Self::Equal
            | Self::Less { .. }
            | Self::Both
            | Self::Either
            | Self::Differ
            | Self::Invert
            | Self::SelectBool
            | Self::FloatEqual { .. }
            | Self::FloatLess { .. }
            | Self::FloatLessEqual { .. }
            | Self::NotANumber
            | Self::Meet
            | Self::Vote(_)
            | Self::SameWord => true,
            _ => false,
        }
    }

    /// Whether its result depends on nothing but its arguments.
    fn is_pure(self) -> bool {
        !matches!(
            self,
            Self::Phi { .. }
                | Self::Input(_)
                | Self::LoadConstant { .. }
                | Self::Load { .. }
                | Self::Store { .. }
                | Self::Atomic { .. }
                | Self::Barrier
                | Self::Meet
                | Self::Fence { .. }
                | Self::Vote(_)
                | Self::SameWord
                | Self::Reduce(_)
                | Self::Ballot
                | Self::Shuffle
                | Self::Hmma { .. }
        ) && !self.is_drawing()
    }

    /// Whether it needs what draws, which `eval.rs` does not have.
    pub fn is_drawing(self) -> bool {
        matches!(
            self,
            Self::Quad(_)
                | Self::Attribute { .. }
                | Self::Sample { .. }
                | Self::TextureSize { .. }
                | Self::TextureLevel { .. }
                | Self::ImageLoad { .. }
                | Self::ImageStore { .. }
                | Self::ImageAtomic { .. }
                | Self::Export(_)
                | Self::Discard
                | Self::Input(
                    Input::Quad | Input::YDirection | Input::HelperInvocation | Input::SampleId
                )
        )
    }

    /// Whether it does something that other invocations can see, or waits for them.
    pub fn has_effect(self) -> bool {
        matches!(
            self,
            Self::Store { .. }
                | Self::ImageStore { .. }
                | Self::ImageAtomic { .. }
                | Self::Atomic { .. }
                | Self::Barrier
                | Self::Meet
                | Self::Fence { .. }
                | Self::Export(_)
                | Self::Discard
        )
    }

    /// Whether the result depends on which lanes run together.
    pub fn counts_lanes(self) -> bool {
        matches!(
            self,
            Self::Vote(_)
                | Self::SameWord
                | Self::Reduce(_)
                | Self::Ballot
                | Self::Shuffle
                | Self::Hmma { .. }
                | Self::Input(Input::Lane)
        )
    }

    /// Whether denormals are flushed, for the operations on floats that can do it.
    pub fn flushes(self) -> Option<bool> {
        match self {
            Self::FloatAdd { flush }
            | Self::FloatMul { flush }
            | Self::FloatFused { flush }
            | Self::FloatMin { flush }
            | Self::FloatMax { flush }
            | Self::FloatEqual { flush }
            | Self::FloatLess { flush }
            | Self::FloatLessEqual { flush }
            | Self::FloatRound { flush, .. }
            | Self::FloatFunction { flush, .. } => Some(flush),
            _ => None,
        }
    }

    /// Makes an operation on floats flush denormals.
    pub(crate) fn set_flush(&mut self) {
        match self {
            Self::FloatMul { flush } | Self::FloatFunction { flush, .. } => *flush = true,
            _ => {}
        }
    }
}

/// An operation with its arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instruction {
    /// What it does.
    pub op: Op,
    /// What with.
    pub arguments: Vec<Value>,
}

/// Where a block goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// To this block.
    Jump(usize),
    /// To the first where the value holds, and to the second elsewhere.
    Branch(Value, usize, usize),
    /// The invocation is done.
    Exit,
}

impl End {
    /// The blocks that can follow. Both sides of a branch, also when they are the same.
    pub fn targets(self) -> impl DoubleEndedIterator<Item = usize> {
        let targets = match self {
            Self::Jump(to) => [Some(to), None],
            Self::Branch(_, yes, no) => [Some(yes), Some(no)],
            Self::Exit => [None, None],
        };
        targets.into_iter().flatten()
    }
}

/// Instructions that run one after another.
#[derive(Clone, Debug)]
pub struct Block {
    /// The blocks before it, each once.
    pub from: Vec<usize>,
    /// What it does. Phis come first.
    pub instructions: Vec<Value>,
    /// Where it goes.
    pub end: End,
}

/// A program. Blocks are in reverse postorder: a block comes after those before it, except where a loop goes back.
#[derive(Clone, Debug, Default)]
pub struct Program {
    /// Every value's instruction. Those in no block are not used.
    pub instructions: Vec<Instruction>,
    /// The blocks. The first is the entry, and nothing goes back to it.
    pub blocks: Vec<Block>,
    /// The textures that its samples name by number.
    pub textures: Vec<Texture>,
    /// The images that its loads and stores name by number.
    pub images: Vec<Texture>,
    /// Draw-time handle programs referenced by `Texture::handle_program`.
    pub handle_programs: Vec<HandleProgram>,
    /// Unresolved non-cbuf texture/image handles awaiting [`crate::handles::compile`].
    pub deferred_handles: Vec<DeferredHandle>,
    /// Whether any global memory instruction had a strong memory order qualifier.
    pub coherent_global: bool,
    /// Whether any image instruction had a strong memory order qualifier.
    pub coherent_image: bool,
}

fn flushed(bits: u32) -> u32 {
    if bits & 0x7f80_0000 == 0 { bits & 0x8000_0000 } else { bits }
}

fn f16_to_f32_bits(half: u16) -> u32 {
    let sign = u32::from(half & 0x8000) << 16;
    let exp = u32::from((half >> 10) & 0x1f);
    let mant = u32::from(half & 0x3ff);
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            ((mant as f32) * f32::from_bits(0x3380_0000)).to_bits() | sign
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    }
}

fn f32_bits_to_f16(bits: u32) -> u16 {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7fff_ffff;
    if abs > 0x7f80_0000 {
        return 0x7e00;
    }
    if abs >= 0x4780_0000 {
        return sign | 0x7c00;
    }
    if abs < 0x3880_0000 {
        if abs == 0 {
            return sign;
        }
        let exp = abs >> 23;
        let shift = 126u32.saturating_sub(exp);
        if shift >= 25 {
            return sign;
        }
        let sig = (abs & 0x007f_ffff) | 0x0080_0000;
        let kept = sig >> shift;
        let rem = sig & ((1u32 << shift) - 1);
        let half_bit = 1u32 << (shift - 1);
        let up = rem > half_bit || (rem == half_bit && (kept & 1) != 0);
        return sign | ((kept + u32::from(up)) as u16);
    }
    let rebased = abs - (112 << 23);
    let kept = rebased >> 13;
    let rem = rebased & 0x1fff;
    let up = rem > 0x1000 || (rem == 0x1000 && (kept & 1) != 0);
    sign | ((kept + u32::from(up)) as u16)
}

/// What a pure operation gives. Truth values are 0 and 1.
pub fn compute(op: Op, arguments: &[u32]) -> u32 {
    let flush = op.flushes() == Some(true);
    let raw = |at: usize| arguments[at];
    let float = |at: usize| f32::from_bits(if flush { flushed(raw(at)) } else { raw(at) });
    let result = |value: f32| if flush { flushed(value.to_bits()) } else { value.to_bits() };
    match op {
        Op::Const(value) => value,
        Op::Bool(value) => value.into(),
        Op::Add => raw(0).wrapping_add(raw(1)),
        Op::Sub => raw(0).wrapping_sub(raw(1)),
        Op::Mul => raw(0).wrapping_mul(raw(1)),
        Op::MulHigh { signed: false } => ((u64::from(raw(0)) * u64::from(raw(1))) >> 32) as u32,
        Op::MulHigh { signed: true } => {
            ((i64::from(raw(0) as i32) * i64::from(raw(1) as i32)) >> 32) as u32
        }
        Op::And => raw(0) & raw(1),
        Op::Or => raw(0) | raw(1),
        Op::Xor => raw(0) ^ raw(1),
        Op::Not => !raw(0),
        Op::ShiftLeft => raw(0).checked_shl(raw(1)).unwrap_or(0),
        Op::ShiftRight { signed: false } => raw(0).checked_shr(raw(1)).unwrap_or(0),
        Op::ShiftRight { signed: true } => (raw(0) as i32 >> raw(1).min(31)) as u32,
        Op::Min { signed: false } => raw(0).min(raw(1)),
        Op::Min { signed: true } => (raw(0) as i32).min(raw(1) as i32) as u32,
        Op::Max { signed: false } => raw(0).max(raw(1)),
        Op::Max { signed: true } => (raw(0) as i32).max(raw(1) as i32) as u32,
        Op::CountOnes => raw(0).count_ones(),
        Op::Reverse => raw(0).reverse_bits(),
        Op::HighestBit { signed } => {
            let bits = if signed && raw(0) >> 31 != 0 { !raw(0) } else { raw(0) };
            31_u32.wrapping_sub(bits.leading_zeros())
        }
        Op::Equal => (raw(0) == raw(1)).into(),
        Op::Less { signed: false } => (raw(0) < raw(1)).into(),
        Op::Less { signed: true } => ((raw(0) as i32) < raw(1) as i32).into(),
        Op::Both => raw(0) & raw(1),
        Op::Either => raw(0) | raw(1),
        Op::Differ => raw(0) ^ raw(1),
        Op::Invert => raw(0) ^ 1,
        Op::Select | Op::SelectBool => raw(if raw(0) != 0 { 1 } else { 2 }),
        Op::FloatAdd { .. } => result(float(0) + float(1)),
        Op::FloatMul { .. } => result(float(0) * float(1)),
        Op::FloatFused { .. } => result(float(0).mul_add(float(1), float(2))),
        Op::FloatMin { .. } | Op::FloatMax { .. } => {
            let (a, b) = (float(0), float(1));
            let first = if a.is_nan() || b.is_nan() {
                b.is_nan()
            } else {
                a.total_cmp(&b).is_lt() == matches!(op, Op::FloatMin { .. })
            };
            result(if first { a } else { b })
        }
        Op::FloatEqual { .. } => (float(0) == float(1)).into(),
        Op::FloatLess { .. } => (float(0) < float(1)).into(),
        Op::FloatLessEqual { .. } => (float(0) <= float(1)).into(),
        Op::NotANumber => float(0).is_nan().into(),
        Op::FloatRound { to, .. } => result(match to {
            Rounding::Even => float(0).round_ties_even(),
            Rounding::Down => float(0).floor(),
            Rounding::Up => float(0).ceil(),
            Rounding::Zero => float(0).trunc(),
        }),
        Op::FloatFunction { function, .. } => {
            let x = f64::from(float(0));
            let angle = (x - x.round_ties_even()) * std::f64::consts::TAU;
            result(match function {
                Function::Cos => angle.cos(),
                Function::Sin => angle.sin(),
                Function::Exp2 => x.exp2(),
                Function::Log2 => x.log2(),
                Function::Reciprocal => x.recip(),
                Function::ReciprocalRoot => x.sqrt().recip(),
                Function::Root => x.sqrt(),
                Function::Tanh => x.tanh(),
            } as f32)
        }
        Op::ToFloat { signed: false } => (raw(0) as f32).to_bits(),
        Op::ToFloat { signed: true } => (raw(0) as i32 as f32).to_bits(),
        Op::ToInteger { signed: false } => float(0) as u32,
        Op::ToInteger { signed: true } => float(0) as i32 as u32,
        Op::UnpackHalf { high } => {
            let half = if high { (raw(0) >> 16) as u16 } else { raw(0) as u16 };
            f16_to_f32_bits(half)
        }
        Op::PackHalf2 => {
            let lo = u32::from(f32_bits_to_f16(raw(0)));
            let hi = u32::from(f32_bits_to_f16(raw(1)));
            lo | (hi << 16)
        }
        Op::Phi { .. }
        | Op::Input(_)
        | Op::LoadConstant { .. }
        | Op::Load { .. }
        | Op::Store { .. }
        | Op::Atomic { .. }
        | Op::Barrier
        | Op::Meet
        | Op::Fence { .. }
        | Op::Vote(_)
        | Op::SameWord
        | Op::Reduce(_)
        | Op::Ballot
        | Op::Shuffle
        | Op::Quad(_)
        | Op::Attribute { .. }
        | Op::Sample { .. }
        | Op::TextureSize { .. }
        | Op::TextureLevel { .. }
        | Op::ImageLoad { .. }
        | Op::ImageStore { .. }
        | Op::ImageAtomic { .. }
        | Op::Export(_)
        | Op::Discard
        | Op::Hmma { .. } => unreachable!("{op:?} is not pure"),
    }
}

impl Program {
    /// A value's operation.
    pub fn op(&self, value: Value) -> Op {
        self.instructions[value.index()].op
    }

    /// A value's arguments.
    pub fn arguments(&self, value: Value) -> &[Value] {
        &self.instructions[value.index()].arguments
    }

    pub(crate) fn constant(&self, value: Value) -> Option<u32> {
        match self.op(value) {
            Op::Const(value) => Some(value),
            Op::Bool(value) => Some(value.into()),
            _ => None,
        }
    }

    /// Adds an instruction to a block, or finds a value that is the same without one.
    pub(crate) fn emit(&mut self, block: usize, op: Op, arguments: &[Value]) -> Value {
        if op.is_pure()
            && let Some(value) = self.simplified(block, op, arguments)
        {
            return value;
        }
        let value = Value(self.instructions.len() as u32);
        self.instructions.push(Instruction { op, arguments: arguments.to_vec() });
        self.blocks[block].instructions.push(value);
        value
    }

    fn simplified(&mut self, block: usize, op: Op, arguments: &[Value]) -> Option<Value> {
        let known: Vec<Option<u32>> = arguments.iter().map(|&value| self.constant(value)).collect();
        if !arguments.is_empty() && known.iter().all(Option::is_some) {
            let known: Vec<u32> = known.into_iter().flatten().collect();
            let value = compute(op, &known);
            let op = if op.is_truth() { Op::Bool(value != 0) } else { Op::Const(value) };
            return Some(self.emit(block, op, &[]));
        }
        let same = arguments.len() == 2 && arguments[0] == arguments[1];
        let is = |at: usize, value: u32| known[at] == Some(value);
        match op {
            Op::Add | Op::Or | Op::Xor | Op::Either | Op::Differ if is(1, 0) => Some(arguments[0]),
            Op::Add | Op::Or | Op::Xor | Op::Either | Op::Differ if is(0, 0) => Some(arguments[1]),
            Op::Sub | Op::ShiftLeft | Op::ShiftRight { .. } if is(1, 0) => Some(arguments[0]),
            Op::Mul if is(1, 1) => Some(arguments[0]),
            Op::Mul if is(0, 1) => Some(arguments[1]),
            Op::And if is(1, !0) => Some(arguments[0]),
            Op::And if is(0, !0) => Some(arguments[1]),
            Op::Both if is(1, 1) => Some(arguments[0]),
            Op::Both if is(0, 1) => Some(arguments[1]),
            Op::And | Op::Mul if is(0, 0) || is(1, 0) => Some(self.emit(block, Op::Const(0), &[])),
            Op::Both if is(0, 0) || is(1, 0) => Some(self.emit(block, Op::Bool(false), &[])),
            Op::Either if is(0, 1) || is(1, 1) => Some(self.emit(block, Op::Bool(true), &[])),
            Op::Less { .. } if same => Some(self.emit(block, Op::Bool(false), &[])),
            Op::Less { signed: false } if is(1, 0) => Some(self.emit(block, Op::Bool(false), &[])),
            Op::Select | Op::SelectBool if is(0, 1) || arguments[1] == arguments[2] => {
                Some(arguments[1])
            }
            Op::Select | Op::SelectBool if is(0, 0) => Some(arguments[2]),
            _ => None,
        }
    }

    /// Collapses trivial phis and folds newly exposed constants/identities, updating any tracked
    /// values (such as deferred texture handles) to their canonical representatives.
    pub(crate) fn collapse_and_fold(&mut self, tracked: &mut [Value]) {
        let mut same: Vec<Value> = (0..self.instructions.len() as u32).map(Value).collect();
        fn find(same: &mut [Value], mut value: Value) -> Value {
            while same[value.index()] != value {
                same[value.index()] = same[same[value.index()].index()];
                value = same[value.index()];
            }
            value
        }
        loop {
            let mut changed = false;
            for block in &self.blocks {
                for &phi in &block.instructions {
                    if !matches!(self.op(phi), Op::Phi { .. }) || same[phi.index()] != phi {
                        continue;
                    }
                    let mut only = None;
                    let mut several = false;
                    for &argument in self.arguments(phi) {
                        let argument = find(&mut same, argument);
                        if argument != phi && only.is_some_and(|only| only != argument) {
                            several = true;
                            break;
                        }
                        if argument != phi {
                            only = Some(argument);
                        }
                    }
                    if let (false, Some(only)) = (several, only) {
                        same[phi.index()] = only;
                        changed = true;
                    }
                }
            }
            // Rewrite arguments to canonical values and fold pure ops exposed by phi collapse.
            for idx in 0..self.instructions.len() {
                let value = Value(idx as u32);
                if same[idx] != value {
                    continue;
                }
                for arg_idx in 0..self.instructions[idx].arguments.len() {
                    let arg = self.instructions[idx].arguments[arg_idx];
                    self.instructions[idx].arguments[arg_idx] = find(&mut same, arg);
                }
                let op = self.instructions[idx].op;
                if !op.is_pure() || matches!(op, Op::Const(_) | Op::Bool(_)) {
                    continue;
                }
                let args = &self.instructions[idx].arguments;
                let known: Vec<Option<u32>> = args.iter().map(|&v| self.constant(v)).collect();
                if !args.is_empty() && known.iter().all(Option::is_some) {
                    let vals: Vec<u32> = known.into_iter().flatten().collect();
                    let result = compute(op, &vals);
                    self.instructions[idx].op =
                        if op.is_truth() { Op::Bool(result != 0) } else { Op::Const(result) };
                    self.instructions[idx].arguments.clear();
                    changed = true;
                    continue;
                }
                let same_args = args.len() == 2 && args[0] == args[1];
                let is = |at: usize, val: u32| known.get(at).copied().flatten() == Some(val);
                let replacement = match op {
                    Op::Add | Op::Or | Op::Xor | Op::Either | Op::Differ if is(1, 0) => {
                        Some(args[0])
                    }
                    Op::Add | Op::Or | Op::Xor | Op::Either | Op::Differ if is(0, 0) => {
                        Some(args[1])
                    }
                    Op::Sub | Op::ShiftLeft | Op::ShiftRight { .. } if is(1, 0) => Some(args[0]),
                    Op::Mul if is(1, 1) => Some(args[0]),
                    Op::Mul if is(0, 1) => Some(args[1]),
                    Op::And if is(1, !0) => Some(args[0]),
                    Op::And if is(0, !0) => Some(args[1]),
                    Op::Both if is(1, 1) => Some(args[0]),
                    Op::Both if is(0, 1) => Some(args[1]),
                    Op::Select | Op::SelectBool if is(0, 1) || args[1] == args[2] => Some(args[1]),
                    Op::Select | Op::SelectBool if is(0, 0) => Some(args[2]),
                    _ => None,
                };
                if let Some(rep) = replacement {
                    let rep = find(&mut same, rep);
                    if rep != value {
                        same[idx] = rep;
                        changed = true;
                    }
                } else {
                    let const_op = match op {
                        Op::And | Op::Mul if is(0, 0) || is(1, 0) => Some(Op::Const(0)),
                        Op::Both if is(0, 0) || is(1, 0) => Some(Op::Bool(false)),
                        Op::Either if is(0, 1) || is(1, 1) => Some(Op::Bool(true)),
                        Op::Less { .. } if same_args => Some(Op::Bool(false)),
                        Op::Less { signed: false } if is(1, 0) => Some(Op::Bool(false)),
                        _ => None,
                    };
                    if let Some(const_op) = const_op {
                        self.instructions[idx].op = const_op;
                        self.instructions[idx].arguments.clear();
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for instruction in &mut self.instructions {
            for argument in &mut instruction.arguments {
                *argument = find(&mut same, *argument);
            }
        }
        for block in &mut self.blocks {
            if let End::Branch(condition, ..) = &mut block.end {
                *condition = find(&mut same, *condition);
            }
        }
        for value in tracked {
            *value = find(&mut same, *value);
        }
    }

    /// Removes every instruction whose result nothing uses.
    pub(crate) fn eliminate_dead_code(&mut self) {
        let mut used = vec![false; self.instructions.len()];
        let mut work = Vec::new();
        for block in &self.blocks {
            if let End::Branch(condition, ..) = block.end {
                work.push(condition);
            }
            let instructions = &self.instructions;
            let stores = block
                .instructions
                .iter()
                .filter(|value| instructions[value.index()].op.has_effect());
            work.extend(stores);
        }
        for deferred in &self.deferred_handles {
            work.push(deferred.handle);
            work.push(deferred.guard);
        }
        while let Some(value) = work.pop() {
            if !std::mem::replace(&mut used[value.index()], true) {
                work.extend(self.arguments(value));
            }
        }
        for block in &mut self.blocks {
            block.instructions.retain(|value| used[value.index()]);
        }
    }

    /// Takes out phis that only ever have one value, folds constants, and removes unused instructions.
    pub(crate) fn clean(&mut self) {
        let mut tracked = Vec::with_capacity(self.deferred_handles.len() * 2);
        for d in &self.deferred_handles {
            tracked.push(d.handle);
            tracked.push(d.guard);
        }
        self.collapse_and_fold(&mut tracked);
        for (i, d) in self.deferred_handles.iter_mut().enumerate() {
            d.handle = tracked[i * 2];
            d.guard = tracked[i * 2 + 1];
        }
        self.eliminate_dead_code();
    }

    /// For each block the one that every way to it goes through last. The entry has itself.
    pub fn dominators(&self) -> Vec<usize> {
        // Cooper, Harvey and Kennedy: "A Simple, Fast Dominance Algorithm".
        let none = usize::MAX;
        let mut dominators = vec![none; self.blocks.len()];
        dominators[0] = 0;
        loop {
            let mut changed = false;
            for (at, block) in self.blocks.iter().enumerate().skip(1) {
                let mut new = none;
                for &from in &block.from {
                    if dominators[from] == none {
                        continue;
                    }
                    let (mut a, mut b) = (from, if new == none { from } else { new });
                    while a != b {
                        if a > b {
                            a = dominators[a];
                        } else {
                            b = dominators[b];
                        }
                    }
                    new = a;
                }
                if dominators[at] != new {
                    dominators[at] = new;
                    changed = true;
                }
            }
            if !changed {
                return dominators;
            }
        }
    }
}
