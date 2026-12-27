//! Every instruction's fields and where they are. The decoder, the disassembler and the assembler all read this table.
//!
//! The places are from Mesa's NAK compiler (`sm70_encode.rs`, MIT, for shader model 86). What only the upstream reference knows has a
//! comment that says so. A name that nobody has confirmed is marked as a guess.

use super::{Field, Op};

/// A name that stands for no known meaning. A value with it is an error.
pub(super) const BAD: &str = "?";

/// What a field holds.
#[derive(Clone, Copy, Debug)]
pub(super) enum Kind {
    /// A register. 255 is RZ.
    Gpr,
    /// A uniform register, of 6 bits. 63 is URZ.
    Ugpr,
    /// A predicate that is written. 7 is PT.
    Pred,
    /// The same for a uniform predicate.
    Upred,
    /// A predicate that is read, with the bit that inverts it.
    PredIn { not: u8 },
    /// The same for a uniform predicate.
    UpredIn { not: u8 },
    /// A predicate that is read, stored as 7 minus its number.
    PredReversed { not: u8 },
    /// A convergence barrier register.
    Barrier,
    /// A source whose place depends on the form.
    Slot(Slot, Modifiers),
    /// One bit with a name.
    Flag(&'static str),
    /// A name for each value. The empty one is not printed.
    Names(&'static [&'static str]),
    /// A number that is always printed.
    Imm,
    /// The same with a sign.
    SignedImm,
    /// A number with a key, printed when it is not zero.
    Number(&'static str),
    /// A signed distance from the next instruction, in units of 4 bytes.
    Relative,
    /// `c[bank][offset]` of a texture's handle: a word's number in 14 bits, then the bank in 5.
    TextureHandle,
    /// `c[bank][offset]`: 16 bits of offset, then 5 of bank.
    Constant,
    /// A part that the instruction does not use, and that compilers fill with zeros or with ones.
    Spare(&'static str),
    /// Bits that belong to the instruction and whose meaning is not known.
    Unexplained(&'static str),
}

/// Which source of an arithmetic instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Slot {
    A,
    B,
    C,
    /// The second source, in B's place for forms 1, 4, 5 and 6, and in C's for 2, 3 and 7.
    Either,
}

/// What can be done to a source first.
#[derive(Clone, Copy, Debug)]
pub(super) struct Modifiers {
    pub negate: bool,
    pub absolute: bool,
    /// The bit that negates inverts all bits.
    pub invert: bool,
    /// Which part of the register is read: names, by the two bits' value.
    pub part: Option<&'static [&'static str]>,
    /// Bit 75 belongs to something else, so a source in bits 64 to 71 cannot be negated.
    pub not_upper: bool,
    /// The packed half forms keep the modifiers of a source in bits 64 to 71 at other places.
    pub half: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Layout {
    pub field: Field,
    pub kind: Kind,
    pub start: u8,
    pub len: u8,
    /// Where the field's upper bits are, when it is in two parts.
    pub upper: (u8, u8),
}

/// The 12-bit opcodes of an entry.
#[derive(Clone, Copy, Debug)]
pub(super) enum Codes {
    One(u16),
    /// 9 bits, and in the three above them the form: a bit is set in `forms` for each that exists.
    Forms {
        base: u16,
        forms: u8,
    },
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Spec {
    pub op: Op,
    pub name: &'static str,
    pub codes: Codes,
    /// Whether sources, destination and guard are uniform.
    pub uniform: bool,
    /// Bits that have to have a value: start, length, value.
    pub when: &'static [(u8, u8, u32)],
    pub fields: &'static [Layout],
}

const NONE: Modifiers = Modifiers {
    negate: false,
    absolute: false,
    invert: false,
    part: None,
    not_upper: false,
    half: false,
};
const NEG: Modifiers = Modifiers { negate: true, ..NONE };
const NEG_NOT_UPPER: Modifiers = Modifiers { not_upper: true, ..NEG };
const FLOAT: Modifiers = Modifiers { absolute: true, ..NEG };
const INVERT: Modifiers = Modifiers { invert: true, ..NONE };
/// Both halves of a packed pair: as they are, one 32-bit float for both, the low one twice, the high one twice.
const PAIR: Modifiers =
    Modifiers { part: Some(&["", "F32", "H0_H0", "H1_H1"]), half: true, ..FLOAT };
/// One half of a register.
const HALF: Modifiers = Modifiers { part: Some(&["", "H1", BAD, BAD]), ..FLOAT };
/// One byte, or one half when the source has 16 bits.
const BYTE: Modifiers = Modifiers { part: Some(&["", "P1", "P2", "P3"]), ..NONE };

const fn at(field: Field, kind: Kind, start: u8, len: u8) -> Layout {
    Layout { field, kind, start, len, upper: (0, 0) }
}
const fn gpr(field: Field, start: u8) -> Layout {
    at(field, Kind::Gpr, start, 8)
}
const fn ugpr(field: Field, start: u8) -> Layout {
    at(field, Kind::Ugpr, start, 6)
}
const fn pred(field: Field, start: u8) -> Layout {
    at(field, Kind::Pred, start, 3)
}
const fn upred(field: Field, start: u8) -> Layout {
    at(field, Kind::Upred, start, 3)
}
const fn pred_in(field: Field, start: u8) -> Layout {
    at(field, Kind::PredIn { not: start + 3 }, start, 3)
}
const fn upred_in(field: Field, start: u8) -> Layout {
    at(field, Kind::UpredIn { not: start + 3 }, start, 3)
}
const fn slot(field: Field, slot: Slot, modifiers: Modifiers) -> Layout {
    at(field, Kind::Slot(slot, modifiers), 0, 0)
}
const fn a(modifiers: Modifiers) -> Layout {
    slot(Field::A, Slot::A, modifiers)
}
const fn b(modifiers: Modifiers) -> Layout {
    slot(Field::B, Slot::B, modifiers)
}
const fn c(modifiers: Modifiers) -> Layout {
    slot(Field::C, Slot::C, modifiers)
}
const fn either(modifiers: Modifiers) -> Layout {
    slot(Field::B, Slot::Either, modifiers)
}
const fn flag(field: Field, start: u8, name: &'static str) -> Layout {
    at(field, Kind::Flag(name), start, 1)
}
const fn names(field: Field, start: u8, len: u8, names: &'static [&'static str]) -> Layout {
    at(field, Kind::Names(names), start, len)
}
const fn number(field: Field, start: u8, len: u8, key: &'static str) -> Layout {
    at(field, Kind::Number(key), start, len)
}
const fn split(layout: Layout, start: u8, len: u8) -> Layout {
    Layout { upper: (start, len), ..layout }
}

const DST: Layout = gpr(Field::Destination, 16);
const UDST: Layout = ugpr(Field::Destination, 16);
const DST2: Layout = gpr(Field::Destination2, 64);
const A24: Layout = gpr(Field::A, 24);
const B32: Layout = gpr(Field::B, 32);
const C64: Layout = gpr(Field::C, 64);
const P81: Layout = pred(Field::PredicateOut, 81);
const Q84: Layout = pred(Field::PredicateOut2, 84);
const UP81: Layout = upred(Field::PredicateOut, 81);
const UQ84: Layout = upred(Field::PredicateOut2, 84);
const PIN: Layout = pred_in(Field::PredicateIn, 87);
const UPIN: Layout = upred_in(Field::PredicateIn, 87);
const SPARE64: Layout = at(Field::Unused, Kind::Spare("unused64"), 64, 8);
const SPARE16: Layout = at(Field::Unused, Kind::Spare("unused16"), 16, 8);
const SPARE81: Layout = at(Field::Unused2, Kind::Spare("unused81"), 81, 3);

const SAT: Layout = flag(Field::Saturate, 77, "SAT");
const FTZ: Layout = flag(Field::FlushDenormals, 80, "FTZ");
const DNZ: Layout = flag(Field::ZeroWins, 76, "DNZ");
const ROUND: &[&str] = &["", "RM", "RP", "RZ"];
const RND: Layout = names(Field::Rounding, 78, 2, ROUND);
const SIGNS: &[&str] = &["U32", "S32"];
const SIGNED: Layout = names(Field::Signed, 73, 1, SIGNS);
const X: Layout = flag(Field::Extended, 74, "X");
const COMBINE: &[&str] = &["AND", "OR", "XOR", BAD];
const COMBINE74: Layout = names(Field::Combine, 74, 2, COMBINE);
const COMBINE69: Layout = names(Field::Combine, 69, 2, COMBINE);
const FLOAT_COMPARE: Layout = names(
    Field::Compare,
    76,
    4,
    &[
        "F", "LT", "EQ", "LE", "GT", "NE", "GE", "NUM", "NAN", "LTU", "EQU", "LEU", "GTU", "NEU",
        "GEU", "T",
    ],
);
const INT_COMPARE: Layout =
    names(Field::Compare, 76, 3, &["F", "LT", "EQ", "LE", "GT", "NE", "GE", "T"]);
const TO_FLOAT: Layout = names(Field::Format, 75, 2, &[BAD, "TO_F16", "TO_F32", "TO_F64"]);
const FROM_FLOAT: Layout =
    names(Field::SourceFormat, 84, 2, &[BAD, "FROM_F16", "FROM_F32", "FROM_F64"]);
const TO_INT: Layout = names(Field::Format, 75, 2, &["TO_8", "TO_16", "TO_32", "TO_64"]);
const FROM_INT: Layout =
    names(Field::SourceFormat, 84, 2, &["FROM_8", "FROM_16", "FROM_32", "FROM_64"]);
const LUT: Layout = at(Field::Table, Kind::Imm, 72, 8);

const TYPE: Layout =
    names(Field::Type, 73, 3, &["U8", "S8", "U16", "S16", "B32", "B64", "B128", BAD]);
/// Shader model 80 and later keep scope and order in one number.
const ORDER: Layout = names(
    Field::Order,
    77,
    4,
    &[
        "",
        BAD,
        BAD,
        BAD,
        "CONSTANT",
        "STRONG_CTA",
        BAD,
        "STRONG_GPU",
        BAD,
        BAD,
        "STRONG_SYS",
        BAD,
        BAD,
        BAD,
        BAD,
        BAD,
    ],
);
const PRIORITY: Layout =
    names(Field::Priority, 84, 3, &["EF", "", "EL", "LU", "EU", "NA", BAD, BAD]);
const STRIDE: Layout = names(Field::Stride, 78, 2, &["", "X4", "X8", "X16"]);
const OFFSET: Layout = at(Field::Offset, Kind::SignedImm, 40, 24);
const ATOMIC_TYPE: Layout =
    names(Field::Type, 73, 3, &["U32", "S32", "U64", "F32", "F16X2", "S64", "F64", BAD]);
const ATOMIC_OPS: &[&str] = &[
    "ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR", "EXCH", BAD, BAD, BAD, BAD, BAD, BAD,
    BAD,
];
const ATOMIC_OP: Layout = names(Field::Operation, 87, 4, ATOMIC_OPS);
const REDUCTION_OP: Layout =
    names(Field::Operation, 87, 3, &["ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR"]);
/// The address in registers has 64 bits, for the forms without a uniform register.
const WIDE72: Layout = flag(Field::AddressWide, 72, "E");
/// The same for the forms with one, at the place each has.
const WIDE90: Layout = flag(Field::AddressWide, 90, "A64");
const WIDE70: Layout = flag(Field::AddressWide, 70, "A64");
const UNIFORM_WIDE: Layout = flag(Field::BaseWide, 72, "UR64");
/// The upstream reference: the uniform register holds a memory descriptor, and the registers hold the whole address.
const DESCRIPTOR: Layout = flag(Field::Descriptor, 76, "DESC");
const BASE32: Layout = ugpr(Field::Base, 32);
const BASE64: Layout = ugpr(Field::Base, 64);

const TEXTURE_BOUND: Layout = at(Field::Handle, Kind::TextureHandle, 40, 19);
const TEXTURE_UNIFORM: Layout = ugpr(Field::Handle, 40);
const SCALAR: Layout = flag(Field::Scalar, 60, "SCR");
const TEXTURE_DIM: Layout = names(
    Field::Dimension,
    61,
    3,
    &["1D", "2D", "3D", "CUBE", "ARRAY_1D", "ARRAY_2D", BAD, "ARRAY_CUBE"],
);
const MASK: Layout = number(Field::Components, 72, 4, "mask");
const AOFFI: Layout = flag(Field::TexelOffsets, 76, "AOFFI");
const NDV: Layout = flag(Field::NonDivergent, 77, "NDV");
const DEPTH: Layout = flag(Field::Depth, 78, "DC");
/// The upstream reference for TEX and TLD4, and a comment in NAK for TLD.
const F16: Layout = flag(Field::Half, 79, "F16");
/// 6 and 7 are the reference, with their names from Maxwell.
const LOD: Layout = names(Field::Lod, 87, 3, &["", "LZ", "LB", "LL", "LC", "LBC", "LBA", "LLA"]);
const NODEP: Layout = flag(Field::NoDependency, 90, "NODEP");
const IMAGE_DIM: Layout =
    names(Field::Dimension, 61, 3, &["1D", "BUFFER", "ARRAY_1D", "2D", "ARRAY_2D", "3D", BAD, BAD]);
const IMAGE_HANDLE: Layout = gpr(Field::Handle, 64);
const BYTES: Layout = flag(Field::ByteAddressed, 72, "BA");

const CONSTANT: Layout = at(Field::Constant, Kind::Constant, 38, 21);
const CONSTANT_HANDLE: Layout = ugpr(Field::Handle, 24);
const CONSTANT_OFFSET: Layout = at(Field::Offset, Kind::Imm, 38, 16);
const SHORT_TARGET: Layout = at(Field::Target, Kind::Relative, 34, 30);
const TARGET: Layout = at(Field::Target, Kind::Relative, 34, 48);
const BAR16: Layout = at(Field::Barrier, Kind::Barrier, 16, 4);
const BAR24: Layout = at(Field::Barrier, Kind::Barrier, 24, 4);
const CLEAR84: Layout = flag(Field::Clear, 84, "CLEAR");
const ATTRIBUTE: Layout = at(Field::Offset, Kind::Imm, 40, 10);
const ATTRIBUTE_WORDS: Layout = number(Field::Components, 74, 2, "more");
const PATCH: Layout = flag(Field::Patch, 76, "P");
const PHYSICAL: Layout = flag(Field::Physical, 77, "PHYS");
const OUTPUT: Layout = flag(Field::Output, 79, "O");
const STAGE_OFFSET: Layout = at(Field::Offset, Kind::Imm, 40, 16);
const STAGE_TYPE: Layout = names(Field::Type, 74, 2, &["U8", "U16", "B32", BAD]);
const STAGE_REGION: Layout = names(Field::Region, 76, 2, &["MAP", "PATCH", "PRIM", "ATTR"]);
const SKEW: Layout = flag(Field::Skew, 78, "SKEW");
const SPECIAL: Layout = at(Field::Index, Kind::Imm, 72, 8);
const VOTES: Layout = names(Field::Operation, 72, 2, &["ALL", "ANY", "EQ", BAD]);
const TABLE_LOW: Layout = split(at(Field::Table, Kind::Imm, 64, 3), 72, 5);
const TABLE2: Layout = at(Field::Table2, Kind::Imm, 16, 8);
const SHIFT: Layout = number(Field::Shift, 75, 5, "shift");
const HI: Layout = flag(Field::High, 80, "HI");
const WRAP: Layout = flag(Field::Wrap, 75, "W");
const NAN: Layout = flag(Field::Nan, 81, "NAN");
const XORSIGN: Layout = flag(Field::XorSign, 82, "XORSIGN");
const BF16: Layout = flag(Field::Bfloat, 85, "BF16_V2");
const HALF_WIDE: Layout = flag(Field::Wide, 78, "F32_OUT");
const RELU: Layout = flag(Field::Relu, 79, "RELU");
const PERMUTE: Layout =
    names(Field::Mode, 72, 3, &["", "F4E", "B4E", "RC8", "ECL", "ECR", "RC16", BAD]);
const SHIFT_TYPE: Layout = names(Field::Type, 73, 2, &["S64", "U64", "S32", "U32"]);
const RIGHT: Layout = names(Field::Right, 76, 1, &["L", "R"]);
const SCALE: Layout = names(Field::Scale, 84, 3, &[BAD, "D8", "D4", "D2", "", "M2", "M4", "M8"]);
const LANES: Layout = number(Field::Lanes, 72, 4, "lanes");
const PREDICATES: Layout = at(Field::Mask, Kind::Imm, 32, 32);
const BYTE76: Layout = number(Field::Byte, 76, 2, "byte");

/// Sources B or C can be an immediate, a constant buffer or a uniform register.
const ALL: u8 = 0b1111_1110;
/// Only B can.
const ONLY_B: u8 = 0b0111_0010;
/// Only C can.
const ONLY_C: u8 = 0b1000_1110;
const UNIFORM_ALL: u8 = 0b0001_0110;
const UNIFORM_B: u8 = 0b0001_0010;

const fn alu(op: Op, name: &'static str, base: u16, forms: u8, fields: &'static [Layout]) -> Spec {
    Spec { op, name, codes: Codes::Forms { base, forms }, uniform: false, when: &[], fields }
}
const fn uniform(
    op: Op,
    name: &'static str,
    base: u16,
    forms: u8,
    fields: &'static [Layout],
) -> Spec {
    Spec {
        op,
        name,
        codes: Codes::Forms { base, forms },
        uniform: true,
        when: &[(91, 1, 1)],
        fields,
    }
}
const fn one(op: Op, name: &'static str, code: u16, fields: &'static [Layout]) -> Spec {
    Spec { op, name, codes: Codes::One(code), uniform: false, when: &[], fields }
}
const fn when(spec: Spec, when: &'static [(u8, u8, u32)]) -> Spec {
    Spec { when, ..spec }
}
const fn guard_uniform(spec: Spec) -> Spec {
    Spec { uniform: true, ..spec }
}
/// Bit 91: a uniform register takes part.
const U: &[(u8, u8, u32)] = &[(91, 1, 1)];
const NO_U: &[(u8, u8, u32)] = &[(91, 1, 0)];
/// Bit 59: the handle is in a register after the coordinates.
const HANDLE: &[(u8, u8, u32)] = &[(59, 1, 1)];

use Field as F;

#[rustfmt::skip]
pub(super) static SPECS: &[Spec] = &[
    // Floats of 32 bits.
    alu(Op::Fadd, "FADD", 0x021, ALL, &[DST, a(FLOAT), either(FLOAT), SAT, RND, FTZ, SPARE64]),
    alu(Op::Fmul, "FMUL", 0x020, ONLY_B, &[DST, a(FLOAT), b(FLOAT), DNZ, SAT, RND, FTZ, SCALE, SPARE64]),
    alu(Op::Ffma, "FFMA", 0x023, ALL, &[DST, a(FLOAT), b(FLOAT), c(FLOAT), DNZ, SAT, RND, FTZ]),
    alu(Op::Fmnmx, "FMNMX", 0x009, ONLY_B, &[DST, a(FLOAT), b(FLOAT), PIN, FTZ, NAN, XORSIGN]),
    alu(Op::Fsel, "FSEL", 0x008, ONLY_B, &[DST, a(FLOAT), b(FLOAT), PIN, SPARE64]),
    alu(Op::Fset, "FSET", 0x00a, ONLY_B, &[DST, a(FLOAT), b(FLOAT), PIN, COMBINE74, FLOAT_COMPARE, FTZ]),
    alu(Op::Fsetp, "FSETP", 0x00b, ONLY_B, &[P81, Q84, a(FLOAT), b(FLOAT), PIN, COMBINE74, FLOAT_COMPARE, FTZ]),
    // Bits 32-39: for each lane of a quad two bits, 0 a+b, 1 a-b, 2 b-a, 3 b, lane 0 in the highest.
    one(Op::Fswzadd, "FSWZADD", 0x822, &[DST, A24, gpr(F::B, 64), at(F::Table, Kind::Imm, 32, 8), NDV, RND, FTZ]),
    alu(Op::Mufu, "MUFU", 0x108, ONLY_B, &[DST, b(HALF),
        names(F::Operation, 74, 6, &["COS", "SIN", "EX2", "LG2", "RCP", "RSQ", "RCP64H", "RSQ64H", "SQRT", "TANH"]),
        flag(F::Half, 73, "F16")]),
    // Floats of 64 bits.
    alu(Op::Dadd, "DADD", 0x029, ONLY_C, &[DST, a(FLOAT), slot(F::B, Slot::C, FLOAT), RND]),
    alu(Op::Dmul, "DMUL", 0x028, ONLY_B, &[DST, a(FLOAT), b(FLOAT), RND, SPARE64]),
    alu(Op::Dfma, "DFMA", 0x02b, ALL, &[DST, a(NEG), b(NEG), c(NEG), RND]),
    alu(Op::Dsetp, "DSETP", 0x02a, ALL, &[P81, Q84, a(FLOAT), either(FLOAT), PIN, COMBINE74, FLOAT_COMPARE]),
    // Pairs of 16-bit floats.
    alu(Op::Hadd2, "HADD2", 0x030, ALL, &[DST, a(PAIR), either(PAIR), SAT, HALF_WIDE, FTZ, BF16]),
    // Bit 86 and the predicate, which says where RELU applies, are the reference.
    alu(Op::Hfma2, "HFMA2", 0x031, ALL, &[DST, a(PAIR), b(PAIR), c(PAIR), DNZ, SAT, HALF_WIDE, RELU, FTZ, BF16,
        flag(F::SwapNegate, 86, "H0_NH1"), number(F::PredicateIn, 87, 4, "relu")]),
    alu(Op::Hmul2, "HMUL2", 0x032, ONLY_B, &[DST, a(PAIR), b(PAIR), DNZ, SAT, HALF_WIDE, RELU, FTZ, BF16]),
    alu(Op::Hset2, "HSET2", 0x033, ALL, &[DST, a(PAIR), either(PAIR), PIN, COMBINE69,
        flag(F::Bfloat, 65, "BF16_V2"), flag(F::FloatResult, 71, "BF"), FLOAT_COMPARE, FTZ]),
    alu(Op::Hsetp2, "HSETP2", 0x034, ALL, &[P81, Q84, a(PAIR), either(PAIR), PIN, COMBINE69,
        flag(F::Bfloat, 65, "BF16_V2"), flag(F::Horizontal, 71, "H_AND"), FLOAT_COMPARE, FTZ]),
    alu(Op::Hmnmx2, "HMNMX2", 0x040, ONLY_B, &[DST, a(PAIR), b(PAIR), PIN, HALF_WIDE, FTZ, NAN, XORSIGN, BF16]),
    // Integers.
    alu(Op::Iadd3, "IADD3", 0x010, ALL, &[DST, P81, Q84, a(NEG), b(NEG), c(NEG), PIN, pred_in(F::PredicateIn2, 77), X]),
    alu(Op::Iabs, "IABS", 0x013, ONLY_B, &[DST, b(NONE)]),
    alu(Op::Imad, "IMAD", 0x024, ALL, &[DST, P81, a(NONE), b(NONE), c(NEG), PIN, SIGNED, X]),
    alu(Op::ImadWide, "IMAD.WIDE", 0x025, ALL, &[DST, P81, a(NONE), b(NONE), c(NEG), PIN, SIGNED, X]),
    alu(Op::ImadHigh, "IMAD.HI", 0x027, ALL, &[DST, P81, a(NONE), b(NONE), c(NEG), PIN, SIGNED, X]),
    // Bit 76 is the reference: two halves by two bytes, in place of four bytes by four.
    alu(Op::Idp, "IDP", 0x026, ALL, &[DST, a(NONE), b(NONE), c(NONE),
        names(F::Signed, 73, 1, &["UA", "SA"]), names(F::SignedB, 74, 1, &["UB", "SB"]), names(F::Mode, 76, 1, &["4A", "2A_LO"])]),
    alu(Op::Imnmx, "IMNMX", 0x017, ONLY_B, &[DST, a(NONE), b(NONE), PIN, SIGNED, SPARE64]),
    alu(Op::Isetp, "ISETP", 0x00c, ONLY_B, &[P81, Q84, a(NONE), b(NONE), PIN, pred_in(F::PredicateLow, 68), SIGNED,
        flag(F::Extended, 72, "EX"), COMBINE74, INT_COMPARE]),
    alu(Op::Lea, "LEA", 0x011, ALL, &[DST, P81, a(NONE), b(NEG_NOT_UPPER), c(NONE), PIN, SHIFT, HI, X,
        flag(F::NegateShifted, 72, "NEGA"), flag(F::Signed, 73, "SX32")]),
    alu(Op::Lop3, "LOP3", 0x012, ALL, &[DST, P81, a(NONE), b(NONE), c(NONE), LUT, PIN, flag(F::Mode, 80, "PAND")]),
    alu(Op::Prmt, "PRMT", 0x016, ALL, &[DST, a(NONE), b(NONE), c(NONE), PERMUTE]),
    alu(Op::Shf, "SHF", 0x019, ALL, &[DST, a(NONE), b(NONE), c(NONE), RIGHT, SHIFT_TYPE, WRAP, HI]),
    alu(Op::Sgxt, "SGXT", 0x01a, ONLY_B, &[DST, a(NONE), b(NONE), SIGNED, WRAP, SPARE64]),
    alu(Op::Bmsk, "BMSK", 0x01b, ONLY_B, &[DST, a(NONE), b(NONE), WRAP, SPARE64]),
    alu(Op::Sel, "SEL", 0x007, ONLY_B, &[DST, a(NONE), b(NONE), PIN, SPARE64]),
    alu(Op::Mov, "MOV", 0x002, ONLY_B, &[DST, b(NONE), LANES]),
    alu(Op::Flo, "FLO", 0x100, ONLY_B, &[DST, P81, b(INVERT), SIGNED, flag(F::ShiftAmount, 74, "SH")]),
    alu(Op::Brev, "BREV", 0x101, ONLY_B, &[DST, b(NONE)]),
    alu(Op::Popc, "POPC", 0x109, ONLY_B, &[DST, b(INVERT)]),
    // Conversions. The second opcode is for 64 bits on either side.
    alu(Op::F2f, "F2F", 0x104, ONLY_B, &[DST, b(HALF), TO_FLOAT, FROM_FLOAT, RND, FTZ]),
    alu(Op::F2f, "F2F.64", 0x110, ONLY_B, &[DST, b(HALF), TO_FLOAT, FROM_FLOAT, RND, FTZ]),
    alu(Op::F2i, "F2I", 0x105, ONLY_B, &[DST, b(HALF), names(F::Signed, 72, 1, &["U", "S"]), TO_INT, FROM_FLOAT,
        flag(F::NanToZero, 77, "NTZ"), RND, FTZ]),
    alu(Op::F2i, "F2I.64", 0x111, ONLY_B, &[DST, b(HALF), names(F::Signed, 72, 1, &["U", "S"]), TO_INT, FROM_FLOAT,
        flag(F::NanToZero, 77, "NTZ"), RND, FTZ]),
    alu(Op::I2f, "I2F", 0x106, ONLY_B, &[DST, b(BYTE), names(F::Signed, 74, 1, &["U", "S"]), TO_FLOAT, FROM_INT, RND]),
    alu(Op::I2f, "I2F.64", 0x112, ONLY_B, &[DST, b(BYTE), names(F::Signed, 74, 1, &["U", "S"]), TO_FLOAT, FROM_INT, RND]),
    alu(Op::I2f, "I2FP", 0x045, ONLY_B, &[DST, b(NONE), names(F::Signed, 74, 1, &["U", "S"]), TO_FLOAT, FROM_INT, RND]),
    alu(Op::Frnd, "FRND", 0x107, ONLY_B, &[DST, b(HALF), TO_FLOAT, FROM_FLOAT, RND, FTZ]),
    alu(Op::Frnd, "FRND.64", 0x113, ONLY_B, &[DST, b(HALF), TO_FLOAT, FROM_FLOAT, RND, FTZ]),
    alu(Op::F2fp, "F2FP", 0x03e, ALL, &[DST, a(NONE), b(NONE), c(NONE), flag(F::High, 72, "H1"), flag(F::Merge, 78, "MERGE_C"),
        names(F::Rounding, 79, 2, ROUND)]),
    // The upstream reference: B's byte in bits 0-7 and A's in 8-15. Only this one type is known.
    alu(Op::F2ip, "F2IP", 0x043, ONLY_B, &[DST, a(NONE), b(NONE), c(NONE), names(F::Type, 72, 6, &[BAD, BAD, BAD, BAD, "U8"]), RND]),
    // Matrices.
    one(Op::Hmma, "HMMA", 0x23c, &[DST, A24, B32, C64,
        split(names(F::Size, 75, 1, &["M16N8K8", "M16N8K16", "M16N8K4", BAD]), 78, 1),
        names(F::Format, 76, 1, &["TO_F16", "TO_F32"]), names(F::SourceFormat, 82, 2, &["F16", "BF16", "TF32", BAD])]),
    one(Op::Imma, "IMMA", 0x237, &[DST, A24, B32, C64, flag(F::Column, 74, "COL"),
        split(names(F::Size, 75, 1, &["M8N8K16", BAD, "M8N8K32", BAD, "M16N8K16", "M16N8K32", "M16N8K64", BAD]), 85, 2),
        names(F::Signed, 76, 1, &["UA", "SA"]), names(F::SignedB, 78, 1, &["UB", "SB"]), flag(F::Saturate, 82, "SAT"),
        flag(F::FourBitsA, 83, "A4"), flag(F::FourBitsB, 84, "B4")]),
    one(Op::Movm, "MOVM", 0x23a, &[DST, A24, names(F::Mode, 78, 2, &["MT88", "M832", "M864", BAD])]),
    when(one(Op::Ldsm, "LDSM", 0x83b, &[DST, A24, BASE32, OFFSET, LDSM_COUNT, LDSM_SIZE]), U),
    when(one(Op::Ldsm, "LDSM", 0x83b, &[DST, A24, OFFSET, LDSM_COUNT, LDSM_SIZE]), NO_U),
    // Predicates.
    when(one(Op::Plop3, "PLOP3", 0x81c, &[P81, Q84, PIN, pred_in(F::PredicateIn2, 77), upred_in(F::PredicateIn3, 68), TABLE_LOW, TABLE2]), &[(67, 1, 1)]),
    when(one(Op::Plop3, "PLOP3", 0x81c, &[P81, Q84, PIN, pred_in(F::PredicateIn2, 77), pred_in(F::PredicateIn3, 68), TABLE_LOW, TABLE2]), &[(67, 1, 0)]),
    one(Op::P2r, "P2R", 0x803, &[DST, A24, PREDICATES, BYTE76]),
    one(Op::R2p, "R2P", 0x804, &[A24, PREDICATES, BYTE76]),
    // The upstream reference: a test of the shading mode. What it tests is in bits that nobody has named.
    one(Op::Csmtest, "CSMTEST", 0x80d, &[P81, Q84, PIN, at(F::Unexplained, Kind::Unexplained("test"), 32, 49)]),
    // Uniform registers.
    uniform(Op::Uiadd3, "UIADD3", 0x090, UNIFORM_ALL, &[UDST, UP81, UQ84, a(NEG), b(NEG), c(NEG), UPIN, upred_in(F::PredicateIn2, 77), X]),
    uniform(Op::Ulea, "ULEA", 0x091, UNIFORM_ALL, &[UDST, UP81, a(NONE), b(NEG_NOT_UPPER), c(NONE), UPIN, SHIFT, HI, X,
        flag(F::NegateShifted, 72, "NEGA"), flag(F::Signed, 73, "SX32")]),
    uniform(Op::Ulop3, "ULOP3", 0x092, UNIFORM_ALL, &[UDST, UP81, a(NONE), b(NONE), c(NONE), LUT, UPIN, flag(F::Mode, 80, "PAND")]),
    uniform(Op::Uprmt, "UPRMT", 0x096, UNIFORM_ALL, &[UDST, a(NONE), b(NONE), c(NONE), PERMUTE]),
    uniform(Op::Ushf, "USHF", 0x099, UNIFORM_ALL, &[UDST, a(NONE), b(NONE), c(NONE), RIGHT, SHIFT_TYPE, WRAP, HI]),
    uniform(Op::Usgxt, "USGXT", 0x09a, UNIFORM_B, &[UDST, a(NONE), b(NONE), SIGNED, WRAP, SPARE64]),
    uniform(Op::Ubmsk, "UBMSK", 0x09b, UNIFORM_B, &[UDST, a(NONE), b(NONE), WRAP, SPARE64]),
    uniform(Op::Uimad, "UIMAD", 0x0a4, UNIFORM_ALL, &[UDST, UP81, a(NONE), b(NONE), c(NEG), UPIN, SIGNED, X]),
    uniform(Op::UimadWide, "UIMAD.WIDE", 0x0a5, UNIFORM_ALL, &[UDST, UP81, a(NONE), b(NONE), c(NEG), UPIN, SIGNED, X]),
    uniform(Op::Usel, "USEL", 0x087, UNIFORM_B, &[UDST, a(NONE), b(NONE), UPIN, SPARE64]),
    uniform(Op::Uisetp, "UISETP", 0x08c, UNIFORM_B, &[UP81, UQ84, a(NONE), b(NONE), UPIN, upred_in(F::PredicateLow, 68), SIGNED,
        flag(F::Extended, 72, "EX"), COMBINE74, INT_COMPARE]),
    uniform(Op::Uflo, "UFLO", 0x0bd, UNIFORM_B, &[UDST, UP81, b(INVERT), SIGNED, flag(F::ShiftAmount, 74, "SH")]),
    uniform(Op::Ubrev, "UBREV", 0x0be, UNIFORM_B, &[UDST, b(NONE)]),
    uniform(Op::Upopc, "UPOPC", 0x0bf, UNIFORM_B, &[UDST, b(INVERT)]),
    uniform(Op::Uf2fp, "UF2FP", 0x0ba, UNIFORM_ALL, &[UDST, a(NONE), b(NONE), c(NONE), TO_FLOAT, FROM_FLOAT, flag(F::High, 72, "H1"),
        flag(F::Merge, 78, "MERGE_C"), names(F::Rounding, 79, 2, ROUND)]),
    guard_uniform(when(one(Op::Umov, "UMOV", 0xc82, &[UDST, ugpr(F::B, 32)]), U)),
    guard_uniform(one(Op::Umov, "UMOV", 0x882, &[UDST, at(F::B, Kind::Imm, 32, 32)])),
    guard_uniform(when(one(Op::Up2ur, "UP2UR", 0x883, &[UDST, ugpr(F::A, 24), PREDICATES]), U)),
    guard_uniform(one(Op::Uplop3, "UPLOP3", 0x89c, &[UP81, UQ84, UPIN, upred_in(F::PredicateIn2, 77), upred_in(F::PredicateIn3, 68), TABLE_LOW, TABLE2])),
    guard_uniform(when(one(Op::Uldc, "ULDC", 0xab9, &[UDST, CONSTANT, TYPE]), NO_U)),
    guard_uniform(when(one(Op::Uldc, "ULDC.CX", 0xab9, &[UDST, CONSTANT_HANDLE, CONSTANT_OFFSET, TYPE]), U)),
    guard_uniform(when(one(Op::Uldc, "ULDC", 0xabb, &[UDST, ugpr(F::A, 24), CONSTANT, TYPE]), U)),
    guard_uniform(when(one(Op::Uldcg, "ULDCG", 0x8b8, &[UDST, ugpr(F::Base, 24), at(F::Offset, Kind::SignedImm, 38, 32), UPIN, TYPE]), U)),
    // Between registers and uniform registers.
    one(Op::R2ur, "R2UR", 0x3c2, &[UDST, P81, A24]),
    one(Op::Redux, "REDUX", 0x3c4, &[UDST, A24, SIGNED, names(F::Operation, 78, 3, &["AND", "OR", "XOR", "SUM", "MIN", "MAX", BAD, BAD])]),
    one(Op::S2ur, "S2UR", 0x9c3, &[UDST, SPECIAL]),
    one(Op::Voteu, "VOTEU", 0x886, &[UDST, UP81, PIN, VOTES]),
    // Special registers and lanes.
    one(Op::S2r, "S2R", 0x919, &[DST, SPECIAL]),
    one(Op::Cs2r, "CS2R", 0x805, &[DST, SPECIAL, names(F::Wide, 80, 1, &["32", "64"])]),
    one(Op::Vote, "VOTE", 0x806, &[DST, P81, PIN, VOTES]),
    one(Op::Match, "MATCH", 0x3a1, &[DST, P81, A24, names(F::Type, 73, 1, &["B32", "B64"]), names(F::Operation, 79, 1, &["ALL", "ANY"])]),
    one(Op::Shfl, "SHFL", 0x389, &[DST, P81, A24, gpr(F::Lane, 32), gpr(F::Limit, 64), SHUFFLE]),
    one(Op::Shfl, "SHFL", 0x589, &[DST, P81, A24, gpr(F::Lane, 32), at(F::Limit, Kind::Imm, 40, 13), SHUFFLE]),
    one(Op::Shfl, "SHFL", 0x989, &[DST, P81, A24, at(F::Lane, Kind::Imm, 53, 5), gpr(F::Limit, 64), SHUFFLE]),
    one(Op::Shfl, "SHFL", 0xf89, &[DST, P81, A24, at(F::Lane, Kind::Imm, 53, 5), at(F::Limit, Kind::Imm, 40, 13), SHUFFLE]),
    one(Op::Pixld, "PIXLD", 0x925, &[DST, P81, names(F::Operation, 78, 3, &["COUNT", "COVMASK", "CENTROID", "MY_INDEX", "INNER_COVERAGE", BAD, BAD, BAD])]),
    // Textures: a handle in a constant buffer, in a uniform register, or in a register.
    one(Op::Tex, "TEX", 0xb60, &[DST, DST2, P81, A24, B32, TEXTURE_BOUND, SCALAR, TEXTURE_DIM, MASK, AOFFI, NDV, DEPTH, F16, PRIORITY, LOD, NODEP]),
    when(one(Op::Tex, "TEX", 0xf60, &[DST, DST2, P81, A24, B32, TEXTURE_UNIFORM, SCALAR, TEXTURE_DIM, MASK, AOFFI, NDV, DEPTH, F16, PRIORITY, LOD, NODEP]), U),
    when(one(Op::Tex, "TEX", 0x361, &[DST, DST2, P81, A24, B32, SCALAR, TEXTURE_DIM, MASK, AOFFI, NDV, DEPTH, F16, PRIORITY, LOD, NODEP]), HANDLE),
    one(Op::Tld, "TLD", 0xb66, &[DST, DST2, P81, A24, B32, TEXTURE_BOUND, SCALAR, TEXTURE_DIM, MASK, AOFFI, CLAMP, SAMPLES, F16, PRIORITY, LOD, NODEP]),
    when(one(Op::Tld, "TLD", 0xf66, &[DST, DST2, P81, A24, B32, TEXTURE_UNIFORM, SCALAR, TEXTURE_DIM, MASK, AOFFI, CLAMP, SAMPLES, F16, PRIORITY, LOD, NODEP]), U),
    when(one(Op::Tld, "TLD", 0x367, &[DST, DST2, P81, A24, B32, SCALAR, TEXTURE_DIM, MASK, AOFFI, CLAMP, SAMPLES, F16, PRIORITY, LOD, NODEP]), HANDLE),
    one(Op::Tld4, "TLD4", 0xb63, &[DST, DST2, P81, A24, B32, TEXTURE_BOUND, SCALAR, TEXTURE_DIM, MASK, GATHER_OFFSETS, DEPTH, F16, PRIORITY, COMPONENT, NODEP]),
    when(one(Op::Tld4, "TLD4", 0xf63, &[DST, DST2, P81, A24, B32, TEXTURE_UNIFORM, SCALAR, TEXTURE_DIM, MASK, GATHER_OFFSETS, DEPTH, F16, PRIORITY, COMPONENT, NODEP]), U),
    when(one(Op::Tld4, "TLD4", 0x364, &[DST, DST2, P81, A24, B32, SCALAR, TEXTURE_DIM, MASK, GATHER_OFFSETS, DEPTH, F16, PRIORITY, COMPONENT, NODEP]), HANDLE),
    one(Op::Tmml, "TMML", 0xb69, &[DST, DST2, A24, B32, TEXTURE_BOUND, TEXTURE_DIM, MASK, NDV, NODEP]),
    when(one(Op::Tmml, "TMML", 0xf69, &[DST, DST2, A24, B32, TEXTURE_UNIFORM, TEXTURE_DIM, MASK, NDV, NODEP]), U),
    when(one(Op::Tmml, "TMML", 0x36a, &[DST, DST2, A24, B32, TEXTURE_DIM, MASK, NDV, NODEP]), HANDLE),
    one(Op::Txd, "TXD", 0xb6c, &[DST, DST2, P81, A24, B32, TEXTURE_BOUND, TEXTURE_DIM, MASK, AOFFI, PRIORITY, NODEP]),
    when(one(Op::Txd, "TXD", 0xf6c, &[DST, DST2, P81, A24, B32, TEXTURE_UNIFORM, TEXTURE_DIM, MASK, AOFFI, PRIORITY, NODEP]), U),
    when(one(Op::Txd, "TXD", 0x36d, &[DST, DST2, P81, A24, B32, TEXTURE_DIM, MASK, AOFFI, PRIORITY, NODEP]), HANDLE),
    one(Op::Txq, "TXQ", 0xb6f, &[DST, DST2, A24, TEXTURE_BOUND, QUERY, MASK, NODEP]),
    when(one(Op::Txq, "TXQ", 0xf6f, &[DST, DST2, A24, TEXTURE_UNIFORM, QUERY, MASK, NODEP]), U),
    when(one(Op::Txq, "TXQ", 0x370, &[DST, DST2, A24, QUERY, MASK, NODEP]), HANDLE),
    // Images. P is with a format, D is raw.
    one(Op::SuldFormatted, "SULD.P", 0xb97, &[DST, P81, A24, TEXTURE_BOUND, IMAGE_DIM, MASK, ORDER, PRIORITY]),
    one(Op::SuldFormatted, "SULD.P", 0x998, &[DST, P81, A24, IMAGE_HANDLE, IMAGE_DIM, MASK, ORDER, PRIORITY]),
    one(Op::SuldRaw, "SULD.D", 0x99a, &[DST, P81, A24, IMAGE_HANDLE, IMAGE_DIM, BYTES, TYPE, ORDER, PRIORITY]),
    one(Op::SustFormatted, "SUST.P", 0xb9b, &[A24, gpr(F::Data, 32), TEXTURE_BOUND, IMAGE_DIM, MASK, ORDER, PRIORITY]),
    one(Op::SustFormatted, "SUST.P", 0x99c, &[A24, gpr(F::Data, 32), IMAGE_HANDLE, IMAGE_DIM, MASK, ORDER, PRIORITY]),
    one(Op::SustRaw, "SUST.D", 0xb9d, &[A24, gpr(F::Data, 32), TEXTURE_BOUND, IMAGE_DIM, BYTES, TYPE, ORDER, PRIORITY]),
    one(Op::SustRaw, "SUST.D", 0x99e, &[A24, gpr(F::Data, 32), IMAGE_HANDLE, IMAGE_DIM, BYTES, TYPE, ORDER, PRIORITY]),
    one(Op::Suatom, "SUATOM", 0x593, &[DST, P81, A24, gpr(F::Data, 32), TEXTURE_BOUND, IMAGE_DIM, BYTES, ATOMIC_TYPE, ORDER, PRIORITY, ATOMIC_OP]),
    one(Op::Suatom, "SUATOM", 0x394, &[DST, P81, A24, gpr(F::Data, 32), IMAGE_HANDLE, IMAGE_DIM, BYTES, ATOMIC_TYPE, ORDER, PRIORITY, ATOMIC_OP]),
    one(Op::SuatomCas, "SUATOM.CAS", 0x396, &[DST, P81, A24, gpr(F::Data, 32), IMAGE_HANDLE, IMAGE_DIM, BYTES, ATOMIC_TYPE, ORDER, PRIORITY]),
    one(Op::Sured, "SURED", 0x59f, &[A24, gpr(F::Data, 32), TEXTURE_BOUND, IMAGE_DIM, BYTES, ATOMIC_TYPE, ORDER, PRIORITY, REDUCTION_OP, SPARE16, SPARE81]),
    one(Op::Sured, "SURED", 0x3a0, &[A24, gpr(F::Data, 32), IMAGE_HANDLE, IMAGE_DIM, BYTES, ATOMIC_TYPE, ORDER, PRIORITY, REDUCTION_OP, SPARE16, SPARE81]),
    // Memory.
    one(Op::Ldg, "LDG", 0x381, &[DST, P81, A24, OFFSET, LOAD_IF, WIDE72, TYPE, DESCRIPTOR, ORDER, PRIORITY]),
    when(one(Op::Ldg, "LDG", 0x981, &[DST, P81, A24, BASE32, OFFSET, LOAD_IF, at(F::Unused, Kind::Spare("unused68"), 68, 2), WIDE90, UNIFORM_WIDE, TYPE, DESCRIPTOR, ORDER, PRIORITY]), U),
    one(Op::Stg, "STG", 0x386, &[A24, OFFSET, gpr(F::Data, 32), WIDE72, TYPE, DESCRIPTOR, ORDER, PRIORITY]),
    when(one(Op::Stg, "STG", 0x986, &[A24, BASE64, OFFSET, gpr(F::Data, 32), WIDE90, UNIFORM_WIDE, TYPE, DESCRIPTOR, ORDER, PRIORITY]), U),
    when(one(Op::Ldl, "LDL", 0x983, &[DST, A24, OFFSET, TYPE, PRIORITY]), NO_U),
    when(one(Op::Ldl, "LDL", 0x983, &[DST, A24, BASE32, OFFSET, TYPE, PRIORITY]), U),
    one(Op::Stl, "STL", 0x387, &[A24, OFFSET, gpr(F::Data, 32), TYPE, PRIORITY]),
    when(one(Op::Stl, "STL", 0x987, &[A24, BASE64, OFFSET, gpr(F::Data, 32), TYPE, PRIORITY]), U),
    when(one(Op::Lds, "LDS", 0x984, &[DST, A24, OFFSET, TYPE, STRIDE, flag(F::ZeroDetect, 87, "ZD")]), NO_U),
    when(one(Op::Lds, "LDS", 0x984, &[DST, A24, BASE32, OFFSET, TYPE, STRIDE, flag(F::ZeroDetect, 87, "ZD")]), U),
    one(Op::Sts, "STS", 0x388, &[A24, OFFSET, gpr(F::Data, 32), TYPE, STRIDE]),
    when(one(Op::Sts, "STS", 0x988, &[A24, BASE64, OFFSET, gpr(F::Data, 32), TYPE, STRIDE]), U),
    one(Op::Ldc, "LDC", 0xb82, &[DST, A24, CONSTANT, TYPE, names(F::Mode, 78, 2, &["", "IL", "IS", "ISL"])]),
    when(one(Op::Ldc, "LDC.CX", 0x582, &[DST, C64, CONSTANT_HANDLE, CONSTANT_OFFSET, TYPE]), U),
    one(Op::Atomg, "ATOMG", 0x3a8, &[DST, P81, A24, OFFSET, gpr(F::Data, 32), WIDE72, ATOMIC_TYPE, ORDER, PRIORITY, ATOMIC_OP]),
    when(one(Op::Atomg, "ATOMG", 0x9a8, &[DST, P81, A24, BASE64, OFFSET, gpr(F::Data, 32), WIDE70, UNIFORM_WIDE, ATOMIC_TYPE, ORDER, PRIORITY, ATOMIC_OP]), U),
    one(Op::AtomgCas, "ATOMG.CAS", 0x3a9, &[DST, P81, A24, OFFSET, B32, C64, WIDE72, ATOMIC_TYPE, ORDER, PRIORITY]),
    when(one(Op::Red, "RED", 0x98e, &[A24, OFFSET, gpr(F::Data, 32), WIDE72, ATOMIC_TYPE, ORDER, PRIORITY, REDUCTION_OP, SPARE16]), NO_U),
    when(one(Op::Red, "RED", 0x98e, &[A24, BASE64, OFFSET, gpr(F::Data, 32), WIDE90, UNIFORM_WIDE, ATOMIC_TYPE, ORDER, PRIORITY, REDUCTION_OP, SPARE16]), U),
    one(Op::Atoms, "ATOMS", 0x38c, &[DST, A24, OFFSET, gpr(F::Data, 32), ATOMIC_TYPE, STRIDE, ATOMIC_OP]),
    when(one(Op::Atoms, "ATOMS", 0x98c, &[DST, A24, BASE64, OFFSET, gpr(F::Data, 32), ATOMIC_TYPE, STRIDE, ATOMIC_OP]), U),
    // The upstream reference: adds one for each lane that is active. Bits 87-90 are 10 in every one that it accepts.
    when(one(Op::AtomsCount, "ATOMS.POPC.INC", 0xf8c, &[DST, A24, BASE64, OFFSET, STRIDE]), &[(87, 5, 0b11010)]),
    // SPIN is the reference: the result is 1 when the value was stored.
    one(Op::AtomsCas, "ATOMS.CAS", 0x38d, &[DST, A24, OFFSET, B32, C64, ATOMIC_TYPE, STRIDE,
        names(F::Operation, 87, 4, &["", BAD, BAD, "SPIN"])]),
    one(Op::Cctl, "CCTL", 0x98f, &[A24, at(F::Offset, Kind::SignedImm, 32, 32),
        names(F::Operation, 87, 4, &["PF1", "PF2", "WB", "IV", "IVALL", "RS", "IVALLP", "WBALL", "WBALLP"])]),
    // Scope 5 is the reference, and its name a guess.
    one(Op::Membar, "MEMBAR", 0x992, &[flag(F::Mmio, 72, "MMIO"), names(F::Order, 76, 3, &["CTA", "SM", "GPU", "SYS", BAD, "VC", BAD, BAD]),
        flag(F::Sequential, 80, "SC")]),
    one(Op::Errbar, "ERRBAR", 0x9ab, &[]),
    // The upstream reference: copies from global to shared memory. The two kinds differ in where the inversion of the predicate is.
    when(one(Op::Ldgsts, "LDGSTS", 0xfae, &[A24, BASE64, LDGSTS_SHARED, LDGSTS_GLOBAL, LDGSTS_DST, PIN, WIDE70, LDGSTS_BYPASS, TYPE]), &[(72, 1, 1), (84, 3, 1), (91, 1, 1)]),
    when(one(Op::Ldgsts, "LDGSTS.DESC", 0xfae, &[A24, BASE64, LDGSTS_SHARED, LDGSTS_GLOBAL, LDGSTS_DST,
        at(F::PredicateIn, Kind::PredIn { not: 70 }, 87, 3), LDGSTS_BYPASS, TYPE]), &[(72, 1, 0), (84, 3, 1), (90, 2, 3)]),
    one(Op::Ldgdepbar, "LDGDEPBAR", 0x9af, &[]),
    // Attributes, and the buffers of the task and mesh stages.
    one(Op::Al2p, "AL2P", 0x920, &[DST, A24, ATTRIBUTE, ATTRIBUTE_WORDS, OUTPUT]),
    one(Op::Ald, "ALD", 0x321, &[DST, A24, ATTRIBUTE, gpr(F::Vertex, 32), ATTRIBUTE_WORDS, PATCH, PHYSICAL, OUTPUT]),
    one(Op::Ast, "AST", 0x322, &[A24, ATTRIBUTE, gpr(F::Vertex, 64), gpr(F::Data, 32), ATTRIBUTE_WORDS, PATCH, PHYSICAL]),
    one(Op::Ipa, "IPA", 0x326, &[DST, P81, at(F::Offset, Kind::Imm, 64, 8), B32, IPA_PLACE, IPA_MODE]),
    // The upstream reference: the attribute's place is the uniform register's value plus the offset, in bytes.
    one(Op::Ipa, "IPA", 0x526, &[DST, P81, ugpr(F::Base, 24), at(F::Offset, Kind::Imm, 64, 8), B32, IPA_PLACE, IPA_MODE,
        at(F::Unused, Kind::Spare("unused91"), 91, 1)]),
    when(one(Op::Ldtram, "LDTRAM", 0x3ad, &[DST, ugpr(F::Base, 24), at(F::Offset, Kind::Imm, 64, 8), names(F::Mode, 72, 1, &["AB", "C"])]), U),
    one(Op::Isberd, "ISBERD", 0x923, &[DST, A24, STAGE_OFFSET, STAGE_TYPE, STAGE_REGION, SKEW, OUTPUT]),
    one(Op::Isbewr, "ISBEWR", 0x927, &[A24, STAGE_OFFSET, gpr(F::Data, 32), STAGE_TYPE, STAGE_REGION, SKEW, OUTPUT]),
    alu(Op::Out, "OUT", 0x124, 0b0001_0010, &[DST, a(NONE), b(NONE), names(F::Operation, 78, 2, &["FINAL", "EMIT", "CUT", "EMIT_THEN_CUT"])]),
    // Control flow.
    when(one(Op::Bra, "BRA", 0x947, &[TARGET, PIN]), &[(32, 2, 0), (91, 1, 0)]),
    when(one(Op::Bra, "BRA.U", 0x947, &[TARGET, PIN]), &[(32, 2, 1), (91, 1, 0)]),
    when(one(Op::Bra, "BRA.DIV", 0x947, &[ugpr(F::A, 24), TARGET, PIN, at(F::Unused, Kind::Spare("unused91"), 91, 1)]), &[(32, 2, 2)]),
    when(one(Op::Bra, "BRA.CONV", 0x947, &[ugpr(F::A, 24), TARGET, PIN, at(F::Unused, Kind::Spare("unused91"), 91, 1)]), &[(32, 2, 3)]),
    when(one(Op::Bra, "BRA.U", 0x547, &[upred_in(F::PredicateIn2, 24), TARGET, PIN]), &[(32, 2, 1), (91, 1, 1)]),
    one(Op::Brx, "BRX", 0x949, &[A24, TARGET, PIN]),
    when(one(Op::Brx, "BRX", 0x958, &[ugpr(F::A, 24), TARGET, PIN]), U),
    one(Op::Call, "CALL.REL", 0x944, &[TARGET, PIN, flag(F::Mode, 86, "NOINC")]),
    one(Op::Ret, "RET.REL", 0x950, &[A24, TARGET, PIN, flag(F::Mode, 86, "NODEC")]),
    one(Op::Exit, "EXIT", 0x94d, &[PIN, flag(F::Mode, 84, "KEEPREFCOUNT"), flag(F::NoAtExit, 85, "NO_ATEXIT")]),
    one(Op::Kill, "KILL", 0x95b, &[PIN]),
    one(Op::Bssy, "BSSY", 0x945, &[BAR16, SHORT_TARGET, PIN]),
    one(Op::Bsync, "BSYNC", 0x941, &[BAR16, PIN]),
    one(Op::Break, "BREAK", 0x942, &[BAR16, PIN]),
    one(Op::BmovFrom, "BMOV", 0x355, &[DST, BAR24, CLEAR84]),
    one(Op::BmovTo, "BMOV", 0x356, &[BAR24, gpr(F::B, 32), CLEAR84]),
    // The upstream reference: these keep and set the state of convergence. Which bits say what is not known.
    one(Op::BmovState, "BMOV.STATE1", 0xf55, &[at(F::Unexplained, Kind::Unexplained("state"), 16, 48), at(F::Unexplained2, Kind::Unexplained("mode"), 64, 32)]),
    one(Op::BmovState, "BMOV.STATE2", 0xf56, &[at(F::Unexplained, Kind::Unexplained("state"), 16, 48), at(F::Unexplained2, Kind::Unexplained("mode"), 64, 32)]),
    alu(Op::Warpsync, "WARPSYNC", 0x148, 0b0001_0010, &[b(NONE), PIN]),
    one(Op::Lepc, "LEPC", 0x34e, &[DST]),
    one(Op::Bpt, "BPT", 0x95c, &[at(F::B, Kind::Imm, 32, 32), names(F::Mode, 84, 3, &[BAD, BAD, BAD, "TRAP", BAD, BAD, BAD, BAD])]),
    alu(Op::Nanosleep, "NANOSLEEP", 0x15d, ONLY_B, &[b(NONE), PIN, flag(F::Clear, 83, "CLEAR"), flag(F::Warp, 85, "WARP"), flag(F::Random, 86, "RAND")]),
    one(Op::Bar, "BAR.SYNC", 0xb1d, &[flag(F::Mode, 80, "DEFER_BLOCKING")]),
    one(Op::Depbar, "DEPBAR", 0x91a, &[at(F::Index, Kind::Imm, 44, 3), at(F::Count, Kind::Imm, 38, 6), at(F::Mask, Kind::Imm, 32, 6), flag(F::Mode, 47, "LE")]),
    one(Op::Nop, "NOP", 0x918, &[]),
];

const LDSM_COUNT: Layout = names(Field::Count, 72, 2, &["1", "2", "4", BAD]);
/// The last two widen what they read, by a comment in NAK.
const LDSM_SIZE: Layout = names(Field::Size, 78, 2, &["M88", "MT88", "M816", "M832"]);
const SHUFFLE: Layout = names(Field::Operation, 58, 2, &["IDX", "UP", "DOWN", "BFLY"]);
const CLAMP: Layout = flag(Field::Clamp, 77, "CL");
const SAMPLES: Layout = flag(Field::Samples, 78, "MS");
const GATHER_OFFSETS: Layout = names(Field::TexelOffsets, 76, 2, &["", "AOFFI", "PTP", BAD]);
const COMPONENT: Layout = names(Field::Component, 87, 2, &["R", "G", "B", "A"]);
const QUERY: Layout =
    names(Field::Operation, 62, 2, &["DIMENSION", "TEXTURE_TYPE", "SAMPLER_POS", BAD]);
/// The load happens only where this holds. Elsewhere the result is zero.
const LOAD_IF: Layout = at(Field::PredicateIn, Kind::PredReversed { not: 67 }, 64, 3);
const LDGSTS_GLOBAL: Layout = at(Field::Offset, Kind::SignedImm, 32, 12);
/// In units of 16 bytes.
const LDGSTS_SHARED: Layout = at(Field::SharedOffset, Kind::SignedImm, 48, 16);
const LDGSTS_DST: Layout = gpr(Field::Shared, 16);
const LDGSTS_BYPASS: Layout = flag(Field::Bypass, 76, "BYPASS");
const IPA_PLACE: Layout = names(Field::Place, 76, 2, &["", "CENTROID", "OFFSET", BAD]);
const IPA_MODE: Layout = names(Field::Mode, 78, 2, &["PASS", "CONSTANT", "SC", BAD]);
