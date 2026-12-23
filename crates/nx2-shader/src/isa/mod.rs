//! The graphics processor's 128-bit instructions: [`decode`], text with [`Instruction`]'s `Display`, and [`assemble`].
//!
//! One table says where each field is. A decoded instruction keeps its bits, and its fields are read from them
//! when somebody asks. An opcode that is not in the table is an error, and so is a bit that the table does not
//! explain. Where an instruction is known and some of its bits are not, [`Instruction::unexplained`] has them.

mod names;
mod table;
mod text;

pub use names::{Field, Op};
pub use text::assemble;

use std::fmt;
use std::sync::OnceLock;
use table::{BAD, Codes, Kind, Layout, Modifiers, SPECS, Slot, Spec};

/// The bits that every instruction has: the opcode, the guard, and the scheduling.
const COMMON: u128 = 0xffff | (((1 << 21) - 1) << 105);

/// What a source reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Value {
    /// A register. 255 is zero.
    Register(u8),
    /// A uniform register. 63 is zero.
    Uniform(u8),
    /// A number.
    Immediate(u32),
    /// A constant buffer by its number.
    Constant {
        /// Which one.
        bank: u8,
        /// The place in it, in bytes.
        offset: u16,
    },
    /// A constant buffer whose descriptor is in two uniform registers.
    Bindless {
        /// The first of them.
        handle: u8,
        /// The place in it, in bytes.
        offset: u16,
    },
}

/// A source, and what is done to it first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Source {
    /// What is read.
    pub value: Value,
    /// It is negated, after the absolute value is taken. For [`Op::Flo`] and [`Op::Popc`] and their uniform forms,
    /// all its bits are inverted.
    pub negate: bool,
    /// Its absolute value is taken.
    pub absolute: bool,
    /// Which part of it is read: for packed halves 0 both, 1 one 32-bit float, 2 the low half twice and 3 the high
    /// one twice. For conversions, the number of the half or the byte.
    pub part: u8,
}

/// A predicate that is read or written.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Predicate {
    /// Its number. 7 is always true, and takes no value.
    pub index: u8,
    /// It is inverted.
    pub negate: bool,
    /// It is one of the uniform predicates.
    pub uniform: bool,
}

impl Predicate {
    /// Whether it holds whatever the registers are.
    pub fn is_true(self) -> bool {
        self.index == 7 && !self.negate
    }
}

/// What the compiler says about when an instruction can start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Schedule {
    /// Cycles before the next one.
    pub stall: u8,
    /// Bit 109. Compilers clear it to say that another thread should run.
    pub yields: bool,
    /// The scoreboard that says when the result is there.
    pub write: Option<u8>,
    /// The scoreboard that says when the sources have been read.
    pub read: Option<u8>,
    /// The scoreboards to wait for, a bit for each.
    pub wait: u8,
    /// The source registers that stay in the operand cache, a bit for each.
    pub reuse: u8,
}

/// Why bits are not an instruction that we know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeError {
    /// All of them.
    pub bits: u128,
    /// The instruction's name, when the opcode is known.
    pub name: Option<&'static str>,
    /// The bits that are not understood. All, when the opcode is not known.
    pub unknown: u128,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { bits, name, unknown } = self;
        match name {
            None => write!(f, "opcode {:#05x} is not known ({bits:032x})", bits & 0xfff),
            Some(name) => {
                write!(f, "{name} has bits that are not understood: {unknown:#x} of {bits:032x}")
            }
        }
    }
}
impl std::error::Error for DecodeError {}

/// An instruction that the table explains.
#[derive(Clone, Copy)]
pub struct Instruction {
    bits: u128,
    form: u8,
    spec: &'static Spec,
}

impl PartialEq for Instruction {
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits
    }
}
impl Eq for Instruction {}

impl fmt::Debug for Instruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x} {self}", self.bits)
    }
}

const fn mask(start: u8, len: u8) -> u128 {
    if len == 0 { 0 } else { ((1 << len) - 1) << start }
}
fn get(bits: u128, start: u8, len: u8) -> u64 {
    ((bits & mask(start, len)) >> start) as u64
}
fn bit(bits: u128, at: u8) -> bool {
    bits >> at & 1 != 0
}

/// Where a source is, in the form that an instruction has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// Bits 24 to 31.
    First,
    /// Bits 64 to 71.
    Upper,
    /// Bits 32 to 39, a register.
    Register,
    /// Bits 32 to 37, a uniform register, with bit 91.
    Uniform,
    /// Bits 32 to 63.
    Immediate,
    /// Bits 32 to 58, a constant buffer. Bit 91 says that uniform registers name it.
    Constant,
}

/// Where the modifiers of a source are: negate, absolute, part.
fn modifier_places(place: Place, modifiers: &Modifiers) -> Option<(u8, u8, u8)> {
    match place {
        Place::First => Some((72, 73, 74)),
        Place::Upper if modifiers.not_upper => None,
        Place::Upper if modifiers.half => Some((84, 83, 81)),
        Place::Upper => Some((75, 74, 0)),
        Place::Register | Place::Uniform | Place::Constant => Some((63, 62, 60)),
        Place::Immediate => None,
    }
}

fn place(slot: Slot, form: u8, uniform: bool) -> Place {
    let register = if uniform { Place::Uniform } else { Place::Register };
    let slot = match slot {
        Slot::Either if matches!(form, 2 | 3 | 7) => Slot::C,
        Slot::Either => Slot::B,
        slot => slot,
    };
    match (slot, form) {
        (Slot::A, _) => Place::First,
        (Slot::B, 1) => register,
        (Slot::B, 4) | (Slot::C, 2) => Place::Immediate,
        (Slot::B, 5) | (Slot::C, 3) => Place::Constant,
        (Slot::B, 6) | (Slot::C, 7) => Place::Uniform,
        _ => Place::Upper,
    }
}

impl Spec {
    /// The bits that a field covers.
    fn covers(&self, layout: &Layout, form: u8, bits: u128) -> u128 {
        let own = mask(layout.start, layout.len) | mask(layout.upper.0, layout.upper.1);
        match layout.kind {
            Kind::PredIn { not } | Kind::UpredIn { not } | Kind::PredReversed { not } => {
                own | mask(not, 1)
            }
            Kind::Slot(slot, modifiers) => {
                let place = place(slot, form, self.uniform);
                let register = if self.uniform { 6 } else { 8 };
                let value = match place {
                    Place::First => mask(24, register),
                    Place::Upper => mask(64, register),
                    Place::Register => mask(32, 8),
                    Place::Uniform => mask(32, 6) | mask(91, 1),
                    Place::Immediate => mask(32, 32),
                    Place::Constant if bit(bits, 91) => mask(32, 6) | mask(38, 16) | mask(91, 1),
                    Place::Constant => mask(38, 21) | mask(91, 1),
                };
                let Some((negate, absolute, part)) = modifier_places(place, &modifiers) else {
                    return value;
                };
                let mut covered = value;
                if modifiers.negate || (modifiers.invert && place != Place::First) {
                    covered |= mask(negate, 1);
                }
                if modifiers.absolute {
                    covered |= mask(absolute, 1);
                }
                if modifiers.part.is_some() && part != 0 {
                    covered |= mask(part, 2);
                }
                covered
            }
            _ => own,
        }
    }

    /// The bits of a field that have no meaning with the value that they have.
    fn meaningless(&self, layout: &Layout, form: u8, bits: u128) -> u128 {
        let bad = |names: &[&str], value: u64| names.get(value as usize).is_none_or(|&n| n == BAD);
        let value = raw(layout, bits);
        let wrong = match layout.kind {
            Kind::Names(names) => bad(names, value),
            Kind::Spare(_) => value != 0 && value != (1 << layout.len) - 1,
            Kind::Slot(slot, modifiers) => {
                if let Some(names) = modifiers.part {
                    let place = place(slot, form, self.uniform);
                    if let Some((_, _, part)) = modifier_places(place, &modifiers)
                        && bad(names, get(bits, part, 2))
                    {
                        return mask(part, 2);
                    }
                }
                false
            }
            _ => false,
        };
        if wrong { self.covers(layout, form, bits) } else { 0 }
    }
}

/// A field's bits, both parts together.
fn raw(layout: &Layout, bits: u128) -> u64 {
    let (start, len) = layout.upper;
    get(bits, layout.start, layout.len) | get(bits, start, len) << layout.len
}

fn signed(value: u64, len: u8) -> i64 {
    ((value << (64 - len)) as i64) >> (64 - len)
}

/// For each opcode the entries of the table that have it, with the form.
fn index() -> &'static [Vec<(&'static Spec, u8)>] {
    static INDEX: OnceLock<Vec<Vec<(&'static Spec, u8)>>> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut index = vec![Vec::new(); 4096];
        for spec in SPECS {
            for (code, form) in spec.codes() {
                index[usize::from(code)].push((spec, form));
            }
        }
        index
    })
}

impl Spec {
    /// Its 12-bit opcodes, each with its form. The form is 0 where there is no such thing.
    fn codes(&self) -> impl Iterator<Item = (u16, u8)> + use<> {
        let (base, forms) = match self.codes {
            Codes::One(code) => (code, 1),
            Codes::Forms { base, forms } => (base, forms),
        };
        (0..8)
            .filter(move |form| forms >> form & 1 != 0)
            .map(move |form| (base | u16::from(form) << 9, form))
    }

    fn matches(&self, bits: u128) -> bool {
        self.when.iter().all(|&(start, len, value)| get(bits, start, len) == u64::from(value))
    }

    fn when_mask(&self) -> u128 {
        self.when.iter().fold(0, |all, &(start, len, _)| all | mask(start, len))
    }
}

/// Reads one instruction.
pub fn decode(bits: u128) -> Result<Instruction, DecodeError> {
    let entries = &index()[(bits & 0xfff) as usize];
    let Some(&(first, _)) = entries.first() else {
        return Err(DecodeError { bits, name: None, unknown: bits });
    };
    let Some(&(spec, form)) = entries.iter().find(|(spec, _)| spec.matches(bits)) else {
        return Err(DecodeError { bits, name: Some(first.name), unknown: first.when_mask() });
    };
    let mut covered = COMMON | spec.when_mask();
    let mut unknown = 0;
    for layout in spec.fields {
        covered |= spec.covers(layout, form, bits);
        unknown |= spec.meaningless(layout, form, bits);
    }
    unknown |= bits & !covered;
    if unknown == 0 {
        Ok(Instruction { bits, form, spec })
    } else {
        Err(DecodeError { bits, name: Some(spec.name), unknown })
    }
}

impl Instruction {
    /// What it does.
    pub fn op(&self) -> Op {
        self.spec.op
    }

    /// Its name without modifiers.
    pub fn name(&self) -> &'static str {
        self.spec.name
    }

    /// All its bits.
    pub fn bits(&self) -> u128 {
        self.bits
    }

    /// The predicate that has to hold for it to run.
    pub fn guard(&self) -> Predicate {
        Predicate {
            index: get(self.bits, 12, 3) as u8,
            negate: bit(self.bits, 15),
            uniform: self.spec.uniform,
        }
    }

    /// When it can start.
    pub fn schedule(&self) -> Schedule {
        let scoreboard = |start| Some(get(self.bits, start, 3) as u8).filter(|&number| number != 7);
        Schedule {
            stall: get(self.bits, 105, 4) as u8,
            yields: bit(self.bits, 109),
            write: scoreboard(110),
            read: scoreboard(113),
            wait: get(self.bits, 116, 6) as u8,
            reuse: get(self.bits, 122, 4) as u8,
        }
    }

    fn layout(&self, field: Field) -> Option<&'static Layout> {
        self.spec.fields.iter().find(|layout| layout.field == field)
    }

    /// Whether this instruction has such a field.
    pub fn has(&self, field: Field) -> bool {
        self.layout(field).is_some()
    }

    /// An operand that is a register, a number or in a constant buffer.
    pub fn source(&self, field: Field) -> Option<Source> {
        self.source_of(self.layout(field)?)
    }

    fn source_of(&self, layout: &Layout) -> Option<Source> {
        let bits = self.bits;
        let plain = |value| Source { value, negate: false, absolute: false, part: 0 };
        let own = raw(layout, bits);
        Some(match layout.kind {
            Kind::Gpr => plain(Value::Register(own as u8)),
            Kind::Ugpr => plain(Value::Uniform(own as u8)),
            Kind::Imm => plain(Value::Immediate(own as u32)),
            Kind::TextureHandle => plain(Value::Constant {
                bank: (own >> 14) as u8,
                offset: (own as u16 & 0x3fff) << 2,
            }),
            Kind::Constant => {
                plain(Value::Constant { bank: (own >> 16) as u8, offset: own as u16 })
            }
            Kind::Slot(slot, modifiers) => {
                let place = place(slot, self.form, self.spec.uniform);
                let register = |start| {
                    if self.spec.uniform {
                        Value::Uniform(get(bits, start, 6) as u8)
                    } else {
                        Value::Register(get(bits, start, 8) as u8)
                    }
                };
                let offset = get(bits, 38, 16) as u16;
                let mut source = plain(match place {
                    Place::First => register(24),
                    Place::Upper => register(64),
                    Place::Register => Value::Register(get(bits, 32, 8) as u8),
                    Place::Uniform => Value::Uniform(get(bits, 32, 6) as u8),
                    Place::Immediate => Value::Immediate(get(bits, 32, 32) as u32),
                    Place::Constant if bit(bits, 91) => {
                        Value::Bindless { handle: get(bits, 32, 6) as u8, offset }
                    }
                    Place::Constant => Value::Constant { bank: get(bits, 54, 5) as u8, offset },
                });
                if let Some((negate, absolute, part)) = modifier_places(place, &modifiers) {
                    source.negate = (modifiers.negate || modifiers.invert) && bit(bits, negate);
                    source.absolute = modifiers.absolute && bit(bits, absolute);
                    if modifiers.part.is_some() && part != 0 {
                        source.part = get(bits, part, 2) as u8;
                    }
                }
                source
            }
            _ => return None,
        })
    }

    /// An operand that is a predicate.
    pub fn predicate(&self, field: Field) -> Option<Predicate> {
        self.predicate_of(self.layout(field)?)
    }

    fn predicate_of(&self, layout: &Layout) -> Option<Predicate> {
        let index = raw(layout, self.bits) as u8;
        let (index, not, uniform) = match layout.kind {
            Kind::Pred => (index, None, false),
            Kind::Upred => (index, None, true),
            Kind::PredIn { not } => (index, Some(not), false),
            Kind::UpredIn { not } => (index, Some(not), true),
            Kind::PredReversed { not } => (7 - index, Some(not), false),
            _ => return None,
        };
        Some(Predicate { index, negate: not.is_some_and(|not| bit(self.bits, not)), uniform })
    }

    /// A field's value as a number: with its sign where it has one, and a target in bytes.
    pub fn value(&self, field: Field) -> Option<i64> {
        self.layout(field).map(|layout| self.value_of(layout))
    }

    fn value_of(&self, layout: &Layout) -> i64 {
        let value = raw(layout, self.bits);
        match layout.kind {
            Kind::SignedImm => signed(value, layout.len),
            Kind::Relative => signed(value, layout.len) * 4,
            _ => value as i64,
        }
    }

    /// Whether the instruction has this field and it is not zero.
    pub fn flag(&self, field: Field) -> bool {
        self.value(field).is_some_and(|value| value != 0)
    }

    /// The name of a field's value, for those whose values have names.
    pub fn named(&self, field: Field) -> Option<&'static str> {
        let layout = self.layout(field)?;
        match layout.kind {
            Kind::Names(names) => names.get(raw(layout, self.bits) as usize).copied(),
            _ => None,
        }
    }

    /// Bits of an instruction that is known, whose meaning is not known and that are not zero.
    pub fn unexplained(&self) -> u128 {
        let explain = |layout: &&Layout| matches!(layout.kind, Kind::Unexplained(_));
        self.spec
            .fields
            .iter()
            .filter(explain)
            .fold(0, |all, layout| all | self.bits & self.spec.covers(layout, self.form, self.bits))
    }
}

#[cfg(test)]
mod tests;
