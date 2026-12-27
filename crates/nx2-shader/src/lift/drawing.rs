//! What only vertex and pixel shaders have: attributes, colours, and values of neighbouring pixels.

use super::{Code, Error, Field, Lift, isa, unsupported};
use crate::Stage;
use crate::ir::{Between, Input, Op, Output, Quad, Space, Value};
use crate::isa::Instruction;

/// Places of attributes, in bytes divided by 4.
const GENERIC: std::ops::Range<u8> = 32..160;
/// The row of a table of shading rates. NAK calls it `VPRS_TABLE_INDEX`.
const SHADING_RATE: u8 = 23;
const PRIMITIVE_ID: u8 = 24;
const LAYER: u8 = 25;
const VIEWPORT_INDEX: u8 = 26;
const POINT_SIZE: u8 = 27;
pub(super) const POSITION: std::ops::RangeInclusive<u8> = 28..=31;
const CLIP_DISTANCE: std::ops::RangeInclusive<u8> = 176..=183;
const INSTANCE: u8 = 190;
const VERTEX: u8 = 191;
const FRONT: u8 = 255;
/// Where a pixel is inside of a point, from 0 to 1.
const POINT: std::ops::RangeInclusive<u8> = 184..=185;

impl Lift {
    /// Whether the host can be told to run 32 lanes together, as the console does. The stages that draw cannot.
    pub(super) fn counts_lanes(&self) -> bool {
        matches!(self.stage, Stage::Compute | Stage::Task | Stage::Mesh)
    }

    /// A shuffle among the four pixels of a quad, which is right for groups of any size. Others are not translated.
    pub(super) fn shuffle_quad(
        &mut self,
        instruction: &Instruction,
        value: Value,
        by: Value,
        limit: Value,
    ) -> Result<(), Error> {
        let by = self.program.constant(by).map(|by| by as u8 & 31);
        let limit = self.program.constant(limit).map(|limit| limit & 0x1f1f);
        let quad = match (instruction.named(Field::Operation), by, limit) {
            _ if self.stage != Stage::Fragment => None,
            (Some("BFLY"), Some(by @ 1..=3), Some(0x1c03)) => Some(Quad::Across(by)),
            (Some("IDX"), Some(by @ 0..=3), Some(0x1c03)) => Some(Quad::From(by)),
            _ => None,
        };
        let quad = quad.ok_or_else(|| unsupported(self.offset, instruction))?;
        let guard = self.guard;
        let value = self.emit(Op::Quad(quad), &[value, guard]);
        let inside = self.truth(true);
        self.write_predicate(instruction, Field::PredicateOut, inside);
        self.write(instruction, &[value])
    }

    /// A sum whose signs are different for each of four pixels: two bits for each say a + b, a - b, b - a, or b.
    pub(super) fn swizzled(&mut self, instruction: &Instruction) -> Result<(), Error> {
        if Self::rounding(instruction) != crate::ir::Rounding::Even {
            return Err(unsupported(self.offset, instruction));
        }
        let flush = instruction.flag(Field::FlushDenormals);
        let a = self.float(instruction, Field::A)?;
        let b = self.float(instruction, Field::B)?;
        let lane = match self.stage {
            Stage::Compute => {
                let lane = self.emit(Op::Input(Input::Lane), &[]);
                self.with(Op::And, lane, 3)
            }
            Stage::Fragment => self.emit(Op::Input(Input::Quad), &[]),
            _ => return Err(unsupported(self.offset, instruction)),
        };
        let table = self.number(instruction.value(Field::Table).unwrap_or_default() as u32);
        let by = self.with(Op::ShiftLeft, lane, 1);
        let what = self.emit(Op::ShiftRight { signed: false }, &[table, by]);
        let what = self.with(Op::And, what, 3);
        let minus_a = self.with(Op::Xor, a, 0x8000_0000);
        let minus_b = self.with(Op::Xor, b, 0x8000_0000);
        let nothing = self.number(0x8000_0000);
        let [first, second, third] = [1, 2, 3].map(|is| self.with(Op::Equal, what, is));
        let a = self.emit(Op::Select, &[second, minus_a, a]);
        let a = self.emit(Op::Select, &[third, nothing, a]);
        let b = self.emit(Op::Select, &[first, minus_b, b]);
        let value = self.emit(Op::FloatAdd { flush }, &[a, b]);
        self.write(instruction, &[value])
    }

    /// `ISBERD` and `ISBEWR`: the buffers between a task program, its mesh programs, and what draws. Addresses are bytes, also
    /// with `SKEW`. after the reference.
    pub(super) fn stage_buffer(&mut self, instruction: &Instruction) -> Result<(), Error> {
        let error = unsupported(self.offset, instruction);
        let is_task = self.stage == Stage::Task;
        let is_write = instruction.op() == Code::Isbewr;
        let is_output = instruction.flag(Field::Output);
        let kind = instruction.named(Field::Type);
        let region = instruction.named(Field::Region);
        let offset = instruction.value(Field::Offset).unwrap_or_default() as u32;
        let address = self.plain(instruction, Field::A, 0)?;
        let address = self.with(Op::Add, address, offset);
        let (zero, guard) = (self.number(0), self.guard);
        let is_skewed_read = !is_write && is_output && instruction.flag(Field::Skew);
        if !(is_task || self.stage == Stage::Mesh) || is_write && !is_output || is_skewed_read {
            return Err(error);
        }
        if region == Some("MAP") && is_write && !is_task {
            let value = self.plain(instruction, Field::Data, 0)?;
            let (address, value) = match kind {
                Some("U8") => {
                    (self.with(Op::ShiftLeft, address, 2), self.with(Op::And, value, 0xff))
                }
                Some("B32") if self.program.op(address) == Op::Const(3) => (self.number(12), value),
                _ => return Err(error),
            };
            let store = Op::Store { space: Space::Map, bytes: 4 };
            self.emit(store, &[address, zero, guard, value]);
            return Ok(());
        }
        if region != Some("ATTR") || kind != Some("B32") {
            return Err(error);
        }
        let own = if is_task { Space::Payload } else { Space::Lines };
        if is_write {
            let value = self.plain(instruction, Field::Data, 0)?;
            self.emit(Op::Store { space: own, bytes: 4 }, &[address, zero, guard, value]);
            return Ok(());
        }
        let load = |space| Op::Load { space, bytes: 4, signed: false };
        let value = if is_output {
            self.emit(load(own), &[address, zero, guard])
        } else {
            // The first word is the workgroup's number, and a task program has nothing else.
            let group = self.emit(Op::Input(Input::Group(0)), &[]);
            match self.program.op(address) {
                _ if is_task => group,
                Op::Const(0) => group,
                Op::Const(_) => self.emit(load(Space::Payload), &[address, zero, guard]),
                _ => {
                    let word = self.emit(load(Space::Payload), &[address, zero, guard]);
                    let is_first = self.with(Op::Equal, address, 0);
                    self.emit(Op::Select, &[is_first, group, word])
                }
            }
        };
        self.write(instruction, &[value])
    }

    /// Reads or writes attributes at a place that the instruction names.
    pub(super) fn attribute(&mut self, instruction: &Instruction) -> Result<(), Error> {
        let error = unsupported(self.offset, instruction);
        let is_zero = |field| {
            instruction.source(field).is_none_or(|source| source.value == isa::Value::Register(255))
        };
        let offset = instruction.value(Field::Offset).unwrap_or_default();
        if instruction.op() == Code::Ipa {
            let mut place = u8::try_from(offset).unwrap_or(0);
            let refused = self.stage != Stage::Fragment
                || !is_zero(Field::B)
                || Self::writes(instruction, Field::PredicateOut)
                || instruction.named(Field::Mode) == Some("SC")
                || instruction.named(Field::Place) == Some("OFFSET");
            if refused {
                return Err(error);
            }
            let centroid = instruction.named(Field::Place) == Some("CENTROID");
            let constant = instruction.named(Field::Mode) == Some("CONSTANT");
            if instruction.has(Field::Base) {
                let base = self.plain(instruction, Field::Base, 0)?;
                if let Some(byte_off) = self.program.constant(base) {
                    if !byte_off.is_multiple_of(4) {
                        return Err(error);
                    }
                    place = place
                        .checked_add(u8::try_from(byte_off / 4).map_err(|_| error.clone())?)
                        .ok_or_else(|| error.clone())?;
                } else {
                    // Indexed IPA (`IPA.PASS Rd, URn, offset`): URn is a byte offset added to `place * 4`.
                    let word_base = self.with(Op::ShiftRight { signed: false }, base, 2);
                    let target = self.with(Op::Add, word_base, u32::from(place));
                    let step_16 = matches!(self.program.op(base), Op::ShiftLeft)
                        && self
                            .program
                            .constant(self.program.arguments(base)[1])
                            .is_some_and(|shift| shift >= 4);
                    let w_place = *POSITION.end();
                    let mut acc = self.number(0);
                    for comp in 0..128_u8 {
                        let word = self.header[6 + usize::from(comp / 16)];
                        if (word >> ((comp % 16) * 2)) & 3 == 0 {
                            continue;
                        }
                        if step_16
                            && GENERIC.contains(&place)
                            && (comp % 4) != ((place - GENERIC.start) % 4)
                        {
                            continue;
                        }
                        let between = self.between(comp, constant)?;
                        let use_centroid = centroid && between != Between::Flat;
                        let attr_place = GENERIC.start + comp;
                        let mut val = self.emit(
                            Op::Attribute { place: attr_place, between, centroid: use_centroid },
                            &[],
                        );
                        if between == Between::Space {
                            let w = self.emit(
                                Op::Attribute {
                                    place: w_place,
                                    between: Between::Flat,
                                    centroid: false,
                                },
                                &[],
                            );
                            val = self.follow(Op::FloatMul { flush: false }, &[val, w]);
                        }
                        let hit = self.with(Op::Equal, target, u32::from(attr_place));
                        acc = self.emit(Op::Select, &[hit, val, acc]);
                    }
                    return self.write(instruction, &[acc]);
                }
            }
            let between = if GENERIC.contains(&place) {
                self.between(place - GENERIC.start, constant)?
            } else if POSITION.contains(&place)
                || POINT.contains(&place)
                || matches!(place, PRIMITIVE_ID | LAYER | VIEWPORT_INDEX | FRONT)
            {
                Between::Flat
            } else {
                return Err(error);
            };
            let centroid = centroid && between != Between::Flat;
            let mut value = self.emit(Op::Attribute { place, between, centroid }, &[]);
            if between == Between::Space {
                // The console gives the value divided by w, and the program multiplies by w. Hosts do both.
                // The upstream reference leaves the program's own product with 1/w in, too: without it, colours differ by a rounding.
                let place = *POSITION.end();
                let w = Op::Attribute { place, between: Between::Flat, centroid: false };
                let w = self.emit(w, &[]);
                value = self.follow(Op::FloatMul { flush: false }, &[value, w]);
            }
            return self.write(instruction, &[value]);
        }
        let others = [Field::Patch, Field::Physical, Field::Output];
        if self.stage != Stage::Vertex
            || others.iter().any(|&field| instruction.flag(field))
            || !is_zero(Field::A)
            || !is_zero(Field::Vertex)
            || offset % 4 != 0
        {
            return Err(error);
        }
        let first = (offset / 4) as u8;
        let words = 1 + instruction.value(Field::Components).unwrap_or_default() as u8;
        if instruction.op() == Code::Ast && first == SHADING_RATE && words == 1 {
            // Hosts shade each pixel, which gives no less.
            return Ok(());
        }
        let guard = self.guard;
        let mut values = Vec::new();
        for word in 0..words {
            let place = first.checked_add(word);
            let place = place.ok_or_else(|| unsupported(self.offset, instruction))?;
            let generic = GENERIC.contains(&place);
            if instruction.op() == Code::Ald {
                if !generic && !matches!(place, INSTANCE | VERTEX) {
                    return Err(error);
                }
                let load = Op::Attribute { place, between: Between::Flat, centroid: false };
                values.push(self.emit(load, &[]));
            } else {
                if !generic
                    && !matches!(place, LAYER | VIEWPORT_INDEX | POINT_SIZE)
                    && !POSITION.contains(&place)
                    && !CLIP_DISTANCE.contains(&place)
                {
                    return Err(error);
                }
                let value = self.plain(instruction, Field::Data, word)?;
                self.emit(Op::Export(Output::Attribute(place)), &[value, guard]);
            }
        }
        if instruction.op() == Code::Ald { self.write(instruction, &values) } else { Ok(()) }
    }

    /// How the program's header says that a component is interpolated: two bits for each, from byte 24 on.
    fn between(&self, component: u8, constant: bool) -> Result<Between, Error> {
        let word = self.header[6 + usize::from(component / 16)];
        match word >> (component % 16 * 2) & 3 {
            1 => Ok(Between::Flat),
            _ if constant => Err(Error::Other(format!(
                "the shader at {:#x} reads one corner of input {}, and its header has it interpolated",
                self.offset,
                component / 4
            ))),
            2 => Ok(Between::Space),
            3 => Ok(Between::Screen),
            _ => Err(Error::Other(format!(
                "the shader reads input {} at {:#x}, and its header does not have it",
                component / 4,
                self.offset
            ))),
        }
    }

    /// What a pixel shader leaves behind: registers from R0 on, four for each target that the header has, then the
    /// samples and the depth. Both of these have their place also when only one is there.
    pub(super) fn colors(&mut self, when: Value) {
        let (targets, more) = (self.header[18], self.header[19]);
        let mut register = 0;
        for target in 0..8_u8 {
            let mask = targets >> (target * 4) & 15;
            if mask == 0 {
                continue;
            }
            for component in 0..4 {
                if mask >> component & 1 != 0 {
                    let value = self.state[register];
                    let color = Output::Color(target * 4 + component);
                    self.emit(Op::Export(color), &[value, when]);
                }
                register += 1;
            }
        }
        for (bit, output) in [(0, Output::Samples), (1, Output::Depth)] {
            if more >> bit & 1 != 0 {
                let value = self.state[register + bit];
                self.emit(Op::Export(output), &[value, when]);
            }
        }
    }
}
