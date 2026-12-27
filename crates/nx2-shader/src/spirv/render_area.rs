//! What programs learn from the size of the render area, which a draw pushes as four floats: width, height, 0 and 0. After
//! The reference `PositionPass` and `BlitConstantsPass` (`shader_recompiler/ir_opt/position_pass.cpp`).

use super::{Id, PUSHED, Writer, op, put};
use crate::ir::{Op, Output, Program, Value};
use crate::{Environment, Stage};
use std::collections::BTreeMap;

/// The parameters that the console provides itself to programs that copy to a whole render target, in a constant buffer that no
/// game binds: texel size (0x0, 0x4, again at 0x10, 0x14), size (0x8, 0xc), a UV scale of 1 (0x18, 0x1c), the UV clamp rectangle
/// 0, 0, 1, 1 (0x30 to 0x3c), a dither bias of zero (0x40 to 0x48) and the source rectangle 0, 0, width - 1, height - 1 as whole
/// numbers (0x50 to 0x5c).
pub struct BlitConstants {
    bank: u8,
    /// Sums with a dither bias, and what the bias is added to. The console leaves the bias zero there.
    pub without_bias: BTreeMap<Value, Value>,
}

impl BlitConstants {
    /// Those of a program that reads them, and nothing else of that buffer.
    pub fn of(stage: Stage, program: &Program, environment: &mut dyn Environment) -> Option<Self> {
        let bank = environment.blit_constants()?;
        if !matches!(stage, Stage::Vertex | Stage::Fragment) {
            return None;
        }
        let is_in_block = |offset| matches!(offset, 0..0x20 | 0x30..0x4c | 0x50..0x60);
        let is_nonzero = |offset| matches!(offset, 0..0x20 | 0x38 | 0x3c | 0x58 | 0x5c);
        let read = |value: Value| match program.op(value) {
            Op::LoadConstant { bank: of } if of == bank => {
                program.constant(program.arguments(value)[0]).map(|offset| offset & !3)
            }
            _ => None,
        };
        let values = || program.blocks.iter().flat_map(|block| &block.instructions).copied();
        // A program that reads outside of the block reads a table that its game loaded itself, as does one that reads only words
        // that are zero in the block.
        if !values().filter_map(read).all(is_in_block) || !values().filter_map(read).any(is_nonzero)
        {
            return None;
        }
        let mut without_bias = BTreeMap::new();
        if stage == Stage::Fragment {
            for sum in values() {
                let op = program.op(sum);
                if !matches!(op, Op::Add | Op::Sub) {
                    continue;
                }
                let &[a, b] = program.arguments(sum) else { continue };
                let is_bias = |value| matches!(read(value), Some(0x10 | 0x14 | 0x18));
                if op == Op::Add && is_bias(a) && is_float(program, b, 0) {
                    without_bias.insert(sum, b);
                } else if is_bias(b) && is_float(program, a, 0) {
                    without_bias.insert(sum, a);
                }
            }
        }
        Some(Self { bank, without_bias })
    }

    /// The word that a load reads, when it is one of these.
    pub fn word(&self, program: &Program, load: Value) -> Option<u32> {
        let is_one = program.op(load) == Op::LoadConstant { bank: self.bank };
        is_one.then(|| program.constant(program.arguments(load)[0])).flatten().map(|at| at & !3)
    }
}

/// `IsFloatBits`: whether every value that reaches this one, through phis, is a float.
fn is_float(program: &Program, value: Value, depth: u32) -> bool {
    match program.op(value) {
        Op::Phi { truth: false } if depth < 4 => {
            program.arguments(value).iter().all(|&from| is_float(program, from, depth + 1))
        }
        Op::ToFloat { .. } | Op::Attribute { .. } | Op::Sample { .. } | Op::TextureLevel { .. } => {
            true
        }
        op => op.flushes().is_some() && !op.is_truth(),
    }
}

impl Writer<'_> {
    /// `RenderArea`: its width, or its height.
    fn render_area(&mut self, axis: u32) -> Id {
        self.reads_render_area = true;
        let float = self.float();
        if self.host.bindless_bda {
            let four = self.global(op::TypeVector, &[float, 4]);
            let variable = self.unified_pushed_var();
            self.render_area = Some(variable);
            let member = self.number(3);
            let kind = self.pointer(PUSHED, four);
            let at = self.emit(op::AccessChain, kind, &[variable, member]);
            let area = self.emit(op::Load, four, &[at]);
            return self.emit(op::CompositeExtract, float, &[area, axis]);
        }
        if self.host.rescaling.is_some() {
            // Share the single PushConstant variable with Rescaling (both start at push_constants_at)
            // to satisfy Vulkan's single-PushConstant-variable rule.
            let int = self.int();
            let variable = self.rescaling_words();
            self.render_area = Some(variable);
            let (member, idx) = (self.number(0), self.number(axis));
            let kind = self.pointer(PUSHED, int);
            let at = self.emit(op::AccessChain, kind, &[variable, member, idx]);
            let bits = self.emit(op::Load, int, &[at]);
            return self.emit(op::Bitcast, float, &[bits]);
        }
        let four = self.global(op::TypeVector, &[float, 4]);
        let variable = self.render_area.unwrap_or_else(|| {
            let block = self.id();
            put(&mut self.globals, op::TypeStruct, &[block, four]);
            put(&mut self.decorations, op::Decorate, &[block, 2]);
            let start = self.host.push_constants_at;
            put(&mut self.decorations, op::MemberDecorate, &[block, 0, 35, start]);
            self.pushed(block)
        });
        self.render_area = Some(variable);
        let member = self.number(0);
        let kind = self.pointer(PUSHED, four);
        let at = self.emit(op::AccessChain, kind, &[variable, member]);
        let area = self.emit(op::Load, four, &[at]);
        self.emit(op::CompositeExtract, float, &[area, axis])
    }

    /// `PositionPass`: a vertex program writes pixels where the viewport's transform is off.
    pub(super) fn position_from_pixels(&mut self, output: Output, bits: Id) -> Id {
        let Output::Attribute(place @ (28 | 29)) = output else { return bits };
        if !self.kinds.position_is_in_pixels {
            return bits;
        }
        let float = self.float();
        let size = self.render_area(u32::from(place - 28));
        let [one, two, below] = [1.0, 2.0, -1.0].map(|x| self.float_constant(x));
        let value = self.emit(op::Bitcast, float, &[bits]);
        let size = self.emit(op::FDiv, float, &[one, size]);
        let size = self.emit(op::FMul, float, &[size, two]);
        let value = self.library(float, 50, &[value, size, below]);
        self.on_ints(op::Bitcast, &[value])
    }

    /// `BlitConstantsPass`: a word of the parameters
    pub(super) fn blit_constant(&mut self, offset: u32) -> Id {
        let float = self.float();
        match offset {
            0 | 4 | 0x10 | 0x14 => {
                let (one, size) = (self.float_constant(1.0), self.render_area(offset / 4 % 4));
                let size = self.emit(op::FDiv, float, &[one, size]);
                self.on_ints(op::Bitcast, &[size])
            }
            8 | 0xc => {
                let size = self.render_area(offset / 4 - 2);
                self.on_ints(op::Bitcast, &[size])
            }
            0x18 | 0x1c | 0x38 | 0x3c => self.number(1.0_f32.to_bits()),
            0x58 | 0x5c => {
                let (size, below) =
                    (self.render_area(offset / 4 % 4 - 2), self.float_constant(-1.0));
                let last = self.emit(op::FAdd, float, &[size, below]);
                self.on_ints(op::ConvertFToU, &[last])
            }
            _ => self.number(0),
        }
    }

    /// The value that a use as a float takes: a dither bias is left out of it.
    pub(super) fn float_source(&self, value: Value) -> Value {
        let constants = self.kinds.blit_constants.as_ref();
        constants.and_then(|constants| constants.without_bias.get(&value)).copied().unwrap_or(value)
    }
}
