//! Viewport-bypass position transform and Switch 2 fullscreen blit constants passes
//! (ported from upstream `ir_opt/position_pass.cpp`).

use crate::environment::Environment;
use crate::frontend::ir::attribute::Attribute;
use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::ir_emitter::IREmitter;
use crate::frontend::ir::modifiers::FpControl;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::value::{BlockRef, InstRef, U32, Value};
use crate::stage::Stage;

struct PositionInst {
    inst: InstRef,
    block: BlockRef,
    attr: Attribute,
}

fn is_float_bits(arena: &IrArena, value: Value, depth: i32) -> bool {
    let Some(inst_ref) = value.try_inst_recursive(arena) else {
        return false;
    };
    let inst = arena.inst(inst_ref);
    if inst.opcode() == Opcode::BitCastU32F32 {
        return true;
    }
    if inst.opcode() != Opcode::Phi || depth == 4 {
        return false;
    }
    for arg in 0..inst.num_args() {
        if !is_float_bits(arena, inst.arg(arg), depth + 1) {
            return false;
        }
    }
    true
}

/// Converts screen-space vertex positions to NDC when the guest disables viewport transform.
pub fn position_pass(env: &mut dyn Environment, program: &mut Program) {
    if env.shader_stage() != Stage::VertexB || env.read_viewport_transform_state() != 0 {
        return;
    }

    program.info.uses_render_area = true;

    let mut to_replace = Vec::new();
    for &block in &program.post_order_blocks {
        for inst_ref in program.arena.block_iter(block) {
            let inst = program.arena.inst(inst_ref);
            if inst.opcode() == Opcode::SetAttribute {
                let attr = inst.arg(0).attribute();
                if attr == Attribute::PositionX || attr == Attribute::PositionY {
                    to_replace.push(PositionInst { inst: inst_ref, block, attr });
                }
            }
        }
    }

    for pos in to_replace {
        let value = program.arena.inst(pos.inst).arg(1);
        let transformed = {
            let mut ir = IREmitter::at(&mut program.arena, pos.block, Some(pos.inst));
            let scale = ir.imm32_f32(2.0);
            let negative_one = ir.imm32_f32(-1.0);
            let dim = match pos.attr {
                Attribute::PositionX => ir.render_area_width(),
                Attribute::PositionY => ir.render_area_height(),
                _ => continue,
            };
            let inv_dim = ir.fp_recip(dim);
            let factor = ir.fp_mul(inv_dim, scale, FpControl::default());
            ir.fp_fma(value, factor, negative_one, FpControl::default())
        };
        program.arena.set_arg(pos.inst, 1, transformed);
    }
}

/// Replaces Switch 2 console-provided fullscreen blit parameter reads from bank 17 (root table 0)
/// with render-area derived values.
pub fn blit_constants_pass(env: &mut dyn Environment, program: &mut Program) {
    if env.shader_stage() != Stage::VertexB && env.shader_stage() != Stage::Fragment {
        return;
    }

    let in_blit_block = |offset: u32| -> bool {
        offset < 0x20 || (0x30..0x4c).contains(&offset) || (0x50..0x60).contains(&offset)
    };
    let is_nonzero_word = |offset: u32| -> bool {
        offset < 0x20 || offset == 0x38 || offset == 0x3c || offset == 0x58 || offset == 0x5c
    };

    let mut reads_nonzero_word = false;
    for &block in &program.post_order_blocks {
        for inst_ref in program.arena.block_iter(block) {
            let inst = program.arena.inst(inst_ref);
            let opcode = inst.opcode();
            if !matches!(opcode, Opcode::GetCbufU32 | Opcode::GetCbufF32 | Opcode::GetCbufU32x2) {
                continue;
            }
            if !inst.arg(0).is_immediate(&program.arena)
                || inst.arg(0).u32(&program.arena) != 17
                || !inst.arg(1).is_immediate(&program.arena)
            {
                continue;
            }
            let offset = inst.arg(1).u32(&program.arena);
            let pair = opcode == Opcode::GetCbufU32x2;
            if !in_blit_block(offset) || (pair && !in_blit_block(offset + 4)) {
                return;
            }
            reads_nonzero_word |= is_nonzero_word(offset) || (pair && is_nonzero_word(offset + 4));
        }
    }
    if !reads_nonzero_word {
        return;
    }

    if env.shader_stage() == Stage::Fragment && env.has_native_instructions() {
        let blocks = program.post_order_blocks.clone();
        for block in blocks {
            let insts = program.arena.block_insts(block);
            for inst_ref in insts {
                if program.arena.inst(inst_ref).opcode() != Opcode::BitCastF32U32 {
                    continue;
                }
                let Some(arith_ref) =
                    program.arena.inst(inst_ref).arg(0).try_inst_recursive(&program.arena)
                else {
                    continue;
                };
                let arith_op = program.arena.inst(arith_ref).opcode();
                if arith_op != Opcode::IAdd32 && arith_op != Opcode::ISub32 {
                    continue;
                }
                let mut replacement = None;
                for bias_arg in 0..2 {
                    if bias_arg == 0 && arith_op == Opcode::ISub32 {
                        continue;
                    }
                    let other_arg = program.arena.inst(arith_ref).arg(1 - bias_arg);
                    let Some(bias_ref) = program
                        .arena
                        .inst(arith_ref)
                        .arg(bias_arg)
                        .try_inst_recursive(&program.arena)
                    else {
                        continue;
                    };
                    let bias = program.arena.inst(bias_ref);
                    if bias.opcode() != Opcode::GetCbufU32
                        || !is_float_bits(&program.arena, other_arg, 0)
                        || !bias.arg(0).is_immediate(&program.arena)
                        || bias.arg(0).u32(&program.arena) != 17
                        || !bias.arg(1).is_immediate(&program.arena)
                    {
                        continue;
                    }
                    let offset = bias.arg(1).u32(&program.arena);
                    if offset == 0x10 || offset == 0x14 || offset == 0x18 {
                        replacement = Some(other_arg);
                        break;
                    }
                }
                if let Some(val) = replacement {
                    program.arena.set_arg(inst_ref, 0, val);
                }
            }
        }
    }

    let mut used = false;
    let blocks = program.post_order_blocks.clone();
    for block in blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            let opcode = program.arena.inst(inst_ref).opcode();
            if !matches!(opcode, Opcode::GetCbufU32 | Opcode::GetCbufF32 | Opcode::GetCbufU32x2) {
                cur = next;
                continue;
            }
            let arg0 = program.arena.inst(inst_ref).arg(0);
            let arg1 = program.arena.inst(inst_ref).arg(1);
            if !arg0.is_immediate(&program.arena)
                || arg0.u32(&program.arena) != 17
                || !arg1.is_immediate(&program.arena)
            {
                cur = next;
                continue;
            }
            let offset = arg1.u32(&program.arena);
            let value = {
                let mut ir = IREmitter::at(&mut program.arena, block, Some(inst_ref));
                let width = ir.render_area_width();
                let height = ir.render_area_height();
                let emit_word = |ir: &mut IREmitter<'_>, off: u32| -> U32 {
                    match off {
                        0x0 | 0x10 => {
                            let inv = ir.fp_recip(width);
                            ir.bit_cast_u32_f32(inv)
                        }
                        0x4 | 0x14 => {
                            let inv = ir.fp_recip(height);
                            ir.bit_cast_u32_f32(inv)
                        }
                        0x8 => ir.bit_cast_u32_f32(width),
                        0xc => ir.bit_cast_u32_f32(height),
                        0x18 | 0x1c | 0x38 | 0x3c => ir.imm32(0x3f80_0000),
                        0x58 => {
                            let w_m1 = ir.fp_add(width, ir.imm32_f32(-1.0), FpControl::default());
                            ir.convert_f_to_u(32, w_m1)
                        }
                        0x5c => {
                            let h_m1 = ir.fp_add(height, ir.imm32_f32(-1.0), FpControl::default());
                            ir.convert_f_to_u(32, h_m1)
                        }
                        _ => ir.imm32(0),
                    }
                };
                match opcode {
                    Opcode::GetCbufU32x2 => {
                        let w0 = emit_word(&mut ir, offset);
                        let w1 = emit_word(&mut ir, offset + 4);
                        ir.composite_construct_2(w0, w1)
                    }
                    Opcode::GetCbufF32 => {
                        let w = emit_word(&mut ir, offset);
                        ir.bit_cast_f32_u32(w)
                    }
                    _ => emit_word(&mut ir, offset),
                }
            };
            program.arena.replace_uses_with(inst_ref, value);
            used = true;
            cur = next;
        }
    }
    if used {
        program.info.uses_render_area = true;
    }
}
