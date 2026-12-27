//! Resolution rescaling IR transformation pass (ported from upstream `ir_opt/rescaling_pass.cpp`).

use crate::frontend::ir::attribute::Attribute;
use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::ir_emitter::IREmitter;
use crate::frontend::ir::modifiers::FpControl;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::value::{BlockRef, InstRef, U1, U32, Value};
use crate::host_translate_info::ResolutionInfo;
use crate::shader_info::TextureType;
use crate::stage::Stage;

const fn is_texture_type_rescalable(ty: TextureType) -> bool {
    matches!(ty, TextureType::Color2D | TextureType::ColorArray2D | TextureType::Color2DRect)
}

fn visit_mark(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    match arena.inst(inst_ref).opcode() {
        Opcode::ShuffleIndex
        | Opcode::ShuffleUp
        | Opcode::ShuffleDown
        | Opcode::ShuffleButterfly => {
            let shfl_arg = arena.inst(inst_ref).arg(0);
            if shfl_arg.is_immediate(arena) {
                return;
            }
            let arg_inst_ref = shfl_arg.inst_recursive(arena);
            if arena.inst(arg_inst_ref).opcode() != Opcode::BitCastU32F32 {
                return;
            }
            let bitcast_arg = arena.inst(arg_inst_ref).arg(0);
            if bitcast_arg.is_immediate(arena) {
                return;
            }
            let bitcast_inst_ref = bitcast_arg.inst_recursive(arena);
            let mut must_patch_outside = false;
            if arena.inst(bitcast_inst_ref).opcode() == Opcode::GetAttribute {
                let attr = arena.inst(bitcast_inst_ref).arg(0).attribute();
                if attr == Attribute::PositionX || attr == Attribute::PositionY {
                    arena.inst_mut(bitcast_inst_ref).set_flags_raw(0xDEAD_BEEF);
                    must_patch_outside = true;
                }
            }
            if must_patch_outside {
                let new_inst = arena.prepend_cloned_inst(block, Some(inst_ref), inst_ref);
                let converted = {
                    let mut ir = IREmitter::at(arena, block, Some(inst_ref));
                    let new_bitcast =
                        ir.convert_u_to_f(32, 32, Value::Inst(new_inst), FpControl::default());
                    let down = ir.resolution_down_factor();
                    let up_factor = ir.fp_recip(down);
                    ir.fp_mul(new_bitcast, up_factor, FpControl::default())
                };
                arena.replace_uses_with(inst_ref, converted);
            }
        }
        _ => {}
    }
}

fn patch_frag_coord(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    let attr = arena.inst(inst_ref).arg(0).attribute();
    let downscaled = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let down_factor = ir.resolution_down_factor();
        let frag_coord = ir.get_attribute(attr);
        ir.fp_mul(frag_coord, down_factor, FpControl::default())
    };
    arena.replace_uses_with(inst_ref, downscaled);
}

fn patch_point_size(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    let point_value = arena.inst(inst_ref).arg(1);
    let upscaled = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let down = ir.resolution_down_factor();
        let up_factor = ir.fp_recip(down);
        ir.fp_mul(point_value, up_factor, FpControl::default())
    };
    arena.set_arg(inst_ref, 1, upscaled);
}

fn scale(ir: &mut IREmitter<'_>, res: &ResolutionInfo, is_scaled: U1, value: U32) -> U32 {
    let mut scaled_value = value;
    if res.up_scale != 1 {
        scaled_value = ir.imul(scaled_value, ir.imm32(res.up_scale));
    }
    if res.down_shift != 0 {
        scaled_value = ir.shift_right_arithmetic(scaled_value, ir.imm32(res.down_shift));
    }
    ir.select(is_scaled, scaled_value, value)
}

fn sub_scale(
    ir: &mut IREmitter<'_>,
    res: &ResolutionInfo,
    is_scaled: U1,
    value: U32,
    attrib: Attribute,
) -> U32 {
    let up_factor = ir.imm32_f32(res.up_factor);
    let vf = ir.convert_u_to_f(32, 32, value, FpControl::default());
    let base = ir.fp_mul(vf, up_factor, FpControl::default());
    let frag_coord = ir.get_attribute(attrib);
    let down_factor = ir.imm32_f32(res.down_factor);
    let fc_down = ir.fp_mul(frag_coord, down_factor, FpControl::default());
    let fc_floor = ir.fp_floor(fc_down, FpControl::default());
    let floor = ir.fp_mul(up_factor, fc_floor, FpControl::default());
    let neg_floor = ir.fp_neg(floor);
    let frac = ir.fp_add(frag_coord, neg_floor, FpControl::default());
    let deviation = ir.fp_add(base, frac, FpControl::default());
    let conv = ir.convert_f_to_u(32, deviation);
    ir.select(is_scaled, conv, value)
}

fn down_scale(ir: &mut IREmitter<'_>, res: &ResolutionInfo, is_scaled: U1, value: U32) -> U32 {
    let mut scaled_value = value;
    if res.down_shift != 0 {
        scaled_value = ir.shift_left_logical(scaled_value, ir.imm32(res.down_shift));
    }
    if res.up_scale != 1 {
        scaled_value = ir.idiv(scaled_value, ir.imm32(res.up_scale), false);
    }
    ir.select(is_scaled, scaled_value, value)
}

fn patch_image_query_dimensions(
    arena: &mut IrArena,
    res: &ResolutionInfo,
    block: BlockRef,
    inst_ref: InstRef,
) {
    let info = arena.inst(inst_ref).texture_inst_info();
    let is_scaled = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        ir.is_texture_scaled(ir.imm32(info.descriptor_index()))
    };
    match info.ty() {
        TextureType::Color2D | TextureType::ColorArray2D | TextureType::Color2DRect => {
            let new_inst = arena.prepend_cloned_inst(block, Some(inst_ref), inst_ref);
            let replacement = {
                let mut ir = IREmitter::at(arena, block, Some(inst_ref));
                let nv = Value::Inst(new_inst);
                let c0 = ir.composite_extract(nv, 0);
                let c1 = ir.composite_extract(nv, 1);
                let width = down_scale(&mut ir, res, is_scaled, c0);
                let height = down_scale(&mut ir, res, is_scaled, c1);
                let c2 = ir.composite_extract(nv, 2);
                let c3 = ir.composite_extract(nv, 3);
                ir.composite_construct_4(width, height, c2, c3)
            };
            arena.replace_uses_with(inst_ref, replacement);
        }
        _ => {}
    }
}

fn scale_integer_composite(
    arena: &mut IrArena,
    res: &ResolutionInfo,
    block: BlockRef,
    inst_ref: InstRef,
    is_scaled: U1,
    index: usize,
) {
    let composite = arena.inst(inst_ref).arg(index);
    if composite.is_empty() {
        return;
    }
    let info = arena.inst(inst_ref).texture_inst_info();
    let updated = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let cx = ir.composite_extract(composite, 0);
        let cy = ir.composite_extract(composite, 1);
        let x = scale(&mut ir, res, is_scaled, cx);
        let y = scale(&mut ir, res, is_scaled, cy);
        match info.ty() {
            TextureType::Color2D | TextureType::Color2DRect => Some(ir.composite_construct_2(x, y)),
            TextureType::ColorArray2D => {
                let z = ir.composite_extract(composite, 2);
                Some(ir.composite_construct_3(x, y, z))
            }
            _ => None,
        }
    };
    if let Some(val) = updated {
        arena.set_arg(inst_ref, index, val);
    }
}

fn scale_integer_offset_composite(
    arena: &mut IrArena,
    res: &ResolutionInfo,
    block: BlockRef,
    inst_ref: InstRef,
    is_scaled: U1,
    index: usize,
) {
    let composite = arena.inst(inst_ref).arg(index);
    if composite.is_empty() {
        return;
    }
    let info = arena.inst(inst_ref).texture_inst_info();
    let updated = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let cx = ir.composite_extract(composite, 0);
        let cy = ir.composite_extract(composite, 1);
        let x = scale(&mut ir, res, is_scaled, cx);
        let y = scale(&mut ir, res, is_scaled, cy);
        match info.ty() {
            TextureType::ColorArray2D | TextureType::Color2D | TextureType::Color2DRect => {
                Some(ir.composite_construct_2(x, y))
            }
            _ => None,
        }
    };
    if let Some(val) = updated {
        arena.set_arg(inst_ref, index, val);
    }
}

fn sub_scale_coord(
    arena: &mut IrArena,
    res: &ResolutionInfo,
    block: BlockRef,
    inst_ref: InstRef,
    is_scaled: U1,
) {
    let info = arena.inst(inst_ref).texture_inst_info();
    let coord = arena.inst(inst_ref).arg(1);
    let updated = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let coord_x = ir.composite_extract(coord, 0);
        let coord_y = ir.composite_extract(coord, 1);
        let scaled_x = sub_scale(&mut ir, res, is_scaled, coord_x, Attribute::PositionX);
        let scaled_y = sub_scale(&mut ir, res, is_scaled, coord_y, Attribute::PositionY);
        match info.ty() {
            TextureType::Color2D | TextureType::Color2DRect => {
                Some(ir.composite_construct_2(scaled_x, scaled_y))
            }
            TextureType::ColorArray2D => {
                let z = ir.composite_extract(coord, 2);
                Some(ir.composite_construct_3(scaled_x, scaled_y, z))
            }
            _ => None,
        }
    };
    if let Some(val) = updated {
        arena.set_arg(inst_ref, 1, val);
    }
}

fn sub_scale_image_fetch(
    arena: &mut IrArena,
    res: &ResolutionInfo,
    block: BlockRef,
    inst_ref: InstRef,
) {
    let info = arena.inst(inst_ref).texture_inst_info();
    if !is_texture_type_rescalable(info.ty()) {
        return;
    }
    let is_scaled = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        ir.is_texture_scaled(ir.imm32(info.descriptor_index()))
    };
    sub_scale_coord(arena, res, block, inst_ref, is_scaled);
    scale_integer_offset_composite(arena, res, block, inst_ref, is_scaled, 2);
}

fn sub_scale_image_read(
    arena: &mut IrArena,
    res: &ResolutionInfo,
    block: BlockRef,
    inst_ref: InstRef,
) {
    let info = arena.inst(inst_ref).texture_inst_info();
    if !is_texture_type_rescalable(info.ty()) {
        return;
    }
    let is_scaled = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        ir.is_image_scaled(ir.imm32(info.descriptor_index()))
    };
    sub_scale_coord(arena, res, block, inst_ref, is_scaled);
}

fn patch_image_fetch(
    arena: &mut IrArena,
    res: &ResolutionInfo,
    block: BlockRef,
    inst_ref: InstRef,
) {
    let info = arena.inst(inst_ref).texture_inst_info();
    if !is_texture_type_rescalable(info.ty()) {
        return;
    }
    let is_scaled = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        ir.is_texture_scaled(ir.imm32(info.descriptor_index()))
    };
    scale_integer_composite(arena, res, block, inst_ref, is_scaled, 1);
    scale_integer_offset_composite(arena, res, block, inst_ref, is_scaled, 2);
}

fn patch_image_read(arena: &mut IrArena, res: &ResolutionInfo, block: BlockRef, inst_ref: InstRef) {
    let info = arena.inst(inst_ref).texture_inst_info();
    if !is_texture_type_rescalable(info.ty()) {
        return;
    }
    let is_scaled = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        ir.is_image_scaled(ir.imm32(info.descriptor_index()))
    };
    scale_integer_composite(arena, res, block, inst_ref, is_scaled, 1);
}

/// Applies resolution scaling rewrites to `FragCoord`, `PointSize`, `ImageQueryDimensions`,
/// `ImageFetch`, and `ImageRead` instructions.
pub fn rescaling_pass(program: &mut Program, resolution_info: &ResolutionInfo) {
    let is_fragment_shader = program.stage == Stage::Fragment;
    let blocks = program.post_order_blocks.clone();
    if is_fragment_shader {
        for &block in &blocks {
            let mut cur = program.arena.block(block).head;
            while let Some(inst_ref) = cur {
                let next = program.arena.inst(inst_ref).next;
                visit_mark(&mut program.arena, block, inst_ref);
                cur = next;
            }
        }
    }
    for block in blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            let op = program.arena.inst(inst_ref).opcode();
            match op {
                Opcode::GetAttribute => {
                    let attr = program.arena.inst(inst_ref).arg(0).attribute();
                    if (attr == Attribute::PositionX || attr == Attribute::PositionY)
                        && is_fragment_shader
                        && program.arena.inst(inst_ref).flags_raw() != 0xDEAD_BEEF
                    {
                        patch_frag_coord(&mut program.arena, block, inst_ref);
                    }
                }
                Opcode::SetAttribute => {
                    let attr = program.arena.inst(inst_ref).arg(0).attribute();
                    if attr == Attribute::PointSize
                        && program.arena.inst(inst_ref).flags_raw() != 0xDEAD_BEEF
                    {
                        patch_point_size(&mut program.arena, block, inst_ref);
                    }
                }
                Opcode::ImageQueryDimensions => {
                    patch_image_query_dimensions(
                        &mut program.arena,
                        resolution_info,
                        block,
                        inst_ref,
                    );
                }
                Opcode::ImageFetch => {
                    if is_fragment_shader {
                        sub_scale_image_fetch(&mut program.arena, resolution_info, block, inst_ref);
                    } else {
                        patch_image_fetch(&mut program.arena, resolution_info, block, inst_ref);
                    }
                }
                Opcode::ImageRead => {
                    if is_fragment_shader {
                        sub_scale_image_read(&mut program.arena, resolution_info, block, inst_ref);
                    } else {
                        patch_image_read(&mut program.arena, resolution_info, block, inst_ref);
                    }
                }
                _ => {}
            }
            cur = next;
        }
    }
}
