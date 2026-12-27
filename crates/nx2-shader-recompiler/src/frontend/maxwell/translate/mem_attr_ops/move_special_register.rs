//! Maxwell special register read translator (`S2R`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/move_special_register.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{IREmitter, Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bits};

const SR_LANEID: u64 = 0;
const SR_INVOCATION_ID: u64 = 17;
const SR_Y_DIRECTION: u64 = 18;
const SR_THREAD_KILL: u64 = 19;
const SR_AFFINITY: u64 = 28;
const SR_INVOCATION_INFO: u64 = 29;
const SR_WSCALEFACTOR_XY: u64 = 30;
const SR_WSCALEFACTOR_Z: u64 = 31;
const SR_TID: u64 = 32;
const SR_TID_X: u64 = 33;
const SR_TID_Y: u64 = 34;
const SR_TID_Z: u64 = 35;
const SR_CTAID_X: u64 = 37;
const SR_CTAID_Y: u64 = 38;
const SR_CTAID_Z: u64 = 39;
const SR_EQMASK: u64 = 56;
const SR_LTMASK: u64 = 57;
const SR_LEMASK: u64 = 58;
const SR_GTMASK: u64 = 59;
const SR_GEMASK: u64 = 60;

fn read_special_register(ir: &mut IREmitter<'_>, special_register: u64) -> U32 {
    match special_register {
        SR_INVOCATION_ID => ir.invocation_id(),
        SR_THREAD_KILL => {
            let helper = ir.is_helper_invocation();
            let neg_one = ir.imm32_i32(-1);
            let zero = ir.imm32(0);
            ir.select(helper, neg_one, zero)
        }
        SR_INVOCATION_INFO => ir.invocation_info(),
        SR_TID => {
            let tid = ir.local_invocation_id();
            let tid_x = ir.composite_extract(tid, 0);
            let tid_y = ir.composite_extract(tid, 1);
            let tid_z = ir.composite_extract(tid, 2);
            let c16 = ir.imm32(16);
            let c8 = ir.imm32(8);
            let xy = ir.bit_field_insert(tid_x, tid_y, c16, c8);
            let c26 = ir.imm32(26);
            let c6 = ir.imm32(6);
            ir.bit_field_insert(xy, tid_z, c26, c6)
        }
        SR_TID_X => ir.local_invocation_id_x(),
        SR_TID_Y => ir.local_invocation_id_y(),
        SR_TID_Z => ir.local_invocation_id_z(),
        SR_CTAID_X => ir.workgroup_id_x(),
        SR_CTAID_Y => ir.workgroup_id_y(),
        SR_CTAID_Z => ir.workgroup_id_z(),
        SR_WSCALEFACTOR_XY => ir.sr_w_scale_factor_xy(),
        SR_WSCALEFACTOR_Z => ir.sr_w_scale_factor_z(),
        SR_LANEID => ir.lane_id(),
        SR_EQMASK => ir.subgroup_eq_mask(),
        SR_LTMASK => ir.subgroup_lt_mask(),
        SR_LEMASK => ir.subgroup_le_mask(),
        SR_GTMASK => ir.subgroup_gt_mask(),
        SR_GEMASK => ir.subgroup_ge_mask(),
        SR_Y_DIRECTION => {
            let y_dir = ir.y_direction();
            ir.bit_cast_u32_f32(y_dir)
        }
        SR_AFFINITY => ir.imm32(0),
        _ => ir.imm32(0),
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn S2R(&mut self, insn: u64) {
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let src_reg = bits(insn, 20, 8);
        let value = read_special_register(&mut self.ir, src_reg);
        self.set_x(dest_reg, value);
    }
}
