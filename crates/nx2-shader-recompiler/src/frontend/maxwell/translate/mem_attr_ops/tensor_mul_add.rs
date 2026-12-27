//! Switch 2 software-emulated tensor multiply-accumulate translator (`TENSOR_MUL_ADD`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/tensor_mul_add.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::Reg;
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn TENSOR_MUL_ADD(&mut self, insn: u64) {
        let dr = Reg::from_u32(bits(insn, 0, 8) as u32);
        let ar = Reg::from_u32(bits(insn, 8, 8) as u32);
        let br = Reg::from_u32(bits(insn, 20, 8) as u32);
        let cr = Reg::from_u32(bits(insn, 39, 8) as u32);

        let ai = ar.index() as u32;
        let bi = br.index() as u32;
        let ci = cr.index() as u32;
        let di = dr.index() as u32;
        let has_c = ci != 255;

        if !bit(insn, 48) {
            throw_not_implemented("Unsupported matrix multiply encoding");
        }
        let short_depth = bit(insn, 49);

        let a0 = self.x(ar);
        let a1 = self.x(Reg::from_u32(ai + 1));
        let a2 = if short_depth { self.ir.imm32(0) } else { self.x(Reg::from_u32(ai + 2)) };
        let a3 = if short_depth { self.ir.imm32(0) } else { self.x(Reg::from_u32(ai + 3)) };
        let b0 = self.x(br);
        let b1 = if short_depth { self.ir.imm32(0) } else { self.x(Reg::from_u32(bi + 1)) };
        let c0 = if has_c { self.x(cr) } else { self.ir.imm32(0) };
        let c1 = if has_c { self.x(Reg::from_u32(ci + 1)) } else { self.ir.imm32(0) };

        let mat_a = self.ir.composite_construct_4(a0, a1, a2, a3);
        let mat_b = self.ir.composite_construct_2(b0, b1);
        let mat_c = self.ir.composite_construct_2(c0, c1);
        let depth = if short_depth { 8 } else { 16 };
        let result = self.ir.tensor_mul_add(mat_a, mat_b, mat_c, depth);

        let r0 = self.ir.composite_extract(result, 0);
        let r1 = self.ir.composite_extract(result, 1);
        self.set_x(dr, r0);
        self.set_x(Reg::from_u32(di + 1), r1);
    }
}
