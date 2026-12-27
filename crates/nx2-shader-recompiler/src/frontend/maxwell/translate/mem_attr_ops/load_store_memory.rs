//! Maxwell global memory load and store translators (`LDG`, `STG`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/load_store_memory.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Reg, U64};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits, sbits};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum LoadCache {
    Ca,
    Cg,
    Ci,
    Cv,
}

impl LoadCache {
    #[inline]
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::Ca,
            1 => Self::Cg,
            2 => Self::Ci,
            _ => Self::Cv,
        }
    }
}

fn address<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64) -> U64 {
    let addr_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let addr_offset_signed = sbits(insn, 20, 24);
    let rz_addr_offset = bits(insn, 20, 24);
    let e = bit(insn, 45);

    let addr = if !e {
        // LDG/STG without .E uses a 32-bit pointer, zero-extend it.
        let base = v.x(addr_reg);
        v.ir.uconvert(64, base)
    } else {
        if !addr_reg.is_aligned(2) {
            throw_not_implemented("Unaligned address register");
        }
        // Pack two registers to build the 64-bit address.
        let lo = v.x(addr_reg);
        let hi = v.x(addr_reg.offset(1));
        let vec = v.ir.composite_construct_2(lo, hi);
        v.ir.pack_uint_2x32(vec)
    };
    let addr_offset = if addr_reg == Reg::RZ {
        // When RZ is used, the address is an absolute address.
        rz_addr_offset
    } else {
        addr_offset_signed as u64
    };
    let imm = v.ir.imm64(addr_offset);
    v.ir.iadd(addr, imm)
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn LDG(&mut self, insn: u64) {
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let cache = LoadCache::from_u64(bits(insn, 46, 2));
        let size = bits(insn, 48, 3);

        let addr = address(self, insn);
        let coherent = self.env.has_native_instructions() && cache == LoadCache::Cg;
        match size {
            0 => {
                let val = self.ir.load_global_u8(addr, coherent);
                self.set_x(dest_reg, val);
            }
            1 => {
                let val = self.ir.load_global_s8(addr, coherent);
                self.set_x(dest_reg, val);
            }
            2 => {
                let val = self.ir.load_global_u16(addr, coherent);
                self.set_x(dest_reg, val);
            }
            3 => {
                let val = self.ir.load_global_s16(addr, coherent);
                self.set_x(dest_reg, val);
            }
            4 => {
                let val = self.ir.load_global_32(addr, coherent);
                self.set_x(dest_reg, val);
            }
            5 => {
                if !dest_reg.is_aligned(2) {
                    throw_not_implemented("Unaligned data registers");
                }
                let vector = self.ir.load_global_64(addr, coherent);
                for i in 0..2 {
                    let elem = self.ir.composite_extract(vector, i);
                    self.set_x(dest_reg.offset(i as i32), elem);
                }
            }
            6 | 7 => {
                if !dest_reg.is_aligned(4) {
                    throw_not_implemented("Unaligned data registers");
                }
                let vector = self.ir.load_global_128(addr, coherent);
                for i in 0..4 {
                    let elem = self.ir.composite_extract(vector, i);
                    self.set_x(dest_reg.offset(i as i32), elem);
                }
            }
            other => throw_not_implemented(format!("Invalid LDG size {other}")),
        }
    }

    pub fn STG(&mut self, insn: u64) {
        let data_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let size = bits(insn, 48, 3);

        let addr = address(self, insn);
        match size {
            0 => {
                let val = self.x(data_reg);
                self.ir.write_global_u8(addr, val);
            }
            1 => {
                let val = self.x(data_reg);
                self.ir.write_global_s8(addr, val);
            }
            2 => {
                let val = self.x(data_reg);
                self.ir.write_global_u16(addr, val);
            }
            3 => {
                let val = self.x(data_reg);
                self.ir.write_global_s16(addr, val);
            }
            4 => {
                let val = self.x(data_reg);
                self.ir.write_global_32(addr, val);
            }
            5 => {
                if !data_reg.is_aligned(2) {
                    throw_not_implemented("Unaligned data registers");
                }
                let x0 = self.x(data_reg);
                let x1 = self.x(data_reg.offset(1));
                let vector = self.ir.composite_construct_2(x0, x1);
                self.ir.write_global_64(addr, vector);
            }
            6 => {
                if !data_reg.is_aligned(4) {
                    throw_not_implemented("Unaligned data registers");
                }
                let x0 = self.x(data_reg);
                let x1 = self.x(data_reg.offset(1));
                let x2 = self.x(data_reg.offset(2));
                let x3 = self.x(data_reg.offset(3));
                let vector = self.ir.composite_construct_4(x0, x1, x2, x3);
                self.ir.write_global_128(addr, vector);
            }
            _ => {}
        }
    }
}
