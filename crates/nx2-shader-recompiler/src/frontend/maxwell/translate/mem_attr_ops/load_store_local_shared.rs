//! Maxwell local and shared memory load/store translators (`LDL`, `LDS`, `STL`, `STS`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/load_store_local_shared.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{IREmitter, Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bits, sbits};
use crate::stage::Stage;

fn offset<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64) -> U32 {
    let offset_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let absolute_offset = bits(insn, 20, 24) as u32;
    let relative_offset = sbits(insn, 20, 24) as i32;

    if offset_reg == Reg::RZ {
        v.ir.imm32(absolute_offset)
    } else {
        let base = v.x(offset_reg);
        let imm = v.ir.imm32_i32(relative_offset);
        v.ir.iadd(base, imm)
    }
}

fn word_offset<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
) -> (U32, U32) {
    let mut off = offset(v, insn);
    if v.env.is_native_program() && v.env.shader_stage() == Stage::Compute {
        // Native QMDs allocate both ends of the 24-bit local address space. Rotate the high
        // allocation before the low one so both fit in the host's contiguous private array.
        let high_size = v.env.local_memory_high_size();
        if high_size != 0 {
            const LOCAL_ADDRESS_MASK: u32 = 0x00ff_ffff;
            if off.is_immediate(v.ir.arena) {
                let raw = off.u32(v.ir.arena);
                off = v.ir.imm32(raw.wrapping_add(high_size) & LOCAL_ADDRESS_MASK);
            } else {
                let hs = v.ir.imm32(high_size);
                let added = v.ir.iadd(off, hs);
                let mask = v.ir.imm32(LOCAL_ADDRESS_MASK);
                off = v.ir.bitwise_and(added, mask);
            }
        }
    }
    if off.is_immediate(v.ir.arena) {
        let raw = off.u32(v.ir.arena);
        (v.ir.imm32(raw / 4), off)
    } else {
        let two = v.ir.imm32(2);
        (v.ir.shift_right_arithmetic(off, two), off)
    }
}

fn get_size(insn: u64) -> (i32, bool) {
    match bits(insn, 48, 3) {
        0 => (8, false),
        1 => (8, true),
        2 => (16, false),
        3 => (16, true),
        4 => (32, false),
        5 => (64, false),
        6 => (128, false),
        other => throw_not_implemented(format!("Invalid size {other}")),
    }
}

#[inline]
const fn reg_of(insn: u64) -> Reg {
    Reg::from_u32(bits(insn, 0, 8) as u32)
}

fn byte_offset(ir: &mut IREmitter<'_>, off: U32) -> U32 {
    let c3 = ir.imm32(3);
    let shifted = ir.shift_left_logical(off, c3);
    let c24 = ir.imm32(24);
    ir.bitwise_and(shifted, c24)
}

fn short_offset(ir: &mut IREmitter<'_>, off: U32) -> U32 {
    let c3 = ir.imm32(3);
    let shifted = ir.shift_left_logical(off, c3);
    let c16 = ir.imm32(16);
    ir.bitwise_and(shifted, c16)
}

fn load_local<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    word_off: U32,
    off: U32,
) -> U32 {
    let local_memory_size = v.ir.imm32(v.env.local_memory_size());
    let in_bounds = v.ir.iless_than(off, local_memory_size, false);
    let loaded = v.ir.load_local(word_off);
    let zero = v.ir.imm32(0);
    v.ir.select(in_bounds, loaded, zero)
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn LDL(&mut self, insn: u64) {
        let (word_off, off) = word_offset(self, insn);
        let word = load_local(self, word_off, off);
        let dest = reg_of(insn);
        let (bit_size, is_signed) = get_size(insn);
        match bit_size {
            8 => {
                let bit = byte_offset(&mut self.ir, off);
                let c8 = self.ir.imm32(8);
                let extracted = self.ir.bit_field_extract(word, bit, c8, is_signed);
                self.set_x(dest, extracted);
            }
            16 => {
                let bit = short_offset(&mut self.ir, off);
                let c16 = self.ir.imm32(16);
                let extracted = self.ir.bit_field_extract(word, bit, c16, is_signed);
                self.set_x(dest, extracted);
            }
            32 | 64 | 128 => {
                let num_words = (bit_size / 32) as usize;
                if !dest.is_aligned(num_words) {
                    throw_not_implemented(format!("Unaligned destination register {dest}"));
                }
                self.set_x(dest, word);
                for i in 1..(bit_size / 32) {
                    let ci = self.ir.imm32(i as u32);
                    let sub_word_offset = self.ir.iadd(word_off, ci);
                    let ci4 = self.ir.imm32((i * 4) as u32);
                    let sub_offset = self.ir.iadd(off, ci4);
                    let loaded = load_local(self, sub_word_offset, sub_offset);
                    self.set_x(dest.offset(i), loaded);
                }
            }
            _ => unreachable!(),
        }
    }

    pub fn LDS(&mut self, insn: u64) {
        let off = offset(self, insn);
        let dest = reg_of(insn);
        let (bit_size, is_signed) = get_size(insn);
        let value = self.ir.load_shared(bit_size, is_signed, off);
        match bit_size {
            8 | 16 | 32 => self.set_x(dest, value),
            64 | 128 => {
                let num_words = (bit_size / 32) as usize;
                if !dest.is_aligned(num_words) {
                    throw_not_implemented(format!("Unaligned destination register {dest}"));
                }
                for element in 0..num_words {
                    let elem = self.ir.composite_extract(value, element);
                    self.set_x(dest.offset(element as i32), elem);
                }
            }
            _ => unreachable!(),
        }
    }

    pub fn STL(&mut self, insn: u64) {
        let (word_off, off) = word_offset(self, insn);
        if off.is_immediate(self.ir.arena) && off.u32(self.ir.arena) >= self.env.local_memory_size()
        {
            return;
        }
        let reg = reg_of(insn);
        let src = self.x(reg);
        let (bit_size, _) = get_size(insn);
        match bit_size {
            8 => {
                let bit = byte_offset(&mut self.ir, off);
                let loaded = self.ir.load_local(word_off);
                let c8 = self.ir.imm32(8);
                let value = self.ir.bit_field_insert(loaded, src, bit, c8);
                self.ir.write_local(word_off, value);
            }
            16 => {
                let bit = short_offset(&mut self.ir, off);
                let loaded = self.ir.load_local(word_off);
                let c16 = self.ir.imm32(16);
                let value = self.ir.bit_field_insert(loaded, src, bit, c16);
                self.ir.write_local(word_off, value);
            }
            32 | 64 | 128 => {
                let num_words = (bit_size / 32) as usize;
                if !reg.is_aligned(num_words) {
                    throw_not_implemented("Unaligned source register");
                }
                self.ir.write_local(word_off, src);
                for i in 1..(bit_size / 32) {
                    let ci = self.ir.imm32(i as u32);
                    let sub_off = self.ir.iadd(word_off, ci);
                    let val = self.x(reg.offset(i));
                    self.ir.write_local(sub_off, val);
                }
            }
            _ => unreachable!(),
        }
    }

    pub fn STS(&mut self, insn: u64) {
        let off = offset(self, insn);
        let reg = reg_of(insn);
        let (bit_size, _) = get_size(insn);
        match bit_size {
            8 | 16 | 32 => {
                let val = self.x(reg);
                self.ir.write_shared(bit_size, off, val);
            }
            64 => {
                if !reg.is_aligned(2) {
                    throw_not_implemented(format!("Unaligned source register {reg}"));
                }
                let x0 = self.x(reg);
                let x1 = self.x(reg.offset(1));
                let vec = self.ir.composite_construct_2(x0, x1);
                self.ir.write_shared(64, off, vec);
            }
            128 => {
                if !reg.is_aligned(2) {
                    throw_not_implemented(format!("Unaligned source register {reg}"));
                }
                let x0 = self.x(reg);
                let x1 = self.x(reg.offset(1));
                let x2 = self.x(reg.offset(2));
                let x3 = self.x(reg.offset(3));
                let vector = self.ir.composite_construct_4(x0, x1, x2, x3);
                self.ir.write_shared(128, off, vector);
            }
            _ => unreachable!(),
        }
    }
}
