//! Maxwell and Switch 2 internal stage buffer entry translators (`ISBERD`, `ISBE_nx2`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/internal_stage_buffer_entry_read.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Attribute, IREmitter, Patch, Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};
use crate::stage::Stage;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum IsberdMode {
    Default,
    Patch,
    Prim,
    Attr,
}

impl IsberdMode {
    #[inline]
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::Default,
            1 => Self::Patch,
            2 => Self::Prim,
            _ => Self::Attr,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum IsberdSize {
    U8,
    U16,
    U32,
    F32,
    Unknown(u64),
}

impl IsberdSize {
    #[inline]
    const fn from_u64(raw: u64) -> Self {
        match raw {
            0 => Self::U8,
            1 => Self::U16,
            2 => Self::U32,
            3 => Self::F32,
            other => Self::Unknown(other),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum IsberdShift {
    Default,
    U16,
    B32,
    Unknown(u64),
}

impl IsberdShift {
    #[inline]
    const fn from_u64(raw: u64) -> Self {
        match raw {
            0 => Self::Default,
            1 => Self::U16,
            2 => Self::B32,
            other => Self::Unknown(other),
        }
    }
}

fn scale_index(ir: &mut IREmitter<'_>, index: U32, shift: IsberdShift) -> U32 {
    match shift {
        IsberdShift::Default => index,
        IsberdShift::U16 => {
            let one = ir.imm32(1);
            ir.shift_left_logical(index, one)
        }
        IsberdShift::B32 => {
            let two = ir.imm32(2);
            ir.shift_left_logical(index, two)
        }
        IsberdShift::Unknown(raw) => throw_not_implemented(format!("ISBERD index shift {raw}")),
    }
}

fn skew_bytes(ir: &mut IREmitter<'_>, size_read: IsberdSize) -> U32 {
    let lane = ir.lane_id();
    match size_read {
        IsberdSize::U8 => lane,
        IsberdSize::U16 => {
            let one = ir.imm32(1);
            ir.shift_left_logical(lane, one)
        }
        IsberdSize::U32 | IsberdSize::F32 => {
            let two = ir.imm32(2);
            ir.shift_left_logical(lane, two)
        }
        IsberdSize::Unknown(raw) => throw_not_implemented(format!("ISBERD size {raw}")),
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn ISBERD(&mut self, insn: u64) {
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let src_reg_num = bits(insn, 8, 8) as u32;
        let src_reg = Reg::from_u32(src_reg_num);
        let imm = bits(insn, 24, 8) as u32;
        let skew = bit(insn, 31);
        let o = bit(insn, 32);
        let mode = IsberdMode::from_u64(bits(insn, 33, 2));
        let sz = IsberdSize::from_u64(bits(insn, 36, 4));
        let shift = IsberdShift::from_u64(bits(insn, 47, 2));

        let mut index = if src_reg_num == 0xFF {
            self.ir.imm32(imm)
        } else {
            let src_val = self.x(src_reg);
            let scaled_index = scale_index(&mut self.ir, src_val, shift);
            let imm_val = self.ir.imm32(imm);
            self.ir.iadd(scaled_index, imm_val)
        };

        if o {
            if skew {
                let sk = skew_bytes(&mut self.ir, sz);
                index = self.ir.iadd(index, sk);
            }

            let index64 = self.ir.uconvert(64, index);
            let global_loaded = match sz {
                IsberdSize::U8 => self.ir.load_global_u8(index64, false),
                IsberdSize::U16 => self.ir.load_global_u16(index64, false),
                IsberdSize::U32 | IsberdSize::F32 => self.ir.load_global_32(index64, false),
                IsberdSize::Unknown(raw) => throw_not_implemented(format!("ISBERD size {raw}")),
            };
            self.set_x(dest_reg, global_loaded);
            return;
        }

        if mode != IsberdMode::Default {
            if skew {
                let sk = skew_bytes(&mut self.ir, IsberdSize::U32);
                index = self.ir.iadd(index, sk);
            }

            // Patch and primitive modes name a patch or attribute by an immediate index; a register
            // or lane-skewed index is rejected.
            if matches!(mode, IsberdMode::Patch | IsberdMode::Prim)
                && !index.is_immediate(self.ir.arena)
            {
                let kind = if mode == IsberdMode::Patch { "patch" } else { "primitive" };
                throw_not_implemented(format!(
                    "ISBERD {kind} read with a register or skewed index"
                ));
            }
            let float_index = match mode {
                IsberdMode::Patch => {
                    let idx = index.u32(self.ir.arena);
                    self.ir.get_patch(Patch::from_u32(idx))
                }
                IsberdMode::Prim => {
                    let idx = index.u32(self.ir.arena);
                    self.ir.get_attribute(Attribute::from_u32(idx))
                }
                IsberdMode::Attr => self.ir.get_attribute_indexed(index),
                IsberdMode::Default => unreachable!(),
            };
            let bits_val = self.ir.bit_cast_u32_f32(float_index);
            self.set_x(dest_reg, bits_val);
            return;
        }

        if skew {
            let src_val = self.x(src_reg);
            let lane = self.ir.lane_id();
            let skewed = self.ir.iadd(src_val, lane);
            self.set_x(dest_reg, skewed);
            return;
        }

        // Fallback copy.
        let src_val = self.x(src_reg);
        self.set_x(dest_reg, src_val);
    }

    /// Pseudo-instruction for Switch 2 task and mesh stage buffer reads and writes.
    pub fn ISBE_nx2(&mut self, insn: u64) {
        let reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let address_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
        let offset = bits(insn, 20, 24) as u32;
        let is_32 = bit(insn, 44);
        let attribute = bit(insn, 45);
        let output = bit(insn, 47);
        let write = bit(insn, 48);

        let stage = self.env.shader_stage();
        if stage != Stage::Task && stage != Stage::Mesh {
            throw_not_implemented("Stage buffer access outside task and mesh programs");
        }
        let base = self.x(address_reg);
        let imm = self.ir.imm32(offset);
        let address = self.ir.iadd(base, imm);
        if !write {
            let value =
                if output { self.ir.isbe_read_output(address) } else { self.ir.isbe_read(address) };
            self.set_x(reg, value);
            return;
        }
        let value = self.x(reg);
        if attribute {
            if !is_32 {
                throw_not_implemented("U8 stage buffer attribute write");
            }
            self.ir.isbe_write_attribute(address, value);
        } else if is_32 {
            self.ir.isbe_write_map_u32(address, value);
        } else {
            self.ir.isbe_write_map_u8(address, value);
        }
    }
}
