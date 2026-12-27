//! Maxwell attribute load, store, and fragment interpolation translators (`ALD`, `AST`, `IPA`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/load_store_attribute.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Attribute, FpControl, Patch, Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};
use crate::program_header::PixelImap;
use crate::stage::Stage;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AttrSize {
    B32,
    B64,
    B96,
    B128,
}

impl AttrSize {
    #[inline]
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::B32,
            1 => Self::B64,
            2 => Self::B96,
            _ => Self::B128,
        }
    }

    #[inline]
    const fn num_elements(self) -> u32 {
        match self {
            Self::B32 => 1,
            Self::B64 => 2,
            Self::B96 => 3,
            Self::B128 => 4,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum InterpolationMode {
    Pass,
    Multiply,
    Constant,
    Sc,
}

impl InterpolationMode {
    #[inline]
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::Pass,
            1 => Self::Multiply,
            2 => Self::Constant,
            _ => Self::Sc,
        }
    }
}

fn handle_indexed<E: Environment + ?Sized, F>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    index_reg: Reg,
    num_elements: u32,
    mut f: F,
) where
    F: FnMut(&mut TranslatorVisitor<'_, '_, E>, u32, U32),
{
    let index_value = v.x(index_reg);
    for element in 0..num_elements {
        let final_offset = if element == 0 {
            index_value
        } else {
            let imm = v.ir.imm32(element * 4);
            v.ir.iadd(index_value, imm)
        };
        f(v, element, final_offset);
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn ALD(&mut self, insn: u64) {
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let index_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
        let offset = bits(insn, 20, 10);
        let patch = bit(insn, 31);
        let vertex_reg = Reg::from_u32(bits(insn, 39, 8) as u32);
        let size = AttrSize::from_u64(bits(insn, 47, 2));

        if !offset.is_multiple_of(4) {
            throw_not_implemented(format!("Unaligned absolute offset {offset}"));
        }
        let vertex = self.x(vertex_reg);
        let num_elements = size.num_elements();
        if index_reg == Reg::RZ {
            for element in 0..num_elements {
                if patch {
                    let p = Patch::from_u32((offset / 4) as u32 + element);
                    let val = self.ir.get_patch(p);
                    self.set_f(dest_reg.offset(element as i32), val);
                } else {
                    let attr = Attribute::from_u32((offset / 4) as u32 + element);
                    let val = self.ir.get_attribute_vertex(attr, vertex);
                    self.set_f(dest_reg.offset(element as i32), val);
                }
            }
            return;
        }
        if patch {
            throw_not_implemented("Indirect patch read");
        }
        handle_indexed(self, index_reg, num_elements, |v, element, final_offset| {
            let val = v.ir.get_attribute_indexed_vertex(final_offset, vertex);
            v.set_f(dest_reg.offset(element as i32), val);
        });
    }

    pub fn AST(&mut self, insn: u64) {
        let src_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let index_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
        let offset = bits(insn, 20, 10);
        let patch = bit(insn, 31);
        let vertex_reg = Reg::from_u32(bits(insn, 39, 8) as u32);
        let size = AttrSize::from_u64(bits(insn, 47, 2));

        if index_reg != Reg::RZ && self.env.shader_stage() == Stage::TessellationControl {
            throw_not_implemented("Indexed tessellation control store");
        }
        if !offset.is_multiple_of(4) {
            throw_not_implemented(format!("Unaligned absolute offset {offset}"));
        }
        let vertex = self.x(vertex_reg);
        let num_elements = size.num_elements();
        if index_reg == Reg::RZ {
            for element in 0..num_elements {
                let val = self.f(src_reg.offset(element as i32));
                if patch {
                    let p = Patch::from_u32((offset / 4) as u32 + element);
                    self.ir.set_patch(p, val);
                } else {
                    let attr = Attribute::from_u32((offset / 4) as u32 + element);
                    self.ir.set_attribute(attr, val, vertex);
                }
            }
            return;
        }
        if patch {
            throw_not_implemented("Indexed tessellation patch store");
        }
        handle_indexed(self, index_reg, num_elements, |v, element, final_offset| {
            let val = v.f(src_reg.offset(element as i32));
            v.ir.set_attribute_indexed(final_offset, val, vertex);
        });
    }

    pub fn IPA(&mut self, insn: u64) {
        // IPA reads varyings from a fragment shader; gl_FragCoord maps to Position.
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let index_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
        let multiplier = Reg::from_u32(bits(insn, 20, 8) as u32);
        let attr_raw = bits(insn, 30, 8) as u32;
        let idx = bit(insn, 38);
        let sat = bit(insn, 51);
        let interpolation_mode = InterpolationMode::from_u64(bits(insn, 54, 2));

        let is_indexed = idx && index_reg != Reg::RZ;
        let attr_opt = Attribute::try_from_u32(attr_raw);
        let mut value = if is_indexed {
            let index = self.x(index_reg);
            self.ir.get_attribute_indexed(index)
        } else {
            let attribute = Attribute::from_u32(attr_raw);
            self.ir.get_attribute(attribute)
        };

        if let Some(attribute) = attr_opt {
            let is_legacy = attribute.is_legacy();
            if attribute.is_generic() || is_legacy {
                let is_perspective = if is_legacy {
                    interpolation_mode != InterpolationMode::Sc
                } else {
                    let sph = self.env.sph();
                    let attr_index = attribute.generic_index();
                    let input_map = sph.ps_generic_input_map(attr_index);
                    let mut effective_imap = PixelImap::Unused;
                    for component in input_map {
                        if component != PixelImap::Unused {
                            effective_imap = component;
                            break;
                        }
                    }
                    matches!(effective_imap, PixelImap::Perspective | PixelImap::Unused)
                };
                if is_perspective {
                    let position_w = self.ir.get_attribute(Attribute::PositionW);
                    value = self.ir.fp_mul(value, position_w, FpControl::default());
                }
            }
        }
        if interpolation_mode == InterpolationMode::Multiply {
            let mult = self.f(multiplier);
            value = self.ir.fp_mul(value, mult, FpControl::default());
        }

        if sat {
            if attr_opt == Some(Attribute::FrontFace) {
                throw_not_implemented("IPA.SAT on FrontFace");
            }
            value = self.ir.fp_saturate(value);
        }

        self.set_f(dest_reg, value);
    }
}
