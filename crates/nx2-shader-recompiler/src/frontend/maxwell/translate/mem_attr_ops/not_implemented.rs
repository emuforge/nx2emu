//! Maxwell unimplemented, stubbed, and no-op instruction translators.
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/not_implemented.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::maxwell::opcodes::Opcode;
use crate::frontend::maxwell::translate::TranslatorVisitor;

#[inline]
fn unimplemented_opcode(opcode: Opcode) -> ! {
    throw_not_implemented(format!("Instruction {opcode}"))
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn B2R(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::B2R);
    }

    pub fn BPT(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::BPT);
    }

    pub fn BRA(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::BRA);
    }

    pub fn BRK(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::BRK);
    }

    pub fn CAL(&mut self, _insn: u64) {
        // CAL is a no-op.
    }

    pub fn CCTL(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::CCTL);
    }

    pub fn CCTLL(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::CCTLL);
    }

    pub fn CCTLT(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::CCTLT);
    }

    pub fn CONT(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::CONT);
    }

    pub fn CS2R(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::CS2R);
    }

    pub fn FCHK_reg(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::FCHK_reg);
    }

    pub fn FCHK_cbuf(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::FCHK_cbuf);
    }

    pub fn FCHK_imm(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::FCHK_imm);
    }

    pub fn GETCRSPTR(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::GETCRSPTR);
    }

    pub fn GETLMEMBASE(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::GETLMEMBASE);
    }

    pub fn IDE(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IDE);
    }

    pub fn IDP_reg(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IDP_reg);
    }

    pub fn IDP_imm(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IDP_imm);
    }

    pub fn IMAD_reg(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IMAD_reg);
    }

    pub fn IMAD_rc(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IMAD_rc);
    }

    pub fn IMAD_cr(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IMAD_cr);
    }

    pub fn IMAD_imm(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IMAD_imm);
    }

    pub fn IMAD32I(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IMAD32I);
    }

    pub fn IMADSP_reg(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IMADSP_reg);
    }

    pub fn IMADSP_rc(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IMADSP_rc);
    }

    pub fn IMADSP_cr(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IMADSP_cr);
    }

    pub fn IMADSP_imm(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IMADSP_imm);
    }

    pub fn IMUL_reg(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IMUL_reg);
    }

    pub fn IMUL_cbuf(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IMUL_cbuf);
    }

    pub fn IMUL_imm(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IMUL_imm);
    }

    pub fn IMUL32I(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::IMUL32I);
    }

    pub fn JCAL(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::JCAL);
    }

    pub fn JMP(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::JMP);
    }

    pub fn KIL(&mut self, _insn: u64) {
        // KIL is a no-op.
    }

    pub fn LD(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::LD);
    }

    pub fn LEPC(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::LEPC);
    }

    pub fn LONGJMP(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::LONGJMP);
    }

    pub fn NOP(&mut self, _insn: u64) {
        // NOP is a no-op.
    }

    pub fn PBK(&mut self, _insn: u64) {
        // PBK is a no-op.
    }

    pub fn PCNT(&mut self, _insn: u64) {
        // PCNT is a no-op.
    }

    pub fn PEXIT(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::PEXIT);
    }

    pub fn PLONGJMP(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::PLONGJMP);
    }

    pub fn PRET(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::PRET);
    }

    pub fn R2B(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::R2B);
    }

    pub fn RAM(&mut self, _insn: u64) {
        // Stubbed RAM instruction.
    }

    pub fn RET(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::RET);
    }

    pub fn RTT(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::RTT);
    }

    pub fn SAM(&mut self, _insn: u64) {
        // Stubbed SAM instruction.
    }

    pub fn SETCRSPTR(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::SETCRSPTR);
    }

    pub fn SETLMEMBASE(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::SETLMEMBASE);
    }

    pub fn SSY(&mut self, _insn: u64) {
        // SSY is a no-op.
    }

    pub fn ST(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::ST);
    }

    pub fn STP(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::STP);
    }

    pub fn SUATOM_cas(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::SUATOM_cas);
    }

    pub fn SYNC(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::SYNC);
    }

    pub fn TXA(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::TXA);
    }

    pub fn VABSDIFF(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::VABSDIFF);
    }

    pub fn VABSDIFF4(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::VABSDIFF4);
    }

    pub fn VADD(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::VADD);
    }

    pub fn VSET(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::VSET);
    }

    pub fn VSHL(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::VSHL);
    }

    pub fn VSHR(&mut self, _insn: u64) {
        unimplemented_opcode(Opcode::VSHR);
    }
}
