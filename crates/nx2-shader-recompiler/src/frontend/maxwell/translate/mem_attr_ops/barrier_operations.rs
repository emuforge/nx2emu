//! Maxwell memory and execution barrier translators (`MEMBAR`, `DEPBAR`, `BAR`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/barrier_operations.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::Pred;
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum LocalScope {
    Cta,
    Gl,
    Sys,
    Vc,
}

impl LocalScope {
    #[inline]
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::Cta,
            1 => Self::Gl,
            2 => Self::Sys,
            _ => Self::Vc,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BarMode {
    RedPopc,
    Scan,
    RedAnd,
    RedOr,
    Sync,
    Arrive,
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn MEMBAR(&mut self, insn: u64) {
        let scope = LocalScope::from_u64(bits(insn, 8, 2));
        if scope == LocalScope::Cta {
            self.ir.workgroup_memory_barrier();
        } else {
            self.ir.device_memory_barrier();
        }
    }

    pub fn DEPBAR(&mut self, _insn: u64) {
        // DEPBAR is a no-op.
    }

    pub fn BAR(&mut self, insn: u64) {
        let is_a_imm = bit(insn, 43);
        let is_b_imm = bit(insn, 44);
        let imm_a = bits(insn, 8, 8);
        let imm_b = bits(insn, 20, 12);
        let neg_pred = bit(insn, 42);
        let pred = Pred::from_u32(bits(insn, 39, 3) as u32);

        let mode = match insn & 0x0000_009B_0000_0000 {
            0x0000_0002_0000_0000 => BarMode::RedPopc,
            0x0000_0003_0000_0000 => BarMode::Scan,
            0x0000_000A_0000_0000 => BarMode::RedAnd,
            0x0000_0012_0000_0000 => BarMode::RedOr,
            0x0000_0080_0000_0000 => BarMode::Sync,
            0x0000_0081_0000_0000 => BarMode::Arrive,
            _ => throw_not_implemented("Invalid encoding"),
        };
        if mode != BarMode::Sync {
            throw_not_implemented(format!("BAR mode {mode:?}"));
        }
        if !is_a_imm {
            throw_not_implemented("Non-immediate input A");
        }
        if imm_a != 0 {
            throw_not_implemented("Non-zero input A");
        }
        if !is_b_imm {
            throw_not_implemented("Non-immediate input B");
        }
        if imm_b != 0 {
            throw_not_implemented("Non-zero input B");
        }
        if pred != Pred::PT && neg_pred {
            throw_not_implemented("Non-true input predicate");
        }
        self.ir.barrier();
    }
}
