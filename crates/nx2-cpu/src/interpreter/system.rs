//! System registers that a program can use.

use nx2_types::COUNTER_HZ;

use super::{Interpreter, bits};
use crate::{Exit, ThreadContext};

/// Rounding, flush to zero, default NaN and the half precision format. Traps are not in this processor.
const FPCR_BITS: u32 = 0x07c8_0000;
/// Saturation and the floating-point exceptions.
const FPSR_BITS: u32 = 0x0800_009f;
/// Instruction and data cache lines of 64 bytes, as the base gives it.
const CTR: u64 = 0x8444_c004;
/// `DC ZVA` clears 64 bytes.
const DCZID: u64 = 4;

/// The number of a register, from the fields of its name: S3_op1_Cn_Cm_op2.
const fn register(op1: u32, n: u32, m: u32, op2: u32) -> u32 {
    1 << 14 | op1 << 11 | n << 7 | m << 3 | op2
}

const CTR_EL0: u32 = register(3, 0, 0, 1);
const DCZID_EL0: u32 = register(3, 0, 0, 7);
const NZCV: u32 = register(3, 4, 2, 0);
const FPCR: u32 = register(3, 4, 4, 0);
const FPSR: u32 = register(3, 4, 4, 1);
const TPIDR_EL0: u32 = register(3, 13, 0, 2);
const TPIDRRO_EL0: u32 = register(3, 13, 0, 3);
const CNTFRQ_EL0: u32 = register(3, 14, 0, 0);
const CNTPCT_EL0: u32 = register(3, 14, 0, 1);
const CNTVCT_EL0: u32 = register(3, 14, 0, 2);

impl Interpreter {
    pub(super) fn mrs(&self, t: &mut ThreadContext, word: u32) -> Result<(), Exit> {
        let value = match bits(word, 5, 15) {
            CTR_EL0 => CTR,
            DCZID_EL0 => DCZID,
            NZCV => t.nzcv.into(),
            FPCR => t.fpcr.into(),
            FPSR => t.fpsr.into(),
            TPIDR_EL0 => t.tpidr_el0,
            TPIDRRO_EL0 => t.tpidrro_el0,
            CNTFRQ_EL0 => COUNTER_HZ,
            CNTPCT_EL0 | CNTVCT_EL0 => self.clock.ticks(),
            _ => return Err(Exit::Undefined(word)),
        };
        t.set_x(bits(word, 0, 5), value);
        Ok(())
    }

    pub(super) fn msr(t: &mut ThreadContext, word: u32) -> Result<(), Exit> {
        let value = t.x(bits(word, 0, 5));
        match bits(word, 5, 15) {
            NZCV => t.nzcv = value as u32 & 0xf000_0000,
            FPCR => t.fpcr = value as u32 & FPCR_BITS,
            FPSR => t.fpsr = value as u32 & FPSR_BITS,
            TPIDR_EL0 => t.tpidr_el0 = value,
            _ => return Err(Exit::Undefined(word)),
        }
        Ok(())
    }
}
