//! Bounded uniform-prologue evaluator for verifying that native compute traps are unreachable.

use std::fmt;

use super::instruction::Instruction;

/// Error returned when a native compute shader trap is reachable or its uniform guard is unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TrapGuardError;

impl fmt::Display for TrapGuardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Native compute trap is reachable or its uniform guard is unknown")
    }
}

impl std::error::Error for TrapGuardError {}

/// Evaluates only a bounded, uniform prologue to prove that no trap instruction is reachable.
///
/// Unknown constant-buffer inputs, unsupported prologue instructions, or reachable traps cause
/// this function to return `false` and reject the dispatch.
pub fn verify_trap_guards<F>(prefix: &[Instruction], mut read: F) -> bool
where
    F: FnMut(u32, u32) -> Option<u32>,
{
    if prefix.is_empty() {
        return true;
    }
    if prefix.len() > 256 {
        return false;
    }
    let mut regs: [Option<u32>; 256] = [None; 256];
    let mut predicates: [Option<bool>; 8] = [None; 8];
    regs[255] = Some(0);
    predicates[7] = Some(true);

    let eval_pred = |predicates: &[Option<bool>; 8], code: u32| -> Option<bool> {
        let value = predicates[(code & 7) as usize]?;
        Some(value != ((code & 8) != 0))
    };

    let mut pc: usize = 0;
    let mut steps: u32 = 0;
    while pc < prefix.len() {
        if steps >= 256 {
            return false;
        }
        let insn = &prefix[pc];
        let op = insn.bits(0, 12);
        let dest = insn.bits(16, 8) as usize;
        let Some(execute) = eval_pred(&predicates, insn.bits(12, 4)) else {
            return false;
        };
        if !execute {
            pc += 1;
            steps += 1;
            continue;
        }
        // Bit 63 negates a 0x624 constant buffer addend; other forms keep rejecting it.
        let negated_cbuf = op == 0x624 && insn.bits(63, 1) != 0;
        let read_cbuf = |read: &mut F| -> Option<u32> {
            if insn.bits(59, 4) != 0
                || (insn.bits(63, 1) != 0 && !negated_cbuf)
                || !insn.bits(38, 16).is_multiple_of(4)
            {
                return None;
            }
            read(insn.bits(54, 5), insn.bits(38, 16))
        };
        let read_operand = |which: u32, read: &mut F| -> Option<u32> {
            if which == 0 {
                return regs[insn.bits(24, 8) as usize];
            }
            let form = insn.bits(9, 3);
            if form == 1 {
                return regs[insn.bits(32, 8) as usize];
            }
            if form == 4 {
                return Some(insn.words[1]);
            }
            if form == 5 {
                return read_cbuf(read);
            }
            None
        };

        if op == 0x95c {
            return false;
        }
        if op == 0x947 {
            if (insn.words[0] & 0xffff_0000) != 0
                || insn.words[2] != 0x0380_0000
                || !insn.words[1].is_multiple_of(16)
            {
                return false;
            }
            let target = (pc as i64) + 1 + i64::from((insn.words[1] as i32) / 16);
            if target <= pc as i64 {
                return false;
            }
            if target >= prefix.len() as i64 {
                return true;
            }
            pc = target as usize;
            steps += 1;
            continue;
        }
        if op == 0x388 {
            // STS does not write registers used by the uniform guard.
            if insn.words[2] != 0 {
                return false;
            }
            pc += 1;
            steps += 1;
            continue;
        }

        let value: Option<u32> = if op == 0x624 || op == 0x424 || op == 0x224 {
            if insn.bits(24, 8) != 255 || insn.bits(64, 8) != 255 || insn.words[2] != 0x078e_00ff {
                return false;
            }
            if op == 0x624 {
                read_cbuf(&mut read).map(|v| if negated_cbuf { 0u32.wrapping_sub(v) } else { v })
            } else if op == 0x424 {
                Some(insn.words[1])
            } else {
                regs[insn.bits(32, 8) as usize]
            }
        } else if op == 0x207 || op == 0x807 {
            if (insn.words[2] & !0x0780_0000u32) != 0 {
                return false;
            }
            let Some(select) = eval_pred(&predicates, insn.bits(87, 4)) else {
                return false;
            };
            if select { read_operand(0, &mut read) } else { read_operand(1, &mut read) }
        } else if op == 0x212 || op == 0x812 || op == 0xa12 {
            if (insn.words[2] & !0xffffu32) != 0x078e_0000
                || (op != 0x812 && insn.bits(62, 2) != 0)
                || (op == 0x212 && (insn.words[1] & !0xffu32) != 0)
            {
                return false;
            }
            let (Some(a), Some(b), Some(c)) = (
                read_operand(0, &mut read),
                read_operand(1, &mut read),
                regs[insn.bits(64, 8) as usize],
            ) else {
                return false;
            };
            let mut result = 0u32;
            let lut = insn.bits(72, 8);
            for bit in 0..32u32 {
                let index = (((a >> bit) & 1) << 2) | (((b >> bit) & 1) << 1) | ((c >> bit) & 1);
                result |= ((lut >> index) & 1) << bit;
            }
            Some(result)
        } else if op == 0x210 || op == 0x810 || op == 0xa10 {
            if insn.words[2] != 0x07ff_e0ff || (op != 0x810 && insn.bits(62, 2) != 0) {
                return false;
            }
            let (Some(a), Some(b)) = (read_operand(0, &mut read), read_operand(1, &mut read))
            else {
                return false;
            };
            Some(a.wrapping_add(b))
        } else if op == 0x20c || op == 0x80c || op == 0xa0c {
            if (insn.words[2] & !0x078e_7e00u32) != 0x0070_0070
                || insn.bits(74, 2) > 2
                || (op != 0x80c && insn.bits(62, 2) != 0)
                || (op == 0x20c && (insn.words[1] & !0xffu32) != 0)
            {
                return false;
            }
            let (Some(a), Some(b), Some(condition)) = (
                read_operand(0, &mut read),
                read_operand(1, &mut read),
                eval_pred(&predicates, insn.bits(87, 4)),
            ) else {
                return false;
            };
            let signed_compare = insn.bits(73, 1) != 0;
            let less = if signed_compare { (a as i32) < (b as i32) } else { a < b };
            let equal = a == b;
            let comparisons =
                [false, less, equal, less || equal, !less && !equal, !equal, !less, true];
            let comparison = comparisons[insn.bits(76, 3) as usize];
            let combine = insn.bits(74, 2);
            let target = insn.bits(81, 3) as usize;
            if target != 7 {
                predicates[target] = Some(match combine {
                    0 => comparison && condition,
                    1 => comparison || condition,
                    _ => comparison != condition,
                });
            }
            pc += 1;
            steps += 1;
            continue;
        } else {
            return false;
        };

        let Some(val) = value else {
            return false;
        };
        if dest != 255 {
            regs[dest] = Some(val);
        }
        pc += 1;
        steps += 1;
    }
    true
}
