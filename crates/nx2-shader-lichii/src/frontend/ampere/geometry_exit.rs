//! Analysis and validation of native Ampere geometry-stage exit handler envelopes.

use super::instruction::Instruction;

/// Number of leading setup instructions installed at the start of a geometry exit envelope.
pub const GEOMETRY_EXIT_SETUP_INSTRUCTIONS: u32 = 5;

/// Recorded body exit inside a validated geometry exit envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeometryExit {
    /// Byte offset of the `EXIT` instruction within the native program.
    pub offset: u32,
    /// Four-bit native predicate field guarding the `EXIT` instruction.
    pub predicate: u32,
}

/// Result of analyzing a native geometry shader's exit-handler envelope.
#[derive(Debug, Clone, Default)]
pub struct GeometryExitEnvelope {
    /// Body `EXIT` instructions that redirect to the finalization handler.
    pub exits: Vec<GeometryExit>,
    /// Byte offset of the exit handler within the native program.
    pub handler: u32,
    /// Whether the body contains validated `RET.REL.NODEC` instructions.
    pub has_returns: bool,
    /// Byte offset of the failing instruction when `error` is non-empty.
    pub error_offset: u32,
    /// Empty on success, or a static diagnostic describing the validation failure.
    pub error: &'static str,
}

impl GeometryExitEnvelope {
    /// Returns `true` if analysis succeeded without error.
    #[inline]
    pub fn is_ok(&self) -> bool {
        self.error.is_empty()
    }
}

/// Validates a native geometry shader's exit-handler installation, body control flow, and
/// setup-register liveness.
pub fn analyze_geometry_exit(code: &[Instruction]) -> GeometryExitEnvelope {
    const MODE_MASK: u32 = 0xc000_01ff;
    const SETUP: usize = GEOMETRY_EXIT_SETUP_INSTRUCTIONS as usize;
    let mut result = GeometryExitEnvelope::default();

    let fail = |index: usize, reason: &'static str| -> GeometryExitEnvelope {
        GeometryExitEnvelope {
            exits: Vec::new(),
            handler: 0,
            has_returns: false,
            error_offset: (index * 16) as u32,
            error: reason,
        }
    };
    let bits = |index: usize, offset: u32, count: u32| -> u32 { code[index].bits(offset, count) };
    let is_exact = |index: usize, word0: u32, word1: u32, word2: u32| -> bool {
        let words = &code[index].words;
        words[0] == word0 && words[1] == word1 && words[2] == word2 && (words[3] & MODE_MASK) == 0
    };
    let is_exit = |index: usize| -> bool {
        let words = &code[index].words;
        (words[0] & !0xf000u32) == 0x94d
            && words[1] == 0
            && words[2] == 0x0380_0000
            && (words[3] & MODE_MASK) == 0
            && bits(index, 12, 4) != 15
    };
    let is_return = |index: usize| -> bool {
        let words = &code[index].words;
        let raw = u64::from(words[1]) | (u64::from(words[2] & 0x3ffff) << 32);
        let relative = ((raw << 14) as i64) >> 14;
        (words[0] & 0x00ff_ffff) == 0x0000_7950
            && bits(index, 24, 8) < 249
            && (words[2] & !0x3ffffu32) == 0x03c0_0000
            && (words[3] & MODE_MASK) == 0
            && ((index + 1) as i64) * 16 + relative == 0
    };

    let count = code.len();
    if count < SETUP + 4 {
        return fail(count, "native exit envelope truncated");
    }
    let target = code[1].words[1];
    if !is_exact(0, 0x734e, 0, 0)
        || !is_exact(1, 0x37802, target, 0xf00)
        || !is_exact(2, 0x7210, 3, 0x07f1_e0ff)
        || !(is_exact(3, 0x0101_7210, 0xff, 0x007f_e4ff)
            || is_exact(3, 0xff01_7224, 0xff, 0x000e_0401))
        || !is_exact(4, 0x7357, 0, 0)
    {
        return fail(0, "native exit handler installation");
    }
    let handler = (target / 16) as usize;
    if !target.is_multiple_of(16) || handler <= SETUP + 1 || handler + 3 != count {
        return fail(1, "native exit handler location");
    }
    if !is_exact(handler, 0x00ff_7324, 0xff, 0)
        || !is_exact(handler + 1, 0x7957, 0, 0)
        || !is_exact(handler + 2, 0x794d, 0, 0x0380_0000)
    {
        return fail(handler, "native exit handler body");
    }
    if !(is_exit(handler - 1) && bits(handler - 1, 12, 4) == 7) && !is_return(handler - 1) {
        return fail(handler - 1, "native exit handler reached by fallthrough");
    }

    #[allow(clippy::needless_range_loop)]
    for index in SETUP..handler {
        let opcode = bits(index, 0, 12);
        let family = opcode & 0x1ff;
        if family == 0x14e || (0x154..=0x157).contains(&family) {
            return fail(index, "native exit handler state access in body");
        }
        if opcode == 0x94d {
            if !is_exit(index) {
                return fail(index, "native body EXIT mode");
            }
            result
                .exits
                .push(GeometryExit { offset: (index * 16) as u32, predicate: bits(index, 12, 4) });
            continue;
        }
        if is_return(index) {
            result.has_returns = true;
            continue;
        }
        if !(0x140..0x160).contains(&family)
            || opcode == 0x941
            || opcode == 0x942
            || opcode == 0x948
        {
            continue;
        }
        let words = &code[index].words;
        let noinc_call = opcode == 0x944 && (words[2] & 0x40_0000) != 0;
        if opcode != 0x945 && opcode != 0x947 && !noinc_call {
            return fail(index, "native control flow in exit envelope body");
        }
        if opcode == 0x947 && bits(index, 32, 2) == 2 {
            continue;
        }
        let raw = u64::from(words[1] & if opcode == 0x947 { !3u32 } else { !0u32 })
            | (u64::from(words[2] & 0x3ffff) << 32);
        let relative =
            if opcode == 0x945 { i64::from(words[1] as i32) } else { ((raw << 14) as i64) >> 14 };
        let destination = (index as i64) * 16 + 16 + relative;
        if destination % 16 != 0
            || destination < (SETUP * 16) as i64
            || destination >= (handler * 16) as i64
        {
            return fail(index, "native branch leaves exit envelope body");
        }
    }

    let mut live_registers: u32 = 0b1011;
    let mut live_predicates: u32 = 0b1;
    let mut index = SETUP;
    while live_registers != 0 || live_predicates != 0 {
        let opcode = bits(index, 0, 12);
        let family = opcode & 0x1ff;
        let form = (opcode >> 9) & 7;
        let guard = bits(index, 12, 4);
        let mut reads: u32 = 0;
        let mut read_predicates: u32 = 0;
        let mut writes: u32 = 0;
        let mut write_predicates: u32 = 0;

        let read_register = |reg: u32, reads: &mut u32| {
            if reg < 32 {
                *reads |= 1u32 << reg;
            }
        };
        let write_register = |reg: u32, writes: &mut u32| {
            if reg < 32 {
                *writes |= 1u32 << reg;
            }
        };
        let read_predicate = |pred: u32, read_predicates: &mut u32| {
            if pred < 7 {
                *read_predicates |= 1u32 << pred;
            }
        };
        let write_predicate = |pred: u32, write_predicates: &mut u32| {
            if pred < 7 {
                *write_predicates |= 1u32 << pred;
            }
        };
        let read_sources = |has_c: bool, reads: &mut u32| {
            read_register(bits(index, 24, 8), reads);
            if form == 1 {
                read_register(bits(index, 32, 8), reads);
            }
            if form == 2 || form == 3 || form == 7 {
                read_register(bits(index, 64, 8), reads);
            }
            if has_c && (form == 1 || form == 4 || form == 5 || form == 6) {
                read_register(bits(index, 64, 8), reads);
            }
        };

        read_predicate(guard & 7, &mut read_predicates);
        if is_exit(index) {
            if guard != 7 {
                return fail(index, "native instruction before exit setup state is dead");
            }
            // The handler finalizes the output through R0; the rest of the setup state may stay
            // live when the body ends without reading it.
            if (live_registers & 1) != 0 || (read_predicates & live_predicates) != 0 {
                return fail(index, "native exit handler reads exit setup state");
            }
            break;
        }
        if opcode == 0x919 || opcode == 0x920 || opcode == 0x923 {
            if opcode != 0x919 {
                read_register(bits(index, 24, 8), &mut reads);
            }
            write_register(bits(index, 16, 8), &mut writes);
        } else if opcode == 0x805 || opcode == 0xab9 || opcode == 0x945 {
            // No GPR or predicate operands read or written in the tracked setup range.
        } else if (family == 0x020 || family == 0x021 || family == 0x023) && form != 0 {
            // FMUL, FADD, FFMA.
            read_sources(family == 0x023, &mut reads);
            write_register(bits(index, 16, 8), &mut writes);
        } else if family == 0x00b && form != 0 {
            // FSETP, as ISETP below.
            read_sources(false, &mut reads);
            read_predicate(bits(index, 87, 3), &mut read_predicates);
            write_predicate(bits(index, 81, 3), &mut write_predicates);
            write_predicate(bits(index, 84, 3), &mut write_predicates);
        } else if opcode == 0x381 || opcode == 0x981 {
            let address = bits(index, 24, 8);
            let size = bits(index, 73, 3);
            if opcode == 0x381 {
                read_predicate(7 - bits(index, 64, 3), &mut read_predicates);
            }
            if address != 255 {
                read_register(address, &mut reads);
                read_register(address + 1, &mut reads);
            }
            let results = if size < 5 {
                1
            } else if size == 5 {
                2
            } else if size == 6 {
                4
            } else {
                0
            };
            for i in 0..results {
                write_register(bits(index, 16, 8) + i, &mut writes);
            }
        } else if family == 0x002 && (form == 1 || form == 4 || form == 5 || form == 6) {
            if form == 1 {
                read_register(bits(index, 32, 8), &mut reads);
            }
            write_register(bits(index, 16, 8), &mut writes);
        } else if (family == 0x024 || family == 0x016) && form != 0 {
            read_sources(true, &mut reads);
            if family == 0x024 && bits(index, 74, 1) != 0 {
                read_predicate(bits(index, 87, 3), &mut read_predicates);
            }
            write_register(bits(index, 16, 8), &mut writes);
        } else if family == 0x105 && (form == 1 || form == 5 || form == 6) {
            // F2I: register, constant buffer or uniform source in operand b; a is unused.
            if form == 1 {
                read_register(bits(index, 32, 8), &mut reads);
            }
            write_register(bits(index, 16, 8), &mut writes);
        } else if family == 0x011 && form != 0 {
            // LEA (.X reads the carry predicate), optional carry out.
            read_sources(true, &mut reads);
            if bits(index, 74, 1) != 0 {
                read_predicate(bits(index, 87, 3), &mut read_predicates);
            }
            write_register(bits(index, 16, 8), &mut writes);
            write_predicate(bits(index, 81, 3), &mut write_predicates);
        } else if opcode == 0xb82 {
            // LDC with a register index; a 64-bit load writes a pair.
            if bits(index, 24, 8) != 255 {
                read_register(bits(index, 24, 8), &mut reads);
            }
            write_register(bits(index, 16, 8), &mut writes);
            if bits(index, 73, 3) == 5 {
                write_register(bits(index, 16, 8) + 1, &mut writes);
            }
        } else if family == 0x012 && form != 0 {
            // LOP3.LUT with an optional predicate result.
            read_sources(true, &mut reads);
            write_register(bits(index, 16, 8), &mut writes);
            write_predicate(bits(index, 81, 3), &mut write_predicates);
        } else if opcode == 0x321 {
            // ALD: loads 1-4 components into Rd.. from the vertex in b, indexed by a unless RZ.
            read_register(bits(index, 24, 8), &mut reads);
            read_register(bits(index, 32, 8), &mut reads);
            for i in 0..=bits(index, 74, 2) {
                write_register(bits(index, 16, 8) + i, &mut writes);
            }
        } else if opcode == 0x324 || opcode == 0x924 {
            // OUT.EMIT/CUT: reads the output handle in a (and a register stream in b), writes the
            // next handle to Rd.
            read_sources(false, &mut reads);
            write_register(bits(index, 16, 8), &mut writes);
        } else if opcode == 0x322 {
            // AST: stores 1-4 components from operand b for the vertex in c, at the physical
            // address in a with .PHYS; writes nothing.
            let value = bits(index, 32, 8);
            let components = bits(index, 74, 2) + 1;
            read_register(bits(index, 24, 8), &mut reads);
            if value != 255 {
                for i in 0..components {
                    read_register(value + i, &mut reads);
                }
            }
            read_register(bits(index, 64, 8), &mut reads);
        } else if family == 0x00c && form != 0 && bits(index, 72, 1) == 0 {
            read_sources(false, &mut reads);
            read_predicate(bits(index, 87, 3), &mut read_predicates);
            write_predicate(bits(index, 81, 3), &mut write_predicates);
            write_predicate(bits(index, 84, 3), &mut write_predicates);
        } else {
            return fail(index, "native instruction before exit setup state is dead");
        }
        if (reads & live_registers) != 0 || (read_predicates & live_predicates) != 0 {
            return fail(index, "native body reads exit setup state");
        }
        if guard == 7 {
            live_registers &= !writes;
            live_predicates &= !write_predicates;
        }
        index += 1;
    }

    result.handler = target;
    result
}
