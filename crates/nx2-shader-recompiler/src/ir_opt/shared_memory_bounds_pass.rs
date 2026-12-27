//! Shared memory bounds clamping pass
//! (ported from upstream `ir_opt/shared_memory_bounds_pass.cpp`).

use crate::frontend::ir::ir_emitter::IREmitter;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::value::Value;

const fn shared_access_bytes(opcode: Opcode) -> Option<u32> {
    match opcode {
        Opcode::LoadSharedU8 | Opcode::LoadSharedS8 | Opcode::WriteSharedU8 => Some(1),
        Opcode::LoadSharedU16 | Opcode::LoadSharedS16 | Opcode::WriteSharedU16 => Some(2),
        Opcode::LoadSharedU32
        | Opcode::WriteSharedU32
        | Opcode::SharedAtomicIAdd32
        | Opcode::SharedAtomicSMin32
        | Opcode::SharedAtomicUMin32
        | Opcode::SharedAtomicSMax32
        | Opcode::SharedAtomicUMax32
        | Opcode::SharedAtomicInc32
        | Opcode::SharedAtomicDec32
        | Opcode::SharedAtomicAnd32
        | Opcode::SharedAtomicOr32
        | Opcode::SharedAtomicXor32
        | Opcode::SharedAtomicExchange32
        | Opcode::SharedAtomicCompareExchange32 => Some(4),
        Opcode::LoadSharedU64
        | Opcode::WriteSharedU64
        | Opcode::SharedAtomicExchange64
        | Opcode::SharedAtomicExchange32x2 => Some(8),
        Opcode::LoadSharedU128 | Opcode::WriteSharedU128 => Some(16),
        _ => None,
    }
}

/// Redirects out-of-bounds shared memory accesses to a 16-byte sink at the end of shared memory.
pub fn shared_memory_bounds_pass(program: &mut Program, shared_memory_size: u32) {
    if shared_memory_size < 32 {
        return;
    }
    let sink = (shared_memory_size - 16) & !15u32;
    let blocks = program.blocks.clone();
    for block in blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            let op = program.arena.inst(inst_ref).opcode();
            let Some(bytes) = shared_access_bytes(op) else {
                cur = next;
                continue;
            };
            let last = sink - bytes;
            let offset = program.arena.inst(inst_ref).arg(0);
            if offset.is_immediate(&program.arena) {
                if offset.u32(&program.arena) > last {
                    program.arena.set_arg(inst_ref, 0, Value::U32(sink));
                }
                cur = next;
                continue;
            }
            let clamped = {
                let mut ir = IREmitter::at(&mut program.arena, block, Some(inst_ref));
                let in_range = ir.iless_than_equal(offset, ir.imm32(last), false);
                ir.select(in_range, offset, ir.imm32(sink))
            };
            program.arena.set_arg(inst_ref, 0, clamped);
            cur = next;
        }
    }
}
