//! IR structural and type verification pass (ported from upstream `ir_opt/verification_pass.cpp`).

use std::collections::{HashMap, HashSet};

use crate::exception::throw_logic_error;
use crate::frontend::ir::basic_block::dump_block;
use crate::frontend::ir::opcodes::{Opcode, arg_type_of};
use crate::frontend::ir::program::{Program, dump_program};
use crate::frontend::ir::ty::are_types_compatible;
use crate::frontend::ir::value::InstRef;

fn validate_types(program: &Program) {
    for &block in &program.blocks {
        for inst_ref in program.arena.block_iter(block) {
            let inst = program.arena.inst(inst_ref);
            if inst.opcode() == Opcode::Phi {
                continue;
            }
            let num_args = inst.num_args();
            for i in 0..num_args {
                let t1 = inst.arg(i).ty(&program.arena);
                let t2 = arg_type_of(inst.opcode(), i);
                if !are_types_compatible(t1, t2) {
                    throw_logic_error(format!(
                        "Invalid types in block:\n{}",
                        dump_block(&program.arena, block)
                    ));
                }
            }
        }
    }
}

fn validate_uses(program: &Program) {
    let mut actual_uses: HashMap<InstRef, i32> = HashMap::new();
    for &block in &program.blocks {
        for inst_ref in program.arena.block_iter(block) {
            let inst = program.arena.inst(inst_ref);
            let num_args = inst.num_args();
            for i in 0..num_args {
                let arg = inst.arg(i);
                if !arg.is_immediate(&program.arena) {
                    *actual_uses.entry(arg.inst()).or_insert(0) += 1;
                }
            }
        }
    }
    for (inst_ref, uses) in actual_uses {
        if program.arena.inst(inst_ref).use_count() != uses {
            throw_logic_error(format!("Invalid uses in block: {}", dump_program(program)));
        }
    }
}

fn validate_forward_declarations(program: &Program) {
    let mut definitions: HashSet<InstRef> = HashSet::new();
    for &block in &program.blocks {
        for inst_ref in program.arena.block_iter(block) {
            definitions.insert(inst_ref);
            let inst = program.arena.inst(inst_ref);
            if inst.opcode() == Opcode::Phi {
                continue;
            }
            let num_args = inst.num_args();
            for arg_idx in 0..num_args {
                let arg = inst.arg(arg_idx);
                if arg.is_immediate(&program.arena) {
                    continue;
                }
                if !definitions.contains(&arg.inst()) {
                    throw_logic_error(format!(
                        "Forward declaration in block: {}",
                        dump_block(&program.arena, block)
                    ));
                }
            }
        }
    }
}

fn validate_phi_nodes(program: &Program) {
    for &block in &program.blocks {
        let mut no_more_phis = false;
        for inst_ref in program.arena.block_iter(block) {
            if program.arena.inst(inst_ref).opcode() == Opcode::Phi {
                if no_more_phis {
                    throw_logic_error(format!(
                        "Interleaved phi nodes: {}",
                        dump_block(&program.arena, block)
                    ));
                }
            } else {
                no_more_phis = true;
            }
        }
    }
}

/// Validates SSA IR invariants (operand types, use counts, dominance order, phi placement).
pub fn verification_pass(program: &Program) {
    validate_types(program);
    validate_uses(program);
    validate_forward_declarations(program);
    validate_phi_nodes(program);
}
