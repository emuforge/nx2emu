//! SSA def-use breadth-first search helpers
//! (ported from upstream `frontend/ir/breadth_first_search.h`).

use std::collections::{HashSet, VecDeque};

use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::value::{InstRef, Value};

/// Performs a breadth-first search over the SSA definition tree of `value`,
/// visiting the right-most arguments first, matching upstream exact visit order.
pub fn breadth_first_search<R, Pred, Resolve>(
    arena: &IrArena,
    value: Value,
    mut pred: Pred,
    mut resolve: Resolve,
) -> Option<R>
where
    Pred: FnMut(InstRef) -> Option<R>,
    Resolve: FnMut(Value) -> Value,
{
    let value = resolve(value);
    if value.is_immediate(arena) {
        return None;
    }
    let mut visited: Vec<InstRef> = Vec::with_capacity(4);
    let mut visited_set: HashSet<InstRef> = HashSet::new();
    let mut first_visit = |inst: InstRef| -> bool {
        if !visited_set.is_empty() {
            return visited_set.insert(inst);
        }
        if visited.contains(&inst) {
            return false;
        }
        visited.push(inst);
        if visited.len() > 64 {
            visited_set.extend(visited.iter().copied());
        }
        true
    };

    let mut queue = VecDeque::new();
    queue.push_back(value.inst_recursive(arena));

    while let Some(inst_ref) = queue.pop_front() {
        if let Some(result) = pred(inst_ref) {
            return Some(result);
        }
        let num_args = arena.inst(inst_ref).num_args();
        for arg_idx in (0..num_args).rev() {
            let arg_value = resolve(arena.inst(inst_ref).arg(arg_idx));
            if arg_value.is_immediate(arena) {
                continue;
            }
            let arg_inst = arg_value.inst_recursive(arena);
            if first_visit(arg_inst) {
                queue.push_back(arg_inst);
            }
        }
    }
    None
}

/// Pruned breadth-first search across repeated queries over unchanged IR.
/// `exhausted` records instructions from which nothing reachable matches.
pub fn breadth_first_search_pruned<R, Pred, Resolve>(
    arena: &IrArena,
    value: Value,
    mut pred: Pred,
    exhausted: &mut HashSet<InstRef>,
    mut resolve: Resolve,
) -> Option<R>
where
    Pred: FnMut(InstRef) -> Option<R>,
    Resolve: FnMut(Value) -> Value,
{
    let mut visited = Vec::new();
    let result = breadth_first_search(
        arena,
        value,
        |inst| {
            visited.push(inst);
            pred(inst)
        },
        |operand| {
            let resolved = resolve(operand);
            if !resolved.is_immediate(arena) && exhausted.contains(&resolved.inst_recursive(arena))
            {
                return Value::U32(0);
            }
            resolved
        },
    );
    if result.is_none() {
        exhausted.extend(visited);
    }
    result
}
