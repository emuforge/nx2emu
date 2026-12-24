//! Barriers that some lanes do not reach. The console's barrier waits for the lanes that still run. A host's waits for all of
//! a workgroup, and in Vulkan all have to come to the same instruction.
//!
//! So such a program is split at its barriers. A loop runs each lane's next part, and behind it all lanes meet, also those that
//! have ended. It goes on while one of them has a next part. Lanes that wait at different barriers meet as on the console.

use crate::ir::{Block, End, Instruction, Op, Program, Value};

/// Whether a lane can end without passing a barrier, or pass it another number of times than others.
fn is_missed(program: &Program) -> bool {
    let dominators = program.dominators();
    let repeats = |at: usize| {
        let mut seen = vec![false; program.blocks.len()];
        let mut work: Vec<usize> = program.blocks[at].end.targets().collect();
        while let Some(next) = work.pop() {
            if !std::mem::replace(&mut seen[next], true) {
                work.extend(program.blocks[next].end.targets());
            }
        }
        seen[at]
    };
    let precedes = |at: usize, mut exit: usize| {
        while exit > at {
            exit = dominators[exit];
        }
        exit == at
    };
    let exits: Vec<usize> =
        (0..program.blocks.len()).filter(|&at| program.blocks[at].end == End::Exit).collect();
    (0..program.blocks.len())
        .filter(|&at| {
            program.blocks[at].instructions.iter().any(|&value| program.op(value) == Op::Barrier)
        })
        .any(|at| repeats(at) || !exits.iter().all(|&exit| precedes(at, exit)))
}

/// Gives a program one place where all lanes meet, when it needs that.
pub(crate) fn meet(program: &mut Program) {
    if !is_missed(program) {
        return;
    }
    let mut blocks = std::mem::take(&mut program.blocks);
    // The blocks that parts start with, and those that they end with, with the part that comes next.
    let mut starts = vec![0];
    let mut ends = Vec::new();
    let mut at = 0;
    while at < blocks.len() {
        let is_barrier = |&value: &Value| program.op(value) == Op::Barrier;
        if let Some(barrier) = blocks[at].instructions.iter().position(is_barrier) {
            let rest = blocks[at].instructions.split_off(barrier + 1);
            blocks[at].instructions.pop();
            let (new, end) = (blocks.len(), blocks[at].end);
            for to in end.targets() {
                for from in &mut blocks[to].from {
                    if *from == at {
                        *from = new;
                    }
                }
            }
            blocks.push(Block { from: Vec::new(), instructions: rest, end });
            ends.push((at, Some(starts.len() as u32)));
            starts.push(new);
        } else if blocks[at].end == End::Exit {
            ends.push((at, None));
        }
        at += 1;
    }

    let mut make = |op, arguments| {
        program.instructions.push(Instruction { op, arguments });
        Value(program.instructions.len() as u32 - 1)
    };
    let [entry, first] = [blocks.len(), blocks.len() + 1];
    let [meeting, exit] = [first + starts.len(), first + starts.len() + 1];
    let numbers: Vec<Value> =
        (0..=starts.len() as u32).map(|part| make(Op::Const(part), Vec::new())).collect();
    let done = starts.len();
    blocks.push(Block { from: Vec::new(), instructions: numbers.clone(), end: End::Jump(first) });
    let part = make(Op::Phi { truth: false }, Vec::new());
    for (number, &start) in starts.iter().enumerate() {
        let is_it = make(Op::Equal, vec![part, numbers[number]]);
        let at = first + number;
        let (from, instructions) = if number == 0 {
            (vec![entry, meeting], vec![part, is_it])
        } else {
            (vec![at - 1], vec![is_it])
        };
        blocks.push(Block { from, instructions, end: End::Branch(is_it, start, at + 1) });
        blocks[start].from = vec![at];
    }
    let next: Vec<Value> = ends
        .iter()
        .map(|&(_, next)| numbers[next.map_or(done, |next| next as usize)])
        .chain([numbers[done]])
        .collect();
    let next = make(Op::Phi { truth: false }, next);
    let runs = make(Op::Less { signed: false }, vec![next, numbers[done]]);
    let someone = make(Op::Meet, vec![runs]);
    program.instructions[part.index()].arguments = vec![numbers[0], next];
    for &(at, _) in &ends {
        blocks[at].end = End::Jump(meeting);
    }
    let from = ends.iter().map(|&(at, _)| at).chain([meeting - 1]).collect();
    let end = End::Branch(someone, first, exit);
    blocks.push(Block { from, instructions: vec![next, runs, someone], end });
    blocks.push(Block { from: vec![meeting], instructions: Vec::new(), end: End::Exit });
    program.blocks = in_order(blocks, entry);
}

/// Puts blocks in reverse postorder.
fn in_order(blocks: Vec<Block>, entry: usize) -> Vec<Block> {
    let mut order = Vec::new();
    let mut seen = vec![false; blocks.len()];
    seen[entry] = true;
    let mut path = vec![(entry, blocks[entry].end.targets().rev().collect::<Vec<_>>())];
    while let Some((at, left)) = path.last_mut() {
        // The second way first, so that the first comes first in the end.
        if left.is_empty() {
            order.push(*at);
            path.pop();
        } else {
            let to = left.remove(0);
            if !std::mem::replace(&mut seen[to], true) {
                path.push((to, blocks[to].end.targets().rev().collect()));
            }
        }
    }
    order.reverse();
    let mut place = vec![usize::MAX; blocks.len()];
    for (to, &from) in order.iter().enumerate() {
        place[from] = to;
    }
    let mut blocks: Vec<Option<Block>> = blocks.into_iter().map(Some).collect();
    let moved = |at: usize| {
        let mut block = blocks[at].take().expect("each block is there once");
        for from in &mut block.from {
            *from = place[*from];
        }
        block.end = match block.end {
            End::Jump(to) => End::Jump(place[to]),
            End::Branch(condition, yes, no) => End::Branch(condition, place[yes], place[no]),
            End::Exit => End::Exit,
        };
        block
    };
    order.into_iter().map(moved).collect()
}
