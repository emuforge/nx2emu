//! Which branches take all lanes of a workgroup the same way. Where that is not certain, they count as going apart.

use crate::ir::{End, Input, Op, Program, Value};

/// For each block, the blocks that a lane can come to from its branch before all lanes are together again, when the branch can
/// send them different ways.
pub(crate) fn apart(program: &Program) -> Vec<Vec<usize>> {
    let after = after(program);
    let regions: Vec<Vec<usize>> = after
        .iter()
        .enumerate()
        .map(|(at, &meet)| {
            if let End::Branch(..) = program.blocks[at].end {
                region(program, at, meet)
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut differs = vec![false; program.instructions.len()];
    let mut splits = vec![false; program.blocks.len()];
    let mut mixes = vec![false; program.blocks.len()];
    loop {
        let mut changed = false;
        for (at, block) in program.blocks.iter().enumerate() {
            for &value in &block.instructions {
                let differ = |v: &Value| differs[v.index()];
                let phi = matches!(program.op(value), Op::Phi { .. });
                if !differs[value.index()]
                    && (is_own(program.op(value))
                        || program.arguments(value).iter().any(differ)
                        || phi && mixes[at])
                {
                    differs[value.index()] = true;
                    changed = true;
                }
            }
            let End::Branch(condition, ..) = block.end else { continue };
            if splits[at] || !differs[condition.index()] {
                continue;
            }
            splits[at] = true;
            changed = true;
            for &inside in regions[at].iter().chain(&after[at]) {
                mixes[inside] = true;
            }
            // Lanes leave a loop in different turns, with what they had in theirs.
            if regions[at].contains(&at) {
                for &inside in &regions[at] {
                    for &value in &program.blocks[inside].instructions {
                        differs[value.index()] = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    regions
        .into_iter()
        .zip(splits)
        .map(|(region, splits)| if splits { region } else { Vec::new() })
        .collect()
}

/// Whether lanes can get different results from the same arguments. What is in memory can change between two reads.
fn is_own(op: Op) -> bool {
    match op {
        Op::Input(Input::Group(_) | Input::YDirection) | Op::LoadConstant { .. } | Op::Meet => {
            false
        }
        Op::Input(_) | Op::Load { .. } | Op::Atomic { .. } => true,
        op => op.counts_lanes() || op.is_drawing(),
    }
}

/// The blocks that can be reached from a block's end without passing `meet`.
fn region(program: &Program, at: usize, meet: Option<usize>) -> Vec<usize> {
    let mut seen = vec![false; program.blocks.len()];
    let mut work: Vec<usize> = program.blocks[at].end.targets().collect();
    let mut region = Vec::new();
    while let Some(next) = work.pop() {
        if Some(next) != meet && !std::mem::replace(&mut seen[next], true) {
            region.push(next);
            work.extend(program.blocks[next].end.targets());
        }
    }
    region
}

/// For each block the first other one that every way from it to an end goes through, when there is one.
fn after(program: &Program) -> Vec<Option<usize>> {
    let count = program.blocks.len();
    // The blocks that every way from a block to an end goes through.
    let mut all = vec![vec![true; count]; count];
    let mut changed = true;
    while std::mem::take(&mut changed) {
        for at in (0..count).rev() {
            let mut new: Option<Vec<bool>> = None;
            for to in program.blocks[at].end.targets() {
                new = Some(match new {
                    None => all[to].clone(),
                    Some(new) => new.iter().zip(&all[to]).map(|(&a, &b)| a && b).collect(),
                });
            }
            let mut new = new.unwrap_or_else(|| vec![false; count]);
            new[at] = true;
            if new != all[at] {
                all[at] = new;
                changed = true;
            }
        }
    }
    let size = |at: usize| all[at].iter().filter(|&&is| is).count();
    (0..count)
        .map(|at| (0..count).filter(|&to| to != at && all[at][to]).max_by_key(|&to| size(to)))
        .collect()
}
