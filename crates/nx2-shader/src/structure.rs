//! Blocks and branches as nested ifs, loops and exits, which is all that SPIR-V has.
//!
//! The tree follows dominators, as in Ramsey's "Beyond Relooper": a block with several ways to it stands behind a
//! construct that those ways leave. What a loop leads to stands behind the loop, so that invocations meet again there. A program with a loop that has two entries has no such tree.

use crate::ir::{End, Program};

/// Where a jump goes in the tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Target {
    /// Behind the construct that comes before this block.
    Behind(usize),
    /// Back to the start of the loop that starts with this block.
    Again(usize),
}

/// A part of a program.
#[derive(Clone, Debug)]
pub enum Node {
    /// A block's own instructions.
    Code(usize),
    /// What phis get on the way from one block to another.
    Edge(usize, usize),
    /// Two ways, by the condition of a block's end.
    If(usize, Vec<Self>, Vec<Self>),
    /// What comes before a block with several ways to it. `leaves` says that something inside has to leave it early.
    Before {
        /// The block that comes behind.
        block: usize,
        body: Vec<Self>,
        leaves: bool,
    },
    /// A loop. `turns` says that something inside goes back to its start before the body's end.
    Loop {
        /// The block that it starts with.
        block: usize,
        body: Vec<Self>,
        turns: bool,
    },
    /// Goes elsewhere.
    Jump(Target),
    /// The invocation is done.
    Exit,
}

struct Tree<'a> {
    program: &'a Program,
    /// For each block those that stand behind a construct with it, in the program's order.
    merges: Vec<Vec<usize>>,
    /// The same for blocks behind the loop that starts with it.
    exits: Vec<Vec<usize>>,
    is_merge: Vec<bool>,
    is_loop: Vec<bool>,
}

/// The tree of a program, or `None` when it has a loop with several entries.
pub fn structure(program: &Program) -> Option<Vec<Node>> {
    let dominators = program.dominators();
    let count = program.blocks.len();
    // For each block the starts of the loops that it is in, the outermost first.
    let mut loops: Vec<Vec<usize>> = vec![Vec::new(); count];
    let mut tree = Tree {
        program,
        merges: vec![Vec::new(); count],
        exits: vec![Vec::new(); count],
        is_merge: vec![false; count],
        is_loop: vec![false; count],
    };
    for (at, block) in program.blocks.iter().enumerate() {
        let mut ways = 0;
        for &from in &block.from {
            if from < at {
                // Both sides of a branch can go to the same block.
                ways += program.blocks[from].end.targets().filter(|&to| to == at).count();
                continue;
            }
            let mut above = from;
            while above > at {
                above = dominators[above];
            }
            if above != at {
                return None;
            }
            tree.is_loop[at] = true;
        }
        if tree.is_loop[at] {
            loops[at].push(at);
            let mut work: Vec<usize> = block.from.iter().copied().filter(|&b| b > at).collect();
            while let Some(inside) = work.pop() {
                if loops[inside].last() != Some(&at) {
                    loops[inside].push(at);
                    work.extend(&program.blocks[inside].from);
                }
            }
        }
        tree.is_merge[at] = ways > 1;
    }
    for at in 1..count {
        let above = dominators[at];
        if let Some(&left) = loops[above].iter().find(|start| !loops[at].contains(start)) {
            tree.is_merge[at] = true;
            tree.exits[left].push(at);
        } else if tree.is_merge[at] {
            tree.merges[above].push(at);
        }
    }
    let mut nodes = tree.block(0);
    mark(&mut nodes, &[]);
    Some(nodes)
}

impl Tree<'_> {
    /// A block with everything that it dominates.
    fn block(&self, at: usize) -> Vec<Node> {
        let mut nodes = vec![Node::Code(at)];
        match self.program.blocks[at].end {
            End::Exit => nodes.push(Node::Exit),
            End::Jump(to) => nodes.extend(self.way(at, to)),
            End::Branch(_, yes, no) => {
                nodes.push(Node::If(at, self.way(at, yes), self.way(at, no)));
            }
        }
        let nodes = self.before(nodes, &self.merges[at]);
        if !self.is_loop[at] {
            return nodes;
        }
        self.before(vec![Node::Loop { block: at, body: nodes, turns: false }], &self.exits[at])
    }

    /// Puts blocks behind nodes, the first one innermost.
    fn before(&self, mut nodes: Vec<Node>, blocks: &[usize]) -> Vec<Node> {
        for &block in blocks {
            nodes = vec![Node::Before { block, body: nodes, leaves: false }];
            nodes.extend(self.block(block));
        }
        nodes
    }

    fn way(&self, from: usize, to: usize) -> Vec<Node> {
        let mut nodes = vec![Node::Edge(from, to)];
        if to <= from {
            nodes.push(Node::Jump(Target::Again(to)));
        } else if self.is_merge[to] {
            nodes.push(Node::Jump(Target::Behind(to)));
        } else {
            nodes.extend(self.block(to));
        }
        nodes
    }
}

/// `follow` with one more, or only that one when something else comes next.
pub fn following(follow: &[Target], last: bool, more: Option<Target>) -> Vec<Target> {
    let mut all = if last { follow.to_vec() } else { Vec::new() };
    all.extend(more);
    all
}

/// Finds the constructs that something leaves other than by reaching their end. `follow` is where the end leads.
fn mark(nodes: &mut [Node], follow: &[Target]) {
    let count = nodes.len();
    for (at, node) in nodes.iter_mut().enumerate() {
        let last = at + 1 == count;
        match node {
            Node::If(_, yes, no) => {
                let follow = following(follow, last, None);
                mark(yes, &follow);
                mark(no, &follow);
            }
            Node::Before { block, body, leaves } => {
                let target = Target::Behind(*block);
                let follow = following(follow, last, Some(target));
                mark(body, &follow);
                *leaves = needs(body, &follow, target);
            }
            Node::Loop { block, body, turns } => {
                let target = Target::Again(*block);
                mark(body, &[target]);
                *turns = needs(body, &[target], target);
            }
            _ => {}
        }
    }
}

/// Whether something here goes to `target` and no construct inside leads there by itself.
fn needs(nodes: &[Node], follow: &[Target], target: Target) -> bool {
    nodes.iter().enumerate().any(|(at, node)| {
        let last = at + 1 == nodes.len();
        match node {
            Node::Jump(to) => *to == target && !(last && follow.contains(to)),
            Node::If(_, yes, no) => {
                let follow = following(follow, last, None);
                needs(yes, &follow, target) || needs(no, &follow, target)
            }
            Node::Before { block, body, leaves } => {
                let follow = following(follow, last, Some(Target::Behind(*block)));
                !(*leaves && follow.contains(&target)) && needs(body, &follow, target)
            }
            Node::Loop { block, body, .. } => {
                !(last && follow.contains(&target)) && needs(body, &[Target::Again(*block)], target)
            }
            _ => false,
        }
    })
}
