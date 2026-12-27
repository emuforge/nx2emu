//! Structured control-flow reconstruction (goto elimination and ASL builder).
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/structured_control_flow.{h,cpp}`.

use std::collections::HashMap;

use crate::environment::Environment;
use crate::exception::{throw_logic_error, throw_not_implemented};
use crate::frontend::ir::{
    AbstractSyntaxList, AbstractSyntaxNode, BlockRef, Condition, IREmitter, IrArena, Opcode, Reg,
    U1, Value,
};
use crate::frontend::maxwell::control_flow::{Cfg, EndClass, FlowBlockId, FunctionId};
use crate::frontend::maxwell::translate::translate;
use crate::host_translate_info::HostTranslateInfo;
use crate::stage::Stage;

const MAX_CALL_DEPTH: usize = 64;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct StmtId(usize);

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct Tree {
    head: Option<StmtId>,
    tail: Option<StmtId>,
}

impl Tree {
    #[inline]
    const fn is_empty(&self) -> bool {
        self.head.is_none()
    }
}

#[derive(Clone, Debug)]
enum StmtKind {
    Code {
        /// `None` represents the dummy empty block inserted for forward merges.
        block: Option<FlowBlockId>,
    },
    Goto {
        cond: StmtId,
        label: StmtId,
    },
    Label {
        id: u32,
    },
    If {
        cond: StmtId,
        children: Tree,
    },
    Loop {
        cond: StmtId,
        children: Tree,
    },
    Break {
        cond: StmtId,
    },
    Return,
    Kill,
    Unreachable,
    Function {
        children: Tree,
    },
    Identity {
        guest_cond: Condition,
    },
    Not {
        op: StmtId,
    },
    Or {
        op_a: StmtId,
        op_b: StmtId,
    },
    SetVariable {
        id: u32,
        op: StmtId,
    },
    SetIndirectBranchVariable {
        branch_reg: Reg,
        branch_offset: i32,
    },
    Variable {
        id: u32,
    },
    IndirectBranchCond {
        location: u32,
    },
}

impl StmtKind {
    #[inline]
    const fn has_children(&self) -> bool {
        matches!(self, Self::If { .. } | Self::Loop { .. } | Self::Function { .. })
    }

    fn children(&self) -> Tree {
        match *self {
            Self::If { children, .. }
            | Self::Loop { children, .. }
            | Self::Function { children } => children,
            _ => throw_logic_error("Statement has no children"),
        }
    }

    fn children_mut(&mut self) -> &mut Tree {
        match self {
            Self::If { children, .. }
            | Self::Loop { children, .. }
            | Self::Function { children } => children,
            _ => throw_logic_error("Statement has no children"),
        }
    }
}

#[derive(Clone, Debug)]
struct Statement {
    kind: StmtKind,
    up: Option<StmtId>,
    prev: Option<StmtId>,
    next: Option<StmtId>,
}

struct StmtArena {
    nodes: Vec<Statement>,
}

impl StmtArena {
    fn new() -> Self {
        Self { nodes: Vec::with_capacity(64) }
    }

    fn alloc(&mut self, kind: StmtKind, up: Option<StmtId>) -> StmtId {
        let id = StmtId(self.nodes.len());
        self.nodes.push(Statement { kind, up, prev: None, next: None });
        id
    }

    #[inline]
    fn get(&self, id: StmtId) -> &Statement {
        &self.nodes[id.0]
    }

    #[inline]
    fn get_mut(&mut self, id: StmtId) -> &mut Statement {
        &mut self.nodes[id.0]
    }

    fn push_front_tree(&mut self, tree: &mut Tree, node: StmtId) {
        let old_head = tree.head;
        self.nodes[node.0].prev = None;
        self.nodes[node.0].next = old_head;
        if let Some(h) = old_head {
            self.nodes[h.0].prev = Some(node);
        } else {
            tree.tail = Some(node);
        }
        tree.head = Some(node);
    }

    fn push_back_tree(&mut self, tree: &mut Tree, node: StmtId) {
        let old_tail = tree.tail;
        self.nodes[node.0].next = None;
        self.nodes[node.0].prev = old_tail;
        if let Some(t) = old_tail {
            self.nodes[t.0].next = Some(node);
        } else {
            tree.head = Some(node);
        }
        tree.tail = Some(node);
    }

    fn push_front(&mut self, parent: StmtId, node: StmtId) {
        self.nodes[node.0].up = Some(parent);
        let mut tree = self.nodes[parent.0].kind.children();
        self.push_front_tree(&mut tree, node);
        *self.nodes[parent.0].kind.children_mut() = tree;
    }

    fn push_back(&mut self, parent: StmtId, node: StmtId) {
        self.nodes[node.0].up = Some(parent);
        let mut tree = self.nodes[parent.0].kind.children();
        self.push_back_tree(&mut tree, node);
        *self.nodes[parent.0].kind.children_mut() = tree;
    }

    /// Inserts `node` into `parent`'s child list immediately before `before` (`None` = end).
    fn insert_before(&mut self, parent: StmtId, before: Option<StmtId>, node: StmtId) -> StmtId {
        self.nodes[node.0].up = Some(parent);
        let mut tree = self.nodes[parent.0].kind.children();
        match before {
            None => self.push_back_tree(&mut tree, node),
            Some(b) => {
                let prev = self.nodes[b.0].prev;
                self.nodes[node.0].prev = prev;
                self.nodes[node.0].next = Some(b);
                self.nodes[b.0].prev = Some(node);
                if let Some(p) = prev {
                    self.nodes[p.0].next = Some(node);
                } else {
                    tree.head = Some(node);
                }
            }
        }
        *self.nodes[parent.0].kind.children_mut() = tree;
        node
    }

    /// Unlinks `node` from its parent's child list.
    fn erase(&mut self, node: StmtId) {
        let parent = self.nodes[node.0]
            .up
            .unwrap_or_else(|| throw_logic_error("Cannot erase root statement"));
        let prev = self.nodes[node.0].prev;
        let next = self.nodes[node.0].next;
        let mut tree = self.nodes[parent.0].kind.children();
        if let Some(p) = prev {
            self.nodes[p.0].next = next;
        } else {
            tree.head = next;
        }
        if let Some(n) = next {
            self.nodes[n.0].prev = prev;
        } else {
            tree.tail = prev;
        }
        *self.nodes[parent.0].kind.children_mut() = tree;
        self.nodes[node.0].prev = None;
        self.nodes[node.0].next = None;
    }

    /// Splices the half-open range `[first, last)` out of `src_parent` into a new `Tree` in O(1).
    fn splice_out(
        &mut self,
        src_parent: StmtId,
        first: Option<StmtId>,
        last: Option<StmtId>,
    ) -> Tree {
        if first == last {
            return Tree::default();
        }
        let first_id = first.unwrap_or_else(|| throw_logic_error("Invalid splice range"));
        let mut src_tree = self.nodes[src_parent.0].kind.children();
        let before_first = self.nodes[first_id.0].prev;
        let last_in_range = match last {
            Some(l) => {
                self.nodes[l.0].prev.unwrap_or_else(|| throw_logic_error("Invalid splice end"))
            }
            None => {
                src_tree.tail.unwrap_or_else(|| throw_logic_error("Empty source tree in splice"))
            }
        };

        // Detach [first_id ..= last_in_range] from src_tree.
        if let Some(bf) = before_first {
            self.nodes[bf.0].next = last;
        } else {
            src_tree.head = last;
        }
        if let Some(l) = last {
            self.nodes[l.0].prev = before_first;
        } else {
            src_tree.tail = before_first;
        }
        *self.nodes[src_parent.0].kind.children_mut() = src_tree;

        self.nodes[first_id.0].prev = None;
        self.nodes[last_in_range.0].next = None;
        Tree { head: Some(first_id), tail: Some(last_in_range) }
    }

    fn pop_front_tree(&mut self, tree: &mut Tree) -> Option<StmtId> {
        let head = tree.head?;
        let next = self.nodes[head.0].next;
        if let Some(n) = next {
            self.nodes[n.0].prev = None;
        } else {
            tree.tail = None;
        }
        tree.head = next;
        self.nodes[head.0].prev = None;
        self.nodes[head.0].next = None;
        Some(head)
    }

    fn update_tree_up(&mut self, parent: StmtId) {
        let mut cur = self.nodes[parent.0].kind.children().head;
        while let Some(id) = cur {
            self.nodes[id.0].up = Some(parent);
            cur = self.nodes[id.0].next;
        }
    }

    fn sanitize_no_breaks(&self, tree: Tree) {
        let mut cur = tree.head;
        while let Some(id) = cur {
            if matches!(self.nodes[id.0].kind, StmtKind::Break { .. }) {
                throw_not_implemented("Capturing statement with break nodes");
            }
            cur = self.nodes[id.0].next;
        }
    }

    fn level(&self, stmt: StmtId) -> usize {
        let mut lvl = 0;
        let mut node = self.nodes[stmt.0].up;
        while let Some(n) = node {
            lvl += 1;
            node = self.nodes[n.0].up;
        }
        lvl
    }

    fn is_directly_related(&self, goto_stmt: StmtId, label_stmt: StmtId) -> bool {
        let goto_level = self.level(goto_stmt);
        let label_level = self.level(label_stmt);
        let (min_level, mut max_level, min, mut max) = if label_level < goto_level {
            (label_level, goto_level, label_stmt, goto_stmt)
        } else {
            (goto_level, label_level, goto_stmt, label_stmt)
        };
        while max_level > min_level {
            max_level -= 1;
            max = self.nodes[max.0].up.unwrap();
        }
        self.nodes[min.0].up == self.nodes[max.0].up
    }

    fn is_indirectly_related(&self, goto_stmt: StmtId, label_stmt: StmtId) -> bool {
        self.nodes[goto_stmt.0].up != self.nodes[label_stmt.0].up
            && !self.is_directly_related(goto_stmt, label_stmt)
    }

    fn sibling_from_nephew(&self, uncle: StmtId, nephew: StmtId) -> StmtId {
        let parent = self.nodes[uncle.0].up;
        let mut it = nephew;
        while self.nodes[it.0].up != parent {
            it = self.nodes[it.0].up.unwrap();
        }
        it
    }

    fn are_ordered(&self, left_sibling: StmtId, right_sibling: StmtId) -> bool {
        if left_sibling == right_sibling {
            return false;
        }
        let mut left = Some(left_sibling);
        let mut right = Some(right_sibling);
        loop {
            right = right.and_then(|r| self.nodes[r.0].next);
            if right == Some(left_sibling) {
                return false;
            }
            if right.is_none() {
                return true;
            }
            left = left.and_then(|l| self.nodes[l.0].next);
            if left == Some(right_sibling) {
                return true;
            }
            if left.is_none() {
                return false;
            }
        }
    }

    fn needs_lift(&self, goto_stmt: StmtId, label_stmt: StmtId) -> bool {
        let sibling = self.sibling_from_nephew(goto_stmt, label_stmt);
        self.are_ordered(sibling, goto_stmt)
    }

    fn label_id_of(&self, label_stmt: StmtId) -> u32 {
        match self.nodes[label_stmt.0].kind {
            StmtKind::Label { id } => id,
            _ => throw_logic_error("Expected Label statement"),
        }
    }

    fn goto_fields(&self, goto_stmt: StmtId) -> (StmtId, StmtId) {
        match self.nodes[goto_stmt.0].kind {
            StmtKind::Goto { cond, label } => (cond, label),
            _ => throw_logic_error("Expected Goto statement"),
        }
    }
}

struct GotoPass {
    arena: StmtArena,
    root_stmt: StmtId,
    converge_exits: bool,
    exit_label: Option<StmtId>,
    active_calls: Vec<FunctionId>,
}

impl GotoPass {
    fn run(cfg: &Cfg, converge_exits: bool) -> (StmtArena, StmtId) {
        let mut arena = StmtArena::new();
        let root_stmt = arena.alloc(StmtKind::Function { children: Tree::default() }, None);
        let mut pass =
            Self { arena, root_stmt, converge_exits, exit_label: None, active_calls: Vec::new() };
        let gotos = pass.build_tree(cfg);
        for &goto_stmt in gotos.iter().rev() {
            pass.remove_goto(goto_stmt);
        }
        (pass.arena, pass.root_stmt)
    }

    fn remove_goto(&mut self, mut goto_stmt: StmtId) {
        let (_, label_stmt) = self.arena.goto_fields(goto_stmt);
        if self.arena.is_indirectly_related(goto_stmt, label_stmt) {
            while !self.arena.is_directly_related(goto_stmt, label_stmt) {
                goto_stmt = self.move_outward(goto_stmt);
            }
        }
        if self.arena.is_directly_related(goto_stmt, label_stmt) {
            let label_level = self.arena.level(label_stmt);
            let mut goto_level = self.arena.level(goto_stmt);
            if goto_level > label_level {
                while goto_level > label_level {
                    goto_stmt = self.move_outward(goto_stmt);
                    goto_level -= 1;
                }
            } else {
                if self.arena.needs_lift(goto_stmt, label_stmt) {
                    goto_stmt = self.lift(goto_stmt);
                }
                while goto_level < label_level {
                    goto_stmt = self.move_inward(goto_stmt);
                    goto_level += 1;
                }
            }
        }
        if self.arena.get(goto_stmt).next == Some(label_stmt) {
            self.arena.erase(goto_stmt);
        } else if self.arena.are_ordered(goto_stmt, label_stmt) {
            self.eliminate_as_conditional(goto_stmt, label_stmt);
        } else {
            self.eliminate_as_loop(goto_stmt, label_stmt);
        }
    }

    fn build_tree(&mut self, cfg: &Cfg) -> Vec<StmtId> {
        let mut label_id = 0u32;
        let mut gotos = Vec::new();
        let mut insert_point = None;
        if self.converge_exits {
            let exit_lbl = self.arena.alloc(StmtKind::Label { id: label_id }, Some(self.root_stmt));
            self.arena.insert_before(self.root_stmt, None, exit_lbl);
            label_id += 1;
            let ret = self.arena.alloc(StmtKind::Return, Some(self.root_stmt));
            self.arena.insert_before(self.root_stmt, None, ret);
            self.exit_label = Some(exit_lbl);
            insert_point = Some(exit_lbl);
        }
        self.build_function_tree(cfg, 0, &mut label_id, &mut gotos, insert_point, None);
        gotos
    }

    fn build_function_tree(
        &mut self,
        cfg: &Cfg,
        function_id: FunctionId,
        label_id: &mut u32,
        gotos: &mut Vec<StmtId>,
        function_insert_point: Option<StmtId>,
        return_label: Option<StmtId>,
    ) {
        let function = &cfg.functions()[function_id];
        if self.active_calls.contains(&function_id) {
            throw_not_implemented(format!(
                "Recursive call to the function at {:#x}",
                function.entrypoint.offset()
            ));
        }
        if self.active_calls.len() > MAX_CALL_DEPTH {
            throw_not_implemented(format!("A call nested deeper than {MAX_CALL_DEPTH}"));
        }
        self.active_calls.push(function_id);

        let false_stmt = self.arena.alloc(
            StmtKind::Identity { guest_cond: Condition::from_bool(false) },
            Some(self.root_stmt),
        );
        let mut local_labels: HashMap<FlowBlockId, StmtId> =
            HashMap::with_capacity(function.blocks.len());

        for &block_id in function.blocks.values() {
            let lbl = self.arena.alloc(StmtKind::Label { id: *label_id }, Some(self.root_stmt));
            self.arena.insert_before(self.root_stmt, function_insert_point, lbl);
            local_labels.insert(block_id, lbl);
            *label_id += 1;
        }

        for &block_id in function.blocks.values() {
            let block = cfg.block(block_id);
            let label = local_labels[&block_id];
            let lbl_num = self.arena.label_id_of(label);
            let ip = self.arena.get(label).next;

            let reset_front = self
                .arena
                .alloc(StmtKind::SetVariable { id: lbl_num, op: false_stmt }, Some(self.root_stmt));
            self.arena.push_front(self.root_stmt, reset_front);

            let reset_after = self
                .arena
                .alloc(StmtKind::SetVariable { id: lbl_num, op: false_stmt }, Some(self.root_stmt));
            self.arena.insert_before(self.root_stmt, ip, reset_after);

            let code_stmt =
                self.arena.alloc(StmtKind::Code { block: Some(block_id) }, Some(self.root_stmt));
            self.arena.insert_before(self.root_stmt, ip, code_stmt);

            match block.end_class {
                EndClass::Branch => {
                    let always_cond = self.arena.alloc(
                        StmtKind::Identity { guest_cond: Condition::from_bool(true) },
                        Some(self.root_stmt),
                    );
                    if block.cond == Condition::from_bool(true) {
                        let true_label = local_labels[&block.branch_true.unwrap()];
                        let g = self.arena.alloc(
                            StmtKind::Goto { cond: always_cond, label: true_label },
                            Some(self.root_stmt),
                        );
                        gotos.push(self.arena.insert_before(self.root_stmt, ip, g));
                    } else if block.cond == Condition::from_bool(false) {
                        let false_label = local_labels[&block.branch_false.unwrap()];
                        let g = self.arena.alloc(
                            StmtKind::Goto { cond: always_cond, label: false_label },
                            Some(self.root_stmt),
                        );
                        gotos.push(self.arena.insert_before(self.root_stmt, ip, g));
                    } else {
                        let true_label = local_labels[&block.branch_true.unwrap()];
                        let false_label = local_labels[&block.branch_false.unwrap()];
                        let true_cond = self.arena.alloc(
                            StmtKind::Identity { guest_cond: block.cond },
                            Some(self.root_stmt),
                        );
                        let g_true = self.arena.alloc(
                            StmtKind::Goto { cond: true_cond, label: true_label },
                            Some(self.root_stmt),
                        );
                        gotos.push(self.arena.insert_before(self.root_stmt, ip, g_true));
                        let g_false = self.arena.alloc(
                            StmtKind::Goto { cond: always_cond, label: false_label },
                            Some(self.root_stmt),
                        );
                        gotos.push(self.arena.insert_before(self.root_stmt, ip, g_false));
                    }
                }
                EndClass::IndirectBranch => {
                    let set_var = self.arena.alloc(
                        StmtKind::SetIndirectBranchVariable {
                            branch_reg: block.branch_reg,
                            branch_offset: block.branch_offset,
                        },
                        Some(self.root_stmt),
                    );
                    self.arena.insert_before(self.root_stmt, ip, set_var);
                    for indirect in &block.indirect_branches {
                        let indirect_label = local_labels[&indirect.block];
                        let cond = self.arena.alloc(
                            StmtKind::IndirectBranchCond { location: indirect.address },
                            Some(self.root_stmt),
                        );
                        let g = self.arena.alloc(
                            StmtKind::Goto { cond, label: indirect_label },
                            Some(self.root_stmt),
                        );
                        gotos.push(self.arena.insert_before(self.root_stmt, ip, g));
                    }
                    let unreach = self.arena.alloc(StmtKind::Unreachable, Some(self.root_stmt));
                    self.arena.insert_before(self.root_stmt, ip, unreach);
                }
                EndClass::Call => {
                    let call_return_label = local_labels[&block.return_block.unwrap()];
                    self.build_function_tree(
                        cfg,
                        block.function_call,
                        label_id,
                        gotos,
                        ip,
                        Some(call_return_label),
                    );
                }
                EndClass::Exit => {
                    if let Some(exit_lbl) = self.exit_label {
                        let always_cond = self.arena.alloc(
                            StmtKind::Identity { guest_cond: Condition::from_bool(true) },
                            Some(self.root_stmt),
                        );
                        let g = self.arena.alloc(
                            StmtKind::Goto { cond: always_cond, label: exit_lbl },
                            Some(self.root_stmt),
                        );
                        gotos.push(self.arena.insert_before(self.root_stmt, ip, g));
                    } else {
                        let ret = self.arena.alloc(StmtKind::Return, Some(self.root_stmt));
                        self.arena.insert_before(self.root_stmt, ip, ret);
                    }
                }
                EndClass::Return => {
                    let Some(ret_lbl) = return_label else {
                        throw_not_implemented("A return outside a called function");
                    };
                    let always_cond = self
                        .arena
                        .alloc(StmtKind::Identity { guest_cond: block.cond }, Some(self.root_stmt));
                    let g = self.arena.alloc(
                        StmtKind::Goto { cond: always_cond, label: ret_lbl },
                        Some(self.root_stmt),
                    );
                    gotos.push(self.arena.insert_before(self.root_stmt, ip, g));
                }
                EndClass::Kill => {
                    let kill = self.arena.alloc(StmtKind::Kill, Some(self.root_stmt));
                    self.arena.insert_before(self.root_stmt, ip, kill);
                }
            }
        }

        self.active_calls.pop();
    }

    fn eliminate_as_conditional(&mut self, goto_stmt: StmtId, label_stmt: StmtId) {
        let parent = self.arena.get(goto_stmt).up.unwrap();
        let next = self.arena.get(goto_stmt).next;
        let if_body = self.arena.splice_out(parent, next, Some(label_stmt));
        let (goto_cond, _) = self.arena.goto_fields(goto_stmt);
        let cond = self.arena.alloc(StmtKind::Not { op: goto_cond }, Some(self.root_stmt));
        let if_stmt = self.arena.alloc(StmtKind::If { cond, children: if_body }, Some(parent));
        self.arena.update_tree_up(if_stmt);
        self.arena.insert_before(parent, Some(goto_stmt), if_stmt);
        self.arena.erase(goto_stmt);
    }

    fn eliminate_as_loop(&mut self, goto_stmt: StmtId, label_stmt: StmtId) {
        let parent = self.arena.get(goto_stmt).up.unwrap();
        let loop_body = self.arena.splice_out(parent, Some(label_stmt), Some(goto_stmt));
        let (goto_cond, _) = self.arena.goto_fields(goto_stmt);
        let loop_stmt =
            self.arena.alloc(StmtKind::Loop { cond: goto_cond, children: loop_body }, Some(parent));
        self.arena.update_tree_up(loop_stmt);
        self.arena.insert_before(parent, Some(goto_stmt), loop_stmt);
        self.arena.erase(goto_stmt);
    }

    fn move_outward(&mut self, goto_stmt: StmtId) -> StmtId {
        let parent = self.arena.get(goto_stmt).up.unwrap();
        match self.arena.get(parent).kind {
            StmtKind::If { .. } => self.move_outward_if(goto_stmt),
            StmtKind::Loop { .. } => self.move_outward_loop(goto_stmt),
            _ => throw_logic_error("Invalid outward movement"),
        }
    }

    fn move_inward(&mut self, goto_stmt: StmtId) -> StmtId {
        let parent = self.arena.get(goto_stmt).up.unwrap();
        let (goto_cond, label) = self.arena.goto_fields(goto_stmt);
        let label_nested_stmt = self.arena.sibling_from_nephew(goto_stmt, label);
        let label_id = self.arena.label_id_of(label);

        let set_var =
            self.arena.alloc(StmtKind::SetVariable { id: label_id, op: goto_cond }, Some(parent));
        self.arena.insert_before(parent, Some(goto_stmt), set_var);

        let next = self.arena.get(goto_stmt).next;
        let if_body = self.arena.splice_out(parent, next, Some(label_nested_stmt));
        let variable = self.arena.alloc(StmtKind::Variable { id: label_id }, Some(self.root_stmt));
        let neg_var = self.arena.alloc(StmtKind::Not { op: variable }, Some(self.root_stmt));
        if !if_body.is_empty() {
            let if_stmt =
                self.arena.alloc(StmtKind::If { cond: neg_var, children: if_body }, Some(parent));
            self.arena.update_tree_up(if_stmt);
            self.arena.insert_before(parent, Some(goto_stmt), if_stmt);
        }
        self.arena.erase(goto_stmt);

        match self.arena.get(label_nested_stmt).kind {
            StmtKind::If { cond: old_cond, .. } => {
                let new_cond = self
                    .arena
                    .alloc(StmtKind::Or { op_a: variable, op_b: old_cond }, Some(self.root_stmt));
                if let StmtKind::If { cond, .. } = &mut self.arena.get_mut(label_nested_stmt).kind {
                    *cond = new_cond;
                }
            }
            StmtKind::Loop { .. } => {}
            _ => throw_logic_error("Invalid inward movement"),
        }
        let new_goto =
            self.arena.alloc(StmtKind::Goto { cond: variable, label }, Some(label_nested_stmt));
        self.arena.push_front(label_nested_stmt, new_goto);
        new_goto
    }

    fn lift(&mut self, goto_stmt: StmtId) -> StmtId {
        let parent = self.arena.get(goto_stmt).up.unwrap();
        let (goto_cond, label) = self.arena.goto_fields(goto_stmt);
        let label_id = self.arena.label_id_of(label);
        let label_nested_stmt = self.arena.sibling_from_nephew(goto_stmt, label);

        let loop_body = self.arena.splice_out(parent, Some(label_nested_stmt), Some(goto_stmt));
        self.arena.sanitize_no_breaks(loop_body);
        let variable = self.arena.alloc(StmtKind::Variable { id: label_id }, Some(self.root_stmt));
        let loop_stmt =
            self.arena.alloc(StmtKind::Loop { cond: variable, children: loop_body }, Some(parent));
        self.arena.update_tree_up(loop_stmt);
        self.arena.insert_before(parent, Some(goto_stmt), loop_stmt);

        let new_goto = self.arena.alloc(StmtKind::Goto { cond: variable, label }, Some(loop_stmt));
        self.arena.push_front(loop_stmt, new_goto);

        let set_var = self
            .arena
            .alloc(StmtKind::SetVariable { id: label_id, op: goto_cond }, Some(loop_stmt));
        self.arena.push_back(loop_stmt, set_var);

        self.arena.erase(goto_stmt);
        new_goto
    }

    fn move_outward_if(&mut self, goto_stmt: StmtId) -> StmtId {
        let parent = self.arena.get(goto_stmt).up.unwrap();
        let (goto_cond, label) = self.arena.goto_fields(goto_stmt);
        let label_id = self.arena.label_id_of(label);

        let set_goto_var =
            self.arena.alloc(StmtKind::SetVariable { id: label_id, op: goto_cond }, Some(parent));
        self.arena.insert_before(parent, Some(goto_stmt), set_goto_var);

        let next = self.arena.get(goto_stmt).next;
        let mut if_body = self.arena.splice_out(parent, next, None);
        self.arena.pop_front_tree(&mut if_body);

        let cond = self.arena.alloc(StmtKind::Variable { id: label_id }, Some(self.root_stmt));
        let neg_cond = self.arena.alloc(StmtKind::Not { op: cond }, Some(self.root_stmt));
        let if_stmt =
            self.arena.alloc(StmtKind::If { cond: neg_cond, children: if_body }, Some(parent));
        self.arena.update_tree_up(if_stmt);
        self.arena.insert_before(parent, Some(goto_stmt), if_stmt);
        self.arena.erase(goto_stmt);

        let grandparent = self.arena.get(parent).up.unwrap();
        let after_parent = self.arena.get(parent).next;
        let new_cond = self.arena.alloc(StmtKind::Variable { id: label_id }, Some(self.root_stmt));
        let new_goto =
            self.arena.alloc(StmtKind::Goto { cond: new_cond, label }, Some(grandparent));
        self.arena.insert_before(grandparent, after_parent, new_goto)
    }

    fn move_outward_loop(&mut self, goto_stmt: StmtId) -> StmtId {
        let parent = self.arena.get(goto_stmt).up.unwrap();
        let (goto_cond, label) = self.arena.goto_fields(goto_stmt);
        let label_id = self.arena.label_id_of(label);

        let set_goto_var =
            self.arena.alloc(StmtKind::SetVariable { id: label_id, op: goto_cond }, Some(parent));
        let cond = self.arena.alloc(StmtKind::Variable { id: label_id }, Some(self.root_stmt));
        let break_stmt = self.arena.alloc(StmtKind::Break { cond }, Some(parent));
        self.arena.insert_before(parent, Some(goto_stmt), set_goto_var);
        self.arena.insert_before(parent, Some(goto_stmt), break_stmt);
        self.arena.erase(goto_stmt);

        let grandparent = self.arena.get(parent).up.unwrap();
        let after_parent = self.arena.get(parent).next;
        let new_goto_cond =
            self.arena.alloc(StmtKind::Variable { id: label_id }, Some(self.root_stmt));
        let new_goto =
            self.arena.alloc(StmtKind::Goto { cond: new_goto_cond, label }, Some(grandparent));
        self.arena.insert_before(grandparent, after_parent, new_goto)
    }
}

fn try_find_forward_block(arena: &StmtArena, stmt: StmtId) -> Option<StmtId> {
    let mut forward = arena.get(stmt).next;
    while let Some(id) = forward {
        let node = arena.get(id);
        if node.kind.has_children() {
            break;
        }
        if matches!(node.kind, StmtKind::Code { .. }) {
            return Some(id);
        }
        forward = node.next;
    }
    None
}

fn visit_expr(stmt_arena: &StmtArena, ir: &mut IREmitter<'_>, stmt: StmtId) -> U1 {
    match stmt_arena.get(stmt).kind {
        StmtKind::Identity { guest_cond } => ir.condition(guest_cond),
        StmtKind::Not { op } => {
            let v = visit_expr(stmt_arena, ir, op);
            ir.logical_not(v)
        }
        StmtKind::Or { op_a, op_b } => {
            let a = visit_expr(stmt_arena, ir, op_a);
            let b = visit_expr(stmt_arena, ir, op_b);
            ir.logical_or(a, b)
        }
        StmtKind::Variable { id } => ir.get_goto_variable(id),
        StmtKind::IndirectBranchCond { location } => {
            let var = ir.get_indirect_branch_variable();
            let loc = ir.imm32(location);
            ir.iequal(var, loc)
        }
        _ => throw_not_implemented(format!("Statement type {:?}", stmt_arena.get(stmt).kind)),
    }
}

struct TranslatePass<'a, E: Environment + ?Sized> {
    stmt_arena: &'a mut StmtArena,
    ir_arena: &'a mut IrArena,
    env: &'a mut E,
    cfg: &'a Cfg,
    syntax_list: &'a mut AbstractSyntaxList,
    uses_demote_to_helper: bool,
}

impl<'a, E: Environment + ?Sized> TranslatePass<'a, E> {
    fn run(
        stmt_arena: &'a mut StmtArena,
        ir_arena: &'a mut IrArena,
        env: &'a mut E,
        cfg: &'a Cfg,
        root_stmt: StmtId,
        syntax_list: &'a mut AbstractSyntaxList,
        host_info: &HostTranslateInfo,
    ) {
        let mut pass =
            Self { stmt_arena, ir_arena, env, cfg, syntax_list, uses_demote_to_helper: false };
        pass.visit(root_stmt, None, None);

        if let Some(&AbstractSyntaxNode::Block(first_block)) = pass.syntax_list.first() {
            let mut ir = IREmitter::at_begin(pass.ir_arena, first_block);
            ir.prologue();
        }
        if pass.uses_demote_to_helper && host_info.needs_demote_reorder {
            pass.demote_combination_pass();
        }
    }

    fn ensure_block(
        ir_arena: &mut IrArena,
        syntax_list: &mut AbstractSyntaxList,
        current_block: &mut Option<BlockRef>,
    ) -> BlockRef {
        if let Some(b) = *current_block {
            return b;
        }
        let b = ir_arena.new_block();
        syntax_list.push(AbstractSyntaxNode::Block(b));
        *current_block = Some(b);
        b
    }

    fn visit(
        &mut self,
        parent: StmtId,
        break_block: Option<BlockRef>,
        fallthrough_block: Option<BlockRef>,
    ) {
        let mut current_block: Option<BlockRef> = None;
        let mut cur = self.stmt_arena.get(parent).kind.children().head;
        while let Some(stmt_id) = cur {
            let kind = self.stmt_arena.get(stmt_id).kind.clone();
            match kind {
                StmtKind::Label { .. } => {}
                StmtKind::Code { block } => {
                    let cb =
                        Self::ensure_block(self.ir_arena, self.syntax_list, &mut current_block);
                    if let Some(flow_id) = block {
                        let fb = self.cfg.block(flow_id);
                        translate(self.env, self.ir_arena, cb, fb.begin.offset(), fb.end.offset());
                    }
                }
                StmtKind::SetVariable { id, op } => {
                    let cb =
                        Self::ensure_block(self.ir_arena, self.syntax_list, &mut current_block);
                    let mut ir = IREmitter::new(self.ir_arena, cb);
                    let val = visit_expr(self.stmt_arena, &mut ir, op);
                    ir.set_goto_variable(id, val);
                }
                StmtKind::SetIndirectBranchVariable { branch_reg, branch_offset } => {
                    let cb =
                        Self::ensure_block(self.ir_arena, self.syntax_list, &mut current_block);
                    let mut ir = IREmitter::new(self.ir_arena, cb);
                    let reg = ir.get_reg(branch_reg);
                    let off = ir.imm32_i32(branch_offset);
                    let address = ir.iadd(reg, off);
                    ir.set_indirect_branch_variable(address);
                }
                StmtKind::If { cond: cond_stmt, .. } => {
                    let cb =
                        Self::ensure_block(self.ir_arena, self.syntax_list, &mut current_block);
                    let merge_block = self.merge_block(parent, stmt_id);

                    let cond = {
                        let mut ir = IREmitter::new(self.ir_arena, cb);
                        let v = visit_expr(self.stmt_arena, &mut ir, cond_stmt);
                        ir.condition_ref(v)
                    };

                    let if_node_index = self.syntax_list.len();
                    self.syntax_list.push(AbstractSyntaxNode::Unreachable);

                    let then_block_index = self.syntax_list.len();
                    self.visit(stmt_id, break_block, Some(merge_block));

                    let then_block = match self.syntax_list[then_block_index] {
                        AbstractSyntaxNode::Block(b) => b,
                        _ => throw_logic_error("Expected block node for then branch"),
                    };
                    self.ir_arena.add_branch(cb, then_block);
                    self.ir_arena.add_branch(cb, merge_block);
                    current_block = Some(merge_block);

                    self.syntax_list[if_node_index] =
                        AbstractSyntaxNode::If { cond, body: then_block, merge: merge_block };
                    self.syntax_list.push(AbstractSyntaxNode::EndIf { merge: merge_block });
                    self.syntax_list.push(AbstractSyntaxNode::Block(merge_block));
                }
                StmtKind::Loop { cond: cond_stmt, .. } => {
                    let loop_header_block = self.ir_arena.new_block();
                    if let Some(cb) = current_block {
                        self.ir_arena.add_branch(cb, loop_header_block);
                    }
                    self.syntax_list.push(AbstractSyntaxNode::Block(loop_header_block));

                    let continue_block = self.ir_arena.new_block();
                    let merge_block = self.merge_block(parent, stmt_id);

                    let loop_node_index = self.syntax_list.len();
                    self.syntax_list.push(AbstractSyntaxNode::Unreachable);

                    let body_block_index = self.syntax_list.len();
                    self.visit(stmt_id, Some(merge_block), Some(continue_block));

                    let cond = {
                        let mut ir = IREmitter::new(self.ir_arena, continue_block);
                        let v = visit_expr(self.stmt_arena, &mut ir, cond_stmt);
                        ir.condition_ref(v)
                    };

                    let body_block = match self.syntax_list[body_block_index] {
                        AbstractSyntaxNode::Block(b) => b,
                        _ => throw_logic_error("Expected block node for loop body"),
                    };
                    self.ir_arena.add_branch(loop_header_block, body_block);
                    self.ir_arena.add_branch(continue_block, loop_header_block);
                    self.ir_arena.add_branch(continue_block, merge_block);

                    current_block = Some(merge_block);

                    self.syntax_list[loop_node_index] = AbstractSyntaxNode::Loop {
                        body: body_block,
                        continue_block,
                        merge: merge_block,
                    };
                    self.syntax_list.push(AbstractSyntaxNode::Block(continue_block));
                    self.syntax_list.push(AbstractSyntaxNode::Repeat {
                        cond,
                        loop_header: loop_header_block,
                        merge: merge_block,
                    });
                    self.syntax_list.push(AbstractSyntaxNode::Block(merge_block));
                }
                StmtKind::Break { cond: cond_stmt } => {
                    let cb =
                        Self::ensure_block(self.ir_arena, self.syntax_list, &mut current_block);
                    let skip_block = self.merge_block(parent, stmt_id);

                    let cond = {
                        let mut ir = IREmitter::new(self.ir_arena, cb);
                        let v = visit_expr(self.stmt_arena, &mut ir, cond_stmt);
                        ir.condition_ref(v)
                    };
                    let bb =
                        break_block.unwrap_or_else(|| throw_logic_error("Break outside of loop"));
                    self.ir_arena.add_branch(cb, bb);
                    self.ir_arena.add_branch(cb, skip_block);
                    current_block = Some(skip_block);

                    self.syntax_list.push(AbstractSyntaxNode::Break {
                        cond,
                        merge: bb,
                        skip: skip_block,
                    });
                    self.syntax_list.push(AbstractSyntaxNode::Block(skip_block));
                }
                StmtKind::Return => {
                    let cb =
                        Self::ensure_block(self.ir_arena, self.syntax_list, &mut current_block);
                    let return_block = self.ir_arena.new_block();
                    IREmitter::new(self.ir_arena, return_block).epilogue();
                    self.ir_arena.add_branch(cb, return_block);

                    self.syntax_list.push(AbstractSyntaxNode::Block(return_block));
                    current_block = None;
                    self.syntax_list.push(AbstractSyntaxNode::Return);
                }
                StmtKind::Kill => {
                    let cb =
                        Self::ensure_block(self.ir_arena, self.syntax_list, &mut current_block);
                    let demote_block = self.merge_block(parent, stmt_id);
                    IREmitter::new(self.ir_arena, cb).demote_to_helper_invocation();
                    self.ir_arena.add_branch(cb, demote_block);
                    current_block = Some(demote_block);

                    self.syntax_list.push(AbstractSyntaxNode::Block(demote_block));
                    self.uses_demote_to_helper = true;
                }
                StmtKind::Unreachable => {
                    Self::ensure_block(self.ir_arena, self.syntax_list, &mut current_block);
                    current_block = None;
                    self.syntax_list.push(AbstractSyntaxNode::Unreachable);
                }
                other => {
                    throw_not_implemented(format!("Statement type {other:?}"));
                }
            }
            cur = self.stmt_arena.get(stmt_id).next;
        }
        if let Some(cb) = current_block {
            if let Some(fb) = fallthrough_block {
                self.ir_arena.add_branch(cb, fb);
            } else {
                self.syntax_list.push(AbstractSyntaxNode::Unreachable);
            }
        }
    }

    fn merge_block(&mut self, parent: StmtId, stmt: StmtId) -> BlockRef {
        if try_find_forward_block(self.stmt_arena, stmt).is_none() {
            let next = self.stmt_arena.get(stmt).next;
            let merge_stmt = self.stmt_arena.alloc(StmtKind::Code { block: None }, Some(parent));
            self.stmt_arena.insert_before(parent, next, merge_stmt);
        }
        self.ir_arena.new_block()
    }

    fn demote_combination_pass(&mut self) {
        let mut demote_blocks: Vec<BlockRef> = Vec::new();
        let mut demote_conds: Vec<U1> = Vec::new();
        let mut num_epilogues = 0u32;
        let mut branch_depth = 0u32;
        for &node in self.syntax_list.iter() {
            match node {
                AbstractSyntaxNode::If { .. } => branch_depth += 1,
                AbstractSyntaxNode::EndIf { .. } => branch_depth -= 1,
                AbstractSyntaxNode::Block(block) => {
                    for inst_ref in self.ir_arena.block_iter(block) {
                        let op = self.ir_arena.inst(inst_ref).opcode();
                        if op == Opcode::DemoteToHelperInvocation {
                            if branch_depth <= 1 {
                                demote_blocks.push(block);
                            }
                            break;
                        }
                        if op == Opcode::Epilogue {
                            num_epilogues += 1;
                        }
                    }
                }
                _ => {}
            }
        }
        if demote_blocks.is_empty() || num_epilogues > 1 {
            return;
        }
        let mut last_offset = 0usize;
        for &demote_block in &demote_blocks {
            let Some(rel_idx) = self.syntax_list[last_offset..].iter().position(
                |asn| matches!(*asn, AbstractSyntaxNode::If { body, .. } if body == demote_block),
            ) else {
                return;
            };
            let idx = last_offset + rel_idx;
            let (cond, end_if) = match self.syntax_list[idx] {
                AbstractSyntaxNode::If { cond, merge, .. } => (cond, merge),
                _ => unreachable!(),
            };
            demote_conds.push(cond);
            last_offset = idx;
            self.syntax_list.remove(idx);

            if let Some(rel_blk) = self.syntax_list[idx..]
                .iter()
                .position(|asn| matches!(*asn, AbstractSyntaxNode::Block(b) if b == demote_block))
            {
                self.syntax_list.remove(idx + rel_blk);
            }
            if let Some(rel_end) = self.syntax_list[idx..].iter().position(
                |asn| matches!(*asn, AbstractSyntaxNode::EndIf { merge } if merge == end_if),
            ) {
                self.syntax_list.remove(idx + rel_end);
            }
        }
        let Some(return_block_idx) = self.syntax_list.iter().rposition(|asn| {
            let AbstractSyntaxNode::Block(block) = *asn else {
                return false;
            };
            self.ir_arena
                .block_iter(block)
                .any(|inst_ref| self.ir_arena.inst(inst_ref).opcode() == Opcode::Epilogue)
        }) else {
            return;
        };
        let return_block = match self.syntax_list[return_block_idx] {
            AbstractSyntaxNode::Block(b) => b,
            _ => unreachable!(),
        };
        let prev_block = match self.syntax_list[return_block_idx - 1] {
            AbstractSyntaxNode::Block(b) => b,
            _ => throw_logic_error("Expected block before epilogue block"),
        };

        let mut ir = IREmitter::new(self.ir_arena, prev_block);
        let mut cond = Value::U1(false);
        for &demote_cond in &demote_conds {
            cond = ir.logical_or(cond, demote_cond);
        }
        if let Some(cond_inst) = cond.try_inst() {
            self.ir_arena.inst_mut(cond_inst).use_count += 1;
        }

        let demote_if_node =
            AbstractSyntaxNode::If { cond, body: demote_blocks[0], merge: return_block };
        let demote_node = AbstractSyntaxNode::Block(demote_blocks[0]);
        let demote_endif_node = AbstractSyntaxNode::EndIf { merge: return_block };

        self.syntax_list.insert(return_block_idx, demote_endif_node);
        self.syntax_list.insert(return_block_idx, demote_node);
        self.syntax_list.insert(return_block_idx, demote_if_node);
    }
}

/// Converts a Maxwell [`Cfg`] into a structured [`AbstractSyntaxList`] inside `arena`.
pub fn build_asl<E: Environment + ?Sized>(
    arena: &mut IrArena,
    env: &mut E,
    cfg: &Cfg,
    host_info: &HostTranslateInfo,
) -> AbstractSyntaxList {
    let stage = env.shader_stage();
    let converge_exits = stage == Stage::Task || stage == Stage::Mesh;
    let (mut stmt_arena, root_stmt) = GotoPass::run(cfg, converge_exits);
    let mut syntax_list = AbstractSyntaxList::new();
    TranslatePass::run(&mut stmt_arena, arena, env, cfg, root_stmt, &mut syntax_list, host_info);
    syntax_list
}
