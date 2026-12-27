//! SPIR-V control-flow emitters (ported from upstream `emit_spirv_control_flow.cpp`).

use crate::backend::sirit::spv;
use crate::backend::spirv::emit_context::EmitContext;
use crate::exception::throw_not_implemented;

pub fn emit_join(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("Join shouldn't be emitted");
}

pub fn emit_demote_to_helper_invocation(ctx: &mut EmitContext<'_>) {
    if ctx.profile.support_demote_to_helper_invocation {
        ctx.op_demote_to_helper_invocation();
    } else {
        let kill_label = ctx.op_label();
        let impossible_label = ctx.op_label();
        let true_val = ctx.true_value;
        ctx.op_selection_merge(impossible_label, spv::selection_control::MASK_NONE);
        ctx.op_branch_conditional(true_val, kill_label, impossible_label);
        ctx.add_label(kill_label);
        ctx.op_kill();
        ctx.add_label(impossible_label);
    }
}
