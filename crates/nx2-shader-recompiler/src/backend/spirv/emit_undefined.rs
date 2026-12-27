//! SPIR-V undefined value emitters (ported from upstream `emit_spirv_undefined.cpp`).

use crate::backend::sirit::Id;
use crate::backend::spirv::emit_context::EmitContext;
use crate::exception::throw_not_implemented;

// Registers read before any write default to zero rather than OpUndef, matching
// NVIDIA hardware behavior consistently across vendors.
pub fn emit_undef_u1(ctx: &mut EmitContext<'_>) -> Id {
    ctx.false_value
}

pub fn emit_undef_u8(_ctx: &mut EmitContext<'_>) -> Id {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_undef_u16(_ctx: &mut EmitContext<'_>) -> Id {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_undef_u32(ctx: &mut EmitContext<'_>) -> Id {
    ctx.u32_zero_value
}

pub fn emit_undef_u64(_ctx: &mut EmitContext<'_>) -> Id {
    throw_not_implemented("SPIR-V Instruction");
}
