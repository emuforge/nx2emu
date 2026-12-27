//! Non-geometry stage layer emulation pass (ported from upstream `ir_opt/layer_pass.cpp`).

use crate::frontend::ir::attribute::Attribute;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::value::Value;
use crate::host_translate_info::HostTranslateInfo;
use crate::stage::Stage;
use crate::varying_state::VaryingState;

fn emulated_layer_attribute(stores: &VaryingState) -> Attribute {
    for i in 0..32 {
        if !stores.any_generic(i) {
            return Attribute::Generic0X.add(i * 4);
        }
    }
    Attribute::Layer
}

const fn permitted_program_stage(stage: Stage) -> bool {
    matches!(
        stage,
        Stage::VertexA | Stage::VertexB | Stage::TessellationControl | Stage::TessellationEval
    )
}

/// Redirects `SetAttribute(Layer, ...)` to an unused generic output when the host does not
/// support `VK_EXT_shader_viewport_index_layer`.
pub fn layer_pass(program: &mut Program, host_info: &HostTranslateInfo) {
    if host_info.support_viewport_index_layer || !permitted_program_stage(program.stage) {
        return;
    }

    let layer_attribute = emulated_layer_attribute(&program.info.stores);
    let mut requires_layer_emulation = false;

    let blocks = program.post_order_blocks.clone();
    for block in blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            let inst = program.arena.inst(inst_ref);
            if inst.opcode() == Opcode::SetAttribute && inst.arg(0).attribute() == Attribute::Layer
            {
                requires_layer_emulation = true;
                program.arena.set_arg(inst_ref, 0, Value::Attribute(layer_attribute));
            }
            cur = next;
        }
    }

    if requires_layer_emulation {
        program.info.requires_layer_emulation = true;
        program.info.emulated_layer = layer_attribute;
        program.info.stores.set(Attribute::Layer, false);
        program.info.stores.set(layer_attribute, true);
    }
}
