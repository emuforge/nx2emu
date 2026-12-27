//! Maxwell program exit translator (`EXIT`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/exit_program.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::Reg;
use crate::frontend::maxwell::translate::TranslatorVisitor;
use crate::stage::Stage;

fn exit_fragment<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>) {
    let sph = *v.env.sph();
    let mut src_reg = Reg::R0;
    for render_target in 0..8u32 {
        if !sph.ps_has_output_components(render_target) {
            continue;
        }
        let mask = sph.ps_enabled_output_components(render_target);
        for component in 0..4u32 {
            if !mask[component as usize] {
                src_reg = src_reg.offset(1);
                continue;
            }
            let val = v.f(src_reg);
            v.ir.set_frag_color(render_target, component, val);
            src_reg = src_reg.offset(1);
        }
    }
    if sph.ps_omap_sample_mask() {
        let mask_val = v.x(src_reg);
        v.ir.set_sample_mask(mask_val);
    }
    if sph.ps_omap_depth() {
        let depth_val = v.f(src_reg.offset(1));
        v.ir.set_frag_depth(depth_val);
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn EXIT(&mut self, _insn: u64) {
        if self.env.shader_stage() == Stage::Fragment {
            exit_fragment(self);
        }
    }
}
