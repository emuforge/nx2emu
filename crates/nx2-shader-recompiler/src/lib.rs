#![forbid(unsafe_code)]
#![allow(missing_docs)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]

//! The upstream reference shader recompiler ported 1:1 to safe Rust.
//!
//! Covers Maxwell and Switch 2 Ampere frontends, SSA IR and optimization passes,
//! and the SPIR-V backend.

pub mod backend;
pub mod byte_addressed_image;
pub mod environment;
pub mod exception;
pub mod frontend;
pub mod host_translate_info;
pub mod ir_opt;
pub mod object_pool;
pub mod profile;
pub mod program_header;
pub mod runtime_info;
pub mod shader_info;
pub mod stage;
pub mod storage_write_extent;
pub mod typeless_read_format;
pub mod varying_state;

#[cfg(test)]
mod tests {
    use crate::backend::bindings::Bindings;
    use crate::backend::spirv::emit_spirv;
    use crate::environment::{Environment, EnvironmentCaches};
    use crate::exception::{ShaderError, catch_shader_error};
    use crate::frontend::ir::abstract_syntax_list::AbstractSyntaxNode;
    use crate::frontend::ir::ir_emitter::IREmitter;
    use crate::frontend::ir::modifiers::TextureInstInfo;
    use crate::frontend::ir::opcodes::Opcode;
    use crate::frontend::ir::program::Program;
    use crate::frontend::ir::value::Value;
    use crate::host_translate_info::HostTranslateInfo;
    use crate::ir_opt::{collect_shader_info_pass, texture_pass, verification_pass};
    use crate::profile::Profile;
    use crate::program_header::ProgramHeader;
    use crate::runtime_info::RuntimeInfo;
    use crate::shader_info::{ImageFormat, ReplaceConstant, TexturePixelFormat, TextureType};
    use crate::stage::Stage;

    #[derive(Default)]
    struct DummyComputeEnv {
        sph: ProgramHeader,
        gp_mask: [u32; 8],
        mesh_regs: [u32; 3],
        caches: EnvironmentCaches,
    }

    impl Environment for DummyComputeEnv {
        fn read_instruction(&mut self, _address: u32) -> u64 {
            0
        }
        fn read_cbuf_value(&mut self, _cbuf_index: u32, _cbuf_offset: u32) -> u32 {
            0
        }
        fn read_texture_type(&mut self, _raw_handle: u32) -> TextureType {
            TextureType::Color2D
        }
        fn read_texture_pixel_format(&mut self, _raw_handle: u32) -> TexturePixelFormat {
            TexturePixelFormat::R32_UINT
        }
        fn is_texture_pixel_format_integer(&mut self, _raw_handle: u32) -> bool {
            true
        }
        fn read_viewport_transform_state(&mut self) -> u32 {
            1
        }
        fn texture_bound_buffer(&self) -> u32 {
            0
        }
        fn local_memory_size(&self) -> u32 {
            0
        }
        fn shared_memory_size(&self) -> u32 {
            0
        }
        fn workgroup_size(&self) -> [u32; 3] {
            [32, 1, 1]
        }
        fn has_hle_macro_state(&self) -> bool {
            false
        }
        fn get_replace_const_buffer(
            &mut self,
            _bank: u32,
            _offset: u32,
        ) -> Option<ReplaceConstant> {
            None
        }
        fn dump(&mut self, _pipeline_hash: u64, _shader_hash: u64) {}
        fn sph(&self) -> &ProgramHeader {
            &self.sph
        }
        fn gp_passthrough_mask(&self) -> &[u32; 8] {
            &self.gp_mask
        }
        fn shader_stage(&self) -> Stage {
            Stage::Compute
        }
        fn start_address(&self) -> u32 {
            0
        }
        fn is_proprietary_driver(&self) -> bool {
            false
        }
        fn mesh_registers(&self) -> &[u32; 3] {
            &self.mesh_regs
        }
        fn mesh_primitive_header(&self) -> &ProgramHeader {
            &self.sph
        }
        fn caches_mut(&mut self) -> &mut EnvironmentCaches {
            &mut self.caches
        }
    }

    #[test]
    fn compute_image_atomic_with_void_descriptor_index_emits_spirv() {
        let mut program = Program::new();
        program.stage = Stage::Compute;
        program.workgroup_size = [32, 1, 1];

        let block = program.arena.new_block();
        program.blocks.push(block);
        program.post_order_blocks.push(block);
        program.syntax_list.push(AbstractSyntaxNode::Block(block));
        program.syntax_list.push(AbstractSyntaxNode::Return);

        let atomic_ref = {
            let mut ir = IREmitter::new(&mut program.arena, block);
            ir.prologue();
            let handle = ir.imm32(0);
            let x = ir.imm32(0);
            let y = ir.imm32(0);
            let coords = ir.composite_construct_2(x, y);
            let val = ir.imm32(1);
            let mut info = TextureInstInfo::default();
            info.set_ty(TextureType::Color2D);
            info.set_image_format(ImageFormat::R32_UINT);
            let atomic = ir.image_atomic_iadd(handle, coords, val, info);
            ir.epilogue();
            atomic.inst()
        };

        let mut env = DummyComputeEnv::default();
        let host_info = HostTranslateInfo::default();
        texture_pass(&mut env, &mut program, &host_info);
        collect_shader_info_pass(&mut env, &mut program);
        verification_pass(&program);

        // texture_pass clears arg(0) to Value::Void for non-array (count == 1) descriptors.
        assert_eq!(program.arena.inst(atomic_ref).opcode(), Opcode::ImageAtomicIAdd32);
        assert_eq!(program.arena.inst(atomic_ref).arg(0), Value::Void);
        assert!(program.info.uses_atomic_image_u32);

        let profile = Profile {
            supported_spirv: 0x0001_0500,
            unified_descriptor_binding: true,
            ..Profile::default()
        };
        let mut bindings = Bindings::default();
        let spirv = emit_spirv(&profile, &RuntimeInfo::default(), &mut program, &mut bindings);
        assert!(spirv.len() > 5);
        assert_eq!(spirv[0], 0x0723_0203);
    }

    #[test]
    fn compute_image_atomic_with_nonzero_index_still_reports_not_implemented() {
        let mut program = Program::new();
        program.stage = Stage::Compute;
        program.workgroup_size = [32, 1, 1];

        let block = program.arena.new_block();
        program.blocks.push(block);
        program.post_order_blocks.push(block);
        program.syntax_list.push(AbstractSyntaxNode::Block(block));
        program.syntax_list.push(AbstractSyntaxNode::Return);

        let atomic_ref = {
            let mut ir = IREmitter::new(&mut program.arena, block);
            ir.prologue();
            let handle = ir.imm32(0);
            let coords = ir.composite_construct_2(ir.imm32(0), ir.imm32(0));
            let val = ir.imm32(1);
            let mut info = TextureInstInfo::default();
            info.set_ty(TextureType::Color2D);
            info.set_image_format(ImageFormat::R32_UINT);
            let atomic = ir.image_atomic_iadd(handle, coords, val, info);
            ir.epilogue();
            atomic.inst()
        };

        let mut env = DummyComputeEnv::default();
        let host_info = HostTranslateInfo::default();
        texture_pass(&mut env, &mut program, &host_info);
        collect_shader_info_pass(&mut env, &mut program);
        program.arena.set_arg(atomic_ref, 0, Value::U32(1));

        let profile = Profile {
            supported_spirv: 0x0001_0500,
            unified_descriptor_binding: true,
            ..Profile::default()
        };
        let mut bindings = Bindings::default();
        let err = catch_shader_error(|| {
            emit_spirv(&profile, &RuntimeInfo::default(), &mut program, &mut bindings)
        })
        .expect_err("non-zero image atomic index must reject with NotImplemented");
        assert!(matches!(err, ShaderError::NotImplemented(_)), "got {err:?}");
    }
}
