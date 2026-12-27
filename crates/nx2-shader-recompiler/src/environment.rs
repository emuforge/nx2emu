//! Shader translation environment interface (ported from upstream `environment.h`).

use std::collections::HashMap;

use crate::frontend::ir::value::{InstRef, U32};
use crate::program_header::ProgramHeader;
use crate::shader_info::{ReplaceConstant, TexturePixelFormat, TextureType};
use crate::stage::Stage;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CbufWordKey {
    pub index: u32,
    pub offset: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HandleKey {
    pub index: u32,
    pub offset: u32,
    pub shift_left: u32,
    pub sec_index: u32,
    pub sec_offset: u32,
    pub sec_shift_left: u32,
    pub count: u32,
    pub has_secondary: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstBufferAddr {
    pub index: u32,
    pub offset: u32,
    pub shift_left: u32,
    pub secondary_index: u32,
    pub secondary_offset: u32,
    pub secondary_shift_left: u32,
    pub dynamic_offset: U32,
    pub size_shift: u32,
    pub count: u32,
    pub has_secondary: bool,
    pub handle_program: u32,
}

impl Default for ConstBufferAddr {
    fn default() -> Self {
        Self {
            index: 0,
            offset: 0,
            shift_left: 0,
            secondary_index: 0,
            secondary_offset: 0,
            secondary_shift_left: 0,
            dynamic_offset: U32::Void,
            size_shift: 0,
            count: 0,
            has_secondary: false,
            handle_program: u32::MAX,
        }
    }
}

/// Per-translation caches owned by an [`Environment`] implementation.
#[derive(Debug, Default, Clone)]
pub struct EnvironmentCaches {
    pub cbuf_word_cache: HashMap<CbufWordKey, u32>,
    pub handle_cache: HashMap<HandleKey, u32>,
    pub track_cache: HashMap<InstRef, ConstBufferAddr>,
}

/// Shared data fields matching upstream `Environment` base class.
#[derive(Debug, Default, Clone)]
pub struct EnvironmentBase {
    pub sph: ProgramHeader,
    pub gp_passthrough_mask: [u32; 8],
    pub mesh_registers: [u32; 3],
    pub mesh_primitive_header: ProgramHeader,
    pub stage: Stage,
    pub start_address: u32,
    pub is_proprietary_driver: bool,
    pub caches: EnvironmentCaches,
}

/// Interface through which the shader recompiler reads guest shader code, constant buffers,
/// texture descriptors, and stage state.
pub trait Environment {
    fn read_instruction(&mut self, address: u32) -> u64;

    fn translate_program_address(&self, address: u32) -> u32 {
        address
    }

    fn is_native_program(&self) -> bool {
        false
    }

    fn is_cbuf_storage_buffer_pointer(&mut self, _index: u32, _offset: u32) -> bool {
        true
    }

    fn is_cbuf_indirect_storage_buffer_pointer(
        &mut self,
        _index: u32,
        _offset: u32,
        _indirect: u32,
    ) -> bool {
        true
    }

    fn null_storage_pointer_slots(&self) -> Vec<(u32, u32)> {
        Vec::new()
    }

    fn mapped_storage_pointer_keys(&self) -> Vec<u64> {
        Vec::new()
    }

    fn read_cbuf_value(&mut self, cbuf_index: u32, cbuf_offset: u32) -> u32;

    fn read_texture_type(&mut self, raw_handle: u32) -> TextureType;

    fn read_texture_pixel_format(&mut self, raw_handle: u32) -> TexturePixelFormat;

    fn is_texture_pixel_format_integer(&mut self, raw_handle: u32) -> bool;

    fn read_viewport_transform_state(&mut self) -> u32;

    fn texture_bound_buffer(&self) -> u32;

    fn texture_bound_buffer_is_register(&self) -> Option<bool> {
        if self.is_native_program() { None } else { Some(true) }
    }

    fn local_memory_size(&self) -> u32;

    fn local_memory_high_size(&mut self) -> u32 {
        0
    }

    fn shared_memory_size(&self) -> u32;

    fn workgroup_size(&self) -> [u32; 3];

    fn has_hle_macro_state(&self) -> bool;

    fn has_native_instructions(&self) -> bool {
        false
    }

    fn get_replace_const_buffer(&mut self, bank: u32, offset: u32) -> Option<ReplaceConstant>;

    fn dump(&mut self, pipeline_hash: u64, shader_hash: u64);

    fn sph(&self) -> &ProgramHeader;

    fn gp_passthrough_mask(&self) -> &[u32; 8];

    fn shader_stage(&self) -> Stage;

    fn start_address(&self) -> u32;

    fn is_proprietary_driver(&self) -> bool;

    fn mesh_registers(&self) -> &[u32; 3];

    fn mesh_primitive_header(&self) -> &ProgramHeader;

    fn caches_mut(&mut self) -> &mut EnvironmentCaches;
}
