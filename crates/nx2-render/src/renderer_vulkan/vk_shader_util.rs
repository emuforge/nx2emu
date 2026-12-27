// SPDX-License-Identifier: GPL-2.0-or-later

//! `video_core/renderer_vulkan/vk_shader_util` (.h and.cpp) (upstream reference).

use ash::vk;

use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_wrapper as vkw;

pub fn build_shader(device: &Device, code: &[u32]) -> vkw::ShaderModule {
    device
        .get_logical()
        .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code))
        .expect("vkCreateShaderModule")
}

/// A guest program's module, named after its hash for attached debugging tools and, with RADV's GPU hang report on,
/// carrying the hash in its SPIR-V (`name_spirv_program`).
pub fn build_guest_shader(device: &Device, code: &[u32], hash: u64) -> vkw::ShaderModule {
    let module = if device.has_radv_hang_report() {
        build_shader(device, &name_spirv_program(code, hash))
    } else {
        build_shader(device, code)
    };
    if device.has_debugging_tool_attached() {
        module.set_object_name_ext(&format!("Shader {hash:016x}"));
    }
    module
}

/// The module with OpSourceExtension "reference <hash>" first in its debug section, so a driver's copy of the SPIR-V (RADV's
/// GPU hang report keeps the bound pipelines') names the program.
#[must_use]
pub fn name_spirv_program(code: &[u32], hash: u64) -> Vec<u32> {
    // Opcodes of the instructions that must come before the debug section.
    const PREAMBLE_OPS: [u32; 7] = [
        17,  // OpCapability
        10,  // OpExtension
        11,  // OpExtInstImport
        14,  // OpMemoryModel
        15,  // OpEntryPoint
        16,  // OpExecutionMode
        331, // OpExecutionModeId
    ];
    const OP_SOURCE_EXTENSION: u32 = 4;
    const HEADER_WORDS: usize = 5;

    let mut at = HEADER_WORDS;
    while at < code.len() && PREAMBLE_OPS.contains(&(code[at] & 0xffff)) {
        let word_count = code[at] >> 16;
        if word_count == 0 {
            return code.to_vec();
        }
        at += word_count as usize;
    }
    if at > code.len() {
        return code.to_vec();
    }
    let text = format!("nx2emu {hash:016x}");
    // The literal string is nul-terminated and padded to whole words.
    let string_words = text.len() / 4 + 1;
    let mut instruction = vec![0u32; 1 + string_words];
    instruction[0] = ((instruction.len() as u32) << 16) | OP_SOURCE_EXTENSION;
    for (index, byte) in text.bytes().enumerate() {
        instruction[1 + index / 4] |= u32::from(byte) << (index % 4 * 8);
    }

    let mut named = Vec::with_capacity(code.len() + instruction.len());
    named.extend_from_slice(&code[..at]);
    named.extend_from_slice(&instruction);
    named.extend_from_slice(&code[at..]);
    named
}
