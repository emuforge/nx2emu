//! `video_core/renderer_vulkan/present/filters` (.h,.cpp) (upstream reference).
//!
//! Left out: every scaling filter but the default one (filters.cpp:31-98).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: Copyright 2024 Torzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use ash::vk;

use super::util::create_bilinear_sampler;
use super::window_adapt_pass::WindowAdaptPass;
use crate::renderer_vulkan::vk_shader_util::build_shader;
use crate::vulkan_common::vulkan_device::Device;

/// `VULKAN_PRESENT_FRAG_SPV`, from `shaders/vulkan_present.frag`.
const VULKAN_PRESENT_FRAG_SPV: &[u8] = include_bytes!("shaders/vulkan_present.frag.spv");

/// The words of a SPIR-V file.
pub(super) fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect()
}

#[must_use]
pub fn make_bilinear(device: &Device, frame_format: vk::Format) -> Box<WindowAdaptPass> {
    Box::new(WindowAdaptPass::new(
        device,
        frame_format,
        create_bilinear_sampler(device, vk::SamplerAddressMode::CLAMP_TO_BORDER),
        build_shader(device, &words(VULKAN_PRESENT_FRAG_SPV)),
    ))
}
