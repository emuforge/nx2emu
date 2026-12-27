//! `video_core/renderer_vulkan/vk_render_pass_cache` (.h and.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use std::sync::{Arc, Mutex};

use ash::vk;

use crate::renderer_vulkan::FastHashMap;
use crate::renderer_vulkan::maxwell_to_vk::surface_format;
use crate::surface::{PixelFormat, SurfaceType};
use crate::vulkan_common::vulkan_device::{Device, FormatType};
use crate::vulkan_common::vulkan_wrapper::RenderPass;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RenderPassKey {
    pub color_formats: [PixelFormat; 8],
    pub depth_format: PixelFormat,
    pub samples: vk::SampleCountFlags,
    pub resolve_color: bool,
    pub resolve_depth_stencil: bool,
    pub color_clear_mask: u32,
    pub depth_stencil_clear: bool,
    pub color_discard_mask: u32,
    pub depth_stencil_discard: bool,
}

const fn get_surface_type(format: PixelFormat) -> SurfaceType {
    match format {
        // Depth formats
        PixelFormat::D16_UNORM | PixelFormat::D32_FLOAT | PixelFormat::X8_D24_UNORM => {
            SurfaceType::Depth
        }

        // Stencil formats
        PixelFormat::S8_UINT => SurfaceType::Stencil,

        // Depth+Stencil formats
        PixelFormat::D24_UNORM_S8_UINT
        | PixelFormat::S8_UINT_D24_UNORM
        | PixelFormat::D32_FLOAT_S8_UINT => SurfaceType::DepthStencil,

        // Everything else is a color texture
        _ => SurfaceType::ColorTexture,
    }
}

fn attachment_description(
    device: &Device,
    format: PixelFormat,
    samples: vk::SampleCountFlags,
    load_op: vk::AttachmentLoadOp,
    store_op: vk::AttachmentStoreOp,
) -> vk::AttachmentDescription {
    let surface_type = get_surface_type(format);
    let has_stencil = matches!(surface_type, SurfaceType::DepthStencil | SurfaceType::Stencil);

    vk::AttachmentDescription {
        flags: vk::AttachmentDescriptionFlags::empty(),
        format: surface_format(device, FormatType::Optimal, true, format).format,
        samples,
        load_op,
        store_op,
        stencil_load_op: if has_stencil { load_op } else { vk::AttachmentLoadOp::DONT_CARE },
        stencil_store_op: if has_stencil { store_op } else { vk::AttachmentStoreOp::DONT_CARE },
        initial_layout: vk::ImageLayout::GENERAL,
        final_layout: vk::ImageLayout::GENERAL,
    }
}

struct ResolveAspects {
    depth: bool,
    stencil: bool,
}

struct ResolveModes {
    depth: vk::ResolveModeFlags,
    stencil: vk::ResolveModeFlags,
}

const fn get_resolve_aspects(format: PixelFormat) -> ResolveAspects {
    let surface_type = get_surface_type(format);
    ResolveAspects {
        depth: matches!(surface_type, SurfaceType::Depth | SurfaceType::DepthStencil),
        stencil: matches!(surface_type, SurfaceType::Stencil | SurfaceType::DepthStencil),
    }
}

fn pick_resolve_modes(device: &Device, format: PixelFormat) -> ResolveModes {
    const MODE: vk::ResolveModeFlags = vk::ResolveModeFlags::SAMPLE_ZERO;

    let aspects = get_resolve_aspects(format);
    let depth_mode_supported = device.get_depth_resolve_modes().intersects(MODE);
    let stencil_mode_supported = device.get_stencil_resolve_modes().intersects(MODE);

    let mut modes =
        ResolveModes { depth: vk::ResolveModeFlags::NONE, stencil: vk::ResolveModeFlags::NONE };
    if aspects.depth && depth_mode_supported {
        modes.depth = MODE;
    }
    if aspects.stencil && stencil_mode_supported {
        modes.stencil = MODE;
    }
    if modes.depth == modes.stencil || device.supports_independent_resolve_none() {
        return modes;
    }
    if modes.depth != vk::ResolveModeFlags::NONE && stencil_mode_supported {
        modes.stencil = MODE;
    } else if modes.stencil != vk::ResolveModeFlags::NONE && depth_mode_supported {
        modes.depth = MODE;
    }
    modes
}

#[must_use]
pub fn supports_depth_stencil_resolve(device: &Device, depth_format: PixelFormat) -> bool {
    if depth_format == PixelFormat::Invalid || !device.is_khr_depth_stencil_resolve_supported() {
        return false;
    }
    let aspects = get_resolve_aspects(depth_format);
    if !aspects.depth && !aspects.stencil {
        return false;
    }
    let modes = pick_resolve_modes(device, depth_format);
    if (aspects.depth && modes.depth == vk::ResolveModeFlags::NONE)
        || (aspects.stencil && modes.stencil == vk::ResolveModeFlags::NONE)
    {
        return false;
    }
    modes.depth == modes.stencil || device.supports_independent_resolve_none()
}

/// A clone is a handle to the same cache: the scheduler has one, as it cannot refer to the rasterizer's.
#[derive(Clone)]
pub struct RenderPassCache {
    device: Arc<Device>,
    cache: Arc<Mutex<FastHashMap<RenderPassKey, RenderPass>>>,
}

impl RenderPassCache {
    #[must_use]
    pub fn new(device: &Arc<Device>) -> Self {
        Self { device: Arc::clone(device), cache: Arc::default() }
    }

    #[must_use]
    pub fn get(&self, key: &RenderPassKey) -> vk::RenderPass {
        let mut cache = self.cache.lock().expect("the render pass cache");
        **cache.entry(*key).or_insert_with(|| create_render_pass(&self.device, key))
    }
}

/// What `RenderPassCache::Get` does for a new key
fn create_render_pass(device: &Device, key: &RenderPassKey) -> RenderPass {
    const UNUSED: vk::AttachmentReference = vk::AttachmentReference {
        attachment: vk::ATTACHMENT_UNUSED,
        layout: vk::ImageLayout::GENERAL,
    };
    const fn reference(attachment: u32) -> vk::AttachmentReference {
        vk::AttachmentReference { attachment, layout: vk::ImageLayout::GENERAL }
    }

    let mut descriptions: Vec<vk::AttachmentDescription> = Vec::new();
    let mut references = [UNUSED; 8];
    let mut num_attachments = 0;
    let mut num_colors = 0;
    for (index, &format) in key.color_formats.iter().enumerate() {
        if format != PixelFormat::Invalid {
            references[index] = reference(num_colors);
            let load_op = if key.color_clear_mask & (1 << index) != 0 {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            };
            let store_op = if key.color_discard_mask & (1 << index) != 0 {
                vk::AttachmentStoreOp::DONT_CARE
            } else {
                vk::AttachmentStoreOp::STORE
            };
            descriptions.push(attachment_description(
                device,
                format,
                key.samples,
                load_op,
                store_op,
            ));
            num_attachments = index + 1;
            num_colors += 1;
        }
    }
    let has_depth = key.depth_format != PixelFormat::Invalid;
    let mut depth_reference = vk::AttachmentReference::default();
    if has_depth {
        depth_reference = reference(num_colors);
        let depth_load_op = if key.depth_stencil_clear {
            vk::AttachmentLoadOp::CLEAR
        } else {
            vk::AttachmentLoadOp::LOAD
        };
        let depth_store_op = if key.depth_stencil_discard {
            vk::AttachmentStoreOp::DONT_CARE
        } else {
            vk::AttachmentStoreOp::STORE
        };
        descriptions.push(attachment_description(
            device,
            key.depth_format,
            key.samples,
            depth_load_op,
            depth_store_op,
        ));
    }
    let resolve_description = |format: PixelFormat| vk::AttachmentDescription {
        initial_layout: vk::ImageLayout::UNDEFINED,
        ..attachment_description(
            device,
            format,
            vk::SampleCountFlags::TYPE_1,
            vk::AttachmentLoadOp::DONT_CARE,
            vk::AttachmentStoreOp::STORE,
        )
    };
    let mut resolve_references = [vk::AttachmentReference::default(); 8];
    let do_resolve_color =
        key.resolve_color && key.samples != vk::SampleCountFlags::TYPE_1 && num_colors > 0;
    if do_resolve_color {
        for (index, &format) in key.color_formats.iter().enumerate() {
            resolve_references[index] = UNUSED;
            if format != PixelFormat::Invalid {
                resolve_references[index] = reference(descriptions.len() as u32);
                descriptions.push(resolve_description(format));
            }
        }
    }
    let do_resolve_depth_stencil = key.resolve_depth_stencil
        && has_depth
        && key.samples != vk::SampleCountFlags::TYPE_1
        && supports_depth_stencil_resolve(device, key.depth_format);
    let mut depth_resolve_reference = vk::AttachmentReference::default();
    if do_resolve_depth_stencil {
        depth_resolve_reference = reference(descriptions.len() as u32);
        descriptions.push(resolve_description(key.depth_format));
    }
    let mut subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&references[..num_attachments]);
    if do_resolve_color {
        subpass = subpass.resolve_attachments(&resolve_references[..num_attachments]);
    }
    if has_depth {
        subpass = subpass.depth_stencil_attachment(&depth_reference);
    }
    let dependency = vk::SubpassDependency {
        // Current subpass
        src_subpass: 0,
        // Same subpass (self-dependency)
        dst_subpass: 0,
        src_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
            | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
        dst_stage_mask: vk::PipelineStageFlags::FRAGMENT_SHADER,
        src_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        dst_access_mask: vk::AccessFlags::SHADER_READ,
        dependency_flags: vk::DependencyFlags::BY_REGION,
    };

    if device.is_khr_create_render_pass2_supported() {
        let descriptions2: Vec<vk::AttachmentDescription2<'_>> = descriptions
            .iter()
            .map(|description| {
                vk::AttachmentDescription2::default()
                    .flags(description.flags)
                    .format(description.format)
                    .samples(description.samples)
                    .load_op(description.load_op)
                    .store_op(description.store_op)
                    .stencil_load_op(description.stencil_load_op)
                    .stencil_store_op(description.stencil_store_op)
                    .initial_layout(description.initial_layout)
                    .final_layout(description.final_layout)
            })
            .collect();
        let promote = |reference: vk::AttachmentReference| {
            vk::AttachmentReference2::default()
                .attachment(reference.attachment)
                .layout(reference.layout)
        };
        let references2 = references.map(promote);
        let resolve_references2 = resolve_references.map(promote);
        let depth_reference2 = promote(depth_reference);
        let depth_resolve_reference2 = promote(depth_resolve_reference);
        let resolve_modes = pick_resolve_modes(device, key.depth_format);
        let mut depth_stencil_resolve = vk::SubpassDescriptionDepthStencilResolve::default()
            .depth_resolve_mode(resolve_modes.depth)
            .stencil_resolve_mode(resolve_modes.stencil)
            .depth_stencil_resolve_attachment(&depth_resolve_reference2);
        let mut subpass2 = vk::SubpassDescription2::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&references2[..num_attachments]);
        if do_resolve_color {
            subpass2 = subpass2.resolve_attachments(&resolve_references2[..num_attachments]);
        }
        if has_depth {
            subpass2 = subpass2.depth_stencil_attachment(&depth_reference2);
        }
        if do_resolve_depth_stencil {
            subpass2 = subpass2.push_next(&mut depth_stencil_resolve);
        }
        let dependency2 = vk::SubpassDependency2::default()
            .src_subpass(dependency.src_subpass)
            .dst_subpass(dependency.dst_subpass)
            .src_stage_mask(dependency.src_stage_mask)
            .dst_stage_mask(dependency.dst_stage_mask)
            .src_access_mask(dependency.src_access_mask)
            .dst_access_mask(dependency.dst_access_mask)
            .dependency_flags(dependency.dependency_flags);
        return device
            .get_logical()
            .create_render_pass2(
                &vk::RenderPassCreateInfo2::default()
                    .attachments(&descriptions2)
                    .subpasses(std::slice::from_ref(&subpass2))
                    .dependencies(std::slice::from_ref(&dependency2)),
            )
            .expect("vkCreateRenderPass2");
    }

    device
        .get_logical()
        .create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&descriptions)
                .subpasses(std::slice::from_ref(&subpass))
                .dependencies(std::slice::from_ref(&dependency)),
        )
        .expect("vkCreateRenderPass")
}
