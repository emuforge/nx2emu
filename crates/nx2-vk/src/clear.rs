//! Clears of colour and depth targets.
//!
//! A clear that writes whole pixels is the load operation of an empty rendering. One that writes only some channels, or
//! only some bits of the stencil, is a triangle with a write mask.

use ash::vk;

use nx2_types::QuickMap;

use crate::encode::On;
use crate::format::{Colour, Numbers};
use crate::gpu::{Error, Gpu, Named};
use crate::record::Recorder;
use crate::regs::Rect;
use crate::targets::Target;

const VERTEX: &[u8] = include_bytes!("../shaders/clear.vert.spv");
const FLOAT: &[u8] = include_bytes!("../shaders/clear_float.frag.spv");
const SINT: &[u8] = include_bytes!("../shaders/clear_sint.frag.spv");
const UINT: &[u8] = include_bytes!("../shaders/clear_uint.frag.spv");

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    /// The channels, a bit each.
    Colour(Colour, u32),
    /// The stencil of a target of this format.
    Stencil(vk::Format),
}

/// The pipelines for clears of a part of a pixel.
#[derive(Default)]
pub struct Pipelines {
    layout: vk::PipelineLayout,
    list: QuickMap<Kind, vk::Pipeline>,
}

/// Which layers and pixels a clear writes.
#[derive(Clone, Copy, Debug)]
pub struct Area {
    pub first: u32,
    pub layers: u32,
    pub rect: Rect,
}

impl Area {
    fn vulkan(&self) -> vk::Rect2D {
        self.rect.vulkan()
    }
}

/// The value of a colour clear for Vulkan. The registers' bits are taken as they are: a float for normalized and float
/// formats, and an integer for integer formats. the upstream reference makes integers from a float there instead.
fn value(bits: [u32; 4]) -> vk::ClearValue {
    vk::ClearValue { color: vk::ClearColorValue { uint32: bits } }
}

/// What a rendering of its own draws to. The views live until the commands are done, their images are in the layouts that are
/// named here, and the area is inside of them.
#[derive(Clone, Copy)]
pub struct To {
    pub area: vk::Rect2D,
    pub layers: u32,
    pub colour: Option<vk::RenderingAttachmentInfo<'static>>,
    pub depth: Option<vk::RenderingAttachmentInfo<'static>>,
    pub stencil: Option<vk::RenderingAttachmentInfo<'static>>,
}

/// Opens a rendering, lets `draw` record, and closes it.
pub fn render(
    recorder: &mut Recorder,
    to: To,
    draw: impl FnOnce(&mut On) + Send + 'static,
) -> Result<(), Error> {
    recorder.push(move |on| {
        let mut info = vk::RenderingInfo::default().render_area(to.area).layer_count(to.layers);
        let colour = to.colour.as_slice();
        info = info.color_attachments(colour);
        if let Some(depth) = &to.depth {
            info = info.depth_attachment(depth);
        }
        if let Some(stencil) = &to.stencil {
            info = info.stencil_attachment(stencil);
        }
        // SAFETY: what `To` promises. `draw` records only draws, so that the rendering is closed as it was opened.
        unsafe {
            on.gpu.device.cmd_begin_rendering(on.commands, &info);
            draw(on);
            on.gpu.device.cmd_end_rendering(on.commands);
        }
    })
}

/// Clears a colour target. `channels` has a bit for each of red, green, blue and alpha.
pub fn colour(
    recorder: &mut Recorder,
    pipelines: &mut Pipelines,
    target: &mut Target,
    format: Colour,
    area: Area,
    channels: u32,
    bits: [u32; 4],
) -> Result<(), Error> {
    let layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
    target.set_layout(recorder, layout)?;
    let attachment = vk::RenderingAttachmentInfo::default()
        .image_layout(layout)
        .store_op(vk::AttachmentStoreOp::STORE);
    if channels == 0xf {
        let colour = attachment
            .image_view(target.view(recorder, format.view, area.first, area.layers)?)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .clear_value(value(bits));
        let to = To {
            area: area.vulkan(),
            layers: area.layers,
            colour: Some(colour),
            depth: None,
            stencil: None,
        };
        return render(recorder, to, |_| {});
    }
    let pipeline = pipelines.get(&recorder.gpu, Kind::Colour(format, channels))?;
    let bytes: Vec<u8> = bits.iter().flat_map(|word| word.to_ne_bytes()).collect();
    let pipeline_layout = pipelines.layout;
    for layer in area.first..area.first + area.layers {
        let colour = attachment
            .image_view(target.view(recorder, format.view, layer, 1)?)
            .load_op(vk::AttachmentLoadOp::LOAD);
        let rect = area.vulkan();
        let to = To { area: rect, layers: 1, colour: Some(colour), depth: None, stencil: None };
        let bytes = bytes.clone();
        render(recorder, to, move |on| {
            // SAFETY: the pipeline is for this format, and its layout has these 16 bytes for the pixel shader.
            unsafe {
                draw(on, pipeline, rect);
                on.gpu.device.cmd_push_constants(
                    on.commands,
                    pipeline_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    &bytes,
                );
                on.gpu.device.cmd_draw(on.commands, 3, 1, 0, 0);
            }
        })?;
    }
    Ok(())
}

/// Binds a pipeline with the area as its viewport.
///
/// # Safety
/// A rendering is open in the commands that fits the pipeline.
unsafe fn draw(on: &On, pipeline: vk::Pipeline, rect: vk::Rect2D) {
    let (device, commands) = (&on.gpu.device, on.commands);
    let viewport = vk::Viewport {
        x: rect.offset.x as f32,
        y: rect.offset.y as f32,
        width: rect.extent.width as f32,
        height: rect.extent.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    // SAFETY: the caller's promise. Viewport and scissor are dynamic in all pipelines of this file.
    unsafe {
        device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.cmd_set_viewport(commands, 0, &[viewport]);
        device.cmd_set_scissor(commands, 0, &[rect]);
    }
}

/// Clears a depth target: the depth, and the bits of the stencil that a mask names.
pub fn depth(
    recorder: &mut Recorder,
    pipelines: &mut Pipelines,
    target: &mut Target,
    area: Area,
    depth: Option<f32>,
    stencil: Option<(u32, u32)>,
) -> Result<(), Error> {
    let format = target.shape.format;
    let aspects = crate::format::aspects(format);
    let depth = depth.filter(|_| aspects.contains(vk::ImageAspectFlags::DEPTH));
    let stencil =
        stencil.filter(|&(_, mask)| aspects.contains(vk::ImageAspectFlags::STENCIL) && mask != 0);
    if depth.is_none() && stencil.is_none() {
        return Ok(());
    }
    let layout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    target.set_layout(recorder, layout)?;
    let whole_stencil = stencil.filter(|&(_, mask)| mask == 0xff).map(|(value, _)| value);
    let attachment = |view, clear: bool| {
        let value = vk::ClearDepthStencilValue {
            depth: depth.unwrap_or(0.0).clamp(0.0, 1.0),
            stencil: whole_stencil.unwrap_or(0),
        };
        vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(layout)
            .load_op(if clear { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD })
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { depth_stencil: value })
    };
    let with = |has| aspects.contains(has);
    if depth.is_some() || whole_stencil.is_some() {
        let view = target.view(recorder, format, area.first, area.layers)?;
        let of_depth = attachment(view, depth.is_some());
        let of_stencil = attachment(view, whole_stencil.is_some());
        let to = To {
            area: area.vulkan(),
            layers: area.layers,
            colour: None,
            depth: with(vk::ImageAspectFlags::DEPTH).then_some(of_depth),
            stencil: with(vk::ImageAspectFlags::STENCIL).then_some(of_stencil),
        };
        render(recorder, to, |_| {})?;
    }
    let Some((value, mask)) = stencil.filter(|&(_, mask)| mask != 0xff) else {
        return Ok(());
    };
    // The area may have been written just now, in a rendering of its own.
    target.set_layout(recorder, layout)?;
    let pipeline = pipelines.get(&recorder.gpu, Kind::Stencil(format))?;
    for layer in area.first..area.first + area.layers {
        let view = target.view(recorder, format, layer, 1)?;
        let both = attachment(view, false);
        let rect = area.vulkan();
        let to = To {
            area: rect,
            layers: 1,
            colour: None,
            depth: with(vk::ImageAspectFlags::DEPTH).then_some(both),
            stencil: Some(both),
        };
        render(recorder, to, move |on| {
            let faces = vk::StencilFaceFlags::FRONT_AND_BACK;
            // SAFETY: the pipeline is for this format, and has the reference and the write mask as dynamic state.
            unsafe {
                draw(on, pipeline, rect);
                let (device, commands) = (&on.gpu.device, on.commands);
                device.cmd_set_stencil_reference(commands, faces, value);
                device.cmd_set_stencil_write_mask(commands, faces, mask);
                device.cmd_draw(commands, 3, 1, 0, 0);
            }
        })?;
    }
    Ok(())
}

/// The words of a shader file.
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect()
}

impl Pipelines {
    fn get(&mut self, gpu: &Gpu, kind: Kind) -> Result<vk::Pipeline, Error> {
        if let Some(&pipeline) = self.list.get(&kind) {
            return Ok(pipeline);
        }
        if self.layout == vk::PipelineLayout::null() {
            let constants = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .size(16)];
            let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&constants);
            // SAFETY: 16 bytes are less than what every card allows.
            self.layout = unsafe { gpu.device.create_pipeline_layout(&info, None) }
                .named("vkCreatePipelineLayout")?;
        }
        let vertex = words(VERTEX);
        let fragment = match kind {
            Kind::Colour(Colour { numbers: Numbers::Float, .. }, _) => words(FLOAT),
            Kind::Colour(Colour { numbers: Numbers::Sint, .. }, _) => words(SINT),
            Kind::Colour(Colour { numbers: Numbers::Uint, .. }, _) => words(UINT),
            Kind::Stencil(_) => Vec::new(),
        };
        let mut modules = Vec::new();
        let mut made = Ok(());
        for code in [&vertex, &fragment] {
            if !code.is_empty() {
                let info = vk::ShaderModuleCreateInfo::default().code(code);
                // SAFETY: the shaders are ours, and spirv-val passes them.
                match unsafe { gpu.device.create_shader_module(&info, None) } {
                    Ok(module) => modules.push(module),
                    Err(why) => made = Err(Error::Call("vkCreateShaderModule", why)),
                }
            }
        }
        let made = made.and_then(|()| self.build(gpu, kind, &modules));
        for module in modules {
            // SAFETY: a pipeline does not need its modules once it is made.
            unsafe { gpu.device.destroy_shader_module(module, None) };
        }
        let pipeline = made?;
        self.list.insert(kind, pipeline);
        Ok(pipeline)
    }

    fn build(
        &self,
        gpu: &Gpu,
        kind: Kind,
        modules: &[vk::ShaderModule],
    ) -> Result<vk::Pipeline, Error> {
        use vk::DynamicState as D;
        let stages: Vec<_> = modules
            .iter()
            .zip([vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT])
            .map(|(&module, stage)| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(stage)
                    .module(module)
                    .name(c"main")
            })
            .collect();
        let input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport =
            vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let replace = vk::StencilOpState::default()
            .pass_op(vk::StencilOp::REPLACE)
            .compare_op(vk::CompareOp::ALWAYS)
            .compare_mask(0xff);
        let test = vk::PipelineDepthStencilStateCreateInfo::default()
            .stencil_test_enable(matches!(kind, Kind::Stencil(_)))
            .front(replace)
            .back(replace);
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let mut blends = Vec::new();
        let mut formats = Vec::new();
        let mut dynamic = vec![D::VIEWPORT, D::SCISSOR];
        match kind {
            Kind::Colour(colour, channels) => {
                formats.push(colour.view);
                blends.push(
                    vk::PipelineColorBlendAttachmentState::default()
                        .color_write_mask(vk::ColorComponentFlags::from_raw(channels)),
                );
            }
            Kind::Stencil(format) => {
                if crate::format::aspects(format).contains(vk::ImageAspectFlags::DEPTH) {
                    rendering = rendering.depth_attachment_format(format);
                }
                rendering = rendering.stencil_attachment_format(format);
                dynamic.extend([D::STENCIL_REFERENCE, D::STENCIL_WRITE_MASK]);
            }
        }
        let mut rendering = rendering.color_attachment_formats(&formats);
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&test)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(self.layout)
            .push_next(&mut rendering)];
        // SAFETY: everything that `info` points to lives until the call returns, and the formats can be drawn to.
        let made =
            unsafe { gpu.device.create_graphics_pipelines(vk::PipelineCache::null(), &info, None) };
        made.map(|list| list[0]).map_err(|(_, why)| Error::Call("vkCreateGraphicsPipelines", why))
    }

    /// Destroys them. The card is done with them.
    pub fn close(&mut self, gpu: &Gpu) {
        for (_, pipeline) in self.list.drain() {
            // SAFETY: the caller has waited for the card.
            unsafe { gpu.device.destroy_pipeline(pipeline, None) };
        }
        // SAFETY: as above. Null is allowed.
        unsafe { gpu.device.destroy_pipeline_layout(self.layout, None) };
        self.layout = vk::PipelineLayout::null();
    }
}
