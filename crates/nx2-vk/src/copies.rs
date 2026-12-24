//! The blits of the 2D class.
//!
//! A blit is a draw into the destination, so that formats are converted and the source is scaled. One between images of the
//! same format that does not scale is a copy, which keeps every bit. When neither image has something that memory does not
//! have, such a copy goes from memory to memory, and no image is made for it: programs copy the blocks of compressed
//! textures as large pixels. The registers are those of `cl902d.h` in open-gpu-doc.
//!
//! `SET_PIXELS_FROM_MEMORY_SRC_X0` says where in the source the first pixel is taken from, and `DU_DX` how far the next one
//! is from there. With the origin in the corner, 0 is the left edge of the first texel: Mesa's `nv50_blit_eng2d` adds half
//! a pixel of the destination there to get the middle of the samples. With the origin in the centre the first pixel begins
//! at that place, which is Lichii's reading.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use ash::vk;
use nx2_gpu::EngineState;
use nx2_types::GpuVa;

use crate::Inner;
use crate::format::{self, Colour, Numbers};
use crate::gpu::{Error, Gpu, Named};
use crate::record::Recorder;
use crate::regs::{Rect, Regs};
use crate::sparse::Place;
use crate::targets::{self, Shape, View};
use crate::tiles::{self, Tiles};

const VERTEX: &[u8] = include_bytes!("../shaders/clear.vert.spv");
const FLOAT: &[u8] = include_bytes!("../shaders/blit_float.frag.spv");
const SINT: &[u8] = include_bytes!("../shaders/blit_sint.frag.spv");
const UINT: &[u8] = include_bytes!("../shaders/blit_uint.frag.spv");

/// One pixel in the numbers of the registers.
const ONE: i64 = 1 << 32;
/// Bytes of the push constants of a blit.
const CONSTANTS: u32 = 52;

/// The pipelines for blits.
#[derive(Default)]
pub struct Copies {
    sampler: vk::Sampler,
    set: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    list: HashMap<(vk::Format, Numbers), vk::Pipeline>,
}

/// An image of the 2D class.
struct Surface {
    at: GpuVa,
    format: u32,
    size: [u32; 2],
    /// Slices, when it is a volume.
    depth: u32,
    slice: u32,
    tiles: Tiles,
}

/// What a blit does: the registers from `SET_DST_FORMAT` on.
struct Blit {
    from: Surface,
    to: Surface,
    is_linear: bool,
    /// The first pixel, which can be outside of the destination.
    first: [i64; 2],
    /// The pixels that are written.
    area: Rect,
    /// Where the first pixel is taken from, with 0 at the edge of the first texel, and how far the next one is from there.
    start: [i64; 2],
    step: [i64; 2],
}

/// A surface and where it is.
struct Side {
    shape: Shape,
    place: Arc<Place>,
    /// The layer or slice.
    layer: u32,
    name: (u32, GpuVa),
}

/// A part of an image that a surface is.
#[derive(Clone, Copy)]
struct Part {
    index: targets::Index,
    level: u32,
    /// The layer or slice.
    layer: u32,
}

/// A rectangle of bytes in a slice of memory.
struct Bytes<'a> {
    side: &'a Side,
    /// The bytes in front of it in a row, and the rows above it.
    x: u32,
    y: u32,
}

impl Surface {
    fn read(regs: Regs<'_>, base: usize, slice: u32) -> Self {
        let blocks = regs.get(base + 8);
        let is_linear = regs.get(base + 4) & 1 != 0;
        let tiles = if is_linear {
            Tiles { pitch: regs.get(base + 0x14), ..Tiles::default() }
        } else {
            Tiles { height: blocks >> 4 & 7, depth: blocks >> 8 & 7, ..Tiles::default() }
        };
        Self {
            at: regs.address(base + 0x20),
            format: regs.get(base) & 0xff,
            size: [regs.get(base + 0x18), regs.get(base + 0x1c)],
            depth: if is_linear { 1 } else { regs.get(base + 0xc).max(1) },
            slice,
            tiles,
        }
    }
}

impl Bytes<'_> {
    /// The bytes of a row, the rows and the slice, and how they lie in memory.
    fn layout(&self) -> ([u32; 3], Tiles) {
        let (row, rows, tiles) = self.side.shape.rows(0);
        ([row, rows, self.side.layer], tiles)
    }

    /// The whole GOBs around the rectangle, and the bytes of memory from the first to the last of them.
    fn around(&self, [wide, high]: [u32; 2]) -> (tiles::Rect, Range<u64>) {
        let (sizes, tiles) = self.layout();
        let (right, bottom) = (self.x + wide, self.y + high);
        if tiles.pitch != 0 {
            let at = |y: u32, x: u32| u64::from(y) * u64::from(tiles.pitch) + u64::from(x);
            let rect = tiles::Rect { x: self.x..right, y: self.y..bottom };
            return (rect, at(self.y, self.x)..at(bottom - 1, right));
        }
        let rect = tiles::Rect {
            x: self.x & !63..right.next_multiple_of(64).min(sizes[0]),
            y: self.y & !7..bottom.next_multiple_of(8).min(sizes[1]),
        };
        let runs = tiles.runs(sizes, &rect);
        let span = runs[0].start..runs[runs.len() - 1].end;
        (rect, span)
    }
}

impl Blit {
    fn read(regs: Regs<'_>) -> Self {
        let from = Surface::read(regs, 0x230, 0);
        let to = Surface::read(regs, 0x200, regs.get(0x210));
        let mode = regs.get(0x88c);
        let pair = |at: usize| [regs.get(at), regs.get(at + 4)];
        let first = pair(0x8b0).map(|at| i64::from(at.cast_signed()));
        let size = pair(0x8b8).map(|size| i64::from(size.cast_signed()));
        let fixed =
            |at| (u64::from(regs.get(at + 4)) << 32 | u64::from(regs.get(at))).cast_signed();
        let step = [fixed(0x8c0), fixed(0x8c8)];
        let mut start = [fixed(0x8d0), fixed(0x8d8)];
        if mode & 1 == 0 {
            start = [0, 1].map(|axis| start[axis].wrapping_add(step[axis] >> 1));
        }
        let within = |axis: usize, most: u32| {
            [first[axis], first[axis] + size[axis]].map(|at| at.clamp(0, most.into()) as u32)
        };
        let ([left, right], [top, bottom]) = (within(0, to.size[0]), within(1, to.size[1]));
        let mut area = Rect { left, top, right, bottom };
        if regs.get(0x290) & 1 != 0 {
            let [left, top] = pair(0x280);
            let [width, height] = pair(0x288);
            let (right, bottom) = (left.saturating_add(width), top.saturating_add(height));
            area = area.and(Rect { left, top, right, bottom });
        }
        Self { from, to, is_linear: mode >> 4 & 1 != 0, first, area, start, step }
    }

    /// The texel that the first pixel of the area is, when texels go to pixels one to one and all of them exist.
    fn one_to_one(&self) -> Option<[u32; 2]> {
        let mut texel = [0; 2];
        let first = [self.area.left, self.area.top];
        let size = [self.area.width(), self.area.height()];
        for axis in 0..2 {
            // A filter changes nothing in the middle of a texel only.
            let is_middle = self.start[axis] & (ONE - 1) == ONE / 2;
            if self.step[axis] != ONE || self.is_linear && !is_middle {
                return None;
            }
            let at = (self.start[axis] >> 32) + i64::from(first[axis]) - self.first[axis];
            texel[axis] = u32::try_from(at).ok()?;
            if texel[axis].checked_add(size[axis])? > self.from.size[axis] {
                return None;
            }
        }
        Some(texel)
    }

    /// For the shader.
    fn constants(&self) -> Vec<u8> {
        let half = if self.is_linear { ONE / 2 } else { 0 };
        let start = self.start.map(|start| start.wrapping_sub(half));
        let low = |pair: [i64; 2]| pair.map(|it| it as u32);
        let high = |pair: [i64; 2]| pair.map(|it| (it >> 32) as u32);
        let last = self.from.size.map(|size| size - 1);
        [low(self.first), last, low(start), high(start), low(self.step), high(self.step)]
            .concat()
            .into_iter()
            .chain([u32::from(self.is_linear)])
            .flat_map(u32::to_ne_bytes)
            .collect()
    }
}

impl Inner {
    /// Does the blit that the registers of the 2D class name. `false`, with a line in the log, when it is one that is not
    /// supported.
    pub fn blit(&mut self, state: &dyn EngineState) -> Result<bool, Error> {
        let regs = Regs(state.registers());
        let operation = regs.get(0x2ac) & 7;
        if operation != 3 {
            return self.no_blit(&format!("with operation {operation}"));
        }
        if regs.get(0x29c) & 1 != 0 {
            return self.no_blit("with a colour key");
        }
        let blit = Blit::read(regs);
        if blit.from.size.contains(&0) || blit.area.is_empty() {
            return Ok(true);
        }
        let Some(from) = self.colour_format(blit.from.format) else { return Ok(false) };
        let Some(to) = self.colour_format(blit.to.format) else { return Ok(false) };
        if from.numbers != to.numbers {
            return self.no_blit("between integers and other numbers");
        }
        let Some(source) = self.side(state, &blit.from, from)? else { return Ok(false) };
        let Some(target) = self.side(state, &blit.to, to)? else { return Ok(false) };
        let texel = blit.one_to_one().filter(|_| from == to);
        if let Some([x, y]) = texel
            && !self.is_drawn(&source)
            && !self.is_drawn(&target)
        {
            let one = format::pixel_bytes(from.image, vk::ImageAspectFlags::COLOR);
            let area = blit.area;
            return self
                .copy_bytes(
                    &Bytes { side: &source, x: x * one, y },
                    &Bytes { side: &target, x: area.left * one, y: area.top },
                    [area.width() * one, area.height()],
                )
                .map(|()| true);
        }
        let Some(source) = self.part(&source, None)? else { return Ok(false) };
        let Some(target) = self.part(&target, Some(blit.area))? else { return Ok(false) };
        // The way of the target to memory can have been over the source.
        self.refresh(source.index, false)?;
        if source.index == target.index
            && (source.level, source.layer) == (target.level, target.layer)
        {
            return self.no_blit("inside of one image");
        }
        if texel.is_none() && self.targets.target(source.index).shape.volume {
            return self.no_blit("that scales a volume");
        }
        self.drawn_to(target.index);
        match texel {
            Some(texel) => self.copy_texels(&blit, source, target, texel)?,
            None => self.draw_blit(&blit, [from, to], source, target)?,
        }
        Ok(true)
    }

    fn no_blit(&mut self, why: &str) -> Result<bool, Error> {
        self.say(format!("graphics card: a blit {why} is not supported yet"));
        Ok(false)
    }

    /// Where a surface is. `None`, with a line in the log, when it is not one.
    fn side(
        &mut self,
        state: &dyn EngineState,
        surface: &Surface,
        format: Colour,
    ) -> Result<Option<Side>, Error> {
        let limits = self.gpu.limits;
        let Surface { at, size, depth, slice, tiles, .. } = *surface;
        // As for targets, a linear image is as wide as its rows are long.
        let bytes = format::pixel_bytes(format.image, vk::ImageAspectFlags::COLOR);
        let width = if tiles.pitch != 0 { tiles.pitch / bytes } else { size[0] };
        let (width, height) = (width, size[1]);
        let volume = depth > 1;
        let most =
            if volume { limits.max_image_dimension3_d } else { limits.max_image_dimension2_d };
        if width < size[0] || height == 0 || width.max(height).max(depth) > most || slice >= depth {
            self.no_blit("of an image with impossible sizes")?;
            return Ok(None);
        }
        let Some((place, _)) = state.translate(at) else {
            self.no_blit("without memory")?;
            return Ok(None);
        };
        let shape = Shape {
            at: place,
            format: format.image,
            width,
            height,
            layers: depth,
            volume,
            levels: 1,
            tiles,
            low_stencil: false,
            is_exact: true,
            keeps_pixels: false,
        };
        let place = self.place(state, at, &shape);
        let name = (state.mappings().space, at);
        Ok(place.map(|place| Side { shape, place, layer: slice, name }))
    }

    /// Whether an image has the surface with something that memory does not have.
    fn is_drawn(&self, side: &Side) -> bool {
        let part = self.targets.part(&side.shape, &side.place);
        part.is_some_and(|(index, ..)| self.targets.is_only_here(index))
    }

    /// The image that has a surface, up to date. For the destination, `written` is the part that is about to be written.
    fn part(&mut self, side: &Side, written: Option<Rect>) -> Result<Option<Part>, Error> {
        if let Some((index, level, layer)) = self.targets.part(&side.shape, &side.place) {
            if written.is_some() {
                self.targets.target(index).write();
            }
            self.refresh(index, false)?;
            return Ok(Some(Part { index, level, layer }));
        }
        let Shape { width, height, volume, .. } = side.shape;
        let whole = Rect { left: 0, top: 0, right: width, bottom: height };
        let all = !volume && written == Some(whole);
        let (place, name) = (side.place.clone(), Some(side.name));
        let found = self.shaped(side.shape, place, name, [all, written.is_some()])?;
        if found.is_none() {
            self.no_blit("of an image that is mostly without memory")?;
        }
        Ok(found.map(|index| Part { index, level: 0, layer: side.layer }))
    }

    /// Copies a rectangle from memory to memory: bytes of a row, and rows.
    fn copy_bytes(
        &mut self,
        from: &Bytes<'_>,
        to: &Bytes<'_>,
        [wide, high]: [u32; 2],
    ) -> Result<(), Error> {
        for side in [from, to] {
            for range in side.side.place.memory() {
                self.bring_back(range)?;
            }
        }
        let mut read = |part: &Bytes<'_>| -> Result<_, Error> {
            let (rect, span) = part.around([wide, high]);
            let mut memory = vec![0; (span.end - span.start) as usize];
            let place = &part.side.place;
            place.read(&mut self.recorder, &mut self.buffers, span.start, &mut memory)?;
            let mut rows = vec![0; rect.x.len() * rect.y.len()];
            let (sizes, tiles) = part.layout();
            tiles.take(&memory, span.start, &mut rows, sizes, rect.clone());
            Ok((rect, span, memory, rows))
        };
        let (source, _, _, pixels) = read(from)?;
        let (target, span, mut memory, mut rows) = read(to)?;
        let [(first, across), (at, step)] = [(&source, from), (&target, to)].map(|(rect, part)| {
            let across = rect.x.len();
            let above = (part.y - rect.y.start) as usize;
            (above * across + (part.x - rect.x.start) as usize, across)
        });
        for row in 0..high as usize {
            rows[at + row * step..][..wide as usize]
                .copy_from_slice(&pixels[first + row * across..][..wide as usize]);
        }
        let (sizes, tiles) = to.layout();
        tiles.put(&rows, &mut memory, span.start, sizes, target);
        to.side.place.write(&mut self.recorder, &mut self.buffers, span.start, &memory)?;
        self.spread();
        Ok(())
    }

    /// Brings both images into the layouts for a blit, and gives those.
    fn blit_layouts(
        &mut self,
        [source, target]: [Part; 2],
        wanted: [vk::ImageLayout; 2],
    ) -> Result<[vk::ImageLayout; 2], Error> {
        let is_one = source.index == target.index;
        let layouts = if is_one { [vk::ImageLayout::GENERAL; 2] } else { wanted };
        self.targets.target(source.index).set_layout(&mut self.recorder, layouts[0])?;
        if !is_one {
            self.targets.target(target.index).set_layout(&mut self.recorder, layouts[1])?;
        }
        Ok(layouts)
    }

    /// Copies pixels as they are.
    fn copy_texels(
        &mut self,
        blit: &Blit,
        source: Part,
        target: Part,
        [x, y]: [u32; 2],
    ) -> Result<(), Error> {
        let layouts = self.blit_layouts(
            [source, target],
            [vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL],
        )?;
        let mut place = |side: Part, x: u32, y: u32| {
            let volume = self.targets.target(side.index).shape.volume;
            let (layer, slice) = if volume { (0, side.layer) } else { (side.layer, 0) };
            let layers = vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(side.level)
                .base_array_layer(layer)
                .layer_count(1);
            (layers, vk::Offset3D { x: x as i32, y: y as i32, z: slice as i32 })
        };
        let from = place(source, x, y);
        let to = place(target, blit.area.left, blit.area.top);
        let (width, height) = (blit.area.width(), blit.area.height());
        let copy = [vk::ImageCopy::default()
            .src_subresource(from.0)
            .src_offset(from.1)
            .dst_subresource(to.0)
            .dst_offset(to.1)
            .extent(vk::Extent3D { width, height, depth: 1 })];
        let images = [source, target].map(|side| self.targets.target(side.index).image);
        let commands = self.recorder.commands()?;
        // SAFETY: both images live until the commands are done, have the same format and are in these layouts. Both areas are
        // inside of their images.
        unsafe {
            self.gpu
                .device
                .cmd_copy_image(commands, images[0], layouts[0], images[1], layouts[1], &copy);
        }
        Ok(())
    }

    /// Draws the source into the destination.
    fn draw_blit(
        &mut self,
        blit: &Blit,
        [from, to]: [Colour; 2],
        source: Part,
        target: Part,
    ) -> Result<(), Error> {
        let layouts = self.blit_layouts(
            [source, target],
            [vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL],
        )?;
        let view = |side: Part, format| View {
            format,
            kind: vk::ImageViewType::TYPE_2D_ARRAY,
            aspects: vk::ImageAspectFlags::COLOR,
            first_layer: side.layer,
            layers: 1,
            first_level: side.level,
            levels: 1,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        };
        let image = self.targets.target(source.index);
        let read = image.look(&self.recorder, view(source, from.view))?;
        let image = self.targets.target(target.index);
        let written = image.look(&self.recorder, view(target, to.view))?;
        let pipeline = self.copies.get(&self.gpu, to)?;
        let set = self.copies.source(&mut self.recorder, read, layouts[0])?;
        let area = blit.area.vulkan();
        let viewport = vk::Viewport {
            x: area.offset.x as f32,
            y: area.offset.y as f32,
            width: area.extent.width as f32,
            height: area.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let attachments = [vk::RenderingAttachmentInfo::default()
            .image_view(written)
            .image_layout(layouts[1])
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&attachments);
        let commands = self.recorder.commands()?;
        let (device, layout) = (&self.gpu.device, self.copies.layout);
        // SAFETY: both images, their views and the set live until the commands are done, and are in these layouts. The area
        // is inside of the target, the pipeline is for its format, and its layout has the set and the constants.
        unsafe {
            device.cmd_begin_rendering(commands, &info);
            device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_set_viewport(commands, 0, &[viewport]);
            device.cmd_set_scissor(commands, 0, &[area]);
            let point = vk::PipelineBindPoint::GRAPHICS;
            device.cmd_bind_descriptor_sets(commands, point, layout, 0, &[set], &[]);
            let stage = vk::ShaderStageFlags::FRAGMENT;
            device.cmd_push_constants(commands, layout, stage, 0, &blit.constants());
            device.cmd_draw(commands, 3, 1, 0, 0);
            device.cmd_end_rendering(commands);
        }
        Ok(())
    }
}

/// A shader file of ours as a module.
fn module(gpu: &Gpu, bytes: &[u8]) -> Result<vk::ShaderModule, Error> {
    let words: Vec<u32> =
        bytes.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect();
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    // SAFETY: the shaders are ours, and spirv-val passes them.
    unsafe { gpu.device.create_shader_module(&info, None) }.named("vkCreateShaderModule")
}

impl Copies {
    /// The descriptor set with the source of a blit.
    fn source(
        &self,
        recorder: &mut Recorder,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    ) -> Result<vk::DescriptorSet, Error> {
        let set = recorder.set(self.set)?;
        let image = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: view,
            image_layout: layout,
        }];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&image)];
        // SAFETY: the set is new, so no commands use it, and view and sampler are alive.
        unsafe { recorder.gpu.device.update_descriptor_sets(&write, &[]) };
        Ok(set)
    }

    /// Makes what all pipelines share.
    fn open(&mut self, gpu: &Gpu) -> Result<(), Error> {
        let device = &gpu.device;
        if self.sampler == vk::Sampler::null() {
            // Texels are fetched, so nothing of it counts.
            let info = vk::SamplerCreateInfo::default();
            // SAFETY: a plain call.
            self.sampler =
                unsafe { device.create_sampler(&info, None) }.named("vkCreateSampler")?;
        }
        if self.set == vk::DescriptorSetLayout::null() {
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            // SAFETY: a plain call.
            self.set = unsafe { device.create_descriptor_set_layout(&info, None) }
                .named("vkCreateDescriptorSetLayout")?;
        }
        if self.layout == vk::PipelineLayout::null() {
            let sets = [self.set];
            let constants = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .size(CONSTANTS)];
            let info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&sets)
                .push_constant_ranges(&constants);
            // SAFETY: the set layout is alive, and every card allows 128 bytes of constants.
            self.layout = unsafe { device.create_pipeline_layout(&info, None) }
                .named("vkCreatePipelineLayout")?;
        }
        Ok(())
    }

    fn get(&mut self, gpu: &Gpu, to: Colour) -> Result<vk::Pipeline, Error> {
        let key = (to.view, to.numbers);
        if let Some(&pipeline) = self.list.get(&key) {
            return Ok(pipeline);
        }
        self.open(gpu)?;
        let vertex = module(gpu, VERTEX)?;
        let fragment = module(
            gpu,
            match to.numbers {
                Numbers::Float => FLOAT,
                Numbers::Sint => SINT,
                Numbers::Uint => UINT,
            },
        );
        let made = fragment.and_then(|fragment| {
            let made = self.build(gpu, to.view, [vertex, fragment]);
            // SAFETY: a pipeline does not need its modules once it is made.
            unsafe { gpu.device.destroy_shader_module(fragment, None) };
            made
        });
        // SAFETY: as above.
        unsafe { gpu.device.destroy_shader_module(vertex, None) };
        let pipeline = made?;
        self.list.insert(key, pipeline);
        Ok(pipeline)
    }

    fn build(
        &self,
        gpu: &Gpu,
        format: vk::Format,
        [vertex, fragment]: [vk::ShaderModule; 2],
    ) -> Result<vk::Pipeline, Error> {
        let stage = |stage, module| {
            vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main")
        };
        let stages = [
            stage(vk::ShaderStageFlags::VERTEX, vertex),
            stage(vk::ShaderStageFlags::FRAGMENT, fragment),
        ];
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
        let blends = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let formats = [format];
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(self.layout)
            .push_next(&mut rendering)];
        // SAFETY: everything that `info` points to lives until the call returns, and the format can be drawn to.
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
        unsafe {
            gpu.device.destroy_pipeline_layout(self.layout, None);
            gpu.device.destroy_descriptor_set_layout(self.set, None);
            gpu.device.destroy_sampler(self.sampler, None);
        }
        *self = Self::default();
    }
}
