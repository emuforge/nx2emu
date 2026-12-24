//! The Vulkan renderer.
//!
//! It implements [`nx2_gpu::Renderer`]. Shaders come from [`nx2_shader::translate`].
//!
//! [`VulkanRenderer`] has all its state behind one lock, as the guest's threads come in too: when one touches memory that
//! only the card has, [`nx2_mem::ReadBack`] brings it back on that thread. Whoever has the lock waits for nothing but the
//! card, and that has a time limit.
//!
//! What works and what does not is in `docs/hw/graphics-card.md`.

mod buffers;
mod clear;
mod draw;
mod fixed;
mod format;
mod gpu;
mod memory;
mod programs;
mod ranges;
mod record;
mod regs;
mod targets;
#[cfg(test)]
mod tests;
mod tiles;

use std::collections::HashSet;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use ash::vk;
use nx2_gpu::{
    Clear, Copy2d, Dispatch, Draw, DrawKind, EngineState, Frame, Layer, Query, QueryKind, Renderer,
    ShaderStage,
};
use nx2_mem::{PhysicalMemory, ReadBack};
use nx2_shader::TexelKind;
use nx2_types::{Clock, Fence, PAGE_SIZE, PAddr};

pub use gpu::{Error, MemoryUse, Messages, Options};

use buffers::Buffers;
use clear::{Area, Pipelines};
use draw::{Draws, Key};
use fixed::Fixed;
use format::Colour;
use gpu::Gpu;
use memory::Part;
use programs::{Programs, Scene};
use record::{Attachments, Garbage, Recorder};
use regs::{ClearFlags, Rect, Regs, Surface};
use targets::{Found, Shape, Targets};
use tiles::Tiles;

/// Gets a line for each thing that is not supported or went wrong, once for each. It is called with the renderer's lock
/// held, so it must not use the renderer.
pub type Log = Arc<dyn Fn(&str) + Send + Sync>;

/// The last picture.
struct Shown {
    image: vk::Image,
    part: Part,
    width: u32,
    height: u32,
}

struct Inner {
    gpu: Arc<Gpu>,
    recorder: Recorder,
    buffers: Buffers,
    targets: Targets,
    pipelines: Pipelines,
    programs: Programs,
    draws: Draws,
    shown: Option<Shown>,
    log: Log,
    said: HashSet<String>,
}

/// Brings back what the card wrote, for the guest's threads.
struct Reader(Weak<Mutex<Inner>>);

impl ReadBack for Reader {
    fn read_back(&self, page: PAddr) {
        let Some(inner) = self.0.upgrade() else { return };
        lock(&inner).run("reading back for the guest", |inner| {
            inner.buffers.download(&mut inner.recorder, page.0..page.0 + PAGE_SIZE)
        });
    }
}

fn lock(inner: &Mutex<Inner>) -> MutexGuard<'_, Inner> {
    inner.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Draws with Vulkan.
///
/// The functions that [`Renderer::fence`] gets are called on a thread of the renderer. Only dropping the renderer waits for
/// them.
pub struct VulkanRenderer {
    inner: Arc<Mutex<Inner>>,
    guest: PhysicalMemory,
}

impl VulkanRenderer {
    /// Opens a card. `guest` is main memory, whose tracker calls this renderer from now on. `clock` gives the time in reports.
    pub fn new(
        guest: PhysicalMemory,
        options: &Options,
        clock: Arc<dyn Clock>,
        log: Log,
    ) -> Result<Self, Error> {
        let gpu = Arc::new(Gpu::open(options)?);
        let inner = Inner {
            recorder: Recorder::new(gpu.clone(), guest.clone(), clock)?,
            gpu,
            buffers: Buffers::new(guest.clone()),
            targets: Targets::default(),
            pipelines: Pipelines::default(),
            programs: Programs::default(),
            draws: Draws::default(),
            shown: None,
            log,
            said: HashSet::new(),
        };
        let inner = Arc::new(Mutex::new(inner));
        guest.tracker().set_read_back(Some(Arc::new(Reader(Arc::downgrade(&inner)))));
        Ok(Self { inner, guest })
    }

    /// The card's name with its driver.
    #[must_use]
    pub fn card(&self) -> String {
        lock(&self.inner).gpu.name.clone()
    }

    /// How much of the card's memory is in use.
    #[must_use]
    pub fn memory_use(&self) -> MemoryUse {
        lock(&self.inner).recorder.memory.report()
    }

    /// Why nothing is drawn any more: the card was lost, or did not answer. Fences are not called from then on.
    #[must_use]
    pub fn failure(&self) -> Option<Error> {
        lock(&self.inner).gpu.failure().cloned()
    }

    /// What the validation layer said, with [`Options::validation`].
    #[must_use]
    pub fn messages(&self) -> Arc<Messages> {
        lock(&self.inner).gpu.messages.clone()
    }

    /// Fills memory with a value of 32 bits on the card, in order with the draws. Address and size are multiples of 4.
    pub fn fill(&mut self, at: PAddr, size: u64, value: u32) {
        lock(&self.inner).run("filling memory", |inner| {
            if size == 0 || !inner.is_memory("a fill", at, size) {
                return Ok(());
            }
            let (buffer, offset) = inner.buffers.sync_for_write(&mut inner.recorder, at, size)?;
            inner.recorder.full_barrier()?;
            let commands = inner.recorder.commands()?;
            // SAFETY: the buffer lives until the commands are done, and the range is inside of it.
            unsafe { inner.gpu.device.cmd_fill_buffer(commands, buffer, offset, size, value) };
            inner.recorder.full_barrier()?;
            inner.buffers.written(at, size);
            Ok(())
        });
    }
}

impl Drop for VulkanRenderer {
    /// Waits for the card and calls the fences that are left. What only the card has is gone.
    fn drop(&mut self) {
        self.guest.tracker().set_read_back(None);
        lock(&self.inner).close();
    }
}

impl Inner {
    /// Says something once.
    fn say(&mut self, line: String) {
        if !self.said.contains(&line) {
            (self.log)(&line);
            self.said.insert(line);
        }
    }

    /// Runs a part of the work, and says what went wrong. After a failure of the card nothing runs.
    fn run(&mut self, what: &str, work: impl FnOnce(&mut Self) -> Result<(), Error>) {
        if self.gpu.failure().is_some() {
            return;
        }
        if let Err(error) = work(self) {
            self.gpu.check(&error);
            self.say(format!("graphics card: {what}: {error}"));
        }
        for range in self.buffers.uses() {
            if self.targets.has_newer(PAddr(range.start), range.end - range.start) {
                self.say(
                    "graphics card: memory is read where a target was drawn, and does not have the drawing"
                        .to_owned(),
                );
            }
        }
    }

    fn is_memory(&mut self, what: &str, at: PAddr, size: u64) -> bool {
        let is = self.buffers.has(at, size);
        if !is {
            self.say(format!("graphics card: {what} outside of main memory is left out"));
        }
        is
    }

    fn close(&mut self) {
        let mut rest = self.buffers.close();
        rest.extend(self.targets.close());
        rest.extend(self.shown.take().map(|shown| Garbage::Image(shown.image, vec![], shown.part)));
        if self.recorder.close(rest) {
            self.pipelines.close(&self.gpu);
            self.draws.close(&self.gpu);
            self.programs.close(&self.gpu);
        }
    }

    /// Tells everyone who keeps something made from memory what was written.
    fn spread(&mut self) {
        for range in self.buffers.changes() {
            self.targets.written(&range);
            self.programs.written(&range);
            self.draws.written(&range);
        }
    }

    /// The target that a surface names. `None`, with a line in the log, when it is one that is not supported. With `all`, the
    /// next commands write every pixel of it.
    fn target(
        &mut self,
        state: &dyn EngineState,
        surface: Surface,
        format: vk::Format,
        all: impl FnOnce(&Shape) -> bool,
    ) -> Result<Option<targets::Index>, Error> {
        let limits = self.gpu.limits;
        let bytes = format::pixel_bytes(format, vk::ImageAspectFlags::COLOR);
        let width = if surface.tiles.pitch != 0 { surface.width / bytes } else { surface.width };
        let deepest = if surface.volume {
            limits.max_image_dimension3_d
        } else {
            limits.max_image_array_layers
        };
        let colour = format::aspects(format) == vk::ImageAspectFlags::COLOR;
        let refused = if Regs(state.registers()).samples() != 0 {
            Some("with several samples in a pixel is not supported yet")
        } else if surface.volume && !colour {
            Some("that is a volume of depths is not supported yet")
        } else if width.max(surface.height) > limits.max_image_dimension2_d
            || surface.volume && width.max(surface.height) > limits.max_image_dimension3_d
            || surface.layers > deepest
        {
            Some("is larger than the card allows")
        } else {
            None
        };
        if let Some(why) = refused {
            self.say(format!("graphics card: a target {why}"));
            return Ok(None);
        }
        if width == 0 || surface.height == 0 {
            return Ok(None);
        }
        let Some((at, left)) = state.translate(surface.at) else {
            self.say("graphics card: a target without memory is left out".to_owned());
            return Ok(None);
        };
        let shape = Shape {
            at,
            format,
            width,
            height: surface.height,
            layers: surface.layers,
            volume: surface.volume,
            tiles: surface.tiles,
        };
        let bytes = shape.bytes();
        let size = bytes.end - bytes.start;
        if left < size {
            self.say("graphics card: a target in several pieces of memory is left out".to_owned());
            return Ok(None);
        }
        if !self.is_memory("a target", at, size) {
            return Ok(None);
        }
        let all = all(&shape);
        Ok(Some(self.shaped(shape, all)?))
    }

    /// The target with a shape, up to date unless the next commands write `all` of it.
    fn shaped(&mut self, shape: Shape, all: bool) -> Result<targets::Index, Error> {
        let (index, found) = self.targets.get(&mut self.recorder, shape)?;
        match found {
            Found::Alone => {}
            Found::Alias => self.say(
                "graphics card: memory is used as targets of different shapes, and its content is not carried over"
                    .to_owned(),
            ),
        }
        self.refresh(index, all)?;
        Ok(index)
    }

    /// Loads a target when memory has newer bytes.
    fn refresh(&mut self, index: targets::Index, all: bool) -> Result<(), Error> {
        self.buffers.look(&self.targets.target(index).shape.bytes());
        self.spread();
        let target = self.targets.target(index);
        if !target.is_stale() {
            return Ok(());
        }
        let (was_drawn, shape) = (target.only_here, target.shape);
        if all {
            target.forget();
            self.buffers.watch(&shape.bytes());
            return Ok(());
        }
        let is_loaded = target.load(&mut self.recorder, &mut self.buffers)?;
        if !is_loaded {
            self.buffers.watch(&shape.bytes());
            self.say(
                "graphics card: a target with a stencil or 24 bits of depth does not get guest memory yet"
                    .to_owned(),
            );
        } else if was_drawn {
            self.say(
                "graphics card: memory was written where a target was drawn, and the drawing is lost"
                    .to_owned(),
            );
        }
        Ok(())
    }

    /// The part of a target that a clear writes, or `None` when that is nothing.
    fn area(regs: Regs<'_>, surface: Surface, shape: Shape, clear: &Clear) -> Option<Area> {
        let rect = regs.clear_rect(shape.width, shape.height);
        let first = surface.first_layer.saturating_add(ClearFlags(clear.flags).layer());
        let layers = clear.layers.min(shape.layers.saturating_sub(first));
        (!rect.is_empty() && layers != 0).then_some(Area { first, layers, rect })
    }

    fn clear_colour(&mut self, state: &dyn EngineState, clear: &Clear) -> Result<(), Error> {
        let (regs, flags) = (Regs(state.registers()), ClearFlags(clear.flags));
        if flags.target() > 7 {
            return Ok(());
        }
        // That the number names the target itself, and not an entry of SET_CT_SELECT, is Lichii's reading.
        let Some(surface) = regs.colour(flags.target()) else { return Ok(()) };
        let Some(format) = self.colour_format(surface.format) else { return Ok(()) };
        let all = |shape: &Shape| flags.channels() == 0xf && covers(regs, surface, shape, clear);
        let Some(index) = self.target(state, surface, format.image, all)? else { return Ok(()) };
        let target = self.targets.target(index);
        let Some(area) = Self::area(regs, surface, target.shape, clear) else { return Ok(()) };
        target.only_here = true;
        let (channels, bits) = (flags.channels(), regs.clear_colour());
        clear::colour(&mut self.recorder, &mut self.pipelines, target, format, area, channels, bits)
    }

    /// A colour format that the card can draw to. If not, the log says it.
    fn colour_format(&mut self, number: u32) -> Option<Colour> {
        let format = format::colour(number);
        let needed = vk::FormatFeatureFlags::COLOR_ATTACHMENT;
        let format = format.filter(|format| self.gpu.supports(format.view, needed));
        if format.is_none() {
            self.say(format!("graphics card: colour format {number:#x} is not supported"));
        }
        format
    }

    fn clear_depth(&mut self, state: &dyn EngineState, clear: &Clear) -> Result<(), Error> {
        let (regs, flags) = (Regs(state.registers()), ClearFlags(clear.flags));
        let Some(surface) = regs.depth() else { return Ok(()) };
        let Some(format) = self.gpu.depth_format(surface.format) else {
            self.say(format!("graphics card: depth format {:#x} is not supported", surface.format));
            return Ok(());
        };
        let aspects = format::aspects(format);
        let all = |shape: &Shape| {
            (flags.depth() || !aspects.contains(vk::ImageAspectFlags::DEPTH))
                && (flags.stencil() && regs.clear_stencil().1 == 0xff
                    || !aspects.contains(vk::ImageAspectFlags::STENCIL))
                && covers(regs, surface, shape, clear)
        };
        let Some(index) = self.target(state, surface, format, all)? else { return Ok(()) };
        let target = self.targets.target(index);
        let Some(area) = Self::area(regs, surface, target.shape, clear) else { return Ok(()) };
        target.only_here = true;
        let depth = flags.depth().then(|| regs.clear_depth());
        let stencil = flags.stencil().then(|| regs.clear_stencil());
        clear::depth(&mut self.recorder, &mut self.pipelines, target, area, depth, stencil)
    }

    fn present(
        &mut self,
        layers: &[Layer],
        translate: &dyn Fn(&Layer) -> Option<PAddr>,
    ) -> Result<(), Error> {
        // A picture that cannot be shown is none, and not the one before it.
        if let Some(old) = self.shown.take() {
            self.recorder.retire(Garbage::Image(old.image, Vec::new(), old.part));
        }
        if layers.len() > 1 {
            self.say("graphics card: only the first layer of a picture is shown yet".to_owned());
        }
        let Some(layer) = layers.first() else { return self.recorder.submit() };
        let Some(index) = self.picture(layer, translate(layer))? else {
            return self.recorder.submit();
        };
        let target = self.targets.target(index);
        let Shape { format, width, height, volume, .. } = target.shape;
        let [left, top, right, bottom] = match layer.crop {
            [0, 0, 0, 0] => [0, 0, layer.width, layer.height],
            crop => crop,
        };
        let (right, bottom) = (right.min(width), bottom.min(height));
        let integer = format::colours()
            .filter_map(format::colour)
            .any(|known| known.image == format && known.numbers != format::Numbers::Float);
        if left >= right
            || top >= bottom
            || volume
            || integer
            || !self.gpu.supports(format, vk::FormatFeatureFlags::BLIT_SRC)
        {
            self.say(format!("graphics card: a picture of format {format:?} cannot be shown"));
            return self.recorder.submit();
        }
        let size = [right - left, bottom - top];
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(SHOWN)
            .extent(vk::Extent3D { width: size[0], height: size[1], depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
        let (image, part) = targets::image(&mut self.recorder, &info)?;
        self.shown = Some(Shown { image, part, width: size[0], height: size[1] });

        let colour = vk::ImageAspectFlags::COLOR;
        let (from, to) =
            (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let recorder = &mut self.recorder;
        target.set_layout(recorder, from)?;
        targets::change_layout(recorder, image, colour, vk::ImageLayout::UNDEFINED, to)?;
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(colour).layer_count(1);
        let (first, last) = if layer.flip_y { (bottom, top) } else { (top, bottom) };
        let corner = |x: u32, y: u32, z| vk::Offset3D { x: x as i32, y: y as i32, z };
        // One pixel to one pixel, so that no filter plays a part. The image has the format without sRGB, so that the
        // bytes go to the display as they are.
        let blit = [vk::ImageBlit::default()
            .src_subresource(layers)
            .src_offsets([corner(left, first, 0), corner(right, last, 1)])
            .dst_subresource(layers)
            .dst_offsets([corner(0, 0, 0), corner(size[0], size[1], 1)])];
        let commands = recorder.commands()?;
        // SAFETY: both images live until the commands are done and are in these layouts, and the areas are inside.
        unsafe {
            recorder.gpu.device.cmd_blit_image(
                commands,
                target.image,
                from,
                image,
                to,
                &blit,
                vk::Filter::NEAREST,
            );
        }
        targets::change_layout(recorder, image, colour, to, from)?;
        recorder.submit()
    }

    /// The target with a picture. One that was not drawn to is made from guest memory.
    fn picture(
        &mut self,
        layer: &Layer,
        at: Option<PAddr>,
    ) -> Result<Option<targets::Index>, Error> {
        let Some(at) = at else {
            self.say("graphics card: a picture without memory is not shown".to_owned());
            return Ok(None);
        };
        if let Some(index) = self.targets.at(at) {
            self.refresh(index, false)?;
            return Ok(Some(index));
        }
        // The display's numbers are those of Android's `PIXEL_FORMAT`.
        let format = match layer.format {
            1 | 2 => vk::Format::R8G8B8A8_UNORM,
            4 => vk::Format::R5G6B5_UNORM_PACK16,
            5 => vk::Format::B8G8R8A8_UNORM,
            other => {
                self.say(format!("graphics card: pictures of format {other} are not supported"));
                return Ok(None);
            }
        };
        let (width, height) = (layer.stride.max(layer.width), layer.height);
        let limit = self.gpu.limits.max_image_dimension2_d;
        if width == 0 || height == 0 || width.max(height) > limit {
            self.say(format!("graphics card: a picture of {width} x {height} is not shown"));
            return Ok(None);
        }
        let tiles = Tiles { height: layer.block_height_log2, ..Tiles::default() };
        let shape = Shape { at, format, width, height, layers: 1, volume: false, tiles };
        let bytes = shape.bytes();
        if !self.is_memory("a picture", at, bytes.end - bytes.start) {
            return Ok(None);
        }
        Ok(Some(self.shaped(shape, false)?))
    }

    fn draw(&mut self, state: &dyn EngineState, draw: &Draw<'_>) -> Result<(), Error> {
        let regs = Regs(state.registers());
        for what in fixed::missing(regs) {
            self.say(format!("graphics card: {what} is not supported yet"));
        }
        let program = |index: usize| {
            let base = 0x2000 + index * 0x40;
            (regs.get(base) & 1 != 0).then(|| regs.address(base + 0x14))
        };
        // The first vertex program, tessellation and geometry.
        if [0, 2, 3, 4].into_iter().any(|index| program(index).is_some()) {
            self.say(
                "graphics card: draws with tessellation, geometry or two vertex programs are left out"
                    .to_owned(),
            );
            return Ok(());
        }
        let Some(vertex) = program(1) else {
            self.say("graphics card: a draw without a vertex program is left out".to_owned());
            return Ok(());
        };
        if draw.instances == 0 {
            return Ok(());
        }
        self.spread();

        let count = (regs.get(0x121c) & 0xf).min(8);
        let surfaces: Vec<Option<(Surface, Colour)>> = (0..count)
            .map(|index| {
                let surface = regs.colour(regs.get(0x121c) >> (4 + index * 3) & 7)?;
                Some((surface, self.colour_format(surface.format)?))
            })
            .collect();
        let mut scene =
            Scene { state, attributes: [TexelKind::Float; 32], targets: [TexelKind::Float; 8] };
        for (index, kind) in scene.attributes.iter_mut().enumerate() {
            *kind = draw::kind_of_attribute(regs.get(0x1160 + index * 4));
        }
        for (kind, surface) in scene.targets.iter_mut().zip(&surfaces) {
            *kind = match surface.map(|(_, format)| format.numbers) {
                Some(format::Numbers::Sint) => TexelKind::Sint,
                Some(format::Numbers::Uint) => TexelKind::Uint,
                _ => TexelKind::Float,
            };
        }
        let stages = [(ShaderStage::Vertex, Some(vertex)), (ShaderStage::Fragment, program(5))];
        let mut shaders = [None, None];
        for (shader, (stage, at)) in shaders.iter_mut().zip(stages) {
            let Some(at) = at else { continue };
            let (recorder, buffers) = (&mut self.recorder, &mut self.buffers);
            match self.programs.get(recorder, buffers, &scene, stage, at)? {
                Ok(found) => *shader = Some(found),
                Err(why) => return self.refuse(&why),
            }
        }
        let [Some(vertex), pixel] = &shaders else { return Ok(()) };

        if draw.topology == 0 {
            self.say("graphics card: the size of points is not supported yet".to_owned());
        }
        if let DrawKind::Indexed { first, count, format, .. } = draw.kind {
            let bytes = [1, 2, 4][format as usize];
            let end = regs.address(0x17c8).0 + (u64::from(first) + u64::from(count)) * bytes;
            if end > regs.address(0x17d0).0 + 1 {
                let what = "indices behind the limit of their buffer are read";
                self.say(format!("graphics card: {what}"));
            }
        }

        // Memory first, as an upload or a barrier ends the rendering.
        let (recorder, buffers) = (&mut self.recorder, &mut self.buffers);
        let (topology, restart, indices) =
            match self.draws.indices(recorder, buffers, state, draw)? {
                Ok(found) => found,
                Err(why) => return self.refuse(&why),
            };
        let vertices = match self.draws.vertices(recorder, buffers, state, vertex.inputs)? {
            Ok(found) => found,
            Err(why) => return self.refuse(&why),
        };
        let mut constants = [Vec::new(), Vec::new()];
        for ((bound, shader), (stage, _)) in constants.iter_mut().zip(&shaders).zip(stages) {
            let Some(shader) = shader else { continue };
            match self.draws.constants(recorder, buffers, state, stage, shader)? {
                Ok(found) => *bound = found,
                Err(why) => return self.refuse(&why),
            }
        }

        let outputs = pixel.as_ref().map_or(0, |pixel| pixel.outputs);
        let mut colours = Vec::with_capacity(surfaces.len());
        for surface in &surfaces {
            let target = match surface {
                Some((surface, format)) => self
                    .target(state, *surface, format.image, |_| false)?
                    .map(|index| (index, *surface, *format)),
                None => None,
            };
            colours.push(target);
        }
        let uses_depth = regs.get(0x12cc) & 1 != 0 || regs.get(0x1380) & 1 != 0;
        let mut depth = None;
        if let Some(surface) = regs.depth().filter(|_| uses_depth) {
            match self.gpu.depth_format(surface.format) {
                Some(format) => {
                    let index = self.target(state, surface, format, |_| false)?;
                    depth = index.map(|index| (index, surface, format));
                }
                None => {
                    let number = surface.format;
                    self.say(format!("graphics card: depth format {number:#x} is not supported"));
                }
            }
        }

        let (left, width) = regs::halves(regs.get(0xff4));
        let (top, height) = regs::halves(regs.get(0xff8));
        let clip = Rect { left, top, right: left + width, bottom: top + height };
        let mut area = clip;
        let mut layers = u32::MAX;
        let all = colours.iter().flatten().map(|&(index, surface, _)| (index, surface));
        let all: Vec<_> = all.chain(depth.map(|(index, surface, _)| (index, surface))).collect();
        for &(index, surface) in &all {
            let shape = self.targets.target(index).shape;
            area = area.and(Rect { left: 0, top: 0, right: shape.width, bottom: shape.height });
            layers = layers.min(shape.layers.saturating_sub(surface.first_layer));
        }
        if all.is_empty() {
            return self.refuse("a draw without a target is left out");
        }
        if area.is_empty() || layers == 0 {
            return Ok(());
        }
        let area = area.vulkan();
        let mut fixed = match Fixed::new(regs, topology, restart, clip.vulkan(), colours.len()) {
            Ok(fixed) => fixed,
            Err((what, number)) => {
                return self.refuse(&format!("the {what} {number:#x} is not known"));
            }
        };
        let mut key = Key {
            programs: [Some(vertex.id), pixel.as_ref().map(|pixel| pixel.id)],
            colours: Vec::new(),
            depth: depth.map_or(vk::Format::UNDEFINED, |(_, _, format)| format),
            class: draw::class(topology),
        };
        let mut to = Attachments { colours: Vec::new(), depth: None, area, layers };
        for (index, target) in colours.iter().enumerate() {
            let blend = &mut fixed.blends[index];
            // A colour that the program does not give is not written.
            if outputs >> (index * 4) & 0xf == 0 {
                blend.mask = vk::ColorComponentFlags::empty();
            }
            let Some((target, surface, format)) = *target else {
                key.colours.push(vk::Format::UNDEFINED);
                to.colours.push(vk::ImageView::null());
                blend.on = false;
                continue;
            };
            let can_blend = vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND;
            if blend.on && !self.gpu.supports(format.view, can_blend) {
                blend.on = false;
                if format.numbers == format::Numbers::Float {
                    let view = format.view;
                    self.say(format!("graphics card: the card cannot blend to {view:?}"));
                }
            }
            let target = self.targets.target(target);
            target.only_here = true;
            key.colours.push(format.view);
            to.colours.push(target.view(
                &self.recorder,
                format.view,
                surface.first_layer,
                layers,
            )?);
        }
        if let Some((target, surface, format)) = depth {
            let target = self.targets.target(target);
            target.only_here = true;
            let view = target.view(&self.recorder, format, surface.first_layer, layers)?;
            to.depth = Some((view, format::aspects(format)));
        }
        if !self.recorder.is_drawing(&to) {
            for (index, _) in all {
                let target = self.targets.target(index);
                let layout = if format::aspects(target.shape.format) == vk::ImageAspectFlags::COLOR
                {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                };
                target.set_layout(&mut self.recorder, layout)?;
            }
        }
        self.draws.record(
            &mut self.recorder,
            key,
            &shaders,
            constants,
            &to,
            fixed,
            vertices,
            indices,
            draw,
        )
    }

    /// Leaves a draw out, and says why.
    fn refuse(&mut self, why: &str) -> Result<(), Error> {
        self.say(format!("graphics card: a draw is left out: {why}"));
        Ok(())
    }

    fn read_frame(&mut self) -> Result<Option<Frame>, Error> {
        let Some(shown) = &self.shown else { return Ok(None) };
        let (width, height) = (shown.width, shown.height);
        let what = (SHOWN, vk::ImageAspectFlags::COLOR);
        let mut rgba =
            targets::read_image(&mut self.recorder, shown.image, what, [width, height], 0, false)?;
        // A display has nothing behind the picture.
        for pixel in rgba.as_chunks_mut::<4>().0 {
            pixel[3] = 0xff;
        }
        Ok(Some(Frame { width, height, rgba }))
    }
}

/// Whether a clear writes every pixel of a target.
fn covers(regs: Regs<'_>, surface: Surface, shape: &Shape, clear: &Clear) -> bool {
    let whole = Rect { left: 0, top: 0, right: shape.width, bottom: shape.height };
    Inner::area(regs, surface, *shape, clear)
        .is_some_and(|area| area.rect == whole && area.first == 0 && area.layers == shape.layers)
}

/// The format of the picture that is shown.
const SHOWN: vk::Format = vk::Format::R8G8B8A8_UNORM;

impl Renderer for VulkanRenderer {
    fn draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>) {
        lock(&self.inner).run("a draw", |inner| inner.draw(state, draw));
    }

    fn clear(&mut self, state: &mut dyn EngineState, clear: &Clear) {
        let flags = ClearFlags(clear.flags);
        lock(&self.inner).run("a clear", |inner| {
            if flags.channels() != 0 {
                inner.clear_colour(state, clear)?;
            }
            if flags.depth() || flags.stencil() {
                inner.clear_depth(state, clear)?;
            }
            Ok(())
        });
    }

    fn dispatch(&mut self, _state: &mut dyn EngineState, _dispatch: &Dispatch<'_>) {
        lock(&self.inner).say("graphics card: compute work is not supported yet".to_owned());
    }

    fn copy(&mut self, _state: &mut dyn EngineState, _copy: Copy2d) -> bool {
        false
    }

    fn inline_write(&mut self, at: PAddr, data: &[u8]) {
        lock(&self.inner).run("data of the command list", |inner| {
            if !inner.is_memory("data of the command list", at, data.len() as u64) {
                return Ok(());
            }
            inner.buffers.write(&mut inner.recorder, at, data)
        });
    }

    fn query(&mut self, query: &Query) {
        lock(&self.inner).run("a query", |inner| {
            match query.kind {
                QueryKind::Payload | QueryKind::Timestamp => {}
                kind => {
                    inner.say(format!("graphics card: the query {kind:?} is not supported yet"));
                    return Ok(());
                }
            }
            let size = usize::from(query.size).min(8);
            let mut data = query.payload.to_le_bytes()[..size].to_vec();
            let time = if query.kind == QueryKind::Timestamp {
                data.resize(8, 0);
                Some(0)
            } else {
                query.timestamp.then(|| {
                    data.resize(16, 0);
                    8
                })
            };
            if !inner.is_memory("a payload", query.address, data.len() as u64) {
                return Ok(());
            }
            inner.buffers.write_later(&mut inner.recorder, query.address, data, time)
        });
    }

    fn fence(&mut self, done: Box<dyn FnOnce() + Send>) {
        lock(&self.inner).run("a fence", |inner| {
            inner.recorder.call_after(done);
            inner.recorder.submit()
        });
    }

    fn wait_for_idle(&mut self) {
        lock(&self.inner).run("waiting for idle", |inner| inner.recorder.full_barrier());
    }

    fn submit(&mut self) {
        lock(&self.inner).run("handing in work", |inner| inner.recorder.submit());
    }

    fn flush(&mut self, at: PAddr, size: u64) {
        lock(&self.inner).run("a flush", |inner| {
            if size == 0 || !inner.is_memory("a flush", at, size) {
                return Ok(());
            }
            if inner.targets.has_newer(at, size) {
                inner.say("graphics card: a target is not written to guest memory yet".to_owned());
            }
            inner.buffers.flush(&mut inner.recorder, at, size)
        });
    }

    fn invalidate(&mut self, at: PAddr, size: u64) {
        lock(&self.inner).run("an invalidation", |inner| {
            if size == 0 || !inner.is_memory("an invalidation", at, size) {
                return Ok(());
            }
            inner.buffers.invalidate(at, size);
            Ok(())
        });
    }

    fn present(
        &mut self,
        layers: &[Layer],
        _fences: &[Fence],
        translate: &dyn Fn(&Layer) -> Option<PAddr>,
    ) {
        lock(&self.inner).run("showing a picture", |inner| inner.present(layers, translate));
    }

    fn read_frame(&mut self) -> Option<Frame> {
        let mut frame = None;
        lock(&self.inner).run("reading the picture", |inner| {
            frame = inner.read_frame()?;
            Ok(())
        });
        frame
    }
}
