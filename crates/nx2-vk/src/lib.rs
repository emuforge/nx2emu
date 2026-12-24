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
mod format;
mod gpu;
mod memory;
mod ranges;
mod record;
mod regs;
mod targets;
#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use ash::vk;
use nx2_gpu::{
    Clear, Copy2d, Dispatch, Draw, EngineState, Frame, Layer, Query, QueryKind, Renderer,
};
use nx2_mem::{PhysicalMemory, ReadBack};
use nx2_types::{Fence, PAGE_SIZE, PAddr};

pub use gpu::{Error, MemoryUse, Messages, Options};

use buffers::Buffers;
use clear::{Area, Pipelines};
use format::Colour;
use gpu::Gpu;
use memory::Part;
use record::{Garbage, Recorder};
use regs::{ClearFlags, Regs, Surface};
use targets::{Found, Shape, Targets};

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
    /// Opens a card. `guest` is main memory, whose tracker calls this renderer from now on.
    pub fn new(guest: PhysicalMemory, options: &Options, log: Log) -> Result<Self, Error> {
        let gpu = Arc::new(Gpu::open(options)?);
        let inner = Inner {
            recorder: Recorder::new(gpu.clone(), guest.clone())?,
            gpu,
            buffers: Buffers::new(guest.clone()),
            targets: Targets::default(),
            pipelines: Pipelines::default(),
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
        }
    }

    /// The target that a surface names, and where in it the first layer is. `None`, with a line in the log, when it is one
    /// that is not supported.
    fn target(
        &mut self,
        state: &dyn EngineState,
        surface: Surface,
        format: vk::Format,
    ) -> Result<Option<targets::Index>, Error> {
        let limits = self.gpu.limits;
        let bytes = format::pixel_bytes(format, vk::ImageAspectFlags::COLOR);
        let width = if surface.linear { surface.width / bytes } else { surface.width };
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
        let Some((at, _)) = state.translate(surface.at) else {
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
        };
        let (index, found) = self.targets.get(&mut self.recorder, shape)?;
        match found {
            Found::Known => {}
            Found::New => self.say(
                "graphics card: a new target starts black, without what guest memory has there"
                    .to_owned(),
            ),
            Found::Alias => self.say(
                "graphics card: memory is used as targets of different shapes, and its content is not carried over"
                    .to_owned(),
            ),
        }
        Ok(Some(index))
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
        let Some(index) = self.target(state, surface, format.image)? else { return Ok(()) };
        let target = self.targets.target(index);
        let Some(area) = Self::area(regs, surface, target.shape, clear) else { return Ok(()) };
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
        let Some(index) = self.target(state, surface, format)? else { return Ok(()) };
        let target = self.targets.target(index);
        let Some(area) = Self::area(regs, surface, target.shape, clear) else { return Ok(()) };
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
        let index = translate(layer).and_then(|at| self.targets.at(at));
        let Some(index) = index else {
            self.say("graphics card: a picture that nothing was drawn to is not shown yet".into());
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

/// The format of the picture that is shown.
const SHOWN: vk::Format = vk::Format::R8G8B8A8_UNORM;

impl Renderer for VulkanRenderer {
    fn draw(&mut self, _state: &mut dyn EngineState, _draw: &Draw<'_>) {
        lock(&self.inner).say("graphics card: draws are not supported yet".to_owned());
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
            if query.timestamp || query.kind == QueryKind::Timestamp {
                inner.say("graphics card: the time in a report is not supported yet".to_owned());
            }
            match query.kind {
                QueryKind::Payload => {}
                QueryKind::Timestamp => return Ok(()),
                kind => {
                    inner.say(format!("graphics card: the query {kind:?} is not supported yet"));
                    return Ok(());
                }
            }
            let size = usize::from(query.size).min(8);
            if !inner.is_memory("a payload", query.address, size as u64) {
                return Ok(());
            }
            let data = query.payload.to_le_bytes()[..size].to_vec();
            inner.buffers.write_later(&mut inner.recorder, query.address, data)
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
            if inner.targets.touches(at, size) {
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
            if inner.targets.touches(at, size) {
                inner.say("graphics card: a target does not get new guest memory yet".to_owned());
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
