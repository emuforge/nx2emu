//! The Vulkan renderer.
//!
//! It implements [`nx2_gpu::Renderer`]. Shaders come from [`nx2_shader::translate`].
//!
//! [`VulkanRenderer`] has all its state behind one lock, as the guest's threads come in too: when one touches memory that
//! only the card has, [`nx2_mem::ReadBack`] brings it back on that thread. Whoever has the lock waits for nothing but the
//! card, and that has a time limit.
//!
//! What works and what does not is in `docs/hw/graphics-card.md`.

mod astc;
mod buffers;
mod clear;
mod copies;
mod dma;
mod draw;
mod encode;
mod fixed;
mod format;
mod gpu;
mod kept;
mod making;
mod memory;
mod mesh;
mod moves;
mod programs;
mod ranges;
mod record;
mod regs;
mod sent;
mod share;
mod sparse;
mod targets;
#[cfg(test)]
mod tests;
mod textures;
mod tiles;
mod tiling;
mod times;

use std::collections::{BTreeMap, HashSet};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use ash::vk;
use nx2_gpu::{
    Clear, Copy2d, Dispatch, Draw, DrawKind, EngineState, Frame, Later, Layer, Query, QueryKind,
    Renderer, ShaderStage, Upcoming,
};
use nx2_mem::{PhysicalMemory, ReadBack};
use nx2_shader::{ComputeSizes, Resource, TexelKind, TextureKind};
use nx2_types::{Clock, Fence, GpuVa, PAGE_SIZE, PAddr, QuickMap};

pub use gpu::{Error, MemoryUse, Messages, Options};
pub use record::Given;
pub use share::{Pictures, Shared, SharedBuffer, SharedPicture};

use buffers::Buffers;
use clear::{Area, Pipelines};
use copies::Copies;
use draw::{Bound, Draws};
use fixed::Fixed;
use format::Colour;
use gpu::Gpu;
use kept::Kept;
use making::{Key, Makers};
use memory::Part;
use programs::{Programs, Scene, Shader};
use record::{Attachments, Garbage, Recorder};
use regs::{ClearFlags, Rect, Regs, Surface};
use sparse::{Place, Room};
use targets::{Piece, Shape, Targets, View};
use textures::{Entry, Format, Known, Name, SamplerKey, Table, Texture, Used};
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

/// What was drawn, and what was not.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Draws that went to the card.
    pub draws: u64,
    /// Compute launches that did.
    pub launches: u64,
    /// Why others did not, and how many.
    pub left_out: BTreeMap<String, u64>,
    /// What programs named that is not there, and saw as zeros.
    pub empty: BTreeMap<String, u64>,
    /// How often an image was loaded from guest memory, by the image.
    pub loaded: BTreeMap<String, u64>,
    /// How often an image went to guest memory because something else reads its bytes, by the image.
    pub stored: BTreeMap<String, u64>,
    /// How often an image got what was drawn to another one from image to image.
    pub shared: u64,
    /// Blits and copies from memory to memory: by the processor, and by the card.
    pub copies: [u64; 2],
    /// Images that were dropped to have room for others.
    pub dropped: u64,
    /// How many of them were made again: within 60 pictures, and later.
    pub again: [u64; 2],
    /// How often the guest read a page that the card wrote: when a copy of it was there, and when it had to wait for all work.
    pub read_back: [u64; 2],
    /// For each stage: programs that can run, and those that cannot.
    pub programs: BTreeMap<String, [u64; 2]>,
    /// How many translations and pipelines were made, and how long that took.
    pub made: [(u64, Duration); 2],
    /// The picture that waited longest for programs and pipelines, from 0, and how long. That is [`Given::programs`].
    pub longest: (u64, Duration),
    /// What the card was given.
    pub given: Given,
    /// Who waited for the card how often, and how long that took.
    pub waits: BTreeMap<String, (u64, Duration)>,
    /// What the card did while [`VulkanRenderer::time_card`] was on: how often it began, and how long all of it took.
    pub card: BTreeMap<String, (u64, Duration)>,
}

/// Bytes of the card's memory that images have.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Images {
    /// By the format that they have on the card: whole images, and those with memory only in parts.
    pub formats: BTreeMap<String, [u64; 2]>,
    /// The ten that have the most.
    pub largest: Vec<(String, u64)>,
}

/// More handles or targets than these are not kept of what was found before.
const MOST_KNOWN: usize = 1 << 14;

/// Counts something that began at `start`.
fn count(made: &mut (u64, Duration), start: Instant) {
    made.0 += 1;
    made.1 += start.elapsed();
}

/// A draw, clear or launch, for whoever looks for a fault.
pub struct Step {
    /// The call, in words.
    pub what: String,
    /// The programs, targets and textures that it used.
    pub uses: Vec<String>,
    /// The first colour target of the last draw or clear, after it.
    pub target: Option<Frame>,
}

/// What a draw needs before anything is recorded.
struct Programmed {
    /// The index of a sampler is that of its texture.
    linked: bool,
    surfaces: Vec<Option<(Surface, Colour)>>,
    stages: [(ShaderStage, Option<GpuVa>); 3],
    shaders: making::Shaders,
}

/// The sizes in a launch's QMD.
fn sizes_of(qmd: &[u32]) -> ComputeSizes {
    let word = |at: usize| qmd.get(at).copied().unwrap_or(0);
    ComputeSizes {
        workgroup: [word(18) >> 16, word(19) & 0xffff, word(19) >> 16],
        shared: word(17) & 0x3_ffff,
        local: word(23) & 0xff_ffff,
    }
}

/// Whether depths or stencils are tested.
fn uses_depth(regs: Regs<'_>) -> bool {
    regs.get(0x12cc) & 1 != 0 || regs.get(0x1380) & 1 != 0
}

struct Telling {
    /// How many steps are not told before the first one.
    skip: usize,
    uses: Vec<String>,
    each: Box<dyn FnMut(Step) + Send>,
}

/// An image as a program sees it, and what its texels are.
struct Seen {
    entry: (PAddr, Entry),
    index: targets::Index,
    view: View,
    texels: TexelKind,
}

/// What a target was found to be: the count of changes of the mappings and of drops, the image and its shape.
type KnownSurface = (u64, u64, targets::Index, Shape);

/// An image that a program uses.
struct ImageUse {
    index: targets::Index,
    view: vk::ImageView,
    /// Without a sampler.
    is_image: bool,
    is_written: bool,
}

/// What the programs of a draw or a launch use.
#[derive(Default)]
struct Uses {
    /// Memory that they can write.
    buffers: Vec<(PAddr, u64)>,
    images: Vec<ImageUse>,
}

struct Inner {
    gpu: Arc<Gpu>,
    recorder: Recorder,
    buffers: Buffers,
    targets: Targets,
    pipelines: Pipelines,
    copies: Copies,
    programs: Programs,
    makers: Makers,
    draws: Draws,
    shown: Option<Shown>,
    /// How many were shown.
    pictures: u64,
    /// [`Given::programs`] when a picture was shown last.
    waited: u64,
    /// A draw waits for its pipeline. Otherwise it ends with [`Error::Waits`].
    can_wait: bool,
    /// The pipeline of the last draw that ended this way, until it is there.
    lacks: Option<Key>,
    shares: share::Shares,
    samplers: QuickMap<SamplerKey, vk::Sampler>,
    /// What handles named before, and the same for targets.
    handles: QuickMap<Name, Known>,
    surfaces: QuickMap<(u32, Surface, vk::Format), KnownSurface>,
    /// Where images are, by address space, address and size, with the count of changes that it was found at.
    places: QuickMap<(u32, u64, u64), (u64, Arc<Place>)>,
    /// How many bytes images that have memory only in parts may have together.
    room: u64,
    /// From how much of the card's memory on images are dropped that no picture used for some time, and for a short time.
    limits: [u64; 2],
    /// Commands of the open rendering wrote buffers.
    stores_wait: bool,
    report: Report,
    telling: Option<Telling>,
    /// The first colour target of the last draw or clear.
    last: Option<targets::Index>,
    /// [`Targets::owned`] when the buffers were told last.
    owned: u64,
    log: Log,
    said: HashSet<String>,
}

/// Brings back what the card wrote, for the guest's threads.
struct Reader(Weak<Mutex<Inner>>);

impl ReadBack for Reader {
    fn read_back(&self, page: PAddr) {
        let Some(inner) = self.0.upgrade() else { return };
        lock(&inner).run("reading back for the guest", |inner| {
            inner.buffers.read_back(&mut inner.recorder, &(page.0..page.0 + PAGE_SIZE))
        });
    }
}

fn lock(inner: &Mutex<Inner>) -> MutexGuard<'_, Inner> {
    inner.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The programs of earlier starts, whose pipelines are made at once, and the threads for that.
fn kept_programs(
    gpu: &Arc<Gpu>,
    folder: Option<&Path>,
    log: &Log,
) -> Result<(Makers, Programs), Error> {
    let mut makers = Makers::new(gpu, folder.map(|folder| folder.join("pipelines")))?;
    let mut programs = Programs::default();
    if let Some(folder) = folder {
        let opened = std::fs::create_dir_all(folder)
            .and_then(|()| Kept::open(&folder.join("programs"), gpu));
        match opened {
            Ok((kept, records)) => {
                programs.kept = kept;
                for (key, shaders) in programs.load(gpu, records)? {
                    makers.soon(key, &shaders, true)?;
                }
            }
            Err(why) => log(&format!("graphics card: {}: {why}", folder.display())),
        }
    }
    Ok((makers, programs))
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
        let (makers, programs) = kept_programs(&gpu, options.cache.as_deref(), &log)?;
        // Half of the card, as all else has to fit too.
        let size = gpu.memory_use().size;
        let (room, limits) = (size / 2, [size / 2, size / 4 * 3]);
        let inner = Inner {
            recorder: Recorder::new(gpu.clone(), guest.clone(), clock)?,
            gpu,
            buffers: Buffers::new(guest.clone()),
            targets: Targets::default(),
            pipelines: Pipelines::default(),
            copies: Copies::default(),
            programs,
            makers,
            draws: Draws::default(),
            shown: None,
            pictures: 0,
            waited: 0,
            can_wait: true,
            lacks: None,
            shares: share::Shares::default(),
            samplers: QuickMap::default(),
            handles: QuickMap::default(),
            surfaces: QuickMap::default(),
            places: QuickMap::default(),
            room,
            limits,
            stores_wait: false,
            report: Report::default(),
            telling: None,
            last: None,
            owned: 0,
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

    /// The pictures, for whoever shows them on another thread.
    #[must_use]
    pub fn pictures(&self) -> Pictures {
        let gpu = Arc::downgrade(&lock(&self.inner).gpu);
        Pictures { inner: Arc::downgrade(&self.inner), gpu }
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

    /// What was drawn so far, and what was not.
    #[must_use]
    pub fn report(&self) -> Report {
        let inner = lock(&self.inner);
        let made = [inner.programs.made, inner.makers.made()];
        let (draws, launches) = (inner.report.draws, inner.report.launches);
        let given = Given { draws, launches, ..inner.recorder.given };
        let by = inner.recorder.waited_by.iter();
        let waits = by.map(|(place, &count)| (place.to_string(), count)).collect();
        let read_back = inner.buffers.found;
        Report {
            programs: inner.programs.counts(),
            made,
            given,
            waits,
            read_back,
            again: inner.targets.again,
            card: inner.recorder.card_times(),
            ..inner.report.clone()
        }
    }

    /// Notes from now on how long the card takes for what, or no longer. The sums so far stay in [`Report::card`].
    pub fn time_card(&self, is_on: bool) {
        lock(&self.inner).run("timing", |inner| inner.recorder.time_card(is_on));
    }

    /// The card's memory that images have now.
    #[must_use]
    pub fn images(&self) -> Images {
        lock(&self.inner).targets.images()
    }

    /// Calls `each` after each draw, clear and launch from now on, but for the first `skip` of them, or no longer. For
    /// finding out what goes wrong in one: it waits for the card each time.
    pub fn tell(&self, skip: usize, each: Option<Box<dyn FnMut(Step) + Send>>) {
        lock(&self.inner).telling = each.map(|each| Telling { skip, uses: Vec::new(), each });
    }

    /// Writes each program that is translated from now on to a folder: `N.bin` as the console has it, from its header on, and
    /// `N.spv` as the card gets it. N is its number in what [`VulkanRenderer::tell`] tells.
    pub fn keep_programs(&self, folder: &Path) {
        lock(&self.inner).programs.folder = Some(folder.to_owned());
    }

    /// Fills memory with a value of 32 bits on the card, in order with the draws. Address and size are multiples of 4.
    pub fn fill(&mut self, at: PAddr, size: u64, value: u32) {
        lock(&self.inner).run("filling memory", |inner| {
            if size == 0 || !inner.is_memory("a fill", at, size) {
                return Ok(());
            }
            let (buffer, offset) = inner.buffers.sync_for_write(&mut inner.recorder, at, size)?;
            inner.recorder.full_barrier()?;
            // The buffer lives until the commands are done, and the range is inside of it.
            inner.recorder.fill_buffer(buffer, [offset, size], value)?;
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
        self.recorder.set_kind(|| what.to_owned());
        if let Err(error) = work(self) {
            self.gpu.check(&error);
            *self.report.left_out.entry(format!("{what}: {error}")).or_default() += 1;
            self.say(format!("graphics card: {what}: {error}"));
        }
    }

    /// Tells about a step that was done, when somebody asks.
    fn step(&mut self, what: impl FnOnce() -> String) {
        if let Some(telling) = &mut self.telling
            && telling.skip != 0
        {
            telling.skip -= 1;
            telling.uses.clear();
            return;
        }
        let Some(mut telling) = self.telling.take() else { return };
        let mut target = None;
        self.run("reading a target", |inner| {
            let Some(index) = inner.last else { return Ok(()) };
            let shape = inner.targets.target(index).shape;
            let corners = [0, 0, shape.width, shape.height];
            if let Some(shown) = inner.shown_of(index, corners, false)? {
                target = Some(inner.read_shown(&shown)?);
                inner.recorder.retire(Garbage::Image(shown.image, Vec::new(), vec![shown.part]));
            }
            Ok(())
        });
        let uses = std::mem::take(&mut telling.uses);
        (telling.each)(Step { what: what(), uses, target });
        self.telling = Some(telling);
    }

    /// Runs a part of the work. When it reads what only an image has, that is written back, and it starts again.
    fn again(&mut self, mut work: impl FnMut(&mut Self) -> Result<(), Error>) -> Result<(), Error> {
        let mut is_full = false;
        loop {
            match work(self) {
                Err(Error::Drawn(from, to)) => self.bring_back(&(from..to))?,
                Err(Error::Call(_, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)) if !is_full => {
                    is_full = true;
                    self.collect(true)?;
                    self.recorder.release()?;
                }
                other => return other,
            }
        }
    }

    /// Drops images that were not used for some time when the card's memory gets scarce, or when it `is_full`. The base is
    /// Lichii's `RunGarbageCollector`, with its numbers of pictures. No [`targets::Index`] may be kept over this.
    fn collect(&mut self, is_full: bool) -> Result<(), Error> {
        if is_full {
            self.recorder.drop_spare();
        }
        let taken = self.recorder.memory.taken;
        let (age, limit) = match self.limits {
            _ if is_full => (1, self.limits[0].min(taken / 4 * 3)),
            [_, high] if taken >= high => (10, high),
            [low, _] if taken >= low => (25, low),
            [low, _] if self.targets.lacks() => (10, low.min(taken / 4 * 3)),
            _ => return Ok(()),
        };
        let (mut gone, mut freed) = (Vec::new(), 0);
        for index in self.targets.unused(age) {
            if taken - freed < limit {
                break;
            }
            let target = self.targets.target(index);
            let can_be_stored = target.can_be_stored();
            if self.targets.is_only_here(index) {
                // It would be lost.
                if !can_be_stored {
                    continue;
                }
                self.store(index)?;
            }
            freed += self.targets.target(index).size();
            gone.push(index);
        }
        if !gone.is_empty() {
            self.report.dropped += gone.len() as u64;
            self.targets.drop_all(&mut self.recorder, &gone, &mut self.last);
        }
        Ok(())
    }

    /// Writes the images that have something of a range to guest memory.
    fn bring_back(&mut self, range: &Range<u64>) -> Result<(), Error> {
        if self.buffers.is_drawn(range) {
            for index in self.targets.newer(range) {
                self.store(index)?;
            }
        }
        Ok(())
    }

    /// Tells the buffers what only images have, when that has changed.
    fn note_owners(&mut self) {
        if std::mem::replace(&mut self.owned, self.targets.owned) != self.targets.owned {
            self.buffers.set_drawn(self.targets.only_here());
        }
    }

    fn store(&mut self, index: targets::Index) -> Result<(), Error> {
        self.spread();
        self.catch_up(index, false)?;
        let shape = self.targets.target(index).shape;
        self.targets.set_only_here(index, false);
        self.note_owners();
        let target = self.targets.target(index);
        let mut drawn = Vec::new();
        self.buffers.swap_drawn(&mut drawn);
        let kind = self.recorder.set_kind(|| format!("storing {}", shape.name()));
        let stored = target.store(&mut self.recorder, &mut self.buffers);
        self.recorder.restore_kind(kind);
        self.buffers.swap_drawn(&mut drawn);
        let is_stored = match stored {
            Ok(is_stored) => is_stored,
            Err(why) => {
                // Only the image has them still.
                self.targets.set_only_here(index, true);
                self.note_owners();
                return Err(why);
            }
        };
        let name = shape.name();
        if is_stored {
            *self.report.stored.entry(name).or_default() += 1;
            for range in self.buffers.changes() {
                // The guest can have written elsewhere in the meantime.
                let is_ours = self.targets.target(index).place.touches(&range);
                self.targets.written_from(&range, is_ours.then_some(index));
            }
            self.targets.target(index).is_current();
            self.targets.stored(&mut self.recorder, index)?;
        } else {
            self.targets.lose(index);
            self.say(format!("graphics card: {name} is not written to guest memory yet"));
        }
        Ok(())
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
        rest.extend(self.draws.buffers());
        rest.extend(
            self.shown.take().map(|shown| Garbage::Image(shown.image, vec![], vec![shown.part])),
        );
        if self.recorder.close(rest) {
            self.pipelines.close(&self.gpu);
            self.copies.close(&self.gpu);
            self.makers.close();
            for (_, sampler) in self.samplers.drain() {
                // SAFETY: the card is done with it, and it is in the list once.
                unsafe { self.gpu.device.destroy_sampler(sampler, None) };
            }
            self.programs.close(&self.gpu);
            std::mem::take(&mut self.shares).close(&self.gpu);
        }
    }

    /// Tells everyone who keeps something made from memory what was written.
    fn spread(&mut self) {
        for range in self.buffers.changes() {
            self.targets.written(&range);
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
        let mappings = state.mappings();
        let name = (mappings.space, surface, format);
        if Regs(state.registers()).samples() == 0
            && let Some(&(changes, dropped, index, shape)) = self.surfaces.get(&name)
            && (changes, dropped) == (mappings.changes, self.targets.dropped)
        {
            self.targets.used(index);
            let all = all(&shape) && self.is_whole(index, &shape);
            self.refresh(index, all)?;
            return Ok(Some(index));
        }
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
            levels: 1,
            tiles: surface.tiles,
            low_stencil: surface.format == 0x14,
            is_exact: true,
            keeps_pixels: false,
        }
        .kept_by(&self.gpu, surface.format);
        let Some(place) = self.place(state, surface.at, &shape) else { return Ok(None) };
        let all = all(&shape);
        let place_name = (mappings.space, surface.at);
        let found = self.shaped(shape, place, Some(place_name), [all, true])?;
        if let Some(index) = found.filter(|&index| !self.targets.target(index).has_parts()) {
            if self.surfaces.len() >= MOST_KNOWN {
                self.surfaces.clear();
            }
            let known = (mappings.changes, self.targets.dropped, index, shape);
            self.surfaces.insert(name, known);
        }
        if found.is_none() {
            self.say(
                "graphics card: a target that is mostly without memory is left out".to_owned(),
            );
        }
        Ok(found)
    }

    /// Where the bytes of an image from a graphics address on are. `None`, with a line in the log, when some are outside of
    /// main memory.
    fn place(&mut self, state: &dyn EngineState, at: GpuVa, shape: &Shape) -> Option<Arc<Place>> {
        let bytes = shape.bytes();
        self.place_of(state, at, bytes.end - bytes.start)
    }

    /// The same for a number of bytes.
    fn place_of(&mut self, state: &dyn EngineState, at: GpuVa, size: u64) -> Option<Arc<Place>> {
        let mappings = state.mappings();
        let name = (mappings.space, at.0, size);
        let known = self.places.get(&name);
        if let Some((changes, place)) = known
            && *changes == mappings.changes
        {
            return Some(place.clone());
        }
        let known = known.map(|(_, place)| place.clone());
        let mut pieces: Vec<Piece> = Vec::new();
        let mut start = 0;
        while start < size {
            let here = GpuVa(at.0 + start);
            let (place, left) = match state.translate(here) {
                Some((place, left)) => (Some(place.0), left),
                None => (None, state.gap(here).max(PAGE_SIZE - here.page_offset())),
            };
            let left = left.min(size - start);
            if let Some(place) = place
                && !self.is_memory("an image", PAddr(place), left)
            {
                return None;
            }
            match pieces.last_mut() {
                Some(last) if last.at.map(|at| at + last.size) == place => last.size += left,
                _ => pieces.push(Piece { start, at: place, size: left }),
            }
            start += left;
        }
        let place = Arc::new(Place::new(pieces));
        // Most changes are elsewhere, and the same place is found faster as the same `Arc`.
        let place = known.filter(|known| *known == place).unwrap_or(place);
        if self.places.len() >= 0x4000 {
            self.places.clear();
        }
        self.places.insert(name, (mappings.changes, place.clone()));
        Some(place)
    }

    /// The target with a shape, up to date unless the next commands write `all` of it. `name` is its address space and
    /// address there. The card writes to it when `is_written`. `None` when most of it has no memory, and the card cannot
    /// have such an image.
    fn shaped(
        &mut self,
        shape: Shape,
        place: Arc<Place>,
        name: Option<(u32, GpuVa)>,
        [all, is_written]: [bool; 2],
    ) -> Result<Option<targets::Index>, Error> {
        let mut index = None;
        if let Some(name) = name
            && (place.missing() >= sparse::LEAST
                || place.repeats
                || self.targets.is_sparse(&shape, name))
        {
            // Blocks that share memory lose what they have when that changes.
            if let Some(moved) = self.targets.moved(&shape, name, &place)
                && self.targets.is_only_here(moved)
            {
                self.store(moved)?;
            }
            index = self.targets.sparse(&mut self.recorder, shape, name, place.clone())?;
            if index.is_none() && place.missing() > self.room / 8 {
                return Ok(None);
            }
        }
        let index = match index {
            Some(index) => index,
            None => self.targets.get(&mut self.recorder, shape, place)?,
        };
        if is_written {
            self.targets.target(index).write();
        }
        let all = all && self.is_whole(index, &shape);
        self.refresh(index, all)?;
        Ok(Some(index))
    }

    /// Whether an image that was found for a shape has nothing more: no other layers and levels, which stay as they are when
    /// all of the shape is written.
    fn is_whole(&mut self, index: targets::Index, shape: &Shape) -> bool {
        let found = self.targets.target(index).shape;
        (found.levels, found.layers) == (shape.levels, shape.layers)
    }

    /// Loads a target when memory has newer bytes.
    fn refresh(&mut self, index: targets::Index, all: bool) -> Result<(), Error> {
        self.buffers.look();
        self.spread();
        if all {
            for other in self.targets.newer_inside(index) {
                // Nobody can see it any more.
                self.targets.target(other).drop_content();
                self.targets.lose(other);
            }
        }
        for other in self.targets.newer_than(index) {
            self.store(other)?;
        }
        self.note_owners();
        let was_drawn = self.targets.is_only_here(index);
        let target = self.targets.target(index);
        if !target.is_stale() {
            if all {
                self.targets.needs_nothing(index);
            } else {
                self.catch_up(index, false)?;
            }
            return Ok(());
        }
        let place = target.place.clone();
        if target.sparse.is_some() {
            return self.refresh_parts(index, was_drawn);
        }
        if all {
            target.forget();
            self.targets.needs_nothing(index);
            place.memory().iter().for_each(|range| self.buffers.watch(range));
            return Ok(());
        }
        self.targets.lose(index);
        self.note_owners();
        if self.targets.is_covered(index) {
            self.targets.target(index).forget();
            place.memory().iter().for_each(|range| self.buffers.watch(range));
            return self.catch_up(index, true);
        }
        let target = self.targets.target(index);
        // What only images have still is copied from them after this.
        let mut drawn = Vec::new();
        self.buffers.swap_drawn(&mut drawn);
        let kind = self.recorder.set_kind(|| format!("loading {}", target.shape.name()));
        let is_loaded = target.load(&mut self.recorder, &mut self.buffers);
        self.recorder.restore_kind(kind);
        self.buffers.swap_drawn(&mut drawn);
        let is_loaded = is_loaded?;
        *self.report.loaded.entry(target.shape.name()).or_default() += 1;
        if !is_loaded {
            place.memory().iter().for_each(|range| self.buffers.watch(range));
            self.say(
                "graphics card: a depth of 24 bits that the card keeps in 32 does not get guest memory yet"
                    .to_owned(),
            );
        } else if was_drawn {
            self.say(
                "graphics card: memory was written where a target was drawn, and the drawing is lost"
                    .to_owned(),
            );
        }
        self.catch_up(index, true)
    }

    /// Copies what other images have of the same pixels that is newer, from image to image.
    fn catch_up(&mut self, index: targets::Index, every: bool) -> Result<(), Error> {
        let kind = self.recorder.set_kind(|| "copies from image to image".to_owned());
        let count = self.targets.catch_up(&mut self.recorder, index, every);
        self.recorder.restore_kind(kind);
        self.report.shared += count?;
        Ok(())
    }

    /// Loads what may be newer of a target that has memory only in parts.
    fn refresh_parts(&mut self, index: targets::Index, was_drawn: bool) -> Result<(), Error> {
        let room = Room { most: self.room, taken: self.targets.sparse_bytes() };
        self.targets.set_only_here(index, false);
        self.note_owners();
        let target = self.targets.target(index);
        let kind = self.recorder.set_kind(|| format!("loading parts of {}", target.shape.name()));
        let loaded = target.load_parts(&mut self.recorder, &mut self.buffers, room);
        self.recorder.restore_kind(kind);
        self.targets.set_only_here(index, was_drawn);
        self.note_owners();
        if loaded?.refused != 0 {
            self.say(format!(
                "graphics card: textures that have memory only in parts have {} MiB, and more of them are zeros",
                room.most >> 20
            ));
        }
        if was_drawn {
            self.say(
                "graphics card: blocks of a target were written or mapped anew, and a drawing in them is lost"
                    .to_owned(),
            );
        }
        Ok(())
    }

    /// The next commands draw to an image that is up to date.
    fn drawn_to(&mut self, index: targets::Index) {
        let format = self.targets.target(index).shape.format;
        if format::aspects(format) == vk::ImageAspectFlags::COLOR {
            self.last = Some(index);
        }
        self.targets.draw_to(index);
        self.note_owners();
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
        self.drawn_to(index);
        let target = self.targets.target(index);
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
        self.drawn_to(index);
        let target = self.targets.target(index);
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
            self.recorder.retire(Garbage::Image(old.image, Vec::new(), vec![old.part]));
        }
        if layers.len() > 1 {
            self.say("graphics card: only the first layer of a picture is shown yet".to_owned());
        }
        let Some(layer) = layers.first() else { return self.recorder.submit() };
        let Some(index) = self.picture(layer, translate(layer))? else {
            return self.recorder.submit();
        };
        let corners = match layer.crop {
            [0, 0, 0, 0] => [0, 0, layer.width, layer.height],
            crop => crop,
        };
        self.shown = self.shown_of(index, corners, layer.flip_y)?;
        let waited = self.recorder.given.programs;
        let wait = Duration::from_micros(waited - std::mem::replace(&mut self.waited, waited));
        if wait > self.report.longest.1 {
            self.report.longest = (self.pictures, wait);
        }
        self.pictures += u64::from(self.shown.is_some());
        self.recorder.submit()
    }

    /// A part of a target, as a display shows it. `None`, with a line in the log, when it cannot be shown.
    fn shown_of(
        &mut self,
        index: targets::Index,
        [left, top, right, bottom]: [u32; 4],
        flip_y: bool,
    ) -> Result<Option<Shown>, Error> {
        let target = self.targets.target(index);
        let Shape { format, width, height, volume, .. } = target.shape;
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
            return Ok(None);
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
        let shown = Shown { image, part, width: size[0], height: size[1] };
        let colour = vk::ImageAspectFlags::COLOR;
        let (from, to) =
            (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let recorder = &mut self.recorder;
        target.set_layout(recorder, from)?;
        targets::change_layout(recorder, image, colour, vk::ImageLayout::UNDEFINED, to)?;
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(colour).layer_count(1);
        let (first, last) = if flip_y { (bottom, top) } else { (top, bottom) };
        let corner = |x: u32, y: u32, z| vk::Offset3D { x: x as i32, y: y as i32, z };
        // One pixel to one pixel, so that no filter plays a part. The image has the format without sRGB, so that the
        // bytes go to the display as they are.
        let blit = [vk::ImageBlit::default()
            .src_subresource(layers)
            .src_offsets([corner(left, first, 0), corner(right, last, 1)])
            .dst_subresource(layers)
            .dst_offsets([corner(0, 0, 0), corner(size[0], size[1], 1)])];
        let (source, near) = (target.image, vk::Filter::NEAREST);
        // SAFETY: both images live until the commands are done and are in these layouts, and the areas are inside.
        recorder.push(move |on| unsafe {
            on.gpu.device.cmd_blit_image(on.commands, source, from, image, to, &blit, near);
        })?;
        targets::change_layout(recorder, image, colour, to, from)?;
        Ok(Some(shown))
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
        let shape = Shape {
            at,
            format,
            width,
            height,
            layers: 1,
            volume: false,
            levels: 1,
            tiles,
            low_stencil: false,
            is_exact: true,
            keeps_pixels: false,
        };
        let bytes = shape.bytes();
        if !self.is_memory("a picture", at, bytes.end - bytes.start) {
            return Ok(None);
        }
        let pieces = vec![Piece { start: 0, at: Some(at.0), size: bytes.end - bytes.start }];
        self.shaped(shape, Arc::new(Place::new(pieces)), None, [false; 2])
    }

    /// What a draw needs before anything is recorded. The inner error says why the draw is left out. `later` is for a draw that
    /// comes later, see [`Scene::later`].
    fn programs_of(
        &mut self,
        state: &dyn EngineState,
        draw: &Draw<'_>,
        later: Option<&Later>,
    ) -> Result<Result<Programmed, String>, Error> {
        let regs = Regs(state.registers());
        let program = |index: usize| {
            let base = 0x2000 + index * 0x40;
            // The second vertex program is always on.
            (index == 1 || regs.get(base) & 1 != 0).then(|| regs.address(base + 0x14))
        };
        let is_mesh = matches!(draw.kind, DrawKind::Mesh { .. });
        const OTHERS: [(usize, &str); 4] = [
            (0, "a first vertex program"),
            (2, "a program for the control of tessellation"),
            (3, "a program for the points of tessellation"),
            (4, "a geometry program"),
        ];
        let mut others = OTHERS.iter().filter(|_| !is_mesh);
        if let Some((_, what)) = others.find(|&&(index, _)| program(index).is_some()) {
            return Ok(Err(format!("{what} is not supported yet")));
        }
        let (task, first) =
            if is_mesh { mesh::programs(regs) } else { (None, regs.address(0x2054)) };
        if let DrawKind::Mesh { first, count } = draw.kind {
            let Some(most) = self.gpu.meshes.as_ref().map(|(_, limits)| limits.groups) else {
                return Ok(Err("the card cannot run mesh programs".to_owned()));
            };
            if count > most {
                return Ok(Err(
                    "it has more groups of a mesh program than the card can run".to_owned()
                ));
            }
            if first != 0 {
                return Ok(Err(
                    "a mesh draw that does not start with task 0 is not supported".to_owned()
                ));
            }
        }
        let linked = regs.get(0x1234) & 1 != 0;

        let count = (regs.get(0x121c) & 0xf).min(8);
        let surfaces: Vec<Option<(Surface, Colour)>> = (0..count)
            .map(|index| {
                let surface = regs.colour(regs.get(0x121c) >> (4 + index * 3) & 7)?;
                Some((surface, self.colour_format(surface.format)?))
            })
            .collect();
        let mut scene = Scene {
            state,
            attributes: [TexelKind::Float; 32],
            targets: [TexelKind::Float; 8],
            sizes: ComputeSizes::default(),
            linked,
            mesh: mesh::Setup::default(),
            of_primitives: 0,
            written: 0,
            later,
        };
        if is_mesh {
            match mesh::setup(&mut self.recorder, &mut self.buffers, state)? {
                Ok(setup) => scene.mesh = setup,
                Err(why) => return Ok(Err(why)),
            }
        }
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
        let stages = [
            (if is_mesh { ShaderStage::Mesh } else { ShaderStage::Vertex }, Some(first)),
            (ShaderStage::Fragment, program(5)),
            (ShaderStage::Task, task),
        ];
        let mut shaders: making::Shaders = Default::default();
        for (shader, (stage, at)) in shaders.iter_mut().zip(stages) {
            let Some(at) = at else { continue };
            let (recorder, buffers) = (&mut self.recorder, &mut self.buffers);
            match self.programs.get(recorder, buffers, &scene, stage, at)? {
                Ok(found) => {
                    scene.of_primitives |= found.primitive_outputs;
                    scene.written |= found.outputs;
                    *shader = Some(found);
                }
                Err(why) => return Ok(Err(why)),
            }
        }
        let pixel = &shaders[1];
        let loses_points = self.gpu.meshes.as_ref().is_some_and(|(_, limits)| limits.loses_points);
        if is_mesh && loses_points && pixel.as_ref().is_some_and(|pixel| pixel.reads_point) {
            return Ok(Err(
                "the card's driver cannot compile a mesh program with this pixel program"
                    .to_owned(),
            ));
        }

        Ok(Ok(Programmed { linked, surfaces, stages, shaders }))
    }

    /// Lets the pipeline of a draw that comes later be made, as far as it can be known now.
    fn prepare(
        &mut self,
        state: &dyn EngineState,
        draw: &Draw<'_>,
        later: &Later,
    ) -> Result<(), Error> {
        // The state of a mesh draw is in memory for a good part.
        if draw.instances == 0 || matches!(draw.kind, DrawKind::Mesh { .. }) {
            return Ok(());
        }
        let Ok(found) = self.programs_of(state, draw, Some(later))? else { return Ok(()) };
        let regs = Regs(state.registers());
        let formats = found.surfaces.iter().map(|it| it.map(|(_, format)| format.view));
        let depth = regs.depth().filter(|_| uses_depth(regs));
        let key = Key {
            programs: making::numbers(&found.shaders),
            colours: formats.map(Option::unwrap_or_default).collect(),
            depth: depth.and_then(|it| self.gpu.depth_format(it.format)).unwrap_or_default(),
            class: draw::class_of(draw.topology),
        };
        self.makers.soon(key, &found.shaders, false)
    }

    fn draw(&mut self, state: &dyn EngineState, draw: &Draw<'_>) -> Result<(), Error> {
        let regs = Regs(state.registers());
        for what in fixed::missing(regs) {
            self.say(format!("graphics card: {what} is not supported yet"));
        }
        if draw.instances == 0 {
            return Ok(());
        }
        self.spread();
        let given = (self.buffers.merges, self.recorder.number());
        let Programmed { linked, surfaces, stages, shaders } =
            match self.programs_of(state, draw, None)? {
                Ok(found) => found,
                Err(why) => return self.refuse(&why),
            };
        let [Some(vertex), pixel, _] = &shaders else { return Ok(()) };
        let is_mesh = matches!(draw.kind, DrawKind::Mesh { .. });
        if draw.topology == 0 && !is_mesh {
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
        let mut constants = [Vec::new(), Vec::new(), Vec::new()];
        let mut uses = Uses::default();
        for ((bound, shader), (stage, _)) in constants.iter_mut().zip(&shaders).zip(stages) {
            let Some(shader) = shader else { continue };
            match self.bindings(state, stage, shader, linked, &mut uses)? {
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
        let mut depth = None;
        if let Some(surface) = regs.depth().filter(|_| uses_depth(regs)) {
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
        // What was given out before buffers became one, or before work was handed in, is out of date.
        if (self.buffers.merges, self.recorder.number()) != given {
            return Err(Error::Drawn(0, 0));
        }
        let area = area.vulkan();
        let mut fixed = match Fixed::new(regs, topology, clip.vulkan(), colours.len()) {
            Ok(fixed) => fixed,
            Err((what, number)) => {
                return self.refuse(&format!("the {what} {number:#x} is not known"));
            }
        };
        let is_read = |index| uses.images.iter().any(|it| it.index == index);
        let mut both = Vec::new();
        for (index, target) in colours.iter_mut().enumerate() {
            let blend = &mut fixed.blends[index];
            // A colour that the program does not give is not written.
            if outputs >> (index * 4) & 0xf == 0 {
                blend.mask = vk::ColorComponentFlags::empty();
            }
            if let Some((to, ..)) = *target
                && is_read(to)
            {
                if blend.mask.is_empty() {
                    *target = None;
                } else {
                    both.push(to);
                }
            }
        }
        // While a program reads the depths, they can be tested, but not written.
        let writes_depth = fixed.writes_depth();
        let mut read_depth = depth.map(|(to, ..)| to).filter(|&to| is_read(to));
        if writes_depth {
            both.extend(read_depth.take());
        }
        for index in both {
            if let Err(why) = self.read_a_copy(index, &mut uses, constants.iter_mut().flatten())? {
                return self.refuse(why);
            }
        }
        if let Some(Telling { uses: told, .. }) = &mut self.telling {
            told.push(format!(
                "  {:?} program {} at {:x?}, pixel program {:?} at {:x?}",
                stages[0].0,
                vertex.id,
                stages[0].1,
                pixel.as_ref().map(|pixel| pixel.id),
                stages[1].1
            ));
            let shapes = colours.iter().flatten().map(|(to, ..)| self.targets.target(*to).shape);
            told.extend(shapes.map(|shape| format!("  to {shape:x?}")));
            told.push(format!("  {topology:?}, {fixed:?}"));
            for location in (0..32).filter(|location| vertex.inputs >> (location * 4) & 0xf != 0) {
                let register = regs.get(0x1160 + location * 4);
                let stream = register as usize & 0x1f;
                let at = regs.address(0x1c04 + stream * 16);
                let mut first = [0; 16];
                let place = state.translate(GpuVa(at.0 + u64::from(register >> 7 & 0x3fff)));
                if let Some((place, left)) = place.filter(|place| place.1 >= 16)
                    && self.buffers.has(place, left.min(16))
                {
                    self.buffers.peek(place, &mut first);
                }
                told.push(format!(
                    "  attribute {location}: {register:#010x}, stream {:#x?} at {at:x?}, {first:x?}",
                    regs.get(0x1c00 + stream * 16)
                ));
            }
        }
        let mut key = Key {
            programs: making::numbers(&shaders),
            colours: Vec::new(),
            depth: depth.map_or(vk::Format::UNDEFINED, |(_, _, format)| format),
            class: draw::class(topology),
        };
        let mut to = Attachments { colours: Vec::new(), depth: None, area, layers };
        for (index, target) in colours.iter().enumerate() {
            let blend = &mut fixed.blends[index];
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
            self.drawn_to(target);
            let target = self.targets.target(target);
            key.colours.push(format.view);
            to.colours.push(target.view(
                &self.recorder,
                format.view,
                surface.first_layer,
                layers,
            )?);
        }
        if let Some((target, surface, format)) = depth {
            if writes_depth {
                self.drawn_to(target);
            }
            let target = self.targets.target(target);
            let view = target.view(&self.recorder, format, surface.first_layer, layers)?;
            // The layout for reading stays until something is written, as a change ends the rendering.
            let reading = vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            let layout = if read_depth.is_some() || !writes_depth && target.layout() == reading {
                reading
            } else {
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            };
            to.depth = Some((view, format::aspects(format), layout));
        }
        self.arrange(&uses, constants.iter_mut().flatten(), read_depth)?;
        if std::mem::take(&mut self.stores_wait) {
            self.recorder.full_barrier()?;
        }
        // Draws to blocks that share their memory wait for each other, which a layout does.
        let mut has_same = false;
        for &(index, ..) in colours.iter().flatten() {
            has_same |= self.targets.target(index).has_same();
        }
        if has_same || !self.recorder.is_drawing(&to) {
            for &(index, ..) in colours.iter().flatten() {
                let layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                self.targets.target(index).set_layout(&mut self.recorder, layout)?;
            }
            if let (Some((index, ..)), Some((.., layout))) = (depth, to.depth) {
                self.targets.target(index).set_layout(&mut self.recorder, layout)?;
            }
        }
        if !self.can_wait && !self.makers.is_ready(&key) {
            self.makers.next(&key, &shaders)?;
            if self.lacks.replace(key).is_none() {
                self.gpu.making.start();
            }
            return Err(Error::Waits);
        }
        let pipeline =
            self.makers.get(&mut self.recorder, &mut self.programs.kept, key, &shaders)?;
        if self.recorder.is_timed() {
            let shown = colours.iter().flatten().map(|it| it.0).chain(depth.map(|it| it.0)).next();
            let name = shown.map_or_else(String::new, |it| self.targets.target(it).shape.name());
            self.recorder.set_kind(|| format!("draws to {name}"));
        }
        self.draws.record(
            &mut self.recorder,
            pipeline,
            &shaders,
            constants,
            &to,
            fixed,
            (topology, restart),
            vertices,
            indices,
            draw,
        )?;
        self.report.draws += 1;
        self.stores_wait = !uses.buffers.is_empty() || uses.images.iter().any(|it| it.is_written);
        self.note_written(&uses);
        Ok(())
    }

    /// What a program's resources are at this point. [`Inner::arrange`] has to follow.
    fn bindings(
        &mut self,
        state: &dyn EngineState,
        stage: ShaderStage,
        shader: &Shader,
        linked: bool,
        uses: &mut Uses,
    ) -> Result<Result<Vec<Bound>, String>, Error> {
        let mut all = Vec::with_capacity(shader.resources.len());
        for resource in &shader.resources {
            let found = match *resource {
                Resource::ConstantBuffer { bank, size } => {
                    let (recorder, buffers) = (&mut self.recorder, &mut self.buffers);
                    let part =
                        self.draws.constant(recorder, buffers, state, stage, (bank, size))?;
                    part.map(Bound::Uniform)
                }
                Resource::StorageBuffer { bank, offset, written: is_written } => {
                    let place = self.storage(state, stage, bank, offset)?;
                    match place {
                        Ok((at, size)) => {
                            let part = self.buffers.sync(&mut self.recorder, at, size)?;
                            if is_written {
                                uses.buffers.push((at, size));
                            }
                            Ok(Bound::Storage((part.0, part.1, size)))
                        }
                        Err(why) => Err(why),
                    }
                }
                Resource::Texture { bank, offset, kind, depth, .. } => {
                    match self.word(state, stage, bank, offset)? {
                        Some(handle) => {
                            if let Some(Telling { uses: told, .. }) = &mut self.telling {
                                told.push(format!(
                                    "  {stage:?} bank {bank} at {offset:#x}: texture {handle:#x}"
                                ));
                            }
                            self.texture(state, handle, linked, kind, depth, uses)?
                        }
                        None => Err("a texture without a handle".to_owned()),
                    }
                }
                Resource::Image { bank, offset, kind, written, .. } => {
                    match self.word(state, stage, bank, offset)? {
                        Some(handle) => self.image(state, handle, linked, kind, written, uses)?,
                        None => Err("an image without a handle".to_owned()),
                    }
                }
            };
            match found {
                Ok(bound) => all.push(bound),
                Err(why) => return Ok(Err(why)),
            }
        }
        Ok(Ok(all))
    }

    /// A word of a constant buffer.
    fn word(
        &mut self,
        state: &dyn EngineState,
        stage: ShaderStage,
        bank: u32,
        offset: u32,
    ) -> Result<Option<u32>, Error> {
        let (recorder, buffers) = (&mut self.recorder, &mut self.buffers);
        textures::word(state, recorder, buffers, (stage, bank, offset))
    }

    /// The memory behind a pointer in a constant buffer, from where the program counts.
    fn storage(
        &mut self,
        state: &dyn EngineState,
        stage: ShaderStage,
        bank: u32,
        offset: u32,
    ) -> Result<Result<(PAddr, u64), String>, Error> {
        let mut words = [0; 3];
        for (word, at) in words.iter_mut().zip([offset, offset + 4, offset + 8]) {
            *word = self.word(state, stage, bank, at)?.unwrap_or(0);
        }
        let at = u64::from(words[1]) << 32 | u64::from(words[0]);
        let more = at % u64::from(self.gpu.host.storage_alignment.max(1));
        let Some((from, left)) = state.translate(GpuVa(at - more)) else {
            return Ok(Err("a storage buffer without memory is not supported".to_owned()));
        };
        // A guess: the word behind a pointer is the size, as NVN has it. Where it cannot be one, the memory goes on for as long
        // as it is mapped, up to a limit.
        const LONGEST: u64 = 1 << 20;
        let size = match u64::from(words[2]) {
            size if size != 0 && size + more <= left => size + more,
            _ => {
                self.say(
                    "graphics card: the size of a storage buffer is not known, and 1 MiB at most is taken"
                        .to_owned(),
                );
                left.min(LONGEST)
            }
        };
        let size = (size.next_multiple_of(4)).min(self.gpu.limits.max_storage_buffer_range.into());
        if !self.buffers.has(from, size) {
            return Ok(Err("a storage buffer outside of main memory".to_owned()));
        }
        Ok(Ok((from, size)))
    }

    /// The image that a handle names, as a program sees it: `kind` is the program's. `None` when there is none that it can
    /// see. That reads as zeros, and what is written there is lost, as in Lichii.
    fn seen(
        &mut self,
        state: &dyn EngineState,
        index: u32,
        kind: TextureKind,
        [is_image, is_written]: [bool; 2],
    ) -> Result<Result<Option<Seen>, String>, Error> {
        let entry_number = index;
        let table = Table::Textures;
        let entry = textures::entry(state, &mut self.recorder, &mut self.buffers, table, index)?;
        let Some(entry) = entry else {
            self.empty("a texture that is not in the table");
            return Ok(Ok(None));
        };
        let texture = match Texture::new(&entry.1) {
            Ok(texture) if texture.can_be(kind) => texture,
            Ok(texture) => {
                self.empty(&format!("a texture that is {:?} and not {kind:?}", texture.kind));
                return Ok(Ok(None));
            }
            Err(why) => return Ok(Err(format!("{why} are not supported"))),
        };
        let (image, view, number) = match texture.format {
            Format::Colour(image, _) if is_image && format::is_decoded(image) => {
                return Ok(Err("an image that is compressed is not supported".to_owned()));
            }
            // An image has no sRGB.
            Format::Colour(image, _) if is_image => (image, format::on_card(image), 0),
            Format::Colour(image, view) => (image, view, 0),
            Format::Depth(number, _) => match self.gpu.depth_format(number) {
                Some(format) => (format, format, number),
                None => return Ok(Err(format!("a texture of depth format {number:#x}"))),
            },
        };
        let (needed, what) = if is_image {
            (vk::FormatFeatureFlags::STORAGE_IMAGE, "images")
        } else {
            (vk::FormatFeatureFlags::SAMPLED_IMAGE, "textures")
        };
        if !self.gpu.supports(view, needed) {
            return Ok(Err(format!("the card has no {what} of {view:?}")));
        }
        let volume = texture.kind == TextureKind::D3;
        let mut shape = Shape {
            at: PAddr(0),
            format: image,
            width: texture.width,
            height: texture.height,
            layers: texture.layers,
            volume,
            levels: texture.levels,
            tiles: texture.tiles,
            low_stencil: number == 0x14,
            is_exact: true,
            keeps_pixels: false,
        }
        .kept_by(&self.gpu, number);
        let most = if volume {
            self.gpu.limits.max_image_dimension3_d
        } else {
            self.gpu.limits.max_image_dimension2_d
        };
        let largest = shape.width.max(shape.height);
        if largest > most || shape.layers > 2048 || shape.levels > 32 - largest.leading_zeros() {
            return Ok(Err("a texture is larger or has more levels than there can be".to_owned()));
        }
        if texture.tiles.old {
            self.say(
                "graphics card: textures have the first Switch's order inside of GOBs, as Lichii reads the headers"
                    .to_owned(),
            );
        }
        let Some(place) = self.place(state, texture.at, &shape) else {
            return Ok(Err("a texture outside of main memory".to_owned()));
        };
        let Some(at) = place.first() else {
            self.empty("a texture without memory");
            return Ok(Ok(None));
        };
        shape.at = at;
        let aspects = match texture.format {
            Format::Colour(..) => vk::ImageAspectFlags::COLOR,
            Format::Depth(_, true) => vk::ImageAspectFlags::STENCIL,
            Format::Depth(..) => vk::ImageAspectFlags::DEPTH,
        };
        if !format::aspects(image).contains(aspects) {
            return Ok(Err(format!("a texture without {aspects:?}")));
        }
        let name = (state.mappings().space, texture.at);
        let Some(index) = self.shaped(shape, place, Some(name), [false, is_written])? else {
            self.empty("a texture that is mostly without memory");
            return Ok(Ok(None));
        };
        let (kind, layers) = match kind {
            TextureKind::D3 => (vk::ImageViewType::TYPE_3D, 1),
            TextureKind::Cube => (vk::ImageViewType::CUBE, 6),
            TextureKind::CubeArray => (vk::ImageViewType::CUBE_ARRAY, texture.layers / 6 * 6),
            TextureKind::D2Array => (vk::ImageViewType::TYPE_2D_ARRAY, texture.layers),
            _ => (vk::ImageViewType::TYPE_2D, 1),
        };
        if let Some(Telling { uses: told, .. }) = &mut self.telling {
            let shape = self.targets.target(index).shape;
            told.push(format!(
                "  entry {entry_number:#x}: {texture:x?} as {view:?} from {shape:x?}"
            ));
        }
        let view = View {
            format: view,
            kind,
            aspects,
            first_layer: 0,
            layers,
            first_level: texture.first_level,
            levels: if is_image { 1 } else { texture.seen_levels },
            swizzle: if is_image { [vk::ComponentSwizzle::IDENTITY; 4] } else { texture.swizzle },
        };
        Ok(Ok(Some(Seen { entry, index, view, texels: texture.texels })))
    }

    /// Counts something that a program sees as empty.
    fn empty(&mut self, what: &str) {
        *self.report.empty.entry(what.to_owned()).or_default() += 1;
        self.say(format!("graphics card: {what} is read as zeros"));
    }

    /// What a handle names, if that is known and nothing changed since.
    fn known(
        &mut self,
        state: &dyn EngineState,
        name: &Name,
    ) -> Result<Option<(targets::Index, vk::ImageView, vk::Sampler)>, Error> {
        // Who is told of each step gets all lines.
        let known = self.handles.get_mut(name).filter(|_| self.telling.is_none());
        let Some(known) = known else { return Ok(None) };
        self.buffers.look();
        if (known.changes, known.dropped) != (state.mappings().changes, self.targets.dropped) {
            return Ok(None);
        }
        for entry in std::iter::once(&mut known.texture).chain(&mut known.sampler) {
            if !self.buffers.is_still(&mut self.recorder, entry)? {
                return Ok(None);
            }
        }
        let index = known.index;
        let target = self.targets.target(index);
        if known.place.as_ref().is_some_and(|place| !Arc::ptr_eq(place, &target.place)) {
            return Ok(None);
        }
        if name.used == (Used::Image { is_written: true }) {
            target.write();
        }
        let found = (index, known.view, known.through);
        self.targets.used(index);
        self.spread();
        if !self.targets.is_ready(index) {
            self.refresh(index, false)?;
        }
        Ok(Some(found))
    }

    /// Keeps what a handle names. A sampler comes with its entry.
    fn note(
        &mut self,
        state: &dyn EngineState,
        name: Name,
        seen: Seen,
        view: vk::ImageView,
        sampler: Option<((PAddr, Entry), vk::Sampler)>,
    ) -> Result<(), Error> {
        let mut read = |(at, words): (PAddr, Entry)| {
            // The guest can have written another one since.
            let is_same = self.buffers.words(&mut self.recorder, at)? == words;
            let stamp = self.buffers.stamp(&(at.0..at.0 + 32));
            Ok(is_same.then_some((at, stamp, words)))
        };
        let Some(texture) = read(seen.entry)? else { return Ok(()) };
        let entry = sampler.map(|(entry, _)| read(entry)).transpose()?;
        if entry == Some(None) {
            return Ok(());
        }
        let target = self.targets.target(seen.index);
        let place = target.has_parts().then(|| target.place.clone());
        let known = Known {
            changes: state.mappings().changes,
            dropped: self.targets.dropped,
            texture,
            sampler: entry.flatten(),
            index: seen.index,
            place,
            view,
            through: sampler.map_or(vk::Sampler::null(), |(_, sampler)| sampler),
        };
        if self.handles.len() >= MOST_KNOWN {
            self.handles.clear();
        }
        self.handles.insert(name, known);
        Ok(())
    }

    /// The texture and the sampler of a handle.
    fn texture(
        &mut self,
        state: &dyn EngineState,
        handle: u32,
        linked: bool,
        kind: TextureKind,
        compares: bool,
        uses: &mut Uses,
    ) -> Result<Result<Bound, String>, Error> {
        let name = Name::new(state, (handle, linked), kind, Used::Texture { compares });
        if let Some((index, view, through)) = self.known(state, &name)? {
            uses.images.push(ImageUse { index, view, is_image: false, is_written: false });
            return Ok(Ok(Bound::Texture(
                view,
                through,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )));
        }
        let [texture, sampler] = textures::indices(handle, linked);
        let seen = match self.seen(state, texture, kind, [false; 2])? {
            Ok(seen) => seen,
            Err(why) => return Ok(Err(why)),
        };
        let table = Table::Samplers;
        let entry = textures::entry(state, &mut self.recorder, &mut self.buffers, table, sampler)?;
        if entry.is_none() {
            self.empty("a sampler that is not in the table");
        }
        let words = entry.map_or(Entry::default(), |(_, words)| words);
        let through = seen.as_ref().map(|seen| (&seen.view, seen.texels));
        let key = SamplerKey::new(&self.gpu, words, compares, through);
        let view = match seen {
            Some(Seen { index, view, .. }) => {
                let view = self.targets.target(index).look(&self.recorder, view)?;
                uses.images.push(ImageUse { index, view, is_image: false, is_written: false });
                view
            }
            None => vk::ImageView::null(),
        };
        let sampler = match self.samplers.get(&key) {
            Some(&sampler) => sampler,
            None => {
                let most = self.gpu.borders.map_or(0, |borders| borders.most);
                let is_full = key.is_custom()
                    && self.samplers.keys().filter(|key| key.is_custom()).count() >= most;
                let (sampler, missing) = textures::sampler(&self.gpu, &key, is_full)?;
                self.samplers.insert(key, sampler);
                for what in missing {
                    self.say(format!("graphics card: {what} is not supported yet"));
                }
                sampler
            }
        };
        if let (Some(seen), Some(entry)) = (seen, entry) {
            self.note(state, name, seen, view, Some((entry, sampler)))?;
        }
        Ok(Ok(Bound::Texture(view, sampler, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)))
    }

    /// The image of a handle, to be read and written without a sampler.
    fn image(
        &mut self,
        state: &dyn EngineState,
        handle: u32,
        linked: bool,
        kind: TextureKind,
        is_written: bool,
        uses: &mut Uses,
    ) -> Result<Result<Bound, String>, Error> {
        let name = Name::new(state, (handle, linked), kind, Used::Image { is_written });
        if let Some((index, view, _)) = self.known(state, &name)? {
            uses.images.push(ImageUse { index, view, is_image: true, is_written });
            return Ok(Ok(Bound::Image(view)));
        }
        let [index, _] = textures::indices(handle, linked);
        Ok(match self.seen(state, index, kind, [true, is_written])? {
            Ok(Some(seen)) => {
                let index = seen.index;
                let view = self.targets.target(index).look(&self.recorder, seen.view)?;
                self.note(state, name, seen, view, None)?;
                uses.images.push(ImageUse { index, view, is_image: true, is_written });
                Ok(Bound::Image(view))
            }
            Ok(None) => Ok(Bound::Image(vk::ImageView::null())),
            Err(why) => Err(why),
        })
    }

    /// Gives the programs of a draw a copy of an image that they read and that the draw writes, made before the draw. On the
    /// console they read the image itself. That pixels which the same draw wrote are never expected there is a guess.
    fn read_a_copy<'a>(
        &mut self,
        index: targets::Index,
        uses: &mut Uses,
        bound: impl Iterator<Item = &'a mut Bound>,
    ) -> Result<Result<(), &'static str>, Error> {
        if uses.images.iter().any(|it| it.index == index && it.is_image) {
            return Ok(Err("it has an image without a sampler that it draws to"));
        }
        let target = self.targets.target(index);
        if target.sparse.is_some() {
            return Ok(Err("it reads a target with holes that it writes"));
        }
        let mut copy = target.another(&mut self.recorder)?;
        let mut views = Vec::new();
        for it in uses.images.extract_if(.., |it| it.index == index) {
            let shown = self.targets.target(index).shown_by(it.view);
            views.extend(shown.map(|shown| (it.view, copy.look(&self.recorder, shown))));
        }
        self.recorder.retire(copy.into_garbage());
        let views = views.into_iter().map(|(view, other)| Ok((view, other?)));
        let views = views.collect::<Result<Vec<_>, Error>>()?;
        for bound in bound {
            if let Bound::Texture(view, ..) = bound
                && let Some((_, other)) = views.iter().find(|(it, _)| it == view)
            {
                *view = *other;
            }
        }
        Ok(Ok(()))
    }

    /// Brings the images that programs use into their layouts, one of which can be the depth target of the draw. Nothing
    /// may load or store one after this.
    fn arrange<'a>(
        &mut self,
        uses: &Uses,
        bound: impl Iterator<Item = &'a mut Bound>,
        depth: Option<targets::Index>,
    ) -> Result<(), Error> {
        let mut views = Vec::new();
        for (at, it) in uses.images.iter().enumerate() {
            let is_same = |other: &ImageUse| other.index == it.index;
            let layout = if uses.images.iter().any(|other| is_same(other) && other.is_image) {
                vk::ImageLayout::GENERAL
            } else if depth == Some(it.index) {
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            };
            views.push((it.view, layout));
            if !uses.images[..at].iter().any(is_same) {
                self.targets.target(it.index).set_layout(&mut self.recorder, layout)?;
            }
        }
        for bound in bound {
            if let Bound::Texture(view, _, layout) = bound
                && let Some((_, wanted)) = views.iter().find(|(it, _)| it == view)
            {
                *layout = *wanted;
            }
        }
        Ok(())
    }

    /// Notes what programs that run now write.
    fn note_written(&mut self, uses: &Uses) {
        for it in uses.images.iter().filter(|it| it.is_written) {
            self.drawn_to(it.index);
        }
        for &(at, size) in &uses.buffers {
            self.buffers.written(at, size);
        }
    }

    /// The program of a launch. The inner error says why it cannot be used.
    fn program_of(
        &mut self,
        state: &dyn EngineState,
        qmd: &[u32],
        later: Option<&Later>,
    ) -> Result<Result<Arc<Shader>, String>, Error> {
        let word = |at: usize| qmd.get(at).copied().unwrap_or(0);
        let scene = Scene {
            state,
            attributes: [TexelKind::Float; 32],
            targets: [TexelKind::Float; 8],
            sizes: sizes_of(qmd),
            linked: word(11) >> 30 & 1 != 0,
            mesh: mesh::Setup::default(),
            of_primitives: 0,
            written: 0,
            later,
        };
        let at = GpuVa(u64::from(word(49) & 0x1_ffff) << 32 | u64::from(word(48)));
        let (recorder, buffers) = (&mut self.recorder, &mut self.buffers);
        self.programs.get(recorder, buffers, &scene, ShaderStage::Compute, at)
    }

    /// Lets the pipeline of a launch that comes later be made.
    fn prepare_launch(
        &mut self,
        state: &dyn EngineState,
        qmd: &[u32],
        later: &Later,
    ) -> Result<(), Error> {
        // What is no launch yet has sizes like these.
        let limits = self.gpu.limits.max_compute_work_group_size;
        let sizes = sizes_of(qmd);
        if sizes.workgroup.iter().zip(limits).any(|(&n, most)| n == 0 || n > most) {
            return Ok(());
        }
        let Ok(shader) = self.program_of(state, qmd, Some(later))? else { return Ok(()) };
        if shader.needs_subgroup32 && !self.gpu.host.subgroup32 {
            return Ok(());
        }
        self.makers.soon(Key::launch(&shader), &[Some(shader), None, None], false)
    }

    fn dispatch(&mut self, state: &dyn EngineState, qmd: &[u32]) -> Result<(), Error> {
        let word = |at: usize| qmd.get(at).copied().unwrap_or(0);
        self.spread();
        let given = (self.buffers.merges, self.recorder.number());
        let sizes = sizes_of(qmd);
        let grid = [word(12), word(13) & 0xffff, word(14) & 0xffff];
        let limits = self.gpu.limits;
        let all: u64 = sizes.workgroup.iter().map(|&size| u64::from(size)).product();
        if grid.iter().zip(limits.max_compute_work_group_count).any(|(&n, most)| n > most)
            || sizes.workgroup.iter().zip(limits.max_compute_work_group_size).any(|(&n, m)| n > m)
            || all > limits.max_compute_work_group_invocations.into()
            || sizes.shared > limits.max_compute_shared_memory_size
            || all == 0
        {
            return self
                .refuse(&format!("a launch of {grid:?} groups with {sizes:?} is too large"));
        }
        let linked = word(11) >> 30 & 1 != 0;
        let stage = ShaderStage::Compute;
        let shader = match self.program_of(state, qmd, None)? {
            Ok(shader) => shader,
            Err(why) => return self.refuse(&why),
        };
        if shader.needs_subgroup32 && !self.gpu.host.subgroup32 {
            return self.refuse("a Compute program needs 32 lanes, which the card cannot fix");
        }
        if let Some(Telling { uses: told, .. }) = &mut self.telling {
            let at = u64::from(word(49) & 0x1_ffff) << 32 | u64::from(word(48));
            told.push(format!("  program {} at {at:#x}, groups {grid:?}, {sizes:?}", shader.id));
        }
        let mut uses = Uses::default();
        let mut bound = match self.bindings(state, stage, &shader, linked, &mut uses)? {
            Ok(bound) => bound,
            Err(why) => return self.refuse(&why),
        };
        if (self.buffers.merges, self.recorder.number()) != given {
            return Err(Error::Drawn(0, 0));
        }
        self.arrange(&uses, bound.iter_mut(), None)?;
        let (key, shaders) = (Key::launch(&shader), [Some(shader.clone()), None, None]);
        let pipeline =
            self.makers.get(&mut self.recorder, &mut self.programs.kept, key, &shaders)?;
        self.draws.launch(&mut self.recorder, &shader, pipeline, &bound, grid)?;
        self.report.launches += 1;
        self.note_written(&uses);
        self.buffers.send_asked(&mut self.recorder)
    }

    /// Leaves a draw out, and says why.
    fn refuse(&mut self, why: &str) -> Result<(), Error> {
        *self.report.left_out.entry(why.to_owned()).or_default() += 1;
        if let Some(telling) = &mut self.telling {
            telling.uses.push(format!("  left out: {why}"));
        }
        self.say(format!("graphics card: a draw or launch is left out: {why}"));
        Ok(())
    }

    fn read_frame(&mut self) -> Result<Option<Frame>, Error> {
        let Some(shown) = self.shown.take() else { return Ok(None) };
        let frame = self.read_shown(&shown);
        self.shown = Some(shown);
        frame.map(Some)
    }

    fn read_shown(&mut self, shown: &Shown) -> Result<Frame, Error> {
        let (width, height) = (shown.width, shown.height);
        let what = (SHOWN, vk::ImageAspectFlags::COLOR);
        let mut rgba =
            targets::read_image(&mut self.recorder, shown.image, what, [width, height], 0, false)?;
        // A display has nothing behind the picture.
        for pixel in rgba.as_chunks_mut::<4>().0 {
            pixel[3] = 0xff;
        }
        Ok(Frame { width, height, rgba })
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
        let mut inner = lock(&self.inner);
        inner.run("a draw", |inner| inner.recorder.keep_busy());
        inner.run("a draw", |inner| inner.again(|inner| inner.draw(state, draw)));
        inner.step(|| format!("{:?}, {} instances", draw.kind, draw.instances));
    }

    fn try_draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>) -> bool {
        let mut inner = lock(&self.inner);
        let mut waits = false;
        inner.run("a draw", |inner| {
            inner.can_wait = false;
            let done = inner.again(|inner| inner.draw(state, draw));
            inner.can_wait = true;
            waits = matches!(done, Err(Error::Waits));
            if waits { Ok(()) } else { done }
        });
        if waits {
            if let Some(telling) = &mut inner.telling {
                telling.uses.clear();
            }
            return false;
        }
        inner.step(|| format!("{:?}, {} instances", draw.kind, draw.instances));
        true
    }

    fn wait(&mut self, time: Duration) -> bool {
        let inner = &mut *lock(&self.inner);
        let Some(key) = &inner.lacks else { return true };
        let is_there = inner.makers.wait(&mut inner.recorder, key, time);
        if is_there {
            inner.lacks = None;
            inner.gpu.making.end();
        }
        is_there
    }

    fn prepare(&mut self, state: &dyn EngineState, what: Upcoming<'_>, later: &Later) {
        let mut inner = lock(&self.inner);
        // This is a guess. When the work comes, it says what is wrong.
        let _ = match what {
            Upcoming::Draw(draw) => inner.prepare(state, draw, later),
            Upcoming::Launch(launch) => inner.prepare_launch(state, launch.qmd, later),
        };
    }

    fn clear(&mut self, state: &mut dyn EngineState, clear: &Clear) {
        let flags = ClearFlags(clear.flags);
        let mut inner = lock(&self.inner);
        inner.run("a clear", |inner| {
            if flags.channels() != 0 {
                inner.again(|inner| inner.clear_colour(state, clear))?;
            }
            if flags.depth() || flags.stencil() {
                inner.again(|inner| inner.clear_depth(state, clear))?;
            }
            Ok(())
        });
        inner.step(|| format!("a clear with {:#x}", clear.flags));
    }

    fn dispatch(&mut self, state: &mut dyn EngineState, dispatch: &Dispatch<'_>) {
        let mut inner = lock(&self.inner);
        inner.run("a launch", |inner| inner.recorder.keep_busy());
        inner.run("a launch", |inner| inner.again(|inner| inner.dispatch(state, dispatch.qmd)));
        inner.step(|| "a launch".to_owned());
    }

    fn copy(&mut self, state: &mut dyn EngineState, copy: Copy2d) -> bool {
        let mut done = false;
        let mut inner = lock(&self.inner);
        match copy {
            Copy2d::Blit => {
                inner.run("a blit", |inner| {
                    inner.again(|inner| {
                        done = inner.blit(state)?;
                        Ok(())
                    })
                });
                inner.step(|| "a blit".to_owned());
            }
            Copy2d::Copy => {
                inner.run("a copy", |inner| {
                    inner.again(|inner| {
                        done = inner.copy(state)?;
                        Ok(())
                    })
                });
                inner.step(|| "a copy".to_owned());
            }
        }
        done
    }

    fn inline_write(&mut self, at: PAddr, data: &[u8]) {
        lock(&self.inner).run("data of the command list", |inner| {
            if !inner.is_memory("data of the command list", at, data.len() as u64) {
                return Ok(());
            }
            inner.bring_back(&(at.0..at.0 + data.len() as u64))?;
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
            inner.bring_back(&(query.address.0..query.address.0 + data.len() as u64))?;
            inner.buffers.write_later(&mut inner.recorder, query.address, data, time)
        });
    }

    fn fence(&mut self, done: Box<dyn FnOnce() + Send>) {
        lock(&self.inner).run("a fence", |inner| {
            // The fence comes also when these copies cannot be made.
            let sent = inner.buffers.send_back(&mut inner.recorder, false);
            inner.recorder.call_after(done);
            inner.recorder.submit()?;
            sent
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
            inner.bring_back(&(at.0..at.0 + size))?;
            inner.buffers.flush(&mut inner.recorder, at, size)
        });
    }

    fn latest(&mut self, at: PAddr, out: &mut [u8]) -> bool {
        let mut inner = lock(&self.inner);
        let inner = &mut *inner;
        let size = out.len() as u64;
        if !inner.buffers.has(at, size) {
            return false;
        }
        let Some(is_pending) = inner.buffers.latest(&inner.recorder, at, out) else { return false };
        if is_pending {
            inner.run("a wait for a report", |inner| inner.recorder.full_barrier());
        }
        true
    }

    fn newer(&mut self) -> Vec<Range<u64>> {
        let inner = lock(&self.inner);
        inner.buffers.newer(&inner.recorder)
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
        lock(&self.inner).run("showing a picture", |inner| {
            inner.again(|inner| inner.present(layers, translate))?;
            inner.targets.trim(&mut inner.recorder)?;
            inner.collect(false)?;
            inner.targets.next_picture();
            Ok(())
        });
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
