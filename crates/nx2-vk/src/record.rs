//! Recording work for the card, handing it in, and what happens when it is done.
//!
//! One timeline semaphore counts the submissions. What a submission uses is kept until the count is there. A thread of
//! its own waits for the count, writes payloads to guest memory, and calls fences in order.
//!
//! Payloads are in one list, in order. Whoever has waited for the card writes those that are due before it writes anything
//! newer to guest memory. So nobody has to wait for a fence's function, which can do anything.

use std::collections::{BTreeMap, VecDeque};
use std::panic::Location;
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use ash::vk;
use nx2_mem::PhysicalMemory;
use nx2_types::{COUNTER_HZ, Clock, PAddr};

use crate::encode::{self, Bind, Encoder, On, Order};
use crate::gpu::{Error, Gpu, Named};
use crate::memory::{Memory, Part, Purpose};
use crate::times::Sums;

const CHUNK: u64 = 8 << 20;

/// The same for what [`Recorder::keep`] fills, and how many of them there are at most.
const KEPT: (u64, usize) = (4 << 20, 8);

/// What a fence calls.
type Call = Box<dyn FnOnce() + Send>;

/// Something to write to guest memory once the card has reached a count.
pub struct Write {
    count: u64,
    pub at: PAddr,
    pub data: Vec<u8>,
    /// The time goes into the 8 bytes from this place on.
    time: Option<usize>,
}

impl Write {
    /// Whether some of its bytes are only known when the card is done.
    pub fn has_time(&self) -> bool {
        self.time.is_some()
    }
}

/// The writes that are not done yet, the oldest first.
pub struct Writes {
    guest: PhysicalMemory,
    clock: Arc<dyn Clock>,
    list: Mutex<VecDeque<Write>>,
}

impl Writes {
    /// The time for a report, in nanoseconds. That the Switch 2 counts in these is the reference reading.
    fn time(&self) -> u64 {
        let ticks = u128::from(self.clock.ticks());
        (ticks * 1_000_000_000 / u128::from(COUNTER_HZ)) as u64
    }

    /// The list. While it is held, none of its writes are done.
    pub fn lock(&self) -> MutexGuard<'_, VecDeque<Write>> {
        self.list.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Does those that are due when the card has reached `count`.
    fn apply(&self, count: u64) {
        let mut list = self.lock();
        while list.front().is_some_and(|write| write.count <= count) {
            if let Some(mut write) = list.pop_front() {
                if let Some(at) = write.time {
                    write.data[at..at + 8].copy_from_slice(&self.time().to_le_bytes());
                }
                self.guest.copy_in(write.at, &write.data);
            }
        }
    }
}

/// A buffer with its memory.
#[derive(Debug)]
pub struct Buffer {
    pub handle: vk::Buffer,
    pub part: Part,
    pub size: u64,
}

/// Stages, and what they do.
pub type Access = (vk::PipelineStageFlags2, vk::AccessFlags2);

fn barrier(on: &mut On, from: Access, to: Access) {
    let barriers = [vk::MemoryBarrier2::default()
        .src_stage_mask(from.0)
        .src_access_mask(from.1)
        .dst_stage_mask(to.0)
        .dst_access_mask(to.1)];
    let info = vk::DependencyInfo::default().memory_barriers(&barriers);
    // SAFETY: the commands are being recorded, outside of any rendering.
    unsafe { on.gpu.device.cmd_pipeline_barrier2(on.commands, &info) };
}

fn full_barrier(on: &mut On) {
    let (all, written) = (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_WRITE);
    barrier(on, (all, written), (all, written | vk::AccessFlags2::MEMORY_READ));
}

/// The most bytes that wait in [`Recorder::scratch`].
const MOST_SPARE: u64 = 512 << 20;

/// Something that the card may still use.
pub enum Garbage {
    Buffer(Buffer),
    /// From [`Recorder::scratch`], and goes back to it.
    Scratch(Buffer),
    /// An image with its views and its memory, which can be in many parts.
    Image(vk::Image, Vec<vk::ImageView>, Vec<Part>),
    Part(Part),
    /// Its sets go back to it.
    Pool(vk::DescriptorPool),
}

/// What a rendering draws to.
#[derive(Clone, Debug, PartialEq)]
pub struct Attachments {
    /// The colour targets, null for a place without one.
    pub colours: Vec<vk::ImageView>,
    /// The depth target, which aspects it has, and its layout.
    pub depth: Option<(vk::ImageView, vk::ImageAspectFlags, vk::ImageLayout)>,
    pub area: vk::Rect2D,
    pub layers: u32,
}

macro_rules! counts {
    ($($(#[$doc:meta])* $name:ident,)*) => {
        /// What the card was given, for reports.
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct Given {
            $($(#[$doc])* pub $name: u64,)*
        }

        impl std::ops::Sub for Given {
            type Output = Self;
            fn sub(self, before: Self) -> Self {
                Self { $($name: self.$name - before.$name,)* }
            }
        }
    };
}

counts! {
    /// Draws.
    draws,
    /// Launches of compute programs.
    launches,
    /// Renderings that were begun by draws.
    renderings,
    /// Barriers.
    barriers,
    /// Descriptor sets.
    sets,
    /// Uploads.
    uploads,
    /// The bytes of these.
    uploaded,
    /// Submissions.
    submissions,
    /// How often the processor waited for a submission.
    waits,
    /// Microseconds that these took.
    waited,
    /// Microseconds that draws and launches waited for programs and pipelines.
    programs,
}

/// Descriptor sets in a pool.
const SETS: u32 = 512;

/// Bytes from [`Recorder::keep`].
#[derive(Clone, Copy)]
pub struct Kept {
    pub buffer: vk::Buffer,
    pub offset: u64,
    /// The number of the chunk that they are in.
    chunk: u64,
}

struct Chunk {
    buffer: Buffer,
    filled: u64,
}

type Batch = (u64, Vec<Call>);

/// Records, hands in and cleans up. All of it is behind the renderer's lock.
pub struct Recorder {
    pub gpu: Arc<Gpu>,
    pub memory: Memory,
    encoder: Encoder,
    timeline: vk::Semaphore,
    /// The count that what is recorded now will reach.
    next: u64,
    /// Counts how often images got memory, and whether the last time is newer than the last submission.
    binds: vk::Semaphore,
    bound: (u64, bool),
    /// Whether there is something for the next submission, and for the commands before it ([`Recorder::push`]).
    has_work: bool,
    has_early: bool,
    /// Whether [`Recorder::push`] adds to those before all that is recorded since the last submission, for copies to what
    /// that does not use yet. An open rendering stays open. They see all work that was handed in, and all the rest sees them.
    pub is_early: bool,
    /// The rendering that is open in the commands.
    open: Option<Attachments>,
    /// The pool that sets come from now, and how many it has left.
    pool_of_sets: Option<(vk::DescriptorPool, u32)>,
    idle_pools: Vec<vk::DescriptorPool>,
    garbage: VecDeque<(u64, Garbage)>,
    /// Buffers from [`Recorder::scratch`] that nothing uses, with those that were used last at the end.
    spare: Vec<Buffer>,
    chunk: Option<Chunk>,
    /// What [`Recorder::keep`] filled, the oldest first, and the number of the first of them.
    kept: VecDeque<Chunk>,
    kept_from: u64,
    full: VecDeque<(u64, Chunk)>,
    pub writes: Arc<Writes>,
    /// Fences since the last submission.
    calls: Vec<Call>,
    waiter: Option<(Sender<Batch>, JoinHandle<()>)>,
    pub astc: crate::astc::Decoder,
    /// Copies between rows and blocks.
    pub mover: crate::astc::Program,
    /// What puts pixels in blocks, and takes them out.
    pub tiler: crate::astc::Program,
    /// How many draws and launches there were since the last submission.
    steps: u32,
    /// The kind of the work from now on, when somebody times the card.
    kind: Option<String>,
    pub given: Given,
    /// Who waited for the card how often, and how long that took.
    pub waited_by: BTreeMap<&'static Location<'static>, (u64, Duration)>,
}

/// Waits for a count. What it stands for may not even be handed in yet, and never is after a failure.
fn wait(gpu: &Gpu, timeline: vk::Semaphore, value: u64) -> Result<(), Error> {
    wait_until(gpu, timeline, value, || gpu.failure().cloned())
}

fn wait_until(
    gpu: &Gpu,
    timeline: vk::Semaphore,
    value: u64,
    ends: impl Fn() -> Option<Error>,
) -> Result<(), Error> {
    /// How long until it looks again whether there was a failure.
    const SLICE: Duration = Duration::from_millis(200);
    let start = std::time::Instant::now();
    let (semaphores, values) = ([timeline], [value]);
    let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
    let result = loop {
        let left = gpu.patience.saturating_sub(start.elapsed()).min(SLICE);
        // SAFETY: the semaphore lives until the recorder is dropped, which ends the waiting thread first.
        match unsafe { gpu.device.wait_semaphores(&info, left.as_nanos() as u64) } {
            Err(vk::Result::TIMEOUT) => {}
            other => break other.named("vkWaitSemaphores"),
        }
        if let Some(why) = ends() {
            return Err(why);
        }
        if start.elapsed() >= gpu.patience {
            break Err(Error::NoAnswer("waiting for its work", gpu.patience));
        }
    };
    result.inspect_err(|error| gpu.check(error))
}

impl Recorder {
    pub fn new(gpu: Arc<Gpu>, guest: PhysicalMemory, clock: Arc<dyn Clock>) -> Result<Self, Error> {
        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        // SAFETY: timeline semaphores are on.
        let mut made = [vk::Semaphore::null(); 2];
        for semaphore in &mut made {
            // SAFETY: timeline semaphores are on.
            match unsafe { gpu.device.create_semaphore(&info, None) } {
                Ok(new) => *semaphore = new,
                Err(why) => {
                    // SAFETY: nothing uses the first semaphore, which can be null.
                    unsafe { gpu.device.destroy_semaphore(made[0], None) };
                    return Err(Error::Call("vkCreateSemaphore", why));
                }
            }
        }
        let [timeline, binds] = made;
        let encoder = Encoder::new(gpu.clone(), timeline)?;
        let writes = Arc::new(Writes { guest, clock, list: Mutex::default() });
        let (sender, batches) = channel::<Batch>();
        let thread = {
            let (gpu, writes) = (gpu.clone(), writes.clone());
            std::thread::Builder::new()
                .name("nx2 fences".to_owned())
                .spawn(move || {
                    for (count, calls) in batches {
                        // Without an answer nothing is said to be done.
                        if wait(&gpu, timeline, count).is_err() {
                            return;
                        }
                        writes.apply(count);
                        for call in calls {
                            call();
                        }
                    }
                })
                .expect("the system can start a thread")
        };
        Ok(Self {
            memory: Memory::new(gpu.clone()),
            gpu,
            encoder,
            timeline,
            next: 1,
            binds,
            bound: (0, false),
            has_work: false,
            has_early: false,
            is_early: false,
            open: None,
            pool_of_sets: None,
            idle_pools: Vec::new(),
            garbage: VecDeque::new(),
            spare: Vec::new(),
            chunk: None,
            kept: VecDeque::new(),
            kept_from: 0,
            full: VecDeque::new(),
            writes,
            calls: Vec::new(),
            waiter: Some((sender, thread)),
            astc: crate::astc::Decoder::default(),
            mover: crate::astc::Program::default(),
            tiler: crate::astc::Program::default(),
            steps: 0,
            kind: None,
            given: Given::default(),
            waited_by: BTreeMap::new(),
        })
    }

    /// Gives back what the card is done with.
    pub fn clean(&mut self) -> Result<(), Error> {
        // SAFETY: the semaphore is alive.
        let done = unsafe { self.gpu.device.get_semaphore_counter_value(self.timeline) }
            .named("vkGetSemaphoreCounterValue")?;
        while self.garbage.front().is_some_and(|&(value, _)| value <= done) {
            if let Some((_, garbage)) = self.garbage.pop_front() {
                self.destroy(garbage);
            }
        }
        Ok(())
    }

    /// The card is done with it.
    fn destroy(&mut self, garbage: Garbage) {
        let device = &self.gpu.device;
        match garbage {
            Garbage::Buffer(buffer) => {
                // SAFETY: the submissions that used it are done, and it is destroyed once, as it was moved here.
                unsafe { device.destroy_buffer(buffer.handle, None) };
                self.memory.free(buffer.part);
            }
            Garbage::Scratch(buffer) => {
                self.spare.push(buffer);
                while self.spare.iter().map(|buffer| buffer.size).sum::<u64>() > MOST_SPARE {
                    let oldest = self.spare.remove(0);
                    self.destroy(Garbage::Buffer(oldest));
                }
            }
            Garbage::Part(part) => self.memory.free(part),
            Garbage::Image(image, views, parts) => {
                // SAFETY: as above.
                unsafe {
                    for view in views {
                        device.destroy_image_view(view, None);
                    }
                    device.destroy_image(image, None);
                }
                parts.into_iter().for_each(|part| self.memory.free(part));
            }
            Garbage::Pool(pool) => {
                let flags = vk::DescriptorPoolResetFlags::empty();
                // SAFETY: as above. A pool that cannot be reset is destroyed.
                match unsafe { device.reset_descriptor_pool(pool, flags) } {
                    Ok(()) => self.idle_pools.push(pool),
                    // SAFETY: as above.
                    Err(_) => unsafe { device.destroy_descriptor_pool(pool, None) },
                }
            }
        }
    }

    /// Destroys something once the work so far is done.
    pub fn retire(&mut self, garbage: Garbage) {
        self.garbage.push_back((self.next, garbage));
    }

    /// Adds commands, outside of any rendering. They are recorded on another thread, so `work` owns all that it names, and
    /// what that is on the card lives until they are done.
    pub fn push(&mut self, work: impl FnOnce(&mut On) + Send + 'static) -> Result<(), Error> {
        self.begin()?;
        if self.is_early {
            if !std::mem::replace(&mut self.has_early, true) {
                self.encoder.add(Order::RecordEarly(Box::new(full_barrier)));
            }
            self.encoder.add(Order::RecordEarly(Box::new(work)));
            return Ok(());
        }
        if self.open.take().is_some() {
            // SAFETY: a rendering is open in these commands.
            let end = |on: &mut On| unsafe { on.gpu.device.cmd_end_rendering(on.commands) };
            self.encoder.add(Order::Record(Box::new(end)));
        }
        if let Some(kind) = &self.kind {
            let kind = kind.clone();
            let mark = |on: &mut On| on.times.mark(&on.gpu.device, on.commands, kind);
            self.encoder.add(Order::Record(Box::new(mark)));
        }
        self.encoder.add(Order::Record(Box::new(work)));
        Ok(())
    }

    /// The same inside of the rendering that [`Recorder::drawing`] opened.
    pub fn push_draw(&mut self, work: impl FnOnce(&mut On) + Send + 'static) {
        debug_assert!(self.open.is_some(), "a rendering is open");
        self.encoder.add(Order::Record(Box::new(work)));
    }

    /// There is a next submission from now on, for what [`Recorder::retire`] gets or for a fence.
    pub fn begin(&mut self) -> Result<(), Error> {
        if !std::mem::replace(&mut self.has_work, true) {
            self.clean()?;
        }
        Ok(())
    }

    /// The kind of the work from now on, when somebody times the card. Gives the one before.
    pub fn set_kind(&mut self, kind: impl FnOnce() -> String) -> Option<String> {
        self.kind.is_some().then(|| self.kind.replace(kind())).flatten()
    }

    /// Goes back to what [`Recorder::set_kind`] gave.
    pub fn restore_kind(&mut self, kind: Option<String>) {
        if self.kind.is_some() && kind.is_some() {
            self.kind = kind;
        }
    }

    pub fn is_timed(&self) -> bool {
        self.kind.is_some()
    }

    /// Times the card's work from now on, or no longer.
    pub fn time_card(&mut self, is_on: bool) -> Result<(), Error> {
        self.finish()?;
        let clock = is_on.then_some((self.gpu.limits.timestamp_period, self.gpu.clock_bits));
        self.kind = is_on.then(String::new);
        self.encoder.add(Order::Record(Box::new(move |on| on.times.turn_on(clock))));
        self.has_work = true;
        self.finish()?;
        self.encoder.settle();
        Ok(())
    }

    /// How long the card took for what.
    pub fn card_times(&self) -> Sums {
        encode::sums(&self.encoder.sums)
    }

    /// Opens a rendering to `wanted` that keeps what is there. Whether it was opened just now, so that state from before
    /// cannot be relied on. The images are in the layouts for it.
    pub fn drawing(&mut self, wanted: &Attachments) -> Result<bool, Error> {
        if self.is_drawing(wanted) {
            return Ok(false);
        }
        let to = wanted.clone();
        self.push(move |on| {
            let attachment = |view| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
            };
            let colour = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
            let colours: Vec<_> =
                to.colours.iter().map(|&view| attachment(view).image_layout(colour)).collect();
            let mut info = vk::RenderingInfo::default()
                .render_area(to.area)
                .layer_count(to.layers)
                .color_attachments(&colours);
            let depth;
            if let Some((view, aspects, layout)) = to.depth {
                depth = attachment(view).image_layout(layout);
                if aspects.contains(vk::ImageAspectFlags::DEPTH) {
                    info = info.depth_attachment(&depth);
                }
                if aspects.contains(vk::ImageAspectFlags::STENCIL) {
                    info = info.stencil_attachment(&depth);
                }
            }
            // SAFETY: the views live until the commands are done, and the caller has checked the area and the layers.
            unsafe { on.gpu.device.cmd_begin_rendering(on.commands, &info) };
        })?;
        self.given.renderings += 1;
        self.open = Some(wanted.clone());
        Ok(true)
    }

    /// Whether a rendering to `wanted` is open.
    pub fn is_drawing(&self, wanted: &Attachments) -> bool {
        self.open.as_ref() == Some(wanted)
    }

    /// The number that says whether something from [`Recorder::upload`] can still be used: it can while this stays.
    pub fn number(&self) -> u64 {
        self.next
    }

    /// A descriptor set for the commands that are recorded now.
    pub fn set(&mut self, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet, Error> {
        let (pool, left) = match self.pool_of_sets {
            Some(pool) if pool.1 != 0 => pool,
            old => {
                if let Some((pool, _)) = old {
                    self.retire(Garbage::Pool(pool));
                }
                (self.new_pool()?, SETS)
            }
        };
        self.pool_of_sets = Some((pool, left - 1));
        let layouts = [layout];
        let info =
            vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts);
        // SAFETY: the pool has room for this set, or says that it has not.
        match unsafe { self.gpu.device.allocate_descriptor_sets(&info) } {
            Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL)
                if left < SETS =>
            {
                self.pool_of_sets = Some((pool, 0));
                self.set(layout)
            }
            sets => {
                self.given.sets += 1;
                Ok(sets.named("vkAllocateDescriptorSets")?[0])
            }
        }
    }

    fn new_pool(&mut self) -> Result<vk::DescriptorPool, Error> {
        if let Some(pool) = self.idle_pools.pop() {
            return Ok(pool);
        }
        // More than most programs have. A pool that runs out of one kind is replaced.
        let sizes = [
            vk::DescriptorType::UNIFORM_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::STORAGE_IMAGE,
        ]
        .map(|kind| vk::DescriptorPoolSize::default().ty(kind).descriptor_count(SETS * 16));
        let info = vk::DescriptorPoolCreateInfo::default().max_sets(SETS).pool_sizes(&sizes);
        // SAFETY: a plain call.
        unsafe { self.gpu.device.create_descriptor_pool(&info, None) }
            .named("vkCreateDescriptorPool")
    }

    /// Hands in what is recorded when it is much and the card has nothing to do, so that both work at the same time. Call it
    /// for each draw and launch, where nothing that was given out before is used any more.
    pub fn keep_busy(&mut self) -> Result<(), Error> {
        /// From how many on. It is a guess: a submission takes time itself, and commands after it set their state anew.
        const MUCH: u32 = 128;
        /// The question costs some time, too.
        const EACH: u32 = 16;
        self.steps += 1;
        if self.steps < MUCH || !self.steps.is_multiple_of(EACH) || !self.has_work {
            return Ok(());
        }
        // SAFETY: the semaphore is alive.
        let done = unsafe { self.gpu.device.get_semaphore_counter_value(self.timeline) }
            .named("vkGetSemaphoreCounterValue")?;
        if done + 1 >= self.next { self.submit() } else { Ok(()) }
    }

    /// Hands in what is recorded.
    pub fn submit(&mut self) -> Result<(), Error> {
        self.submit_with(None, None)
    }

    /// The same, for copies that wait for `before` and that `after` is signalled behind. Both are for another device, which
    /// may wait for `after` once this returns.
    pub fn submit_with(
        &mut self,
        before: Option<vk::Semaphore>,
        after: Option<vk::Semaphore>,
    ) -> Result<(), Error> {
        if let Some(failure) = self.gpu.failure() {
            return Err(failure.clone());
        }
        if std::mem::take(&mut self.has_work) {
            self.steps = 0;
            if self.open.take().is_some() {
                // SAFETY: a rendering is open in these commands.
                let end = |on: &mut On| unsafe { on.gpu.device.cmd_end_rendering(on.commands) };
                self.encoder.add(Order::Record(Box::new(end)));
            }
            if std::mem::take(&mut self.has_early) {
                self.encoder.add(Order::RecordEarly(Box::new(full_barrier)));
            }
            let all = vk::PipelineStageFlags2::ALL_COMMANDS;
            let mut signals = vec![(self.timeline, self.next, all)];
            signals.extend(after.map(|after| (after, 0, all)));
            let mut waits = Vec::new();
            waits.extend(before.map(|before| (before, 0, vk::PipelineStageFlags2::COPY)));
            if std::mem::take(&mut self.bound.1) {
                waits.push((self.binds, self.bound.0, all));
            }
            self.encoder.add(Order::Submit { waits, signals });
            self.encoder.send();
            if after.is_some() {
                self.encoder.settle();
            }
            self.given.submissions += 1;
            self.next += 1;
        }
        if (!self.calls.is_empty() || !self.writes.lock().is_empty())
            && let Some((waiter, _)) = &self.waiter
        {
            // The thread ends early only when the card failed, and then nothing is done any more.
            let _ = waiter.send((self.next - 1, std::mem::take(&mut self.calls)));
        }
        Ok(())
    }

    /// Gives parts of an image other memory, before the commands that are recorded now. With `after`, all commands before
    /// this are handed in, and done first: they may still use what goes away.
    pub fn bind(
        &mut self,
        image: vk::Image,
        blocks: Vec<vk::SparseImageMemoryBind>,
        tails: Vec<vk::SparseMemoryBind>,
        after: bool,
    ) -> Result<(), Error> {
        if after {
            self.submit()?;
        }
        // Those before this one come first as well.
        let mut waits = vec![(self.binds, self.bound.0)];
        waits.extend(after.then_some((self.timeline, self.next - 1)));
        let signal = (self.binds, self.bound.0 + 1);
        self.encoder.add(Order::Bind(Bind { image, blocks, tails, waits, signal }));
        self.bound = (self.bound.0 + 1, true);
        Ok(())
    }

    /// Hands in what is recorded, and waits until all of it is done and its writes are in guest memory.
    #[track_caller]
    pub fn finish(&mut self) -> Result<(), Error> {
        self.submit()?;
        let start = std::time::Instant::now();
        wait(&self.gpu, self.timeline, self.next - 1)?;
        self.note_wait(start);
        self.writes.apply(self.next - 1);
        Ok(())
    }

    /// Waits until the card has done a submission by its number, the next one included.
    #[track_caller]
    pub fn wait_for(&mut self, count: u64) -> Result<(), Error> {
        if count >= self.next {
            return self.finish();
        }
        // SAFETY: the semaphore is alive.
        let done = unsafe { self.gpu.device.get_semaphore_counter_value(self.timeline) }
            .named("vkGetSemaphoreCounterValue")?;
        if done < count {
            let start = std::time::Instant::now();
            wait(&self.gpu, self.timeline, count)?;
            self.note_wait(start);
        }
        self.writes.apply(count);
        Ok(())
    }

    #[track_caller]
    fn note_wait(&mut self, start: std::time::Instant) {
        self.given.waits += 1;
        let time = start.elapsed();
        self.given.waited += time.as_micros() as u64;
        let by = self.waited_by.entry(Location::caller()).or_default();
        *by = (by.0 + 1, by.1 + time);
    }

    /// Waits for the card and gives back the memory of all that was retired.
    pub fn release(&mut self) -> Result<(), Error> {
        // Garbage waits for the submission after it, so there has to be one.
        self.begin()?;
        self.finish()?;
        self.clean()
    }

    /// Calls a function once the work so far is done and its writes are in guest memory. It goes out with the next
    /// submission.
    pub fn call_after(&mut self, call: Call) {
        self.calls.push(call);
    }

    /// Writes to guest memory once the work so far is done, after all such writes before it.
    /// With `time`, 8 bytes from that place of `data` on get the time then.
    pub fn write_after(
        &mut self,
        at: PAddr,
        data: Vec<u8>,
        time: Option<usize>,
    ) -> Result<(), Error> {
        // With a recording there is a submission that reaches the count.
        self.begin()?;
        self.writes.lock().push_back(Write { count: self.next, at, data, time });
        Ok(())
    }

    /// A buffer of at least `size` bytes for something between two copies. What is in it is not defined. It goes back with
    /// [`Garbage::Scratch`]: large memory from the driver takes long, and images go to memory and back all the time.
    pub fn scratch(&mut self, size: u64) -> Result<Buffer, Error> {
        use vk::BufferUsageFlags as U;
        for is_cleaned in [false, true] {
            if is_cleaned {
                self.clean()?;
            }
            // The smallest that is large enough, but none that is much too large.
            let spare = self.spare.iter().enumerate();
            let fits = spare.filter(|(_, it)| (size..=size * 4).contains(&it.size));
            if let Some((index, _)) = fits.min_by_key(|(_, it)| it.size) {
                return Ok(self.spare.remove(index));
            }
        }
        let usage = U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST;
        self.buffer(size, usage, Purpose::Card)
    }

    /// Frees the buffers that [`Recorder::scratch`] keeps.
    pub fn drop_spare(&mut self) {
        for buffer in std::mem::take(&mut self.spare) {
            self.destroy(Garbage::Buffer(buffer));
        }
    }

    /// Makes a buffer.
    pub fn buffer(
        &mut self,
        size: u64,
        usage: vk::BufferUsageFlags,
        purpose: Purpose,
    ) -> Result<Buffer, Error> {
        let address = if self.gpu.has_addresses() {
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        } else {
            vk::BufferUsageFlags::empty()
        };
        let info = vk::BufferCreateInfo::default().size(size).usage(usage | address);
        // SAFETY: the size is not zero, and at most what the card allows, which the callers see to.
        let handle =
            unsafe { self.gpu.device.create_buffer(&info, None) }.named("vkCreateBuffer")?;
        // SAFETY: the buffer was just made.
        let needs = unsafe { self.gpu.device.get_buffer_memory_requirements(handle) };
        let part = match self.memory.take(needs, purpose, false) {
            Ok(part) => part,
            Err(error) => {
                // SAFETY: nothing uses it.
                unsafe { self.gpu.device.destroy_buffer(handle, None) };
                return Err(error);
            }
        };
        // SAFETY: the part has the size, place and type that the buffer needs, and is bound this one time.
        let bound = unsafe { self.gpu.device.bind_buffer_memory(handle, part.memory, part.offset) };
        let buffer = Buffer { handle, part, size };
        match bound {
            Ok(()) => Ok(buffer),
            Err(why) => {
                self.destroy(Garbage::Buffer(buffer));
                Err(Error::Call("vkBindBufferMemory", why))
            }
        }
    }

    /// Lets `fill` write `size` bytes that the commands recorded now can read. Gives the buffer and the offset.
    pub fn upload(
        &mut self,
        size: u64,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<(vk::Buffer, u64), Error> {
        // What a copy to an image, a uniform buffer and the largest pixel need.
        let step = self.gpu.limits.min_uniform_buffer_offset_alignment.max(16);
        let taken = size.next_multiple_of(step);
        self.given.uploads += 1;
        self.given.uploaded += size;
        if self.chunk.as_ref().is_none_or(|chunk| chunk.filled + taken > chunk.buffer.size) {
            if let Some(chunk) = self.chunk.take() {
                self.full.push_back((self.next, chunk));
            }
            self.clean()?;
            // SAFETY: the semaphore is alive.
            let done = unsafe { self.gpu.device.get_semaphore_counter_value(self.timeline) }
                .named("vkGetSemaphoreCounterValue")?;
            let free = self
                .full
                .iter()
                .position(|(value, chunk)| *value <= done && chunk.buffer.size >= taken);
            let buffer = match free.and_then(|index| self.full.remove(index)) {
                Some((_, chunk)) => chunk.buffer,
                None => self.buffer(
                    taken.max(CHUNK),
                    vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::UNIFORM_BUFFER
                        | vk::BufferUsageFlags::VERTEX_BUFFER
                        | vk::BufferUsageFlags::INDEX_BUFFER,
                    Purpose::Upload,
                )?,
            };
            self.chunk = Some(Chunk { buffer, filled: 0 });
            // Two spare chunks stay. The rest was for a moment with much to upload.
            while self.full.len() > 2 && self.full.front().is_some_and(|(value, _)| *value <= done)
            {
                if let Some((_, chunk)) = self.full.pop_front() {
                    self.destroy(Garbage::Buffer(chunk.buffer));
                }
            }
        }
        let chunk = self.chunk.as_mut().expect("it was made above");
        let at = chunk.filled;
        chunk.filled += taken;
        // The card reads only what was handed out before, up to `at`.
        fill(chunk.buffer.part.bytes(at..at + size));
        Ok((chunk.buffer.handle, at))
    }

    /// The same for what later commands can read, too, for as long as [`Recorder::has`] it. The oldest
    /// go first.
    pub fn keep(&mut self, size: u64, fill: impl FnOnce(&mut [u8])) -> Result<Kept, Error> {
        let taken = size.next_multiple_of(self.gpu.limits.min_uniform_buffer_offset_alignment);
        self.given.uploads += 1;
        self.given.uploaded += size;
        if self.kept.back().is_none_or(|chunk| chunk.filled + taken > chunk.buffer.size) {
            if self.kept.len() >= KEPT.1
                && let Some(old) = self.kept.pop_front()
            {
                self.kept_from += 1;
                self.retire(Garbage::Buffer(old.buffer));
            }
            let usage = vk::BufferUsageFlags::UNIFORM_BUFFER;
            let buffer = self.buffer(taken.max(KEPT.0), usage, Purpose::Upload)?;
            self.kept.push_back(Chunk { buffer, filled: 0 });
        }
        let number = self.kept_from + self.kept.len() as u64 - 1;
        let chunk = self.kept.back_mut().expect("it was made above");
        let at = chunk.filled;
        chunk.filled += taken;
        // The card reads only what was handed out before, up to `at`.
        fill(chunk.buffer.part.bytes(at..at + size));
        Ok(Kept { buffer: chunk.buffer.handle, offset: at, chunk: number })
    }

    /// Whether these bytes are still there.
    pub fn has(&self, kept: &Kept) -> bool {
        kept.chunk >= self.kept_from
    }

    /// Bytes of a buffer from [`Recorder::upload`].
    pub fn uploaded(&self, buffer: vk::Buffer) -> u64 {
        let all = self.chunk.iter().chain(self.full.iter().map(|(_, chunk)| chunk));
        all.map(|chunk| &chunk.buffer).find(|it| it.handle == buffer).map_or(0, |it| it.size)
    }

    /// Records copies into a new buffer with `copy`, hands everything in, waits, and gives the bytes.
    #[track_caller]
    pub fn read_back(
        &mut self,
        size: u64,
        copy: impl FnOnce(&mut Self, vk::Buffer) -> Result<(), Error>,
    ) -> Result<Vec<u8>, Error> {
        let mut buffer =
            self.buffer(size, vk::BufferUsageFlags::TRANSFER_DST, Purpose::ReadBack)?;
        let recorded = copy(self, buffer.handle).and_then(|()| {
            self.barrier(
                (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE),
                (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ),
            )
        });
        // Not in a closure, which would be the caller that is noted.
        let read = match recorded {
            Ok(()) => self.finish(),
            Err(why) => Err(why),
        };
        // The card is done with the buffer, as `finish` has waited.
        let read = read.map(|()| buffer.part.bytes(0..size).to_vec());
        self.retire(Garbage::Buffer(buffer));
        read
    }

    /// Copies ranges of a buffer that are inside of both. As with the next ones, the caller keeps both sides until the work
    /// that is recorded now is done.
    pub fn copy_buffer(
        &mut self,
        [from, to]: [vk::Buffer; 2],
        copies: Vec<vk::BufferCopy>,
    ) -> Result<(), Error> {
        // SAFETY: the caller's promise.
        self.push(move |on| unsafe {
            on.gpu.device.cmd_copy_buffer(on.commands, from, to, &copies);
        })
    }

    /// Fills a part of a buffer.
    pub fn fill_buffer(
        &mut self,
        buffer: vk::Buffer,
        [offset, size]: [u64; 2],
        word: u32,
    ) -> Result<(), Error> {
        // SAFETY: the caller's promise.
        self.push(move |on| unsafe {
            on.gpu.device.cmd_fill_buffer(on.commands, buffer, offset, size, word);
        })
    }

    /// Copies parts of an image, which is in the layout for it, to a buffer that has room for them.
    pub fn copy_from_image(
        &mut self,
        image: vk::Image,
        to: vk::Buffer,
        copies: Vec<vk::BufferImageCopy>,
    ) -> Result<(), Error> {
        let layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        // SAFETY: the caller's promise.
        self.push(move |on| unsafe {
            on.gpu.device.cmd_copy_image_to_buffer(on.commands, image, layout, to, &copies);
        })
    }

    /// Copies parts of an image, which is in the layout for it, from a buffer that has all of them.
    pub fn copy_to_image(
        &mut self,
        from: vk::Buffer,
        image: vk::Image,
        copies: Vec<vk::BufferImageCopy>,
    ) -> Result<(), Error> {
        let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        // SAFETY: the caller's promise.
        self.push(move |on| unsafe {
            on.gpu.device.cmd_copy_buffer_to_image(on.commands, from, image, layout, &copies);
        })
    }

    /// Everything of `from` before this is done and seen before anything of `to` after it.
    pub fn barrier(&mut self, from: Access, to: Access) -> Result<(), Error> {
        self.given.barriers += 1;
        self.push(move |on| barrier(on, from, to))
    }

    /// All work before it is done, and seen, before any after it.
    pub fn full_barrier(&mut self) -> Result<(), Error> {
        self.given.barriers += 1;
        self.push(full_barrier)
    }

    /// Hands in the rest, waits for it, and ends the thread, so that all fences are called. Whether the card is done, and
    /// everything that was made can be destroyed.
    fn stop(&mut self) -> bool {
        let finished = self.finish().and_then(|()| wait(&self.gpu, self.binds, self.bound.0));
        if let Some((sender, thread)) = self.waiter.take() {
            drop(sender);
            // A fence that panicked has said so already.
            let _ = thread.join();
        }
        self.encoder.settle();
        if finished.is_err() {
            // What the card did get before a failure is done first, or the card is lost.
            for (semaphore, count) in
                [self.timeline, self.binds].into_iter().zip(self.encoder.handed())
            {
                if let Err(why) = wait_until(&self.gpu, semaphore, count, || None) {
                    self.gpu.fail(&why);
                }
            }
        }
        self.encoder.close();
        !matches!(finished, Err(Error::NoAnswer(..)))
            && !matches!(self.gpu.failure(), Some(Error::NoAnswer(..)))
    }

    /// Ends all work and destroys what is left, `rest` included. Without an answer from the card, everything stays, as it
    /// may still be in use, and this gives `false`.
    pub fn close(&mut self, rest: impl IntoIterator<Item = Garbage>) -> bool {
        if !self.stop() {
            return false;
        }
        for garbage in rest {
            self.destroy(garbage);
        }
        while let Some((_, garbage)) = self.garbage.pop_front() {
            self.destroy(garbage);
        }
        self.drop_spare();
        let chunks = self.chunk.take().into_iter().chain(self.full.drain(..).map(|(_, c)| c));
        let chunks = chunks.chain(self.kept.drain(..));
        for chunk in chunks.collect::<Vec<_>>() {
            self.destroy(Garbage::Buffer(chunk.buffer));
        }
        for program in [&mut self.mover, &mut self.tiler] {
            std::mem::take(program).close(&self.gpu);
        }
        for buffer in self.astc.close(&self.gpu) {
            self.destroy(buffer);
        }
        let last = self.pool_of_sets.take().map(|(pool, _)| pool);
        for pool in self.idle_pools.drain(..).chain(last) {
            // SAFETY: the card is done with its sets.
            unsafe { self.gpu.device.destroy_descriptor_pool(pool, None) };
        }
        self.memory.close();
        // SAFETY: the card is done with all commands, and the thread that waits on the semaphore has ended.
        unsafe {
            self.gpu.device.destroy_semaphore(self.timeline, None);
            self.gpu.device.destroy_semaphore(self.binds, None);
        }
        true
    }
}
