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

use crate::gpu::{Error, Gpu, Named};
use crate::memory::{Memory, Part, Purpose};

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
    /// The time for a report, in nanoseconds. That the Switch 2 counts in these is Lichii's reading.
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

/// The most bytes that wait in [`Recorder::scratch`].
const MOST_SPARE: u64 = 256 << 20;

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
    pool: vk::CommandPool,
    timeline: vk::Semaphore,
    /// The count that what is recorded now will reach.
    next: u64,
    /// Counts how often images got memory, and whether the last time is newer than the last submission.
    binds: vk::Semaphore,
    bound: (u64, bool),
    /// See [`Recorder::early`].
    early: Option<vk::CommandBuffer>,
    /// Whether [`Recorder::commands`] gives the early ones.
    pub is_early: bool,
    current: Option<vk::CommandBuffer>,
    /// The rendering that is open in the commands.
    open: Option<Attachments>,
    /// The pool that sets come from now, and how many it has left.
    pool_of_sets: Option<(vk::DescriptorPool, u32)>,
    idle_pools: Vec<vk::DescriptorPool>,
    idle: Vec<vk::CommandBuffer>,
    flying: VecDeque<(u64, vk::CommandBuffer)>,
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
    pub given: Given,
    /// Who waited for the card how often, and how long that took.
    pub waited_by: BTreeMap<&'static Location<'static>, (u64, Duration)>,
}

fn wait(gpu: &Gpu, timeline: vk::Semaphore, value: u64) -> Result<(), Error> {
    let (semaphores, values) = ([timeline], [value]);
    let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
    // SAFETY: the semaphore lives until the recorder is dropped, which ends the waiting thread first.
    let result = unsafe { gpu.device.wait_semaphores(&info, gpu.patience.as_nanos() as u64) };
    let result = match result {
        Err(vk::Result::TIMEOUT) => Err(Error::NoAnswer("waiting for its work", gpu.patience)),
        other => other.named("vkWaitSemaphores"),
    };
    result.inspect_err(|error| gpu.check(error))
}

impl Recorder {
    pub fn new(gpu: Arc<Gpu>, guest: PhysicalMemory, clock: Arc<dyn Clock>) -> Result<Self, Error> {
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(gpu.family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: the family is the device's.
        let pool =
            unsafe { gpu.device.create_command_pool(&info, None) }.named("vkCreateCommandPool")?;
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
                    // SAFETY: nothing was made from the pool, and nothing uses the first semaphore, which can be null.
                    unsafe {
                        gpu.device.destroy_command_pool(pool, None);
                        gpu.device.destroy_semaphore(made[0], None);
                    }
                    return Err(Error::Call("vkCreateSemaphore", why));
                }
            }
        }
        let [timeline, binds] = made;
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
            pool,
            timeline,
            next: 1,
            binds,
            bound: (0, false),
            early: None,
            is_early: false,
            current: None,
            open: None,
            pool_of_sets: None,
            idle_pools: Vec::new(),
            idle: Vec::new(),
            flying: VecDeque::new(),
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
            given: Given::default(),
            waited_by: BTreeMap::new(),
        })
    }

    /// Gives back what the card is done with.
    pub fn clean(&mut self) -> Result<(), Error> {
        // SAFETY: the semaphore is alive.
        let done = unsafe { self.gpu.device.get_semaphore_counter_value(self.timeline) }
            .named("vkGetSemaphoreCounterValue")?;
        while self.flying.front().is_some_and(|&(value, _)| value <= done) {
            self.idle.extend(self.flying.pop_front().map(|(_, commands)| commands));
        }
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

    /// The commands that are being recorded, outside of any rendering.
    pub fn commands(&mut self) -> Result<vk::CommandBuffer, Error> {
        if self.is_early {
            return self.early();
        }
        let commands = self.begun()?;
        if self.open.take().is_some() {
            // SAFETY: a rendering is open in these commands.
            unsafe { self.gpu.device.cmd_end_rendering(commands) };
        }
        Ok(commands)
    }

    /// The commands, inside of a rendering to `wanted` that keeps what is there. Whether it was opened just now, so that
    /// state from before cannot be relied on. The images are in the layouts for it.
    pub fn drawing(&mut self, wanted: &Attachments) -> Result<(vk::CommandBuffer, bool), Error> {
        if self.is_drawing(wanted) {
            return Ok((self.begun()?, false));
        }
        let commands = self.commands()?;
        let attachment = |view| {
            vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
        };
        let colour = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        let colours: Vec<_> =
            wanted.colours.iter().map(|&view| attachment(view).image_layout(colour)).collect();
        let mut info = vk::RenderingInfo::default()
            .render_area(wanted.area)
            .layer_count(wanted.layers)
            .color_attachments(&colours);
        let depth;
        if let Some((view, aspects, layout)) = wanted.depth {
            depth = attachment(view).image_layout(layout);
            if aspects.contains(vk::ImageAspectFlags::DEPTH) {
                info = info.depth_attachment(&depth);
            }
            if aspects.contains(vk::ImageAspectFlags::STENCIL) {
                info = info.stencil_attachment(&depth);
            }
        }
        // SAFETY: the views live until the commands are done, and the caller has checked the area and the layers.
        unsafe { self.gpu.device.cmd_begin_rendering(commands, &info) };
        self.given.renderings += 1;
        self.open = Some(wanted.clone());
        Ok((commands, true))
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

    /// The commands, with the rendering that is open in them.
    fn begun(&mut self) -> Result<vk::CommandBuffer, Error> {
        if let Some(commands) = self.current {
            return Ok(commands);
        }
        self.clean()?;
        let commands = self.new_commands()?;
        self.current = Some(commands);
        Ok(commands)
    }

    /// Commands that run before all that is recorded since the last submission, for copies to what those do not use yet. They
    /// leave an open rendering alone. All work that was handed in is seen by them, and all of them by the others.
    pub fn early(&mut self) -> Result<vk::CommandBuffer, Error> {
        if let Some(commands) = self.early {
            return Ok(commands);
        }
        // They are handed in with the others.
        self.begun()?;
        let commands = self.new_commands()?;
        self.early = Some(commands);
        self.full_barrier_in(commands);
        Ok(commands)
    }

    fn new_commands(&mut self) -> Result<vk::CommandBuffer, Error> {
        let commands = match self.idle.pop() {
            Some(commands) => commands,
            None => {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .command_buffer_count(1);
                // SAFETY: the pool is alive, and used behind the renderer's lock only.
                unsafe { self.gpu.device.allocate_command_buffers(&info) }
                    .named("vkAllocateCommandBuffers")?[0]
            }
        };
        let info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the card is done with these commands, and beginning them again resets them.
        unsafe { self.gpu.device.begin_command_buffer(commands, &info) }
            .named("vkBeginCommandBuffer")?;
        Ok(commands)
    }

    /// Hands in what is recorded when it is much and the card has nothing to do, so that both work at the same time. Call it
    /// for each draw and launch, where nothing that was given out before is used any more.
    pub fn keep_busy(&mut self) -> Result<(), Error> {
        /// From how many on. It is a guess: a submission takes time itself, and commands after it set their state anew.
        const MUCH: u32 = 128;
        self.steps += 1;
        if self.steps < MUCH || self.current.is_none() {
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

    /// The same, for copies that wait for `before` and that `after` is signalled behind.
    pub fn submit_with(
        &mut self,
        before: Option<vk::Semaphore>,
        after: Option<vk::Semaphore>,
    ) -> Result<(), Error> {
        if let Some(failure) = self.gpu.failure() {
            return Err(failure.clone());
        }
        if self.current.is_some() {
            let is_early = std::mem::take(&mut self.is_early);
            self.commands()?;
            self.is_early = is_early;
        }
        if let Some(commands) = self.current.take() {
            self.steps = 0;
            let early = self.early.take();
            if let Some(early) = early {
                self.full_barrier_in(early);
            }
            let all_commands: Vec<_> = early.into_iter().chain([commands]).collect();
            for &commands in &all_commands {
                // SAFETY: the commands are being recorded, and no rendering is open.
                unsafe { self.gpu.device.end_command_buffer(commands) }
                    .named("vkEndCommandBuffer")?;
            }
            let commands_info: Vec<_> = all_commands
                .iter()
                .map(|&commands| vk::CommandBufferSubmitInfo::default().command_buffer(commands))
                .collect();
            let at = |semaphore, stages| {
                vk::SemaphoreSubmitInfo::default().semaphore(semaphore).stage_mask(stages)
            };
            let all = vk::PipelineStageFlags2::ALL_COMMANDS;
            let mut signals = vec![at(self.timeline, all).value(self.next)];
            signals.extend(after.map(|after| at(after, all)));
            let (count, is_new) = self.bound;
            let binds = is_new.then(|| at(self.binds, all).value(count));
            let before = before.map(|before| at(before, vk::PipelineStageFlags2::COPY));
            let waits: Vec<_> = before.into_iter().chain(binds).collect();
            let submit = [vk::SubmitInfo2::default()
                .wait_semaphore_infos(&waits)
                .command_buffer_infos(&commands_info)
                .signal_semaphore_infos(&signals)];
            // SAFETY: the queue is used behind the renderer's lock only. What the commands use is kept until `next`.
            unsafe { self.gpu.device.queue_submit2(self.gpu.queue, &submit, vk::Fence::null()) }
                .named("vkQueueSubmit2")
                .inspect_err(|error| self.gpu.check(error))?;
            self.given.submissions += 1;
            self.bound.1 = false;
            self.flying.extend(all_commands.into_iter().map(|commands| (self.next, commands)));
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
        blocks: &[vk::SparseImageMemoryBind],
        tails: &[vk::SparseMemoryBind],
        after: bool,
    ) -> Result<(), Error> {
        if after {
            self.submit()?;
        }
        let blocks = [vk::SparseImageMemoryBindInfo::default().image(image).binds(blocks)];
        let tails = [vk::SparseImageOpaqueMemoryBindInfo::default().image(image).binds(tails)];
        // Those before this one come first as well.
        let waits = [self.binds, self.timeline];
        let wait_values = [self.bound.0, self.next - 1];
        let count = 1 + usize::from(after);
        let (signals, signal_values) = ([self.binds], [self.bound.0 + 1]);
        let mut values = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values[..count])
            .signal_semaphore_values(&signal_values);
        let mut info = vk::BindSparseInfo::default()
            .wait_semaphores(&waits[..count])
            .signal_semaphores(&signals)
            .push_next(&mut values);
        if blocks[0].bind_count != 0 {
            info = info.image_binds(&blocks);
        }
        if tails[0].bind_count != 0 {
            info = info.image_opaque_binds(&tails);
        }
        // SAFETY: the queue can bind and is used behind the renderer's lock only. The callers give memory of the right type
        // and size, and keep it until what uses the image is done.
        unsafe { self.gpu.device.queue_bind_sparse(self.gpu.queue, &[info], vk::Fence::null()) }
            .named("vkQueueBindSparse")
            .inspect_err(|error| self.gpu.check(error))?;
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
        self.begun()?;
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
        self.begun()?;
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
        copy: impl FnOnce(&ash::Device, vk::CommandBuffer, vk::Buffer),
    ) -> Result<Vec<u8>, Error> {
        let mut buffer =
            self.buffer(size, vk::BufferUsageFlags::TRANSFER_DST, Purpose::ReadBack)?;
        let recorded = self.commands().and_then(|commands| {
            copy(&self.gpu.device, commands, buffer.handle);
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

    /// Everything of `from` before this is done and seen before anything of `to` after it.
    pub fn barrier(
        &mut self,
        from: (vk::PipelineStageFlags2, vk::AccessFlags2),
        to: (vk::PipelineStageFlags2, vk::AccessFlags2),
    ) -> Result<(), Error> {
        let commands = self.commands()?;
        self.barrier_in(commands, from, to);
        Ok(())
    }

    /// The same in commands that have no open rendering.
    fn barrier_in(
        &mut self,
        commands: vk::CommandBuffer,
        from: (vk::PipelineStageFlags2, vk::AccessFlags2),
        to: (vk::PipelineStageFlags2, vk::AccessFlags2),
    ) {
        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(from.0)
            .src_access_mask(from.1)
            .dst_stage_mask(to.0)
            .dst_access_mask(to.1)];
        let info = vk::DependencyInfo::default().memory_barriers(&barriers);
        // SAFETY: the commands are being recorded, outside of any rendering.
        unsafe { self.gpu.device.cmd_pipeline_barrier2(commands, &info) };
        self.given.barriers += 1;
    }

    /// All work before it is done, and seen, before any after it.
    pub fn full_barrier(&mut self) -> Result<(), Error> {
        let commands = self.commands()?;
        self.full_barrier_in(commands);
        Ok(())
    }

    fn full_barrier_in(&mut self, commands: vk::CommandBuffer) {
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let written = vk::AccessFlags2::MEMORY_WRITE;
        let to = (all, written | vk::AccessFlags2::MEMORY_READ);
        self.barrier_in(commands, (all, written), to);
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
            self.gpu.device.destroy_command_pool(self.pool, None);
            self.gpu.device.destroy_semaphore(self.timeline, None);
            self.gpu.device.destroy_semaphore(self.binds, None);
        }
        true
    }
}
