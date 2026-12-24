//! Recording work for the card, handing it in, and what happens when it is done.
//!
//! One timeline semaphore counts the submissions. What a submission uses is kept until the count is there. A thread of
//! its own waits for the count, writes payloads to guest memory, and calls fences in order.
//!
//! Payloads are in one list, in order. Whoever has waited for the card writes those that are due before it writes anything
//! newer to guest memory. So nobody has to wait for a fence's function, which can do anything.

use std::collections::VecDeque;
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use ash::vk;
use nx2_mem::PhysicalMemory;
use nx2_types::PAddr;

use crate::gpu::{Error, Gpu, LIMIT, Named};
use crate::memory::{Memory, Part, Purpose};

const CHUNK: u64 = 8 << 20;

/// What a fence calls.
type Call = Box<dyn FnOnce() + Send>;

/// Something to write to guest memory once the card has reached a count.
pub struct Write {
    count: u64,
    pub at: PAddr,
    pub data: Vec<u8>,
}

/// The writes that are not done yet, the oldest first.
pub struct Writes {
    guest: PhysicalMemory,
    list: Mutex<VecDeque<Write>>,
}

impl Writes {
    /// The list. While it is held, none of its writes are done.
    pub fn lock(&self) -> MutexGuard<'_, VecDeque<Write>> {
        self.list.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Does those that are due when the card has reached `count`.
    fn apply(&self, count: u64) {
        let mut list = self.lock();
        while list.front().is_some_and(|write| write.count <= count) {
            if let Some(write) = list.pop_front() {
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

/// Something that the card may still use.
pub enum Garbage {
    Buffer(Buffer),
    Image(vk::Image, Vec<vk::ImageView>, Part),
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
    current: Option<vk::CommandBuffer>,
    idle: Vec<vk::CommandBuffer>,
    flying: VecDeque<(u64, vk::CommandBuffer)>,
    garbage: VecDeque<(u64, Garbage)>,
    chunk: Option<Chunk>,
    full: VecDeque<(u64, Chunk)>,
    pub writes: Arc<Writes>,
    /// Fences since the last submission.
    calls: Vec<Call>,
    waiter: Option<(Sender<Batch>, JoinHandle<()>)>,
}

fn wait(gpu: &Gpu, timeline: vk::Semaphore, value: u64) -> Result<(), Error> {
    let (semaphores, values) = ([timeline], [value]);
    let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
    // SAFETY: the semaphore lives until the recorder is dropped, which ends the waiting thread first.
    let result = unsafe { gpu.device.wait_semaphores(&info, LIMIT.as_nanos() as u64) };
    let result = match result {
        Err(vk::Result::TIMEOUT) => Err(Error::NoAnswer("waiting for its work")),
        other => other.named("vkWaitSemaphores"),
    };
    result.inspect_err(|error| gpu.check(error))
}

impl Recorder {
    pub fn new(gpu: Arc<Gpu>, guest: PhysicalMemory) -> Result<Self, Error> {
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
        let timeline = match unsafe { gpu.device.create_semaphore(&info, None) } {
            Ok(timeline) => timeline,
            Err(why) => {
                // SAFETY: nothing was made from it.
                unsafe { gpu.device.destroy_command_pool(pool, None) };
                return Err(Error::Call("vkCreateSemaphore", why));
            }
        };
        let writes = Arc::new(Writes { guest, list: Mutex::default() });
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
            current: None,
            idle: Vec::new(),
            flying: VecDeque::new(),
            garbage: VecDeque::new(),
            chunk: None,
            full: VecDeque::new(),
            writes,
            calls: Vec::new(),
            waiter: Some((sender, thread)),
        })
    }

    /// Gives back what the card is done with.
    fn clean(&mut self) -> Result<(), Error> {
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
            Garbage::Image(image, views, part) => {
                // SAFETY: as above.
                unsafe {
                    for view in views {
                        device.destroy_image_view(view, None);
                    }
                    device.destroy_image(image, None);
                }
                self.memory.free(part);
            }
        }
    }

    /// Destroys something once the work so far is done.
    pub fn retire(&mut self, garbage: Garbage) {
        self.garbage.push_back((self.next, garbage));
    }

    /// The commands that are being recorded.
    pub fn commands(&mut self) -> Result<vk::CommandBuffer, Error> {
        if let Some(commands) = self.current {
            return Ok(commands);
        }
        self.clean()?;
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
        self.current = Some(commands);
        Ok(commands)
    }

    /// Hands in what is recorded.
    pub fn submit(&mut self) -> Result<(), Error> {
        if let Some(failure) = self.gpu.failure() {
            return Err(failure.clone());
        }
        if let Some(commands) = self.current.take() {
            // SAFETY: the commands are being recorded, and no rendering is open: each method closes its own.
            unsafe { self.gpu.device.end_command_buffer(commands) }.named("vkEndCommandBuffer")?;
            let commands_info = [vk::CommandBufferSubmitInfo::default().command_buffer(commands)];
            let signals = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline)
                .value(self.next)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let submit = [vk::SubmitInfo2::default()
                .command_buffer_infos(&commands_info)
                .signal_semaphore_infos(&signals)];
            // SAFETY: the queue is used behind the renderer's lock only. What the commands use is kept until `next`.
            unsafe { self.gpu.device.queue_submit2(self.gpu.queue, &submit, vk::Fence::null()) }
                .named("vkQueueSubmit2")
                .inspect_err(|error| self.gpu.check(error))?;
            self.flying.push_back((self.next, commands));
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

    /// Hands in what is recorded, and waits until all of it is done and its writes are in guest memory.
    pub fn finish(&mut self) -> Result<(), Error> {
        self.submit()?;
        wait(&self.gpu, self.timeline, self.next - 1)?;
        self.writes.apply(self.next - 1);
        Ok(())
    }

    /// Calls a function once the work so far is done and its writes are in guest memory. It goes out with the next
    /// submission.
    pub fn call_after(&mut self, call: Call) {
        self.calls.push(call);
    }

    /// Writes to guest memory once the work so far is done, after all such writes before it.
    pub fn write_after(&mut self, at: PAddr, data: Vec<u8>) -> Result<(), Error> {
        // With a recording there is a submission that reaches the count.
        self.commands()?;
        self.writes.lock().push_back(Write { count: self.next, at, data });
        Ok(())
    }

    /// Makes a buffer.
    pub fn buffer(
        &mut self,
        size: u64,
        usage: vk::BufferUsageFlags,
        purpose: Purpose,
    ) -> Result<Buffer, Error> {
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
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

    /// Lets `fill` write `size` bytes that the commands recorded now can copy from. Gives the buffer and the offset.
    pub fn upload(
        &mut self,
        size: u64,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<(vk::Buffer, u64), Error> {
        // A multiple of the largest pixel and of what a copy to an image needs.
        let taken = size.next_multiple_of(16);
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
                    vk::BufferUsageFlags::TRANSFER_SRC,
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

    /// Records copies into a new buffer with `copy`, hands everything in, waits, and gives the bytes.
    pub fn read_back(
        &mut self,
        size: u64,
        copy: impl FnOnce(&ash::Device, vk::CommandBuffer, vk::Buffer),
    ) -> Result<Vec<u8>, Error> {
        let mut buffer =
            self.buffer(size, vk::BufferUsageFlags::TRANSFER_DST, Purpose::ReadBack)?;
        let read = (|| {
            let commands = self.commands()?;
            copy(&self.gpu.device, commands, buffer.handle);
            self.barrier(
                (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE),
                (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ),
            )?;
            self.finish()?;
            // The card is done with the buffer, as `finish` has waited.
            Ok(buffer.part.bytes(0..size).to_vec())
        })();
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
        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(from.0)
            .src_access_mask(from.1)
            .dst_stage_mask(to.0)
            .dst_access_mask(to.1)];
        let info = vk::DependencyInfo::default().memory_barriers(&barriers);
        // SAFETY: the commands are being recorded, outside of any rendering.
        unsafe { self.gpu.device.cmd_pipeline_barrier2(commands, &info) };
        Ok(())
    }

    /// All work before it is done, and seen, before any after it.
    pub fn full_barrier(&mut self) -> Result<(), Error> {
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let written = vk::AccessFlags2::MEMORY_WRITE;
        self.barrier((all, written), (all, written | vk::AccessFlags2::MEMORY_READ))
    }

    /// Hands in the rest, waits for it, and ends the thread, so that all fences are called. Whether the card is done, and
    /// everything that was made can be destroyed.
    fn stop(&mut self) -> bool {
        let finished = self.finish();
        if let Some((sender, thread)) = self.waiter.take() {
            drop(sender);
            // A fence that panicked has said so already.
            let _ = thread.join();
        }
        !matches!(finished, Err(Error::NoAnswer(_)))
            && !matches!(self.gpu.failure(), Some(Error::NoAnswer(_)))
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
        let chunks = self.chunk.take().into_iter().chain(self.full.drain(..).map(|(_, c)| c));
        for chunk in chunks.collect::<Vec<_>>() {
            self.destroy(Garbage::Buffer(chunk.buffer));
        }
        self.memory.close();
        // SAFETY: the card is done with all commands, and the thread that waits on the semaphore has ended.
        unsafe {
            self.gpu.device.destroy_command_pool(self.pool, None);
            self.gpu.device.destroy_semaphore(self.timeline, None);
        }
        true
    }
}
