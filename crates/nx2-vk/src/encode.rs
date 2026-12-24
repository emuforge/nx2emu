//! The thread that writes the card's commands and hands them in.
//!
//! The renderer's thread decides what is done, and in which order. What it decides comes here as functions that call the
//! driver, in the same order, so that both threads work at the same time. Nothing here looks at guest memory or at what
//! the renderer knows. A function owns all that it needs, and what it names on the card is kept until the submission is
//! done, by its number, as if it had been recorded at once.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;

use ash::vk;

use crate::gpu::{Error, Gpu, Named};
use crate::times::{Sums, Times};

/// Where a function records.
pub struct On {
    pub gpu: Arc<Gpu>,
    pub commands: vk::CommandBuffer,
    pub times: Times,
}

/// A piece of recording.
pub type Work = Box<dyn FnOnce(&mut On) + Send>;

/// What commands wait for or signal: the semaphore, its count, and the stages.
pub type Link = (vk::Semaphore, u64, vk::PipelineStageFlags2);

/// Memory for parts of an image. It comes after the work that `waits` name.
pub struct Bind {
    pub image: vk::Image,
    pub blocks: Vec<vk::SparseImageMemoryBind>,
    pub tails: Vec<vk::SparseMemoryBind>,
    pub waits: Vec<(vk::Semaphore, u64)>,
    pub signal: (vk::Semaphore, u64),
}

pub enum Order {
    /// For the commands of the next submission.
    Record(Work),
    /// For those that run before them.
    RecordEarly(Work),
    /// Hands in what was recorded. The first signal is the count of the submissions.
    Submit {
        waits: Vec<Link>,
        signals: Vec<Link>,
    },
    Bind(Bind),
    /// Answers once everything before it was handed in.
    Tell(SyncSender<()>),
}

/// So many orders go to the thread at once. Each time it may have to be woken.
const BATCH: usize = 256;
/// So many batches can wait. More would only be memory.
const WAITING: usize = 64;

/// The renderer's side.
pub struct Encoder {
    orders: Vec<Order>,
    /// None once it has ended.
    thread: Option<(SyncSender<Vec<Order>>, JoinHandle<()>)>,
    pub sums: Arc<Mutex<Sums>>,
    /// The counts of the submissions and of the binds that the card really got.
    handed: Arc<[AtomicU64; 2]>,
}

impl Encoder {
    /// `timeline` is the semaphore that counts submissions.
    pub fn new(gpu: Arc<Gpu>, timeline: vk::Semaphore) -> Result<Self, Error> {
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(gpu.family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: the family is the device's.
        let pool =
            unsafe { gpu.device.create_command_pool(&info, None) }.named("vkCreateCommandPool")?;
        let sums = Arc::<Mutex<Sums>>::default();
        let handed = Arc::<[AtomicU64; 2]>::default();
        let mut worker = Worker {
            handed: handed.clone(),
            on: On { gpu, commands: vk::CommandBuffer::null(), times: Times::new(sums.clone()) },
            pool,
            timeline,
            current: None,
            early: None,
            idle: Vec::new(),
            flying: VecDeque::new(),
        };
        let (sender, batches) = sync_channel(WAITING);
        let thread = std::thread::Builder::new()
            .name("nx2 commands".to_owned())
            .spawn(move || worker.run(&batches))
            .expect("the system can start a thread");
        Ok(Self { orders: Vec::with_capacity(BATCH), thread: Some((sender, thread)), sums, handed })
    }

    pub fn add(&mut self, order: Order) {
        self.orders.push(order);
        if self.orders.len() >= BATCH {
            self.send();
        }
    }

    /// Lets the thread have what was added.
    pub fn send(&mut self) {
        let orders = std::mem::replace(&mut self.orders, Vec::with_capacity(BATCH));
        if let Some((sender, _)) = &self.thread {
            // It ends early only by a panic, which has said why.
            let _ = sender.send(orders);
        }
    }

    /// Waits until everything so far was handed in.
    pub fn settle(&mut self) {
        let (sender, done) = sync_channel(1);
        self.add(Order::Tell(sender));
        self.send();
        // As above.
        let _ = done.recv();
    }

    /// The counts of the submissions and of the binds that the card got so far.
    pub fn handed(&self) -> [u64; 2] {
        [0, 1].map(|index| self.handed[index].load(Ordering::Acquire))
    }

    /// Ends the thread after all orders. The card is done with all commands.
    pub fn close(&mut self) {
        self.send();
        if let Some((sender, thread)) = self.thread.take() {
            drop(sender);
            // A panic has said so already.
            let _ = thread.join();
        }
    }
}

struct Worker {
    handed: Arc<[AtomicU64; 2]>,
    on: On,
    pool: vk::CommandPool,
    timeline: vk::Semaphore,
    current: Option<vk::CommandBuffer>,
    early: Option<vk::CommandBuffer>,
    idle: Vec<vk::CommandBuffer>,
    /// The commands of each submission, by its count.
    flying: VecDeque<(u64, vk::CommandBuffer)>,
}

impl Worker {
    fn run(&mut self, batches: &Receiver<Vec<Order>>) {
        for order in batches.iter().flatten() {
            // After a failure of the card nothing is recorded any more, but who waits gets an answer.
            if self.on.gpu.failure().is_some() && !matches!(order, Order::Tell(_)) {
                continue;
            }
            if let Err(error) = self.obey(order) {
                self.on.gpu.fail(&error);
            }
        }
        // Without an answer the card may still use them.
        if matches!(self.on.gpu.failure(), Some(Error::NoAnswer(..))) {
            return;
        }
        self.on.times.close(&self.on.gpu.device);
        // SAFETY: the renderer ends this thread when the card is done with all commands.
        unsafe { self.on.gpu.device.destroy_command_pool(self.pool, None) };
    }

    fn obey(&mut self, order: Order) -> Result<(), Error> {
        match order {
            Order::Record(work) => {
                self.on.commands = self.commands()?;
                work(&mut self.on);
            }
            Order::RecordEarly(work) => {
                let early = match self.early {
                    Some(early) => early,
                    None => self.new_commands()?,
                };
                self.early = Some(early);
                self.on.commands = early;
                work(&mut self.on);
            }
            Order::Submit { waits, signals } => self.submit(&waits, &signals)?,
            Order::Bind(bind) => self.bind(&bind)?,
            // Nobody needs the answer when the renderer has gone on.
            Order::Tell(sender) => drop(sender.send(())),
        }
        Ok(())
    }

    fn commands(&mut self) -> Result<vk::CommandBuffer, Error> {
        if let Some(commands) = self.current {
            return Ok(commands);
        }
        let commands = self.new_commands()?;
        self.on.times.begin(&self.on.gpu.device, commands);
        self.current = Some(commands);
        Ok(commands)
    }

    fn new_commands(&mut self) -> Result<vk::CommandBuffer, Error> {
        let device = &self.on.gpu.device;
        if self.idle.is_empty() && !self.flying.is_empty() {
            // SAFETY: the semaphore is alive.
            let done = unsafe { device.get_semaphore_counter_value(self.timeline) }
                .named("vkGetSemaphoreCounterValue")?;
            while let Some((_, commands)) = self.flying.pop_front_if(|(count, _)| *count <= done) {
                self.idle.push(commands);
            }
        }
        let commands = match self.idle.pop() {
            Some(commands) => commands,
            None => {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .command_buffer_count(1);
                // SAFETY: the pool is alive, and only this thread uses it.
                unsafe { device.allocate_command_buffers(&info) }
                    .named("vkAllocateCommandBuffers")?[0]
            }
        };
        let info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the card is done with these commands, and beginning them again resets them.
        unsafe { device.begin_command_buffer(commands, &info) }.named("vkBeginCommandBuffer")?;
        Ok(commands)
    }

    fn submit(&mut self, waits: &[Link], signals: &[Link]) -> Result<(), Error> {
        let count = signals[0].1;
        // One without commands counts as well, for those that wait for it.
        let current = self.commands()?;
        let gpu = &self.on.gpu;
        self.on.times.end(&gpu.device, current, count);
        self.current = None;
        let all: Vec<_> = self.early.take().into_iter().chain([current]).collect();
        for &commands in &all {
            // SAFETY: the commands are being recorded, and no rendering is open.
            unsafe { gpu.device.end_command_buffer(commands) }.named("vkEndCommandBuffer")?;
        }
        let infos: Vec<_> = all
            .iter()
            .map(|&commands| vk::CommandBufferSubmitInfo::default().command_buffer(commands))
            .collect();
        let links = |links: &[Link]| -> Vec<_> {
            let one = |&(semaphore, count, stages)| {
                let info = vk::SemaphoreSubmitInfo::default().semaphore(semaphore);
                info.value(count).stage_mask(stages)
            };
            links.iter().map(one).collect()
        };
        let (waits, signals) = (links(waits), links(signals));
        let submit = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&waits)
            .command_buffer_infos(&infos)
            .signal_semaphore_infos(&signals)];
        // SAFETY: only this thread uses the queue. What the commands use is kept until the count is reached.
        unsafe { gpu.device.queue_submit2(gpu.queue, &submit, vk::Fence::null()) }
            .named("vkQueueSubmit2")?;
        self.handed[0].store(count, Ordering::Release);
        self.flying.extend(all.into_iter().map(|commands| (count, commands)));
        if self.on.times.is_on() {
            // SAFETY: the semaphore is alive.
            let done = unsafe { gpu.device.get_semaphore_counter_value(self.timeline) }
                .named("vkGetSemaphoreCounterValue")?;
            self.on.times.collect(&gpu.device, done);
        }
        Ok(())
    }

    fn bind(&self, bind: &Bind) -> Result<(), Error> {
        let blocks =
            [vk::SparseImageMemoryBindInfo::default().image(bind.image).binds(&bind.blocks)];
        let tails =
            [vk::SparseImageOpaqueMemoryBindInfo::default().image(bind.image).binds(&bind.tails)];
        let (waits, wait_values): (Vec<_>, Vec<_>) = bind.waits.iter().copied().unzip();
        let (signals, signal_values) = ([bind.signal.0], [bind.signal.1]);
        let mut values = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&signal_values);
        let mut info = vk::BindSparseInfo::default()
            .wait_semaphores(&waits)
            .signal_semaphores(&signals)
            .push_next(&mut values);
        if !bind.blocks.is_empty() {
            info = info.image_binds(&blocks);
        }
        if !bind.tails.is_empty() {
            info = info.image_opaque_binds(&tails);
        }
        let gpu = &self.on.gpu;
        // SAFETY: the queue can bind, and only this thread uses it. The callers give memory of the right type and size, and
        // keep it until what uses the image is done.
        unsafe { gpu.device.queue_bind_sparse(gpu.queue, &[info], vk::Fence::null()) }
            .named("vkQueueBindSparse")?;
        self.handed[1].store(bind.signal.1, Ordering::Release);
        Ok(())
    }
}

/// The sums, whoever panicked.
pub fn sums(all: &Mutex<Sums>) -> Sums {
    all.lock().unwrap_or_else(PoisonError::into_inner).clone()
}
