//! What nx2emu's front end and apps use of this crate: [`VulkanRenderer`] is an [`nx2_gpu::Renderer`] whose functions call
//! [`RasterizerVulkan`](crate::renderer_vulkan::vk_rasterizer::RasterizerVulkan) and [`RendererVulkan`]. This file is not from
//! The upstream reference, but for [`Reader`], which is `GPU::OnCPURead` (gpu.cpp:457-507).
//!
//! All of the renderer is behind one lock, as the guest's threads come in too: when one touches memory that only the card has,
//! [`ReadBack`] brings it back on that thread.
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::ops::{Range, RangeInclusive};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use ash::vk;
use nx2_gpu::cache_types::CacheType;
use nx2_gpu::engines::fermi_2d::{Config, Surface};
use nx2_gpu::engines::maxwell_dma::{BufferOperand, ImageCopy, ImageOperand};
use nx2_gpu::memory_manager as front;
use nx2_gpu::native_qmd::Descriptor;
use nx2_gpu::nx2::Semaphores;
use nx2_gpu::nx2_render_follower::WakeSignal;
use nx2_gpu::query_cache::types::QueryType;
use nx2_gpu::{
    Clear, Copy2d, DeviceRanges, Dispatch, Draw, DrawKind, EngineState, FenceFunction, Frame,
    GpuQuery, GpuWrittenList, Layer, Query, RasterizerDownloadArea, Renderer, SparseRegions, View,
};
use nx2_mem::{PhysicalMemory, ReadBack};
use nx2_types::{Clock, Fence, PAGE_SIZE, PAddr, Settings};

use crate::buffer_cache::buffer_cache_base::{
    Nx2ListRead, SharedListPages, note_list_page_synced_direct, try_read_list_copy_direct,
    try_read_list_page_direct,
};
use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::buffer_cache::nx2::{
    nx2_command_list_page_writes, nx2_is_gpu_written, nx2_mark_command_list_page,
    nx2_may_be_gpu_written, nx2_may_list_page_be_newer,
};
use crate::cache_types::{DAddr, GPUVAddr};
use crate::common::settings;
use crate::framebuffer_config::{
    BlendMode, BufferTransformFlags, ColorSpace, FramebufferConfig, Rectangle,
};
use crate::memory_manager::{MemoryManager, MemoryManagers};
use crate::page_filter::{ActivePageFilter, PageFilter};
use crate::rasterizer_interface::{
    Gpu, LoadCallbackStage, Operation, has_read_downloads, read_downloads_may_cover,
};
use crate::renderer_vulkan::nx2_list_slots::ListSlotHolds;
use crate::renderer_vulkan::renderer_vulkan_::RendererVulkan;
use crate::renderer_vulkan::vk_frame_dump::{BufferData, Picture, Readbacks};
use crate::renderer_vulkan::vk_master_semaphore::MasterSemaphore;
use crate::renderer_vulkan::vk_rasterizer::{AccelerateDMA, ChannelInfo, RasterizerVulkan};
use crate::shader_cache::nx2_compute_writes;
#[cfg(unix)]
use crate::share::Dmabufs;
use crate::share::{Pictures, Shares, Side};
use crate::surface::android::PixelFormat;
use crate::vulkan_common::vulkan_device::SHADER_DIR;

/// Progress events emitted while [`VulkanRenderer::new_with_progress`] opens Vulkan and warms the
/// disk shader cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadEvent {
    /// A Vulkan graphics device was opened and selected.
    DeviceReady(String),
    /// Disk shader cache loading progressed through `stage` (`done` of `total`).
    DiskCache {
        /// Current disk cache stage.
        stage: LoadCallbackStage,
        /// Completed items in the current stage.
        done: usize,
        /// Total items in the current stage (0 when indeterminate).
        total: usize,
    },
}

/// How the renderer is started.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Part of the name of the card to use. Without it: the first that Vulkan names.
    pub card: Option<String>,
    /// Khronos' validation layer checks each call. It is slow, and it has to be installed.
    pub validation: bool,
    /// What the player chose. The renderer keeps to it until it goes.
    pub settings: Settings,
    /// A folder for what makes the next start faster: translated programs, and the driver's pipelines. It is made when it is
    /// not there, and can be deleted. One for each title is best.
    pub cache: Option<PathBuf>,
}

/// What went wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// There is no Vulkan driver to load.
    NoVulkan(String),
    /// Validation was asked for, and its layer is not installed.
    NoValidation,
    /// No card fits. Each one's name with what it lacks.
    NoCard {
        /// The name that was asked for.
        wanted: Option<String>,
        /// The cards there are, and what is missing on each.
        cards: Vec<(String, Vec<String>)>,
    },
    /// A call failed.
    Call(&'static str, vk::Result),
    /// Only an image has what these bytes should be.
    Drawn(u64, u64),
    /// The pipeline is not made yet, and the draw did not want to wait for it.
    Waits,
    /// The card did not finish in time.
    NoAnswer(&'static str, Duration),
    /// There is no memory of the kind that is needed.
    NoMemoryType(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoVulkan(why) => write!(f, "there is no Vulkan, which nx2emu draws with: {why}"),
            Self::NoValidation => {
                write!(
                    f,
                    "validation was asked for, and VK_LAYER_KHRONOS_validation is not installed"
                )
            }
            Self::NoCard { wanted, cards } => {
                match wanted {
                    Some(name) => write!(f, "no graphics card named \"{name}\" can be used.")?,
                    None => write!(
                        f,
                        "no graphics card can be used. nx2emu needs one with Vulkan 1.3."
                    )?,
                }
                if cards.is_empty() {
                    write!(f, " No driver knows a card here.")?;
                }
                for (name, missing) in cards {
                    if missing.is_empty() {
                        write!(f, " {name}: has another name.")?;
                    } else {
                        write!(f, " {name}: lacks {}.", missing.join(", "))?;
                    }
                }
                Ok(())
            }
            Self::Waits => write!(f, "a pipeline is not made yet"),
            Self::Call(what, why) => write!(f, "{what} failed: {why}"),
            Self::Drawn(from, to) => write!(f, "only an image has the bytes {from:#x} to {to:#x}"),
            Self::NoAnswer(what, limit) => {
                write!(f, "the graphics card did not answer in {} s ({what})", limit.as_secs())
            }
            Self::NoMemoryType(what) => write!(f, "the graphics card has no memory for {what}"),
        }
    }
}

impl std::error::Error for Error {}

/// Names a failed call.
pub trait Named<T> {
    /// The value, or the error with the call's name.
    fn named(self, what: &'static str) -> Result<T, Error>;
}

impl<T> Named<T> for Result<T, vk::Result> {
    fn named(self, what: &'static str) -> Result<T, Error> {
        self.map_err(|why| Error::Call(what, why))
    }
}

/// What the validation layer said. It can be read after the renderer is gone, for what was not cleaned up.
#[derive(Debug, Default)]
pub struct Messages(Mutex<Vec<String>>);

impl Messages {
    /// Takes them.
    pub fn take(&self) -> Vec<String> {
        std::mem::take(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub fn push(&self, message: String) {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).push(message);
    }
}

/// How much of the card's memory is in use, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryUse {
    /// What the renderer holds, also the parts that are free for the next image or buffer.
    pub held: u64,
    /// What of it is in use.
    pub used: u64,
    /// What of that is in use by buffers. The allocator does not tell buffers from images, so this is 0.
    pub buffers: u64,
    /// Memory that the processor sees, for uploads and for reading back.
    pub staging: u64,
    /// What this program uses, as the driver counts it. `None` when the driver does not say.
    pub driver: Option<u64>,
    /// What this program can use before things get slow, as the driver estimates it.
    pub budget: Option<u64>,
    /// How much the card has.
    pub size: u64,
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

/// What was drawn, and what was not. The draws, the launches, [`Report::left_out`] and [`Given::submissions`] are counted. The
/// rest is empty.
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

/// A draw, clear or launch, for whoever looks for a fault.
pub struct Step {
    /// How many there were before it in this picture.
    pub number: usize,
    /// The call, in words.
    pub what: String,
    /// The programs, targets, state, buffers and textures that it used.
    pub uses: Vec<String>,
    /// The buffers that it had, when they are wanted.
    pub buffers: Vec<BufferData>,
    /// What was read back, as [`Readbacks`] says: a name, the statistics of its values, and the picture.
    pub pictures: Vec<(String, String, Option<Frame>)>,
}

/// Gets a line for each thing that is not supported or went wrong, once for each. It is called with the renderer's lock
/// held, so it must not use the renderer. What the translated files log goes to the error output, as in the upstream reference.
pub type Log = Arc<dyn Fn(&str) + Send + Sync>;

struct Telling {
    /// The number of the next step.
    number: usize,
    /// The steps that are told.
    steps: RangeInclusive<usize>,
    each: Box<dyn FnMut(Step) + Send>,
}

pub(crate) struct Inner {
    pub(crate) shares: Shares,
    #[cfg(unix)]
    pub(crate) dmabufs: Dmabufs,
    pub(crate) side: Arc<Side>,
    pub(crate) renderer: RendererVulkan,
    managers: MemoryManagers,
    /// How many pictures were shown.
    pub(crate) pictures: u64,
    report: Report,
    telling: Option<Telling>,
    log: Log,
    said: HashSet<String>,
}

pub(crate) fn lock(inner: &Mutex<Inner>) -> MutexGuard<'_, Inner> {
    inner.lock().unwrap_or_else(PoisonError::into_inner)
}

fn frame_of(picture: Picture) -> (String, String, Option<Frame>) {
    let Picture { name, stats, width, height, rgba } = picture;
    (name, stats, (!rgba.is_empty()).then_some(Frame { width, height, rgba }))
}

/// An operation runs once.
fn operation(func: FenceFunction) -> Operation {
    let mut func = Some(func);
    Operation::Closure(Box::new(move |_| {
        if let Some(func) = func.take() {
            func();
        }
    }))
}

impl Inner {
    fn say(&mut self, line: &str) {
        if self.said.insert(line.to_owned()) {
            (self.log)(line);
        }
    }

    /// Tells of a draw, clear or launch once the card has done it.
    fn told(
        &mut self,
        compute: Option<bool>,
        what: impl FnOnce() -> String,
        uses: impl FnOnce(&RasterizerVulkan) -> Vec<String>,
    ) {
        let Some(telling) = &mut self.telling else { return };
        let number = telling.number;
        telling.number += 1;
        let rasterizer = &mut self.renderer.rasterizer;
        if telling.steps.contains(&number) {
            let (pictures, buffers) = rasterizer.finish_step(compute);
            let pictures = pictures.into_iter().map(frame_of).collect();
            let uses = uses(rasterizer);
            (telling.each)(Step { number, what: what(), uses, buffers, pictures });
        }
        rasterizer.frame_dump.is_capturing = telling.steps.contains(&telling.number);
    }

    fn left_out(&mut self, why: &str) {
        *self.report.left_out.entry(why.to_owned()).or_default() += 1;
    }

    /// The picture that is shown, with the alpha of a display: there is nothing behind it.
    pub(crate) fn read_frame(&mut self) -> Option<Frame> {
        // Ensure `GPURender` is not actively mutating `scheduler` when the window/control thread
        // reads back the shown frame.
        self.renderer.rasterizer.drain_render_follower();
        let (width, height, mut rgba) = self.renderer.read_shown_frame()?;
        for pixel in rgba.as_chunks_mut::<4>().0 {
            pixel[3] = 0xff;
        }
        Some(Frame { width, height, rgba })
    }
}

/// Brings back what the card wrote, for the guest's threads.
struct Reader(Weak<Mutex<Inner>>);

impl ReadBack for Reader {
    /// `Memory::Impl::DownloadFromRasterizer`: `GPU::OnCPURead` for each device address of the page. In the upstream reference the GPU thread
    /// submits the downloads and goes on, and the reading thread waits for them. Here the reading thread does both, and has
    /// the renderer's lock for the first only.
    fn read_back(&self, page: PAddr) {
        let Some(renderer) = self.0.upgrade() else { return };
        let prof = nx2_gpu::perf_counters::enabled();
        let t_lock = prof.then(std::time::Instant::now);
        let mut last = None;
        let mut inner = lock(&renderer);
        let rasterizer = &mut inner.renderer.rasterizer;
        let device_memory = Arc::clone(&rasterizer.device_memory);
        let mut drained = false;
        device_memory.apply_op_on_paddr(page, |address| {
            if !drained
                && let Some(maybe_tick) = rasterizer.try_read_back_unlent(address, PAGE_SIZE)
            {
                if let Some(tick) = maybe_tick {
                    last = last.max(Some(tick));
                }
                return;
            }
            if !drained {
                rasterizer.drain_render_follower();
                rasterizer.note_cpu_writes();
                drained = true;
            }
            let area = rasterizer.get_flush_area(address, PAGE_SIZE);
            if area.preemtive {
                if prof {
                    nx2_gpu::perf_counters::WAITS.read_back_preempt.inc();
                }
                return;
            }
            let size = area.end_address - area.start_address;
            // In flight: an earlier read's downloads cover the area, only finish_read is left.
            if !area.in_flight {
                if prof {
                    nx2_gpu::perf_counters::WAITS.read_back_new.inc();
                }
                // Apply collected guest writes before downloading GPU data over guest memory.
                rasterizer.invalidate_gpu_cache();
                rasterizer.flush_region_for_read(area.start_address, size);
            } else if prof {
                nx2_gpu::perf_counters::WAITS.read_back_inflight.inc();
            }
            last = last.max(rasterizer.submit_read(area.start_address, size));
        });
        if let Some(t) = t_lock
            && drained
        {
            nx2_gpu::perf_counters::WAITS.read_back_calls.inc();
            nx2_gpu::perf_counters::WAITS.read_back_lock_us.add(t.elapsed().as_micros() as u64);
        }
        if let Some(tick) = last {
            let card = Arc::clone(rasterizer.scheduler.get_master_semaphore());
            drop(inner);
            let t_gpu = prof.then(std::time::Instant::now);
            card.wait(tick);
            if let Some(t) = t_gpu {
                thread_local! {
                    static IS_CORE0: std::cell::OnceCell<bool> = const { std::cell::OnceCell::new() };
                }
                let us = t.elapsed().as_micros() as u64;
                nx2_gpu::perf_counters::WAITS.read_back_gpu_wait_us.add(us);
                if !drained {
                    nx2_gpu::perf_counters::WAITS.read_back_gpu_unlent_us.add(us);
                }
                let is_c0 = IS_CORE0.with(|cell| {
                    *cell.get_or_init(|| std::thread::current().name() == Some("core 0"))
                });
                if is_c0 {
                    nx2_gpu::perf_counters::WAITS.read_back_gpu_c0_us.add(us);
                    nx2_gpu::perf_counters::WAITS.read_back_gpu_c0_cnt.inc();
                } else {
                    nx2_gpu::perf_counters::WAITS.read_back_gpu_oth_us.add(us);
                    nx2_gpu::perf_counters::WAITS.read_back_gpu_oth_cnt.inc();
                }
            }
            let mut inner = lock(&renderer);
            inner.renderer.rasterizer.land_reads_unlent(tick);
        }
    }
}

/// The number that the folder of [`Options::cache`] stands for: that is a title's own already, and 0 loads nothing.
const TITLE_OF_CACHE: u64 = 1;

/// Draws with Vulkan, as the reference rasterizer does.
///
/// The functions that [`Renderer::signal_fence`] and its like get are called in [`Renderer::release_fences`], and with the
/// other calls that release fences.
pub struct VulkanRenderer {
    inner: Arc<Mutex<Inner>>,
    guest: PhysicalMemory,
    device_memory: Arc<MaxwellDeviceMemoryManager>,
    list_pages: SharedListPages,
    master_semaphore: Weak<MasterSemaphore>,
    pending_fences: Arc<AtomicUsize>,
    pending_buffer_flushes: Arc<AtomicUsize>,
    uncommitted_ops: Arc<AtomicUsize>,
    query_sync_owed: Arc<AtomicBool>,
    flush_pending: Arc<AtomicBool>,
    urgent_flush: Arc<AtomicBool>,
    render_wake_flag: Arc<AtomicBool>,
    render_flush_active: Arc<AtomicBool>,
    render_wake: Option<Arc<WakeSignal>>,
    image_page_filter: Arc<ActivePageFilter>,
    query_page_filter: PageFilter,
    pending_reports: Arc<crate::query_cache::query_cache_base::PendingReports>,
}

impl VulkanRenderer {
    /// Opens a card. `guest` is main memory, whose tracker calls this renderer from now on. `clock` gives the time in reports.
    /// `sparse_regions` and `device_ranges` are those of the front end.
    pub fn new(
        guest: PhysicalMemory,
        options: &Options,
        clock: Arc<dyn Clock>,
        log: Log,
        sparse_regions: Arc<SparseRegions>,
        device_ranges: Arc<DeviceRanges>,
    ) -> Result<Self, Error> {
        Self::new_with_progress(
            guest,
            options,
            clock,
            log,
            sparse_regions,
            device_ranges,
            &AtomicBool::new(false),
            &mut |_| {},
        )
    }

    /// Opens a card like [`VulkanRenderer::new`], reporting initialization and disk shader cache
    /// progress to `on_progress` and cancelling disk shader cache builds if `stop_loading` is set.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_progress(
        guest: PhysicalMemory,
        options: &Options,
        clock: Arc<dyn Clock>,
        log: Log,
        sparse_regions: Arc<SparseRegions>,
        device_ranges: Arc<DeviceRanges>,
        stop_loading: &AtomicBool,
        on_progress: &mut (dyn FnMut(LoadEvent) + Send),
    ) -> Result<Self, Error> {
        if let Some(cache) = &options.cache
            && SHADER_DIR.get_or_init(|| cache.clone()) != cache
        {
            log(&format!(
                "graphics card: {} is not used: this program keeps its shaders in another folder",
                cache.display()
            ));
        }
        settings::set_values(&options.settings);
        let device_memory = Arc::new(MaxwellDeviceMemoryManager::new(guest.clone(), device_ranges));
        let mut renderer = RendererVulkan::new(
            options,
            Gpu::new(clock),
            Arc::clone(&device_memory),
            Arc::clone(&sparse_regions),
        )?;
        on_progress(LoadEvent::DeviceReady(renderer.device.get_model_name().to_owned()));
        if options.cache.is_some() && !stop_loading.load(Ordering::Relaxed) {
            let mut forward = |stage, done, total| {
                on_progress(LoadEvent::DiskCache { stage, done, total });
            };
            renderer.rasterizer.load_disk_resources(TITLE_OF_CACHE, stop_loading, &mut forward);
        }
        let master = Arc::clone(renderer.rasterizer.scheduler.get_master_semaphore());
        let side = Arc::new(Side::new(
            &renderer.device,
            renderer.rasterizer.scheduler.worker_state().submit_watch(),
            renderer.rasterizer.shader_notify(),
            #[cfg(unix)]
            Arc::downgrade(&master),
        ));
        let list_pages = renderer.rasterizer.buffer_cache.shared_list_pages();
        let master_weak = Arc::downgrade(&master);
        let pending_fences = renderer.rasterizer.fence_manager.pending_count_flag();
        let pending_buffer_flushes =
            renderer.rasterizer.fence_manager.pending_buffer_flushes_flag();
        let uncommitted_ops = renderer.rasterizer.fence_manager.uncommitted_count_flag();
        let query_sync_owed = renderer.rasterizer.query_sync_owed_flag();
        let flush_pending = renderer.rasterizer.scheduler.flush_pending_flag();
        let urgent_flush = renderer.rasterizer.urgent_flush_flag();
        let image_page_filter =
            Arc::clone(&renderer.rasterizer.texture_cache.gpu_modified_page_filter);
        let query_page_filter = renderer.rasterizer.query_cache.page_filter.clone();
        let pending_reports = Arc::clone(&renderer.rasterizer.query_cache.pending_reports);
        let inner = Inner {
            renderer,
            managers: MemoryManagers::new(Arc::clone(&device_memory), sparse_regions),
            shares: Shares::default(),
            #[cfg(unix)]
            dmabufs: Dmabufs::default(),
            side,
            pictures: 0,
            report: Report::default(),
            telling: None,
            log,
            said: HashSet::new(),
        };
        let inner = Arc::new(Mutex::new(inner));
        guest.tracker().set_read_back(Some(Arc::new(Reader(Arc::downgrade(&inner)))));
        let (urgent_fence, wake_flag, flush_active, render_wake) = {
            let guard = lock(&inner);
            (
                guard.renderer.rasterizer.urgent_fence_release_flag(),
                guard.renderer.rasterizer.render_wake_flag(),
                guard.renderer.rasterizer.render_flush_active_flag(),
                guard.renderer.rasterizer.render_wake_signal(),
            )
        };
        let render_wake_flag = Arc::clone(&wake_flag);
        let render_flush_active = Arc::clone(&flush_active);
        let render_wake_signal = render_wake.clone();
        {
            let weak = Arc::downgrade(&inner);
            let pending_buf_flushes = Arc::clone(&pending_buffer_flushes);
            let wake_release: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
                if pending_buf_flushes.load(Ordering::Acquire) == 0
                    && flush_active.load(Ordering::Acquire)
                    && let Some(wake) = &render_wake
                {
                    urgent_fence.store(true, Ordering::SeqCst);
                    wake_flag.store(true, Ordering::SeqCst);
                    wake.notify_if_sleeping();
                    return;
                }
                if let Some(inner) = weak.upgrade() {
                    let mut guard = lock(&inner);
                    if guard.renderer.rasterizer.try_post_release_signaled_fences() {
                        return;
                    }
                    guard.renderer.rasterizer.drain_render_follower();
                    crate::fence_manager::FenceManager::flush_unsubmitted_and_release(
                        &mut guard.renderer.rasterizer,
                    );
                }
            });
            lock(&inner)
                .renderer
                .rasterizer
                .fence_manager
                .start_release_thread(master, wake_release);
        }
        Ok(Self {
            inner,
            guest,
            device_memory,
            list_pages,
            master_semaphore: master_weak,
            pending_fences,
            pending_buffer_flushes,
            uncommitted_ops,
            query_sync_owed,
            flush_pending,
            urgent_flush,
            render_wake_flag,
            render_flush_active,
            render_wake: render_wake_signal,
            image_page_filter,
            query_page_filter,
            pending_reports,
        })
    }

    /// The card's name with its driver.
    #[must_use]
    pub fn card(&self) -> String {
        lock(&self.inner).renderer.get_device_name()
    }

    /// The pictures, for whoever shows them on another thread.
    #[must_use]
    pub fn pictures(&self) -> Pictures {
        let side = Arc::clone(&lock(&self.inner).side);
        Pictures { inner: Arc::downgrade(&self.inner), side }
    }

    /// How much of the card's memory is in use.
    #[must_use]
    pub fn memory_use(&self) -> MemoryUse {
        let inner = lock(&self.inner);
        let device = &inner.renderer.device;
        let physical = device.get_physical();
        // SAFETY: the physical device is one of this instance, which is alive.
        let properties = unsafe {
            physical.dispatch().instance.get_physical_device_memory_properties(*physical)
        };
        let types = properties.memory_types_as_slice();
        let (usage, budget) = (device.get_device_memory_usage(), device.get_device_memory_budget());
        let mut out = MemoryUse {
            driver: (budget != 0).then_some(usage),
            budget: (budget != 0).then_some(budget),
            size: device.get_device_local_memory(),
            ..MemoryUse::default()
        };
        for (kind, statistics) in types.iter().zip(device.get_allocator().calculate_statistics()) {
            if kind.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                out.staging += statistics.block_bytes;
            } else {
                out.held += statistics.block_bytes;
                out.used += statistics.allocation_bytes;
            }
        }
        out
    }

    /// Why nothing is drawn any more. Never, as in the upstream reference: the program ends with a report when the card is lost.
    #[must_use]
    pub fn failure(&self) -> Option<Error> {
        None
    }

    /// What the validation layer said, with [`Options::validation`].
    #[must_use]
    pub fn messages(&self) -> Arc<Messages> {
        Arc::clone(&lock(&self.inner).renderer.messages)
    }

    /// What was drawn so far, and what was not.
    #[must_use]
    pub fn report(&self) -> Report {
        let inner = lock(&self.inner);
        let (draws, launches) = (inner.report.draws, inner.report.launches);
        let submissions = inner.renderer.rasterizer.scheduler.current_tick().saturating_sub(1);
        let given = Given { draws, launches, submissions, ..Given::default() };
        Report { given, ..inner.report.clone() }
    }

    /// Notes from now on how long the card takes for what. This renderer does not, and says so.
    pub fn time_card(&self, is_on: bool) {
        if is_on {
            lock(&self.inner).say("graphics card: nx2-render does not time the card's work");
        }
    }

    /// The card's memory that images have now. This renderer does not tell them apart, and says so.
    #[must_use]
    pub fn images(&self) -> Images {
        lock(&self.inner).say("graphics card: nx2-render does not list the memory of images");
        Images::default()
    }

    /// Calls `each` after each of these draws, clears and launches, counted from now on, and reads back what `readbacks`
    /// says. For finding out what goes wrong in one: it waits for the card each time.
    pub fn tell(
        &self,
        steps: RangeInclusive<usize>,
        readbacks: Readbacks,
        each: Box<dyn FnMut(Step) + Send>,
    ) {
        let mut inner = lock(&self.inner);
        inner.renderer.rasterizer.drain_render_follower();
        let dump = &mut inner.renderer.rasterizer.frame_dump;
        dump.start(readbacks);
        dump.is_capturing = steps.contains(&0);
        inner.telling = Some(Telling { number: 0, steps, each });
    }

    /// Ends [`Self::tell`], with the picture's last pass.
    pub fn tell_no_more(&self) {
        let mut inner = lock(&self.inner);
        inner.renderer.rasterizer.drain_render_follower();
        let Some(mut telling) = inner.telling.take() else { return };
        let rasterizer = &mut inner.renderer.rasterizer;
        let (pictures, _) = rasterizer.finish_step(None);
        let pictures: Vec<_> = pictures.into_iter().map(frame_of).collect();
        let (draws, dispatches) = rasterizer.frame_dump.counts();
        rasterizer.frame_dump.stop();
        let what = format!("the end, after {draws} draws and {dispatches} launches");
        (telling.each)(Step {
            number: telling.number,
            what,
            uses: Vec::new(),
            buffers: Vec::new(),
            pictures,
        });
    }

    /// Writes each program that is translated from now on to a folder. This renderer does not, and says so.
    pub fn keep_programs(&self, folder: &Path) {
        lock(&self.inner)
            .say(&format!("graphics card: nx2-render writes no programs to {}", folder.display()));
    }

    /// Fills memory with a value of 32 bits, in order with the draws: the processor does it, once the card is done with the
    /// range. Address and size are multiples of 4.
    pub fn fill(&mut self, at: PAddr, size: u64, value: u32) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        rasterizer.drain_render_follower();
        rasterizer.flush_region(at.0, size, CacheType::ALL);
        let bytes = value.to_le_bytes().repeat(size as usize / 4);
        rasterizer.device_memory.write_block_unsafe(at.0, &bytes);
        rasterizer.invalidate_region(at.0, size, CacheType::ALL);
    }

    /// The renderer for a command, with `"GPURender"` drained and the processor's writes noted.
    #[inline(always)]
    #[track_caller]
    fn inner(&self) -> MutexGuard<'_, Inner> {
        let mut inner = lock(&self.inner);
        inner.renderer.rasterizer.drain_render_follower();
        inner.renderer.rasterizer.note_cpu_writes();
        inner
    }

    /// Calls `f` with the engines and the memory manager of a command's channel. Without those, which the front end says, it
    /// does nothing.
    #[track_caller]
    fn with_channel<R: Default>(
        &self,
        state: &mut dyn EngineState,
        f: impl FnOnce(&mut Inner, &mut ChannelInfo<'_>) -> R,
    ) -> R {
        let mut inner = self.inner();
        let Some(engines) = state.channel() else { return R::default() };
        let memory = inner.managers.get(&*engines.gpu_memory);
        let mut channel = ChannelInfo {
            maxwell3d: engines.maxwell_3d,
            kepler_compute: engines.kepler_compute,
            gpu_memory: &memory,
            front: Some(engines.gpu_memory),
            queries: None,
        };
        f(&mut inner, &mut channel)
    }

    /// Zero-`Arc::clone` variant of [`Self::with_channel_unlent`] for hot paths that only touch
    /// `RasterizerVulkan` (no `telling` trace).
    #[inline]
    fn with_rasterizer_unlent<R: Default>(
        &self,
        state: &mut dyn EngineState,
        f: impl FnOnce(&mut RasterizerVulkan, &mut ChannelInfo<'_>, &Arc<MemoryManager>) -> R,
    ) -> R {
        let mut inner = lock(&self.inner);
        let Some(engines) = state.channel() else { return R::default() };
        let Inner { renderer, managers, .. } = &mut *inner;
        let memory = managers.get_ref(&*engines.gpu_memory);
        let mut channel = ChannelInfo {
            maxwell3d: engines.maxwell_3d,
            kepler_compute: engines.kepler_compute,
            gpu_memory: memory,
            front: Some(engines.gpu_memory),
            queries: None,
        };
        f(&mut renderer.rasterizer, &mut channel, memory)
    }

    /// Like [`Self::with_channel`], without draining `"GPURender"` upfront: used by `draw`, `clear`,
    /// `dispatch_compute`, and uniform-buffer binds that can run concurrently on `GPUBack`.
    fn with_channel_unlent<R: Default>(
        &self,
        state: &mut dyn EngineState,
        f: impl FnOnce(&mut Inner, &mut ChannelInfo<'_>, &Arc<MemoryManager>) -> R,
    ) -> R {
        let mut inner = lock(&self.inner);
        let Some(engines) = state.channel() else { return R::default() };
        let memory = inner.managers.get(&*engines.gpu_memory);
        let mut channel = ChannelInfo {
            maxwell3d: engines.maxwell_3d,
            kepler_compute: engines.kepler_compute,
            gpu_memory: &memory,
            front: Some(engines.gpu_memory),
            queries: None,
        };
        f(&mut inner, &mut channel, &memory)
    }
}

impl Drop for VulkanRenderer {
    /// Stops `GPURender` and `GPUFencingThread`, waits for the card, and calls the fences that are left.
    fn drop(&mut self) {
        self.guest.tracker().set_read_back(None);
        let fence_thread = {
            let mut inner = lock(&self.inner);
            let rasterizer = &mut inner.renderer.rasterizer;
            rasterizer.stop_render_follower();
            rasterizer.scheduler.flush_deferred(&mut rasterizer.state_tracker);
            rasterizer.fence_manager.signal_stop_and_take_thread()
        };
        if let Some(handle) = fence_thread {
            let _ = handle.join();
        }
        let mut inner = lock(&self.inner);
        #[cfg(unix)]
        let Inner { renderer, shares, dmabufs, side, .. } = &mut *inner;
        #[cfg(not(unix))]
        let Inner { renderer, shares, side, .. } = &mut *inner;
        let rasterizer = &mut renderer.rasterizer;
        rasterizer.signal_fence(Operation::Noop);
        rasterizer.release_fences(true);
        rasterizer.scheduler.finish(&mut rasterizer.state_tracker);
        side.close();
        std::mem::take(shares).close(&renderer.device);
        #[cfg(unix)]
        std::mem::take(dmabufs).close(&renderer.device);
    }
}

/// `true` for a draw through an index buffer, the front end's own indices included.
const fn is_indexed(kind: DrawKind) -> bool {
    matches!(kind, DrawKind::Indexed { .. } | DrawKind::Inline { .. })
}

/// The pages of the caches, for the front of the split graphics thread.
struct CacheView {
    images: Arc<ActivePageFilter>,
    reports: ActivePageFilter,
    slots: Option<Arc<ListSlotHolds>>,
    list_pages: SharedListPages,
    master_semaphore: Weak<MasterSemaphore>,
    fence_watcher: Arc<crate::fence_manager::FenceWatcher>,
    urgent_flush: Arc<AtomicBool>,
    render_wake_flag: Arc<AtomicBool>,
    render_flush_active: Arc<AtomicBool>,
    pending_fences: Arc<AtomicUsize>,
    pending_buffer_flushes: Arc<AtomicUsize>,
    query_sync_owed: Arc<AtomicBool>,
    render_wake: Option<Arc<WakeSignal>>,
}

impl View for CacheView {
    fn may_be_gpu_written(&self, addr: DAddr, size: u64) -> bool {
        nx2_may_be_gpu_written(addr, size)
    }

    fn may_be_newer_for_lists(&self, addr: DAddr, size: u64) -> bool {
        nx2_may_list_page_be_newer(addr, size)
    }

    fn list_page_writes(&self, page: DAddr) -> u64 {
        nx2_command_list_page_writes(page).load(Ordering::Acquire)
    }

    fn mark_command_list_page(&self, addr: DAddr) {
        nx2_mark_command_list_page(addr);
    }

    fn gpu_tick_status(&self, tick: u64) -> Option<(bool, bool)> {
        let master = self.master_semaphore.upgrade()?;
        if master.is_free(tick) {
            return Some((true, true));
        }
        master.refresh();
        let is_free = master.is_free(tick);
        let is_submitted = tick < master.current_tick();
        if !is_free {
            if !is_submitted {
                let _ = self.request_render_flush();
            }
            self.fence_watcher.watch_tick(tick);
        }
        Some((is_free, is_submitted))
    }

    fn request_render_flush(&self) -> bool {
        let Some(wake) = &self.render_wake else {
            return false;
        };
        if !self.render_flush_active.load(Ordering::Acquire) {
            return false;
        }
        self.urgent_flush.store(true, Ordering::SeqCst);
        self.render_wake_flag.store(true, Ordering::SeqCst);
        wake.notify_if_sleeping();
        self.pending_buffer_flushes.load(Ordering::Acquire) == 0
            && !self.query_sync_owed.load(Ordering::Acquire)
    }

    fn has_unlanded_fences(&self) -> Option<bool> {
        Some(self.pending_fences.load(Ordering::Acquire) != 0)
    }

    fn acquire_list_slot(&self) -> Option<u32> {
        self.slots.as_ref()?.acquire()
    }

    fn release_list_slot(&self, slot: u32) {
        self.slots.iter().for_each(|slots| slots.release(slot));
    }

    fn launch_writes(
        &self,
        memory: front::MemoryManager<'_>,
        space: u32,
        qmd: &Descriptor,
        read: &dyn Fn(GPUVAddr, &mut [u8]) -> bool,
    ) -> Option<Vec<(DAddr, u64)>> {
        nx2_compute_writes::place(memory, space, qmd, read)
    }

    fn may_hold_images(&self, addr: DAddr, size: u64) -> bool {
        self.images.any(addr, size)
    }

    fn may_hold_reports(&self, addr: DAddr, size: u64) -> bool {
        // A report is up to 16 bytes long.
        let begin = addr.saturating_sub(15);
        self.reports.any(begin, addr + size - begin)
    }

    fn try_read_gpu_written_command_list(
        &self,
        addr: DAddr,
        out: &mut [u8],
        past_sync: bool,
        pending_tick: Option<&mut u64>,
    ) -> Option<GpuWrittenList> {
        nx2_mark_command_list_page(addr);
        let master_semaphore = self.master_semaphore.upgrade()?;
        let request_flush = || {
            if !self.request_render_flush() {
                self.urgent_flush.store(true, Ordering::Release);
            }
        };
        let read = try_read_list_copy_direct(
            &self.list_pages,
            &master_semaphore,
            addr,
            out,
            past_sync,
            pending_tick,
            Some(&request_flush),
        )?;
        Some(match read {
            Nx2ListRead::Copied => GpuWrittenList::Copied,
            Nx2ListRead::Synced => GpuWrittenList::Synced,
            Nx2ListRead::NeedsSync => GpuWrittenList::NeedsSync,
            Nx2ListRead::Pending => GpuWrittenList::Pending,
            Nx2ListRead::Unknown => GpuWrittenList::Unknown,
        })
    }
}

impl Renderer for VulkanRenderer {
    fn is_rasterizer(&self) -> bool {
        true
    }

    fn view(&self) -> Option<Arc<dyn View>> {
        let rasterizer = &mut lock(&self.inner).renderer.rasterizer;
        let has_slots = rasterizer.nx2_list_slots_supported();
        Some(Arc::new(CacheView {
            images: rasterizer.texture_cache.gpu_modified_page_filter.clone(),
            reports: rasterizer.query_cache.active_page_filter.clone(),
            slots: has_slots.then(|| rasterizer.nx2_list_slot_holds()),
            list_pages: rasterizer.buffer_cache.shared_list_pages(),
            master_semaphore: Arc::downgrade(rasterizer.scheduler.get_master_semaphore()),
            fence_watcher: rasterizer.fence_manager.watcher(),
            urgent_flush: rasterizer.urgent_flush_flag(),
            render_wake_flag: rasterizer.render_wake_flag(),
            render_flush_active: rasterizer.render_flush_active_flag(),
            pending_fences: Arc::clone(&self.pending_fences),
            pending_buffer_flushes: Arc::clone(&self.pending_buffer_flushes),
            query_sync_owed: Arc::clone(&self.query_sync_owed),
            render_wake: rasterizer.render_wake_signal(),
        }))
    }

    fn set_semaphores(&mut self, semaphores: Arc<Semaphores>) {
        let guard = lock(&self.inner);
        guard
            .renderer
            .rasterizer
            .scheduler
            .get_master_semaphore()
            .set_semaphores(Arc::clone(&semaphores));
        guard.renderer.rasterizer.gpu.set_semaphores(semaphores);
    }

    fn initialize_channel(&mut self, id: i32, state: &mut dyn EngineState) {
        let mut inner = self.inner();
        let Some(engines) = state.channel() else { return };
        let memory = inner.managers.get(&*engines.gpu_memory);
        inner.renderer.rasterizer.initialize_channel(id, engines.maxwell_3d, &memory);
    }

    fn bind_channel(&mut self, id: i32, state: &mut dyn EngineState) {
        self.with_rasterizer_unlent(state, |rasterizer, channel, _| {
            if rasterizer.try_unlend_bind_channel(id, channel.maxwell3d) {
                return;
            }
            rasterizer.drain_render_follower();
            rasterizer.note_cpu_writes();
            rasterizer.bind_channel(id, channel.maxwell3d);
        });
    }

    fn release_channel(&mut self, id: i32) {
        self.inner().renderer.rasterizer.release_channel(id);
    }

    fn draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>) {
        let mut inner = lock(&self.inner);
        let Some(engines) = state.channel() else { return };
        if inner.telling.is_none() {
            let Inner { renderer, managers, report, .. } = &mut *inner;
            let memory = managers.get_ref(&*engines.gpu_memory);
            let mut channel = ChannelInfo {
                maxwell3d: engines.maxwell_3d,
                kepler_compute: engines.kepler_compute,
                gpu_memory: memory,
                front: Some(engines.gpu_memory),
                queries: None,
            };
            if renderer.rasterizer.draw(
                &mut channel,
                Some(memory),
                is_indexed(draw.kind),
                draw.instances,
            ) {
                report.draws += 1;
            }
            return;
        }
        drop(inner);
        self.with_channel_unlent(state, |inner, channel, memory| {
            let unlend_memory = inner.telling.is_none().then_some(memory);
            let is_drawn = inner.renderer.rasterizer.draw(
                channel,
                unlend_memory,
                is_indexed(draw.kind),
                draw.instances,
            );
            if is_drawn {
                inner.report.draws += 1;
            } else {
                inner.left_out("a draw that the rasterizer skips");
            }
            let (maxwell3d, gpu_memory) = (&*channel.maxwell3d, channel.gpu_memory);
            inner.told(
                is_drawn.then_some(false),
                || {
                    let skipped = if is_drawn { "" } else { ", skipped" };
                    format!(
                        "draw {:?}, {} instances from {}{skipped}",
                        draw.kind, draw.instances, draw.first_instance
                    )
                },
                |rasterizer| rasterizer.describe_draw(maxwell3d, gpu_memory, true),
            );
        });
    }

    fn draw_indirect(&mut self, state: &mut dyn EngineState) {
        self.with_channel_unlent(state, |inner, channel, memory| {
            let unlend_memory = inner.telling.is_none().then_some(memory);
            inner.renderer.rasterizer.draw_indirect(channel, unlend_memory);
            inner.report.draws += 1;
        });
    }

    fn draw_texture(&mut self, state: &mut dyn EngineState) {
        self.with_channel(state, |inner, channel| {
            inner.renderer.rasterizer.sync_bound_render_view(channel.maxwell3d);
            inner.renderer.rasterizer.draw_texture(channel);
            inner.report.draws += 1;
            let (maxwell3d, gpu_memory) = (&*channel.maxwell3d, channel.gpu_memory);
            inner.told(
                None,
                || "draw of a texture".to_owned(),
                |rasterizer| rasterizer.describe_draw(maxwell3d, gpu_memory, false),
            );
        });
    }

    fn clear(&mut self, state: &mut dyn EngineState, clear: &Clear) {
        self.with_channel_unlent(state, |inner, channel, memory| {
            let unlend_memory = inner.telling.is_none().then_some(memory);
            inner.renderer.rasterizer.clear(channel, unlend_memory, clear.layers);
            let (maxwell3d, gpu_memory) = (&*channel.maxwell3d, channel.gpu_memory);
            inner.told(
                None,
                || format!("clear {:#x}, {} layers", clear.flags, clear.layers),
                |rasterizer| rasterizer.describe_draw(maxwell3d, gpu_memory, false),
            );
        });
    }

    fn dispatch(&mut self, state: &mut dyn EngineState, dispatch: &Dispatch<'_>) {
        self.dispatch_compute(state, dispatch);
    }

    /// The launch's description is in the compute engine.
    fn dispatch_compute(&mut self, state: &mut dyn EngineState, _dispatch: &Dispatch<'_>) -> bool {
        self.with_channel_unlent(state, |inner, channel, memory| {
            let unlend_memory = inner.telling.is_none().then_some(memory);
            if let Err(error) = inner.renderer.rasterizer.dispatch_compute(channel, unlend_memory) {
                inner.say(&format!("graphics card: native compute shader rejected: {error}"));
                return false;
            }
            inner.report.launches += 1;
            let kepler_compute = &*channel.kepler_compute;
            inner.told(
                Some(true),
                || "launch".to_owned(),
                |rasterizer| rasterizer.describe_dispatch(kepler_compute),
            );
            true
        })
    }

    /// The front end never asks a rasterizer.
    fn copy(&mut self, _state: &mut dyn EngineState, copy: Copy2d) -> bool {
        self.inner()
            .say(&format!("graphics card: a copy ({copy:?}) that is left to the front end"));
        false
    }

    fn inline_write(&mut self, at: PAddr, data: &[u8]) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_unlend_inline_to_device_memory(at.0, data) {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.inline_to_device_memory(at.0, data);
    }

    /// The front end never asks a rasterizer.
    fn query(&mut self, query: &Query) {
        self.inner()
            .say(&format!("graphics card: a report without a channel is left out: {query:?}"));
    }

    fn reset_counter_type(&mut self, state: &mut dyn EngineState, query_type: QueryType) {
        self.with_rasterizer_unlent(state, |rasterizer, channel, _| {
            if rasterizer.try_post_reset_counter(query_type) {
                return;
            }
            rasterizer.drain_render_follower();
            rasterizer.note_cpu_writes();
            rasterizer.reset_counter(channel.maxwell3d, query_type);
        });
    }

    fn query_report(&mut self, state: &mut dyn EngineState, query: &GpuQuery) {
        self.with_rasterizer_unlent(state, |rasterizer, channel, _| {
            if rasterizer.try_post_query_report(
                channel,
                query.gpu_addr,
                query.query_type,
                query.flags,
                query.payload,
                query.subreport,
            ) {
                return;
            }
            rasterizer.drain_render_follower();
            rasterizer.note_cpu_writes();
            rasterizer.query(
                channel,
                query.gpu_addr,
                query.query_type,
                query.flags,
                query.payload,
                query.subreport,
            );
            rasterizer.clear_query_sync_owed_if_empty();
        });
    }

    fn bind_graphics_uniform_buffer(
        &mut self,
        state: &mut dyn EngineState,
        stage: usize,
        index: u32,
        gpu_addr: GPUVAddr,
        size: u32,
    ) {
        self.with_rasterizer_unlent(state, |rasterizer, channel, _| {
            rasterizer.bind_graphics_uniform_buffer(
                channel.gpu_memory,
                stage,
                index,
                gpu_addr,
                size,
            );
        });
    }

    fn disable_graphics_uniform_buffer(
        &mut self,
        _state: &mut dyn EngineState,
        stage: usize,
        index: u32,
    ) {
        lock(&self.inner).renderer.rasterizer.disable_graphics_uniform_buffer(stage, index);
    }

    fn fence(&mut self, done: Box<dyn FnOnce() + Send>) {
        self.signal_fence(done);
    }

    fn signal_fence(&mut self, func: FenceFunction) {
        let op = operation(func);
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        match rasterizer.try_post_signal_fence(op) {
            Ok(()) => {}
            Err(op) => {
                rasterizer.drain_render_follower();
                rasterizer.note_cpu_writes();
                rasterizer.signal_fence(op);
                rasterizer.clear_query_sync_owed_if_empty();
            }
        }
    }

    fn sync_operation(&mut self, func: FenceFunction) {
        let op = operation(func);
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        match rasterizer.try_post_sync_operation(op) {
            Ok(()) => {}
            Err(op) => {
                rasterizer.drain_render_follower();
                rasterizer.note_cpu_writes();
                rasterizer.sync_operation(op);
            }
        }
    }

    fn signal_sync_point(&mut self, func: FenceFunction) {
        let op = operation(func);
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        match rasterizer.try_post_signal_fence(op) {
            Ok(()) => {}
            Err(op) => {
                rasterizer.drain_render_follower();
                rasterizer.note_cpu_writes();
                rasterizer.signal_sync_point(op);
                rasterizer.clear_query_sync_owed_if_empty();
            }
        }
    }

    fn signal_reference(&mut self) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_post_signal_reference() {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.signal_reference();
        rasterizer.clear_query_sync_owed_if_empty();
    }

    fn release_fences(&mut self, force: bool) {
        if !force {
            if self.pending_fences.load(Ordering::Acquire) == 0 {
                return;
            }
            if self.pending_buffer_flushes.load(Ordering::Acquire) == 0
                && self.render_flush_active.load(Ordering::Acquire)
            {
                // SoftReleasesOnBack (upstream `vk_rasterizer.cpp:5676`): GPUFencingThread posts
                // ReleaseSignaledFences onto GPURender asynchronously, so GPUBack need not drain.
                return;
            }
        }
        let mut inner = self.inner();
        let rasterizer = &mut inner.renderer.rasterizer;
        rasterizer.release_fences(force);
        rasterizer.clear_query_sync_owed_if_empty();
    }

    fn has_pending_fences(&self) -> bool {
        self.pending_fences.load(Ordering::Acquire) != 0
            || self.flush_pending.load(Ordering::Acquire)
    }

    fn kick_pending_fences(&mut self) {
        if self.pending_fences.load(Ordering::Acquire) == 0
            && !self.flush_pending.load(Ordering::Acquire)
            && self.uncommitted_ops.load(Ordering::Acquire) == 0
            && !self.query_sync_owed.load(Ordering::Acquire)
        {
            return;
        }
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if self.pending_buffer_flushes.load(Ordering::Acquire) == 0
            && !self.query_sync_owed.load(Ordering::Acquire)
            && rasterizer.try_post_flush_deferred()
        {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.kick_pending_fences();
        rasterizer.clear_query_sync_owed_if_empty();
    }

    fn begin_batch(&mut self) {
        lock(&self.inner).renderer.rasterizer.begin_render_batch();
    }

    fn end_batch(&mut self) {
        lock(&self.inner).renderer.rasterizer.end_render_batch();
    }

    fn set_split_active(&mut self, active: bool) {
        self.inner().renderer.rasterizer.set_split_active(active);
    }

    fn flush_deferred(&mut self) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_post_flush_deferred() {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.flush_deferred();
    }

    fn flush_deferred_direct_reads(&mut self, addr: DAddr, size: u64) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if size == u64::MAX {
            rasterizer.drain_render_follower();
            return;
        }
        if rasterizer.buffer_cache.deferred_direct_pages.any(addr, size) {
            if size < (1 << 30) {
                rasterizer.buffer_cache.engine_written_pages.mark(addr, size);
            }
            rasterizer.drain_render_follower();
        }
    }

    fn flush_deferred_if_due(&mut self) {
        if !self.flush_pending.load(Ordering::Acquire) {
            return;
        }
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_post_flush_deferred_if_due() {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.flush_deferred_if_due();
    }

    fn flush_query_results(&mut self, addr: DAddr, size: u64) {
        if addr == 0
            || size == 0
            || !self.query_page_filter.any(addr, size)
            || !self.pending_reports.has_pending_reports(addr, size)
        {
            return;
        }
        self.inner().renderer.rasterizer.flush_query_results(addr, size);
    }

    fn flush_all(&mut self) {
        self.inner().renderer.rasterizer.flush_all();
    }

    /// For memory that is read by its place, to which other device addresses can lead (`ApplyOpOnPAddr`).
    fn flush(&mut self, at: PAddr, size: u64) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        let extra = rasterizer.device_memory.ranges().device_ranges_of(at, size);
        let mut drained = false;
        let mut flush_one = |rasterizer: &mut RasterizerVulkan, addr: DAddr, len: u64| {
            if !drained && rasterizer.try_flush_region_unlent(addr, len, CacheType::ALL) {
                return;
            }
            if !drained {
                rasterizer.drain_render_follower();
                rasterizer.note_cpu_writes();
                drained = true;
            }
            rasterizer.flush_region(addr, len, CacheType::ALL);
        };
        flush_one(rasterizer, at.0, size);
        for (address, len) in extra {
            flush_one(rasterizer, address, len);
        }
    }

    fn flush_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        if addr == 0 || size == 0 {
            return;
        }
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_flush_region_unlent(addr, size, which) {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.flush_region(addr, size, which);
    }

    fn flush_region_for_read(&mut self, addr: DAddr, size: u64) {
        if addr == 0 || size == 0 {
            return;
        }
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_flush_region_unlent(addr, size, CacheType::ALL)
            || rasterizer.try_post_flush_region_for_read(addr, size)
        {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.flush_region_for_read(addr, size);
    }

    fn finish_read(&mut self, addr: DAddr, size: u64) {
        if size == 0 || !read_downloads_may_cover(addr, size) {
            return;
        }
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if let Some(maybe_tick) = rasterizer.try_finish_read_unlent(addr, size) {
            if let Some(tick) = maybe_tick {
                let card = Arc::clone(rasterizer.scheduler.get_master_semaphore());
                drop(inner);
                card.wait(tick);
                let mut inner = lock(&self.inner);
                inner.renderer.rasterizer.land_reads_unlent(tick);
            }
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.finish_read(addr, size);
    }

    fn has_read_downloads(&self) -> bool {
        has_read_downloads()
    }

    fn read_downloads_counter(&self) -> Option<&'static std::sync::atomic::AtomicU32> {
        Some(&crate::buffer_cache::nx2_async_readback::G_READ_DOWNLOADS)
    }

    fn read_downloads_may_cover(&self, addr: DAddr, size: u64) -> bool {
        read_downloads_may_cover(addr, size)
    }

    fn is_range_cached(&self, addr: DAddr, size: usize) -> bool {
        self.device_memory.is_range_cached(addr, size)
    }

    fn note_report_pending(&mut self, addr: DAddr, size: u64) -> bool {
        // Touches only `GPUBack`'s `BufferCache`; no `GPURender` drain needed.
        lock(&self.inner).renderer.rasterizer.note_report_pending(addr, size)
    }

    fn finish_report(&mut self, addr: DAddr, size: u64) {
        // Touches only `GPUBack`'s `BufferCache`; no `GPURender` drain needed.
        lock(&self.inner).renderer.rasterizer.finish_report(addr, size);
    }

    fn may_be_gpu_written(&mut self, addr: DAddr, size: u64) -> bool {
        nx2_may_be_gpu_written(addr, size)
    }

    fn gpu_written_pages_bitmap(
        &self,
    ) -> Option<(&'static [std::sync::atomic::AtomicU64], &'static std::sync::atomic::AtomicU64)>
    {
        Some((
            &crate::buffer_cache::nx2::G_NX2_GPU_WRITTEN_PAGES,
            &crate::buffer_cache::nx2::G_NX2_GPU_WRITTEN_GENERATION,
        ))
    }

    fn cached_pages_table(
        &self,
    ) -> Option<(Arc<[std::sync::atomic::AtomicU8]>, Arc<std::sync::atomic::AtomicU64>)> {
        Some((self.device_memory.cached_pages(), self.device_memory.uncached_serial_arc()))
    }

    fn read_gpu_written_command_list(
        &mut self,
        addr: DAddr,
        out: &mut [u8],
        past_sync: bool,
        mut pending_tick: Option<&mut u64>,
    ) -> GpuWrittenList {
        if !nx2_is_gpu_written(addr) {
            return GpuWrittenList::Synced;
        }
        nx2_mark_command_list_page(addr);
        if let Some(master) = self.master_semaphore.upgrade() {
            let request_flush = || {
                self.urgent_flush.store(true, Ordering::SeqCst);
                if self.render_flush_active.load(Ordering::Acquire)
                    && let Some(wake) = &self.render_wake
                {
                    self.render_wake_flag.store(true, Ordering::SeqCst);
                    wake.notify_if_sleeping();
                }
            };
            if let Some(read) = try_read_list_copy_direct(
                &self.list_pages,
                &master,
                addr,
                out,
                past_sync,
                pending_tick.as_deref_mut(),
                Some(&request_flush),
            ) {
                match read {
                    Nx2ListRead::Copied => return GpuWrittenList::Copied,
                    Nx2ListRead::Synced => return GpuWrittenList::Synced,
                    Nx2ListRead::NeedsSync => return GpuWrittenList::NeedsSync,
                    Nx2ListRead::Pending => return GpuWrittenList::Pending,
                    Nx2ListRead::Unknown => {}
                }
            }
        }
        self.inner().renderer.rasterizer.read_gpu_written_command_list(
            addr,
            out,
            past_sync,
            pending_tick,
        )
    }

    fn gpu_written_command_list_page(&mut self, page: DAddr) -> Option<(u32, Vec<u8>)> {
        let master = self.master_semaphore.upgrade()?;
        try_read_list_page_direct(&self.list_pages, &master, page)
    }

    fn is_gpu_tick_done(&mut self, tick: u64) -> bool {
        let Some(master) = self.master_semaphore.upgrade() else {
            return true;
        };
        if master.is_free(tick) {
            return true;
        }
        if tick >= master.current_tick() {
            self.flush_deferred();
        }
        master.refresh();
        master.is_free(tick)
    }

    fn note_gpu_written_command_list_synced(&mut self, page: DAddr) {
        note_list_page_synced_direct(&self.list_pages, page);
    }

    fn flush_gpu_written_command_list_pages(&mut self, pages: &[DAddr]) {
        self.inner().renderer.rasterizer.flush_gpu_written_command_list_pages(pages);
    }

    fn nx2_release_list_slot(&mut self, slot: u32) {
        lock(&self.inner).renderer.rasterizer.nx2_release_list_slot(slot);
    }

    fn nx2_snapshot_list_words(
        &mut self,
        state: &mut dyn EngineState,
        device_addr: DAddr,
        count: u32,
        slot: u32,
    ) {
        self.with_channel_unlent(state, |inner, channel, _| {
            if inner.renderer.rasterizer.try_post_nx2_snapshot_list_words(
                channel,
                device_addr,
                count,
                slot,
            ) {
                return;
            }
            inner.renderer.rasterizer.drain_render_follower();
            inner.renderer.rasterizer.note_cpu_writes();
            inner.renderer.rasterizer.nx2_snapshot_list_words(channel, device_addr, count, slot);
        });
    }

    fn nx2_note_owed_list_word(&mut self, device_addr: DAddr, value: u32) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_post_nx2_note_owed_list_word(device_addr, value) {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.nx2_note_owed_list_word(device_addr, value);
    }

    fn nx2_note_inline_qmd_grid(&mut self, device_addr: DAddr, x: u32, y: u32, z: u32) {
        lock(&self.inner).renderer.rasterizer.nx2_note_inline_qmd_grid(device_addr, x, y, z);
    }

    fn nx2_read_list_slots(&mut self, slots: &[u32], words: &mut [u32]) {
        self.inner().renderer.rasterizer.nx2_read_list_slots(slots, words);
    }

    fn must_flush_region(&mut self, addr: DAddr, size: u64, which: CacheType) -> bool {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if let Some(result) = rasterizer.try_must_flush_region_unlent(addr, size, which) {
            return result;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.must_flush_region(addr, size, which)
    }

    fn get_flush_area(&mut self, addr: DAddr, size: u64) -> RasterizerDownloadArea {
        let area = self.inner().renderer.rasterizer.get_flush_area(addr, size);
        RasterizerDownloadArea {
            start_address: area.start_address,
            end_address: area.end_address,
            preemtive: area.preemtive,
        }
    }

    fn has_pending_queries(&mut self, addr: DAddr, size: u64) -> bool {
        if addr == 0
            || size == 0
            || !self.query_page_filter.any(addr, size)
            || !self.pending_reports.has_pending_reports(addr, size)
        {
            return false;
        }
        self.inner().renderer.rasterizer.has_pending_queries(addr, size)
    }

    fn holds_queries(&mut self, addr: DAddr, size: u64) -> bool {
        self.query_page_filter.any(addr, size)
    }

    fn may_hold_images_or_reports(&mut self, addr: DAddr, size: u64) -> bool {
        self.image_page_filter.any(addr, size) || self.query_page_filter.any(addr, size)
    }

    /// For memory that was written by its place, to which other device addresses can lead (`ApplyOpOnPAddr`).
    fn invalidate(&mut self, at: PAddr, size: u64) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        let mut ranges = Vec::with_capacity(2);
        ranges.push((at.0, size));
        ranges.extend(rasterizer.device_memory.ranges().device_ranges_of(at, size));
        if rasterizer.try_unlend_invalidation(&ranges, CacheType::ALL, true, false) {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        for (address, size) in ranges {
            rasterizer.invalidate_region(address, size, CacheType::ALL);
        }
    }

    fn invalidate_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_unlend_invalidation(&[(addr, size)], which, true, false) {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.invalidate_region(addr, size, which);
    }

    fn prepare_region_write(&mut self, addr: DAddr, size: u64, which: CacheType) {
        // Only updates `GPUBack`'s `BufferCache` replaced-download tracking.
        lock(&self.inner).renderer.rasterizer.prepare_region_write(addr, size, which);
    }

    fn inner_invalidation(&mut self, sequences: &[(DAddr, usize)]) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_unlend_invalidate_cached_writes(sequences, false, true) {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.inner_invalidation(sequences);
    }

    fn invalidate_inline_data(&mut self, sequences: &[(DAddr, usize)]) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_unlend_invalidate_cached_writes(sequences, false, false) {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.invalidate_inline_data(sequences);
    }

    fn invalidate_constant_buffer_data(&mut self, sequences: &[(DAddr, usize)]) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_unlend_invalidate_cached_writes(sequences, true, true) {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.invalidate_constant_buffer_data(sequences);
    }

    fn on_cache_invalidation(&mut self, addr: DAddr, size: u64) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        let which = CacheType::TEXTURE_CACHE | CacheType::BUFFER_CACHE | CacheType::SHADER_CACHE;
        if rasterizer.try_unlend_invalidation(&[(addr, size)], which, false, false) {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.on_cache_invalidation(addr, size);
    }

    fn on_cache_invalidations(&mut self, ranges: &[(DAddr, u64)]) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        let which = CacheType::TEXTURE_CACHE | CacheType::BUFFER_CACHE | CacheType::SHADER_CACHE;
        if rasterizer.try_unlend_invalidation(ranges, which, true, true) {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.on_cache_invalidations(ranges);
    }

    fn try_cache_invalidation(&mut self, addr: DAddr, size: u64) -> bool {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        let which = CacheType::TEXTURE_CACHE | CacheType::BUFFER_CACHE | CacheType::SHADER_CACHE;
        if rasterizer.try_unlend_invalidation(&[(addr, size)], which, false, false) {
            return true;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.try_cache_invalidation(addr, size)
    }

    fn on_cpu_write(&mut self, addr: DAddr, size: u64) -> bool {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if let Some(handled) = rasterizer.try_unlend_on_cpu_write(addr, size) {
            return handled;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.on_cpu_write(addr, size)
    }

    fn invalidate_gpu_cache(&mut self) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_unlend_invalidate_gpu_cache() {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.invalidate_gpu_cache();
    }

    fn unmap_memory(&mut self, addr: DAddr, size: u64) {
        self.inner().renderer.rasterizer.unmap_memory(addr, size);
    }

    fn modify_gpu_memory(
        &mut self,
        as_id: usize,
        memory: front::MemoryManager<'_>,
        addr: GPUVAddr,
        size: u64,
    ) {
        let mut inner = self.inner();
        // An image that lies partly in the range is written back through the old mappings.
        inner.managers.follow(as_id as u32, memory);
        inner.renderer.rasterizer.modify_gpu_memory(as_id, addr, size);
    }

    fn mappings_changed(&mut self, as_id: usize, memory: front::MemoryManager<'_>) {
        lock(&self.inner).managers.follow(as_id as u32, memory);
    }

    fn flush_and_invalidate_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        self.inner().renderer.rasterizer.flush_and_invalidate_region(addr, size, which);
    }

    fn wait_for_idle(&mut self) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_post_wait_for_idle() {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.wait_for_idle();
        rasterizer.clear_query_sync_owed_if_empty();
    }

    fn fragment_barrier(&mut self) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_unlend_fragment_barrier() {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.fragment_barrier();
    }

    fn tiled_cache_barrier(&mut self) {}

    fn submit(&mut self) {
        self.flush_commands();
    }

    fn flush_commands(&mut self) {
        let mut inner = lock(&self.inner);
        let rasterizer = &mut inner.renderer.rasterizer;
        if rasterizer.try_unlend_flush_commands() {
            return;
        }
        rasterizer.drain_render_follower();
        rasterizer.note_cpu_writes();
        rasterizer.flush_commands();
    }

    /// `RendererVulkan::Composite` does this at the end of each picture. The front end does not call it.
    fn tick_frame(&mut self) {
        lock(&self.inner).renderer.rasterizer.tick_frame();
    }

    fn accelerate_conditional_rendering(&mut self, state: &mut dyn EngineState) -> bool {
        self.with_channel_unlent(state, |inner, channel, _| {
            if let Some(result) =
                inner.renderer.rasterizer.try_unlend_conditional_rendering(channel)
            {
                return result;
            }
            inner.renderer.rasterizer.drain_render_follower();
            inner.renderer.rasterizer.sync_bound_render_view(channel.maxwell3d);
            inner.renderer.rasterizer.note_cpu_writes();
            inner.renderer.rasterizer.accelerate_conditional_rendering(channel)
        })
    }

    fn accelerate_surface_copy(
        &mut self,
        state: &mut dyn EngineState,
        src: &Surface,
        dst: &Surface,
        copy_config: &Config,
    ) -> bool {
        self.with_channel_unlent(state, |inner, channel, _| {
            if let Some(done) =
                inner.renderer.rasterizer.try_unlend_surface_copy(channel, src, dst, copy_config)
            {
                return done;
            }
            inner.renderer.rasterizer.drain_render_follower();
            inner.renderer.rasterizer.note_cpu_writes();
            inner.renderer.rasterizer.accelerate_surface_copy(channel, src, dst, copy_config)
        })
    }

    fn accelerate_inline_to_memory(
        &mut self,
        state: &mut dyn EngineState,
        address: GPUVAddr,
        memory: &[u8],
    ) {
        self.with_channel_unlent(state, |inner, channel, _| {
            inner.renderer.rasterizer.accelerate_inline_to_memory_unlent(channel, address, memory);
        });
    }

    fn buffer_clear(
        &mut self,
        state: &mut dyn EngineState,
        src_address: GPUVAddr,
        amount: u64,
        value: u32,
    ) -> bool {
        self.with_channel_unlent(state, |inner, channel, _| {
            let rasterizer = &mut inner.renderer.rasterizer;
            if let Some(done) =
                rasterizer.try_unlend_buffer_clear(channel, src_address, amount, value)
            {
                return done;
            }
            rasterizer.drain_render_follower();
            rasterizer.note_cpu_writes();
            AccelerateDMA::buffer_clear(rasterizer, channel, src_address, amount, value)
        })
    }

    fn buffer_copy(
        &mut self,
        state: &mut dyn EngineState,
        src_address: GPUVAddr,
        dest_address: GPUVAddr,
        amount: u64,
    ) -> bool {
        self.with_channel_unlent(state, |inner, channel, _| {
            let rasterizer = &mut inner.renderer.rasterizer;
            if let Some(done) =
                rasterizer.try_unlend_buffer_copy(channel, src_address, dest_address, amount)
            {
                return done;
            }
            rasterizer.drain_render_follower();
            rasterizer.note_cpu_writes();
            AccelerateDMA::buffer_copy(rasterizer, channel, src_address, dest_address, amount)
        })
    }

    fn image_to_buffer(
        &mut self,
        state: &mut dyn EngineState,
        copy_info: &ImageCopy,
        src: &ImageOperand,
        dst: &BufferOperand,
    ) -> bool {
        self.with_channel(state, |inner, channel| {
            let rasterizer = &mut inner.renderer.rasterizer;
            AccelerateDMA::image_to_buffer(rasterizer, channel, copy_info, src, dst)
        })
    }

    fn buffer_to_image(
        &mut self,
        state: &mut dyn EngineState,
        copy_info: &ImageCopy,
        src: &BufferOperand,
        dst: &ImageOperand,
    ) -> bool {
        self.with_channel(state, |inner, channel| {
            let rasterizer = &mut inner.renderer.rasterizer;
            AccelerateDMA::buffer_to_image(rasterizer, channel, copy_info, src, dst)
        })
    }

    fn uses_maxwell_gob_layout(
        &mut self,
        state: &mut dyn EngineState,
        address: GPUVAddr,
        size: u64,
    ) -> bool {
        if !crate::texture_cache::texture_cache_::uses_hinted_maxwell_gob() {
            return false;
        }
        self.with_channel(state, |inner, channel| {
            let rasterizer = &mut inner.renderer.rasterizer;
            AccelerateDMA::uses_maxwell_gob_layout(rasterizer, channel, address, size as usize)
        })
    }

    fn mark_native_layout(&mut self, state: &mut dyn EngineState, address: GPUVAddr, size: u64) {
        if !crate::texture_cache::texture_cache_::uses_hinted_maxwell_gob() {
            return;
        }
        self.with_channel(state, |inner, channel| {
            let rasterizer = &mut inner.renderer.rasterizer;
            AccelerateDMA::mark_native_layout(rasterizer, channel, address, size as usize);
        });
    }

    fn has_draw_transform_feedback(&mut self) -> bool {
        lock(&self.inner).renderer.rasterizer.has_draw_transform_feedback()
    }

    fn load_disk_resources(&mut self, title_id: u64) {
        let mut callback = |_, _, _| {};
        self.inner().renderer.rasterizer.load_disk_resources(
            title_id,
            &AtomicBool::new(false),
            &mut callback,
        );
    }

    /// The front end never asks a rasterizer.
    fn latest(&mut self, _at: PAddr, _out: &mut [u8]) -> bool {
        false
    }

    /// The front end never asks a rasterizer: it asks for [`Renderer::must_flush_region`]. So this is all of memory.
    fn newer(&mut self) -> Vec<Range<u64>> {
        vec![0..self.guest.size()]
    }

    fn present(
        &mut self,
        layers: &[Layer],
        _fences: &[Fence],
        translate: &dyn Fn(&Layer) -> Option<PAddr>,
    ) {
        let mut inner = self.inner();
        let mut framebuffers = Vec::with_capacity(layers.len());
        for layer in layers {
            let Some(address) = translate(layer) else {
                inner.say("graphics card: a picture without memory is not shown");
                continue;
            };
            let [left, top, right, bottom] = layer.crop.map(u32::cast_signed);
            framebuffers.push(FramebufferConfig {
                address: address.0,
                offset: 0,
                width: layer.width,
                height: layer.height,
                stride: layer.stride,
                pixel_format: PixelFormat(layer.format),
                transform_flags: match layer.flip_y {
                    true => BufferTransformFlags::FlipV,
                    false => BufferTransformFlags::Unset,
                },
                crop_rect: Rectangle { left, top, right, bottom },
                blending: BlendMode::Opaque,
                native_tiling: true,
                color_space: ColorSpace::RGB709,
            });
        }
        let frame = inner.renderer.composite_for_present(&framebuffers);
        inner.pictures += 1;
        let mut flushed = false;
        #[cfg(unix)]
        let staged_dmabuf = if inner.side.is_dmabuf_active() {
            match inner.stage_dmabuf_into_mailbox() {
                Ok(did_flush) => {
                    flushed = did_flush;
                    true
                }
                Err(error) => {
                    inner.say(&format!("graphics card: dmabuf staging failed: {error}"));
                    inner.side.disable_dmabuf();
                    true
                }
            }
        } else {
            false
        };
        #[cfg(not(unix))]
        let staged_dmabuf = false;
        if !staged_dmabuf && inner.side.is_window_active() {
            match inner.stage_share_into_mailbox() {
                Ok(did_flush) => flushed = did_flush,
                Err(error) => inner.say(&format!("graphics card: share staging failed: {error}")),
            }
        }
        if !flushed {
            inner.renderer.flush_composite(frame);
        }
        inner.side.note_presented(inner.pictures);
        inner.renderer.rasterizer.tick_frame();
    }

    fn read_frame(&mut self) -> Option<Frame> {
        self.inner().read_frame()
    }
}
