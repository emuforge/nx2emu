//! What the front end asks of a renderer.
//!
//! The front end calls it in the order of the command lists, on one thread. Addresses are physical: the front end has
//! done the translation, except where the state or a shader holds graphics addresses. Those the renderer looks up with
//! [`EngineState::translate`]. The methods of a rasterizer, with a [`DAddr`], get device addresses
//! ([`crate::device_ranges`]), which are other ones only in sparse regions.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;
use std::time::Duration;

use nx2_types::{Fence, GpuVa, PAddr};

use crate::cache_types::CacheType;
use crate::engines::fermi_2d::{Config, Fermi2D, Surface};
use crate::engines::kepler_compute::KeplerCompute;
use crate::engines::maxwell_3d::Maxwell3D;
use crate::engines::maxwell_dma::{BufferOperand, ImageCopy, ImageOperand, MaxwellDMA};
use crate::log;
use crate::memory_manager::{CachedWrites, DAddr, GPUVAddr, MemoryManager};
use crate::native_qmd::Descriptor;
use crate::nx2::Semaphores;
use crate::port::Layer;
use crate::query_cache::types::{QueryPropertiesFlags, QueryType};

/// A programmable stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs, reason = "the names say it")]
pub enum ShaderStage {
    Vertex,
    TessellationControl,
    TessellationEvaluation,
    Geometry,
    Fragment,
    Task,
    Mesh,
    Compute,
}

/// Groups of registers that changed since the renderer last took them. One bit each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dirty(pub u64);

impl Dirty {
    /// Colour and depth targets.
    pub const TARGETS: Self = Self(1);
    /// Viewports, scissors and depth ranges.
    pub const VIEWPORTS: Self = Self(1 << 1);
    /// Blending and colour masks.
    pub const BLEND: Self = Self(1 << 2);
    /// Depth and stencil tests.
    pub const DEPTH_STENCIL: Self = Self(1 << 3);
    /// Culling, fill mode, bias, lines and points.
    pub const RASTERIZER: Self = Self(1 << 4);
    /// Vertex attributes and buffers, and the index buffer.
    pub const VERTEX_INPUT: Self = Self(1 << 5);
    /// Shader programs.
    pub const SHADERS: Self = Self(1 << 6);
    /// Constant buffer bindings.
    pub const CONSTANTS: Self = Self(1 << 7);
    /// Texture and sampler tables.
    pub const DESCRIPTORS: Self = Self(1 << 8);
    /// Samples and their places.
    pub const MULTISAMPLE: Self = Self(1 << 9);
    /// All of them.
    pub const ALL: Self = Self((1 << 10) - 1);

    /// Whether any group of `other` is in this.
    #[must_use]
    pub const fn any(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}

impl std::ops::BitOr for Dirty {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// An address space, and how often its mappings changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Mappings {
    /// The number of the address space. Channels can have different ones.
    pub space: u32,
    /// Goes up with each change.
    pub changes: u64,
}

/// An engine's registers at the time of a call.
pub trait EngineState {
    /// All registers of the class, by method number divided by 4. The meaning is in NVIDIA's class headers.
    fn registers(&self) -> &[u32];
    /// What changed since [`EngineState::take_dirty`] was called.
    fn dirty(&self) -> Dirty;
    /// The same, and nothing counts as changed any more.
    fn take_dirty(&mut self) -> Dirty;
    /// A constant buffer that is bound to a stage: its address and size.
    fn constant_buffer(&self, stage: ShaderStage, slot: u32) -> Option<(GpuVa, u32)>;
    /// Where a graphics address is in memory, and how many bytes go on from there without a break. `None` when it is not
    /// mapped, or is sparse.
    fn translate(&self, at: GpuVa) -> Option<(PAddr, u64)>;
    /// How many bytes from `at` on have no memory, so that a hole takes one step. 0 when there is some at `at`.
    fn gap(&self, at: GpuVa) -> u64 {
        if self.translate(at).is_some() { 0 } else { nx2_types::PAGE_SIZE - at.page_offset() }
    }
    /// The kind of the page that `at` is in.
    fn page_kind(&self, at: GpuVa) -> u8;
    /// The words of root table `table` (0 to 7), or `None` when a list never loaded one. Which stages and groups of constant
    /// buffers see a table is in the registers `SET_ROOT_TABLE_VISIBILITY`.
    fn root_table(&self, table: usize) -> Option<&[u32; 64]> {
        let _ = table;
        None
    }
    /// Which mappings hold now. While this is the same, what [`EngineState::translate`] gave is still true.
    fn mappings(&self) -> Mappings;
    /// The engines of the channel that the call is for, and its memory: `VideoCommon::ChannelInfo` (upstream reference). A renderer for
    /// which [`Renderer::is_rasterizer`] is true gets them with every state, and others do not.
    fn channel(&mut self) -> Option<ChannelEngines<'_>> {
        log::missing("the engines of a channel (EngineState::channel)");
        None
    }
    /// The 3D engine of [`EngineState::channel`].
    fn maxwell_3d(&self) -> Option<&Maxwell3D> {
        log::missing("the 3D engine of a channel (EngineState::maxwell_3d)");
        None
    }
    /// The compute engine of [`EngineState::channel`].
    fn kepler_compute(&self) -> Option<&KeplerCompute> {
        log::missing("the compute engine of a channel (EngineState::kepler_compute)");
        None
    }
    /// The 2D engine of the same channel.
    fn fermi_2d(&self) -> Option<&Fermi2D> {
        log::missing("the 2D engine of a channel (EngineState::fermi_2d)");
        None
    }
    /// The copy engine of the same channel.
    fn maxwell_dma(&self) -> Option<&MaxwellDMA> {
        log::missing("the copy engine of a channel (EngineState::maxwell_dma)");
        None
    }
    /// The address space of the same channel, over memory.
    fn memory_manager(&self) -> Option<MemoryManager<'_>> {
        log::missing("the address space (EngineState::memory_manager)");
        None
    }
    /// `MemoryManager::FlushCaching`: adds the writes of the lists that the caches were not told of yet to `writes`. The
    /// renderer gives them to its `inner_invalidation`, `invalidate_inline_data` and `invalidate_constant_buffer_data`, in this
    /// order, where the reference calls `FlushCaching`.
    fn flush_caching(&mut self, writes: &mut CachedWrites) {
        let _ = writes;
    }
}

/// `VideoCommon::ChannelInfo`: what a renderer after the reference keeps of the channel that is bound.
pub struct ChannelEngines<'a> {
    /// The 3D engine.
    pub maxwell_3d: &'a mut Maxwell3D,
    /// The compute engine.
    pub kepler_compute: &'a mut KeplerCompute,
    /// The address space. It has no registers.
    pub gpu_memory: &'a mut dyn EngineState,
}

/// A report as `RasterizerInterface::Query` gets it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuQuery {
    /// Where it is written.
    pub gpu_addr: GPUVAddr,
    /// What is written.
    pub query_type: QueryType,
    /// How it is written.
    pub flags: QueryPropertiesFlags,
    /// The payload.
    pub payload: u32,
    /// The register's subreport.
    pub subreport: u32,
}

/// `RasterizerInterface::GpuWrittenList`: where the words of a command list are that the card wrote.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuWrittenList {
    /// Not known: the page has to be flushed.
    #[default]
    Unknown,
    /// They were filled in from a copy.
    Copied,
    /// Guest memory has them.
    Synced,
    /// Draws write the page: ask again behind the last wait.
    NeedsSync,
    /// The copy is not done yet.
    Pending,
}

/// `RasterizerDownloadArea`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RasterizerDownloadArea {
    /// The first address.
    pub start_address: DAddr,
    /// The address behind the last.
    pub end_address: DAddr,
    /// It is flushed before it is asked for.
    pub preemtive: bool,
}

/// A function for when the work before it is done.
pub type FenceFunction = Box<dyn FnOnce() + Send>;

/// The size of an index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs, reason = "the names say it")]
pub enum IndexFormat {
    U8,
    U16,
    U32,
}

/// What a draw takes its vertices from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawKind {
    /// Vertices one after another.
    Array {
        /// The first one.
        first: u32,
        /// How many.
        count: u32,
    },
    /// Through the index buffer that the registers name.
    Indexed {
        /// The first index.
        first: u32,
        /// How many.
        count: u32,
        /// Added to each index.
        base_vertex: i32,
        /// Their size.
        format: IndexFormat,
    },
    /// Task or mesh workgroups.
    Mesh {
        /// The first task.
        first: u32,
        /// How many.
        count: u32,
    },
    /// Indices that came in the command list itself.
    Inline {
        /// Their size.
        format: IndexFormat,
        /// How many.
        count: u32,
    },
}

/// A draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Draw<'a> {
    /// Its vertices.
    pub kind: DrawKind,
    /// The kind of primitive, as the register has it.
    pub topology: u32,
    /// The first instance.
    pub first_instance: u32,
    /// How many instances.
    pub instances: u32,
    /// The indices of [`DrawKind::Inline`].
    pub inline_indices: &'a [u8],
}

/// A clear of the bound targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clear {
    /// The register: which aspects, colour channels, target and layer.
    pub flags: u32,
    /// How many layers.
    pub layers: u32,
}

/// A compute launch: the 64 words of its QMD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dispatch<'a> {
    /// The words, with the grid of an indirect launch already filled in.
    pub qmd: &'a [u32],
}

/// A copy of the 2D engine or the copy engine, whose registers have the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Copy2d {
    /// The 2D engine's.
    Blit,
    /// The copy engine's.
    Copy,
}

/// What a query counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueryKind {
    /// The payload itself, once all work before it is done.
    Payload,
    /// Samples that passed the depth test.
    SamplesPassed,
    /// Primitives, by the number of the register's report.
    Primitives(u32),
    /// The time.
    Timestamp,
}

impl QueryKind {
    /// What a report (upstream reference)'s numbers counts, as far as it does.
    pub(crate) const fn of(query_type: QueryType) -> Option<Self> {
        Some(match query_type {
            QueryType::Payload => return None,
            QueryType::ZPassPixelCount | QueryType::ZPassPixelCount64 | QueryType(0x17) => {
                Self::SamplesPassed
            }
            QueryType(0x14) => Self::Timestamp,
            QueryType(other) => Self::Primitives(other),
        })
    }
}

/// A value to write to memory when the work before it is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Query {
    /// What is written.
    pub kind: QueryKind,
    /// Where.
    pub address: PAddr,
    /// The payload of [`QueryKind::Payload`].
    pub payload: u64,
    /// Whether a time follows, 8 bytes behind (a report of 16 bytes).
    pub timestamp: bool,
    /// The payload's size: 4 or 8 bytes.
    pub size: u8,
}

/// A picture that was put together, to look at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Red, green, blue and alpha, a byte each, from the top left.
    pub rgba: Vec<u8>,
}

/// What the command lists write to memory between now and a draw that comes later, as far as it is known.
#[derive(Default)]
pub struct Later {
    words: BTreeMap<u64, u32>,
}

impl Later {
    /// Notes a write. Only whole words count, as this is for guesses.
    pub fn write(&mut self, at: PAddr, data: &[u8]) {
        if at.0.is_multiple_of(4) {
            let words = data.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word));
            self.words.extend((at.0..).step_by(4).zip(words));
        }
    }

    /// Puts what is written over the bytes that memory has from `at` on.
    pub fn over(&self, at: PAddr, out: &mut [u8]) {
        let end = at.0 + out.len() as u64;
        for (&place, word) in self.words.range(at.0..end) {
            if let Some(to) =
                out.get_mut((place - at.0) as usize..).and_then(|out| out.get_mut(..4))
            {
                to.copy_from_slice(&word.to_le_bytes());
            }
        }
    }
}

#[cfg(test)]
#[test]
fn what_is_written_later_goes_over_the_bytes_of_now() {
    let mut later = Later::default();
    later.write(PAddr(8), &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    later.write(PAddr(12), &[10, 11, 12, 13]);
    later.write(PAddr(17), &[20; 4]);
    let mut bytes = [0; 14];
    later.over(PAddr(4), &mut bytes);
    assert_eq!(bytes, [0, 0, 0, 0, 1, 2, 3, 4, 10, 11, 12, 13, 0, 0]);
}

/// Work that probably comes later.
#[expect(missing_docs, reason = "the names say it")]
pub enum Upcoming<'a> {
    Draw(&'a Draw<'a>),
    Launch(&'a Dispatch<'a>),
}

/// What the front of the split graphics thread asks of a rasterizer's caches while the back draws. An answer has all that was
/// drawn before the front knew of it. Pages only ever get into these sets, so `false` is certain, and `true` is not.
pub trait View: Send + Sync {
    /// [`Renderer::may_be_gpu_written`].
    fn may_be_gpu_written(&self, addr: DAddr, size: u64) -> bool;
    /// The same for a command list that is read there. Not for pages whose lists the game writes itself again since the card
    /// did.
    fn may_be_newer_for_lists(&self, addr: DAddr, size: u64) -> bool {
        self.may_be_gpu_written(addr, size)
    }
    /// Goes up with each write to a page that [`Renderer::gpu_written_command_list_page`] gave.
    fn list_page_writes(&self, page: DAddr) -> u64 {
        let _ = page;
        0
    }
    /// Attempts to read a completed GPU-written command list slice directly on the front thread
    /// without suspending the channel or round-tripping through the split back (`Nx2ReadListCopy`).
    /// Returns `None` when the renderer does not support front-thread reads.
    fn try_read_gpu_written_command_list(
        &self,
        addr: DAddr,
        out: &mut [u8],
        past_sync: bool,
        pending_tick: Option<&mut u64>,
    ) -> Option<GpuWrittenList> {
        let _ = (addr, out, past_sync, pending_tick);
        None
    }
    /// Marks a GPU-written device page as carrying command lists (`Nx2MarkCommandListPage`,
    /// The upstream reference `dma_pusher.cpp:1496`) directly on the front thread.
    fn mark_command_list_page(&self, addr: DAddr) {
        let _ = addr;
    }
    /// Queries a host GPU timeline tick directly on the front thread (`IsGpuTickDone`, the upstream reference
    /// `vk_rasterizer.cpp:4636-4646`). Returns `Some((is_free, is_submitted))`, or `None` if
    /// unsupported. When `!is_submitted`, the front asks `GPURender` to flush deferred work via
    /// [`Self::request_render_flush`] (falling back to `ring.request_flush()`).
    fn gpu_tick_status(&self, tick: u64) -> Option<(bool, bool)> {
        let _ = tick;
        None
    }
    /// Directly asks `GPURender` to flush deferred Vulkan work (`GpuSplit::RequestIdleHook` with
    /// `render_flush_active`, the upstream reference `gpu_split.h:979-985`), waking `GPURender` without hopping
    /// through `GPUBack`. Returns `true` if `GPURender` is active and accepted the request, or
    /// `false` to fall back to waking `GPUBack`.
    fn request_render_flush(&self) -> bool {
        false
    }
    /// Whether any host GPU fence operations (excluding mere deferred command flushes) are still
    /// unlanded. Returning `Some(false)` lets the split back advance `fenced_landed` even while a
    /// deferred command flush is pending.
    fn has_unlanded_fences(&self) -> Option<bool> {
        None
    }
    /// `Nx2AcquireListSlot`: a place on the card for the words of a list, held for the caller. `None` as well when the renderer cannot launch from one.
    fn acquire_list_slot(&self) -> Option<u32> {
        None
    }
    /// [`Renderer::nx2_release_list_slot`] for one that the renderer was not told of.
    fn release_list_slot(&self, slot: u32) {
        let _ = slot;
    }
    /// `PlaceNativeQmdWrites`: the ranges of memory that a compute launch in address space number `space` can write, and how
    /// many bytes each has. `read` reads memory as the launch will find it, or is `false`. `None` when it is not known.
    fn launch_writes(
        &self,
        memory: MemoryManager<'_>,
        space: u32,
        qmd: &Descriptor,
        read: &dyn Fn(GPUVAddr, &mut [u8]) -> bool,
    ) -> Option<Vec<(DAddr, u64)>> {
        let _ = (memory, space, qmd, read);
        None
    }
    /// Whether an image can be there.
    fn may_hold_images(&self, addr: DAddr, size: u64) -> bool;
    /// Whether a report that is not written yet can reach into the range.
    fn may_hold_reports(&self, addr: DAddr, size: u64) -> bool;
}

/// Draws. Called on one thread only: the front end's, or the back of its split.
pub trait Renderer: Send {
    /// Draws with the 3D engine's state.
    fn draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>);
    /// The same, but it can come back without having drawn, with `false`: when it had to wait for something that others
    /// could be prepared beside, see [`Renderer::prepare`]. The draw comes again with [`Renderer::draw`] then, at best
    /// after [`Renderer::wait`].
    fn try_draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>) -> bool {
        self.draw(state, draw);
        true
    }
    /// Waits for what the last [`Renderer::try_draw`] lacked, for `time` at most. Whether it is there.
    fn wait(&mut self, time: Duration) -> bool {
        let _ = time;
        true
    }
    /// Something that probably comes later. A renderer can begin with what takes long. It waits for nothing here, and what
    /// it draws does not depend on this.
    fn prepare(&mut self, state: &dyn EngineState, what: Upcoming<'_>, later: &Later) {
        let _ = (state, what, later);
    }
    /// Clears with the 3D engine's state.
    fn clear(&mut self, state: &mut dyn EngineState, clear: &Clear);
    /// Launches compute work with the compute engine's state.
    fn dispatch(&mut self, state: &mut dyn EngineState, dispatch: &Dispatch<'_>);
    /// Does a copy with the registers of the 2D or the copy engine. When it returns `false`, the front end does it in
    /// guest memory: after a [`Renderer::flush`] of the source and of the destination, as values that are still to be
    /// written there would land on top of it, and before an [`Renderer::invalidate`] of the destination.
    fn copy(&mut self, state: &mut dyn EngineState, copy: Copy2d) -> bool;
    /// The command list writes `data` to memory, in order with the draws. The renderer writes it to guest memory too.
    fn inline_write(&mut self, at: PAddr, data: &[u8]);
    /// Writes a value to memory once all work before it is done.
    fn query(&mut self, query: &Query);
    /// A counter starts at zero again, in order with the draws: a later [`Renderer::query`] of this kind counts from here. A
    /// renderer without counters can leave it out.
    fn reset_counter(&mut self, counter: QueryKind) {
        let _ = counter;
    }
    /// Calls `done` on any thread once all work before it is done and its queries are in memory.
    fn fence(&mut self, done: Box<dyn FnOnce() + Send>);
    /// All work before it is done before any after it starts, and what it wrote is seen.
    fn wait_for_idle(&mut self);
    /// Hands what was recorded to the card now.
    fn submit(&mut self);
    /// Guest memory of the range has what the card wrote, when it returns: results of queries, too. The front end calls it
    /// before a macro reads memory.
    fn flush(&mut self, at: PAddr, size: u64);
    /// Gives the bytes from `at` on as the next commands would see them, without waiting for the card, and lets those come
    /// after all work so far. `false` when only waiting can tell.
    fn latest(&mut self, at: PAddr, out: &mut [u8]) -> bool;
    /// The physical addresses where guest memory does not have what the work so far wrote or will write, in order and apart
    /// from each other. Everywhere else memory can be read as it is.
    fn newer(&mut self) -> Vec<Range<u64>>;
    /// Guest memory of the range was written, not by the processor: copies of it are out of date.
    fn invalidate(&mut self, at: PAddr, size: u64);
    /// Shows a picture. `fences` are reached. `translate` looks up the layers' addresses.
    fn present(
        &mut self,
        layers: &[Layer],
        fences: &[Fence],
        translate: &dyn Fn(&Layer) -> Option<PAddr>,
    );
    /// The last picture shown, read back. For developer programs.
    fn read_frame(&mut self) -> Option<Frame>;

    // From here on: `RasterizerInterface` (upstream reference) (video_core/rasterizer_interface.h), for a renderer that is written after
    // its `RasterizerVulkan`. Addresses are of the console's memory unless they are called graphics addresses.

    /// It is written after the reference rasterizer. The front end calls it on its own thread then, reads and writes guest memory
    /// itself where the reference does, and tells it of that with the methods below. It never calls [`Renderer::try_draw`],
    /// [`Renderer::prepare`], [`Renderer::copy`], [`Renderer::inline_write`], [`Renderer::query`], [`Renderer::latest`] or
    /// [`Renderer::newer`] of one.
    fn is_rasterizer(&self) -> bool {
        false
    }
    /// For a rasterizer that can be on a thread of its own, with the front end split in two.
    fn view(&self) -> Option<Arc<dyn View>> {
        None
    }
    /// The semaphores that releases are mirrored to, and the channels that wait. The query cache of a rasterizer writes with
    /// them (query_cache.h:429-449, 518-538).
    fn set_semaphores(&mut self, semaphores: Arc<Semaphores>) {
        let _ = semaphores;
        self.expects_no_rasterizer("the semaphores of a query cache (set_semaphores)");
    }
    /// `InitializeChannel`.
    fn initialize_channel(&mut self, id: i32, state: &mut dyn EngineState) {
        let _ = (id, state);
        self.expects_no_rasterizer("InitializeChannel");
    }
    /// `BindChannel`: calls after this are for another channel.
    fn bind_channel(&mut self, id: i32, state: &mut dyn EngineState) {
        let _ = (id, state);
        self.expects_no_rasterizer("BindChannel");
    }
    /// `ReleaseChannel`.
    fn release_channel(&mut self, id: i32) {
        let _ = id;
        self.expects_no_rasterizer("ReleaseChannel");
    }
    /// `DrawIndirect`. The front end never calls it: only macros of the first Switch lead there.
    fn draw_indirect(&mut self, state: &mut dyn EngineState) {
        let _ = state;
        log::missing("DrawIndirect");
    }
    /// `DrawTexture`: what is drawn is in the draw manager.
    fn draw_texture(&mut self, state: &mut dyn EngineState) {
        let _ = state;
        log::missing("DrawTexture");
    }
    /// `DispatchCompute`. `false` when the launch cannot be run.
    fn dispatch_compute(&mut self, state: &mut dyn EngineState, dispatch: &Dispatch<'_>) -> bool {
        self.dispatch(state, dispatch);
        true
    }
    /// `ResetCounter`.
    fn reset_counter_type(&mut self, state: &mut dyn EngineState, query_type: QueryType) {
        let _ = state;
        if let Some(counter) = QueryKind::of(query_type) {
            self.reset_counter(counter);
        }
    }
    /// `Query`: records a report and caches it.
    fn query_report(&mut self, state: &mut dyn EngineState, query: &GpuQuery) {
        let _ = (state, query);
        log::missing("Query");
    }
    /// `BindGraphicsUniformBuffer`.
    fn bind_graphics_uniform_buffer(
        &mut self,
        state: &mut dyn EngineState,
        stage: usize,
        index: u32,
        gpu_addr: GPUVAddr,
        size: u32,
    ) {
        let _ = (state, stage, index, gpu_addr, size);
        self.expects_no_rasterizer("BindGraphicsUniformBuffer");
    }
    /// `DisableGraphicsUniformBuffer`.
    fn disable_graphics_uniform_buffer(
        &mut self,
        state: &mut dyn EngineState,
        stage: usize,
        index: u32,
    ) {
        let _ = (state, stage, index);
        self.expects_no_rasterizer("DisableGraphicsUniformBuffer");
    }
    /// Says that a method is missing when the renderer is one that needs it. For the default bodies here.
    fn expects_no_rasterizer(&self, what: &str) {
        if self.is_rasterizer() {
            log::missing(what);
        }
    }
    /// `SignalFence`: a semaphore of the card as a fence.
    fn signal_fence(&mut self, func: FenceFunction) {
        self.fence(func);
    }
    /// `SyncOperation`: something to be done after a certain amount of flushes.
    fn sync_operation(&mut self, func: FenceFunction) {
        self.fence(func);
    }
    /// `SignalSyncPoint`. `func` counts the syncpoint up, as `IncrementGuest` and `IncrementHost` do.
    fn signal_sync_point(&mut self, func: FenceFunction) {
        self.fence(func);
    }
    /// `SignalReference`.
    fn signal_reference(&mut self) {
        self.expects_no_rasterizer("SignalReference");
    }
    /// `ReleaseFences`.
    fn release_fences(&mut self, force: bool) {
        let _ = force;
        self.expects_no_rasterizer("ReleaseFences");
        self.submit();
    }
    /// Whether fences wait to be released (`FenceManager::fences`). While this is true the front end calls
    /// [`Renderer::release_fences`] now and then without being asked for anything, as nobody else would find out that the
    /// card is done. One that cannot tell says `true`, which costs a call every 150 us.
    fn has_pending_fences(&self) -> bool {
        self.is_rasterizer()
    }
    /// `KickPendingFences`.
    fn kick_pending_fences(&mut self) {
        self.release_fences(false);
    }
    /// Tells the renderer whether the split GPU back thread owns command submission so it may batch
    /// fence and list-copy submissions across a short window.
    fn set_split_active(&mut self, active: bool) {
        let _ = active;
    }
    /// Submits any Vulkan work whose submission was deferred while batching on the split back thread.
    fn flush_deferred(&mut self) {}
    /// Drains `GPURender` before an inline GPU write overwrites guest RAM that an in-flight
    /// zero-copy deferred UBO or indirect handle read references, and marks `[addr, addr + size)`
    /// as engine-written so future draws snapshot it via `RenderInlineRing`.
    fn flush_deferred_direct_reads(&mut self, _addr: DAddr, _size: u64) {}
    /// Submits deferred Vulkan work only if the batching window has elapsed.
    fn flush_deferred_if_due(&mut self) {
        self.flush_deferred();
    }
    /// Marks the start of a contiguous batch of commands from the back thread (allows holding
    /// internal renderer locks across the batch).
    fn begin_batch(&mut self) {}
    /// Marks the end of a contiguous batch started by [`Self::begin_batch`].
    fn end_batch(&mut self) {}
    /// `FlushQueryResults`: reports of the range are written to guest memory.
    fn flush_query_results(&mut self, addr: DAddr, size: u64) {
        self.flush_region(addr, size, CacheType::QUERY_CACHE);
    }
    /// `FlushAll`.
    fn flush_all(&mut self) {
        log::missing("FlushAll");
    }
    /// `FlushRegion`: what the caches have of the range is written to guest memory.
    fn flush_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        let _ = which;
        self.flush(PAddr(addr), size);
    }
    /// `FlushRegionForRead`: for a read of the processor.
    fn flush_region_for_read(&mut self, addr: DAddr, size: u64) {
        self.flush_region(addr, size, CacheType::ALL);
    }
    /// `FinishRead`: what [`Renderer::flush_region_for_read`] began.
    fn finish_read(&mut self, addr: DAddr, size: u64) {
        let _ = (addr, size);
    }
    /// `g_read_downloads != 0`: whether [`Renderer::finish_read`] may have something to finish anywhere. One that cannot tell
    /// says `true`.
    fn has_read_downloads(&self) -> bool {
        true
    }
    /// Optional lock-free counter backing [`Renderer::has_read_downloads`] so [`crate::queued::Queue`]
    /// can short-circuit `read_downloads_may_cover` without virtual dispatch when zero.
    fn read_downloads_counter(&self) -> Option<&'static AtomicU32> {
        None
    }
    /// `ReadDownloadsMayCover`: the same for a range.
    fn read_downloads_may_cover(&self, addr: DAddr, size: u64) -> bool {
        let _ = (addr, size);
        true
    }
    /// `IsRangeCached`: whether the guest's writes to every page of the range reach the renderer. One that cannot tell says
    /// `false`.
    fn is_range_cached(&self, addr: DAddr, size: usize) -> bool {
        let _ = (addr, size);
        false
    }
    /// `NoteReportPending`.
    fn note_report_pending(&mut self, addr: DAddr, size: u64) -> bool {
        let _ = (addr, size);
        false
    }
    /// `FinishReport`.
    fn finish_report(&mut self, addr: DAddr, size: u64) {
        let _ = (addr, size);
    }
    /// `Nx2MayBeGpuWritten`: `false` only when no page of the range was ever written by the card. The table is with the buffer
    /// cache, and one that cannot tell says `true`.
    fn may_be_gpu_written(&mut self, addr: DAddr, size: u64) -> bool {
        let _ = (addr, size);
        self.expects_no_rasterizer("Nx2MayBeGpuWritten");
        true
    }
    /// Direct handle to the global 4 KiB GPU-written page bitmap and its monotonic generation
    /// counter, allowing hot paths to inline `may_be_gpu_written` without dynamic dispatch.
    fn gpu_written_pages_bitmap(
        &self,
    ) -> Option<(&'static [std::sync::atomic::AtomicU64], &'static std::sync::atomic::AtomicU64)>
    {
        None
    }
    /// Direct handle to the per-page cached-object refcount table (`DeviceMemoryManager::cached_pages`)
    /// and its uncached-transition generation counter, allowing hot paths to memoize `is_range_cached`
    /// without dynamic dispatch or touching the 16 MiB page table on every CB write.
    fn cached_pages_table(
        &self,
    ) -> Option<(
        std::sync::Arc<[std::sync::atomic::AtomicU8]>,
        std::sync::Arc<std::sync::atomic::AtomicU64>,
    )> {
        None
    }
    /// `ReadGpuWrittenCommandList`: a part of a command list, at most to the end of its page, when the card may have written
    /// there. From the first time on the renderer copies the page behind each work that writes it.
    fn read_gpu_written_command_list(
        &mut self,
        addr: DAddr,
        out: &mut [u8],
        past_sync: bool,
        pending_tick: Option<&mut u64>,
    ) -> GpuWrittenList {
        let _ = (addr, out, past_sync, pending_tick);
        GpuWrittenList::Unknown
    }
    /// The bytes of a page that the card wrote lists into, as [`Self::read_gpu_written_command_list`] reads them, and where in it
    /// they begin. `None` while they are not there.
    fn gpu_written_command_list_page(&mut self, page: DAddr) -> Option<(u32, Vec<u8>)> {
        let _ = page;
        None
    }
    /// `IsGpuTickDone`.
    fn is_gpu_tick_done(&mut self, tick: u64) -> bool {
        let _ = tick;
        true
    }
    /// `NoteGpuWrittenCommandListSynced`.
    fn note_gpu_written_command_list_synced(&mut self, page: DAddr) {
        let _ = page;
    }
    /// `FlushGpuWrittenCommandListPages`.
    fn flush_gpu_written_command_list_pages(&mut self, pages: &[DAddr]) {
        for &page in pages {
            self.flush_region(page, 0x1000, CacheType::BUFFER_CACHE);
        }
    }
    /// `Nx2ReleaseListSlot`.
    fn nx2_release_list_slot(&mut self, slot: u32) {
        let _ = slot;
    }
    /// `Nx2SnapshotListWords`.
    fn nx2_snapshot_list_words(
        &mut self,
        state: &mut dyn EngineState,
        device_addr: DAddr,
        count: u32,
        slot: u32,
    ) {
        let _ = (state, device_addr, count, slot);
        log::missing("Nx2SnapshotListWords");
    }
    /// `Nx2NoteOwedListWord`.
    fn nx2_note_owed_list_word(&mut self, device_addr: DAddr, value: u32) {
        let _ = (device_addr, value);
    }
    /// `Nx2NoteInlineQmdGrid`.
    fn nx2_note_inline_qmd_grid(&mut self, device_addr: DAddr, x: u32, y: u32, z: u32) {
        let _ = (device_addr, x, y, z);
    }
    /// `Nx2ReadListSlots`.
    fn nx2_read_list_slots(&mut self, slots: &[u32], words: &mut [u32]) {
        let _ = (slots, words);
        log::missing("Nx2ReadListSlots");
    }
    /// `MustFlushRegion`: whether guest memory of the range lacks what the card wrote.
    fn must_flush_region(&mut self, addr: DAddr, size: u64, which: CacheType) -> bool {
        let _ = which;
        self.expects_no_rasterizer("MustFlushRegion");
        self.newer().iter().any(|range| range.start < addr + size && addr < range.end)
    }
    /// `GetFlushArea`.
    fn get_flush_area(&mut self, addr: DAddr, size: u64) -> RasterizerDownloadArea {
        let (start_address, end_address) = (addr & !0xfff, (addr + size).next_multiple_of(0x1000));
        RasterizerDownloadArea { start_address, end_address, preemtive: true }
    }
    /// `HasPendingQueries`.
    fn has_pending_queries(&mut self, addr: DAddr, size: u64) -> bool {
        let _ = (addr, size);
        false
    }
    /// `HoldsQueries`.
    fn holds_queries(&mut self, addr: DAddr, size: u64) -> bool {
        let _ = (addr, size);
        true
    }
    /// `MayHoldImagesOrReports`.
    fn may_hold_images_or_reports(&mut self, addr: DAddr, size: u64) -> bool {
        let _ = (addr, size);
        true
    }
    /// `InvalidateRegion`: guest memory of the range was written, and copies of it are out of date.
    fn invalidate_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        let _ = which;
        self.invalidate(PAddr(addr), size);
    }
    /// `PrepareRegionWrite`: before guest memory of the range is overwritten.
    fn prepare_region_write(&mut self, addr: DAddr, size: u64, which: CacheType) {
        let _ = (addr, size, which);
    }
    /// `InnerInvalidation`.
    fn inner_invalidation(&mut self, sequences: &[(DAddr, usize)]) {
        for &(addr, size) in sequences {
            self.invalidate_region(addr, size as u64, CacheType::ALL);
        }
    }
    /// `InvalidateInlineData`.
    fn invalidate_inline_data(&mut self, sequences: &[(DAddr, usize)]) {
        for &(addr, size) in sequences {
            self.invalidate_region(addr, size as u64, CacheType::ALL);
        }
    }
    /// `InvalidateConstantBufferData`.
    fn invalidate_constant_buffer_data(&mut self, sequences: &[(DAddr, usize)]) {
        self.inner_invalidation(sequences);
    }
    /// `OnCacheInvalidation`: the processor wrote the range.
    fn on_cache_invalidation(&mut self, addr: DAddr, size: u64) {
        let _ = (addr, size);
        log::missing("OnCacheInvalidation");
    }
    /// `OnCacheInvalidations`.
    fn on_cache_invalidations(&mut self, ranges: &[(DAddr, u64)]) {
        for &(addr, size) in ranges {
            self.on_cache_invalidation(addr, size);
        }
    }
    /// `TryCacheInvalidation`.
    fn try_cache_invalidation(&mut self, addr: DAddr, size: u64) -> bool {
        if self.must_flush_region(addr, size, CacheType::BUFFER_CACHE) {
            return false;
        }
        self.on_cache_invalidation(addr, size);
        true
    }
    /// `OnCPUWrite`.
    fn on_cpu_write(&mut self, addr: DAddr, size: u64) -> bool {
        let _ = (addr, size);
        log::missing("OnCPUWrite");
        false
    }
    /// `InvalidateGPUCache`: what the processor wrote is taken over.
    fn invalidate_gpu_cache(&mut self) {
        log::missing("InvalidateGPUCache");
    }
    /// `UnmapMemory`: a range of memory that is not mapped any more.
    fn unmap_memory(&mut self, addr: DAddr, size: u64) {
        let _ = (addr, size);
        self.expects_no_rasterizer("UnmapMemory");
    }
    /// `ModifyGPUMemory`: a range of graphics addresses of the address space `as_id` leads somewhere else after this.
    /// `memory` still has the old mappings, as in C++: an image that lies partly in the range is written back through them.
    fn modify_gpu_memory(
        &mut self,
        as_id: usize,
        memory: MemoryManager<'_>,
        addr: GPUVAddr,
        size: u64,
    ) {
        let _ = (as_id, memory, addr, size);
        self.expects_no_rasterizer("ModifyGPUMemory");
    }
    /// The address space `as_id` has the mappings of `memory` now. C++ has no such call, as its caches share one page table
    /// with the front end. It is for a renderer that keeps mappings of its own, also of spaces that no bound channel has.
    /// It comes after each change, and before `unmap_memory` of the same change.
    fn mappings_changed(&mut self, as_id: usize, memory: MemoryManager<'_>) {
        let _ = (as_id, memory);
        self.expects_no_rasterizer("mappings_changed");
    }
    /// `FlushAndInvalidateRegion`.
    fn flush_and_invalidate_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        self.flush_region(addr, size, which);
        self.invalidate_region(addr, size, which);
    }
    /// `FragmentBarrier`.
    fn fragment_barrier(&mut self) {
        self.wait_for_idle();
    }
    /// `TiledCacheBarrier`.
    fn tiled_cache_barrier(&mut self) {
        self.wait_for_idle();
    }
    /// `FlushCommands`: all that was recorded goes to the card.
    fn flush_commands(&mut self) {
        self.submit();
    }
    /// `TickFrame`.
    fn tick_frame(&mut self) {
        log::missing("TickFrame");
    }
    /// `AccelerateConditionalRendering`: whether the renderer decides itself what the condition switches off.
    fn accelerate_conditional_rendering(&mut self, state: &mut dyn EngineState) -> bool {
        let _ = state;
        self.expects_no_rasterizer("AccelerateConditionalRendering");
        false
    }
    /// `AccelerateSurfaceCopy`: whether it did the copy of the 2D engine.
    fn accelerate_surface_copy(
        &mut self,
        state: &mut dyn EngineState,
        src: &Surface,
        dst: &Surface,
        copy_config: &Config,
    ) -> bool {
        let _ = (src, dst, copy_config);
        self.copy(state, Copy2d::Blit)
    }
    /// `AccelerateInlineToMemory`: data of a list goes to a graphics address, in order.
    fn accelerate_inline_to_memory(
        &mut self,
        state: &mut dyn EngineState,
        address: GPUVAddr,
        memory: &[u8],
    ) {
        let _ = (state, address, memory);
        log::missing("AccelerateInlineToMemory");
    }
    /// `AccelerateDMA().BufferClear`.
    fn buffer_clear(
        &mut self,
        state: &mut dyn EngineState,
        src_address: GPUVAddr,
        amount: u64,
        value: u32,
    ) -> bool {
        let _ = (state, src_address, amount, value);
        self.expects_no_rasterizer("AccelerateDMA::BufferClear");
        false
    }
    /// `AccelerateDMA().BufferCopy`.
    fn buffer_copy(
        &mut self,
        state: &mut dyn EngineState,
        src_address: GPUVAddr,
        dest_address: GPUVAddr,
        amount: u64,
    ) -> bool {
        let _ = (state, src_address, dest_address, amount);
        self.expects_no_rasterizer("AccelerateDMA::BufferCopy");
        false
    }
    /// `AccelerateDMA().ImageToBuffer`.
    fn image_to_buffer(
        &mut self,
        state: &mut dyn EngineState,
        copy_info: &ImageCopy,
        src: &ImageOperand,
        dst: &BufferOperand,
    ) -> bool {
        let _ = (state, copy_info, src, dst);
        self.expects_no_rasterizer("AccelerateDMA::ImageToBuffer");
        false
    }
    /// `AccelerateDMA().BufferToImage`.
    fn buffer_to_image(
        &mut self,
        state: &mut dyn EngineState,
        copy_info: &ImageCopy,
        src: &BufferOperand,
        dst: &ImageOperand,
    ) -> bool {
        let _ = (state, copy_info, src, dst);
        self.expects_no_rasterizer("AccelerateDMA::BufferToImage");
        false
    }
    /// `AccelerateDMA().UsesMaxwellGobLayout`.
    fn uses_maxwell_gob_layout(
        &mut self,
        state: &mut dyn EngineState,
        address: GPUVAddr,
        size: u64,
    ) -> bool {
        let _ = (state, address, size);
        false
    }
    /// `AccelerateDMA().MarkNativeLayout`.
    fn mark_native_layout(&mut self, state: &mut dyn EngineState, address: GPUVAddr, size: u64) {
        let _ = (state, address, size);
    }
    /// `HasDrawTransformFeedback`. As `DrawIndirect` it is for macros of the first Switch.
    fn has_draw_transform_feedback(&mut self) -> bool {
        false
    }
    /// `RegisterTransformFeedback`.
    fn register_transform_feedback(&mut self, tfb_object_addr: GPUVAddr) {
        let _ = tfb_object_addr;
    }
    /// `LoadDiskResources`: programs that were built before, for a title.
    fn load_disk_resources(&mut self, title_id: u64) {
        let _ = title_id;
        log::missing("LoadDiskResources");
    }
}
