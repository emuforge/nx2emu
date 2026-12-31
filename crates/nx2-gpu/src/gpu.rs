//! Runs command lists: what all channels share, and the state of a recording. The engines are in [`crate::engines`], and what
//! reads the lists in [`crate::dma_pusher`]. Draws, clears, compute launches and copies go to a [`crate::Renderer`].

use std::collections::BTreeMap;
use std::fmt;
use std::ops::{AddAssign, Range, Sub};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use nx2_types::{Fence, GpuVa, PAddr};

use crate::behind::{self, Payload};
use crate::classes::{Class, METHODS};
pub use crate::control::channel_state::Channel;
use crate::counters::Counters;
use crate::dma_pusher::{CommandList, SnapshotCopier};
use crate::engines::const_buffer_info::ConstBufferInfo;
use crate::engines::maxwell_3d::bind_stages;
use crate::engines::puller::Subchannel;
use crate::log;
use crate::macro_engine::{Macros, STARTS};
use crate::memory_manager::{Caching, GPUVAddr, MemoryManager};
use crate::mme::{CODE_WORDS, DATA_WORDS};
use crate::native_qmd::{self, NativeQmdScheduler};
use crate::nx2::Semaphores;
use crate::nx2_fast_draw::{self, Reason};
use crate::port::{Layer, SYNCPOINTS, Syncpoints};
use crate::pushbuffer::Entry;
use crate::query_cache::types::{QueryPropertiesFlags, QueryType};
use crate::queued::Queue;
use crate::renderer::{Dirty, FenceFunction, GpuQuery, QueryKind};
use crate::space::{Memory, SYNCPOINT_PAGE, Space};
use crate::split::{self, BackState, Split};
use crate::state::{GpuMemory, Source, State, groups};
use crate::trace::{Submit, words};

/// `SET_REPORT_SEMAPHORE_EXECUTE` and the like of the 3D and the compute class: a release with 64 bits.
pub(crate) const REPORT_SEMAPHORE_EXECUTE: usize = 0x5a;
/// `MacroRegistersStart`: methods from here on are macros.
pub(crate) const MACRO_REGISTERS_START: usize = 0xe00;

macro_rules! counts {
    ($($(#[$doc:meta])* $name:ident $text:literal),* $(,)?) => {
        /// How much was done.
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct Counts {
            /// Methods of each class, in the order of [`Class::ALL`]. What macros send is not in it.
            pub methods: [u64; Class::ALL.len()],
            $($(#[$doc])* pub $name: u64),*
        }
        impl AddAssign for Counts {
            fn add_assign(&mut self, by: Self) {
                for (to, by) in self.methods.iter_mut().zip(by.methods) { *to += by; }
                $(self.$name += by.$name;)*
            }
        }
        impl Sub for Counts {
            type Output = Self;
            fn sub(mut self, by: Self) -> Self {
                for (to, by) in self.methods.iter_mut().zip(by.methods) { *to -= by; }
                $(self.$name -= by.$name;)*
                self
            }
        }
        impl fmt::Display for Counts {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                let mut first = true;
                let mut put = |f: &mut fmt::Formatter<'_>, text: &str, count: u64| {
                    if count == 0 { return Ok(()); }
                    let comma = if std::mem::take(&mut first) { "" } else { ", " };
                    write!(f, "{comma}{count} {text}")
                };
                $(put(f, $text, self.$name)?;)*
                for (class, count) in Class::ALL.iter().zip(self.methods) {
                    put(f, &format!("methods {class:?}"), count)?;
                }
                Ok(())
            }
        }
    };
}

counts! {
    /// Submits that began to run.
    submits "submits",
    /// GPFIFO entries.
    entries "entries",
    /// Words of command lists.
    words "words",
    /// Entries that go on with a method that began in the one before.
    carried "carried methods",
    /// Of those, entries that are not behind the one before in memory.
    carried_apart "carried methods apart",
    /// Macros that were called.
    macros "macro calls",
    /// Methods that macros sent.
    macro_methods "macro methods",
    /// Draws, each instance that the list goes round for as one.
    draws "draws",
    /// Of those, draws that only repeat the one before for the next instance.
    repeats "of them next instances",
    /// Of the draws, those with mesh shaders.
    meshes "of them mesh",
    /// Of the draws and clears, those that a condition in memory decides on.
    conditional "conditional",
    /// Of the draws and clears, those that are switched off.
    off "switched off",
    /// Draws without vertices.
    hollow "draws without vertices",
    /// Clears.
    clears "clears",
    /// Compute launches that have work.
    dispatches "dispatches",
    /// Compute launches whose size is zero.
    empty "empty launches",
    /// Copies of the copy class.
    copies "copies",
    /// Of those, copies that were done.
    linear "of them done",
    /// Blits of the 2D class.
    blits "blits",
    /// Uploads out of a command list.
    uploads "uploads",
    /// Semaphores that were waited for.
    acquires "acquires",
    /// Of those, the ones that stopped the channel.
    holds "of them held",
    /// Semaphores that were written, and other reports.
    releases "releases",
    /// Syncpoints that went up.
    increments "syncpoint increments",
}

/// What stops a channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    /// A value in memory: how it is compared, and with what.
    Memory {
        /// The graphics address.
        at: u64,
        /// The comparison, as `SEMAPHORED` numbers it.
        how: u32,
        /// What the value is compared with.
        payload: u32,
    },
    /// A syncpoint has to reach a value.
    Syncpoint {
        /// Which one.
        id: u32,
        /// The value.
        value: u32,
    },
    /// The card copies a command list that it wrote: read when it has reached this tick.
    List {
        /// The renderer's number for it.
        tick: u64,
    },
}

impl fmt::Display for Hold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Memory { at, how, payload } => {
                let how = match how {
                    1 => "==",
                    4 => ">=",
                    _ => "&",
                };
                write!(f, "waits for the value at {at:#x} {how} {payload:#x}")
            }
            Self::Syncpoint { id, value } => write!(f, "waits for syncpoint {id} at {value}"),
            Self::List { tick } => write!(f, "waits for a command list, the card's tick {tick}"),
        }
    }
}

/// Command lists of a console that runs.
#[derive(Default)]
pub(crate) struct Work {
    pub channel: u32,
    pub list: CommandList,
}

/// Fast direct-indexed map from address-space ID to [`Caching`]: spaces `0..8` hit an O(1)
/// inline array (eliminating `BTreeMap` lookups on every `write_bound_constant_buffer`), while
/// higher IDs spill to a `BTreeMap`.
#[derive(Default)]
pub(crate) struct CachingMap {
    inline: [Option<Caching>; 8],
    overflow: BTreeMap<u32, Caching>,
}

impl CachingMap {
    #[inline]
    pub(crate) fn get_mut(&mut self, space: u32) -> Option<&mut Caching> {
        if let Some(slot) = self.inline.get_mut(space as usize) {
            slot.as_mut()
        } else {
            self.overflow.get_mut(&space)
        }
    }

    #[inline]
    pub(crate) fn get_or_default(&mut self, space: u32) -> &mut Caching {
        if let Some(slot) = self.inline.get_mut(space as usize) {
            slot.get_or_insert_with(Caching::default)
        } else {
            self.overflow.entry(space).or_default()
        }
    }
}

/// Fast direct-indexed map from address-space ID to [`Space`]: spaces `0..8` hit an O(1) inline
/// array (eliminating `BTreeMap` lookups on every `write_bound_constant_buffer`, `front_threed`
/// `CB_DATA`, and `gpu_memory()` call), while higher IDs spill to a `BTreeMap`.
#[derive(Default)]
pub struct SpaceMap {
    inline: [Option<Space>; 8],
    overflow: BTreeMap<u32, Space>,
}

impl SpaceMap {
    /// Looks up address space `space`.
    #[must_use]
    #[inline]
    pub fn get(&self, space: &u32) -> Option<&Space> {
        if let Some(slot) = self.inline.get(*space as usize) {
            slot.as_ref()
        } else {
            self.overflow.get(space)
        }
    }

    /// Mutably looks up address space `space`.
    #[inline]
    pub fn get_mut(&mut self, space: &u32) -> Option<&mut Space> {
        if let Some(slot) = self.inline.get_mut(*space as usize) {
            slot.as_mut()
        } else {
            self.overflow.get_mut(space)
        }
    }

    /// Inserts or replaces address space `space`.
    pub fn insert(&mut self, space: u32, value: Space) -> Option<Space> {
        if let Some(slot) = self.inline.get_mut(space as usize) {
            slot.replace(value)
        } else {
            self.overflow.insert(space, value)
        }
    }

    /// Removes address space `space`.
    pub fn remove(&mut self, space: &u32) -> Option<Space> {
        if let Some(slot) = self.inline.get_mut(*space as usize) {
            slot.take()
        } else {
            self.overflow.remove(space)
        }
    }
}

/// Packs per-register metadata for `StateBlock` ring entries:
/// `method (0..12) | watched (bit 12) | in_key_mask (bit 13) | d0 (16..24) | d1 (24..32)`.
#[inline]
pub(crate) const fn pack_state_meta(method: usize, d0: u8, d1: u8) -> u32 {
    let m = (method as u32) & 0xfff;
    let watched = if crate::nx2_render_view::watched(m) { 1u32 << 12 } else { 0 };
    let is_key = if crate::nx2_render_view::in_default_key_mask(m) { 1u32 << 13 } else { 0 };
    m | watched | is_key | ((d0 as u32) << 16) | ((d1 as u32) << 24)
}

/// Packs per-register metadata using an explicit renderer `key_mask` (e.g. Vulkan's `vulkan_key_mask`)
/// so `maxwell_3d_store_state_registers` can take the zero-table-load `note_prepacked_into` path.
#[inline]
pub(crate) const fn pack_state_meta_with_key(
    method: usize,
    d0: u8,
    d1: u8,
    key_mask: &crate::nx2_render_view::KeyMaskArray,
) -> u32 {
    let m = (method as u32) & 0xfff;
    let watched = if crate::nx2_render_view::watched(m) { 1u32 << 12 } else { 0 };
    let word = method >> 6;
    let in_key = word < key_mask.len() && ((key_mask[word] >> (method & 63)) & 1) != 0;
    let is_key = if in_key { 1u32 << 13 } else { 0 };
    m | watched | is_key | ((d0 as u32) << 16) | ((d1 as u32) << 24)
}

/// What all channels share.
pub struct Shared {
    /// Memory.
    pub memory: Memory,
    /// Address spaces by their number.
    pub spaces: SpaceMap,
    /// The syncpoints.
    pub syncpoints: Arc<dyn Syncpoints>,
    /// What draws.
    pub renderer: Queue,
    /// Cached `renderer.is_rasterizer()` result (avoids virtual dispatch per CB write).
    pub(crate) is_rasterizer: bool,
    /// Cached direct handle to the renderer's global 4 KiB GPU-written page bitmap + generation.
    pub(crate) gpu_written_bitmap:
        Option<(&'static [std::sync::atomic::AtomicU64], &'static std::sync::atomic::AtomicU64)>,
    /// Cached direct handle to the renderer's per-page cached-object count table (`is_range_cached`)
    /// and its uncached-transition serial.
    pub(crate) cached_pages: Option<(
        Arc<[std::sync::atomic::AtomicU8]>,
        Arc<std::sync::atomic::AtomicU64>,
    )>,
    /// How much was done.
    pub counts: Counts,
    /// What was not understood, and how often.
    pub unknown: BTreeMap<String, u64>,
    /// What was understood and is not done yet.
    pub missing: BTreeMap<String, u64>,
    /// Stops at the first thing that is not understood.
    pub strict: bool,
    /// What it stopped at.
    pub stopped: Option<String>,
    /// Semaphores that are kept twice, and the channels that wait for one.
    pub semaphores: Arc<Semaphores>,
    /// Compute launches that wait for others, for a renderer that is written after the reference's.
    pub(crate) native_qmd: NativeQmdScheduler,
    /// The macros of the 3D class and of the compute class.
    pub(crate) macros: [Macros; 2],
    /// Which registers of the 3D class are in which group.
    pub(crate) groups: Vec<Dirty>,
    /// Precomputed 1-byte per-method flags for `Context::front_threed` (avoids `LazyLock` atomic
    /// check on every 3D register write).
    pub(crate) front_threed_flags: Box<[u8; MACRO_REGISTERS_START]>,
    /// Pre-packed per-register metadata for `StateBlock` ring entries:
    /// `method (0..12) | watched (bit 12) | in_default_key_mask (bit 13) | d0 (16..24) | d1 (24..32)`.
    /// Synced from the back channel's renderer `StateTracker` on first split channel open so
    /// `maxwell_3d_store_state_registers` needs zero `dirty.tables`/`WATCH_MASK`/`key_mask` loads.
    pub(crate) state_pack_meta: Box<[u32; MACRO_REGISTERS_START]>,
    pub(crate) dirty_tables_synced: bool,
    /// Custom renderer `key_mask` synced into the front's `state_pack_meta` bit 13 (set on back).
    pub(crate) prepacked_key_mask: Option<crate::nx2_render_view::KeyMaskArray>,
    /// Writes that the renderer's caches were not told of yet, by address space.
    pub(crate) caching: CachingMap,
    /// The channel that the renderer was told of last.
    pub(crate) bound_channel: Option<i32>,
    /// The renderer has work that nobody waited for.
    pub(crate) busy: bool,
    /// And it was told to start it.
    pub(crate) sent: bool,
    /// Set by whoever wants no more work to be begun: [`Gpu::run`] comes back soon then.
    pub(crate) ending: Arc<AtomicBool>,
    /// The way to the back, when this is the front of the split.
    pub(crate) split: Option<Box<Split>>,
    /// This is the back.
    pub(crate) is_back: bool,
    /// Reusable scratch buffers for CPU DMA / upload swizzling (avoids per-copy heap page faults).
    pub(crate) dma_src_scratch: Vec<u8>,
    pub(crate) dma_dst_scratch: Vec<u8>,
    pub(crate) dma_mid_scratch: Vec<u8>,
    /// Background command-list re-snapshot worker (`DmaPusher::SnapshotCopier`).
    pub(crate) snapshot_copier: SnapshotCopier,
    /// Single-entry cache for the hottest unknown `(class, method)` key and its buffered repeat
    /// count so repeated unnamed method writes avoid `format!` and `BTreeMap` lookups.
    pub(crate) last_unknown_method: Option<(Class, usize, String)>,
    pub(crate) last_unknown_count: u64,
}

impl Shared {
    /// Flushes any buffered repeat count for `last_unknown_method` into `self.unknown`.
    pub(crate) fn flush_unknown_method_cache(&mut self) {
        let pending = std::mem::take(&mut self.last_unknown_count);
        if pending != 0
            && let Some((_, _, ref key)) = self.last_unknown_method
        {
            *self.unknown.entry(key.clone()).or_default() += pending;
        }
    }
    pub(crate) fn unknown(&mut self, what: String) {
        if self.strict && self.stopped.is_none() {
            self.stopped = Some(what.clone());
        }
        *self.unknown.entry(what).or_default() += 1;
    }

    pub(crate) fn missing(&mut self, what: &str) {
        match self.missing.get_mut(what) {
            Some(count) => *count += 1,
            None => _ = self.missing.insert(what.into(), 1),
        }
    }

    /// Whether no more work is to be begun.
    pub(crate) fn is_stopping(&self) -> bool {
        self.stopped.is_some() || self.ending.load(Ordering::Relaxed)
    }

    /// Reads memory as it is, whatever the renderer still has to do.
    #[inline]
    fn read_now(&self, number: u32, at: u64, out: &mut [u8]) -> bool {
        let Some(space) = self.spaces.get(&number) else { return false };
        self.memory.read(space, GpuVa(at), out) | self.syncpoint_values_for(space, at, out)
    }

    /// Puts the values of syncpoints where a read touches their page. Whether it did.
    #[inline]
    pub(crate) fn syncpoint_values(&self, space: u32, at: u64, out: &mut [u8]) -> bool {
        self.spaces.get(&space).is_some_and(|space| self.syncpoint_values_for(space, at, out))
    }

    /// Puts the values of syncpoints for a resolved `space` where `[at, at + out.len())` overlaps
    /// the syncpoints page.
    #[inline]
    pub(crate) fn syncpoint_values_for(&self, space: &Space, at: u64, out: &mut [u8]) -> bool {
        let Some(page) = space.syncpoints() else { return false };
        let read_end = at.saturating_add(out.len() as u64);
        if read_end <= page.0 || at >= page.0 + SYNCPOINT_PAGE {
            return false;
        }
        fill(page, at, out, |id| self.syncpoints.value(id))
    }

    /// Reads memory once the renderer's work before is in it. For a renderer that is not written after the reference's.
    pub(crate) fn read(&mut self, number: u32, at: u64, out: &mut [u8]) -> bool {
        let is_mapped = self.read_now(number, at, out);
        let Some(space) = self.spaces.get(&number).filter(|_| self.busy) else { return is_mapped };
        let size = out.len();
        self.memory.parts(space, GpuVa(at), size, |place, part: Range<usize>| {
            let out = &mut out[part];
            if !self.renderer.latest(place, out) {
                self.renderer.flush(place, out.len() as u64);
                self.memory.physical.copy_out(place, out);
            }
        });
        self.syncpoint_values(number, at, out) | is_mapped
    }

    /// Whether some bytes are in one of the ranges, which are in order.
    pub(crate) fn is_in(&self, space: u32, at: u64, size: usize, ranges: &[Range<u64>]) -> bool {
        let Some(space) = self.spaces.get(&space).filter(|_| !ranges.is_empty()) else {
            return false;
        };
        let mut is_in = false;
        self.memory.parts(space, GpuVa(at), size, |place, part: Range<usize>| {
            let next = ranges.partition_point(|range| range.end <= place.0);
            is_in |= ranges.get(next).is_some_and(|it| it.start < place.0 + part.len() as u64);
        });
        is_in
    }

    /// Writes in order with the renderer's work.
    pub(crate) fn write(&mut self, space: u32, at: u64, data: &[u8], who: &str) {
        self.memory.sparse_regions.back_sparse_write(at, data);
        (self.busy, self.sent) = (true, false);
        let put = |place, part: Range<usize>| self.renderer.inline_write(place, &data[part]);
        let mapped = self
            .spaces
            .get(&space)
            .is_some_and(|space| self.memory.parts(space, GpuVa(at), data.len(), put));
        if !mapped {
            self.unmapped(at, who);
        }
    }

    /// Writes for a copy that the renderer left to the front end.
    pub(crate) fn write_copy(&mut self, space: u32, at: u64, data: &[u8], who: &str) {
        self.memory.sparse_regions.back_sparse_write(at, data);
        let physical = &self.memory.physical;
        let put = |place, part: Range<usize>| {
            // What the card is still to write there would land on top.
            self.renderer.flush(place, part.len() as u64);
            physical.copy_in(place, &data[part.clone()]);
            self.renderer.invalidate(place, part.len() as u64);
        };
        let mapped = self
            .spaces
            .get(&space)
            .is_some_and(|space| self.memory.parts(space, GpuVa(at), data.len(), put));
        if !mapped {
            self.unmapped(at, who);
        }
    }

    pub(crate) fn unmapped(&mut self, at: u64, who: &str) {
        self.unknown(behind::unmapped(at, who));
    }

    /// Writes a payload of one, two or four words once the work before it is done. Four are the payload and the time.
    pub(crate) fn release(
        &mut self,
        space: u32,
        at: u64,
        value: u64,
        size: usize,
        reduction: Option<(u32, bool)>,
        who: &'static str,
    ) {
        (self.busy, self.sent) = (true, false);
        // The time that comes behind a payload of four words is not zero.
        let mut data = [1; 16];
        data[..8].copy_from_slice(&value.to_le_bytes());
        self.memory.sparse_regions.back_sparse_write(at, &data[..size * 4]);
        let payload = Payload { at, value, size, reduction, who };
        self.renderer.release(&self.memory, (space, self.spaces.get(&space)), payload);
    }

    fn query(
        &mut self,
        space: u32,
        at: u64,
        kind: QueryKind,
        payload: u64,
        size: usize,
        who: &str,
    ) {
        self.counts.releases += 1;
        (self.busy, self.sent) = (true, false);
        match behind::place(&self.memory, self.spaces.get(&space), at, size, who) {
            Ok(Some(address)) => {
                self.renderer.query(&behind::query(address, kind, payload, size));
            }
            Ok(None) => {}
            Err(why) => self.unknown(why),
        }
    }

    /// Has the renderer do all work so far, and takes over what its side has to say.
    pub(crate) fn catch_up(&mut self) {
        match &mut self.split {
            Some(split) => _ = split.ring.run(BackState::tell),
            None => self.renderer.catch_up(),
        }
        self.take_notes();
    }

    /// Takes over what the renderer's side has to say.
    pub(crate) fn take_notes(&mut self) {
        self.flush_unknown_method_cache();
        if let Some(split) = &mut self.split {
            let notes = split.take_notes();
            self.counts += notes.counts;
            for (what, count) in notes.unknown {
                self.unknown(what.clone());
                *self.unknown.entry(what).or_default() += count - 1;
            }
            for (what, count) in notes.missing {
                *self.missing.entry(what).or_default() += count;
            }
            return;
        }
        let notes = self.renderer.notes();
        self.counts += notes.counts;
        notes.unknown.into_iter().for_each(|what| self.unknown(what));
    }

    /// Calls `f` when the work before is done.
    pub(crate) fn signal_fence(&mut self, f: FenceFunction) {
        (self.busy, self.sent) = (true, false);
        match &mut self.split {
            Some(split) => split.ring.defer(|back| back.gpu.shared.signal_fence(f)),
            None => self.renderer.signal_fence(f),
        }
    }

    /// Does something with the caches and with memory where the renderer is, in order with its work, and waits for it.
    pub(crate) fn with_caches(&mut self, f: impl FnOnce(&mut Self) + Send + 'static) {
        match &mut self.split {
            Some(split) => _ = split.ring.run(|back| f(&mut back.gpu.shared)),
            None => f(self),
        }
    }

    /// Changes where the device addresses of a recording are, while nothing is drawn.
    pub(crate) fn change_device(&mut self, f: impl Fn(&mut Space) + Send + 'static) {
        if let Some(device) = &mut self.memory.device {
            f(device);
        }
        if let Some(split) = &mut self.split {
            split.ring.run(move |back| back.gpu.shared.memory.device.as_mut().map(f));
        }
    }

    /// Has a picture shown, whose fences are reached, and calls `then` behind it. `places` are those of the layers.
    pub(crate) fn present(
        &mut self,
        layers: Vec<Layer>,
        fences: Vec<Fence>,
        places: Vec<Option<PAddr>>,
        then: impl FnOnce() + Send + 'static,
    ) {
        let show = move |shared: &mut Self| {
            let translate = |layer: &Layer| {
                let index = layers.iter().position(|other| other == layer)?;
                places[index]
            };
            nx2_fast_draw::break_(Reason::TickWork, 0);
            shared.renderer.present(&layers, &fences, &translate);
            then();
        };
        match &mut self.split {
            // Not behind the work for the next pictures.
            Some(split) => split.ring.urge(0, |back| show(&mut back.gpu.shared)),
            None => show(self),
        }
    }

    /// `ReleaseFences` between two jobs. The back of the split does it by itself.
    pub(crate) fn look_at_fences(&mut self) {
        if self.renderer.has_pending_fences() {
            self.renderer.release_fences(false);
        }
    }

    /// `ReleaseFences`.
    pub(crate) fn release_fences(&mut self, force: bool) {
        match self.renderer.is_rasterizer() {
            true => self.renderer.release_fences(force),
            false => self.submit(),
        }
    }

    /// Has the renderer start what it was given.
    pub(crate) fn submit(&mut self) {
        if let Some(split) = &mut self.split {
            if self.busy && !std::mem::replace(&mut self.sent, true) {
                split.ring.defer(|back| {
                    back.gpu.shared.busy = true;
                    back.gpu.shared.sent = false;
                    back.gpu.shared.submit();
                });
            }
            return split.ring.publish();
        }
        if self.busy && !std::mem::replace(&mut self.sent, true) {
            self.renderer.flush_commands();
            if self.renderer.is_rasterizer() {
                self.renderer.release_fences(false);
            }
        }
    }

    /// Waits until all of the renderer's work is done. Whether there was any.
    pub fn finish(&mut self) -> bool {
        if let Some(split) = &mut self.split {
            split.ring.run(BackState::finish);
            self.take_notes();
            return std::mem::take(&mut self.busy);
        }
        if !std::mem::take(&mut self.busy) {
            return false;
        }
        let (done, wait) = channel();
        self.renderer.signal_fence(Box::new(move || _ = done.send(())));
        if self.renderer.is_rasterizer() {
            // Its fences are released by calls, and by nothing else.
            loop {
                self.renderer.release_fences(true);
                match wait.recv_timeout(Duration::from_millis(1)) {
                    Err(RecvTimeoutError::Timeout) => {}
                    _ => break,
                }
            }
        } else {
            self.renderer.submit();
            // An error means that the renderer has dropped the call, and nothing more will come.
            let _ = wait.recv();
        }
        self.take_notes();
        true
    }
}

/// Puts the values of syncpoints where a read touches their page. Whether it did.
fn fill(page: GpuVa, at: u64, out: &mut [u8], value: impl Fn(u32) -> u32) -> bool {
    let page_end = page.0 + SYNCPOINT_PAGE;
    let read_end = at.saturating_add(out.len() as u64);
    if read_end <= page.0 || at >= page_end {
        return false;
    }
    let overlap_start = at.max(page.0);
    let overlap_end = read_end.min(page_end);
    let slice_start = (overlap_start - at) as usize;
    let slice_end = (overlap_end - at) as usize;
    for (addr, byte) in (overlap_start..overlap_end).zip(&mut out[slice_start..slice_end]) {
        let offset = addr - page.0;
        let id = (offset / 4) as u32;
        let value = if id < SYNCPOINTS { value(id) } else { 0 };
        *byte = value.to_le_bytes()[(offset % 4) as usize];
    }
    true
}

/// Channels, and what they work on.
pub struct Gpu {
    /// What all channels share.
    pub shared: Shared,
    /// The channels by their number.
    pub channels: BTreeMap<i32, Channel>,
}

impl Gpu {
    /// One without channels.
    #[must_use]
    pub fn new(memory: Memory, syncpoints: Arc<dyn Syncpoints>, renderer: Queue) -> Self {
        let semaphores = Arc::<Semaphores>::default();
        if !renderer.may_be_split() || !split::is_wanted() {
            return Self::with(memory, syncpoints, renderer, semaphores);
        }
        let ending = renderer.ending();
        let start = Split::start(
            renderer,
            memory.clone(),
            syncpoints.clone(),
            semaphores.clone(),
            ending.clone(),
        );
        match start {
            Ok(split) => {
                let renderer = Queue::direct(Box::new(split::Elsewhere));
                let mut gpu = Self::with(memory, syncpoints, renderer, semaphores);
                (gpu.shared.split, gpu.shared.ending) = (Some(Box::new(split)), ending);
                gpu
            }
            Err(renderer) => {
                log::error(format_args!(
                    "one thread does all of the graphics work: the renderer has no view of its caches"
                ));
                Self::with(memory, syncpoints, renderer, semaphores)
            }
        }
    }

    /// The back of the split.
    pub(crate) fn back(
        memory: Memory,
        syncpoints: Arc<dyn Syncpoints>,
        renderer: Queue,
        semaphores: Arc<Semaphores>,
    ) -> Self {
        let mut gpu = Self::with(memory, syncpoints, renderer, semaphores);
        gpu.shared.is_back = true;
        gpu
    }

    fn with(
        memory: Memory,
        syncpoints: Arc<dyn Syncpoints>,
        mut renderer: Queue,
        semaphores: Arc<Semaphores>,
    ) -> Self {
        let ending = renderer.ending();
        let is_rasterizer = renderer.is_rasterizer();
        let gpu_written_bitmap = renderer.gpu_written_pages_bitmap();
        let cached_pages = renderer.cached_pages_table();
        renderer.set_semaphores(semaphores.clone());
        let default_dirty = crate::engines::maxwell_3d::DirtyState::default();
        let mut state_pack_meta = Box::new([0u32; MACRO_REGISTERS_START]);
        for i in 0..MACRO_REGISTERS_START {
            state_pack_meta[i] =
                pack_state_meta(i, default_dirty.tables[0][i], default_dirty.tables[1][i]);
        }
        let shared = Shared {
            memory,
            spaces: SpaceMap::default(),
            syncpoints,
            renderer,
            is_rasterizer,
            gpu_written_bitmap,
            cached_pages,
            counts: Counts::default(),
            unknown: BTreeMap::new(),
            missing: BTreeMap::new(),
            strict: false,
            stopped: None,
            semaphores,
            native_qmd: NativeQmdScheduler::default(),
            macros: Default::default(),
            groups: groups(),
            front_threed_flags: Box::new(split::front_threed_flags_table()),
            state_pack_meta,
            dirty_tables_synced: false,
            prepacked_key_mask: None,
            caching: CachingMap::default(),
            bound_channel: None,
            busy: false,
            sent: false,
            ending,
            split: None,
            is_back: false,
            dma_src_scratch: Vec::new(),
            dma_dst_scratch: Vec::new(),
            dma_mid_scratch: Vec::new(),
            snapshot_copier: SnapshotCopier::default(),
            last_unknown_method: None,
            last_unknown_count: 0,
        };
        Self { shared, channels: BTreeMap::new() }
    }

    /// Queues command lists of a recording. `false` when there is no such channel.
    pub fn submit(&mut self, submit: Submit) -> bool {
        let list = CommandList {
            command_lists: submit.entries.into_iter().map(Entry).collect(),
            prefetch_command_list: submit.prefetch,
            submitted_words: submit.words,
            submitted_offsets: submit.offsets,
            deferred_entries: submit.deferred,
            ..CommandList::default()
        };
        self.push(submit.channel, list)
    }

    /// The same for a console that runs.
    pub(crate) fn queue(&mut self, work: Work) -> bool {
        self.push(work.channel.cast_signed(), work.list)
    }

    fn push(&mut self, channel: i32, list: CommandList) -> bool {
        let Some(channel) = self.channels.get_mut(&channel) else { return false };
        // As for a `SubmitListCommand` (gpu_thread.cpp:253-258): `Reason::Call` already invokes
        // `note_sync()`, so a separate `note_fast_draw_sync()` entry is redundant.
        self.shared.break_fast_draw();
        let space = self.shared.spaces.get(&channel.space);
        channel.dma_pusher.push(MemoryManager { space, memory: &self.shared.memory }, list);
        true
    }

    /// The number of the oldest work of a space that is not done.
    pub(crate) fn oldest(&self, space: u32) -> Option<u64> {
        let channels = self.channels.values().filter(|channel| channel.space == space);
        let front = |channel: &Channel| Some(channel.dma_pusher.dma_pushbuffer.front()?.number);
        channels.filter_map(front).min()
    }

    /// Puts a part of a recorded state back. The kinds and their contents are the reference (`docs/hw/graphics.md`).
    ///
    /// # Errors
    /// When it does not have the size or the channel that it has to have.
    pub fn restore(&mut self, kind: u32, channel: i32, data: &[u8]) -> Result<(), String> {
        let size = |size: usize| match data.len() == size {
            true => Ok(()),
            false => Err(format!("state {kind} has {} bytes, not {size}", data.len())),
        };
        let all = words(data);
        let to = self.channels.get_mut(&channel).ok_or("state for a channel that there is not");
        match kind {
            1 => {
                if data.len() == 88 {
                    return Err("the state of a channel is of version 1, which is not read".into());
                }
                size(9852)?;
                let to = to?;
                let state = &mut to.dma_pusher.dma_state;
                (state.method, state.subchannel, state.method_count) = (all[0], all[1] & 7, all[2]);
                state.non_incrementing = data[32] != 0;
                to.dma_pusher.dma_increment_once = all[10] != 0;
                let host = 19 + 0x800 + 0x7f;
                to.engines.maxwell_dma.regs.reg_array_mut()[..0x800]
                    .copy_from_slice(&all[19..][..0x800]);
                to.engines.maxwell_dma.regs.sync_legacy_origins();
                to.engines.kepler_memory.regs[..0x7f].copy_from_slice(&all[19 + 0x800..][..0x7f]);
                to.engines.puller[..0x40].copy_from_slice(&all[host..][..0x40]);
                // The upstream reference has the numbers of older classes for some, with the same uses.
                for (bound, class) in to.dma_pusher.subchannels.iter_mut().zip(&all[host + 0x105..])
                {
                    *bound = Subchannel::of(*class).unwrap_or_default();
                }
            }
            2 => {
                size(45196)?;
                let (to, count) = (to?, MACRO_REGISTERS_START);
                let maxwell_3d = &mut to.engines.maxwell_3d;
                maxwell_3d.regs.reg_array_mut().copy_from_slice(&all[..count]);
                maxwell_3d.shadow_state.reg_array_mut().copy_from_slice(&all[count..2 * count]);
                let data_ram = &all[2 * count + (2160 + 2072) / 4..][..DATA_WORDS];
                to.engines.native_data_ram.copy_from_slice(data_ram);
                // For each of 5 groups 18 buffers of 16 bytes, and then their hashes or the like, which are not used.
                let groups = all[2 * count..][..2160 / 4].as_chunks::<108>().0;
                for (group, all) in maxwell_3d.state.shader_stages.iter_mut().zip(groups) {
                    let buffers = all[..72].as_chunks::<4>().0;
                    for (buffer, all) in group.const_buffers.iter_mut().zip(buffers) {
                        *buffer = ConstBufferInfo {
                            address: u64::from(all[1]) << 32 | u64::from(all[0]),
                            size: all[2],
                            enabled: all[3] & 0xff != 0,
                        };
                    }
                }
                let (tables, rest) = all[2 * count + 2160 / 4..][..2072 / 4].split_at(8 * 64);
                let root_tables = &mut maxwell_3d.root_tables;
                root_tables.tables.as_flattened_mut().copy_from_slice(tables);
                (root_tables.selected, root_tables.offset) = (rest[0], rest[1]);
                root_tables.serial = u64::from(rest[3]) << 32 | u64::from(rest[2]);
                root_tables.loaded = rest[4] & 0xff != 0;
                maxwell_3d.groups = Dirty::ALL;
                maxwell_3d.dirty.flags.fill(true);
                nx2_fast_draw::break_(Reason::TickWork, 0);
                maxwell_3d.execute_on = all[45196 / 4 - 1] & 0xff != 0;
                // The groups of constant buffers are all 0 in a recording (upstream reference)'s.
                let registers = maxwell_3d.regs.reg_array_mut();
                if (0..6).all(|pipeline| registers[0x804 + pipeline * 16] == 0) {
                    bind_stages(registers);
                }
            }
            3 => {
                size(29928)?;
                let compute = &mut to?.engines.kepler_compute;
                compute.regs.reg_array_mut().copy_from_slice(&all[..0xcf8]);
                compute.native_registers.copy_from_slice(&all[0xcf8 + 64..][..METHODS]);
                let flags = all[0xcf8 + 64 + METHODS];
                let own = if flags & 4 != 0 { flags } else { u32::from(flags != 0) * 3 };
                compute.native_compute_uploaded = own & 1 != 0;
                compute.native_compute_positions_bound = own & 2 != 0;
                compute.native_bind_pointer = all[0xcf8 + 64 + METHODS + 1];
            }
            4 => {
                size(0x258 * 4)?;
                to?.engines.fermi_2d.regs.reg_array_mut()[..0x258].copy_from_slice(&all);
            }
            5 => {
                size(0x800 * 4)?;
                let regs = &mut to?.engines.maxwell_dma.regs;
                regs.reg_array_mut()[..0x800].copy_from_slice(&all);
                regs.sync_legacy_origins();
            }
            6 => {
                size(0x7f * 4)?;
                to?.engines.kepler_memory.regs[..0x7f].copy_from_slice(&all);
            }
            7 => {
                let one = CODE_WORDS + 2 + STARTS;
                size(one * 8)?;
                for (macros, all) in self.shared.macros.iter_mut().zip(all.chunks_exact(one)) {
                    (0..CODE_WORDS).for_each(|at| _ = macros.set(at, all[at]));
                    macros.positions.copy_from_slice(&all[CODE_WORDS + 2..]);
                }
            }
            8 => {
                if !data.len().is_multiple_of(20) {
                    return Err("the state of compute launches is of version 1".into());
                }
                for state in data.as_chunks::<20>().0 {
                    let all = words(state);
                    let at = u64::from(all[1]) << 32 | u64::from(all[0]);
                    let launch = native_qmd::State {
                        dependencies: all[2] as i32,
                        deferred: all[3] as i32,
                        loaded: state[16] != 0,
                        scheduled: state[17] != 0,
                        completed: state[18] != 0,
                    };
                    self.shared.native_qmd.states.insert(at, launch);
                    self.shared.renderer.restore(at, launch);
                }
            }
            9 => {
                let values: Vec<_> = all.as_chunks::<2>().0.iter().map(|pair| pair[1]).collect();
                self.set_syncpoints(Arc::new(Counters::new(&values)));
            }
            10 => {
                self.shared.semaphores.clear_semaphore_regions();
                for start in data.as_chunks::<8>().0 {
                    self.shared.semaphores.add_semaphore_region(u64::from_le_bytes(*start));
                }
            }
            _ => return Err(format!("state of the unknown kind {kind}")),
        }
        // What both halves of the split have in common is there now.
        if let Some(split) = self.shared.split.as_mut().filter(|_| !matches!(kind, 9 | 10)) {
            let data = data.to_vec();
            let result = split.ring.run(move |back| back.gpu.restore(kind, channel, &data));
            return result.unwrap_or_else(|| Err("the thread that draws has ended".into()));
        }
        Ok(())
    }

    fn set_syncpoints(&mut self, syncpoints: Arc<dyn Syncpoints>) {
        self.shared.syncpoints = syncpoints.clone();
        self.shared.with_caches(move |shared| shared.syncpoints = syncpoints);
    }

    /// Adds an address space, or empties the one with the number.
    pub(crate) fn add_space(&mut self, number: u32) {
        let space = Space::default();
        if let Some(split) = &mut self.shared.split {
            let space = space.clone();
            split.ring.defer(move |back| _ = back.gpu.shared.spaces.insert(number, space));
        }
        self.shared.spaces.insert(number, space);
    }

    pub(crate) fn remove_space(&mut self, number: u32) {
        if let Some(split) = &mut self.shared.split {
            split.ring.defer(move |back| _ = back.gpu.shared.spaces.remove(&number));
        }
        self.shared.spaces.remove(&number);
    }
}

/// A channel at work.
pub(crate) struct Context<'a> {
    pub shared: &'a mut Shared,
    pub channel: &'a mut Channel,
}

impl Context<'_> {
    /// Calls the renderer with the state of an engine, for something that it does not do at once.
    pub(crate) fn render<R>(
        &mut self,
        class: Class,
        f: impl FnOnce(&mut Queue, &mut State<'_>) -> R,
    ) -> R {
        (self.shared.busy, self.shared.sent) = (true, false);
        self.with_renderer(class, f)
    }

    /// Calls the renderer with the state of an engine.
    pub(crate) fn with_renderer<R>(
        &mut self,
        class: Class,
        f: impl FnOnce(&mut Queue, &mut State<'_>) -> R,
    ) -> R {
        let Self { shared, channel } = self;
        let gpu_memory = GpuMemory {
            number: channel.space,
            space: shared.spaces.get(&channel.space),
            memory: &shared.memory,
            caching: shared.caching.get_mut(channel.space),
        };
        let mut state = State::new(Source::Engines(&mut channel.engines, class), gpu_memory);
        f(&mut shared.renderer, &mut state)
    }

    /// `WaitForIdle`.
    pub(crate) fn wait_for_idle(&mut self) {
        if let Some(split) = &mut self.shared.split {
            split.ring.wait_for_idle();
            return;
        }
        (self.shared.busy, self.shared.sent) = (true, false);
        self.shared.renderer.wait_for_idle();
    }

    /// `ReleaseFences`.
    pub(crate) fn release_fences(&mut self, force: bool) {
        self.shared.release_fences(force);
    }

    /// `SignalSyncPoint`: the syncpoint goes up once the work before is done.
    pub(crate) fn signal_sync_point(&mut self, id: u32) {
        if let Some(split) = &mut self.shared.split {
            split.ring.signal_sync_point(id);
            let pos = split.ring.position();
            split.writes.note_syncpoint_increment(id, pos);
            return;
        }
        self.shared.counts.increments += 1;
        if id >= SYNCPOINTS {
            return self.shared.unknown(format!("syncpoint {id}, which there is not"));
        }
        let syncpoints = self.shared.syncpoints.clone();
        (self.shared.busy, self.shared.sent) = (true, false);
        // A channel or a present of the split's front can wait for it.
        let semaphores = self.shared.is_back.then(|| self.shared.semaphores.clone());
        self.shared.renderer.signal_sync_point(Box::new(move || {
            syncpoints.increment(id);
            if let Some(semaphores) = semaphores {
                semaphores.wake();
            }
        }));
    }

    /// How often the mappings of the channel's address space have changed (`map_serial`).
    pub(crate) fn map_serial(&self) -> u64 {
        let space = self.shared.spaces.get(&self.channel.space);
        space.map_or(0, |space| self.shared.memory.mapping_changes(space))
    }

    /// `Query`: a semaphore's release or a report.
    pub(crate) fn query(
        &mut self,
        class: Class,
        gpu_addr: GPUVAddr,
        query_type: QueryType,
        flags: QueryPropertiesFlags,
        payload: u32,
        subreport: u32,
    ) {
        if self.shared.renderer.is_rasterizer() {
            self.shared.counts.releases += 1;
            if query_type == QueryType::Payload {
                self.promise(gpu_addr, payload);
            }
            let query = GpuQuery { gpu_addr, query_type, flags, payload, subreport };
            return self.render(class, |renderer, state| renderer.query_report(state, &query));
        }
        let who = match class {
            Class::Channel => "a channel's semaphore",
            Class::Threed => "a 3D semaphore",
            Class::Compute => "a compute semaphore",
            Class::Copy => "a copy's semaphore",
            Class::Twod | Class::Upload => "a semaphore",
        };
        let (space, payload) = (self.channel.space, u64::from(payload));
        let size = if flags.has(QueryPropertiesFlags::HasTimeout) { 4 } else { 1 };
        match QueryKind::of(query_type) {
            None => self.shared.release(space, gpu_addr, payload, size, None, who),
            Some(kind) => self.shared.query(space, gpu_addr, kind, payload, size, who),
        }
    }

    /// Cached GPU address -> device address lookup for hot per-draw query/semaphore paths.
    #[inline]
    pub(crate) fn gpu_to_cpu_address_cached(
        &mut self,
        address: GPUVAddr,
    ) -> Option<crate::memory_manager::DAddr> {
        let gpu_page = address & !0xfff;
        let off = address & 0xfff;
        let map_serial = self.map_serial();
        let slot = ((gpu_page >> 12) & 3) as usize;
        let entry = self.channel.query_page_cache[slot];
        if entry.0 == gpu_page && entry.1 == map_serial {
            return (entry.2 != !0).then_some(entry.2 + off);
        }
        let dev_page = self.gpu_memory().gpu_to_cpu_address(gpu_page).map(|d| d & !0xfff);
        self.channel.query_page_cache[slot] = (gpu_page, map_serial, dev_page.unwrap_or(!0));
        dev_page.map(|d| d + off)
    }

    /// The front of the split does not wait for this release: the work that waits for it comes behind it.
    pub(crate) fn promise(&mut self, address: GPUVAddr, payload: u32) {
        if self.shared.is_back
            && let Some(device) = self.gpu_to_cpu_address_cached(address)
        {
            self.shared.semaphores.promise(device, payload);
        }
    }

    /// Fast inline path for methods already known to lack `FLAG_KNOWN` in `front_threed_inner`.
    #[inline]
    pub(crate) fn note_unknown_threed(&mut self, method: usize) {
        if let Some((Class::Threed, last_method, _)) = self.shared.last_unknown_method
            && last_method == method
        {
            self.shared.last_unknown_count += 1;
            return;
        }
        self.named_slow(Class::Threed, method);
    }

    /// Says so when a method is not in the class's header, or is one that the upstream reference only stores.
    #[inline]
    pub(crate) fn named(&mut self, class: Class, method: usize) {
        if method == REPORT_SEMAPHORE_EXECUTE && matches!(class, Class::Threed | Class::Compute) {
            self.shared.missing("semaphores that the methods 0x56 to 0x5a release");
        }
        if !class.is_known(method) {
            if let Some((last_class, last_method, _)) = self.shared.last_unknown_method
                && last_class == class
                && last_method == method
            {
                self.shared.last_unknown_count += 1;
                return;
            }
            self.named_slow(class, method);
        }
    }

    #[cold]
    #[inline(never)]
    fn named_slow(&mut self, class: Class, method: usize) {
        if method == REPORT_SEMAPHORE_EXECUTE && matches!(class, Class::Threed | Class::Compute) {
            self.shared.missing("semaphores that the methods 0x56 to 0x5a release");
        }
        self.shared.flush_unknown_method_cache();
        let key = format!("{class:?} method {method:#05x} without a name");
        self.shared.unknown(key.clone());
        self.shared.last_unknown_method = Some((class, method, key));
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Mutex;

    use nx2_mem::PhysicalMemory;
    use nx2_types::{Fence, PAddr};

    use crate::renderer::{
        Clear, Copy2d, Dispatch, Draw, DrawKind, EngineState, IndexFormat, Query, Renderer,
    };

    use super::*;
    use crate::mme::tests::{IDLE, Make};
    use crate::null::{Call, NullRenderer};

    /// Graphics addresses are 0x10_0000 above memory.
    pub(crate) const AT: u32 = 0x10_0000;

    fn with_calls() -> (Gpu, Arc<Mutex<Vec<Call>>>) {
        let physical = PhysicalMemory::new(0x10_0000);
        let calls = Arc::new(Mutex::new(Vec::new()));
        let record = calls.clone();
        let null =
            NullRenderer::new(physical.clone(), move |call| record.lock().unwrap().push(call));
        let memory = Memory::new(physical);
        let mut gpu =
            Gpu::new(memory, Arc::new(Counters::default()), Queue::direct(Box::new(null)));
        let mut space = Space::default();
        space.map(GpuVa(AT.into()), 0, 0x10_0000, 0);
        gpu.shared.spaces.insert(1, space);
        for channel in 1..=2 {
            gpu.open(channel, 1);
        }
        (gpu, calls)
    }

    fn gpu() -> Gpu {
        with_calls().0
    }

    /// A header that counts up, and its values.
    pub(crate) fn send(subchannel: u32, method: u32, values: &[u32]) -> Vec<u32> {
        let header = 1 << 29 | (values.len() as u32) << 16 | subchannel << 13 | method;
        [&[header], values].concat()
    }

    fn put(gpu: &Gpu, at: u64, words: &[u32]) {
        for (index, word) in words.iter().enumerate() {
            gpu.shared.memory.physical.write(PAddr(at + index as u64 * 4), *word);
        }
    }

    /// Queues lists, each as an entry whose words are copied. They are in memory too.
    pub(crate) fn submit(gpu: &mut Gpu, channel: i32, lists: &[(u32, Vec<u32>)]) {
        let mut submit = Submit { channel, ..Submit::default() };
        for (at, words) in lists {
            submit.entries.push((words.len() as u64) << 42 | u64::from(*at));
            submit.offsets.push(submit.words.len() as u32);
            submit.words.extend(words);
            put(gpu, u64::from(at - AT), words);
        }
        assert!(gpu.submit(submit));
        gpu.run();
    }

    pub(crate) fn list(gpu: &mut Gpu, channel: i32, parts: &[Vec<u32>]) {
        submit(gpu, channel, &[(AT + channel as u32 * 0x8000, parts.concat())]);
    }

    pub(crate) fn word(gpu: &Gpu, at: u64) -> u32 {
        gpu.shared.memory.physical.read(PAddr(at))
    }

    pub(crate) fn bind() -> Vec<u32> {
        send(0, 0, &[0xc797])
    }

    /// `SEMAPHORED` of the channel's own class: 1 waits for a value, 2 writes it, 4 waits until it is reached.
    pub(crate) fn semaphore(at: u32, value: u32, operation: u32) -> Vec<u32> {
        send(0, 4, &[0, AT + at, value, operation])
    }

    /// `SEM_EXECUTE`.
    fn execute(at: u32, value: u32, operation: u32) -> Vec<u32> {
        send(0, 0x17, &[AT + at, 0, value, 0, operation])
    }

    #[test]
    fn a_channel_stops_at_a_semaphore_until_another_one_writes_it() {
        let mut gpu = gpu();
        list(&mut gpu, 1, &[bind(), semaphore(0x100, 5, 4), send(0, 0x674, &[1])]);
        assert_eq!((gpu.shared.counts.clears, gpu.shared.counts.holds), (0, 1));
        // Not far enough, then further than it has to be.
        list(&mut gpu, 2, &[execute(0x100, 4, 1)]);
        assert_eq!(gpu.shared.counts.clears, 0);
        list(&mut gpu, 2, &[execute(0x100, 6, 1)]);
        assert_eq!(gpu.shared.counts.clears, 1);
        assert!(gpu.channels[&1].hold.is_none() && gpu.shared.unknown.is_empty());
    }

    #[test]
    fn a_channel_goes_on_behind_the_other_kind_of_wait() {
        let mut gpu = gpu();
        list(&mut gpu, 1, &[bind(), execute(0x100, 5, 3), send(0, 0x674, &[1])]);
        assert_eq!((gpu.shared.counts.clears, gpu.shared.counts.holds), (1, 0));
    }

    #[test]
    fn lists_are_read_again_after_a_wait() {
        let mut gpu = gpu();
        let old = [bind(), semaphore(0x100, 1, 1), send(0, 0x674, &[1])].concat();
        let mut new = old.clone();
        // A copy with no clear in it comes to lie there while the channel waits.
        new[old.len() - 2..].fill(0);
        submit(&mut gpu, 1, &[(AT + 0x1000, old), (AT + 0x2000, send(0, 0x674, &[1]))]);
        put(&gpu, 0x1000, &new);
        put(&gpu, 0x2000, &[0, 0]);
        list(&mut gpu, 2, &[execute(0x100, 1, 1)]);
        assert_eq!((gpu.channels[&1].waiting(), gpu.shared.counts.clears), (0, 0));
    }

    #[test]
    fn a_list_has_what_was_written_before_the_last_wait_in_front_of_it() {
        // A flush brings a list that clears to a place where nothing was.
        let mut gpu = gpu();
        let physical = gpu.shared.memory.physical.clone();
        let clear = send(0, 0x674, &[1]);
        let words = clear.clone();
        let mut null = NullRenderer::new(physical.clone(), move |call| {
            if matches!(call, Call::Flush { .. }) {
                (0..2).for_each(|at| physical.write(PAddr(0x2000 + at * 4), words[at as usize]));
            }
        });
        null.newer.push(0x2004..0x2008);
        gpu.shared.renderer = Queue::direct(Box::new(null));
        put(&gpu, 0x1000, &[bind(), clear].concat());
        let entry = |at: u32, size: u64, waits: u64| waits << 63 | size << 42 | u64::from(AT + at);
        let first = entry(0x1000, bind().len() as u64 + 2, 0);
        let written = entry(0x2000, 2, 0);
        // The wait is at another entry, and one with work comes between.
        for (entries, clears) in [
            (vec![first, written], 1),
            (vec![first, written, entry(0x4000, 1, 1), first, entry(0x4000, 1, 0), written], 4),
        ] {
            assert!(gpu.submit(Submit { channel: 1, entries, ..Submit::default() }));
            gpu.run();
            assert_eq!(gpu.shared.counts.clears, clears);
        }
    }

    #[test]
    fn a_syncpoint_goes_up_and_lets_a_channel_go_on() {
        let mut gpu = gpu();
        let words = [bind(), send(0, 0x674, &[1])].concat();
        put(&gpu, 0x1000, &words);
        let waiting = CommandList {
            command_lists: vec![Entry((words.len() as u64) << 42 | u64::from(AT + 0x1000))],
            wait: vec![Fence { id: 7, value: 2 }],
            ..CommandList::default()
        };
        assert!(gpu.queue(Work { channel: 1, list: waiting }));
        for clears in 0..2 {
            gpu.run();
            assert_eq!(gpu.shared.counts.clears, clears / 2);
            list(&mut gpu, 2, &[send(0, 0x1d, &[7 << 8 | 1])]);
        }
        assert_eq!((gpu.shared.syncpoints.value(7), gpu.shared.counts.clears), (2, 1));
    }

    #[test]
    fn a_release_writes_one_word_or_four() {
        let mut gpu = gpu();
        gpu.shared.memory.physical.copy_in(PAddr(0x100), &[0xff; 0x40]);
        // The second kind writes one word, whatever its other bits say.
        let ways = [
            semaphore(0x100, 1, 2 | 1 << 24),
            semaphore(0x110, 1, 2),
            execute(0x120, 1, 1 | 1 << 24 | 1 << 25),
        ];
        list(&mut gpu, 1, &ways);
        assert_eq!([0x100, 0x104].map(|at| word(&gpu, at)), [1, u32::MAX]);
        // The upper half of the payload is zero, and the time is behind it.
        assert_eq!([0x110, 0x114, 0x11c].map(|at| word(&gpu, at)), [1, 0, 0]);
        assert_eq!([0x120, 0x124].map(|at| word(&gpu, at)), [1, u32::MAX]);
    }

    #[test]
    fn a_method_goes_on_in_the_next_entry_wherever_that_is() {
        let mut gpu = gpu();
        let header = 3 << 29 | 3 << 16 | 0x674;
        let lists = [
            (AT, [bind(), vec![header, 1]].concat()),
            (AT + 0x800, vec![1, 1]),
            (AT + 0x40, bind()),
        ];
        submit(&mut gpu, 1, &lists);
        let counts = gpu.shared.counts;
        assert_eq!((counts.clears, counts.carried, counts.carried_apart), (3, 1, 1));
        assert!(gpu.shared.unknown.is_empty());
    }

    #[test]
    fn a_macro_runs_with_its_last_parameter_and_draws() {
        let mut gpu = gpu();
        // Sends its two parameters to 0x35e, the number of vertices, and 0x35f.
        let start = Make {
            end: true,
            lanes: [(0, 24, 24, 24, 0x135e), IDLE.lanes[1]],
            out: [(5, 3), (0, 4)],
            ..IDLE
        };
        let mut code = vec![2];
        code.extend(start.words().into_iter().chain(IDLE.words()));
        let load = 5 << 29 | (code.len() as u32) << 16 | 0x45;
        list(
            &mut gpu,
            1,
            &[bind(), [vec![load], code].concat(), send(0, 0x47, &[3, 2]), send(0, 0x586, &[4])],
        );
        let call = 5 << 29 | 2 << 16 | 0xe06;
        submit(&mut gpu, 1, &[(AT, vec![call, 3]), (AT, vec![0]), (AT, send(0, 0x585, &[0]))]);
        let counts = gpu.shared.counts;
        assert_eq!((counts.macros, counts.macro_methods, counts.draws), (1, 2, 1));
        assert_eq!(gpu.shared.unknown.keys().next().map(String::as_str), None);
    }

    #[test]
    fn code_that_a_macro_loads_is_for_the_next_call() {
        // Its parameters are where code goes, and three words of it. It sends the number of vertices behind them.
        let load = |method, imm, out, end| Make {
            end,
            lanes: [(0, 24, 24, 24, method), (0, 24, 24, 24, imm)],
            out: [(5, out), (0, 0)],
            ..IDLE
        };
        let count = |value| load(0x35e, value, 6, false);
        let first = [0x45, 0x46, 0x46, 0x46].map(|method| load(method, 0, 3, false));
        let last = [Make { end: true, ..count(1) }, IDLE];
        let code: Vec<u32> = first.into_iter().chain(last).flat_map(|it| it.words()).collect();
        let put = |start: u32, code: &[u32]| {
            [&[5 << 29 | (code.len() as u32 + 1) << 16 | 0x45, start], code].concat()
        };
        let changed = Make { end: true, ..count(2) }.words();
        let call = [&[5 << 29 | 4 << 16 | 0xe00, 4][..], &changed].concat();
        for is_compiled in [true, false] {
            let mut gpu = gpu();
            if !is_compiled {
                gpu.shared.macros[0].never_compile();
            }
            let vertices = |gpu: &Gpu| gpu.channels[&1].engines.registers(Class::Threed)[0x35e];
            list(&mut gpu, 1, &[bind(), put(0, &code), send(0, 0x47, &[0, 0])]);
            for expected in [1, 2, 2] {
                list(&mut gpu, 1, std::slice::from_ref(&call));
                assert_eq!(vertices(&gpu), expected);
            }
            assert_eq!(gpu.shared.unknown.keys().next().map(String::as_str), None);
        }
    }

    #[test]
    fn uploads_constants_and_linear_copies_reach_memory() {
        let mut gpu = gpu();
        let upload = [
            send(0, 0x60, &[5, 2, 0, AT + 0x1000, 0x10]),
            send(0, 0x6c, &[1]),
            // Two lines of 5 bytes, one right behind the other.
            vec![3 << 29 | 3 << 16 | 0x6d, 0x0403_0201, 0x1312_1105, 0x1514],
        ];
        list(&mut gpu, 1, &[vec![bind()], upload.to_vec()].concat());
        assert_eq!(
            [0x1000, 0x1004, 0x1010, 0x1014].map(|at| word(&gpu, at)),
            [0x0403_0201, 5, 0x1413_1211, 0x15]
        );
        let constant = [send(0, 0x8e0, &[0x100, 0, AT + 0x2000, 8]), send(0, 0x8e4, &[7, 8])];
        list(&mut gpu, 1, &constant);
        assert_eq!([0x2008, 0x200c].map(|at| word(&gpu, at)), [7, 8]);
        let copy = [
            send(4, 0, &[0xc7b5]),
            send(4, 0x100, &[0, AT + 0x1000, 0, AT + 0x3000, 0x10, 0x20, 5, 2]),
            send(4, 0x90, &[0, AT + 0x4000, 3]),
            send(4, 0xc0, &[1 | 1 << 3 | 3 << 7 | 1 << 9]),
        ];
        list(&mut gpu, 1, &copy);
        assert_eq!(
            [0x3000, 0x3004, 0x3020, 0x4000].map(|at| word(&gpu, at)),
            [0x0403_0201, 5, 0x1413_1211, 3]
        );
        assert!(gpu.shared.unknown.is_empty(), "{:?}", gpu.shared.unknown);
    }

    /// The draws among the calls, and what counts as changed in each.
    fn draws(calls: &Mutex<Vec<Call>>) -> Vec<(DrawKind, u32, u32, u32, Dirty)> {
        let calls = std::mem::take(&mut *calls.lock().unwrap());
        let draw = |call| match call {
            Call::Draw { kind, topology, first_instance, instances, dirty, .. } => {
                Some((kind, topology, first_instance, instances, dirty))
            }
            _ => None,
        };
        calls.into_iter().filter_map(draw).collect()
    }

    #[test]
    fn each_way_to_draw_reaches_the_renderer() {
        let (mut gpu, calls) = with_calls();
        let array = |first, count| DrawKind::Array { first, count };
        let indexed =
            |first, count, format| DrawKind::Indexed { first, count, base_vertex: -2, format };
        let base = send(0, 0x50d, &[-2_i32 as u32, 10]);
        let begin = |how: u32| send(0, 0x586, &[how << 26 | 5]);
        let end = || send(0, 0x585, &[0]);
        list(
            &mut gpu,
            1,
            &[
                bind(),
                base,
                begin(0),
                send(0, 0x35d, &[3, 6]),
                end(),
                send(0, 0x5f6, &[1]),
                begin(0),
                send(0, 0x5f7, &[4, 9]),
                end(),
                begin(0),
                send(0, 0x57c, &[2 << 16 | 1]),
                send(0, 0x57a, &[3]),
                end(),
                // Three instances of lines, at once.
                send(0, 0x98, &[1 << 9 | 1, 3]),
                send(0, 0x9c, &[7, 8]),
                // A small draw of indices of 8 bits.
                send(0, 0x5fb, &[4 << 28 | 3 << 16 | 2]),
            ],
        );
        let drawn: Vec<_> = draws(&calls).into_iter().map(|it| (it.0, it.1, it.2, it.3)).collect();
        assert_eq!(
            drawn,
            [
                (array(3, 6), 5, 10, 1),
                (indexed(4, 9, IndexFormat::U16), 5, 10, 1),
                (DrawKind::Inline { format: IndexFormat::U32, count: 3 }, 5, 10, 1),
                // The primitives of the last begin, and the format of the index buffer.
                (array(7, 8), 5, 10, 3),
                (indexed(2, 3, IndexFormat::U16), 4, 10, 1),
            ]
        );
        list(&mut gpu, 1, &[send(0, 0x453, &[1]), begin(0), send(0, 0x35d, &[0, 2]), end()]);
        assert_eq!(draws(&calls)[0].0, DrawKind::Mesh { first: 0, count: 2 });
        assert!(gpu.shared.unknown.is_empty(), "{:?}", gpu.shared.unknown);
    }

    #[test]
    fn instances_that_a_list_goes_round_for_are_drawn_together() {
        let (mut gpu, calls) = with_calls();
        let draw = |how: u32| {
            [send(0, 0x586, &[how << 26]), send(0, 0x35d, &[0, 3]), send(0, 0x585, &[0])].concat()
        };
        // Then a change of the culling between two instances, and a new first instance.
        let change = send(0, 0x646, &[1]);
        list(&mut gpu, 1, &[bind(), draw(0), draw(1), draw(1), change, draw(1), draw(0)]);
        let instances: Vec<_> = draws(&calls).iter().map(|it| (it.2, it.3, it.4)).collect();
        // The first instance is drawn at once, and once more with those behind it, as in the upstream reference.
        assert_eq!(
            instances,
            [(0, 1, Dirty::ALL), (0, 3, Dirty(0)), (3, 1, Dirty::RASTERIZER), (0, 1, Dirty(0))]
        );
        assert_eq!((gpu.shared.counts.draws, gpu.shared.counts.repeats), (4, 2));
    }

    #[test]
    fn a_condition_in_memory_switches_draws_and_clears_off() {
        let (mut gpu, calls) = with_calls();
        let clear = || send(0, 0x674, &[0x3c]);
        let mode = |mode: u32| send(0, 0x556, &[mode]);
        list(&mut gpu, 1, &[bind(), send(0, 0x554, &[0, AT + 0x100, 3]), clear()]);
        gpu.shared.memory.physical.write(PAddr(0x110), 1u32);
        // The condition is looked at when the mode is written: equal, different, and never.
        list(&mut gpu, 1, &[mode(3), clear(), mode(4), clear()]);
        list(&mut gpu, 1, &[send(0, 0x651, &[2]), mode(4), clear()]);
        let clears = |call: &&Call| matches!(call, Call::Clear { .. });
        assert_eq!(calls.lock().unwrap().iter().filter(clears).count(), 2);
        assert_eq!((gpu.shared.counts.clears, gpu.shared.counts.off), (4, 2));
    }

    /// Looks up a constant buffer of each kind, a mapping and a page kind.
    struct Looks(Arc<Mutex<Vec<Found>>>);
    type Found = (Option<(GpuVa, u32)>, Option<(PAddr, u64)>, u8);

    impl Looks {
        fn look(&self, state: &dyn EngineState, stage: crate::ShaderStage) {
            let bound = state.constant_buffer(stage, 3);
            assert_eq!(state.constant_buffer(stage, 4), None);
            let at = GpuVa(u64::from(AT) + 0x10);
            self.0.lock().unwrap().push((bound, state.translate(at), state.page_kind(at)));
        }
    }

    impl Renderer for Looks {
        fn draw(&mut self, state: &mut dyn EngineState, _: &Draw<'_>) {
            self.look(state, crate::ShaderStage::Fragment);
        }
        fn clear(&mut self, _: &mut dyn EngineState, _: &Clear) {}
        fn dispatch(&mut self, state: &mut dyn EngineState, _: &Dispatch<'_>) {
            self.look(state, crate::ShaderStage::Compute);
        }
        fn copy(&mut self, _: &mut dyn EngineState, _: Copy2d) -> bool {
            true
        }
        fn inline_write(&mut self, _: PAddr, _: &[u8]) {}
        fn query(&mut self, _: &Query) {}
        fn fence(&mut self, done: Box<dyn FnOnce() + Send>) {
            done();
        }
        fn wait_for_idle(&mut self) {}
        fn submit(&mut self) {}
        fn newer(&mut self) -> Vec<Range<u64>> {
            Vec::new()
        }
        fn latest(&mut self, _: PAddr, _: &mut [u8]) -> bool {
            false
        }
        fn flush(&mut self, _: PAddr, _: u64) {}
        fn invalidate(&mut self, _: PAddr, _: u64) {}
        fn present(
            &mut self,
            _: &[crate::Layer],
            _: &[nx2_types::Fence],
            _: &dyn Fn(&crate::Layer) -> Option<PAddr>,
        ) {
        }
        fn read_frame(&mut self) -> Option<crate::Frame> {
            None
        }
    }

    #[test]
    fn a_register_that_is_replayed_unwritten_keeps_its_first_value() {
        let mut gpu = gpu();
        // Mode 3 puts what was tracked in place of the value that comes.
        list(&mut gpu, 1, &[bind(), send(0, 0x49, &[3]), send(0, 0x15cc / 4, &[0])]);
        assert_eq!(gpu.channels[&1].engines.registers(Class::Threed)[0x15cc / 4], 1 << 16);
    }

    #[test]
    fn counters_start_again_and_root_tables_fill_up() {
        let (mut gpu, calls) = with_calls();
        // Samples, and primitives that streaming output wrote.
        list(&mut gpu, 1, &[bind(), send(0, 0x54c, &[1]), send(0, 0x54c, &[0x10])]);
        let resets: Vec<_> = std::mem::take(&mut *calls.lock().unwrap());
        assert_eq!(
            resets[..2],
            [
                Call::ResetCounter(QueryKind::SamplesPassed),
                Call::ResetCounter(QueryKind::Primitives(0x0b)),
            ]
        );
        assert!(!gpu.channels[&1].engines.maxwell_3d.root_tables.loaded);
        let load = |value| send(0, 0x142, &[value]);
        list(&mut gpu, 1, &[send(0, 0x141, &[0xf8 << 8 | 3]), load(7), load(8), load(9)]);
        let tables = &gpu.channels[&1].engines.maxwell_3d.root_tables;
        // What is behind the end of a table goes nowhere.
        let table = tables.tables[3];
        assert!(tables.loaded);
        assert_eq!((table[62], table[63], table[0]), (7, 8, 0));
        assert!(gpu.shared.unknown.is_empty(), "{:?}", gpu.shared.unknown);
    }

    #[test]
    fn the_origin_of_a_copy_is_what_was_written_last() {
        let mut gpu = gpu();
        list(
            &mut gpu,
            1,
            &[
                send(4, 0, &[0xc7b5]),
                send(4, 0x1c8, &[7 << 16 | 3]),
                send(4, 0x1d1, &[1, 2]),
                send(4, 0x1cf, &[9 << 16 | 8]),
                send(4, 0x1d2, &[0x1_0005]),
            ],
        );
        let registers = gpu.channels[&1].engines.registers(Class::Copy);
        assert_eq!(registers[0x1d1..0x1d5], [8, 0x1_0005, 3, 7]);
    }

    #[test]
    fn a_copy_flushes_both_ranges_and_then_writes() {
        let (mut gpu, calls) = with_calls();
        gpu.shared.memory.physical.write(PAddr(0x100), 5u32);
        list(
            &mut gpu,
            1,
            &[
                send(4, 0, &[0xc7b5]),
                send(4, 0x100, &[0, AT + 0x100, 0, AT + 0x200, 0, 0, 4, 1]),
                send(4, 0xc0, &[3 << 7 | 1]),
            ],
        );
        assert_eq!(gpu.shared.memory.physical.read::<u32>(PAddr(0x200)), 5);
        let calls = calls.lock().unwrap();
        let at = |call| calls.iter().position(|it| *it == call).expect("it is called");
        let flush = |at| Call::Flush { at: PAddr(at), size: 4 };
        let order = [at(flush(0x100)), at(flush(0x200))];
        assert!(order[0] < order[1]);
        assert!(order[1] < at(Call::Invalidate { at: PAddr(0x200), size: 4 }));
    }

    #[test]
    fn a_renderer_finds_constants_and_memory() {
        let mut gpu = gpu();
        let found = Arc::new(Mutex::new(Vec::new()));
        gpu.shared.renderer = Queue::direct(Box::new(Looks(found.clone())));
        gpu.shared.spaces.get_mut(&1).unwrap().set_kind(GpuVa(AT.into()), 0x1000, 6);
        let mut qmd = vec![0; 64];
        (qmd[12], qmd[13], qmd[14], qmd[18], qmd[20]) = (4, 1, 1, 0x30, 1 << 3);
        (qmd[38], qmd[39]) = (0x4000, 0x20 << 19 | 1);
        // The launch is written by hand, since this renderer writes nothing.
        put(&gpu, 0x1000, &qmd);
        list(
            &mut gpu,
            1,
            &[
                bind(),
                // The pixel stage uses the group 2, whose slot 3 has a buffer.
                send(0, 0x804 + 5 * 16, &[2]),
                send(0, 0x8e0, &[0x100, 1, 0x3000]),
                send(0, 0x904 + 2 * 8, &[3 << 4 | 1]),
                send(0, 0x586, &[0]),
                send(0, 0x35d, &[0, 3]),
                send(0, 0x585, &[0]),
                send(1, 0, &[0xc7c0]),
                send(1, 0xad, &[(AT + 0x1000) >> 8]),
                send(1, 0xb0, &[3]),
            ],
        );
        let memory = Some((PAddr(0x10), 0xff0));
        assert_eq!(
            *found.lock().unwrap(),
            [
                (Some((GpuVa(0x1_0000_3000), 0x100)), memory, 6),
                (Some((GpuVa(0x1_0000_4000), 0x200)), memory, 6),
            ]
        );
        assert!(gpu.shared.unknown.is_empty(), "{:?}", gpu.shared.unknown);
    }

    #[test]
    fn a_program_has_its_stages_constants_before_any_are_chosen() {
        let mut gpu = gpu();
        let found = Arc::new(Mutex::new(Vec::new()));
        gpu.shared.renderer = Queue::direct(Box::new(Looks(found.clone())));
        list(
            &mut gpu,
            1,
            &[
                bind(),
                // The slot 3 of the vertex stage, and that of the pixel stage.
                send(0, 0x8e0, &[0x200, 1, 0x5000]),
                send(0, 0x904, &[3 << 4 | 1]),
                send(0, 0x8e0, &[0x100, 1, 0x3000]),
                send(0, 0x904 + 4 * 8, &[3 << 4 | 1]),
                send(0, 0x586, &[0]),
                send(0, 0x35d, &[0, 3]),
                send(0, 0x585, &[0]),
            ],
        );
        let found = found.lock().unwrap();
        assert_eq!(found[0].0, Some((GpuVa(0x1_0000_3000), 0x100)));
    }

    #[test]
    fn a_launch_is_counted_when_it_has_work() {
        let mut gpu = gpu();
        let mut qmd = vec![0; 64];
        (qmd[12], qmd[13], qmd[14], qmd[18]) = (4, 1, 1, 0x30);
        let inline = |at: u32, qmd: &[u32]| {
            [send(1, 0xc6, &[0, (AT + at) >> 8]), send(1, 0xc8, qmd)].concat()
        };
        list(&mut gpu, 1, &[send(1, 0, &[0xc7c0]), inline(0x1000, &qmd)]);
        qmd[12] = 0;
        list(&mut gpu, 1, &[inline(0x1000, &qmd)]);
        assert_eq!((gpu.shared.counts.dispatches, gpu.shared.counts.empty), (1, 1));
        assert!(gpu.shared.unknown.is_empty());
    }

    #[test]
    fn what_is_not_understood_is_counted_by_name_and_stops_a_strict_run() {
        let wrong = [bind(), send(0, 0x3d8, &[0, 0]), send(5, 0x100, &[0]), send(0, 0, &[0x1234])];
        let mut gpu = gpu();
        list(&mut gpu, 1, &wrong);
        let unknown: Vec<_> = gpu.shared.unknown.into_iter().collect();
        assert_eq!(
            unknown,
            [
                ("Threed method 0x3d8 without a name".to_owned(), 1),
                ("Threed method 0x3d9 without a name".to_owned(), 1),
                ("methods on subchannel 5 without a class".to_owned(), 1),
                ("the class 0x1234".to_owned(), 1),
            ]
        );
        let mut gpu = self::gpu();
        gpu.shared.strict = true;
        list(&mut gpu, 1, &wrong);
        assert_eq!(gpu.shared.stopped.as_deref(), Some("Threed method 0x3d8 without a name"));
        assert_eq!(gpu.shared.unknown.len(), 1);
    }

    #[test]
    fn a_state_of_another_size_is_refused() {
        let mut gpu = gpu();
        for kind in (1..=7).chain([11]) {
            assert!(gpu.restore(kind, 1, &[0; 100]).is_err(), "{kind}");
        }
        assert!(gpu.restore(2, 9, &[0; 45196]).is_err());
        let mut state = vec![0; 9852];
        // The next method, how many values it needs, and what the first subchannel is bound to.
        state[0..2].copy_from_slice(&0x674_u16.to_le_bytes());
        state[8] = 2;
        let bound = (19 + 0x800 + 0x7f + 0x105) * 4;
        state[bound..bound + 4].copy_from_slice(&0xb197_u32.to_le_bytes());
        state[32] = 1;
        gpu.restore(1, 1, &state).unwrap();
        list(&mut gpu, 1, &[vec![1, 1]]);
        assert_eq!(gpu.shared.counts.clears, 2);
    }
}
