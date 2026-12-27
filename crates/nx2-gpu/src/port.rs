//! What the graphics processor does for the rest of the console.

use std::sync::Arc;
use std::time::Duration;

use nx2_types::{Fence, GpuVa, Id, PAddr};

use crate::device_ranges::DeviceRanges;
use crate::present_pacer::Display;
use crate::sparse_regions::SparseRegions;

/// A graphics address space, in the front end's table.
#[derive(Debug)]
pub struct SpaceKind;
/// A graphics address space.
pub type SpaceId = Id<SpaceKind>;

/// How memory is mapped for the graphics processor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MapFlags {
    /// The page kind: how the tiles of an image lie in memory. 0 is linear.
    pub kind: u8,
    /// Reads give zero and writes go nowhere, where nothing else is mapped.
    pub sparse: bool,
}

/// A command list that cannot be taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitError {
    /// There is no such channel.
    NoChannel,
    /// Its address space is gone.
    NoSpace,
}

/// How many syncpoints there are.
pub const SYNCPOINTS: u32 = 192;

/// Gets the number and the new value of a syncpoint.
pub type Watcher = Arc<dyn Fn(u32, u32) + Send + Sync>;

/// The counters that the processor and the graphics processor both wait on. Every method can be called from any thread.
pub trait Syncpoints: Send + Sync {
    /// Takes a free one, or `None` when all are used.
    fn allocate(&self) -> Option<u32>;
    /// Gives it back.
    fn free(&self, id: u32);
    /// Its value now.
    fn value(&self, id: u32) -> u32;
    /// Adds one. Fences can be raised with this from any thread, as for an image that is free again.
    fn increment(&self, id: u32);
    /// Calls `f` with the number and the new value of each increment, before anything that waits for it hears of it.
    /// One at a time for each syncpoint. `f` is short and does not wait. There is one place, and the graphics server has it.
    fn watch(&self, f: Option<Watcher>);
    /// Calls `f` once when the fence is reached, on the thread that reaches it, or now when it is already. `f` is short
    /// and does not wait. The number takes it back with [`Syncpoints::cancel`]. It is never used again, also for a call
    /// that was made at once.
    fn on_reached(&self, fence: Fence, f: Box<dyn FnOnce() + Send>) -> u64;
    /// Takes a call back. Whether it had not happened yet.
    fn cancel(&self, call: u64) -> bool;
}

/// One picture layer of a present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    /// Where the image is, in graphics addresses of `space`.
    pub address: GpuVa,
    /// Its address space.
    pub space: SpaceId,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Pixels from one row to the next.
    pub stride: u32,
    /// The display's number for its format.
    pub format: u32,
    /// The base-2 logarithm of the height of a block in GOBs (block-linear images).
    pub block_height_log2: u32,
    /// The part that is shown: left, top, right, bottom.
    pub crop: [u32; 4],
    /// It is shown upside down.
    pub flip_y: bool,
}

/// A picture to show.
pub struct Present {
    /// From back to front.
    pub layers: Vec<Layer>,
    /// It is ready when all are reached.
    pub fences: Vec<Fence>,
    /// How long after the picture before it is shown, at least. With 0 that is as soon as it is ready.
    pub interval: Duration,
    /// Called once the images can be written again, on any thread. It is always called, also for a picture that is never
    /// shown, and in the order of the presents.
    pub released: Box<dyn FnOnce() + Send>,
    /// Called with the time when the picture is first on the display, in ticks of the console's clock, on any thread.
    pub shown: Box<dyn FnOnce(u64) + Send>,
}

/// The graphics processor, as the services see it. No method waits for work to be done.
pub trait GpuPort: Send + Sync {
    /// The syncpoints.
    fn syncpoints(&self) -> Arc<dyn Syncpoints>;
    /// The sparse regions of the console: the services say what there is, and the renderer asks.
    fn sparse_regions(&self) -> Arc<SparseRegions>;
    /// The device addresses of the console, behind which sparse regions have their memory.
    fn device_ranges(&self) -> Arc<DeviceRanges>;
    /// A new address space of 2^`bits` bytes.
    fn create_space(&self, bits: u32) -> SpaceId;
    /// Takes it away. Work that was handed in is still done, and its number is not used again.
    fn destroy_space(&self, space: SpaceId);
    /// Maps memory, over whatever was there. In order with the command lists of all channels. With [`MapFlags::sparse`],
    /// `physical` means nothing. Else it is a device address: one below the end of memory is that place in memory, and another
    /// is in a range of [`GpuPort::device_ranges`].
    fn map(&self, space: SpaceId, at: GpuVa, physical: PAddr, size: u64, flags: MapFlags);
    /// Takes a mapping away, in order with the command lists. `sparse` leaves the range reserved, so that reads give zero.
    /// Without it the range is empty, also where it was sparse.
    fn unmap(&self, space: SpaceId, at: GpuVa, size: u64, sparse: bool);
    /// Has the pages of a sparse region at `device` show other memory, as far as `pieces` go, or nothing behind them, which
    /// reads as zero. In order with the command lists, as [`GpuPort::map`] is, and with no change to the mappings of the space.
    /// `publish`: what was drawn there goes to the memory that it showed until then.
    fn remap_tile(
        &self,
        space: SpaceId,
        device: u64,
        size: u64,
        pieces: Vec<(PAddr, u64)>,
        publish: bool,
    );
    /// Takes the memory behind a range of [`GpuPort::device_ranges`] away and frees the range, when all work that was handed in
    /// for the space before is done.
    fn release_range(&self, space: SpaceId, device: u64, size: u64);
    /// Puts the page of syncpoint values at `at`, read-only: a read of the 4 bytes at `4 * id` gives the value of that
    /// syncpoint at that time, and a semaphore acquire there waits for it. Writes do nothing. A space has one such page.
    fn map_syncpoints(&self, space: SpaceId, at: GpuVa);
    /// Changes the page kind of what is mapped in the range. In order with the command lists.
    fn set_kind(&self, space: SpaceId, at: GpuVa, size: u64, kind: u8);
    /// Calls `f` once all work and mapping that was handed in for the space before is done, on any thread. **Work can wait
    /// for what the game does later, so nothing that the game waits for may depend on this**, other than its own memory.
    /// A space that is taken away keeps this promise: `f` is called when its last work is done, or at once after that.
    fn after(&self, space: SpaceId, f: Box<dyn FnOnce() + Send>);
    /// Opens a channel, and returns its number.
    fn open_channel(&self, space: SpaceId) -> u32;
    /// Closes it. Work that was handed in is still done.
    fn close_channel(&self, channel: u32);
    /// Hands in command lists: GPFIFO entries as the driver writes them. They start when all of `wait` are reached. The words
    /// are copied at this call, since games write the next lists over those that they handed in. They are read again when the
    /// channel has stopped at a wait since, as a list can be written while its channel waits. Once they are done, each
    /// syncpoint in `raise` goes up by the number beside it, whatever other channels still do.
    fn submit(
        &self,
        channel: u32,
        entries: &[u64],
        wait: &[Fence],
        raise: &[(u32, u32)],
    ) -> Result<(), SubmitError>;
    /// Memory of 0x2000 bytes at `start` that the graphics processor can write is there now, or is gone. the upstream reference takes the
    /// second page of such memory for a mirror of the semaphores in the first, and writes each release to both
    /// (`Nx2AddSemaphoreRegion`, `Nx2RemoveSemaphoreRegion`).
    fn semaphore_region(&self, start: GpuVa, is_there: bool) {
        let _ = (start, is_there);
        crate::log::missing("semaphore regions (GpuPort::semaphore_region)");
    }
    /// Calls `f` when a channel cannot go on: its command list did something that is not allowed.
    fn on_channel_error(&self, channel: u32, f: Box<dyn FnOnce() + Send>);
    /// The graphics processor's time in nanoseconds, as its reports give it.
    fn time(&self) -> u64;
    /// Hands in a picture.
    fn present(&self, present: Present);
    /// The display: how often it refreshes, and what the player set.
    fn display(&self) -> Arc<Display>;
    /// Calls `f` at each refresh of the display, with the time in ticks of the console's clock.
    fn on_refresh(&self, f: Option<Arc<dyn Fn(u64) + Send + Sync>>);
}
