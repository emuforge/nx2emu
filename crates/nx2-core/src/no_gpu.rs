//! Stands in for the graphics processor until there is one. Its counters count, its address spaces have their mappings, and
//! the display refreshes. The first command list and the first picture end the run.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use nx2_gpu::{
    Counters, DeviceRanges, Display, GpuPort, MapFlags, Present, Refresh, SpaceId, SpaceKind,
    SparseRegions, SubmitError, Syncpoints,
};
use nx2_mem::PhysicalMemory;
use nx2_types::{COUNTER_HZ, Clock, Fence, GpuVa, PAddr, Table};

use crate::spaces::Space;

/// How many words of a command list are shown.
const SHOWN: u64 = 32;

type Call = Box<dyn FnOnce() + Send>;
type OnRefresh = Arc<dyn Fn(u64) + Send + Sync>;

/// The address and the number of words of a list.
const fn list(entry: u64) -> (u64, u64) {
    (entry & 0xff_ffff_fffc, entry >> 42 & 0x1f_ffff)
}

/// Address spaces, and the channels with theirs.
#[derive(Default)]
struct Tables {
    names: Table<SpaceKind>,
    spaces: HashMap<SpaceId, Arc<Mutex<Space>>>,
    channels: HashMap<u32, SpaceId>,
    next_channel: u32,
}

/// No graphics processor.
pub struct NoGpu {
    counters: Arc<Counters>,
    sparse_regions: Arc<SparseRegions>,
    device_ranges: Arc<DeviceRanges>,
    refresh: Refresh,
    display: Arc<Display>,
    clock: Arc<dyn Clock>,
    memory: PhysicalMemory,
    tables: Mutex<Tables>,
    /// The first call that needed one.
    pub wanted: Arc<OnceLock<String>>,
}

impl NoGpu {
    pub fn new(clock: Arc<dyn Clock>, memory: PhysicalMemory) -> Self {
        Self {
            clock,
            device_ranges: Arc::new(DeviceRanges::new(memory.size())),
            memory,
            tables: Mutex::default(),
            counters: Arc::default(),
            sparse_regions: Arc::default(),
            refresh: Refresh::default(),
            display: Arc::default(),
            wanted: Arc::default(),
        }
    }

    fn state(&self) -> MutexGuard<'_, Tables> {
        self.tables.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn change(&self, space: SpaceId, f: impl FnOnce(&mut Space)) {
        // At once, also when command lists wait. A game changes nothing that they still need.
        let space = self.state().spaces.get(&space).cloned();
        if let Some(space) = space {
            f(&mut space.lock().unwrap_or_else(PoisonError::into_inner));
        }
    }

    fn end(&self, call: &str) {
        let _ = self.wanted.set(format!("{call}: the graphics processor is not there yet"));
    }
}

impl GpuPort for NoGpu {
    fn syncpoints(&self) -> Arc<dyn Syncpoints> {
        self.counters.clone()
    }
    fn sparse_regions(&self) -> Arc<SparseRegions> {
        self.sparse_regions.clone()
    }
    fn device_ranges(&self) -> Arc<DeviceRanges> {
        self.device_ranges.clone()
    }
    fn create_space(&self, _bits: u32) -> SpaceId {
        let mut state = self.state();
        let id = state.names.insert(SpaceKind);
        state.spaces.insert(id, Arc::default());
        id
    }
    fn destroy_space(&self, space: SpaceId) {
        let mut state = self.state();
        state.names.remove(space);
        state.spaces.remove(&space);
    }
    fn map(&self, space: SpaceId, at: GpuVa, physical: PAddr, size: u64, flags: MapFlags) {
        self.change(space, |space| space.map(at, physical, size, flags));
    }
    fn unmap(&self, space: SpaceId, at: GpuVa, size: u64, sparse: bool) {
        self.change(space, |space| space.unmap(at, size, sparse));
    }
    fn remap_tile(&self, _: SpaceId, device: u64, size: u64, pieces: Vec<(PAddr, u64)>, _: bool) {
        self.device_ranges.unmap(device, size);
        let mut at = device;
        for (memory, length) in pieces {
            self.device_ranges.map(at, memory, length);
            at += length;
        }
    }
    fn release_range(&self, _: SpaceId, device: u64, size: u64) {
        self.device_ranges.unmap(device, size);
        self.device_ranges.free(device, size);
    }
    fn set_kind(&self, space: SpaceId, at: GpuVa, size: u64, kind: u8) {
        self.change(space, |space| space.set_kind(at, size, kind));
    }
    fn map_syncpoints(&self, space: SpaceId, at: GpuVa) {
        self.change(space, |space| space.map_syncpoints(at));
    }
    fn semaphore_region(&self, _: GpuVa, _: bool) {
        // Nothing releases a semaphore that would have to be mirrored.
    }
    fn after(&self, _: SpaceId, f: Call) {
        // There is no work that it could be after.
        f();
    }
    fn open_channel(&self, space: SpaceId) -> u32 {
        let mut state = self.state();
        state.next_channel += 1;
        let number = state.next_channel;
        state.channels.insert(number, space);
        number
    }
    fn close_channel(&self, channel: u32) {
        self.state().channels.remove(&channel);
    }
    fn submit(
        &self,
        channel: u32,
        entries: &[u64],
        wait: &[Fence],
        _raise: &[(u32, u32)],
    ) -> Result<(), SubmitError> {
        let state = self.state();
        let space_id = *state.channels.get(&channel).ok_or(SubmitError::NoChannel)?;
        let space = state.spaces.get(&space_id).ok_or(SubmitError::NoSpace)?.clone();
        drop(state);
        let space = space.lock().unwrap_or_else(PoisonError::into_inner);
        let mut what = format!(
            "command lists for channel {channel}: {} entries, {} fences to wait for",
            entries.len(),
            wait.len()
        );
        if let Some((at, size)) =
            entries.iter().map(|&entry| list(entry)).find(|(_, size)| *size > 0)
        {
            what += &format!(", the first list has {size} words at {at:#x}:");
            for n in 0..size.min(SHOWN) {
                // A place in a sparse region can have no memory.
                let read = |at: PAddr| {
                    let (place, _) = self.device_ranges.find(at.0, 4);
                    place.map_or(0, |place| self.memory.read::<u32>(place))
                };
                let word = space.word(GpuVa(at + n * 4), read, |id| self.counters.value(id));
                what += &word.map_or_else(|| " nothing".into(), |word| format!(" {word:08x}"));
            }
        }
        self.end(&what);
        Ok(())
    }
    fn on_channel_error(&self, _: u32, _: Call) {
        // No channel fails here.
    }
    fn time(&self) -> u64 {
        self.clock.ticks() * (1_000_000_000 / COUNTER_HZ)
    }
    fn present(&self, present: Present) {
        self.end("present");
        (present.released)();
    }
    fn display(&self) -> Arc<Display> {
        self.display.clone()
    }
    fn on_refresh(&self, f: Option<OnRefresh>) {
        self.refresh.set(f, self.clock.clone(), self.display.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Still;
    impl Clock for Still {
        fn ticks(&self) -> u64 {
            2
        }
        fn unix_seconds(&self) -> i64 {
            0
        }
    }

    #[test]
    fn a_command_list_ends_the_run_and_is_shown() {
        let memory = PhysicalMemory::new(0x10000);
        let gpu = NoGpu::new(Arc::new(Still), memory.clone());
        assert_eq!(gpu.time(), 64);
        let space = gpu.create_space(40);
        let channel = gpu.open_channel(space);
        // The list goes across two ranges, and past the second.
        gpu.map(space, GpuVa(0x1000), PAddr(0x3000), 0x1000, MapFlags::default());
        gpu.map(space, GpuVa(0x2000), PAddr(0x8000), 0x1000, MapFlags::default());
        gpu.unmap(space, GpuVa(0x2004), 0xffc, false);
        memory.write(PAddr(0x3ffc), 0x2001_0000u32);
        memory.write(PAddr(0x8000), 0xb197u32);
        assert_eq!(gpu.submit(channel + 1, &[], &[], &[]), Err(SubmitError::NoChannel));
        assert!(gpu.wanted.get().is_none());
        assert_eq!(gpu.submit(channel, &[0, 3 << 42 | 0x1ffc], &[], &[]), Ok(()));
        let shown = gpu.wanted.get().unwrap();
        assert!(shown.contains("2 entries, 0 fences"), "{shown}");
        assert!(shown.contains("3 words at 0x1ffc: 20010000 0000b197 nothing"), "{shown}");
        gpu.destroy_space(space);
        assert_ne!(gpu.create_space(40), space);
        assert_eq!(gpu.submit(channel, &[], &[], &[]), Err(SubmitError::NoSpace));
    }
}
