//! Stands in for the graphics processor until there is one. Its counters count, its address spaces have their mappings, and
//! the display refreshes. The first command list and the first picture end the run.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use nx2_gpu::{GpuPort, MapFlags, Present, SpaceId, SpaceKind, SubmitError, Syncpoints, Watcher};
use nx2_mem::PhysicalMemory;
use nx2_types::{COUNTER_HZ, Clock, Fence, GpuVa, PAddr, Table};

use crate::spaces::Space;
use crate::walk::{Job, Walk, list};

/// How many counters there are.
const COUNTERS: usize = nx2_gpu::SYNCPOINTS as usize;

/// How many words of a command list are shown.
const SHOWN: u64 = 32;

type Call = Box<dyn FnOnce() + Send>;
type Refresh = Arc<dyn Fn(u64) + Send + Sync>;

struct State {
    values: Vec<u32>,
    used: Vec<bool>,
    calls: BTreeMap<u64, (Fence, Call)>,
    next: u64,
    watcher: Option<Watcher>,
}

/// The counters.
pub struct Counters(Mutex<State>);

impl Counters {
    fn new() -> Self {
        let mut used = vec![false; COUNTERS];
        // 0 means none.
        used[0] = true;
        let values = vec![0; COUNTERS];
        Self(Mutex::new(State { values, used, calls: BTreeMap::new(), next: 0, watcher: None }))
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Syncpoints for Counters {
    fn allocate(&self) -> Option<u32> {
        let mut state = self.state();
        let id = state.used.iter().position(|&used| !used)?;
        state.used[id] = true;
        Some(id as u32)
    }
    fn free(&self, id: u32) {
        if let Some(used) = self.state().used.get_mut(id as usize) {
            *used = false;
        }
    }
    fn value(&self, id: u32) -> u32 {
        self.state().values.get(id as usize).copied().unwrap_or(0)
    }
    fn increment(&self, id: u32) {
        let mut state = self.state();
        let Some(value) = state.values.get_mut(id as usize) else { return };
        *value = value.wrapping_add(1);
        let value = *value;
        // Under the lock, so that the watcher hears of the values in their order.
        if let Some(watcher) = &state.watcher {
            watcher(id, value);
        }
        let reached = |_: &u64, call: &mut (Fence, Call)| call.0.id == id && call.0.reached(value);
        let calls: Vec<_> = state.calls.extract_if(.., reached).collect();
        drop(state);
        for (_, (_, call)) in calls {
            call();
        }
    }
    fn watch(&self, f: Option<Watcher>) {
        self.state().watcher = f;
    }
    fn on_reached(&self, fence: Fence, f: Call) -> u64 {
        let mut state = self.state();
        state.next += 1;
        let number = state.next;
        let value = state.values.get(fence.id as usize).copied().unwrap_or(0);
        if fence.reached(value) {
            drop(state);
            f();
        } else {
            state.calls.insert(number, (fence, f));
        }
        number
    }
    fn cancel(&self, call: u64) -> bool {
        self.state().calls.remove(&call).is_some()
    }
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
    refresh: Mutex<Option<Refresh>>,
    clock: Arc<dyn Clock>,
    memory: PhysicalMemory,
    tables: Mutex<Tables>,
    /// Goes through the command lists, when that is asked for. Without it the first one ends the run.
    pub walk: Option<Arc<Walk>>,
    /// The first call that needed one.
    pub wanted: Arc<OnceLock<String>>,
}

impl NoGpu {
    pub fn new(clock: Arc<dyn Clock>, memory: PhysicalMemory, walk: bool) -> Self {
        let counters = Arc::new(Counters::new());
        let start = || Walk::start(counters.clone(), memory.clone(), clock.clone());
        Self {
            walk: walk.then(start),
            clock,
            memory,
            tables: Mutex::default(),
            counters,
            refresh: Mutex::default(),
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

impl Drop for NoGpu {
    fn drop(&mut self) {
        if let Some(walk) = &self.walk {
            walk.stop();
        }
    }
}

impl GpuPort for NoGpu {
    fn syncpoints(&self) -> Arc<dyn Syncpoints> {
        self.counters.clone()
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
    fn set_kind(&self, space: SpaceId, at: GpuVa, size: u64, kind: u8) {
        self.change(space, |space| space.set_kind(at, size, kind));
    }
    fn map_syncpoints(&self, space: SpaceId, at: GpuVa) {
        self.change(space, |space| space.map_syncpoints(at));
    }
    fn after(&self, space: SpaceId, f: Call) {
        match &self.walk {
            Some(walk) => walk.after(space, f),
            // There is no work that it could be after.
            None => f(),
        }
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
        if let Some(walk) = &self.walk {
            walk.close(channel);
        }
    }
    fn submit(
        &self,
        channel: u32,
        entries: &[u64],
        wait: &[Fence],
        raise: &[(u32, u32)],
    ) -> Result<(), SubmitError> {
        let state = self.state();
        let space_id = *state.channels.get(&channel).ok_or(SubmitError::NoChannel)?;
        let space = state.spaces.get(&space_id).ok_or(SubmitError::NoSpace)?.clone();
        drop(state);
        if let Some(walk) = &self.walk {
            let (entries, wait, raise) = (entries.to_vec(), wait.to_vec(), raise.to_vec());
            walk.submit(channel, Job { space, space_id, entries, wait, raise });
            return Ok(());
        }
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
                let read = |at| self.memory.read::<u32>(at);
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
        match &self.walk {
            Some(walk) => walk.present(present),
            None => {
                self.end("present");
                (present.released)();
            }
        }
    }
    fn on_refresh(&self, f: Option<Refresh>) {
        // The thread of the one before ends when nothing has its function any more.
        let mut refresh = self.refresh.lock().unwrap_or_else(PoisonError::into_inner);
        *refresh = f;
        let Some(f) = &*refresh else { return };
        let (f, clock) = (Arc::downgrade(f), self.clock.clone());
        std::thread::spawn(move || {
            let start = Instant::now();
            for number in 1u32.. {
                let next = Duration::from_secs(1) * number / 60;
                std::thread::sleep(next.saturating_sub(start.elapsed()));
                let Some(f) = f.upgrade() else { return };
                f(clock.ticks());
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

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
        let gpu = NoGpu::new(Arc::new(Still), memory.clone(), false);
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

    #[test]
    fn a_fence_is_heard_once_and_after_the_watcher() {
        let counters = Counters::new();
        let id = counters.allocate().unwrap();
        assert_ne!(id, 0);
        let (seen, heard) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
        let watched = seen.clone();
        counters.watch(Some(Arc::new(move |_, value| watched.store(value, Ordering::Relaxed))));
        let call = |value| {
            let (seen, heard) = (seen.clone(), heard.clone());
            counters.on_reached(
                Fence { id, value },
                Box::new(move || {
                    assert!(seen.load(Ordering::Relaxed) >= value);
                    heard.fetch_add(1, Ordering::Relaxed);
                }),
            )
        };
        let (first, second, third) = (call(0), call(2), call(2));
        assert_eq!(heard.load(Ordering::Relaxed), 1);
        assert!(!counters.cancel(first) && counters.cancel(third));
        counters.increment(id);
        assert_eq!(heard.load(Ordering::Relaxed), 1);
        counters.increment(id);
        counters.increment(id);
        assert_eq!((heard.load(Ordering::Relaxed), counters.value(id)), (2, 3));
        assert!(!counters.cancel(second));
    }
}
