//! Stands in for the graphics processor until there is one. Its counters count, the display refreshes, and
//! everything else ends the run.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use nx2_gpu::{GpuPort, MapFlags, Present, SpaceId, SpaceKind, SubmitError, Syncpoints, Watcher};
use nx2_types::{Clock, Fence, GpuVa, PAddr, Table};

/// How many counters there are.
const COUNTERS: usize = nx2_gpu::SYNCPOINTS as usize;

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

/// No graphics processor.
pub struct NoGpu {
    counters: Arc<Counters>,
    refresh: Mutex<Option<Refresh>>,
    clock: Arc<dyn Clock>,
    /// The first call that needed one.
    pub wanted: Arc<OnceLock<String>>,
}

impl NoGpu {
    /// Counters, and nothing else.
    pub fn new(clock: Arc<dyn Clock>) -> Self {
        Self {
            clock,
            counters: Arc::new(Counters::new()),
            refresh: Mutex::default(),
            wanted: Arc::default(),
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
    fn create_space(&self, _bits: u32) -> SpaceId {
        self.end("create_space");
        Table::default().insert(SpaceKind)
    }
    fn destroy_space(&self, _space: SpaceId) {
        self.end("destroy_space");
    }
    fn map(&self, _: SpaceId, _: GpuVa, _: PAddr, _: u64, _: MapFlags) {
        self.end("map");
    }
    fn unmap(&self, _: SpaceId, _: GpuVa, _: u64, _: bool) {
        self.end("unmap");
    }
    fn set_kind(&self, _: SpaceId, _: GpuVa, _: u64, _: u8) {
        self.end("set_kind");
    }
    fn map_syncpoints(&self, _: SpaceId, _: GpuVa) {
        self.end("map_syncpoints");
    }
    fn after(&self, _: SpaceId, _: Call) {
        self.end("after");
    }
    fn open_channel(&self, _: SpaceId) -> u32 {
        self.end("open_channel");
        0
    }
    fn close_channel(&self, _: u32) {
        self.end("close_channel");
    }
    fn submit(&self, _: u32, _: &[u64], _: &[Fence]) -> Result<(), SubmitError> {
        self.end("submit");
        Err(SubmitError::NoChannel)
    }
    fn on_channel_error(&self, _: u32, _: Call) {
        self.end("on_channel_error");
    }
    fn time(&self) -> u64 {
        self.end("time");
        0
    }
    fn present(&self, _: Present) {
        self.end("present");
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
