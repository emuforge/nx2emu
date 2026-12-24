//! The syncpoints' counters.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use nx2_types::Fence;

use crate::port::{SYNCPOINTS, Syncpoints, Watcher};

type Call = Box<dyn FnOnce() + Send>;

struct State {
    values: Vec<u32>,
    used: Vec<bool>,
    calls: BTreeMap<u64, (Fence, Call)>,
    next: u64,
    watcher: Option<Watcher>,
}

/// The counters in memory of the host.
pub struct Counters(Mutex<State>);

impl Default for Counters {
    fn default() -> Self {
        Self::new(&[])
    }
}

impl Counters {
    /// With the first values, and zero for the rest.
    #[must_use]
    pub fn new(first: &[u32]) -> Self {
        let count = SYNCPOINTS as usize;
        let mut used = vec![false; count];
        // 0 means none.
        used[0] = true;
        let mut values = first[..first.len().min(count)].to_vec();
        values.resize(count, 0);
        let (calls, next, watcher) = (BTreeMap::new(), 0, None);
        Self(Mutex::new(State { values, used, calls, next, watcher }))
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
