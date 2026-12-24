//! A renderer that draws nothing and writes down what it is asked. The front end is tested with it.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

use nx2_types::{COUNTER_HZ, Clock, Fence, PAddr};

use crate::port::Layer;
use crate::renderer::{
    Clear, Copy2d, Dirty, Dispatch, Draw, DrawKind, EngineState, Frame, Query, QueryKind, Renderer,
};

/// One call, as it can be compared between two runs. `state` is a hash of all registers.
#[derive(Clone, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "as in Renderer")]
pub enum Call {
    Draw {
        kind: DrawKind,
        topology: u32,
        first_instance: u32,
        instances: u32,
        dirty: Dirty,
        state: u64,
    },
    Clear {
        clear: Clear,
        state: u64,
    },
    Dispatch {
        qmd: Vec<u32>,
        state: u64,
    },
    Copy {
        copy: Copy2d,
        state: u64,
    },
    InlineWrite {
        at: PAddr,
        size: usize,
    },
    Query(Query),
    ResetCounter(QueryKind),
    Fence,
    WaitForIdle,
    Submit,
    Flush {
        at: PAddr,
        size: u64,
    },
    Invalidate {
        at: PAddr,
        size: u64,
    },
    Present {
        layers: Vec<Layer>,
    },
}

/// Hands each [`Call`] to a function. Payloads are written and fences are reached at once. Counters read 1, so that what
/// is drawn only when something passed is there, and times only count up.
pub struct NullRenderer<F> {
    memory: nx2_mem::PhysicalMemory,
    record: F,
    clock: u64,
    time: Option<Arc<dyn Clock>>,
    /// Where it says that memory is not up to date, for tests.
    pub(crate) newer: Vec<Range<u64>>,
}

impl<F: FnMut(Call) + Send> NullRenderer<F> {
    /// One that writes payloads and inline data to `memory` and gives each call to `record`.
    pub fn new(memory: nx2_mem::PhysicalMemory, record: F) -> Self {
        Self { memory, record, clock: 0, time: None, newer: Vec::new() }
    }

    /// With the console's time in place of one that only counts up.
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.time = Some(clock);
        self
    }
}

fn hash(state: &dyn EngineState) -> u64 {
    let mut hasher = DefaultHasher::new();
    state.registers().hash(&mut hasher);
    hasher.finish()
}

impl<F: FnMut(Call) + Send> Renderer for NullRenderer<F> {
    fn draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>) {
        let dirty = state.take_dirty();
        let Draw { kind, topology, first_instance, instances, .. } = *draw;
        (self.record)(Call::Draw {
            kind,
            topology,
            first_instance,
            instances,
            dirty,
            state: hash(state),
        });
    }
    fn clear(&mut self, state: &mut dyn EngineState, clear: &Clear) {
        (self.record)(Call::Clear { clear: *clear, state: hash(state) });
    }
    fn dispatch(&mut self, state: &mut dyn EngineState, dispatch: &Dispatch<'_>) {
        (self.record)(Call::Dispatch { qmd: dispatch.qmd.to_vec(), state: hash(state) });
    }
    fn copy(&mut self, state: &mut dyn EngineState, copy: Copy2d) -> bool {
        (self.record)(Call::Copy { copy, state: hash(state) });
        false
    }
    fn inline_write(&mut self, at: PAddr, data: &[u8]) {
        self.memory.copy_in(at, data);
        (self.record)(Call::InlineWrite { at, size: data.len() });
    }
    fn query(&mut self, query: &Query) {
        self.clock = match &self.time {
            Some(clock) => clock.ticks() * (1_000_000_000 / COUNTER_HZ),
            None => self.clock + 1,
        };
        let value = match query.kind {
            QueryKind::Payload => query.payload,
            QueryKind::Timestamp => self.clock,
            QueryKind::SamplesPassed | QueryKind::Primitives(_) => 1,
        };
        let size = usize::from(query.size).min(8);
        self.memory.copy_in(query.address, &value.to_le_bytes()[..size]);
        if query.timestamp {
            self.memory.copy_in(query.address.add(8), &self.clock.to_le_bytes());
        }
        (self.record)(Call::Query(*query));
    }
    fn reset_counter(&mut self, counter: QueryKind) {
        (self.record)(Call::ResetCounter(counter));
    }
    fn fence(&mut self, done: Box<dyn FnOnce() + Send>) {
        (self.record)(Call::Fence);
        done();
    }
    fn wait_for_idle(&mut self) {
        (self.record)(Call::WaitForIdle);
    }
    fn submit(&mut self) {
        (self.record)(Call::Submit);
    }
    fn latest(&mut self, _at: PAddr, _out: &mut [u8]) -> bool {
        false
    }
    fn newer(&mut self) -> Vec<Range<u64>> {
        self.newer.clone()
    }
    fn flush(&mut self, at: PAddr, size: u64) {
        (self.record)(Call::Flush { at, size });
    }
    fn invalidate(&mut self, at: PAddr, size: u64) {
        (self.record)(Call::Invalidate { at, size });
    }
    fn present(
        &mut self,
        layers: &[Layer],
        _fences: &[Fence],
        _translate: &dyn Fn(&Layer) -> Option<PAddr>,
    ) {
        (self.record)(Call::Present { layers: layers.to_vec() });
    }
    fn read_frame(&mut self) -> Option<Frame> {
        None
    }
}
