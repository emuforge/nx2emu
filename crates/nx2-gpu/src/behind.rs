//! What reads memory in order with the work of a renderer that is not written after the reference's: compute launches, whose words
//! can come from commands before them, and semaphores that count. It runs on the renderer's side, so that the front end does
//! not wait for what is read.

use std::ops::Range;

use nx2_types::{GpuVa, PAddr};

use crate::gpu::Counts;
use crate::native_qmd::{Descriptor, Host, NativeQmdScheduler, reduce};
use crate::renderer::{Dirty, Dispatch, EngineState, Query, QueryKind, Renderer};
use crate::space::{Memory, Space};
use crate::state::{Bound, GpuMemory, Source, State};

/// A payload for memory once the work before it is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Payload {
    pub at: u64,
    pub value: u64,
    /// One, two or four words. Four are the payload and the time.
    pub size: usize,
    /// How it goes together with the value in memory, and whether both have a sign.
    pub reduction: Option<(u32, bool)>,
    /// Who writes it, for what is not understood.
    pub who: &'static str,
}

/// How much was done, and what was not understood. The front end adds it to its own.
#[derive(Debug, Default)]
pub(crate) struct Notes {
    pub counts: Counts,
    pub unknown: Vec<String>,
}

/// Launches, and what they need.
#[derive(Default)]
pub(crate) struct Behind {
    pub launches: NativeQmdScheduler,
    pub notes: Notes,
}

/// Reads memory as the commands after this would see it. `false` when a part is not mapped.
pub(crate) fn read(
    renderer: &mut dyn Renderer,
    memory: &Memory,
    space: &Space,
    at: u64,
    out: &mut [u8],
) -> bool {
    let is_mapped = memory.read(space, GpuVa(at), out);
    let size = out.len();
    memory.parts(space, GpuVa(at), size, |place, part: Range<usize>| {
        let out = &mut out[part];
        if !renderer.latest(place, out) {
            renderer.flush(place, out.len() as u64);
            memory.physical.copy_out(place, out);
        }
    });
    is_mapped
}

/// Where a payload goes, or what is wrong with that. `None` for a sparse range, where writes go nowhere.
pub(crate) fn place(
    memory: &Memory,
    space: Option<&Space>,
    at: u64,
    size: usize,
    who: &str,
) -> Result<Option<PAddr>, String> {
    match space.and_then(|space| memory.find(space, GpuVa(at))) {
        Some((Some(address), left, _)) if left >= size as u64 * 4 => Ok(Some(address)),
        Some((None, ..)) => Ok(None),
        Some(_) => Err(format!("{who} lies across two mappings")),
        None => Err(unmapped(at, who)),
    }
}

/// What to say of a write that goes nowhere.
pub(crate) fn unmapped(at: u64, who: &str) -> String {
    let place = if at == 0 { "to address 0" } else { "where nothing is mapped" };
    format!("{who} writes {place}")
}

/// The query for a payload.
pub(crate) const fn query(address: PAddr, kind: QueryKind, payload: u64, size: usize) -> Query {
    let (timestamp, size) = (size == 4, if size == 1 { 4 } else { 8 });
    Query { kind, address, payload, timestamp, size }
}

impl Behind {
    /// Writes a payload, after all work before it. Whether there is a place for it.
    pub fn release(
        &mut self,
        renderer: &mut dyn Renderer,
        memory: &Memory,
        space: Option<&Space>,
        payload: &Payload,
    ) -> bool {
        let Payload { at, mut value, size, reduction, who } = *payload;
        if let (Some((way, signed)), Some(space)) = (reduction, space) {
            let (wide, mut old) = (size == 2, [0; 8]);
            read(renderer, memory, space, at, &mut old[..if wide { 8 } else { 4 }]);
            value = reduce(way, signed, u64::from_le_bytes(old), value, wide);
        }
        self.notes.counts.releases += 1;
        match place(memory, space, at, size, who) {
            Ok(Some(address)) => renderer.query(&query(address, QueryKind::Payload, value, size)),
            Ok(None) => {}
            Err(why) => {
                self.notes.unknown.push(why);
                return false;
            }
        }
        true
    }

    /// Does an action on the launch at an address, with the state of the compute engine.
    pub fn signal(
        &mut self,
        renderer: &mut dyn Renderer,
        state: &State<'_>,
        at: u64,
        argument: u32,
    ) {
        let mut launches = std::mem::take(&mut self.launches);
        let error = launches.signal(at, argument, &mut Launcher { behind: self, renderer, state });
        self.notes.unknown.extend(error.map(|error| format!("a compute launch: {error}")));
        self.launches = launches;
    }
}

struct Launcher<'a> {
    behind: &'a mut Behind,
    renderer: &'a mut dyn Renderer,
    state: &'a State<'a>,
}

impl Host for Launcher<'_> {
    fn read(&mut self, address: u64) -> Option<Descriptor> {
        let mut bytes = [0; 256];
        let GpuMemory { memory, space, .. } = self.state.gpu_memory;
        if !read(self.renderer, memory, space?, address, &mut bytes) {
            return None;
        }
        let words = bytes.as_chunks::<4>().0;
        Some(std::array::from_fn(|index| u32::from_le_bytes(words[index])))
    }
    fn dispatch(&mut self, qmd: &Descriptor) -> bool {
        self.behind.notes.counts.dispatches += 1;
        let mut dirty = Dirty::ALL;
        let source = Source::Mirror {
            registers: self.state.registers(),
            dirty: &mut dirty,
            bound: Bound::Compute(qmd),
            root_tables: None,
        };
        let GpuMemory { number, space, memory, .. } = self.state.gpu_memory;
        let mut state = State::new(source, GpuMemory { number, space, memory, caching: None });
        self.renderer.dispatch(&mut state, &Dispatch { qmd });
        true
    }
    fn empty(&mut self) {
        self.behind.notes.counts.empty += 1;
    }
    fn release(&mut self, address: u64, payload: u32, flags: u32) -> bool {
        // As `Context::release` of kepler_compute.rs.
        let four_words = flags >> 30 == 0;
        let reduction = if flags & 1 << 26 != 0 {
            Some((flags >> 20 & 7, flags >> 24 & 1 != 0))
        } else if !four_words && flags & 1 << 19 != 0 {
            // The larger one, without a sign.
            Some((2, false))
        } else {
            None
        };
        let payload = Payload {
            at: address,
            value: payload.into(),
            size: if four_words { 4 } else { 1 },
            reduction,
            who: "a compute launch's release",
        };
        let GpuMemory { memory, space, .. } = self.state.gpu_memory;
        self.behind.release(self.renderer, memory, space, &payload)
    }
}
