//! What reads memory in order with the renderer's work: compute launches, whose words can come from commands before them, and
//! semaphores that count. It runs on the renderer's side, so that the front end does not wait for what is read.

use std::ops::Range;

use nx2_mem::PhysicalMemory;
use nx2_types::{GpuVa, PAddr};

use crate::gpu::Counts;
use crate::qmd::{self, Launches, Release, Words, reduce};
use crate::renderer::{Dirty, Dispatch, Query, QueryKind, Renderer};
use crate::space::{Memory, Space};
use crate::state::{Bound, State};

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
    pub launches: Launches,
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

/// Bytes that are not in memory yet, with their place.
pub(crate) type Patch = (PAddr, Vec<u8>);

/// Has the card's bytes of these ranges in memory. What waits for more than that comes back.
pub(crate) fn fetch(
    renderer: &mut dyn Renderer,
    memory: &PhysicalMemory,
    ranges: &[(PAddr, usize)],
) -> Vec<Patch> {
    let mut patches = Vec::new();
    let (mut now, mut latest) = (Vec::new(), Vec::new());
    for &(at, size) in ranges {
        now.clear();
        latest.clear();
        now.resize(size, 0);
        latest.resize(size, 0);
        if !renderer.latest(at, &mut latest) {
            renderer.flush(at, size as u64);
            continue;
        }
        memory.copy_out(at, &mut now);
        if now != latest {
            patches.push((at, latest.clone()));
        }
    }
    patches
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
    /// Writes a payload, after all work before it.
    pub fn release(
        &mut self,
        renderer: &mut dyn Renderer,
        memory: &Memory,
        space: Option<&Space>,
        payload: &Payload,
    ) {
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
            Err(why) => self.notes.unknown.push(why),
        }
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
        launches.signal(at, argument, &mut Host { behind: self, renderer, state });
        self.launches = launches;
    }
}

struct Host<'a> {
    behind: &'a mut Behind,
    renderer: &'a mut dyn Renderer,
    state: &'a State<'a>,
}

impl qmd::Host for Host<'_> {
    fn read(&mut self, address: u64) -> Option<Words> {
        let mut bytes = [0; 256];
        if !read(self.renderer, self.state.memory, self.state.space?, address, &mut bytes) {
            return None;
        }
        let words = bytes.as_chunks::<4>().0;
        Some(std::array::from_fn(|index| u32::from_le_bytes(words[index])))
    }
    fn launch(&mut self, words: &Words, work: bool) {
        if !work {
            self.behind.notes.counts.empty += 1;
            return;
        }
        self.behind.notes.counts.dispatches += 1;
        let mut dirty = Dirty::ALL;
        let State { registers, number, space, memory, .. } = *self.state;
        let bound = Bound::Compute(words);
        let mut state =
            State { registers, dirty: &mut dirty, bound, root_tables: None, number, space, memory };
        self.renderer.dispatch(&mut state, &Dispatch { qmd: words });
    }
    fn release(&mut self, it: Release) {
        let payload = Payload {
            at: it.address,
            value: it.payload.into(),
            size: if it.long { 4 } else { 1 },
            reduction: it.reduction,
            who: "a compute launch's release",
        };
        self.behind.release(self.renderer, self.state.memory, self.state.space, &payload);
    }
    fn unknown(&mut self, what: String) {
        self.behind.notes.unknown.push(what);
    }
}
