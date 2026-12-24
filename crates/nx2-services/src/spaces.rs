//! Graphics address spaces and the game's memory in them: what the graphics processor's session and the driver share.
//!
//! The session gives an address space a number (33), and the driver makes one (`AllocAsEx`). No value that ties the two
//! together is known, so the first number goes with the first space, and so on. That is a guess.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::{Arc, Mutex};

use nx2_gpu::{GpuPort, MapFlags, SpaceId};
use nx2_kernel::ipc::Signal;
use nx2_mem::{AddressSpace, PhysicalMemory};
use nx2_types::{GpuVa, PAddr, ResultCode, VAddr};

use crate::saves::lock;
use crate::sparse::{Released, Source, SparseMemory};

/// Graphics addresses that a game may use.
pub(crate) const FIRST: u64 = 0x800_0000;
pub(crate) const END: u64 = 0xc0_0000_0000;
const PAGE: u64 = 0x1000;
/// Numbers of spaces, and pieces of memory, that can be there at a time.
const MOST_SPACES: usize = 256;
const MOST_MEMORIES: usize = 0x1_0000;

/// The kernel's codes. Which ones the graphics server has is not known.
pub(crate) mod codes {
    use nx2_types::ResultCode;

    pub const BAD_SIZE: ResultCode = ResultCode::new(1, 101);
    pub const BAD_ADDRESS: ResultCode = ResultCode::new(1, 102);
    pub const NO_ROOM: ResultCode = ResultCode::new(1, 103);
    pub const NOT_MAPPED: ResultCode = ResultCode::new(1, 106);
    pub const NOT_THERE: ResultCode = ResultCode::new(1, 121);
}

/// Memory of the game that the graphics processor may be given.
struct Memory {
    /// Where it was in main memory when the game named it. A page that the game maps there later is not a part of it.
    pieces: Vec<(PAddr, u64)>,
    size: u64,
    /// Every space that it was ever mapped in. One that no longer has it, or that is gone, can still have work that uses it.
    spaces: Vec<SpaceId>,
    hold: Hold,
}

/// While it is there, nobody else gets the pages.
pub(crate) type Hold = Arc<dyn Send + Sync>;

/// A part of a memory in a space.
#[derive(Clone, Copy)]
struct Map {
    end: u64,
    memory: u32,
    /// Where the part starts in the memory.
    offset: u64,
}

#[derive(Default)]
struct Space {
    id: Option<SpaceId>,
    /// What is mapped, by first address.
    maps: BTreeMap<u64, Map>,
    /// Ranges that read as zero where nothing is mapped: first address and end.
    regions: BTreeMap<u64, u64>,
}

impl Space {
    /// The regions that have a part of the range.
    fn regions(&self, range: &Range<u64>) -> Vec<Range<u64>> {
        let all = self.regions.iter().map(|(start, end)| *start..*end);
        all.filter(|region| region.start < range.end && range.start < region.end).collect()
    }

    /// Empties a range for the graphics processor. What is in a region reads as zero from then on.
    fn empty(&self, gpu: &dyn GpuPort, range: &Range<u64>) {
        let id = self.id.expect("only a space with one has something mapped");
        let unmap = |from: u64, to: u64, sparse| {
            if from < to {
                gpu.unmap(id, GpuVa(from), to - from, sparse);
            }
        };
        let mut at = range.start;
        for region in self.regions(range) {
            unmap(at, region.start, false);
            at = region.end.min(range.end);
            unmap(region.start.max(range.start), at, true);
        }
        unmap(at, range.end, false);
    }

    /// The parts of a range where nothing is mapped.
    fn holes(&self, range: &Range<u64>) -> Vec<Range<u64>> {
        let before = self.maps.range(..range.start).next_back();
        let mut at = before.map_or(range.start, |(_, map)| map.end.max(range.start));
        let mut holes = Vec::new();
        for (start, map) in self.maps.range(range.clone()) {
            if at < *start {
                holes.push(at..*start);
            }
            at = map.end;
        }
        if at < range.end {
            holes.push(at..range.end);
        }
        holes
    }

    /// Takes a range out of what is mapped.
    fn cut(&mut self, range: &Range<u64>) {
        let before = self.maps.range(..range.start).next_back().map(|(start, _)| *start);
        let inside = self.maps.range(range.clone()).map(|(start, _)| *start);
        for start in before.into_iter().chain(inside).collect::<Vec<_>>() {
            let map = self.maps[&start];
            if map.end <= range.start {
                continue;
            }
            self.maps.remove(&start);
            if start < range.start {
                self.maps.insert(start, Map { end: range.start, ..map });
            }
            if map.end > range.end {
                let offset = map.offset + (range.end - start);
                self.maps.insert(range.end, Map { offset, ..map });
            }
        }
    }
}

#[derive(Default)]
struct State {
    spaces: BTreeMap<u32, Space>,
    last_space: u32,
    /// Spaces of the driver that have no number yet.
    unnamed: VecDeque<SpaceId>,
    memories: BTreeMap<u32, Memory>,
    last_memory: u32,
}

impl State {
    fn space(&mut self, number: u32) -> Result<(SpaceId, &mut Space), ResultCode> {
        let space = self.spaces.get_mut(&number).ok_or(codes::NOT_THERE)?;
        Ok((space.id.ok_or(codes::NOT_THERE)?, space))
    }
}

/// Where memory of a game is in main memory, from its first to its last address.
pub(crate) fn pieces(
    caller: &AddressSpace,
    first: u64,
    last: u64,
) -> Result<Vec<(PAddr, u64)>, ResultCode> {
    let mut pieces: Vec<(PAddr, u64)> = Vec::new();
    for at in pages(first, last)?.step_by(PAGE as usize) {
        let page = caller.translate(VAddr(at)).ok_or(codes::NOT_MAPPED)?;
        match pieces.last_mut() {
            Some((start, length)) if start.0 + *length == page.0 => *length += PAGE,
            _ => pieces.push((page, PAGE)),
        }
    }
    Ok(pieces)
}

/// The part of the pieces from `skip` on, `left` bytes long.
fn parts(pieces: &[(PAddr, u64)], mut skip: u64, mut left: u64) -> Vec<(PAddr, u64)> {
    let mut parts = Vec::new();
    for (start, length) in pieces {
        let part = length.saturating_sub(skip).min(left);
        if part != 0 {
            parts.push((start.add(skip), part));
        }
        skip = skip.saturating_sub(*length);
        left -= part;
    }
    parts
}

/// The end of a memory: when the last space is done with it, its pages are free, and then the game hears of it.
struct Last {
    done: Arc<dyn Signal>,
    hold: Option<Hold>,
}

impl Drop for Last {
    fn drop(&mut self) {
        self.hold = None;
        self.done.signal();
    }
}

/// All spaces of the machine.
pub(crate) struct Spaces {
    pub gpu: Arc<dyn GpuPort>,
    /// Its lock is taken after that of `state`.
    sparse: Arc<SparseMemory>,
    state: Mutex<State>,
}

/// The range from its first and its last address.
fn pages(first: u64, last: u64) -> Result<Range<u64>, ResultCode> {
    let end = last.checked_add(1).filter(|end| *end > first).ok_or(codes::BAD_SIZE)?;
    if !first.is_multiple_of(PAGE) {
        return Err(codes::BAD_ADDRESS);
    }
    if end.is_multiple_of(PAGE) { Ok(first..end) } else { Err(codes::BAD_SIZE) }
}

fn graphics_pages(first: u64, last: u64) -> Result<Range<u64>, ResultCode> {
    pages(first, last).and_then(|r| if r.end > END { Err(codes::BAD_ADDRESS) } else { Ok(r) })
}

impl Spaces {
    pub fn new(gpu: Arc<dyn GpuPort>) -> Self {
        Self { sparse: SparseMemory::new(gpu.clone()), gpu, state: Mutex::default() }
    }

    /// A number for an address space, whose first is 1.
    pub fn number(&self) -> Result<u32, ResultCode> {
        let state = &mut *lock(&self.state);
        if state.spaces.len() >= MOST_SPACES {
            return Err(codes::NO_ROOM);
        }
        state.last_space += 1;
        let space = Space { id: state.unnamed.pop_front(), ..Space::default() };
        state.spaces.insert(state.last_space, space);
        Ok(state.last_space)
    }

    /// Makes a space of 2^`bits` bytes for the driver.
    pub fn create(&self, bits: u32) -> SpaceId {
        let id = self.gpu.create_space(bits);
        let state = &mut *lock(&self.state);
        match state.spaces.values_mut().find(|space| space.id.is_none()) {
            Some(space) => space.id = Some(id),
            None => state.unnamed.push_back(id),
        }
        id
    }

    pub fn destroy(&self, id: SpaceId) {
        let state = &mut *lock(&self.state);
        state.spaces.retain(|_, space| space.id != Some(id));
        state.unnamed.retain(|space| *space != id);
        self.sparse.destroy_space(id);
        self.gpu.destroy_space(id);
    }

    /// Gives a handle to memory of a game.
    pub fn add_memory(&self, pieces: Vec<(PAddr, u64)>, hold: Hold) -> Result<u32, ResultCode> {
        let size = pieces.iter().map(|(_, length)| length).sum();
        let state = &mut *lock(&self.state);
        if state.memories.len() >= MOST_MEMORIES {
            return Err(codes::NO_ROOM);
        }
        state.last_memory = state.last_memory.checked_add(1).ok_or(codes::NO_ROOM)?;
        let memory = Memory { pieces, size, spaces: Vec::new(), hold };
        state.memories.insert(state.last_memory, memory);
        Ok(state.last_memory)
    }

    /// Takes the memory out of all spaces, and signals when no work that was handed in before can use it any more.
    pub fn remove_memory(&self, handle: u32, done: Arc<dyn Signal>) -> Result<(), ResultCode> {
        let state = &mut *lock(&self.state);
        let memory = state.memories.remove(&handle).ok_or(codes::NOT_THERE)?;
        for id in &memory.spaces {
            let Some(space) = state.spaces.values_mut().find(|space| space.id == Some(*id)) else {
                continue;
            };
            let maps = std::mem::take(&mut space.maps);
            let (gone, kept) = maps.into_iter().partition(|(_, map)| map.memory == handle);
            space.maps = kept;
            let gone: BTreeMap<u64, Map> = gone;
            gone.iter().for_each(|(start, map)| space.empty(&*self.gpu, &(*start..map.end)));
        }
        let last = Arc::new(Last { done, hold: Some(memory.hold) });
        for id in memory.spaces {
            let last = last.clone();
            self.gpu.after(id, Box::new(move || drop(last)));
        }
        Ok(())
    }

    /// Maps a part of the memory. Work that is handed in later sees it.
    pub fn map(
        &self,
        space: u32,
        range: (u64, u64),
        handle: u32,
        place: (u64, u8),
    ) -> Result<(), ResultCode> {
        self.map_with(space, range, handle, place, false)
    }

    /// The same as a tile of the region that it is in (216).
    pub fn map_tile(
        &self,
        space: u32,
        range: (u64, u64),
        handle: u32,
        place: (u64, u8),
    ) -> Result<(), ResultCode> {
        self.map_with(space, range, handle, place, true)
    }

    fn map_with(
        &self,
        space: u32,
        (first, last): (u64, u64),
        handle: u32,
        (offset, kind): (u64, u8),
        is_tile: bool,
    ) -> Result<(), ResultCode> {
        let range = graphics_pages(first, last)?;
        let size = range.end - range.start;
        let state = &mut *lock(&self.state);
        let (id, _) = state.space(space)?;
        let memory = state.memories.get_mut(&handle).ok_or(codes::NOT_THERE)?;
        if !offset.is_multiple_of(PAGE) {
            return Err(codes::BAD_ADDRESS);
        }
        if offset.checked_add(size).is_none_or(|end| end > memory.size) {
            return Err(codes::BAD_SIZE);
        }
        if !memory.spaces.contains(&id) {
            memory.spaces.push(id);
        }
        let parts = parts(&memory.pieces, offset, size);
        let (_, space) = state.space(space)?;
        if is_tile {
            let Released { blocks, backings } = self.sparse.map_tiles(id, &range);
            for hole in blocks.iter().flat_map(|block| space.holes(block)) {
                self.gpu.unmap(id, GpuVa(hole.start), hole.end - hole.start, true);
            }
            self.sparse.free_backings(id, backings);
        }
        space.cut(&range);
        space.maps.insert(range.start, Map { end: range.end, memory: handle, offset });
        let mut at = GpuVa(range.start);
        for (start, length) in parts {
            self.gpu.map(id, at, start, length, MapFlags { kind, sparse: false });
            at = at.add(length);
        }
        Ok(())
    }

    /// Takes away what is mapped in a range.
    pub fn unmap(&self, space: u32, (first, last): (u64, u64)) -> Result<(), ResultCode> {
        let range = graphics_pages(first, last)?;
        let state = &mut *lock(&self.state);
        let (_, space) = state.space(space)?;
        space.cut(&range);
        space.empty(&*self.gpu, &range);
        Ok(())
    }

    /// The same for tiles of the region that the range is in (216).
    pub fn unmap_tile(&self, space: u32, range: (u64, u64)) -> Result<(), ResultCode> {
        self.unmap(space, range)?;
        let (id, _) = lock(&self.state).space(space)?;
        self.sparse.unmap_tiles(id, &graphics_pages(range.0, range.1)?);
        Ok(())
    }

    /// Signals when no work that was handed in before can use what was mapped then.
    pub fn settle(&self, space: u32, done: Arc<dyn Signal>) -> Result<(), ResultCode> {
        let (id, _) = lock(&self.state).space(space)?;
        self.gpu.after(id, Box::new(move || done.signal()));
        Ok(())
    }

    /// Makes a region, which reads as zero where nothing is mapped. It replaces those that it touches. What the graphics
    /// processor writes there before the game maps memory gets some from `source`. `gpu_only`: the game did not ask for a
    /// sparse one.
    pub fn add_region(
        &self,
        space: u32,
        (first, last): (u64, u64),
        gpu_only: bool,
        source: Source,
    ) -> Result<(), ResultCode> {
        let range = graphics_pages(first, last)?;
        let state = &mut *lock(&self.state);
        let (id, space) = state.space(space)?;
        for old in space.regions(&range) {
            space.regions.remove(&old.start);
            space.cut(&old);
            space.empty(&*self.gpu, &old);
            self.sparse.destroy_region(old.start);
        }
        space.cut(&range);
        space.regions.insert(range.start, range.end);
        let flags = MapFlags { sparse: true, ..MapFlags::default() };
        self.gpu.map(id, GpuVa(range.start), PAddr(0), range.end - range.start, flags);
        self.sparse.create_region(id, &range, gpu_only, source);
        Ok(())
    }

    /// Takes a region away, and all that is mapped in it.
    pub fn remove_region(&self, space: u32, (first, last): (u64, u64)) -> Result<(), ResultCode> {
        let range = graphics_pages(first, last)?;
        let state = &mut *lock(&self.state);
        let (_, space) = state.space(space)?;
        if space.regions.get(&range.start) != Some(&range.end) {
            return Err(codes::NOT_THERE);
        }
        space.regions.remove(&range.start);
        space.cut(&range);
        space.empty(&*self.gpu, &range);
        self.sparse.destroy_region(range.start);
        Ok(())
    }

    /// Where a part of the memory is.
    pub fn part(
        &self,
        handle: u32,
        offset: u64,
        size: u64,
    ) -> Result<Vec<(PAddr, u64)>, ResultCode> {
        if size == 0 || !self.has(handle, offset, size) {
            return Err(if self.has(handle, 0, 0) { codes::BAD_SIZE } else { codes::NOT_THERE });
        }
        let state = lock(&self.state);
        let memory = state.memories.get(&handle).ok_or(codes::NOT_THERE)?;
        Ok(parts(&memory.pieces, offset, size))
    }

    /// Where a part of some pieces of memory is mapped in one go, in one space or in any. The first such place.
    pub fn find(
        &self,
        number: Option<u32>,
        pieces: &[(PAddr, u64)],
        offset: u64,
        size: u64,
    ) -> Option<(SpaceId, GpuVa, Hold)> {
        let wanted = parts(pieces, offset, size);
        let (first, _) = *wanted.first()?;
        if wanted.iter().map(|(_, length)| length).sum::<u64>() != size {
            return None;
        }
        let state = lock(&self.state);
        let spaces = state.spaces.iter().filter(|(n, _)| number.is_none_or(|wanted| wanted == **n));
        for (id, space) in spaces.filter_map(|(_, space)| Some((space.id?, space))) {
            for (start, map) in &space.maps {
                let Some(memory) = state.memories.get(&map.memory) else { continue };
                // Where the first byte is in that memory.
                let mut at = 0;
                for (piece, length) in &memory.pieces {
                    let inside = first.0.wrapping_sub(piece.0);
                    if inside < *length && at + inside >= map.offset {
                        let place = start + (at + inside - map.offset);
                        if place + size <= map.end
                            && parts(&memory.pieces, at + inside, size) == wanted
                        {
                            return Some((id, GpuVa(place), memory.hold.clone()));
                        }
                    }
                    at += length;
                }
            }
        }
        None
    }

    /// Whether the memory has the range.
    pub fn has(&self, handle: u32, offset: u64, size: u64) -> bool {
        let state = lock(&self.state);
        let end = offset.checked_add(size);
        state.memories.get(&handle).is_some_and(|m| end.is_some_and(|end| end <= m.size))
    }

    /// Writes words that lie in one page, if the memory is still there.
    pub fn write(&self, main: &PhysicalMemory, handle: u32, offset: u64, words: &[u32]) {
        let state = lock(&self.state);
        let Some(memory) = state.memories.get(&handle) else { return };
        for (n, word) in (0..).zip(words) {
            let at = parts(&memory.pieces, offset + n * 4, 4);
            if let [(at, 4)] = at[..] {
                main.write(at, *word);
            }
        }
    }

    /// Changes the page kind of a range.
    pub fn set_kind(
        &self,
        space: u32,
        (first, last): (u64, u64),
        kind: u8,
    ) -> Result<(), ResultCode> {
        let range = graphics_pages(first, last)?;
        let (id, _) = lock(&self.state).space(space)?;
        self.gpu.set_kind(id, GpuVa(range.start), range.end - range.start, kind);
        Ok(())
    }
}
