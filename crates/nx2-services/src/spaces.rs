//! Graphics address spaces and the game's memory in them: what the graphics processor's session and the driver share.
//!
//! The session gives an address space a number (33), and the driver makes one (`AllocAsEx`). No value that ties the two
//! together is known, so the first number goes with the first space, and so on. That is a guess.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ops::Range;
use std::sync::{Arc, Mutex};

use nx2_gpu::device_ranges::DeviceRanges;
use nx2_gpu::{GpuPort, MapFlags, SpaceId};
use nx2_kernel::ipc::Signal;
use nx2_mem::{AddressSpace, PhysicalMemory};
use nx2_types::{GpuVa, PAddr, ResultCode, VAddr};

use crate::saves::lock;
use crate::sparse::{Released, Source, SparseMemory, TileRequest};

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
    /// Where all of it is in device addresses, once it was mapped (`NvMap::PinHandle`). The caches take a buffer to go on
    /// there after its first page. What is in one piece needs no such range, as its place in memory is one.
    device: Option<u64>,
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
struct Maps {
    by_start: BTreeMap<u64, Map>,
    /// GPU VA starts grouped by `Map::memory` handle for O(log N) lookup in `Spaces::find`
    /// and O(K log N) removal in `take_memory`.
    by_memory: HashMap<u32, BTreeSet<u64>>,
}

impl Maps {
    fn insert(&mut self, start: u64, map: Map) {
        if let Some(old) = self.by_start.insert(start, map)
            && old.memory != map.memory
            && let Some(set) = self.by_memory.get_mut(&old.memory)
        {
            set.remove(&start);
            if set.is_empty() {
                self.by_memory.remove(&old.memory);
            }
        }
        self.by_memory.entry(map.memory).or_default().insert(start);
    }

    fn remove(&mut self, start: u64) -> Option<Map> {
        let old = self.by_start.remove(&start)?;
        if let Some(set) = self.by_memory.get_mut(&old.memory) {
            set.remove(&start);
            if set.is_empty() {
                self.by_memory.remove(&old.memory);
            }
        }
        Some(old)
    }

    fn get(&self, start: u64) -> Option<Map> {
        self.by_start.get(&start).copied()
    }

    fn starts_for(&self, handle: u32) -> Option<&BTreeSet<u64>> {
        self.by_memory.get(&handle)
    }

    fn overlaps(&self, start: u64, end: u64) -> bool {
        self.by_start.range(..end).next_back().is_some_and(|(&s, m)| s < end && m.end > start)
    }
}

/// Identifies a `Memory` handle covering a physical range, along with the signed delta
/// `mem_offset - phys_start` so `mem_offset = phys_addr.wrapping_add_signed(delta)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PhysOwner {
    handle: u32,
    delta: i64,
}

#[derive(Default)]
struct PhysIndex {
    /// Piecewise-constant reverse index: `spans[x]` holds all `(handle, delta)` covering
    /// `[x, next_key)`. Adjacent entries differ; outside `[first_key, last_key)` it is empty.
    spans: BTreeMap<u64, Vec<PhysOwner>>,
}

impl PhysIndex {
    fn split_at(&mut self, x: u64) {
        if !self.spans.contains_key(&x) {
            let current =
                self.spans.range(..x).next_back().map_or_else(Vec::new, |(_, v)| v.clone());
            self.spans.insert(x, current);
        }
    }

    fn cleanup(&mut self, x: u64) {
        let same = match self.spans.get(&x) {
            Some(cur) => {
                let prev = self.spans.range(..x).next_back().map_or(&[][..], |(_, v)| v.as_slice());
                cur.as_slice() == prev
            }
            None => false,
        };
        if same {
            self.spans.remove(&x);
        }
    }

    fn add_range(&mut self, from: u64, to: u64, owner: PhysOwner) {
        if from >= to {
            return;
        }
        self.split_at(from);
        self.split_at(to);
        for (_, list) in self.spans.range_mut(from..to) {
            list.push(owner);
        }
        self.cleanup(from);
        self.cleanup(to);
    }

    fn remove_range(&mut self, from: u64, to: u64, owner: PhysOwner) {
        if from >= to {
            return;
        }
        self.split_at(from);
        self.split_at(to);
        for (_, list) in self.spans.range_mut(from..to) {
            if let Some(pos) = list.iter().position(|&item| item == owner) {
                list.remove(pos);
            }
        }
        self.cleanup(from);
        self.cleanup(to);
    }

    fn add_memory(&mut self, handle: u32, pieces: &[(PAddr, u64)]) {
        let mut at = 0u64;
        for &(PAddr(start), length) in pieces {
            if length > 0 {
                let delta = at.wrapping_sub(start).cast_signed();
                self.add_range(start, start + length, PhysOwner { handle, delta });
            }
            at += length;
        }
    }

    fn remove_memory(&mut self, handle: u32, pieces: &[(PAddr, u64)]) {
        let mut at = 0u64;
        for &(PAddr(start), length) in pieces {
            if length > 0 {
                let delta = at.wrapping_sub(start).cast_signed();
                self.remove_range(start, start + length, PhysOwner { handle, delta });
            }
            at += length;
        }
    }

    fn owners_at(&self, addr: PAddr) -> &[PhysOwner] {
        self.spans.range(..=addr.0).next_back().map_or(&[], |(_, v)| v.as_slice())
    }
}

/// A range that reads as zero where nothing is mapped (214).
#[derive(Clone, Copy)]
struct Region {
    end: u64,
    /// `m_gpu_only_ranges`: it was made without the sparse flag, and most tiles of the game are kept out of it.
    gpu_only: bool,
    /// Its range of device addresses, if there was room for one.
    device: Option<u64>,
}

#[derive(Default)]
struct Space {
    id: Option<SpaceId>,
    /// What is mapped, by first address.
    maps: Maps,
    /// What is behind the device addresses of regions (216). The space itself leads to the region there.
    tiles: Maps,
    /// By first address.
    regions: BTreeMap<u64, Region>,
    /// Alias GPU VA mappings owned by `MapNativeImage` (426) for decoder images (`start -> end`).
    aliases: BTreeMap<u64, u64>,
    /// Next alias VA cursor (upstream `nx2_gsv.h` starts at `0xB0_0000_0000`, aligned to 64 KiB).
    next_alias: u64,
}

/// Takes a range out of what is mapped.
fn cut(maps: &mut Maps, range: &Range<u64>) {
    let before = maps.by_start.range(..range.start).next_back().map(|(start, _)| *start);
    let inside = maps.by_start.range(range.clone()).map(|(start, _)| *start);
    for start in before.into_iter().chain(inside).collect::<Vec<_>>() {
        let Some(map) = maps.get(start) else { continue };
        if map.end <= range.start {
            continue;
        }
        maps.remove(start);
        if start < range.start {
            maps.insert(start, Map { end: range.start, ..map });
        }
        if map.end > range.end {
            let offset = map.offset + (range.end - start);
            maps.insert(range.end, Map { offset, ..map });
        }
    }
}

/// Takes all parts of a memory out of what is mapped, and returns where they were.
fn take_memory(maps: &mut Maps, handle: u32) -> Vec<Range<u64>> {
    let Some(starts) = maps.by_memory.remove(&handle) else {
        return Vec::new();
    };
    starts
        .into_iter()
        .filter_map(|start| maps.by_start.remove(&start).map(|map| start..map.end))
        .collect()
}

impl Space {
    /// The regions that have a part of the range.
    fn regions(&self, range: &Range<u64>) -> Vec<(Range<u64>, Region)> {
        let all = self.regions.iter().map(|(start, region)| (*start..region.end, *region));
        all.filter(|(at, _)| at.start < range.end && range.start < at.end).collect()
    }

    /// The region that has all of the range, and where it starts.
    fn region_with(&self, range: &Range<u64>) -> Option<(u64, Region)> {
        let (start, region) = self.regions.range(..=range.start).next_back()?;
        (range.end <= region.end).then_some((*start, *region))
    }

    /// Empties a range for the graphics processor. What is in a region leads to the region from then on (`Nx2Unmap`,
    /// nvhost_as_gpu.cpp:293-331).
    fn empty(&self, gpu: &dyn GpuPort, range: &Range<u64>) {
        let id = self.id.expect("only a space with one has something mapped");
        let unmap = |from: u64, to: u64| {
            if from < to {
                gpu.unmap(id, GpuVa(from), to - from, false);
            }
        };
        let mut at = range.start;
        for (its, region) in self.regions(range) {
            unmap(at, its.start);
            let from = its.start.max(range.start);
            at = its.end.min(range.end);
            show(gpu, id, (its.start, region), &(from..at));
        }
        unmap(at, range.end);
    }
}

/// Has a part of a region lead to the region's device addresses, with `PTEKind::PITCH`.
fn show(gpu: &dyn GpuPort, id: SpaceId, (start, region): (u64, Region), part: &Range<u64>) {
    let (at, size) = (GpuVa(part.start), part.end - part.start);
    match region.device {
        Some(device) => {
            let device = PAddr(device + (part.start - start));
            gpu.map(id, at, device, size, MapFlags::default());
        }
        None => gpu.unmap(id, at, size, true),
    }
}

/// `Nx2SparseTile` for a part of a region: its device addresses show the memory, or nothing.
fn remap(
    gpu: &dyn GpuPort,
    id: SpaceId,
    (start, region): (u64, Region),
    part: &Range<u64>,
    pieces: Vec<(PAddr, u64)>,
    publish: bool,
) {
    if let Some(device) = region.device {
        let device = device + (part.start - start);
        gpu.remap_tile(id, device, part.end - part.start, pieces, publish);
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
    phys: PhysIndex,
}

impl State {
    fn space(&mut self, number: u32) -> Result<(SpaceId, &mut Space), ResultCode> {
        let space = self.spaces.get_mut(&number).ok_or(codes::NOT_THERE)?;
        Ok((space.id.ok_or(codes::NOT_THERE)?, space))
    }

    /// The device addresses of a part of a memory, which [`State::give`] has checked, in one piece if there is room for that.
    fn device_parts(
        &mut self,
        ranges: &DeviceRanges,
        handle: u32,
        parts: Vec<(PAddr, u64)>,
        offset: u64,
    ) -> Vec<(PAddr, u64)> {
        let Some(memory) = self.memories.get_mut(&handle).filter(|m| m.pieces.len() > 1) else {
            return parts;
        };
        if memory.device.is_none() {
            memory.device = ranges.allocate(memory.size);
            if let Some(mut at) = memory.device {
                for (piece, length) in &memory.pieces {
                    ranges.map(at, *piece, *length);
                    at += length;
                }
            }
        }
        let size = parts.iter().map(|(_, length)| length).sum();
        memory.device.map_or(parts, |device| vec![(PAddr(device + offset), size)])
    }

    /// Where a part of a memory is, for a space that gets it.
    fn give(
        &mut self,
        id: SpaceId,
        handle: u32,
        offset: u64,
        size: u64,
    ) -> Result<Vec<(PAddr, u64)>, ResultCode> {
        let memory = self.memories.get_mut(&handle).ok_or(codes::NOT_THERE)?;
        if !offset.is_multiple_of(PAGE) {
            return Err(codes::BAD_ADDRESS);
        }
        if offset.checked_add(size).is_none_or(|end| end > memory.size) {
            return Err(codes::BAD_SIZE);
        }
        if !memory.spaces.contains(&id) {
            memory.spaces.push(id);
        }
        Ok(parts(&memory.pieces, offset, size))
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
        let handle = state.last_memory;
        state.phys.add_memory(handle, &pieces);
        let memory = Memory { pieces, size, device: None, spaces: Vec::new(), hold };
        state.memories.insert(handle, memory);
        Ok(handle)
    }

    /// Takes the memory out of all spaces, and signals when no work that was handed in before can use it any more.
    pub fn remove_memory(&self, handle: u32, done: Arc<dyn Signal>) -> Result<(), ResultCode> {
        let state = &mut *lock(&self.state);
        let memory = state.memories.remove(&handle).ok_or(codes::NOT_THERE)?;
        state.phys.remove_memory(handle, &memory.pieces);
        for id in &memory.spaces {
            let Some(space) = state.spaces.values_mut().find(|space| space.id == Some(*id)) else {
                continue;
            };
            for gone in take_memory(&mut space.maps, handle) {
                space.empty(&*self.gpu, &gone);
            }
            // The upstream reference leaves tiles where they are, over pages that are free then. Here they read as zero.
            for gone in take_memory(&mut space.tiles, handle) {
                if let Some(region) = space.region_with(&gone) {
                    remap(&*self.gpu, *id, region, &gone, Vec::new(), false);
                }
            }
        }
        // Behind the unmaps, and before the pages go to somebody else.
        if let (Some(device), Some(id)) = (memory.device, memory.spaces.last()) {
            self.gpu.release_range(*id, device, memory.size);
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
        (first, last): (u64, u64),
        handle: u32,
        (offset, kind): (u64, u8),
    ) -> Result<(), ResultCode> {
        let range = graphics_pages(first, last)?;
        let state = &mut *lock(&self.state);
        let (id, _) = state.space(space)?;
        let parts = state.give(id, handle, offset, range.end - range.start)?;
        let parts = state.device_parts(&self.gpu.device_ranges(), handle, parts, offset);
        let (_, space) = state.space(space)?;
        cut(&mut space.maps, &range);
        space.maps.insert(range.start, Map { end: range.end, memory: handle, offset });
        let mut at = GpuVa(range.start);
        for (start, length) in parts {
            self.gpu.map(id, at, start, length, MapFlags { kind, sparse: false });
            at = at.add(length);
        }
        Ok(())
    }

    /// `ApplySparseMapRequest` for a map (216). In a region the memory goes behind the region's device addresses, and the
    /// space does not change. Its kind means nothing there.
    pub fn map_tile(
        &self,
        number: u32,
        (first, last): (u64, u64),
        request: &TileRequest,
    ) -> Result<(), ResultCode> {
        let &TileRequest { memory: handle, offset, kind, .. } = request;
        let range = graphics_pages(first, last)?;
        let mut state = lock(&self.state);
        let (id, space) = state.space(number)?;
        let Some((start, region)) = space.region_with(&range) else {
            drop(state);
            return self.map(number, (first, last), handle, (offset, kind));
        };
        let publish = self.sparse.is_published(id, &range);
        if region.gpu_only && !publish && !self.sparse.is_whole_map(id, &range, request) {
            // `ApplyGpuOnlyRequest`: the texture cache reads an image's memory in full
            // when it uploads it, which makes the game's pages behind it resident on the host, while
            // unwritten blocks read as zero for free.
            self.sparse.say_left_out(id, &range, request);
            return Ok(());
        }
        let parts = state.give(id, handle, offset, range.end - range.start)?;
        let (_, space) = state.space(number)?;
        let Released { blocks, backings } = self.sparse.map_tiles(id, &range);
        for (device, size) in blocks {
            self.gpu.remap_tile(id, device, size, Vec::new(), false);
        }
        self.sparse.free_backings(id, backings);
        cut(&mut space.tiles, &range);
        space.tiles.insert(range.start, Map { end: range.end, memory: handle, offset });
        remap(&*self.gpu, id, (start, region), &range, parts, publish);
        Ok(())
    }

    /// Takes away what is mapped in a range.
    pub fn unmap(&self, space: u32, (first, last): (u64, u64)) -> Result<(), ResultCode> {
        let range = graphics_pages(first, last)?;
        let state = &mut *lock(&self.state);
        let (_, space) = state.space(space)?;
        cut(&mut space.maps, &range);
        space.empty(&*self.gpu, &range);
        Ok(())
    }

    /// `ApplySparseMapRequest` for an unmap (216).
    pub fn unmap_tile(&self, number: u32, (first, last): (u64, u64)) -> Result<(), ResultCode> {
        let range = graphics_pages(first, last)?;
        let mut state = lock(&self.state);
        let (id, space) = state.space(number)?;
        let Some((start, region)) = space.region_with(&range) else {
            drop(state);
            return self.unmap(number, (first, last));
        };
        let publish = self.sparse.is_published(id, &range);
        // `DropGpuOnlyTiles`: there are none in a region without the sparse flag that is not published.
        if !region.gpu_only || publish {
            self.sparse.unmap_tiles(id, &range);
            cut(&mut space.tiles, &range);
            remap(&*self.gpu, id, (start, region), &range, Vec::new(), publish);
        }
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
        for (old, _) in space.regions(&range) {
            space.regions.remove(&old.start);
            cut(&mut space.maps, &old);
            cut(&mut space.tiles, &old);
            space.empty(&*self.gpu, &old);
            self.sparse.destroy_region(old.start);
        }
        cut(&mut space.maps, &range);
        let device = self.sparse.create_region(id, &range, gpu_only, source);
        let region = Region { end: range.end, gpu_only, device };
        space.regions.insert(range.start, region);
        show(&*self.gpu, id, (range.start, region), &range);
        Ok(())
    }

    /// Takes a region away, and all that is mapped in it.
    pub fn remove_region(&self, space: u32, (first, last): (u64, u64)) -> Result<(), ResultCode> {
        let range = graphics_pages(first, last)?;
        let state = &mut *lock(&self.state);
        let (_, space) = state.space(space)?;
        if space.regions.get(&range.start).map(|region| region.end) != Some(range.end) {
            return Err(codes::NOT_THERE);
        }
        space.regions.remove(&range.start);
        cut(&mut space.maps, &range);
        cut(&mut space.tiles, &range);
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

    /// Where a part of some pieces of memory is mapped in one go, in one space or in any. The first such place, and one in a
    /// region's tiles only when there is no other.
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
        let owners = state.phys.owners_at(first);
        if owners.is_empty() {
            return None;
        }
        let spaces = state.spaces.iter().filter(|(n, _)| number.is_none_or(|wanted| wanted == **n));
        let spaces: Vec<_> = spaces.filter_map(|(_, space)| Some((space.id?, space))).collect();
        let maps = spaces.iter().map(|(id, space)| (*id, &space.maps));
        let tiles = spaces.iter().map(|(id, space)| (*id, &space.tiles));
        for (id, maps) in maps.chain(tiles) {
            let mut best: Option<(u64, GpuVa, Hold)> = None;
            for &owner in owners {
                let Some(starts) = maps.starts_for(owner.handle) else { continue };
                let Some(memory) = state.memories.get(&owner.handle) else { continue };
                let at_inside = first.0.wrapping_add_signed(owner.delta);
                for &start in starts {
                    if best.as_ref().is_some_and(|&(best_start, ..)| start >= best_start) {
                        break;
                    }
                    let Some(map) = maps.get(start) else { continue };
                    if at_inside < map.offset {
                        continue;
                    }
                    let place = start + (at_inside - map.offset);
                    if place + size <= map.end && parts(&memory.pieces, at_inside, size) == wanted {
                        best = Some((start, GpuVa(place), memory.hold.clone()));
                        break;
                    }
                }
            }
            if let Some((_, va, hold)) = best {
                return Some((id, va, hold));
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

    /// Maps physical `pieces[offset..offset + size]` into a 64 KiB-aligned alias VA in `space`
    /// starting at `0xB0_0000_0000` (matching upstream `Nx2NativeObjects::QueryMappedImage` for
    /// decoder images whose CPU backing is not already mapped into the GPU address space).
    pub fn map_alias(
        &self,
        number: u32,
        pieces: &[(PAddr, u64)],
        offset: u64,
        size: u64,
        kind: u8,
    ) -> Result<GpuVa, ResultCode> {
        const ALIAS_BASE: u64 = 0xb0_0000_0000;
        const ALIAS_ALIGN: u64 = 0x1_0000;
        if size == 0 || !offset.is_multiple_of(PAGE) || !size.is_multiple_of(PAGE) {
            return Err(codes::BAD_SIZE);
        }
        let wanted = parts(pieces, offset, size);
        if wanted.iter().map(|(_, len)| len).sum::<u64>() != size {
            return Err(codes::NOT_MAPPED);
        }
        let mut state = lock(&self.state);
        let (id, space) = state.space(number)?;
        let span = size.next_multiple_of(ALIAS_ALIGN);
        let mut candidate = space.next_alias.max(ALIAS_BASE);
        if candidate.checked_add(span).is_none_or(|end| end > END) {
            candidate = ALIAS_BASE;
        }
        let va = loop {
            let Some(end) = candidate.checked_add(span).filter(|&end| end <= END) else {
                return Err(codes::NO_ROOM);
            };
            let overlaps = space
                .aliases
                .range(..end)
                .next_back()
                .is_some_and(|(&s, &e)| s < end && e > candidate)
                || space.maps.overlaps(candidate, end);
            if !overlaps {
                break candidate;
            }
            candidate = end;
        };
        space.aliases.insert(va, va + size);
        space.next_alias = va + span;
        let mut at = GpuVa(va);
        for (start, len) in wanted {
            self.gpu.map(id, at, start, len, MapFlags { kind, sparse: false });
            at = at.add(len);
        }
        Ok(GpuVa(va))
    }

    /// Unmaps an alias VA previously created by [`Spaces::map_alias`].
    pub fn unmap_alias(&self, number: u32, va: u64) -> Result<(), ResultCode> {
        let mut state = lock(&self.state);
        let (id, space) = state.space(number)?;
        if let Some(end) = space.aliases.remove(&va) {
            self.gpu.unmap(id, GpuVa(va), end - va, false);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phys_index_and_maps_track_overlapping_handles_cuts_and_removals() {
        let mut phys = PhysIndex::default();
        let pieces_a = vec![(PAddr(0x1000), 0x3000), (PAddr(0x8000), 0x2000)];
        let pieces_b = vec![(PAddr(0x2000), 0x2000)];
        phys.add_memory(1, &pieces_a);
        phys.add_memory(2, &pieces_b);

        assert_eq!(phys.owners_at(PAddr(0x0000)), &[]);
        assert_eq!(phys.owners_at(PAddr(0x1000)).len(), 1);
        assert_eq!(phys.owners_at(PAddr(0x2000)).len(), 2);
        assert_eq!(phys.owners_at(PAddr(0x2500))[0].handle, 1);
        assert_eq!(0x2500_u64.wrapping_add_signed(phys.owners_at(PAddr(0x2500))[0].delta), 0x1500);
        assert_eq!(0x2500_u64.wrapping_add_signed(phys.owners_at(PAddr(0x2500))[1].delta), 0x0500);
        assert_eq!(0x8500_u64.wrapping_add_signed(phys.owners_at(PAddr(0x8500))[0].delta), 0x3500);

        phys.remove_memory(1, &pieces_a);
        assert_eq!(phys.owners_at(PAddr(0x1000)), &[]);
        assert_eq!(phys.owners_at(PAddr(0x2000)).len(), 1);
        assert_eq!(phys.owners_at(PAddr(0x2000))[0].handle, 2);

        phys.remove_memory(2, &pieces_b);
        assert!(phys.spans.is_empty());

        let mut maps = Maps::default();
        maps.insert(0x1_0000, Map { end: 0x5_0000, memory: 1, offset: 0 });
        maps.insert(0x6_0000, Map { end: 0x8_0000, memory: 2, offset: 0 });
        cut(&mut maps, &(0x2_0000..0x3_0000));
        let starts: Vec<u64> = maps.starts_for(1).unwrap().iter().copied().collect();
        assert_eq!(starts, vec![0x1_0000, 0x3_0000]);
        assert_eq!(maps.get(0x3_0000).unwrap().offset, 0x2_0000);
        let gone = take_memory(&mut maps, 1);
        assert_eq!(gone, vec![0x1_0000..0x2_0000, 0x3_0000..0x5_0000]);
        assert!(maps.starts_for(1).is_none());
        assert_eq!(maps.starts_for(2).unwrap().len(), 1);
    }
}
