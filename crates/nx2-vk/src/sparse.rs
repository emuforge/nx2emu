//! Images that have the card's memory only in parts: under what the guest maps and has written.
//!
//! The console's programs name textures of many gigabytes and give memory to the few blocks of them that they use. The
//! base is the reference `SparseLayers` and `SparseTiles` (`renderer_vulkan/vk_texture_cache.cpp`, `texture_cache/util.cpp`).
//! Here one kind of image does both, as every block of every layer can get its own memory.
//!
//! A block of memory can be at several places of an image: a map that goes on at the other side is mapped 2 x 2 times, so that
//! a draw over its edge needs no second one. Such blocks share the card's memory, too. The first of them has it, and only that
//! one is loaded and stored.
//!
//! Where the guest has no memory, programs read zeros. A card that is not strict does not promise that for a block without
//! memory, so there all such blocks share one that is filled with zeros.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

use ash::vk;
use nx2_types::{GpuVa, PAddr, QuickMap};

use crate::buffers::Buffers;
use crate::format;
use crate::gpu::{Error, Gpu, Named};
use crate::memory::{Part, Purpose};
use crate::ranges::Ranges;
use crate::record::{Garbage, Recorder};
use crate::targets::{Piece, Shape};
use crate::tiles::{Rect, Tiles};
use crate::tiling::{self, Slice};

/// Where the bytes of an image are.
#[derive(Debug, Default)]
pub struct Place {
    /// In the order of the image, all of its bytes.
    pieces: Vec<Piece>,
    /// Those with memory, by address: address, size, and the place in the image.
    sorted: Vec<[u64; 3]>,
    /// The largest of these.
    longest: u64,
    /// The memory, in order.
    memory: Vec<Range<u64>>,
    /// Some of it is at several places of the image.
    pub repeats: bool,
}

impl PartialEq for Place {
    fn eq(&self, other: &Self) -> bool {
        self.pieces == other.pieces
    }
}

impl Place {
    /// `pieces` are in order and have nothing between them.
    pub fn new(pieces: Vec<Piece>) -> Self {
        let mut sorted: Vec<_> =
            pieces.iter().filter_map(|piece| Some([piece.at?, piece.size, piece.start])).collect();
        sorted.sort_unstable();
        let mut memory: Vec<Range<u64>> = Vec::new();
        let mut repeats = false;
        for &[at, size, _] in &sorted {
            repeats |= memory.last().is_some_and(|last| at < last.end);
            match memory.last_mut() {
                Some(last) if at <= last.end => last.end = last.end.max(at + size),
                _ => memory.push(at..at + size),
            }
        }
        let longest = sorted.iter().map(|piece| piece[1]).max().unwrap_or(0);
        Self { pieces, sorted, longest, memory, repeats }
    }

    /// The memory that it is in, each byte once and in order.
    pub fn memory(&self) -> &[Range<u64>] {
        &self.memory
    }

    /// The bytes of the image, with those that have no memory.
    pub fn size(&self) -> u64 {
        self.pieces.last().map_or(0, |last| last.start + last.size)
    }

    /// The bytes of it that have no memory.
    pub fn missing(&self) -> u64 {
        self.size() - self.sorted.iter().map(|piece| piece[1]).sum::<u64>()
    }

    /// Where its first byte with memory is.
    pub fn first(&self) -> Option<PAddr> {
        self.pieces.iter().find_map(|piece| piece.at).map(PAddr)
    }

    /// Where byte 0 is.
    pub fn start(&self) -> Option<u64> {
        self.pieces.first().and_then(|piece| piece.at)
    }

    /// Whether any of its bytes are in a range of memory.
    pub fn touches(&self, range: &Range<u64>) -> bool {
        let first = self.memory.partition_point(|part| part.end <= range.start);
        !range.is_empty() && self.memory.get(first).is_some_and(|part| part.start < range.end)
    }

    /// Whether both have some of the same memory.
    pub fn meets(&self, other: &Self) -> bool {
        let (few, many) =
            if self.memory.len() < other.memory.len() { (self, other) } else { (other, self) };
        few.memory.iter().any(|range| many.touches(range))
    }

    /// Whether all of its memory is part of the other's.
    pub fn is_in(&self, other: &Self) -> bool {
        self.memory.iter().all(|range| {
            let at = other.memory.partition_point(|part| part.end < range.end);
            other.memory.get(at).is_some_and(|part| part.start <= range.start)
        })
    }

    /// Whether this has the pieces of an image that starts at the same place and is no longer.
    pub fn starts_with(&self, other: &Self) -> bool {
        let (all, some) = (&self.pieces, &other.pieces);
        all.len() >= some.len()
            && all.iter().zip(some).enumerate().all(|(index, (a, b))| {
                let is_last = index + 1 == some.len();
                a.at == b.at && (a.size == b.size || is_last && a.size >= b.size)
            })
    }

    /// Whether the bytes from `start` on are at the same places as all of the other's.
    pub fn has_at(&self, start: u64, other: &Self) -> bool {
        let ours = self.pieces(start..start + other.size());
        ours.map(|piece| (piece.at, piece.size))
            .eq(other.pieces.iter().map(|piece| (piece.at, piece.size)))
    }

    /// The bytes of the image that a range of memory has.
    pub fn within(&self, range: &Range<u64>) -> Vec<Range<u64>> {
        let end = self.sorted.partition_point(|piece| piece[0] < range.end);
        let mut found = Vec::new();
        for &[at, size, start] in self.sorted[..end].iter().rev() {
            if at + self.longest <= range.start {
                break;
            }
            let both = at.max(range.start)..(at + size).min(range.end);
            if !both.is_empty() {
                found.push(start + (both.start - at)..start + (both.end - at));
            }
        }
        found
    }

    /// The pieces that bytes of the image are in, cut to those.
    pub fn pieces(&self, bytes: Range<u64>) -> impl Iterator<Item = Piece> + '_ {
        let first = self.pieces.partition_point(|piece| piece.start + piece.size <= bytes.start);
        self.pieces[first..].iter().take_while(move |piece| piece.start < bytes.end).map(
            move |piece| {
                let start = piece.start.max(bytes.start);
                let size = (piece.start + piece.size).min(bytes.end) - start;
                Piece { start, at: piece.at.map(|at| at + (start - piece.start)), size }
            },
        )
    }

    /// The bytes of an image that are somewhere else in `other`, an image of the same size.
    fn differs(&self, other: &Self) -> Vec<Range<u64>> {
        let mut found = Vec::new();
        let mut rest = other.pieces.iter().peekable();
        for piece in &self.pieces {
            let end = piece.start + piece.size;
            while let Some(there) = rest.peek().filter(|there| there.start < end) {
                let there_end = there.start + there.size;
                let both = piece.start.max(there.start)..end.min(there_end);
                let place = |piece: &Piece| piece.at.map(|at| at + (both.start - piece.start));
                if !both.is_empty() && place(piece) != place(there) {
                    found.push(both.clone());
                }
                if there_end > end {
                    break;
                }
                rest.next();
            }
        }
        found
    }

    /// Reads bytes of the image. Those without memory are zeros.
    pub fn read(
        &self,
        recorder: &mut Recorder,
        buffers: &mut Buffers,
        from: u64,
        out: &mut [u8],
    ) -> Result<(), Error> {
        for piece in self.pieces(from..from + out.len() as u64) {
            let start = (piece.start - from) as usize;
            let out = &mut out[start..start + piece.size as usize];
            match piece.at {
                Some(at) => buffers.read(recorder, PAddr(at), out)?,
                None => out.fill(0),
            }
        }
        Ok(())
    }

    /// Writes bytes of the image. Those without memory are lost.
    pub fn write(
        &self,
        recorder: &mut Recorder,
        buffers: &mut Buffers,
        to: u64,
        bytes: &[u8],
    ) -> Result<(), Error> {
        for piece in self.pieces(to..to + bytes.len() as u64) {
            let start = (piece.start - to) as usize;
            if let Some(at) = piece.at {
                let bytes = &bytes[start..start + piece.size as usize];
                buffers.write(recorder, PAddr(at), bytes)?;
            }
        }
        Ok(())
    }
}

/// A part of an image that gets memory at once. The levels from [`Grid::tail`] on are one block of their layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Block {
    layer: u32,
    level: u32,
    x: u32,
    y: u32,
}

/// How the card cuts an image into blocks.
#[derive(Clone, Copy, Debug)]
struct Grid {
    /// Bytes of a row of a block in the guest's memory, and its rows. A row of a compressed format has several pixels.
    row: u32,
    rows: u32,
    /// The same in pixels.
    pixels: [u32; 2],
    needs: vk::MemoryRequirements,
    /// The first level that is in the tail.
    tail: u32,
    tail_size: u64,
    tail_at: u64,
    /// From the tail of one layer to the next. `None` when all layers have one together.
    tail_step: Option<u64>,
}

/// What an image has beyond others when it has memory only in parts.
pub struct Sparse {
    /// The address space and the address it was named by.
    pub name: (u32, GpuVa),
    grid: Grid,
    parts: QuickMap<Block, Part>,
    /// Bytes of these.
    pub bytes: u64,
    /// For a block whose memory is at an earlier place of the image, too, the block there. Only that one is in the other lists.
    first: QuickMap<Block, Block>,
    /// The others, by the first one.
    others: QuickMap<Block, Vec<Block>>,
    /// The memory was at other places before, so that nothing that is bound counts any more.
    is_moved: bool,
    /// The bytes of the image that memory may have newer.
    dirty: Ranges,
    /// Blocks got none of the card's memory, as there was no room.
    pub lacks: bool,
    /// Blocks that lost all of the guest's memory. They are full of zeros.
    empty: BTreeSet<Block>,
    /// Blocks that have their memory, and get what the card has in its buffers of the guest's.
    moves: Vec<Block>,
    /// The card may write to it, so that all blocks with the guest's memory have some of the card's.
    is_written: bool,
    /// The block of zeros that all others share.
    zeros: Option<Part>,
}

/// How many bytes sparse images may have together, and have.
#[derive(Clone, Copy, Debug)]
pub struct Room {
    pub most: u64,
    pub taken: u64,
}

/// What a load did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Loaded {
    /// Bytes of the card's memory that the image got.
    pub taken: u64,
    /// Blocks that got none, as there is no room.
    pub refused: u64,
}

/// Bytes without the guest's memory from which on an image is made this way.
pub const LEAST: u64 = 16 << 20;

/// Whether an image can be made this way on the card.
pub fn fits(gpu: &Gpu, shape: &Shape, usage: vk::ImageUsageFlags) -> bool {
    let bytes = shape.bytes();
    !shape.volume
        && shape.tiles.pitch == 0
        && format::aspects(shape.format) == vk::ImageAspectFlags::COLOR
        && gpu.sparse.is_some_and(|sparse| bytes.end - bytes.start <= sparse.space)
        && gpu.can_be_sparse(shape.on_card(), usage)
}

/// The flags that such an image is made with.
pub const FLAGS: vk::ImageCreateFlags = vk::ImageCreateFlags::from_raw(
    vk::ImageCreateFlags::SPARSE_BINDING.as_raw()
        | vk::ImageCreateFlags::SPARSE_RESIDENCY.as_raw()
        | vk::ImageCreateFlags::SPARSE_ALIASED.as_raw(),
);

const COLOUR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;

impl Grid {
    /// `None` when the card's blocks are not of a kind that this can use.
    fn new(gpu: &Gpu, image: vk::Image, shape: &Shape) -> Option<Self> {
        // SAFETY: the image was just made, with the flags for this.
        let (needs, all) = unsafe {
            (
                gpu.device.get_image_memory_requirements(image),
                gpu.device.get_image_sparse_memory_requirements(image),
            )
        };
        let has_colour = |it: &&vk::SparseImageMemoryRequirements| {
            it.format_properties.aspect_mask.contains(COLOUR)
        };
        let it = all.iter().find(has_colour)?;
        let size = it.format_properties.image_granularity;
        let [wide, tall] = format::block(shape.format);
        let row = size.width / wide * format::pixel_bytes(shape.format, COLOUR);
        let rows = size.height / tall;
        let has_whole = size.width.is_multiple_of(wide) && size.height.is_multiple_of(tall);
        let is_full = u64::from(row) * u64::from(rows) == needs.alignment;
        let single = vk::SparseImageFormatFlags::SINGLE_MIPTAIL;
        let is_single = it.format_properties.flags.contains(single);
        let fits = has_whole
            && (is_full || format::is_decoded(shape.format))
            && row.is_multiple_of(64)
            && rows.is_multiple_of(8)
            && row != 0;
        fits.then_some(Self {
            row,
            rows,
            pixels: [size.width, size.height],
            needs,
            tail: it.image_mip_tail_first_lod.min(shape.levels),
            tail_size: it.image_mip_tail_size,
            tail_at: it.image_mip_tail_offset,
            tail_step: (!is_single).then_some(it.image_mip_tail_stride),
        })
    }

    /// The block that has a place of a level.
    fn block(&self, layer: u32, level: u32, x: u32, y: u32) -> Block {
        if level < self.tail {
            Block { layer, level, x: x / self.row, y: y / self.rows }
        } else {
            let layer = if self.tail_step.is_some() { layer } else { 0 };
            Block { layer, level: self.tail, x: 0, y: 0 }
        }
    }

    fn bytes(&self, block: Block) -> u64 {
        if block.level < self.tail { self.needs.alignment } else { self.tail_size }
    }

    fn needs(&self, block: Block) -> vk::MemoryRequirements {
        vk::MemoryRequirements { size: self.bytes(block), ..self.needs }
    }

    /// All blocks of an image.
    fn all(&self, shape: &Shape) -> Vec<Block> {
        let mut all = Vec::new();
        for layer in 0..shape.layers {
            for level in 0..self.tail {
                let (row, rows, _) = shape.rows(level);
                let (wide, tall) = (row.div_ceil(self.row), rows.div_ceil(self.rows));
                all.extend(
                    (0..tall).flat_map(|y| (0..wide).map(move |x| Block { layer, level, x, y })),
                );
            }
            if self.tail < shape.levels && (layer == 0 || self.tail_step.is_some()) {
                all.push(self.block(layer, self.tail, 0, 0));
            }
        }
        all
    }

    /// The parts of levels that a block has: layer, level, and the rectangle.
    fn content(&self, shape: &Shape, block: Block) -> Vec<(u32, u32, Rect)> {
        let whole = |level| {
            let (row, rows, _) = shape.rows(level);
            Rect { x: 0..row, y: 0..rows }
        };
        if block.level < self.tail {
            let Rect { x, y } = whole(block.level);
            let (left, top) = (block.x * self.row, block.y * self.rows);
            let rect = Rect {
                x: left..(left + self.row).min(x.end),
                y: top..(top + self.rows).min(y.end),
            };
            return vec![(block.layer, block.level, rect)];
        }
        let layers = match self.tail_step {
            Some(_) => block.layer..block.layer + 1,
            None => 0..shape.layers,
        };
        let levels = self.tail..shape.levels;
        layers.flat_map(|layer| levels.clone().map(move |l| (layer, l, whole(l)))).collect()
    }
}

/// Memory that blocks get with the next binding.
#[derive(Default)]
struct Fresh {
    parts: BTreeMap<Block, Part>,
    bytes: u64,
}

/// What is bound to blocks.
#[derive(Default)]
struct Binds {
    blocks: Vec<vk::SparseImageMemoryBind>,
    tails: Vec<vk::SparseMemoryBind>,
}

impl Binds {
    /// `memory` starts at an offset. With `is_one`, it is one block for all of a tail.
    fn add(
        &mut self,
        (grid, shape): (&Grid, &Shape),
        block: Block,
        (memory, offset): (vk::DeviceMemory, u64),
        is_one: bool,
    ) {
        if block.level == grid.tail {
            let at = grid.tail_at + grid.tail_step.unwrap_or(0) * u64::from(block.layer);
            let bind = |start: u64, size: u64, offset: u64| {
                vk::SparseMemoryBind::default()
                    .resource_offset(at + start)
                    .size(size)
                    .memory(memory)
                    .memory_offset(offset)
            };
            if is_one {
                let step = grid.needs.alignment;
                let starts = (0..grid.tail_size).step_by(step as usize);
                self.tails.extend(starts.map(|start| bind(start, step, offset)));
            } else {
                self.tails.push(bind(0, grid.tail_size, offset));
            }
            return;
        }
        let [width, height, _] = shape.level(block.level);
        let [x, y] = [block.x * grid.pixels[0], block.y * grid.pixels[1]];
        self.blocks.push(vk::SparseImageMemoryBind {
            subresource: vk::ImageSubresource {
                aspect_mask: COLOUR,
                mip_level: block.level,
                array_layer: block.layer,
            },
            offset: vk::Offset3D { x: x as i32, y: y as i32, z: 0 },
            extent: vk::Extent3D {
                width: grid.pixels[0].min(width - x),
                height: grid.pixels[1].min(height - y),
                depth: 1,
            },
            memory,
            memory_offset: offset,
            flags: vk::SparseMemoryBindFlags::empty(),
        });
    }
}

/// A copy between a rectangle of an image and a buffer.
pub fn copy(
    shape: &Shape,
    layer: u32,
    level: u32,
    rect: &Rect,
    offset: u64,
) -> vk::BufferImageCopy {
    let [wide, tall] = format::block(shape.format);
    let bytes = format::pixel_bytes(shape.format, COLOUR);
    let [width, height, _] = shape.level(level);
    let (x, y) = (rect.x.start / bytes * wide, rect.y.start * tall);
    vk::BufferImageCopy::default()
        .buffer_offset(offset)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(COLOUR)
                .mip_level(level)
                .base_array_layer(layer)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: 0 })
        .image_extent(vk::Extent3D {
            width: (rect.x.end / bytes * wide).min(width) - x,
            height: (rect.y.end * tall).min(height) - y,
            depth: 1,
        })
}

/// Records what decodes blocks from buffers, and copies the pixels to an image that is ready for it.
pub fn decode(
    recorder: &mut Recorder,
    image: vk::Image,
    shape: &Shape,
    mut copies: &[(vk::Buffer, vk::BufferImageCopy)],
) -> Result<(), Error> {
    let side = format::block(shape.format);
    while !copies.is_empty() {
        let pieces = copies.iter().map(|(blocks, copy)| {
            let size = [copy.image_extent.width, copy.image_extent.height];
            ((*blocks, copy.buffer_offset), size)
        });
        let (pixels, offsets) = crate::astc::decode(recorder, pieces, side, shape.is_encoded())?;
        let regions: Vec<_> =
            copies.iter().zip(&offsets).map(|(copy, at)| copy.1.buffer_offset(*at)).collect();
        copies = &copies[offsets.len()..];
        // Both live until the commands are done, the image is ready to be copied to, and the buffer has all pixels.
        recorder.copy_to_image(pixels, image, regions)?;
    }
    Ok(())
}

fn area(rect: &Rect) -> usize {
    rect.x.len() * rect.y.len()
}

impl Sparse {
    /// Looks at an image that was made with [`FLAGS`]. `None` when the card's blocks cannot be used.
    pub fn new(
        gpu: &Gpu,
        image: vk::Image,
        shape: &Shape,
        name: (u32, GpuVa),
        place: &Place,
    ) -> Option<Self> {
        let grid = Grid::new(gpu, image, shape)?;
        let mut dirty = Ranges::default();
        for &[_, size, start] in &place.sorted {
            dirty.add(start..start + size);
        }
        let mut sparse = Self {
            name,
            grid,
            parts: QuickMap::default(),
            bytes: 0,
            first: QuickMap::default(),
            others: QuickMap::default(),
            is_moved: false,
            dirty,
            lacks: false,
            empty: BTreeSet::new(),
            moves: Vec::new(),
            is_written: false,
            zeros: None,
        };
        sparse.find_same(shape, place);
        Some(sparse)
    }

    /// Finds the blocks that are the same memory.
    fn find_same(&mut self, shape: &Shape, place: &Place) {
        self.first.clear();
        self.others.clear();
        if !place.repeats {
            return;
        }
        let mut known: HashMap<_, Block> = HashMap::new();
        for block in self.grid.all(shape).into_iter().filter(|block| block.level < self.grid.tail) {
            let Some((layer, level, rect)) = self.grid.content(shape, block).pop() else {
                continue;
            };
            let (runs, Level { start, tiles, .. }) = Self::runs(shape, layer, level, &rect);
            // The runs are whole blocks of the guest, of which this one can have a part.
            let inside = [rect.x.start % 64, rect.y.start % (8 << tiles.height)];
            let pieces =
                runs.into_iter().flat_map(|run| place.pieces(start + run.start..start + run.end));
            // All of it has memory, and the same bytes are the same pixels: levels can have other blocks.
            let memory: Option<Vec<_>> = pieces.map(|it| Some([it.at?, it.size])).collect();
            let Some(memory) = memory else { continue };
            let size = Rect { x: 0..rect.x.end - rect.x.start, y: 0..rect.y.end - rect.y.start };
            match known.entry((level, inside, size, memory)) {
                Entry::Occupied(first) => {
                    self.first.insert(block, *first.get());
                    self.others.entry(*first.get()).or_default().push(block);
                }
                Entry::Vacant(entry) => _ = entry.insert(block),
            }
        }
    }

    /// Whether some blocks share their memory. Between two draws to such an image there has to be a barrier: the A750 keeps
    /// 4 x 4 pixels by their place in the image until then.
    pub fn has_same(&self) -> bool {
        !self.first.is_empty()
    }

    /// All blocks that have the memory of one that is the first.
    fn with_others(&self, block: Block) -> impl Iterator<Item = Block> + '_ {
        std::iter::once(block).chain(self.others.get(&block).into_iter().flatten().copied())
    }

    /// Takes all memory back when blocks share it in another way than before. What was drawn is in guest memory then.
    fn start_again(
        &mut self,
        recorder: &mut Recorder,
        image: vk::Image,
        shape: &Shape,
        place: &Place,
    ) -> Result<(), Error> {
        let zeros = self.zeros.as_ref().map(|part| (part.memory, part.offset));
        let to = zeros.unwrap_or((vk::DeviceMemory::null(), 0));
        let mut binds = Binds::default();
        for block in self.parts.keys().flat_map(|&block| self.with_others(block)) {
            binds.add((&self.grid, shape), block, to, zeros.is_some());
        }
        let result = recorder.bind(image, binds.blocks, binds.tails, true);
        for (_, part) in std::mem::take(&mut self.parts) {
            recorder.retire(Garbage::Part(part));
        }
        self.bytes = 0;
        self.empty.clear();
        self.find_same(shape, place);
        self.is_moved = false;
        result
    }

    /// Gives all blocks the one of zeros, on a card that needs it. The image is in no layout yet, and is ready to be
    /// copied to after this.
    pub fn fill(
        &mut self,
        recorder: &mut Recorder,
        image: vk::Image,
        shape: &Shape,
    ) -> Result<(), Error> {
        let grid = &self.grid;
        let needs = vk::MemoryRequirements { size: grid.needs.alignment, ..grid.needs };
        let zeros = recorder.memory.take(needs, Purpose::Card, true)?;
        let mut binds = Binds::default();
        let all = grid.all(shape);
        for &block in &all {
            binds.add((grid, shape), block, (zeros.memory, zeros.offset), true);
        }
        self.zeros = Some(zeros);
        recorder.bind(image, binds.blocks, binds.tails, false)?;
        // Any block will do. One of a tail can have less than all of its bytes in pixels, so all of the tail is written.
        let (from, to) = (vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        crate::targets::change_layout(recorder, image, COLOUR, from, to)?;
        let Some(&block) = all.first() else { return Ok(()) };
        let range = [vk::ImageSubresourceRange::default()
            .aspect_mask(COLOUR)
            .base_mip_level(block.level)
            .level_count(if block.level < grid.tail { 1 } else { vk::REMAINING_MIP_LEVELS })
            .layer_count(1)];
        if format::block(shape.on_card()) == [1, 1] {
            // SAFETY: the image lives until the commands are done, was made to be copied to, and is in this layout.
            recorder.push(move |on| unsafe {
                let zero = vk::ClearColorValue::default();
                on.gpu.device.cmd_clear_color_image(on.commands, image, to, &zero, &range);
            })?;
        } else if shape.is_encoded() {
            // Blocks of zeros are errors in ASTC, which become zeros.
            for (layer, level, rect) in grid.content(shape, block) {
                let (buffer, offset) = recorder.upload(area(&rect) as u64, |out| out.fill(0))?;
                let copy = copy(shape, layer, level, &rect, offset);
                decode(recorder, image, shape, &[(buffer, copy)])?;
            }
        } else {
            let content = grid.content(shape, block);
            self.copy_in(recorder, image, shape, &content, |_, out| out.fill(0))?;
        }
        // What a block has may change only when the card is done with it.
        recorder.finish()
    }

    fn copy_in(
        &self,
        recorder: &mut Recorder,
        image: vk::Image,
        shape: &Shape,
        content: &[(u32, u32, Rect)],
        mut fill: impl FnMut(usize, &mut [u8]),
    ) -> Result<(), Error> {
        for (index, (layer, level, rect)) in content.iter().enumerate() {
            let (buffer, offset) = recorder.upload(area(rect) as u64, |out| fill(index, out))?;
            // Both live until the commands are done, the image is ready to be copied to, and the buffer has all rows.
            let copy = copy(shape, *layer, *level, rect, offset);
            recorder.copy_to_image(buffer, image, vec![copy])?;
        }
        Ok(())
    }

    /// Whether memory may have something newer.
    pub fn is_stale(&self) -> bool {
        !self.dirty.is_empty()
    }

    /// Memory has just got what is in the image.
    pub fn is_current(&mut self) {
        self.dirty = Ranges::default();
    }

    /// There is room again for blocks that got no memory.
    pub fn retry(&mut self, place: &Place) {
        if std::mem::take(&mut self.lacks) {
            for &[_, size, start] in &place.sorted {
                self.dirty.add(start..start + size);
            }
        }
    }

    /// Memory of the range was written.
    pub fn written(&mut self, place: &Place, range: &Range<u64>) {
        for bytes in place.within(range) {
            self.dirty.add(bytes);
        }
    }

    /// The image's bytes are somewhere else now.
    pub fn moved(&mut self, from: &Place, to: &Place) {
        for bytes in from.differs(to) {
            self.dirty.add(bytes);
        }
        if from.repeats || to.repeats {
            self.is_moved = true;
            for &[_, size, start] in &to.sorted {
                self.dirty.add(start..start + size);
            }
        }
    }

    /// The card is about to write to it. Gives whether something has to be loaded for that.
    pub fn write(&mut self, place: &Place) -> bool {
        let is_new = !std::mem::replace(&mut self.is_written, true);
        if is_new {
            for &[_, size, start] in &place.sorted {
                self.dirty.add(start..start + size);
            }
        }
        is_new
    }

    /// The blocks that bytes of the image are in.
    fn blocks_of(&self, shape: &Shape, bytes: &Range<u64>, found: &mut BTreeSet<Block>) {
        let step = shape.step().max(1);
        let layers = bytes.start / step..bytes.end.div_ceil(step).min(shape.layers.into());
        for layer in layers {
            let mut start = layer * step;
            for level in 0..shape.levels {
                let size = shape.level_bytes(level);
                let both = bytes.start.max(start)..bytes.end.min(start + size);
                if !both.is_empty() {
                    let (row, rows, tiles) = shape.rows(level);
                    let both = both.start - start..both.end - start;
                    for Rect { x, y } in tiles.rects([row, rows, 0], &both) {
                        let first = self.grid.block(layer as u32, level, x.start, y.start);
                        let last = self.grid.block(layer as u32, level, x.end - 1, y.end - 1);
                        for y in first.y..=last.y {
                            found.extend((first.x..=last.x).map(|x| Block { x, y, ..first }));
                        }
                    }
                }
                start += size;
            }
        }
    }

    /// The runs of the image's bytes that a rectangle is in, with the size of its slice, the blocks of the level and where
    /// the level starts.
    fn runs(shape: &Shape, layer: u32, level: u32, rect: &Rect) -> (Vec<Range<u64>>, Level) {
        let before: u64 = (0..level).map(|level| shape.level_bytes(level)).sum();
        let start = shape.step() * u64::from(layer) + before;
        let (row, rows, tiles) = shape.rows(level);
        (tiles.runs([row, rows, 0], rect), Level { start, size: [row, rows, 0], tiles })
    }

    /// Loads what memory may have newer. `make_ready` makes the image ready to be copied to. It is called when everything is
    /// read, just before the copies.
    pub fn load(
        &mut self,
        (recorder, buffers): (&mut Recorder, &mut Buffers),
        image: vk::Image,
        shape: &Shape,
        place: &Place,
        room: Room,
        make_ready: impl FnOnce(&mut Recorder) -> Result<(), Error>,
    ) -> Result<Loaded, Error> {
        if self.is_moved {
            self.start_again(recorder, image, shape, place)?;
        }
        let mut blocks = BTreeSet::new();
        for bytes in self.dirty.within(0..u64::MAX) {
            self.blocks_of(shape, &bytes, &mut blocks);
        }
        if self.has_same() {
            blocks = blocks.iter().map(|it| *self.first.get(it).unwrap_or(it)).collect();
        }
        let mut fresh = Fresh::default();
        let refused =
            self.find_moves((recorder, buffers), shape, place, room, &mut blocks, &mut fresh);
        let refused = match refused {
            Ok(refused) => refused,
            Err(error) => {
                fresh.parts.into_values().for_each(|part| recorder.memory.free(part));
                return Err(error);
            }
        };
        let mut loaded = loop {
            let number = recorder.number();
            let loaded =
                self.load_blocks((recorder, buffers), shape, place, room, &blocks, &mut fresh);
            match loaded {
                // Reading can hand in work, and then the uploads from before are not kept for these commands.
                Ok(_) if recorder.number() != number => {}
                Ok((copies, loaded)) => {
                    self.bind(recorder, image, shape, &mut fresh)?;
                    if copies.is_empty() {
                        break loaded;
                    }
                    make_ready(recorder)?;
                    if format::is_decoded(shape.format) {
                        decode(recorder, image, shape, &copies)?;
                        break loaded;
                    }
                    for copies in copies.chunk_by(|a, b| a.0 == b.0) {
                        // Both live until the commands are done, the image is ready to be copied to, and the buffer has all
                        // rows of each rectangle.
                        let regions = copies.iter().map(|copy| copy.1).collect();
                        recorder.copy_to_image(copies[0].0, image, regions)?;
                    }
                    break loaded;
                }
                Err(error) => {
                    // Nothing was bound to them yet.
                    fresh.parts.into_values().for_each(|part| recorder.memory.free(part));
                    return Err(error);
                }
            }
        };
        loaded.refused += refused;
        self.is_current();
        self.lacks |= loaded.refused != 0;
        Ok(loaded)
    }

    /// Takes those blocks out of `blocks` that the card has something of in its buffers of guest memory, for
    /// [`Sparse::load_on_card`]. What it cannot copy itself is brought to guest memory with one wait. Gives how many blocks got
    /// none of the card's memory.
    fn find_moves(
        &mut self,
        (recorder, buffers): (&mut Recorder, &mut Buffers),
        shape: &Shape,
        place: &Place,
        room: Room,
        blocks: &mut BTreeSet<Block>,
        fresh: &mut Fresh,
    ) -> Result<u64, Error> {
        self.moves.clear();
        let mut found: Vec<(Block, Vec<Range<u64>>)> = Vec::new();
        for &block in &*blocks {
            let mut ranges = Vec::new();
            for (layer, level, rect) in self.grid.content(shape, block) {
                let (runs, Level { start, .. }) = Self::runs(shape, layer, level, &rect);
                let pieces = runs
                    .into_iter()
                    .flat_map(|run| place.pieces(start + run.start..start + run.end));
                let ranges_of = pieces.filter_map(|piece| Some(piece.at?..piece.at? + piece.size));
                ranges.extend(ranges_of.filter(|range| buffers.is_on_card(range)));
            }
            if !ranges.is_empty() {
                found.push((block, ranges));
            }
        }
        if !Self::can_tile(shape, place) {
            let ranges: Vec<_> = found.into_iter().flat_map(|(_, ranges)| ranges).collect();
            return buffers.download_all(recorder, &ranges).map(|()| 0);
        }
        let mut refused = 0;
        for (block, _) in found {
            blocks.remove(&block);
            if self.claim(recorder, room, block, fresh)? {
                self.empty.remove(&block);
                self.moves.push(block);
            } else {
                refused += 1;
            }
        }
        Ok(refused)
    }

    /// Takes some of the card's memory for a block that has none. Gives `false` when there is no room.
    fn claim(
        &self,
        recorder: &mut Recorder,
        room: Room,
        block: Block,
        fresh: &mut Fresh,
    ) -> Result<bool, Error> {
        if self.parts.contains_key(&block) || fresh.parts.contains_key(&block) {
            return Ok(true);
        }
        let bytes = self.grid.bytes(block);
        if room.taken + fresh.bytes + bytes > room.most {
            return Ok(false);
        }
        match recorder.memory.take(self.grid.needs(block), Purpose::Card, true) {
            Ok(part) => {
                fresh.bytes += bytes;
                fresh.parts.insert(block, part);
                Ok(true)
            }
            Err(error @ Error::Call(_, vk::Result::ERROR_DEVICE_LOST)) => Err(error),
            Err(_) => Ok(false),
        }
    }

    /// Whether [`Sparse::load_on_card`] has something to do.
    pub fn has_moves(&self) -> bool {
        !self.moves.is_empty()
    }

    /// Copies what the last [`Sparse::load`] left to the card. The image is ready to be copied to.
    pub fn load_on_card(
        &mut self,
        on: (&mut Recorder, &mut Buffers),
        image: vk::Image,
        shape: &Shape,
        place: &Place,
    ) -> Result<(), Error> {
        let moves = std::mem::take(&mut self.moves);
        self.tile(on, image, (shape, place), &moves, false)
    }

    /// Whether the card can put the pixels in blocks itself.
    fn can_tile(shape: &Shape, place: &Place) -> bool {
        let is_even = |at: u64| at.is_multiple_of(tiling::PIECE);
        !format::is_decoded(shape.format)
            && format::pixel_bytes(shape.format, COLOUR).is_power_of_two()
            && place.sorted.iter().all(|&[at, _, start]| is_even(at) && is_even(start))
    }

    /// Lets the card copy blocks between the image and its buffers of guest memory, without waiting for it.
    fn tile(
        &self,
        (recorder, buffers): (&mut Recorder, &mut Buffers),
        image: vk::Image,
        (shape, place): (&Shape, &Place),
        mut blocks: &[Block],
        to_blocks: bool,
    ) -> Result<(), Error> {
        /// About as many bytes are copied at once.
        const MOST: u64 = 64 << 20;
        let [wide, _] = format::block(shape.format);
        let bytes = format::pixel_bytes(shape.format, COLOUR);
        while !blocks.is_empty() {
            let (mut count, mut size, mut rows_size) = (0, 0, 0);
            let (mut runs, mut slices, mut copies) = (Vec::new(), Vec::new(), Vec::new());
            // Two of the card's blocks can be in one of the guest's. Then both work on the same bytes.
            let mut known: QuickMap<u64, u64> = QuickMap::default();
            for &block in blocks {
                if size >= MOST {
                    break;
                }
                count += 1;
                for (layer, level, rect) in self.grid.content(shape, block) {
                    let (row, rows, tiles) = shape.rows(level);
                    let (_, Level { start, .. }) = Self::runs(shape, layer, level, &rect);
                    let place_of = |run: Range<u64>| {
                        *known.entry(start + run.start).or_insert_with(|| {
                            let at = size;
                            size += run.end - run.start;
                            runs.push(start + run.start..start + run.end);
                            at
                        })
                    };
                    slices.extend(Slice::of_rect(tiles, [row, rows], &rect, place_of, rows_size));
                    let pitch = (rect.x.len() as u32).next_multiple_of(64);
                    let copy = copy(shape, layer, level, &rect, rows_size);
                    copies.push(copy.buffer_row_length(pitch / bytes * wide));
                    rows_size += u64::from(pitch) * rect.y.len() as u64;
                }
            }
            blocks = &blocks[count..];
            let Some(all) = tiling::Blocks::new(recorder, buffers, place, &runs, to_blocks)? else {
                unreachable!(
                    "`can_tile` looked at the pieces, and a card can bind more than `MOST`"
                )
            };
            // Both live until the commands are done, the image is in the layout for it, and the buffer has a place for all rows
            // of each rectangle.
            all.run(recorder, buffers, &slices, rows_size, |recorder, rows| {
                if to_blocks {
                    recorder.copy_from_image(image, rows, copies)
                } else {
                    recorder.copy_to_image(rows, image, copies)
                }
            })?;
        }
        Ok(())
    }

    /// Fills buffers with what the blocks have in memory. Gives the copies, and in `fresh` memory for blocks without any.
    fn load_blocks(
        &mut self,
        (recorder, buffers): (&mut Recorder, &mut Buffers),
        shape: &Shape,
        place: &Place,
        room: Room,
        blocks: &BTreeSet<Block>,
        fresh: &mut Fresh,
    ) -> Result<(Vec<(vk::Buffer, vk::BufferImageCopy)>, Loaded), Error> {
        let mut copies = Vec::new();
        let mut loaded = Loaded::default();
        let mut memory = Vec::new();
        for &block in blocks {
            // The runs of each rectangle, and where the bytes of each run are in `memory`.
            let mut parts = Vec::new();
            let mut has_memory = false;
            memory.clear();
            for (layer, level, rect) in self.grid.content(shape, block) {
                let (runs, level_of) = Self::runs(shape, layer, level, &rect);
                let mut starts = Vec::with_capacity(runs.len());
                for run in &runs {
                    let from = memory.len();
                    memory.resize(from + (run.end - run.start) as usize, 0);
                    let there = level_of.start + run.start..level_of.start + run.end;
                    has_memory |= place.pieces(there.clone()).any(|piece| piece.at.is_some());
                    place.read(recorder, buffers, there.start, &mut memory[from..])?;
                    starts.push(from);
                }
                parts.push((layer, level, rect, runs, level_of, starts));
            }
            if !self.parts.contains_key(&block) && !fresh.parts.contains_key(&block) {
                // Without the card's memory it is zeros already.
                if !has_memory || !self.is_written && memory.iter().all(|byte| *byte == 0) {
                    continue;
                }
                if !self.claim(recorder, room, block, fresh)? {
                    loaded.refused += 1;
                    continue;
                }
            }
            if has_memory {
                self.empty.remove(&block);
            } else {
                self.empty.insert(block);
            }
            for (layer, level, rect, runs, Level { size, tiles, .. }, starts) in parts {
                let (buffer, offset) = recorder.upload(area(&rect) as u64, |out| {
                    for (run, from) in runs.iter().zip(starts) {
                        let bytes = &memory[from..from + (run.end - run.start) as usize];
                        tiles.take(bytes, run.start, out, size, rect.clone());
                    }
                })?;
                copies.push((buffer, copy(shape, layer, level, &rect, offset)));
            }
        }
        loaded.taken = fresh.bytes;
        Ok((copies, loaded))
    }

    /// Gives blocks their memory.
    fn bind(
        &mut self,
        recorder: &mut Recorder,
        image: vk::Image,
        shape: &Shape,
        fresh: &mut Fresh,
    ) -> Result<(), Error> {
        if fresh.parts.is_empty() {
            return Ok(());
        }
        let mut binds = Binds::default();
        for (&first, part) in &fresh.parts {
            for block in self.with_others(first) {
                binds.add((&self.grid, shape), block, (part.memory, part.offset), false);
            }
        }
        // They count as the image's first, so that they are kept whatever comes of it.
        self.bytes += std::mem::take(&mut fresh.bytes);
        self.parts.extend(std::mem::take(&mut fresh.parts));
        recorder.bind(image, binds.blocks, binds.tails, false)
    }

    /// Takes the memory from blocks that lost the guest's. Gives how many bytes that are.
    pub fn trim(
        &mut self,
        recorder: &mut Recorder,
        image: vk::Image,
        shape: &Shape,
    ) -> Result<u64, Error> {
        if self.empty.is_empty() {
            return Ok(0);
        }
        let zeros = self.zeros.as_ref().map(|part| (part.memory, part.offset));
        let to = zeros.unwrap_or((vk::DeviceMemory::null(), 0));
        let mut binds = Binds::default();
        let mut old = Vec::new();
        let mut bytes = 0;
        for block in std::mem::take(&mut self.empty) {
            if let Some(part) = self.parts.remove(&block) {
                for block in self.with_others(block) {
                    binds.add((&self.grid, shape), block, to, zeros.is_some());
                }
                bytes += self.grid.bytes(block);
                old.push(part);
            }
        }
        self.bytes -= bytes;
        let result = recorder.bind(image, binds.blocks, binds.tails, true);
        old.into_iter().for_each(|part| recorder.retire(Garbage::Part(part)));
        result.map(|()| bytes)
    }

    /// Writes the image to memory. The image is ready to be copied from.
    pub fn store(
        &self,
        (recorder, buffers): (&mut Recorder, &mut Buffers),
        image: vk::Image,
        shape: &Shape,
        place: &Place,
    ) -> Result<(), Error> {
        let mut blocks: Vec<_> = self.parts.keys().copied().collect();
        blocks.sort_unstable();
        if Self::can_tile(shape, place) {
            return self.tile((recorder, buffers), image, (shape, place), &blocks, true);
        }
        let mut parts = Vec::new();
        let mut size = 0;
        for block in blocks {
            for (layer, level, rect) in self.grid.content(shape, block) {
                let start = size;
                size += (area(&rect) as u64).next_multiple_of(16);
                parts.push((layer, level, rect, start));
            }
        }
        if parts.is_empty() {
            return Ok(());
        }
        let pixels = recorder.read_back(size, |recorder, to| {
            let copies =
                parts.iter().map(|(l, level, rect, at)| copy(shape, *l, *level, rect, *at));
            // The image lives until the commands are done and is in the layout for it, and `to` has room.
            recorder.copy_from_image(image, to, copies.collect())
        })?;
        let mut memory = Vec::new();
        for (layer, level, rect, at) in &parts {
            let (runs, Level { start, size, tiles }) = Self::runs(shape, *layer, *level, rect);
            let rows = &pixels[*at as usize..][..area(rect)];
            for run in runs {
                memory.resize((run.end - run.start) as usize, 0);
                place.read(recorder, buffers, start + run.start, &mut memory)?;
                tiles.put(rows, &mut memory, run.start, size, rect.clone());
                place.write(recorder, buffers, start + run.start, &memory)?;
            }
        }
        Ok(())
    }

    /// All of its memory, to be freed with the image.
    pub fn into_parts(self) -> Vec<Part> {
        self.parts.into_values().chain(self.zeros).collect()
    }
}

/// A level of a layer in the bytes of an image: where it starts, the size of a slice, and its blocks.
struct Level {
    start: u64,
    size: [u32; 3],
    tiles: Tiles,
}

/// Makes the image. `None` when the card does not want to.
pub fn image(gpu: &Gpu, info: &vk::ImageCreateInfo<'_>) -> Option<vk::Image> {
    // SAFETY: the callers ask only for formats that the card has for this use, and for sizes inside of its limits.
    unsafe { gpu.device.create_image(info, None) }.named("vkCreateImage").ok()
}
