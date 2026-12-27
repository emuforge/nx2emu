//! Images: targets and textures, by the address of their first byte.
//!
//! An image is loaded from guest memory when it is new, and again when something else has written its bytes. For each byte
//! at most one image has the newest that memory does not have. Another image over the same bytes gets it through guest memory,
//! or from image to image where both have the same pixels there: a layer or level of an array that is drawn as a target of its
//! own. Such images stay beside each other, and each knows which of the others are behind it.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

use ash::vk;
use nx2_types::{GpuVa, PAddr, QuickMap, QuickSet};

use crate::astc;
use crate::buffers::Buffers;
use crate::format;
use crate::gpu::{Error, Gpu, Named};
use crate::memory::{Part, Purpose};
use crate::record::{Garbage, Recorder};
use crate::sparse::{self, Loaded, Place, Room, Sparse};
use crate::tiles::{Rect, Tiles};
use crate::{Images, tiling};

/// What makes two targets the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    /// Where it is.
    pub at: PAddr,
    /// The format in the guest's memory. The card's image can have another, by [`format::on_card`].
    pub format: vk::Format,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Layers, or slices of a volume.
    pub layers: u32,
    /// It is a volume.
    pub volume: bool,
    /// Levels, each half as large as the one before it.
    pub levels: u32,
    /// How its pixels lie in memory.
    pub tiles: Tiles,
    /// Of a depth of 24 bits with a stencil: the stencil is in the low byte.
    pub low_stencil: bool,
    /// The image keeps every bit that memory has. A depth of 24 bits in one of 32 does not.
    pub is_exact: bool,
    /// Decoded pixels are not made smaller again.
    pub keeps_pixels: bool,
}

/// A part of an image that is in one piece of memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    /// How many bytes of the image are in front of it.
    pub start: u64,
    /// Where it is. `None` where there is no memory: that reads as zeros, and what is written there is lost.
    pub at: Option<u64>,
    pub size: u64,
}

/// The part of an image that a view shows, and how.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub format: vk::Format,
    pub kind: vk::ImageViewType,
    pub aspects: vk::ImageAspectFlags,
    pub first_layer: u32,
    pub layers: u32,
    pub first_level: u32,
    pub levels: u32,
    pub swizzle: [vk::ComponentSwizzle; 4],
}

/// A target.
pub struct Target {
    pub shape: Shape,
    /// Where its bytes are.
    pub place: Arc<Place>,
    pub image: vk::Image,
    parts: Vec<Part>,
    /// It has memory only in parts.
    pub sparse: Option<Sparse>,
    views: Vec<(View, vk::ImageView)>,
    layout: vk::ImageLayout,
    /// The number of the last commands ([`Recorder::number`]) that use it.
    used: u64,
    /// When it was last asked for, as a count.
    pub drawn: u64,
    /// When something last wrote to it, as a count.
    wrote: u64,
    /// The last picture that it was used for.
    picture: u64,
    /// Its bytes in memory are newer than the image.
    stale: bool,
    /// The others that have some of its memory.
    near: Vec<Near>,
}

/// Another image that has some of the memory of one.
#[derive(Clone, Copy, Debug)]
struct Near {
    index: usize,
    /// What both have pixel by pixel, when that is all that they share.
    shared: Option<Shared>,
    /// It has not got yet what was drawn here.
    is_behind: bool,
}

/// Levels and layers that two images have, with the same bytes at the same places.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shared {
    /// The first level and layer in the one, and in the other.
    ours: [u32; 2],
    theirs: [u32; 2],
    /// How many levels and layers.
    count: [u32; 2],
    /// The width and height of the first level that both have.
    size: [u32; 2],
}

impl Shared {
    /// The same as the other one sees it.
    fn turned(self) -> Self {
        Self { ours: self.theirs, theirs: self.ours, ..self }
    }

    /// Whether both write some of the same layers and levels of `theirs`.
    fn meets(&self, other: &Self) -> bool {
        (0..2).all(|axis| {
            let end = |it: &Self| it.theirs[axis] + it.count[axis];
            self.theirs[axis] < end(other) && other.theirs[axis] < end(self)
        })
    }
}

/// All targets.
#[derive(Default)]
pub struct Targets {
    list: Vec<Target>,
    /// Those that have pixels that memory does not have, and a number that is another one after each change of the set.
    owners: BTreeSet<usize>,
    pub owned: u64,
    /// Which of them have memory in a block of [`BLOCK`] bytes.
    blocks: QuickMap<u64, Vec<usize>>,
    /// What [`Targets::get`] found before, by the address of the place. That is kept so that no other one gets its address.
    known: QuickMap<(Shape, usize), (usize, Arc<Place>)>,
    /// The same for [`Targets::sparse`], and the names of all of them.
    known_sparse: QuickMap<(Shape, (u32, GpuVa)), usize>,
    names: QuickSet<(u32, GpuVa)>,
    count: u64,
    picture: u64,
    /// How often images were dropped. An [`Index`] from before is another one's then.
    pub dropped: u64,
    /// What was dropped, and in which picture.
    gone: QuickMap<Shape, u64>,
    /// How often a dropped image was made again: within [`SOON`] pictures, and later.
    pub again: [u64; 2],
}

/// Pictures in which an image that comes back was dropped for nothing.
const SOON: u64 = 60;

/// From how many bytes of pixels in the first level on, ASTC becomes BC7. The number is a guess: the colours of smaller images
/// stay exact.
const ENCODED: u64 = 1 << 20;

/// Targets are found by the blocks of memory of this size that they are in.
const BLOCK: u64 = 64 << 10;

/// More than these are not kept of what was found before.
const MOST: usize = 1 << 14;

/// A number for a target in the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Index(usize);

impl Shape {
    /// For reports.
    pub fn name(&self) -> String {
        let Self { format, width, height, at, .. } = self;
        format!("{format:?} of {width} x {height} at {:#x}", at.0)
    }

    /// The width, height and slices of a level.
    pub fn level(&self, level: u32) -> [u32; 3] {
        let slices = if self.volume { self.layers } else { 1 };
        [self.width, self.height, slices].map(|size| (size >> level).max(1))
    }

    /// The bytes of a row of a level without what is between rows, how many rows there are, and the blocks.
    pub fn rows(&self, level: u32) -> (u32, u32, Tiles) {
        // In memory a depth of 24 bits with its stencil has 4 bytes, and one of 32 bits 8.
        let bytes = match self.format {
            vk::Format::D32_SFLOAT_S8_UINT => 8,
            vk::Format::S8_UINT => 1,
            format => format::pixel_bytes(format, vk::ImageAspectFlags::COLOR),
        };
        let [width, height, slices] = self.level(level);
        let [wide, tall] = format::block(self.format);
        let rows = height.div_ceil(tall);
        let row = width.div_ceil(wide) * bytes;
        let mut tiles = self.tiles;
        // A level that is not larger than one block has no wider rows.
        if row <= 64 << tiles.wide || rows <= 8 << tiles.height || slices < 1 << tiles.depth {
            tiles.wide = 0;
        }
        if self.levels > 1 {
            tiles = tiles.level(rows, slices);
        }
        (row, rows, tiles)
    }

    /// Bytes of a level of one layer, or of the volume.
    pub fn level_bytes(&self, level: u32) -> u64 {
        let (row, rows, tiles) = self.rows(level);
        tiles.size(row, rows, self.level(level)[2])
    }

    /// Bytes of one layer, or of the volume.
    fn layer(&self) -> u64 {
        (0..self.levels).map(|level| self.level_bytes(level)).sum()
    }

    /// Bytes from one layer to the next. Without a word on it, a layer starts with a block.
    pub fn step(&self) -> u64 {
        if self.tiles.layer != 0 {
            return self.tiles.layer;
        }
        if self.tiles.wide != 0 {
            let Tiles { height, depth, wide, .. } = self.tiles;
            return self.layer().next_multiple_of(512 << (height + depth + wide));
        }
        let (_, rows, _) = self.rows(0);
        let tiles = self.tiles.level(rows, self.level(0)[2]);
        self.layer().next_multiple_of(512 << (tiles.height + tiles.depth))
    }

    /// The same, with a word on whether the card keeps the depths of a format number bit by bit.
    pub fn kept_by(self, gpu: &Gpu, number: u32) -> Self {
        let is_exact = match number {
            0x14..=0x16 => gpu.depth_format(number) == format::depth(number).first().copied(),
            _ => true,
        };
        Self { is_exact, keeps_pixels: gpu.exact_textures, ..self }
    }

    /// The bytes it takes in memory.
    pub fn bytes(&self) -> Range<u64> {
        let more = if self.volume { 0 } else { u64::from(self.layers) - 1 };
        self.at.0..self.at.0 + self.step() * more + self.layer()
    }

    /// The level and layer that start at a byte of this image and have the pixels of `other` in the same order.
    fn part(&self, other: &Self, at: u64) -> Option<(u32, u32)> {
        let (layer, mut rest) = (at / self.step(), at % self.step());
        let tiles = |tiles: Tiles| Tiles { layer: 0, ..tiles };
        for level in 0..self.levels {
            if rest == 0 {
                let ((row, rows, blocks), wanted) = (self.rows(level), other.rows(0));
                let is_it = self.level(level) == other.level(0)
                    && (row, rows, tiles(blocks)) == (wanted.0, wanted.1, tiles(wanted.2));
                return is_it.then_some((level, layer as u32));
            }
            rest = rest.checked_sub(self.level_bytes(level))?;
        }
        None
    }

    /// The part of this image that `other` is, which starts at byte `at` of it and has the same pixels in the same order. The
    /// sizes can differ inside of the last blocks.
    fn shared(&self, other: &Self, at: u64) -> Option<Shared> {
        let is_raw = |shape: &Self| !shape.volume && shape.on_card() == shape.format;
        let colour = vk::ImageAspectFlags::COLOR;
        let is_plain = |shape: &Self| {
            format::aspects(shape.format) == colour && format::block(shape.format) == [1, 1]
        };
        let bytes = |shape: &Self| format::pixel_bytes(shape.format, colour);
        // Copies take the bits of colours as they are.
        let is_same = self.format == other.format && self.low_stencil == other.low_stencil
            || is_plain(self) && is_plain(other) && bytes(self) == bytes(other);
        if !is_raw(self) || !is_raw(other) || !is_same {
            return None;
        }
        let (layer, mut rest) = ((at / self.step()) as u32, at % self.step());
        let mut level = 0;
        while rest != 0 {
            if level == self.levels {
                return None;
            }
            rest = rest.checked_sub(self.level_bytes(level))?;
            level += 1;
        }
        let (ours, theirs) = (self.level(level), other.level(0));
        let blocks = |shape: &Self, level| {
            let (row, rows, tiles) = shape.rows(level);
            let count = if tiles.pitch != 0 { [0; 2] } else { tiles.blocks([row, rows, 1]) };
            (count, Tiles { layer: 0, ..tiles })
        };
        let fits = level + other.levels <= self.levels
            && layer + other.layers <= self.layers
            && (other.layers == 1 || self.step() == other.step())
            && (ours == theirs || other.levels == 1 && format::block(self.format) == [1, 1])
            && (0..other.levels).all(|more| blocks(self, level + more) == blocks(other, more));
        fits.then(|| Shared {
            ours: [level, layer],
            theirs: [0, 0],
            count: [other.levels, other.layers],
            size: [ours[0].min(theirs[0]), ours[1].min(theirs[1])],
        })
    }

    /// The format that the image has on the card. ASTC is decoded, and becomes BC7 where the pixels would take much. the upstream reference
    /// makes BC3 of all ASTC of this console on cards with less than 20 GiB.
    pub fn on_card(&self) -> vk::Format {
        let format = format::on_card(self.format);
        if self.is_encoded() { format::encoded(format) } else { format }
    }

    /// Whether decoded pixels are made smaller again.
    pub fn is_encoded(&self) -> bool {
        let pixels = u64::from(self.width) * u64::from(self.height) * u64::from(self.layers);
        let can_be = format::is_decoded(self.format) && !self.volume && !self.keeps_pixels;
        can_be && pixels * 4 >= ENCODED
    }

    /// Whether an image of this shape can stand for one of `other`.
    fn has(&self, other: &Self) -> bool {
        let tiles = |shape: &Self| Tiles { layer: 0, ..shape.tiles };
        let layers = if self.volume {
            self.layers == other.layers
        } else {
            self.layers >= other.layers && (other.layers == 1 || self.step() == other.step())
        };
        let levels = self.levels == other.levels
            || self.levels > other.levels && {
                // With several levels, the first one can have smaller blocks.
                self.rows(0) == other.rows(0)
            };
        (self.format, self.width, self.height, self.volume, self.low_stencil)
            == (other.format, other.width, other.height, other.volume, other.low_stencil)
            && tiles(self) == tiles(other)
            && layers
            && levels
    }
}

impl Targets {
    /// The image of this shape. It counts as used. A new one has nothing yet.
    pub fn get(
        &mut self,
        recorder: &mut Recorder,
        shape: Shape,
        place: Arc<Place>,
    ) -> Result<Index, Error> {
        self.count += 1;
        let is_it = |target: &Target| {
            target.shape.has(&shape)
                && target.sparse.is_none()
                && (Arc::ptr_eq(&target.place, &place) || target.place.starts_with(&place))
        };
        let name = (shape, Arc::as_ptr(&place) as usize);
        let index = match self.known.get(&name) {
            Some(&(index, _)) => index,
            None => {
                let index = match self.list.iter().position(is_it) {
                    Some(index) => index,
                    None => {
                        let target = Target::new(recorder, shape, place.clone())?;
                        self.comes_back(&shape);
                        self.add(target)
                    }
                };
                if self.known.len() >= MOST {
                    self.known.clear();
                }
                self.known.insert(name, (index, place));
                index
            }
        };
        (self.list[index].drawn, self.list[index].picture) = (self.count, self.picture);
        Ok(Index(index))
    }

    /// The image of this shape that has memory only in parts, by its address space and address there. `None` when the card
    /// cannot do that.
    pub fn sparse(
        &mut self,
        recorder: &mut Recorder,
        shape: Shape,
        name: (u32, GpuVa),
        place: Arc<Place>,
    ) -> Result<Option<Index>, Error> {
        self.count += 1;
        let is_it = |target: &Target| {
            target.sparse.as_ref().is_some_and(|sparse| sparse.name == name)
                && target.shape.has(&shape)
        };
        let index = match self.known_sparse.get(&(shape, name)) {
            Some(&index) => index,
            None => {
                let index = match self.list.iter().position(is_it) {
                    Some(index) => index,
                    None => {
                        let target = Target::new_sparse(recorder, shape, name, place.clone())?;
                        let Some(target) = target else { return Ok(None) };
                        self.comes_back(&shape);
                        self.add(target)
                    }
                };
                if self.known_sparse.len() >= MOST {
                    self.known_sparse.clear();
                }
                self.known_sparse.insert((shape, name), index);
                index
            }
        };
        let target = &mut self.list[index];
        (target.drawn, target.picture) = (self.count, self.picture);
        if !Arc::ptr_eq(&target.place, &place) {
            self.unlink(index);
            self.list[index].move_to(place);
            self.link(index);
            if self.owners.contains(&index) {
                self.owned += 1;
            }
        }
        Ok(Some(Index(index)))
    }

    /// Counts a new image that was dropped before.
    fn comes_back(&mut self, shape: &Shape) {
        if let Some(when) = self.gone.remove(shape) {
            self.again[usize::from(self.picture - when > SOON)] += 1;
        }
    }

    /// Counts an image as used, as [`Targets::get`] does.
    pub fn used(&mut self, index: Index) {
        self.count += 1;
        let target = &mut self.list[index.0];
        (target.drawn, target.picture) = (self.count, self.picture);
    }

    /// Adds one to the list.
    fn add(&mut self, target: Target) -> usize {
        let index = self.list.len();
        self.names.extend(target.sparse.as_ref().map(|sparse| sparse.name));
        self.list.push(target);
        self.link(index);
        index
    }

    /// The blocks of memory that a place is in.
    fn blocks_of(place: &Place) -> impl Iterator<Item = u64> + '_ {
        let mut last = None;
        place
            .memory()
            .iter()
            .flat_map(|range| range.start / BLOCK..range.end.div_ceil(BLOCK))
            .filter(move |&block| last.replace(block) != Some(block))
    }

    /// Notes where the memory of one is, and who else has some of it.
    fn link(&mut self, index: usize) {
        let place = self.list[index].place.clone();
        let mut near = Vec::new();
        for block in Self::blocks_of(&place) {
            let here = self.blocks.entry(block).or_default();
            near.extend_from_slice(here);
            here.push(index);
        }
        near.sort_unstable();
        near.dedup();
        near.retain(|&other| self.list[other].place.meets(&place));
        let mut all = Vec::with_capacity(near.len());
        for other in near {
            let shared = self.list[index].shared(&self.list[other]);
            all.push(Near { index: other, shared, is_behind: false });
            let shared = shared.map(Shared::turned);
            self.list[other].near.push(Near { index, shared, is_behind: false });
        }
        self.list[index].near = all;
    }

    /// Takes back what [`Targets::link`] noted.
    fn unlink(&mut self, index: usize) {
        for block in Self::blocks_of(&self.list[index].place.clone()) {
            if let Some(here) = self.blocks.get_mut(&block) {
                here.retain(|&it| it != index);
            }
        }
        for other in std::mem::take(&mut self.list[index].near) {
            self.list[other.index].near.retain(|it| it.index != index);
        }
    }

    /// Whether a target has pixels that memory does not have.
    pub fn is_only_here(&self, index: Index) -> bool {
        self.owners.contains(&index.0)
    }

    /// Notes whether a target has pixels that memory does not have.
    pub fn set_only_here(&mut self, index: Index, is: bool) {
        let is_new = if is { self.owners.insert(index.0) } else { self.owners.remove(&index.0) };
        self.owned += u64::from(is_new);
    }

    /// The image that [`Targets::sparse`] would give another place, when it has or gets memory at several of its places.
    pub fn moved(&self, shape: &Shape, name: (u32, GpuVa), place: &Arc<Place>) -> Option<Index> {
        let is_it = |target: &Target| {
            target.sparse.as_ref().is_some_and(|sparse| sparse.name == name)
                && target.shape.has(shape)
        };
        let known = self.known_sparse.get(&(*shape, name)).copied();
        let index = known.or_else(|| self.list.iter().position(is_it))?;
        let old = &self.list[index].place;
        (!Arc::ptr_eq(old, place) && (old.repeats || place.repeats)).then_some(Index(index))
    }

    /// Whether [`Targets::sparse`] has one already.
    pub fn is_sparse(&self, shape: &Shape, name: (u32, GpuVa)) -> bool {
        if !self.names.contains(&name) {
            return false;
        }
        if self.known_sparse.contains_key(&(*shape, name)) {
            return true;
        }
        let has_name = |target: &&Target| target.sparse.as_ref().is_some_and(|it| it.name == name);
        self.list.iter().filter(has_name).any(|target| target.shape.has(shape))
    }

    /// The level and the layer or slice of an image whose bytes are those of `shape`, which has one of each. One that is up to
    /// date goes first.
    pub fn part(&self, shape: &Shape, place: &Place) -> Option<(Index, u32, u32)> {
        let start = place.start().filter(|_| shape.layers == 1 && shape.levels == 1)?;
        let mut best = (false, 0);
        let mut found = None;
        for &index in self.blocks.get(&(start / BLOCK)).into_iter().flatten() {
            let target = &self.list[index];
            let rank = (!target.is_stale(), target.drawn);
            if target.shape.format != shape.format
                || target.shape.volume
                || found.is_some() && best >= rank
            {
                continue;
            }
            for at in target.place.within(&(start..start + 1)) {
                if let Some((level, layer)) = target.shape.part(shape, at.start)
                    && target.place.has_at(at.start, place)
                {
                    (best, found) = (rank, Some((Index(index), level, layer)));
                }
            }
        }
        found
    }

    /// Whether an image did not get all of the memory that it needs.
    pub fn lacks(&self) -> bool {
        self.list.iter().any(|target| target.sparse.as_ref().is_some_and(|sparse| sparse.lacks))
    }

    /// What is used from now on is for the next picture.
    pub fn next_picture(&mut self) {
        self.picture += 1;
    }

    /// The images that no picture used for a while, the oldest first.
    pub fn unused(&self, pictures: u64) -> Vec<Index> {
        let mut all: Vec<_> = (0..self.list.len())
            .filter(|&i| self.list[i].picture + pictures <= self.picture)
            .map(Index)
            .collect();
        all.sort_by_key(|index| self.list[index.0].drawn);
        all
    }

    /// Destroys images, the last use of which can still be running. `kept` is the same image before and after this.
    pub fn drop_all(&mut self, recorder: &mut Recorder, gone: &[Index], kept: &mut Option<Index>) {
        self.dropped += 1;
        let mut place = 0;
        let last = kept.take();
        let owners = std::mem::take(&mut self.owners);
        self.owned += 1;
        self.names.clear();
        self.blocks.clear();
        // The new numbers of those that stay.
        let mut numbers = vec![None; self.list.len()];
        let gone: QuickSet<_> = gone.iter().map(|index| index.0).collect();
        let behind = self.list.iter().enumerate().flat_map(|(index, target)| {
            let behind = target.near.iter().filter(|near| near.is_behind);
            behind.map(move |near| (index, near.index))
        });
        let behind: Vec<_> = behind.collect();
        for (number, target) in std::mem::take(&mut self.list).into_iter().enumerate() {
            if gone.contains(&number) {
                self.gone.insert(target.shape, self.picture);
                recorder.retire(target.into_garbage());
                continue;
            }
            numbers[number] = Some(place);
            if last == Some(Index(number)) {
                *kept = Some(Index(place));
            }
            if owners.contains(&number) {
                self.owners.insert(place);
            }
            self.add(target);
            place += 1;
        }
        for (index, other) in behind {
            if let (Some(index), Some(other)) = (numbers[index], numbers[other]) {
                self.set_behind(index, other, true);
            }
        }
        // What was found before stays found, as looking through all images for each texture takes long.
        let renumber = |index: &mut usize| numbers[*index].map(|new| *index = new).is_some();
        self.known.retain(|_, (index, _)| renumber(index));
        self.known_sparse.retain(|_, index| renumber(index));
        // Some may have been refused memory before.
        for target in &mut self.list {
            if let Some(sparse) = &mut target.sparse {
                sparse.retry(&target.place);
            }
        }
    }

    /// The images other than `index` that have something of its memory that memory does not have, and have to write it there
    /// before `index` gets it.
    pub fn newer_than(&self, index: Index) -> Vec<Index> {
        let near = self.list[index.0].near.iter();
        near.filter(|near| near.shared.is_none() && self.owners.contains(&near.index))
            .map(|near| Index(near.index))
            .collect()
    }

    /// The images that nobody can see any more once all pixels of `index` are written, and that have something that memory does
    /// not have.
    pub fn newer_inside(&self, index: Index) -> Vec<Index> {
        let Target { shape, place, near, .. } = &self.list[index.0];
        // Between layers there can be levels of another image.
        let has_gaps = shape.layers > 1 && !shape.volume && shape.step() != shape.layer();
        let is_inside = |near: &&Near| {
            let other = &self.list[near.index];
            match near.shared {
                Some(shared) => {
                    let [width, height, _] = other.shape.level(0);
                    shared.theirs == [0, 0]
                        && shared.count == [other.shape.levels, other.shape.layers]
                        && shared.size == [width, height]
                }
                None => !has_gaps && other.place.is_in(place),
            }
        };
        near.iter()
            .filter(|near| self.owners.contains(&near.index))
            .filter(is_inside)
            .map(|near| Index(near.index))
            .collect()
    }

    /// Notes whether one image has not got yet what was drawn to another.
    fn set_behind(&mut self, drawn: usize, other: usize, is: bool) {
        let near = &mut self.list[drawn].near;
        if let Some(near) = near.iter_mut().find(|near| near.index == other) {
            near.is_behind = is && near.shared.is_some();
        }
    }

    /// The images that `index` has pixels in common with and that have something newer, in the order in which they were
    /// written: those that it is behind, or `every` one.
    fn sources(&self, index: usize, every: bool) -> Vec<(usize, Shared)> {
        let near = self.list[index].near.iter().filter(|near| self.owners.contains(&near.index));
        let mut all: Vec<_> = near
            .filter_map(|near| Some((near.index, near.shared?.turned())))
            .filter(|&(other, _)| {
                every || self.list[other].near.iter().any(|it| it.index == index && it.is_behind)
            })
            .collect();
        all.sort_by_key(|&(other, _)| self.list[other].wrote);
        all
    }

    /// Whether other images have something newer for each pixel of an image, so that nothing of it has to come from memory.
    pub fn is_covered(&self, index: Index) -> bool {
        let shape = &self.list[index.0].shape;
        let sources = self.sources(index.0, true);
        let mut parts =
            (0..shape.levels).flat_map(|level| (0..shape.layers).map(move |at| [level, at]));
        !sources.is_empty()
            && parts.all(|part| {
                sources.iter().any(|(_, shared)| {
                    let [first, _] = shared.theirs;
                    let [width, height, _] = shape.level(first);
                    let is_in = |axis: usize| {
                        let from = shared.theirs[axis];
                        (from..from + shared.count[axis]).contains(&part[axis])
                    };
                    is_in(0) && is_in(1) && shared.size == [width, height]
                })
            })
    }

    /// Copies what other images have that is newer from image to image: of those that it is behind, or of `every` one that
    /// has something that memory does not have. It says how many there were.
    pub fn catch_up(
        &mut self,
        recorder: &mut Recorder,
        index: Index,
        every: bool,
    ) -> Result<u64, Error> {
        let sources = self.sources(index.0, every);
        for (at, &(other, shared)) in sources.iter().enumerate() {
            let is_over = sources[..at].iter().any(|(_, before)| before.meets(&shared));
            self.give(recorder, other, index.0, shared, at == 0 || is_over)?;
        }
        Ok(sources.len() as u64)
    }

    /// Copies what `from` shares with `to`. With `waits`, after everything that wrote to `to` before.
    fn give(
        &mut self,
        recorder: &mut Recorder,
        from: usize,
        to: usize,
        shared: Shared,
        waits: bool,
    ) -> Result<(), Error> {
        let Ok([source, target]) = self.list.get_disjoint_mut([from, to]) else { return Ok(()) };
        source.copy_part(recorder, target, shared, waits)?;
        self.set_behind(from, to, false);
        Ok(())
    }

    /// Memory has what was drawn to an image. Those that are behind it get it from there when they are used, but for those
    /// that have something newer themselves.
    pub fn stored(&mut self, recorder: &mut Recorder, index: Index) -> Result<(), Error> {
        for near in self.list[index.0].near.clone() {
            if let Some(shared) = near.shared.filter(|_| near.is_behind)
                && self.owners.contains(&near.index)
            {
                self.give(recorder, index.0, near.index, shared, true)?;
            }
        }
        self.lose(index);
        Ok(())
    }

    /// Nobody gets the pixels of an image from it any more.
    pub fn lose(&mut self, index: Index) {
        self.set_only_here(index, false);
        let mut near = std::mem::take(&mut self.list[index.0].near);
        for near in near.iter_mut().filter(|near| near.is_behind) {
            near.is_behind = false;
            if !self.owners.contains(&near.index) {
                self.list[near.index].stale = true;
            }
        }
        self.list[index.0].near = near;
    }

    /// All of an image is about to be written, whatever the others have.
    pub fn needs_nothing(&mut self, index: Index) {
        for (other, _) in self.sources(index.0, false) {
            self.set_behind(other, index.0, false);
        }
    }

    /// Whether an image has all that memory and the others have, so that it needs no refresh.
    pub fn is_ready(&self, index: Index) -> bool {
        let target = &self.list[index.0];
        !target.is_stale() && !target.near.iter().any(|near| self.owners.contains(&near.index))
    }

    /// The memory of images that have it only in parts.
    pub fn sparse_bytes(&self) -> u64 {
        self.list.iter().filter_map(|target| target.sparse.as_ref()).map(|it| it.bytes).sum()
    }

    /// Takes the card's memory from where the guest's is gone. Work is handed in for that.
    pub fn trim(&mut self, recorder: &mut Recorder) -> Result<(), Error> {
        for target in &mut self.list {
            if let Some(sparse) = &mut target.sparse {
                sparse.trim(recorder, target.image, &target.shape)?;
            }
        }
        Ok(())
    }

    /// The images that have something in this range that memory does not have.
    pub fn newer(&self, range: &Range<u64>) -> Vec<Index> {
        let all = self.owners.iter().copied();
        all.filter(|&i| self.list[i].place.touches(range)).map(Index).collect()
    }

    /// The bytes that memory does not have.
    pub fn only_here(&self) -> Vec<Range<u64>> {
        let all = self.owners.iter().map(|&index| &self.list[index]);
        all.flat_map(|target| target.place.memory().iter().cloned()).collect()
    }

    /// Commands draw to an image. What others have of its bytes is out of date. The caller has seen to it that no other has
    /// something that memory and this image do not have, but for those that the same commands wrote.
    pub fn draw_to(&mut self, index: Index) {
        self.set_only_here(index, true);
        self.count += 1;
        let target = &mut self.list[index.0];
        target.wrote = self.count;
        if target.near.is_empty() {
            return;
        }
        let (place, mut near) = (target.place.clone(), std::mem::take(&mut target.near));
        for near in &mut near {
            if near.shared.is_some() {
                near.is_behind = true;
                continue;
            }
            let target = &mut self.list[near.index];
            let is_newer = self.owners.contains(&near.index);
            if !is_newer && (target.sparse.is_some() || !target.stale) {
                place.memory().iter().for_each(|range| target.written(range));
            }
        }
        self.list[index.0].near = near;
    }

    /// Whether an image, or another one with the same pixels, has something that memory does not have.
    pub fn is_newer(&self, index: Index) -> bool {
        let mut near = self.list[index.0].near.iter().filter(|near| near.shared.is_some());
        self.is_only_here(index) || near.any(|near| self.owners.contains(&near.index))
    }

    /// The card's memory that images have.
    pub fn images(&self) -> Images {
        let mut formats: BTreeMap<String, [u64; 2]> = BTreeMap::new();
        for target in &self.list {
            let format = format!("{:?}", target.shape.on_card());
            formats.entry(format).or_default()[usize::from(target.sparse.is_some())] +=
                target.size();
        }
        let mut list: Vec<_> = self.list.iter().map(|target| (target.size(), target)).collect();
        list.sort_by_key(|(size, _)| std::cmp::Reverse(*size));
        let largest = list.into_iter().take(10).map(|(size, target)| {
            let Shape { layers, levels, .. } = target.shape;
            (format!("{}, {layers} layers, {levels} levels", target.shape.name()), size)
        });
        Images { formats, largest: largest.collect() }
    }

    /// The target.
    pub fn target(&mut self, index: Index) -> &mut Target {
        &mut self.list[index.0]
    }

    /// The colour target at an address that was drawn to last.
    pub fn at(&self, at: PAddr) -> Option<Index> {
        let colour =
            |target: &Target| format::aspects(target.shape.format) == vk::ImageAspectFlags::COLOR;
        (0..self.list.len())
            .filter(|&i| self.list[i].place.start() == Some(at.0) && colour(&self.list[i]))
            .filter(|&i| format::block(self.list[i].shape.format) == [1, 1])
            .max_by_key(|&i| self.list[i].drawn)
            .map(Index)
    }

    /// Memory of the range was written, and not by drawing.
    pub fn written(&mut self, range: &Range<u64>) {
        self.written_from(range, None);
    }

    /// The same for what an image wrote when it was stored. Another one that has something newer stays as it is: the blocks of
    /// both have some of the same bytes, but only bytes that are not in the pixels of the first.
    pub fn written_from(&mut self, range: &Range<u64>, from: Option<Index>) {
        for block in range.start / BLOCK..range.end.div_ceil(BLOCK) {
            let start = range.start.max(block * BLOCK);
            let part = start..range.end.min((block + 1) * BLOCK);
            for &index in self.blocks.get(&block).into_iter().flatten() {
                if from.is_some_and(|from| from.0 != index) && self.owners.contains(&index) {
                    continue;
                }
                self.list[index].written(&part);
            }
        }
    }

    /// One layer of the target at an address, for the tests.
    #[cfg(test)]
    pub fn read_any(
        &mut self,
        recorder: &mut Recorder,
        at: PAddr,
        layer: u32,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Vec<u8>, Error> {
        let target = self.list.iter_mut().find(|target| target.shape.at == at);
        target.expect("there is a target").read(recorder, layer, aspect)
    }

    /// How many images there are, for the tests.
    #[cfg(test)]
    pub fn count(&self) -> usize {
        self.list.len()
    }

    /// Drops all images, for the tests.
    #[cfg(test)]
    pub fn forget_all(&mut self, recorder: &mut Recorder) {
        let dropped = self.dropped + 1;
        self.close().into_iter().for_each(|garbage| recorder.retire(garbage));
        self.dropped = dropped;
    }

    /// Everything, to be destroyed.
    pub fn close(&mut self) -> Vec<Garbage> {
        std::mem::take(self).list.into_iter().map(Target::into_garbage).collect()
    }
}

/// A new image that only the card uses.
pub fn image(
    recorder: &mut Recorder,
    info: &vk::ImageCreateInfo<'_>,
) -> Result<(vk::Image, Part), Error> {
    // SAFETY: the callers ask only for formats that the card has for this use, and for sizes inside of its limits.
    let image = unsafe { recorder.gpu.device.create_image(info, None) }.named("vkCreateImage")?;
    // SAFETY: the image was just made.
    let needs = unsafe { recorder.gpu.device.get_image_memory_requirements(image) };
    let part = match recorder.memory.take(needs, Purpose::Card, true) {
        Ok(part) => part,
        Err(error) => {
            // SAFETY: nothing uses it.
            unsafe { recorder.gpu.device.destroy_image(image, None) };
            return Err(error);
        }
    };
    // SAFETY: the part has the size, place and type that the image needs, and is bound this one time.
    let bound = unsafe { recorder.gpu.device.bind_image_memory(image, part.memory, part.offset) };
    if let Err(why) = bound {
        recorder.retire(Garbage::Image(image, Vec::new(), vec![part]));
        return Err(Error::Call("vkBindImageMemory", why));
    }
    Ok((image, part))
}

/// Brings all of an image into another layout. All work before it is done, and seen, before any after it.
pub fn change_layout(
    recorder: &mut Recorder,
    image: vk::Image,
    aspects: vk::ImageAspectFlags,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) -> Result<(), Error> {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let written = vk::AccessFlags2::MEMORY_WRITE;
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(all)
        .src_access_mask(written)
        .dst_stage_mask(all)
        .dst_access_mask(written | vk::AccessFlags2::MEMORY_READ)
        .old_layout(from)
        .new_layout(to)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(whole(aspects))];
    recorder.given.barriers += 1;
    // SAFETY: the image lives until the commands are done, and `from` is the layout it has at this point of them.
    recorder.push(move |on| unsafe {
        let info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        on.gpu.device.cmd_pipeline_barrier2(on.commands, &info);
    })
}

/// Copies parts that both images have. They live until the commands are done, and are in the layouts for it.
fn copy_images(
    recorder: &mut Recorder,
    [from, to]: [vk::Image; 2],
    parts: Vec<vk::ImageCopy>,
) -> Result<(), Error> {
    use vk::ImageLayout as L;
    // SAFETY: the caller's promise.
    recorder.push(move |on| unsafe {
        let layouts = [L::TRANSFER_SRC_OPTIMAL, L::TRANSFER_DST_OPTIMAL];
        on.gpu.device.cmd_copy_image(on.commands, from, layouts[0], to, layouts[1], &parts);
    })
}

fn whole(aspects: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(aspects)
        .level_count(vk::REMAINING_MIP_LEVELS)
        .layer_count(vk::REMAINING_ARRAY_LAYERS)
}

/// What an image of a format can be used for on the card.
fn usage(gpu: &Gpu, format: vk::Format) -> vk::ImageUsageFlags {
    use vk::FormatFeatureFlags as F;
    use vk::ImageUsageFlags as U;
    let mut usage = U::TRANSFER_SRC | U::TRANSFER_DST;
    for (feature, more) in [
        (F::SAMPLED_IMAGE, U::SAMPLED),
        (F::STORAGE_IMAGE, U::STORAGE),
        (F::COLOR_ATTACHMENT, U::COLOR_ATTACHMENT),
        (F::DEPTH_STENCIL_ATTACHMENT, U::DEPTH_STENCIL_ATTACHMENT),
    ] {
        if gpu.supports(format, feature) {
            usage |= more;
        }
    }
    usage
}

impl Shape {
    /// Calls `make` with what an image of this shape is made with.
    fn made<T>(&self, gpu: &Gpu, make: impl FnOnce(vk::ImageCreateInfo<'_>) -> T) -> T {
        let format = self.on_card();
        let srgb = format::srgb(format);
        let formats = [format, srgb.unwrap_or(format)];
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
        let mut flags = vk::ImageCreateFlags::empty();
        if self.volume {
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        } else if self.width == self.height && self.layers >= 6 {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        let (kind, depth, layers) = if self.volume {
            (vk::ImageType::TYPE_3D, self.layers, 1)
        } else {
            (vk::ImageType::TYPE_2D, 1, self.layers)
        };
        let mut info = vk::ImageCreateInfo::default()
            .image_type(kind)
            .format(format)
            .extent(vk::Extent3D { width: self.width, height: self.height, depth })
            .mip_levels(self.levels)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage(gpu, format));
        if srgb.is_some() {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
            info = info.push_next(&mut list);
        }
        make(info.flags(flags))
    }
}

impl Target {
    fn new(recorder: &mut Recorder, shape: Shape, place: Arc<Place>) -> Result<Self, Error> {
        let gpu = recorder.gpu.clone();
        let (image, part) = shape.made(&gpu, |info| image(recorder, &info))?;
        Ok(Self {
            shape,
            place,
            image,
            parts: vec![part],
            sparse: None,
            views: Vec::new(),
            layout: vk::ImageLayout::UNDEFINED,
            used: 0,
            drawn: 0,
            wrote: 0,
            picture: 0,
            stale: true,
            near: Vec::new(),
        })
    }

    /// One that has memory only in parts. `None` when the card cannot do that.
    fn new_sparse(
        recorder: &mut Recorder,
        shape: Shape,
        name: (u32, GpuVa),
        place: Arc<Place>,
    ) -> Result<Option<Self>, Error> {
        let gpu = recorder.gpu.clone();
        if !sparse::fits(&gpu, &shape, usage(&gpu, shape.on_card())) {
            return Ok(None);
        }
        let made = shape.made(&gpu, |info| {
            let flags = info.flags | sparse::FLAGS;
            sparse::image(&gpu, &info.flags(flags))
        });
        let Some(image) = made else { return Ok(None) };
        let Some(sparse) = Sparse::new(&gpu, image, &shape, name, &place) else {
            recorder.retire(Garbage::Image(image, Vec::new(), Vec::new()));
            return Ok(None);
        };
        let mut target = Self {
            shape,
            place,
            image,
            parts: Vec::new(),
            sparse: Some(sparse),
            views: Vec::new(),
            layout: vk::ImageLayout::UNDEFINED,
            used: 0,
            drawn: 0,
            wrote: 0,
            picture: 0,
            stale: true,
            near: Vec::new(),
        };
        if gpu.sparse.is_some_and(|sparse| !sparse.is_strict)
            && let Some(sparse) = &mut target.sparse
        {
            if let Err(error) = sparse.fill(recorder, image, &shape) {
                recorder.retire(target.into_garbage());
                return Err(error);
            }
            target.layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            target.used = recorder.number();
        }
        Ok(Some(target))
    }

    /// Its bytes are at `place` from now on.
    fn move_to(&mut self, place: Arc<Place>) {
        if let Some(sparse) = &mut self.sparse
            && !Arc::ptr_eq(&self.place, &place)
        {
            sparse.moved(&self.place, &place);
            self.place = place;
        }
    }

    /// What this image and another one have pixel by pixel. `None` when they share memory in another way.
    fn shared(&self, other: &Self) -> Option<Shared> {
        if self.sparse.is_some() || other.sparse.is_some() {
            return None;
        }
        let inside = |all: &Self, part: &Self| {
            let start = part.place.start()?;
            let mut found = all.place.within(&(start..start + 1)).into_iter();
            found.find_map(|at| {
                let shared = all.shape.shared(&part.shape, at.start)?;
                all.place.has_at(at.start, &part.place).then_some(shared)
            })
        };
        inside(self, other).or_else(|| inside(other, self).map(Shared::turned))
    }

    /// Memory of the range was written, and not from here.
    fn written(&mut self, range: &Range<u64>) {
        if self.place.touches(range) {
            match &mut self.sparse {
                Some(sparse) => sparse.written(&self.place, range),
                None => self.stale = true,
            }
        }
    }

    /// The card is about to write to it. Where it is in the guest's memory it has some of the card's after the next load.
    pub fn write(&mut self) -> bool {
        self.sparse.as_mut().is_some_and(|sparse| sparse.write(&self.place))
    }

    /// Some of its blocks share their memory.
    pub fn has_same(&self) -> bool {
        self.sparse.as_ref().is_some_and(Sparse::has_same)
    }

    /// It has memory only in parts.
    pub fn has_parts(&self) -> bool {
        self.sparse.is_some()
    }

    /// Its bytes from memory.
    fn read_memory(
        &self,
        recorder: &mut Recorder,
        buffers: &mut Buffers,
    ) -> Result<Vec<u8>, Error> {
        let bytes = self.shape.bytes();
        let mut memory = vec![0; (bytes.end - bytes.start) as usize];
        self.place.read(recorder, buffers, 0, &mut memory)?;
        Ok(memory)
    }

    /// Whether memory has newer bytes than the image.
    pub fn is_stale(&self) -> bool {
        self.sparse.as_ref().map_or(self.stale, Sparse::is_stale)
    }

    /// Memory has just got what is in it.
    pub fn is_current(&mut self) {
        self.stale = false;
        if let Some(sparse) = &mut self.sparse {
            sparse.is_current();
        }
    }

    /// Something else is about to write all of its bytes.
    pub fn drop_content(&mut self) {
        self.stale = true;
        let place = self.place.clone();
        place.memory().iter().for_each(|range| self.written(range));
    }

    /// All of it is about to be written, so that nothing has to be loaded.
    pub fn forget(&mut self) {
        self.stale = false;
        self.layout = vk::ImageLayout::UNDEFINED;
    }

    /// The aspects as copies have them, each with the bytes of a pixel. `None` when memory cannot be read or written yet.
    fn planes(&self) -> Option<Vec<(vk::ImageAspectFlags, u32)>> {
        use vk::ImageAspectFlags as A;
        let aspects = format::aspects(self.shape.format);
        // A depth of 24 bits that the card keeps in 32 has other bytes.
        self.shape.is_exact.then(|| match self.shape.format {
            vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
                vec![(A::DEPTH, 4), (A::STENCIL, 1)]
            }
            _ => vec![(aspects, 0)],
        })
    }

    /// Each level of each layer or slice: level, layer, and where the layer starts in memory.
    fn parts(&self) -> Vec<(u32, u32, u64)> {
        let shape = &self.shape;
        let mut start = 0;
        let mut parts = Vec::new();
        for level in 0..shape.levels {
            let layers = if shape.volume { shape.level(level)[2] } else { shape.layers };
            parts.extend((0..layers).map(|layer| {
                let more = if shape.volume { 0 } else { shape.step() * u64::from(layer) };
                (level, layer, start + more)
            }));
            start += shape.level_bytes(level);
        }
        parts
    }

    /// Loads it from memory. It gives `false`, and the image is black when it was new, for a format whose bytes the card
    /// has in another order.
    pub fn load(&mut self, recorder: &mut Recorder, buffers: &mut Buffers) -> Result<bool, Error> {
        let Some(planes) = self.planes() else {
            self.stale = false;
            if self.layout == vk::ImageLayout::UNDEFINED {
                self.blacken(recorder)?;
            }
            return Ok(false);
        };
        // What only the card has stays there.
        let is_on_card = self.place.memory().iter().any(|range| buffers.is_on_card(range));
        if is_on_card && self.tile(recorder, buffers, false)? {
            self.stale = false;
            return Ok(true);
        }
        let memory = self.read_memory(recorder, buffers)?;
        self.stale = false;
        self.ready_to_load(recorder);
        let loaded = self.copy_in(recorder, &planes, &memory);
        self.loaded(recorder, loaded).map(|()| true)
    }

    /// Lets the next commands be early ones, if those that are recorded now do not use the image yet.
    fn ready_to_load(&mut self, recorder: &mut Recorder) {
        let number = recorder.number();
        let is_decoded = format::is_decoded(self.shape.format);
        recorder.is_early = self.used != number && !(is_decoded && recorder.astc.busy == number);
    }

    /// Ends what [`Target::ready_to_load`] began. An image that was loaded early is ready to be read, which is what most are
    /// loaded for, so that the other commands need no barrier.
    fn loaded<T>(&mut self, recorder: &mut Recorder, result: Result<T, Error>) -> Result<T, Error> {
        let layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let is_ready = !recorder.is_early
            || result.is_err()
            || self.layout != vk::ImageLayout::TRANSFER_DST_OPTIMAL
            || format::aspects(self.shape.format) != vk::ImageAspectFlags::COLOR;
        let ready = if is_ready { Ok(()) } else { self.set_layout(recorder, layout) };
        recorder.is_early = false;
        ready.and(result)
    }

    /// Records the copies from the image's bytes.
    fn copy_in(
        &mut self,
        recorder: &mut Recorder,
        planes: &[(vk::ImageAspectFlags, u32)],
        memory: &[u8],
    ) -> Result<(), Error> {
        let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        self.set_layout(recorder, layout)?;
        let mut coded = Vec::new();
        for (level, layer, start) in self.parts() {
            let (row, rows, tiles) = self.shape.rows(level);
            let size = u64::from(row) * u64::from(rows);
            let from = &memory[start as usize..];
            let slice = if self.shape.volume { layer } else { 0 };
            if format::is_decoded(self.shape.format) {
                // In strips, as there is a limit for the pixels that are made at once.
                let [width, _, _] = self.shape.level(level);
                let [_, tall] = format::block(self.shape.format);
                let strip = astc::most_rows(width, tall * 8) / tall;
                for top in (0..rows).step_by(strip as usize) {
                    let rect = Rect { x: 0..row, y: top..(top + strip).min(rows) };
                    let bytes = rect.x.len() * rect.y.len();
                    let (buffer, offset) = recorder.upload(bytes as u64, |to| {
                        tiles.take(from, 0, to, [row, rows, slice], rect.clone());
                    })?;
                    let mut copy = sparse::copy(&self.shape, layer, level, &rect, offset);
                    if self.shape.volume {
                        copy.image_subresource.base_array_layer = 0;
                        copy.image_offset.z = layer as i32;
                    }
                    coded.push((buffer, copy));
                }
                continue;
            }
            for &(aspect, one) in planes {
                let (buffer, offset) = if one == 0 {
                    recorder.upload(size, |to| tiles.rows(from, to, row, rows, slice))?
                } else {
                    let mut pixels = vec![0; size as usize];
                    tiles.rows(from, &mut pixels, row, rows, slice);
                    let count = self.shape.level(level)[..2].iter().product::<u32>();
                    recorder.upload(u64::from(count * one), |to| self.split(&pixels, to, aspect))?
                };
                // The buffer and the image live until the commands are done, the image is in `layout`, and the buffer has all
                // rows of this part from `offset` on.
                let copy = self.copy(level, layer, aspect).buffer_offset(offset);
                recorder.copy_to_image(buffer, self.image, vec![copy])?;
            }
        }
        sparse::decode(recorder, self.image, &self.shape, &coded)
    }

    /// The same for one that has memory only in parts: only what may be newer.
    pub fn load_parts(
        &mut self,
        recorder: &mut Recorder,
        buffers: &mut Buffers,
        room: Room,
    ) -> Result<Loaded, Error> {
        let Some(mut sparse) = self.sparse.take() else { return Ok(Loaded::default()) };
        let (image, shape, place) = (self.image, self.shape, self.place.clone());
        let loaded = sparse.load((recorder, buffers), image, &shape, &place, room, |recorder| {
            self.ready_to_load(recorder);
            self.set_layout(recorder, vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        });
        self.sparse = Some(sparse);
        let loaded = self.loaded(recorder, loaded)?;
        // What only the card has comes last, as it is copied by commands that are in order with those that wrote it.
        if self.sparse.as_ref().is_some_and(Sparse::has_moves) {
            self.set_layout(recorder, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;
            if let Some(sparse) = &mut self.sparse {
                sparse.load_on_card((recorder, buffers), self.image, &self.shape, &self.place)?;
            }
        }
        Ok(loaded)
    }

    /// Writes it to guest memory, and waits for the card. It gives `false` when that is not supported.
    pub fn store(&mut self, recorder: &mut Recorder, buffers: &mut Buffers) -> Result<bool, Error> {
        if let Some(sparse) = &self.sparse {
            let layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            let aspects = vk::ImageAspectFlags::COLOR;
            change_layout(recorder, self.image, aspects, self.layout, layout)?;
            self.layout = layout;
            self.used = recorder.number();
            sparse.store((recorder, buffers), self.image, &self.shape, &self.place)?;
            return Ok(true);
        }
        // What is decoded cannot be drawn to.
        let planes = self.planes().filter(|_| !format::is_decoded(self.shape.format));
        let Some(planes) = planes else { return Ok(false) };
        if self.tile(recorder, buffers, true)? {
            return Ok(true);
        }
        let mut memory = self.read_memory(recorder, buffers)?;
        self.set_layout(recorder, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        for (level, layer, start) in self.parts() {
            let (row, rows, tiles) = self.shape.rows(level);
            let slice = if self.shape.volume { layer } else { 0 };
            let mut pixels = vec![0; row as usize * rows as usize];
            for &(aspect, one) in &planes {
                let count = self.shape.level(level)[..2].iter().product::<u32>();
                let size = if one == 0 { pixels.len() as u64 } else { u64::from(count * one) };
                let copy = self.copy(level, layer, aspect);
                // The image lives until the commands are done and is in the layout for it, and `to` has room.
                let plane = recorder.read_back(size, |recorder, to| {
                    recorder.copy_from_image(self.image, to, vec![copy])
                })?;
                if one == 0 { pixels = plane } else { self.join(&plane, &mut pixels, aspect) }
            }
            tiles.put_rows(&pixels, &mut memory[start as usize..], row, rows, slice);
        }
        self.place.write(recorder, buffers, 0, &memory)?;
        Ok(true)
    }

    /// Lets the card write the image to its buffers of guest memory, or the other way round, without waiting for it. Gives
    /// `false` when it cannot do that for such an image.
    fn tile(
        &mut self,
        recorder: &mut Recorder,
        buffers: &mut Buffers,
        to_blocks: bool,
    ) -> Result<bool, Error> {
        let Some(&[(aspect, 0)]) = self.planes().as_deref() else { return Ok(false) };
        let pixel = format::pixel_bytes(self.shape.format, aspect);
        let is_even = pixel.is_power_of_two();
        if self.shape.tiles.pitch != 0 || format::is_decoded(self.shape.format) || !is_even {
            return Ok(false);
        }
        let bytes = self.shape.bytes();
        let place = self.place.clone();
        let Some(blocks) = tiling::Blocks::new(
            recorder,
            buffers,
            &place,
            std::slice::from_ref(&(0..bytes.end - bytes.start)),
            to_blocks,
        )?
        else {
            return Ok(false);
        };
        let [wide, _] = format::block(self.shape.format);
        let (mut parts, mut copies, mut size) = (Vec::new(), Vec::new(), 0);
        for (level, layer, start) in self.parts() {
            let (row, rows, tiles) = self.shape.rows(level);
            let slice = if self.shape.volume { layer } else { 0 };
            let part = tiling::Slice::new(tiles, [row, rows, slice], start, size);
            size += u64::from(part.pitch()) * u64::from(rows);
            let copy = self.copy(level, layer, aspect).buffer_offset(part.rows_at);
            copies.push(copy.buffer_row_length(part.pitch() / pixel * wide));
            parts.push(part);
        }
        let layout = if to_blocks {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        } else {
            vk::ImageLayout::TRANSFER_DST_OPTIMAL
        };
        let image = self.image;
        blocks.run(recorder, buffers, &parts, size, |recorder, rows| {
            self.set_layout(recorder, layout)?;
            // Both live until the commands are done, the image is in this layout, and the buffer has a place for all rows of
            // each part.
            if to_blocks {
                recorder.copy_from_image(image, rows, copies)
            } else {
                recorder.copy_to_image(rows, image, copies)
            }
        })?;
        Ok(true)
    }

    /// The place of a level of a layer in a copy.
    fn copy(&self, level: u32, layer: u32, aspect: vk::ImageAspectFlags) -> vk::BufferImageCopy {
        let [width, height, _] = self.shape.level(level);
        let (slice, layer) = if self.shape.volume { (layer as i32, 0) } else { (0, layer) };
        vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .mip_level(level)
                    .base_array_layer(layer)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D { x: 0, y: 0, z: slice })
            .image_extent(vk::Extent3D { width, height, depth: 1 })
    }

    /// The bytes of a pixel in memory, and which of them are the depth's and the stencil's.
    fn places(&self) -> (usize, Range<usize>, usize) {
        match (self.shape.format, self.shape.low_stencil) {
            (vk::Format::D32_SFLOAT_S8_UINT, _) => (8, 0..4, 4),
            (_, true) => (4, 1..4, 0),
            _ => (4, 0..3, 3),
        }
    }

    /// The depths or stencils of pixels as they are in memory.
    fn split(&self, pixels: &[u8], to: &mut [u8], aspect: vk::ImageAspectFlags) {
        let (size, depth, stencil) = self.places();
        if aspect == vk::ImageAspectFlags::STENCIL {
            for (to, pixel) in to.iter_mut().zip(pixels.chunks_exact(size)) {
                *to = pixel[stencil];
            }
        } else {
            for (to, pixel) in to.as_chunks_mut::<4>().0.iter_mut().zip(pixels.chunks_exact(size)) {
                *to = [0; 4];
                to[..depth.len()].copy_from_slice(&pixel[depth.clone()]);
            }
        }
    }

    /// The other way round.
    fn join(&self, plane: &[u8], pixels: &mut [u8], aspect: vk::ImageAspectFlags) {
        let (size, depth, stencil) = self.places();
        if aspect == vk::ImageAspectFlags::STENCIL {
            for (from, pixel) in plane.iter().zip(pixels.chunks_exact_mut(size)) {
                pixel[stencil] = *from;
            }
        } else {
            for (from, pixel) in plane.as_chunks::<4>().0.iter().zip(pixels.chunks_exact_mut(size))
            {
                pixel[depth.clone()].copy_from_slice(&from[..depth.len()]);
            }
        }
    }

    /// Whether [`Target::store`] can write it to guest memory.
    pub fn can_be_stored(&self) -> bool {
        self.sparse.is_some() || self.planes().is_some() && !format::is_decoded(self.shape.format)
    }

    /// The card's memory that it has.
    pub fn size(&self) -> u64 {
        let parts: u64 = self.parts.iter().map(|part| part.size).sum();
        parts + self.sparse.as_ref().map_or(0, |sparse| sparse.bytes)
    }

    pub fn into_garbage(self) -> Garbage {
        let views = self.views.into_iter().map(|(_, view)| view).collect();
        let sparse = self.sparse.map(Sparse::into_parts);
        Garbage::Image(
            self.image,
            views,
            self.parts.into_iter().chain(sparse.into_iter().flatten()).collect(),
        )
    }

    /// Fills all of it with zeros.
    fn blacken(&mut self, recorder: &mut Recorder) -> Result<(), Error> {
        let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        self.set_layout(recorder, layout)?;
        let aspects = format::aspects(self.shape.format);
        let (image, range) = (self.image, [whole(aspects)]);
        // SAFETY: the image lives until the commands are done, was made to be copied to, and is in `layout`.
        recorder.push(move |on| unsafe {
            let (device, commands) = (&on.gpu.device, on.commands);
            if aspects == vk::ImageAspectFlags::COLOR {
                let zero = vk::ClearColorValue::default();
                device.cmd_clear_color_image(commands, image, layout, &zero, &range);
            } else {
                let zero = vk::ClearDepthStencilValue::default();
                device.cmd_clear_depth_stencil_image(commands, image, layout, &zero, &range);
            }
        })
    }

    pub fn layout(&self) -> vk::ImageLayout {
        self.layout
    }

    /// What a view of it shows.
    pub fn shown_by(&self, view: vk::ImageView) -> Option<View> {
        self.views.iter().find(|(_, other)| *other == view).map(|(shown, _)| *shown)
    }

    /// Another image with what is in this one now, for programs to read. The caller destroys it.
    pub fn another(&mut self, recorder: &mut Recorder) -> Result<Self, Error> {
        let mut copy = Self::new(recorder, self.shape, self.place.clone())?;
        if let Err(error) = self.copy_to(recorder, &mut copy) {
            recorder.retire(copy.into_garbage());
            return Err(error);
        }
        Ok(copy)
    }

    fn copy_to(&mut self, recorder: &mut Recorder, to: &mut Self) -> Result<(), Error> {
        use vk::ImageLayout as L;
        self.set_layout(recorder, L::TRANSFER_SRC_OPTIMAL)?;
        to.set_layout(recorder, L::TRANSFER_DST_OPTIMAL)?;
        let Shape { width, height, layers, volume, levels, .. } = self.shape;
        let parts: Vec<_> = (0..levels)
            .map(|level| {
                let layers = vk::ImageSubresourceLayers::default()
                    .aspect_mask(format::aspects(self.shape.format))
                    .mip_level(level)
                    .layer_count(if volume { 1 } else { layers });
                let extent = vk::Extent3D {
                    width: (width >> level).max(1),
                    height: (height >> level).max(1),
                    depth: if volume { (self.shape.layers >> level).max(1) } else { 1 },
                };
                vk::ImageCopy::default()
                    .src_subresource(layers)
                    .dst_subresource(layers)
                    .extent(extent)
            })
            .collect();
        // Both have the same shape.
        copy_images(recorder, [self.image, to.image], parts)?;
        to.set_layout(recorder, L::SHADER_READ_ONLY_OPTIMAL)
    }

    /// Copies the pixels that another image has too, as they are.
    fn copy_part(
        &mut self,
        recorder: &mut Recorder,
        to: &mut Self,
        shared: Shared,
        waits: bool,
    ) -> Result<(), Error> {
        use vk::ImageLayout as L;
        let (from, into) = (L::TRANSFER_SRC_OPTIMAL, L::TRANSFER_DST_OPTIMAL);
        self.set_layout(recorder, from)?;
        if waits || to.layout != into {
            to.set_layout(recorder, into)?;
        }
        to.used = recorder.number();
        let aspects = format::aspects(self.shape.format);
        let Shared { ours, theirs, count: [levels, layers], size: [width, height] } = shared;
        let parts: Vec<_> = (0..levels)
            .map(|level| {
                let part = |[first, layer]: [u32; 2]| {
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspects)
                        .mip_level(first + level)
                        .base_array_layer(layer)
                        .layer_count(layers)
                };
                let [width, height] = [width, height].map(|size| (size >> level).max(1));
                vk::ImageCopy::default()
                    .src_subresource(part(ours))
                    .dst_subresource(part(theirs))
                    .extent(vk::Extent3D { width, height, depth: 1 })
            })
            .collect();
        // By `Shape::shared` both have these levels and layers in at least this size, and formats whose pixels have the same
        // number of bytes.
        copy_images(recorder, [self.image, to.image], parts)
    }

    /// Makes it ready for a use, after all work so far.
    pub fn set_layout(
        &mut self,
        recorder: &mut Recorder,
        layout: vk::ImageLayout,
    ) -> Result<(), Error> {
        self.used = recorder.number();
        // Reads after reads need nothing.
        use vk::ImageLayout as L;
        if layout == self.layout
            && matches!(layout, L::SHADER_READ_ONLY_OPTIMAL | L::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
        {
            return Ok(());
        }
        let aspects = format::aspects(self.shape.format);
        change_layout(recorder, self.image, aspects, self.layout, layout)?;
        self.layout = layout;
        Ok(())
    }

    /// A view of some layers, to draw to.
    pub fn view(
        &mut self,
        recorder: &Recorder,
        format: vk::Format,
        first_layer: u32,
        layers: u32,
    ) -> Result<vk::ImageView, Error> {
        let wanted = View {
            format,
            kind: vk::ImageViewType::TYPE_2D_ARRAY,
            aspects: format::aspects(self.shape.format),
            first_layer,
            layers,
            first_level: 0,
            levels: 1,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        };
        self.look(recorder, wanted)
    }

    /// A view. The caller has checked that the image has its layers and levels.
    pub fn look(&mut self, recorder: &Recorder, wanted: View) -> Result<vk::ImageView, Error> {
        if let Some((_, view)) = self.views.iter().find(|(view, _)| *view == wanted) {
            return Ok(*view);
        }
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(wanted.aspects)
            .base_mip_level(wanted.first_level)
            .level_count(wanted.levels)
            .base_array_layer(wanted.first_layer)
            .layer_count(wanted.layers);
        let [r, g, b, a] = wanted.swizzle;
        let is_encoded = self.shape.is_encoded();
        let format = if is_encoded { format::encoded(wanted.format) } else { wanted.format };
        // The image can be drawn to in more formats than this one.
        let mut usage = vk::ImageUsageFlags::empty();
        for (feature, more) in [
            (vk::FormatFeatureFlags::SAMPLED_IMAGE, vk::ImageUsageFlags::SAMPLED),
            (vk::FormatFeatureFlags::STORAGE_IMAGE, vk::ImageUsageFlags::STORAGE),
            (vk::FormatFeatureFlags::COLOR_ATTACHMENT, vk::ImageUsageFlags::COLOR_ATTACHMENT),
            (
                vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            ),
        ] {
            let both = [self.shape.on_card(), format];
            if both.into_iter().all(|format| recorder.gpu.supports(format, feature)) {
                usage |= more;
            }
        }
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(wanted.kind)
            .format(format)
            .components(vk::ComponentMapping { r, g, b, a })
            .subresource_range(range)
            .push_next(&mut usage);
        // SAFETY: the image has these layers and levels by the caller's word, and the format is its own or in its list.
        let view = unsafe { recorder.gpu.device.create_image_view(&info, None) }
            .named("vkCreateImageView")?;
        self.views.push((wanted, view));
        Ok(view)
    }

    /// The bytes of all levels and layers of a colour, for the tests.
    #[cfg(test)]
    pub fn read_all(&mut self, recorder: &mut Recorder) -> Result<Vec<u8>, Error> {
        let layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        self.set_layout(recorder, layout)?;
        let format = self.shape.on_card();
        let [wide, tall] = format::block(format);
        let mut all = Vec::new();
        for (level, layer, _) in self.parts() {
            let [width, height, _] = self.shape.level(level);
            let blocks = u64::from(width.div_ceil(wide)) * u64::from(height.div_ceil(tall));
            let size = blocks * u64::from(format::pixel_bytes(format, vk::ImageAspectFlags::COLOR));
            let copy = self.copy(level, layer, vk::ImageAspectFlags::COLOR);
            all.extend(recorder.read_back(size, |recorder, to| {
                recorder.copy_from_image(self.image, to, vec![copy])
            })?);
        }
        Ok(all)
    }

    /// The bytes of one layer, row after row.
    #[cfg(test)]
    pub fn read(
        &mut self,
        recorder: &mut Recorder,
        layer: u32,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Vec<u8>, Error> {
        self.set_layout(recorder, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let Shape { width, height, volume, .. } = self.shape;
        let format = self.shape.on_card();
        read_image(recorder, self.image, (format, aspect), [width, height], layer, volume)
    }
}

/// The bytes of one layer of an image that is ready to be copied from, row after row.
pub fn read_image(
    recorder: &mut Recorder,
    image: vk::Image,
    (format, aspect): (vk::Format, vk::ImageAspectFlags),
    [width, height]: [u32; 2],
    layer: u32,
    volume: bool,
) -> Result<Vec<u8>, Error> {
    let (slice, layer) = if volume { (layer as i32, 0) } else { (0, layer) };
    let part = vk::ImageSubresourceLayers::default()
        .aspect_mask(aspect)
        .base_array_layer(layer)
        .layer_count(1);
    let copy = vk::BufferImageCopy::default()
        .image_subresource(part)
        .image_offset(vk::Offset3D { x: 0, y: 0, z: slice })
        .image_extent(vk::Extent3D { width, height, depth: 1 });
    let size = u64::from(width) * u64::from(height);
    let size = size * u64::from(format::pixel_bytes(format, aspect));
    // The image lives until the commands are done and is in the layout for it, and `to` has room for the layer.
    recorder.read_back(size, |recorder, to| recorder.copy_from_image(image, to, vec![copy]))
}
