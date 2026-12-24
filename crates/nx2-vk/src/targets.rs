//! Images: targets and textures, by the address of their first byte.
//!
//! An image is loaded from guest memory when it is new, and again when something else has written its bytes. For each byte
//! at most one image has something that memory does not have. Another image over the same bytes gets it through guest memory.

use std::collections::BTreeSet;
use std::ops::Range;

use ash::vk;
use nx2_types::PAddr;

use crate::buffers::Buffers;
use crate::gpu::{Error, Gpu, Named};
use crate::memory::{Part, Purpose};
use crate::record::{Garbage, Recorder};
use crate::tiles::Tiles;
use crate::{astc, format};

/// From how many bytes without memory on an image gets none on the card for them.
const SPARSE: u64 = 16 << 20;

/// What makes two targets the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Where it is.
    pub at: PAddr,
    /// The format of the image.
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

impl Piece {
    fn bytes(&self) -> Option<Range<u64>> {
        self.at.map(|at| at..at + self.size)
    }
}

/// The bytes of an image, as far as they are in memory.
struct Bytes(Vec<(Range<u64>, Vec<u8>)>);

impl Bytes {
    /// Goes through the runs of a part of the image whose level or layer starts at `start`. `None` stands for zeros.
    fn runs(
        &self,
        (tiles, start): (Tiles, u64),
        size: [u32; 3],
        across: Range<u32>,
        down: Range<u32>,
        mut each: impl FnMut(Option<&[u8]>, Range<usize>),
    ) {
        let mut last = 0;
        tiles.runs(size, across, down, |there, here| {
            let from = start + there as u64;
            let to = from + here.len() as u64;
            let is_in = |piece: &(Range<u64>, Vec<u8>)| piece.0.start <= from && to <= piece.0.end;
            if !self.0.get(last).is_some_and(is_in) {
                last = self.0.partition_point(|(range, _)| range.end <= from);
            }
            let piece = self.0.get(last).filter(|piece| is_in(piece));
            let bytes = piece.map(|(range, bytes)| {
                &bytes[(from - range.start) as usize..(to - range.start) as usize]
            });
            each(bytes, here);
        });
    }

    /// The same, to write them. What is not in memory is lost.
    fn put(
        &mut self,
        (tiles, start): (Tiles, u64),
        size: [u32; 3],
        across: Range<u32>,
        down: Range<u32>,
        pixels: &[u8],
    ) {
        tiles.runs(size, across, down, |there, here| {
            let from = start + there as u64;
            let to = from + here.len() as u64;
            let at = self.0.partition_point(|(range, _)| range.end <= from);
            if let Some((range, bytes)) = self.0.get_mut(at)
                && range.start <= from
                && to <= range.end
            {
                bytes[(from - range.start) as usize..(to - range.start) as usize]
                    .copy_from_slice(&pixels[here]);
            }
        });
    }
}

/// A rectangle of a level of a layer or slice, in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Area {
    level: u32,
    layer: u32,
    left: u32,
    top: u32,
    width: u32,
    height: u32,
}

/// Whether an image with the pieces `all` has those of one that starts at the same place.
fn starts_with(all: &[Piece], some: &[Piece]) -> bool {
    all.len() >= some.len()
        && all.iter().zip(some).enumerate().all(|(index, (a, b))| {
            let is_last = index + 1 == some.len();
            a.at == b.at && (a.size == b.size || is_last && a.size >= b.size)
        })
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
    pieces: Vec<Piece>,
    pub image: vk::Image,
    part: Part,
    /// The parts that have memory on the card, where that is not all of it.
    areas: Option<Vec<Area>>,
    views: Vec<(View, vk::ImageView)>,
    layout: vk::ImageLayout,
    /// When it was last drawn to, as a count.
    pub drawn: u64,
    /// Its bytes in memory are newer than the image.
    stale: bool,
    /// The image has pixels that memory does not have.
    pub only_here: bool,
    /// ASTC blocks without colours when it was last loaded.
    pub bad_blocks: u32,
}

/// All targets.
#[derive(Default)]
pub struct Targets {
    list: Vec<Target>,
    count: u64,
}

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
    fn level(&self, level: u32) -> [u32; 3] {
        let slices = if self.volume { self.layers } else { 1 };
        [self.width, self.height, slices].map(|size| (size >> level).max(1))
    }

    /// The bytes of a row of a level without what is between rows, how many rows there are, and the blocks.
    fn rows(&self, level: u32) -> (u32, u32, Tiles) {
        // In memory a depth of 24 bits with its stencil has 4 bytes, and one of 32 bits 8.
        let bytes = match self.format {
            vk::Format::D32_SFLOAT_S8_UINT => 8,
            vk::Format::S8_UINT => 1,
            format => format::pixel_bytes(format, vk::ImageAspectFlags::COLOR),
        };
        let [width, height, slices] = self.level(level);
        let block = format::block(self.format);
        let rows = height.div_ceil(block[1]);
        let row = width.div_ceil(block[0]) * bytes;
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
    fn level_bytes(&self, level: u32) -> u64 {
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
        Self { is_exact, ..self }
    }

    /// The bytes it takes in memory.
    pub fn bytes(&self) -> Range<u64> {
        let more = if self.volume { 0 } else { u64::from(self.layers) - 1 };
        self.at.0..self.at.0 + self.step() * more + self.layer()
    }

    /// The parts of the image that have a byte in memory: areas of `unit` pixels, and from the level `whole` on whole levels.
    fn areas(&self, pieces: &[Piece], unit: [u32; 2], whole: u32) -> Vec<Area> {
        let bytes = format::pixel_bytes(self.format, vk::ImageAspectFlags::COLOR);
        let block = format::block(self.format);
        let step = self.step();
        let mut starts = vec![0];
        for level in 0..self.levels {
            starts.push(starts[level as usize] + self.level_bytes(level));
        }
        let mut areas = BTreeSet::new();
        // The small levels share memory, which has to be written where the console has none.
        for level in whole..self.levels {
            let [width, height, _] = self.level(level);
            let area = |layer| Area { level, layer, left: 0, top: 0, width, height };
            areas.extend((0..self.layers).map(area));
        }
        for piece in pieces.iter().filter(|piece| piece.at.is_some()) {
            let gobs = piece.start & !511..piece.start + piece.size;
            for at in gobs.step_by(512) {
                let (layer, inside) = ((at / step) as u32, at % step);
                let level = starts.partition_point(|&start| start <= inside) as u32 - 1;
                if level >= self.levels.min(whole) {
                    continue;
                }
                let [width, height, _] = self.level(level);
                let (row, _, tiles) = self.rows(level);
                let [x, y] = tiles.gob(row, inside - starts[level as usize]);
                let left = x / bytes * block[0] / unit[0] * unit[0];
                let top = y * block[1] / unit[1] * unit[1];
                // Blocks go on behind the edges.
                if left < width && top < height {
                    let (width, height) = (unit[0].min(width - left), unit[1].min(height - top));
                    areas.insert(Area { level, layer, left, top, width, height });
                }
            }
        }
        areas.into_iter().collect()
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
        pieces: Vec<Piece>,
    ) -> Result<Index, Error> {
        self.count += 1;
        let is_it =
            |target: &Target| target.shape.has(&shape) && starts_with(&target.pieces, &pieces);
        let known = self.list.iter().position(is_it);
        let index = match known {
            Some(index) => index,
            None => {
                self.list.push(Target::new(recorder, shape, pieces)?);
                self.list.len() - 1
            }
        };
        self.list[index].drawn = self.count;
        Ok(Index(index))
    }

    /// The images that have something in this range that memory does not have.
    pub fn newer(&self, range: &Range<u64>) -> Vec<Index> {
        (0..self.list.len())
            .filter(|&i| self.list[i].only_here && self.list[i].touches(range))
            .map(Index)
            .collect()
    }

    /// The bytes that memory does not have.
    pub fn only_here(&self) -> Vec<Range<u64>> {
        self.list.iter().filter(|t| t.only_here).flat_map(Target::ranges).collect()
    }

    /// Commands draw to an image. What others have of its bytes is out of date. The caller has seen to it that no other has
    /// something that memory does not have.
    pub fn draw_to(&mut self, index: Index) {
        let ranges = self.list[index.0].ranges();
        for (at, target) in self.list.iter_mut().enumerate() {
            if at == index.0 {
                target.only_here = true;
            } else if ranges.iter().any(|range| target.touches(range)) {
                target.stale = true;
            }
        }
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
            .filter(|&i| self.list[i].pieces[0].at == Some(at.0) && colour(&self.list[i]))
            .filter(|&i| format::block(self.list[i].shape.format) == [1, 1])
            .max_by_key(|&i| self.list[i].drawn)
            .map(Index)
    }

    /// Memory of the range was written, and not by drawing.
    pub fn written(&mut self, range: &Range<u64>) {
        for target in self.list.iter_mut().filter(|target| target.touches(range)) {
            target.stale = true;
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

    /// Everything, to be destroyed.
    pub fn close(&mut self) -> Vec<Garbage> {
        std::mem::take(&mut self.list).into_iter().map(Target::into_garbage).collect()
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
        recorder.retire(Garbage::Image(image, Vec::new(), part));
        return Err(Error::Call("vkBindImageMemory", why));
    }
    Ok((image, part))
}

/// An image that has memory on the card only for what `pieces` has in guest memory, as the console's large textures have
/// little of it. `None` when the card cannot do that for this image.
fn sparse_image(
    recorder: &mut Recorder,
    info: &vk::ImageCreateInfo<'_>,
    shape: &Shape,
    pieces: &[Piece],
) -> Result<Option<(vk::Image, Part, Vec<Area>)>, Error> {
    let gpu = recorder.gpu.clone();
    let info = info.flags(
        info.flags | vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY,
    );
    if !gpu.has_sparse_images(&info) {
        return Ok(None);
    }
    let device = &gpu.device;
    // SAFETY: the card has this image, as was asked above.
    let image = unsafe { device.create_image(&info, None) }.named("vkCreateImage")?;
    // SAFETY: the image was just made.
    let (needs, sparse) = unsafe {
        (
            device.get_image_memory_requirements(image),
            device.get_image_sparse_memory_requirements(image),
        )
    };
    let mut parts = || {
        let [sparse] = sparse[..] else { return Ok(None) };
        let unit = sparse.format_properties.image_granularity;
        let areas = shape.areas(pieces, [unit.width, unit.height], sparse.image_mip_tail_first_lod);
        let is_single =
            sparse.format_properties.flags.contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
        let tails = match sparse.image_mip_tail_size {
            0 => 0,
            _ if is_single => 1,
            _ => u64::from(shape.layers),
        };
        let page = needs.alignment;
        let tail = sparse.image_mip_tail_size;
        let paged = |area: &&Area| area.level < sparse.image_mip_tail_first_lod;
        let count = areas.iter().filter(paged).count() as u64;
        let size = count * page + tails * tail;
        let all = vk::MemoryRequirements { size: size.max(page), ..needs };
        let part = recorder.memory.take(all, Purpose::Card, true)?;
        let binds: Vec<_> = (areas.iter().filter(paged).zip(0..))
            .map(|(area, number)| {
                vk::SparseImageMemoryBind::default()
                    .subresource(vk::ImageSubresource {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: area.level,
                        array_layer: area.layer,
                    })
                    .offset(vk::Offset3D { x: area.left as i32, y: area.top as i32, z: 0 })
                    .extent(vk::Extent3D { width: area.width, height: area.height, depth: 1 })
                    .memory(part.memory)
                    .memory_offset(part.offset + number * page)
            })
            .collect();
        let opaque: Vec<_> = (0..tails)
            .map(|layer| {
                vk::SparseMemoryBind::default()
                    .resource_offset(
                        sparse.image_mip_tail_offset + layer * sparse.image_mip_tail_stride,
                    )
                    .size(tail)
                    .memory(part.memory)
                    .memory_offset(part.offset + count * page + layer * tail)
            })
            .collect();
        if let Err(error) = gpu.bind_sparse(image, &binds, &opaque) {
            recorder.memory.free(part);
            return Err(error);
        }
        Ok(Some((part, areas)))
    };
    match parts() {
        Ok(Some((part, areas))) => Ok(Some((image, part, areas))),
        other => {
            // SAFETY: nothing uses it.
            unsafe { device.destroy_image(image, None) };
            other.map(|_| None)
        }
    }
}

/// Brings all of an image into another layout. All work before it is done, and seen, before any after it.
pub fn change_layout(
    recorder: &mut Recorder,
    image: vk::Image,
    aspects: vk::ImageAspectFlags,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) -> Result<(), Error> {
    let commands = recorder.commands()?;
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
    let info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    // SAFETY: the image lives until the commands are done, and `from` is the layout it has at this point of them.
    unsafe { recorder.gpu.device.cmd_pipeline_barrier2(commands, &info) };
    Ok(())
}

fn whole(aspects: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(aspects)
        .level_count(vk::REMAINING_MIP_LEVELS)
        .layer_count(vk::REMAINING_ARRAY_LAYERS)
}

impl Target {
    fn new(recorder: &mut Recorder, shape: Shape, pieces: Vec<Piece>) -> Result<Self, Error> {
        use vk::FormatFeatureFlags as F;
        use vk::ImageUsageFlags as U;
        let format = format::on_card(shape.format);
        let mut usage = U::TRANSFER_SRC | U::TRANSFER_DST;
        for (feature, more) in [
            (F::SAMPLED_IMAGE, U::SAMPLED),
            (F::STORAGE_IMAGE, U::STORAGE),
            (F::COLOR_ATTACHMENT, U::COLOR_ATTACHMENT),
            (F::DEPTH_STENCIL_ATTACHMENT, U::DEPTH_STENCIL_ATTACHMENT),
        ] {
            if recorder.gpu.supports(format, feature) {
                usage |= more;
            }
        }
        let srgb = format::srgb(format);
        let formats = [format, srgb.unwrap_or(format)];
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
        let mut flags = vk::ImageCreateFlags::empty();
        if shape.volume {
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        } else if shape.width == shape.height && shape.layers >= 6 {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        let (kind, depth, layers) = if shape.volume {
            (vk::ImageType::TYPE_3D, shape.layers, 1)
        } else {
            (vk::ImageType::TYPE_2D, 1, shape.layers)
        };
        let mut info = vk::ImageCreateInfo::default()
            .image_type(kind)
            .format(format)
            .extent(vk::Extent3D { width: shape.width, height: shape.height, depth })
            .mip_levels(shape.levels)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage);
        if srgb.is_some() {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
            info = info.push_next(&mut list);
        }
        let info = info.flags(flags);
        let missing: u64 = pieces.iter().filter(|p| p.at.is_none()).map(|p| p.size).sum();
        let colour = format::aspects(shape.format) == vk::ImageAspectFlags::COLOR;
        // The parts with memory have whole blocks only when a block goes into them evenly.
        let even = format::block(shape.format).iter().all(|size| size.is_power_of_two());
        let mut sparse = None;
        if missing >= SPARSE && even && colour && !shape.volume && shape.tiles.pitch == 0 {
            sparse = sparse_image(recorder, &info, &shape, &pieces)?;
        }
        let (image, part, areas) = match sparse {
            Some((image, part, areas)) => (image, part, Some(areas)),
            None => {
                let (image, part) = image(recorder, &info)?;
                (image, part, None)
            }
        };
        let layout = vk::ImageLayout::UNDEFINED;
        let views = Vec::new();
        Ok(Self {
            shape,
            pieces,
            image,
            part,
            areas,
            views,
            layout,
            drawn: 0,
            stale: true,
            only_here: false,
            bad_blocks: 0,
        })
    }

    fn touches(&self, range: &Range<u64>) -> bool {
        let is_in = |bytes: Range<u64>| bytes.start < range.end && range.start < bytes.end;
        self.pieces.iter().filter_map(Piece::bytes).any(is_in)
    }

    /// The memory that it is in.
    pub fn ranges(&self) -> Vec<Range<u64>> {
        self.pieces.iter().filter_map(Piece::bytes).collect()
    }

    /// Its bytes from memory.
    fn read_memory(&self, recorder: &mut Recorder, buffers: &mut Buffers) -> Result<Bytes, Error> {
        let mut all: Vec<(Range<u64>, Vec<u8>)> = Vec::new();
        for piece in &self.pieces {
            let Some(at) = piece.at else { continue };
            let range = piece.start..piece.start + piece.size;
            // Pieces that lie side by side in the image become one, as a run of bytes can go over the seam.
            let bytes = match all.last_mut() {
                Some((last, bytes)) if last.end == range.start => {
                    last.end = range.end;
                    bytes
                }
                _ => {
                    all.push((range, Vec::new()));
                    &mut all.last_mut().expect("it was just added").1
                }
            };
            let start = bytes.len();
            bytes.resize(start + piece.size as usize, 0);
            buffers.read(recorder, PAddr(at), &mut bytes[start..])?;
        }
        Ok(Bytes(all))
    }

    /// Whether memory has newer bytes than the image.
    pub fn is_stale(&self) -> bool {
        self.stale
    }

    /// Memory has just got what is in it.
    pub fn is_current(&mut self) {
        self.stale = false;
    }

    /// Something else is about to write all of its bytes.
    pub fn drop_content(&mut self) {
        (self.only_here, self.stale) = (false, true);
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

    /// What is loaded and stored of it, and where the layer of each part starts in memory.
    fn parts(&self) -> Vec<(Area, u64)> {
        let shape = &self.shape;
        let mut starts = vec![0];
        for level in 0..shape.levels {
            starts.push(starts[level as usize] + shape.level_bytes(level));
        }
        let step = if shape.volume { 0 } else { shape.step() };
        let start = |area: Area| (area, starts[area.level as usize] + step * u64::from(area.layer));
        if let Some(areas) = &self.areas {
            return areas.iter().copied().map(start).collect();
        }
        let all = (0..shape.levels).flat_map(|level| {
            let [width, height, slices] = shape.level(level);
            let layers = if shape.volume { slices } else { shape.layers };
            (0..layers).map(move |layer| Area { level, layer, left: 0, top: 0, width, height })
        });
        all.map(start).collect()
    }

    /// The bytes across and the rows of a part, and the numbers that its place in memory follows from.
    fn place(&self, area: Area) -> (Range<u32>, Range<u32>, [u32; 3], Tiles) {
        let (row, rows, tiles) = self.shape.rows(area.level);
        let block = format::block(self.shape.format);
        let across = self.shape.level(area.level)[0].div_ceil(block[0]);
        let bytes = row / across;
        let (left, top) = (area.left / block[0], area.top / block[1]);
        let slice = if self.shape.volume { area.layer } else { 0 };
        let right = left + area.width.div_ceil(block[0]);
        let bottom = top + area.height.div_ceil(block[1]);
        (left * bytes..right * bytes, top..bottom, [row, rows, slice], tiles)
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
        let memory = self.read_memory(recorder, buffers)?;
        self.stale = false;
        let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        self.set_layout(recorder, layout)?;
        let mut bad = 0;
        for (area, start) in self.parts() {
            let (across, down, size, tiles) = self.place(area);
            let bytes = across.len() * down.len();
            let read = |to: &mut [u8]| {
                memory.runs((tiles, start), size, across.clone(), down.clone(), |from, here| {
                    match from {
                        Some(from) => to[here].copy_from_slice(from),
                        None => to[here].fill(0),
                    }
                });
            };
            for &(aspect, one) in &planes {
                let (buffer, offset) = if let Some(block) = format::astc(self.shape.format) {
                    let mut blocks = vec![0; bytes];
                    read(&mut blocks);
                    let size = [area.width, area.height];
                    let bytes = u64::from(size[0]) * u64::from(size[1]) * 4;
                    recorder.upload(bytes, |to| bad += astc::decode(&blocks, block, size, to))?
                } else if one == 0 {
                    recorder.upload(bytes as u64, read)?
                } else {
                    let mut pixels = vec![0; bytes];
                    read(&mut pixels);
                    let count = u64::from(area.width) * u64::from(area.height);
                    recorder.upload(count * u64::from(one), |to| self.split(&pixels, to, aspect))?
                };
                let copy = [self.copy(area, aspect).buffer_offset(offset)];
                let commands = recorder.commands()?;
                let device = &recorder.gpu.device;
                // SAFETY: the buffer and the image live until the commands are done, the image is in `layout`, and the
                // buffer has all rows of this part from `offset` on.
                unsafe {
                    device.cmd_copy_buffer_to_image(commands, buffer, self.image, layout, &copy);
                }
            }
        }
        self.bad_blocks = bad;
        Ok(true)
    }

    /// Writes it to guest memory, and waits for the card. It gives `false` when that is not supported.
    pub fn store(&mut self, recorder: &mut Recorder, buffers: &mut Buffers) -> Result<bool, Error> {
        if format::astc(self.shape.format).is_some() {
            return Ok(false);
        }
        let Some(planes) = self.planes() else { return Ok(false) };
        let mut memory = self.read_memory(recorder, buffers)?;
        self.set_layout(recorder, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        for (area, start) in self.parts() {
            let (across, down, size, tiles) = self.place(area);
            let mut pixels = vec![0; across.len() * down.len()];
            for &(aspect, one) in &planes {
                let count = u64::from(area.width) * u64::from(area.height);
                let size = if one == 0 { pixels.len() as u64 } else { count * u64::from(one) };
                let copy = [self.copy(area, aspect)];
                let (image, layout) = (self.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                let plane = recorder.read_back(size, |device, commands, to| {
                    // SAFETY: the image lives until the commands are done and is in this layout, and `to` has room.
                    unsafe { device.cmd_copy_image_to_buffer(commands, image, layout, to, &copy) };
                })?;
                if one == 0 { pixels = plane } else { self.join(&plane, &mut pixels, aspect) }
            }
            memory.put((tiles, start), size, across, down, &pixels);
        }
        for piece in &self.pieces {
            let Some(at) = piece.at else { continue };
            let known = |(range, _): &&(Range<u64>, Vec<u8>)| range.contains(&piece.start);
            let (range, bytes) = memory.0.iter().find(known).expect("it was read above");
            let bytes = &bytes[(piece.start - range.start) as usize..][..piece.size as usize];
            buffers.write(recorder, PAddr(at), bytes)?;
        }
        self.only_here = false;
        Ok(true)
    }

    /// The place of a part in a copy.
    fn copy(&self, area: Area, aspect: vk::ImageAspectFlags) -> vk::BufferImageCopy {
        let Area { level, layer, left, top, width, height } = area;
        let (slice, layer) = if self.shape.volume { (layer as i32, 0) } else { (0, layer) };
        vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .mip_level(level)
                    .base_array_layer(layer)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D { x: left as i32, y: top as i32, z: slice })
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

    fn into_garbage(self) -> Garbage {
        let views = self.views.into_iter().map(|(_, view)| view).collect();
        Garbage::Image(self.image, views, self.part)
    }

    /// Fills all of it with zeros.
    fn blacken(&mut self, recorder: &mut Recorder) -> Result<(), Error> {
        let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        self.set_layout(recorder, layout)?;
        let commands = recorder.commands()?;
        let aspects = format::aspects(self.shape.format);
        let range = [whole(aspects)];
        let device = &recorder.gpu.device;
        // SAFETY: the image lives until the commands are done, was made to be copied to, and is in `layout`.
        unsafe {
            if aspects == vk::ImageAspectFlags::COLOR {
                let zero = vk::ClearColorValue::default();
                device.cmd_clear_color_image(commands, self.image, layout, &zero, &range);
            } else {
                let zero = vk::ClearDepthStencilValue::default();
                device.cmd_clear_depth_stencil_image(commands, self.image, layout, &zero, &range);
            }
        }
        Ok(())
    }

    /// Makes it ready for a use, after all work so far.
    pub fn set_layout(
        &mut self,
        recorder: &mut Recorder,
        layout: vk::ImageLayout,
    ) -> Result<(), Error> {
        // Reads after reads need nothing.
        if layout == self.layout && layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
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
            let both = [format::on_card(self.shape.format), wanted.format];
            if both.into_iter().all(|format| recorder.gpu.supports(format, feature)) {
                usage |= more;
            }
        }
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(wanted.kind)
            .format(wanted.format)
            .components(vk::ComponentMapping { r, g, b, a })
            .subresource_range(range)
            .push_next(&mut usage);
        // SAFETY: the image has these layers and levels by the caller's word, and the format is its own or in its list.
        let view = unsafe { recorder.gpu.device.create_image_view(&info, None) }
            .named("vkCreateImageView")?;
        self.views.push((wanted, view));
        Ok(view)
    }

    /// The bytes of one layer, row after row.
    #[cfg(test)]
    fn read(
        &mut self,
        recorder: &mut Recorder,
        layer: u32,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Vec<u8>, Error> {
        self.set_layout(recorder, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let Shape { format, width, height, volume, .. } = self.shape;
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
    let copy = [vk::BufferImageCopy::default()
        .image_subresource(part)
        .image_offset(vk::Offset3D { x: 0, y: 0, z: slice })
        .image_extent(vk::Extent3D { width, height, depth: 1 })];
    let size = u64::from(width) * u64::from(height);
    let size = size * u64::from(format::pixel_bytes(format, aspect));
    let layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
    recorder.read_back(size, |device, commands, to| {
        // SAFETY: the image lives until the commands are done and is in this layout, and `to` has room for the layer.
        unsafe { device.cmd_copy_image_to_buffer(commands, image, layout, to, &copy) };
    })
}
