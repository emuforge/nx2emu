//! Images that are drawn to, by the address of their first byte.
//!
//! A target is loaded from guest memory when it is new, and again when something else than a draw or a clear has written its
//! bytes.
//!
//! Not done yet: a target is not written back to guest memory, and memory that is used as two different targets does not
//! carry its content over. The renderer logs each.

use std::ops::Range;

use ash::vk;
use nx2_types::PAddr;

use crate::buffers::Buffers;
use crate::format;
use crate::gpu::{Error, Named};
use crate::memory::{Part, Purpose};
use crate::record::{Garbage, Recorder};
use crate::tiles::Tiles;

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
    /// How its pixels lie in memory.
    pub tiles: Tiles,
}

/// The part of an image that a view shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct View {
    format: vk::Format,
    first: u32,
    layers: u32,
}

/// A target.
pub struct Target {
    pub shape: Shape,
    pub image: vk::Image,
    part: Part,
    views: Vec<(View, vk::ImageView)>,
    layout: vk::ImageLayout,
    /// When it was last drawn to, as a count.
    pub drawn: u64,
    /// Its bytes in memory are newer than the image.
    stale: bool,
    /// The image has pixels that memory does not have.
    pub only_here: bool,
}

/// All targets.
#[derive(Default)]
pub struct Targets {
    list: Vec<Target>,
    count: u64,
}

/// A number for a target in the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Index(usize);

/// What happened when a target was looked up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    /// Nothing else was drawn over its bytes since it was last used.
    Alone,
    /// Another target was drawn to over some of its bytes since it was last used, or before it was made. Its own pixels
    /// are not what the console has there.
    Alias,
}

impl Shape {
    /// The bytes of a row, without what is between rows.
    fn row(&self) -> u32 {
        // In memory a depth of 24 bits with its stencil has 4 bytes, and one of 32 bits 8.
        let bytes = match self.format {
            vk::Format::D32_SFLOAT_S8_UINT => 8,
            vk::Format::S8_UINT => 1,
            format => format::pixel_bytes(format, vk::ImageAspectFlags::COLOR),
        };
        self.width * bytes
    }

    /// Bytes of one layer, or of the volume.
    fn layer(&self) -> u64 {
        let slices = if self.volume { self.layers } else { 1 };
        self.tiles.size(self.row(), self.height, slices)
    }

    /// Bytes from one layer to the next.
    fn step(&self) -> u64 {
        if self.tiles.layer == 0 { self.layer() } else { self.tiles.layer }
    }

    /// The bytes it takes in memory.
    pub fn bytes(&self) -> Range<u64> {
        let more = if self.volume { 0 } else { u64::from(self.layers) - 1 };
        self.at.0..self.at.0 + self.step() * more + self.layer()
    }

    fn overlaps(&self, other: &Self) -> bool {
        let (a, b) = (self.bytes(), other.bytes());
        a.start < b.end && b.start < a.end
    }
}

impl Targets {
    /// The target of this shape. It counts as drawn to. A new one has nothing yet.
    pub fn get(&mut self, recorder: &mut Recorder, shape: Shape) -> Result<(Index, Found), Error> {
        self.count += 1;
        if let Some(index) = self.list.iter().position(|target| target.shape == shape) {
            let last = std::mem::replace(&mut self.list[index].drawn, self.count);
            let newer = |target: &Target| {
                target.shape != shape && target.drawn > last && target.shape.overlaps(&shape)
            };
            let found = if self.list.iter().any(newer) { Found::Alias } else { Found::Alone };
            return Ok((Index(index), found));
        }
        let alias = self.list.iter().any(|target| target.shape.overlaps(&shape));
        let mut target = Target::new(recorder, shape)?;
        target.drawn = self.count;
        self.list.push(target);
        let found = if alias { Found::Alias } else { Found::Alone };
        Ok((Index(self.list.len() - 1), found))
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
            .filter(|&i| self.list[i].shape.at == at && colour(&self.list[i]))
            .max_by_key(|&i| self.list[i].drawn)
            .map(Index)
    }

    /// Whether the range has bytes that are newer in a target than in memory.
    pub fn has_newer(&self, at: PAddr, size: u64) -> bool {
        let range = at.0..at.0 + size;
        self.list.iter().any(|target| target.only_here && target.touches(&range))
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
    fn new(recorder: &mut Recorder, shape: Shape) -> Result<Self, Error> {
        use vk::ImageUsageFlags as U;
        let colour = format::aspects(shape.format) == vk::ImageAspectFlags::COLOR;
        let attachment = if colour { U::COLOR_ATTACHMENT } else { U::DEPTH_STENCIL_ATTACHMENT };
        let srgb = match shape.format {
            vk::Format::R8G8B8A8_UNORM => Some(vk::Format::R8G8B8A8_SRGB),
            vk::Format::B8G8R8A8_UNORM => Some(vk::Format::B8G8R8A8_SRGB),
            _ => None,
        };
        let formats = [shape.format, srgb.unwrap_or(shape.format)];
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
        let mut flags = vk::ImageCreateFlags::empty();
        if shape.volume {
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }
        let (kind, depth, layers) = if shape.volume {
            (vk::ImageType::TYPE_3D, shape.layers, 1)
        } else {
            (vk::ImageType::TYPE_2D, 1, shape.layers)
        };
        let mut info = vk::ImageCreateInfo::default()
            .image_type(kind)
            .format(shape.format)
            .extent(vk::Extent3D { width: shape.width, height: shape.height, depth })
            .mip_levels(1)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(attachment | U::TRANSFER_SRC | U::TRANSFER_DST);
        if srgb.is_some() {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
            info = info.push_next(&mut list);
        }
        let (image, part) = image(recorder, &info.flags(flags))?;
        let layout = vk::ImageLayout::UNDEFINED;
        let views = Vec::new();
        Ok(Self { shape, image, part, views, layout, drawn: 0, stale: true, only_here: false })
    }

    fn touches(&self, range: &Range<u64>) -> bool {
        let bytes = self.shape.bytes();
        bytes.start < range.end && range.start < bytes.end
    }

    /// Whether memory has newer bytes than the image.
    pub fn is_stale(&self) -> bool {
        self.stale
    }

    /// All of it is about to be written, so that nothing has to be loaded.
    pub fn forget(&mut self) {
        self.stale = false;
        self.layout = vk::ImageLayout::UNDEFINED;
    }

    /// Loads it from memory. It gives `false`, and the image is black when it was new, for a format whose bytes the card
    /// has in another order.
    pub fn load(&mut self, recorder: &mut Recorder, buffers: &mut Buffers) -> Result<bool, Error> {
        let Shape { format, width, height, layers, volume, tiles, .. } = self.shape;
        let aspects = format::aspects(format);
        self.stale = false;
        let is_plain = aspects == vk::ImageAspectFlags::COLOR
            || matches!(format, vk::Format::D16_UNORM | vk::Format::D32_SFLOAT);
        if !is_plain {
            if self.layout == vk::ImageLayout::UNDEFINED {
                self.blacken(recorder)?;
            }
            return Ok(false);
        }
        self.only_here = false;
        let (row, bytes) = (self.shape.row(), self.shape.bytes());
        let mut memory = vec![0; (bytes.end - bytes.start) as usize];
        buffers.read(recorder, self.shape.at, &mut memory)?;
        let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        self.set_layout(recorder, layout)?;
        for layer in 0..layers {
            let start = if volume { 0 } else { (self.shape.step() * u64::from(layer)) as usize };
            let from = &memory[start..start + self.shape.layer() as usize];
            let slice = if volume { layer } else { 0 };
            let size = u64::from(row) * u64::from(height);
            let (buffer, offset) =
                recorder.upload(size, |to| tiles.rows(from, to, row, height, slice))?;
            let part = vk::ImageSubresourceLayers::default()
                .aspect_mask(aspects)
                .base_array_layer(if volume { 0 } else { layer })
                .layer_count(1);
            let copy = [vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(part)
                .image_offset(vk::Offset3D { x: 0, y: 0, z: slice as i32 })
                .image_extent(vk::Extent3D { width, height, depth: 1 })];
            let commands = recorder.commands()?;
            let device = &recorder.gpu.device;
            // SAFETY: the buffer and the image live until the commands are done, the image is in `layout`, and the buffer
            // has all rows of this layer from `offset` on.
            unsafe { device.cmd_copy_buffer_to_image(commands, buffer, self.image, layout, &copy) };
        }
        Ok(true)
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
        first: u32,
        layers: u32,
    ) -> Result<vk::ImageView, Error> {
        let wanted = View { format, first, layers };
        if let Some((_, view)) = self.views.iter().find(|(view, _)| *view == wanted) {
            return Ok(*view);
        }
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(format::aspects(self.shape.format))
            .level_count(1)
            .base_array_layer(first)
            .layer_count(layers);
        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
            .format(format)
            .subresource_range(range);
        // SAFETY: the image has these layers, which the caller has checked, and `format` is its own or in its list.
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
