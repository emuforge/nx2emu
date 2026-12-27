// SPDX-License-Identifier: GPL-3.0-or-later
//! `vk_frame_dump.h` and `vk_frame_dump.cpp`: the parts that say which passes and dispatches a frame has and read what they
//! wrote, for `replay --steps`. The names, the numbers and the statistics are those (upstream reference)'s `NX2EMU_FRAME_DUMP`, so that
//! the two can be compared line by line.
//!
//! Left out: the schedule and the debug server (45-110, 337-370), the writer thread and its files (880-1090, the caller has
//! them), sampled textures and samplers (194-245, 520-640), programs (1100-1180), and formats
//! that are made of blocks (247-300). Added: the depth target.

use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;

use super::maxwell_to_vk;
use super::present::util::create_wrapped_buffer;
use super::vk_scheduler::Scheduler;
use super::vk_state_tracker::StateTracker;
use super::vk_texture_cache::{Framebuffer, Image, ImageView};
use crate::common::settings;
use crate::shader_environment::cityhash::city_hash64;
use crate::surface::{PixelFormat, SurfaceType, bytes_per_block, get_format_type};
use crate::surface::{default_block_height, default_block_width};
use crate::texture_cache::types::ImageType;
use crate::vulkan_common::vulkan_device::{Device, FormatType};
use crate::vulkan_common::vulkan_memory_allocator::{MemoryAllocator, MemoryUsage};
use crate::vulkan_common::vulkan_wrapper::{Buffer, CommandBuffer};

static RECORDING_SAMPLED: AtomicBool = AtomicBool::new(false);

/// `RecordingSampledTextures`: each draw keeps the list of the textures that it samples.
pub fn recording_sampled_textures() -> bool {
    RECORDING_SAMPLED.load(Ordering::Relaxed)
}

/// What is read back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Readbacks {
    pub pictures: Pictures,
    /// The buffers that a draw or dispatch had, to compare with the guest's memory.
    pub buffers: bool,
}

/// Which images are read back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pictures {
    /// Nothing.
    #[default]
    None,
    /// Colour target 0 after each step, and the images that a dispatch wrote.
    Steps,
    /// The colour targets at the end of each pass, and the images that a dispatch wrote.
    Passes,
}

/// An image that was read back.
pub struct Picture {
    pub name: String,
    /// The smallest, the largest and the mean value of each channel, and how many are not finite.
    pub stats: String,
    pub width: u32,
    pub height: u32,
    /// Four bytes for each pixel, 0 of them for a format without a preview.
    pub rgba: Vec<u8>,
}

/// `FrameDump::DepthEncoding`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DepthEncoding {
    None,
    Unorm16,
    Unorm24,
    Float32,
}

/// The slot of the depth target.
const DEPTH_SLOT: usize = 8;

/// `FrameDump::Target`
#[derive(Clone, Copy)]
struct Target {
    slot: usize,
    image: vk::Image,
    format: PixelFormat,
    width: u32,
    height: u32,
    depth: u32,
    host_level: i32,
    layer: i32,
    gpu_addr: u64,
    msaa: bool,
    depth_encoding: DepthEncoding,
}

impl Target {
    fn role(&self) -> String {
        if self.slot == DEPTH_SLOT { "depth".into() } else { format!("rt{}", self.slot) }
    }

    /// `TexelBytes`
    const fn texel_bytes(&self) -> usize {
        match self.depth_encoding {
            DepthEncoding::None => bytes_per_block(self.format) as usize,
            DepthEncoding::Unorm16 => 2,
            DepthEncoding::Unorm24 | DepthEncoding::Float32 => 4,
        }
    }

    /// `Decode`
    fn decode(&self, pixel: &[u8]) -> (usize, [f32; 4]) {
        let depth = match self.depth_encoding {
            DepthEncoding::None => return decode_pixel(self.format, pixel),
            DepthEncoding::Unorm16 => f32::from(load_u16(pixel, 0)) / 65535.0,
            DepthEncoding::Unorm24 => (load_u32(pixel, 0) & 0xff_ffff) as f32 / 16_777_215.0,
            DepthEncoding::Float32 => f32::from_bits(load_u32(pixel, 0)),
        };
        (1, [depth, 0.0, 0.0, 1.0])
    }
}

/// `FrameDump::Readback`
struct Readback {
    buffer: Buffer,
    target: Target,
    name: String,
}

/// A buffer that was read back.
pub struct BufferData {
    /// Which one it is, and how it differs from the guest's memory.
    pub line: String,
    /// `CityHash64` of the data, as in the names (upstream reference)'s files.
    pub hash: u64,
    /// Empty when there is no host buffer.
    pub data: Vec<u8>,
}

struct BufferReadback {
    buffer: Buffer,
    name: String,
    guest: Vec<u8>,
}

#[derive(Default)]
pub struct FrameDump {
    /// Steps are counted, and told to somebody.
    pub is_counting: bool,
    /// The present step is one of those that are wanted.
    pub is_capturing: bool,
    pub wanted: Readbacks,
    /// The address of the pass's framebuffer: it is compared and never followed.
    pass_framebuffer: usize,
    pass_targets: Vec<Target>,
    pass_index: u32,
    pass_first_draw: u32,
    draws: u32,
    dispatches: u32,
    sequence: u32,
    /// The dispatch that has its resources, until its images are read.
    launch: Option<u64>,
    readbacks: Vec<Readback>,
    buffers: Vec<BufferReadback>,
    notes: Vec<BufferData>,
}

impl FrameDump {
    /// From the first step of a picture.
    pub fn start(&mut self, wanted: Readbacks) {
        *self = Self { is_counting: true, wanted, ..Self::default() };
        RECORDING_SAMPLED.store(true, Ordering::Relaxed);
    }

    /// After the last one.
    pub fn stop(&mut self) {
        *self = Self::default();
        RECORDING_SAMPLED.store(false, Ordering::Relaxed);
    }

    /// `MakeTarget`
    fn make_target(
        device: &Device,
        image: &Image,
        view: &ImageView,
        slot: usize,
    ) -> Option<Target> {
        let info = &image.info;
        let host_format = image.host_format();
        if info.r#type == ImageType::Buffer
            || host_format == PixelFormat::Invalid
            || default_block_width(host_format) != 1
            || default_block_height(host_format) != 1
        {
            return None;
        }
        let depth_encoding = match get_format_type(info.format) {
            SurfaceType::ColorTexture => DepthEncoding::None,
            // The depth aspect copies in the host format's layout, which may differ from the guest's.
            SurfaceType::Depth | SurfaceType::DepthStencil => {
                match maxwell_to_vk::surface_format(device, FormatType::Optimal, false, info.format)
                    .format
                {
                    vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => DepthEncoding::Unorm16,
                    vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D24_UNORM_S8_UINT => {
                        DepthEncoding::Unorm24
                    }
                    vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => {
                        DepthEncoding::Float32
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
        let resolution = &settings::values.resolution_info;
        let scale = |size| if image.is_rescaled() { resolution.scale_up(size) } else { size };
        let level = view.range.base.level;
        let is_volume = info.r#type == ImageType::E3D;
        Some(Target {
            slot,
            image: image.handle(),
            format: if host_format != info.format {
                host_format
            } else if bytes_per_block(view.format) == bytes_per_block(info.format) {
                view.format
            } else {
                info.format
            },
            width: (scale(info.size.width) >> level).max(1),
            height: (scale(info.size.height) >> level).max(1),
            depth: if is_volume { (info.size.depth >> level).max(1) } else { 1 },
            host_level: level - image.host_level_offset as i32,
            layer: if is_volume { 0 } else { view.range.base.layer },
            gpu_addr: image.gpu_addr,
            msaa: info.num_samples > 1,
            depth_encoding,
        })
    }

    /// `true` when `framebuffer` begins another pass: [`Self::end_pass`] comes before [`Self::begin_pass`] then.
    #[must_use]
    pub fn is_other_pass(&self, framebuffer: &Framebuffer) -> bool {
        self.pass_framebuffer != std::ptr::from_ref(framebuffer) as usize
    }

    /// `BeginPass`, after `EndPass`
    pub fn begin_pass<'a>(
        &mut self,
        device: &Device,
        framebuffer: &Framebuffer,
        colors: impl Iterator<Item = (usize, &'a Image, &'a ImageView)>,
        depth: Option<(&'a Image, &'a ImageView)>,
    ) {
        self.pass_framebuffer = std::ptr::from_ref(framebuffer) as usize;
        self.pass_targets = colors
            .chain(depth.map(|(image, view)| (DEPTH_SLOT, image, view)))
            .filter_map(|(slot, image, view)| Self::make_target(device, image, view, slot))
            .collect();
        self.pass_first_draw = self.draws;
    }

    /// `NoteDraw`
    pub fn note_draw(&mut self) {
        self.draws += 1;
    }

    /// `EndPass`: whether it recorded anything, which ends the render pass.
    pub fn end_pass(&mut self, allocator: &MemoryAllocator, scheduler: &mut Scheduler) -> bool {
        if std::mem::take(&mut self.pass_framebuffer) == 0 {
            return false;
        }
        let targets = std::mem::take(&mut self.pass_targets);
        let mut recorded = false;
        if self.is_capturing && self.wanted.pictures == Pictures::Passes {
            for target in targets {
                let name = format!(
                    "{:04}_pass{:03}_d{}-{}_{}",
                    self.sequence,
                    self.pass_index,
                    self.pass_first_draw,
                    self.draws,
                    target.role()
                );
                self.sequence += u32::from(target.slot != DEPTH_SLOT);
                recorded |= self.record(allocator, scheduler, target, name);
            }
        }
        self.pass_index += 1;
        recorded
    }

    /// The first colour target of the pass and its depth target as they are after this step.
    pub fn read_step(&mut self, allocator: &MemoryAllocator, scheduler: &mut Scheduler) {
        if !self.is_capturing || self.wanted.pictures != Pictures::Steps {
            return;
        }
        let first = self.pass_targets.first().copied();
        let depth = self.pass_targets.iter().skip(1).find(|target| target.slot == DEPTH_SLOT);
        for target in first.into_iter().chain(depth.copied()) {
            let name = format!("pass{:03}_d{}_{}", self.pass_index, self.draws, target.role());
            self.record(allocator, scheduler, target, name);
        }
    }

    /// A dispatch has its pipeline and its resources.
    pub fn note_launch(&mut self, shader_hash: u64) {
        self.launch = Some(shader_hash);
    }

    pub fn take_launch(&mut self) -> Option<u64> {
        self.launch.take()
    }

    /// `CaptureDispatch`
    pub fn capture_dispatch<'a>(
        &mut self,
        device: &Device,
        allocator: &MemoryAllocator,
        scheduler: &mut Scheduler,
        shader_hash: u64,
        written: impl Iterator<Item = (&'a Image, &'a ImageView)>,
    ) {
        let dispatch = self.dispatches;
        self.dispatches += 1;
        if !self.is_capturing || self.wanted.pictures == Pictures::None {
            return;
        }
        for (slot, (image, view)) in written.enumerate() {
            let Some(target) = Self::make_target(device, image, view, slot) else { continue };
            let name =
                format!("{:04}_dispatch{dispatch:04}_{shader_hash:016x}_img{slot}", self.sequence);
            self.sequence += 1;
            self.record(allocator, scheduler, target, name);
        }
    }

    /// How many draws and dispatches there were in this picture.
    #[must_use]
    pub const fn counts(&self) -> (u32, u32) {
        (self.draws, self.dispatches)
    }

    /// `Record`
    fn record(
        &mut self,
        allocator: &MemoryAllocator,
        scheduler: &mut Scheduler,
        target: Target,
        mut name: String,
    ) -> bool {
        name += &if target.depth > 1 {
            format!(
                "_{}_{}x{}x{}_{:x}",
                target.format, target.width, target.height, target.depth, target.gpu_addr
            )
        } else {
            format!("_{}_{}x{}_{:x}", target.format, target.width, target.height, target.gpu_addr)
        };
        if target.msaa {
            return false;
        }
        let size = target.width as usize
            * target.height as usize
            * target.depth as usize
            * target.texel_bytes();
        let buffer =
            create_wrapped_buffer(allocator, size as vk::DeviceSize, MemoryUsage::Download);
        let copy = vk::BufferImageCopy {
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: if target.depth_encoding == DepthEncoding::None {
                    vk::ImageAspectFlags::COLOR
                } else {
                    vk::ImageAspectFlags::DEPTH
                },
                mip_level: target.host_level as u32,
                base_array_layer: target.layer as u32,
                layer_count: 1,
            },
            image_extent: vk::Extent3D {
                width: target.width,
                height: target.height,
                depth: target.depth,
            },
            ..Default::default()
        };
        let (image, destination) = (target.image, *buffer);
        scheduler.request_outside_render_pass_operation_context();
        scheduler.record(move |cmdbuf| {
            around_copy(cmdbuf, || {
                cmdbuf.copy_image_to_buffer(image, vk::ImageLayout::GENERAL, destination, &[copy]);
            });
        });
        self.readbacks.push(Readback { buffer, target, name });
        true
    }

    /// A line among those of the buffers.
    pub fn note_buffer(&mut self, line: String) {
        self.notes.push(BufferData { line, hash: 0, data: Vec::new() });
    }

    /// `RecordBuffer`: a range of a host buffer, and what the guest's memory has there.
    pub fn record_buffer(
        &mut self,
        allocator: &MemoryAllocator,
        scheduler: &mut Scheduler,
        (source, offset): (vk::Buffer, u32),
        name: String,
        guest: Vec<u8>,
    ) {
        let size = guest.len() as vk::DeviceSize;
        let buffer = create_wrapped_buffer(allocator, size, MemoryUsage::Download);
        let destination = *buffer;
        let copy = vk::BufferCopy { src_offset: u64::from(offset), dst_offset: 0, size };
        scheduler.request_outside_render_pass_operation_context();
        scheduler.record(move |cmdbuf| {
            around_copy(cmdbuf, || cmdbuf.copy_buffer(source, destination, &[copy]));
        });
        self.buffers.push(BufferReadback { buffer, name, guest });
    }

    /// `Drain`, and `Write` and `WriteBuffer` without their files: the pictures and the buffers.
    pub fn drain(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
    ) -> (Vec<Picture>, Vec<BufferData>) {
        scheduler.finish(state_tracker);
        let read = std::mem::take(&mut self.buffers).into_iter().flat_map(|BufferReadback { buffer, name, guest }| {
                buffer.invalidate();
                let host = &buffer.mapped()[..guest.len()];
                let differs = |at: &usize| host[*at] != guest[*at];
                let hash = city_hash64(host);
                let mut line = format!("{name}, hash {hash:016x}");
                if let Some(first) = (0..guest.len()).find(differs) {
                    let last = (0..guest.len()).rfind(differs).unwrap_or(first);
                    let count = (0..guest.len()).filter(differs).count();
                    line += &format!(
                        ", but {:016x} in the guest's memory: {count} bytes in {first:#x}..={last:#x}",
                        city_hash64(&guest)
                    );
                }
                let read = BufferData { line, hash, data: host.to_vec() };
                let hash = city_hash64(&guest);
                let differs = guest.as_slice() != host;
                let line = format!("  of which the guest's memory has {hash:016x}");
                [Some(read), differs.then_some(BufferData { line, hash, data: guest })]
            });
        let lines = std::mem::take(&mut self.notes).into_iter().chain(read.flatten()).collect();
        let pictures = std::mem::take(&mut self.readbacks)
            .into_iter()
            .map(|Readback { buffer, target, name }| {
                buffer.invalidate();
                preview(&target, name, buffer.mapped())
            })
            .collect();
        (pictures, lines)
    }
}

/// The barriers around a copy that is read back.
fn around_copy(cmdbuf: CommandBuffer, copy: impl FnOnce()) {
    let before = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
    cmdbuf.pipeline_barrier(
        vk::PipelineStageFlags::ALL_COMMANDS,
        vk::PipelineStageFlags::TRANSFER,
        vk::DependencyFlags::empty(),
        &[before],
        &[],
        &[],
    );
    copy();
    let after = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(
            vk::AccessFlags::HOST_READ
                | vk::AccessFlags::MEMORY_READ
                | vk::AccessFlags::MEMORY_WRITE,
        );
    cmdbuf.pipeline_barrier(
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
        vk::DependencyFlags::empty(),
        &[after],
        &[],
        &[],
    );
}

/// `FrameDump::Write`: the statistics and the preview.
fn preview(target: &Target, name: String, data: &[u8]) -> Picture {
    let bytes_per_pixel = target.texel_bytes();
    let pixels = target.width as usize * target.height as usize * target.depth as usize;
    let (width, height) = (target.width, target.height * target.depth);
    let (channels, _) = target.decode(data);
    if channels == 0 {
        let stats = format!("no preview of {}", target.format);
        return Picture { name, stats, width, height, rgba: Vec::new() };
    }
    let (mut lo, mut hi, mut sum) = ([f64::INFINITY; 4], [f64::NEG_INFINITY; 4], [0.0_f64; 4]);
    let (mut nans, mut infs) = ([0_u64; 4], [0_u64; 4]);
    let encode = is_float(target.format);
    let mut rgba = Vec::with_capacity(pixels * 4);
    for texel in data.chunks_exact(bytes_per_pixel).take(pixels) {
        let (_, pixel) = target.decode(texel);
        let mut finite = true;
        for c in 0..channels {
            let value = f64::from(pixel[c]);
            if value.is_nan() {
                nans[c] += 1;
                finite = false;
            } else if value.is_infinite() {
                infs[c] += 1;
                finite = false;
            } else {
                lo[c] = lo[c].min(value);
                hi[c] = hi[c].max(value);
                sum[c] += value;
            }
        }
        if finite {
            let byte = |c: usize| preview_byte(pixel[if channels == 1 { 0 } else { c }], encode);
            rgba.extend([byte(0), byte(1), byte(2), 255]);
        } else {
            rgba.extend([255, 0, 255, 255]);
        }
    }
    let mean: [f64; 4] =
        std::array::from_fn(|c| sum[c] / (pixels as u64 - nans[c] - infs[c]) as f64);
    let list = |values: &[f64; 4]| {
        values[..channels].iter().map(|value| format!("{value:.6}")).collect::<Vec<_>>().join(",")
    };
    let mut stats = format!("min {} max {} mean {}", list(&lo), list(&hi), list(&mean));
    if nans.iter().chain(&infs).any(|count| *count > 0) {
        stats += &format!(" nan {nans:?} inf {infs:?}");
    }
    Picture { name, stats, width, height, rgba }
}

fn load_u16(pixel: &[u8], index: usize) -> u16 {
    u16::from_le_bytes([pixel[index * 2], pixel[index * 2 + 1]])
}

fn load_u32(pixel: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(std::array::from_fn(|byte| pixel[index * 4 + byte]))
}

fn channels(count: usize, convert: impl Fn(usize) -> f32) -> (usize, [f32; 4]) {
    let mut out = [0.0, 0.0, 0.0, 1.0];
    (0..count).for_each(|channel| out[channel] = convert(channel));
    (count, out)
}

/// Unsigned float with a 5-bit exponent, as in half, B10G11R11 and friends.
fn packed_float(bits: u32, mantissa_bits: u32) -> f32 {
    let exponent = bits >> mantissa_bits;
    let mantissa = bits & ((1 << mantissa_bits) - 1);
    if exponent == 0 {
        return mantissa as f32 * 2.0_f32.powi(-14 - mantissa_bits as i32);
    }
    if exponent == 31 {
        return if mantissa != 0 { f32::NAN } else { f32::INFINITY };
    }
    (mantissa | (1 << mantissa_bits)) as f32
        * 2.0_f32.powi(exponent as i32 - 15 - mantissa_bits as i32)
}

fn half(bits: u16) -> f32 {
    let magnitude = packed_float(u32::from(bits & 0x7fff), 10);
    if bits & 0x8000 != 0 { -magnitude } else { magnitude }
}

/// Returns the number of channels, or 0 when the format has no preview.
fn decode_pixel(format: PixelFormat, pixel: &[u8]) -> (usize, [f32; 4]) {
    let unorm8 = |index: usize| f32::from(pixel[index]) / 255.0;
    let snorm8 = |index: usize| (f32::from(pixel[index] as i8) / 127.0).max(-1.0);
    let unorm16 = |index: usize| f32::from(load_u16(pixel, index)) / 65535.0;
    let half = |index: usize| half(load_u16(pixel, index));
    let float = |index: usize| f32::from_bits(load_u32(pixel, index));
    match format {
        PixelFormat::A8B8G8R8_UNORM | PixelFormat::A8B8G8R8_SRGB => channels(4, unorm8),
        PixelFormat::B8G8R8A8_UNORM | PixelFormat::B8G8R8A8_SRGB => {
            (4, [unorm8(2), unorm8(1), unorm8(0), unorm8(3)])
        }
        PixelFormat::R8_UNORM => channels(1, unorm8),
        PixelFormat::R8G8_UNORM => channels(2, unorm8),
        PixelFormat::R8_SNORM => channels(1, snorm8),
        PixelFormat::R8G8_SNORM => channels(2, snorm8),
        PixelFormat::R16_UNORM => channels(1, unorm16),
        PixelFormat::R16G16_UNORM => channels(2, unorm16),
        PixelFormat::R16G16B16A16_UNORM => channels(4, unorm16),
        PixelFormat::R16_FLOAT => channels(1, half),
        PixelFormat::R16G16_FLOAT => channels(2, half),
        PixelFormat::R16G16B16A16_FLOAT => channels(4, half),
        PixelFormat::R32_FLOAT => channels(1, float),
        PixelFormat::R32G32_FLOAT => channels(2, float),
        PixelFormat::R32G32B32A32_FLOAT => channels(4, float),
        PixelFormat::B10G11R11_FLOAT => {
            let value = load_u32(pixel, 0);
            let red = packed_float(value & 0x7ff, 6);
            let green = packed_float((value >> 11) & 0x7ff, 6);
            (3, [red, green, packed_float(value >> 22, 5), 1.0])
        }
        PixelFormat::A2B10G10R10_UNORM => {
            let value = load_u32(pixel, 0);
            let part = |shift: u32| ((value >> shift) & 0x3ff) as f32 / 1023.0;
            (4, [part(0), part(10), part(20), (value >> 30) as f32 / 3.0])
        }
        _ => (0, [0.0; 4]),
    }
}

const fn is_float(format: PixelFormat) -> bool {
    matches!(
        format,
        PixelFormat::R16_FLOAT
            | PixelFormat::R16G16_FLOAT
            | PixelFormat::R16G16B16A16_FLOAT
            | PixelFormat::R32_FLOAT
            | PixelFormat::R32G32_FLOAT
            | PixelFormat::R32G32B32A32_FLOAT
            | PixelFormat::B10G11R11_FLOAT
    )
}

/// Float targets hold linear values, so the preview encodes them to sRGB; UNORM bytes are kept.
fn preview_byte(value: f32, encode: bool) -> u8 {
    if value.is_nan() || value <= 0.0 {
        return 0;
    }
    if value >= 1.0 {
        return 255;
    }
    let value = match (encode, value <= 0.003_130_8) {
        (false, _) => value,
        (true, true) => value * 12.92,
        (true, false) => 1.055 * value.powf(1.0 / 2.4) - 0.055,
    };
    (value * 255.0 + 0.5) as u8
}
