//! Rectangles of memory that the card copies between rows and blocks, so that nobody waits for it.
//!
//! The program is `shaders/tiles.comp`. It copies words, so places and sizes are multiples of 4 bytes.

use std::ops::Range;

use ash::vk;
use nx2_types::PAddr;

use crate::buffers::Buffers;
use crate::gpu::{Error, Gpu, Named};
use crate::memory::Purpose;
use crate::record::{Garbage, Recorder};
use crate::sparse::Place;
use crate::tiles::{Rect, Tiles};

const PROGRAM: &[u8] = include_bytes!("../shaders/tiles.comp.spv");
/// Bytes of the push constants.
const CONSTANTS: u32 = 72;

/// The program. It is made when it is needed first.
#[derive(Default)]
pub struct Mover {
    sets: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

/// How the rows of a slice lie, and where a rectangle in it starts.
#[derive(Clone, Copy, Debug)]
pub struct Rows {
    pub tiles: Tiles,
    /// Bytes of a row, rows, and which slice it is.
    pub size: [u32; 3],
    /// The bytes in front of the rectangle in a row, and the rows above it.
    pub x: u32,
    pub y: u32,
}

/// A rectangle in the bytes of a place, where the first slice starts at `start`. That can be in front of the place, when the
/// place has only the bytes around the rectangle.
pub struct Part<'a> {
    pub place: &'a Place,
    pub start: i64,
    pub rows: Rows,
}

/// The same in a buffer. `base` is where the first slice starts, which can be in front of the buffer. The rectangle is in the
/// bytes of `span`.
struct End {
    buffer: vk::Buffer,
    base: i64,
    span: Range<u64>,
    rows: Rows,
}

impl Rows {
    /// Rows one after another, from the first on.
    pub fn plain(pitch: u32, rows: u32) -> Self {
        let tiles = Tiles { pitch, ..Tiles::default() };
        Self { tiles, size: [pitch, rows, 0], x: 0, y: 0 }
    }

    /// The whole GOBs around a rectangle of this size, and the bytes from the first to the last of them, counted from the first
    /// slice.
    pub fn around(&self, [wide, high]: [u32; 2]) -> (Rect, Range<u64>) {
        let (right, bottom) = (self.x + wide, self.y + high);
        let pitch = self.tiles.pitch;
        if pitch != 0 {
            let at = |y: u32, x: u32| u64::from(y) * u64::from(pitch) + u64::from(x);
            let rect = Rect { x: self.x..right, y: self.y..bottom };
            return (rect, at(self.y, self.x)..at(bottom - 1, right));
        }
        let rect = Rect {
            x: self.x & !63..right.next_multiple_of(64).min(self.size[0]),
            y: self.y & !7..bottom.next_multiple_of(8).min(self.size[1]),
        };
        let runs = self.tiles.runs(self.size, &rect);
        let span = runs[0].start..runs[runs.len() - 1].end;
        (rect, span)
    }

    fn constants(&self, base: u32) -> [u32; 8] {
        let Tiles { height, depth, pitch, .. } = self.tiles;
        let [across, down] = self.tiles.blocks(self.size);
        let blocks = height | depth << 4 | u32::from(self.tiles.old) << 8;
        [base, pitch, self.x, self.y, self.size[2], across, down, blocks]
    }

    fn is_of_words(&self) -> bool {
        [self.x, self.tiles.pitch].iter().all(|size| size.is_multiple_of(4))
    }
}

impl Part<'_> {
    /// The bytes of the place that the rectangle is in.
    pub fn bytes(&self, size: [u32; 2]) -> Range<u64> {
        let (_, span) = self.rows.around(size);
        self.at(&span)
    }

    /// Bytes of the place, from bytes that are counted from the first slice on.
    fn at(&self, span: &Range<u64>) -> Range<u64> {
        let place = |at: u64| at.wrapping_add_signed(self.start);
        place(span.start)..place(span.end)
    }

    /// Reads bytes of the place, for once.
    fn read(
        &self,
        (recorder, buffers): (&mut Recorder, &mut Buffers),
        bytes: Range<u64>,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        out.resize((bytes.end - bytes.start) as usize, 0);
        for piece in self.place.pieces(bytes.clone()) {
            let start = (piece.start - bytes.start) as usize;
            let out = &mut out[start..start + piece.size as usize];
            match piece.at {
                Some(at) => buffers.read_once(recorder, PAddr(at), out)?,
                None => out.fill(0),
            }
        }
        Ok(())
    }

    /// Whether only the card has some of these bytes.
    pub fn is_on_card(&self, buffers: &Buffers, size: [u32; 2]) -> bool {
        let mut pieces = self.place.pieces(self.bytes(size));
        pieces.any(|piece| piece.at.is_some_and(|at| buffers.is_on_card(at..at + piece.size)))
    }

    /// Whether the program can copy it.
    pub fn fits(&self, gpu: &Gpu, size: [u32; 2]) -> bool {
        let bytes = self.bytes(size);
        self.rows.is_of_words()
            && size[0].is_multiple_of(4)
            && self.start & 3 == 0
            && bytes.end - bytes.start + (1 << 16) <= gpu.limits.max_storage_buffer_range.into()
            && self.place.pieces(bytes).all(|piece| piece.at.is_none_or(|at| at.is_multiple_of(4)))
    }

    /// Whether the rectangle has every byte from its first to its last.
    fn is_all(&self, size: [u32; 2]) -> bool {
        let bytes = self.bytes(size);
        u64::from(size[0]) * u64::from(size[1]) == bytes.end - bytes.start
    }

    /// The buffer with the bytes. The commands that are recorded next can read it, and with `is_written` write the rectangle.
    /// What is in several pieces of memory comes in a buffer of its own.
    fn open(
        &self,
        (recorder, buffers): (&mut Recorder, &mut Buffers),
        size: [u32; 2],
        is_written: bool,
    ) -> Result<End, Error> {
        let bytes = self.bytes(size);
        let pieces: Vec<_> = self.place.pieces(bytes.clone()).collect();
        let is_all = is_written && self.is_all(size);
        let mut sync = |recorder: &mut Recorder, at, size| {
            if is_all {
                buffers.sync_for_write(recorder, PAddr(at), size)
            } else {
                buffers.sync(recorder, PAddr(at), size)
            }
        };
        let end = |buffer, offset: u64| End {
            buffer,
            base: offset.cast_signed() + self.start - bytes.start.cast_signed(),
            span: offset..offset + (bytes.end - bytes.start),
            rows: self.rows,
        };
        if let [piece] = pieces[..]
            && let Some(at) = piece.at
        {
            let (buffer, offset) = sync(recorder, at, piece.size)?;
            return Ok(end(buffer, offset));
        }
        let mut copies = Vec::new();
        for piece in &pieces {
            if let Some(at) = piece.at
                && !is_all
            {
                let (from, offset) = sync(recorder, at, piece.size)?;
                copies.push((
                    from,
                    vk::BufferCopy {
                        src_offset: offset,
                        dst_offset: piece.start - bytes.start,
                        size: piece.size,
                    },
                ));
            }
        }
        let whole = (bytes.end - bytes.start).next_multiple_of(4);
        let buffer = plain_buffer(recorder, whole)?;
        let commands = recorder.commands()?;
        let device = recorder.gpu.device.clone();
        if !is_all && pieces.iter().any(|piece| piece.at.is_none()) {
            // SAFETY: the buffer is alive until the commands are done.
            unsafe { device.cmd_fill_buffer(commands, buffer, 0, vk::WHOLE_SIZE, 0) };
            recorder.full_barrier()?;
        }
        for (from, copy) in copies {
            // SAFETY: both buffers live until the commands are done, and both ranges are inside of them.
            unsafe { device.cmd_copy_buffer(commands, from, buffer, &[copy]) };
        }
        Ok(end(buffer, 0))
    }

    /// What was written to the buffer of [`Part::open`] goes to its pieces of memory.
    fn close(
        &self,
        (recorder, buffers): (&mut Recorder, &mut Buffers),
        end: &End,
        size: [u32; 2],
    ) -> Result<(), Error> {
        let bytes = self.bytes(size);
        let pieces: Vec<_> = self.place.pieces(bytes.clone()).collect();
        let is_apart = pieces.len() != 1 || pieces[0].at.is_none();
        for piece in pieces {
            let Some(at) = piece.at else { continue };
            if is_apart {
                let (to, offset) = buffers.sync_for_write(recorder, PAddr(at), piece.size)?;
                let copy = [vk::BufferCopy {
                    src_offset: piece.start - bytes.start,
                    dst_offset: offset,
                    size: piece.size,
                }];
                let commands = recorder.commands()?;
                // SAFETY: as in `open`.
                unsafe { recorder.gpu.device.cmd_copy_buffer(commands, end.buffer, to, &copy) };
            }
            buffers.written(PAddr(at), piece.size);
        }
        if is_apart { recorder.full_barrier() } else { Ok(()) }
    }

    /// Makes one buffer of all that the pieces are in, so that opening them later moves nothing.
    fn gather(
        &self,
        (recorder, buffers): (&mut Recorder, &mut Buffers),
        size: [u32; 2],
    ) -> Result<(), Error> {
        for piece in self.place.pieces(self.bytes(size)) {
            if let Some(at) = piece.at {
                buffers.sync(recorder, PAddr(at), piece.size)?;
            }
        }
        Ok(())
    }
}

/// A buffer for the commands that are recorded now.
fn plain_buffer(recorder: &mut Recorder, size: u64) -> Result<vk::Buffer, Error> {
    let usage = vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::STORAGE_BUFFER;
    let buffer = recorder.buffer(size, usage, Purpose::Card)?;
    let handle = buffer.handle;
    recorder.commands()?;
    recorder.retire(Garbage::Buffer(buffer));
    Ok(handle)
}

/// Whether the card can copy a rectangle from one side to the other.
pub fn can_copy(gpu: &Gpu, [from, to]: [&Part<'_>; 2], size: [u32; 2]) -> bool {
    let is_linear = |part: &Part<'_>| part.rows.tiles.pitch != 0;
    // The order in which the bytes are copied would count.
    !from.place.meets(to.place)
        && (is_linear(from) && is_linear(to) || from.fits(gpu, size) && to.fits(gpu, size))
}

/// Copies a rectangle of `size` bytes in a row and rows from memory to memory, as far as [`can_copy`] says that it can. No
/// image has something of them that memory does not have.
pub fn copy(
    recorder: &mut Recorder,
    buffers: &mut Buffers,
    [from, to]: [&Part<'_>; 2],
    size: [u32; 2],
) -> Result<(), Error> {
    // A buffer that becomes a part of another one would be gone. In the second round that cannot happen.
    from.gather((recorder, buffers), size)?;
    if !to.is_all(size) {
        to.gather((recorder, buffers), size)?;
    }
    let (source, target) = loop {
        let merges = buffers.merges;
        let source = from.open((recorder, buffers), size, false)?;
        let target = to.open((recorder, buffers), size, true)?;
        if buffers.merges == merges {
            break (source, target);
        }
    };
    if from.rows.tiles.pitch != 0 && to.rows.tiles.pitch != 0 {
        copy_rows(recorder, [&source, &target], size)?;
    } else {
        run(recorder, [&source, &target], size)?;
    }
    to.close((recorder, buffers), &target, size)
}

/// Records a copy of rows, which can start at any byte.
fn copy_rows(
    recorder: &mut Recorder,
    ends: [&End; 2],
    [wide, high]: [u32; 2],
) -> Result<(), Error> {
    let pitches = ends.map(|end| end.rows.tiles.pitch);
    // Without gaps they are one.
    let (rows, size) = if pitches == [wide; 2] {
        (1, u64::from(wide) * u64::from(high))
    } else {
        (high, wide.into())
    };
    let at = |end: &End, row: u32| {
        let inside = u64::from(end.rows.y + row) * u64::from(end.rows.tiles.pitch);
        (inside + u64::from(end.rows.x)).wrapping_add_signed(end.base)
    };
    let copies: Vec<_> = (0..rows)
        .map(|row| vk::BufferCopy {
            src_offset: at(ends[0], row),
            dst_offset: at(ends[1], row),
            size,
        })
        .collect();
    recorder.full_barrier()?;
    let commands = recorder.commands()?;
    let [from, to] = ends.map(|end| end.buffer);
    // SAFETY: both buffers live until the commands are done. All rows are in the spans of their buffers, and have no byte in
    // common, as `can_copy` says.
    unsafe { recorder.gpu.device.cmd_copy_buffer(commands, from, to, &copies) };
    recorder.full_barrier()
}

/// Fills a rectangle that fits ([`Part::fits`]) with a word.
pub fn fill(
    recorder: &mut Recorder,
    buffers: &mut Buffers,
    to: &Part<'_>,
    size: [u32; 2],
    word: u32,
) -> Result<(), Error> {
    from_rows(recorder, buffers, to, size, (size[0], false), |device, commands, buffer| {
        // SAFETY: the buffer is alive until the commands are done.
        unsafe { device.cmd_fill_buffer(commands, buffer, 0, vk::WHOLE_SIZE, word) };
    })
}

/// Makes a row of bytes from one of the source.
pub type MakeRow<'a> = &'a dyn Fn(&[u8], &mut [u8]);

/// Copies by the processor, for any two sides. It waits for the card where only that has the bytes. `wide` is the bytes of a
/// row on each side, which are the same unless there is a `make`. Without a source, `make` gets nothing.
pub fn copy_here(
    recorder: &mut Recorder,
    buffers: &mut Buffers,
    (from, to): (Option<&Part<'_>>, &Part<'_>),
    (wide, high): ([u32; 2], u32),
    make: Option<MakeRow<'_>>,
) -> Result<(), Error> {
    /// So many rows are in whole blocks, whatever their size.
    const STRIP: u32 = 128;
    let (mut source, mut target) = (Vec::new(), Vec::new());
    let mut row = 0;
    while row < high {
        let count = (STRIP - (to.rows.y + row) % STRIP).min(high - row);
        let strip = |part: &Part<'_>| Rows { y: part.rows.y + row, ..part.rows };
        let (from_rows, to_rows) = (from.map(strip), strip(to));
        row += count;
        let (last, written) = to_rows.around([wide[1], count]);
        let is_all = u64::from(wide[1]) * u64::from(count) == written.end - written.start;
        if is_all && make.is_none() {
            target.resize((written.end - written.start) as usize, 0);
        } else {
            to.read((recorder, buffers), to.at(&written), &mut target)?;
        }
        let (mut first, mut read) = (Rect { x: 0..0, y: 0..0 }, 0..0);
        if let (Some(from), Some(rows)) = (from, from_rows) {
            (first, read) = rows.around([wide[0], count]);
            from.read((recorder, buffers), from.at(&read), &mut source)?;
        }
        let side = |rows: Rows, base| (rows.tiles, rows.size, [rows.x, rows.y], base);
        let is_copied = make.is_none()
            && from_rows.is_some_and(|rows| {
                let sides = [side(rows, read.start), side(to_rows, written.start)];
                Tiles::copy(sides, &source, &mut target, [wide[1], count])
            });
        if !is_copied {
            // Through rows one after another.
            let place = |rows: Rows, rect: &Rect| {
                let above = (rows.y - rect.y.start) as usize;
                above * rect.x.len() + (rows.x - rect.x.start) as usize
            };
            let mut pixels = vec![0; first.x.len() * first.y.len()];
            let mut first_at = 0;
            if let Some(rows) = from_rows {
                rows.tiles.take(&source, read.start, &mut pixels, rows.size, first.clone());
                first_at = place(rows, &first);
            }
            let mut lines = vec![0; last.x.len() * last.y.len()];
            to_rows.tiles.take(&target, written.start, &mut lines, to_rows.size, last.clone());
            let last_at = place(to_rows, &last);
            for line in 0..count as usize {
                let out = &mut lines[last_at + line * last.x.len()..][..wide[1] as usize];
                let source = match from {
                    Some(_) => &pixels[first_at + line * first.x.len()..][..wide[0] as usize],
                    None => &[],
                };
                match make {
                    Some(make) => make(source, out),
                    None => out.copy_from_slice(source),
                }
            }
            to_rows.tiles.put(&lines, &mut target, written.start, to_rows.size, last);
        }
        to.place.write(recorder, buffers, to.at(&written).start, &target)?;
    }
    Ok(())
}

/// Copies a rectangle into a buffer, row after row with `pitch` bytes from one to the next. Copies can read it next.
pub fn to_rows(
    recorder: &mut Recorder,
    buffers: &mut Buffers,
    from: &Part<'_>,
    size: [u32; 2],
    pitch: u32,
) -> Result<vk::Buffer, Error> {
    let source = from.open((recorder, buffers), size, false)?;
    let whole = u64::from(pitch) * u64::from(size[1]);
    let buffer = plain_buffer(recorder, whole)?;
    let rows = Rows::plain(pitch, size[1]);
    run(recorder, [&source, &End { buffer, base: 0, span: 0..whole, rows }], size)?;
    Ok(buffer)
}

/// The other way round: lets `fill` record what writes rows to a buffer, and copies them to memory. With `keeps`, bytes that
/// `fill` does not write stay as they are in memory.
pub fn from_rows(
    recorder: &mut Recorder,
    buffers: &mut Buffers,
    to: &Part<'_>,
    size: [u32; 2],
    (pitch, keeps): (u32, bool),
    fill: impl FnOnce(&ash::Device, vk::CommandBuffer, vk::Buffer),
) -> Result<(), Error> {
    let target = to.open((recorder, buffers), size, !keeps)?;
    let whole = u64::from(pitch) * u64::from(size[1]);
    let buffer = plain_buffer(recorder, whole)?;
    let rows = Rows::plain(pitch, size[1]);
    let filled = End { buffer, base: 0, span: 0..whole, rows };
    if keeps {
        run(recorder, [&target, &filled], size)?;
    }
    let commands = recorder.commands()?;
    fill(&recorder.gpu.device, commands, buffer);
    run(recorder, [&filled, &target], size)?;
    to.close((recorder, buffers), &target, size)
}

/// Records the program, after everything before it and before everything after it.
fn run(recorder: &mut Recorder, ends: [&End; 2], [wide, high]: [u32; 2]) -> Result<(), Error> {
    let gpu = recorder.gpu.clone();
    let mut mover = std::mem::take(&mut recorder.mover);
    let result = (|| {
        if mover.pipeline == vk::Pipeline::null() {
            mover.make(&gpu)?;
        }
        let step = gpu.limits.min_storage_buffer_offset_alignment.max(4);
        let mut words = Vec::with_capacity(CONSTANTS as usize / 4);
        let infos = ends.map(|end| {
            let offset = end.span.start / step * step;
            let range = (end.span.end - offset).next_multiple_of(4);
            words.extend(end.rows.constants((end.base - offset.cast_signed()) as u32));
            [vk::DescriptorBufferInfo { buffer: end.buffer, offset, range }]
        });
        words.extend([wide / 4, high]);
        let set = recorder.set(mover.sets)?;
        let writes = [0, 1].map(|at| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(at as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&infos[at])
        });
        // SAFETY: the set is new, and both buffers live until the commands are done.
        unsafe { gpu.device.update_descriptor_sets(&writes, &[]) };
        let constants: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
        recorder.full_barrier()?;
        let commands = recorder.commands()?;
        let (device, compute) = (&gpu.device, vk::PipelineBindPoint::COMPUTE);
        let stage = vk::ShaderStageFlags::COMPUTE;
        // SAFETY: no rendering is open, and the set and the constants are those of the layout. The program stays inside of the
        // rectangle, and all of its bytes are in the ranges of the set.
        unsafe {
            device.cmd_bind_pipeline(commands, compute, mover.pipeline);
            device.cmd_bind_descriptor_sets(commands, compute, mover.layout, 0, &[set], &[]);
            device.cmd_push_constants(commands, mover.layout, stage, 0, &constants);
            device.cmd_dispatch(commands, (wide / 4).div_ceil(16), high.div_ceil(8), 1);
        }
        recorder.full_barrier()
    })();
    recorder.mover = mover;
    result
}

impl Mover {
    fn make(&mut self, gpu: &Gpu) -> Result<(), Error> {
        let device = &gpu.device;
        let binding = |at| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(at)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        if self.sets == vk::DescriptorSetLayout::null() {
            let bindings = [binding(0), binding(1)];
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            // SAFETY: two storage buffers are less than what every card allows.
            self.sets = unsafe { device.create_descriptor_set_layout(&info, None) }
                .named("vkCreateDescriptorSetLayout")?;
        }
        if self.layout == vk::PipelineLayout::null() {
            let sets = [self.sets];
            let constants = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(CONSTANTS)];
            let info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&sets)
                .push_constant_ranges(&constants);
            // SAFETY: the set layout is alive, and every card allows 128 bytes of constants.
            self.layout = unsafe { device.create_pipeline_layout(&info, None) }
                .named("vkCreatePipelineLayout")?;
        }
        let code: Vec<u32> =
            PROGRAM.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect();
        let info = vk::ShaderModuleCreateInfo::default().code(&code);
        // SAFETY: spirv-val passes the program.
        let module =
            unsafe { device.create_shader_module(&info, None) }.named("vkCreateShaderModule")?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)];
        // SAFETY: the program has the bindings and constants of the layout. The pipeline does not need the module any more.
        let made = unsafe {
            let made = device.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
            device.destroy_shader_module(module, None);
            made
        };
        self.pipeline = made.map_err(|(_, why)| Error::Call("vkCreateComputePipelines", why))?[0];
        Ok(())
    }

    /// Destroys it. The card is done with it.
    pub fn close(&mut self, gpu: &Gpu) {
        // SAFETY: the caller has waited for the card. Null is allowed.
        unsafe {
            gpu.device.destroy_pipeline(self.pipeline, None);
            gpu.device.destroy_pipeline_layout(self.layout, None);
            gpu.device.destroy_descriptor_set_layout(self.sets, None);
        }
        *self = Self::default();
    }
}
