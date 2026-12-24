//! Draws: pipelines, constant buffers, vertices and indices.
//!
//! A pipeline has the programs, the formats of the targets and the class of the topology. All other state is dynamic.
//!
//! A constant buffer is copied when its content is new, as command lists change it between draws. So a change needs no
//! barrier, and the rendering stays open.

use std::ops::Range;

use ash::vk;
use nx2_gpu::{Draw, DrawKind, EngineState, IndexFormat, ShaderStage};
use nx2_shader::TexelKind;
use nx2_types::{GpuVa, PAddr, QuickMap};

use crate::buffers::Buffers;
use crate::fixed::{Fixed, attribute};
use crate::gpu::{Error, Gpu};
use crate::making::{Pipeline, Shaders, pushed_to};
use crate::memory::Purpose;
use crate::mesh;
use crate::programs::Shader;
use crate::record::{Attachments, Buffer, Garbage, Kept, Recorder};
use crate::regs::Regs;

/// Where vertices come from.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Vertices {
    /// Buffer, offset and size.
    buffers: Vec<(vk::Buffer, u64, u64)>,
    /// Stride, and the instances for each step, or 0 for a step with each vertex.
    steps: Vec<(u32, Option<u32>)>,
    /// Location, binding, format and offset.
    attributes: Vec<(u32, u32, vk::Format, u32)>,
}

/// Indices for a draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Indices {
    buffer: vk::Buffer,
    offset: u64,
    kind: vk::IndexType,
    count: u32,
    base: i32,
}

/// A part of a buffer: the buffer, the offset and the size.
type Part = (vk::Buffer, u64, u64);

/// What is bound for a resource of a program.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bound {
    Uniform(Part),
    Storage(Part),
    /// The layout is the one of its image while the program runs.
    Texture(vk::ImageView, vk::Sampler, vk::ImageLayout),
    Image(vk::ImageView),
}

/// What the open rendering has.
#[derive(Default)]
struct Set {
    pipeline: vk::Pipeline,
    fixed: Option<Fixed>,
    /// The topology, and whether an index can start a new primitive.
    order: Option<(vk::PrimitiveTopology, bool)>,
    vertices: Option<Vertices>,
    /// The programs whose sets are bound, with what is in them.
    constants: [Option<(u64, Vec<Bound>)>; 3],
}

/// What draws keep.
#[derive(Default)]
pub struct Draws {
    /// Copies of constant buffers by address, bound and size.
    copies: QuickMap<(u64, u64, u64), Copy>,
    /// The same for what is in several pieces of memory, by its address for the console: the pieces, and the copy.
    joined: QuickMap<(u32, u64, u64), Joined>,
    joined_bytes: u64,
    /// What attributes without a buffer read, and the number of the recorder until which it can be used.
    nothing: Option<(u64, Part)>,
    set: Set,
}

/// Why a draw is left out, in words for the log.
pub type Refused = String;

/// The topology, whether an index can start a new primitive, and the indices. None for a draw that counts by itself.
pub type Order = (vk::PrimitiveTopology, bool, Option<Indices>);

/// Pieces of memory with their stamp, and the copy that has them one behind the other.
struct Joined {
    pieces: Vec<Range<u64>>,
    stamp: u64,
    buffer: Buffer,
    /// The number of the last commands that read it.
    used: u64,
}

/// A constant buffer as it was with a stamp.
struct Copy {
    stamp: u64,
    kept: Kept,
    /// The number of the last commands that it is right for.
    until: u64,
    part: Part,
}

/// More copies than this are not kept.
const MOST_COPIES: usize = 1 << 16;

/// The most bytes of all [`Joined`] together, after which those that the last few commands did not use are dropped.
const MOST_JOINED: u64 = 256 << 20;

/// A vertex buffer with its stride, and the instances for each step, or `None` for a step with each vertex.
type Stream = (Part, (u32, Option<u32>));

/// The class whose pipelines a topology can use.
pub fn class(topology: vk::PrimitiveTopology) -> vk::PrimitiveTopology {
    use vk::PrimitiveTopology as T;
    match topology {
        T::POINT_LIST | T::PATCH_LIST => topology,
        T::LINE_LIST
        | T::LINE_STRIP
        | T::LINE_LIST_WITH_ADJACENCY
        | T::LINE_STRIP_WITH_ADJACENCY => T::LINE_LIST,
        _ => T::TRIANGLE_LIST,
    }
}

/// The same for a draw's topology.
pub fn class_of(number: u32) -> vk::PrimitiveTopology {
    use vk::PrimitiveTopology as T;
    // What is written anew is a list of triangles but for the loop, see [`rewritten`].
    let other = if number == 2 { T::LINE_STRIP } else { T::TRIANGLE_LIST };
    class(topology(number).unwrap_or(other))
}

/// The topology of a draw. `None` for one that Vulkan has under another name only, see [`rewritten`].
fn topology(number: u32) -> Option<vk::PrimitiveTopology> {
    use vk::PrimitiveTopology as T;
    Some(match number {
        0 => T::POINT_LIST,
        1 => T::LINE_LIST,
        3 => T::LINE_STRIP,
        4 => T::TRIANGLE_LIST,
        5 => T::TRIANGLE_STRIP,
        6 | 9 => T::TRIANGLE_FAN,
        0xa => T::LINE_LIST_WITH_ADJACENCY,
        0xb => T::LINE_STRIP_WITH_ADJACENCY,
        0xc => T::TRIANGLE_LIST_WITH_ADJACENCY,
        0xd => T::TRIANGLE_STRIP_WITH_ADJACENCY,
        _ => return None,
    })
}

/// Line loops, quads and strips of quads, by their number, as strips of lines or lists of triangles.
fn rewritten(number: u32, from: &[u32]) -> Option<(vk::PrimitiveTopology, Vec<u32>)> {
    use vk::PrimitiveTopology as T;
    match number {
        2 => Some((T::LINE_STRIP, from.iter().chain(from.first()).copied().collect())),
        7 => {
            let quads = from.as_chunks::<4>().0;
            Some((
                T::TRIANGLE_LIST,
                quads.iter().flat_map(|&[a, b, c, d]| [a, b, c, a, c, d]).collect(),
            ))
        }
        8 => {
            let quads = from.windows(4).step_by(2);
            let list = quads.flat_map(|q| [q[0], q[1], q[3], q[0], q[3], q[2]]).collect();
            Some((T::TRIANGLE_LIST, list))
        }
        _ => None,
    }
}

/// The places of what a draw takes: all the memory that it reads in one go.
pub fn piece(
    state: &dyn EngineState,
    buffers: &Buffers,
    at: GpuVa,
    size: u64,
) -> Result<PAddr, &'static str> {
    match state.translate(at) {
        None => Err("without memory"),
        Some((_, left)) if left < size => Err("in several pieces of memory"),
        Some((from, _)) if !buffers.has(from, size) => Err("outside of main memory"),
        Some((from, _)) => Ok(from),
    }
}

/// What a vertex attribute holds.
pub fn kind_of_attribute(register: u32) -> TexelKind {
    match register >> 27 & 7 {
        3 => TexelKind::Sint,
        4 => TexelKind::Uint,
        _ => TexelKind::Float,
    }
}

impl Draws {
    /// The buffer with `size` bytes from an address on. Where the console's memory is in pieces, they are copied one behind
    /// the other. It is shorter when the rest has no memory.
    fn whole(
        &mut self,
        recorder: &mut Recorder,
        buffers: &mut Buffers,
        state: &dyn EngineState,
        at: GpuVa,
        size: u64,
    ) -> Result<Result<Part, &'static str>, Error> {
        /// More than that is not copied for a draw.
        const MOST: u64 = 64 << 20;
        let mut pieces: Vec<Range<u64>> = Vec::new();
        let mut done = 0;
        while done < size {
            let place = state.translate(GpuVa(at.0 + done)).filter(|&(_, left)| left != 0);
            let Some((from, left)) = place else { break };
            let part = left.min(size - done);
            if !buffers.has(from, part) {
                return Ok(Err("outside of main memory"));
            }
            match pieces.last_mut() {
                Some(last) if last.end == from.0 => last.end += part,
                _ => pieces.push(from.0..from.0 + part),
            }
            done += part;
        }
        match &pieces[..] {
            [] => return Ok(Err("without memory")),
            [one] => {
                let (buffer, offset) = buffers.sync(recorder, PAddr(one.start), done)?;
                return Ok(Ok((buffer, offset, done)));
            }
            _ if done > MOST => return Ok(Err("in many large pieces of memory")),
            _ => {}
        }
        let key = (state.mappings().space, at.0, size);
        buffers.look();
        let stamp = |buffers: &Buffers| pieces.iter().map(|piece| buffers.stamp(piece)).max();
        if let Some(known) = self.joined.get_mut(&key)
            && known.pieces == pieces
            && Some(known.stamp) == stamp(buffers)
        {
            known.used = recorder.number();
            return Ok(Ok((known.buffer.handle, 0, done)));
        }
        let part = self.join(recorder, buffers, key, pieces)?;
        Ok(Ok(part))
    }

    /// Lets the card copy pieces of memory one behind the other.
    fn join(
        &mut self,
        recorder: &mut Recorder,
        buffers: &mut Buffers,
        key: (u32, u64, u64),
        pieces: Vec<Range<u64>>,
    ) -> Result<Part, Error> {
        let mut copies: Vec<(vk::Buffer, vk::BufferCopy)> = Vec::new();
        let mut size = 0;
        // The first round brings everything to the card, and after it no buffers become one any more.
        for _ in 0..2 {
            copies.clear();
            size = 0;
            for piece in &pieces {
                let length = piece.end - piece.start;
                let (from, offset) = buffers.sync(recorder, PAddr(piece.start), length)?;
                let copy = vk::BufferCopy { src_offset: offset, dst_offset: size, size: length };
                copies.push((from, copy));
                size += length;
            }
        }
        let stamp = pieces.iter().map(|piece| buffers.stamp(piece)).max().unwrap_or(0);
        let number = recorder.number();
        if self.joined_bytes > MOST_JOINED {
            for (_, joined) in self.joined.extract_if(|_, joined| joined.used + 64 < number) {
                self.joined_bytes -= joined.buffer.size;
                recorder.retire(Garbage::Buffer(joined.buffer));
            }
        }
        let usage = vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER;
        let buffer = recorder.buffer(size, usage, Purpose::Card)?;
        let handle = buffer.handle;
        self.joined_bytes += size;
        let joined = Joined { pieces, stamp, buffer, used: number };
        if let Some(old) = self.joined.insert(key, joined) {
            self.joined_bytes -= old.buffer.size;
            recorder.retire(Garbage::Buffer(old.buffer));
        }
        recorder.full_barrier()?;
        for same in copies.chunk_by(|a, b| a.0 == b.0) {
            // The buffers live until the commands are done, and the ranges are inside of them and apart.
            let regions = same.iter().map(|copy| copy.1).collect();
            recorder.copy_buffer([same[0].0, handle], regions)?;
        }
        recorder.full_barrier()?;
        Ok((handle, 0, size))
    }

    /// The indices of a draw, and how it goes together with its topology and primitive restart. No indices for a draw that
    /// counts by itself.
    pub fn indices(
        &mut self,
        recorder: &mut Recorder,
        buffers: &mut Buffers,
        state: &dyn EngineState,
        draw: &Draw<'_>,
    ) -> Result<Result<Order, Refused>, Error> {
        let regs = Regs(state.registers());
        let restart = (regs.get(0x1644) & 1 != 0).then(|| regs.get(0x1648));
        let native = topology(draw.topology);
        let (first, count, base, format) = match draw.kind {
            DrawKind::Array { first, count } => {
                if let Some(topology) = native {
                    return Ok(Ok((topology, false, None)));
                }
                let list: Vec<u32> = (0..count).map(|i| first.wrapping_add(i)).collect();
                return Self::list(recorder, draw.topology, &list, 0);
            }
            DrawKind::Indexed { first, count, base_vertex, format } => {
                (u64::from(first), count, base_vertex, format)
            }
            DrawKind::Inline { format, count } => (0, count, 0, format),
            DrawKind::Mesh { .. } => {
                let topology = mesh::topology(regs);
                return Ok(topology
                    .map(|topology| (topology, false, None))
                    .ok_or_else(|| "what the mesh program makes is not known".into()));
            }
        };
        let (bytes, last) = match format {
            IndexFormat::U8 => (1, 0xff),
            IndexFormat::U16 => (2, 0xffff),
            IndexFormat::U32 => (4, u32::MAX),
        };
        let size = u64::from(count) * bytes;
        let is_inline = matches!(draw.kind, DrawKind::Inline { .. });
        let at = GpuVa(regs.address(0x17c8).0 + first * bytes);
        if let Some(topology) = native
            && format != IndexFormat::U8
            && restart.is_none_or(|restart| restart == last)
        {
            let (buffer, offset) = if is_inline {
                let data = &draw.inline_indices[..size as usize];
                recorder.upload(size, |out| out.copy_from_slice(data))?
            } else {
                match self.whole(recorder, buffers, state, at, size)? {
                    Ok((buffer, offset, there)) if there == size => (buffer, offset),
                    Ok(_) => {
                        return Ok(Err("indices partly without memory are not supported".into()));
                    }
                    Err(why) => return Ok(Err(format!("indices {why} are not supported"))),
                }
            };
            let kind = if bytes == 2 { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 };
            // An index has to be at a multiple of its size, which the console wants, too.
            if offset % bytes != 0 {
                return Ok(Err("indices at an odd address are not supported".into()));
            }
            let indices = Indices { buffer, offset, kind, count, base };
            return Ok(Ok((topology, restart.is_some(), Some(indices))));
        }
        let mut data = vec![0; size as usize];
        if is_inline {
            data.copy_from_slice(&draw.inline_indices[..size as usize]);
        } else {
            let mut done = 0;
            while done < size {
                let place = state.translate(GpuVa(at.0 + done)).filter(|&(_, left)| left != 0);
                let Some((from, left)) = place else {
                    return Ok(Err("indices without memory are not supported".into()));
                };
                let part = left.min(size - done);
                if !buffers.has(from, part) {
                    return Ok(Err("indices outside of main memory are not supported".into()));
                }
                buffers.read(recorder, from, &mut data[done as usize..(done + part) as usize])?;
                done += part;
            }
        }
        let wide = |bytes: &[u8]| {
            let mut word = [0; 4];
            word[..bytes.len()].copy_from_slice(bytes);
            let index = u32::from_le_bytes(word);
            if restart == Some(index) { u32::MAX } else { index }
        };
        let list: Vec<u32> = data.chunks_exact(bytes as usize).map(wide).collect();
        let Some(topology) = native else {
            if restart.is_some() {
                return Ok(Err("quads and loops with restarts are not supported yet".into()));
            }
            return Self::list(recorder, draw.topology, &list, base);
        };
        let indices = Self::upload(recorder, &list, base)?;
        Ok(Ok((topology, restart.is_some(), Some(indices))))
    }

    /// Indices for a topology that Vulkan does not have.
    fn list(
        recorder: &mut Recorder,
        number: u32,
        list: &[u32],
        base: i32,
    ) -> Result<Result<Order, Refused>, Error> {
        let Some((topology, list)) = rewritten(number, list) else {
            return Ok(Err(format!("the primitives {number:#x} are not supported yet")));
        };
        Ok(Ok((topology, false, Some(Self::upload(recorder, &list, base)?))))
    }

    fn upload(recorder: &mut Recorder, list: &[u32], base: i32) -> Result<Indices, Error> {
        // A buffer has at least one byte.
        let (buffer, offset) = recorder.upload((list.len() as u64 * 4).max(4), |out| {
            for (out, index) in out.as_chunks_mut::<4>().0.iter_mut().zip(list) {
                *out = index.to_le_bytes();
            }
        })?;
        let count = list.len() as u32;
        Ok(Indices { buffer, offset, kind: vk::IndexType::UINT32, count, base })
    }

    /// The buffers and formats of the attributes that a program reads.
    pub fn vertices(
        &mut self,
        recorder: &mut Recorder,
        buffers: &mut Buffers,
        state: &dyn EngineState,
        inputs: u128,
    ) -> Result<Result<Vertices, Refused>, Error> {
        let regs = Regs(state.registers());
        let limits = recorder.gpu.limits;
        let mut out = Vertices::default();
        // Which binding a stream has, as some cards have fewer than the console.
        const NOTHING: u32 = 32;
        let mut bindings = [None; NOTHING as usize + 1];
        for location in (0..32).filter(|location| inputs >> (location * 4) & 0xf != 0) {
            let register = regs.get(0x1160 + location as usize * 4);
            let is_constant = register >> 6 & 1 != 0;
            let stream = if is_constant { NOTHING } else { register & 0x1f };
            let stream = match stream {
                NOTHING => NOTHING,
                stream if !Self::has_stream(regs, stream) => NOTHING,
                stream => stream,
            };
            let format = attribute(register).filter(|&format| recorder.gpu.has_attribute(format));
            let (format, offset) = match format {
                _ if stream == NOTHING => match kind_of_attribute(register) {
                    TexelKind::Float => (vk::Format::R32G32B32A32_SFLOAT, 0),
                    TexelKind::Sint => (vk::Format::R32G32B32A32_SINT, 16),
                    TexelKind::Uint => (vk::Format::R32G32B32A32_UINT, 16),
                },
                Some(format) => (format, register >> 7 & 0x3fff),
                None => {
                    let number = register >> 21;
                    return Ok(Err(format!("the vertex format {number:#x} is not supported")));
                }
            };
            let binding = match bindings[stream as usize] {
                Some(binding) => binding,
                None => {
                    let binding = out.buffers.len() as u32;
                    let stream_or_none = (stream != NOTHING).then_some(stream);
                    match self.stream(recorder, buffers, state, stream_or_none)? {
                        Ok((buffer, step)) => {
                            out.buffers.push(buffer);
                            out.steps.push(step);
                        }
                        Err(why) => return Ok(Err(why)),
                    }
                    bindings[stream as usize] = Some(binding);
                    binding
                }
            };
            if location >= limits.max_vertex_input_attributes
                || binding >= limits.max_vertex_input_bindings
                || offset > limits.max_vertex_input_attribute_offset
            {
                return Ok(
                    Err("more vertex attributes than the card has are not supported".into()),
                );
            }
            out.attributes.push((location, binding, format, offset));
        }
        Ok(Ok(out))
    }

    /// How many bytes a vertex stream has.
    fn size_of_stream(regs: Regs<'_>, stream: u32) -> u64 {
        let at = 0x600 + stream as usize * 8;
        u64::from(regs.get(at) & 0xff) << 32 | u64::from(regs.get(at + 4))
    }

    fn has_stream(regs: Regs<'_>, stream: u32) -> bool {
        regs.get(0x1c00 + stream as usize * 16) >> 12 & 1 != 0
            && Self::size_of_stream(regs, stream) != 0
    }

    fn stream(
        &mut self,
        recorder: &mut Recorder,
        buffers: &mut Buffers,
        state: &dyn EngineState,
        stream: Option<u32>,
    ) -> Result<Result<Stream, Refused>, Error> {
        let regs = Regs(state.registers());
        let Some(stream) = stream else {
            let number = recorder.number();
            if let Some((made, nothing)) = self.nothing
                && made == number
            {
                return Ok(Ok((nothing, (0, None))));
            }
            // An attribute without a buffer is (0, 0, 0, 1), as floats and as integers. That is a guess, from what OpenGL has.
            let (buffer, offset) = recorder.upload(32, |out| {
                out.fill(0);
                out[12..16].copy_from_slice(&1.0f32.to_le_bytes());
                out[28..].copy_from_slice(&1u32.to_le_bytes());
            })?;
            let nothing = (buffer, offset, 32);
            self.nothing = Some((recorder.number(), nothing));
            return Ok(Ok((nothing, (0, None))));
        };
        let (base, size) = (0x1c00 + stream as usize * 16, Self::size_of_stream(regs, stream));
        let stride = regs.get(base) & 0xfff;
        if stride > recorder.gpu.limits.max_vertex_input_binding_stride {
            return Ok(Err(format!("a vertex of {stride} bytes is not supported by the card")));
        }
        let part = match self.whole(recorder, buffers, state, regs.address(base + 4), size)? {
            Ok(part) => part,
            Err(why) => return Ok(Err(format!("vertices {why} are not supported"))),
        };
        let is_instanced = regs.get(0x1880 + stream as usize * 4) & 1 != 0;
        let step = is_instanced.then(|| regs.get(base + 0xc));
        Ok(Ok((part, (stride, step))))
    }

    /// `size` bytes of a constant buffer of a stage.
    pub fn constant(
        &mut self,
        recorder: &mut Recorder,
        buffers: &mut Buffers,
        state: &dyn EngineState,
        stage: ShaderStage,
        (bank, size): (u32, u32),
    ) -> Result<Result<Part, Refused>, Error> {
        let size = u64::from(size).next_multiple_of(16);
        let found = state.constant_buffer(stage, bank).filter(|b| b.1 != 0);
        let bound = found.map_or(0, |(_, bound)| u64::from(bound).min(size));
        // Behind this many bytes the card itself gives zeros.
        let size =
            recorder.gpu.ends.map_or(size, |step| bound.max(1).next_multiple_of(step).min(size));
        let Some((at, _)) = found else {
            // Nothing is bound, and reads give 0.
            let (buffer, offset) = recorder.upload(size, |out| out.fill(0))?;
            return Ok(Ok((buffer, offset, size)));
        };
        let from = match piece(state, buffers, at, bound) {
            Ok(from) => from,
            Err(_) if state.translate(at).is_some_and(|(_, left)| left < bound) => {
                // Its pieces, one behind the other.
                let mut bytes = vec![0; size as usize];
                let mut done = 0;
                while done < bound {
                    let place = state.translate(GpuVa(at.0 + done));
                    let Some((from, left)) = place.filter(|&(_, left)| left != 0) else { break };
                    let part = left.min(bound - done);
                    if !buffers.has(from, part) {
                        break;
                    }
                    buffers.read(recorder, from, &mut bytes[done as usize..][..part as usize])?;
                    done += part;
                }
                let (buffer, offset) = recorder.upload(size, |out| out.copy_from_slice(&bytes))?;
                return Ok(Ok((buffer, offset, size)));
            }
            Err(why) => return Ok(Err(format!("a constant buffer {why} is not supported"))),
        };
        buffers.look();
        let stamp = buffers.stamp(&(from.0..from.0 + bound));
        let key = (from.0, bound, size);
        if let Some(copy) = self.copies.get(&key)
            && copy.stamp == stamp
            && recorder.has(&copy.kept)
            && copy.until >= recorder.number()
        {
            return Ok(Ok(copy.part));
        }
        if let Some((kept, is_open)) = buffers.copy(recorder, from, bound, size)? {
            if self.copies.len() >= MOST_COPIES {
                self.copies.clear();
            }
            let until = if is_open { recorder.number() } else { u64::MAX };
            let part = (kept.buffer, kept.offset, size);
            self.copies.insert(key, Copy { stamp, kept, until, part });
            return Ok(Ok(part));
        }
        let (buffer, offset) = buffers.sync(recorder, from, bound)?;
        if offset % recorder.gpu.limits.min_uniform_buffer_offset_alignment != 0 {
            let why = "a constant buffer that the card wrote at an odd address is not supported";
            return Ok(Err(why.into()));
        }
        Ok(Ok((buffer, offset, bound)))
    }

    /// Runs a compute program.
    pub fn launch(
        &mut self,
        recorder: &mut Recorder,
        shader: &Shader,
        pipeline: Pipeline,
        bound: &[Bound],
        grid: [u32; 3],
    ) -> Result<(), Error> {
        let set = recorder.set(shader.layout)?;
        let bound = bound.to_vec();
        recorder.full_barrier()?;
        // SAFETY: the set has the layout of the pipeline, and what is in it lives until the commands are done. The caller has
        // checked the grid.
        recorder.push(move |on| unsafe {
            let (device, commands) = (&on.gpu.device, on.commands);
            write_set(device, set, &bound);
            let compute = vk::PipelineBindPoint::COMPUTE;
            device.cmd_bind_pipeline(commands, compute, pipeline.handle);
            device.cmd_bind_descriptor_sets(commands, compute, pipeline.layout, 0, &[set], &[]);
            device.cmd_dispatch(commands, grid[0], grid[1], grid[2]);
        })?;
        recorder.full_barrier()
    }

    /// Records a draw. The images are in the layouts for `to`, and `constants` go with `shaders`.
    #[expect(clippy::too_many_arguments, reason = "each is a different part of a draw")]
    pub fn record(
        &mut self,
        recorder: &mut Recorder,
        pipeline: Pipeline,
        shaders: &Shaders,
        constants: [Vec<Bound>; 3],
        to: &Attachments,
        fixed: Fixed,
        order: (vk::PrimitiveTopology, bool),
        vertices: Vertices,
        indices: Option<Indices>,
        draw: &Draw<'_>,
    ) -> Result<(), Error> {
        if recorder.drawing(to)? {
            self.set = Set::default();
        }
        // What the card's state does not have yet.
        let new_pipeline = self.set.pipeline != pipeline.handle;
        if new_pipeline {
            self.set.pipeline = pipeline.handle;
            // Sets that were bound with another layout do not count.
            self.set.constants = Default::default();
        }
        let mut is_moved = false;
        let mut sets = Vec::new();
        for (index, (shader, bound)) in shaders.iter().zip(constants).enumerate() {
            let Some(shader) = shader else { continue };
            let wanted = Some((shader.id, bound));
            if self.set.constants[index] == wanted {
                continue;
            }
            if shader.first_row.is_some() {
                is_moved = true;
            } else if let Some((_, bound)) = &wanted {
                sets.push((index as u32, recorder.set(shader.layout)?, bound.clone()));
            }
            self.set.constants[index] = wanted;
        }
        let pushed = if is_moved {
            let all = shaders.iter().zip(&self.set.constants);
            let all = all.filter_map(|(shader, set)| {
                let shader = shader.as_ref().filter(|shader| shader.first_row.is_some())?;
                Some((shader, set.as_ref().map_or(&[][..], |(_, bound)| bound)))
            });
            Some((pushed_to(shaders), mesh::table(recorder, all)?))
        } else {
            None
        };
        let is_mesh = matches!(draw.kind, DrawKind::Mesh { .. });
        let new_fixed = news(&mut self.set.fixed, fixed);
        let new_order = if is_mesh { None } else { news(&mut self.set.order, order) };
        let new_vertices = if is_mesh { None } else { news(&mut self.set.vertices, vertices) };
        let (kind, instances, first_instance) = (draw.kind, draw.instances, draw.first_instance);
        recorder.push_draw(move |on| {
            let (gpu, commands) = (&*on.gpu, on.commands);
            let device = &gpu.device;
            let graphics = vk::PipelineBindPoint::GRAPHICS;
            for (_, set, bound) in &sets {
                write_set(device, *set, bound);
            }
            // SAFETY: a rendering is open, and the pipeline fits it, as its key has the formats of the same targets. The sets
            // have the layouts that these places of the pipeline's layout have, and it has the pushed bytes for these stages.
            // The values of `fixed` come from `Fixed::new`, and the device has the features for them. The numbers of the
            // vertices are inside of the card's limits. Everything that the pipeline leaves open was set by this draw or one
            // before. Reads outside of a buffer are safe, as robustBufferAccess is on. All buffers live until the commands are
            // done.
            unsafe {
                if new_pipeline {
                    device.cmd_bind_pipeline(commands, graphics, pipeline.handle);
                }
                let layout = pipeline.layout;
                for &(index, set, _) in &sets {
                    let set = [set];
                    device.cmd_bind_descriptor_sets(commands, graphics, layout, index, &set, &[]);
                }
                if let Some((stages, bytes)) = &pushed {
                    device.cmd_push_constants(commands, layout, *stages, 0, bytes);
                }
                if let Some(fixed) = &new_fixed {
                    set_fixed(gpu, commands, fixed);
                }
                if let Some((topology, restarts)) = new_order {
                    device.cmd_set_primitive_topology(commands, topology);
                    device.cmd_set_primitive_restart_enable(commands, restarts);
                }
                if let Some(vertices) = &new_vertices {
                    set_vertices(gpu, commands, vertices);
                }
                match (indices, kind) {
                    (Some(indices), _) => {
                        let Indices { buffer, offset, kind, count, base } = indices;
                        device.cmd_bind_index_buffer(commands, buffer, offset, kind);
                        device.cmd_draw_indexed(
                            commands,
                            count,
                            instances,
                            0,
                            base,
                            first_instance,
                        );
                    }
                    (None, DrawKind::Mesh { count, .. }) => {
                        if let Some((meshes, _)) = &gpu.meshes {
                            meshes.cmd_draw_mesh_tasks(commands, count, 1, 1);
                        }
                    }
                    (None, DrawKind::Array { first, count }) => {
                        device.cmd_draw(commands, count, instances, first, first_instance);
                    }
                    _ => {}
                }
            }
        });
        Ok(())
    }

    /// Its buffers, to be destroyed.
    pub fn buffers(&mut self) -> Vec<Garbage> {
        self.joined.drain().map(|(_, joined)| Garbage::Buffer(joined.buffer)).collect()
    }
}

/// Keeps a value that is set now. Gives it when it was not set before.
fn news<T: Clone + PartialEq>(set: &mut Option<T>, wanted: T) -> Option<T> {
    if set.as_ref() == Some(&wanted) {
        return None;
    }
    *set = Some(wanted.clone());
    Some(wanted)
}

fn write_set(device: &ash::Device, set: vk::DescriptorSet, bound: &[Bound]) {
    use vk::DescriptorType as T;
    type Infos = ([vk::DescriptorBufferInfo; 1], [vk::DescriptorImageInfo; 1]);
    let infos: Vec<(T, Infos)> = bound
        .iter()
        .map(|&bound| {
            let part = |(buffer, offset, range)| vk::DescriptorBufferInfo { buffer, offset, range };
            let none = vk::DescriptorImageInfo::default();
            match bound {
                Bound::Uniform(it) => (T::UNIFORM_BUFFER, ([part(it)], [none])),
                Bound::Storage(it) => (T::STORAGE_BUFFER, ([part(it)], [none])),
                Bound::Texture(image_view, sampler, image_layout) => {
                    let info = vk::DescriptorImageInfo { sampler, image_view, image_layout };
                    (T::COMBINED_IMAGE_SAMPLER, ([vk::DescriptorBufferInfo::default()], [info]))
                }
                Bound::Image(image_view) => {
                    let image_layout = vk::ImageLayout::GENERAL;
                    let info = vk::DescriptorImageInfo { image_view, image_layout, ..none };
                    (T::STORAGE_IMAGE, ([vk::DescriptorBufferInfo::default()], [info]))
                }
            }
        })
        .collect();
    let writes: Vec<_> = infos
        .iter()
        .zip(0..)
        .map(|((kind, (part, image)), binding)| {
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding)
                .descriptor_type(*kind);
            if matches!(*kind, T::COMBINED_IMAGE_SAMPLER | T::STORAGE_IMAGE) {
                write.image_info(image)
            } else {
                write.buffer_info(part)
            }
        })
        .collect();
    // SAFETY: the set is new, so no commands use it, and its layout has these kinds at these bindings.
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

/// # Safety
/// A rendering is open in `commands`, and the numbers in `vertices` are inside of the card's limits.
unsafe fn set_vertices(gpu: &Gpu, commands: vk::CommandBuffer, vertices: &Vertices) {
    let bindings: Vec<_> = vertices
        .steps
        .iter()
        .zip(0..)
        .map(|(&(stride, step), binding)| {
            let rate = if step.is_some() {
                vk::VertexInputRate::INSTANCE
            } else {
                vk::VertexInputRate::VERTEX
            };
            vk::VertexInputBindingDescription2EXT::default()
                .binding(binding)
                .stride(stride)
                .input_rate(rate)
                .divisor(step.unwrap_or(1))
        })
        .collect();
    let attributes: Vec<_> = vertices
        .attributes
        .iter()
        .map(|&(location, binding, format, offset)| {
            vk::VertexInputAttributeDescription2EXT::default()
                .location(location)
                .binding(binding)
                .format(format)
                .offset(offset)
        })
        .collect();
    let part = |of: fn(&Part) -> u64| vertices.buffers.iter().map(of).collect::<Vec<_>>();
    let (offsets, sizes) = (part(|bound| bound.1), part(|bound| bound.2));
    let buffers: Vec<_> = vertices.buffers.iter().map(|bound| bound.0).collect();
    // SAFETY: the caller's promise.
    unsafe {
        gpu.input.cmd_set_vertex_input(commands, &bindings, &attributes);
        if !buffers.is_empty() {
            gpu.device.cmd_bind_vertex_buffers2(
                commands,
                0,
                &buffers,
                &offsets,
                Some(&sizes),
                None,
            );
        }
    }
}

/// # Safety
/// A rendering is open in `commands`, and it has as many colour targets as `fixed`.
unsafe fn set_fixed(gpu: &Gpu, commands: vk::CommandBuffer, fixed: &Fixed) {
    let (device, dynamic) = (&gpu.device, &gpu.dynamic);
    let provokes = if fixed.last_provokes {
        vk::ProvokingVertexModeEXT::LAST_VERTEX
    } else {
        vk::ProvokingVertexModeEXT::FIRST_VERTEX
    };
    let [x, y, width, height, min_depth, max_depth] = fixed.viewport;
    let viewport = vk::Viewport { x, y, width, height, min_depth, max_depth };
    let [constant, clamp, slope] = fixed.bias.unwrap_or_default();
    // SAFETY: the caller's promise.
    unsafe {
        device.cmd_set_viewport(commands, 0, &[viewport]);
        device.cmd_set_scissor(commands, 0, &[fixed.scissor]);
        device.cmd_set_rasterizer_discard_enable(commands, fixed.discard);
        device.cmd_set_cull_mode(commands, fixed.cull);
        device.cmd_set_front_face(commands, fixed.front);
        dynamic.cmd_set_polygon_mode(commands, fixed.polygons);
        dynamic.cmd_set_provoking_vertex_mode(commands, provokes);
        dynamic.cmd_set_depth_clamp_enable(commands, fixed.depth_clamp);
        dynamic.cmd_set_depth_clip_negative_one_to_one(commands, fixed.from_minus_one);
        device.cmd_set_depth_bias_enable(commands, fixed.bias.is_some());
        device.cmd_set_depth_bias(commands, constant, clamp, slope);
        device.cmd_set_depth_test_enable(commands, fixed.depth_test.is_some());
        device.cmd_set_depth_write_enable(commands, fixed.depth_write);
        let compare = fixed.depth_test.unwrap_or(vk::CompareOp::ALWAYS);
        device.cmd_set_depth_compare_op(commands, compare);
        device.cmd_set_stencil_test_enable(commands, fixed.stencil.is_some());
        let sides = [vk::StencilFaceFlags::FRONT, vk::StencilFaceFlags::BACK];
        for (index, side) in sides.into_iter().enumerate() {
            let keep = vk::StencilOp::KEEP;
            let s = fixed.stencil.map(|sides| sides[index]);
            let (fail, pass, depth_fail, compare) = s
                .map_or((keep, keep, keep, vk::CompareOp::ALWAYS), |s| {
                    (s.fail, s.pass, s.depth_fail, s.compare)
                });
            device.cmd_set_stencil_op(commands, side, fail, pass, depth_fail, compare);
            let of = |part: fn(crate::fixed::Stencil) -> u32| s.map_or(0, part);
            device.cmd_set_stencil_compare_mask(commands, side, of(|s| s.compare_mask));
            device.cmd_set_stencil_write_mask(commands, side, of(|s| s.write_mask));
            device.cmd_set_stencil_reference(commands, side, of(|s| s.reference));
        }
        device.cmd_set_blend_constants(commands, &fixed.blend_constants);
        if !fixed.blends.is_empty() {
            let on: Vec<_> = fixed.blends.iter().map(|blend| blend.on.into()).collect();
            let equations: Vec<_> = fixed.blends.iter().map(|blend| blend.equation).collect();
            let masks: Vec<_> = fixed.blends.iter().map(|blend| blend.mask).collect();
            dynamic.cmd_set_color_blend_enable(commands, 0, &on);
            dynamic.cmd_set_color_blend_equation(commands, 0, &equations);
            dynamic.cmd_set_color_write_mask(commands, 0, &masks);
        }
    }
}
