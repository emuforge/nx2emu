//! Draws: pipelines, constant buffers, vertices and indices.
//!
//! A pipeline has the programs, the formats of the targets and the class of the topology. All other state is dynamic.
//!
//! A constant buffer is copied for each draw that sees new content, as command lists change it between draws. So a change
//! needs no barrier, and the rendering stays open.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use nx2_gpu::{Draw, DrawKind, EngineState, IndexFormat, ShaderStage};
use nx2_shader::TexelKind;
use nx2_types::{GpuVa, PAddr};

use crate::buffers::Buffers;
use crate::fixed::{Fixed, attribute};
use crate::gpu::{Error, Gpu, Named};
use crate::programs::Shader;
use crate::record::{Attachments, Recorder};
use crate::regs::Regs;

/// What makes two pipelines the same.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Key {
    /// The numbers of the vertex and the pixel program.
    pub programs: [Option<u64>; 2],
    pub colours: Vec<vk::Format>,
    pub depth: vk::Format,
    /// One topology for all of its class.
    pub class: vk::PrimitiveTopology,
}

#[derive(Clone, Copy)]
struct Pipeline {
    handle: vk::Pipeline,
    layout: vk::PipelineLayout,
}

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
    vertices: Option<Vertices>,
    /// The programs whose sets are bound, with what is in them.
    constants: [Option<(u64, Vec<Bound>)>; 2],
}

/// What draws keep.
#[derive(Default)]
pub struct Draws {
    /// Pipelines, and the time that they took.
    pub made: (u64, Duration),
    pipelines: HashMap<Key, Pipeline>,
    /// By the number of the program.
    launches: HashMap<u64, Pipeline>,
    /// Copies of constant buffers by address and size, and the number of the recorder until which they can be used.
    copies: HashMap<(u64, u64, u64), Part>,
    copies_until: u64,
    /// The same for what is in several pieces of memory, by its address for the console: the pieces, and the copy.
    joined: HashMap<(u32, u64, u64), Joined>,
    set: Set,
}

/// Why a draw is left out, in words for the log.
pub type Refused = String;

/// The topology, whether an index can start a new primitive, and the indices. None for a draw that counts by itself.
pub type Order = (vk::PrimitiveTopology, bool, Option<Indices>);

/// Pieces of memory, and the copy that has them one behind the other.
type Joined = (Vec<Range<u64>>, Part);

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
    /// Memory was written.
    pub fn written(&mut self, range: &Range<u64>) {
        self.copies.retain(|&(at, bound, _), _| at >= range.end || at + bound <= range.start);
        let is_apart = |it: &Range<u64>| it.start >= range.end || it.end <= range.start;
        self.joined.retain(|_, (pieces, _)| pieces.iter().all(is_apart));
    }

    /// Copies are for the commands that are recorded now.
    fn forget_copies(&mut self, recorder: &Recorder) {
        if self.copies_until != recorder.number() {
            self.copies.clear();
            self.joined.clear();
        }
    }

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
        self.forget_copies(recorder);
        pieces.iter().for_each(|piece| buffers.look(piece));
        let key = (state.mappings().space, at.0, size);
        if let Some((known, copy)) = self.joined.get(&key)
            && *known == pieces
            && !pieces.iter().any(|piece| buffers.has_changed(piece))
        {
            return Ok(Ok(*copy));
        }
        let mut bytes = vec![0; done as usize];
        let mut to = 0;
        for piece in &pieces {
            let next = to + (piece.end - piece.start) as usize;
            buffers.read(recorder, PAddr(piece.start), &mut bytes[to..next])?;
            to = next;
        }
        let (buffer, offset) = recorder.upload(done, |out| out.copy_from_slice(&bytes))?;
        self.joined.insert(key, (pieces, (buffer, offset, done)));
        self.copies_until = recorder.number();
        Ok(Ok((buffer, offset, done)))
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
            DrawKind::Mesh { .. } => return Ok(Err("mesh shaders are not supported yet".into())),
        };
        let (bytes, last) = match format {
            IndexFormat::U8 => (1, 0xff),
            IndexFormat::U16 => (2, 0xffff),
            IndexFormat::U32 => (4, u32::MAX),
        };
        let size = u64::from(count) * bytes;
        let is_inline = matches!(draw.kind, DrawKind::Inline { .. });
        let mut from = PAddr(0);
        if !is_inline {
            let at = GpuVa(regs.address(0x17c8).0 + first * bytes);
            match piece(state, buffers, at, size) {
                Ok(place) => from = place,
                Err(why) => return Ok(Err(format!("indices {why} are not supported"))),
            }
        }
        if let Some(topology) = native
            && format != IndexFormat::U8
            && restart.is_none_or(|restart| restart == last)
        {
            let (buffer, offset) = if is_inline {
                let data = &draw.inline_indices[..size as usize];
                recorder.upload(size, |out| out.copy_from_slice(data))?
            } else {
                buffers.sync(recorder, from, size)?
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
            buffers.read(recorder, from, &mut data)?;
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
        let mut bindings: HashMap<u32, u32> = HashMap::new();
        const NOTHING: u32 = u32::MAX;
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
            let binding = match bindings.get(&stream) {
                Some(&binding) => binding,
                None => {
                    match self.stream(recorder, buffers, state, stream)? {
                        Ok((buffer, step)) => {
                            out.buffers.push(buffer);
                            out.steps.push(step);
                        }
                        Err(why) => return Ok(Err(why)),
                    }
                    let binding = bindings.len() as u32;
                    bindings.insert(stream, binding);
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
        stream: u32,
    ) -> Result<Result<Stream, Refused>, Error> {
        let regs = Regs(state.registers());
        if stream == u32::MAX {
            // An attribute without a buffer is (0, 0, 0, 1), as floats and as integers. That is a guess, from what OpenGL has.
            let (buffer, offset) = recorder.upload(32, |out| {
                out.fill(0);
                out[12..16].copy_from_slice(&1.0f32.to_le_bytes());
                out[28..].copy_from_slice(&1u32.to_le_bytes());
            })?;
            return Ok(Ok(((buffer, offset, 32), (0, None))));
        }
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
        self.forget_copies(recorder);
        let size = u64::from(size).next_multiple_of(16);
        let Some((at, bound)) = state.constant_buffer(stage, bank).filter(|b| b.1 != 0) else {
            // Nothing is bound, and reads give 0.
            let (buffer, offset) = recorder.upload(size, |out| out.fill(0))?;
            return Ok(Ok((buffer, offset, size)));
        };
        let bound = u64::from(bound).min(size);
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
        buffers.look(&(from.0..from.0 + bound));
        let key = (from.0, bound, size);
        if let Some(&copy) = self.copies.get(&key)
            && !buffers.has_changed(&(from.0..from.0 + bound))
        {
            return Ok(Ok(copy));
        }
        if let Some((buffer, offset)) = buffers.copy(recorder, from, bound, size)? {
            let copy = (buffer, offset, size);
            self.copies.insert(key, copy);
            self.copies_until = recorder.number();
            return Ok(Ok(copy));
        }
        let (buffer, offset) = buffers.sync(recorder, from, bound)?;
        if offset % recorder.gpu.limits.min_uniform_buffer_offset_alignment != 0 {
            let why = "a constant buffer that the card wrote at an odd address is not supported";
            return Ok(Err(why.into()));
        }
        Ok(Ok((buffer, offset, bound)))
    }

    /// The pipeline of a compute program.
    pub fn launch(
        &mut self,
        recorder: &mut Recorder,
        shader: &Shader,
        bound: &[Bound],
        grid: [u32; 3],
    ) -> Result<(), Error> {
        let gpu = recorder.gpu.clone();
        let pipeline = match self.launches.get(&shader.id) {
            Some(&pipeline) => pipeline,
            None => {
                let start = Instant::now();
                let layouts = [shader.layout];
                let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
                // SAFETY: the layout lives as long as the program, which goes last.
                let layout = unsafe { gpu.device.create_pipeline_layout(&info, None) }
                    .named("vkCreatePipelineLayout")?;
                let mut lanes = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(32);
                let mut stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(shader.module)
                    .name(c"main");
                if shader.needs_subgroup32 && gpu.host.subgroup32 {
                    stage = stage.push_next(&mut lanes);
                }
                let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
                let cache = vk::PipelineCache::null();
                // SAFETY: the module and the layout are alive, and the card can fix the lanes when it is asked to.
                let made = unsafe { gpu.device.create_compute_pipelines(cache, &info, None) };
                let made = made.map_err(|(_, why)| {
                    // SAFETY: nothing uses it.
                    unsafe { gpu.device.destroy_pipeline_layout(layout, None) };
                    Error::Call("vkCreateComputePipelines", why)
                })?;
                let pipeline = Pipeline { handle: made[0], layout };
                self.launches.insert(shader.id, pipeline);
                crate::count(&mut self.made, start);
                pipeline
            }
        };
        let set = recorder.set(shader.layout)?;
        write_set(&gpu.device, set, bound);
        recorder.full_barrier()?;
        let commands = recorder.commands()?;
        let compute = vk::PipelineBindPoint::COMPUTE;
        // SAFETY: no rendering is open, the set has the layout of the pipeline, and what is in it lives until the
        // commands are done. The caller has checked the grid.
        unsafe {
            gpu.device.cmd_bind_pipeline(commands, compute, pipeline.handle);
            gpu.device.cmd_bind_descriptor_sets(commands, compute, pipeline.layout, 0, &[set], &[]);
            gpu.device.cmd_dispatch(commands, grid[0], grid[1], grid[2]);
        }
        recorder.full_barrier()
    }

    /// The pipeline for two programs.
    fn pipeline(
        &mut self,
        gpu: &Gpu,
        key: Key,
        shaders: &[Option<Arc<Shader>>; 2],
    ) -> Result<Pipeline, Error> {
        if let Some(&pipeline) = self.pipelines.get(&key) {
            return Ok(pipeline);
        }
        let start = Instant::now();
        let layouts: Vec<_> = shaders.iter().flatten().map(|shader| shader.layout).collect();
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
        // SAFETY: the layouts live as long as the programs, which go last.
        let layout = unsafe { gpu.device.create_pipeline_layout(&info, None) }
            .named("vkCreatePipelineLayout")?;
        let made = Self::build(gpu, &key, shaders, layout).inspect_err(|_| {
            // SAFETY: nothing uses it.
            unsafe { gpu.device.destroy_pipeline_layout(layout, None) };
        });
        let pipeline = Pipeline { handle: made?, layout };
        self.pipelines.insert(key, pipeline);
        crate::count(&mut self.made, start);
        Ok(pipeline)
    }

    fn build(
        gpu: &Gpu,
        key: &Key,
        shaders: &[Option<Arc<Shader>>; 2],
        layout: vk::PipelineLayout,
    ) -> Result<vk::Pipeline, Error> {
        use vk::DynamicState as D;
        let stages: Vec<_> = shaders
            .iter()
            .zip([vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT])
            .filter_map(|(shader, stage)| {
                let module = shader.as_ref()?.module;
                let info = vk::PipelineShaderStageCreateInfo::default();
                Some(info.stage(stage).module(module).name(c"main"))
            })
            .collect();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(key.class);
        let mut clip = vk::PipelineViewportDepthClipControlCreateInfoEXT::default();
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1)
            .push_next(&mut clip);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let test = vk::PipelineDepthStencilStateCreateInfo::default();
        let blends = vec![vk::PipelineColorBlendAttachmentState::default(); key.colours.len()];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        let mut dynamic = vec![
            D::VIEWPORT,
            D::SCISSOR,
            D::PRIMITIVE_TOPOLOGY,
            D::PRIMITIVE_RESTART_ENABLE,
            D::VERTEX_INPUT_EXT,
            D::RASTERIZER_DISCARD_ENABLE,
            D::CULL_MODE,
            D::FRONT_FACE,
            D::POLYGON_MODE_EXT,
            D::PROVOKING_VERTEX_MODE_EXT,
            D::DEPTH_CLAMP_ENABLE_EXT,
            D::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT,
            D::DEPTH_BIAS_ENABLE,
            D::DEPTH_BIAS,
            D::DEPTH_TEST_ENABLE,
            D::DEPTH_WRITE_ENABLE,
            D::DEPTH_COMPARE_OP,
            D::STENCIL_TEST_ENABLE,
            D::STENCIL_OP,
            D::STENCIL_COMPARE_MASK,
            D::STENCIL_WRITE_MASK,
            D::STENCIL_REFERENCE,
            D::BLEND_CONSTANTS,
        ];
        if !key.colours.is_empty() {
            dynamic.extend([
                D::COLOR_BLEND_ENABLE_EXT,
                D::COLOR_BLEND_EQUATION_EXT,
                D::COLOR_WRITE_MASK_EXT,
            ]);
        }
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&key.colours);
        if key.depth != vk::Format::UNDEFINED {
            let aspects = crate::format::aspects(key.depth);
            if aspects.contains(vk::ImageAspectFlags::DEPTH) {
                rendering = rendering.depth_attachment_format(key.depth);
            }
            if aspects.contains(vk::ImageAspectFlags::STENCIL) {
                rendering = rendering.stencil_attachment_format(key.depth);
            }
        }
        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&test)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .push_next(&mut rendering)];
        let cache = vk::PipelineCache::null();
        // SAFETY: the modules and the layout are alive, and the device has all features that the dynamic states need.
        unsafe { gpu.device.create_graphics_pipelines(cache, &info, None) }
            .map_err(|(_, why)| Error::Call("vkCreateGraphicsPipelines", why))
            .map(|made| made[0])
    }

    /// Records a draw. The images are in the layouts for `to`, and `constants` go with `shaders`.
    #[expect(clippy::too_many_arguments, reason = "each is a different part of a draw")]
    pub fn record(
        &mut self,
        recorder: &mut Recorder,
        key: Key,
        shaders: &[Option<Arc<Shader>>; 2],
        constants: [Vec<Bound>; 2],
        to: &Attachments,
        fixed: Fixed,
        vertices: Vertices,
        indices: Option<Indices>,
        draw: &Draw<'_>,
    ) -> Result<(), Error> {
        let gpu = recorder.gpu.clone();
        let pipeline = self.pipeline(&gpu, key, shaders)?;
        let (commands, is_new) = recorder.drawing(to)?;
        if is_new {
            self.set = Set::default();
        }
        let device = &gpu.device;
        if self.set.pipeline != pipeline.handle {
            // SAFETY: the pipeline fits the rendering, as its key has the formats of the same targets.
            unsafe {
                let graphics = vk::PipelineBindPoint::GRAPHICS;
                device.cmd_bind_pipeline(commands, graphics, pipeline.handle);
            }
            self.set.pipeline = pipeline.handle;
            // Sets that were bound with another layout do not count.
            self.set.constants = [None, None];
        }
        let mut number = 0;
        for (index, (shader, bound)) in shaders.iter().zip(constants).enumerate() {
            let Some(shader) = shader else { continue };
            let wanted = Some((shader.id, bound));
            if self.set.constants[index] != wanted {
                let bound = wanted.as_ref().map_or(&[][..], |(_, bound)| bound);
                let set = recorder.set(shader.layout)?;
                write_set(device, set, bound);
                let graphics = vk::PipelineBindPoint::GRAPHICS;
                // SAFETY: the set has the layout that this place of the pipeline's layout has.
                unsafe {
                    device.cmd_bind_descriptor_sets(
                        commands,
                        graphics,
                        pipeline.layout,
                        number,
                        &[set],
                        &[],
                    );
                }
                self.set.constants[index] = wanted;
            }
            number += 1;
        }
        if self.set.fixed.as_ref() != Some(&fixed) {
            // SAFETY: the values come from `Fixed::new`, and the device has the features for these states.
            unsafe { set_fixed(&gpu, commands, &fixed) };
            self.set.fixed = Some(fixed);
        }
        if self.set.vertices.as_ref() != Some(&vertices) {
            // SAFETY: the buffers live until the commands are done, and the numbers are inside of the card's limits.
            unsafe { set_vertices(&gpu, commands, &vertices) };
            self.set.vertices = Some(vertices);
        }
        // SAFETY: everything that the pipeline leaves open was set above. Reads outside of a buffer are safe, as
        // robustBufferAccess is on. The index buffer lives until the commands are done.
        unsafe {
            match (indices, draw.kind) {
                (Some(indices), _) => {
                    let Indices { buffer, offset, kind, count, base } = indices;
                    device.cmd_bind_index_buffer(commands, buffer, offset, kind);
                    let first = draw.first_instance;
                    device.cmd_draw_indexed(commands, count, draw.instances, 0, base, first);
                }
                (None, DrawKind::Array { first, count }) => {
                    device.cmd_draw(commands, count, draw.instances, first, draw.first_instance);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Destroys everything. The card is done with it.
    pub fn close(&mut self, gpu: &Gpu) {
        let launches = self.launches.drain().map(|(_, pipeline)| pipeline);
        for pipeline in self.pipelines.drain().map(|(_, pipeline)| pipeline).chain(launches) {
            // SAFETY: the caller's word, and each is in the list once.
            unsafe {
                gpu.device.destroy_pipeline(pipeline.handle, None);
                gpu.device.destroy_pipeline_layout(pipeline.layout, None);
            }
        }
    }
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
        device.cmd_set_primitive_topology(commands, fixed.topology);
        device.cmd_set_primitive_restart_enable(commands, fixed.restart);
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
