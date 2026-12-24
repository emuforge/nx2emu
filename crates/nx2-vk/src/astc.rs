//! ASTC textures, for cards that cannot read them: a program on the card makes plain pixels of the blocks, and for large
//! textures another one makes blocks of BC3 of these, which take a quarter of the memory.

use ash::vk;

use crate::gpu::{Error, Gpu, Named};
use crate::memory::Purpose;
use crate::record::{Buffer, Garbage, Recorder};

const DECODE: &[u8] = include_bytes!("../shaders/astc.comp.spv");
const ENCODE: &[u8] = include_bytes!("../shaders/bc3.comp.spv");

/// Bytes of the buffer for pixels. A piece of a texture that is decoded at once has at most as many.
pub const MOST: u64 = 64 << 20;

/// A program with two storage buffers and a few constants.
#[derive(Clone, Copy, Default)]
struct Program {
    sets: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

/// The programs, and the buffers that they write. All of it is made when the first texture needs it.
#[derive(Default)]
pub struct Decoder {
    decode: Program,
    encode: Program,
    /// Pixels, and for what is encoded blocks at a quarter of the place of their pixels.
    buffers: Option<[Buffer; 2]>,
    /// How much of the pixels' buffer has something that commands may still copy.
    filled: u64,
    /// The last set, the buffer in it with where it starts, and the number of the commands that it is for.
    set: Option<(vk::DescriptorSet, vk::Buffer, u64, u64)>,
    /// The set of the second program, and the number of the commands that it is for.
    encoding: Option<(vk::DescriptorSet, u64)>,
    /// The number of the last commands that use the buffers, other than those of [`Recorder::early`]. In these commands no
    /// early ones can decode: they would write what is still to be read.
    pub busy: u64,
}

impl Program {
    fn make(&mut self, gpu: &Gpu, code: &[u8]) -> Result<(), Error> {
        if self.pipeline != vk::Pipeline::null() {
            return Ok(());
        }
        let binding = |at| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(at)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [binding(0), binding(1)];
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: two storage buffers are less than what every card allows.
        self.sets = unsafe { gpu.device.create_descriptor_set_layout(&info, None) }
            .named("vkCreateDescriptorSetLayout")?;
        let sets = [self.sets];
        let constants =
            [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(24)];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&sets)
            .push_constant_ranges(&constants);
        // SAFETY: the set layout was just made, and 24 bytes are less than what every card allows.
        self.layout = unsafe { gpu.device.create_pipeline_layout(&info, None) }
            .named("vkCreatePipelineLayout")?;
        let code: Vec<u32> =
            code.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect();
        let info = vk::ShaderModuleCreateInfo::default().code(&code);
        // SAFETY: spirv-val passes the program.
        let module = unsafe { gpu.device.create_shader_module(&info, None) }
            .named("vkCreateShaderModule")?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)];
        // SAFETY: the program has the bindings and constants of the layout. The pipeline does not need the module any more.
        let made = unsafe {
            let made = gpu.device.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
            gpu.device.destroy_shader_module(module, None);
            made
        };
        self.pipeline = made.map_err(|(_, why)| Error::Call("vkCreateComputePipelines", why))?[0];
        Ok(())
    }

    /// A set for commands that are recorded now. The caller keeps the buffers alive until they are done.
    fn set(
        &self,
        recorder: &mut Recorder,
        from: vk::DescriptorBufferInfo,
        to: vk::DescriptorBufferInfo,
    ) -> Result<vk::DescriptorSet, Error> {
        let set = recorder.set(self.sets)?;
        let infos = [[from], [to]];
        let writes = [0, 1].map(|at| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(at as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&infos[at])
        });
        // SAFETY: the set is new, and both buffers live until the commands are done.
        unsafe { recorder.gpu.device.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }

    /// Records a run for as many blocks of a kind. The program checks its place against the size in `words`.
    fn run(
        &self,
        recorder: &mut Recorder,
        set: vk::DescriptorSet,
        words: &[u32],
        blocks: [u32; 2],
    ) -> Result<(), Error> {
        let constants: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
        let [across, down] = blocks.map(|count| count.div_ceil(8));
        let commands = recorder.commands()?;
        let (device, compute) = (&recorder.gpu.device, vk::PipelineBindPoint::COMPUTE);
        let stage = vk::ShaderStageFlags::COMPUTE;
        // SAFETY: no rendering is open, the set and the constants are those of the layout, and what is in the set lives until
        // the commands are done. The programs stay inside of the size that the constants have, for which there is room.
        unsafe {
            device.cmd_bind_pipeline(commands, compute, self.pipeline);
            device.cmd_bind_descriptor_sets(commands, compute, self.layout, 0, &[set], &[]);
            device.cmd_push_constants(commands, self.layout, stage, 0, &constants);
            device.cmd_dispatch(commands, across, down, 1);
        }
        Ok(())
    }

    fn close(self, gpu: &Gpu) {
        // SAFETY: the caller has waited for the card. Null is allowed.
        unsafe {
            gpu.device.destroy_pipeline(self.pipeline, None);
            gpu.device.destroy_pipeline_layout(self.layout, None);
            gpu.device.destroy_descriptor_set_layout(self.sets, None);
        }
    }
}

impl Decoder {
    /// Destroys everything but the buffers, which are given back. The card is done with them.
    pub fn close(&mut self, gpu: &Gpu) -> Vec<Garbage> {
        let all = std::mem::take(self);
        all.decode.close(gpu);
        all.encode.close(gpu);
        all.buffers.into_iter().flatten().map(Garbage::Buffer).collect()
    }
}

/// The bytes that pixels take in the buffer, or the blocks of BC3 that they become, if that is more, times four.
fn bytes(size: [u32; 2], is_encoded: bool) -> u64 {
    let [width, height] = size.map(u64::from);
    let blocks = width.div_ceil(4) * height.div_ceil(4) * 16;
    let bytes = if is_encoded { (width * height * 4).max(blocks * 4) } else { width * height * 4 };
    // A block of BC3 at a quarter of the place starts at a whole block.
    bytes.next_multiple_of(64)
}

/// The most rows of pixels, a multiple of `step`, that can be decoded at once. `step` at least.
pub fn most_rows(width: u32, step: u32) -> u32 {
    let one = bytes([width.next_multiple_of(4), step], true);
    ((MOST / one).max(1) as u32).saturating_mul(step)
}

/// Records what makes pixels with 4 bytes out of blocks of `side` pixels, or blocks of BC3 out of these when it
/// `is_encoded`. Each piece has blocks in a buffer from an offset on, row after row, from [`Recorder::upload`], for an area
/// of so many pixels, which has at most [`MOST`] bytes. Gives where the results are for copies that are recorded before the
/// next call of this. These can be fewer than the pieces, but one at least: the rest is for the next call.
pub fn decode(
    recorder: &mut Recorder,
    pieces: impl Iterator<Item = ((vk::Buffer, u64), [u32; 2])>,
    side: [u32; 2],
    is_encoded: bool,
) -> Result<(vk::Buffer, Vec<u64>), Error> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let gpu = recorder.gpu.clone();
    let mut decoder = std::mem::take(&mut recorder.astc);
    let result = (|| {
        decoder.decode.make(&gpu, DECODE)?;
        if is_encoded {
            decoder.encode.make(&gpu, ENCODE)?;
        }
        let [pixels, encoded] = match &decoder.buffers {
            Some(buffers) => [buffers[0].handle, buffers[1].handle],
            None => {
                let usage =
                    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;
                let first = recorder.buffer(MOST, usage, Purpose::Card)?;
                let second = match recorder.buffer(MOST / 4, usage, Purpose::Card) {
                    Ok(second) => second,
                    Err(error) => {
                        recorder.retire(Garbage::Buffer(first));
                        return Err(error);
                    }
                };
                let handles = [first.handle, second.handle];
                decoder.buffers = Some([first, second]);
                handles
            }
        };
        let number = recorder.number();
        if !recorder.is_early {
            decoder.busy = number;
        }
        let all = |buffer, range| vk::DescriptorBufferInfo { buffer, offset: 0, range };
        let mut done: Vec<(u64, [u32; 2])> = Vec::new();
        for ((blocks, offset), size) in pieces {
            let bytes = bytes(size, is_encoded);
            debug_assert!(bytes <= MOST);
            if decoder.filled + bytes > MOST {
                if !done.is_empty() {
                    break;
                }
                // What reads the old content comes first, also that of earlier commands.
                recorder.barrier(
                    (S::COPY | S::COMPUTE_SHADER, A::TRANSFER_READ | A::SHADER_READ),
                    (S::COMPUTE_SHADER, A::SHADER_WRITE),
                )?;
                decoder.filled = 0;
            }
            let to = decoder.filled;
            decoder.filled += bytes;
            // The set has a part of the buffer that every card allows, and the program counts from its start.
            let base = if recorder.uploaded(blocks) == 0 { 0 } else { offset / MOST * MOST };
            let set = match decoder.set {
                Some((set, buffer, from, of)) if (buffer, from, of) == (blocks, base, number) => {
                    set
                }
                _ => {
                    // Another buffer is no larger than the card allows.
                    let range = match recorder.uploaded(blocks) {
                        0 => vk::WHOLE_SIZE,
                        size => (size - base).min(gpu.limits.max_storage_buffer_range.into()),
                    };
                    let from = vk::DescriptorBufferInfo { buffer: blocks, offset: base, range };
                    let set = decoder.decode.set(recorder, from, all(pixels, MOST))?;
                    decoder.set = Some((set, blocks, base, number));
                    set
                }
            };
            let first = (to / 4) as u32;
            let words = [side[0], side[1], size[0], size[1], ((offset - base) / 16) as u32, first];
            let count = [0, 1].map(|axis| size[axis].div_ceil(side[axis]));
            decoder.decode.run(recorder, set, &words, count)?;
            done.push((to, size));
        }
        let written = (S::COMPUTE_SHADER, A::SHADER_WRITE);
        if !is_encoded {
            recorder.barrier(written, (S::COPY, A::TRANSFER_READ))?;
            return Ok((pixels, done.into_iter().map(|(to, _)| to).collect()));
        }
        recorder.barrier(written, (S::COMPUTE_SHADER, A::SHADER_READ))?;
        let set = match decoder.encoding {
            Some((set, of)) if of == number => set,
            _ => {
                let set =
                    decoder.encode.set(recorder, all(pixels, MOST), all(encoded, MOST / 4))?;
                decoder.encoding = Some((set, number));
                set
            }
        };
        for &(to, size) in &done {
            let words = [size[0], size[1], (to / 4) as u32, (to / 4 / 8) as u32];
            decoder.encode.run(recorder, set, &words, size.map(|size| size.div_ceil(4)))?;
        }
        recorder.barrier(written, (S::COPY, A::TRANSFER_READ))?;
        Ok((encoded, done.into_iter().map(|(to, _)| to / 4).collect()))
    })();
    recorder.astc = decoder;
    result
}
