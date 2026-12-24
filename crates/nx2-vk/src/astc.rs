//! ASTC textures, for cards that cannot read them: a program on the card makes plain pixels of the blocks.

use ash::vk;

use crate::gpu::{Error, Gpu, Named};
use crate::memory::Purpose;
use crate::record::{Buffer, Garbage, Recorder};

const PROGRAM: &[u8] = include_bytes!("../shaders/astc.comp.spv");

/// Bytes of the buffer for pixels. A piece of a texture that is decoded at once has at most as many.
pub const MOST: u64 = 64 << 20;

/// The program, and the buffer that it writes. All of it is made when the first texture needs it.
#[derive(Default)]
pub struct Decoder {
    sets: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pixels: Option<Buffer>,
    /// How much of the buffer has pixels that commands may still copy.
    filled: u64,
    /// The last set, the buffer in it with where it starts, and the number of the commands that it is for.
    set: Option<(vk::DescriptorSet, vk::Buffer, u64, u64)>,
}

impl Decoder {
    fn make(&mut self, gpu: &Gpu) -> Result<(), Error> {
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
            PROGRAM.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect();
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

    /// Destroys everything but the buffer, which is given back. The card is done with it.
    pub fn close(&mut self, gpu: &Gpu) -> Option<Garbage> {
        // SAFETY: the caller has waited for the card. Null is allowed.
        unsafe {
            gpu.device.destroy_pipeline(self.pipeline, None);
            gpu.device.destroy_pipeline_layout(self.layout, None);
            gpu.device.destroy_descriptor_set_layout(self.sets, None);
        }
        std::mem::take(self).pixels.map(Garbage::Buffer)
    }
}

/// Records what makes pixels with 4 bytes out of blocks of `side` pixels. The blocks are in a buffer from `offset` on, row
/// after row, from [`Recorder::upload`], for an area of `size` pixels, which has at most [`MOST`] bytes. Gives where the pixels are for a copy that is
/// recorded before the next call of this.
pub fn decode(
    recorder: &mut Recorder,
    (blocks, offset): (vk::Buffer, u64),
    size: [u32; 2],
    side: [u32; 2],
) -> Result<(vk::Buffer, u64), Error> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let gpu = recorder.gpu.clone();
    let mut decoder = std::mem::take(&mut recorder.astc);
    let result = (|| {
        if decoder.pipeline == vk::Pipeline::null() {
            decoder.make(&gpu)?;
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;
        let pixels = match &decoder.pixels {
            Some(buffer) => buffer.handle,
            None => {
                let buffer = recorder.buffer(MOST, usage, Purpose::Card)?;
                decoder.pixels.insert(buffer).handle
            }
        };
        let bytes = u64::from(size[0]) * u64::from(size[1]) * 4;
        debug_assert!(bytes <= MOST);
        if decoder.filled + bytes > MOST {
            // Copies that read the old pixels come first, also those of earlier commands.
            recorder.barrier((S::COPY, A::TRANSFER_READ), (S::COMPUTE_SHADER, A::SHADER_WRITE))?;
            decoder.filled = 0;
        }
        let to = decoder.filled;
        decoder.filled += bytes.next_multiple_of(16);
        // The set has a part of the buffer that every card allows, and the program counts from its start.
        let base = offset / MOST * MOST;
        let number = recorder.number();
        let set = match decoder.set {
            Some((set, buffer, from, of)) if (buffer, from, of) == (blocks, base, number) => set,
            _ => {
                let set = recorder.set(decoder.sets)?;
                let there = recorder.uploaded(blocks) - base;
                let range = there.min(gpu.limits.max_storage_buffer_range.into());
                let from = [vk::DescriptorBufferInfo { buffer: blocks, offset: base, range }];
                let to = [vk::DescriptorBufferInfo { buffer: pixels, offset: 0, range: MOST }];
                let write = |at, info| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(at)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                };
                // SAFETY: the set is new, and both buffers live until the commands are done.
                unsafe {
                    gpu.device.update_descriptor_sets(&[write(0, &from), write(1, &to)], &[]);
                }
                decoder.set = Some((set, blocks, base, number));
                set
            }
        };
        let words =
            [side[0], side[1], size[0], size[1], ((offset - base) / 16) as u32, (to / 4) as u32];
        let constants: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
        let groups = [0, 1].map(|axis| size[axis].div_ceil(side[axis]).div_ceil(8));
        let commands = recorder.commands()?;
        let compute = vk::PipelineBindPoint::COMPUTE;
        // SAFETY: no rendering is open, the set and the constants are those of the layout, and what is in the set lives until
        // the commands are done. The program stays inside of `size`, for which both buffers have room.
        unsafe {
            gpu.device.cmd_bind_pipeline(commands, compute, decoder.pipeline);
            gpu.device.cmd_bind_descriptor_sets(commands, compute, decoder.layout, 0, &[set], &[]);
            gpu.device.cmd_push_constants(
                commands,
                decoder.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &constants,
            );
            gpu.device.cmd_dispatch(commands, groups[0], groups[1], 1);
        }
        recorder.barrier((S::COMPUTE_SHADER, A::SHADER_WRITE), (S::COPY, A::TRANSFER_READ))?;
        Ok((pixels, to))
    })();
    recorder.astc = decoder;
    result
}
