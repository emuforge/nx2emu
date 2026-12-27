//! Draws what the reference synthetic trace of draws draws, with our translations of its two programs, and compares each
//! picture with the upstream reference's own.
//!
//! The reference authors wrote both programs for that sample, so what is expected here does not come from us. They are read from
//! the trace and are not in this repository. `NX2_SYNTHETIC_TRACE` names a folder with `draws.lxtrace`
//! (from a sample-draw GPU trace), and `out-draws-dev0` and `out-draws-dev1` with reference replays of it, on a graphics
//! card and on llvmpipe. Without it the test does nothing and says so.
//!
//! `NX2_SHADER_KEEP` gets our pictures, as three bytes for each pixel.
//!
//! Of the console's registers this knows those that the sample sets, and stops at any other.

use super::{Buffer, Drawn, Gpu, set, validate};
use ash::vk;
use nx2_shader::{Resource, Stage, TexelKind, Translation, translate};
use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::Path;

/// Where the sample has its memory for the graphics processor, and its length.
const GPU_BASE: u64 = 0x2_0000_0000;
const PHYSICAL_BASE: u64 = 0x4000_0000;
const LENGTH: usize = 16 << 20;
/// The picture that is drawn into, in the same memory.
const TARGET: u64 = 0x20_0000;

/// Kinds of records.
const BLOB: u32 = 9;
const MEMORY: u32 = 10;
const SUBMIT: u32 = 12;
const PRESENT: u32 = 13;

/// Registers, by their number in words.
const TARGETS: std::ops::Range<usize> = 0x200..0x209;
const VIEWPORT: usize = 0x280;
const DEPTH_RANGE: std::ops::Range<usize> = 0x300..0x304;
const FIRST_VERTEX: usize = 0x35d;
const CLEAR_COLOR: usize = 0x360;
const SCISSOR: usize = 0x380;
const SURFACE: std::ops::Range<usize> = 0x3fd..0x3ff;
const CLEAR_CONTROL: usize = 0x43e;
const ATTRIBUTE: usize = 0x458;
const TARGET_CONTROL: usize = 0x487;
const DEPTH_TEST: usize = 0x4b3;
const BLEND_SOURCE: usize = 0x4d1;
const BLEND_TARGET: usize = 0x4d2;
const BLEND: usize = 0x4d8;
const BEGIN: usize = 0x586;
const END: usize = 0x585;
const INDICES: usize = 0x5f2;
const VIEWPORT_ENABLE: usize = 0x64b;
const CLEAR: usize = 0x674;
const COLOR_MASK: usize = 0x680;
const VERTICES: usize = 0x700;
const PIPELINES: usize = 0x800;
const CONSTANTS: usize = 0x8e0;
const BINDS: usize = 0x900;

/// What is drawn, in the order of the trace.
enum Step {
    Clear { color: [f32; 4], area: vk::Rect2D },
    Draw(Box<Draw>),
}

struct Draw {
    /// What the constant buffer holds at this draw.
    constants: Vec<u32>,
    /// Places of the corners, taken through the indices.
    corners: Vec<u32>,
    viewport: vk::Viewport,
    scissor: vk::Rect2D,
    blend: bool,
    mask: u32,
}

/// The sample's memory and registers.
struct Machine {
    memory: Vec<u8>,
    registers: Vec<u32>,
    steps: Vec<Step>,
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let (words, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty(), "a part of a word");
    words.iter().map(|&word| u32::from_le_bytes(word)).collect()
}

fn long(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

impl Machine {
    fn long(&self, register: usize) -> usize {
        let whole =
            u64::from(self.registers[register]) << 32 | u64::from(self.registers[register + 1]);
        (whole - GPU_BASE) as usize
    }

    fn float(&self, register: usize) -> f32 {
        f32::from_bits(self.registers[register])
    }

    fn whole(&self) -> vk::Rect2D {
        let extent = vk::Extent2D {
            width: self.registers[TARGETS.start + 2],
            height: self.registers[TARGETS.start + 3],
        };
        vk::Rect2D { extent, ..Default::default() }
    }

    fn scissor(&self) -> vk::Rect2D {
        let [x, y] = [1, 2].map(|at| self.registers[SCISSOR + at]);
        let offset = vk::Offset2D { x: (x & 0xffff) as i32, y: (y & 0xffff) as i32 };
        let width = (x >> 16) - (x & 0xffff);
        vk::Rect2D { offset, extent: vk::Extent2D { width, height: (y >> 16) - (y & 0xffff) } }
    }

    fn set(&mut self, register: usize, value: u32) {
        self.registers[register] = value;
        match register {
            CLEAR => {
                let is_part =
                    self.registers[CLEAR_CONTROL] & 0x100 != 0 && self.registers[SCISSOR] != 0;
                let area = if is_part { self.scissor() } else { self.whole() };
                let color = [0, 1, 2, 3].map(|part| self.float(CLEAR_COLOR + part));
                assert_eq!(value, 0x3c, "all of the first target");
                self.steps.push(Step::Clear { color, area });
            }
            // The data, which goes to the place that the register before it says and moves that on.
            _ if (CONSTANTS + 4..CONSTANTS + 20).contains(&register) => {
                let at = self.long(CONSTANTS + 1) + self.registers[CONSTANTS + 3] as usize;
                self.memory[at..at + 4].copy_from_slice(&value.to_le_bytes());
                self.registers[CONSTANTS + 3] += 4;
            }
            // How many vertices or indices, which says that these are the ones to draw.
            _ if register == FIRST_VERTEX + 1 => self.registers[INDICES + 6] = 0,
            _ if register == INDICES + 6 => self.registers[FIRST_VERTEX + 1] = 0,
            BEGIN => assert_eq!(value, 4, "triangles"),
            END => self.draw(),
            FIRST_VERTEX | ATTRIBUTE | TARGET_CONTROL | DEPTH_TEST | CLEAR_CONTROL => {}
            BLEND_SOURCE | BLEND_TARGET | BLEND | VIEWPORT_ENABLE | COLOR_MASK => {}
            _ if TARGETS.contains(&register)
                || SURFACE.contains(&register)
                || DEPTH_RANGE.contains(&register)
                || (VIEWPORT..VIEWPORT + 6).contains(&register)
                || (CLEAR_COLOR..CLEAR_COLOR + 4).contains(&register)
                || (SCISSOR..SCISSOR + 3).contains(&register)
                || (INDICES..INDICES + 6).contains(&register)
                || (VERTICES..VERTICES + 3).contains(&register)
                || (PIPELINES..PIPELINES + 0x60).contains(&register)
                || (CONSTANTS..CONSTANTS + 4).contains(&register)
                || (BINDS..BINDS + 40).contains(&register)
                || (0x180..0x182).contains(&register) => {}
            _ => panic!("register {register:#x} is not one that the sample sets"),
        }
    }

    fn draw(&mut self) {
        let (count, indices) = (self.registers[INDICES + 6] as usize, self.long(INDICES));
        let is_indexed = count != 0;
        let (first, count) = if is_indexed {
            assert_eq!(self.registers[INDICES + 4], 1, "indices of 16 bits");
            (self.registers[INDICES + 5] as usize, count)
        } else {
            (self.registers[FIRST_VERTEX] as usize, self.registers[FIRST_VERTEX + 1] as usize)
        };
        let (stride, vertices) =
            (self.registers[VERTICES] as usize & 0xfff, self.long(VERTICES + 1));
        let mut corners = Vec::new();
        for at in first..first + count {
            let at = if is_indexed {
                let place = indices + at * 2;
                usize::from(u16::from_le_bytes([self.memory[place], self.memory[place + 1]]))
            } else {
                at
            };
            let place = vertices + at * stride;
            corners.extend(words(&self.memory[place..place + 8]));
        }
        let constants = self.long(CONSTANTS + 1);
        let size = self.registers[CONSTANTS] as usize;
        let [scale_x, scale_y, _, x, y] = [0, 1, 2, 3, 4].map(|at| self.float(VIEWPORT + at));
        let viewport = vk::Viewport {
            x: x - scale_x,
            y: y - scale_y,
            width: 2.0 * scale_x,
            height: 2.0 * scale_y,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        self.steps.push(Step::Draw(Box::new(Draw {
            constants: words(&self.memory[constants..constants + size]),
            corners,
            viewport,
            scissor: if self.registers[SCISSOR] != 0 { self.scissor() } else { self.whole() },
            blend: self.registers[BLEND] != 0,
            mask: self.registers[COLOR_MASK],
        })));
    }

    /// A program: its header, and what stands behind it.
    fn program(&self, stage: Stage) -> Drawn {
        let index = if stage == Stage::Fragment { 5 } else { 1 };
        let pipeline = PIPELINES + index * 0x10;
        assert_eq!(self.registers[pipeline], 1 | (index as u32) << 4, "a program that is on");
        let at = self.long(pipeline + 5);
        let header = words(&self.memory[at..at + 128]);
        let code = self.memory[at + 128..at + 0x1000].as_chunks::<16>().0;
        Drawn {
            code: code.iter().map(|&bytes| u128::from_le_bytes(bytes)).collect(),
            header: header.try_into().unwrap(),
            bank: vec![0; 64],
            second: TexelKind::Float,
            mesh: [0; 3],
            of_primitives: None,
            state: super::State::default(),
        }
    }
}

/// Runs the trace. Gives what is drawn before each present, and `None` for presents of another picture.
fn read(path: &Path) -> (Machine, Vec<Option<Vec<Step>>>) {
    let file = std::fs::read(path).expect("the trace");
    assert_eq!(&file[..8], b"LXGTRACE");
    let mut stream = ruzstd::decoding::StreamingDecoder::new(&file[64..]).expect("a stream");
    let mut data = Vec::new();
    stream.read_to_end(&mut data).expect("the records");
    let mut registers = vec![0; 0x2000];
    registers[COLOR_MASK] = 0x1111;
    let mut machine = Machine { memory: vec![0; LENGTH], registers, steps: Vec::new() };
    let mut blobs = BTreeMap::new();
    let mut presents = Vec::new();
    let mut rest = &data[..];
    while !rest.is_empty() {
        let kind = words(&rest[..4])[0];
        let (record, behind) = rest[16..].split_at(long(rest, 8) as usize);
        rest = behind;
        match kind {
            BLOB => _ = blobs.insert(record[..16].to_vec(), &record[16..]),
            MEMORY => {
                let at = (long(record, 0) - PHYSICAL_BASE) as usize;
                let size = long(record, 8) as usize;
                machine.memory[at..at + size].copy_from_slice(&blobs[&record[16..32]][..size]);
            }
            SUBMIT => {
                for entry in 0..words(&record[4..8])[0] as usize {
                    let entry = long(record, 32 + entry * 8);
                    let at = ((entry & 0xff_ffff_ffff) - GPU_BASE) as usize;
                    let size = (entry >> 42 & 0x1f_ffff) as usize * 4;
                    let list = words(&machine.memory[at..at + size]);
                    let mut list = list.iter().copied();
                    while let Some(head) = list.next() {
                        assert_eq!(head >> 29, 1, "registers in a row");
                        for more in 0..(head >> 16 & 0x1fff) as usize {
                            machine.set((head & 0x1fff) as usize + more, list.next().unwrap());
                        }
                    }
                }
            }
            PRESENT => {
                let steps = std::mem::take(&mut machine.steps);
                let is_target = long(record, 16) - PHYSICAL_BASE == TARGET;
                presents.push(is_target.then_some(steps));
            }
            _ => {}
        }
    }
    (machine, presents)
}

impl Gpu {
    /// Draws all frames into one picture, and gives its bytes after each.
    fn draw_steps(
        &self,
        shaders: [&Translation; 2],
        extent: vk::Extent2D,
        frames: &[Vec<Step>],
    ) -> Vec<Vec<u8>> {
        const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
        /// Between the constants of two draws. No device wants more than 256 bytes.
        const STEP: usize = 256;
        let device = &self.device;
        let draws = || {
            frames.iter().flatten().filter_map(|step| match step {
                Step::Draw(draw) => Some(draw),
                Step::Clear { .. } => None,
            })
        };
        let mut constants = Vec::new();
        let mut corners = Vec::new();
        for draw in draws() {
            constants.extend(&draw.constants);
            constants.resize(constants.len().next_multiple_of(STEP / 4), 0);
            corners.extend(&draw.corners);
        }
        let constants = self.buffer(&constants, vk::BufferUsageFlags::UNIFORM_BUFFER);
        let corners = self.buffer(&corners, vk::BufferUsageFlags::VERTEX_BUFFER);
        let size = (extent.width * extent.height) as usize;
        let results: Vec<Buffer> = frames
            .iter()
            .map(|_| self.buffer(&vec![0; size], vk::BufferUsageFlags::TRANSFER_DST))
            .collect();
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            level_count: 1,
            layer_count: 1,
            ..Default::default()
        };
        // SAFETY: every object is of this device, lives until the commands have ended, and is destroyed once. Both modules
        // have passed spirv-val. The copies stay in the mapped ranges.
        unsafe {
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(FORMAT)
                .extent(extent.into())
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
            let image = device.create_image(&info, None).expect("an image");
            let needs = device.get_image_memory_requirements(image);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(needs.memory_type_bits.trailing_zeros());
            let memory = device.allocate_memory(&info, None).expect("memory");
            device.bind_image_memory(image, memory, 0).expect("memory for the image");
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(FORMAT)
                .subresource_range(range);
            let view = device.create_image_view(&info, None).expect("a view");

            let modules = shaders.map(|shader| {
                let info = vk::ShaderModuleCreateInfo::default().code(&shader.spirv);
                device.create_shader_module(&info, None).expect("a module")
            });
            let flags = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT];
            let stages = [0, 1].map(|at| {
                let info = vk::PipelineShaderStageCreateInfo::default();
                info.stage(flags[at]).module(modules[at]).name(c"main")
            });
            let layouts = flags.map(|flags| {
                let bindings = [vk::DescriptorSetLayoutBinding::default()
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .descriptor_count(1)
                    .stage_flags(flags)];
                let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
                device.create_descriptor_set_layout(&info, None).expect("a layout")
            });
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            let layout = device.create_pipeline_layout(&info, None).expect("a pipeline layout");
            let binding = [vk::VertexInputBindingDescription::default().stride(8)];
            let attribute =
                [vk::VertexInputAttributeDescription::default().format(vk::Format::R32G32_SFLOAT)];
            let input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&binding)
                .vertex_attribute_descriptions(&attribute);
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport =
                vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
            let mut pipelines = BTreeMap::new();
            for draw in draws() {
                pipelines.entry((draw.blend, draw.mask)).or_insert_with(|| {
                    // A bit in each half byte, for red, green, blue and alpha.
                    let mask = (0..4).map(|part| (draw.mask >> (4 * part) & 1) << part).sum();
                    let blend = [vk::PipelineColorBlendAttachmentState::default()
                        .blend_enable(draw.blend)
                        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                        .src_alpha_blend_factor(vk::BlendFactor::SRC_ALPHA)
                        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                        .color_write_mask(vk::ColorComponentFlags::from_raw(mask))];
                    let blend =
                        vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
                    let mut formats = vk::PipelineRenderingCreateInfo::default()
                        .color_attachment_formats(&[FORMAT]);
                    let info = [vk::GraphicsPipelineCreateInfo::default()
                        .stages(&stages)
                        .vertex_input_state(&input)
                        .input_assembly_state(&assembly)
                        .viewport_state(&viewport)
                        .rasterization_state(&raster)
                        .multisample_state(&samples)
                        .color_blend_state(&blend)
                        .dynamic_state(&dynamic)
                        .layout(layout)
                        .push_next(&mut formats)];
                    let none = vk::PipelineCache::null();
                    device.create_graphics_pipelines(none, &info, None).expect("a pipeline")[0]
                });
            }
            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
                descriptor_count: 2,
            }];
            let info = vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&sizes);
            let pool = device.create_descriptor_pool(&info, None).expect("descriptors");
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            let sets = device.allocate_descriptor_sets(&info).expect("the sets");
            for &set in &sets {
                let part = [vk::DescriptorBufferInfo {
                    buffer: constants.buffer,
                    offset: 0,
                    range: STEP as u64,
                }];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .buffer_info(&part);
                device.update_descriptor_sets(&[write], &[]);
            }

            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .command_buffer_count(1);
            let commands = device.allocate_command_buffers(&info).expect("commands");
            let list = commands[0];
            let begin = vk::CommandBufferBeginInfo::default();
            device.begin_command_buffer(list, &begin).expect("commands start");
            let general = vk::ImageLayout::GENERAL;
            // Everything before is done and seen by everything after.
            let barrier = |old_layout| {
                let access = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
                let barrier = [vk::ImageMemoryBarrier::default()
                    .src_access_mask(access)
                    .dst_access_mask(access)
                    .old_layout(old_layout)
                    .new_layout(general)
                    .image(image)
                    .subresource_range(range)];
                let all = vk::PipelineStageFlags::ALL_COMMANDS;
                let none = vk::DependencyFlags::empty();
                device.cmd_pipeline_barrier(list, all, all, none, &[], &[], &barrier);
            };
            barrier(vk::ImageLayout::UNDEFINED);
            let area = vk::Rect2D { extent, ..Default::default() };
            let graphics = vk::PipelineBindPoint::GRAPHICS;
            let (mut number, mut corner) = (0, 0);
            for (frame, result) in frames.iter().zip(&results) {
                let color = [vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(general)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                let info = vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .color_attachments(&color);
                device.cmd_begin_rendering(list, &info);
                device.cmd_bind_vertex_buffers(list, 0, &[corners.buffer], &[0]);
                for step in frame {
                    match step {
                        Step::Clear { color, area } => {
                            let clear = vk::ClearAttachment {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                color_attachment: 0,
                                clear_value: vk::ClearValue {
                                    color: vk::ClearColorValue { float32: *color },
                                },
                            };
                            let area =
                                vk::ClearRect { rect: *area, base_array_layer: 0, layer_count: 1 };
                            device.cmd_clear_attachments(list, &[clear], &[area]);
                        }
                        Step::Draw(draw) => {
                            let pipeline = pipelines[&(draw.blend, draw.mask)];
                            device.cmd_bind_pipeline(list, graphics, pipeline);
                            device.cmd_set_viewport(list, 0, &[draw.viewport]);
                            device.cmd_set_scissor(list, 0, &[draw.scissor]);
                            let place = [number * STEP as u32; 2];
                            device
                                .cmd_bind_descriptor_sets(list, graphics, layout, 0, &sets, &place);
                            let count = draw.corners.len() as u32 / 2;
                            device.cmd_draw(list, count, 1, corner, 0);
                            number += 1;
                            corner += count;
                        }
                    }
                }
                device.cmd_end_rendering(list);
                barrier(general);
                let layers = vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    layer_count: 1,
                    ..Default::default()
                };
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(layers)
                    .image_extent(extent.into())];
                device.cmd_copy_image_to_buffer(list, image, general, result.buffer, &copy);
                barrier(general);
            }
            device.end_command_buffer(list).expect("commands end");
            let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
            self.submit(&submit, "recorded trace of draws");

            let pictures = results
                .iter()
                .map(|result| {
                    let mut bytes = vec![0_u8; size * 4];
                    let flags = vk::MemoryMapFlags::empty();
                    let from = device.map_memory(result.memory, 0, result.size, flags);
                    let from = from.expect("mapped memory").cast::<u8>();
                    from.copy_to_nonoverlapping(bytes.as_mut_ptr(), bytes.len());
                    device.unmap_memory(result.memory);
                    bytes
                })
                .collect();
            device.free_command_buffers(self.pool, &commands);
            device.destroy_descriptor_pool(pool, None);
            for pipeline in pipelines.into_values() {
                device.destroy_pipeline(pipeline, None);
            }
            device.destroy_pipeline_layout(layout, None);
            for layout in layouts {
                device.destroy_descriptor_set_layout(layout, None);
            }
            for module in modules {
                device.destroy_shader_module(module, None);
            }
            device.destroy_image_view(view, None);
            device.destroy_image(image, None);
            device.free_memory(memory, None);
            for buffer in results.iter().chain([&constants, &corners]) {
                device.destroy_buffer(buffer.buffer, None);
                device.free_memory(buffer.memory, None);
            }
            pictures
        }
    }
}

/// The colours of a picture in a file, without alpha, which a presented picture does not have.
fn picture(path: &Path) -> Vec<[u8; 3]> {
    let file = std::fs::File::open(path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
    let mut reader = png::Decoder::new(std::io::BufReader::new(file)).read_info().expect("a PNG");
    let mut bytes = vec![0; reader.output_buffer_size().expect("a size")];
    let info = reader.next_frame(&mut bytes).expect("a picture");
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    let parts = info.color_type.samples();
    bytes.chunks_exact(parts).map(|pixel| [pixel[0], pixel[1], pixel[2]]).collect()
}

/// Compares with a picture that went through the reference filters, FXAA and then ScaleForce, which a replay cannot turn off. They
/// leave a pixel alone when all around it are like it, and otherwise mix it with those, or with black behind the picture's border.
/// So the first kind has to be the same, up to `rounding`. The second lies between what is around it, but for a few that the
/// second filter makes sharper. Gives how many are of the first kind, and how many of each are not as they should be.
fn compare(
    ours: &[[u8; 3]],
    theirs: &[[u8; 3]],
    width: usize,
    rounding: u8,
) -> (usize, [usize; 2]) {
    let mut flat = 0;
    let mut wrong = [0; 2];
    for (at, their) in theirs.iter().enumerate() {
        let (x, y) = (at % width, at / width);
        let (mut low, mut high) = ([255; 3], [0; 3]);
        // Two pixels to each side, one for each filter. The numbers are 2 more than the places.
        for (row, column) in (y..y + 5).flat_map(|row| (x..x + 5).map(move |column| (row, column)))
        {
            let is_inside = (2..width + 2).contains(&column) && row >= 2;
            let place = is_inside.then(|| (row - 2) * width + column - 2);
            let pixel = place.and_then(|place| ours.get(place)).copied().unwrap_or_default();
            for part in 0..3 {
                low[part] = low[part].min(pixel[part]);
                high[part] = high[part].max(pixel[part]);
            }
        }
        let is_flat = low == high;
        flat += usize::from(is_flat);
        let more = if is_flat { rounding } else { 1 };
        let is_wrong = (0..3).any(|part| {
            let least = low[part].saturating_sub(more);
            !(least..=high[part].saturating_add(more)).contains(&their[part])
        });
        wrong[usize::from(!is_flat)] += usize::from(is_wrong);
    }
    (flat, wrong)
}

#[test]
fn the_draws_of_synthetic_sample() {
    let Some(folder) = std::env::var_os("NX2_SYNTHETIC_TRACE") else {
        eprintln!(
            "SKIPPED: NX2_SYNTHETIC_TRACE does not name a folder with the upstream reference's draws.lxtrace"
        );
        return;
    };
    let folder = Path::new(&folder);
    let gpu = Gpu::new().expect("a Vulkan device");
    let (machine, presents) = read(&folder.join("draws.lxtrace"));
    let shaders = [Stage::Vertex, Stage::Fragment].map(|stage| {
        let mut program = machine.program(stage);
        let translation = translate(stage, set(stage), &mut program, &gpu.host);
        let translation = translation.unwrap_or_else(|why| panic!("{stage:?}: {why}"));
        validate(&translation.spirv);
        assert!(matches!(translation.resources[..], [Resource::ConstantBuffer { bank: 3, .. }]));
        translation
    });
    let (numbers, frames): (Vec<usize>, Vec<Vec<Step>>) = (0..)
        .zip(presents)
        .filter_map(|(number, steps)| steps.map(|steps| (number, steps)))
        .unzip();
    assert_eq!(numbers.len(), 4, "pictures that are drawn");
    let extent = machine.whole().extent;
    let pictures = gpu.draw_steps([&shaders[0], &shaders[1]], extent, &frames);
    let of = folder.join(if gpu.is_llvmpipe { "out-draws-dev1" } else { "out-draws-dev0" });
    let mut wrong = 0;
    for ((number, steps), ours) in numbers.iter().zip(&frames).zip(&pictures) {
        let theirs = picture(&of.join(format!("frame-{number:04}.png")));
        let ours: Vec<[u8; 3]> =
            ours.as_chunks::<4>().0.iter().map(|&[r, g, b, _]| [r, g, b]).collect();
        assert_eq!(ours.len(), theirs.len());
        // On an Arc A750 the reference's own colours are off by one also where a colour needs no rounding.
        let rounding = u8::from(!gpu.is_llvmpipe);
        let (flat, [bad, sharp]) = compare(&ours, &theirs, extent.width as usize, rounding);
        let edges = ours.len() - flat;
        eprintln!(
            "{}: frame {number}, {} steps: {bad} of {flat} flat pixels are wrong, {sharp} of {edges} at edges are out of range",
            gpu.name,
            steps.len(),
        );
        if let Some(keep) = std::env::var_os("NX2_SHADER_KEEP") {
            let bytes: Vec<u8> = ours.iter().flatten().copied().collect();
            std::fs::write(Path::new(&keep).join(format!("draws-{number}.rgb")), bytes).unwrap();
        }
        assert!(flat > ours.len() / 3, "few pixels are flat");
        assert!(sharp < edges / 50, "many pixels at edges are out of range");
        wrong += bad;
    }
    assert_eq!(wrong, 0, "wrong pixels");
}
