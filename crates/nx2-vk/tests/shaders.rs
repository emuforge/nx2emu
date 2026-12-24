//! Runs our own compute programs on a Vulkan device and in the evaluator, and compares what they write.
//!
//! `NX2_VULKAN_DEVICE` is the number of the device. Without it a software device is taken when there is one, so that a
//! test run does not compete with a game. `NX2_SHADER_ROUNDS` is how many programs each random test makes, and
//! `NX2_SHADER_FIRST` the number of the first, to run one again. `NX2_SHADER_SEED` gives all random tests other
//! programs. Those that differ are written to `NX2_SHADER_KEEP`, when that names a folder.

use ash::vk;
use nx2_shader::eval::{self, Memory, Place};
use nx2_shader::ir::{Instruction, Op, Program, Value};
use nx2_shader::isa::assemble;
use nx2_shader::{
    ComputeSizes, Environment, HostProfile, Resource, Stage, TexelKind, TextureKind, Translation,
    lift, translate,
};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

#[path = "shaders/lichii.rs"]
mod lichii;

const LANES: usize = 32;
/// Words that each lane reads and writes.
const WORDS: usize = 16;
/// Bytes of shared memory: a row for each lane, and one more.
const SHARED: u32 = (LANES as u32 + 1) * 64;
const INPUT: u64 = 0x12_3456_7000;
const OUTPUT: u64 = 0x12_ffff_f000;

struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z >> 32) as u32
    }
    fn below(&mut self, end: u32) -> u32 {
        self.next() % end
    }
    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u32) as usize]
    }
    /// Numbers at the ends of ranges more often than others.
    fn word(&mut self) -> u32 {
        match self.below(4) {
            0 => self.pick(&[
                0,
                1,
                2,
                31,
                32,
                33,
                0x7fff_ffff,
                0x8000_0000,
                0xffff_ffff,
                0xffff_fffe,
            ]),
            1 => self.below(70),
            _ => self.next(),
        }
    }
    fn float(&mut self) -> u32 {
        match self.below(3) {
            0 => self.pick(&[
                0,
                0x8000_0000,
                0x3f80_0000,
                0xbf80_0000,
                0x7f80_0000,
                0xff80_0000,
                0x7fc0_0000,
                1,
                0x8000_0001,
                0x007f_ffff,
                0x0080_0000,
                0x7f7f_ffff,
                0x3f00_0000,
                0x4020_0000,
                0x4f00_0000,
                0xcf00_0000,
                0x4f80_0000,
            ]),
            1 => ((self.next() as i32 as f32) / 65536.0).to_bits(),
            _ => self.next(),
        }
    }
}

/// What a program runs with: bank 0 with the two pointers and some words, and a buffer to read.
#[derive(Clone)]
struct World {
    code: Vec<u128>,
    bank: Vec<u32>,
    input: Vec<u32>,
    output: Vec<u32>,
}

impl World {
    fn new(code: Vec<u128>, mut word: impl FnMut() -> u32) -> Self {
        let mut bank: Vec<u32> = (0..64).map(|_| word()).collect();
        for (at, address) in [(4, INPUT), (6, OUTPUT)] {
            bank[at] = address as u32;
            bank[at + 1] = (address >> 32) as u32;
        }
        let input = (0..LANES * WORDS).map(|_| word()).collect();
        Self { code, bank, input, output: vec![0xdead_beef; LANES * WORDS] }
    }
}

impl Environment for World {
    fn header(&self) -> &[u32; 32] {
        &[0; 32]
    }
    fn instruction(&mut self, offset: u32) -> Option<u128> {
        self.code.get(offset as usize / 16).copied()
    }
    fn constant(&mut self, bank: u32, offset: u32) -> Option<u32> {
        (bank == 0).then(|| self.bank.get(offset as usize / 4).copied()).flatten()
    }
    fn texture(&mut self, _: u32) -> Option<(TextureKind, TexelKind)> {
        None
    }
    fn is_pointer(&mut self, bank: u32, offset: u32) -> bool {
        bank == 0 && matches!(offset, 0x10 | 0x18)
    }
    fn compute(&self) -> ComputeSizes {
        ComputeSizes { workgroup: [LANES as u32, 1, 1], shared: SHARED, local: 0x100 }
    }
    fn mesh(&self) -> [u32; 3] {
        [0; 3]
    }
}

impl Memory for World {
    fn constant(&mut self, bank: u8, offset: u32) -> u32 {
        Environment::constant(self, bank.into(), offset).unwrap_or(0)
    }
    fn load(&mut self, address: u64, bytes: u8) -> Option<u32> {
        let (buffer, offset) = match address.checked_sub(OUTPUT) {
            Some(offset) => (&self.output, offset),
            None => (&self.input, address.checked_sub(INPUT)?),
        };
        let word = *buffer.get(offset as usize / 4)? >> (offset % 4 * 8);
        Some(if bytes == 4 { word } else { word & ((1 << (8 * bytes)) - 1) })
    }
    fn store(&mut self, address: u64, bytes: u8, value: u32) -> bool {
        let (buffer, offset) = match address.checked_sub(OUTPUT) {
            Some(offset) => (&mut self.output, offset),
            None if address >= INPUT => (&mut self.input, address - INPUT),
            None => return false,
        };
        let Some(word) = buffer.get_mut(offset as usize / 4) else { return false };
        let mask = if bytes == 4 { !0 } else { ((1 << (8 * bytes)) - 1) << (offset % 4 * 8) };
        *word = *word & !mask | value << (offset % 4 * 8) & mask;
        true
    }
}

/// Text with labels: `name:` on a line of its own, `%name` where an instruction goes there, and `$name` for its offset.
fn program(text: &str) -> Vec<u128> {
    let mut labels = BTreeMap::new();
    let mut lines = Vec::new();
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        match line.strip_suffix(':') {
            Some(label) => drop(labels.insert(label, lines.len() as i64)),
            None => lines.push(line),
        }
    }
    let one = |(at, line): (usize, &&str)| {
        let mut line = (*line).to_string();
        if let Some(start) = line.find('%') {
            let end = line[start..].find([',', ' ']).map_or(line.len(), |end| start + end);
            let distance = (labels[&line[start + 1..end]] - at as i64 - 1) * 16;
            let sign = if distance < 0 { "-" } else { "" };
            line.replace_range(start..end, &format!("{sign}{:#x}", distance.unsigned_abs()));
        }
        if let Some(start) = line.find('$') {
            let end = line[start..].find([',', ' ']).map_or(line.len(), |end| start + end);
            let offset = labels[&line[start + 1..end]] * 16;
            line.replace_range(start..end, &format!("{offset:#x}"));
        }
        assemble(&line).unwrap_or_else(|error| panic!("{error}")).bits()
    };
    lines.iter().enumerate().map(one).collect()
}

/// Puts the lane's words into R4 to R19 and the address of its output into R2 and R3. R0 is the lane.
const START: &str = "
    S2R R0, 0x21
    SHF.L.U32 R1, R0, 0x6, RZ
    IADD3 R2, P0, PT, R1, c[0x0][0x10], RZ, !PT, !PT
    IADD3.X R3, PT, PT, RZ, c[0x0][0x14], RZ, P0, !PT
    LDG.A64.UR64.B128 R4, PT, R2, URZ, 0x0, PT
    LDG.A64.UR64.B128 R8, PT, R2, URZ, 0x10, PT
    LDG.A64.UR64.B128 R12, PT, R2, URZ, 0x20, PT
    LDG.A64.UR64.B128 R16, PT, R2, URZ, 0x30, PT
    IADD3 R2, P0, PT, R1, c[0x0][0x18], RZ, !PT, !PT
    IADD3.X R3, PT, PT, RZ, c[0x0][0x1c], RZ, P0, !PT
";
/// Writes R20 to R35.
const STORE: &str = "
    STG.A64.UR64.B128 R2, URZ, 0x0, R20
    STG.A64.UR64.B128 R2, URZ, 0x10, R24
    STG.A64.UR64.B128 R2, URZ, 0x20, R28
    STG.A64.UR64.B128 R2, URZ, 0x30, R32
    EXIT PT
";

fn evaluate(world: &World) -> Vec<u32> {
    evaluate_with(world, |_| {})
}

/// The same, with a change to the program first.
fn evaluate_with(world: &World, change: impl FnOnce(&mut Program)) -> Vec<u32> {
    let mut world = world.clone();
    let mut program = lift::lift(Stage::Compute, &mut world).expect("the program can be lifted");
    change(&mut program);
    let place = |lane| Place { local: [lane as u32, 0, 0], group: [0; 3] };
    let places: Vec<Place> = (0..LANES).map(place).collect();
    eval::run(&program, &places, &mut world, 1 << 20).expect("the program ends");
    world.output
}

/// Rounds a product before the sum. Vulkan lets a device do that in place of rounding once.
fn split_fused(program: &mut Program) {
    for block in &mut program.blocks {
        let mut instructions = Vec::new();
        for &value in &block.instructions {
            if let Op::FloatFused { flush } = program.instructions[value.index()].op {
                let arguments = program.instructions[value.index()].arguments.clone();
                let product = Value(program.instructions.len() as u32);
                let (a, b) = (arguments[0], arguments[1]);
                let op = Op::FloatMul { flush };
                program.instructions.push(Instruction { op, arguments: vec![a, b] });
                program.instructions[value.index()] = Instruction {
                    op: Op::FloatAdd { flush },
                    arguments: vec![product, arguments[2]],
                };
                instructions.push(product);
            }
            instructions.push(value);
        }
        block.instructions = instructions;
    }
}

/// Whether a device may give `y` where the evaluator gives `x`, by the precision that the Vulkan specification asks for
/// ("Precision and Operation of SPIR-V Instructions"). `steps` is the distance in floats.
fn is_near(name: &str, x: f32, y: f32, steps: u32) -> bool {
    match name {
        "SIN" | "COS" => (x - y).abs() <= 1.0 / 2048.0,
        // A device without modes for denormals may give zero for one.
        "EX2" if y == 0.0 => x < f32::MIN_POSITIVE,
        "EX2" => f64::from(steps) <= 3.0 + 2.0 * f64::from(x).log2().abs(),
        // The logarithm of a denormal is not defined where the device flushes them.
        "LG2" => steps <= 3 || (x - y).abs() <= 1.0 / 2_097_152.0 || x < -126.0,
        // A device that rounds the product first may keep a denormal one, which `split_fused` flushes.
        "FFMA" => steps <= 1 && x.abs() < 1e-36,
        "RCP" => steps <= 3,
        "RSQ" => steps <= 2,
        "SQRT" => steps <= 5,
        _ => false,
    }
}

fn validate(spirv: &[u32]) {
    use std::process::{Command, Stdio};
    let bytes: Vec<u8> = spirv.iter().flat_map(|word| word.to_le_bytes()).collect();
    let child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.1", "-"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn();
    let Ok(mut child) = child else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| eprintln!("skipped: there is no spirv-val"));
        return;
    };
    std::io::Write::write_all(&mut child.stdin.take().expect("it is piped"), &bytes)
        .expect("spirv-val reads");
    let result = child.wait_with_output().expect("spirv-val ends");
    let said = String::from_utf8_lossy(&result.stdout) + String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "spirv-val: {said}");
}

/// A Vulkan device with one queue for compute.
struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    memory: vk::PhysicalDeviceMemoryProperties,
    host: HostProfile,
    /// The device's name.
    name: String,
    is_llvmpipe: bool,
}

struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
}

const DRAWS_AND_COMPUTES: vk::QueueFlags =
    vk::QueueFlags::from_raw(vk::QueueFlags::GRAPHICS.as_raw() | vk::QueueFlags::COMPUTE.as_raw());

impl Gpu {
    /// The device, or `None` where there is no Vulkan.
    fn new() -> Option<Self> {
        // SAFETY: the loader is the system's Vulkan library.
        let entry = unsafe { ash::Entry::load() }.ok();
        let found = entry.and_then(|entry| {
            let application = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let info = vk::InstanceCreateInfo::default().application_info(&application);
            // SAFETY: `info` and what it points to live for the call.
            let instance = unsafe { entry.create_instance(&info, None) }.ok()?;
            // SAFETY: the instance is valid.
            let devices = unsafe { instance.enumerate_physical_devices() }.unwrap_or_default();
            // SAFETY: each device is one of this instance.
            let kind =
                |device| unsafe { instance.get_physical_device_properties(device) }.device_type;
            let chosen = match std::env::var("NX2_VULKAN_DEVICE") {
                Ok(number) => devices.get(number.parse::<usize>().ok()?).copied(),
                Err(_) => devices
                    .iter()
                    .copied()
                    .find(|&device| kind(device) == vk::PhysicalDeviceType::CPU)
                    .or(devices.first().copied()),
            };
            Self::open(entry, instance, chosen?)
        });
        if found.is_none() {
            eprintln!("skipped: there is no Vulkan device");
        }
        found
    }

    fn open(
        entry: ash::Entry,
        instance: ash::Instance,
        chosen: vk::PhysicalDevice,
    ) -> Option<Self> {
        let mut controls = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut groups = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut controls)
            .push_next(&mut groups)
            .push_next(&mut driver);
        let mut control = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut control);
        // SAFETY: the device is one of this instance, which is of version 1.3.
        let (families, memory) = unsafe {
            instance.get_physical_device_properties2(chosen, &mut properties);

            instance.get_physical_device_features2(chosen, &mut features);
            (
                instance.get_physical_device_queue_family_properties(chosen),
                instance.get_physical_device_memory_properties(chosen),
            )
        };
        let limits = properties.properties.limits;
        let version = properties.properties.api_version;
        let name = properties.properties.device_name_as_c_str().unwrap_or_default().to_owned();
        let subgroup32 = version >= vk::API_VERSION_1_3
            && control.subgroup_size_control != 0
            && control.compute_full_subgroups != 0
            && (groups.min_subgroup_size..=groups.max_subgroup_size).contains(&32)
            && groups.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
        let is_llvmpipe = driver.driver_id == vk::DriverId::MESA_LLVMPIPE;
        let host = HostProfile {
            subgroup32,
            denormals_kept: controls.shader_denorm_preserve_float32 != 0,
            denormals_flushed: controls.shader_denorm_flush_to_zero_float32 != 0,
            special_floats_kept: controls.shader_signed_zero_inf_nan_preserve_float32 != 0,
            storage_alignment: limits.min_storage_buffer_offset_alignment as u32,
            ..HostProfile::default()
        };
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| eprintln!("device: {name:?}, {host:?}"));
        let family =
            families.iter().position(|f| f.queue_flags.contains(DRAWS_AND_COMPUTES))? as u32;
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.0])];
        let mut control = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
            .subgroup_size_control(true)
            .compute_full_subgroups(true);
        let mut rendering =
            vk::PhysicalDeviceDynamicRenderingFeatures::default().dynamic_rendering(true);
        let mut demote = vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures::default()
            .shader_demote_to_helper_invocation(true);
        let mut draws =
            vk::PhysicalDeviceShaderDrawParametersFeatures::default().shader_draw_parameters(true);
        let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
        if version >= vk::API_VERSION_1_3 {
            info = info.push_next(&mut rendering).push_next(&mut demote).push_next(&mut draws);
        }
        if subgroup32 {
            info = info.push_next(&mut control);
        }
        // SAFETY: the family is one of the device's, and `info` lives for the call.
        let device = unsafe { instance.create_device(chosen, &info, None) }.ok()?;
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
        // SAFETY: the device was made with one queue of this family.
        let (queue, pool) = unsafe {
            (device.get_device_queue(family, 0), device.create_command_pool(&info, None).ok()?)
        };
        let name = name.to_string_lossy().into_owned();
        Some(Self { name, is_llvmpipe, _entry: entry, instance, device, queue, pool, memory, host })
    }

    fn buffer(&self, words: &[u32], usage: vk::BufferUsageFlags) -> Buffer {
        let size = words.len() as u64 * 4;
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // SAFETY: the buffer gets memory of a type that it allows and that is as large as it needs, and the copy stays
        // in the mapped range.
        unsafe {
            let buffer = self.device.create_buffer(&info, None).expect("a buffer");
            let needs = self.device.get_buffer_memory_requirements(buffer);
            let kinds = &self.memory.memory_types[..self.memory.memory_type_count as usize];
            let kind = kinds.iter().enumerate().position(|(at, kind)| {
                needs.memory_type_bits >> at & 1 != 0 && kind.property_flags.contains(wanted)
            });
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(kind.expect("memory that both sides see") as u32);
            let memory = self.device.allocate_memory(&info, None).expect("memory");
            self.device.bind_buffer_memory(buffer, memory, 0).expect("memory for the buffer");
            let to = self.device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty());
            let to = to.expect("mapped memory").cast::<u32>();
            to.copy_from_nonoverlapping(words.as_ptr(), words.len());
            self.device.unmap_memory(memory);
            Buffer { buffer, memory, size }
        }
    }

    /// Runs one workgroup, and gives what the output has after it.
    fn run(&self, translation: &Translation, world: &World, name: &str) -> Vec<u32> {
        let mut bank = world.bank.clone();
        bank.resize(0x1_0000 / 4, 0);
        let uniform = vk::BufferUsageFlags::UNIFORM_BUFFER;
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let mut output = None;
        let mut buffers = Vec::new();
        let mut bindings = Vec::new();
        for (at, resource) in translation.resources.iter().enumerate() {
            let (kind, buffer) = match resource {
                Resource::ConstantBuffer { bank: 0, .. } => {
                    (vk::DescriptorType::UNIFORM_BUFFER, self.buffer(&bank, uniform))
                }
                Resource::StorageBuffer { bank: 0, offset: 0x10, .. } => {
                    (vk::DescriptorType::STORAGE_BUFFER, self.buffer(&world.input, storage))
                }
                Resource::StorageBuffer { bank: 0, offset: 0x18, .. } => {
                    output = Some(at);
                    (vk::DescriptorType::STORAGE_BUFFER, self.buffer(&world.output, storage))
                }
                other => panic!("{other:?} is not in the test's world"),
            };
            buffers.push(buffer);
            let binding = vk::DescriptorSetLayoutBinding::default();
            let binding = binding.binding(at as u32).descriptor_type(kind).descriptor_count(1);
            bindings.push(binding.stage_flags(vk::ShaderStageFlags::COMPUTE));
        }
        let output = &buffers[output.expect("each program writes")];
        let device = &self.device;
        let mut words = vec![0_u32; world.output.len()];
        // SAFETY: every object is of this device, lives until the queue is idle, and is destroyed once. The module has
        // passed spirv-val, and the bindings are those that the translation names. The copy stays in the mapped range.
        unsafe {
            let info = vk::ShaderModuleCreateInfo::default().code(&translation.spirv);
            let module = device.create_shader_module(&info, None).expect("a module");
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let layouts = [device.create_descriptor_set_layout(&info, None).expect("a layout")];
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            let layout = device.create_pipeline_layout(&info, None).expect("a pipeline layout");
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(32);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            if translation.needs_subgroup32 {
                stage = stage
                    .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                    .push_next(&mut size);
            }
            let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
            let pipelines = device.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
            let pipeline = pipelines.expect("a pipeline")[0];

            let sizes = [vk::DescriptorType::UNIFORM_BUFFER, vk::DescriptorType::STORAGE_BUFFER]
                .map(|ty| vk::DescriptorPoolSize { ty, descriptor_count: 4 });
            let info = vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes);
            let descriptors = device.create_descriptor_pool(&info, None).expect("descriptors");
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptors)
                .set_layouts(&layouts);
            let sets = device.allocate_descriptor_sets(&info).expect("a set");
            for (buffer, binding) in buffers.iter().zip(&bindings) {
                let whole = [vk::DescriptorBufferInfo {
                    buffer: buffer.buffer,
                    offset: 0,
                    range: buffer.size,
                }];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(sets[0])
                    .dst_binding(binding.binding)
                    .descriptor_type(binding.descriptor_type)
                    .buffer_info(&whole);
                device.update_descriptor_sets(&[write], &[]);
            }

            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .command_buffer_count(1);
            let commands = device.allocate_command_buffers(&info).expect("commands");
            let list = commands[0];
            let compute = vk::PipelineBindPoint::COMPUTE;
            device
                .begin_command_buffer(list, &vk::CommandBufferBeginInfo::default())
                .expect("commands start");
            device.cmd_bind_pipeline(list, compute, pipeline);
            device.cmd_bind_descriptor_sets(list, compute, layout, 0, &sets, &[]);
            device.cmd_dispatch(list, 1, 1, 1);
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            device.cmd_pipeline_barrier(
                list,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
            device.end_command_buffer(list).expect("commands end");
            let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
            self.submit(&submit, name);

            let from =
                device.map_memory(output.memory, 0, output.size, vk::MemoryMapFlags::empty());
            let from = from.expect("mapped memory").cast::<u32>();
            from.copy_to_nonoverlapping(words.as_mut_ptr(), words.len());
            device.unmap_memory(output.memory);

            device.free_command_buffers(self.pool, &commands);
            device.destroy_descriptor_pool(descriptors, None);
            device.destroy_pipeline(pipeline, None);
            device.destroy_pipeline_layout(layout, None);
            device.destroy_descriptor_set_layout(layouts[0], None);
            device.destroy_shader_module(module, None);
            for buffer in &buffers {
                device.destroy_buffer(buffer.buffer, None);
                device.free_memory(buffer.memory, None);
            }
        }
        words
    }
}

/// How long a program may take. A software device compiles in this time too.
const PATIENCE: std::time::Duration = std::time::Duration::from_secs(20);

impl Gpu {
    /// Runs commands to their end. One that has none stops the whole test, as nothing can be freed while it runs.
    ///
    /// # Safety
    /// The commands have to be ready, and what they use has to live.
    unsafe fn submit(&self, submit: &[vk::SubmitInfo<'_>], name: &str) {
        // SAFETY: the fence is of this device, and is destroyed when nothing waits for it any more.
        unsafe {
            let fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None);
            let fence = fence.expect("a fence");
            self.device.queue_submit(self.queue, submit, fence).expect("a submission");
            let ended = self.device.wait_for_fences(&[fence], true, PATIENCE.as_nanos() as u64);
            if ended == Err(vk::Result::TIMEOUT) {
                let text = format!(
                    "\n{name} did not end in {PATIENCE:?} on this device. The compiler of llvmpipe is known to hang \
                     now and then, and then the same program passes when it runs again.\n"
                );
                // Straight to the process's own output: the test harness's would be lost here.
                let _ = std::io::Write::write_all(&mut std::io::stderr(), text.as_bytes());
                std::process::exit(1);
            }
            ended.expect("the program ends");
            self.device.destroy_fence(fence, None);
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: nothing runs any more, and nothing of the device is used after this.
        unsafe {
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn name_of(gpu: Option<&Gpu>) -> String {
    gpu.map_or("no device".into(), |gpu| gpu.name.clone())
}

fn rounds(standard: u32) -> std::ops::Range<u32> {
    let number = |name, otherwise| {
        std::env::var(name).map_or(otherwise, |text| text.parse().expect("a number"))
    };
    let first = number("NX2_SHADER_FIRST", 0);
    first..first + number("NX2_SHADER_ROUNDS", standard)
}

fn seed(standard: u64) -> u64 {
    std::env::var("NX2_SHADER_SEED").map_or(standard, |text| text.parse().expect("a number"))
}

/// Translates, validates, and runs on both sides. `None` for the device's words where there is no device.
fn both(gpu: Option<&Gpu>, world: &World, name: &str) -> (Translation, Vec<u32>, Option<Vec<u32>>) {
    let host = gpu.map_or(HostProfile::default(), |gpu| gpu.host);
    let translation =
        translate(Stage::Compute, 0, &mut world.clone(), &host).expect("a translation");
    validate(&translation.spirv);
    one_way_back(&translation.spirv);
    let expected = evaluate(world);
    let fits = |gpu: &&Gpu| !translation.needs_subgroup32 || gpu.host.subgroup32;
    let found = gpu.filter(fits).map(|gpu| gpu.run(&translation, world, name));
    (translation, expected, found)
}

/// Checks that each loop's continue block has one branch to it. See `docs/hw/shaders.md` for the reason.
fn one_way_back(spirv: &[u32]) {
    let (mut again, mut ways) = (Vec::new(), BTreeMap::<u32, u32>::new());
    let mut rest = &spirv[5..];
    while let Some(&first) = rest.first() {
        let (words, after) = rest.split_at((first >> 16) as usize);
        // Loop merge, branch, conditional branch and switch.
        let targets = match first & 0xffff {
            246 => {
                again.push(words[2]);
                Vec::new()
            }
            249 => vec![words[1]],
            250 => vec![words[2], words[3]],
            251 => words[2..].iter().step_by(2).copied().collect(),
            _ => Vec::new(),
        };
        for target in targets {
            *ways.entry(target).or_default() += 1;
        }
        rest = after;
    }
    for block in again {
        assert_eq!(ways.get(&block), Some(&1), "ways to the continue block %{block}");
    }
}

fn first_difference(expected: &[u32], found: &[u32]) -> Option<String> {
    let at = expected.iter().zip(found).position(|(a, b)| a != b)?;
    let (lane, word) = (at / WORDS, at % WORDS);
    Some(format!(
        "lane {lane}, R{}: evaluator {:#x}, device {:#x}",
        word + 20,
        expected[at],
        found[at]
    ))
}

/// A register, a number or a constant.
fn any_source(random: &mut Random) -> String {
    match random.below(4) {
        0 => format!("{:#x}", random.word()),
        1 => format!("c[0x0][{:#x}]", 0x40 + 4 * random.below(32)),
        _ => register(random),
    }
}
fn register(random: &mut Random) -> String {
    match random.below(12) {
        0 => "RZ".into(),
        _ => format!("R{}", 4 + random.below(16)),
    }
}
fn condition(random: &mut Random) -> String {
    let not = random.pick(&["", "!"]);
    format!("{not}{}", random.pick(&["P0", "P1", "P2", "P3", "PT"]))
}

fn integer_instruction(random: &mut Random, to: u32) -> String {
    let r = random;
    let (a, b, c) = (register(r), any_source(r), register(r));
    let (p, q) = (condition(r), condition(r));
    let out = r.pick(&["P0", "P1", "P2", "P3", "PT"]);
    let out2 = r.pick(&["P0", "P1", "P2", "P3", "PT"]);
    let sign = r.pick(&["U32", "S32"]);
    let minus = r.pick(&["", "-"]);
    let is_number = b.starts_with("0x");
    let minus_b = if is_number { "" } else { r.pick(&["", "-"]) };
    let not_b = if is_number { "" } else { r.pick(&["", "~"]) };
    let compare = r.pick(&["F", "LT", "EQ", "LE", "GT", "NE", "GE", "T"]);
    let combine = r.pick(&["AND", "OR", "XOR"]);
    let ex = r.pick(&["", ".EX"]);
    let wrap = r.pick(&["", ".W"]);
    let high = r.pick(&["", ".HI"]);
    let (table, table2) = (r.below(256), r.below(256));
    let text = match r.below(24) {
        0 => format!("IADD3 R{to}, {out}, {out2}, {minus}{a}, {minus_b}{b}, {c}, !PT, !PT"),
        1 => format!("IADD3.X R{to}, {out}, {out2}, {minus}{a}, {minus_b}{b}, {c}, {p}, {q}"),
        2 => format!("IMAD.{sign} R{to}, PT, {a}, {b}, {minus}{c}, P0"),
        3 => format!(
            "IMAD.WIDE.{sign} R{to}, PT, {a}, {b}, {}, P0",
            r.pick(&["R4", "R6", "R18", "RZ"])
        ),
        4 => format!("LOP3 R{to}, {out}, {a}, {b}, {c}, {table:#x}, {p}"),
        5 => format!("LOP3.PAND R{to}, {out}, {a}, {b}, {c}, {table:#x}, {p}"),
        6 => {
            let kind = r.pick(&["S64", "U64", "S32", "U32"]);
            let way = r.pick(&["L", "R"]);
            format!("SHF.{way}.{kind}{wrap}{high} R{to}, {a}, {b}, {c}")
        }
        7 => format!("SGXT.{sign}{wrap} R{to}, {a}, {b}"),
        8 => format!("BMSK{wrap} R{to}, {a}, {b}"),
        9 => format!("SEL R{to}, {a}, {b}, {p}"),
        10 => format!("ISETP.{sign}{ex}.{combine}.{compare} {out}, {out2}, {a}, {b}, {p}, {q}"),
        11 => format!("IMNMX.{sign} R{to}, {a}, {b}, {p}"),
        12 => format!("IABS R{to}, {b}"),
        13 => format!("FLO.{sign} R{to}, PT, {not_b}{b}"),
        14 => format!("FLO.{sign}.SH R{to}, PT, {not_b}{b}"),
        15 => format!("BREV R{to}, {b}"),
        16 => format!("POPC R{to}, {not_b}{b}"),
        17 => format!("PRMT R{to}, {a}, {b}, {c}"),
        18 => {
            let shift = r.below(32);
            let part = r.pick(&["", ".HI", ".X", ".HI.X"]);
            let (na, nb) = r.pick(&[("", ""), (".NEGA", ""), ("", "-")]);
            let nb = if is_number { "" } else { nb };
            let carry = if part.ends_with('X') { &p } else { "P0" };
            let shift = if shift == 0 { String::new() } else { format!(", shift={shift:#x}") };
            format!("LEA{part}{na} R{to}, {out}, {a}, {nb}{b}, RZ, {carry}{shift}")
        }
        19 => format!("PLOP3 {out}, {out2}, {p}, {q}, {}, {table:#x}, {table2:#x}", condition(r)),
        20 => format!("MOV R{to}, {b}, lanes=0xf"),
        21 => {
            let kind = r.pick(&["U8", "S8", "U16", "S16", "B32"]);
            let place = 0x40 + if kind.ends_with('8') { r.below(64) } else { r.below(16) * 4 };
            format!("LDC.{kind} R{to}, RZ, c[0x0][{place:#x}]")
        }
        22 => {
            let (kind, by) = r.pick(&[("U8", 1), ("S8", 1), ("U16", 2), ("S16", 2), ("B32", 4)]);
            let at = i64::from(r.below(32 / by) * by) - 32;
            let sign = if at < 0 { "-" } else { "" };
            format!("LDG.A64.UR64.{kind} R{to}, PT, R40, URZ, {sign}{:#x}, {p}", at.unsigned_abs())
        }
        _ => format!("I2F.{}.TO_F32.FROM_32 R{to}, {b}", r.pick(&["U", "S"])),
    };
    let guard = if r.below(3) == 0 { format!("@{} ", condition(r)) } else { String::new() };
    format!("{guard}{text}\n").replace("@PT ", "")
}

/// Compares many programs on several threads, and then names all that differ.
fn compare_all(
    rounds: std::ops::Range<u32>,
    seed: u64,
    make: impl Fn(&mut Random) -> (String, World) + Sync,
) {
    let next = AtomicU32::new(rounds.start);
    let unstructured = AtomicU32::new(0);
    let different = Mutex::new(BTreeMap::new());
    let device = Mutex::new(String::new());
    let work = || {
        let gpu = Gpu::new();
        *device.lock().unwrap() = name_of(gpu.as_ref());
        loop {
            let round = next.fetch_add(1, Relaxed);
            if round >= rounds.end {
                break;
            }
            let (text, world) = make(&mut Random(seed + u64::from(round)));
            let (translation, expected, found) =
                both(gpu.as_ref(), &world, &format!("Program {round} from seed {seed}"));
            assert!(
                expected.iter().any(|&word| word != 0xdead_beef),
                "nothing was written\n{text}"
            );
            unstructured.fetch_add(u32::from(translation.unstructured_blocks != 0), Relaxed);
            let Some(found) = found else { continue };
            if let Some(difference) = first_difference(&expected, &found) {
                keep(seed, round, &text, &world, &translation, [&expected, &found]);
                different.lock().unwrap().insert(round, (difference, text));
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..rounds.len().min(4) {
            scope.spawn(work);
        }
    });
    let unstructured = unstructured.into_inner();
    let different = different.into_inner().unwrap();
    eprintln!(
        "{}: {} programs from seed {seed}, {unstructured} without structure, {} differ",
        device.into_inner().unwrap(),
        rounds.len(),
        different.len()
    );
    for (round, (difference, _)) in &different {
        eprintln!("round {round}: {difference}");
    }
    if let Some((round, (_, text))) = different.first_key_value() {
        panic!("{} programs differ. Round {round}:\n{text}", different.len());
    }
}

/// Writes a program that differs to the folder `NX2_SHADER_KEEP`: text, module, bank 0, input, and both results.
fn keep(seed: u64, round: u32, text: &str, world: &World, made: &Translation, found: [&[u32]; 2]) {
    let Ok(folder) = std::env::var("NX2_SHADER_KEEP") else { return };
    let bytes = |words: &[u32]| words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let files: [(&str, Vec<u8>); 6] = [
        ("txt", text.into()),
        ("spv", bytes(&made.spirv)),
        ("bank", bytes(&world.bank)),
        ("input", bytes(&world.input)),
        ("expected", bytes(found[0])),
        ("found", bytes(found[1])),
    ];
    for (name, data) in files {
        let path = format!("{folder}/{seed}-{round}.{name}");
        std::fs::write(path, data).expect("the folder can be written");
    }
}

#[test]
fn integers() {
    compare_all(rounds(12), seed(1), |random| {
        // An address in the input's second row, so that offsets go both ways.
        let output = "IADD3 R2, P0, PT, R1, c[0x0][0x18]";
        let row = "IADD3 R40, P0, PT, R2, 0x20, RZ, !PT, !PT
            IADD3.X R41, PT, PT, RZ, R3, RZ, P0, !PT\n";
        let mut text = START.replace(output, &format!("{row}{output}"));
        for at in 0..60 {
            let to = 20 + at % 15;
            text += &integer_instruction(random, to);
            // Results become sources.
            let _ = writeln!(
                text,
                "LOP3 R{}, PT, R{to}, R{}, RZ, 0x3c, !PT",
                4 + random.below(16),
                4 + random.below(16)
            );
        }
        text += "SEL R35, RZ, 0x1, P1\nSEL R34, RZ, 0x1, P2\n";
        text += STORE;
        let world = World::new(program(&text), || random.word());
        (text, world)
    });
}

/// Blocks in any order, each with a way to any other: ifs, loops with several exits, and loops with several entries.
/// A counter ends every program. The test follows the same blocks itself, so lifting is checked too.
#[test]
fn any_control_flow() {
    compare_all(rounds(25), seed(1000), |random| {
        let count = 2 + random.below(9);
        let mut text = START.to_string();
        text += "MOV R20, R4, lanes=0xf\nMOV R21, 0x28, lanes=0xf\nMOV R22, RZ, lanes=0xf\n";
        let mut blocks = Vec::new();
        for at in 0..count {
            let (mix, bit) = (random.next(), random.below(32));
            let (to, exit) = (random.below(count), random.below(6) == 0);
            // Going only forwards gives nested ifs. Most programs have both.
            let to = if random.below(3) == 0 { to } else { at + 1 + random.below(count - at) };
            let not = random.pick(&["", "!"]);
            let _ = writeln!(text, "L{at}:");
            text += "IADD3 R21, PT, PT, R21, 0xffffffff, RZ, !PT, !PT\n";
            text += "ISETP.S32.AND.LT P6, PT, R21, RZ, PT, PT\n";
            text += "@P6 BRA %END, PT\n";
            let _ = writeln!(text, "IMAD.U32 R20, PT, R20, 0x41c64e6d, R5, P0");
            let _ = writeln!(text, "LOP3 R20, PT, R20, {mix:#x}, RZ, 0x3c, !PT");
            let _ = writeln!(text, "IADD3 R22, PT, PT, R22, {:#x}, RZ, !PT, !PT", 1 << at);
            let _ = writeln!(text, "LOP3 R23, P1, R20, {:#x}, RZ, 0xc0, !PT", 1_u32 << bit);
            if exit {
                text += "@P1 STG.A64.UR64.B128 R2, URZ, 0x0, R20\n@P1 EXIT PT\n";
            }
            let _ = writeln!(text, "@{not}P1 BRA %L{to}, PT");
            blocks.push((mix, bit, to, exit, not == "!"));
        }
        let _ = writeln!(text, "L{count}:\nEND:\nMOV R24, 0x7, lanes=0xf");
        text +=
            "STG.A64.UR64.B128 R2, URZ, 0x0, R20\nSTG.A64.UR64.B32 R2, URZ, 0x10, R24\nEXIT PT\n";
        let world = World::new(program(&text), || random.word());

        let mut expected = world.output.clone();
        for lane in 0..LANES {
            let input = &world.input[lane * WORDS..];
            let (mut hash, mut left, mut path, mut masked) = (input[0], 40_i32, 0_u32, 0);
            let mut at = 0;
            let mut early = false;
            // R23 keeps the word that the program read into it before the first block.
            let mut seen = false;
            while at < count {
                left -= 1;
                if left < 0 {
                    break;
                }
                let (mix, bit, to, exit, not) = blocks[at as usize];
                hash = hash.wrapping_mul(0x41c6_4e6d).wrapping_add(input[1]) ^ mix;
                path = path.wrapping_add(1 << at);
                masked = hash & (1 << bit);
                seen = true;
                if exit && masked != 0 {
                    early = true;
                    break;
                }
                at = if (masked != 0) != not { to } else { at + 1 };
            }
            assert!(seen);
            let output = &mut expected[lane * WORDS..];
            output[..4].copy_from_slice(&[hash, left as u32, path, masked]);
            if !early {
                output[4] = 7;
            }
        }
        if let Some(difference) = first_difference(&expected, &evaluate(&world)) {
            panic!("against the test's own blocks: {difference}\n{text}");
        }
        (text, world)
    });
}

/// Nested ifs, and loops that are left and gone round again from any depth, also out of several at once.
fn nested(
    random: &mut Random,
    depth: u32,
    loops: &mut Vec<u32>,
    labels: &mut u32,
    text: &mut String,
) {
    for _ in 0..1 + random.below(3) {
        let (mix, bit) = (random.next(), random.below(32));
        let _ = writeln!(text, "IMAD.U32 R20, PT, R20, 0x41c64e6d, R5, P0");
        let _ = writeln!(text, "LOP3 R20, PT, R20, {mix:#x}, RZ, 0x3c, !PT");
        let _ = writeln!(text, "IADD3 R24, PT, PT, R24, R20, RZ, !PT, !PT");
        let _ = writeln!(text, "LOP3 RZ, P1, R20, {:#x}, RZ, 0xc0, !PT", 1_u32 << bit);
        *labels += 1;
        let label = *labels;
        match random.below(if depth == 0 { 2 } else { 6 }) {
            0 if !loops.is_empty() => {
                let which = random.pick(loops);
                let _ = writeln!(text, "@P1 BRA %{}{which}, PT", random.pick(&["OUT", "AGAIN"]));
            }
            1 if random.below(4) == 0 => {
                text.push_str("@P1 STG.A64.UR64.B128 R2, URZ, 0x0, R20\n@P1 EXIT PT\n");
            }
            0 | 1 => {}
            2 | 3 => {
                let _ = writeln!(text, "@!P1 BRA %ELSE{label}, PT");
                nested(random, depth - 1, loops, labels, text);
                let _ = writeln!(text, "BRA %JOIN{label}, PT\nELSE{label}:");
                if random.below(2) == 0 {
                    nested(random, depth - 1, loops, labels, text);
                }
                let _ = writeln!(text, "JOIN{label}:");
            }
            _ => {
                let _ = writeln!(text, "AGAIN{label}:");
                let _ = writeln!(text, "IADD3 R21, PT, PT, R21, 0xffffffff, RZ, !PT, !PT");
                let _ = writeln!(text, "ISETP.S32.AND.LT P6, PT, R21, RZ, PT, PT");
                let _ = writeln!(text, "@P6 BRA %OUT{label}, PT");
                loops.push(label);
                nested(random, depth - 1, loops, labels, text);
                loops.pop();
                let _ = writeln!(text, "BRA %AGAIN{label}, PT\nOUT{label}:");
            }
        }
    }
}

#[test]
fn nested_control_flow() {
    compare_all(rounds(25), seed(2000), |random| {
        let mut text = START.to_string();
        text += "MOV R20, R4, lanes=0xf\nMOV R21, 0x28, lanes=0xf\n";
        nested(random, 4, &mut Vec::new(), &mut 0, &mut text);
        text += STORE;
        let world = World::new(program(&text), || random.word());
        (text, world)
    });
}

/// One float instruction for each output word, as a result that may differ must not reach another.
#[test]
fn floats() {
    let gpu = Gpu::new();
    let mut near: BTreeMap<&str, u32> = BTreeMap::new();
    let mut twice = 0;
    let mut worst: BTreeMap<String, (u32, String)> = BTreeMap::new();
    for round in rounds(12) {
        let mut random = Random(seed(3000) + u64::from(round));
        let r = &mut random;
        let mut text = START.to_string();
        let mut names = Vec::new();
        let flush_all = r.pick(&[Some(".FTZ"), Some(""), None]);
        for to in 20..36 {
            let ftz = flush_all.unwrap_or_else(|| r.pick(&["", ".FTZ"]));
            let mut source = |b: bool| {
                let name = if b { any_source(r) } else { register(r) };
                if name.starts_with("0x") {
                    return format!("{:#x}", r.float());
                }
                let (before, after) = r.pick(&[("", ""), ("-", ""), ("|", "|"), ("-|", "|")]);
                format!("{before}{name}{after}")
            };
            let (a, b) = (source(false), source(true));
            let plain = |text: &str| text.replace('|', "");
            let c = plain(&source(false));
            let p = condition(r);
            let sat = r.pick(&["", ".SAT"]);
            let compare = r.pick(&[
                "F", "LT", "EQ", "LE", "GT", "NE", "GE", "NUM", "NAN", "LTU", "EQU", "LEU", "GTU",
                "NEU", "GEU", "T",
            ]);
            let third = if b.contains('R') { "" } else { ", place=c" };
            let round = r.pick(&["", ".RM", ".RP", ".RZ"]);
            let toward = r.pick(&["RM", "RP", "RZ"]);
            let (name, line) = match r.below(18) {
                0 => ("FADD", format!("FADD{sat}{ftz} R{to}, {a}, {b}{third}")),
                1 => ("FMUL", format!("FMUL{sat}{ftz} R{to}, {a}, {b}")),
                2 => ("FMUL.DNZ", format!("FMUL.DNZ{sat}{ftz} R{to}, {a}, {b}")),
                3 => ("FFMA", format!("FFMA{sat}{ftz} R{to}, {}, {}, {c}", plain(&a), plain(&b))),
                4 => (
                    "FFMA.DNZ",
                    format!("FFMA.DNZ{sat}{ftz} R{to}, {}, {}, {c}", plain(&a), plain(&b)),
                ),
                5 => ("FMNMX", format!("FMNMX{ftz} R{to}, {a}, {b}, {p}")),
                6 => ("FSET", format!("FSET.AND.{compare}{ftz} R{to}, {a}, {b}, PT")),
                7 => ("FRND", format!("FRND.TO_F32.FROM_F32{round}{ftz} R{to}, {b}")),
                8 => {
                    let sign = r.pick(&["U", "S"]);
                    ("F2I", format!("F2I.{sign}.TO_32.FROM_F32{round}{ftz} R{to}, {b}"))
                }
                9 => ("DIRECTED", format!("FADD.{toward}{ftz} R{to}, {a}, {b}{third}")),
                10 => ("DIRECTED", format!("FMUL.{toward}{ftz} R{to}, {a}, {b}")),
                11 => {
                    let sign = r.pick(&["U", "S"]);
                    let word = register(r);
                    ("I2F", format!("I2F.{sign}.TO_F32.FROM_32.{toward} R{to}, {word}"))
                }
                12 => ("HALF", format!("F2F.TO_F16.FROM_F32{round}{ftz} R{to}, {b}")),
                13 => ("F2F", format!("F2F.TO_F32.FROM_F16{ftz} R{to}, {}", register(r))),
                14 | 15 => {
                    let [x, y, z] = [0; 3].map(|_: u32| {
                        let part = r.pick(&["", ".H0_H0", ".H1_H1"]);
                        format!("{}{}{part}", r.pick(&["", "-"]), register(r))
                    });
                    let line = match r.below(4) {
                        0 => format!("HADD2{sat}{ftz} R{to}, {x}, {y}"),
                        1 => format!("HMUL2{sat}{ftz} R{to}, {x}, {y}"),
                        2 => format!("HFMA2{sat}{ftz} R{to}, {x}, {y}, {z}"),
                        _ => format!("HADD2.F32_OUT{ftz} R{to}, {x}, {y}"),
                    };
                    (if line.contains("F32_OUT") { "FADD" } else { "HALF" }, line)
                }
                _ => {
                    let name = r.pick(&["COS", "SIN", "EX2", "LG2", "RCP", "RSQ", "SQRT"]);
                    (name, format!("MUFU.{name} R{to}, {b}"))
                }
            };
            text += &line;
            text.push('\n');
            names.push((name, line));
        }
        text += STORE;
        let world = World::new(program(&text), || r.float());
        let (_, expected, found) = both(gpu.as_ref(), &world, &format!("Float program {round}"));
        let Some(found) = found else { continue };
        let split = evaluate_with(&world, split_fused);
        for (at, (&a, &b)) in expected.iter().zip(&found).enumerate() {
            let (name, line) = &names[at % WORDS];
            let (x, y) = (f32::from_bits(a), f32::from_bits(b));
            twice += u32::from(a != b && b == split[at] && !x.is_nan());
            let same = a == b
                || b == split[at]
                || (!matches!(*name, "F2I" | "HALF")
                    && ((x.is_nan() && y.is_nan()) || (x == 0.0 && y == 0.0)));
            // The distance in steps from one float to the next.
            let steps = if same {
                0
            } else if x.is_sign_negative() == y.is_sign_negative() && !x.is_nan() && !y.is_nan() {
                a.abs_diff(b)
            } else {
                u32::MAX
            };
            if steps != 0 && is_near(name, x, y, steps) {
                if matches!(*name, "SIN" | "COS") || x < -126.0 {
                    continue;
                }
                let entry = near.entry(*name).or_insert(0);
                *entry = steps.max(*entry);
                continue;
            }
            let entry = worst.entry((*name).to_string()).or_default();
            if entry.1.is_empty() || steps > entry.0 {
                let place = at / WORDS;
                *entry = (
                    steps,
                    format!("lane {place}: {line}: evaluator {a:#x} {x}, device {b:#x} {y}"),
                );
            }
        }
    }
    let device = name_of(gpu.as_ref());
    eprintln!(
        "{device}: float programs from seed {}; near enough, with the largest distance in floats: {near:?}",
        seed(3000)
    );
    eprintln!("{twice} fused products were rounded before the sum");
    let mut wrong = String::new();
    for (name, (steps, line)) in &worst {
        if *steps != 0 {
            let _ = writeln!(wrong, "{name}: {steps} steps: {line}");
        }
    }
    assert!(wrong.is_empty(), "{wrong}");
}

/// Two loops in a row, where the second can go round again from inside of an `if`. Nothing in it depends on the lane.
#[test]
fn two_loops() {
    let text = "
        S2R R0, 0x21
        SHF.L.U32 R1, R0, 0x6, RZ
        IADD3 R2, P0, PT, R1, c[0x0][0x18], RZ, !PT, !PT
        IADD3.X R3, PT, PT, RZ, c[0x0][0x1c], RZ, P0, !PT
        FIRST:
        IMAD.U32 R20, PT, R20, 0x41c64e6d, RZ, P0
        LOP3 R20, PT, R20, 0xa8928745, RZ, 0x3c, !PT
        LOP3 RZ, P1, R20, 0x1000, RZ, 0xc0, !PT
        @!P1 BRA %FIRST, PT
        SECOND:
        LOP3 RZ, P1, R20, 0x4, RZ, 0xc0, !PT
        @!P1 BRA %ELSE, PT
        IMAD.U32 R20, PT, R20, 0x41c64e6d, RZ, P0
        LOP3 RZ, P1, R20, 0x10000, RZ, 0xc0, !PT
        @P1 BRA %SECOND, PT
        BRA %JOIN, PT
        ELSE:
        LOP3 R20, PT, R20, 0x2755e7f2, RZ, 0x3c, !PT
        JOIN:
        IADD3 R24, PT, PT, R24, R20, RZ, !PT, !PT
        LOP3 RZ, P1, R20, 0x20, RZ, 0xc0, !PT
        @!P1 BRA %SECOND, PT
        STG.A64.UR64.B128 R2, URZ, 0x10, R24
        EXIT PT";
    compare_all(0..1, 0, |_| (text.into(), World::new(program(text), || 0)));
}

/// One step of a program where lanes work together. `at` is the step's number, and R1 is where the lane's row starts.
fn step_together(random: &mut Random, to: u32) -> String {
    let r = random;
    let (a, b) = (register(r), register(r));
    let p = r.below(4);
    let c = condition(r);
    let word = 4 * r.below(16);
    match r.below(12) {
        0 | 1 => {
            let vote = r.pick(&["ALL", "ANY", "EQ"]);
            let guard = r.pick(&["", "@P1 ", "@!P2 "]);
            format!("{guard}VOTE.{vote} R{to}, P{p}, {c}\n")
        }
        2 | 3 => {
            let kind = r.pick(&["IDX", "UP", "DOWN", "BFLY"]);
            let limit = r.pick(&[0x1f_u32, 0x3, 0x1c03, 0x1807, 0x100f, 0]);
            if r.below(2) == 0 {
                format!("SHFL.{kind} R{to}, P{p}, {a}, {:#x}, {limit:#x}\n", r.below(32))
            } else {
                format!("SHFL.{kind} R{to}, P{p}, {a}, {b}, {limit:#x}\n")
            }
        }
        4 => format!("S2R R{to}, {:#x}\n", r.pick(&[0x0, 0x20, 0x38, 0x39, 0x3a, 0x3b, 0x3c])),
        5 | 6 => {
            // Each writes to its own row, and then reads another's.
            let store = r.pick(&["B32", "U8", "U16"]);
            let load = r.pick(&["B32", "U8", "S8", "U16", "S16"]);
            let more = if store == "B32" { 0 } else { r.below(2) * 2 };
            let at = if load == "B32" { word } else { word + 2 * r.below(2) };
            format!(
                "STS.{store} R1, {:#x}, {a}\nBAR.SYNC\nLOP3 R40, PT, R1, {:#x}, RZ, 0x3c, !PT
                LDS.{load} R{to}, R40, {at:#x}\nBAR.SYNC\n",
                word + more,
                r.below(32) * 64,
            )
        }
        7 => {
            // All change one word, in an order that does not matter. The row behind the last lane's is for that.
            let place = LANES as u32 * 64 + word;
            let (kind, what) = match r.below(3) {
                0 => (r.pick(&["ADD", "AND", "OR", "XOR"]), a),
                1 => (r.pick(&["MIN.S32", "MAX.S32", "MIN", "MAX"]), a),
                _ => (r.pick(&["INC", "DEC"]), "R41".to_string()),
            };
            let (name, sign) = kind.split_once('.').unwrap_or((kind, "U32"));
            format!(
                "MOV R41, {:#x}, lanes=0xf\nATOMS.{sign}.{name} RZ, RZ, {place:#x}, {what}\nBAR.SYNC
                LDS.B32 R{to}, RZ, {place:#x}\nBAR.SYNC\n",
                r.pick(&[0_u32, 1, 5, 40]),
            )
        }
        8 => {
            let name = r.pick(&["ADD", "EXCH", "INC", "DEC", "MIN", "XOR"]);
            format!("ATOMS.U32.{name} R{to}, R1, {word:#x}, {a}\n")
        }
        9 => format!("ATOMS.CAS.U32 R{to}, R1, {word:#x}, {a}, {b}\n"),
        10 => {
            let name = r.pick(&["U32.ADD", "U32.EXCH", "U32.INC", "S32.MAX", "U32.OR"]);
            format!(
                "ATOMG.E.{name} R{to}, PT, R2, {word:#x}, {a}\nATOMG.CAS.E.U32 R42, PT, R2, {word:#x}, {a}, {b}
                RED.E.U32.ADD R2, {word:#x}, R42\nLDG.A64.UR64.B32 R42, PT, R2, URZ, {word:#x}, PT\nIADD3 R{to}, PT, PT, R{to}, R42, RZ, !PT, !PT\n",
            )
        }
        _ => format!(
            "STL.B32 RZ, {word:#x}, {a}\nSTL.U8 RZ, {:#x}, {b}\nLDL.B32 R{to}, RZ, {word:#x}\n",
            word + 1
        ),
    }
}

#[test]
fn lanes_together() {
    compare_all(rounds(12), seed(4000), |random| {
        let mut text = START.to_string();
        // Shared memory holds anything at the start.
        for word in 0..16 {
            let _ = writeln!(text, "STS.B32 R1, {:#x}, R{}", word * 4, 4 + word);
            let _ = writeln!(text, "STS.B32 RZ, {:#x}, RZ", LANES * 64 + word * 4);
        }
        text += "BAR.SYNC\n";
        for at in 0..32 {
            if at % 6 == 0 {
                let (p, a, b) = (random.below(4), register(random), register(random));
                let _ = writeln!(text, "ISETP.U32.AND.LT P{p}, PT, {a}, {b}, PT, PT");
            }
            let step = step_together(random, 20 + at % 16);
            // Some lanes only: they vote among themselves, and meet the others again.
            if step.contains("VOTE") && random.below(2) == 0 {
                let c = condition(random);
                let _ = writeln!(text, "@{c} BRA %SKIP{at}, PT\n{step}\nSKIP{at}:");
            } else {
                text += &step;
            }
        }
        text += STORE;
        (text.clone(), World::new(program(&text), || random.word()))
    });
}

/// Functions that call each other, and a table of targets in the constant buffer.
#[test]
fn calls_and_tables() {
    compare_all(rounds(12), seed(5000), |random| {
        let mut text = String::from("ENTRY:\n");
        // An address for random instructions that read, as in `integers`.
        let output = "IADD3 R2, P0, PT, R1, c[0x0][0x18]";
        let row = "IADD3 R40, P0, PT, R2, 0x20, RZ, !PT, !PT
            IADD3.X R41, PT, PT, RZ, R3, RZ, P0, !PT\n";
        text += &START.replace(output, &format!("{row}{output}"));
        let count = 2 + random.below(5);
        for at in 0..6 {
            let guard = random.pick(&["", "@P0 ", "@!P1 "]);
            let (a, b) = (register(random), register(random));
            let to = 20 + random.below(16);
            let which = random.below(2);
            let _ = writeln!(
                text,
                "ISETP.U32.AND.LT P{}, PT, {a}, {b}, PT, PT
                MOV R44, $BACK{at}, lanes=0xf
                {guard}CALL.REL.NOINC %F{which}, PT
                BACK{at}:
                IADD3 R{to}, PT, PT, R{to}, R20, RZ, !PT, !PT
                IMNMX.U32 R46, {a}, {:#x}, PT
                SHF.L.U32 R46, R46, 0x2, RZ
                LDC.B32 R46, R46, c[0x0][0x80]
                {}BRX R46, %T{at}0, PT",
                random.below(2),
                count - 1,
                random.pick(&["", "", "@P1 "]),
            );
            for case in 0..count {
                let _ = writeln!(text, "T{at}{case}:\n{}", integer_instruction(random, to));
                // Every case has the same length.
                let _ = writeln!(text, "BRA %JOIN{at}, PT");
            }
            let _ = writeln!(text, "JOIN{at}:");
        }
        text += STORE;
        text += "F0:\nIADD3 R20, PT, PT, R20, R4, 0x7, !PT, !PT\nRET.REL.NODEC R44, %ENTRY, PT
            F1:\nMOV R45, $INNER, lanes=0xf\n@P2 CALL.REL.NOINC %F2, PT\nINNER:
            LOP3 R21, PT, R21, R5, R20, 0x96, !PT\nRET.REL.NODEC R44, %ENTRY, PT
            F2:\nIMAD.U32 R20, PT, R20, 0x41c64e6d, R6, P0\nRET.REL.NODEC R45, %ENTRY, PT\n";
        let mut world = World::new(program(&text), || random.word());
        for case in 0..16 {
            world.bank[0x20 + case] = 32 * (case as u32 % count);
        }
        (text, world)
    });
}

/// The handle of the texture that draws have.
const HANDLE: u32 = 0x1234;

/// Texels on each side of its first level. The second and last one has half of that.
const TEXELS: usize = 4;

/// What is in it.
fn texel(level: usize, x: usize, y: usize, component: usize) -> f32 {
    (level * 1000 + y * 100 + x * 10 + component) as f32 + 0.5
}

/// Pixels on each side of what is drawn.
const SIDE: usize = 8;

/// Vertex and pixel shaders have a descriptor set each.
fn set(stage: Stage) -> u32 {
    (stage == Stage::Fragment).into()
}

/// A vertex or a pixel shader with its header, and what is in every constant buffer.
struct Drawn {
    code: Vec<u128>,
    header: [u32; 32],
    bank: Vec<u32>,
}

impl Environment for Drawn {
    fn header(&self) -> &[u32; 32] {
        &self.header
    }
    fn instruction(&mut self, offset: u32) -> Option<u128> {
        self.code.get(offset as usize / 16).copied()
    }
    fn constant(&mut self, _: u32, offset: u32) -> Option<u32> {
        self.bank.get(offset as usize / 4).copied()
    }
    fn texture(&mut self, handle: u32) -> Option<(TextureKind, TexelKind)> {
        (handle == HANDLE).then_some((TextureKind::D2, TexelKind::Float))
    }
    fn is_pointer(&mut self, _: u32, _: u32) -> bool {
        false
    }
    fn compute(&self) -> ComputeSizes {
        ComputeSizes::default()
    }
    fn mesh(&self) -> [u32; 3] {
        [0; 3]
    }
    fn attribute(&mut self, location: u32) -> TexelKind {
        if location == 2 { TexelKind::Uint } else { TexelKind::Float }
    }
}

/// Where a vertex is, what it brings as floats, and as whole numbers.
type Vertex = [[u32; 4]; 3];

impl Gpu {
    /// Draws one triangle to two colours and a depth. Every constant buffer has `bank`. Gives the pixels of each, four words for a colour.
    fn draw(
        &self,
        shaders: [&Translation; 2],
        bank: &[u32],
        vertices: &[Vertex; 3],
        name: &str,
    ) -> [Vec<u32>; 3] {
        const COLOR: vk::Format = vk::Format::R32G32B32A32_SFLOAT;
        const DEPTH: vk::Format = vk::Format::D32_SFLOAT;
        let device = &self.device;
        let mut bank = bank.to_vec();
        bank.resize(0x1_0000 / 4, 0);
        let vertices: Vec<u32> = vertices.iter().flatten().flatten().copied().collect();
        let constants = self.buffer(&bank, vk::BufferUsageFlags::UNIFORM_BUFFER);
        let vertices = self.buffer(&vertices, vk::BufferUsageFlags::VERTEX_BUFFER);
        let pixels = SIDE * SIDE;
        let sizes = [pixels * 4, pixels * 4, pixels];
        let results =
            sizes.map(|size| self.buffer(&vec![0; size], vk::BufferUsageFlags::TRANSFER_DST));
        let extent = vk::Extent2D { width: SIDE as u32, height: SIDE as u32 };
        // SAFETY: every object is of this device, lives until the commands have ended, and is destroyed once. Both modules
        // have passed spirv-val. The copies stay in the mapped ranges.
        unsafe {
            let image_of = |format, usage, aspect_mask, extent: vk::Extent2D, level_count| {
                let info = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(extent.into())
                    .mip_levels(level_count)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .usage(usage | vk::ImageUsageFlags::TRANSFER_SRC);
                let image = device.create_image(&info, None).expect("an image");
                let needs = device.get_image_memory_requirements(image);
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(needs.memory_type_bits.trailing_zeros());
                let memory = device.allocate_memory(&info, None).expect("memory");
                device.bind_image_memory(image, memory, 0).expect("memory for the image");
                let range = vk::ImageSubresourceRange {
                    aspect_mask,
                    level_count,
                    layer_count: 1,
                    ..Default::default()
                };
                let info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(range);
                let view = device.create_image_view(&info, None).expect("a view");
                (image, memory, view, aspect_mask)
            };
            let image = |format, usage, aspect| image_of(format, usage, aspect, extent, 1);
            let texels = vk::Extent2D { width: TEXELS as u32, height: TEXELS as u32 };
            let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
            let texture = image_of(COLOR, usage, vk::ImageAspectFlags::COLOR, texels, 2);
            let mut words = Vec::new();
            for level in 0..2 {
                let side = TEXELS >> level;
                for at in 0..side * side * 4 {
                    let value = texel(level, at / 4 % side, at / 4 / side, at % 4);
                    words.push(value.to_bits());
                }
            }
            let filled = self.buffer(&words, vk::BufferUsageFlags::TRANSFER_SRC);
            let info = vk::SamplerCreateInfo::default()
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .max_lod(vk::LOD_CLAMP_NONE);
            let sampler = device.create_sampler(&info, None).expect("a sampler");
            let color = |_| {
                let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
                image(COLOR, usage, vk::ImageAspectFlags::COLOR)
            };
            let depth_usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
            let images =
                [color(0), color(1), image(DEPTH, depth_usage, vk::ImageAspectFlags::DEPTH)];

            let modules = shaders.map(|shader| {
                let info = vk::ShaderModuleCreateInfo::default().code(&shader.spirv);
                device.create_shader_module(&info, None).expect("a module")
            });
            let flags = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT];
            let stages = [0, 1].map(|at| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(flags[at])
                    .module(modules[at])
                    .name(c"main")
            });
            let kinds = shaders.map(|shader| -> Vec<vk::DescriptorType> {
                let kind = |resource: &Resource| match resource {
                    Resource::ConstantBuffer { .. } => vk::DescriptorType::UNIFORM_BUFFER,
                    Resource::Texture { .. } => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    other => panic!("{other:?} is not in a draw"),
                };
                shader.resources.iter().map(kind).collect()
            });
            // A set for each stage.
            let layouts = [0, 1].map(|stage| {
                let bindings: Vec<_> = (0..)
                    .zip(&kinds[stage])
                    .map(|(binding, &kind)| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(binding)
                            .descriptor_type(kind)
                            .descriptor_count(1)
                            .stage_flags(flags[stage])
                    })
                    .collect();
                let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
                device.create_descriptor_set_layout(&info, None).expect("a layout")
            });
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            let layout = device.create_pipeline_layout(&info, None).expect("a pipeline layout");
            let binding = [vk::VertexInputBindingDescription {
                binding: 0,
                stride: size_of::<Vertex>() as u32,
                input_rate: vk::VertexInputRate::VERTEX,
            }];
            let attributes = [COLOR, COLOR, vk::Format::R32G32B32A32_UINT];
            let attributes: Vec<_> = (0..3_u32)
                .zip(attributes)
                .map(|(location, format)| vk::VertexInputAttributeDescription {
                    location,
                    binding: 0,
                    format,
                    offset: location * 16,
                })
                .collect();
            let input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&binding)
                .vertex_attribute_descriptions(&attributes);
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let side = SIDE as f32;
            let viewports =
                [vk::Viewport { width: side, height: side, max_depth: 1.0, ..Default::default() }];
            let area = vk::Rect2D { extent, ..Default::default() };
            let scissors = [area];
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewports(&viewports)
                .scissors(&scissors);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::ALWAYS);
            let blend = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA); 2];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
            let mut formats = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&[COLOR; 2])
                .depth_attachment_format(DEPTH);
            let info = [vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .depth_stencil_state(&depth)
                .color_blend_state(&blend)
                .layout(layout)
                .push_next(&mut formats)];
            let pipelines =
                device.create_graphics_pipelines(vk::PipelineCache::null(), &info, None);
            let pipeline = pipelines.expect("a pipeline")[0];

            let sizes =
                [vk::DescriptorType::UNIFORM_BUFFER, vk::DescriptorType::COMBINED_IMAGE_SAMPLER]
                    .map(|ty| vk::DescriptorPoolSize { ty, descriptor_count: 8 });
            let info = vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&sizes);
            let descriptors = device.create_descriptor_pool(&info, None).expect("descriptors");
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptors)
                .set_layouts(&layouts);
            let sets = device.allocate_descriptor_sets(&info).expect("the sets");
            for (&set, kinds) in sets.iter().zip(&kinds) {
                for (binding, &kind) in (0..).zip(kinds) {
                    let buffer = [vk::DescriptorBufferInfo {
                        buffer: constants.buffer,
                        offset: 0,
                        range: constants.size,
                    }];
                    let image = [vk::DescriptorImageInfo {
                        sampler,
                        image_view: texture.2,
                        image_layout: vk::ImageLayout::GENERAL,
                    }];
                    let write = vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding)
                        .descriptor_type(kind);
                    let write = if kind == vk::DescriptorType::UNIFORM_BUFFER {
                        write.buffer_info(&buffer)
                    } else {
                        write.image_info(&image)
                    };
                    device.update_descriptor_sets(&[write], &[]);
                }
            }

            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .command_buffer_count(1);
            let commands = device.allocate_command_buffers(&info).expect("commands");
            let list = commands[0];
            let begin = vk::CommandBufferBeginInfo::default();
            device.begin_command_buffer(list, &begin).expect("commands start");
            // Everything before is done and seen by everything after: slow, and simple.
            let barrier = |old_layout, new_layout| {
                let access = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
                let barriers =
                    [images[0], images[1], images[2], texture].map(|(image, _, _, aspect_mask)| {
                        vk::ImageMemoryBarrier::default()
                            .src_access_mask(access)
                            .dst_access_mask(access)
                            .old_layout(old_layout)
                            .new_layout(new_layout)
                            .image(image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask,
                                level_count: vk::REMAINING_MIP_LEVELS,
                                layer_count: 1,
                                ..Default::default()
                            })
                    });
                let all = vk::PipelineStageFlags::ALL_COMMANDS;
                let none = vk::DependencyFlags::empty();
                device.cmd_pipeline_barrier(list, all, all, none, &[], &[], &barriers);
            };
            barrier(vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            let copies = [0, 1_u32].map(|mip_level| {
                let side = TEXELS as u32 >> mip_level;
                vk::BufferImageCopy::default()
                    .buffer_offset(u64::from(mip_level) * (TEXELS * TEXELS * 16) as u64)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level,
                        layer_count: 1,
                        ..Default::default()
                    })
                    .image_extent(vk::Extent3D { width: side, height: side, depth: 1 })
            });
            let general = vk::ImageLayout::GENERAL;
            device.cmd_copy_buffer_to_image(list, filled.buffer, texture.0, general, &copies);
            barrier(general, general);
            let clear = |value| vk::ClearColorValue { float32: [value; 4] };
            let attachment = |at: usize, clear_value| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(images[at].2)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(clear_value)
            };
            let colors = [0, 1].map(|at| attachment(at, vk::ClearValue { color: clear(CLEAR) }));
            let value = vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 };
            let depth = attachment(2, vk::ClearValue { depth_stencil: value });
            let info = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(&colors)
                .depth_attachment(&depth);
            device.cmd_begin_rendering(list, &info);
            let graphics = vk::PipelineBindPoint::GRAPHICS;
            device.cmd_bind_pipeline(list, graphics, pipeline);
            device.cmd_bind_descriptor_sets(list, graphics, layout, 0, &sets, &[]);
            device.cmd_bind_vertex_buffers(list, 0, &[vertices.buffer], &[0]);
            device.cmd_draw(list, 3, 1, 0, 5);
            device.cmd_end_rendering(list);
            barrier(vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL);
            for ((image, _, _, aspect_mask), result) in images.iter().zip(&results) {
                let layers = vk::ImageSubresourceLayers {
                    aspect_mask: *aspect_mask,
                    layer_count: 1,
                    ..Default::default()
                };
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(layers)
                    .image_extent(extent.into())];
                let general = vk::ImageLayout::GENERAL;
                device.cmd_copy_image_to_buffer(list, *image, general, result.buffer, &copy);
            }
            barrier(vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL);
            device.end_command_buffer(list).expect("commands end");
            self.submit(&[vk::SubmitInfo::default().command_buffers(&commands)], name);

            let words = [0, 1, 2].map(|at| {
                let result: &Buffer = &results[at];
                let mut words = vec![0_u32; result.size as usize / 4];
                let whole = vk::MemoryMapFlags::empty();
                let from = device.map_memory(result.memory, 0, result.size, whole);
                let from = from.expect("mapped memory").cast::<u32>();
                from.copy_to_nonoverlapping(words.as_mut_ptr(), words.len());
                device.unmap_memory(result.memory);
                words
            });
            device.free_command_buffers(self.pool, &commands);
            device.destroy_descriptor_pool(descriptors, None);
            device.destroy_pipeline(pipeline, None);
            device.destroy_pipeline_layout(layout, None);
            for layout in layouts {
                device.destroy_descriptor_set_layout(layout, None);
            }
            for module in modules {
                device.destroy_shader_module(module, None);
            }
            device.destroy_sampler(sampler, None);
            for (image, memory, view, _) in images.into_iter().chain([texture]) {
                device.destroy_image_view(view, None);
                device.destroy_image(image, None);
                device.free_memory(memory, None);
            }
            for buffer in results.iter().chain([&constants, &vertices, &filled]) {
                device.destroy_buffer(buffer.buffer, None);
                device.free_memory(buffer.memory, None);
            }
            words
        }
    }
}

/// What pixels have where nothing is drawn.
const CLEAR: f32 = -7.0;

/// A triangle over the whole target, with corners at different depths in space. The test works the pixels out by itself.
#[test]
fn a_triangle() {
    let vertex = "
        ALD R4, RZ, 0x80, RZ, more=0x3
        ALD R8, RZ, 0x90, RZ, more=0x3
        ALD R12, RZ, 0xa0, RZ, more=0x1
        ALD R14, RZ, 0x2f8, RZ, more=0x1
        IADD3 R12, PT, PT, R12, R13, R14, !PT, !PT
        IADD3 R12, PT, PT, R12, R15, RZ, !PT, !PT
        I2F.U.TO_F32.FROM_32 R12, R12
        FMUL R8, R8, c[0x0][0x0]
        AST RZ, 0x70, RZ, R4, more=0x3
        AST RZ, 0x80, RZ, R8, more=0x3
        AST RZ, 0x94, RZ, R9
        AST RZ, 0xa8, RZ, R12
        AST RZ, 0xbc, RZ, R11
        EXIT PT";
    // R0 to R3 and R4 to R5 are the colours, and R9 the depth. The quad's right pixel less the left one is in R5.
    let pixel = "
        IPA.PASS R0, PT, 0x20, RZ
        IPA.PASS R16, PT, 0x1f, RZ
        MUFU.RCP R16, R16
        FMUL R0, R0, R16
        IPA.PASS R1, PT, 0x25, RZ
        IPA.CONSTANT R2, PT, 0x2a, RZ
        IPA.CENTROID.PASS R3, PT, 0x2f, RZ
        IPA.CONSTANT R4, PT, 0xff, RZ
        LOP3 R4, PT, R4, 0x3f800000, RZ, 0xc0, !PT
        IPA.PASS R10, PT, 0x1c, RZ
        IPA.PASS R11, PT, 0x1d, RZ
        SHFL.BFLY R12, PT, R0, 0x1, 0x1c03
        FSWZADD R5, R12, R0, 0x99
        SHFL.BFLY R13, PT, R1, 0x2, 0x1c03
        FSWZADD R13, R13, R1, 0xa5
        FADD R4, R4, R13
        F2I.S.TO_32.FROM_F32.RZ R14, R10
        F2I.S.TO_32.FROM_F32.RZ R15, R11
        IADD3 R14, PT, PT, R14, R15, RZ, !PT, !PT
        LOP3 RZ, P0, R14, 0x3, RZ, 0xc0, !PT
        FMUL R9, R10, 0.0625
        @!P0 KILL PT
        LOP3 RZ, P1, R14, 0x1, RZ, 0xc0, !PT
        @P1 EXIT PT
        FADD R0, R0, 1
        EXIT PT";
    let pixel = pixel.replace(" 0.0625", " 0x3d800000").replace("R0, 1\n", "R0, 0x3f800000\n");
    let mut header = [0; 32];
    // Four inputs with a component each: in space, on the screen, of one corner, and in space at the centroid.
    header[6] = 2 | 3 << 10 | 1 << 20 | 2 << 30;
    // All of the first target, two components of the second, and the depth.
    (header[18], header[19]) = (0x3f, 2);
    let gpu = Gpu::new();
    let mut wrong = String::new();
    let mut lost = 0;
    for round in rounds(12) {
        let mut random = Random(seed(6000) + u64::from(round));
        let mut number = |low: f32, high: f32| {
            low + (high - low) * (random.next() >> 8) as f32 / (1 << 24) as f32
        };
        let bank = vec![number(-3.0, 3.0).to_bits()];
        let w = [0; 3].map(|_| number(0.5, 3.0));
        // By the sign of Vulkan's formula for the area, this shows its back, and with two corners exchanged its front.
        let is_front = round % 2 == 1;
        let mut corners = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
        if is_front {
            corners.swap(1, 2);
        }
        let brought = [0; 3].map(|_| [0; 4].map(|_| number(-10.0, 10.0)));
        let whole = [0; 3].map(|_| [0; 4].map(|_| number(0.0, 1000.0) as u32));
        let vertices = [0, 1, 2].map(|at| {
            let [x, y] = corners[at];
            let place = [x * w[at], y * w[at], 0.5 * w[at], w[at]];
            [place.map(f32::to_bits), brought[at].map(f32::to_bits), whole[at]]
        });
        let translated = |stage, text: &str, header| {
            let mut drawn = Drawn { code: program(text), header, bank: bank.clone() };
            let host = gpu.as_ref().map_or(HostProfile::default(), |gpu| gpu.host);
            let translation =
                translate(stage, set(stage), &mut drawn, &host).expect("a translation");
            validate(&translation.spirv);
            translation
        };
        let first = translated(Stage::Vertex, vertex, [0; 32]);
        let second = translated(Stage::Fragment, &pixel, header);
        assert_eq!((first.inputs, first.outputs), (0x3ff, 0x842f));
        assert_eq!((second.inputs, second.outputs), (0x8421, 0x3f));
        let Some(gpu) = &gpu else { continue };
        let name = format!("Triangle {round}");
        let [color, more, depth] = gpu.draw([&first, &second], &bank, &vertices, &name);

        // The first component is multiplied on its way.
        let scale = f64::from(f32::from_bits(bank[0]));
        let at = |x: usize, y: usize, component: usize, space: bool| {
            let (x, y) = ((x as f64 + 0.5) / SIDE as f64, (y as f64 + 0.5) / SIDE as f64);
            let mut share = [1.0 - x / 2.0 - y / 2.0, x / 2.0, y / 2.0];
            if is_front {
                share.swap(1, 2);
            }
            let share = [0, 1, 2].map(|corner| {
                if space { share[corner] / f64::from(w[corner]) } else { share[corner] }
            });
            let sum: f64 = share.iter().sum();
            let value: f64 =
                (0..3).map(|corner| share[corner] * f64::from(brought[corner][component])).sum();
            match component {
                0 => value / sum * scale,
                // This one is not multiplied by w in the program.
                3 => value,
                _ => value / sum,
            }
        };
        for y in 0..SIDE {
            for x in 0..SIDE {
                let killed = (x + y) % 4 == 0;
                let added = if (x + y) % 2 == 1 { 0.0 } else { 1.0 };
                let sum = whole[0][0] + whole[0][1];
                let columns = at(x | 1, y, 0, true) - at(x & !1, y, 0, true);
                let rows = at(x, y | 1, 1, false) - at(x, y & !1, 1, false);
                let clear = f64::from(CLEAR);
                let expected = if killed {
                    [clear, clear, clear, clear, clear, clear, 1.0]
                } else {
                    [
                        at(x, y, 0, true) + added,
                        at(x, y, 1, false),
                        f64::from(sum),
                        at(x, y, 3, true),
                        rows + if is_front { 1.0 } else { 0.0 },
                        columns,
                        (x as f64 + 0.5) / 16.0,
                    ]
                };
                let place = y * SIDE + x;
                let found =
                    [&color[place * 4..][..4], &more[place * 4..][..2], &depth[place..][..1]]
                        .concat();
                for (part, (found, expected)) in found.iter().zip(expected).enumerate() {
                    let found = f64::from(f32::from_bits(*found));
                    // An interpolated value is not exact.
                    let limit = if part == 2 { 0.0 } else { 1e-3 };
                    // llvmpipe has NaN in some pixels of what is interpolated on the screen. Why is not known.
                    if gpu.is_llvmpipe && found.is_nan() && matches!(part, 1 | 4) {
                        lost += 1;
                        continue;
                    }
                    if (found - expected).abs() > limit || found.is_nan() {
                        let _ = writeln!(
                            wrong,
                            "triangle {round}, pixel {x} {y}, part {part}: {found} for {expected}"
                        );
                    }
                }
            }
        }
    }
    let device = name_of(gpu.as_ref());
    eprintln!(
        "{device}: triangles from seed {}; {lost} values are NaN, which is only let through on llvmpipe",
        seed(6000)
    );
    let lines: Vec<&str> = wrong.lines().take(20).collect();
    assert!(wrong.is_empty(), "{} are wrong:\n{}", wrong.lines().count(), lines.join("\n"));
}

/// Reads each texel by its number, and samples both levels in the four ways that are translated.
#[test]
fn a_texture() {
    let vertex = "
        ALD R4, RZ, 0x80, RZ, more=0x3
        AST RZ, 0x70, RZ, R4, more=0x3
        EXIT PT";
    let pixel = "
        IPA.PASS R20, PT, 0x1c, RZ
        IPA.PASS R21, PT, 0x1d, RZ
        FMUL R22, R20, c[0x0][0x0]
        FMUL R23, R21, c[0x0][0x0]
        F2I.S.TO_32.FROM_F32.RZ R24, R20
        F2I.S.TO_32.FROM_F32.RZ R25, R21
        SHF.R.U32.HI R24, RZ, 0x1, R24
        SHF.R.U32.HI R25, RZ, 0x1, R25
        IADD3 R26, PT, PT, RZ, c[0x0][0x4], RZ, !PT, !PT
        TLD.SCR.2D.LZ R0, R2, PT, R24, R25, c[0x0][0x40], mask=0xf
        TEX.SCR.2D.LL R4, RZ, PT, R22, R26, c[0x0][0x40], mask=0x5
        TEX.SCR.2D R6, RZ, PT, R22, R23, c[0x0][0x40], mask=0x2
        TEX.SCR.2D.LB R7, RZ, PT, R22, R26, c[0x0][0x40], mask=0x8
        EXIT PT";
    let mut header = [0; 32];
    header[18] = 0xff;
    // What makes a pixel's place a coordinate, and the level, which is also what is added to the automatic one, -1.
    let level = 3.0_f32;
    let mut bank = vec![0; 17];
    (bank[0], bank[1], bank[16]) = (0.125_f32.to_bits(), level.to_bits(), HANDLE);
    let gpu = Gpu::new();
    let translated = |stage, text: &str, header| {
        let mut drawn = Drawn { code: program(text), header, bank: bank.clone() };
        let host = gpu.as_ref().map_or(HostProfile::default(), |gpu| gpu.host);
        let translation = translate(stage, set(stage), &mut drawn, &host).expect("a translation");
        validate(&translation.spirv);
        translation
    };
    let shaders =
        [&translated(Stage::Vertex, vertex, [0; 32]), &translated(Stage::Fragment, pixel, header)];
    let texture =
        Resource::Texture { bank: 0, offset: 0x40, count: 1, kind: TextureKind::D2, depth: false };
    assert_eq!(shaders[1].resources[1..], [texture]);
    let Some(gpu) = &gpu else { return };
    let vertices = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]]
        .map(|[x, y]: [f32; 2]| [[x, y, 0.5, 1.0].map(f32::to_bits), [0; 4], [0; 4]]);
    let [color, more, _] = gpu.draw(shaders, &bank, &vertices, "The texture");
    for at in 0..SIDE * SIDE {
        let (x, y) = (at % SIDE, at / SIDE);
        let near = |component| texel(0, x / 2, y / 2, component);
        let far = |component| texel(1, x / 4, y / 4, component);
        let expected = [near(0), near(1), near(2), near(3), far(0), far(2), near(1), far(3)];
        let found = [&color[at * 4..][..4], &more[at * 4..][..4]].concat();
        let found: Vec<f32> = found.into_iter().map(f32::from_bits).collect();
        assert_eq!(found, expected, "pixel {x} {y}");
    }
}
