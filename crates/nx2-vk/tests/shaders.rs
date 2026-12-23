//! Runs our own compute programs on a Vulkan device and in the evaluator, and compares what they write.
//!
//! `NX2_VULKAN_DEVICE` is the number of the device. Without it a software device is taken when there is one, so that a
//! test run does not compete with a game. `NX2_SHADER_ROUNDS` is how many programs each random test makes, and
//! `NX2_SHADER_FIRST` the number of the first, to run one again. `NX2_SHADER_SEED` gives nested control flow other programs.
//! Programs that differ are written to `NX2_SHADER_KEEP`, when that names a folder.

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

const LANES: usize = 32;
/// Words that each lane reads and writes.
const WORDS: usize = 16;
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
        ComputeSizes { workgroup: [LANES as u32, 1, 1], shared: 0, local: 0 }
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
        let Some(offset) = address.checked_sub(OUTPUT) else { return false };
        let Some(word) = self.output.get_mut(offset as usize / 4) else { return false };
        let mask = if bytes == 4 { !0 } else { ((1 << (8 * bytes)) - 1) << (offset % 4 * 8) };
        *word = *word & !mask | value << (offset % 4 * 8) & mask;
        true
    }
}

/// Text with labels: `name:` on a line of its own, and `%name` where an instruction goes there.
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
    let mut program = lift::lift(&mut world).expect("the program can be lifted");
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
}

struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
}

impl Gpu {
    /// The device, or `None` where there is no Vulkan.
    fn new() -> Option<Self> {
        // SAFETY: the loader is the system's Vulkan library.
        let entry = unsafe { ash::Entry::load() }.ok();
        let found = entry.and_then(|entry| {
            let application = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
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
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut controls);
        // SAFETY: the device is one of this instance, which is of version 1.2.
        let (families, memory) = unsafe {
            instance.get_physical_device_properties2(chosen, &mut properties);
            (
                instance.get_physical_device_queue_family_properties(chosen),
                instance.get_physical_device_memory_properties(chosen),
            )
        };
        let limits = properties.properties.limits;
        let name = properties.properties.device_name_as_c_str().unwrap_or_default().to_owned();
        let host = HostProfile {
            denormals_kept: controls.shader_denorm_preserve_float32 != 0,
            denormals_flushed: controls.shader_denorm_flush_to_zero_float32 != 0,
            special_floats_kept: controls.shader_signed_zero_inf_nan_preserve_float32 != 0,
            storage_alignment: limits.min_storage_buffer_offset_alignment as u32,
            ..HostProfile::default()
        };
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| eprintln!("device: {name:?}, {host:?}"));
        let family =
            families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))? as u32;
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.0])];
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
        // SAFETY: the family is one of the device's, and `info` lives for the call.
        let device = unsafe { instance.create_device(chosen, &info, None) }.ok()?;
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
        // SAFETY: the device was made with one queue of this family.
        let (queue, pool) = unsafe {
            (device.get_device_queue(family, 0), device.create_command_pool(&info, None).ok()?)
        };
        Some(Self { _entry: entry, instance, device, queue, pool, memory, host })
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
    fn run(&self, translation: &Translation, world: &World) -> Vec<u32> {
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
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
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
            device.queue_submit(self.queue, &submit, vk::Fence::null()).expect("a submission");
            device.queue_wait_idle(self.queue).expect("the program ends");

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
fn both(gpu: Option<&Gpu>, world: &World) -> (Translation, Vec<u32>, Option<Vec<u32>>) {
    let host = gpu.map_or(HostProfile::default(), |gpu| gpu.host);
    let translation = translate(Stage::Compute, &mut world.clone(), &host).expect("a translation");
    validate(&translation.spirv);
    one_way_back(&translation.spirv);
    let expected = evaluate(world);
    let found = gpu.map(|gpu| gpu.run(&translation, world));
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
    let work = || {
        let gpu = Gpu::new();
        loop {
            let round = next.fetch_add(1, Relaxed);
            if round >= rounds.end {
                break;
            }
            let (text, world) = make(&mut Random(seed + u64::from(round)));
            let (translation, expected, found) = both(gpu.as_ref(), &world);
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
        "{} programs from seed {seed}, {unstructured} without structure, {} differ",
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
    compare_all(rounds(12), 1, |random| {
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
    compare_all(rounds(25), 1000, |random| {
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
        let mut random = Random(3000 + u64::from(round));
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
            let (name, line) = match r.below(12) {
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
        let (_, expected, found) = both(gpu.as_ref(), &world);
        let Some(found) = found else { continue };
        let split = evaluate_with(&world, split_fused);
        for (at, (&a, &b)) in expected.iter().zip(&found).enumerate() {
            let (name, line) = &names[at % WORDS];
            let (x, y) = (f32::from_bits(a), f32::from_bits(b));
            twice += u32::from(a != b && b == split[at] && !x.is_nan());
            let same = a == b
                || b == split[at]
                || (*name != "F2I" && ((x.is_nan() && y.is_nan()) || (x == 0.0 && y == 0.0)));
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
    eprintln!("near enough, with the largest distance in floats: {near:?}");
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
