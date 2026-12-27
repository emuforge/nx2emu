//! Runs our own compute programs on a Vulkan device and in the evaluator, and compares what they write.
//!
//! `NX2_VULKAN_DEVICE` is the number of the device, or a part of its name, and the tests fail where there is no such device.
//! Without it a software device is taken when there is one, so that a test run does not compete with a game. `NX2_SHADER_ROUNDS` is how many programs each random test makes, and
//! `NX2_SHADER_FIRST` the number of the first, to run one again. `NX2_SHADER_SEED` gives all random tests other
//! programs. Those that differ are written to `NX2_SHADER_KEEP`, when that names a folder.

use ash::vk;
use nx2_shader::eval::{self, Memory, Place};
use nx2_shader::ir::{Instruction, Op, Program, Value};
use nx2_shader::isa::assemble;
use nx2_shader::{
    AlphaTest, ComputeSizes, Environment, HostProfile, Resource, Stage, TexelKind, TextureKind,
    Translation, lift, translate,
};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};

#[path = "shaders/mesh.rs"]
mod mesh;
#[path = "shaders/recompiler.rs"]
mod recompiler;
#[path = "shaders/state.rs"]
mod state;
use state::State;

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
    let mut program =
        lift::lift(Stage::Compute, &mut world, true).expect("the program can be lifted");
    change(&mut program);
    let place = |lane| Place { local: [lane as u32, 0, 0], group: [0; 3] };
    let places: Vec<Place> = (0..LANES).map(place).collect();
    eval::run(&program, &places, &mut world, &mut eval::Words::new(), 1 << 20)
        .expect("the program ends");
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
        .args(["--target-env", "vulkan1.3", "-"])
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
    meshes: Option<ash::ext::mesh_shader::Device>,
    /// A driver of Mesa's that was seen to have the faults of `said_otherwise`.
    has_faults: bool,
    /// Whether buffers have addresses.
    has_addresses: bool,
    /// Whether task and mesh programs can read a descriptor. On Intel, Mesa before 25.1 takes the set's address from a wrong register.
    has_mesh_sets: bool,
}

/// Held while a device is opened or closed: the Vulkan loader (1.4.309) reads its list of instances without a lock.
fn opening() -> MutexGuard<'static, ()> {
    static OPENING: Mutex<()> = Mutex::new(());
    OPENING.lock().unwrap_or_else(PoisonError::into_inner)
}

struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
}

const DRAWS_AND_COMPUTES: vk::QueueFlags =
    vk::QueueFlags::from_raw(vk::QueueFlags::GRAPHICS.as_raw() | vk::QueueFlags::COMPUTE.as_raw());

impl Gpu {
    /// The device, or `None` where there is no Vulkan and none was asked for.
    fn new() -> Option<Self> {
        let _opening = opening();
        let wanted = std::env::var("NX2_VULKAN_DEVICE").ok();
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
            let about = |device: vk::PhysicalDevice| unsafe {
                instance.get_physical_device_properties(device)
            };
            let chosen = if let Some(wanted) = &wanted {
                let names: Vec<String> = devices
                    .iter()
                    .map(|device| {
                        about(*device).device_name_as_c_str().unwrap_or_default().to_owned()
                    })
                    .map(|name| name.to_string_lossy().into_owned())
                    .collect();
                let at = match wanted.parse::<usize>() {
                    Ok(number) => Some(number).filter(|&number| number < names.len()),
                    Err(_) if wanted.is_empty() => None,
                    Err(_) => names.iter().position(|name| name.contains(wanted.as_str())),
                };
                let at = at.unwrap_or_else(|| {
                    panic!("NX2_VULKAN_DEVICE is {wanted:?}, and the devices are {names:?}")
                });
                Some(devices[at])
            } else {
                let is_software = |device: &vk::PhysicalDevice| {
                    about(*device).device_type == vk::PhysicalDeviceType::CPU
                };
                devices.iter().copied().find(is_software).or(devices.first().copied())
            };
            Self::open(entry, instance, chosen?)
        });
        assert!(
            found.is_some() || wanted.is_none(),
            "NX2_VULKAN_DEVICE is {wanted:?}, and that device cannot be opened"
        );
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
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut addresses = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut control)
            .push_next(&mut mesh)
            .push_next(&mut addresses);
        let given;
        // SAFETY: the device is one of this instance, which is of version 1.3.
        let (families, memory) = unsafe {
            instance.get_physical_device_properties2(chosen, &mut properties);

            instance.get_physical_device_features2(chosen, &mut features);
            given = features.features;
            (
                instance.get_physical_device_queue_family_properties(chosen),
                instance.get_physical_device_memory_properties(chosen),
            )
        };
        let limits = properties.properties.limits;
        let version = properties.properties.api_version;
        let driver_version = properties.properties.driver_version;
        let name = properties.properties.device_name_as_c_str().unwrap_or_default().to_owned();
        let subgroup32 = version >= vk::API_VERSION_1_3
            && control.subgroup_size_control != 0
            && control.compute_full_subgroups != 0
            && (groups.min_subgroup_size..=groups.max_subgroup_size).contains(&32)
            && groups.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
        let formatless_reads = given.shader_storage_image_read_without_format != 0;
        let wanted = vk::PhysicalDeviceFeatures {
            fragment_stores_and_atomics: given.fragment_stores_and_atomics,
            image_cube_array: given.image_cube_array,
            large_points: given.large_points,
            shader_storage_image_read_without_format: given
                .shader_storage_image_read_without_format,
            shader_storage_image_write_without_format: given
                .shader_storage_image_write_without_format,
            ..Default::default()
        };
        let is_llvmpipe = driver.driver_id == vk::DriverId::MESA_LLVMPIPE;
        let has_mesh_sets = driver.driver_id != vk::DriverId::INTEL_OPEN_SOURCE_MESA
            || driver_version >= vk::make_api_version(0, 25, 1, 0);
        let has_faults = is_llvmpipe || driver.driver_id == vk::DriverId::INTEL_OPEN_SOURCE_MESA;
        let host = HostProfile {
            subgroup32,
            denormals_kept: controls.shader_denorm_preserve_float32 != 0,
            denormals_flushed: controls.shader_denorm_flush_to_zero_float32 != 0,
            formatless_reads,
            special_floats_kept: controls.shader_signed_zero_inf_nan_preserve_float32 != 0,
            exact_floats: true,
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
        let has_addresses = addresses.buffer_device_address != 0;
        let mut addresses =
            vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true);
        let has_meshes = mesh.task_shader != 0 && mesh.mesh_shader != 0;
        let mut mesh =
            vk::PhysicalDeviceMeshShaderFeaturesEXT::default().task_shader(true).mesh_shader(true);
        let extensions = [ash::ext::mesh_shader::NAME.as_ptr()];
        let mut info =
            vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_features(&wanted);
        if has_meshes {
            info = info.enabled_extension_names(&extensions).push_next(&mut mesh);
        }
        if version >= vk::API_VERSION_1_3 {
            info = info.push_next(&mut rendering).push_next(&mut demote).push_next(&mut draws);
        }
        if has_addresses {
            info = info.push_next(&mut addresses);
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
        let meshes = has_meshes.then(|| ash::ext::mesh_shader::Device::new(&instance, &device));
        Some(Self {
            name,
            meshes,
            is_llvmpipe,
            has_faults,
            has_addresses,
            has_mesh_sets,
            _entry: entry,
            instance,
            device,
            queue,
            pool,
            memory,
            host,
        })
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
            let mut addressed = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(kind.expect("memory that both sides see") as u32);
            if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
                info = info.push_next(&mut addressed);
            }
            let memory = self.device.allocate_memory(&info, None).expect("memory");
            self.device.bind_buffer_memory(buffer, memory, 0).expect("memory for the buffer");
            let to = self.device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty());
            let to = to.expect("mapped memory").cast::<u32>();
            to.copy_from_nonoverlapping(words.as_ptr(), words.len());
            self.device.unmap_memory(memory);
            Buffer { buffer, memory, size }
        }
    }

    /// A buffer with an address.
    fn addressed(&self, words: &[u32]) -> (Buffer, u64) {
        let buffer = self.buffer(words, vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer.buffer);
        // SAFETY: the buffer and its memory were made for this, and the device has the feature.
        let address = unsafe { self.device.get_buffer_device_address(&info) };
        (buffer, address)
    }

    /// Runs one workgroup, and gives what the output has after it.
    fn run(&self, translation: &Translation, spirv: &[u32], world: &World, name: &str) -> Vec<u32> {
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
            let info = vk::ShaderModuleCreateInfo::default().code(spirv);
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
        let _opening = opening();
        // SAFETY: nothing runs any more, and nothing of the device is used after this.
        unsafe {
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn name_of(gpu: Option<&Gpu>) -> String {
    gpu.map_or("not compared, as there is no Vulkan device".into(), |gpu| gpu.name.clone())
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
    let found = gpu.filter(fits).map(|gpu| gpu.run(&translation, &translation.spirv, world, name));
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

/// The same program, said so that two faults of Mesa 25.0.7 do not come up. A zero that is computed when the program runs is
/// mixed into 1.0, -1.0 and -0.0, and each `!` is an exclusive or with a value that is computed too. The module means the
/// same, so where only this one gives what the evaluator does, the translation is right and the compiler is wrong.
///
/// - All of Mesa's drivers take `c ? -1.0 : 0.0` as `-(c ? 1.0 : 0.0)` (`nir_opt_algebraic.py`), which gives -0.0 for 0.0, also
///   when the program only copies the bits.
/// - The one for Intel's cards reads `a` and `b` of `!(a & b)` where the `!` stands (`nir_op_inot` in `brw_fs_nir.cpp`), also
///   when one of them has a new value there.
fn said_otherwise(spirv: &[u32]) -> Vec<u32> {
    let mut made = spirv[..5].to_vec();
    let mut id = made[3];
    let mut next = || {
        id += 1;
        id - 1
    };
    let [shift, nothing, ones] = [5, 0, u32::MAX].map(|value| (next(), value));
    let [all, lane, zero, yes, full] = [(); 5].map(|()| next());
    let (mut hidden, mut place, mut int, mut bool, mut three) = (Vec::new(), 0, 0, 0, 0);
    // Inside of the function, and behind its variables.
    let (mut is_inside, mut is_started) = (false, false);
    let mut rest = &spirv[5..];
    while let Some(&first) = rest.first() {
        let (words, after) = rest.split_at((first >> 16) as usize);
        rest = after;
        match (first & 0xffff, words) {
            // The decoration of LocalInvocationId, the types that are needed, and a constant.
            (71, &[_, of, 11, 27]) => place = of,
            (20, &[_, of]) => bool = of,
            (21, &[_, of, 32, 0]) => int = of,
            (23, &[_, of, _, 3]) => three = of,
            (43, &[head, of, constant, value])
                if of == int && matches!(value, 0x3f80_0000 | 0xbf80_0000 | 0x8000_0000) =>
            {
                let other = next();
                hidden.push((constant, other));
                made.extend([head, of, other, value]);
                continue;
            }
            (54, _) => {
                is_inside = true;
                for (constant, value) in [shift, nothing, ones] {
                    made.extend([4 << 16 | 43, int, constant, value]);
                }
            }
            // The function's parameters, its first label and its variables.
            (55 | 59 | 248, _) => {}
            _ if is_inside && !is_started => {
                is_started = true;
                assert!(place != 0 && bool != 0, "each program reads its lane and compares");
                made.extend([4 << 16 | 61, three, all, place]);
                made.extend([5 << 16 | 81, int, lane, all, 0]);
                made.extend([5 << 16 | 194, int, zero, lane, shift.0]);
                made.extend([5 << 16 | 170, bool, yes, zero, nothing.0]);
                made.extend([5 << 16 | 198, int, full, ones.0, zero]);
                for &(constant, other) in &hidden {
                    made.extend([5 << 16 | 198, int, constant, other, zero]);
                }
            }
            _ => {}
        }
        match (first & 0xffff, words) {
            (168, &[_, of, result, x]) => made.extend([5 << 16 | 165, of, result, x, yes]),
            (200, &[_, of, result, x]) if of == int => {
                made.extend([5 << 16 | 198, of, result, x, full]);
            }
            _ => made.extend(words),
        }
    }
    made[3] = id;
    made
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
    let [unstructured, compared] = [(); 2].map(|()| AtomicU32::new(0));
    let faults = Mutex::new(BTreeMap::new());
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
            let Some((gpu, found)) = gpu.as_ref().zip(found) else { continue };
            compared.fetch_add(1, Relaxed);
            if let Some(difference) = first_difference(&expected, &found) {
                let spirv = said_otherwise(&translation.spirv);
                validate(&spirv);
                let name = format!("Program {round} from seed {seed}, said otherwise");
                if gpu.has_faults && gpu.run(&translation, &spirv, &world, &name) == expected {
                    faults.lock().unwrap().insert(round, difference);
                    continue;
                }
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
    let [unstructured, compared] = [unstructured, compared].map(AtomicU32::into_inner);
    let faults = faults.into_inner().unwrap();
    let different = different.into_inner().unwrap();
    eprintln!(
        "{}: {compared} of {} programs from seed {seed} compared, {unstructured} without structure, {} differ, \
         {} by a fault of Mesa's compiler",
        device.into_inner().unwrap(),
        rounds.len(),
        different.len(),
        faults.len()
    );
    for (round, difference) in &faults {
        eprintln!("round {round}, right when it is said otherwise: {difference}");
    }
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
    let (mut twice, mut zeros) = (0, 0);
    let is_llvmpipe = gpu.as_ref().is_some_and(|gpu| gpu.is_llvmpipe);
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
            let last = source(false);
            let p = condition(r);
            let sat = r.pick(&["", ".SAT"]);
            let compare = r.pick(&[
                "F", "LT", "EQ", "LE", "GT", "NE", "GE", "NUM", "NAN", "LTU", "EQU", "LEU", "GTU",
                "NEU", "GEU", "T",
            ]);
            let third = if b.contains('R') { "" } else { ", place=c" };
            let round = r.pick(&["", ".RM", ".RP", ".RZ"]);
            let toward = r.pick(&["RM", "RP", "RZ"]);
            let (name, line) = match r.below(20) {
                0 => ("FADD", format!("FADD{sat}{ftz} R{to}, {a}, {b}{third}")),
                1 => {
                    let scale = r.pick(&["", "", ".D8", ".D4", ".D2", ".M2", ".M4", ".M8"]);
                    ("FMUL", format!("FMUL{sat}{ftz}{scale} R{to}, {a}, {b}"))
                }
                2 => ("FMUL.DNZ", format!("FMUL.DNZ{sat}{ftz} R{to}, {a}, {b}")),
                3 => ("FFMA", format!("FFMA{sat}{ftz} R{to}, {a}, {b}, {last}")),
                4 => ("FFMA.DNZ", format!("FFMA.DNZ{sat}{ftz} R{to}, {a}, {b}, {last}")),
                5 => ("FMNMX", format!("FMNMX{ftz} R{to}, {a}, {b}, {p}")),
                6 => ("FSET", format!("FSET.AND.{compare}{ftz} R{to}, {a}, {b}, PT")),
                7 => ("FRND", format!("FRND.TO_F32.FROM_F32{round}{ftz} R{to}, {b}")),
                8 => {
                    let kind = r.pick(&["U.TO_16", "U.TO_32", "S.TO_32"]);
                    ("F2I", format!("F2I.{kind}.FROM_F32{round}{ftz} R{to}, {b}"))
                }
                9 => ("DIRECTED", format!("FADD.{toward}{ftz} R{to}, {a}, {b}{third}")),
                16 => ("DIRECTED", format!("FFMA.{toward}{ftz} R{to}, {a}, {b}, {last}")),
                10 => ("DIRECTED", format!("FMUL.{toward}{ftz} R{to}, {a}, {b}")),
                11 => {
                    let sign = r.pick(&["U", "S"]);
                    let word = register(r);
                    ("I2F", format!("I2F.{sign}.TO_F32.FROM_32.{toward} R{to}, {word}"))
                }
                12 => ("HALF", format!("F2F.TO_F16.FROM_F32{round}{ftz} R{to}, {b}")),
                17 => ("HALF", format!("F2FP{round} R{to}, {}, {}, RZ", register(r), register(r))),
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
            // llvmpipe takes `-0 + 0` as -0, though it says that it keeps the signs of zeros.
            let is_zero = is_llvmpipe
                && match *name {
                    "F2I" => false,
                    // Both halves, or those that differ, are zeros.
                    "HALF" => [0, 16].iter().all(|&half| {
                        let (a, b) = (a >> half & 0xffff, b >> half & 0xffff);
                        a == b || (a | b) == 0x8000
                    }),
                    _ => x == 0.0 && y == 0.0,
                };
            zeros += u32::from(is_zero && a != b);
            let same = a == b
                || b == split[at]
                || is_zero
                || (!matches!(*name, "F2I" | "HALF") && x.is_nan() && y.is_nan());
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
    eprintln!("{zeros} zeros have the other sign, which is only let through on llvmpipe");
    let mut wrong = String::new();
    for (name, (steps, line)) in &worst {
        if *steps != 0 {
            let _ = writeln!(wrong, "{name}: {steps} steps: {line}");
        }
    }
    assert!(wrong.is_empty(), "{wrong}");
}

/// Carries into the upper word, and predicates in a register.
#[test]
fn carries_and_predicates() {
    compare_all(rounds(12), seed(6000), |random| {
        // An address for random instructions that read, as in `integers`.
        let output = "IADD3 R2, P0, PT, R1, c[0x0][0x18]";
        let row = "IADD3 R40, P0, PT, R2, 0x20, RZ, !PT, !PT
            IADD3.X R41, PT, PT, RZ, R3, RZ, P0, !PT\n";
        let mut text = START.replace(output, &format!("{row}{output}"));
        for at in 0..60 {
            let to = 20 + at % 15;
            let (a, b, c) = (register(random), any_source(random), register(random));
            let minus = random.pick(&["", "-"]);
            let sign = random.pick(&["U32", "S32"]);
            let (mask, byte) = (random.below(16), random.below(4));
            let byte = if byte == 0 { String::new() } else { format!(", byte={byte:#x}") };
            text += &match random.below(7) {
                6 => {
                    let (to_test, other) = (random.below(4), random.next());
                    let word = 0x20 + 4 * random.below(32);
                    format!(
                        "ULDC.B32 UR8, c[0x0][{word:#x}]\nUISETP.{sign}.AND.LT UP{to_test}, UPT, UR8, {other:#x}, UPT, UPT\n\
                         UP2UR UR9, URZ, {mask:#x}\nMOV R{to}, UR9, lanes=0xf\n"
                    )
                }
                0 => format!(
                    "IMAD.{sign}.X R{to}, PT, {a}, {b}, {minus}{c}, {}\n",
                    condition(random)
                ),
                1 => {
                    let c = random.pick(&["R4", "R6", "R18", "RZ"]);
                    format!("IMAD.HI.{sign} R{to}, PT, {a}, {b}, {c}, P0\n")
                }
                2 => format!(
                    "LEA.HI.SX32 R{to}, PT, {a}, {b}, RZ, P0, shift={:#x}\n",
                    1 + random.below(31)
                ),
                3 => format!("R2P {a}, {mask:#x}{byte}\n"),
                4 => format!("P2R R{to}, {a}, {mask:#x}{byte}\n"),
                _ => integer_instruction(random, to),
            };
            let (x, y) = (4 + random.below(16), 4 + random.below(16));
            let _ = writeln!(text, "LOP3 R{x}, PT, R{to}, R{y}, RZ, 0x3c, !PT");
        }
        text += "P2R R35, RZ, 0xf\n";
        text += STORE;
        let world = World::new(program(&text), || random.word());
        (text, world)
    });
}

/// A choice between -1.0 and nothing, as a choice and by a jump. The zero has no sign.
#[test]
fn minus_one_or_nothing() {
    let chosen = "SEL R20, RZ, 0xbf800000, P1";
    let jumped = "MOV R20, RZ, lanes=0xf
        @P1 BRA %JOIN, PT
        MOV R20, 0xbf800000, lanes=0xf
        JOIN:";
    let gpu = Gpu::new();
    for text in [chosen, jumped] {
        let text = format!("{START}ISETP.U32.AND.LT P1, PT, R0, 0x10, PT, PT\n{text}\n{STORE}");
        let world = World::new(program(&text), || 0);
        let (translation, expected, found) = both(gpu.as_ref(), &world, "Minus one or nothing");
        let first: Vec<u32> = expected.iter().step_by(WORDS).copied().collect();
        assert_eq!(first, [[0; 16], [0xbf80_0000; 16]].concat(), "the evaluator");
        let (Some(gpu), Some(found)) = (&gpu, found) else { continue };
        let spirv = said_otherwise(&translation.spirv);
        validate(&spirv);
        let other = gpu.run(&translation, &spirv, &world, "Minus one or nothing, said otherwise");
        assert_eq!(other, expected, "{}: said otherwise", gpu.name);
        let is_right = found == expected;
        eprintln!(
            "{}: -1.0 or nothing is {}",
            gpu.name,
            if is_right { "right" } else { "-1.0 or -0.0" }
        );
        assert!(is_right || gpu.has_faults, "{}: {found:x?}", gpu.name);
    }
    eprintln!("{}: minus one or nothing", name_of(gpu.as_ref()));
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
    match r.below(14) {
        12 => {
            let (kind, a) = r.pick(&[("B32", a.as_str()), ("B64", "R4"), ("B64", "RZ")]);
            let guard = r.pick(&["", "@P1 ", "@!P2 "]);
            format!("{guard}MATCH.{kind}.ALL R{to}, P{p}, {a}\n")
        }
        13 => {
            let reduction = r.pick(&["SUM", "AND", "OR", "XOR", "MIN", "MAX"]);
            let sign = r.pick(&["U32", "S32"]);
            format!("REDUX.{sign}.{reduction} UR5, {a}\nMOV R{to}, UR5, lanes=0xf\n")
        }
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

/// Lanes that only read from others in their group of four need no group of 32 on the host.
#[test]
fn lanes_in_fours() {
    let make = |random: &mut Random| {
        let mut text = START.to_string();
        for at in 20..36 {
            let (a, by) = (register(random), 1 + random.below(3));
            // As far as the group of four, or as all lanes.
            let limit = random.pick(&[0x1c03, 0x1f]);
            let _ = writeln!(text, "SHFL.BFLY R{at}, P{}, {a}, {by:#x}, {limit:#x}", at % 4);
            let b = register(random);
            let _ = writeln!(text, "IADD3 R{at}, PT, PT, R{at}, {b}, RZ, !PT, !PT");
        }
        text += STORE;
        (text.clone(), World::new(program(&text), || random.word()))
    };
    let (_, mut world) = make(&mut Random(1));
    let host = HostProfile { subgroup32: true, ..HostProfile::default() };
    assert!(!translate(Stage::Compute, 0, &mut world, &host).unwrap().needs_subgroup32);
    compare_all(rounds(24), seed(9000), make);
}

/// Constants whose place each lane finds itself: in rows of four words, in single words, and behind the buffer's end.
#[test]
fn constants_by_index() {
    compare_all(rounds(24), seed(8000), |random| {
        let mut text = START.to_string();
        for at in 20..36 {
            let source = 4 + random.below(16);
            // Most stay in the first 256 bytes, where there is something.
            let few = random.pick(&[0x7_u32, 0xf, 0x3f, 0xffff_ffff]);
            let shift = random.pick(&[4_u32, 4, 4, 5, 2, 0]);
            let _ = writeln!(text, "LOP3 R40, PT, R{source}, {few:#x}, RZ, 0xc0, !PT");
            let _ = writeln!(text, "SHF.L.U32 R40, R40, {shift:#x}, RZ");
            // The start and the read are in different blocks.
            if random.below(2) == 0 {
                let _ = writeln!(text, "ISETP.U32.AND.LT P0, PT, R{source}, R4, PT, PT");
                let _ = writeln!(text, "@P0 BRA %OTHER{at}, PT\nMOV R41, R{source}, lanes=0xf");
                let _ = writeln!(text, "OTHER{at}:");
            }
            let word = random.below(12) * 4;
            let more = random.pick(&[0, 4, 16, 20, 0u32.wrapping_sub(16), 0u32.wrapping_sub(4)]);
            let _ = writeln!(text, "IADD3 R40, PT, PT, R40, {more:#x}, RZ, !PT, !PT");
            let _ = writeln!(text, "LDC.B32 R{at}, R40, c[0x0][{word:#x}]");
        }
        text += STORE;
        (text.clone(), World::new(program(&text), || random.word()))
    });
}

/// Lanes that end while others still wait for each other in a loop.
#[test]
fn lanes_that_end_early() {
    compare_all(rounds(24), seed(4500), |random| {
        let mut text = START.to_string();
        for at in 20..36 {
            let _ = writeln!(text, "MOV R{at}, {at:#x}, lanes=0xf");
        }
        // How often: by the lane, by eight lanes together, or both.
        let (by_lane, by_eight) = (random.pick(&[0_u32, 1, 3]), random.pick(&[0_u32, 1, 3]));
        let (factor, other) = (random.word() | 1, random.below(32));
        let _ = write!(
            text,
            "LOP3 R40, PT, R4, {by_lane:#x}, RZ, 0xc0, !PT
            SHF.R.U32.HI R41, RZ, 0x3, R0
            IMAD.U32 R41, PT, R41, {factor:#x}, RZ, !PT
            LOP3 R41, PT, R41, {by_eight:#x}, RZ, 0xc0, !PT
            IADD3 R40, PT, PT, R40, R41, RZ, !PT, !PT
            MOV R41, RZ, lanes=0xf
            STS.B32 R1, 0x0, R4
            LOOP:
            ISETP.U32.AND.LT P0, PT, R41, R40, PT, PT
            @!P0 BRA %DONE, PT
            BAR.SYNC
            LOP3 R42, PT, R1, {:#x}, RZ, 0x3c, !PT
            LDS.B32 R43, R42, 0x0
            IADD3 R20, PT, PT, R20, R43, R41, !PT, !PT
            BAR.SYNC
            STS.B32 R1, 0x0, R20
            IADD3 R41, PT, PT, R41, 0x1, RZ, !PT, !PT
            BRA %LOOP, PT
            DONE:\n",
            other * 64,
        );
        text += STORE;
        let world = World::new(program(&text), || random.word());
        // The same in Rust: in each turn the lanes that run read what the others had at its start.
        let mut shared: Vec<u32> = (0..LANES).map(|lane| world.input[lane * 16]).collect();
        let mut sums = [20_u32; LANES];
        let turns: Vec<u32> = (0..LANES as u32)
            .map(|lane| {
                (shared[lane as usize] & by_lane) + ((lane >> 3).wrapping_mul(factor) & by_eight)
            })
            .collect();
        for turn in 0..=6 {
            let before = shared.clone();
            for lane in (0..LANES).filter(|&lane| turn < turns[lane]) {
                let read = before[lane ^ other as usize];
                sums[lane] = sums[lane].wrapping_add(read).wrapping_add(turn);
                shared[lane] = sums[lane];
            }
        }
        let found = evaluate(&world);
        assert!((0..LANES).all(|lane| found[lane * 16] == sums[lane]), "{text}");
        (text, world)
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

/// Handles of textures of these kinds count from here.
const HANDLES: u32 = 0x1234;
const KINDS: [TextureKind; 7] = [
    TextureKind::D1,
    TextureKind::D1Array,
    TextureKind::D2,
    TextureKind::D2Array,
    TextureKind::D3,
    TextureKind::Cube,
    TextureKind::CubeArray,
];

/// Texels on each side of a texture's first level. The second and last one has half of that.
const TEXELS: usize = 4;
/// Where the bank has the handle of an image of whole numbers.
const COUNTS: u32 = 0x5c;

/// What is in a texture. `z` is the place in depth, or the layer, where the six sides of a cube are layers.
fn texel(level: usize, x: usize, y: usize, z: usize, component: usize) -> f32 {
    (level * 4096 + z * 256 + y * 32 + x * 4 + component) as f32 + 0.5
}

/// What is in one that is compared.
fn depth_texel(level: usize, x: usize, y: usize, z: usize) -> f32 {
    ((level * 5 + z * 7 + y * 4 + x) % 16) as f32 / 16.0
}

/// Texels to each side, and layers.
fn size(kind: TextureKind, level: usize) -> ([u32; 3], u32) {
    let side = (TEXELS >> level) as u32;
    match kind {
        TextureKind::D1 => ([side, 1, 1], 1),
        TextureKind::D1Array => ([side, 1, 1], 3),
        TextureKind::D2 | TextureKind::D2Rect => ([side, side, 1], 1),
        TextureKind::D2Array => ([side, side, 1], 3),
        TextureKind::D3 => ([side; 3], 1),
        TextureKind::Cube => ([side, side, 1], 6),
        TextureKind::CubeArray => ([side, side, 1], 12),
        TextureKind::Buffer => panic!("not a picture"),
    }
}

/// A texture on the device.
struct Sampled {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    sampler: vk::Sampler,
    aspect: vk::ImageAspectFlags,
    contents: Buffer,
    copies: Vec<vk::BufferImageCopy>,
}

impl Gpu {
    fn texture(&self, kind: TextureKind, is_depth: bool, is_image: bool) -> Sampled {
        self.texture_of(kind, is_depth, is_image, false)
    }

    /// An image of whole numbers, which start as 0.
    fn counts(&self) -> Sampled {
        self.texture_of(TextureKind::D2, false, true, true)
    }

    /// Makes a texture with two levels, and what is needed to fill it.
    fn texture_of(
        &self,
        kind: TextureKind,
        is_depth: bool,
        is_image: bool,
        counts: bool,
    ) -> Sampled {
        let device = &self.device;
        let (format, aspect) = if counts {
            (vk::Format::R32_UINT, vk::ImageAspectFlags::COLOR)
        } else if is_depth {
            (vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH)
        } else {
            (vk::Format::R32G32B32A32_SFLOAT, vk::ImageAspectFlags::COLOR)
        };
        let (image_type, view_type) = match kind {
            TextureKind::D1 => (vk::ImageType::TYPE_1D, vk::ImageViewType::TYPE_1D),
            TextureKind::D1Array => (vk::ImageType::TYPE_1D, vk::ImageViewType::TYPE_1D_ARRAY),
            TextureKind::D2 | TextureKind::D2Rect => {
                (vk::ImageType::TYPE_2D, vk::ImageViewType::TYPE_2D)
            }
            TextureKind::D2Array => (vk::ImageType::TYPE_2D, vk::ImageViewType::TYPE_2D_ARRAY),
            TextureKind::D3 => (vk::ImageType::TYPE_3D, vk::ImageViewType::TYPE_3D),
            TextureKind::Cube => (vk::ImageType::TYPE_2D, vk::ImageViewType::CUBE),
            TextureKind::CubeArray => (vk::ImageType::TYPE_2D, vk::ImageViewType::CUBE_ARRAY),
            TextureKind::Buffer => panic!("not a picture"),
        };
        let mut words = Vec::new();
        let mut copies = Vec::new();
        let layers = size(kind, 0).1;
        let extent = |[width, height, depth]: [u32; 3]| vk::Extent3D { width, height, depth };
        for level in 0..2 {
            let ([width, height, depth], _) = size(kind, level);
            let layer = vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: level as u32,
                layer_count: layers,
                ..Default::default()
            };
            copies.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(words.len() as u64 * 4)
                    .image_subresource(layer)
                    .image_extent(extent([width, height, depth])),
            );
            for z in 0..(depth * layers) as usize {
                for y in 0..height as usize {
                    for x in 0..width as usize {
                        if counts {
                            words.push(0);
                        } else if is_depth {
                            words.push(depth_texel(level, x, y, z).to_bits());
                        } else {
                            let all = [0, 1, 2, 3].map(|part| texel(level, x, y, z, part));
                            words.extend(all.map(f32::to_bits));
                        }
                    }
                }
            }
        }
        let contents = self.buffer(&words, vk::BufferUsageFlags::TRANSFER_SRC);
        let is_cube = matches!(kind, TextureKind::Cube | TextureKind::CubeArray);
        let flags = if is_cube {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        };
        let use_as =
            if is_image { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::SAMPLED };
        // SAFETY: every object is of this device, and `draw` destroys them after their last use.
        unsafe {
            let info = vk::ImageCreateInfo::default()
                .flags(flags)
                .image_type(image_type)
                .format(format)
                .extent(extent(size(kind, 0).0))
                .mip_levels(2)
                .array_layers(layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(use_as | vk::ImageUsageFlags::TRANSFER_DST);
            let image = device.create_image(&info, None).expect("an image");
            let needs = device.get_image_memory_requirements(image);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(needs.memory_type_bits.trailing_zeros());
            let memory = device.allocate_memory(&info, None).expect("memory");
            device.bind_image_memory(image, memory, 0).expect("memory for the image");
            let range = vk::ImageSubresourceRange {
                aspect_mask: aspect,
                level_count: 2,
                layer_count: layers,
                ..Default::default()
            };
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(view_type)
                .format(format)
                .subresource_range(range);
            let view = device.create_image_view(&info, None).expect("a view");
            let edge = vk::SamplerAddressMode::CLAMP_TO_EDGE;
            let info = vk::SamplerCreateInfo::default()
                .address_mode_u(edge)
                .address_mode_v(edge)
                .address_mode_w(edge)
                .compare_enable(is_depth)
                .compare_op(vk::CompareOp::LESS_OR_EQUAL)
                .max_lod(vk::LOD_CLAMP_NONE);
            let sampler = device.create_sampler(&info, None).expect("a sampler");
            Sampled { image, memory, view, sampler, aspect, contents, copies }
        }
    }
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
    /// What the second colour holds.
    second: TexelKind,
    /// The mesh registers, and the header for whole primitives.
    mesh: [u32; 3],
    of_primitives: Option<[u32; 32]>,
    state: State,
}

/// Where memory has the bank once more, and where the bank has this address.
const MEMORY: u64 = 0x5_0000_0000;
const POINTER: u32 = 0x20;

impl Memory for Drawn {
    fn constant(&mut self, _: u8, offset: u32) -> u32 {
        self.bank.get(offset as usize / 4).copied().unwrap_or(0)
    }
    fn load(&mut self, address: u64, _: u8) -> Option<u32> {
        let offset = u32::try_from(address.checked_sub(MEMORY)?).ok()?;
        Some(Memory::constant(self, 0, offset))
    }
    fn store(&mut self, _: u64, _: u8, _: u32) -> bool {
        false
    }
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
        let number = handle.checked_sub(HANDLES)? as usize;
        if number == KINDS.len() {
            return Some((TextureKind::D2, TexelKind::Uint));
        }
        Some((*KINDS.get(number)?, TexelKind::Float))
    }
    fn is_pointer(&mut self, _: u32, offset: u32) -> bool {
        offset == POINTER
    }
    fn compute(&self) -> ComputeSizes {
        ComputeSizes::default()
    }
    fn mesh(&self) -> [u32; 3] {
        self.mesh
    }
    fn primitive_header(&self) -> Option<[u32; 32]> {
        self.of_primitives
    }
    fn is_of_primitive(&mut self, location: u32) -> bool {
        let bytes: Vec<u8> =
            self.of_primitives.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
        bytes.get(54 + location as usize / 2).is_some_and(|two| two >> (location % 2 * 4) & 15 != 0)
    }
    fn attribute(&mut self, location: u32) -> TexelKind {
        if location == 2 { TexelKind::Uint } else { TexelKind::Float }
    }
    fn times_w(&self) -> u32 {
        self.state.times_w
    }
    fn undoes_w(&self) -> bool {
        self.state.undoes_w
    }
    fn alpha_test(&self) -> Option<AlphaTest> {
        self.state.alpha_test
    }
    fn has_two_sources(&self) -> bool {
        self.state.has_two_sources
    }
    fn point_size(&self) -> Option<u32> {
        self.state.point_size
    }
    fn is_y_negated(&self) -> bool {
        self.state.is_y_negated
    }
    fn target(&mut self, index: u32) -> TexelKind {
        if index == 1 { self.second } else { TexelKind::Float }
    }
}

/// Where a vertex is, what it brings as floats, and as whole numbers.
type Vertex = [[u32; 4]; 3];

/// What is drawn: a triangle, or as many task workgroups.
enum What<'a> {
    Triangle(&'a [Vertex; 3]),
    Meshes(u32),
}

impl Gpu {
    /// Draws to two colours and a depth. Each shader's set is its place in the list. Every constant buffer has `bank`. Gives the pixels of each, four words for a colour.
    fn draw(
        &self,
        shaders: &[(Stage, &Translation)],
        bank: &[u32],
        what: &What<'_>,
        second: TexelKind,
        name: &str,
    ) -> [Vec<u32>; 3] {
        const COLOR: vk::Format = vk::Format::R32G32B32A32_SFLOAT;
        const DEPTH: vk::Format = vk::Format::D32_SFLOAT;
        let second = match second {
            TexelKind::Float => COLOR,
            TexelKind::Uint => vk::Format::R32G32B32A32_UINT,
            TexelKind::Sint => vk::Format::R32G32B32A32_SINT,
        };
        let device = &self.device;
        let mut bank = bank.to_vec();
        let ends = bank.len();
        bank.resize(0x1_0000 / 4, 0);
        let vertices =
            if let What::Triangle(vertices) = what { *vertices } else { &[[[0; 4]; 3]; 3] };
        let vertices: Vec<u32> = vertices.iter().flatten().flatten().copied().collect();
        let usage = vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER;
        let constants = self.buffer(&bank, usage);
        let vertices = self.buffer(&vertices, vk::BufferUsageFlags::VERTEX_BUFFER);
        // The buffers of programs that read them by address, and a table of them. Behind each buffer are ones, which nobody reads.
        let mut by_address = Vec::new();
        let mut table = vec![0; 4 * 128];
        for (_, shader) in shaders {
            let first = shader.first_row.unwrap_or(0) as usize;
            let resources = shader.resources.iter().filter(|_| shader.first_row.is_some());
            for (row, resource) in
                table.as_chunks_mut::<4>().0.iter_mut().skip(first).zip(resources)
            {
                // No more than there is, and no more than is read.
                let words = match resource {
                    Resource::ConstantBuffer { size, .. } => ends.min(*size as usize / 4),
                    Resource::StorageBuffer { offset: POINTER, .. } => ends,
                    other => panic!("{other:?} is not in a draw"),
                };
                let mut words = bank[..words].to_vec();
                words.resize(words.len().next_multiple_of(4), 0);
                let size = words.len() as u32 * 4;
                words.extend([!0; 64]);
                let (buffer, address) = self.addressed(&words);
                row.copy_from_slice(&[address as u32, (address >> 32) as u32, size, 0]);
                by_address.push(buffer);
            }
        }
        let mut pushed = [0_u32; 8];
        if !by_address.is_empty() {
            let (buffer, address) = self.addressed(&table);
            by_address.push(buffer);
            let address = [address as u32, (address >> 32) as u32];
            pushed[..4].copy_from_slice(&[address, address].concat());
        }
        let pixels = SIDE * SIDE;
        let sizes = [pixels * 4, pixels * 4, pixels];
        let results =
            sizes.map(|size| self.buffer(&vec![0; size], vk::BufferUsageFlags::TRANSFER_DST));
        let extent = vk::Extent2D { width: SIDE as u32, height: SIDE as u32 };
        // SAFETY: every object is of this device, lives until the commands have ended, and is destroyed once. Both modules
        // have passed spirv-val. The copies stay in the mapped ranges.
        unsafe {
            let image = |format, usage, aspect_mask| {
                let info = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(extent.into())
                    .mip_levels(1)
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
                    level_count: 1,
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
            let textures: Vec<Vec<Option<Sampled>>> = shaders
                .iter()
                .map(|(_, shader)| {
                    let texture = |resource: &Resource| match *resource {
                        Resource::Texture { kind, depth, .. } => {
                            Some(self.texture(kind, depth, false))
                        }
                        Resource::Image { offset: COUNTS, .. } => Some(self.counts()),
                        Resource::Image { kind, .. } => Some(self.texture(kind, false, true)),
                        _ => None,
                    };
                    shader.resources.iter().map(texture).collect()
                })
                .collect();
            let textures_of_all = || textures.iter().flatten().flatten();
            let color = |format| {
                let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
                image(format, usage, vk::ImageAspectFlags::COLOR)
            };
            let depth_usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
            let images = [
                color(COLOR),
                color(second),
                image(DEPTH, depth_usage, vk::ImageAspectFlags::DEPTH),
            ];

            let module = |(_, shader): &(Stage, &Translation)| {
                let info = vk::ShaderModuleCreateInfo::default().code(&shader.spirv);
                device.create_shader_module(&info, None).expect("a module")
            };
            let modules: Vec<_> = shaders.iter().map(module).collect();
            let flag = |(stage, _): &(Stage, &Translation)| match stage {
                Stage::Vertex => vk::ShaderStageFlags::VERTEX,
                Stage::Task => vk::ShaderStageFlags::TASK_EXT,
                Stage::Mesh => vk::ShaderStageFlags::MESH_EXT,
                _ => vk::ShaderStageFlags::FRAGMENT,
            };
            let flags: Vec<_> = shaders.iter().map(flag).collect();
            let mut group_sizes = shaders.iter().map(|_| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(32)
            });
            let mut group_sizes: Vec<_> = group_sizes.by_ref().collect();
            let stages: Vec<_> = (0..)
                .zip(&mut group_sizes)
                .map(|(at, group_size): (usize, _)| {
                    let stage = vk::PipelineShaderStageCreateInfo::default()
                        .stage(flags[at])
                        .module(modules[at])
                        .name(c"main");
                    if !shaders[at].1.needs_subgroup32 {
                        return stage;
                    }
                    stage
                        .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                        .push_next(group_size)
                })
                .collect();
            let kinds_of = |(_, shader): &(Stage, &Translation)| -> Vec<vk::DescriptorType> {
                let kind = |resource: &Resource| match resource {
                    Resource::ConstantBuffer { .. } => vk::DescriptorType::UNIFORM_BUFFER,
                    Resource::Texture { .. } => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    Resource::Image { .. } => vk::DescriptorType::STORAGE_IMAGE,
                    Resource::StorageBuffer { offset: POINTER, .. } => {
                        vk::DescriptorType::STORAGE_BUFFER
                    }
                    other => panic!("{other:?} is not in a draw"),
                };
                let resources = shader.resources.iter().filter(|_| shader.first_row.is_none());
                resources.map(kind).collect()
            };
            let kinds: Vec<_> = shaders.iter().map(kinds_of).collect();
            // A set for each stage.
            let set_layout = |stage: usize| {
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
            };
            let layouts: Vec<_> = (0..shaders.len()).map(set_layout).collect();
            let of_meshes = shaders.iter().zip(&flags).filter(|((_, s), _)| s.first_row.is_some());
            let of_meshes =
                of_meshes.fold(vk::ShaderStageFlags::empty(), |all, (_, &one)| all | one);
            let constants_pushed =
                [vk::PushConstantRange::default().stage_flags(of_meshes).size(32)];
            let mut info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            if !of_meshes.is_empty() {
                info = info.push_constant_ranges(&constants_pushed);
            }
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
            let formats_of_colors = [COLOR, second];
            let mut formats = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&formats_of_colors)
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

            let sizes = [
                vk::DescriptorType::UNIFORM_BUFFER,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                vk::DescriptorType::STORAGE_BUFFER,
            ]
            .map(|ty| vk::DescriptorPoolSize { ty, descriptor_count: 8 });
            let info = vk::DescriptorPoolCreateInfo::default().max_sets(3).pool_sizes(&sizes);
            let descriptors = device.create_descriptor_pool(&info, None).expect("descriptors");
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptors)
                .set_layouts(&layouts);
            let sets = device.allocate_descriptor_sets(&info).expect("the sets");
            for ((&set, kinds), textures) in sets.iter().zip(&kinds).zip(&textures) {
                for ((binding, &kind), texture) in (0..).zip(kinds).zip(textures) {
                    let buffer = [vk::DescriptorBufferInfo {
                        buffer: constants.buffer,
                        offset: 0,
                        range: constants.size,
                    }];
                    let image = [texture.as_ref().map_or_else(Default::default, |texture| {
                        vk::DescriptorImageInfo {
                            sampler: texture.sampler,
                            image_view: texture.view,
                            image_layout: vk::ImageLayout::GENERAL,
                        }
                    })];
                    let write = vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding)
                        .descriptor_type(kind);
                    let write = if texture.is_none() {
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
                let textures = textures_of_all().map(|texture| (texture.image, texture.aspect));
                let images = images.iter().map(|&(image, _, _, aspect)| (image, aspect));
                let barriers: Vec<_> = images
                    .chain(textures)
                    .map(|(image, aspect_mask)| {
                        vk::ImageMemoryBarrier::default()
                            .src_access_mask(access)
                            .dst_access_mask(access)
                            .old_layout(old_layout)
                            .new_layout(new_layout)
                            .image(image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask,
                                level_count: vk::REMAINING_MIP_LEVELS,
                                layer_count: vk::REMAINING_ARRAY_LAYERS,
                                ..Default::default()
                            })
                    })
                    .collect();
                let all = vk::PipelineStageFlags::ALL_COMMANDS;
                let none = vk::DependencyFlags::empty();
                device.cmd_pipeline_barrier(list, all, all, none, &[], &[], &barriers);
            };
            barrier(vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            let general = vk::ImageLayout::GENERAL;
            for Sampled { image, contents, copies, .. } in textures_of_all() {
                device.cmd_copy_buffer_to_image(list, contents.buffer, *image, general, copies);
            }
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
            if !of_meshes.is_empty() {
                let bytes: Vec<u8> = pushed.iter().flat_map(|word| word.to_ne_bytes()).collect();
                device.cmd_push_constants(list, layout, of_meshes, 0, &bytes);
            }
            match (what, &self.meshes) {
                (What::Meshes(count), Some(meshes)) => {
                    meshes.cmd_draw_mesh_tasks(list, *count, 1, 1)
                }
                _ => device.cmd_draw(list, 3, 1, 0, 5),
            }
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
            for texture in textures_of_all() {
                device.destroy_sampler(texture.sampler, None);
                device.destroy_image_view(texture.view, None);
                device.destroy_image(texture.image, None);
                device.free_memory(texture.memory, None);
                device.destroy_buffer(texture.contents.buffer, None);
                device.free_memory(texture.contents.memory, None);
            }
            for (image, memory, view, _) in images {
                device.destroy_image_view(view, None);
                device.destroy_image(image, None);
                device.free_memory(memory, None);
            }
            for buffer in results.iter().chain([&constants, &vertices]).chain(&by_address) {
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
            let mut drawn = Drawn {
                code: program(text),
                header,
                bank: bank.clone(),
                second: TexelKind::Float,
                mesh: [0; 3],
                of_primitives: None,
                state: State::default(),
            };
            let host = gpu
                .as_ref()
                .map_or(HostProfile { formatless_reads: true, ..HostProfile::default() }, |gpu| {
                    gpu.host
                });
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
        let [color, more, depth] = gpu.draw(
            &[(Stage::Vertex, &first), (Stage::Fragment, &second)],
            &bank,
            &What::Triangle(&vertices),
            TexelKind::Float,
            &name,
        );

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

/// Whole numbers from an attribute to a colour, bit for bit, and a mask that takes out every other column. The numbers are
/// ones that a float instruction would change.
#[test]
fn whole_colours_and_a_sample_mask() {
    let vertex = "
        ALD R4, RZ, 0x80, RZ, more=0x3
        ALD R8, RZ, 0xa0, RZ, more=0x3
        AST RZ, 0x70, RZ, R4, more=0x3
        AST RZ, 0x80, RZ, R8, more=0x3
        EXIT PT";
    let pixel = "
        IPA.CONSTANT R4, PT, 0x20, RZ
        IPA.CONSTANT R5, PT, 0x21, RZ
        IPA.CONSTANT R6, PT, 0x22, RZ
        IPA.CONSTANT R7, PT, 0x23, RZ
        IPA.PASS R0, PT, 0x1c, RZ
        IPA.PASS R1, PT, 0x1d, RZ
        MOV R2, RZ, lanes=0xf
        MOV R3, RZ, lanes=0xf
        F2I.S.TO_32.FROM_F32.RZ R8, R0
        MOV R9, 0x3e800000, lanes=0xf
        EXIT PT";
    let mut header = [0; 32];
    // Four components of one corner, two colours, and both a mask and a depth.
    header[6] = 0b01_01_01_01;
    (header[18], header[19]) = (0xff, 3);
    let numbers = [1, 0x7fa1_2345, 0xffff_ffff, 0x8000_0001];
    let gpu = Gpu::new();
    for second in [TexelKind::Uint, TexelKind::Sint] {
        let translated = |stage, text: &str, header| {
            let mut drawn = Drawn {
                code: program(text),
                header,
                bank: Vec::new(),
                second,
                mesh: [0; 3],
                of_primitives: None,
                state: State::default(),
            };
            let host = gpu
                .as_ref()
                .map_or(HostProfile { formatless_reads: true, ..HostProfile::default() }, |gpu| {
                    gpu.host
                });
            let translation = translate(stage, set(stage), &mut drawn, &host);
            let translation = translation.expect("a translation");
            validate(&translation.spirv);
            translation
        };
        let shaders = [
            (Stage::Vertex, &translated(Stage::Vertex, vertex, [0; 32])),
            (Stage::Fragment, &translated(Stage::Fragment, pixel, header)),
        ];
        let Some(gpu) = &gpu else { continue };
        let vertices = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]]
            .map(|[x, y]: [f32; 2]| [[x, y, 0.5, 1.0].map(f32::to_bits), [0; 4], numbers]);
        let [color, more, depth] =
            gpu.draw(&shaders, &[], &What::Triangle(&vertices), second, "Whole colours");
        for at in 0..SIDE * SIDE {
            let is_drawn = at % SIDE % 2 == 1;
            let clear = CLEAR.to_bits();
            let place = [at % SIDE, at / SIDE].map(|place| (place as f32 + 0.5).to_bits());
            let first = if is_drawn { [place[0], place[1], 0, 0] } else { [clear; 4] };
            assert_eq!(color[at * 4..][..4], first, "{}: {second:?}, pixel {at}", gpu.name);
            if is_drawn {
                assert_eq!(more[at * 4..][..4], numbers, "{}: {second:?}, pixel {at}", gpu.name);
            }
            let expected: f32 = if is_drawn { 0.25 } else { 1.0 };
            assert_eq!(f32::from_bits(depth[at]), expected, "{}: pixel {at}", gpu.name);
        }
    }
    eprintln!("{}: whole colours and a sample mask", name_of(gpu.as_ref()));
}

/// How the eight words of the two colours come out for a pixel.
type Expected = fn(usize, usize) -> [f32; 8];

/// Reads textures of all kinds in all ways that are translated, and compares each pixel with what is in the texture.
///
/// At the start of each program, R20 and R21 are the pixel's place in a texture that covers the picture, R22 is 0.5, R24 and R25
/// are a texel's numbers in the first level, R27 is 1 as a whole number, and R28 the level 1.0. Handles stand from 0x40 on.
#[test]
fn textures() {
    let vertex = "
        ALD R4, RZ, 0x80, RZ, more=0x3
        AST RZ, 0x70, RZ, R4, more=0x3
        EXIT PT";
    let start = "
        IPA.PASS R20, PT, 0x1c, RZ
        IPA.PASS R21, PT, 0x1d, RZ
        F2I.S.TO_32.FROM_F32.RZ R24, R20
        F2I.S.TO_32.FROM_F32.RZ R25, R21
        SHF.R.U32.HI R24, RZ, 0x1, R24
        SHF.R.U32.HI R25, RZ, 0x1, R25
        FMUL R20, R20, 0x3e000000
        FMUL R21, R21, 0x3e000000
        MOV R22, 0x3f000000, lanes=0xf
        MOV R27, 0x1, lanes=0xf
        MOV R28, 0x3f800000, lanes=0xf
        MOV R0, RZ, lanes=0xf
        MOV R1, RZ, lanes=0xf
        MOV R2, RZ, lanes=0xf
        MOV R3, RZ, lanes=0xf
        MOV R4, RZ, lanes=0xf
        MOV R5, RZ, lanes=0xf
        MOV R6, RZ, lanes=0xf
        MOV R7, RZ, lanes=0xf
        ";
    let cases: &[(&str, &str, Expected)] = &[
        (
            "2D by its texels, and each way to choose a level",
            "TLD.SCR.2D.LZ R0, R2, PT, R24, R25, c[0x0][0x48], mask=0xf
            MOV R26, 0x40400000, lanes=0xf
            TEX.SCR.2D.LL R4, RZ, PT, R20, R28, c[0x0][0x48], mask=0x5
            TEX.SCR.2D R6, RZ, PT, R20, R21, c[0x0][0x48], mask=0x2
            TEX.SCR.2D.LB R7, RZ, PT, R20, R26, c[0x0][0x48], mask=0x8",
            |x, y| {
                let near = |part| texel(0, x / 2, y / 2, 0, part);
                let far = |part| texel(1, x / 4, y / 4, 0, part);
                [near(0), near(1), near(2), near(3), far(0), far(2), near(1), far(3)]
            },
        ),
        (
            "2D with offsets: 1 and -1, clamped at the edges",
            "MOV R26, 0xf1, lanes=0xf
            TEX.2D.LZ.AOFFI R0, R2, PT, R20, R26, c[0x0][0x48], mask=0xf",
            |x, y| {
                let (x, y) = (x / 2, y / 2);
                let moved = |part| texel(0, (x + 1).min(3), y.saturating_sub(1), 0, part);
                [moved(0), moved(1), moved(2), moved(3), 0.0, 0.0, 0.0, 0.0]
            },
        ),
        (
            "2D with offsets that depend on the place: 0 or 1, and 0 or -1",
            "SHF.L.U32 R26, R25, 0x4, RZ
            LOP3 R26, PT, R26, 0x10, RZ, 0xc0, !PT
            IMAD.U32 R26, PT, R26, 0xf, RZ, !PT
            LOP3 R30, PT, R24, 0x1, RZ, 0xc0, !PT
            IADD3 R26, PT, PT, R26, R30, RZ, !PT, !PT
            TEX.2D.LZ.AOFFI R0, R2, PT, R20, R26, c[0x0][0x48], mask=0xf
            LOP3 R30, PT, R24, 0x2, RZ, 0xc0, !PT
            SHF.R.U32.HI R30, RZ, 0x1, R30
            IMAD.U32 R26, PT, R30, 0xf, RZ, !PT
            TLD.2D.LZ.AOFFI R4, R6, PT, R24, R26, c[0x0][0x48], mask=0xf",
            |x, y| {
                let (x, y) = (x / 2, y / 2);
                let one = |part| texel(0, (x + x % 2).min(3), y - y % 2, 0, part);
                let other = |part| texel(0, x - x / 2, y, 0, part);
                [one(0), one(1), one(2), one(3), other(0), other(1), other(2), other(3)]
            },
        ),
        (
            "2D, the four texels around a corner",
            "MOV R20, 0x3f000000, lanes=0xf
            MOV R21, 0x3f000000, lanes=0xf
            TLD4.2D.G R0, R2, PT, R20, RZ, c[0x0][0x48], mask=0xf
            MOV R26, 0xff01, lanes=0xf
            TLD4.2D.A.AOFFI R4, R6, PT, R20, R26, c[0x0][0x48], mask=0xf",
            |_, _| {
                let four = |x: usize, y: usize, part| {
                    [[0, 1], [1, 1], [1, 0], [0, 0]].map(|[a, b]| texel(0, x + a, y + b, 0, part))
                };
                let ([a, b, c, d], [e, f, g, h]) = (four(1, 1, 1), four(2, 0, 3));
                [a, b, c, d, e, f, g, h]
            },
        ),
        (
            "1D, and one layer of a 1D array",
            "TEX.1D.LZ R0, R2, PT, R20, RZ, c[0x0][0x40], mask=0xf
            MOV R19, R20, lanes=0xf
            MOV R18, 0x2, lanes=0xf
            TEX.ARRAY_1D.LL R4, R6, PT, R18, R28, c[0x0][0x44], mask=0xf",
            |x, _| {
                let near = |part| texel(0, x / 2, 0, 0, part);
                let far = |part| texel(1, x / 4, 0, 2, part);
                [near(0), near(1), near(2), near(3), far(0), far(1), far(2), far(3)]
            },
        ),
        (
            "a layer of a 2D array, in one group and halved, with the handle in a register",
            "MOV R31, c[0x0][0x4c], lanes=0xf
            MOV R16, 0x2, lanes=0xf
            MOV R17, R20, lanes=0xf
            MOV R18, R21, lanes=0xf
            TEX.ARRAY_2D.LZ R0, R2, PT, R16, R31, mask=0xf
            MOV R19, R28, lanes=0xf
            TEX.SCR.ARRAY_2D.LL R4, R6, PT, R16, R18, c[0x0][0x4c], mask=0xf",
            |x, y| {
                let near = |part| texel(0, x / 2, y / 2, 2, part);
                let far = |part| texel(1, x / 4, y / 4, 2, part);
                [near(0), near(1), near(2), near(3), far(0), far(1), far(2), far(3)]
            },
        ),
        (
            "a texel of a 2D array and of a 3D texture, with the handle in a uniform register",
            "ULDC.B32 UR4, c[0x0][0x50]
            MOV R23, 0x1, lanes=0xf
            TLD.ARRAY_2D.LZ R0, R2, PT, R23, RZ, c[0x0][0x4c], mask=0xf
            MOV R26, 0x3, lanes=0xf
            TLD.3D.LZ R4, R6, PT, R24, RZ, UR4, mask=0xf",
            |x, y| {
                let near = |z, part| texel(0, x / 2, y / 2, z, part);
                let [a, b, c, d] = [0, 1, 2, 3].map(|part| near(1, part));
                let [e, f, g, h] = [0, 1, 2, 3].map(|part| near(3, part));
                [a, b, c, d, e, f, g, h]
            },
        ),
        (
            "3D, both levels",
            "MOV R22, 0x3f600000, lanes=0xf
            TEX.3D.LZ R0, R2, PT, R20, RZ, c[0x0][0x50], mask=0xf
            TEX.3D.LL R4, R6, PT, R20, R28, c[0x0][0x50], mask=0xf",
            |x, y| {
                let near = |part| texel(0, x / 2, y / 2, 3, part);
                let far = |part| texel(1, x / 4, y / 4, 1, part);
                [near(0), near(1), near(2), near(3), far(0), far(1), far(2), far(3)]
            },
        ),
        (
            "a cube's side to -z, and the second cube's of an array",
            "FMUL R20, R20, 0x40000000
            FMUL R21, R21, 0x40000000
            FADD R20, R20, 0xbf800000
            FADD R21, R21, 0xbf800000
            MOV R22, 0xbf800000, lanes=0xf
            TEX.CUBE.LZ R0, R2, PT, R20, RZ, c[0x0][0x54], mask=0xf
            MOV R16, 0x1, lanes=0xf
            MOV R17, R20, lanes=0xf
            MOV R18, R21, lanes=0xf
            MOV R19, R22, lanes=0xf
            TEX.ARRAY_CUBE.LZ R4, R6, PT, R16, RZ, c[0x0][0x58], mask=0xf",
            |x, y| {
                // On that side the first coordinate goes against x, and the second against y.
                let near = |z, part| texel(0, 3 - x / 2, 3 - y / 2, z, part);
                let [a, b, c, d] = [0, 1, 2, 3].map(|part| near(5, part));
                let [e, f, g, h] = [0, 1, 2, 3].map(|part| near(11, part));
                [a, b, c, d, e, f, g, h]
            },
        ),
        (
            "a depth that is compared, in 2D, in an array and for four texels",
            "MOV R26, 0x3ec80000, lanes=0xf
            TEX.2D.DC.LZ R0, RZ, PT, R20, R26, c[0x0][0x48], mask=0x1
            MOV R16, 0x1, lanes=0xf
            MOV R17, R20, lanes=0xf
            MOV R18, R21, lanes=0xf
            MOV R29, R26, lanes=0xf
            TEX.ARRAY_2D.DC.LL R1, RZ, PT, R16, R28, c[0x0][0x4c], mask=0x1
            MOV R20, 0x3f000000, lanes=0xf
            MOV R21, 0x3f000000, lanes=0xf
            TLD4.2D.DC.R R4, R6, PT, R20, R26, c[0x0][0x48], mask=0xf",
            |x, y| {
                let passes = |depth: f32| f32::from(u8::from(0.390_625 <= depth));
                let [a, b, c, d] =
                    [[1, 2], [2, 2], [2, 1], [1, 1]].map(|[x, y]| passes(depth_texel(0, x, y, 0)));
                let first = passes(depth_texel(0, x / 2, y / 2, 0));
                [first, passes(depth_texel(1, x / 4, y / 4, 1)), 0.0, 0.0, a, b, c, d]
            },
        ),
        (
            "images: a load from a layer, stores that a load finds, and one that does not happen",
            "MOV R26, 0x2, lanes=0xf
            MOV R30, c[0x0][0x4c], lanes=0xf
            SULD.P.ARRAY_2D R8, PT, R24, R30, mask=0xf
            FADD R12, R9, 0x3f800000
            FADD R13, R8, 0x3f800000
            FADD R14, R11, 0x3f800000
            FADD R15, R10, 0x3f800000
            MOV R26, RZ, lanes=0xf
            SUST.P.ARRAY_2D R24, R12, R30, mask=0xf
            SULD.P.ARRAY_2D R0, PT, R24, R30, mask=0xf
            MOV R26, 0x2, lanes=0xf
            @!PT SUST.P.ARRAY_2D R24, RZ, R30, mask=0xf
            MOV R31, c[0x0][0x50], lanes=0xf
            SUST.P.3D R24, R12, R31, mask=0xf
            SULD.P.3D R4, PT, R24, R31, mask=0x3
            MOV R26, 0x1, lanes=0xf
            SULD.P.3D R6, PT, R24, R31, mask=0xc",
            |x, y| {
                let of = |z, part| texel(0, x / 2, y / 2, z, part);
                let [a, b, c, d] = [1, 0, 3, 2].map(|part| of(2, part) + 1.0);
                [a, b, c, d, a, b, of(1, 2), of(1, 3)]
            },
        ),
        (
            // Four pixels go to one texel, in any order.
            "atomics on an image",
            "IADD3 R4, PT, PT, R24, 0x64, RZ, !PT, !PT
            SURED.2D.U32.STRONG_GPU.MAX R24, R4, c[0x0][0x5c]
            SURED.2D.U32.STRONG_GPU.OR R24, R25, c[0x0][0x5c]
            SUATOM.2D.U32.STRONG_GPU.ADD R0, PT, R24, RZ, c[0x0][0x5c]
            I2F.U.TO_F32.FROM_32 R0, R0
            SULD.P.2D R1, PT, R24, c[0x0][0x5c], mask=0x1
            I2F.U.TO_F32.FROM_32 R1, R1
            MOV R2, RZ, lanes=0xf
            MOV R3, RZ, lanes=0xf
            MOV R4, RZ, lanes=0xf",
            |x, y| {
                let value = ((x / 2 + 100) | (y / 2)) as f32;
                [value, value, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            },
        ),
        (
            "results of 16 bits",
            "TEX.2D.LZ.F16 R8, R9, PT, R20, RZ, c[0x0][0x48], mask=0xf
            TEX.2D.LZ.F16 R10, RZ, PT, R20, RZ, c[0x0][0x48], mask=0x5
            F2F.TO_F32.FROM_F16 R0, R8
            SHF.R.U32.HI R8, RZ, 0x10, R8
            F2F.TO_F32.FROM_F16 R1, R8
            F2F.TO_F32.FROM_F16 R2, R9
            SHF.R.U32.HI R9, RZ, 0x10, R9
            F2F.TO_F32.FROM_F16 R3, R9
            F2F.TO_F32.FROM_F16 R4, R10
            SHF.R.U32.HI R10, RZ, 0x10, R10
            F2F.TO_F32.FROM_F16 R5, R10
            MOV R6, RZ, lanes=0xf
            MOV R7, RZ, lanes=0xf",
            |x, y| {
                let [a, b, c, d] = [0, 1, 2, 3].map(|part| texel(0, x / 2, y / 2, 0, part));
                [a, b, c, d, a, c, 0.0, 0.0]
            },
        ),
        (
            "the level that a sample would take: half a texel for each pixel, and then two",
            "TMML.2D R0, RZ, R20, RZ, c[0x0][0x48], mask=0x3
            FMUL.M4 R20, R20, 0x3f800000
            FMUL.M4 R21, R21, 0x3f800000
            TMML.2D R2, RZ, R20, RZ, c[0x0][0x48], mask=0x3
            I2F.U.TO_F32.FROM_32 R0, R0
            I2F.U.TO_F32.FROM_32 R1, R1
            I2F.U.TO_F32.FROM_32 R2, R2
            I2F.U.TO_F32.FROM_32 R3, R3",
            |_, _| [65280.0, 0.0, 256.0, 256.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            "sizes",
            "TXQ.DIMENSION R0, R2, R27, c[0x0][0x4c], mask=0xf
            TXQ.DIMENSION R4, R6, RZ, c[0x0][0x50], mask=0xf
            I2F.U.TO_F32.FROM_32 R0, R0
            I2F.U.TO_F32.FROM_32 R1, R1
            I2F.U.TO_F32.FROM_32 R2, R2
            I2F.U.TO_F32.FROM_32 R3, R3
            I2F.U.TO_F32.FROM_32 R4, R4
            I2F.U.TO_F32.FROM_32 R5, R5
            I2F.U.TO_F32.FROM_32 R6, R6
            I2F.U.TO_F32.FROM_32 R7, R7",
            |_, _| [2.0, 2.0, 3.0, 2.0, 4.0, 4.0, 4.0, 2.0],
        ),
    ];
    let mut header = [0; 32];
    header[18] = 0xff;
    let mut bank = vec![0; 16];
    bank.extend((0..=KINDS.len() as u32).map(|at| HANDLES + at));
    let gpu = Gpu::new();
    let translated = |stage, text: &str, header| {
        let mut drawn = Drawn {
            code: program(text),
            header,
            bank: bank.clone(),
            second: TexelKind::Float,
            mesh: [0; 3],
            of_primitives: None,
            state: State::default(),
        };
        let host = gpu
            .as_ref()
            .map_or(HostProfile { formatless_reads: true, ..HostProfile::default() }, |gpu| {
                gpu.host
            });
        let translation = translate(stage, set(stage), &mut drawn, &host).expect("a translation");
        validate(&translation.spirv);
        translation
    };
    let vertex = translated(Stage::Vertex, vertex, [0; 32]);
    let vertices = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]]
        .map(|[x, y]: [f32; 2]| [[x, y, 0.5, 1.0].map(f32::to_bits), [0; 4], [0; 4]]);
    let mut wrong = String::new();
    for (name, text, expected) in cases {
        let pixel = translated(Stage::Fragment, &format!("{start}{text}\nEXIT PT"), header);
        let Some(gpu) = &gpu else { continue };
        let [color, more, _] = gpu.draw(
            &[(Stage::Vertex, &vertex), (Stage::Fragment, &pixel)],
            &bank,
            &What::Triangle(&vertices),
            TexelKind::Float,
            name,
        );
        for at in 0..SIDE * SIDE {
            let (x, y) = (at % SIDE, at / SIDE);
            let found = [&color[at * 4..][..4], &more[at * 4..][..4]].concat();
            let found: Vec<f32> = found.into_iter().map(f32::from_bits).collect();
            let expected = expected(x, y);
            if found.iter().zip(expected).any(|(&found, expected)| found != expected) {
                let _ = writeln!(wrong, "{name}, pixel {x} {y}: {found:?} for {expected:?}");
                break;
            }
        }
    }
    eprintln!("{}: {} programs that read textures", name_of(gpu.as_ref()), cases.len());
    assert!(wrong.is_empty(), "{wrong}");
}
