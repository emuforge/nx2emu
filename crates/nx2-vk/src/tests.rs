//! Each test runs on every card of the computer that the renderer accepts, software included, with the validation layer.
//! What is expected is computed here in plain Rust, without the renderer's own tables.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nx2_gpu::{Dirty, Mappings, ShaderStage, SpaceKind};
use nx2_mem::{AddressSpace, Permission};
use nx2_types::{COUNTER_HZ, GpuVa, VAddr};

use super::*;

mod aliased;
mod astc;
mod astc_model;
mod copies;
mod draws;
mod holes;
mod kept;
mod meshes;
mod samplers;

const MEMORY: u64 = 16 << 20;
/// Where graphics addresses start in the tests.
const VA: u64 = 0x5_0000_0000;

/// Registers of the 3D engine that a test writes, and parts of memory that are mapped a second time: where from [`VA`] on,
/// where in memory, and how many bytes.
struct State(Vec<u32>, Vec<[u64; 3]>);

impl State {
    fn new() -> Self {
        let mut state = Self(vec![0; 0x1000], Vec::new());
        // The surface clip lets everything through.
        state.set(0xff4, 0xffff << 16).set(0xff8, 0xffff << 16);
        state
    }

    fn set(&mut self, offset: usize, value: u32) -> &mut Self {
        self.0[offset / 4] = value;
        self
    }

    fn colour(&mut self, index: usize, at: u64, format: u32, size: [u32; 3], volume: bool) {
        let base = 0x800 + index * 0x40;
        let address = VA + at;
        self.set(base, (address >> 32) as u32).set(base + 4, address as u32);
        self.set(base + 8, size[0]).set(base + 0xc, size[1]).set(base + 0x10, format);
        self.set(base + 0x14, u32::from(volume) << 16).set(base + 0x18, size[2]);
    }

    fn depth(&mut self, at: u64, format: u32, size: [u32; 3]) {
        let address = VA + at;
        self.set(0xfe0, (address >> 32) as u32).set(0xfe4, address as u32).set(0xfe8, format);
        self.set(0x1228, size[0]).set(0x122c, size[1]).set(0x1230, size[2]).set(0x1538, 1);
    }

    fn values(&mut self, colour: [u32; 4]) {
        for (index, bits) in colour.into_iter().enumerate() {
            self.set(0xd80 + index * 4, bits);
        }
    }
}

impl EngineState for State {
    fn registers(&self) -> &[u32] {
        &self.0
    }
    fn dirty(&self) -> Dirty {
        Dirty::ALL
    }
    fn take_dirty(&mut self) -> Dirty {
        Dirty::ALL
    }
    /// Bank 3 of each stage is the buffer that the registers for writes name.
    fn constant_buffer(&self, _: ShaderStage, bank: u32) -> Option<(GpuVa, u32)> {
        let [size, high, low] = [0x2380, 0x2384, 0x2388].map(|at| self.0[at / 4]);
        let at = GpuVa(u64::from(high) << 32 | u64::from(low));
        (bank == 3 && size != 0).then_some((at, size))
    }
    fn translate(&self, at: GpuVa) -> Option<(PAddr, u64)> {
        let at = at.0.checked_sub(VA)?;
        if at < MEMORY {
            return Some((PAddr(at), MEMORY - at));
        }
        let is_in = |[start, _, size]: &&[u64; 3]| (*start..start + size).contains(&at);
        let [start, place, size] = self.1.iter().find(is_in)?;
        Some((PAddr(place + at - start), start + size - at))
    }
    fn page_kind(&self, _: GpuVa) -> u8 {
        0
    }
    fn mappings(&self) -> Mappings {
        Mappings { space: 1, changes: 0 }
    }
}

/// A clock that stands at 3 seconds.
struct Stopped;

impl Clock for Stopped {
    fn ticks(&self) -> u64 {
        COUNTER_HZ * 3
    }
    fn unix_seconds(&self) -> i64 {
        0
    }
}

struct Bench {
    renderer: VulkanRenderer,
    guest: PhysicalMemory,
    said: Arc<Mutex<Vec<String>>>,
}

impl Bench {
    fn open(options: &Options) -> Result<Self, Error> {
        let guest = PhysicalMemory::new(MEMORY);
        let said = Arc::<Mutex<Vec<String>>>::default();
        let log = {
            let said = said.clone();
            Arc::new(move |line: &str| said.lock().unwrap().push(line.to_owned()))
        };
        let renderer = VulkanRenderer::new(guest.clone(), options, Arc::new(Stopped), log)?;
        Ok(Self { renderer, guest, said })
    }

    /// One layer of the target at an address, as the card has it.
    fn target(&self, at: u64, layer: u32, aspect: vk::ImageAspectFlags) -> Vec<u8> {
        let mut inner = lock(&self.renderer.inner);
        let Inner { targets, recorder, .. } = &mut *inner;
        targets.read_any(recorder, PAddr(at), layer, aspect).unwrap()
    }

    /// What commands would see in memory now.
    fn on_card(&self, at: u64, size: u64) -> Vec<u8> {
        let mut inner = lock(&self.renderer.inner);
        let Inner { buffers, recorder, .. } = &mut *inner;
        let (buffer, offset) = buffers.sync(recorder, PAddr(at), size).unwrap();
        let copy = vk::BufferCopy { src_offset: offset, dst_offset: 0, size };
        // Both buffers live until the commands are done, and the range was asked for.
        let copy = |recorder: &mut Recorder, to| recorder.copy_buffer([buffer, to], vec![copy]);
        recorder.read_back(size, copy).unwrap()
    }

    /// The driver, for a depth of 24 bits that the card may not have.
    fn has(&self, format: vk::Format) -> bool {
        let inner = lock(&self.renderer.inner);
        inner.gpu.supports(format, vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
    }
}

const COLOUR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;

/// Runs `test` on each card. After it the log has only `expected` lines, and the validation layer said nothing, also not
/// when everything was destroyed.
fn each_card(expected: &[&str], test: impl Fn(&mut Bench)) {
    each_card_with(&Options::default(), expected, test);
}

fn each_card_with(options: &Options, expected: &[&str], test: impl Fn(&mut Bench)) {
    // Serialize Vulkan device creation across test threads so parallel test runs do not exhaust
    // driver context limits when opening validation-layer devices on real GPUs.
    static CARD_LOCK: Mutex<()> = Mutex::new(());
    let _serial = CARD_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let none = Options {
        card: Some("no card has this name".to_owned()),
        validation: true,
        ..Options::default()
    };
    let cards = match Gpu::open(&none).err() {
        Some(Error::NoCard { cards, .. }) => cards,
        Some(Error::NoVulkan(_) | Error::NoValidation) => {
            eprintln!("skipping Vulkan test: no Vulkan GPU or validation layer on this host");
            return;
        }
        other => panic!("the tests need Vulkan with its validation layer: {other:?}"),
    };
    let names: Vec<_> =
        cards.into_iter().filter(|(_, missing)| missing.is_empty()).map(|(name, _)| name).collect();
    if names.is_empty() {
        eprintln!("skipping Vulkan test: no capable Vulkan device on this host");
        return;
    }
    for name in names {
        let options = Options { card: Some(name), validation: true, ..options.clone() };
        let mut bench = Bench::open(&options).unwrap();
        println!("on {}", bench.renderer.card());
        test(&mut bench);
        assert_eq!(bench.renderer.failure(), None);
        let messages = bench.renderer.messages();
        let said = bench.said.clone();
        drop(bench);
        assert_eq!(messages.take(), Vec::<String>::new());
        let said = said.lock().unwrap();
        for line in said.iter() {
            assert!(expected.contains(&line.as_str()), "said: {line}");
        }
        for line in expected {
            assert!(said.iter().any(|said| said == line), "not said: {line}");
        }
    }
}

struct Random(u32);

impl Random {
    fn next(&mut self, limit: u32) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) % limit
    }
}

/// `CLEAR_SURFACE` for a colour clear.
fn flags(channels: u32, target: u32, layer: u32) -> u32 {
    channels << 2 | target << 6 | layer << 10
}

/// A float that a format with fewer bits can hold, in that format: 5 bits of exponent and `mantissa` bits.
fn small_float(value: f32, mantissa: u32) -> u32 {
    let bits = value.to_bits();
    if value == 0.0 {
        return bits >> 31 << (mantissa + 5);
    }
    let exponent = (bits >> 23 & 0xff) + 15 - 127;
    let fraction = bits & 0x7f_ffff;
    assert_eq!(fraction & ((1 << (23 - mantissa)) - 1), 0, "a value that fits");
    bits >> 31 << (mantissa + 5) | exponent << mantissa | fraction >> (23 - mantissa)
}

fn from_srgb(value: f32) -> f32 {
    if value <= 0.04045 { value / 12.92 } else { ((value + 0.055) / 1.055).powf(2.4) }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum As {
    Unorm,
    Snorm,
    Srgb,
    Float,
    Sint,
    Uint,
}

/// Channels and their bits, from the lowest. A channel is red (0), green (1), blue (2) or alpha (3).
type Bits = &'static [(usize, u32)];

/// The formats of the 3D class: number, how channels are stored, and which there are.
const FORMATS: &[(u32, As, Bits)] = {
    use As::*;
    const W4: &[(usize, u32)] = &[(0, 32), (1, 32), (2, 32), (3, 32)];
    const H4: &[(usize, u32)] = &[(0, 16), (1, 16), (2, 16), (3, 16)];
    const W2: &[(usize, u32)] = &[(0, 32), (1, 32)];
    const H2: &[(usize, u32)] = &[(0, 16), (1, 16)];
    const B4: &[(usize, u32)] = &[(0, 8), (1, 8), (2, 8), (3, 8)];
    const BGRA: &[(usize, u32)] = &[(2, 8), (1, 8), (0, 8), (3, 8)];
    const TEN: &[(usize, u32)] = &[(0, 10), (1, 10), (2, 10), (3, 2)];
    const B2: &[(usize, u32)] = &[(0, 8), (1, 8)];
    const W1: &[(usize, u32)] = &[(0, 32)];
    const H1: &[(usize, u32)] = &[(0, 16)];
    const B1: &[(usize, u32)] = &[(0, 8)];
    const X1555: &[(usize, u32)] = &[(2, 5), (1, 5), (0, 5), (3, 1)];
    &[
        (0xc0, Float, W4),
        (0xc1, Sint, W4),
        (0xc2, Uint, W4),
        (0xc3, Float, W4),
        (0xc4, Sint, W4),
        (0xc5, Uint, W4),
        (0xc6, Unorm, H4),
        (0xc7, Snorm, H4),
        (0xc8, Sint, H4),
        (0xc9, Uint, H4),
        (0xca, Float, H4),
        (0xcb, Float, W2),
        (0xcc, Sint, W2),
        (0xcd, Uint, W2),
        (0xce, Float, H4),
        (0xcf, Unorm, BGRA),
        (0xd0, Srgb, BGRA),
        (0xd1, Unorm, TEN),
        (0xd2, Uint, TEN),
        (0xd5, Unorm, B4),
        (0xd6, Srgb, B4),
        (0xd7, Snorm, B4),
        (0xd8, Sint, B4),
        (0xd9, Uint, B4),
        (0xda, Unorm, H2),
        (0xdb, Snorm, H2),
        (0xdc, Sint, H2),
        (0xdd, Uint, H2),
        (0xde, Float, H2),
        (0xdf, Unorm, &[(2, 10), (1, 10), (0, 10), (3, 2)]),
        (0xe0, Float, &[(0, 11), (1, 11), (2, 10)]),
        (0xe3, Sint, W1),
        (0xe4, Uint, W1),
        (0xe5, Float, W1),
        (0xe6, Unorm, BGRA),
        (0xe7, Srgb, BGRA),
        (0xe8, Unorm, &[(2, 5), (1, 6), (0, 5)]),
        (0xe9, Unorm, X1555),
        (0xea, Unorm, B2),
        (0xeb, Snorm, B2),
        (0xec, Sint, B2),
        (0xed, Uint, B2),
        (0xee, Unorm, H1),
        (0xef, Snorm, H1),
        (0xf0, Sint, H1),
        (0xf1, Uint, H1),
        (0xf2, Float, H1),
        (0xf3, Unorm, B1),
        (0xf4, Snorm, B1),
        (0xf5, Sint, B1),
        (0xf6, Uint, B1),
        (0xf8, Unorm, X1555),
        (0xf9, Unorm, B4),
        (0xfa, Srgb, B4),
    ]
};

#[test]
fn a_clear_stores_its_colour_in_every_format() {
    let known: Vec<_> = format::colours().collect();
    assert_eq!(known, FORMATS.iter().map(|format| format.0).collect::<Vec<_>>());
    each_card(&[], |bench| {
        for (index, &(number, how, bits)) in FORMATS.iter().enumerate() {
            // What is stored, and the register's value for it, which the format can hold exactly.
            let mut random = Random(number);
            let mut values = [0u32; 4];
            let mut pixel = 0u128;
            let mut shift = 0;
            for &(channel, bits) in bits {
                let most = u32::MAX >> (32 - bits);
                let field = match how {
                    As::Unorm | As::Srgb => {
                        let field = random.next(most + 1);
                        let value = field as f32 / most as f32;
                        let encoded = how == As::Srgb && channel != 3;
                        let value = if encoded { from_srgb(value) } else { value };
                        values[channel] = value.to_bits();
                        field
                    }
                    As::Snorm => {
                        let half = (most >> 1) as i32;
                        let field = random.next(most) as i32 - half;
                        values[channel] = (field as f32 / half as f32).to_bits();
                        field as u32 & most
                    }
                    As::Float => {
                        let value = [0.5f32, 1.75, 40.0, 0.0][channel];
                        values[channel] = value.to_bits();
                        match bits {
                            32 => value.to_bits(),
                            16 => small_float(value, 10),
                            bits => small_float(value, bits - 5),
                        }
                    }
                    As::Sint => {
                        let field = random.next(most >> 9 | 0x7f) as i32 - 60;
                        values[channel] = field as u32;
                        field as u32 & most
                    }
                    As::Uint => {
                        values[channel] = random.next(most.min(0xff_ffff));
                        values[channel]
                    }
                };
                pixel |= u128::from(field) << shift;
                shift += bits;
            }
            let at = index as u64 * 0x1_0000;
            let mut state = State::new();
            state.colour(0, at, number, [5, 3, 1], false);
            state.values(values);
            bench.renderer.clear(&mut state, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
            let bytes = shift as usize / 8;
            let expected = pixel.to_le_bytes()[..bytes].repeat(15);
            assert_eq!(bench.target(at, 0, COLOUR), expected, "format {number:#x}");
        }
    });
}

/// Sets what limits a clear, and gives the same limits as left, top, right and bottom.
fn random_limits(state: &mut State, random: &mut Random, size: [u32; 2]) -> [u32; 4] {
    let pair = |random: &mut Random, limit| {
        let a = random.next(limit + 4);
        (a, a + random.next(limit + 4))
    };
    let mut area = [0, 0, size[0], size[1]];
    let mut limit = |x: (u32, u32), y: (u32, u32)| {
        area = [area[0].max(x.0), area[1].max(y.0), area[2].min(x.1), area[3].min(y.1)];
    };
    let clip_height = if random.next(2) == 0 { size[1] } else { size[1] + 5 };
    state.set(0xff4, size[0] << 16).set(0xff8, clip_height << 16);
    if random.next(4) == 0 {
        let (x, y) = (pair(random, size[0]), pair(random, size[1]));
        state.set(0xff4, x.0 | (x.1 - x.0) << 16).set(0xff8, y.0 | (y.1 - y.0) << 16);
        limit(x, y);
    }
    let clip_height = state.0[0xff8 / 4] >> 16;
    let (rect, scissor, viewport) = (random.next(2), random.next(2), random.next(3) / 2);
    state.set(0x10f8, 1 | rect << 4 | scissor << 8 | viewport << 12);
    let (x, y) = (pair(random, size[0]), pair(random, size[1]));
    state.set(0xd6c, x.0 | x.1 << 16).set(0xd70, y.0 | y.1 << 16);
    if rect == 1 {
        limit(x, y);
    }
    let (x, y) = (pair(random, size[0]), pair(random, size[1]));
    let (enable, lower) = (random.next(4).min(1), random.next(2));
    state.set(0xe00, enable).set(0xe04, x.0 | x.1 << 16).set(0xe08, y.0 | y.1 << 16);
    state.set(0x13ac, lower);
    if scissor == 1 && enable == 1 {
        let y = if lower == 1 {
            (clip_height.saturating_sub(y.1), clip_height.saturating_sub(y.0))
        } else {
            y
        };
        limit(x, y);
    }
    let (x, y) = (pair(random, size[0]), pair(random, size[1]));
    state.set(0xc00, x.0 | (x.1 - x.0) << 16).set(0xc04, y.0 | (y.1 - y.0) << 16);
    if viewport == 1 {
        limit(x, y);
    }
    area
}

#[test]
fn clears_write_the_pixels_channels_and_layers_that_the_registers_name() {
    let size = [37u32, 23];
    let layers = 5;
    each_card(&[], |bench| {
        // Bytes, BGRA bytes, integers of 32 bits, and a volume. Two are bound together.
        for (at, number, order, volume) in [
            (0u64, 0xd5, [0usize, 1, 2, 3], false),
            (0x40_0000, 0xcf, [2, 1, 0, 3], false),
            (0x80_0000, 0xd9, [0, 1, 2, 3], false),
            (0xc0_0000, 0xd5, [0, 1, 2, 3], true),
        ] {
            let mut random = Random(number + u32::from(volume));
            let count = (size[0] * size[1]) as usize;
            let mut model = vec![vec![[0u8; 4]; count]; layers as usize];
            for step in 0..120 {
                let mut state = State::new();
                let slot = random.next(8);
                state.colour(slot as usize, at, number, [size[0], size[1], layers], volume);
                let area = random_limits(&mut state, &mut random, size);
                let bytes = [0; 4].map(|_| random.next(256));
                state.values(bytes.map(|byte| {
                    if number == 0xd9 { byte } else { (byte as f32 / 255.0).to_bits() }
                }));
                let channels = if random.next(3) == 0 { 0xf } else { random.next(16) };
                let (first, many) = (random.next(6), random.next(4));
                let clear = Clear { flags: flags(channels, slot, first), layers: many };
                bench.renderer.clear(&mut state, &clear);
                for layer in first..(first + many).min(layers) {
                    for y in area[1]..area[3].max(area[1]) {
                        for x in area[0]..area[2].max(area[0]) {
                            let pixel = &mut model[layer as usize][(y * size[0] + x) as usize];
                            for channel in 0..4 {
                                if channels >> channel & 1 != 0 {
                                    pixel[order[channel]] = bytes[channel] as u8;
                                }
                            }
                        }
                    }
                }
                if step % 20 == 19 {
                    for layer in 0..layers {
                        let expected = model[layer as usize].concat();
                        let found = bench.target(at, layer, COLOUR);
                        assert!(found == expected, "format {number:#x}, step {step}, {layer}");
                    }
                }
            }
        }
    });
}

#[test]
fn depth_and_stencil_are_cleared_apart_and_by_the_stencil_mask() {
    let (size, layers) = ([19u32, 31], 3);
    let (depth, stencil) = (vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL);
    each_card(&[], |bench| {
        println!("24-bit depth: {}", bench.has(vk::Format::D24_UNORM_S8_UINT));
        for (at, number, has_depth, has_stencil) in [
            (0u64, 0x0a, true, false),
            (0x20_0000, 0x13, true, false),
            (0x40_0000, 0x14, true, true),
            (0x60_0000, 0x15, true, false),
            (0x80_0000, 0x16, true, true),
            (0xa0_0000, 0x17, false, true),
            (0xc0_0000, 0x19, true, true),
        ] {
            let mut random = Random(number);
            let count = (size[0] * size[1]) as usize;
            let mut model = vec![vec![(0f32, 0u8); count]; layers as usize];
            for _ in 0..60 {
                let mut state = State::new();
                state.depth(at, number, [size[0], size[1], layers]);
                let area = random_limits(&mut state, &mut random, size);
                // Values that all of the formats hold exactly.
                let value = [0.0, 1.0][random.next(2) as usize];
                let (reference, mask) = (random.next(256), random.next(256));
                let respect = random.next(2);
                let control = state.0[0x10f8 / 4] & !1 | respect;
                state.set(0x10f8, control).set(0xd90, f32::to_bits(value));
                state.set(0xda0, reference).set(0x139c, mask);
                let what = random.next(4);
                let (first, many) = (random.next(4), random.next(4));
                let clear = Clear { flags: what | first << 10, layers: many };
                bench.renderer.clear(&mut state, &clear);
                let mask = if respect == 1 { mask as u8 } else { 0xff };
                for layer in first..(first + many).min(layers) {
                    for y in area[1]..area[3].max(area[1]) {
                        for x in area[0]..area[2].max(area[0]) {
                            let pixel = &mut model[layer as usize][(y * size[0] + x) as usize];
                            if what & 1 != 0 {
                                pixel.0 = value;
                            }
                            if what & 2 != 0 {
                                pixel.1 = pixel.1 & !mask | reference as u8 & mask;
                            }
                        }
                    }
                }
            }
            for layer in 0..layers {
                let model = &model[layer as usize];
                if has_stencil {
                    let expected: Vec<u8> = model.iter().map(|pixel| pixel.1).collect();
                    assert!(bench.target(at, layer, stencil) == expected, "{number:#x}");
                }
                if has_depth {
                    let bytes = bench.target(at, layer, depth);
                    let width = bytes.len() / count;
                    let floats = match number {
                        0x0a | 0x19 => true,
                        0x13 => false,
                        0x15 => !bench.has(vk::Format::X8_D24_UNORM_PACK32),
                        _ => !bench.has(vk::Format::D24_UNORM_S8_UINT),
                    };
                    let found = bytes.chunks_exact(width).map(|bytes| match (floats, bytes) {
                        (true, &[a, b, c, d]) => f32::from_le_bytes([a, b, c, d]),
                        (false, &[a, b, c, _]) => {
                            u32::from_le_bytes([a, b, c, 0]) as f32 / 16_777_215.0
                        }
                        (false, &[a, b]) => f32::from(u16::from_le_bytes([a, b])) / 65535.0,
                        _ => panic!("a pixel of {width} bytes"),
                    });
                    assert!(found.eq(model.iter().map(|pixel| pixel.0)), "{number:#x}");
                }
            }
        }
    });
}

#[test]
fn a_target_that_is_presented_is_the_frame_with_its_crop_and_the_right_way_up() {
    each_card(&[], |bench| {
        assert_eq!(bench.renderer.read_frame(), None);
        for (at, number, order, srgb) in [
            (0u64, 0xd5, [0usize, 1, 2], false),
            (0x40_0000, 0xd6, [0, 1, 2], true),
            (0x80_0000, 0xcf, [2, 1, 0], false),
        ] {
            let _ = order;
            let size = [64u32, 48];
            let mut random = Random(number);
            let mut model = vec![[0u8, 0, 0, 255]; (size[0] * size[1]) as usize];
            for _ in 0..12 {
                let mut state = State::new();
                state.colour(0, at, number, [size[0], size[1], 1], false);
                let bytes = [0u8; 3].map(|_| random.next(256) as u8);
                let value = bytes.map(|byte| {
                    let value = f32::from(byte) / 255.0;
                    if srgb { from_srgb(value) } else { value }.to_bits()
                });
                state.values([value[0], value[1], value[2], 0]);
                let (left, top) = (random.next(size[0]), random.next(size[1]));
                let (right, bottom) = (size[0], top + 1 + random.next(size[1] - top));
                state.set(0x10f8, 1 << 4).set(0xd6c, left | right << 16);
                state.set(0xd70, top | bottom << 16);
                bench.renderer.clear(&mut state, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
                for y in top..bottom {
                    for x in left..right {
                        model[(y * size[0] + x) as usize][..3].copy_from_slice(&bytes);
                    }
                }
            }
            for (crop, flip_y) in [
                ([0, 0, 0, 0], false),
                ([0, 0, 64, 48], true),
                ([3, 5, 60, 41], false),
                ([3, 5, 60, 41], true),
            ] {
                let layer = layer(VA + at, [size[0], size[1]], crop, flip_y);
                let translate = |layer: &Layer| Some(PAddr(layer.address.0 - VA));
                bench.renderer.present(&[layer], &[], &translate);
                let frame = bench.renderer.read_frame().unwrap();
                let crop = if crop == [0; 4] { [0, 0, 64, 48] } else { crop };
                assert_eq!([frame.width, frame.height], [crop[2] - crop[0], crop[3] - crop[1]]);
                let mut rows: Vec<Vec<u8>> = (crop[1]..crop[3])
                    .map(|y| {
                        (crop[0]..crop[2]).flat_map(|x| model[(y * size[0] + x) as usize]).collect()
                    })
                    .collect();
                if flip_y {
                    rows.reverse();
                }
                assert!(frame.rgba == rows.concat(), "{number:#x} {crop:?} {flip_y}");
            }
        }
    });
}

#[test]
fn what_is_not_supported_is_said_once_and_shows_no_old_picture() {
    let lines = [
        "graphics card: a target with several samples in a pixel is not supported yet",
        "graphics card: colour format 0xff is not supported",
        "graphics card: a target without memory is left out",
        "graphics card: pictures of format 9 are not supported",
        "graphics card: a payload outside of main memory is left out",
    ];
    each_card(&lines, |bench| {
        let clear = Clear { flags: flags(0xf, 0, 0), layers: 1 };
        for _ in 0..2 {
            let mut state = State::new();
            state.colour(0, 0, 0xd5, [8, 8, 1], false);
            bench.renderer.clear(&mut state, &clear);
            state.set(0x15d0, 2);
            bench.renderer.clear(&mut state, &clear);
            state.set(0x15d0, 0).set(0x810, 0xff);
            bench.renderer.clear(&mut state, &clear);
            state.colour(0, MEMORY, 0xd5, [8, 8, 1], false);
            bench.renderer.clear(&mut state, &clear);
            let mut layer = layer(0, [8, 8], [0; 4], false);
            let translate = |layer: &Layer| Some(PAddr(layer.address.0));
            bench.renderer.present(&[layer], &[], &translate);
            assert!(bench.renderer.read_frame().is_some());
            layer.address = GpuVa(0x10_0000);
            layer.format = 9;
            bench.renderer.present(&[layer], &[], &translate);
            assert_eq!(bench.renderer.read_frame(), None);
            bench.renderer.query(&payload(MEMORY - 4, 1));
        }
        assert_eq!(bench.said.lock().unwrap().len(), lines.len());
    });
}

/// A picture at a graphics address.
fn layer(address: u64, [width, height]: [u32; 2], crop: [u32; 4], flip_y: bool) -> Layer {
    Layer {
        address: GpuVa(address),
        space: nx2_types::Table::default().insert(SpaceKind),
        width,
        height,
        stride: width,
        format: 1,
        block_height_log2: 0,
        crop,
        flip_y,
    }
}

fn payload(at: u64, payload: u64) -> Query {
    Query { kind: QueryKind::Payload, address: PAddr(at), payload, timestamp: false, size: 8 }
}

/// Waits until a fence after all work so far is called.
fn settle(renderer: &mut VulkanRenderer) {
    let (sender, done) = std::sync::mpsc::channel();
    renderer.fence(Box::new(move || sender.send(()).unwrap()));
    done.recv_timeout(Duration::from_secs(20)).expect("the fence is called");
}

#[test]
fn memory_is_the_same_for_the_guest_and_the_card_in_the_order_of_the_calls() {
    const BASE: u64 = 0x10_0000;
    const SIZE: u32 = 0x5_2000;
    each_card(&[], |bench| {
        let space = AddressSpace::new(bench.guest.clone(), 32);
        let guest = VAddr(0x800_0000);
        space.map(guest, PAddr(BASE), u64::from(SIZE), Permission::RW).unwrap();
        for seed in 0..6 {
            let mut random = Random(seed * 77 + 5);
            let mut model = vec![0u8; SIZE as usize];
            bench.guest.copy_out(PAddr(BASE), &mut model);
            // Payloads that no fence has followed yet. The guest does not touch those.
            let mut open: Vec<std::ops::Range<u32>> = Vec::new();
            for step in 0..250 {
                // Mostly small ranges close to each other, so that pages are shared.
                let start = random.next(6) * 0xf000 + random.next(0x2800);
                let size = [4, 60, 0x1000, 0x3300][random.next(4) as usize] + random.next(40);
                let (start, size) = (start & !3, size & !3);
                let range = start as usize..(start + size) as usize;
                let (at, address) = (BASE + u64::from(start), guest.add(u64::from(start)));
                let clash = open.iter().any(|o| o.start < start + size && start < o.end);
                let what = random.next(10);
                if clash && matches!(what, 0 | 1 | 6) {
                    settle(&mut bench.renderer);
                    open.clear();
                }
                let renderer = &mut bench.renderer;
                let mut data = vec![0u8; size as usize];
                match what {
                    0 => {
                        data.fill_with(|| random.next(256) as u8);
                        space.copy_in(address, &data).unwrap();
                        model[range].copy_from_slice(&data);
                    }
                    1 => {
                        space.copy_out(address, &mut data).unwrap();
                        assert!(data == model[range], "the guest reads, step {step}");
                    }
                    2 => {
                        let value = random.next(1 << 24);
                        renderer.fill(PAddr(at), u64::from(size), value);
                        for word in model[range].as_chunks_mut::<4>().0 {
                            word.copy_from_slice(&value.to_le_bytes());
                        }
                    }
                    3 => {
                        data.fill_with(|| random.next(256) as u8);
                        renderer.inline_write(PAddr(at), &data);
                        model[range].copy_from_slice(&data);
                    }
                    4 => {
                        let value = u64::from(random.next(1 << 24)) << 20 | 0xabc;
                        renderer.query(&payload(at, value));
                        let range = start as usize..start as usize + 8;
                        model[range].copy_from_slice(&value.to_le_bytes());
                        open.push(start..start + 8);
                    }
                    5 => {
                        let found = bench.on_card(at, u64::from(size));
                        assert!(found == model[range], "the card reads, step {step}");
                    }
                    6 => {
                        // Written by the graphics side in guest memory, as the front end does a copy.
                        renderer.flush(PAddr(at), u64::from(size));
                        data.fill_with(|| random.next(256) as u8);
                        bench.guest.copy_in(PAddr(at), &data);
                        renderer.invalidate(PAddr(at), u64::from(size));
                        model[range].copy_from_slice(&data);
                    }
                    // Nobody waits for these.
                    8 | 9 => renderer.fence(Box::new(|| {})),
                    _ => {
                        renderer.flush(PAddr(at), u64::from(size));
                        bench.guest.copy_out(PAddr(at), &mut data);
                        assert!(data == model[range], "after a flush, step {step}");
                    }
                }
            }
            settle(&mut bench.renderer);
            assert!(bench.on_card(BASE, u64::from(SIZE)) == model, "all of it on the card");
            let mut all = vec![0; SIZE as usize];
            space.copy_out(guest, &mut all).unwrap();
            assert!(all == model, "all of it for the guest");
        }
    });
}

#[test]
fn a_range_that_begins_in_front_of_a_buffer_is_found_whole() {
    each_card(&[], |bench| {
        bench.renderer.fill(PAddr(0x11_0000), 0x100, 1);
        bench.renderer.fill(PAddr(0x10_ff00), 0x180, 2);
        let expected: Vec<u8> =
            [2u32; 0x60].into_iter().chain([1; 0x20]).flat_map(u32::to_le_bytes).collect();
        assert!(bench.on_card(0x10_ff00, 0x200) == expected);
    });
}

#[test]
fn an_older_payload_does_not_come_after_newer_bytes_that_were_brought_back() {
    each_card(&[], |bench| {
        let space = AddressSpace::new(bench.guest.clone(), 32);
        space.map(VAddr(0x10_0000), PAddr(0), PAGE_SIZE, Permission::RW).unwrap();
        for value in 1..400u32 {
            bench.renderer.query(&payload(0x100, u64::MAX));
            bench.renderer.fill(PAddr(0), PAGE_SIZE, value);
            // The guest touches the page, but not the payload.
            assert_eq!(space.read::<u32>(VAddr(0x10_0800)), Ok(value));
            settle(&mut bench.renderer);
            assert_eq!(space.read::<u32>(VAddr(0x10_0100)), Ok(value));
        }
    });
}

#[test]
fn a_page_that_the_guest_reads_again_comes_back_with_the_fence() {
    each_card(&[], |bench| {
        let space = AddressSpace::new(bench.guest.clone(), 32);
        space.map(VAddr(0x10_0000), PAddr(0), 4 * PAGE_SIZE, Permission::RW).unwrap();
        for value in 1..20u32 {
            bench.renderer.fill(PAddr(0x40), 2 * PAGE_SIZE, value);
            settle(&mut bench.renderer);
            // Work after the fence does not matter, as long as it is elsewhere.
            bench.renderer.fill(PAddr(0x10_0000), PAGE_SIZE, value);
            for at in [0x40, PAGE_SIZE + 0x100, 2 * PAGE_SIZE + 0x3c] {
                assert_eq!(space.read::<u32>(VAddr(0x10_0000 + at)), Ok(value));
            }
            assert_eq!(space.read::<u32>(VAddr(0x10_003c)), Ok(0));
        }
        // Only the first time it had to wait. The other pages came with the first.
        let inner = lock(&bench.renderer.inner);
        assert_eq!(inner.buffers.found, [18, 1]);
        assert_eq!(inner.recorder.given.waits, 1);
    });
}

#[test]
fn a_guest_thread_reads_what_the_card_wrote_while_the_renderer_works() {
    each_card(&[], |bench| {
        let space = AddressSpace::new(bench.guest.clone(), 32);
        let pages = 40u64;
        space.map(VAddr(0x10_0000), PAddr(0), pages * PAGE_SIZE, Permission::RW).unwrap();
        let round = AtomicU32::new(0);
        std::thread::scope(|scope| {
            for core in 0..3 {
                let (space, round) = (&space, &round);
                scope.spawn(move || {
                    let mut page = core;
                    loop {
                        let least = round.load(Ordering::Acquire);
                        if least == u32::MAX {
                            return;
                        }
                        page = (page + 7) % pages;
                        let at = VAddr(0x10_0000 + page * PAGE_SIZE + 128 * core);
                        let value = space.read::<u32>(at).unwrap();
                        assert!(value >= least, "page {page}: {value} is older than {least}");
                    }
                });
            }
            for value in 1..60 {
                bench.renderer.fill(PAddr(0), pages * PAGE_SIZE, value);
                round.store(value, Ordering::Release);
            }
            round.store(u32::MAX, Ordering::Release);
        });
    });
}

#[test]
fn a_fence_is_called_in_order_and_after_the_payloads_before_it() {
    each_card(&[], |bench| {
        let seen = Arc::<Mutex<Vec<(u64, u64)>>>::default();
        for number in 1..=50u64 {
            bench.renderer.fill(PAddr(0x1000), 0x10_0000, number as u32);
            bench.renderer.query(&payload(0x20_0000, number));
            let (seen, guest) = (seen.clone(), bench.guest.clone());
            bench.renderer.fence(Box::new(move || {
                seen.lock().unwrap().push((number, guest.read::<u64>(PAddr(0x20_0000))));
            }));
        }
        settle(&mut bench.renderer);
        let seen = std::mem::take(&mut *seen.lock().unwrap());
        assert_eq!(seen, (1..=50).map(|number| (number, number)).collect::<Vec<_>>());
    });
}

#[test]
fn memory_that_was_used_for_a_moment_is_used_again() {
    each_card(&[], |bench| {
        let mut state = State::new();
        state.colour(0, 0, 0xd5, [512, 512, 1], false);
        let clear = Clear { flags: flags(0xf, 0, 0), layers: 1 };
        let layer = layer(0, [512, 512], [0; 4], false);
        let mut held = 0;
        for round in 0..200 {
            bench.renderer.clear(&mut state, &clear);
            bench.renderer.inline_write(PAddr(0x80_0000), &[round as u8; 0x4_0000]);
            let _ = bench.on_card(0x80_0000, 16);
            bench.renderer.present(&[layer], &[], &|_| Some(PAddr(0)));
            let report = bench.renderer.memory_use();
            assert!(report.used >= 2 * 512 * 512 * 4 && report.used <= report.held);
            assert!(report.held <= report.size);
            if round == 20 {
                held = report.held;
                println!("{report:?}");
            }
        }
        assert_eq!(bench.renderer.memory_use().held, held);
    });
}

#[test]
fn a_card_that_is_not_there_is_refused_with_the_names_of_those_that_are() {
    let options =
        Options { card: Some("GeForce 9000".to_owned()), validation: false, ..Options::default() };
    let error = Bench::open(&options).err().unwrap();
    if matches!(error, Error::NoVulkan(_)) {
        eprintln!("skipping Vulkan test: no Vulkan driver on this host");
        return;
    }
    let Error::NoCard { wanted, cards } = &error else { panic!("{error}") };
    assert_eq!(wanted.as_deref(), Some("GeForce 9000"));
    if cards.is_empty() {
        eprintln!("skipping Vulkan test: no Vulkan devices on this host");
        return;
    }
    let text = error.to_string();
    assert!(cards.iter().all(|(name, _)| text.contains(name)), "{text}");
    println!("{text}");
}

#[test]
fn the_validation_layer_is_heard() {
    let gpu = match Gpu::open(&Options { card: None, validation: true, ..Options::default() }) {
        Ok(gpu) => gpu,
        Err(Error::NoVulkan(_) | Error::NoValidation | Error::NoCard { .. }) => {
            eprintln!("skipping Vulkan validation test: no Vulkan GPU or validation layer");
            return;
        }
        Err(other) => panic!("unexpected Vulkan error: {other:?}"),
    };
    // A buffer that is used for nothing is not allowed.
    let info = vk::BufferCreateInfo::default().size(16);
    // SAFETY: a mistake on purpose, which the layer reports. The driver makes a buffer that nobody uses.
    if let Ok(buffer) = unsafe { gpu.device.create_buffer(&info, None) } {
        // SAFETY: nothing uses it.
        unsafe { gpu.device.destroy_buffer(buffer, None) };
    }
    let messages = gpu.messages.take();
    assert!(messages.iter().any(|message| message.contains("usage")), "{messages:?}");

    // Two writes to the same bytes with nothing between them: the check of barriers is on too.
    let messages = gpu.messages.clone();
    let mut recorder =
        Recorder::new(Arc::new(gpu), PhysicalMemory::new(PAGE_SIZE), Arc::new(Stopped)).unwrap();
    let usage = vk::BufferUsageFlags::TRANSFER_DST;
    let buffer = recorder.buffer(16, usage, memory::Purpose::Card).unwrap();
    for value in 0..2 {
        // The buffer lives until the recorder is closed. The order of the two does not matter to anybody.
        recorder.fill_buffer(buffer.handle, [0, 16], value).unwrap();
    }
    assert!(recorder.close([Garbage::Buffer(buffer)]));
    let messages = messages.take();
    assert!(messages.iter().any(|message| message.contains("hazard")), "{messages:?}");
}

#[test]
fn a_scratch_buffer_is_used_again_once_the_card_is_done_with_it() {
    each_card(&[], |bench| {
        let mut inner = lock(&bench.renderer.inner);
        let recorder = &mut inner.recorder;
        let take = |recorder: &mut Recorder, size| {
            let buffer = recorder.scratch(size).unwrap();
            assert!(buffer.size >= size);
            let handle = buffer.handle;
            recorder.begin().unwrap();
            recorder.retire(Garbage::Scratch(buffer));
            handle
        };
        let first = take(recorder, 4096);
        let second = take(recorder, 4096);
        assert_ne!(first, second, "the commands that use the first are not even handed in");
        recorder.finish().unwrap();
        let again = [take(recorder, 4000), take(recorder, 1024)];
        assert!(again.contains(&first) && again.contains(&second));
        recorder.finish().unwrap();
        // One that is much too large stays for something else.
        let small = take(recorder, 16);
        assert!(small != first && small != second);
        // Only so much is kept.
        for _ in 0..3 {
            take(recorder, 200 << 20);
        }
        recorder.finish().unwrap();
        recorder.clean().unwrap();
        assert!(recorder.memory.taken >= 400 << 20 && recorder.memory.taken < 500 << 20);
        recorder.drop_spare();
        assert!(recorder.memory.taken < 1 << 20);
    });
}

/// Plays the window: waits on `ready`, reads the picture's rows, and gives the buffer shown before it back.
fn show(bench: &Bench, picture: SharedPicture, before: Option<u32>) -> Vec<u8> {
    let mut inner = lock(&bench.renderer.inner);
    let Inner { recorder, shares, .. } = &mut *inner;
    let (buffer, ready, _) = shares.of(picture.id);
    recorder.full_barrier().unwrap();
    recorder.submit_with(Some(ready), None).unwrap();
    if let Some(before) = before {
        recorder.full_barrier().unwrap();
        recorder.submit_with(None, Some(shares.of(before).2)).unwrap();
    }
    let size = u64::from(picture.stride) * u64::from(picture.size[1]);
    let copy = vk::BufferCopy::default().size(size);
    // Both buffers have room and live until the commands are done.
    let copy = |recorder: &mut Recorder, to| recorder.copy_buffer([buffer, to], vec![copy]);
    recorder.read_back(size, copy).unwrap()
}

#[test]
fn a_window_gets_each_picture_once_in_buffers_that_it_gave_back() {
    each_card(&[], |bench| {
        let pictures = bench.renderer.pictures();
        if pictures.uuids().is_none() {
            return;
        }
        assert!(pictures.shared(false).unwrap().picture.is_none());
        let (mut before, mut ids) = (None, HashSet::new());
        for number in 0..8u32 {
            // From the sixth on they are larger, and need other buffers.
            let size = if number < 5 { [70, 4] } else { [80, 9] };
            let mut state = State::new();
            state.colour(0, 0, 0xd5, [size[0], size[1], 1], false);
            state.values([(number as f32 / 255.0).to_bits(), 0, 0, 0]);
            bench.renderer.clear(&mut state, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
            bench.renderer.present(&[layer(0, size, [0; 4], false)], &[], &|_| Some(PAddr(0)));
            let Shared { buffers, picture, .. } = pictures.shared(false).unwrap();
            assert_eq!(buffers.len(), if number == 0 || number == 5 { 3 } else { 0 });
            if !buffers.is_empty() {
                // The window drops all it had.
                before = None;
                ids = buffers.iter().map(|buffer| buffer.id).collect();
            }
            let picture = picture.unwrap();
            assert!(ids.contains(&picture.id) && before != Some(picture.id));
            assert_eq!((picture.size, picture.stride), (size, (size[0] * 4).next_multiple_of(256)));
            assert!(pictures.shared(false).unwrap().picture.is_none());
            let bytes = show(bench, picture, before.replace(picture.id));
            for row in bytes.chunks(picture.stride as usize) {
                let pixels = row.as_chunks::<4>().0[..size[0] as usize].iter();
                assert!(pixels.into_iter().all(|pixel| pixel[0] == number as u8));
            }
        }
    });
}

#[test]
fn a_window_does_not_wait_for_a_renderer_that_is_busy() {
    each_card(&[], |bench| {
        let pictures = bench.renderer.pictures();
        let mut state = State::new();
        state.colour(0, 0, 0xd5, [16, 16, 1], false);
        bench.renderer.clear(&mut state, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
        bench.renderer.present(&[layer(0, [16, 16], [0; 4], false)], &[], &|_| Some(PAddr(0)));
        let inner = lock(&bench.renderer.inner);
        let work = inner.gpu.making.begin();
        assert!(pictures.read().is_none() && pictures.shared(false).unwrap().picture.is_none());
        let (made, making) = pictures.making();
        assert!(making.is_some() && pictures.failure().is_none());
        drop(work);
        assert_eq!(pictures.making(), (made + 1, None));
        drop(inner);
        let read = pictures.read().unwrap();
        if pictures.uuids().is_some() {
            assert_eq!(pictures.shared(true).unwrap().pixels.unwrap().rgba, read.rgba);
            assert!(pictures.shared(true).unwrap().pixels.is_none(), "it is the same picture");
        }
    });
}
