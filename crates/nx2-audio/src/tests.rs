use nx2_mem::{AddressSpace, Permission, PhysicalMemory};
use nx2_types::{PAddr, VAddr};

use crate::effects::{Effect, Place};
use crate::filter::{Kept, Weights, filter};
use crate::fixed::Fixed;
use crate::lines::{Lines, MOST_SAMPLES, Precision};
use crate::raw::Guest;
use crate::sink::{Upsampler, fold};
use crate::voice::{Channel, Voice};
use crate::{Renderer, Shape, Update};

const BASE: u64 = 0x1_0000;

fn guest_memory() -> AddressSpace {
    let space = AddressSpace::new(PhysicalMemory::new(1 << 20), 39);
    space.map(VAddr(BASE), PAddr(0), 1 << 20, Permission::RW).unwrap();
    space
}

/// The made-up data of `tests/reference/main.cpp`.
struct Noise(u32);

impl Noise {
    fn next(&mut self) -> i16 {
        self.0 = self.0.wrapping_mul(1_103_515_245).wrapping_add(12345);
        (self.0 >> 16) as i16
    }

    fn fill(&mut self, line: &mut [i32], shift: u32) {
        line.iter_mut().for_each(|sample| *sample = i32::from(self.next()) << shift);
    }
}

struct Sum {
    hash: u64,
    first: Vec<i32>,
}

impl Sum {
    fn new() -> Self {
        Self { hash: 0xcbf2_9ce4_8422_2325, first: Vec::new() }
    }

    fn add(&mut self, value: i32) {
        for byte in value.to_le_bytes() {
            self.hash = (self.hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
        if value != 0 && self.first.len() < 4 {
            self.first.push(value);
        }
    }

    fn all(&mut self, values: &[i32]) {
        values.iter().for_each(|value| self.add(*value));
    }

    fn text(&self) -> String {
        let first = self.first.iter().map(|value| format!(" {value}"));
        format!("{:016x}{}", self.hash, first.collect::<String>())
    }
}

fn floats(n: &[u32]) -> Vec<f32> {
    n.iter().map(|n| f32::from_bits(*n)).collect()
}

fn precision(bits: u32) -> Precision {
    if bits == 15 { Precision::Q15 } else { Precision::Q23 }
}

/// Runs a case of the reference with the same numbers.
fn run(name: &str, n: &[u32]) -> Sum {
    let mut sum = Sum::new();
    let mut noise = Noise(1);
    match name {
        "voice" => voice(n, &mut sum),
        "effect" => effect(n, &mut sum),
        "mix" | "volume" => {
            let mut lines = Lines::new(2, MOST_SAMPLES);
            (0..2).for_each(|at| noise.fill(lines.get_mut(at).unwrap(), 3));
            let volumes = [f32::from_bits(n[1]), f32::from_bits(n[2])];
            let last = if name == "mix" {
                lines.mix_ramp([0, 1], volumes, precision(n[0]))
            } else {
                lines.volume(0, volumes, precision(n[0]));
                0
            };
            (0..2).for_each(|at| sum.all(&lines.get(at)));
            sum.add(last);
        }
        "filter" => {
            let w = floats(&n[1..]);
            let (b, a) = ([w[0], w[1], w[2]], [w[3], w[4]]);
            let weights = if n[0] == 2 { Weights::Float(b, a) } else { Weights::cut(b, a) };
            let mut kept = Kept::default();
            for _ in 0..4 {
                let mut line = [0; MOST_SAMPLES];
                noise.fill(&mut line, 2);
                filter(&mut line, weights, &mut kept, n[0] == 0);
                sum.all(&line);
            }
        }
        "upsample" => {
            let mut upsampler = Upsampler::default();
            for _ in 0..4 {
                let mut line = vec![0; n[0] as usize];
                noise.fill(&mut line, 1);
                sum.all(&upsampler.run(&line));
            }
        }
        "fold" => {
            let mut lines = Lines::new(6, MOST_SAMPLES);
            (0..6).for_each(|at| noise.fill(lines.get_mut(at).unwrap(), 2));
            fold(&mut lines, &[0, 1, 2, 3, 4, 5], floats(n).try_into().unwrap());
            (0..6).for_each(|at| sum.all(&lines.get(at)));
        }
        "fade" => {
            let mut lines = Lines::new(1, MOST_SAMPLES);
            noise.fill(lines.get_mut(0).unwrap(), 0);
            let mut left = n[1] as i32;
            lines.fade(0, &mut left, Fixed::<15>::from_f32(f32::from_bits(n[0])).0);
            sum.all(&lines.get(0));
            sum.add(left);
        }
        _ => panic!("no such case: {name}"),
    }
    sum
}

/// What an update in the new form says of a voice.
fn voice_update(n: &[u32]) -> Vec<u8> {
    let [format, quality, rate, _, pitch, channels, _, flags, _, waves] = *n.first_chunk().unwrap();
    let mut raw = vec![0; 0x188];
    let mut put = |at: usize, value: u32| raw[at..at + 4].copy_from_slice(&value.to_le_bytes());
    let coefficients = BASE as u32 + 0x4_0000;
    let numbers = [(0xc, rate), (0x18, channels), (0x1c, pitch), (0x20, 1_f32.to_bits())];
    numbers.into_iter().for_each(|(at, value)| put(at, value));
    let numbers = [(0x54, waves), (0x60, coefficients), (0x68, 32), (0x70, 0), (0x174, flags)];
    numbers.into_iter().for_each(|(at, value)| put(at, value));
    for channel in 0..channels as usize {
        put(0x158 + channel * 4, channel as u32);
    }
    for (at, wave) in n[10..].as_chunks::<8>().0.iter().enumerate() {
        let [start, end, looped, ends, loops, first, last, context] = *wave;
        let to = 0x78 + at * 0x38;
        let context = if context == 0 { 0 } else { BASE as u32 + 0x5_0000 + at as u32 * 16 };
        let address = BASE as u32 + at as u32 * 0x1_0000;
        let numbers = [(0, address), (8, 0x1_0000), (0x10, start), (0x14, end)];
        numbers.into_iter().for_each(|(at, value)| put(to + at, value));
        let numbers = [(0x18, looped | ends << 8), (0x1c, loops), (0x20, context), (0x28, 6)];
        numbers.into_iter().for_each(|(at, value)| put(to + at, value));
        put(to + 0x30, first);
        put(to + 0x34, last);
    }
    // Those that are not there were given before.
    (waves as usize..4).for_each(|at| raw[0x78 + at * 0x38 + 0x1a] = 1);
    (raw[8], raw[9], raw[0xb], raw[0x176]) = (1, 1, format as u8, quality as u8);
    raw
}

fn voice(n: &[u32], sum: &mut Sum) {
    let [format, _, _, target, _, channels, channel, _, frames, _] = *n.first_chunk().unwrap();
    let space = guest_memory();
    let mut noise = Noise(1);
    for at in (0..0x4_0000).step_by(4) {
        let (a, b) = (noise.next(), noise.next());
        let at = VAddr(BASE + at);
        if format == 5 {
            space.write(at, f32::from(a) / 30000.).unwrap();
        } else {
            let a = if format == 6 && at.0.is_multiple_of(8) { a & !0x86 } else { a };
            space.write(at, [a, b]).unwrap();
        }
    }
    for at in 0..16 {
        space.write(VAddr(BASE + 0x4_0000 + at * 2), noise.next() / 16).unwrap();
    }
    for at in 0..4 {
        let header = 0x10 * at as i16 + 3;
        let context = [header, noise.next(), noise.next()];
        space.write(VAddr(BASE + 0x5_0000 + at * 16), context).unwrap();
    }
    let mut states = vec![Channel::default(); channels as usize];
    let mut voice = Voice::default();
    let mut wrong = Vec::new();
    assert!(voice.update(&voice_update(n), 15, &mut states, &mut wrong));
    assert!(wrong.is_empty());
    for _ in 0..frames {
        // The reference has no voices, only what they decode: it goes on when the data has ended.
        voice.begin(&mut states, |_| {});
        let mut out = vec![0; target as usize / 200];
        let state = &mut states[channel as usize];
        voice.play(state, channel as usize, target, Guest(&space), &mut out);
        sum.all(&out);
        sum.add(state.played as i32);
        sum.add(state.consumed as i32);
    }
}

fn effect(n: &[u32], sum: &mut Sum) {
    let (kind, frames, sets) = (n[0] as u8, n[1], n[2..].as_chunks::<40>().0);
    let channels = (sets[0][3] >> 16) as usize;
    let state_at = [0, 0, 0, 0x34, 0x40, 0x48, 0, 0x40, 0, 0x34][usize::from(kind)];
    let space = guest_memory();
    let mut noise = Noise(1);
    let mut effect = Effect::default();
    let mut lines = Lines::new(6, MOST_SAMPLES);
    for frame in 0..frames {
        let mut raw = vec![kind, u8::from(frame == 0), 1];
        raw.resize(0x20, 0);
        raw.extend(sets[usize::from(frame >= 10)].iter().flat_map(|word| word.to_le_bytes()));
        raw[0x20 + state_at] = match frame {
            0 => 0,
            10 => 1,
            _ => 2,
        };
        raw[0x62] = u8::from(kind == 7 && frame == 0) | if kind == 7 { 0 } else { raw[0x62] };
        effect.update(&raw, 15);
        for at in 0..6 {
            let line = lines.get_mut(at).unwrap();
            if frame < 6 { noise.fill(line, u32::from(kind != 9)) } else { line.fill(0) }
        }
        let guest = Guest(&space);
        let precision = Precision::Q23;
        effect.run(&mut Place { lines: &mut lines, first: 0, guest, precision, revision: 15 });
        (0..channels).for_each(|at| sum.all(&lines.get(at)));
    }
    if kind == 7 {
        let status = effect.status(true, 0x90);
        let measured = status[0x10..0x40].as_chunks::<4>().0;
        for channel in 0..channels {
            [channel, channel + 6].iter().for_each(|at| sum.add(i32::from_le_bytes(measured[*at])));
        }
    }
}

/// `tests/reference/reference.sh` made the file, by running the reference's own files on the same made-up data.
#[test]
fn the_samples_are_those_of_the_base() {
    let mut wrong = String::new();
    let cases = include_str!("../tests/reference/expected.txt").lines();
    assert!(cases.clone().count() > 60);
    for case in cases {
        let (case, expected) = case.split_once(" = ").unwrap();
        let (name, numbers) = case.split_once(' ').unwrap();
        let numbers: Vec<_> =
            numbers.split(' ').map(|n| u32::from_str_radix(n, 16).unwrap()).collect();
        let got = run(name, &numbers).text();
        if got != expected {
            let numbers = &numbers[..numbers.len().min(10)];
            wrong += &format!("{name} {numbers:x?}: {got}, not {expected}\n");
        }
    }
    assert!(wrong.is_empty(), "\n{wrong}");
}

/// A game's side of a renderer: the parts of an update, which are filled in place.
struct Game {
    renderer: Renderer,
    space: AddressSpace,
    shape: Shape,
    channels: Vec<u8>,
    voices: Vec<u8>,
    effects: Vec<u8>,
    splitters: Vec<u8>,
    mixes: Vec<u8>,
    sinks: Vec<u8>,
}

fn put(raw: &mut [u8], at: usize, value: u32) {
    raw[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

const NOWHERE: u32 = i32::MAX as u32;
const NO_SPLITTER: u32 = u32::MAX;

impl Game {
    /// Four voices, four mixes besides the final one, and one stereo device.
    fn new() -> Self {
        let shape = Shape {
            rate: 48_000,
            samples: 240,
            buffers: 16,
            sub_mixes: 4,
            voices: 4,
            sinks: 1,
            effects: 2,
            splitters: 2,
            destinations: 4,
            revision: 15,
        };
        let mut sinks = vec![0; 0x140];
        (sinks[0], sinks[1]) = (1, 1);
        sinks[0x20..0x24].copy_from_slice(b"Main");
        put(&mut sinks, 0x120, 2);
        sinks[0x125] = 1;
        let mut game = Self {
            renderer: Renderer::new(shape, 2),
            space: guest_memory(),
            shape,
            channels: vec![0; 4 * 0x70],
            voices: vec![0; 4 * 0x188],
            effects: vec![0; 2 * 0xc0],
            splitters: Vec::new(),
            mixes: Vec::new(),
            sinks,
        };
        game.nothing_new();
        game
    }

    /// An update without splitters and mixes, as a game sends when none of them changed.
    fn nothing_new(&mut self) {
        (self.splitters, self.mixes) = (vec![0; 0x20], vec![0; 0x20]);
        self.splitters[..4].copy_from_slice(b"SNDH");
        for voice in self.voices.chunks_mut(0x188) {
            voice[8] = 0;
            (0..4).for_each(|wave| voice[0x78 + wave * 0x38 + 0x1a] = 1);
        }
    }

    /// A mix with two buffers. Its volume for each of them into the same buffer of the target is 1.
    fn mix(&mut self, id: u32, volume: f32, target: u32, splitter: u32) {
        let mut mix = vec![0; 0x930];
        put(&mut mix, 0, volume.to_bits());
        let numbers =
            [(4, 48_000), (8, 2), (0xc, 1), (0x10, id), (0x924, target), (0x928, splitter)];
        numbers.into_iter().for_each(|(at, value)| put(&mut mix, at, value));
        put(&mut mix, 0x24, 1_f32.to_bits());
        put(&mut mix, 0x24 + 25 * 4, 1_f32.to_bits());
        self.mixes.extend_from_slice(&mix);
        let count = (self.mixes.len() / 0x930) as u32;
        put(&mut self.mixes, 4, count);
    }

    /// A splitter whose targets are the mixes, each with a volume for both buffers.
    fn splitter(&mut self, id: u32, targets: &[(u32, u32, f32)]) {
        let mut splitter = b"SNDI".to_vec();
        splitter.resize(0x1c, 0);
        put(&mut splitter, 4, id);
        put(&mut splitter, 0xc, targets.len() as u32);
        splitter.resize(0x1c + targets.len() * 4, 0);
        let mut all = Vec::new();
        for (n, (id, mix, volume)) in targets.iter().enumerate() {
            put(&mut splitter, 0x10 + n * 4, *id);
            let mut target = b"SNDD".to_vec();
            target.resize(0xa8, 0);
            let volume = volume.to_bits();
            let numbers = [(4, *id), (8, volume), (0xc, volume), (0x68, *mix), (0x9c, 1)];
            numbers.into_iter().for_each(|(at, value)| put(&mut target, at, value));
            all.extend_from_slice(&target);
        }
        self.splitters.extend_from_slice(&splitter);
        self.splitters.extend_from_slice(&all);
        put(&mut self.splitters, 4, 1);
        put(&mut self.splitters, 8, targets.len() as u32);
    }

    /// A voice with one channel, which plays the same sample for a while.
    fn voice(&mut self, id: usize, sample: i16, samples: u32, target: u32, splitter: u32) {
        let address = BASE + id as u64 * 0x1_0000;
        for n in 0..u64::from(samples) {
            self.space.write(VAddr(address + n * 2), sample).unwrap();
        }
        let raw = &mut self.voices[id * 0x188..][..0x188];
        raw.fill(0);
        let one = 1_f32.to_bits();
        let numbers = [(0, id as u32), (0xc, 48_000), (0x18, 1), (0x1c, one), (0x20, one)];
        numbers.into_iter().for_each(|(at, value)| put(raw, at, value));
        let numbers = [(0x54, 1), (0x70, target), (0x74, splitter), (0x158, id as u32)];
        numbers.into_iter().for_each(|(at, value)| put(raw, at, value));
        let numbers = [(0x78, address as u32), (0x80, samples * 2), (0x8c, samples)];
        numbers.into_iter().for_each(|(at, value)| put(raw, at, value));
        (raw[8], raw[9], raw[0xb], raw[0x174]) = (1, 1, 2, 2);
        (1..4).for_each(|wave| raw[0x78 + wave * 0x38 + 0x1a] = 1);
        let channel = &mut self.channels[id * 0x70..][..0x70];
        [4, 8].iter().for_each(|at| put(channel, *at, one));
        channel[0x64] = 1;
    }

    fn update(&mut self) -> Result<crate::Status, crate::BadUpdate> {
        let update = Update {
            channels: &self.channels,
            voices: &self.voices,
            effects: &self.effects,
            splitters: &self.splitters,
            mixes: &self.mixes,
            sinks: &self.sinks,
        };
        let status = self.renderer.update(&update, true);
        self.nothing_new();
        status
    }

    /// The next frame of the device: its first and its last samples, left and right.
    fn frame(&mut self) -> [[i16; 2]; 2] {
        let frame = self.renderer.frame(&self.space);
        let [output] = &frame[..] else { panic!("one device") };
        assert_eq!((&*output.name, output.channels, output.samples.len()), ("Main", 2, 480));
        [*output.samples.first_chunk().unwrap(), *output.samples.last_chunk().unwrap()]
    }
}

#[test]
fn a_voice_is_heard_and_the_game_is_told_how_far_it_is() {
    let mut game = Game::new();
    game.mix(0, 0.5, NOWHERE, NO_SPLITTER);
    game.voice(1, 1000, 600, 0, NO_SPLITTER);
    assert_eq!(game.update().unwrap().voices[0x10..0x20], [0; 0x10]);
    assert_eq!(game.frame(), [[500; 2]; 2]);
    let status = game.update().unwrap().voices;
    assert_eq!((status[0x10], status[0x18]), (240, 0));
    assert_eq!(game.frame(), [[500; 2]; 2]);
    // The data ends in the middle of the third frame.
    assert_eq!(game.frame(), [[500; 2], [0; 2]]);
    let status = game.update().unwrap().voices;
    assert_eq!((status[0x10..0x12].to_vec(), status[0x18]), (600_u16.to_le_bytes().to_vec(), 1));
}

#[test]
fn data_that_repeats_without_a_range_repeats_as_a_whole() {
    let mut game = Game::new();
    game.mix(0, 1., NOWHERE, NO_SPLITTER);
    game.voice(0, 1000, 100, 0, NO_SPLITTER);
    game.voices[0x90] = 1;
    put(&mut game.voices, 0x94, u32::MAX);
    game.update().unwrap();
    (0..3).for_each(|_| assert_eq!(game.frame(), [[1000; 2]; 2]));
    assert_eq!(game.update().unwrap().voices[..2], 720_u16.to_le_bytes());
}

#[test]
fn a_voice_that_stops_fades_away_and_does_not_click() {
    let mut game = Game::new();
    game.mix(0, 1., NOWHERE, NO_SPLITTER);
    game.voice(0, 10_000, 2000, 0, NO_SPLITTER);
    game.update().unwrap();
    assert_eq!(game.frame(), [[10_000; 2]; 2]);
    game.voices[0xa] = 1;
    game.update().unwrap();
    let [first, last] = game.frame();
    assert!(first[0] > 9000 && first[0] < 10_000 && last[0] < 10, "{first:?} {last:?}");
    game.update().unwrap();
    assert_eq!(game.frame()[1], [0; 2]);
}

#[test]
fn a_new_volume_arrives_at_the_end_of_a_frame() {
    let mut game = Game::new();
    game.mix(0, 1., NOWHERE, NO_SPLITTER);
    game.voice(0, 10_000, 2000, 0, NO_SPLITTER);
    game.update().unwrap();
    game.frame();
    put(&mut game.voices, 0x20, 0);
    game.update().unwrap();
    let [first, last] = game.frame();
    assert_eq!(first, [10_000; 2]);
    assert!((1..100).contains(&last[0]), "{last:?}");
    assert_eq!(game.frame(), [[0; 2]; 2]);
}

#[test]
fn mixes_are_done_before_those_that_they_go_into() {
    let mut game = Game::new();
    game.mix(0, 1., NOWHERE, NO_SPLITTER);
    // The voice goes to 1 and 4, 4 into 2, and 1 and 2 into the final one.
    game.mix(1, 0.5, 0, NO_SPLITTER);
    game.mix(2, 0.5, 0, NO_SPLITTER);
    game.mix(4, 0.25, 2, NO_SPLITTER);
    game.splitter(1, &[(0, 1, 1.), (3, 4, 1.)]);
    game.voice(0, 8000, 2000, NOWHERE, 1);
    game.update().unwrap();
    assert_eq!(game.frame(), [[4000 + 1000; 2]; 2]);
}

#[test]
fn mixes_in_a_circle_and_things_that_are_not_there_are_refused() {
    let mut game = Game::new();
    game.mix(1, 1., 2, NO_SPLITTER);
    game.mix(2, 1., 1, NO_SPLITTER);
    assert!(game.update().is_err());
    let mut game = Game::new();
    game.mix(7, 1., 0, NO_SPLITTER);
    assert!(game.update().is_err());
    let mut game = Game::new();
    game.splitter(0, &[(4, 0, 1.)]);
    assert!(game.update().is_err());
    game.sinks.pop();
    assert!(game.update().is_err());
}

#[test]
fn a_game_gets_samples_and_gives_others_back() {
    let mut game = Game::new();
    game.mix(0, 1., NOWHERE, NO_SPLITTER);
    game.voice(0, 1000, 2000, 0, NO_SPLITTER);
    let [send, back] = [BASE + 0x5_0000, BASE + 0x6_0000];
    let effect = &mut game.effects[..0xc0];
    (effect[0], effect[1], effect[2]) = (2, 1, 1);
    // Two channels, in rings with room for three frames of one.
    (effect[0x21], effect[0x39]) = (1, 1);
    let numbers = [(0x50, 2), (0x58, 720), (0x60, send as u32), (0x70, back as u32)];
    numbers.into_iter().for_each(|(at, value)| put(effect, at, value));
    for n in 0..720 {
        game.space.write(VAddr(back + 0x80 + n * 4), n as i32).unwrap();
    }
    game.update().unwrap();
    game.effects[1] = 0;
    assert_eq!(game.frame(), [[0, 240], [239, 479]]);
    let sent = |at: u64| game.space.read::<u32>(VAddr(send + at)).unwrap();
    assert_eq!([sent(0x80), sent(0x80 + 479 * 4), sent(0x80 + 480 * 4)], [1000, 1000, 0]);
    assert_eq!(sent(0x44), 480);
    // The second frame goes around the end.
    assert_eq!(game.frame(), [[480, 0], [719, 239]]);
    assert_eq!(game.space.read::<u32>(VAddr(back + 0x40)), Ok(240));
}

#[test]
fn data_that_is_too_short_is_an_error() {
    // In ADPCM, 14 samples lie in 8 bytes, of which the first is their header.
    for (format, samples, size) in
        [(2, 100, 200), (5, 100, 400), (6, 28, 16), (6, 29, 18), (6, 30, 18)]
    {
        for (size, wrong) in [(size, vec![]), (size - 1, vec![BASE])] {
            let mut game = Game::new();
            game.voice(0, 0, 1, 0, NO_SPLITTER);
            game.voices[0xb] = format;
            put(&mut game.voices, 0x80, size);
            put(&mut game.voices, 0x8c, samples);
            assert_eq!(game.update().unwrap().wrong, wrong, "{format} {samples}");
        }
    }
}

/// Whatever a game writes, the renderer refuses it or goes on.
#[test]
fn made_up_updates_do_no_harm() {
    let mut noise = Noise(7);
    let mut taken = 0;
    for round in 0..300 {
        let mut game = Game::new();
        game.mix(0, 1., NOWHERE, NO_SPLITTER);
        game.mix(1, 1., 0, NO_SPLITTER);
        game.splitter(0, &[(0, 0, 1.), (1, 1, 1.)]);
        (0..4).for_each(|id| game.voice(id, 100, 300, NOWHERE, 0));
        for (n, effect) in game.effects.chunks_mut(0xc0).enumerate() {
            (effect[0], effect[1], effect[2]) = ((round + n) as u8 % 10, 1, 1);
            (effect[0x2c], effect[0x2e]) = (6, [1, 2, 4, 6][round / 10 % 4]);
        }
        let shape = Shape { revision: 15 + round as u32 % 2, ..game.shape };
        game.renderer = Renderer::new(shape, 2);
        for _ in 0..12 {
            let parts = [&mut game.voices, &mut game.effects, &mut game.sinks, &mut game.mixes];
            for part in parts {
                for _ in 0..noise.next() & 7 {
                    let at = noise.next() as u16 as usize % part.len();
                    part[at] = noise.next() as u8;
                }
            }
            taken += u32::from(game.update().is_ok());
            game.renderer.frame(&game.space);
        }
    }
    // Most of them are wrong in a way that the renderer can live with.
    assert!(taken > 300, "{taken}");
}
