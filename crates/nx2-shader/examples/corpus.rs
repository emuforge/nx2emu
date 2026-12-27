//! Translates every program that a recording of graphics work uses, and says what stops those that do not translate.
//!
//! `cargo run --release -p nx2-shader --example corpus -- TRACE [--spirv FOLDER] [--by-address]`
//!
//! Nothing is drawn. Constants, textures, vertex formats and targets are what the state has at the first draw or launch
//! with the program. Each program counts once for each stage and content. Modules go to `spirv-val`, when it is there, and
//! to FOLDER, which has to be outside of the repository, as they come from a game.
//! The name of a module has the program's address, and `list.txt` has for each the instructions read, the nanoseconds, and the lanes
//! that its subgroups need, or 0. A `.txt` file has what each binding is, and `.bankN` files have the constant buffers. `--by-address` is `HostProfile::meshes_by_address`.
#![forbid(unsafe_code)]

use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::{BufReader, Write as _};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nx2_gpu::{
    Clear, Copy2d, Dispatch, Draw, EngineState, Frame, Layer, NullRenderer, Query, Renderer,
    Replay, ShaderStage, TraceReader,
};
use nx2_mem::PhysicalMemory;
use nx2_shader::{
    ComputeSizes, Environment, Error, HostProfile, Resource, Stage, TexelKind, TextureKind, isa,
    translate,
};
use nx2_types::{Fence, GpuVa, PAddr};

/// What the state answers.
struct State<'a> {
    engine: &'a dyn EngineState,
    memory: &'a PhysicalMemory,
    stage: Stage,
    header: [u32; 32],
    /// Where the instructions start.
    code: u64,
    sizes: ComputeSizes,
    /// The instructions that were asked for.
    read: Vec<(u32, u128)>,
}

fn bytes<const N: usize>(
    engine: &dyn EngineState,
    memory: &PhysicalMemory,
    at: u64,
) -> Option<[u8; N]> {
    let (place, left) = engine.translate(GpuVa(at))?;
    let mut out = [0; N];
    // Nothing that is read here crosses the end of a mapping.
    (left >= N as u64).then(|| memory.copy_out(place, &mut out))?;
    Some(out)
}

fn word(engine: &dyn EngineState, memory: &PhysicalMemory, at: u64) -> Option<u32> {
    bytes(engine, memory, at).map(u32::from_le_bytes)
}

const fn stage_of(stage: Stage) -> ShaderStage {
    match stage {
        Stage::Vertex => ShaderStage::Vertex,
        Stage::TessellationControl => ShaderStage::TessellationControl,
        Stage::TessellationEvaluation => ShaderStage::TessellationEvaluation,
        Stage::Geometry => ShaderStage::Geometry,
        Stage::Fragment => ShaderStage::Fragment,
        Stage::Task => ShaderStage::Task,
        Stage::Mesh => ShaderStage::Mesh,
        Stage::Compute => ShaderStage::Compute,
    }
}

/// The header in the geometry slot, if that is on.
fn primitive_header(engine: &dyn EngineState, memory: &PhysicalMemory) -> Option<[u32; 32]> {
    let registers = engine.registers();
    let at = u64::from(registers[0x845] & 0xff) << 32 | u64::from(registers[0x846]);
    let header: [u8; 128] = (registers[0x840] & 1 == 1).then(|| bytes(engine, memory, at))??;
    let words = header.as_chunks().0;
    Some(std::array::from_fn(|at| u32::from_le_bytes(words[at])))
}

impl Environment for State<'_> {
    fn header(&self) -> &[u32; 32] {
        &self.header
    }
    fn instruction(&mut self, offset: u32) -> Option<u128> {
        let at = self.code + u64::from(offset);
        let bits = u128::from_le_bytes(bytes(self.engine, self.memory, at)?);
        self.read.push((offset, bits));
        Some(bits)
    }
    fn constant(&mut self, bank: u32, offset: u32) -> Option<u32> {
        let (at, size) = self.engine.constant_buffer(stage_of(self.stage), bank)?;
        (offset + 4 <= size).then(|| word(self.engine, self.memory, at.0 + u64::from(offset)))?
    }
    fn texture(&mut self, handle: u32) -> Option<(TextureKind, TexelKind)> {
        // SET_TEX_HEADER_POOL, and headers of 32 bytes. Their fields are those (upstream reference)'s `TICEntry`.
        let registers = self.engine.registers();
        let pool = u64::from(registers[0x55d]) << 32 | u64::from(registers[0x55e]);
        let at = pool + u64::from(handle & 0xf_ffff) * 32;
        let kind = match word(self.engine, self.memory, at + 16)? >> 23 & 15 {
            0 => TextureKind::D1,
            1 | 7 => TextureKind::D2,
            2 => TextureKind::D3,
            3 => TextureKind::Cube,
            4 => TextureKind::D1Array,
            5 => TextureKind::D2Array,
            6 => TextureKind::Buffer,
            8 => TextureKind::CubeArray,
            _ => return None,
        };
        let texel = match word(self.engine, self.memory, at)? >> 7 & 7 {
            3 => TexelKind::Sint,
            4 => TexelKind::Uint,
            _ => TexelKind::Float,
        };
        Some((kind, texel))
    }
    fn is_pointer(&mut self, bank: u32, offset: u32) -> bool {
        let (Some(low), Some(high)) =
            (self.constant(bank, offset), self.constant(bank, offset + 4))
        else {
            return false;
        };
        let at = u64::from(high) << 32 | u64::from(low);
        at != 0 && self.engine.translate(GpuVa(at)).is_some()
    }
    fn compute(&self) -> ComputeSizes {
        self.sizes
    }
    fn mesh(&self) -> [u32; 3] {
        let registers = self.engine.registers();
        [registers[0x454], registers[0x455], registers[0x456]]
    }
    fn primitive_header(&self) -> Option<[u32; 32]> {
        primitive_header(self.engine, self.memory)
    }
    fn is_of_primitive(&mut self, location: u32) -> bool {
        // SET_MESH_CONTROL. The header's output map starts at byte 54.
        let is_mesh = self.engine.registers()[0x453] & 1 == 1;
        let header = primitive_header(self.engine, self.memory).filter(|_| is_mesh);
        let bytes: Vec<u8> = header.iter().flatten().flat_map(|word| word.to_le_bytes()).collect();
        bytes.get(54 + location as usize / 2).is_some_and(|two| two >> (location % 2 * 4) & 15 != 0)
    }
    fn attribute(&mut self, location: u32) -> TexelKind {
        // SET_VERTEX_ATTRIBUTE_A, NUMERICAL_TYPE.
        match self.engine.registers()[0x458 + location as usize] >> 27 & 7 {
            3 => TexelKind::Sint,
            4 => TexelKind::Uint,
            _ => TexelKind::Float,
        }
    }
    fn target(&mut self, index: u32) -> TexelKind {
        // SET_COLOR_TARGET_FORMAT.
        match self.engine.registers()[0x204 + index as usize * 16] {
            0xc1 | 0xc4 | 0xc8 | 0xcc | 0xd8 | 0xdc | 0xe3 | 0xec | 0xf0 | 0xf5 => TexelKind::Sint,
            0xc2 | 0xc5 | 0xc9 | 0xcd | 0xd2 | 0xd9 | 0xdd | 0xe4 | 0xed | 0xf1 | 0xf6 => {
                TexelKind::Uint
            }
            _ => TexelKind::Float,
        }
    }
}

/// What was found of a program.
struct Found {
    stage: Stage,
    instructions: usize,
    time: Duration,
    /// The module's words, or what stopped it.
    result: Result<usize, String>,
}

#[derive(Default)]
struct Corpus {
    /// The start of what is at an address, for each that was looked at.
    looked: HashMap<(Stage, u64), u64>,
    contents: HashSet<u64>,
    found: Vec<Found>,
    folder: Option<PathBuf>,
    by_address: bool,
}

fn hash(of: &impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    of.hash(&mut hasher);
    hasher.finish()
}

/// The reason without places and registers, so that programs with the same one count together.
fn reason(error: &Error) -> String {
    match error {
        Error::Instruction { bits, name, unknown, .. } => {
            let name = name.unwrap_or("an unknown opcode");
            if *unknown != 0 {
                return format!("{name}, bits that are not understood: {unknown:#x}");
            }
            let text = isa::decode(*bits).map(|one| one.to_string()).unwrap_or_default();
            let mut words = text.split_whitespace().skip_while(|word| !word.starts_with(name));
            words.next().unwrap_or(name).trim_end_matches(';').into()
        }
        Error::Other(what) => {
            let words = what.split_whitespace();
            let is_place = |word: &&str| word.contains("0x") || word.contains('[');
            words.filter(|word| !is_place(word)).collect::<Vec<_>>().join(" ")
        }
    }
}

fn validate(spirv: &[u32]) -> Result<(), String> {
    let bytes: Vec<u8> = spirv.iter().flat_map(|word| word.to_le_bytes()).collect();
    let mut command = Command::new("spirv-val");
    command.args(["--target-env", "vulkan1.3", "-"]).stdin(Stdio::piped()).stderr(Stdio::piped());
    let Ok(mut child) = command.stdout(Stdio::null()).spawn() else { return Ok(()) };
    child.stdin.take().map(|mut to| to.write_all(&bytes)).transpose().map_err(|e| e.to_string())?;
    let output = child.wait_with_output().map_err(|why| why.to_string())?;
    let said = String::from_utf8_lossy(&output.stderr).into_owned();
    if output.status.success() { Ok(()) } else { Err(format!("spirv-val: {}", said.trim())) }
}

impl Corpus {
    fn look(
        &mut self,
        engine: &dyn EngineState,
        memory: &PhysicalMemory,
        stage: Stage,
        at: u64,
        sizes: ComputeSizes,
    ) {
        let start: Option<[u8; 512]> = bytes(engine, memory, at);
        let start = hash(&start);
        if self.looked.insert((stage, at), start) == Some(start) {
            return;
        }
        let mut header = [0; 32];
        let is_compute = stage == Stage::Compute;
        if !is_compute {
            for (place, to) in header.iter_mut().enumerate() {
                *to = word(engine, memory, at + place as u64 * 4).unwrap_or_default();
            }
        }
        let code = if is_compute { at } else { at + 128 };
        let mut state = State { engine, memory, stage, header, code, sizes, read: Vec::new() };
        // As on an Arc A750.
        let host = HostProfile {
            subgroup32: true,
            denormals_kept: true,
            denormals_flushed: true,
            special_floats_kept: true,
            formatless_reads: true,
            storage_alignment: 4,
            meshes_by_address: self.by_address,
            ..HostProfile::default()
        };
        // Stages of one pipeline have different sets.
        let set = match stage {
            Stage::Fragment => 2,
            Stage::Mesh => 1,
            _ => 0,
        };
        let before = Instant::now();
        let result = translate(stage, set, &mut state, &host);
        let time = before.elapsed();
        let instructions = state.read.iter().map(|&(at, _)| at).collect::<HashSet<_>>().len();
        let content = hash(&(stage, header, &state.read));
        if !self.contents.insert(content) {
            return;
        }
        let result = result.map_err(|error| reason(&error)).and_then(|made| {
            if let Some(folder) = &self.folder {
                let bytes: Vec<u8> =
                    made.spirv.iter().flat_map(|word| word.to_le_bytes()).collect();
                let name = format!("{stage:?}-{at:x}-{content:016x}");
                std::fs::write(folder.join(format!("{name}.spv")), bytes)
                    .map_err(|why| why.to_string())?;
                // What each binding is, and what its constant buffers have now.
                let mut lines = String::new();
                for resource in &made.resources {
                    lines += &format!("{resource:?}\n");
                    let Resource::ConstantBuffer { bank, size } = *resource else { continue };
                    let words = (0..size.div_ceil(4)).map(|at| state.constant(bank, at * 4));
                    let bytes: Vec<u8> =
                        words.flat_map(|word| word.unwrap_or(0).to_le_bytes()).collect();
                    std::fs::write(folder.join(format!("{name}.bank{bank}")), bytes)
                        .map_err(|why| why.to_string())?;
                }
                std::fs::write(folder.join(format!("{name}.txt")), lines)
                    .map_err(|why| why.to_string())?;
                let lanes = u32::from(made.needs_subgroup32) * 32;
                let row = format!("{name} {instructions} {} {lanes}\n", time.as_nanos());
                let list = File::options().create(true).append(true).open(folder.join("list.txt"));
                list.and_then(|mut list| list.write_all(row.as_bytes()))
                    .map_err(|why| why.to_string())?;
            }
            validate(&made.spirv).map(|()| made.spirv.len())
        });
        self.found.push(Found { stage, instructions, time, result });
    }

    fn print(&self) {
        let mut stages: BTreeMap<String, Vec<&Found>> = BTreeMap::new();
        for found in &self.found {
            stages.entry(format!("{:?}", found.stage)).or_default().push(found);
        }
        for (stage, all) in stages {
            let made: Vec<&&Found> = all.iter().filter(|found| found.result.is_ok()).collect();
            println!("{stage}: {} programs, {} translate", all.len(), made.len());
            let mut times: Vec<(Duration, usize)> =
                made.iter().map(|found| (found.time, found.instructions)).collect();
            times.sort_unstable();
            if let (Some(middle), Some(worst)) = (times.get(times.len() / 2), times.last()) {
                println!(
                    "  time of a translation: median {:.2?} ({} instructions), worst {:.2?} ({} instructions)",
                    middle.0, middle.1, worst.0, worst.1
                );
            }
            let mut reasons: BTreeMap<&str, usize> = BTreeMap::new();
            for why in all.iter().filter_map(|found| found.result.as_ref().err()) {
                *reasons.entry(why).or_default() += 1;
            }
            let mut reasons: Vec<_> = reasons.into_iter().collect();
            reasons.sort_by_key(|&(why, count)| (std::cmp::Reverse(count), why));
            for (why, count) in reasons {
                println!("  {count:5} {why}");
            }
        }
    }
}

/// Looks at the programs of each draw and launch. The rest is the front end's own renderer for nothing.
struct Watch<R> {
    memory: PhysicalMemory,
    corpus: Arc<Mutex<Corpus>>,
    rest: R,
}

impl<R: Renderer> Renderer for Watch<R> {
    fn draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>) {
        let registers = state.registers();
        let address = |slot: usize| {
            u64::from(registers[0x805 + slot * 16]) << 32 | u64::from(registers[0x806 + slot * 16])
        };
        // SET_PIPELINE_SHADER has whether a slot is on. The vertex slot always is. With SET_MESH_CONTROL it holds the task
        // program, or the mesh program when slot 3 is off, and the geometry slot has only a header. after the reference.
        let is_on = |slot: usize| registers[0x800 + slot * 16] & 1 == 1;
        let mut programs = Vec::new();
        if registers[0x453] & 1 == 1 {
            if is_on(3) {
                programs.extend([(Stage::Task, 1), (Stage::Mesh, 3)]);
            } else {
                programs.push((Stage::Mesh, 1));
            }
        } else {
            programs.push((Stage::Vertex, 1));
            let others = [
                (Stage::TessellationControl, 2),
                (Stage::TessellationEvaluation, 3),
                (Stage::Geometry, 4),
            ];
            programs.extend(others.into_iter().filter(|&(_, slot)| is_on(slot)));
        }
        if is_on(5) {
            programs.push((Stage::Fragment, 5));
        }
        let mut corpus = self.corpus.lock().expect("no translation panics");
        for (stage, slot) in programs {
            corpus.look(state, &self.memory, stage, address(slot), ComputeSizes::default());
        }
        drop(corpus);
        self.rest.draw(state, draw);
    }
    fn dispatch(&mut self, state: &mut dyn EngineState, dispatch: &Dispatch<'_>) {
        // Fields of version 3.0, as the upstream reference reads them.
        let words = dispatch.qmd;
        let at = u64::from(words[49] & 0x1_ffff) << 32 | u64::from(words[48]);
        let sizes = ComputeSizes {
            workgroup: [words[18] >> 16, words[19] & 0xffff, words[19] >> 16],
            shared: words[17] & 0x3_ffff,
            local: (words[23] & 0xff_ffff) + (words[50] & 0xff_ffff),
        };
        let mut corpus = self.corpus.lock().expect("no translation panics");
        corpus.look(state, &self.memory, Stage::Compute, at, sizes);
        drop(corpus);
        self.rest.dispatch(state, dispatch);
    }
    fn clear(&mut self, state: &mut dyn EngineState, clear: &Clear) {
        self.rest.clear(state, clear);
    }
    fn copy(&mut self, state: &mut dyn EngineState, copy: Copy2d) -> bool {
        self.rest.copy(state, copy)
    }
    fn inline_write(&mut self, at: PAddr, data: &[u8]) {
        self.rest.inline_write(at, data);
    }
    fn query(&mut self, query: &Query) {
        self.rest.query(query);
    }
    fn fence(&mut self, done: Box<dyn FnOnce() + Send>) {
        self.rest.fence(done);
    }
    fn wait_for_idle(&mut self) {
        self.rest.wait_for_idle();
    }
    fn submit(&mut self) {
        self.rest.submit();
    }
    fn latest(&mut self, at: PAddr, out: &mut [u8]) -> bool {
        self.rest.latest(at, out)
    }
    fn newer(&mut self) -> Vec<std::ops::Range<u64>> {
        self.rest.newer()
    }
    fn flush(&mut self, at: PAddr, size: u64) {
        self.rest.flush(at, size);
    }
    fn invalidate(&mut self, at: PAddr, size: u64) {
        self.rest.invalidate(at, size);
    }
    fn present(
        &mut self,
        layers: &[Layer],
        fences: &[Fence],
        translate: &dyn Fn(&Layer) -> Option<PAddr>,
    ) {
        self.rest.present(layers, fences, translate);
    }
    fn read_frame(&mut self) -> Option<Frame> {
        None
    }
}

fn main() -> Result<(), String> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let by_address = arguments.last() == Some(&"--by-address");
    let arguments = &arguments[..arguments.len() - usize::from(by_address)];
    let (file, folder) = match arguments[..] {
        [file] => (file, None),
        [file, "--spirv", folder] => (file, Some(PathBuf::from(folder))),
        _ => return Err("use: corpus TRACE [--spirv FOLDER] [--by-address]".into()),
    };
    let open = File::open(file).map_err(|why| format!("{file}: {why}"))?;
    let mut trace =
        TraceReader::new(BufReader::with_capacity(1 << 20, open)).map_err(|why| why.to_string())?;
    let corpus = Arc::new(Mutex::new(Corpus { folder, by_address, ..Corpus::default() }));
    let shared = corpus.clone();
    let mut replay = Replay::with_renderer(
        false,
        Box::new(move |memory| {
            Box::new(Watch {
                memory: memory.physical.clone(),
                corpus: shared.clone(),
                rest: NullRenderer::new(memory.physical.clone(), drop),
            })
        }),
    );
    let result = replay.run(&mut trace, |_| ());
    corpus.lock().expect("no translation panics").print();
    result
}
