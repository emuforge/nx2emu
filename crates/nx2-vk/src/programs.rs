//! The guest's programs, translated and kept.
//!
//! A translation depends on the program's bytes and on what it asked about the state ([`nx2_shader::Environment`]). Both
//! are written down. A program that was translated is used again when its memory was not written since, or has the same
//! bytes, and each question has the same answer as then.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use nx2_gpu::{EngineState, Later, Mappings, ShaderStage};
use nx2_shader::{
    ComputeSizes, Environment, Resource, Stage, TexelKind, TextureKind, Translation, translate,
};
use nx2_types::{GpuVa, PAGE_SIZE, PAddr, QuickMap};

use crate::buffers::Buffers;
use crate::gpu::{Error, Gpu, Named};
use crate::kept::{Entry, Kept, Record, Sum, sum};
use crate::making::{Key, Shaders};
use crate::mesh;
use crate::record::Recorder;
use crate::textures::{self, Table, Texture};

/// Bytes in front of a program that say how it is used. A compute program has none.
const HEADER: u64 = 128;

fn header(stage: ShaderStage) -> u64 {
    if stage == ShaderStage::Compute { 0 } else { HEADER }
}
/// The longest program that is looked at. One that is longer is refused by the translator, as its end is missing.
const LONGEST: u64 = 1 << 20;

/// What a translation asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Question {
    Constant(u32, u32),
    Texture(u32),
    TextureIn(u32, u32),
    IsPointer(u32, u32),
    Attribute(u32),
    Target(u32),
    OfPrimitive(u32),
    Written(u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    Word(Option<u32>),
    Texture(Option<(TextureKind, TexelKind)>),
    Truth(bool),
    Kind(TexelKind),
}

/// A program for the card.
pub struct Shader {
    /// A number of its own.
    pub id: u64,
    pub module: vk::ShaderModule,
    pub stage: vk::ShaderStageFlags,
    /// Its bindings are the places in this list.
    pub resources: Vec<Resource>,
    pub layout: vk::DescriptorSetLayout,
    pub inputs: u128,
    pub outputs: u128,
    pub needs_subgroup32: bool,
    /// For task and mesh programs without descriptors, see [`Translation::first_row`].
    pub first_row: Option<u32>,
    /// Of a mesh program's outputs, those that a whole primitive has.
    pub primitive_outputs: u128,
    pub reads_point: bool,
}

struct Variant {
    sizes: ComputeSizes,
    /// Only of a task or mesh program.
    mesh: mesh::Setup,
    answers: Vec<(Question, Answer)>,
    /// The shader, or why there is none.
    shader: Result<Arc<Shader>, String>,
}

/// Programs with the same bytes are one, wherever they are.
struct Content {
    /// How many bytes were looked at, and their checksum.
    size: usize,
    sum: Sum,
    variants: Vec<Arc<Variant>>,
}

struct Program {
    /// Its header and what was read behind it.
    bytes: Vec<u8>,
    /// Where these are in memory.
    parts: Vec<Range<u64>>,
    /// Its memory was written since they were read.
    stale: bool,
    /// The stamp of that memory then.
    stamp: u64,
    /// The mappings that led there.
    mappings: Mappings,
    variants: Vec<Arc<Variant>>,
}

/// What a program sees of the state at a draw.
pub struct Scene<'a> {
    pub state: &'a dyn EngineState,
    /// What the vertex attributes hold, and the colour targets.
    pub attributes: [TexelKind; 32],
    pub targets: [TexelKind; 8],
    /// Of a compute launch.
    pub sizes: ComputeSizes,
    /// The index of a sampler is that of its texture.
    pub linked: bool,
    /// Of a draw with a mesh program.
    pub mesh: mesh::Setup,
    /// What that program writes for whole primitives, four bits for each location.
    pub of_primitives: u128,
    /// What the vertex or mesh program writes, the same way.
    pub written: u128,
    /// For a draw that comes later: what is written until then. Nothing waits for the card then, and there is no program
    /// when it takes bytes that nobody knows yet.
    pub later: Option<&'a Later>,
}

/// Everything that answering takes.
struct Asking<'a, 'b> {
    scene: &'a Scene<'b>,
    recorder: &'a mut Recorder,
    buffers: &'a mut Buffers,
    stage: ShaderStage,
    /// The first error of the card.
    error: Option<Error>,
    /// What is not supported of a texture that was asked for.
    why: Option<String>,
}

impl Asking<'_, '_> {
    /// Reads `out.len()` bytes at a graphics address, and notes where they are. Whether all of it is mapped.
    fn read(&mut self, at: GpuVa, out: &mut [u8], parts: &mut Vec<Range<u64>>) -> bool {
        let mut done = 0;
        while done < out.len() {
            let Some((from, left)) = self.scene.state.translate(GpuVa(at.0 + done as u64)) else {
                return false;
            };
            let size = left.min((out.len() - done) as u64);
            if size == 0 || !self.buffers.has(from, size) {
                return false;
            }
            let part = &mut out[done..done + size as usize];
            if let Some(later) = self.scene.later {
                if self.buffers.latest(self.recorder, from, part).is_none() {
                    self.error.get_or_insert(Error::Drawn(from.0, from.0 + size));
                    return false;
                }
                later.over(from, part);
            } else if let Err(error) = self.buffers.read(self.recorder, from, part) {
                self.error.get_or_insert(error);
                return false;
            }
            parts.push(from.0..from.0 + size);
            done += size as usize;
        }
        true
    }

    fn constant(&mut self, bank: u32, offset: u32) -> Option<u32> {
        if offset.is_multiple_of(4) && self.scene.later.is_none() {
            let which = (self.stage, bank, offset);
            let word = textures::word(self.scene.state, self.recorder, self.buffers, which);
            return word.unwrap_or_else(|error| {
                self.error.get_or_insert(error);
                None
            });
        }
        let (at, size) = self.scene.state.constant_buffer(self.stage, bank)?;
        let mut word = [0; 4];
        let inside = offset.checked_add(4).is_some_and(|end| end <= size);
        (inside && self.read(GpuVa(at.0 + u64::from(offset)), &mut word, &mut Vec::new()))
            .then(|| u32::from_le_bytes(word))
    }

    /// An entry of the table as a later draw finds it.
    fn entry(&mut self, at: Option<PAddr>) -> Option<textures::Entry> {
        let (from, mut bytes) = (at?, [0; 32]);
        if self.buffers.latest(self.recorder, from, &mut bytes).is_none() {
            self.error.get_or_insert(Error::Drawn(from.0, from.0 + 32));
            return None;
        }
        self.scene.later?.over(from, &mut bytes);
        let words = bytes.as_chunks::<4>().0;
        Some(std::array::from_fn(|index| u32::from_le_bytes(words[index])))
    }

    fn texture(&mut self, handle: u32) -> Option<(TextureKind, TexelKind)> {
        let [index, _] = textures::indices(handle, self.scene.linked);
        let (state, table) = (self.scene.state, Table::Textures);
        let entry = if self.scene.later.is_some() {
            Ok(self.entry(textures::entry_at(state, self.buffers, table, index)))
        } else {
            let entry = textures::entry(state, self.recorder, self.buffers, table, index);
            entry.map(|entry| entry.map(|(_, entry)| entry))
        };
        match entry {
            Err(error) => {
                self.error.get_or_insert(error);
                None
            }
            Ok(None) => None,
            Ok(Some(entry)) => match Texture::new(&entry) {
                Ok(texture) => Some((texture.kind, texture.texels)),
                Err(why) => {
                    self.why = Some(why);
                    None
                }
            },
        }
    }

    fn answer(&mut self, question: Question) -> Answer {
        match question {
            Question::Constant(bank, offset) => Answer::Word(self.constant(bank, offset)),
            Question::Texture(handle) => Answer::Texture(self.texture(handle)),
            Question::TextureIn(bank, offset) => {
                let handle = self.constant(bank, offset);
                Answer::Texture(handle.and_then(|handle| self.texture(handle)))
            }
            Question::IsPointer(bank, offset) => {
                let halves = [offset, offset + 4].map(|offset| self.constant(bank, offset));
                let [Some(low), Some(high)] = halves else { return Answer::Truth(false) };
                let at = GpuVa(u64::from(high) << 32 | u64::from(low));
                Answer::Truth(self.scene.state.translate(at).is_some())
            }
            Question::Attribute(at) => {
                let kinds = &self.scene.attributes;
                Answer::Kind(kinds.get(at as usize).copied().unwrap_or(TexelKind::Float))
            }
            Question::Target(at) => {
                let kinds = &self.scene.targets;
                Answer::Kind(kinds.get(at as usize).copied().unwrap_or(TexelKind::Float))
            }
            Question::OfPrimitive(at) => {
                Answer::Truth(at < 32 && self.scene.of_primitives >> (at * 4) & 0xf != 0)
            }
            Question::Written(at, component) => {
                Answer::Truth(at < 32 && self.scene.written >> (at * 4 + component) & 1 != 0)
            }
        }
    }
}

/// Answers a translator, and writes it down.
struct Notes<'a, 'b, 'c> {
    asking: Asking<'a, 'b>,
    at: GpuVa,
    program: &'c mut Program,
    header: [u32; 32],
    /// How many bytes of the program were looked at.
    size: usize,
    answers: Vec<(Question, Answer)>,
}

impl Program {
    /// Reads on up to a number of bytes. Whether they are there.
    fn extend(&mut self, asking: &mut Asking<'_, '_>, at: GpuVa, size: u64) -> bool {
        while (self.bytes.len() as u64) < size {
            // Up to the end of a page, so that nothing is asked for that may not be there.
            let from = at.0 + self.bytes.len() as u64;
            let mut more = vec![0; (PAGE_SIZE - from % PAGE_SIZE) as usize];
            if size > LONGEST || !asking.read(GpuVa(from), &mut more, &mut self.parts) {
                return false;
            }
            self.bytes.extend(more);
        }
        true
    }
}

impl Notes<'_, '_, '_> {
    fn ask(&mut self, question: Question) -> Answer {
        if let Some((_, answer)) = self.answers.iter().find(|(asked, _)| *asked == question) {
            return *answer;
        }
        let answer = self.asking.answer(question);
        self.answers.push((question, answer));
        answer
    }
}

impl Environment for Notes<'_, '_, '_> {
    fn header(&self) -> &[u32; 32] {
        &self.header
    }

    fn instruction(&mut self, offset: u32) -> Option<u128> {
        let start = header(self.asking.stage) + u64::from(offset);
        if !self.program.extend(&mut self.asking, self.at, start + 16) {
            return None;
        }
        self.size = self.size.max(start as usize + 16);
        let bytes = &self.program.bytes[start as usize..][..16];
        Some(u128::from_le_bytes(bytes.try_into().ok()?))
    }

    fn constant(&mut self, bank: u32, offset: u32) -> Option<u32> {
        match self.ask(Question::Constant(bank, offset)) {
            Answer::Word(word) => word,
            _ => None,
        }
    }

    fn texture(&mut self, handle: u32) -> Option<(TextureKind, TexelKind)> {
        match self.ask(Question::Texture(handle)) {
            Answer::Texture(texture) => texture,
            _ => None,
        }
    }

    fn texture_in(&mut self, bank: u32, offset: u32) -> Option<(TextureKind, TexelKind)> {
        match self.ask(Question::TextureIn(bank, offset)) {
            Answer::Texture(texture) => texture,
            _ => None,
        }
    }

    fn is_pointer(&mut self, bank: u32, offset: u32) -> bool {
        self.ask(Question::IsPointer(bank, offset)) == Answer::Truth(true)
    }

    fn compute(&self) -> ComputeSizes {
        self.asking.scene.sizes
    }

    fn mesh(&self) -> [u32; 3] {
        self.asking.scene.mesh.words
    }

    fn primitive_header(&self) -> Option<[u32; 32]> {
        self.asking.scene.mesh.header
    }

    fn is_of_primitive(&mut self, location: u32) -> bool {
        self.ask(Question::OfPrimitive(location)) == Answer::Truth(true)
    }

    fn is_written(&mut self, location: u32, component: u32) -> bool {
        self.ask(Question::Written(location, component)) == Answer::Truth(true)
    }

    fn attribute(&mut self, location: u32) -> TexelKind {
        match self.ask(Question::Attribute(location)) {
            Answer::Kind(kind) => kind,
            _ => TexelKind::Float,
        }
    }

    fn target(&mut self, index: u32) -> TexelKind {
        match self.ask(Question::Target(index)) {
            Answer::Kind(kind) => kind,
            _ => TexelKind::Float,
        }
    }
}

/// All programs, by the stage and the address of the first byte in memory and for the graphics processor.
#[derive(Default)]
pub struct Programs {
    list: QuickMap<(ShaderStage, PAddr, GpuVa), Program>,
    /// By the checksum of the header and the first instruction.
    known: HashMap<(ShaderStage, Sum), Vec<Content>>,
    /// Each once.
    shaders: Vec<Arc<Shader>>,
    count: u64,
    pub kept: Kept,
    /// Where each program goes that is translated, as the console has it and as the card gets it.
    pub folder: Option<PathBuf>,
    /// Translations, and the time that they took.
    pub made: (u64, Duration),
}

fn stages(stage: ShaderStage) -> (Stage, u32, vk::ShaderStageFlags) {
    match stage {
        ShaderStage::Fragment => (Stage::Fragment, 1, vk::ShaderStageFlags::FRAGMENT),
        ShaderStage::Compute => (Stage::Compute, 0, vk::ShaderStageFlags::COMPUTE),
        ShaderStage::Task => (Stage::Task, 2, vk::ShaderStageFlags::TASK_EXT),
        ShaderStage::Mesh => (Stage::Mesh, 0, vk::ShaderStageFlags::MESH_EXT),
        _ => (Stage::Vertex, 0, vk::ShaderStageFlags::VERTEX),
    }
}

impl Programs {
    /// The program at an address. The inner error says why it cannot be used.
    pub fn get(
        &mut self,
        recorder: &mut Recorder,
        buffers: &mut Buffers,
        scene: &Scene<'_>,
        stage: ShaderStage,
        at: GpuVa,
    ) -> Result<Result<Arc<Shader>, String>, Error> {
        let Some((first, _)) = scene.state.translate(at) else {
            return Ok(Err(format!("the {stage:?} program is not in memory")));
        };
        let gpu = recorder.gpu.clone();
        let mut asking = Asking { scene, recorder, buffers, stage, error: None, why: None };
        let program = self.list.entry((stage, first, at)).or_insert_with(|| Program {
            bytes: Vec::new(),
            parts: Vec::new(),
            stale: true,
            stamp: 0,
            mappings: scene.state.mappings(),
            variants: Vec::new(),
        });
        let mappings = scene.state.mappings();
        program.stale |= std::mem::replace(&mut program.mappings, mappings) != mappings;
        asking.buffers.look();
        let stamp = |buffers: &Buffers, parts: &[Range<u64>]| {
            parts.iter().map(|part| buffers.stamp(part)).max().unwrap_or(0)
        };
        program.stale |= stamp(asking.buffers, &program.parts) != program.stamp;
        if program.stale {
            let mut bytes = vec![0; program.bytes.len().max(header(stage) as usize)];
            let mut parts = Vec::new();
            if !asking.read(at, &mut bytes, &mut parts) {
                program.bytes.clear();
                return match asking.error {
                    Some(error) => Err(error),
                    None => Ok(Err(format!("the {stage:?} program is not in memory"))),
                };
            }
            if bytes != program.bytes {
                bytes.truncate(header(stage) as usize);
                program.variants.clear();
                program.bytes = bytes;
            }
            program.stamp = stamp(asking.buffers, &parts);
            (program.parts, program.stale) = (parts, scene.later.is_some());
        }
        let is_mesh = matches!(stage, ShaderStage::Task | ShaderStage::Mesh);
        let mesh = if is_mesh { scene.mesh } else { mesh::Setup::default() };
        let fits = |asking: &mut Asking<'_, '_>, variant: &Variant| {
            let mut same =
                |(question, answer): &(Question, Answer)| asking.answer(*question) == *answer;
            variant.sizes == scene.sizes
                && variant.mesh == mesh
                && variant.answers.iter().all(&mut same)
        };
        if let Some(variant) = program.variants.iter().find(|it| fits(&mut asking, it)) {
            return Ok(variant.shader.clone());
        }
        // What a later draw reads is not watched, so that the next draw has to look again.
        program.stale |= scene.later.is_some();
        let (start, _making) = (Instant::now(), gpu.making.begin());
        let start_of_code = header(stage) + 16;
        let first = program.extend(&mut asking, at, start_of_code);
        let first = first.then(|| (stage, sum(&program.bytes[..start_of_code as usize])));
        let contents = first.and_then(|first| self.known.get(&first));
        for content in contents.into_iter().flatten() {
            if program.extend(&mut asking, at, content.size as u64)
                && sum(&program.bytes[..content.size]) == content.sum
                && let Some(variant) = content.variants.iter().find(|it| fits(&mut asking, it))
            {
                program.stamp = stamp(asking.buffers, &program.parts);
                program.variants.push(variant.clone());
                asking.recorder.given.programs += start.elapsed().as_micros() as u64;
                return Ok(variant.shader.clone());
            }
        }
        if let Some(error) = asking.error {
            return Err(error);
        }
        let mut header = [0; 32];
        for (word, bytes) in header.iter_mut().zip(program.bytes.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*bytes);
        }
        let (kind, set, _) = stages(stage);
        let mut notes = Notes { asking, at, program, header, size: 0, answers: Vec::new() };
        let host = match &gpu.meshes {
            Some((_, limits)) if is_mesh => &limits.host,
            _ => &gpu.host,
        };
        let translation = translate(kind, set, &mut notes, host);
        crate::count(&mut self.made, start);
        let Notes { asking, answers, program, size, .. } = notes;
        if let Some(error) = asking.error {
            return Err(error);
        }
        let shader = match translation {
            Ok(translation) => {
                self.count += 1;
                if let Some(folder) = &self.folder {
                    let spirv: Vec<u8> =
                        translation.spirv.iter().flat_map(|word| word.to_le_bytes()).collect();
                    let file = |end| folder.join(format!("{}.{end}", self.count));
                    // What cannot be written is missing there.
                    let _ = std::fs::write(file("spv"), spirv);
                    let _ = std::fs::write(file("bin"), &program.bytes);
                }
                let sum = sum(&program.bytes[..size]);
                if let (true, Some((_, first))) = (self.kept.is_open(), first) {
                    self.kept.add(&Record::Program(Entry {
                        id: self.count,
                        stage,
                        first,
                        size: size as u32,
                        sum,
                        sizes: scene.sizes,
                        mesh,
                        answers: answers.clone(),
                        translation: translation.clone(),
                    }));
                }
                make(&gpu, self.count, stage, translation)?
            }
            Err(why) => {
                let why = asking
                    .why
                    .map_or_else(|| why.to_string(), |why| format!("{why} are not supported"));
                Err(format!("a {stage:?} program cannot be translated: {why}"))
            }
        };
        self.shaders.extend(shader.as_ref().ok().cloned());
        let variant =
            Arc::new(Variant { sizes: scene.sizes, mesh, answers, shader: shader.clone() });
        program.variants.push(variant.clone());
        if let Some(first) = first {
            let sum = sum(&program.bytes[..size]);
            Self::know(self.known.entry(first).or_default(), size, sum, variant);
        }
        asking.recorder.given.programs += start.elapsed().as_micros() as u64;
        Ok(shader)
    }

    fn know(contents: &mut Vec<Content>, size: usize, sum: Sum, variant: Arc<Variant>) {
        match contents.iter_mut().find(|it| it.size == size && it.sum == sum) {
            Some(content) => content.variants.push(variant),
            None => contents.push(Content { size, sum, variants: vec![variant] }),
        }
    }

    /// Takes over what an earlier start kept, and gives the programs of each pipeline. They are the same as then.
    pub fn load(&mut self, gpu: &Gpu, records: Vec<Record>) -> Result<Vec<(Key, Shaders)>, Error> {
        let mut by_id: HashMap<u64, Arc<Shader>> = HashMap::new();
        let mut pipelines = Vec::new();
        for record in records {
            match record {
                Record::Program(it) => {
                    self.count = self.count.max(it.id);
                    let Ok(shader) = make(gpu, it.id, it.stage, it.translation)? else { continue };
                    self.shaders.push(shader.clone());
                    if it.stage == ShaderStage::Compute {
                        pipelines.push((Key::launch(&shader), [Some(shader.clone()), None, None]));
                    }
                    by_id.insert(it.id, shader.clone());
                    let (sizes, mesh, answers) = (it.sizes, it.mesh, it.answers);
                    let variant = Arc::new(Variant { sizes, mesh, answers, shader: Ok(shader) });
                    let contents = self.known.entry((it.stage, it.first)).or_default();
                    Self::know(contents, it.size as usize, it.sum, variant);
                }
                Record::Pipeline(key) => {
                    let shaders = key.programs.map(|id| id.and_then(|id| by_id.get(&id).cloned()));
                    if shaders.each_ref().map(|it| it.as_ref().map(|it| it.id)) == key.programs {
                        pipelines.push((key, shaders));
                    }
                }
            }
        }
        Ok(pipelines)
    }

    /// For each stage: programs that can run, and those of which no variant can.
    pub fn counts(&self) -> BTreeMap<String, [u64; 2]> {
        let mut counts = BTreeMap::new();
        for ((stage, ..), program) in self.list.iter().filter(|(_, p)| !p.variants.is_empty()) {
            let fails = program.variants.iter().all(|variant| variant.shader.is_err());
            counts.entry(format!("{stage:?}")).or_insert([0; 2])[usize::from(fails)] += 1;
        }
        counts
    }

    /// Destroys everything. The card is done with it.
    pub fn close(&mut self, gpu: &Gpu) {
        self.list.clear();
        self.known.clear();
        for shader in self.shaders.drain(..) {
            // SAFETY: the caller's word, and each is in the list once.
            unsafe {
                gpu.device.destroy_shader_module(shader.module, None);
                gpu.device.destroy_descriptor_set_layout(shader.layout, None);
            }
        }
    }
}

/// Makes a shader of a translation. The inner error names what the renderer cannot bind.
fn make(
    gpu: &Gpu,
    id: u64,
    stage: ShaderStage,
    translation: Translation,
) -> Result<Result<Arc<Shader>, String>, Error> {
    let other = translation.resources.iter().find_map(|resource| match resource {
        Resource::ConstantBuffer { .. }
        | Resource::StorageBuffer { .. }
        | Resource::Texture { count: 1, .. }
        | Resource::Image { count: 1, .. } => None,
        Resource::Texture { .. } => Some("arrays of textures"),
        Resource::Image { .. } => Some("arrays of images"),
    });
    if let Some(what) = other {
        return Ok(Err(format!("a {stage:?} program uses {what}, which are not supported yet")));
    }
    let described = translation.resources.iter().filter(|_| translation.first_row.is_none());
    let bindings: Vec<_> = (0..)
        .zip(described)
        .map(|(binding, resource)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(match resource {
                    Resource::ConstantBuffer { .. } => vk::DescriptorType::UNIFORM_BUFFER,
                    Resource::StorageBuffer { .. } => vk::DescriptorType::STORAGE_BUFFER,
                    Resource::Image { .. } => vk::DescriptorType::STORAGE_IMAGE,
                    Resource::Texture { .. } => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                })
                .descriptor_count(1)
                .stage_flags(stages(stage).2)
        })
        .collect();
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    // SAFETY: the bindings are numbered from 0, and there are fewer than any card allows.
    let layout = unsafe { gpu.device.create_descriptor_set_layout(&info, None) }
        .named("vkCreateDescriptorSetLayout")?;
    let info = vk::ShaderModuleCreateInfo::default().code(&translation.spirv);
    // SAFETY: the translator writes valid SPIR-V, which its tests check with spirv-val.
    let module = unsafe { gpu.device.create_shader_module(&info, None) };
    let module = module.named("vkCreateShaderModule").inspect_err(|_| {
        // SAFETY: nothing uses it.
        unsafe { gpu.device.destroy_descriptor_set_layout(layout, None) };
    })?;
    Ok(Ok(Arc::new(Shader {
        id,
        module,
        stage: stages(stage).2,
        layout,
        resources: translation.resources,
        inputs: translation.inputs,
        outputs: translation.outputs,
        needs_subgroup32: translation.needs_subgroup32,
        first_row: translation.first_row,
        primitive_outputs: translation.primitive_outputs,
        reads_point: translation.reads_point,
    })))
}
