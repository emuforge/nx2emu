//! The guest's programs, translated and kept.
//!
//! A translation depends on the program's bytes and on what it asked about the state ([`nx2_shader::Environment`]). Both
//! are written down. A program that was translated is used again when its memory was not written since, or has the same
//! bytes, and each question has the same answer as then.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use ash::vk;
use nx2_gpu::{EngineState, Mappings, ShaderStage};
use nx2_shader::{
    ComputeSizes, Environment, Resource, Stage, TexelKind, TextureKind, Translation, translate,
};
use nx2_types::{GpuVa, PAGE_SIZE, PAddr};

use crate::buffers::Buffers;
use crate::gpu::{Error, Gpu, Named};
use crate::record::Recorder;

/// Bytes in front of a program that say how it is used.
const HEADER: u64 = 128;
/// The longest program that is looked at. One that is longer is refused by the translator, as its end is missing.
const LONGEST: u64 = 1 << 20;

/// What a translation asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Question {
    Constant(u32, u32),
    Texture(u32),
    TextureIn(u32, u32),
    IsPointer(u32, u32),
    Attribute(u32),
    Target(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Answer {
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
    /// Its bindings are the places in this list.
    pub resources: Vec<Resource>,
    pub layout: vk::DescriptorSetLayout,
    pub inputs: u128,
    pub outputs: u128,
}

struct Variant {
    answers: Vec<(Question, Answer)>,
    /// The shader, or why there is none.
    shader: Result<Arc<Shader>, String>,
}

struct Program {
    /// Its header and what was read behind it.
    bytes: Vec<u8>,
    /// Where these are in memory.
    parts: Vec<Range<u64>>,
    /// Its memory was written since they were read.
    stale: bool,
    /// The mappings that led there.
    mappings: Mappings,
    variants: Vec<Variant>,
}

/// What a program sees of the state at a draw.
pub struct Scene<'a> {
    pub state: &'a dyn EngineState,
    /// What the vertex attributes hold, and the colour targets.
    pub attributes: [TexelKind; 32],
    pub targets: [TexelKind; 8],
}

/// Everything that answering takes.
struct Asking<'a, 'b> {
    scene: &'a Scene<'b>,
    recorder: &'a mut Recorder,
    buffers: &'a mut Buffers,
    stage: ShaderStage,
    /// The first error of the card.
    error: Option<Error>,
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
            if let Err(error) = self.buffers.read(self.recorder, from, part) {
                self.error.get_or_insert(error);
                return false;
            }
            parts.push(from.0..from.0 + size);
            done += size as usize;
        }
        true
    }

    fn constant(&mut self, bank: u32, offset: u32) -> Option<u32> {
        let (at, size) = self.scene.state.constant_buffer(self.stage, bank)?;
        let mut word = [0; 4];
        let inside = offset.checked_add(4).is_some_and(|end| end <= size);
        (inside && self.read(GpuVa(at.0 + u64::from(offset)), &mut word, &mut Vec::new()))
            .then(|| u32::from_le_bytes(word))
    }

    fn answer(&mut self, question: Question) -> Answer {
        match question {
            Question::Constant(bank, offset) => Answer::Word(self.constant(bank, offset)),
            // Textures are not looked up yet.
            Question::Texture(_) | Question::TextureIn(..) => Answer::Texture(None),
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
        }
    }
}

/// Answers a translator, and writes it down.
struct Notes<'a, 'b, 'c> {
    asking: Asking<'a, 'b>,
    at: GpuVa,
    program: &'c mut Program,
    header: [u32; 32],
    answers: Vec<(Question, Answer)>,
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
        let start = HEADER + u64::from(offset);
        while (self.program.bytes.len() as u64) < start + 16 {
            // Up to the end of a page, so that nothing is asked for that may not be there.
            let from = self.at.0 + self.program.bytes.len() as u64;
            let size = PAGE_SIZE - from % PAGE_SIZE;
            let mut more = vec![0; size as usize];
            if start > LONGEST || !self.asking.read(GpuVa(from), &mut more, &mut self.program.parts)
            {
                return None;
            }
            self.program.bytes.extend(more);
        }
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
        ComputeSizes::default()
    }

    fn mesh(&self) -> [u32; 3] {
        [0; 3]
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
    list: HashMap<(ShaderStage, PAddr, GpuVa), Program>,
    count: u64,
}

fn stages(stage: ShaderStage) -> (Stage, u32, vk::ShaderStageFlags) {
    match stage {
        ShaderStage::Fragment => (Stage::Fragment, 1, vk::ShaderStageFlags::FRAGMENT),
        _ => (Stage::Vertex, 0, vk::ShaderStageFlags::VERTEX),
    }
}

impl Programs {
    /// Memory was written.
    pub fn written(&mut self, range: &Range<u64>) {
        for program in self.list.values_mut() {
            program.stale |=
                program.parts.iter().any(|part| part.start < range.end && range.start < part.end);
        }
    }

    /// The vertex or pixel program at an address. The inner error says why it cannot be used.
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
        let mut asking = Asking { scene, recorder, buffers, stage, error: None };
        let program = self.list.entry((stage, first, at)).or_insert_with(|| Program {
            bytes: Vec::new(),
            parts: Vec::new(),
            stale: true,
            mappings: scene.state.mappings(),
            variants: Vec::new(),
        });
        let mappings = scene.state.mappings();
        program.stale |= std::mem::replace(&mut program.mappings, mappings) != mappings;
        for part in &program.parts {
            asking.buffers.look(part);
            program.stale |= asking.buffers.has_changed(part);
        }
        if program.stale {
            let mut bytes = vec![0; program.bytes.len().max(HEADER as usize)];
            let mut parts = Vec::new();
            if !asking.read(at, &mut bytes, &mut parts) {
                program.bytes.clear();
                return match asking.error {
                    Some(error) => Err(error),
                    None => Ok(Err(format!("the {stage:?} program is not in memory"))),
                };
            }
            if bytes != program.bytes {
                bytes.truncate(HEADER as usize);
                program.variants.clear();
                program.bytes = bytes;
            }
            (program.parts, program.stale) = (parts, false);
        }
        for variant in &program.variants {
            let same =
                |(question, answer): &(Question, Answer)| asking.answer(*question) == *answer;
            if variant.answers.iter().all(same) {
                return Ok(variant.shader.clone());
            }
        }
        let mut header = [0; 32];
        for (word, bytes) in header.iter_mut().zip(program.bytes.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*bytes);
        }
        let (kind, set, _) = stages(stage);
        let mut notes = Notes { asking, at, program, header, answers: Vec::new() };
        let translation = translate(kind, set, &mut notes, &gpu.host);
        let Notes { asking, answers, program, .. } = notes;
        if let Some(error) = asking.error {
            return Err(error);
        }
        let shader = match translation {
            Ok(translation) => {
                self.count += 1;
                make(&gpu, self.count, stage, translation)?
            }
            Err(why) => Err(format!("a {stage:?} program cannot be translated: {why}")),
        };
        program.variants.push(Variant { answers, shader: shader.clone() });
        Ok(shader)
    }

    /// Destroys everything. The card is done with it.
    pub fn close(&mut self, gpu: &Gpu) {
        let variants = self.list.drain().flat_map(|(_, program)| program.variants);
        for shader in variants.filter_map(|variant| variant.shader.ok()) {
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
        Resource::ConstantBuffer { .. } => None,
        Resource::StorageBuffer { .. } => Some("storage buffers"),
        Resource::Texture { .. } => Some("textures"),
        Resource::Image { .. } => Some("images"),
    });
    if let Some(what) = other {
        return Ok(Err(format!("a {stage:?} program uses {what}, which are not supported yet")));
    }
    let bindings: Vec<_> = (0..translation.resources.len() as u32)
        .map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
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
    let Translation { resources, inputs, outputs, .. } = translation;
    Ok(Ok(Arc::new(Shader { id, module, resources, layout, inputs, outputs })))
}
