//! What is kept on disk between two starts: translated programs, which pipelines they were in, and the driver's cache.
//!
//! The file of programs is a list of records that only grows. It belongs to one translator and one kind of card, which its
//! head says. When something else wrote it, or a record is broken, the file goes on from there, as if the rest was never kept.
//! Of the console's programs it has checksums only.

use std::fs::File;
use std::io::{Read, Seek, Write};
use std::path::Path;

use ash::vk;
use nx2_gpu::ShaderStage;
use nx2_shader::{ComputeSizes, Resource, TexelKind, TextureKind, Translation};
use sha2::{Digest, Sha256};

use crate::gpu::Gpu;
use crate::making::Key;
use crate::mesh;
use crate::programs::{Answer, Question};

/// 16 bytes of a checksum.
pub type Sum = [u32; 4];

/// Changes with the records.
const VERSION: u32 = 2;
/// In front of each record.
const MAGIC: u32 = u32::from_le_bytes(*b"nx2 ");
/// Words of a record in front of its content: the magic number, how many follow, and a checksum of them.
const HEAD: usize = 6;

pub fn sum(bytes: &[u8]) -> Sum {
    let all = Sha256::digest(bytes);
    let words = all.as_chunks::<4>().0;
    std::array::from_fn(|at| u32::from_le_bytes(words[at]))
}

/// A translation with all that it depends on.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    /// The program's number.
    pub id: u64,
    pub stage: ShaderStage,
    /// The checksum of its header and first instruction.
    pub first: Sum,
    /// How many bytes of the program were looked at, its header included, and their checksum.
    pub size: u32,
    pub sum: Sum,
    pub sizes: ComputeSizes,
    pub mesh: mesh::Setup,
    pub answers: Vec<(Question, Answer)>,
    pub translation: Translation,
}

#[derive(Clone, Debug, PartialEq)]
#[expect(clippy::large_enum_variant, reason = "records are not kept in memory")]
pub enum Record {
    Program(Entry),
    /// A pipeline that was made of the programs before it.
    Pipeline(Key),
}

/// The file of programs, when there is one that can be written.
#[derive(Default)]
pub struct Kept(Option<File>);

impl Kept {
    /// Opens the file, or begins it, and gives what is in it. While another emulator has it open, nothing is kept.
    pub fn open(file: &Path, gpu: &Gpu) -> std::io::Result<(Self, Vec<Record>)> {
        let hosts = (&gpu.host, gpu.meshes.as_ref().map(|(_, limits)| &limits.host));
        let writer = format!("{VERSION} {} {hosts:?}", nx2_shader::SOURCES);
        Self::open_as(file, sum(writer.as_bytes()))
    }

    fn open_as(file: &Path, writer: Sum) -> std::io::Result<(Self, Vec<Record>)> {
        let mut file =
            File::options().read(true).append(true).create(true).truncate(false).open(file)?;
        if file.try_lock().is_err() {
            return Ok((Self(None), Vec::new()));
        }
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        let words: Vec<u32> =
            bytes.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
        let mut records = Vec::new();
        let mut good = 0;
        if words.starts_with(&writer) {
            good = writer.len();
            while let Some((record, size)) = Self::next(&words[good..]) {
                records.push(record);
                good += size;
            }
        }
        if good * 4 != bytes.len() {
            file.set_len(good as u64 * 4)?;
            file.rewind()?;
        }
        if good == 0 {
            file.write_all(&bytes_of(&writer))?;
        }
        Ok((Self(Some(file)), records))
    }

    /// The first record in these words, and its size.
    fn next(words: &[u32]) -> Option<(Record, usize)> {
        let (head, rest) = words.split_at_checked(HEAD)?;
        let content = rest.get(..head[1] as usize)?;
        if head[0] != MAGIC || head[2..] != sum(&bytes_of(content)) {
            return None;
        }
        Some((read(&mut Words(content))?, HEAD + content.len()))
    }

    /// Whether records are written.
    pub fn is_open(&self) -> bool {
        self.0.is_some()
    }

    /// Adds a record. After an error nothing is kept any more, and the next start is slower.
    pub fn add(&mut self, record: &Record) {
        let Some(file) = &mut self.0 else { return };
        let mut words = vec![MAGIC, 0, 0, 0, 0, 0];
        write(record, &mut words);
        words[1] = (words.len() - HEAD) as u32;
        let check = sum(&bytes_of(&words[HEAD..]));
        words[2..HEAD].copy_from_slice(&check);
        if file.write_all(&bytes_of(&words)).is_err() {
            self.0 = None;
        }
    }
}

fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

const STAGES: [ShaderStage; 5] = [
    ShaderStage::Vertex,
    ShaderStage::Fragment,
    ShaderStage::Compute,
    ShaderStage::Task,
    ShaderStage::Mesh,
];
const TEXELS: [TexelKind; 3] = [TexelKind::Float, TexelKind::Sint, TexelKind::Uint];
const TEXTURES: [TextureKind; 9] = [
    TextureKind::D1,
    TextureKind::D1Array,
    TextureKind::D2,
    TextureKind::D2Array,
    TextureKind::D3,
    TextureKind::Cube,
    TextureKind::CubeArray,
    TextureKind::Buffer,
    TextureKind::D2Rect,
];

/// The place in a list. What is not in it cannot be read again.
fn place<T: PartialEq>(list: &[T], it: &T) -> u32 {
    list.iter().position(|other| other == it).map_or(u32::MAX, |at| at as u32)
}

struct Words<'a>(&'a [u32]);

impl Words<'_> {
    fn next(&mut self) -> Option<u32> {
        let (&first, rest) = self.0.split_first()?;
        self.0 = rest;
        Some(first)
    }

    fn some<const N: usize>(&mut self) -> Option<[u32; N]> {
        let (&first, rest) = self.0.split_first_chunk()?;
        self.0 = rest;
        Some(first)
    }

    fn of<T: Copy>(&mut self, list: &[T]) -> Option<T> {
        list.get(self.next()? as usize).copied()
    }

    fn truth(&mut self) -> Option<bool> {
        self.of(&[false, true])
    }

    fn maybe<T>(&mut self, read: impl FnOnce(&mut Self) -> Option<T>) -> Option<Option<T>> {
        if self.truth()? { read(self).map(Some) } else { Some(None) }
    }

    fn list<T>(&mut self, read: impl Fn(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        (0..self.next()?).map(|_| read(self)).collect()
    }

    fn u64(&mut self) -> Option<u64> {
        let [low, high] = self.some()?;
        Some(u64::from(high) << 32 | u64::from(low))
    }

    fn u128(&mut self) -> Option<u128> {
        let [low, high] = [self.u64()?, self.u64()?];
        Some(u128::from(high) << 64 | u128::from(low))
    }
}

fn put_u64(number: u64, out: &mut Vec<u32>) {
    out.extend([number as u32, (number >> 32) as u32]);
}

fn put_u128(number: u128, out: &mut Vec<u32>) {
    put_u64(number as u64, out);
    put_u64((number >> 64) as u64, out);
}

fn write(record: &Record, out: &mut Vec<u32>) {
    match record {
        Record::Program(it) => {
            out.push(0);
            put_u64(it.id, out);
            out.push(place(&STAGES, &it.stage));
            out.extend(it.first);
            out.push(it.size);
            out.extend(it.sum);
            out.extend(it.sizes.workgroup);
            out.extend([it.sizes.shared, it.sizes.local]);
            out.extend(it.mesh.words);
            out.push(it.mesh.header.is_some().into());
            out.extend(it.mesh.header.iter().flatten());
            out.push(it.answers.len() as u32);
            for (question, answer) in &it.answers {
                write_question(*question, out);
                write_answer(*answer, out);
            }
            write_translation(&it.translation, out);
        }
        Record::Pipeline(key) => {
            out.push(1);
            for program in key.programs {
                out.push(program.is_some().into());
                put_u64(program.unwrap_or(0), out);
            }
            out.push(key.colours.len() as u32);
            out.extend(key.colours.iter().map(|format| format.as_raw().cast_unsigned()));
            out.push(key.depth.as_raw().cast_unsigned());
            out.push(key.class.as_raw().cast_unsigned());
        }
    }
}

fn read(from: &mut Words<'_>) -> Option<Record> {
    let format = |from: &mut Words<'_>| Some(vk::Format::from_raw(from.next()?.cast_signed()));
    Some(match from.next()? {
        0 => Record::Program(Entry {
            id: from.u64()?,
            stage: from.of(&STAGES)?,
            first: from.some()?,
            size: from.next()?,
            sum: from.some()?,
            sizes: ComputeSizes {
                workgroup: from.some()?,
                shared: from.next()?,
                local: from.next()?,
            },
            mesh: mesh::Setup { words: from.some()?, header: from.maybe(|it| it.some())? },
            answers: from.list(|it| Some((read_question(it)?, read_answer(it)?)))?,
            translation: read_translation(from)?,
        }),
        1 => {
            let mut programs = [None; 3];
            for program in &mut programs {
                let (is_there, id) = (from.truth()?, from.u64()?);
                *program = is_there.then_some(id);
            }
            Record::Pipeline(Key {
                programs,
                colours: from.list(format)?,
                depth: format(from)?,
                class: vk::PrimitiveTopology::from_raw(from.next()?.cast_signed()),
            })
        }
        _ => return None,
    })
}

fn write_question(question: Question, out: &mut Vec<u32>) {
    out.extend(match question {
        Question::Constant(bank, offset) => [0, bank, offset],
        Question::Texture(handle) => [1, handle, 0],
        Question::TextureIn(bank, offset) => [2, bank, offset],
        Question::IsPointer(bank, offset) => [3, bank, offset],
        Question::Attribute(at) => [4, at, 0],
        Question::Target(at) => [5, at, 0],
        Question::OfPrimitive(at) => [6, at, 0],
        Question::Written(at, component) => [7, at, component],
    });
}

fn read_question(from: &mut Words<'_>) -> Option<Question> {
    let [kind, first, second] = from.some()?;
    Some(match kind {
        0 => Question::Constant(first, second),
        1 => Question::Texture(first),
        2 => Question::TextureIn(first, second),
        3 => Question::IsPointer(first, second),
        4 => Question::Attribute(first),
        5 => Question::Target(first),
        6 => Question::OfPrimitive(first),
        7 => Question::Written(first, second),
        _ => return None,
    })
}

fn write_answer(answer: Answer, out: &mut Vec<u32>) {
    out.extend(match answer {
        Answer::Word(None) => [0, 0, 0],
        Answer::Word(Some(word)) => [1, word, 0],
        Answer::Texture(None) => [2, 0, 0],
        Answer::Texture(Some((kind, texels))) => {
            [3, place(&TEXTURES, &kind), place(&TEXELS, &texels)]
        }
        Answer::Truth(is) => [4, is.into(), 0],
        Answer::Kind(kind) => [5, place(&TEXELS, &kind), 0],
    });
}

fn read_answer(from: &mut Words<'_>) -> Option<Answer> {
    let [kind, first, second] = from.some()?;
    let texels = |number: u32| TEXELS.get(number as usize).copied();
    Some(match kind {
        0 => Answer::Word(None),
        1 => Answer::Word(Some(first)),
        2 => Answer::Texture(None),
        3 => Answer::Texture(Some((*TEXTURES.get(first as usize)?, texels(second)?))),
        4 => Answer::Truth(first != 0),
        5 => Answer::Kind(texels(first)?),
        _ => return None,
    })
}

fn write_translation(it: &Translation, out: &mut Vec<u32>) {
    let Translation {
        spirv,
        resources,
        outputs,
        first_row,
        reads_point,
        primitive_outputs,
        inputs,
        needs_subgroup32,
        // This renderer asks for neither.
        reads_rescaling: _,
        reads_render_area: _,
        unstructured_blocks,
        coherent_global,
        coherent_image,
        uses_cooperative_matrix,
    } = it;
    out.push(resources.len() as u32);
    for resource in resources {
        out.extend(match *resource {
            Resource::ConstantBuffer { bank, size } => [0, bank, size, 0, 0, 0],
            Resource::StorageBuffer { bank, offset, written } => {
                [1, bank, offset, written.into(), 0, 0]
            }
            Resource::Texture { bank, offset, count, kind, depth, ms } => {
                let flags = u32::from(depth) | (u32::from(ms) << 1);
                [2, bank, offset, count, place(&TEXTURES, &kind), flags]
            }
            Resource::Image { bank, offset, count, kind, written } => {
                [3, bank, offset, count, place(&TEXTURES, &kind), written.into()]
            }
        });
    }
    [*outputs, *primitive_outputs, *inputs].into_iter().for_each(|it| put_u128(it, out));
    out.extend([first_row.is_some().into(), first_row.unwrap_or(0)]);
    out.extend([
        (*reads_point).into(),
        (*needs_subgroup32).into(),
        (*coherent_global).into(),
        (*coherent_image).into(),
        (*uses_cooperative_matrix).into(),
        *unstructured_blocks,
    ]);
    out.push(spirv.len() as u32);
    out.extend(spirv);
}

fn read_translation(from: &mut Words<'_>) -> Option<Translation> {
    let resources = from.list(|from| {
        let [what, bank, offset, count, kind, last] = from.some()?;
        let kind = TEXTURES.get(kind as usize).copied()?;
        Some(match what {
            0 => Resource::ConstantBuffer { bank, size: offset },
            1 => Resource::StorageBuffer { bank, offset, written: count != 0 },
            2 => Resource::Texture {
                bank,
                offset,
                count,
                kind,
                depth: last & 1 != 0,
                ms: last & 2 != 0,
            },
            3 => Resource::Image { bank, offset, count, kind, written: last != 0 },
            _ => return None,
        })
    })?;
    let [outputs, primitive_outputs, inputs] = [from.u128()?, from.u128()?, from.u128()?];
    let (has_row, row) = (from.truth()?, from.next()?);
    let (reads_point, needs_subgroup32) = (from.truth()?, from.truth()?);
    let (coherent_global, coherent_image, uses_cooperative_matrix) =
        (from.truth()?, from.truth()?, from.truth()?);
    let unstructured_blocks = from.next()?;
    let size = from.next()? as usize;
    let spirv = from.0.get(..size)?.to_vec();
    Some(Translation {
        spirv,
        resources,
        outputs,
        first_row: has_row.then_some(row),
        reads_point,
        primitive_outputs,
        inputs,
        needs_subgroup32,
        reads_rescaling: false,
        reads_render_area: false,
        unstructured_blocks,
        coherent_global,
        coherent_image,
        uses_cooperative_matrix,
    })
}

/// The driver's cache with what is in the file. A driver can trust its own data too much, so a checksum is in front.
pub fn load_cache(gpu: &Gpu, file: Option<&Path>) -> vk::PipelineCache {
    let all = file.and_then(|file| std::fs::read(file).ok()).unwrap_or_default();
    let data = all.split_at_checked(16).filter(|(check, data)| *check == bytes_of(&sum(data)));
    for data in data.map(|(_, data)| data).into_iter().chain([&[][..]]) {
        let info = vk::PipelineCacheCreateInfo::default().initial_data(data);
        // SAFETY: the data is what the driver of a card gave, and one that is not its own is refused or left out.
        if let Ok(cache) = unsafe { gpu.device.create_pipeline_cache(&info, None) } {
            return cache;
        }
    }
    // It goes without.
    vk::PipelineCache::null()
}

/// Writes the driver's cache to its file. Without that the next start is slower, and nothing else.
pub fn save_cache(gpu: &Gpu, cache: vk::PipelineCache, file: &Path) {
    if cache == vk::PipelineCache::null() {
        return;
    }
    // SAFETY: the cache is of this device.
    let Ok(data) = (unsafe { gpu.device.get_pipeline_cache_data(cache) }) else { return };
    let mut all = bytes_of(&sum(&data));
    all.extend(data);
    let new = file.with_extension("new");
    let _ = std::fs::write(&new, all).and_then(|()| std::fs::rename(&new, file));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn records() -> Vec<Record> {
        let resources = vec![
            Resource::ConstantBuffer { bank: 1, size: 64 },
            Resource::StorageBuffer { bank: 2, offset: 8, written: true },
            Resource::Texture {
                bank: 3,
                offset: 4,
                count: 1,
                kind: TextureKind::Cube,
                depth: true,
                ms: false,
            },
            Resource::Image {
                bank: 0,
                offset: 12,
                count: 1,
                kind: TextureKind::D3,
                written: false,
            },
        ];
        let answers = vec![
            (Question::Constant(1, 2), Answer::Word(None)),
            (Question::Constant(1, 3), Answer::Word(Some(7))),
            (Question::Texture(5), Answer::Texture(None)),
            (Question::TextureIn(1, 9), Answer::Texture(Some((TextureKind::D2, TexelKind::Uint)))),
            (Question::IsPointer(0, 8), Answer::Truth(true)),
            (Question::Attribute(3), Answer::Kind(TexelKind::Sint)),
            (Question::Target(1), Answer::Kind(TexelKind::Float)),
            (Question::OfPrimitive(4), Answer::Truth(false)),
            (Question::Written(4, 3), Answer::Truth(true)),
        ];
        let translation = Translation {
            spirv: vec![0x0723_0203, 1, 2, 3],
            resources,
            outputs: 1 << 100 | 5,
            first_row: Some(3),
            reads_point: true,
            primitive_outputs: 9 << 60,
            inputs: u128::MAX,
            needs_subgroup32: false,
            reads_rescaling: false,
            reads_render_area: false,
            unstructured_blocks: 2,
            coherent_global: false,
            coherent_image: false,
            uses_cooperative_matrix: false,
        };
        let program = Entry {
            id: 1 << 33,
            stage: ShaderStage::Mesh,
            first: [1, 2, 3, 4],
            size: 400,
            sum: sum(b"a program"),
            sizes: ComputeSizes { workgroup: [1, 2, 3], shared: 4, local: 5 },
            mesh: mesh::Setup {
                words: [6, 7, 8],
                header: Some(std::array::from_fn(|at| at as u32)),
            },
            answers,
            translation,
        };
        let key = Key {
            programs: [Some(1 << 33), None, Some(4)],
            colours: vec![vk::Format::R8G8B8A8_UNORM, vk::Format::UNDEFINED],
            depth: vk::Format::D32_SFLOAT,
            class: vk::PrimitiveTopology::TRIANGLE_LIST,
        };
        vec![Record::Program(program), Record::Pipeline(key)]
    }

    #[test]
    fn records_come_back_up_to_the_first_broken_one() {
        let file = std::env::temp_dir().join(format!("nx2-kept-{}", std::process::id()));
        let _ = std::fs::remove_file(&file);
        let open = |writer: Sum| Kept::open_as(&file, writer).expect("a file");
        let all = records();
        {
            let (mut kept, found) = open([1; 4]);
            assert!(found.is_empty());
            // A second emulator keeps nothing.
            let (mut other, _) = open([1; 4]);
            other.add(&all[1]);
            all.iter().for_each(|record| kept.add(record));
        }
        assert_eq!(open([1; 4]).1, all);
        // A record that was not written to its end is dropped, and what is added after it can be read.
        let size = std::fs::metadata(&file).expect("the file").len();
        let cut = File::options().write(true).open(&file).expect("the file");
        cut.set_len(size - 3).expect("a shorter file");
        {
            let (mut kept, found) = open([1; 4]);
            assert_eq!(found, all[..1]);
            kept.add(&all[1]);
        }
        assert_eq!(open([1; 4]).1, all);
        // Another translator begins again.
        assert!(open([2; 4]).1.is_empty());
        assert!(open([1; 4]).1.is_empty());
        std::fs::remove_file(&file).expect("the file");
    }
}
