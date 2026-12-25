//! The `.nx` container, versions 0.2 and 0.3, after nxformat's reader (MIT, `LICENSE-nxformat` in this crate).
//!
//! A file has a header, blocks of data, then tables: media (icons and control data), the catalog (games and their
//! versions), the manifest (folders and files), the table of blocks, and checksums. The header is there twice, and
//! the newer one that is whole counts, so that a file survives an edit that was cut short.

mod blocks;
mod catalog;
mod manifest;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::bytes::{Fault, Fields, Result, align_up, check, end};
use crate::{File, FileTree, Npdm, Source, Title, nso};
use blocks::Blocks;
use catalog::{Catalog, NONE, Snapshot};
use manifest::{Files, Manifest, Node};

const MAGIC: &[u8] = b"NXAR";
const PAGE: u64 = 4096;
const MAX_CATALOG: u64 = 16 << 20;
const MAX_MANIFEST: u64 = 128 << 20;
const MAX_MEDIA: u64 = 4 << 30;
/// All icons and control data of a game together.
const MAX_CONTROL: u64 = 64 << 20;
const MAX_NPDM: u64 = 1 << 20;

/// Whether a file says that it is a `.nx`, in either header.
pub(crate) fn is_nx(file: &File) -> bool {
    [0, PAGE].into_iter().any(|at| {
        let mut magic = [0; 4];
        file.read_at(at, &mut magic).is_ok() && magic == MAGIC
    })
}

/// Part of the file.
#[derive(Clone, Copy)]
struct Part {
    at: u64,
    len: u64,
}

fn load(file: &File, part: Part) -> Result<Vec<u8>> {
    let mut bytes = vec![0; usize::try_from(part.len).map_err(|_| Fault::TooLarge("a table"))?];
    file.read_at(part.at, &mut bytes)?;
    Ok(bytes)
}

fn load_checked(file: &File, part: Part, digest: [u8; 32], why: &'static str) -> Result<Vec<u8>> {
    let bytes = load(file, part)?;
    check(Sha256::digest(&bytes).as_slice() == digest, why)?;
    Ok(bytes)
}

/// Control data, an icon, or something else that is kept with a game.
struct Media {
    part: Part,
    digest: [u8; 32],
}

/// One of the two headers with what it leads to.
struct Header {
    data: std::ops::Range<u64>,
    manifest: Part,
    manifest_digest: [u8; 32],
    blocks: u64,
    index: Part,
    checks: Part,
    index_digest: [u8; 32],
    catalog: Catalog,
    media: Part,
}

/// The tables behind a header, which are read when it is known to be the one that counts.
struct Tables {
    manifest: Vec<u8>,
    index: Vec<u8>,
}

/// An open container.
pub(crate) struct Archive {
    file: File,
    catalog: Catalog,
    media: Vec<Media>,
    content: Arc<Content>,
    /// The files of the version that is started, when there is one.
    nodes: Vec<Node>,
}

/// What reads of files need.
struct Content {
    blocks: Blocks,
    files: Files,
}

impl Header {
    /// Reads what one header says about a file of `physical` bytes.
    fn read(file: &File, bytes: &[u8], physical: u64) -> Result<Self> {
        let h = Fields(bytes);
        let (major, minor) = (h.u16(4)?, h.u16(6)?);
        if major != 0 || !matches!(minor, 2 | 3) || h.u32(8)? != 256 {
            return Err(Fault::Unsupported("its version of the .nx format is not known here"));
        }
        if h.u16(12)? != 1 || h.u16(14)? != 0 {
            return Err(Fault::Unsupported("it needs a feature that is not known here"));
        }
        check(u64::from(h.u32(224)?) == blocks::SLICE, "a header that is wrong")?;
        h.zero(228, 24, "a header that is wrong")?;
        let part = |at| Ok::<_, Fault>(Part { at: h.u64(at)?, len: h.u64(at + 8)? });
        // Bytes after this size are left from an edit that was cut short.
        let size = h.u64(16)?;
        check(size <= physical, "it ends too early")?;
        let (catalog, media, data, manifest) = (part(24)?, part(40)?, part(56)?, part(72)?);
        let (index_at, blocks, checks) = (h.u64(88)?, h.u64(96)?, part(104)?);
        for part in [catalog, manifest] {
            end(part.at, part.len, size)?;
        }
        check(catalog.len >= 128 && manifest.len >= 96, "a table that is too short")?;
        if catalog.len > MAX_CATALOG || manifest.len > MAX_MANIFEST || media.len > MAX_MEDIA {
            return Err(Fault::TooLarge("its tables"));
        }
        Blocks::check_size(blocks, checks.len)?;
        let index = Part { at: index_at, len: blocks * 24 };
        let missing = "a header that contradicts itself";
        check((media.len == 0 && media.at == 0) || media.len >= 32, missing)?;
        let data_end = if blocks == 0 {
            check([index.at, checks.at, checks.len, data.at, data.len] == [0; 5], missing)?;
            2 * PAGE
        } else {
            check(data.at == 2 * PAGE && data.len != 0, missing)?;
            check(checks.len != 0 && checks.len.is_multiple_of(4), missing)?;
            end(data.at, data.len, size)?
        };
        // The tables follow each other. Before them can be space that an edit left free.
        let all = [media, catalog, manifest, index, checks];
        let mut tail = all.into_iter().filter(|part| part.len != 0).peekable();
        let mut cursor = tail.peek().map_or(0, |part| part.at);
        check(cursor.is_multiple_of(16) && cursor >= align_up(data_end, 16)?, missing)?;
        for part in tail {
            check(part.at == align_up(cursor, 16)?, "a table that is not in its place")?;
            let past = end(part.at, part.len, size)?;
            let padding = load(file, Part { at: cursor, len: part.at - cursor })?;
            check(padding.iter().all(|byte| *byte == 0), "padding that is not zero")?;
            cursor = past;
        }
        check(cursor == size, "bytes after the last table")?;

        let why = "the checksum of its catalog does not match";
        let catalog_bytes = load_checked(file, catalog, h.array(120)?, why)?;
        let records = if media.len == 0 { 0 } else { media_count(file, media)? };
        let catalog = Catalog::parse(&catalog_bytes, records, minor)?;
        Ok(Self {
            data: data.at..data.at + data.len,
            manifest,
            manifest_digest: h.array(152)?,
            blocks,
            index,
            checks,
            index_digest: h.array(184)?,
            catalog,
            media,
        })
    }

    fn tables(&self, file: &File) -> Result<Tables> {
        let why = "the checksum of its table of blocks does not match";
        let len = self.index.len + self.checks.len;
        let mut index = vec![0; usize::try_from(len).map_err(|_| Fault::TooLarge("a table"))?];
        let (rows, checks) = index.split_at_mut(self.index.len as usize);
        file.read_at(self.index.at, rows)?;
        file.read_at(self.checks.at, checks)?;
        check(Sha256::digest(&index).as_slice() == self.index_digest, why)?;
        let why = "the checksum of its manifest does not match";
        let manifest = load_checked(file, self.manifest, self.manifest_digest, why)?;
        Ok(Tables { manifest, index })
    }
}

/// How many media records there are.
fn media_count(file: &File, media: Part) -> Result<u32> {
    let bytes = load(file, Part { at: media.at, len: 32 })?;
    let h = Fields(&bytes);
    let count = h.u32(16)?;
    let good = h.bytes(0, 4)? == b"NXMD"
        && (h.u16(4)?, h.u16(6)?, h.u64(8)?) == (1, 32, media.len)
        && (1..=65535).contains(&count)
        && (h.u16(20)?, h.u16(22)?, h.u32(24)?) == (64, 0, 32)
        && u64::from(h.u32(28)?) == align_up(32 + u64::from(count) * 64, 16)?;
    check(good && u64::from(h.u32(28)?) <= media.len, "a media header that is wrong")?;
    Ok(count)
}

/// Checks the media records and what the catalog uses them for.
fn media_records(file: &File, media: Part, catalog: &Catalog) -> Result<Vec<Media>> {
    let count = catalog.media.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    let table = load(file, Part { at: media.at + 32, len: count as u64 * 64 })?;
    let mut cursor = align_up(32 + table.len() as u64, 16)?;
    let wrong = "a media record that is wrong";
    let mut records = Vec::with_capacity(count);
    for i in 0..count {
        let row = Fields(&table).part(i as u64 * 64, 64)?;
        let (len, size, at) = (row.u64(4)?, row.u64(12)?, row.u64(20)?);
        check(catalog.media.fits(i, row.u16(0)?) && row.u16(2)? == 0 && row.u32(60)? == 0, wrong)?;
        check(len == size && (1..=64 << 20).contains(&len) && at == align_up(cursor, 16)?, wrong)?;
        let past = end(at, len, media.len)?;
        let padding = load(file, Part { at: media.at + cursor, len: at - cursor })?;
        check(padding.iter().all(|byte| *byte == 0), "padding that is not zero")?;
        records.push(Media { part: Part { at: media.at + at, len }, digest: row.array(28)? });
        cursor = past;
    }
    check(cursor == media.len, "bytes after the last media record")?;
    Ok(records)
}

/// The version that is started: the newest of the first game. An update is a complete set of files.
fn choose(catalog: &Catalog) -> Result<u32> {
    let platform = |wanted| catalog.applications.iter().find(|a| a.platform == wanted);
    let application = platform(2).ok_or(Fault::Unsupported(if platform(1).is_some() {
        "it is a game for the first Switch, and nx2emu runs those of the Switch 2 only"
    } else {
        "it has no Switch 2 game"
    }))?;
    let mut programs =
        (application.programs.first..).zip(&catalog.programs[application.programs.range()]);
    let program = programs.find(|(_, program)| program.kind == 0).map(|(index, _)| index);
    (0..)
        .zip(&catalog.snapshots)
        .filter(|(_, s)| Some(s.program) == program && s.kind != Snapshot::ADD_ON)
        .max_by_key(|(_, s)| (s.version, s.kind))
        .map(|(index, _)| index)
        .ok_or(Fault::Unsupported("it has no game to start, only add-ons or other files"))
}

/// The name that the console gives an icon, from the language in the catalog.
pub(crate) fn icon_name(language: &str) -> String {
    let name = match language {
        "en-us" => "AmericanEnglish",
        "en-gb" => "BritishEnglish",
        "ja" => "Japanese",
        "fr" => "French",
        "de" => "German",
        "es-419" => "LatinAmericanSpanish",
        "es" => "Spanish",
        "it" => "Italian",
        "nl" => "Dutch",
        "fr-ca" => "CanadianFrench",
        "pt" => "Portuguese",
        "ru" => "Russian",
        "ko" => "Korean",
        "zh-hant" => "TraditionalChinese",
        "zh-hans" => "SimplifiedChinese",
        "pt-br" => "BrazilianPortuguese",
        other => other,
    };
    format!("icon_{name}.dat")
}

impl Archive {
    /// Checks a container's tables. The blocks are checked when they are read.
    pub fn open(file: File) -> Result<Self> {
        let physical = file.size();
        check(physical >= 2 * PAGE && i64::try_from(physical).is_ok(), "it ends too early")?;
        // A header that cannot be read or is not whole does not count.
        let mut headers: Vec<(u64, Vec<u8>)> = Vec::new();
        for at in [0, PAGE] {
            let Ok(page) = load(&file, Part { at, len: PAGE }) else { continue };
            let h = Fields(&page);
            let whole = page.starts_with(MAGIC)
                && crc32c::crc32c(h.bytes(0, 252)?) == h.u32(252)?
                && page[256..].iter().all(|byte| *byte == 0);
            if whole {
                headers.push((h.u64(216)?, page));
            }
        }
        // The newest first.
        headers.sort_by_key(|(generation, _)| std::cmp::Reverse(*generation));
        let (newest, older) =
            headers.split_first().ok_or(Fault::Damaged("neither of its headers is whole"))?;
        if let Some(older) = older.first() {
            check(newest.0 != older.0 || newest.1 == older.1, "its two headers disagree")?;
        }
        let read = |page: &[u8]| {
            let header = Header::read(&file, page, physical)?;
            let tables = header.tables(&file)?;
            Ok((header, tables))
        };
        let (header, tables) = match (read(&newest.1), older.first()) {
            (Err(Fault::Damaged(why)), Some(older)) => {
                read(&older.1).map_err(|_| Fault::Damaged(why))?
            }
            (read, _) => read?,
        };

        let blocks = Blocks::new(file.clone(), tables.index, header.blocks as u32, header.data)?;
        let manifest = Manifest::parse(&tables.manifest, &blocks)?;
        let media = media_records(&file, header.media, &header.catalog)?;
        let chosen = choose(&header.catalog).ok();
        let nodes = manifest.versions(&header.catalog, chosen)?;
        let content = Arc::new(Content { blocks, files: manifest.files });
        Ok(Self { file, catalog: header.catalog, media, content, nodes })
    }

    /// Reads every byte and checks it, those that no file uses too.
    pub fn verify(&self) -> Result<()> {
        for media in 0..self.media.len() {
            self.media(media as u32)?;
        }
        let blocks = &self.content.blocks;
        let mut used = vec![false; blocks.count() as usize];
        let mut bytes = Vec::new();
        let read = |block: u32, bytes: &mut Vec<u8>| {
            bytes.resize(blocks.get(block)?.size as usize, 0);
            blocks.read(block, 0, bytes)
        };
        for file in &self.content.files.records {
            let mut hash = Sha256::new();
            for block in &self.content.files.blocks[file.first as usize..][..file.count as usize] {
                read(*block, &mut bytes)?;
                hash.update(&bytes);
                used[*block as usize] = true;
            }
            check(
                hash.finalize().as_slice() == file.digest,
                "the checksum of a file does not match",
            )?;
        }
        for block in (0u32..).zip(used).filter_map(|(block, used)| (!used).then_some(block)) {
            read(block, &mut bytes)?;
        }
        Ok(())
    }

    fn media(&self, index: u32) -> Result<Vec<u8>> {
        let media = self.media.get(index as usize).ok_or(Fault::Damaged("no such media record"))?;
        let why = "the checksum of its control data or of an icon does not match";
        load_checked(&self.file, media.part, media.digest, why)
    }

    /// The game with the newest version that the container holds.
    pub fn title(self) -> Result<Title> {
        let (control, snapshot) = {
            let snapshot = &self.catalog.snapshots[choose(&self.catalog)? as usize];
            (self.control(snapshot)?, snapshot)
        };
        let program = &self.catalog.programs[snapshot.program as usize];
        let mut folders = [BTreeMap::new(), BTreeMap::new()];
        let (mut exefs, mut packages) = (false, false);
        for node in self.nodes {
            exefs |= node.path == "exefs" && node.file.is_none();
            packages |= node.path.ends_with(".nca");
            let Some(index) = node.file else { continue };
            let Some((folder, path)) = node.path.split_once('/') else { continue };
            let folder = match folder {
                "exefs" => &mut folders[0],
                "romfs" => &mut folders[1],
                _ => continue,
            };
            let content = self.content.clone();
            folder.insert(path.to_owned(), Arc::new(NxFile { content, index }) as File);
        }
        if !exefs || snapshot.add_on_id || snapshot.content_id != [0; 16] {
            let why = if packages {
                "it holds package files (.nca), and only files with plain folders are supported"
            } else {
                "it has no program (no exefs folder)"
            };
            return Err(Fault::Unsupported(why));
        }
        let [exefs, romfs] = folders.map(FileTree);
        let missing = || Fault::Damaged("its program has no main or no main.npdm");
        // Whether the parts of the file are of the same game and version.
        let npdm = exefs.get("main.npdm").ok_or_else(missing)?;
        if npdm.size() > MAX_NPDM {
            return Err(Fault::TooLarge("its main.npdm"));
        }
        let npdm = Npdm::parse(&exefs.read("main.npdm")?)?;
        check(program.id == npdm.program_id, "its main.npdm is of another program")?;
        let build = nso::Header::read(&**exefs.get("main").ok_or_else(missing)?)?.build_id;
        check(snapshot.build_id.is_none_or(|id| id == build), "its main is of another version")?;
        let application = &self.catalog.applications[snapshot.application as usize];
        let or_empty = |text: &Option<String>| text.clone().unwrap_or_default();
        Ok(Title {
            program_id: program.id,
            version: snapshot.version,
            name: or_empty(&application.title),
            publisher: or_empty(&application.publisher),
            display_version: or_empty(&snapshot.display_version),
            exefs,
            romfs,
            program_romfs: BTreeMap::new(),
            control,
        })
    }

    fn control(&self, snapshot: &Snapshot) -> Result<FileTree> {
        let application = &self.catalog.applications[snapshot.application as usize];
        let nacp = if snapshot.nacp == NONE { application.nacp } else { snapshot.nacp };
        let mut wanted = vec![("control.nacp".to_owned(), nacp)];
        wanted.extend(application.localized.iter().map(|l| (icon_name(&l.language), l.icon)));
        wanted.push(("icon.dat".to_owned(), application.icon));
        let mut size = 0;
        let mut files = BTreeMap::new();
        for (name, index) in wanted.into_iter().filter(|(_, index)| *index != NONE) {
            let bytes = self.media(index)?;
            size += bytes.len() as u64;
            if size > MAX_CONTROL {
                return Err(Fault::TooLarge("its icons"));
            }
            files.insert(name, Arc::new(bytes) as File);
        }
        Ok(FileTree(files))
    }
}

/// A file in the container.
struct NxFile {
    content: Arc<Content>,
    index: u32,
}

impl Source for NxFile {
    fn size(&self) -> u64 {
        self.content.files.records[self.index as usize].size
    }

    fn read_at(&self, mut offset: u64, mut out: &mut [u8]) -> io::Result<()> {
        let Files { records, blocks } = &self.content.files;
        let file = &records[self.index as usize];
        if offset.checked_add(out.len() as u64).is_none_or(|past| past > file.size) {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let blocks = &blocks[file.first as usize..][..file.count as usize];
        let chunk = 1u64 << file.chunk_log2;
        while !out.is_empty() {
            let within = offset % chunk;
            let (here, rest) = out.split_at_mut(out.len().min((chunk - within) as usize));
            let block = blocks[(offset / chunk) as usize];
            self.content.blocks.read(block, within, here).map_err(|why| match why {
                Fault::Io(why) => why,
                why => io::Error::new(io::ErrorKind::InvalidData, why.to_string()),
            })?;
            offset += here.len() as u64;
            out = rest;
        }
        Ok(())
    }
}
