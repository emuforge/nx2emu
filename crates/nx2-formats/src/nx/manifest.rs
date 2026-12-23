//! The manifest: folders, files, and the blocks that each file is made of.

use sha2::{Digest, Sha256};

use super::blocks::Blocks;
use super::catalog::{Catalog, NONE, Snapshot, text};
use crate::bytes::{Fault, Fields, Result, check};

const MAX_FOLDERS: u32 = 250_000;
const MAX_FILES: u32 = 500_000;
const MAX_ENTRIES: u32 = 1_000_000;
const MAX_BLOCK_USES: u32 = 4_000_000;
/// Folders within folders.
const MAX_DEPTH: usize = 256;
/// Files and folders of one version, and the bytes of their paths.
const MAX_NODES: u64 = 1_000_000;
const MAX_PATHS: u64 = 64 << 20;
/// The same for all versions together.
const MAX_ALL_NODES: u64 = 16_000_000;
const MAX_ALL_PATHS: u64 = 512 << 20;

/// A file: `count` blocks of `1 << chunk_log2` bytes, of which the last may be shorter.
pub(super) struct FileRecord {
    pub size: u64,
    pub first: u32,
    pub count: u32,
    pub chunk_log2: u8,
    pub digest: [u8; 32],
}

/// The files of a container, and the numbers of their blocks.
pub(super) struct Files {
    pub records: Vec<FileRecord>,
    pub blocks: Vec<u32>,
}

#[derive(Clone, Copy)]
struct Entry<'a> {
    name: &'a str,
    target: u32,
    folder: bool,
}

pub(super) struct Manifest<'a> {
    /// Each folder's first entry, and how many it has.
    folders: Vec<(u32, u32)>,
    entries: Vec<Entry<'a>>,
    pub files: Files,
}

/// A file or a folder of a version.
pub(super) struct Node {
    pub path: String,
    /// Nothing for a folder.
    pub file: Option<u32>,
}

/// What one version, and all of them together, have used of the limits.
#[derive(Default)]
struct Budget {
    nodes: u64,
    paths: u64,
}

impl Budget {
    fn spend(&mut self, path: usize, nodes: u64, paths: u64) -> Result<()> {
        self.nodes += 1;
        self.paths += path as u64;
        if self.nodes > nodes || self.paths > paths {
            return Err(Fault::TooLarge("its versions have too many files"));
        }
        Ok(())
    }
}

impl<'a> Manifest<'a> {
    pub fn parse(bytes: &'a [u8], blocks: &Blocks) -> Result<Self> {
        let all = Fields(bytes);
        let header = "a manifest header that is wrong";
        check(all.bytes(0, 4)? == b"NXMF" && all.u16(4)? == 1 && all.u16(6)? == 96, header)?;
        check(all.u64(8)? == bytes.len() as u64, header)?;
        all.zero(80, 16, header)?;
        let counts = [all.u32(16)?, all.u32(20)?, all.u32(24)?, all.u32(28)?];
        let limits = [MAX_FOLDERS, MAX_FILES, MAX_ENTRIES, MAX_BLOCK_USES];
        if counts.iter().zip(limits).any(|(count, limit)| *count > limit) {
            return Err(Fault::TooLarge("its manifest has too many rows"));
        }
        check(counts[0] != 0, "no folder at all")?;
        let mut cursor = 96;
        let mut tables = [Fields(&[]); 4];
        for (i, (width, alignment)) in
            [(16u64, 8), (64, 8), (24, 8), (4, 4)].into_iter().enumerate()
        {
            let at = all.u64(32 + i as u64 * 8)?;
            if counts[i] == 0 {
                check(at == 0, "an empty table with a place")?;
                continue;
            }
            cursor = all.padding(cursor, alignment)?;
            check(at == cursor, "a manifest table that is not in its place")?;
            let len = u64::from(counts[i]) * width;
            tables[i] = all.part(at, len)?;
            cursor += len;
        }
        cursor = all.padding(cursor, 8)?;
        let (names_at, names_len) = (all.u64(64)?, all.u64(72)?);
        check(names_at == cursor, "names that are not in their place")?;
        check(bytes.len() as u64 - cursor == names_len, "bytes after the names")?;
        let names = |at: u64, len: u32| -> Result<&'a str> {
            check(at >= names_at && (1..=4096).contains(&len), "a name out of its place")?;
            let name = text(all.bytes(at, len.into())?)?;
            let good = !name.contains(['/', '\\']) && name != "." && name != "..";
            check(good, "a name that is no file's")?;
            Ok(name)
        };

        let mut entries = Vec::with_capacity(counts[2] as usize);
        for i in 0..u64::from(counts[2]) {
            let row = tables[2].part(i * 24, 24)?;
            let (target, kind) = (row.u32(12)?, row.u8(16)?);
            row.zero(17, 7, "an entry that is wrong")?;
            let folder = kind == 1;
            check(folder || kind == 2, "an entry that is wrong")?;
            check(target < counts[usize::from(!folder)], "an entry for nothing")?;
            entries.push(Entry { name: names(row.u64(0)?, row.u32(8)?)?, target, folder });
        }
        let mut folders = Vec::with_capacity(counts[0] as usize);
        let mut next = 0;
        for i in 0..u64::from(counts[0]) {
            let row = tables[0].part(i * 16, 16)?;
            let (first, count) = (row.u32(0)?, row.u32(4)?);
            row.zero(8, 8, "a folder that is wrong")?;
            check(first == next && count <= counts[2] - next, "a folder that is wrong")?;
            next += count;
            let inside = &entries[first as usize..next as usize];
            let sorted = inside.windows(2).all(|two| two[0].name < two[1].name);
            check(sorted, "a folder that is not in order")?;
            folders.push((first, count));
        }
        check(next == counts[2], "entries in no folder")?;
        let files = Files::parse(tables[1], tables[3], [counts[1], counts[3]], blocks)?;
        Ok(Self { folders, entries, files })
    }

    fn folder(&self, index: u32) -> Result<&[Entry<'a>]> {
        let (first, count) =
            self.folders.get(index as usize).ok_or(Fault::Damaged("a folder that is not there"))?;
        Ok(&self.entries[*first as usize..][..*count as usize])
    }

    /// Checks each version's files against the number that stands for all of them, and gives those of `wanted`.
    pub fn versions(&self, catalog: &Catalog, wanted: Option<u32>) -> Result<Vec<Node>> {
        let mut all = Budget::default();
        self.resources(catalog, &mut all)?;
        let mut kept = Vec::new();
        // The last version, counted from 1, that had each folder and file.
        let mut seen = (vec![0u32; self.folders.len()], vec![0u32; self.files.records.len()]);
        for (i, snapshot) in (0u32..).zip(&catalog.snapshots) {
            let nodes = self.walk(snapshot, i + 1, &mut seen, &mut all)?;
            let number = self.number(catalog, snapshot, &nodes);
            check(number == snapshot.identity, "a version whose files are not its own")?;
            if wanted == Some(i) {
                kept = nodes;
            }
        }
        Ok(kept)
    }

    /// The number that each version should have.
    #[cfg(test)]
    pub fn numbers(&self, catalog: &Catalog) -> Result<Vec<[u8; 32]>> {
        let mut seen = (vec![0; self.folders.len()], vec![0; self.files.records.len()]);
        let mut all = Budget::default();
        let number = |(i, snapshot): (u32, &Snapshot)| {
            let nodes = self.walk(snapshot, i + 1, &mut seen, &mut all)?;
            Ok(self.number(catalog, snapshot, &nodes))
        };
        (0..).zip(&catalog.snapshots).map(number).collect()
    }

    /// Every file and folder of a version, in the order of their paths.
    fn walk(
        &self,
        snapshot: &Snapshot,
        generation: u32,
        seen: &mut (Vec<u32>, Vec<u32>),
        all: &mut Budget,
    ) -> Result<Vec<Node>> {
        let mut own = Budget::default();
        let mut size = 0u64;
        let mut nodes = vec![Node { path: String::new(), file: None }];
        own.spend(0, MAX_NODES, MAX_PATHS)?;
        all.spend(0, MAX_ALL_NODES, MAX_ALL_PATHS)?;
        let root = self.folder(snapshot.root)?;
        seen.0[snapshot.root as usize] = generation;
        // Folders that are open: what is left of each, and the length of its path.
        let mut open = vec![(root.iter(), 0)];
        let mut path = String::new();
        while let Some((entries, len)) = open.last_mut() {
            let Some(entry) = entries.next() else {
                open.pop();
                continue;
            };
            path.truncate(*len);
            if !path.is_empty() {
                path.push('/');
            }
            path.push_str(entry.name);
            own.spend(path.len(), MAX_NODES, MAX_PATHS)?;
            all.spend(path.len(), MAX_ALL_NODES, MAX_ALL_PATHS)?;
            nodes.push(Node { path: path.clone(), file: (!entry.folder).then_some(entry.target) });
            let last = if entry.folder { &mut seen.0 } else { &mut seen.1 };
            let last = &mut last[entry.target as usize];
            check(*last != generation, "a file or a folder that is in two places")?;
            *last = generation;
            if entry.folder {
                if open.len() > MAX_DEPTH {
                    return Err(Fault::TooLarge("its folders are too deep"));
                }
                open.push((self.folder(entry.target)?.iter(), path.len()));
            } else {
                let more = self.files.records[entry.target as usize].size;
                size = size.checked_add(more).ok_or(Fault::Damaged("a size past any file"))?;
            }
        }
        check(size == snapshot.logical_size, "a version with another size than its files")?;
        nodes.sort_unstable_by(|a, b| a.path.cmp(&b.path));
        Ok(nodes)
    }

    /// The number that stands for a version: a SHA-256 of its paths, sizes and digests.
    fn number(&self, catalog: &Catalog, snapshot: &Snapshot, nodes: &[Node]) -> [u8; 32] {
        let application = &catalog.applications[snapshot.application as usize];
        let program = match snapshot.program {
            NONE => u64::MAX,
            index => catalog.programs[index as usize].id,
        };
        let mut hash = Sha256::new();
        hash.update(b"NX-SNAPSHOT-ID\0");
        hash.update(3u16.to_le_bytes());
        hash.update([application.platform]);
        hash.update(application.id.to_le_bytes());
        hash.update(program.to_le_bytes());
        hash.update([snapshot.kind]);
        hash.update(snapshot.version.to_le_bytes());
        hash.update(snapshot.content_id);
        hash.update((nodes.len() as u32).to_le_bytes());
        for node in nodes {
            hash.update([1 + u8::from(node.file.is_some())]);
            hash.update((node.path.len() as u32).to_le_bytes());
            hash.update(&node.path);
            if let Some(file) = node.file {
                let file = &self.files.records[file as usize];
                hash.update(file.size.to_le_bytes());
                hash.update(file.digest);
            }
        }
        hash.finalize().into()
    }

    /// Checks the folders that hold kept files: flat, and part of no version.
    fn resources(&self, catalog: &Catalog, all: &mut Budget) -> Result<()> {
        let wrong = "kept files that are wrong";
        let mut roots = std::collections::BTreeSet::new();
        for resource in &catalog.resources {
            check(roots.insert(resource.root), wrong)?;
            let inside = self.folder(resource.root)?;
            check(!inside.is_empty() && inside.iter().all(|entry| !entry.folder), wrong)?;
            let update = inside.len() == 1 && inside[0].name == "partition.hfs0";
            check(resource.kind != 1 || update, wrong)?;
            let mut files: Vec<_> = inside.iter().map(|entry| entry.target).collect();
            files.sort_unstable();
            check(files.windows(2).all(|two| two[0] != two[1]), wrong)?;
            for entry in inside {
                all.spend(entry.name.len(), MAX_ALL_NODES, MAX_ALL_PATHS)?;
            }
        }
        if roots.is_empty() {
            return Ok(());
        }
        check(catalog.snapshots.iter().all(|snapshot| !roots.contains(&snapshot.root)), wrong)?;
        let inner = self.entries.iter().any(|entry| entry.folder && roots.contains(&entry.target));
        check(!inner, wrong)
    }
}

impl Files {
    fn parse(
        table: Fields<'_>,
        uses: Fields<'_>,
        counts: [u32; 2],
        blocks: &Blocks,
    ) -> Result<Self> {
        let wrong = "a file that is wrong";
        let mut used = Vec::with_capacity(counts[1] as usize);
        for i in 0..u64::from(counts[1]) {
            let block = uses.u32(i * 4)?;
            check(block < blocks.count(), "a block that is not there")?;
            used.push(block);
        }
        let mut records = Vec::with_capacity(counts[0] as usize);
        let mut next = 0;
        for i in 0..u64::from(counts[0]) {
            let row = table.part(i * 64, 64)?;
            let (size, first, count, chunk_log2) =
                (row.u64(0)?, row.u32(8)?, row.u32(12)?, row.u8(16)?);
            check(size <= i64::MAX as u64 && (16..=20).contains(&chunk_log2), wrong)?;
            row.zero(17, 3, wrong)?;
            row.zero(52, 12, wrong)?;
            let chunk = 1u64 << chunk_log2;
            check(u64::from(count) == size.div_ceil(chunk), wrong)?;
            check(first == next && count <= counts[1] - next, wrong)?;
            next += count;
            let mut left = size;
            for block in &used[first as usize..next as usize] {
                let here = left.min(chunk);
                check(u64::from(blocks.get(*block)?.size) == here, "a block of the wrong size")?;
                left -= here;
            }
            records.push(FileRecord { size, first, count, chunk_log2, digest: row.array(20)? });
        }
        check(next == counts[1], "blocks of no file")?;
        Ok(Self { records, blocks: used })
    }
}
