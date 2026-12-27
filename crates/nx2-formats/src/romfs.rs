//! A game's data as the one image that games read, made from its files.
//!
//! The layout is the one of `fsmitm_romfsbuild.cpp` in the upstream reference, which comes from Atmosphère: a header, the files' bytes from
//! 0x200 on, and behind them two hash tables and two tables of entries, for folders and for files.

use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;

use crate::{File, FileTree, Source};

const HEADER: u64 = 0x50;
/// Where the files' bytes begin.
const DATA: u64 = 0x200;
/// No entry.
const NONE: u32 = u32::MAX;

struct Image {
    header: Vec<u8>,
    /// Where each file is, in the order of their places. Empty files are not here.
    files: Vec<(u64, File)>,
    /// The tables, and where they are.
    tables: Vec<u8>,
    tables_at: u64,
}

impl Source for Image {
    fn size(&self) -> u64 {
        self.tables_at + self.tables.len() as u64
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        let end = offset.checked_add(out.len() as u64).filter(|&end| end <= self.size());
        let end = end.ok_or(io::ErrorKind::UnexpectedEof)?;
        // What is between two parts is zero.
        out.fill(0);
        let mut part = |start: u64, size: u64, read: &dyn Fn(u64, &mut [u8]) -> io::Result<()>| {
            let (from, to) = (start.max(offset), (start + size).min(end));
            if from >= to {
                return Ok(());
            }
            read(from - start, &mut out[(from - offset) as usize..(to - offset) as usize])
        };
        part(0, self.header.len() as u64, &|at, out| self.header.read_at(at, out))?;
        let first = self.files.partition_point(|(start, file)| start + file.size() <= offset);
        for (start, file) in self.files[first..].iter().take_while(|(start, _)| *start < end) {
            part(*start, file.size(), &|at, out| file.read_at(at, out))?;
        }
        part(self.tables_at, self.tables.len() as u64, &|at, out| self.tables.read_at(at, out))
    }
}

#[derive(Default)]
struct Folder {
    entry: u32,
    parent: u32,
    folders: Vec<String>,
    files: Vec<String>,
}

/// The folder and the name of a path.
fn split(path: &str) -> (&str, &str) {
    path.rsplit_once('/').unwrap_or(("", path))
}

/// How many places a hash table has for so many entries.
fn places(entries: usize) -> usize {
    match entries {
        0..3 => 3,
        3..19 => entries | 1,
        _ => (entries..)
            .find(|count| [2, 3, 5, 7, 11, 13, 17].iter().all(|prime| count % prime != 0))
            .expect("there is always a next one"),
    }
}

/// Entries of one kind, with their hash table.
struct Entries {
    hashes: Vec<u32>,
    bytes: Vec<u8>,
}

impl Entries {
    fn new(count: usize) -> Self {
        Self { hashes: vec![NONE; places(count)], bytes: Vec::new() }
    }

    /// Adds an entry: its own fields between its parent and its hash chain, and its name.
    fn add(&mut self, parent: u32, fields: &[u8], name: &str) {
        let hash = name
            .bytes()
            .fold(parent ^ 123_456_789, |hash, byte| hash.rotate_right(5) ^ u32::from(byte));
        let place = hash as usize % self.hashes.len();
        let next = std::mem::replace(&mut self.hashes[place], self.bytes.len() as u32);
        self.bytes.extend(parent.to_le_bytes());
        self.bytes.extend(fields);
        self.bytes.extend(next.to_le_bytes());
        self.bytes.extend((name.len() as u32).to_le_bytes());
        self.bytes.extend(name.bytes());
        self.bytes.resize(self.bytes.len().next_multiple_of(4), 0);
    }
}

const fn entry_size(fields: u32, name: &str) -> u32 {
    fields + (name.len() as u32).next_multiple_of(4)
}

/// The image of a game's data. It holds the tables, and reads the files when they are asked for.
#[must_use]
pub fn romfs_image(tree: &FileTree) -> File {
    // The folders by their paths, which begin with `/`, so that they are in the order (upstream reference)'s. The root is "".
    let mut folders = BTreeMap::from([(String::new(), Folder::default())]);
    for path in tree.0.keys() {
        let path = format!("/{path}");
        let (mut folder, _) = split(&path);
        folders.entry(folder.to_owned()).or_default().files.push(path.clone());
        while !folder.is_empty() {
            let (parent, _) = split(folder);
            let above = folders.entry(parent.to_owned()).or_default();
            if above.folders.iter().any(|other| other == folder) {
                break;
            }
            above.folders.push(folder.to_owned());
            folder = parent;
        }
    }
    let mut at = 0;
    for (path, folder) in &mut folders {
        folder.entry = at;
        at += entry_size(0x18, split(path).1);
    }
    let numbers: BTreeMap<String, u32> =
        folders.iter().map(|(path, folder)| (path.clone(), folder.entry)).collect();
    for (path, folder) in &mut folders {
        folder.parent = numbers[split(path).0];
        folder.folders.sort_unstable();
    }
    let mut at = 0;
    let mut file_numbers = BTreeMap::new();
    for path in tree.0.keys() {
        file_numbers.insert(format!("/{path}"), at);
        at += entry_size(0x20, split(path).1);
    }
    // The next one in the same folder.
    let mut next_folder = BTreeMap::new();
    let mut next_file = BTreeMap::new();
    for folder in folders.values() {
        for pair in folder.folders.windows(2) {
            next_folder.insert(pair[0].as_str(), numbers[&pair[1]]);
        }
        for pair in folder.files.windows(2) {
            next_file.insert(pair[0].as_str(), file_numbers[&pair[1]]);
        }
    }

    let mut folder_entries = Entries::new(folders.len());
    for (path, folder) in &folders {
        let sibling = next_folder.get(path.as_str()).copied().unwrap_or(NONE);
        let child = folder.folders.first().map_or(NONE, |path| numbers[path]);
        let file = folder.files.first().map_or(NONE, |path| file_numbers[path]);
        let fields = [sibling, child, file].map(u32::to_le_bytes);
        folder_entries.add(folder.parent, fields.as_flattened(), split(path).1);
    }
    let mut file_entries = Entries::new(tree.0.len());
    let mut files = Vec::new();
    let mut end = 0u64;
    for (path, file) in &tree.0 {
        let path = format!("/{path}");
        let (folder, name) = split(&path);
        let start = end.next_multiple_of(16);
        let sibling = next_file.get(path.as_str()).copied().unwrap_or(NONE);
        let mut fields = sibling.to_le_bytes().to_vec();
        fields.extend(start.to_le_bytes());
        fields.extend(file.size().to_le_bytes());
        file_entries.add(numbers[folder], &fields, name);
        if file.size() > 0 {
            files.push((DATA + start, file.clone()));
        }
        end = start + file.size();
    }

    let tables_at = (DATA + end).next_multiple_of(4);
    let mut header = HEADER.to_le_bytes().to_vec();
    let mut tables = Vec::new();
    for entries in [folder_entries, file_entries] {
        let hashes = entries.hashes.iter().flat_map(|hash| hash.to_le_bytes()).collect();
        for table in [hashes, entries.bytes] {
            header.extend((tables_at + tables.len() as u64).to_le_bytes());
            header.extend((table.len() as u64).to_le_bytes());
            tables.extend(table);
        }
    }
    header.extend(DATA.to_le_bytes());
    Arc::new(Image { header, files, tables, tables_at })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(image: &File, at: u64) -> u64 {
        let mut bytes = [0; 8];
        image.read_at(at, &mut bytes).unwrap();
        u64::from_le_bytes(bytes)
    }
    fn half(image: &File, at: u64) -> u32 {
        word(image, at) as u32
    }

    /// Finds a file as a game does: by the hash of each part of its path.
    fn find(image: &File, path: &str) -> Option<Vec<u8>> {
        let table = |n: u64| (word(image, 8 + n * 16), word(image, 16 + n * 16));
        let search = |hashes: (u64, u64), entries: u64, parent: u32, name: &str, size: u64| {
            let mut hash = parent ^ 123_456_789;
            for byte in name.bytes() {
                hash = hash.rotate_right(5) ^ u32::from(byte);
            }
            let mut entry = half(image, hashes.0 + u64::from(hash) % (hashes.1 / 4) * 4);
            while entry != NONE {
                let at = entries + u64::from(entry);
                let mut its = vec![0; half(image, at + size - 4) as usize];
                image.read_at(at + size, &mut its).unwrap();
                if half(image, at) == parent && its == name.as_bytes() {
                    return Some(entry);
                }
                entry = half(image, at + size - 8);
            }
            None
        };
        let (folders, name) = split(path);
        let mut parent = 0;
        for folder in folders.split('/').filter(|name| !name.is_empty()) {
            parent = search(table(0), table(1).0, parent, folder, 0x18)?;
        }
        let entry = table(3).0 + u64::from(search(table(2), table(3).0, parent, name, 0x20)?);
        let mut bytes = vec![0; word(image, entry + 16) as usize];
        image.read_at(word(image, 0x48) + word(image, entry + 8), &mut bytes).unwrap();
        Some(bytes)
    }

    #[test]
    fn every_file_is_found_by_its_path() {
        let mut tree = FileTree::default();
        for n in 0..200usize {
            let path = ["a-b", "a", "a/b", "é", "x/y/z"][n % 5];
            tree.0.insert(format!("{path}/file{n}"), Arc::new(vec![n as u8; n * 7 % 50]));
        }
        tree.0.insert("top".into(), Arc::new(b"top".to_vec()));
        let image = romfs_image(&tree);
        for (path, file) in &tree.0 {
            assert_eq!(find(&image, path).unwrap().len() as u64, file.size());
            assert_eq!(find(&image, path).unwrap(), tree.read(path).unwrap(), "{path}");
        }
        assert_eq!(find(&image, "a/top"), None);
        // Read at once and in small parts, it is the same.
        let mut whole = vec![0; image.size() as usize];
        image.read_at(0, &mut whole).unwrap();
        for (n, part) in whole.chunks(13).enumerate() {
            let mut out = vec![1; part.len()];
            image.read_at(n as u64 * 13, &mut out).unwrap();
            assert_eq!(out, part);
        }
        assert!(image.read_at(image.size() - 1, &mut [0; 2]).is_err());
    }

    #[test]
    fn folders_and_files_are_listed_in_order() {
        let mut tree = FileTree::default();
        for path in ["b/2", "b/1", "a/3", "0"] {
            tree.0.insert(path.into(), Arc::new(Vec::new()));
        }
        let image = romfs_image(&tree);
        let (folders, files) = (word(&image, 0x18), word(&image, 0x38));
        // The root, then "a" and "b" behind it, each with one byte of name.
        let entry = |at: u64| [4, 8, 12].map(|field| half(&image, folders + at + field));
        assert_eq!(entry(0), [NONE, 0x18, 0]);
        assert_eq!(entry(0x18), [0x34, NONE, 0x24]);
        assert_eq!(entry(0x34), [NONE, NONE, 0x48]);
        let next = |at: u64| half(&image, files + at + 4);
        assert_eq!([0, 0x24, 0x48, 0x6c].map(next), [NONE, NONE, 0x6c, NONE]);
    }
}
