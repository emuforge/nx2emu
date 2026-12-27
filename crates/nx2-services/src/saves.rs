//! Files that a game sees by paths: its saves, its temporary storage, and its own files.
//!
//! A path from the game never becomes a path of the host. An open save is a tree in memory, and on the disk its files have
//! numbers for names. For each program there is a folder, and in it one for each save (`account-…`, `device`, `cache-…`):
//!
//! - `index` lists its folders and files with their paths, their sizes and the numbers of their data.
//! - `b1`, `b2` and so on have the data. None is ever changed after the index names it.
//!
//! A commit writes the data that changed under new numbers, then a new index beside the old one, and puts it in its place in
//! one step. Until then the old save is whole, and after it the new one is.
//!
//! A commit of several saves writes all the new indexes first, and then a list of the saves as `joint` in the program's
//! folder, in one step. From then on the new saves hold: whoever finds the list puts the indexes in their places that are not
//! there yet, before anything else is done with a save, and takes the list away.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use nx2_formats::{File, FileTree};
use nx2_types::ResultCode;

/// Codes of the file service, as in the upstream reference.
pub(crate) mod codes {
    use nx2_types::ResultCode;

    pub const NOT_FOUND: ResultCode = ResultCode::new(2, 1);
    pub const EXISTS: ResultCode = ResultCode::new(2, 2);
    pub const LOCKED: ResultCode = ResultCode::new(2, 7);
    pub const NOT_EMPTY: ResultCode = ResultCode::new(2, 8);
    pub const NO_SPACE: ResultCode = ResultCode::new(2, 30);
    pub const TARGET_NOT_FOUND: ResultCode = ResultCode::new(2, 1002);
    pub const NO_SD_CARD: ResultCode = ResultCode::new(2, 2001);
    pub const OUT_OF_RANGE: ResultCode = ResultCode::new(2, 3005);
    pub const BAD_ARGUMENT: ResultCode = ResultCode::new(2, 6001);
    pub const BAD_PATH: ResultCode = ResultCode::new(2, 6002);
    pub const LONG_PATH: ResultCode = ResultCode::new(2, 6003);
    pub const BAD_CHARACTER: ResultCode = ResultCode::new(2, 6004);
    pub const BAD_FORMAT: ResultCode = ResultCode::new(2, 6005);
    pub const ABOVE_ROOT: ResultCode = ResultCode::new(2, 6006);
    pub const BAD_OFFSET: ResultCode = ResultCode::new(2, 6061);
    pub const BAD_SIZE: ResultCode = ResultCode::new(2, 6062);
    pub const BAD_MODE: ResultCode = ResultCode::new(2, 6072);
    pub const NO_APPEND: ResultCode = ResultCode::new(2, 6201);
    pub const NO_READING: ResultCode = ResultCode::new(2, 6202);
    pub const NO_WRITING: ResultCode = ResultCode::new(2, 6203);
}

/// Bytes in one save, whatever a game asks for: an open save is in the host's memory.
const MOST: u64 = 1 << 30;
/// Bytes in a path.
pub(crate) const LONGEST_PATH: usize = 0x300;

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Turns a game's path into names with `/` between them, without `.` and `..`. The root is empty.
pub(crate) fn normalize(path: &[u8]) -> Result<String, ResultCode> {
    if path.len() > LONGEST_PATH {
        return Err(codes::LONG_PATH);
    }
    let path = std::str::from_utf8(path).map_err(|_| codes::BAD_CHARACTER)?;
    let path = path.strip_prefix('/').ok_or(codes::BAD_FORMAT)?;
    if path.contains(|c: char| c.is_control() || r#"\:*?"<>|"#.contains(c)) {
        return Err(codes::BAD_CHARACTER);
    }
    let mut names = Vec::new();
    for name in path.split('/') {
        match name {
            "" | "." => {}
            ".." => {
                names.pop().ok_or(codes::ABOVE_ROOT)?;
            }
            name => names.push(name),
        }
    }
    Ok(names.join("/"))
}

enum Content {
    /// Data that somebody else has: a game's own file.
    Outside(File),
    /// Data on the disk that nobody read yet.
    Stored(PathBuf, u64),
    Memory(Vec<u8>),
}

struct Data {
    content: Content,
    /// The number under which the disk has exactly this.
    number: Option<u64>,
}

/// A file of a tree.
pub(crate) struct Entry(Mutex<Data>);

impl Entry {
    fn new(content: Content, number: Option<u64>) -> Arc<Self> {
        Arc::new(Self(Mutex::new(Data { content, number })))
    }

    pub fn size(&self) -> u64 {
        match &lock(&self.0).content {
            Content::Outside(file) => file.size(),
            Content::Stored(_, size) => *size,
            Content::Memory(data) => data.len() as u64,
        }
    }

    pub fn read(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        let mut data = lock(&self.0);
        data.load()?;
        match &data.content {
            Content::Outside(file) => file.read_at(offset, out),
            Content::Memory(bytes) => nx2_formats::Source::read_at(bytes, offset, out),
            Content::Stored(..) => unreachable!("load() read it"),
        }
    }

    /// Writes inside of its size.
    pub fn write(&self, offset: u64, from: &[u8]) -> io::Result<()> {
        self.change(|bytes| {
            let start = usize::try_from(offset).ok()?;
            bytes.get_mut(start..start.checked_add(from.len())?)?.copy_from_slice(from);
            Some(())
        })
    }

    pub fn resize(&self, size: u64) -> io::Result<()> {
        self.change(|bytes| {
            let size = usize::try_from(size).ok()?;
            bytes.try_reserve(size.saturating_sub(bytes.len())).ok()?;
            bytes.resize(size, 0);
            Some(())
        })
    }

    fn change(&self, change: impl FnOnce(&mut Vec<u8>) -> Option<()>) -> io::Result<()> {
        let mut data = lock(&self.0);
        data.load()?;
        let Content::Memory(bytes) = &mut data.content else {
            return Err(io::ErrorKind::ReadOnlyFilesystem.into());
        };
        change(bytes).ok_or(io::ErrorKind::OutOfMemory)?;
        data.number = None;
        Ok(())
    }
}

impl Data {
    fn load(&mut self) -> io::Result<()> {
        if let Content::Stored(path, size) = &self.content {
            let bytes = read_own(path)?;
            if bytes.len() as u64 != *size {
                return Err(io::ErrorKind::InvalidData.into());
            }
            self.content = Content::Memory(bytes);
        }
        Ok(())
    }
}

#[derive(Clone)]
enum Node {
    Folder,
    File(Arc<Entry>),
}

/// What is at a path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Listed {
    pub name: String,
    /// The size of a file, or `None` for a folder.
    pub size: Option<u64>,
}

/// Files and folders that a game has open.
pub(crate) struct Volume {
    nodes: BTreeMap<String, Node>,
    read_only: bool,
    disk: Option<Disk>,
    /// Bytes for data and for changes, as the game's maker or the game set them.
    pub sizes: (u64, u64),
    /// Something is not on the disk yet.
    pub changed: bool,
}

pub(crate) type Shared = Arc<Mutex<Volume>>;

impl Volume {
    fn new(disk: Option<Disk>, sizes: (u64, u64)) -> Self {
        Self { nodes: BTreeMap::new(), read_only: false, disk, sizes, changed: false }
    }

    /// A game's own files.
    pub fn of_game(files: &FileTree) -> Self {
        let mut nodes = BTreeMap::new();
        for (path, file) in &files.0 {
            for (at, _) in path.match_indices('/') {
                nodes.entry(path[..at].to_owned()).or_insert(Node::Folder);
            }
            nodes
                .insert(path.clone(), Node::File(Entry::new(Content::Outside(file.clone()), None)));
        }
        Self { nodes, read_only: true, ..Self::new(None, (0, 0)) }
    }

    fn node(&self, path: &str) -> Result<Node, ResultCode> {
        if path.is_empty() {
            return Ok(Node::Folder);
        }
        self.nodes.get(path).cloned().ok_or(codes::NOT_FOUND)
    }

    /// Everything under a folder, without itself.
    fn under<'a>(&'a self, folder: &str) -> impl Iterator<Item = (&'a String, &'a Node)> {
        let prefix = if folder.is_empty() { String::new() } else { format!("{folder}/") };
        self.nodes.range(prefix.clone()..).take_while(move |(path, _)| path.starts_with(&prefix))
    }

    /// Whether a path can be made: its folder is there, and nothing is at the path.
    fn free(&self, path: &str) -> Result<(), ResultCode> {
        self.writable()?;
        if self.node(path).is_ok() {
            return Err(codes::EXISTS);
        }
        let folder = path.rsplit_once('/').map_or("", |(folder, _)| folder);
        if matches!(self.node(folder)?, Node::Folder) { Ok(()) } else { Err(codes::NOT_FOUND) }
    }

    fn writable(&self) -> Result<(), ResultCode> {
        if self.read_only { Err(codes::NO_WRITING) } else { Ok(()) }
    }

    pub fn used(&self) -> u64 {
        let size = |node: &Node| if let Node::File(file) = node { file.size() } else { 0 };
        self.nodes.values().map(size).fold(0, u64::saturating_add)
    }

    /// All bytes that it has room for.
    pub fn total(&self) -> u64 {
        if self.sizes.0 == 0 { MOST } else { self.sizes.0 }
    }

    /// Whether a file can grow so much.
    pub fn room_for(&self, more: u64) -> Result<(), ResultCode> {
        self.writable()?;
        if self.used().saturating_add(more) > MOST { Err(codes::NO_SPACE) } else { Ok(()) }
    }

    pub fn create_file(&mut self, path: &str, size: u64) -> Result<(), ResultCode> {
        self.free(path)?;
        self.room_for(size)?;
        let file = Entry::new(Content::Memory(Vec::new()), None);
        file.resize(size).map_err(|_| codes::NO_SPACE)?;
        self.nodes.insert(path.to_owned(), Node::File(file));
        self.changed = true;
        Ok(())
    }

    pub fn create_folder(&mut self, path: &str) -> Result<(), ResultCode> {
        self.free(path)?;
        self.nodes.insert(path.to_owned(), Node::Folder);
        self.changed = true;
        Ok(())
    }

    pub fn file(&self, path: &str) -> Result<Arc<Entry>, ResultCode> {
        match self.node(path)? {
            Node::File(file) => Ok(file),
            Node::Folder => Err(codes::NOT_FOUND),
        }
    }

    fn folder(&self, path: &str) -> Result<(), ResultCode> {
        match self.node(path)? {
            Node::Folder => Ok(()),
            Node::File(_) => Err(codes::NOT_FOUND),
        }
    }

    pub fn is_file(&self, path: &str) -> Result<bool, ResultCode> {
        Ok(matches!(self.node(path)?, Node::File(_)))
    }

    /// The game must not have a file open that goes away or gets another name.
    fn closed(node: &Node) -> Result<(), ResultCode> {
        match node {
            Node::File(file) if Arc::strong_count(file) > 1 => Err(codes::LOCKED),
            _ => Ok(()),
        }
    }

    pub fn delete_file(&mut self, path: &str) -> Result<(), ResultCode> {
        self.writable()?;
        self.file(path)?;
        Self::closed(&self.nodes[path])?;
        self.nodes.remove(path);
        self.changed = true;
        Ok(())
    }

    pub fn delete_folder(&mut self, path: &str) -> Result<(), ResultCode> {
        self.writable()?;
        self.folder(path)?;
        if path.is_empty() {
            return Err(codes::BAD_PATH);
        }
        if self.under(path).next().is_some() {
            return Err(codes::NOT_EMPTY);
        }
        self.nodes.remove(path);
        self.changed = true;
        Ok(())
    }

    /// Takes away all that is in a folder.
    pub fn clean_folder(&mut self, path: &str) -> Result<(), ResultCode> {
        self.writable()?;
        self.folder(path)?;
        let all: Vec<_> = self.under(path).map(|(path, _)| path.clone()).collect();
        all.iter().try_for_each(|path| Self::closed(&self.nodes[path]))?;
        for path in &all {
            self.nodes.remove(path);
        }
        self.changed = true;
        Ok(())
    }

    /// Gives a file or a folder another path.
    pub fn rename(&mut self, from: &str, to: &str, file: bool) -> Result<(), ResultCode> {
        self.writable()?;
        if self.is_file(from)? != file {
            return Err(codes::NOT_FOUND);
        }
        let inside = to.strip_prefix(from).is_some_and(|rest| rest.starts_with('/'));
        if from.is_empty() || (!file && inside) {
            return Err(codes::BAD_PATH);
        }
        self.free(to)?;
        let mut all: Vec<_> = self.under(from).map(|(path, _)| path.clone()).collect();
        all.push(from.to_owned());
        all.iter().try_for_each(|path| Self::closed(&self.nodes[path]))?;
        for path in all {
            let node = self.nodes.remove(&path).expect("it was listed");
            self.nodes.insert(format!("{to}{}", &path[from.len()..]), node);
        }
        self.changed = true;
        Ok(())
    }

    /// What is directly in a folder, in the order of its names.
    pub fn list(&self, path: &str) -> Result<Vec<Listed>, ResultCode> {
        self.folder(path)?;
        let start = if path.is_empty() { 0 } else { path.len() + 1 };
        let own = self.under(path).filter(|(path, _)| !path[start..].contains('/'));
        Ok(own
            .map(|(path, node)| Listed {
                name: path[start..].to_owned(),
                size: if let Node::File(file) = node { Some(file.size()) } else { None },
            })
            .collect())
    }

    /// Gives it other sizes, on the disk too. Changes that are not committed yet are in the way.
    pub fn resize(&mut self, sizes: (u64, u64)) -> io::Result<()> {
        if self.changed {
            return Err(io::ErrorKind::ResourceBusy.into());
        }
        let before = std::mem::replace(&mut self.sizes, sizes);
        self.changed = true;
        let result = self.commit();
        if result.is_err() {
            (self.sizes, self.changed) = (before, false);
        }
        result
    }

    /// Makes the disk have what the game has. What only lives in memory has nothing to do.
    pub fn commit(&mut self) -> io::Result<()> {
        if let Some(disk) = &self.disk
            && self.changed
        {
            disk.commit(&self.nodes, self.sizes)?;
        }
        self.changed = false;
        Ok(())
    }
}

/// The list of the saves that are committed together, and its first line.
const JOINT: &str = "joint";
const JOINT_LINE: &str = "nx2emu joint commit 1";

/// Commits several saves of one program: after it the disk has all of them as the game has them, or all as before.
pub(crate) fn commit_all(volumes: &mut [MutexGuard<'_, Volume>]) -> io::Result<()> {
    let to_do: Vec<_> = volumes.iter().filter(|v| v.changed && v.disk.is_some()).collect();
    let disks: Vec<&Disk> = to_do.iter().filter_map(|v| v.disk.as_ref()).collect();
    if let [first, _, ..] = disks[..] {
        let program = first.program()?;
        if disks.iter().any(|disk| disk.folder.parent() != Some(program)) {
            return Err(io::ErrorKind::CrossesDevices.into());
        }
        finish_joint(program, &|| first.step())?;
        let mut unused = Vec::new();
        let mut list = format!("{JOINT_LINE}\n");
        for (volume, disk) in to_do.iter().zip(&disks) {
            unused.push(disk.prepare(&volume.nodes, volume.sizes)?);
            let name = disk.folder.file_name().and_then(|name| name.to_str());
            let _ = writeln!(list, "{}", name.ok_or(io::ErrorKind::InvalidData)?);
        }
        let _ = writeln!(list, "end {}", disks.len());
        let new = format!("{JOINT}.new");
        remove(&program.join(&new))?;
        write_new(&program.join(&new), list.as_bytes(), &|| first.step())?;
        first.step()?;
        fs::rename(program.join(&new), program.join(JOINT))?;
        // The new saves hold from here on. When the rest fails, whoever needs one of them next does it again.
        let finished = first.step().and_then(|()| sync_folder(program));
        if finished.and_then(|()| finish_joint(program, &|| first.step())).is_ok() {
            disks.iter().zip(unused).for_each(|(disk, unused)| disk.tidy(unused));
        }
    } else {
        // One step is enough for one.
        for volume in &mut *volumes {
            volume.commit()?;
        }
    }
    volumes.iter_mut().for_each(|volume| volume.changed = false);
    Ok(())
}

/// Finishes a commit of several saves that has its list on the disk.
fn finish_joint(program: &Path, step: &dyn Fn() -> io::Result<()>) -> io::Result<()> {
    let bad = || io::Error::from(io::ErrorKind::InvalidData);
    let list = match read_own(&program.join(JOINT)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        list => String::from_utf8(list?).map_err(|_| bad())?,
    };
    let names = list.strip_prefix(JOINT_LINE).and_then(|rest| rest.strip_prefix('\n'));
    let (names, count) = names.and_then(|rest| rest.split_once("end ")).ok_or_else(bad)?;
    let names: Vec<_> = names.lines().collect();
    let whole = count.strip_suffix('\n').is_some_and(|count| count.parse() == Ok(names.len()));
    if !whole || names.iter().any(|name| Which::of_folder(name).is_none()) {
        return Err(bad());
    }
    for name in names {
        let folder = program.join(name);
        if !fs::symlink_metadata(&folder)?.is_dir() {
            return Err(bad());
        }
        step()?;
        match fs::symlink_metadata(folder.join("index.new")) {
            // It is in its place already.
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Ok(new) if new.is_file() => {
                fs::rename(folder.join("index.new"), folder.join("index"))?;
            }
            new => return Err(new.err().unwrap_or_else(bad)),
        }
        step()?;
        sync_folder(&folder)?;
    }
    step()?;
    fs::remove_file(program.join(JOINT))?;
    // Without this, a power cut could bring the list back when a later commit has begun its own index.
    step()?;
    sync_folder(program)
}

/// The folder of one save.
struct Disk {
    folder: PathBuf,
    /// Steps until the test pulls the plug.
    #[cfg(test)]
    plug: Option<Arc<std::sync::atomic::AtomicU32>>,
}

const FIRST_LINE: &str = "nx2emu save 1";

/// Reads a file of ours, and not what a link there leads to.
fn read_own(path: &Path) -> io::Result<Vec<u8>> {
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(io::ErrorKind::InvalidData.into());
    }
    fs::read(path)
}

/// Makes a folder of ours, and refuses one that is a link.
fn own_folder(path: &Path) -> io::Result<()> {
    match fs::create_dir(path) {
        Err(error) if error.kind() != io::ErrorKind::AlreadyExists => return Err(error),
        _ => {}
    }
    if fs::symlink_metadata(path)?.is_dir() {
        Ok(())
    } else {
        Err(io::ErrorKind::NotADirectory.into())
    }
}

/// Makes new names in a folder last through a power cut. Only Unix can open a folder for it.
fn sync_folder(path: &Path) -> io::Result<()> {
    if cfg!(unix) { fs::File::open(path)?.sync_all() } else { Ok(()) }
}

/// Removes a file that may be there.
fn remove(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

/// Writes a file that is not there yet, until it is on the disk.
fn write_new(path: &Path, data: &[u8], step: &dyn Fn() -> io::Result<()>) -> io::Result<()> {
    step()?;
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(path)?;
    let (first, second) = data.split_at(data.len() / 2);
    step()?;
    file.write_all(first)?;
    step()?;
    file.write_all(second)?;
    step()?;
    file.sync_all()
}

fn number_of(name: &str) -> Option<u64> {
    name.strip_prefix('b')?.parse().ok()
}

impl Disk {
    fn new(folder: PathBuf) -> Self {
        Self {
            folder,
            #[cfg(test)]
            plug: None,
        }
    }

    fn step(&self) -> io::Result<()> {
        #[cfg(test)]
        if let Some(plug) = &self.plug {
            use std::sync::atomic::Ordering::Relaxed;
            if plug.try_update(Relaxed, Relaxed, |left| left.checked_sub(1)).is_err() {
                return Err(io::Error::other("the test pulled the plug"));
            }
        }
        Ok(())
    }

    /// The folder of the program.
    fn program(&self) -> io::Result<&Path> {
        self.folder.parent().ok_or_else(|| io::ErrorKind::NotFound.into())
    }

    /// The numbers that are taken.
    fn numbers(&self) -> io::Result<Vec<u64>> {
        let mut numbers = Vec::new();
        for entry in fs::read_dir(&self.folder)? {
            numbers.extend(entry?.file_name().to_str().and_then(number_of));
        }
        Ok(numbers)
    }

    fn commit(&self, nodes: &BTreeMap<String, Node>, sizes: (u64, u64)) -> io::Result<()> {
        finish_joint(self.program()?, &|| self.step())?;
        let unused = self.prepare(nodes, sizes)?;
        self.step()?;
        fs::rename(self.folder.join("index.new"), self.folder.join("index"))?;
        // The new save holds from here on. What is left is only to tidy up, and the next commit does it again.
        let _ = self.step().and_then(|()| sync_folder(&self.folder));
        self.tidy(unused);
        Ok(())
    }

    fn tidy(&self, unused: Vec<u64>) {
        for number in unused {
            let _ =
                self.step().and_then(|()| fs::remove_file(self.folder.join(format!("b{number}"))));
        }
    }

    /// Writes the new data, and the index that names it as `index.new`. Returns the numbers that it does not need.
    fn prepare(&self, nodes: &BTreeMap<String, Node>, sizes: (u64, u64)) -> io::Result<Vec<u64>> {
        own_folder(&self.folder)?;
        let there = self.numbers()?;
        let mut next = there.iter().max().map_or(1, |n| n + 1);
        let mut used = Vec::new();
        let mut index = format!("{FIRST_LINE}\nsize {} {}\n", sizes.0, sizes.1);
        for (path, node) in nodes {
            // A path has no control characters, so it fits on a line.
            let Node::File(file) = node else {
                let _ = writeln!(index, "d {path}");
                continue;
            };
            let mut data = lock(&file.0);
            let number = match data.number {
                Some(number) => number,
                None => {
                    let Content::Memory(bytes) = &data.content else {
                        return Err(io::ErrorKind::InvalidData.into());
                    };
                    let path = self.folder.join(format!("b{next}"));
                    write_new(&path, bytes, &|| self.step())?;
                    data.number = Some(next);
                    next += 1;
                    next - 1
                }
            };
            used.push(number);
            let size = match &data.content {
                Content::Stored(_, size) => *size,
                Content::Memory(bytes) => bytes.len() as u64,
                Content::Outside(file) => file.size(),
            };
            let _ = writeln!(index, "f {number} {size} {path}");
        }
        let _ = writeln!(index, "end {}", nodes.len());
        remove(&self.folder.join("index.new"))?;
        write_new(&self.folder.join("index.new"), index.as_bytes(), &|| self.step())?;
        self.step()?;
        sync_folder(&self.folder)?;
        Ok(there.into_iter().filter(|n| !used.contains(n)).collect())
    }

    /// Reads a save, or `None` when no commit was ever finished here.
    fn load(self) -> io::Result<Option<Volume>> {
        let bad = || io::Error::from(io::ErrorKind::InvalidData);
        match fs::symlink_metadata(&self.folder) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            folder => {
                if !folder?.is_dir() {
                    return Err(bad());
                }
            }
        }
        let index = match read_own(&self.folder.join("index")) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            index => String::from_utf8(index?).map_err(|_| bad())?,
        };
        let mut lines = index.lines();
        if lines.next() != Some(FIRST_LINE) {
            return Err(bad());
        }
        let sizes = lines.next().and_then(|l| l.strip_prefix("size ")?.split_once(' '));
        let (data, journal) = sizes.ok_or_else(bad)?;
        let sizes = (data.parse().map_err(|_| bad())?, journal.parse().map_err(|_| bad())?);
        let mut nodes = BTreeMap::new();
        for line in &mut lines {
            let (kind, rest) = line.split_once(' ').ok_or_else(bad)?;
            let (path, node) = match kind {
                "d" => (rest, Node::Folder),
                "f" => {
                    let (number, rest) = rest.split_once(' ').ok_or_else(bad)?;
                    let (size, path) = rest.split_once(' ').ok_or_else(bad)?;
                    let number: u64 = number.parse().map_err(|_| bad())?;
                    let size = size.parse().map_err(|_| bad())?;
                    let stored = Content::Stored(self.folder.join(format!("b{number}")), size);
                    (path, Node::File(Entry::new(stored, Some(number))))
                }
                "end" if rest.parse() == Ok(nodes.len()) && lines.next().is_none() => {
                    let changed = false;
                    return Ok(Some(Volume {
                        nodes,
                        read_only: false,
                        disk: Some(self),
                        sizes,
                        changed,
                    }));
                }
                _ => return Err(bad()),
            };
            nodes.insert(path.to_owned(), node);
        }
        Err(bad())
    }
}

/// Which save of a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Which {
    /// A player's.
    Account([u8; 16]),
    /// One for all players.
    Device,
    /// What the game can make again, by its number.
    Cache(u16),
    /// Gone when the game ends.
    Temporary,
}

impl Which {
    fn folder(self) -> Option<String> {
        match self {
            Self::Account(user) => Some(format!("account-{:032x}", u128::from_be_bytes(user))),
            Self::Device => Some("device".to_owned()),
            Self::Cache(index) => Some(format!("cache-{index}")),
            Self::Temporary => None,
        }
    }

    fn of_folder(name: &str) -> Option<Self> {
        let which = match name.split_once('-') {
            None => Self::Device,
            Some(("account", user)) => {
                Self::Account(u128::from_str_radix(user, 16).ok()?.to_be_bytes())
            }
            Some(("cache", index)) => Self::Cache(index.parse().ok()?),
            Some(_) => return None,
        };
        // Only the one way to write it.
        (which.folder().as_deref() == Some(name)).then_some(which)
    }
}

/// All saves of the running game.
pub(crate) struct Saves {
    root: PathBuf,
    program: u64,
    open: Vec<(Which, Weak<Mutex<Volume>>)>,
    temporary: Option<Shared>,
}

impl Saves {
    pub fn new(root: PathBuf, program: u64) -> Self {
        Self { root, program, open: Vec::new(), temporary: None }
    }

    fn folder(&self) -> PathBuf {
        self.root.join(format!("{:016x}", self.program))
    }

    /// Opens a save, or `None` when there is none. One that is open already is the same one.
    pub fn open(&mut self, which: Which) -> io::Result<Option<Shared>> {
        self.open.retain(|(_, volume)| volume.strong_count() != 0);
        if let Some(volume) = self.open.iter().find(|o| o.0 == which).and_then(|o| o.1.upgrade()) {
            return Ok(Some(volume));
        }
        let Some(name) = which.folder() else { return Ok(self.temporary.clone()) };
        match fs::symlink_metadata(self.folder()) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            folder => {
                if !folder?.is_dir() {
                    return Err(io::ErrorKind::NotADirectory.into());
                }
            }
        }
        finish_joint(&self.folder(), &|| Ok(()))?;
        let volume = Disk::new(self.folder().join(name)).load()?;
        Ok(volume.map(|volume| self.share(which, volume)))
    }

    fn share(&mut self, which: Which, volume: Volume) -> Shared {
        let volume = Arc::new(Mutex::new(volume));
        self.open.push((which, Arc::downgrade(&volume)));
        volume
    }

    /// Opens a save, and makes an empty one first when there is none.
    pub fn ensure(&mut self, which: Which, sizes: (u64, u64)) -> io::Result<Shared> {
        if let Some(volume) = self.open(which)? {
            return Ok(volume);
        }
        let Some(name) = which.folder() else {
            let volume = Arc::new(Mutex::new(Volume::new(None, sizes)));
            return Ok(self.temporary.insert(volume).clone());
        };
        fs::create_dir_all(&self.root)?;
        own_folder(&self.folder())?;
        let mut volume = Volume::new(Some(Disk::new(self.folder().join(name))), sizes);
        volume.changed = true;
        volume.commit()?;
        sync_folder(&self.folder())?;
        Ok(self.share(which, volume))
    }

    /// The saves that there are.
    pub fn list(&self) -> Vec<Which> {
        let entries = fs::read_dir(self.folder()).into_iter().flatten().flatten();
        let names = entries.filter(|e| e.path().join("index").exists()).map(|e| e.file_name());
        let mut found: Vec<_> = names.filter_map(|name| Which::of_folder(name.to_str()?)).collect();
        found.sort_by_key(|which| which.folder());
        found
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    /// A folder for one test, which goes away with it.
    pub(crate) struct Scratch(pub PathBuf);

    impl Scratch {
        pub fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let number = NEXT.fetch_add(1, Ordering::Relaxed);
            let name = format!("nx2-services-{}-{number}", std::process::id());
            Self(std::env::temp_dir().join(name))
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const PLAYER: Which = Which::Account(*b"player number 1!");

    fn write(volume: &Shared, path: &str, data: &[u8]) {
        let mut volume = lock(volume);
        if volume.file(path).is_err() {
            volume.create_file(path, 0).expect("it is free");
        }
        let file = volume.file(path).expect("it is there");
        file.resize(data.len() as u64).expect("there is room");
        file.write(0, data).expect("it fits");
        volume.changed = true;
    }

    fn all(volume: &Shared) -> Vec<(String, Vec<u8>)> {
        let volume = lock(volume);
        let files = volume.nodes.iter().filter_map(|(path, node)| match node {
            Node::File(file) => {
                let mut data = vec![0; file.size() as usize];
                file.read(0, &mut data).expect("the data is there");
                Some((path.clone(), data))
            }
            Node::Folder => None,
        });
        files.collect()
    }

    #[test]
    fn paths() {
        for (path, expected) in [
            (&b"/"[..], Ok("")),
            (b"/a//b/./c/../d/", Ok("a/b/d")),
            (b"/..", Err(codes::ABOVE_ROOT)),
            (b"/a/../../etc/passwd", Err(codes::ABOVE_ROOT)),
            (b"a", Err(codes::BAD_FORMAT)),
            (b"", Err(codes::BAD_FORMAT)),
            (b"/..\\..\\a", Err(codes::BAD_CHARACTER)),
            (b"/C:/a", Err(codes::BAD_CHARACTER)),
            (b"/a\nb", Err(codes::BAD_CHARACTER)),
            (b"/\xff", Err(codes::BAD_CHARACTER)),
            (&[b'/'; LONGEST_PATH + 1], Err(codes::LONG_PATH)),
        ] {
            assert_eq!(normalize(path).as_deref(), expected.as_ref().copied(), "{path:?}");
        }
    }

    #[test]
    fn only_a_commit_is_kept() {
        let folder = Scratch::new();
        let open = || Saves::new(folder.0.clone(), 7);
        assert!(open().open(PLAYER).expect("no error").is_none());
        let mut saves = open();
        let save = saves.ensure(PLAYER, (5, 6)).expect("it is made");
        assert!(Arc::ptr_eq(&save, &saves.open(PLAYER).expect("no error").expect("it is open")));
        lock(&save).create_folder("empty").expect("it is free");
        write(&save, "a", b"one");
        write(&save, "b", b"same");
        lock(&save).commit().expect("it is written");
        write(&save, "a", b"lost");
        drop(save);

        let save = open().open(PLAYER).expect("no error").expect("it is there");
        assert_eq!(all(&save), [("a".into(), b"one".to_vec()), ("b".into(), b"same".to_vec())]);
        assert_eq!(lock(&save).sizes, (5, 6));
        assert!(lock(&save).list("empty").expect("the folder is there").is_empty());
        write(&save, "a", b"two");
        lock(&save).commit().expect("it is written");
        // The file that did not change kept its data, and the old data of the other is gone.
        let place = folder.0.join("0000000000000007").join(PLAYER.folder().expect("it has one"));
        let mut names: Vec<_> = fs::read_dir(place)
            .expect("it is there")
            .map(|e| e.expect("a name").file_name())
            .collect();
        names.sort();
        assert_eq!(names, ["b2", "b3", "index"]);
        assert_eq!(open().list(), [PLAYER]);
    }

    #[test]
    fn after_a_kill_at_any_step_a_save_is_the_old_or_the_new_one() {
        let (mut old, mut new) = (0, 0);
        for step in 0.. {
            let folder = Scratch::new();
            let mut saves = Saves::new(folder.0.clone(), 7);
            let save = saves.ensure(PLAYER, (0, 0)).expect("it is made");
            write(&save, "a", b"old a");
            write(&save, "b", b"old b");
            lock(&save).commit().expect("it is written");
            let before = all(&save);
            write(&save, "a", b"new a");
            lock(&save).delete_file("b").expect("it is there");
            write(&save, "c", b"new c");
            let after = all(&save);
            let plug = plug(&[&save], step);
            let finished = lock(&save).commit().is_ok();
            let left = plug.load(Ordering::Relaxed);
            drop(save);

            let mut saves = Saves::new(folder.0.clone(), 7);
            let save = saves.open(PLAYER).expect("it can be read").expect("it is there");
            let there = all(&save);
            assert_eq!(there, if finished { after } else { before }, "step {step}");
            if finished {
                new += 1
            } else {
                old += 1
            }
            // What was left behind is in nobody's way.
            write(&save, "d", b"later");
            lock(&save).commit().expect("it is written");
            if left != 0 {
                break;
            }
        }
        assert!(old > 10 && new > 2, "{old} {new}");
    }

    /// Lets the disks of the saves do so many steps together, and none after them.
    fn plug(saves: &[&Shared], steps: u32) -> Arc<AtomicU32> {
        let plug = Arc::new(AtomicU32::new(steps));
        for save in saves {
            if let Some(disk) = &mut lock(save).disk {
                disk.plug = Some(plug.clone());
            }
        }
        plug
    }

    fn commit_both(saves: [&Shared; 2]) -> io::Result<()> {
        commit_all(&mut saves.map(|save| lock(save)))
    }

    #[test]
    fn after_a_kill_at_any_step_all_saves_are_old_or_all_are_new() {
        let (mut old, mut new) = (0, 0);
        for step in 0.. {
            let folder = Scratch::new();
            let open = |saves: &mut Saves| {
                [Which::Device, PLAYER].map(|w| saves.ensure(w, (0, 0)).expect("it is whole"))
            };
            let mut saves = Saves::new(folder.0.clone(), 7);
            let [a, b] = open(&mut saves);
            write(&a, "a", b"old a");
            write(&b, "b", b"old b");
            commit_both([&a, &b]).expect("it is written");
            let before = [&a, &b].map(all);
            write(&a, "a", b"new a");
            lock(&b).delete_file("b").expect("it is there");
            write(&b, "c", b"new c");
            let after = [&a, &b].map(all);
            let plug = plug(&[&a, &b], step);
            let finished = commit_both([&a, &b]).is_ok();
            let left = plug.load(Ordering::Relaxed);
            assert_eq!([&a, &b].map(|v| lock(v).changed), [!finished; 2]);
            drop((a, b));

            // Only one of them is opened and committed first, and the other one is looked at later.
            for turn in [0, 1] {
                let mut saves = Saves::new(folder.0.clone(), 7);
                let which = [Which::Device, PLAYER][(step as usize + turn) % 2];
                let save = saves.open(which).expect("it can be read").expect("it is there");
                let index = usize::from(which == PLAYER);
                let expected = if finished { &after } else { &before };
                assert_eq!(all(&save), expected[index], "step {step}, {which:?}");
                write(&save, "d", b"later");
                lock(&save).commit().expect("it is written");
            }
            if finished {
                new += 1
            } else {
                old += 1
            }
            if left != 0 {
                break;
            }
        }
        assert!(old > 20 && new > 5, "{old} {new}");
    }

    #[test]
    fn a_later_commit_finishes_the_one_of_several_saves() {
        let folder = Scratch::new();
        let mut saves = Saves::new(folder.0.clone(), 7);
        let [a, b] = [Which::Device, PLAYER].map(|w| saves.ensure(w, (0, 0)).expect("made"));
        let list = folder.0.join("0000000000000007").join(JOINT);
        for step in 0.. {
            assert!(step < 200, "no commit is cut off after its list");
            write(&a, "a", format!("a {step}").as_bytes());
            write(&b, "b", format!("b {step}").as_bytes());
            plug(&[&a, &b], step);
            let done = commit_both([&a, &b]).is_ok();
            plug(&[&a, &b], u32::MAX);
            if done && list.exists() {
                break;
            }
        }
        // The same program goes on, with a list that still has work.
        let expected = all(&b);
        write(&a, "a", b"later");
        lock(&a).commit().expect("it is written");
        assert!(!list.exists());
        drop((a, b));
        let mut saves = Saves::new(folder.0.clone(), 7);
        let [a, b] = [Which::Device, PLAYER].map(|w| saves.ensure(w, (0, 0)).expect("whole"));
        assert_eq!((&*all(&a)[0].1, all(&b)), (&b"later"[..], expected));
    }

    #[test]
    fn a_damaged_list_of_saves_is_an_error_and_is_left_alone() {
        let folder = Scratch::new();
        let open = || Saves::new(folder.0.clone(), 7).open(Which::Device);
        Saves::new(folder.0.clone(), 7).ensure(Which::Device, (0, 0)).expect("it is made");
        let list = folder.0.join("0000000000000007").join(JOINT);
        for damaged in ["", "device\nend 1\n", "device\n", "device\nend 2\n", "../x\nend 1\n"] {
            let first = if damaged.starts_with("device\nend 1") { "other" } else { JOINT_LINE };
            let damaged = format!("{first}\n{damaged}");
            fs::write(&list, &damaged).expect("it can be written");
            assert!(open().is_err(), "{damaged}");
            assert_eq!(fs::read_to_string(&list).expect("it is there"), damaged);
        }
        fs::write(&list, format!("{JOINT_LINE}\ndevice\nend 1\n")).expect("it can be written");
        assert!(open().expect("it is whole").is_some() && !list.exists());
    }

    /// Runs in a process of its own, which the next test kills.
    #[test]
    #[ignore = "only a part of the next test"]
    fn commits_until_it_is_killed() {
        let Some(folder) = std::env::var_os("NX2_KILLED_SAVE") else { return };
        let mut saves = Saves::new(folder.into(), 7);
        let other = saves.ensure(Which::Device, (0, 0)).expect("it is made");
        let save = saves.ensure(PLAYER, (0, 0)).expect("it is made");
        let mut round = 0_u32;
        loop {
            round += 1;
            for file in 0..4 {
                let save = if file == 0 { &other } else { &save };
                write(save, &format!("{file}"), &round.to_le_bytes().repeat(5000));
            }
            commit_both([&other, &save]).expect("it is written");
        }
    }

    #[test]
    fn a_killed_program_leaves_a_whole_save() {
        let folder = Scratch::new();
        for wait in [0, 3, 7, 12, 18, 25] {
            let mut child = std::process::Command::new(std::env::current_exe().expect("a path"))
                .args(["--ignored", "--exact", "saves::tests::commits_until_it_is_killed"])
                .env("NX2_KILLED_SAVE", &folder.0)
                .stdout(std::process::Stdio::null())
                .spawn()
                .expect("it starts");
            // It has files from its first commit on.
            let index = folder.0.join("0000000000000007").join(PLAYER.folder().expect("one"));
            let index = index.join("index");
            let start = std::time::Instant::now();
            while !fs::read_to_string(&index).is_ok_and(|text| text.contains("\nf ")) {
                assert!(start.elapsed().as_secs() < 60, "it does not commit");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            std::thread::sleep(std::time::Duration::from_millis(wait));
            child.kill().expect("it runs");
            child.wait().expect("it ends");
            let mut saves = Saves::new(folder.0.clone(), 7);
            let both = [PLAYER, Which::Device].map(|w| saves.open(w).expect("it can be read"));
            let files = both.map(|save| all(&save.expect("it is there"))).concat();
            let first = &files[0].1;
            assert_eq!((files.len(), first.len()), (4, 20000));
            assert!(files.iter().all(|(_, data)| data == first));
            assert!(first.chunks(4).all(|part| part == &first[..4]));
        }
    }

    #[test]
    fn a_damaged_save_is_an_error_and_is_left_alone() {
        let folder = Scratch::new();
        let save = Saves::new(folder.0.clone(), 7).ensure(PLAYER, (0, 0)).expect("it is made");
        write(&save, "a", b"data");
        lock(&save).commit().expect("it is written");
        let place = folder.0.join("0000000000000007").join(PLAYER.folder().expect("it has one"));
        let index = fs::read_to_string(place.join("index")).expect("it is there");
        for damaged in ["", &index[..index.len() - 6], &index.replace("save 1", "save 9"), "\u{0}"]
        {
            fs::write(place.join("index"), damaged).expect("it can be written");
            let mut saves = Saves::new(folder.0.clone(), 7);
            assert!(saves.open(PLAYER).is_err() && saves.ensure(PLAYER, (0, 0)).is_err());
            assert_eq!(fs::read_to_string(place.join("index")).expect("it is there"), damaged);
        }
        fs::write(place.join("index"), index).expect("it can be written");
        fs::write(place.join("b1"), b"dat").expect("it can be written");
        let save = Saves::new(folder.0.clone(), 7).open(PLAYER).expect("no error").expect("there");
        let file = lock(&save).file("a").expect("it is listed");
        assert!(file.read(0, &mut [0; 1]).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_leads_nowhere() {
        use std::os::unix::fs::symlink;
        let (folder, outside) = (Scratch::new(), Scratch::new());
        fs::create_dir_all(&outside.0).expect("it is free");
        fs::write(outside.0.join("secret"), b"data").expect("it can be written");
        let new = || Saves::new(folder.0.clone(), 7);
        let program = folder.0.join("0000000000000007");
        let place = program.join(PLAYER.folder().expect("it has one"));

        // The folder of the program, then that of the save.
        for link in [&program, &place] {
            let _ = fs::remove_dir_all(&program);
            fs::create_dir_all(link.parent().expect("it has one")).expect("it is free");
            symlink(&outside.0, link).expect("it is free");
            assert!(new().open(PLAYER).is_err() && new().ensure(PLAYER, (0, 0)).is_err());
            fs::remove_file(link).expect("it is a link");
        }

        // The data of a file, the index, and where the next index is written.
        let save = new().ensure(PLAYER, (0, 0)).expect("it is made");
        write(&save, "a", b"data");
        lock(&save).commit().expect("it is written");
        drop(save);
        fs::remove_file(place.join("b1")).expect("it is there");
        symlink(outside.0.join("secret"), place.join("b1")).expect("it is free");
        symlink(outside.0.join("secret"), place.join("index.new")).expect("it is free");
        let save = new().open(PLAYER).expect("no error").expect("it is there");
        assert!(lock(&save).file("a").expect("listed").read(0, &mut [0; 4]).is_err());
        lock(&save).delete_file("a").expect("it is there");
        write(&save, "b", b"new");
        lock(&save).commit().expect("it is written");
        drop(save);
        fs::remove_file(place.join("index")).expect("it is there");
        symlink(outside.0.join("secret"), place.join("index")).expect("it is free");
        assert!(new().open(PLAYER).is_err());

        let left: Vec<_> = fs::read_dir(&outside.0).expect("it is there").flatten().collect();
        assert_eq!(left.len(), 1);
        assert_eq!(fs::read(outside.0.join("secret")).expect("it is there"), b"data");
    }

    #[test]
    fn a_tree_keeps_its_order() {
        let folder = Scratch::new();
        let save = Saves::new(folder.0.clone(), 7).ensure(Which::Temporary, (0, 0)).expect("made");
        write(&save, "a", b"1");
        let mut v = lock(&save);
        assert_eq!(v.create_file("a", 0), Err(codes::EXISTS));
        assert_eq!(v.create_file("no/a", 0), Err(codes::NOT_FOUND));
        assert_eq!(v.create_file("a/b", 0), Err(codes::NOT_FOUND));
        assert_eq!(v.create_file("big", MOST), Err(codes::NO_SPACE));
        v.create_folder("d").expect("free");
        v.create_folder("d/e").expect("free");
        v.create_file("d/e/f", 3).expect("free");
        // It sorts between `d` and `d/e`, and is in neither.
        v.create_file("d.x", 0).expect("free");
        assert_eq!(v.delete_folder("d"), Err(codes::NOT_EMPTY));
        assert_eq!(v.rename("d", "d/e/g", false), Err(codes::BAD_PATH));
        assert_eq!(v.rename("d", "a", false), Err(codes::EXISTS));
        assert_eq!(v.rename("d", "x", true), Err(codes::NOT_FOUND));
        let file = v.file("d/e/f").expect("there");
        assert_eq!(v.rename("d", "x", false), Err(codes::LOCKED));
        assert_eq!(v.clean_folder("d"), Err(codes::LOCKED));
        assert_eq!(v.delete_file("d/e/f"), Err(codes::LOCKED));
        drop(file);
        v.rename("d", "x", false).expect("closed");
        assert_eq!(v.list("x/e"), Ok(vec![Listed { name: "f".into(), size: Some(3) }]));
        let names: Vec<_> = v.list("").expect("the root").into_iter().map(|l| l.name).collect();
        assert_eq!(names, ["a", "d.x", "x"]);
        v.clean_folder("x").expect("closed");
        v.delete_folder("x").expect("empty");
        assert_eq!(v.delete_folder(""), Err(codes::BAD_PATH));
        assert!(!folder.0.exists(), "temporary storage is not on the disk");
    }
}
