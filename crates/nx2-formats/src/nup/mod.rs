//! The `.nup` container, after the reference reader (`nup_container.cpp` and `loader/nup.cpp`, GPL-3.0-or-later).
//!
//! A file has a header, a table of contents with a SHA-256, and the files' bytes, as they are or packed. It holds packages:
//! games, their updates and add-ons, each with a folder `exefs`, a folder `romfs` or both, and with names, icons and
//! control data. An update's files lie over those of its game.

mod meta;
mod packed;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::bytes::{Fault, Fields, Result, check, end};
use crate::{File, FileTree, Npdm, Source, Title};
use meta::Meta;
use packed::{Decoders, Extent, Packed};

pub(crate) const MAGIC: [u8; 4] = *b"NUP\x01";
const HEADER: u64 = 0x80;
const TABLE_HEADER: u64 = 0x30;
const PACKAGE: u64 = 0x40;
const FOLDER: u64 = 0x18;
const FILE: u64 = 0x50;
/// No folder.
const NONE: u32 = u32::MAX;

/// The largest table of contents and names and icons of one package. Ours, as the upstream reference has no limit for reading.
const MAX_TABLE: u64 = 256 << 20;
const MAX_META: u64 = 64 << 20;
/// Folders inside each other, as in the upstream reference.
const MAX_DEPTH: usize = 128;
/// Folders may be in several places. This is the most files and folders of one tree, so that few bytes cannot name
/// more than there is memory for.
const MAX_NODES: usize = 1_000_000;
const MAX_NPDM: u64 = 1 << 20;

/// Where an update can have a program for the Switch 2 beside the one for the first Switch.
const EDITIONS: [&str; 3] = ["program1", "program/1", "program/program1"];

const BASE: u8 = 0;
const UPDATE: u8 = 1;
const ADD_ON: u8 = 2;

struct Package {
    /// The number of its title.
    id: u64,
    version: u32,
    kind: u8,
    root: u32,
    exefs: u32,
    romfs: u32,
    meta: Meta,
}

struct Folder {
    name: String,
    children: std::ops::Range<usize>,
}

struct Entry {
    name: String,
    size: u64,
    stored: std::ops::Range<u64>,
    packed: bool,
    digest: [u8; 32],
}

/// An open container.
pub(crate) struct Archive {
    file: File,
    packages: Vec<Package>,
    folders: Vec<Folder>,
    entries: Vec<Entry>,
    /// Numbers of folders, then of files.
    children: Vec<u32>,
    decoders: Arc<Decoders>,
}

/// The number of a title without the part that counts its programs.
const fn application(id: u64) -> u64 {
    id & !0x1fff
}

/// The number that the first Switch has for a Switch 2 title.
const fn first_switch(id: u64) -> u64 {
    if id >> 56 == 4 { id & 0x00ff_ffff_ffff_ffff | 1 << 56 } else { id }
}

/// The number of the Switch 2 program that belongs to a title: its second program.
const fn edition(id: u64) -> u64 {
    (application(id) + 1) & 0x00ff_ffff_ffff_ffff | 4 << 56
}

/// Whether two packages of a file belong together: a title, and a program with the number that its Switch 2 program has.
const fn belong(title: u64, program_id: u64) -> bool {
    program_id == edition(title) // agnostic: relates two packages of one file
}

/// The program that is started.
struct Program {
    package: usize,
    exefs: FileTree,
    id: u64,
    /// Its data, when it has a folder of its own inside an update.
    romfs: Option<u32>,
}

impl Archive {
    /// Checks a container's tables. Files are checked by [`Self::verify`], and packed ones for their length when they are read.
    pub fn open(file: File) -> Result<Self> {
        let size = file.size();
        check(size >= HEADER, "it ends too early")?;
        let mut header = [0; HEADER as usize];
        file.read_at(0, &mut header)?;
        let h = Fields(&header);
        let wrong = "a header that is wrong";
        check(h.bytes(0, 4)? == MAGIC && u64::from(h.u16(4)?) >= HEADER, wrong)?;
        check(h.u32(0x4c)? == 0, wrong)?;
        let (table_at, table_len, data_at) = (h.u64(8)?, h.u64(0x10)?, h.u64(0x38)?);
        check(h.u64(0x40)? == size, "its size is not the one that it says")?;
        check(data_at <= size && data_at % 16 == 0 && table_at >= HEADER, wrong)?;
        end(table_at, table_len, data_at)?;
        if table_len > MAX_TABLE {
            return Err(Fault::TooLarge("its table of contents"));
        }
        let mut table = vec![0; table_len as usize];
        file.read_at(table_at, &mut table)?;
        let why = "the checksum of its table of contents does not match";
        check(Sha256::digest(&table).as_slice() == h.bytes(0x18, 32)?, why)?;

        let t = Fields(&table);
        let packages = t.u32(4)?;
        check(t.bytes(0, 4)? == b"TOC\x01" && packages != 0 && packages == h.u32(0x48)?, wrong)?;
        let (folders, files) = (t.u64(8)?, t.u64(0x10)?);
        let (names_at, names_len) = (t.u64(0x18)?, t.u64(0x20)?);
        // A count is first held against the table's size, so that the sizes cannot wrap.
        check(folders <= table_len / FOLDER && files <= table_len / FILE, "a wrong count")?;
        let folders_at = TABLE_HEADER + u64::from(packages) * PACKAGE;
        let files_at = folders_at + folders * FOLDER;
        let children_at = files_at + files * FILE;
        check(
            children_at <= names_at && (names_at - children_at).is_multiple_of(4),
            "a wrong count",
        )?;
        let names = t.part(names_at, names_len)?;
        let name = |row: Fields<'_>| -> Result<String> {
            let bytes = names.bytes(row.u32(0)?.into(), row.u32(4)?.into())?;
            let name = std::str::from_utf8(bytes)
                .map_err(|_| Fault::Damaged("a name that is not text"))?;
            Ok(name.to_owned())
        };
        let children = t.bytes(children_at, names_at - children_at)?.as_chunks::<4>().0;
        let children: Vec<u32> = children.iter().map(|bytes| u32::from_le_bytes(*bytes)).collect();
        let nodes = folders + files;
        check(children.iter().all(|child| u64::from(*child) < nodes), "a file that is not there")?;

        let folder = |number: u32| number == NONE || u64::from(number) < folders;
        let packages = (0..u64::from(packages)).map(|i| {
            let row = t.part(TABLE_HEADER + i * PACKAGE, PACKAGE)?;
            let (root, exefs, romfs) = (row.u32(8)?, row.u32(0xc)?, row.u32(0x10)?);
            let good = row.u8(0x18)? <= ADD_ON && row.u8(0x19)? & !1 == 0;
            check(good && root != NONE, "a package that is wrong")?;
            check([root, exefs, romfs].into_iter().all(folder), "a folder that is not there")?;
            // Names and icons that lie outside the file do not count.
            let (meta_at, meta_len) = (row.u64(0x20)?, u64::from(row.u32(0x28)?));
            let meta = if meta_at == 0 || meta_len == 0 || end(meta_at, meta_len, size).is_err() {
                Meta::default()
            } else if meta_len > MAX_META {
                return Err(Fault::TooLarge("its icons"));
            } else {
                let mut bytes = vec![0; meta_len as usize];
                file.read_at(meta_at, &mut bytes)?;
                Meta::parse(&bytes)?
            };
            let (id, version, kind) = (row.u64(0)?, row.u32(0x14)?, row.u8(0x18)?);
            Ok(Package { id, version, kind, root, exefs, romfs, meta })
        });
        let packages = packages.collect::<Result<_>>()?;
        let folders = (0..folders).map(|i| {
            let row = t.part(folders_at + i * FOLDER, FOLDER)?;
            let (first, count) = (u64::from(row.u32(8)?), u64::from(row.u32(0xc)?));
            let past = end(first, count, children.len() as u64)?;
            Ok(Folder { name: name(row)?, children: first as usize..past as usize })
        });
        let folders = folders.collect::<Result<_>>()?;
        let entries = (0..files).map(|i| {
            let row = t.part(files_at + i * FILE, FILE)?;
            let (len, at, stored) = (row.u64(8)?, row.u64(0x10)?, row.u64(0x18)?);
            let codec = row.u8(0x40)?;
            let wrong = "a file that is wrong";
            check(codec <= 1 && row.u8(0x41)? == 0, wrong)?;
            if len == 0 {
                check((at, stored) == (0, 0), wrong)?;
            } else {
                check(stored != 0 && at >= data_at && at % 16 == 0, wrong)?;
                check(codec == 1 || stored == len, wrong)?;
                end(at, stored, size)?;
            }
            Ok(Entry {
                name: name(row)?,
                size: len,
                stored: at..at + stored,
                packed: codec == 1,
                digest: row.array(0x20)?,
            })
        });
        let entries = entries.collect::<Result<_>>()?;
        let decoders = Arc::default();
        let mut archive = Self { file, packages, folders, entries, children, decoders };
        archive.check_folders()?;
        archive.resolve_sibling_romfs();
        Ok(archive)
    }

    /// Gives a program package without a RomFS record the `romfs` folder beside its ExeFS.
    ///
    /// Updates whose ExeFS sits at one of [`EDITIONS`] keep using their embedded path in
    /// [`Self::choose`]. Search stays inside `package.root`, prefers an exact `"romfs"` sibling
    /// over a case-folded one, and leaves ambiguous trees unresolved.
    fn resolve_sibling_romfs(&mut self) {
        let is_embedded_update = |package: usize| {
            let pkg = &self.packages[package];
            if pkg.kind != UPDATE || pkg.exefs == NONE {
                return false;
            }
            EDITIONS
                .iter()
                .any(|path| self.folder(package, &format!("{path}/exefs")) == Some(pkg.exefs))
        };
        let sibling_romfs = |siblings: &[u32]| -> (bool, Option<u32>) {
            let mut exact: Option<u32> = None;
            let mut ambiguous = false;
            for &child in siblings {
                let Some(folder) = self.folders.get(child as usize) else { continue };
                if folder.name != "romfs" {
                    continue;
                }
                match exact {
                    None => exact = Some(child),
                    Some(prev) if prev != child => ambiguous = true,
                    Some(_) => {}
                }
            }
            if ambiguous || exact.is_some() {
                return (ambiguous, exact);
            }
            let mut folded: Option<u32> = None;
            for &child in siblings {
                let Some(folder) = self.folders.get(child as usize) else { continue };
                if !folder.name.eq_ignore_ascii_case("romfs") {
                    continue;
                }
                match folded {
                    None => folded = Some(child),
                    Some(prev) if prev != child => ambiguous = true,
                    Some(_) => {}
                }
            }
            (ambiguous, folded)
        };
        let mut updates = Vec::new();
        for package in 0..self.packages.len() {
            let (kind, exefs, romfs, root) = {
                let pkg = &self.packages[package];
                (pkg.kind, pkg.exefs, pkg.romfs, pkg.root)
            };
            if kind == ADD_ON || exefs == NONE || romfs != NONE || is_embedded_update(package) {
                continue;
            }
            let mut resolved: Option<u32> = None;
            let mut ambiguous = false;
            let mut found_parent = false;
            let mut visited = vec![false; self.folders.len()];
            let mut stack = vec![root];
            while let Some(parent) = stack.pop() {
                if visited[parent as usize] {
                    continue;
                }
                visited[parent as usize] = true;
                let siblings = self.children(parent);
                let mut holds_exefs = false;
                for &child in siblings {
                    if (child as usize) >= self.folders.len() {
                        continue;
                    }
                    if child == exefs {
                        holds_exefs = true;
                    } else {
                        stack.push(child);
                    }
                }
                if !holds_exefs {
                    continue;
                }
                found_parent = true;
                let (parent_ambiguous, found) = sibling_romfs(siblings);
                let Some(found) = found.filter(|_| !parent_ambiguous) else {
                    ambiguous = true;
                    continue;
                };
                match resolved {
                    None => resolved = Some(found),
                    Some(prev) if prev != found => ambiguous = true,
                    Some(_) => {}
                }
            }
            if found_parent
                && !ambiguous
                && let Some(romfs) = resolved
            {
                updates.push((package, romfs));
            }
        }
        for (package, romfs) in updates {
            self.packages[package].romfs = romfs;
        }
    }

    fn children(&self, folder: u32) -> &[u32] {
        &self.children[self.folders[folder as usize].children.clone()]
    }

    /// Refuses folders that are inside themselves, or too deep.
    fn check_folders(&self) -> Result<()> {
        // How many folders are inside each other from this one on, or 0 while that is not known.
        let mut heights = vec![0usize; self.folders.len()];
        let mut open = vec![false; self.folders.len()];
        for start in 0..self.folders.len() as u32 {
            let mut path = Vec::new();
            if heights[start as usize] == 0 {
                path.push((start, 0, 1));
                open[start as usize] = true;
            }
            while let Some((folder, next, height)) = path.last_mut() {
                let Some(&child) = self.children(*folder).get(*next) else {
                    let (folder, height) = (*folder as usize, *height);
                    (heights[folder], open[folder]) = (height, false);
                    path.pop();
                    if let Some((_, _, above)) = path.last_mut() {
                        *above = (height + 1).max(*above);
                    }
                    continue;
                };
                *next += 1;
                let Some(&known) = heights.get(child as usize) else { continue };
                check(!open[child as usize], "a folder that is inside itself")?;
                *height = (known + 1).max(*height);
                check(path.len() + known.max(1) <= MAX_DEPTH, "folders that are too deep")?;
                if known == 0 {
                    open[child as usize] = true;
                    path.push((child, 0, 1));
                }
            }
        }
        Ok(())
    }

    /// The bytes of a file.
    fn source(&self, index: u32) -> File {
        let Entry { size, stored, packed, .. } = &self.entries[index as usize];
        let (size, stored, file) = (*size, stored.clone(), self.file.clone());
        if *packed && size != 0 {
            Arc::new(Packed { shared: self.decoders.clone(), index, file, stored, size })
        } else {
            Arc::new(Raw { file, at: stored.start, size })
        }
    }

    /// All files in a folder and in those inside it.
    fn tree(&self, folder: u32) -> Result<FileTree> {
        let mut files = BTreeMap::new();
        if folder == NONE {
            return Ok(FileTree(files));
        }
        let mut open = vec![(folder, String::new())];
        let mut nodes = 0;
        while let Some((folder, path)) = open.pop() {
            nodes += self.children(folder).len();
            if nodes > MAX_NODES {
                return Err(Fault::TooLarge("it has too many files"));
            }
            for &child in self.children(folder) {
                let file = child.checked_sub(self.folders.len() as u32);
                let name = match file {
                    Some(file) => &self.entries[file as usize].name,
                    None => &self.folders[child as usize].name,
                };
                let good = !name.is_empty() && !name.contains(['/', '\\', '\0']);
                check(good && name != "." && name != "..", "a name that is no file's")?;
                let path = format!("{path}{name}");
                match file {
                    Some(file) => {
                        let twice = files.insert(path, self.source(file)).is_some();
                        check(!twice, "two files with one name")?;
                    }
                    None => open.push((child, path + "/")),
                }
            }
        }
        Ok(FileTree(files))
    }

    /// The folder at `path` in a package.
    fn folder(&self, package: usize, path: &str) -> Option<u32> {
        path.split('/').try_fold(self.packages[package].root, |folder, name| {
            let children = || {
                let folders = self.children(folder).iter().copied();
                folders.filter_map(|child| Some((child, &self.folders.get(child as usize)?.name)))
            };
            let same = children().find(|(_, other)| *other == name);
            same.or_else(|| children().find(|(_, other)| other.eq_ignore_ascii_case(name)))
                .map(|(child, _)| child)
        })
    }

    /// A folder with a program, when that is one: its files and its metadata.
    fn program(&self, folder: u32) -> Result<Option<(FileTree, Npdm)>> {
        let exefs = self.tree(folder)?;
        let Some(npdm) = exefs.get("main.npdm") else { return Ok(None) };
        if exefs.get("main").is_none() {
            return Ok(None);
        }
        if npdm.size() > MAX_NPDM {
            return Err(Fault::TooLarge("its main.npdm"));
        }
        let npdm = Npdm::parse(&exefs.read("main.npdm")?)?;
        Ok(Some((exefs, npdm)))
    }

    fn of_kind(&self, kind: u8) -> impl DoubleEndedIterator<Item = usize> {
        (0..self.packages.len()).filter(move |&i| self.packages[i].kind == kind)
    }

    /// The newest update. Of two with the same version it is the first.
    fn update(&self) -> Option<usize> {
        self.of_kind(UPDATE).rev().max_by_key(|&i| self.packages[i].version)
    }

    /// Finds the program for the Switch 2 (upstream `SelectProgram`): the newest update's, or one that the update has beside that
    /// for the first Switch, or the game's own.
    fn choose(&self) -> Result<Program> {
        let first = self.of_kind(BASE).next();
        let mut base = None;
        let mut older = false;
        for i in self.of_kind(BASE) {
            let Some((exefs, npdm)) = self.program(self.packages[i].exefs)? else { continue };
            older |= !npdm.switch_2;
            let belongs =
                first.is_some_and(|f| i == f || belong(self.packages[f].id, npdm.program_id));
            if npdm.switch_2 && belongs {
                base = Some(Program { package: i, exefs, id: npdm.program_id, romfs: None });
                break;
            }
        }
        // The titles that an update can be for.
        let known = base.as_ref().map(|base| base.id).or(first.map(|i| self.packages[i].id));
        let matches = |id: u64| {
            known.is_none_or(|known| {
                known == 0 || known == id || (base.is_none() && belong(known, id))
            })
        };
        if let Some(package) = self.update() {
            let own = self.packages[package].exefs;
            let inside = EDITIONS.map(|path| {
                let exefs = self.folder(package, &format!("{path}/exefs"))?;
                Some((exefs, self.folder(package, &format!("{path}/romfs"))))
            });
            // A package can name such a folder as its program too.
            let beside = inside.iter().flatten().find(|(exefs, _)| *exefs == own);
            let own = (own, beside.and_then(|(_, romfs)| *romfs));
            for (exefs, romfs) in [own].into_iter().chain(inside.into_iter().flatten()) {
                let Some((exefs, npdm)) = self.program(exefs)? else { continue };
                older |= !npdm.switch_2;
                if npdm.switch_2 {
                    check(matches(npdm.program_id), "its update is of another game")?;
                    return Ok(Program { package, exefs, id: npdm.program_id, romfs });
                }
            }
        }
        base.ok_or(Fault::Unsupported(if older {
            "it is a game for the first Switch, and nx2emu runs those of the Switch 2 only"
        } else {
            "it has no program (no exefs folder with a main and a main.npdm)"
        }))
    }

    /// The add-on that turns a game for the first Switch into one for the Switch 2, with the newest version.
    fn upgrade(&self, program: u64) -> Result<Option<FileTree>> {
        let own = application(program);
        let older = first_switch(own);
        let add_ons = older + 0x1000..older + 0x2000;
        let mut packs: Vec<usize> = self
            .of_kind(ADD_ON)
            .filter(|&i| older != own && add_ons.contains(&self.packages[i].id))
            .collect();
        packs.sort_by_key(|&i| std::cmp::Reverse(self.packages[i].version));
        for pack in packs {
            let files = self.tree(self.packages[pack].romfs)?;
            let marked = files.0.keys().any(|path| {
                let name = path.rsplit('/').next();
                path == "System/AoCUpgradeVersion.txt"
                    || name.is_some_and(|name| name.contains(".Nin_Ounce"))
            });
            if marked {
                return Ok(Some(files));
            }
        }
        Ok(None)
    }

    /// The game's data: that of the game, the update, the upgrade and the program itself, each over the ones before.
    fn romfs(&self, program: &Program) -> Result<FileTree> {
        let own = |i: &usize| *i == program.package;
        let same = |i: &usize| self.packages[*i].id == program.id;
        let base = self.of_kind(BASE).find(own);
        let base = base.or_else(|| self.of_kind(BASE).find(same));
        let base = base.or_else(|| self.of_kind(BASE).next());
        // Not the update of another game that is in the file too.
        let update = self.update().filter(|&update| {
            let id = self.packages[update].id;
            let mut others = self.of_kind(BASE).filter(|i| Some(*i) != base);
            update == program.package
                || id == program.id
                || others.all(|i| self.packages[i].id != id)
        });
        let mut files = FileTree::default();
        for package in [base, update].into_iter().flatten() {
            files.0.extend(self.tree(self.packages[package].romfs)?.0);
        }
        files.0.extend(self.upgrade(program.id)?.unwrap_or_default().0);
        files.0.extend(self.tree(program.romfs.unwrap_or(NONE))?.0);
        for path in files.0.keys() {
            let inside = format!("{path}/");
            let next = files.0.range(inside.clone()..).next();
            let both = next.is_some_and(|(next, _)| next.starts_with(&inside));
            check(!both, "a file and a folder with one name")?;
        }
        Ok(files)
    }

    /// Sibling programs' RomFS trees indexed by program offset (1..=255), matching upstream `loader/nup.cpp`.
    fn sibling_romfs(&self, program: &Program) -> Result<BTreeMap<u8, FileTree>> {
        let app_base = application(program.id);
        let switch1_base = first_switch(app_base);
        let own_base = self
            .of_kind(BASE)
            .find(|&i| i == program.package)
            .or_else(|| self.of_kind(BASE).find(|&i| self.packages[i].id == program.id))
            .or_else(|| self.of_kind(BASE).next());
        let mut siblings = BTreeMap::new();
        for i in self.of_kind(BASE) {
            if i == program.package || Some(i) == own_base {
                continue;
            }
            let pkg = &self.packages[i];
            let pkg_base = application(pkg.id);
            if pkg_base != app_base && pkg_base != switch1_base {
                continue;
            }
            let offset = pkg.id.saturating_sub(pkg_base);
            if offset == 0 || offset > 0xff {
                continue;
            }
            let index = offset as u8;
            if siblings.contains_key(&index) {
                continue;
            }
            let mapped_id = app_base.wrapping_add(offset);
            let mut files = self.tree(pkg.romfs)?;
            let sibling_update = self
                .of_kind(UPDATE)
                .filter(|&u| {
                    u != program.package
                        && (self.packages[u].id == pkg.id || self.packages[u].id == mapped_id)
                })
                .max_by_key(|&u| self.packages[u].version);
            if let Some(u) = sibling_update {
                files.0.extend(self.tree(self.packages[u].romfs)?.0);
            }
            if !files.0.is_empty() {
                siblings.insert(index, files);
            }
        }
        Ok(siblings)
    }

    /// The game with the newest update that the container holds.
    pub fn title(self) -> Result<Title> {
        let program = self.choose()?;
        let romfs = self.romfs(&program)?;
        let program_romfs = self.sibling_romfs(&program)?;
        let package = &self.packages[program.package];
        let base = self.of_kind(BASE).next().map(|i| &self.packages[i]);
        // The started package's control data counts first, and the game's names and icons.
        let metas = || [Some(package), base].into_iter().flatten().map(|package| &package.meta);
        let reversed = || metas().rev();
        let name = reversed().map(Meta::name).find(|name| !name.is_empty()).unwrap_or_default();
        let publisher = reversed().map(|meta| meta.publisher.as_str());
        let mut control = BTreeMap::new();
        if let Some(meta) = metas().find(|meta| !meta.nacp.is_empty()) {
            control.insert("control.nacp".to_owned(), Arc::new(meta.nacp.clone()) as File);
        }
        if let Some(meta) = reversed().find(|meta| !meta.icons.is_empty()) {
            for (name, icon) in &meta.icons {
                control.insert(name.clone(), Arc::new(icon.clone()));
            }
        }
        Ok(Title {
            program_id: program.id,
            version: package.version,
            name: name.to_owned(),
            publisher: publisher.clone().find(|name| !name.is_empty()).unwrap_or_default().into(),
            display_version: package.meta.display_version(package.version),
            exefs: program.exefs,
            romfs,
            program_romfs,
            control: FileTree(control),
        })
    }

    /// Reads every file and checks it.
    pub fn verify(&self) -> Result<()> {
        let mut buffer = vec![0; 1 << 20];
        for (index, entry) in (0..).zip(&self.entries) {
            let mut file = Extent { file: self.source(index), at: 0, end: entry.size };
            let mut hash = Sha256::new();
            loop {
                let count = io::Read::read(&mut file, &mut buffer)?;
                if count == 0 {
                    break;
                }
                hash.update(&buffer[..count]);
            }
            let same = hash.finalize().as_slice() == entry.digest;
            check(same, "the checksum of a file does not match")?;
        }
        Ok(())
    }
}

/// A file that is stored as it is.
struct Raw {
    file: File,
    at: u64,
    size: u64,
}

impl Source for Raw {
    fn size(&self) -> u64 {
        self.size
    }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        if offset.checked_add(out.len() as u64).is_none_or(|end| end > self.size) {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.file.read_at(self.at + offset, out)
    }
}
