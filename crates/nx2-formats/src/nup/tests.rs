//! Containers that are made here, after the cases (upstream reference)'s `nup_validation.cpp`, `nup_zstd_read.cpp` and `nup_metadata.cpp`.

use ruzstd::encoding::{CompressionLevel, compress_to_vec};

use super::*;

const SWITCH_2: u64 = 0x0400_1234_5678_0000;

/// A file or a folder of a container that is made.
enum Node {
    File(&'static str, Vec<u8>),
    Packed(&'static str, u64, Vec<u8>),
    Folder(&'static str, Vec<Node>),
}
use Node::{File as F, Folder as D, Packed as P};

struct Made {
    id: u64,
    version: u32,
    kind: u8,
    nodes: Vec<Node>,
    /// The folder with the program, from the package's root.
    exefs: &'static str,
    meta: Vec<u8>,
}

impl Made {
    fn new(id: u64, version: u32, kind: u8, nodes: Vec<Node>) -> Self {
        Self { id, version, kind, nodes, exefs: "exefs", meta: Vec::new() }
    }
}

/// The parts of a table of contents.
#[derive(Default)]
struct Tables {
    folders: Vec<[u32; 6]>,
    files: Vec<[u8; FILE as usize]>,
    children: Vec<u32>,
    names: Vec<u8>,
    data: Vec<u8>,
}

/// Files have this added to their number until the number of folders is known.
const IS_FILE: u32 = 1 << 31;

fn put(row: &mut [u8], at: usize, value: &[u8]) {
    row[at..at + value.len()].copy_from_slice(value);
}

impl Tables {
    fn name(&mut self, name: &str) -> (u32, u32) {
        let at = self.names.len() as u32;
        self.names.extend(name.as_bytes());
        (at, name.len() as u32)
    }

    /// Puts bytes where only the start of the data is missing.
    fn store(&mut self, bytes: &[u8]) -> u64 {
        self.data.resize(self.data.len().next_multiple_of(16), 0);
        let at = self.data.len() as u64;
        self.data.extend(bytes);
        at
    }

    fn file(&mut self, name: &str, size: u64, stored: &[u8], codec: u8, plain: &[u8]) -> u32 {
        let (at, len) = self.name(name);
        let mut row = [0; FILE as usize];
        put(&mut row, 0, &at.to_le_bytes());
        put(&mut row, 4, &len.to_le_bytes());
        put(&mut row, 8, &size.to_le_bytes());
        if size != 0 {
            let place = self.store(stored);
            put(&mut row, 0x10, &place.to_le_bytes());
            put(&mut row, 0x18, &(stored.len() as u64).to_le_bytes());
        }
        put(&mut row, 0x20, &Sha256::digest(plain));
        row[0x40] = codec;
        self.files.push(row);
        IS_FILE | (self.files.len() - 1) as u32
    }

    fn folder(&mut self, name: &str, nodes: &[Node]) -> u32 {
        let number = self.folders.len();
        let (at, len) = self.name(name);
        self.folders.push([at, len, 0, 0, 0, 0]);
        let children: Vec<u32> = nodes
            .iter()
            .map(|node| match node {
                F(name, bytes) => self.file(name, bytes.len() as u64, bytes, 0, bytes),
                P(name, size, bytes) => self.file(name, *size, bytes, 1, b""),
                D(name, nodes) => self.folder(name, nodes),
            })
            .collect();
        self.folders[number][2] = self.children.len() as u32;
        self.folders[number][3] = children.len() as u32;
        self.children.extend(children);
        number as u32
    }

    fn find(&self, root: u32, path: &str) -> u32 {
        path.split('/').fold(root, |folder, name| {
            if folder == NONE {
                return NONE;
            }
            let [_, _, first, count, ..] = self.folders[folder as usize];
            let children = &self.children[first as usize..(first + count) as usize];
            let found = children.iter().find(|&&child| {
                self.folders.get(child as usize).is_some_and(|row| {
                    &self.names[row[0] as usize..(row[0] + row[1]) as usize] == name.as_bytes()
                })
            });
            found.copied().unwrap_or(NONE)
        })
    }
}

fn container(made: &[Made]) -> Vec<u8> {
    let mut tables = Tables::default();
    let packages: Vec<_> = made
        .iter()
        .map(|package| {
            let root = tables.folder("", &package.nodes);
            let meta = tables.store(&package.meta);
            (root, tables.find(root, package.exefs), tables.find(root, "romfs"), meta)
        })
        .collect();
    let folders = tables.folders.len() as u32;
    let names_at = TABLE_HEADER
        + made.len() as u64 * PACKAGE
        + u64::from(folders) * FOLDER
        + tables.files.len() as u64 * FILE
        + tables.children.len() as u64 * 4;
    let data_at = (HEADER + names_at + tables.names.len() as u64).next_multiple_of(16);

    let mut toc = b"TOC\x01".to_vec();
    toc.extend((made.len() as u32).to_le_bytes());
    for value in [folders.into(), tables.files.len() as u64, names_at, tables.names.len() as u64, 0]
    {
        toc.extend(value.to_le_bytes());
    }
    for (package, (root, exefs, romfs, meta)) in made.iter().zip(packages) {
        let mut row = [0; PACKAGE as usize];
        put(&mut row, 0, &package.id.to_le_bytes());
        for (at, value) in [(8, root), (0xc, exefs), (0x10, romfs), (0x14, package.version)] {
            put(&mut row, at, &value.to_le_bytes());
        }
        row[0x18] = package.kind;
        put(&mut row, 0x20, &(data_at + meta).to_le_bytes());
        put(&mut row, 0x28, &(package.meta.len() as u32).to_le_bytes());
        toc.extend(row);
    }
    toc.extend(tables.folders.iter().flatten().flat_map(|value| value.to_le_bytes()));
    for mut row in tables.files {
        if row[8..0x10] != [0; 8] {
            let at = u64::from_le_bytes(row[0x10..0x18].try_into().unwrap());
            put(&mut row, 0x10, &(data_at + at).to_le_bytes());
        }
        toc.extend(row);
    }
    for child in tables.children {
        let child = if child & IS_FILE != 0 { (child ^ IS_FILE) + folders } else { child };
        toc.extend(child.to_le_bytes());
    }
    toc.extend(tables.names);

    let mut file = vec![0; HEADER as usize];
    file.extend(&toc);
    file.resize(data_at as usize, 0);
    file.extend(tables.data);
    let size = file.len() as u64;
    put(&mut file, 0, &MAGIC);
    put(&mut file, 4, &(HEADER as u16).to_le_bytes());
    for (at, value) in [(8, HEADER), (0x10, toc.len() as u64), (0x38, data_at), (0x40, size)] {
        put(&mut file, at, &value.to_le_bytes());
    }
    put(&mut file, 0x48, &(made.len() as u32).to_le_bytes());
    sign(&mut file);
    file
}

/// Makes the checksum of the table of contents right again.
fn sign(file: &mut [u8]) {
    let len = u64::from_le_bytes(file[0x10..0x18].try_into().unwrap()) as usize;
    let digest = Sha256::digest(&file[HEADER as usize..][..len]);
    put(file, 0x18, &digest);
}

fn open(file: Vec<u8>) -> Result<Archive> {
    Archive::open(Arc::new(file))
}

fn title(made: &[Made]) -> Result<Title> {
    open(container(made))?.title()
}

fn why<T>(result: Result<T>) -> String {
    result.err().expect("it is refused").to_string()
}

/// A `main.npdm` with as little as is read, of a program for either console.
fn npdm(id: u64) -> Vec<u8> {
    let signature = if id >> 56 == 4 { 0x300 } else { 0x200 };
    let (acid, aci) = (0x80, 0x80 + signature + 0x40);
    let mut bytes = vec![0; aci + 0x60];
    put(&mut bytes, 0, b"META");
    bytes[0xc] = 7;
    put(&mut bytes, 0x70, &(aci as u32).to_le_bytes());
    put(&mut bytes, 0x78, &(acid as u32).to_le_bytes());
    put(&mut bytes, acid + signature, b"ACID");
    put(&mut bytes, aci, b"ACI0");
    put(&mut bytes, aci + 0x10, &id.to_le_bytes());
    for at in [0x20, 0x28, 0x30] {
        put(&mut bytes, aci + at, &0x40u32.to_le_bytes());
    }
    bytes
}

/// A program whose `main` is `mark`.
fn exefs(id: u64, mark: &str) -> Node {
    D("exefs", vec![F("main", mark.into()), F("main.npdm", npdm(id))])
}

fn romfs(files: &[(&'static str, &str)]) -> Node {
    D("romfs", files.iter().map(|(name, text)| F(name, (*text).into())).collect())
}

fn game() -> Made {
    let data = D("romfs", vec![F("a", "game a".into()), D("b", vec![F("c", "game c".into())])]);
    Made::new(SWITCH_2, 0, BASE, vec![exefs(SWITCH_2, "game"), data])
}

fn read(tree: &FileTree, path: &str) -> String {
    String::from_utf8(tree.read(path).unwrap()).unwrap()
}

#[test]
fn the_newest_update_lies_over_its_game() {
    let update = |version, mark| {
        let data = D("romfs", vec![D("b", vec![F("c", mark), F("d", Vec::new())])]);
        Made::new(SWITCH_2, version, UPDATE, vec![exefs(SWITCH_2, "update"), data])
    };
    let alone = title(&[game()]).unwrap();
    assert_eq!((alone.program_id, alone.version), (SWITCH_2, 0));
    assert_eq!(read(&alone.exefs, "main"), "game");
    assert_eq!(read(&alone.romfs, "b/c"), "game c");

    let file = [update(3, "third".into()), game(), update(2, "second".into())];
    let title = title(&file).unwrap();
    assert_eq!((title.version, title.display_version.as_str()), (3, "0.0.3"));
    assert_eq!(read(&title.exefs, "main"), "update");
    let paths: Vec<_> = title.romfs.0.keys().map(String::as_str).collect();
    assert_eq!(paths, ["a", "b/c", "b/d"]);
    assert_eq!(read(&title.romfs, "a"), "game a");
    assert_eq!(read(&title.romfs, "b/c"), "third");
    assert_eq!(read(&title.romfs, "b/d"), "");
    open(container(&file)).unwrap().verify().unwrap();
}

#[test]
fn an_update_can_have_its_data_alone_or_its_program_alone() {
    let data = Made::new(SWITCH_2, 1, UPDATE, vec![romfs(&[("a", "update a")])]);
    let title = title(&[game(), data]).unwrap();
    assert_eq!(read(&title.exefs, "main"), "game");
    assert_eq!(read(&title.romfs, "a"), "update a");

    let program = Made::new(SWITCH_2, 1, UPDATE, vec![exefs(SWITCH_2, "update")]);
    let title = super::tests::title(&[game(), program]).unwrap();
    assert_eq!(read(&title.exefs, "main"), "update");
    assert_eq!(read(&title.romfs, "a"), "game a");
}

/// Games for the first Switch that an update, a second program or an add-on brings to the Switch 2.
#[test]
fn finds_the_program_for_the_switch_2() {
    let old = first_switch(SWITCH_2);
    let first = || {
        Made::new(old, 0, BASE, vec![exefs(old, "old"), romfs(&[("a", "old a"), ("b", "old b")])])
    };
    let refused = why(title(&[first()]));
    assert!(refused.contains("first Switch"), "{refused}");

    let new = edition(old);
    assert_eq!(new, SWITCH_2 + 1);
    let second = Made::new(new, 0, BASE, vec![exefs(new, "second"), romfs(&[("a", "second a")])]);
    let found = title(&[first(), second]).unwrap();
    assert_eq!((found.program_id, read(&found.exefs, "main")), (new, "second".into()));

    for (outer, inner) in
        [("program1", None), ("program", Some("1")), ("program", Some("program1"))]
    {
        let folders = || vec![exefs(new, "edition"), romfs(&[("a", "edition a")])];
        let inside = match inner {
            Some(inner) => D(outer, vec![D(inner, folders())]),
            None => D(outer, folders()),
        };
        let nodes = vec![exefs(old, "old update"), romfs(&[("b", "update b")]), inside];
        let add_on = romfs(&[("a", "pack a"), ("x.Nin_Ounce.bin", "")]);
        let pack = Made::new(old + 0x1001, 5, ADD_ON, vec![add_on]);
        let other = Made::new(old + 0x1002, 6, ADD_ON, vec![romfs(&[("b", "not for all")])]);
        let update = Made::new(old, 7, UPDATE, nodes);
        let found = title(&[first(), update, pack, other]).unwrap();
        assert_eq!((found.program_id, read(&found.exefs, "main")), (new, "edition".into()));
        assert_eq!(read(&found.romfs, "a"), "edition a");
        assert_eq!(read(&found.romfs, "b"), "update b");
        assert!(found.romfs.get("x.Nin_Ounce.bin").is_some());
    }

    let strange = Made::new(9, 1, UPDATE, vec![exefs(0x0400_9999_0000_0000, "other")]);
    assert!(why(title(&[game(), strange])).contains("another game"));
    let add_on = Made::new(old + 0x1001, 0, ADD_ON, vec![romfs(&[("a", "")])]);
    assert!(why(title(&[add_on])).contains("no program"));
}

/// Changes numbers in the table of contents, whose checksum is right again after that.
fn changed(file: &[u8], changes: &[(u64, &[u8])]) -> Result<Archive> {
    let mut file = file.to_vec();
    for (at, value) in changes {
        put(&mut file, (HEADER + at) as usize, value);
    }
    sign(&mut file);
    open(file)
}

#[test]
fn refuses_tables_that_lie() {
    let good = container(&[game()]);
    let folders = TABLE_HEADER + PACKAGE;
    let files = folders + 4 * FOLDER;
    let most = u32::MAX.to_le_bytes();
    let wraps = (u64::MAX / FOLDER + 2).to_le_bytes();
    for (what, at, value) in [
        ("count of folders", 8, &wraps[..]),
        ("count of files", 0x10, &(u64::MAX / FILE + 2).to_le_bytes()),
        ("names", 0x20, &u64::MAX.to_le_bytes()),
        ("place of names", 0x18, &(u64::MAX - 3).to_le_bytes()),
        ("root", TABLE_HEADER + 8, &most),
        ("exefs", TABLE_HEADER + 0xc, &99u32.to_le_bytes()),
        ("kind", TABLE_HEADER + 0x18, &[3]),
        ("flags", TABLE_HEADER + 0x19, &[2]),
        ("folder's name", folders + 4, &most),
        ("folder's children", folders + 0xc, &most),
        ("file's name", files, &most),
        ("file's place", files + 0x10, &(u64::MAX - 15).to_le_bytes()),
        ("file's length", files + 0x18, &u64::MAX.to_le_bytes()),
        ("file without bytes", files + 8, &[0; 8]),
        ("codec", files + 0x40, &[2]),
        ("codec's flags", files + 0x41, &[1]),
        ("child", files + 4 * FILE, &most),
    ] {
        assert!(matches!(changed(&good, &[(at, value)]), Err(Fault::Damaged(_))), "{what}");
    }
    assert!((0..good.len()).all(|len| open(good[..len].to_vec()).is_err()));
    let mut other = good.clone();
    other[HEADER as usize + 9] ^= 1;
    assert!(why(open(other)).contains("checksum"));
    for (at, value) in [(8, u64::MAX), (0x10, u64::MAX), (0x38, u64::MAX - 15), (0x38, 1)] {
        let mut other = good.clone();
        put(&mut other, at, &value.to_le_bytes());
        assert!(open(other).is_err());
    }
}

#[test]
fn damage_anywhere_ends_without_a_panic() {
    let good = container(&[game(), Made { meta: field(5, b"A name"), ..game() }]);
    let toc = u64::from_le_bytes(good[0x10..0x18].try_into().unwrap());
    for at in 0..toc {
        for value in [0, 1, 0x7f, 0xff] {
            if let Ok(archive) = changed(&good, &[(at, &[value])]) {
                let _ = archive.verify();
                let _ = archive.title();
            }
        }
    }
}

/// Folders by their children, and no files.
fn folders(rows: &[&[u32]]) -> Vec<u8> {
    let nodes = rows.iter().map(|_| D("x", Vec::new())).collect();
    let all: usize = rows.iter().map(|row| row.len()).sum();
    // The root is made with a child for each row, and those are replaced.
    let mut file = container(&[Made::new(1, 0, BASE, nodes)]);
    let rows_at = (HEADER + TABLE_HEADER + PACKAGE) as usize;
    let children_at = rows_at + (rows.len() + 1) * FOLDER as usize;
    let mut children = Vec::new();
    let mut table = file[rows_at..children_at].to_vec();
    table[8..0x10].fill(0);
    for (i, row) in rows.iter().enumerate() {
        let at = (i + 1) * FOLDER as usize;
        put(&mut table, at + 8, &(children.len() as u32).to_le_bytes());
        put(&mut table, at + 0xc, &(row.len() as u32).to_le_bytes());
        children.extend(*row);
    }
    let old = rows.len();
    let bytes: Vec<u8> = children.iter().flat_map(|child: &u32| child.to_le_bytes()).collect();
    put(&mut file, rows_at, &table);
    file.splice(children_at..children_at + old * 4, bytes);
    let more = (all as i64 - old as i64) * 4;
    let grow = |file: &mut Vec<u8>, at: usize| {
        let value = i64::from_le_bytes(file[at..at + 8].try_into().unwrap()) + more;
        put(file, at, &value.to_le_bytes());
    };
    grow(&mut file, 0x10);
    grow(&mut file, HEADER as usize + 0x18);
    let table_end = HEADER + u64::from_le_bytes(file[0x10..0x18].try_into().unwrap());
    file.truncate(table_end as usize);
    file.resize(table_end.next_multiple_of(16) as usize, 0);
    let size = file.len() as u64;
    put(&mut file, 0x38, &size.to_le_bytes());
    put(&mut file, 0x40, &size.to_le_bytes());
    sign(&mut file);
    file
}

/// The rows of a chain of `count` folders, the first of which has number `from`.
fn chain(from: u32, count: u32) -> Vec<Vec<u32>> {
    let inner = (from + 1..from + count).map(|next| vec![next]);
    inner.chain([Vec::new()]).collect()
}

fn check_rows(rows: &[Vec<u32>]) -> Result<Archive> {
    open(folders(&rows.iter().map(Vec::as_slice).collect::<Vec<_>>()))
}

#[test]
fn folders_are_not_inside_themselves_and_not_too_deep() {
    assert!(why(check_rows(&[vec![1]])).contains("inside itself"));
    assert!(why(check_rows(&[vec![2], vec![3], vec![1]])).contains("inside itself"));
    // From no package, but still wrong.
    assert!(why(check_rows(&[vec![], vec![3], vec![2]])).contains("inside itself"));

    check_rows(&chain(1, 128)).unwrap();
    assert!(why(check_rows(&chain(1, 129))).contains("too deep"));
    // A folder in two places is right, also when the second one is the deeper one, but its depth counts there too.
    let shared = |above: u32| {
        let mut rows = chain(1, 100);
        rows.extend(chain(101, above));
        *rows.last_mut().unwrap() = vec![1];
        rows
    };
    check_rows(&shared(28)).unwrap();
    assert!(why(check_rows(&shared(29))).contains("too deep"));
}

/// Each folder is there twice in the one above it, so few bytes name more files than there is memory for.
#[test]
fn few_bytes_cannot_name_too_many_files() {
    let mut rows: Vec<Vec<u32>> = (2..=60).map(|next| vec![next, next]).collect();
    rows.push(Vec::new());
    let archive = check_rows(&rows).unwrap();
    assert!(matches!(archive.tree(1), Err(Fault::TooLarge(_))));
}

#[test]
fn names_that_are_no_files_and_names_twice_are_refused() {
    for name in ["", ".", "..", "a/b", "a\\b", "a\0"] {
        let data = D("romfs", vec![F(name, "x".into())]);
        let made = Made::new(SWITCH_2, 0, BASE, vec![exefs(SWITCH_2, "game"), data]);
        assert!(why(title(&[made])).contains("a name"), "{name:?}");
    }
    let twice = |second| {
        let data = D("romfs", vec![F("a", "x".into()), second]);
        why(title(&[Made::new(SWITCH_2, 0, BASE, vec![exefs(SWITCH_2, "game"), data])]))
    };
    assert!(twice(F("a", "y".into())).contains("one name"));
    assert!(twice(D("a", vec![F("b", "y".into())])).contains("one name"));
}

/// Bytes that are not all the same, and pack well.
fn sample(len: usize) -> Vec<u8> {
    (0..len as u32).flat_map(|i| (i / 7 * 0x0101).to_le_bytes()).take(len).collect()
}

fn pack(bytes: &[u8]) -> Vec<u8> {
    compress_to_vec(bytes, CompressionLevel::Fastest)
}

/// A container with one packed file, which is said to have `size` bytes.
fn packed(size: usize, frames: Vec<u8>) -> File {
    let made = Made::new(1, 0, BASE, vec![P("x", size as u64, frames)]);
    open(container(&[made])).unwrap().source(0)
}

#[test]
fn packed_files_are_read_at_any_place() {
    let bytes = sample(5_500_000);
    let mut frames = pack(&bytes[..3_000_000]);
    frames.extend(pack(&bytes[3_000_000..]));
    let file = packed(bytes.len(), frames);
    std::thread::scope(|scope| {
        for seed in 1..=4u64 {
            let (file, bytes) = (&file, &bytes);
            scope.spawn(move || {
                let mut random = seed;
                for _ in 0..40 {
                    random = random.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                    let at = (random >> 33) as usize % bytes.len();
                    let len = ((random >> 20) as usize % 1_500_000).min(bytes.len() - at);
                    let mut out = vec![0; len];
                    file.read_at(at as u64, &mut out).unwrap();
                    assert!(out == bytes[at..at + len], "{len} bytes at {at}");
                }
            });
        }
    });
    assert!(file.read_at(bytes.len() as u64, &mut [0]).is_err());
    assert!(file.read_at(u64::MAX, &mut [0]).is_err());
}

#[test]
fn packed_files_that_lie_are_refused_when_they_are_read() {
    let bytes = sample(300_000);
    let frames = pack(&bytes);
    let whole = |size: usize, frames: &[u8]| {
        let mut out = vec![0; size];
        packed(size, frames.to_vec()).read_at(0, &mut out).map(|()| out)
    };
    assert!(whole(bytes.len(), &frames).unwrap() == bytes);
    assert!(whole(bytes.len() + 1, &frames).is_err());
    assert!(whole(bytes.len() - 1, &frames).is_err());
    assert!(whole(1 << 17, &frames).is_err());
    assert!(whole(bytes.len(), &frames[..frames.len() / 2]).is_err());
    assert!(whole(bytes.len(), &frames[1..]).is_err());
    // A window of 256 MiB, then one of 128 MiB, each with one block of a repeated byte.
    let frame = |window| [&[0x28, 0xb5, 0x2f, 0xfd, 0, window][..], &[0x23, 0, 0, b'a']].concat();
    assert!(whole(4, &frame(18 << 3)).is_err());
    assert_eq!(whole(4, &frame(17 << 3)).unwrap(), b"aaaa");
}

fn field(number: u16, bytes: &[u8]) -> Vec<u8> {
    let mut all = u32::from(number).to_le_bytes().to_vec();
    all.extend((bytes.len() as u32).to_le_bytes());
    all.extend(bytes);
    all
}

fn languages(rows: &[(&str, &[u8])]) -> Vec<u8> {
    let row = |(tag, bytes): &(&str, &[u8])| {
        let len = (bytes.len() as u32).to_le_bytes();
        [&[tag.len() as u8][..], tag.as_bytes(), &len, bytes].concat()
    };
    rows.iter().flat_map(row).collect()
}

const ICON: &[u8] = b"\xff\xd8 an icon";

fn nacp(version: &str) -> Vec<u8> {
    let mut bytes = vec![0; 0x4000];
    put(&mut bytes, 0x3060, version.as_bytes());
    bytes
}

/// Names, icons and control data, with all numbers `low` too low.
fn meta(low: u16) -> Vec<u8> {
    let names = languages(&[("ja", "名".as_bytes()), ("en-us", b"English")]);
    let icons = languages(&[("ja", b"\xff\xd8ja")]);
    [
        field(1 - low, b"META"),
        field(2 - low, &nacp("1.2")),
        field(3 - low, ICON),
        field(5 - low, b"Title"),
        field(6 - low, b"Publisher"),
        field(9 - low, &names),
        field(10, &icons),
    ]
    .concat()
}

#[test]
fn names_and_icons_with_both_ways_to_number_them() {
    for low in [0, 1] {
        let title = title(&[Made { meta: meta(low), ..game() }]).unwrap();
        assert_eq!((title.name.as_str(), title.publisher.as_str()), ("English", "Publisher"));
        assert_eq!(title.display_version, "1.2");
        let control: Vec<_> = title.control.0.keys().map(String::as_str).collect();
        assert_eq!(control, ["control.nacp", "icon.dat", "icon_Japanese.dat"]);
        assert_eq!(title.control.read("icon.dat").unwrap(), ICON);
    }
    // Without control data an icon or a text in the build ID's place shows it.
    for shows in [field(2, ICON), field(7, b"a source")] {
        let bytes = [field(4, b"Title"), shows].concat();
        assert_eq!(Meta::parse(&bytes).unwrap().name(), "Title");
    }
    for right in [field(3, ICON), field(7, &[7; 32]), field(7, b"cut\0"), Vec::new()] {
        let bytes = [field(4, b"9.9"), field(5, b"Title"), right].concat();
        let meta = Meta::parse(&bytes).unwrap();
        assert_eq!((meta.name(), meta.display_version(1).as_str()), ("Title", "9.9"));
    }
    // Only the control data has its right number.
    let mut npdm = npdm(SWITCH_2);
    npdm.resize(0x500, 0);
    let mixed = [
        field(0, &npdm),
        field(2, &nacp("3.0")),
        field(4, b"Title"),
        field(6, &[7; 32]),
        field(7, b"a source"),
    ]
    .concat();
    let meta = Meta::parse(&mixed).unwrap();
    assert_eq!((meta.name(), meta.display_version(1).as_str()), ("Title", "3.0"));
}

#[test]
fn an_update_has_the_games_name_and_its_own_version() {
    let own = [field(2, &nacp("2.0")), field(5, b"Not this")].concat();
    let nodes = vec![exefs(SWITCH_2, "update")];
    let update = Made { meta: own, ..Made::new(SWITCH_2, 1 << 16, UPDATE, nodes) };
    let title = title(&[Made { meta: meta(0), ..game() }, update]).unwrap();
    assert_eq!((title.name.as_str(), title.display_version.as_str()), ("English", "2.0"));
    assert_eq!(title.control.read("control.nacp").unwrap(), nacp("2.0"));
    assert_eq!(title.control.read("icon.dat").unwrap(), ICON);
}

#[test]
fn fields_that_are_cut_short_are_refused() {
    let good = meta(0);
    let cut = |len: usize| Meta::parse(&good[..len]);
    assert!(cut(good.len() - 1).is_err());
    assert!(cut(9).is_err());
    for names in [&[5][..], &[1, b'e', 9, 0, 0, 0], &[1, b'e', 0xff, 0xff, 0xff, 0xff]] {
        assert!(Meta::parse(&field(9, names)).is_err());
    }
    // A place outside the file is no error: names and icons are not needed to play.
    let file = container(&[Made { meta: good, ..game() }]);
    let archive = changed(&file, &[(TABLE_HEADER + 0x20, &(u64::MAX - 3).to_le_bytes())]).unwrap();
    assert_eq!(archive.title().unwrap().name, "");
}

#[test]
fn base_package_without_romfs_record_mounts_sibling_romfs_beside_exefs() {
    let nodes = vec![D(
        "program",
        vec![D(
            "1",
            vec![
                exefs(SWITCH_2, "base"),
                D("romfs", vec![F("data.bin", b"from-sibling".to_vec())]),
            ],
        )],
    )];
    let pkg = Made { exefs: "program/1/exefs", ..Made::new(SWITCH_2, 0, BASE, nodes) };
    let archive = open(container(&[pkg])).unwrap();
    let title = archive.title().unwrap();
    assert_eq!(title.romfs.read("data.bin").unwrap(), b"from-sibling");
}

#[test]
fn base_package_sibling_romfs_prefers_exact_lowercase_name() {
    let nodes = vec![D(
        "program",
        vec![D(
            "1",
            vec![
                exefs(SWITCH_2, "base"),
                D("ROMFS", vec![F("which.txt", b"upper".to_vec())]),
                D("romfs", vec![F("which.txt", b"exact".to_vec())]),
            ],
        )],
    )];
    let pkg = Made { exefs: "program/1/exefs", ..Made::new(SWITCH_2, 0, BASE, nodes) };
    let archive = open(container(&[pkg])).unwrap();
    let title = archive.title().unwrap();
    assert_eq!(title.romfs.read("which.txt").unwrap(), b"exact");
}

#[test]
fn base_package_sibling_romfs_ignores_ambiguous_case_variants() {
    let nodes = vec![D(
        "program",
        vec![D(
            "1",
            vec![
                exefs(SWITCH_2, "base"),
                D("ROMFS", vec![F("which.txt", b"upper".to_vec())]),
                D("RomFS", vec![F("which.txt", b"mixed".to_vec())]),
            ],
        )],
    )];
    let pkg = Made { exefs: "program/1/exefs", ..Made::new(SWITCH_2, 0, BASE, nodes) };
    let archive = open(container(&[pkg])).unwrap();
    let title = archive.title().unwrap();
    assert!(title.romfs.get("which.txt").is_none());
}
