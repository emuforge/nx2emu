//! The container against the reference fixtures, and against damage of every kind.

use std::path::PathBuf;

use sha2::{Digest, Sha256};

use super::*;
use crate::OpenError;

/// Fixtures that hold what they should. Those of nxformat are from its own list, as is the outcome.
const GOOD: [&str; 17] = [
    "appended_generation",
    "deleted_between_versions",
    "dlc_with_program",
    "empty_files",
    "interrupted_commit",
    "jpeg_icon",
    "lichii_synthetic",
    "localized_metadata_icons",
    "lost_header_page_0",
    "minimal_valid",
    "multiple_programs",
    "native_embedded_update",
    "native_external_base",
    "nested_vfs",
    "shared_snapshots",
    "standalone_update",
    "zstd_single",
];

/// Refused when they are opened.
const BAD: [&str; 12] = [
    "corrupted_hot_index",
    "corrupted_manifest",
    "cyclic_directory",
    "damaged_both_slots",
    "invalid_offsets",
    "invalid_path",
    "repeated_directory",
    "repeated_file",
    "slot_generation_conflict",
    "truncated_archive",
    "truncated_header_area",
    "unknown_mandatory_feature",
];

/// Refused when their data is read.
const BAD_DATA: [&str; 2] = ["corrupted_block_payload", "corrupted_orphan_block"];

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(format!("{name}.nx"))
}

fn bytes(name: &str) -> Vec<u8> {
    std::fs::read(path(name)).unwrap()
}

fn archive(bytes: Vec<u8>) -> Result<Archive> {
    Archive::open(Arc::new(bytes))
}

fn refusal(name: &str) -> String {
    let OpenError(why) = crate::open(&path(name)).err().unwrap();
    why
}

#[test]
fn accepts_and_refuses_the_same_fixtures_as_nxformat() {
    for name in GOOD {
        archive(bytes(name)).unwrap_or_else(|why| panic!("{name}: {why}")).verify().unwrap();
    }
    for name in BAD {
        assert!(archive(bytes(name)).is_err(), "{name}");
    }
    for name in BAD_DATA {
        let archive = archive(bytes(name)).unwrap_or_else(|why| panic!("{name}: {why}"));
        assert!(matches!(archive.verify(), Err(Fault::Damaged(_))), "{name}");
    }
    let here = std::fs::read_dir(path("x").parent().unwrap()).unwrap();
    let count = here.filter(|f| f.as_ref().unwrap().path().extension().unwrap() == "nx").count();
    assert_eq!(count, GOOD.len() + BAD.len() + BAD_DATA.len());
}

/// The bytes that the fixtures' generator makes, by its description.
fn generated(mut x: u64, count: usize) -> Vec<u8> {
    let next = |_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 32) as u8
    };
    (0..count).map(next).collect()
}

#[test]
fn starts_the_newest_update_with_its_own_files() {
    let title = crate::open(&path("lichii_synthetic")).unwrap();
    assert_eq!((title.program_id >> 16, title.version), (0x0100_1234_5678, 1));
    assert_eq!(title.romfs.read("shadowed.bin").unwrap(), b"update version");
    assert_eq!(title.romfs.read("added.bin").unwrap(), b"new in the update");
    assert_eq!(title.romfs.read("common.bin").unwrap(), b"base common data");
    assert!(title.exefs.get("main").is_some());
    let title = crate::open(&path("standalone_update")).unwrap();
    assert_eq!(title.version, 131_072);
}

#[test]
fn reads_any_part_of_packed_and_raw_files() {
    let title = crate::open(&path("lichii_synthetic")).unwrap();
    let period = generated(0x9e37_79b9_7f4a_7c15, 1021);
    let big: Vec<u8> = period.iter().copied().cycle().take((17 << 20) + 12345).collect();
    let random = generated(0x2545_f491_4f6c_dd1d, 160 * 1024 + 77);
    for (name, whole) in [("big.bin", big), ("random.bin", random)] {
        assert!(title.romfs.read(name).unwrap() == whole, "{name}");
        let file = title.romfs.get(name).unwrap();
        let end = whole.len();
        for from in [0, 1, 16383, 16384, 65535, 65536, 131_000, end - 3, end] {
            for len in [0, 1, 3, 16384, 16385, 100_000, 2 << 20] {
                let mut out = vec![0; len];
                let read = file.read_at(from as u64, &mut out);
                assert_eq!(read.is_ok(), from + len <= end, "{name} {from} {len}");
                assert!(read.is_err() || out == whole[from..from + len], "{name} {from} {len}");
            }
        }
        assert!(file.read_at(u64::MAX, &mut [0; 2]).is_err());
    }
}

#[test]
fn says_why_a_file_is_not_opened() {
    assert!(refusal("minimal_valid").contains("first Switch"));
    assert!(refusal("truncated_archive").contains("ends too early"));
    assert!(refusal("damaged_both_slots").contains("not a .nx or .nup file"));
}

/// The fixtures with package files are for the first Switch, so this makes one for the Switch 2 of each.
#[test]
fn refuses_package_files() {
    for name in ["native_external_base", "native_embedded_update"] {
        let mut bytes = bytes(name);
        let word =
            |bytes: &[u8], at: usize| u64::from_le_bytes(*bytes[at..].first_chunk().unwrap());
        let whole = |page: &usize| bytes[*page..].starts_with(MAGIC);
        let pages = [0, PAGE as usize].into_iter().filter(whole);
        let page = pages.max_by_key(|page| word(&bytes, page + 216)).unwrap();
        let catalog = word(&bytes, page + 24) as usize;
        let applications = catalog + word(&bytes, catalog + 48) as usize;
        let snapshots = catalog + word(&bytes, catalog + 64) as usize;
        bytes[applications + 8] = 2;
        seal(&mut bytes);
        // The platform is part of the number that stands for a version.
        let file: File = Arc::new(bytes.clone());
        let header = Header::read(&file, &bytes[page..page + PAGE as usize], file.size()).unwrap();
        let tables = header.tables(&file).unwrap();
        let blocks =
            Blocks::new(file, tables.index, header.blocks as u32, header.data.clone()).unwrap();
        let manifest = Manifest::parse(&tables.manifest, &blocks).unwrap();
        for (i, number) in manifest.numbers(&header.catalog).unwrap().into_iter().enumerate() {
            bytes[snapshots + i * 120 + 56..][..32].copy_from_slice(&number);
        }
        seal(&mut bytes);
        let why = archive(bytes).unwrap().title().err().unwrap().to_string();
        assert!(why.contains("package files (.nca)"), "{name}: {why}");
    }
}

/// Makes the checksums right again, so that a change is found by what it says.
fn seal(bytes: &mut [u8]) {
    let word =
        |bytes: &[u8], at: usize| u64::from_le_bytes(*bytes[at..].first_chunk().unwrap()) as usize;
    for page in [0, PAGE as usize] {
        if !bytes[page..].starts_with(MAGIC) {
            continue;
        }
        let part = |bytes: &[u8], at: usize| {
            let from = word(bytes, page + at);
            bytes.get(from..from.saturating_add(word(bytes, page + at + 8))).map(<[u8]>::to_vec)
        };
        for (field, digest) in [(24, 120), (72, 152)] {
            if let Some(table) = part(bytes, field) {
                bytes[page + digest..][..32].copy_from_slice(&Sha256::digest(table));
            }
        }
        let (at, count) = (word(bytes, page + 88), word(bytes, page + 96));
        let index = bytes.get(at..at.saturating_add(count.saturating_mul(24))).map(<[u8]>::to_vec);
        if let Some((mut index, checks)) = index.zip(part(bytes, 104)) {
            index.extend(checks);
            bytes[page + 184..][..32].copy_from_slice(&Sha256::digest(index));
        }
        let sum = crc32c::crc32c(&bytes[page..page + 252]);
        bytes[page + 252..][..4].copy_from_slice(&sum.to_le_bytes());
    }
}

/// Changes to all tables, with checksums that are right. Nothing may panic or take much memory, whatever is said.
#[test]
fn survives_tables_that_lie() {
    let mut random = 0x1234_5678_9abc_def1u64;
    let mut next = |below: usize| {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        (random >> 16) as usize % below
    };
    let (mut opened, mut refused) = (0, 0);
    for name in
        GOOD.into_iter().filter(|name| !["lichii_synthetic", "standalone_update"].contains(name))
    {
        let good = bytes(name);
        // Everything but the data: the two headers' fields, and the tables at the end.
        let tables = good.len().saturating_sub(4000).max(8192);
        for _ in 0..1500 {
            let mut bad = good.clone();
            for _ in 0..=next(2) {
                let at = match next(4) {
                    0 => next(256),
                    _ => tables + next(good.len() - tables),
                };
                let value: u64 = [0, 1, 0xff, 0xffff_ffff, u64::MAX, 1 << 31, 1 << 62][next(7)];
                let width = [1, 2, 4, 8][next(4)].min(bad.len() - at);
                bad[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);
            }
            seal(&mut bad);
            match archive(bad) {
                Ok(archive) => {
                    opened += 1;
                    let _ = archive.verify();
                    let _ = archive.title();
                }
                Err(_) => refused += 1,
            }
        }
    }
    assert!(opened > 100 && refused > 1000, "{opened} opened, {refused} refused");
}

#[test]
fn survives_being_cut_short() {
    let good = bytes("nested_vfs");
    for len in (0..good.len()).step_by(37) {
        assert!(archive(good[..len].to_vec()).is_err(), "{len}");
    }
}

#[test]
fn the_catalog_names_the_game_and_its_version() {
    let catalog = archive(bytes("native_embedded_update")).unwrap().catalog;
    let application = &catalog.applications[0];
    assert_eq!(application.title.as_deref(), Some("Synthetic Title"));
    assert_eq!(application.publisher.as_deref(), Some("NX tests"));
    let versions = catalog.snapshots.iter().map(|snapshot| snapshot.display_version.as_deref());
    assert!(versions.eq([Some("1.0"), Some("1.1")]));
}
