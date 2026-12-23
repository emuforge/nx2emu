//! The catalog: which applications, programs and versions a file holds, and where their metadata is.
//!
//! Everything in it is checked, used or not, so that a file is refused here when nxformat's reader refuses it.

use crate::bytes::{Fault, Fields, Result, check, end};

/// An index that points at nothing.
pub(super) const NONE: u32 = u32::MAX;

const PNG: u8 = 1 << 1;
const JPEG: u8 = 1 << 2;
const ICON: u8 = PNG | JPEG;
const NPDM: u8 = 1 << 3;
const NACP: u8 = 1 << 4;
const OPAQUE: u8 = 1 << 5;

/// One of a file's applications.
pub(super) struct Application {
    pub id: u64,
    /// 1 is the Switch and 2 the Switch 2.
    pub platform: u8,
    /// Whether it has a base, and whether it has add-ons.
    flags: u8,
    pub title: Option<String>,
    pub publisher: Option<String>,
    pub programs: Rows,
    pub snapshots: Rows,
    pub icon: u32,
    pub nacp: u32,
    /// Icons by language.
    pub localized: Vec<Localized>,
    metadata_snapshot: u32,
}

/// What an application has for one language.
pub(super) struct Localized {
    /// In lower case, as in `en-us`.
    pub language: String,
    pub icon: u32,
}

/// A run of rows of a table.
#[derive(Clone, Copy, Default)]
pub(super) struct Rows {
    pub first: u32,
    pub count: u32,
}

impl Rows {
    pub fn range(self) -> std::ops::Range<usize> {
        self.first as usize..self.first as usize + self.count as usize
    }
    fn holds(self, index: u32) -> bool {
        self.range().contains(&(index as usize))
    }
}

/// A program of an application.
pub(super) struct Program {
    pub id: u64,
    application: u32,
    /// 0 is the game itself.
    pub kind: u8,
    snapshots: Rows,
    npdm: u32,
}

/// A complete set of files: a base, an update that was applied to it, or an add-on.
pub(super) struct Snapshot {
    pub program: u32,
    pub application: u32,
    pub kind: u8,
    /// Its content number is that of an add-on.
    pub add_on_id: bool,
    pub version: u32,
    pub display_version: Option<String>,
    pub root: u32,
    pub logical_size: u64,
    pub content_id: [u8; 16],
    pub identity: [u8; 32],
    pub build_id: Option<[u8; 32]>,
    pub nacp: u32,
}

impl Snapshot {
    pub const BASE: u8 = 0;
    pub const ADD_ON: u8 = 2;
}

/// Files that are kept as they were, and that no program starts from.
pub(super) struct Resource {
    pub kind: u32,
    pub root: u32,
}

/// The parsed catalog.
#[derive(Default)]
pub(super) struct Catalog {
    pub applications: Vec<Application>,
    pub programs: Vec<Program>,
    pub snapshots: Vec<Snapshot>,
    pub resources: Vec<Resource>,
    pub media: MediaUses,
}

/// Who uses which media record, and as what.
#[derive(Default)]
pub(super) struct MediaUses(Vec<(u8, u32)>);

impl MediaUses {
    /// Notes a use. Every owner has to accept the record's type.
    fn note(&mut self, index: u32, types: u8) -> Result<()> {
        if index == NONE {
            return Ok(());
        }
        let (allowed, uses) = self
            .0
            .get_mut(index as usize)
            .ok_or(Fault::Damaged("a media record that is not there"))?;
        *allowed = if *uses == 0 { types } else { *allowed & types };
        *uses += 1;
        check(*allowed != 0, "a media record with two meanings")
    }
    /// Whether a record of this type fits its owners.
    pub fn fits(&self, index: usize, kind: u16) -> bool {
        self.0.get(index).is_some_and(|(allowed, uses)| {
            (1..=5).contains(&kind) && allowed & (1 << kind) != 0 && (kind <= 2 || *uses == 1)
        })
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

/// The strings of a catalog.
#[derive(Clone, Copy)]
struct Strings<'a>(Fields<'a>);

impl<'a> Strings<'a> {
    fn get(self, at: u32, len: u32, longest: u32) -> Result<Option<&'a str>> {
        if at == NONE {
            check(len == 0, "a string with a length and no place")?;
            return Ok(None);
        }
        check(len != 0 && len <= longest, "a string that is empty or too long")?;
        text(self.0.bytes(at.into(), len.into())?).map(Some)
    }
    fn language(self, at: u32, len: u32) -> Result<&'a str> {
        let tag = self.get(at, len, 63)?.ok_or(Fault::Damaged("a language without a name"))?;
        language(tag)
    }
}

/// UTF-8 without a NUL.
pub(super) fn text(bytes: &[u8]) -> Result<&str> {
    std::str::from_utf8(bytes)
        .ok()
        .filter(|text| !text.contains('\0'))
        .ok_or(Fault::Damaged("a name that is not text"))
}

/// A language tag in lower case.
fn language(tag: &str) -> Result<&str> {
    let good = tag.split('-').all(|part| {
        (1..=8).contains(&part.len())
            && part.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
    });
    check(good, "a language tag that is none")?;
    Ok(tag)
}

/// Rows in strictly rising order, by `key`.
struct Rising<K>(Option<K>);

impl<K: PartialOrd> Rising<K> {
    fn next(&mut self, key: K) -> Result<()> {
        check(self.0.as_ref().is_none_or(|last| *last < key), "a table that is not in order")?;
        self.0 = Some(key);
        Ok(())
    }
}

/// The next `count` rows of a table of `total`, which its owners share out in order.
fn share(next: &mut u32, first: u32, count: u32, total: u32) -> Result<Rows> {
    check(first == *next && count <= total - *next, "rows that are not shared out in order")?;
    *next += count;
    Ok(Rows { first, count })
}

fn some(id: [u8; 32]) -> Option<[u8; 32]> {
    (id != [0; 32]).then_some(id)
}

impl Catalog {
    /// Parses the catalog of a file with `media` records, of format 0.2 or 0.3.
    pub fn parse(bytes: &[u8], media: u32, minor: u16) -> Result<Self> {
        let all = Fields(bytes);
        let size = bytes.len() as u64;
        let header = "a catalog header that is wrong";
        check(all.bytes(0, 4)? == b"NXCT" && all.u16(4)? == 1 && all.u16(6)? == 128, header)?;
        check(all.u64(8)? == size && all.u32(16)? == 0 && all.u32(44)? == 0, header)?;
        all.zero(112, 16, header)?;
        // Applications, programs, snapshots, languages, dependencies and extensions.
        let mut counts = [0u32; 6];
        for (count, at) in counts.iter_mut().zip((20..).step_by(4)) {
            *count = all.u32(at)?;
        }
        let limits = [4096, 16384, 65536, 16384, 32768, 4096];
        if counts.iter().zip(limits).any(|(count, limit)| *count > limit) {
            return Err(Fault::TooLarge("its catalog has too many rows"));
        }
        check(counts[0] != 0 && counts[2] != 0, "a catalog with nothing in it")?;
        let mut cursor = 128;
        let mut tables = [Fields(&[]); 6];
        for (i, width) in [80u64, 64, 120, 24, 56, 32].into_iter().enumerate() {
            let at = all.u64(48 + i as u64 * 8)?;
            if counts[i] == 0 {
                check(at == 0, "an empty table with a place")?;
                continue;
            }
            cursor = all.padding(cursor, 8)?;
            check(at == cursor, "a catalog table that is not in its place")?;
            let len = u64::from(counts[i]) * width;
            tables[i] = all.part(at, len)?;
            cursor += len;
        }
        cursor = all.padding(cursor, 8)?;
        let (strings_at, strings_len) = (all.u64(96)?, all.u64(104)?);
        check(strings_at == cursor, "strings that are not in their place")?;
        let strings = Strings(all.part(strings_at, strings_len)?);
        cursor += strings_len;

        let mut catalog =
            Self { media: MediaUses(vec![(0, 0); media as usize]), ..Self::default() };
        catalog.applications(tables[0], tables[3], strings, counts)?;
        catalog.programs(tables[1], counts)?;
        catalog.snapshots(tables[2], strings, counts)?;
        catalog.associations()?;
        dependencies(tables[4], counts[4])?;
        catalog.extensions(all, tables[5], strings, counts[5], cursor)?;
        check((minor == 3) != catalog.resources.is_empty(), "a version that its contents deny")?;
        Ok(catalog)
    }

    fn applications(
        &mut self,
        table: Fields<'_>,
        languages: Fields<'_>,
        strings: Strings<'_>,
        counts: [u32; 6],
    ) -> Result<()> {
        let wrong = "an application that is wrong";
        let mut order = Rising(None);
        let (mut programs, mut snapshots, mut localized) = (0, 0, 0);
        for i in 0..u64::from(counts[0]) {
            let row = table.part(i * 80, 80)?;
            let (id, platform, flags) = (row.u64(0)?, row.u8(8)?, row.u8(9)?);
            check(id != 0 && platform <= 2 && flags & !3 == 0 && row.u16(10)? == 0, wrong)?;
            row.zero(72, 8, wrong)?;
            order.next((platform, id))?;
            let (first, count) = (row.u32(12)?, row.u32(16)?);
            let program_rows = if count == 0 {
                check(first == NONE, "no programs, and a place for them")?;
                Rows::default()
            } else {
                share(&mut programs, first, count, counts[1])?
            };
            check(row.u32(24)? != 0, "an application without a version")?;
            let snapshot_rows = share(&mut snapshots, row.u32(20)?, row.u32(24)?, counts[2])?;
            let title = strings.get(row.u32(28)?, row.u32(32)?, 4096)?;
            let publisher = strings.get(row.u32(36)?, row.u32(40)?, 4096)?;
            let (icon, nacp) = (row.u32(44)?, row.u32(56)?);
            self.media.note(icon, ICON)?;
            self.media.note(nacp, NACP)?;
            let language_rows = share(&mut localized, row.u32(48)?, row.u32(52)?, counts[3])?;
            let names = self.languages(languages, language_rows, strings)?;
            let (opaque_first, opaque) = (row.u32(60)?, row.u32(64)?);
            if opaque == 0 {
                check(matches!(opaque_first, 0 | NONE), "no opaque data, and a place for it")?;
            } else {
                let total = self.media.len() as u64;
                end(opaque_first.into(), opaque.into(), total)?;
                for index in opaque_first..opaque_first + opaque {
                    self.media.note(index, OPAQUE)?;
                }
            }
            // Metadata names the version it was taken from, and that version has some.
            let metadata_snapshot = row.u32(68)?;
            let any = title.is_some()
                || publisher.is_some()
                || icon != NONE
                || nacp != NONE
                || !names.is_empty()
                || opaque != 0;
            check(any == (metadata_snapshot != NONE), "metadata without its version")?;
            check(!any || snapshot_rows.holds(metadata_snapshot), "metadata of another game")?;
            for _ in snapshot_rows.range() {
                self.snapshots.push(Snapshot {
                    program: NONE,
                    application: i as u32,
                    kind: 0,
                    add_on_id: false,
                    version: 0,
                    display_version: None,
                    root: 0,
                    logical_size: 0,
                    content_id: [0; 16],
                    identity: [0; 32],
                    build_id: None,
                    nacp: NONE,
                });
            }
            self.applications.push(Application {
                id,
                platform,
                flags,
                title: title.map(str::to_owned),
                publisher: publisher.map(str::to_owned),
                programs: program_rows,
                snapshots: snapshot_rows,
                icon,
                nacp,
                localized: names,
                metadata_snapshot,
            });
        }
        let used = [programs, snapshots, localized];
        check(used == [counts[1], counts[2], counts[3]], "rows that belong to no application")
    }

    /// The languages of one application.
    fn languages(
        &mut self,
        table: Fields<'_>,
        rows: Rows,
        strings: Strings<'_>,
    ) -> Result<Vec<Localized>> {
        let mut order = Rising(None);
        let mut found = Vec::new();
        for i in rows.range() {
            let row = table.part(i as u64 * 24, 24)?;
            let tag = strings.language(row.u32(0)?, row.u32(4)?)?;
            order.next(tag)?;
            let title = strings.get(row.u32(8)?, row.u32(12)?, 4096)?;
            let icon = row.u32(16)?;
            check(
                row.u32(20)? == 0 && (title.is_some() || icon != NONE),
                "a language for nothing",
            )?;
            self.media.note(icon, ICON)?;
            found.push(Localized { language: tag.to_owned(), icon });
        }
        Ok(found)
    }

    fn programs(&mut self, table: Fields<'_>, counts: [u32; 6]) -> Result<()> {
        let wrong = "a program that is wrong";
        let mut order = Rising(None);
        for i in 0..u64::from(counts[1]) {
            let row = table.part(i * 64, 64)?;
            let (id, application, kind, flags) =
                (row.u64(0)?, row.u32(8)?, row.u8(12)?, row.u8(13)?);
            check(id != 0 && application < counts[0] && kind <= 2 && flags & !1 == 0, wrong)?;
            check(row.u16(14)? == 0 && row.u32(44)? == 0, wrong)?;
            row.zero(48, 16, wrong)?;
            check((flags & 1 != 0) == (row.array(16)? != [0u8; 16]), wrong)?;
            order.next((application, id))?;
            let (first, count, npdm) = (row.u32(32)?, row.u32(36)?, row.u32(40)?);
            check(count != 0, "a program without a version")?;
            end(first.into(), count.into(), counts[2].into())?;
            self.media.note(npdm, NPDM)?;
            check(npdm == NONE || count == 1, "one NPDM for several versions")?;
            let snapshots = Rows { first, count };
            self.programs.push(Program { id, application, kind, snapshots, npdm });
        }
        Ok(())
    }

    /// Fills in the snapshots, whose application is known.
    fn snapshots(
        &mut self,
        table: Fields<'_>,
        strings: Strings<'_>,
        counts: [u32; 6],
    ) -> Result<()> {
        let wrong = "a version that is wrong";
        let mut order = Rising(None);
        let mut dependencies = 0;
        for (i, snapshot) in self.snapshots.iter_mut().enumerate() {
            let row = table.part(i as u64 * 120, 120)?;
            let (program, kind, flags) = (row.u32(0)?, row.u8(4)?, row.u8(5)?);
            check(row.u16(6)? == 0 && kind <= 4 && flags & !3 == 0, wrong)?;
            let known =
                if program == NONE { kind == Snapshot::ADD_ON } else { program < counts[1] };
            check(known, "a version of no program")?;
            *snapshot = Snapshot {
                program,
                application: snapshot.application,
                kind,
                add_on_id: flags & 2 != 0,
                version: row.u32(8)?,
                display_version: strings.get(row.u32(24)?, row.u32(28)?, 256)?.map(str::to_owned),
                root: row.u32(12)?,
                logical_size: row.u64(16)?,
                content_id: row.array(32)?,
                identity: row.array(56)?,
                build_id: some(row.array(88)?),
                nacp: NONE,
            };
            check((flags & 1 != 0) == snapshot.build_id.is_some(), wrong)?;
            if snapshot.add_on_id {
                let (id, rest) = snapshot.content_id.split_at(8);
                check(program == NONE && id != [0; 8] && rest == [0; 8], wrong)?;
            }
            share(&mut dependencies, row.u32(48)?, row.u32(52)?, counts[4])?;
            // Without a program, a version comes after those that have one.
            let group = program.min(counts[1]);
            let id = snapshot.build_id.unwrap_or_default();
            let key =
                (snapshot.application, group, kind, snapshot.version, snapshot.content_id, id);
            order.next(key)?;
            check(snapshot.identity != [0; 32], wrong)?;
        }
        check(dependencies == counts[4], "dependencies of no version")?;
        let mut identities: Vec<_> = self.snapshots.iter().map(|s| s.identity).collect();
        identities.sort_unstable();
        check(identities.windows(2).all(|two| two[0] != two[1]), "two versions that are the same")
    }

    /// Checks that applications, programs and snapshots name each other.
    fn associations(&mut self) -> Result<()> {
        for (i, application) in self.applications.iter().enumerate() {
            let programs = &self.programs[application.programs.range()];
            let ours = programs.iter().all(|program| program.application as usize == i);
            check(ours, "a program of another application")?;
            let snapshots = &self.snapshots[application.snapshots.range()];
            // The order of the rows has put those without a program last.
            let ours = |s: &Snapshot| s.program == NONE || application.programs.holds(s.program);
            check(snapshots.iter().all(ours), "a version of another application")?;
            let has = |kind| u8::from(snapshots.iter().any(|s| s.kind == kind));
            let flags = has(Snapshot::BASE) | has(Snapshot::ADD_ON) << 1;
            check(application.flags == flags, "a base or an add-on that is not there")?;
        }
        for (i, program) in self.programs.iter().enumerate() {
            let ours = |s: &Snapshot| s.program as usize == i;
            // Rows are sorted by program within an application, so all of a program's are together.
            check(self.snapshots[program.snapshots.range()].iter().all(ours), "a version twice")?;
        }
        let owned: u64 = self.programs.iter().map(|p| u64::from(p.snapshots.count)).sum();
        let named = self.snapshots.iter().filter(|s| s.program != NONE).count();
        check(owned == named as u64, "a version that its program does not name")?;
        for application in &self.applications {
            if application.metadata_snapshot != NONE {
                let snapshot = &mut self.snapshots[application.metadata_snapshot as usize];
                check(snapshot.kind != Snapshot::ADD_ON, "metadata from an add-on")?;
                snapshot.nacp = application.nacp;
            }
        }
        Ok(())
    }

    fn extensions(
        &mut self,
        all: Fields<'_>,
        table: Fields<'_>,
        strings: Strings<'_>,
        count: u32,
        mut cursor: u64,
    ) -> Result<()> {
        let wrong = "an extension that is wrong";
        let mut order = Rising(None);
        for i in 0..u64::from(count) {
            let row = table.part(i * 32, 32)?;
            let (kind, flags, owner_kind, owner) =
                (row.u32(0)?, row.u32(4)?, row.u16(8)?, row.u32(12)?);
            let owners = match owner_kind {
                0 => check(owner == NONE, wrong).map(|()| 1),
                1 => Ok(self.applications.len()),
                2 => Ok(self.programs.len()),
                3 => Ok(self.snapshots.len()),
                _ => Err(Fault::Damaged(wrong)),
            }?;
            check(owner_kind == 0 || (owner as usize) < owners, wrong)?;
            check(flags & !1 == 0 && row.u16(10)? == 0, wrong)?;
            order.next((kind, owner_kind, owner))?;
            cursor = all.padding(cursor, 8)?;
            let (at, len) = (row.u64(16)?, row.u64(24)?);
            check(at == cursor, "an extension that is not in its place")?;
            let data = all.part(at, len)?;
            cursor += len;
            let known = matches!(kind, 0x1_0001..=0x1_0005 | 0x1_0008);
            if !known {
                if flags & 1 != 0 {
                    return Err(Fault::Unsupported("it needs a feature that is not known here"));
                }
                continue;
            }
            check(owner_kind == 1, wrong)?;
            let owner = owner as usize;
            let metadata = self.applications[owner].metadata_snapshot;
            match kind {
                0x1_0001 => check(metadata != NONE && len == 4, wrong)?,
                0x1_0002 => check(metadata != NONE, wrong).and_then(|()| supported(data))?,
                0x1_0003 => check(metadata != NONE, wrong).and_then(|()| regions(data))?,
                0x1_0004 => {
                    check(flags == 1, wrong)?;
                    self.history(data, strings, owner)?;
                }
                0x1_0005 => {
                    check(flags == 1, wrong)?;
                    self.native(data, owner)?;
                }
                _ => {
                    check(flags == 1, wrong)?;
                    self.resources(data)?;
                }
            }
        }
        check(cursor == all.0.len() as u64, "bytes after the end of the catalog")
    }

    /// Metadata of versions other than the one that the application's own came from.
    fn history(&mut self, data: Fields<'_>, strings: Strings<'_>, owner: usize) -> Result<()> {
        let wrong = "metadata of a version that is wrong";
        let (snapshots, main) = {
            let application = &self.applications[owner];
            (application.snapshots, application.metadata_snapshot)
        };
        check(data.bytes(0, 4)? == b"NXSM" && data.u16(4)? == 1 && data.u16(6)? == 24, wrong)?;
        let (records, languages, opaques) = (data.u32(8)?, data.u32(12)?, data.u32(16)?);
        check(data.u32(20)? == 0 && records != 0 && main != NONE && languages <= 16384, wrong)?;
        check(records < snapshots.count, wrong)?;
        let languages_at = 24 + u64::from(records) * 48;
        let opaques_at = languages_at + u64::from(languages) * 24;
        check(data.0.len() as u64 == opaques_at + u64::from(opaques) * 4, wrong)?;
        let language_table = data.part(languages_at, u64::from(languages) * 24)?;
        let (mut language_next, mut opaque_next) = (0, 0);
        let mut order = Rising(None);
        for i in 0..u64::from(records) {
            let row = data.part(24 + i * 48, 48)?;
            let snapshot = row.u32(0)?;
            check(snapshots.holds(snapshot) && snapshot != main && row.u32(44)? == 0, wrong)?;
            order.next(snapshot)?;
            let title = strings.get(row.u32(4)?, row.u32(8)?, 4096)?;
            let publisher = strings.get(row.u32(12)?, row.u32(16)?, 4096)?;
            let (icon, nacp) = (row.u32(20)?, row.u32(24)?);
            self.media.note(icon, ICON)?;
            self.media.note(nacp, NACP)?;
            let rows = share(&mut language_next, row.u32(28)?, row.u32(32)?, languages)?;
            let names = self.languages(language_table, rows, strings)?;
            let opaque = share(&mut opaque_next, row.u32(36)?, row.u32(40)?, opaques)?;
            for j in opaque.range() {
                self.media.note(data.u32(opaques_at + j as u64 * 4)?, OPAQUE)?;
            }
            let any = title.is_some()
                || publisher.is_some()
                || icon != NONE
                || nacp != NONE
                || !names.is_empty()
                || opaque.count != 0;
            check(any, wrong)?;
            self.snapshots[snapshot as usize].nacp = nacp;
        }
        check((language_next, opaque_next) == (languages, opaques), wrong)
    }

    /// Each version's NPDM and the system version it needs. The NPDM that is used is the one with the program.
    fn native(&mut self, data: Fields<'_>, owner: usize) -> Result<()> {
        let wrong = "a version's own metadata that is wrong";
        let snapshots = self.applications[owner].snapshots;
        let count = data.u32(8)?;
        check(data.bytes(0, 4)? == b"NXNM" && data.u16(4)? == 1 && data.u16(6)? == 16, wrong)?;
        check(data.u32(12)? == 0 && count != 0 && count <= snapshots.count, wrong)?;
        check(data.0.len() as u64 == 16 + u64::from(count) * 16, wrong)?;
        let mut order = Rising(None);
        for i in 0..u64::from(count) {
            let row = data.part(16 + i * 16, 16)?;
            let (index, npdm, firmware, flags) =
                (row.u32(0)?, row.u32(4)?, row.u32(8)?, row.u32(12)?);
            check(snapshots.holds(index) && flags & !1 == 0, wrong)?;
            check(if flags == 0 { firmware == 0 && npdm != NONE } else { true }, wrong)?;
            order.next(index)?;
            if npdm != NONE {
                let program = self.programs.get(self.snapshots[index as usize].program as usize);
                check(program.is_some_and(|program| program.npdm == NONE), wrong)?;
            }
            self.media.note(npdm, NPDM)?;
        }
        Ok(())
    }

    fn resources(&mut self, data: Fields<'_>) -> Result<()> {
        let wrong = "kept files that are wrong";
        let count = data.u32(8)?;
        check(data.bytes(0, 4)? == b"NXSR" && data.u16(4)? == 1 && data.u16(6)? == 16, wrong)?;
        check(data.u32(12)? == 0 && count != 0, wrong)?;
        check(count as usize + self.resources.len() <= 4096, wrong)?;
        check(data.0.len() as u64 == 16 + u64::from(count) * 8, wrong)?;
        let mut order = Rising(None);
        for i in 0..u64::from(count) {
            let (kind, root) = (data.u32(16 + i * 8)?, data.u32(20 + i * 8)?);
            check(kind <= 1, wrong)?;
            order.next((kind, root))?;
            self.resources.push(Resource { kind, root });
        }
        Ok(())
    }
}

/// Checks what each version depends on.
fn dependencies(table: Fields<'_>, count: u32) -> Result<()> {
    let wrong = "a dependency that is wrong";
    for i in 0..u64::from(count) {
        let row = table.part(i * 56, 56)?;
        let flags = row.u8(1)?;
        check((1..=3).contains(&row.u8(0)?) && flags & !1 == 0 && row.u16(2)? == 0, wrong)?;
        check((flags != 0) == (row.array(4)? != [0u8; 16]), wrong)?;
        check(row.array(20)? != [0u8; 32] && row.u32(52)? == 0, wrong)?;
    }
    Ok(())
}

/// Checks the list of supported languages.
fn supported(data: Fields<'_>) -> Result<()> {
    let count = data.u16(0)?;
    check((1..=64).contains(&count), "a wrong number of languages")?;
    let mut at = 2;
    let mut order = Rising(None);
    for _ in 0..count {
        let len = u64::from(data.u8(at)?);
        check((1..=63).contains(&len), "a language tag that is none")?;
        order.next(language(text(data.bytes(at + 1, len)?)?)?)?;
        at += 1 + len;
    }
    check(at == data.0.len() as u64, "bytes after the languages")
}

/// Checks the list of regions.
fn regions(data: Fields<'_>) -> Result<()> {
    let count = u64::from(data.u16(0)?);
    let whole = (1..=249).contains(&count) && data.0.len() as u64 == 2 + count * 2;
    check(whole, "a wrong number of regions")?;
    let mut order = Rising(None);
    for i in 0..count {
        let code: [u8; 2] = data.array(2 + i * 2)?;
        check(code.iter().all(u8::is_ascii_uppercase), "a region that is none")?;
        order.next(code)?;
    }
    Ok(())
}
