//! What a package says about its game: names, icons, control data.
//!
//! Each field has a number, and some files have been written with all numbers one too low. Which it is has to be
//! guessed from what is in the fields; the rules are the reference (`DetectMetadataLayout`).

use crate::bytes::{Fields, Result, check};
use crate::nx::icon_name;

const NPDM: usize = 1;
const NACP: usize = 2;
const ICON: usize = 3;
const DISPLAY_VERSION: usize = 4;
const TITLE: usize = 5;
const PUBLISHER: usize = 6;
const BUILD_ID: usize = 7;
const TITLES: usize = 9;
const ICONS: usize = 10;

const NACP_SIZE: usize = 0x4000;
/// The version as players know it, in the control data.
const NACP_VERSION: std::ops::Range<usize> = 0x3060..0x3070;

#[derive(Default)]
pub(super) struct Meta {
    pub nacp: Vec<u8>,
    pub publisher: String,
    /// Icons by the names that the console gives them.
    pub icons: Vec<(String, Vec<u8>)>,
    version: String,
    title: String,
    /// The name in American English.
    english: String,
}

fn is_icon(bytes: &[u8]) -> bool {
    let webp = bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP");
    bytes.starts_with(b"\xff\xd8") || bytes.starts_with(b"\x89PNG") || webp
}

fn is_npdm(bytes: &[u8]) -> bool {
    let all = Fields(bytes);
    let rights = all.u32(0x70).and_then(|at| all.bytes(at.into(), 4));
    bytes.len() >= 0x80 && bytes.starts_with(b"META") && rights.is_ok_and(|magic| magic == b"ACI0")
}

fn is_nacp(bytes: &[u8]) -> bool {
    bytes.len() == NACP_SIZE && !is_icon(bytes) && !is_npdm(bytes)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Numbers {
    Right,
    OneLow,
    /// All but the control data's.
    OneLowButControl,
}

/// The fields of `bytes`, up to one that is cut short.
fn fields(bytes: &[u8]) -> impl Iterator<Item = Result<(usize, &[u8])>> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let all = Fields(bytes);
        // Fewer bytes than a field's head are not looked at.
        let (number, len) = (all.u16(at).ok()?, all.u32(at + 4).ok()?);
        let field = all.bytes(at + 8, len.into());
        at = field.as_ref().map_or(u64::MAX, |field| at + 8 + field.len() as u64);
        Some(field.map(|field| (number.into(), field)))
    })
}

fn numbers(bytes: &[u8]) -> Numbers {
    let mut last: [&[u8]; BUILD_ID + 1] = [&[]; BUILD_ID + 1];
    let mut control = false;
    for field in fields(bytes) {
        let Ok((number, field)) = field else { return Numbers::Right };
        if let Some(place) = last.get_mut(number) {
            *place = field;
        }
        control |= number == NACP && is_nacp(field);
    }
    let npdm = last[0].starts_with(b"META");
    let source = last[BUILD_ID];
    let source = !matches!(source.len(), 0 | 32)
        && std::str::from_utf8(source).is_ok_and(|text| !text.contains('\0'));
    if is_nacp(last[NPDM]) {
        return Numbers::OneLow;
    }
    if control {
        let low = npdm
            && last[0].len() >= 0x80
            && (source || is_npdm(last[0]))
            && last[PUBLISHER].len() == 32
            && last[NPDM].is_empty()
            && !is_icon(last[ICON]);
        return if low { Numbers::OneLowButControl } else { Numbers::Right };
    }
    let low = match (is_icon(last[NACP]), is_icon(last[ICON])) {
        (true, false) => true,
        (false, true) => false,
        _ => npdm || source,
    };
    if low { Numbers::OneLow } else { Numbers::Right }
}

/// Texts or icons with the language of each.
fn by_language(mut bytes: &[u8]) -> Result<Vec<(String, &[u8])>> {
    let mut all = Vec::new();
    while !bytes.is_empty() {
        let row = Fields(bytes);
        let tag = u64::from(row.u8(0)?);
        let language = String::from_utf8_lossy(row.bytes(1, tag)?).into_owned();
        let value = row.bytes(5 + tag, row.u32(1 + tag)?.into())?;
        all.push((language, value));
        bytes = &bytes[5 + tag as usize + value.len()..];
    }
    Ok(all)
}

impl Meta {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let numbers = numbers(bytes);
        let text = |field| String::from_utf8_lossy(field).into_owned();
        let mut meta = Self::default();
        let mut icon = None;
        for field in fields(bytes) {
            let (stored, field) = field?;
            let right = numbers == Numbers::Right
                || stored >= ICONS
                || (numbers == Numbers::OneLowButControl && stored == NACP && is_nacp(field));
            match stored + usize::from(!right) {
                NACP if field.len() == NACP_SIZE => meta.nacp = field.to_vec(),
                ICON => icon = Some(field),
                DISPLAY_VERSION => meta.version = text(field),
                TITLE => meta.title = text(field),
                PUBLISHER => meta.publisher = text(field),
                TITLES => {
                    let names = by_language(field)?;
                    if let Some((_, name)) = names.iter().find(|(tag, _)| tag == "en-us") {
                        meta.english = text(name);
                    }
                }
                ICONS => {
                    let icons = by_language(field)?.into_iter();
                    meta.icons.extend(icons.map(|(tag, icon)| (icon_name(&tag), icon.to_vec())));
                }
                _ => {}
            }
        }
        check(meta.icons.len() <= 64, "too many icons")?;
        meta.icons.extend(icon.map(|icon| ("icon.dat".to_owned(), icon.to_vec())));
        Ok(meta)
    }

    pub fn name(&self) -> &str {
        if self.english.is_empty() { &self.title } else { &self.english }
    }

    /// The version as players know it, for the package's `version`.
    pub fn display_version(&self, version: u32) -> String {
        let control = self.nacp.get(NACP_VERSION).unwrap_or_default();
        let control = control.split(|byte| *byte == 0).next().unwrap_or_default();
        let control = String::from_utf8_lossy(control);
        match (self.version.as_str(), &*control, version) {
            ("", "", 0) => String::new(),
            ("", "", _) => format!("{}.{}.{}", version >> 16, version >> 8 & 0xff, version & 0xff),
            ("", control, _) => control.to_owned(),
            (version, _, _) => version.to_owned(),
        }
    }
}
