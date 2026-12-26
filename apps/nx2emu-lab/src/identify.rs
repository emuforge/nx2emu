//! Canonical Switch 2 title identification for `nx2emu-lab`.
//!
//! Opens `.nx` and `.nup` containers strictly read-only via `nx2_core::open`
//! so `apps/nx2emu`, `apps/nx2emu-libretro`, `apps/nx2emu-lab`, and
//! `nx2emu-compatibility/titles.json` always agree on every title id.

use std::path::{Path, PathBuf};

/// Supported Switch 2 container extensions (lowercase, without leading dot).
pub(crate) const MEDIA_EXTENSIONS: &[&str] = &["nx", "nup"];

/// Canonical title identity shared across `identify`, `sweep`, `pack`, and `serve`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TitleIdentity {
    /// Permanently lowercase 16-hex-digit program id valid for `forge_lab::data::Title`.
    pub id: String,
    /// Lowercase release token valid for `forge_lab::data::Run::release`.
    pub release: String,
    /// Display version string (or numeric version string when NACP display version is absent).
    pub version: String,
    /// Human-readable display label (NACP title or fallback program id).
    pub label: String,
}

/// Converts a version string into a valid lowercase `forge_lab` release word
/// (`[a-z0-9_-]`, length 1..=32), defaulting to `"0"`.
pub(crate) fn release_word(version: Option<&str>) -> String {
    let Some(raw) = version else {
        return "0".to_owned();
    };
    let mut out = String::new();
    for ch in raw.trim().chars() {
        if out.len() >= 32 {
            break;
        }
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_' {
            out.push(c);
        } else if c == '.' {
            out.push('-');
        }
    }
    if out.is_empty() { "0".to_owned() } else { out }
}

/// Identifies a `.nx` or `.nup` container strictly read-only.
pub(crate) fn identify_path(path: &Path) -> Result<TitleIdentity, String> {
    let title = nx2_core::open(path).map_err(|why| why.to_string())?;
    let id = format!("{:016x}", title.program_id);
    let version = if title.display_version.is_empty() {
        title.version.to_string()
    } else {
        title.display_version.clone()
    };
    let release = release_word(Some(&version));
    let label = if title.name.is_empty() { id.clone() } else { title.name };
    Ok(TitleIdentity { id, release, version, label })
}

/// Returns whether `path` has a supported Switch 2 container extension.
pub(crate) fn is_media_file(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    MEDIA_EXTENSIONS.contains(&lower.as_str())
}

fn collect_media(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if meta.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    if meta.is_dir() {
        let entries = std::fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", path.display()))?;
            let child = entry.path();
            if child.is_dir() {
                collect_media(&child, out)?;
            } else if child.is_file() && is_media_file(&child) {
                out.push(child);
            }
        }
    }
    Ok(())
}

/// Finds all Switch 2 game files named directly or under directories in
/// `paths`, returning them sorted and deduplicated.
pub(crate) fn find_games(paths: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    for raw in paths {
        collect_media(Path::new(raw), &mut found)?;
    }
    found.sort();
    found.dedup();
    if found.is_empty() {
        return Err("no Switch 2 games found; pass .nx or .nup files or folders".into());
    }
    Ok(found)
}
