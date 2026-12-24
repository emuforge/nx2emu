//! `video_core/pipeline_cache_files.h` of Lichii, with `common/fs/file_lock`.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::log::log_warning;

/// An exclusive advisory lock on a file, held until the object is dropped. The system releases it
/// when the process ends, so a crash never leaves it held. It only keeps out others that take it
/// too; the file it locks is created if missing and holds no data.
pub struct FileLock {
    file: Option<File>,
    busy: bool,
}

/// A lock stayed taken through a whole wait: until it is free again, a wait for it only tries once.
static WAITED_IN_VAIN: AtomicBool = AtomicBool::new(false);

impl FileLock {
    /// Takes the lock, waiting up to `wait` while another process holds it, unless `stop` is set
    /// first.
    #[must_use]
    pub fn new(path: &Path, wait: Duration, stop: Option<&AtomicBool>) -> Self {
        let Ok(file) = OpenOptions::new().create(true).truncate(false).write(true).open(path)
        else {
            return Self { file: None, busy: false };
        };
        let begin = Instant::now();
        let once = WAITED_IN_VAIN.load(Ordering::Relaxed);
        loop {
            match file.try_lock() {
                Ok(()) => {
                    WAITED_IN_VAIN.store(false, Ordering::Relaxed);
                    return Self { file: Some(file), busy: false };
                }
                Err(TryLockError::WouldBlock) => {}
                Err(TryLockError::Error(_)) => return Self { file: None, busy: false },
            }
            let stopped = stop.is_some_and(|stop| stop.load(Ordering::Relaxed));
            if once || stopped || begin.elapsed() >= wait {
                if !once && !stopped && !wait.is_zero() {
                    WAITED_IN_VAIN.store(true, Ordering::Relaxed);
                    log_warning!("{} stays locked by another process", path.display());
                }
                return Self { file: None, busy: true };
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// False when another process holds it, or the file can't be created or locked.
    #[must_use]
    pub fn held(&self) -> bool {
        self.file.is_some()
    }

    /// True when it isn't held because another process held it at the last try.
    #[must_use]
    pub fn busy(&self) -> bool {
        self.busy
    }
}

// The Vulkan disk cache holds guest environments (the guest code and the values its translation
// read), not SPIR-V: whatever is built from it is translated and emitted by the running build, so
// an emitter change needs no new version. Bump the version when the record layout changes.
//
// The code in a record is the console's own here and Maxwell code in Lichii, so its versions (54, 53 and 52) are not
// this crate's, and there is no older version to start from.
pub const VULKAN_PIPELINE_CACHE_VERSION: u32 = 1;

/// Older Vulkan cache versions with this version's record layout, newest first. A build that
/// finds no cache of its own version starts from the newest of these on disk.
pub const COMPATIBLE_VULKAN_PIPELINE_CACHE_VERSIONS: [u32; 0] = [];

/// Header magic of the guest environment caches and of the Vulkan driver pipeline cache.
pub const PIPELINE_CACHE_MAGIC: [u8; 8] = *b"nx2cach1";
pub const VULKAN_DRIVER_PIPELINE_CACHE_MAGIC: [u8; 8] = *b"nx2vkch1";

/// Whether `versions` are all below `version` and strictly decreasing. An empty list is valid.
#[must_use]
pub const fn is_older_version_list(versions: &[u32], version: u32) -> bool {
    let mut newer = version;
    let mut index = 0;
    while index < versions.len() {
        if versions[index] >= newer {
            return false;
        }
        newer = versions[index];
        index += 1;
    }
    true
}
const _: () = assert!(is_older_version_list(
    &COMPATIBLE_VULKAN_PIPELINE_CACHE_VERSIONS,
    VULKAN_PIPELINE_CACHE_VERSION
));

// Version-suffixed names let builds with different versions coexist.
#[must_use]
pub fn versioned_pipeline_cache_path(directory: &Path, stem: &str, version: u32) -> PathBuf {
    directory.join(format!("{stem}.fork-v{version}.bin"))
}

/// `path` with `suffix` after its whole name.
#[must_use]
pub fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

/// The file whose lock ([`FileLock`]) is held by whatever writes a guest environment cache
/// (PIPELINE_CACHE_MAGIC), which is appended to in place. The driver pipeline cache is replaced
/// whole by a rename and has no lock.
#[must_use]
pub fn pipeline_cache_lock_path(file: &Path) -> PathBuf {
    with_suffix(file, ".lock")
}

/// How long one waits for that lock while another emulator holds it: longer than a load, append
/// or rewrite takes. Then a load goes on as where the file system has no locks, and an append is
/// left out.
pub const PIPELINE_CACHE_LOCK_WAIT: Duration = Duration::from_secs(5);

/// True when the file starts with this magic number followed by this cache version.
#[must_use]
pub fn pipeline_cache_header_matches(file: &Path, magic: &[u8; 8], version: u32) -> bool {
    let Ok(mut stream) = File::open(file) else {
        return false;
    };
    let mut header = [0; 12];
    stream.read_exact(&mut header).is_ok()
        && header[..8] == *magic
        && header[8..] == version.to_le_bytes()
}

/// Moves a legacy-named cache that this exact cache version wrote to its versioned name. A file of
/// any other version is never touched; neither is an existing versioned file.
pub fn adopt_legacy_pipeline_cache(
    legacy: &Path,
    versioned: &Path,
    magic: &[u8; 8],
    version: u32,
) -> bool {
    if !matches!(versioned.try_exists(), Ok(false)) {
        return false;
    }
    if !pipeline_cache_header_matches(legacy, magic, version) {
        return false;
    }
    fs::rename(legacy, versioned).is_ok()
}

pub fn copy_compatible_pipeline_cache(
    source: &Path,
    destination: &Path,
    magic: &[u8; 8],
    source_version: u32,
    destination_version: u32,
) -> bool {
    if !matches!(destination.try_exists(), Ok(false))
        || !pipeline_cache_header_matches(source, magic, source_version)
    {
        return false;
    }
    let temporary = with_suffix(destination, ".migrating");
    if fs::copy(source, &temporary).is_err() {
        return false;
    }
    let rewrite = || -> std::io::Result<()> {
        let mut stream = OpenOptions::new().read(true).write(true).open(&temporary)?;
        stream.seek(SeekFrom::Start(magic.len() as u64))?;
        stream.write_all(&destination_version.to_le_bytes())?;
        fs::rename(&temporary, destination)
    };
    if rewrite().is_err() {
        // The copy is this function's own file.
        let _ = fs::remove_file(&temporary);
        return false;
    }
    true
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineCacheCarryOver {
    /// The older version the cache was started from
    pub version: Option<u32>,
    /// An older cache to start from is there, but it couldn't be read or copied
    pub failed: bool,
}

/// Starts the `version` cache named `stem` from the newest cache of `versions` in `directory`,
/// unless a `version` cache already exists. Older files are copied, never changed.
pub fn carry_over_pipeline_cache(
    directory: &Path,
    stem: &str,
    magic: &[u8; 8],
    versions: &[u32],
    version: u32,
) -> PipelineCacheCarryOver {
    let destination = versioned_pipeline_cache_path(directory, stem, version);
    if !matches!(destination.try_exists(), Ok(false)) {
        return PipelineCacheCarryOver::default();
    }
    // Another emulator starting the same cache, or appending to it once started, goes first: the
    // copy is made only while there is no cache of this version.
    let _lock = (*magic == PIPELINE_CACHE_MAGIC).then(|| {
        FileLock::new(&pipeline_cache_lock_path(&destination), PIPELINE_CACHE_LOCK_WAIT, None)
    });
    for &source_version in versions {
        let source = versioned_pipeline_cache_path(directory, stem, source_version);
        if !source.is_file() {
            continue;
        }
        // Only the newest cache: an older one would bring back pipelines the newer one has since
        // replaced. One that can't be opened (another process holds it) stops here too.
        if File::open(&source).is_err() {
            return PipelineCacheCarryOver { version: None, failed: true };
        }
        if !pipeline_cache_header_matches(&source, magic, source_version) {
            continue; // Another file under that name, or one cut off before its header ends
        }
        if copy_compatible_pipeline_cache(&source, &destination, magic, source_version, version) {
            return PipelineCacheCarryOver { version: Some(source_version), failed: false };
        }
        return PipelineCacheCarryOver { version: None, failed: true };
    }
    PipelineCacheCarryOver::default()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineCacheClear {
    /// There was no cache of this version, nor an older one to start from
    Missing,
    Cleared,
    Failed,
}

/// Empties the `version` cache named `stem`. When an older cache of `versions` is on disk, a
/// header-only (empty) cache of this version takes the place of the removed one, so the next boot
/// doesn't start from the older cache again.
pub fn clear_pipeline_cache(
    directory: &Path,
    stem: &str,
    magic: &[u8; 8],
    versions: &[u32],
    version: u32,
) -> PipelineCacheClear {
    let file = versioned_pipeline_cache_path(directory, stem, version);
    let exists = file.exists();
    let has_older = versions
        .iter()
        .any(|&older| versioned_pipeline_cache_path(directory, stem, older).exists());
    if !exists && !has_older {
        return PipelineCacheClear::Missing;
    }
    // A running game appending to it or rewriting it finishes first, so it can't bring back what
    // is removed here.
    let _lock = (*magic == PIPELINE_CACHE_MAGIC)
        .then(|| FileLock::new(&pipeline_cache_lock_path(&file), PIPELINE_CACHE_LOCK_WAIT, None));
    if exists && fs::remove_file(&file).is_err() {
        return PipelineCacheClear::Failed;
    }
    if has_older {
        let mut header = magic.to_vec();
        header.extend(version.to_le_bytes());
        if fs::write(&file, header).is_err() {
            return PipelineCacheClear::Failed;
        }
    }
    PipelineCacheClear::Cleared
}
