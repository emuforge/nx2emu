//! Game files: `.nx` and `.nup` containers, and what is in them.
//!
//! [`open`] reads a container and gives its [`Title`]. Nothing is unpacked: a [`File`] is read where it is, when
//! the game asks. Anything that is not one of the two containers is refused with a message that says so.
#![forbid(unsafe_code)]

mod bytes;
mod cache;
mod disk;
mod npdm;
mod nso;
mod nup;
mod nx;
mod romfs;
mod tree;
mod zbic;

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use bytes::Fault;
use disk::Disk;
pub use npdm::{AddressSpaceSize, Npdm, ServiceAccess};
pub use nso::{MODULES, Nso, Segment};
pub use romfs::romfs_image;
pub use tree::{File, FileTree, Source};

/// A game as it is started: its base with the newest update that the file holds.
pub struct Title {
    /// The program's number, as its metadata says.
    pub program_id: u64,
    /// The version that is started: 0 for the base alone.
    pub version: u32,
    /// Its name, as the container's catalog says. Empty when it says none.
    pub name: String,
    /// Who published it, from the catalog too.
    pub publisher: String,
    /// The version as players know it, from the catalog too, as in `1.1.0`.
    pub display_version: String,
    /// `main`, `main.npdm`, `rtld`, `sdk` and `subsdk*`.
    pub exefs: FileTree,
    /// The game's data. Empty when it has none.
    pub romfs: FileTree,
    /// Sibling program RomFS trees by program index (1..=255) for multi-program containers.
    pub program_romfs: BTreeMap<u8, FileTree>,
    /// The control data (`control.nacp`), an icon for each language (`icon_AmericanEnglish.dat`) and one for all others
    /// (`icon.dat`). Empty when it has none.
    pub control: FileTree,
}

/// Computes the SHA-256 digest of `data`.
#[must_use]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

/// Why a file cannot be used, in words for the player.
#[derive(Debug)]
pub struct OpenError(pub String);

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for OpenError {}

/// Opens a `.nx` or `.nup` file. It is only read, never changed.
///
/// All tables are checked here, and a game's data when it is read: it can still turn out to be damaged then.
pub fn open(path: &Path) -> Result<Title, OpenError> {
    let title = archive(path).and_then(|archive| match archive {
        Archive::Nx(archive) => archive.title(),
        Archive::Nup(archive) => archive.title(),
    });
    title.map_err(|why| in_file(path, &why))
}

/// Reads the whole file and checks every byte of it. This takes as long as the disk needs.
pub fn verify(path: &Path) -> Result<(), OpenError> {
    let checked = archive(path).and_then(|archive| match archive {
        Archive::Nx(archive) => archive.verify(),
        Archive::Nup(archive) => archive.verify(),
    });
    checked.map_err(|why| in_file(path, &why))
}

fn in_file(path: &Path, why: &Fault) -> OpenError {
    OpenError(format!("{}: {why}", path.display()))
}

enum Archive {
    Nx(nx::Archive),
    Nup(nup::Archive),
}

fn archive(path: &Path) -> bytes::Result<Archive> {
    let file: File = Arc::new(Disk::open(path)?);
    let mut magic = [0; 4];
    if file.read_at(0, &mut magic).is_ok() && magic == nup::MAGIC {
        return nup::Archive::open(file).map(Archive::Nup);
    }
    if !nx::is_nx(&file) {
        return Err(Fault::Unsupported("it is not a .nx or .nup file, and nx2emu opens no others"));
    }
    nx::Archive::open(file).map(Archive::Nx)
}
