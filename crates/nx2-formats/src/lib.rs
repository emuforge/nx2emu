//! Game files: `.nx` and `.nup` containers, and what is in them.
//!
//! [`open`] reads a container and gives its [`Title`]. Nothing is unpacked: a [`File`] is read where it is, when
//! the game asks. Anything that is not one of the two containers is refused with a message that says so.
#![forbid(unsafe_code)]

mod bytes;
mod npdm;
mod nso;
mod tree;

use std::fmt;
use std::path::Path;

pub use npdm::{AddressSpaceSize, Npdm, ServiceAccess};
pub use nso::{MODULES, Nso, Segment};
pub use tree::{File, FileTree, Source};

/// A game as it is started: its base with the newest update that the file holds.
pub struct Title {
    /// The program's number, as its metadata says.
    pub program_id: u64,
    /// The version that is started: 0 for the base alone.
    pub version: u32,
    /// `main`, `main.npdm`, `rtld`, `sdk` and `subsdk*`.
    pub exefs: FileTree,
    /// The game's data. Empty when it has none.
    pub romfs: FileTree,
    /// The control data (`control.nacp`), an icon for each language (`icon_AmericanEnglish.dat`) and one for all others
    /// (`icon.dat`). Empty when it has none.
    pub control: FileTree,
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
pub fn open(path: &Path) -> Result<Title, OpenError> {
    Err(OpenError(format!(
        "{}: nx2emu opens .nx and .nup files, and their readers are not written yet",
        path.display()
    )))
}
