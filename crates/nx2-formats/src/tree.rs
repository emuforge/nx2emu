//! Files inside a container.

use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;

/// Bytes that can be read at any place, from any thread.
pub trait Source: Send + Sync {
    /// How many there are.
    fn size(&self) -> u64;
    /// Fills `out` from `offset`. Reading past the end is an error.
    fn read_at(&self, offset: u64, out: &mut [u8]) -> io::Result<()>;
}

impl Source for Vec<u8> {
    fn size(&self) -> u64 {
        self.len() as u64
    }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        let part =
            usize::try_from(offset).ok().and_then(|start| self.get(start..)?.get(..out.len()));
        out.copy_from_slice(part.ok_or(io::ErrorKind::UnexpectedEof)?);
        Ok(())
    }
}

/// A file of a game: a handle that is cheap to clone.
pub type File = Arc<dyn Source>;

/// Files by their path, with `/` between folders and none at the start, in the order of their paths.
#[derive(Clone, Default)]
pub struct FileTree(pub BTreeMap<String, File>);

impl FileTree {
    /// The file at `path`.
    #[must_use]
    pub fn get(&self, path: &str) -> Option<&File> {
        self.0.get(path)
    }

    /// Reads a whole file.
    pub fn read(&self, path: &str) -> io::Result<Vec<u8>> {
        let file = self.get(path).ok_or(io::ErrorKind::NotFound)?;
        // A damaged file can say that it has more than there is memory.
        let size = usize::try_from(file.size()).map_err(|_| io::ErrorKind::OutOfMemory)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).map_err(|_| io::ErrorKind::OutOfMemory)?;
        bytes.resize(size, 0);
        file.read_at(0, &mut bytes)?;
        Ok(bytes)
    }
}
