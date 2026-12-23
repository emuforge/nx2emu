//! A file of the host, which is only read.

use std::fs::File;
use std::io;
use std::path::Path;

use crate::Source;

/// An open file, with the size it had when it was opened.
pub(crate) struct Disk {
    file: File,
    size: u64,
}

impl Disk {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let about = file.metadata()?;
        if !about.is_file() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "it is not a file"));
        }
        Ok(Self { file, size: about.len() })
    }
}

impl Source for Disk {
    fn size(&self) -> u64 {
        self.size
    }
    #[cfg(unix)]
    fn read_at(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(&self.file, out, offset)
    }
    #[cfg(windows)]
    fn read_at(&self, mut offset: u64, mut out: &mut [u8]) -> io::Result<()> {
        while !out.is_empty() {
            match std::os::windows::fs::FileExt::seek_read(&self.file, out, offset)? {
                0 => return Err(io::ErrorKind::UnexpectedEof.into()),
                done => {
                    offset += done as u64;
                    out = &mut out[done..];
                }
            }
        }
        Ok(())
    }
}
