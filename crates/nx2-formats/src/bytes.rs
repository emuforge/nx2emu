//! Numbers and ranges out of bytes that nobody has checked yet. Nothing here panics, whatever the file says.

use std::fmt;
use std::io;

use crate::OpenError;

/// Why a file was refused.
#[derive(Debug)]
pub(crate) enum Fault {
    /// The file contradicts itself, or a checksum does not match.
    Damaged(&'static str),
    /// It is larger than what is accepted.
    TooLarge(&'static str),
    /// It may be right, and is not supported.
    Unsupported(&'static str),
    /// It could not be read.
    Io(io::Error),
}

pub(crate) type Result<T, E = Fault> = std::result::Result<T, E>;

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Damaged(why) => write!(f, "it is damaged: {why}"),
            Self::TooLarge(why) => write!(f, "it is too large: {why}"),
            Self::Unsupported(why) => f.write_str(why),
            Self::Io(why) => write!(f, "it cannot be read: {why}"),
        }
    }
}

impl From<io::Error> for Fault {
    fn from(why: io::Error) -> Self {
        Self::Io(why)
    }
}

impl From<Fault> for OpenError {
    fn from(why: Fault) -> Self {
        Self(why.to_string())
    }
}

/// `why` as damage, unless `ok`.
pub(crate) fn check(ok: bool, why: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(Fault::Damaged(why)) }
}

/// `value` rounded up to `alignment`, a power of two.
pub(crate) fn align_up(value: u64, alignment: u64) -> Result<u64> {
    let mask = alignment - 1;
    value.checked_add(mask).map(|sum| sum & !mask).ok_or(Fault::Damaged("a place past any file"))
}

/// The end of a range, which has to lie within `limit`.
pub(crate) fn end(at: u64, len: u64, limit: u64) -> Result<u64> {
    at.checked_add(len)
        .filter(|end| *end <= limit)
        .ok_or(Fault::Damaged("a range past the end of what holds it"))
}

/// Little-endian fields of a byte slice.
#[derive(Clone, Copy)]
pub(crate) struct Fields<'a>(pub &'a [u8]);

impl<'a> Fields<'a> {
    pub fn bytes(self, at: u64, len: u64) -> Result<&'a [u8]> {
        let range = usize::try_from(at).ok().zip(usize::try_from(len).ok());
        range
            .and_then(|(at, len)| self.0.get(at..)?.get(..len))
            .ok_or(Fault::Damaged("a field past the end of its table"))
    }
    pub fn part(self, at: u64, len: u64) -> Result<Self> {
        self.bytes(at, len).map(Self)
    }
    pub fn array<const N: usize>(self, at: u64) -> Result<[u8; N]> {
        let mut out = [0; N];
        out.copy_from_slice(self.bytes(at, N as u64)?);
        Ok(out)
    }
    pub fn u8(self, at: u64) -> Result<u8> {
        self.array::<1>(at).map(|[byte]| byte)
    }
    pub fn u16(self, at: u64) -> Result<u16> {
        self.array(at).map(u16::from_le_bytes)
    }
    pub fn u32(self, at: u64) -> Result<u32> {
        self.array(at).map(u32::from_le_bytes)
    }
    pub fn u64(self, at: u64) -> Result<u64> {
        self.array(at).map(u64::from_le_bytes)
    }
    /// Refuses bytes that have to be zero and are not.
    pub fn zero(self, at: u64, len: u64, why: &'static str) -> Result<()> {
        check(self.bytes(at, len)?.iter().all(|byte| *byte == 0), why)
    }
    /// Refuses padding up to the next multiple of `alignment` that is not zero, and gives that place.
    pub fn padding(self, at: u64, alignment: u64) -> Result<u64> {
        let to = align_up(at, alignment)?;
        self.zero(at, to - at, "padding that is not zero")?;
        Ok(to)
    }
}
