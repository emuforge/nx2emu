//! NSO: the program's modules (`rtld`, `main`, `subsdk0` to `subsdk9`, `sdk`).

use sha2::{Digest, Sha256};

use crate::bytes::{Fault, Fields, Result, align_up, check};
use crate::{OpenError, Source};

/// The modules of a program that there can be, in the order in which they are placed in memory.
pub const MODULES: [&str; 13] = [
    "rtld", "main", "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4", "subsdk5", "subsdk6",
    "subsdk7", "subsdk8", "subsdk9", "sdk",
];

const PAGE: u64 = 0x1000;
/// The largest module that is loaded. The largest one seen has 54 MB.
const MAX_IMAGE: u64 = 1 << 30;
/// One byte of LZ4 stands for 255 at most.
const LZ4_LIMIT: u64 = 255;

/// Where a segment is in the module's image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    /// Its first byte, at the start of a page.
    pub offset: u32,
    /// Its bytes, which need not fill the last page.
    pub size: u32,
}

/// A module, decompressed and as it is before anything is relocated.
pub struct Nso {
    /// The build's number.
    pub build_id: [u8; 32],
    /// Code: read and execute.
    pub text: Segment,
    /// Constants: read.
    pub rodata: Segment,
    /// Variables: read and write.
    pub data: Segment,
    /// Zeros that follow `data`, and are not in `image`.
    pub bss_size: u32,
    /// The three segments with zeros between them.
    pub image: Vec<u8>,
}

/// One of the three segments, as the header has it.
#[derive(Clone, Copy)]
struct Stored {
    file_offset: u64,
    stored: u64,
    segment: Segment,
    packed: bool,
    /// What its bytes have to hash to, when that is to be checked.
    digest: Option<[u8; 32]>,
}

impl Stored {
    fn check(&self, unpacked: &[u8]) -> Result<()> {
        let good = self.digest.is_none_or(|digest| Sha256::digest(unpacked).as_slice() == digest);
        check(good, "the checksum of a module does not match")
    }
}

/// What a module's first 0x100 bytes say.
pub(crate) struct Header {
    pub build_id: [u8; 32],
    segments: [Stored; 3],
    bss_size: u32,
    /// The segments are packed with ZBIC and not with LZ4.
    zbic: bool,
}

impl Header {
    pub fn read(file: &dyn Source) -> Result<Self> {
        let mut bytes = [0; 0x100];
        check(file.size() >= 0x100, "a module that is too short")?;
        file.read_at(0, &mut bytes)?;
        let all = Fields(&bytes);
        check(all.bytes(0, 4)? == b"NSO0", "a module that is no NSO")?;
        let flags = all.u32(0xc)?;
        let mut segments = [Stored {
            file_offset: 0,
            stored: 0,
            segment: Segment { offset: 0, size: 0 },
            packed: false,
            digest: None,
        }; 3];
        for (i, out) in (0u64..).zip(&mut segments) {
            let row = all.part(0x10 + i * 0x10, 0x10)?;
            *out = Stored {
                file_offset: row.u32(0)?.into(),
                stored: all.u32(0x60 + i * 4)?.into(),
                segment: Segment { offset: row.u32(4)?, size: row.u32(8)? },
                packed: flags >> i & 1 != 0,
                digest: (flags >> (3 + i) & 1 != 0)
                    .then(|| all.array(0xa0 + i * 0x20))
                    .transpose()?,
            };
        }
        let header = Self {
            build_id: all.array(0x40)?,
            segments,
            bss_size: all.u32(0x3c)?,
            zbic: flags >> 7 & 1 != 0,
        };
        header.check(file.size())?;
        Ok(header)
    }

    /// Checks everything before any memory is taken for it.
    fn check(&self, file_size: u64) -> Result<()> {
        let mut end = 0;
        for (i, stored) in self.segments.iter().enumerate() {
            let Segment { offset, size } = stored.segment;
            let (offset, size) = (u64::from(offset), u64::from(size));
            // As the console's own loader wants it.
            let placed = offset.is_multiple_of(PAGE) && offset >= end && (i != 0 || offset == 0);
            check(placed, "a module whose segments are not in their places")?;
            end = offset + size;
            let inside = stored.stored == 0 || stored.file_offset + stored.stored <= file_size;
            check(inside, "a module that ends too early")?;
            if stored.stored > MAX_IMAGE {
                return Err(Fault::TooLarge("a module"));
            }
            let most = match (stored.packed, self.zbic) {
                (false, _) => stored.stored,
                (true, false) => stored.stored * LZ4_LIMIT,
                (true, true) => u64::MAX,
            };
            check(size <= most, "a module that holds less than it says")?;
        }
        if align_up(end + u64::from(self.bss_size), PAGE)? > MAX_IMAGE {
            return Err(Fault::TooLarge("a module"));
        }
        Ok(())
    }
}

impl Nso {
    /// Reads a module, decompresses it and checks its hashes.
    pub fn read(file: &dyn Source) -> std::result::Result<Self, OpenError> {
        Ok(Self::load(file)?)
    }

    fn load(file: &dyn Source) -> Result<Self> {
        let header = Header::read(file)?;
        let [text, rodata, data] = header.segments.map(|stored| stored.segment);
        let mut image = vec![0; data.offset as usize + data.size as usize];
        for stored in &header.segments {
            let Segment { offset, size } = stored.segment;
            let out = &mut image[offset as usize..][..size as usize];
            if stored.packed {
                let mut packed = vec![0; stored.stored as usize];
                file.read_at(stored.file_offset, &mut packed)?;
                match (size, header.zbic) {
                    (0, _) => {}
                    (_, true) => crate::zbic::unpack(&packed, out)?,
                    (_, false) => {
                        let unpacked = lz4_flex::block::decompress_into(&packed, out);
                        let whole = unpacked.is_ok_and(|len| len == size as usize);
                        check(whole, "a module that does not unpack")?;
                    }
                }
            } else {
                file.read_at(stored.file_offset, out)?;
            }
            stored.check(out)?;
        }
        Ok(Self { build_id: header.build_id, text, rodata, data, bss_size: header.bss_size, image })
    }
}
