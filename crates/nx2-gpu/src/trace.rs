//! Reads the reference recordings of graphics work (`.lxtrace`, versions 1 and 2): what its graphics processor took in, in
//! order, after a snapshot. `docs/hw/graphics.md` has the format.

use std::fmt;
use std::io::Read;

use ruzstd::decoding::{FrameDecoder, StreamingDecoder};

/// The first bytes of a recording.
pub const MAGIC: [u8; 8] = *b"LXGTRACE";
/// The newest version of the format that is read, and the oldest.
pub const VERSIONS: std::ops::RangeInclusive<u32> = 1..=2;
/// No record is larger than this.
const LARGEST: u64 = 1 << 34;

/// The hash that names a blob (XXH3, 128 bits). It is taken as a name only.
pub type BlobName = [u8; 16];

/// Why a recording cannot be read.
#[derive(Debug)]
pub enum TraceError {
    /// The file does not start like a recording.
    NotATrace,
    /// A version of the format that is not known.
    Version(u32),
    /// The file ends before its last record.
    CutOff,
    /// A record is shorter than what it says it holds.
    Short(&'static str),
    /// A record of a kind that is not known.
    Kind(u32),
    /// A record that says it is this large.
    Size(u64),
    /// The compressed data is damaged.
    Damaged(String),
    /// The file cannot be read.
    Io(std::io::Error),
}

impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotATrace => write!(f, "this is no GPU trace (.lxtrace)"),
            Self::Version(is) => write!(
                f,
                "this GPU trace has version {is}, and versions {} to {} can be read",
                VERSIONS.start(),
                VERSIONS.end()
            ),
            Self::CutOff => write!(f, "this GPU trace is cut off: it ends before its last record"),
            Self::Short(what) => write!(f, "a {what} record is shorter than what it says it holds"),
            Self::Kind(kind) => write!(f, "a record of the unknown kind {kind}"),
            Self::Size(size) => write!(f, "a record of {size} bytes: the trace is damaged"),
            Self::Damaged(why) => write!(f, "the trace's compressed data is damaged: {why}"),
            Self::Io(why) => write!(f, "the trace cannot be read: {why}"),
        }
    }
}

impl std::error::Error for TraceError {}

/// Command lists that were handed to a channel together.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Submit {
    /// The channel.
    pub channel: i32,
    /// The GPFIFO entries.
    pub entries: Vec<u64>,
    /// Words that come in place of entries.
    pub prefetch: Vec<u32>,
    /// For each entry, where its words start in `words`. Empty when no words were copied.
    pub offsets: Vec<u32>,
    /// The words of the entries as they were when they were handed in.
    pub words: Vec<u32>,
    /// Entries whose words were not copied.
    pub deferred: Vec<u32>,
}

/// An image of a present. Its address is one of the device, not of a graphics address space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(missing_docs, reason = "the names are the reference")]
pub struct TraceLayer {
    pub address: u64,
    pub offset: u32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: u32,
    pub transform: u32,
    pub crop: [i32; 4],
}

/// One record.
#[derive(Clone, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "docs/hw/graphics.md has the format")]
pub enum Record {
    /// JSON about the recording.
    Config(String),
    AddressSpace {
        id: u32,
        bits: u32,
    },
    Map {
        space: u32,
        kind: u32,
        at: u64,
        device: u64,
        size: u64,
        sparse: bool,
    },
    Unmap {
        space: u32,
        at: u64,
        size: u64,
    },
    DeviceMap {
        device: u64,
        physical: u64,
        size: u64,
    },
    DeviceUnmap {
        device: u64,
        size: u64,
    },
    Channel {
        id: i32,
        space: u32,
    },
    State {
        kind: u32,
        channel: i32,
        data: Vec<u8>,
    },
    Blob {
        name: BlobName,
        data: Vec<u8>,
    },
    /// Memory at `physical` has the bytes of a blob from here on.
    Memory {
        physical: u64,
        size: u64,
        name: BlobName,
    },
    /// The snapshot is complete.
    SnapshotEnd,
    Submit(Submit),
    /// `fences` are pairs of a syncpoint and a value. A negative syncpoint is none.
    Present {
        time: u64,
        layers: Vec<TraceLayer>,
        fences: Vec<(i32, u32)>,
    },
    /// A channel went on after a semaphore. The recorder never writes it at the pinned commit.
    Resume {
        channel: i32,
    },
    End,
}

impl Record {
    /// Names of the kinds, by their number.
    pub const NAMES: [&'static str; 16] = [
        "",
        "Config",
        "AddressSpace",
        "GmmuMap",
        "GmmuUnmap",
        "SmmuMap",
        "SmmuUnmap",
        "Channel",
        "State",
        "Blob",
        "Memory",
        "SnapshotEnd",
        "Submit",
        "Present",
        "Resume",
        "End",
    ];
}

/// Takes fields from the start of a payload.
struct Fields<'a>(&'a [u8], &'static str);

impl<'a> Fields<'a> {
    fn bytes(&mut self, count: usize) -> Result<&'a [u8], TraceError> {
        let (taken, rest) = self.0.split_at_checked(count).ok_or(TraceError::Short(self.1))?;
        self.0 = rest;
        Ok(taken)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N], TraceError> {
        Ok(self.bytes(N)?.try_into().expect("N bytes were taken"))
    }
    fn u32(&mut self) -> Result<u32, TraceError> {
        self.array().map(u32::from_le_bytes)
    }
    fn i32(&mut self) -> Result<i32, TraceError> {
        self.array().map(i32::from_le_bytes)
    }
    fn u64(&mut self) -> Result<u64, TraceError> {
        self.array().map(u64::from_le_bytes)
    }
    fn words(&mut self, count: u64) -> Result<Vec<u32>, TraceError> {
        let size = usize::try_from(count).ok().and_then(|count| count.checked_mul(4));
        let bytes = self.bytes(size.ok_or(TraceError::Short(self.1))?)?;
        Ok(words(bytes))
    }
}

/// Little-endian words. Bytes after the last whole one are left out.
#[must_use]
pub fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect()
}

/// Notes when the file has no more bytes, to tell a file that is cut off from a damaged one.
struct Tail<R> {
    file: R,
    ended: bool,
}

impl<R: Read> Read for Tail<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let count = self.file.read(out)?;
        self.ended |= count == 0 && !out.is_empty();
        Ok(count)
    }
}

/// Reads a recording record by record. Only the current record is in memory.
pub struct TraceReader<R: Read> {
    stream: StreamingDecoder<Tail<R>, FrameDecoder>,
    version: u32,
    done: bool,
}

impl<R: Read> TraceReader<R> {
    /// Starts to read `file`, which should be buffered.
    ///
    /// # Errors
    /// When it is no recording, or one of an unknown version.
    pub fn new(mut file: R) -> Result<Self, TraceError> {
        let mut header = [0; 64];
        file.read_exact(&mut header).map_err(|why| match why.kind() {
            std::io::ErrorKind::UnexpectedEof => TraceError::NotATrace,
            _ => TraceError::Io(why),
        })?;
        let mut fields = Fields(&header, "header");
        if fields.array()? != MAGIC {
            return Err(TraceError::NotATrace);
        }
        let (version, size) = (fields.u32()?, fields.u32()?);
        if !VERSIONS.contains(&version) {
            return Err(TraceError::Version(version));
        }
        // A longer header has fields that these versions do not have.
        let more = u64::from(size.saturating_sub(64));
        std::io::copy(&mut (&mut file).take(more), &mut std::io::sink()).map_err(TraceError::Io)?;
        let stream = StreamingDecoder::new(Tail { file, ended: false }).map_err(|why| {
            // The decoder starts with the first bytes of the frame.
            TraceError::Damaged(why.to_string())
        })?;
        Ok(Self { stream, version, done: false })
    }

    /// The version of the format.
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }

    fn fill(&mut self, out: &mut [u8]) -> Result<(), TraceError> {
        self.stream.read_exact(out).map_err(|why| {
            if self.stream.get_ref().ended || why.kind() == std::io::ErrorKind::UnexpectedEof {
                TraceError::CutOff
            } else {
                TraceError::Damaged(why.to_string())
            }
        })
    }

    /// The next record, or `None` after the last.
    ///
    /// # Errors
    /// When the file is cut off or damaged.
    pub fn next_record(&mut self) -> Result<Option<Record>, TraceError> {
        if self.done {
            return Ok(None);
        }
        let mut header = [0; 16];
        self.fill(&mut header)?;
        let mut fields = Fields(&header, "header");
        let (kind, _, size) = (fields.u32()?, fields.u32()?, fields.u64()?);
        if size > LARGEST {
            return Err(TraceError::Size(size));
        }
        let mut payload = vec![0; usize::try_from(size).map_err(|_| TraceError::Size(size))?];
        self.fill(&mut payload)?;
        let record = parse(kind, payload)?;
        self.done = record == Record::End;
        Ok(Some(record))
    }
}

fn parse(kind: u32, payload: Vec<u8>) -> Result<Record, TraceError> {
    let name = Record::NAMES.get(kind as usize).copied().unwrap_or_default();
    let mut from = Fields(&payload, name);
    Ok(match kind {
        1 => Record::Config(String::from_utf8_lossy(&payload).into_owned()),
        2 => Record::AddressSpace { id: from.u32()?, bits: from.u32()? },
        3 => {
            let (space, kind) = (from.u32()?, from.u32()?);
            let (at, device, size) = (from.u64()?, from.u64()?, from.u64()?);
            let [_, sparse] = from.array()?;
            Record::Map { space, kind, at, device, size, sparse: sparse != 0 }
        }
        4 => {
            let (space, _) = (from.u32()?, from.u32()?);
            Record::Unmap { space, at: from.u64()?, size: from.u64()? }
        }
        5 => Record::DeviceMap { device: from.u64()?, physical: from.u64()?, size: from.u64()? },
        6 => Record::DeviceUnmap { device: from.u64()?, size: from.u64()? },
        7 => Record::Channel { id: from.i32()?, space: from.u32()? },
        8 => {
            let (kind, channel) = (from.u32()?, from.i32()?);
            Record::State { kind, channel, data: from.0.to_vec() }
        }
        9 => Record::Blob { name: from.array()?, data: from.0.to_vec() },
        10 => Record::Memory { physical: from.u64()?, size: from.u64()?, name: from.array()? },
        11 => Record::SnapshotEnd,
        12 => {
            let channel = from.i32()?;
            let (entries, prefetch, offsets) = (from.u32()?, from.u32()?, from.u32()?);
            let (count, deferred, _) = (from.u64()?, from.u32()?, from.u32()?);
            let pairs = from.words(u64::from(entries) * 2)?;
            let pair = |pair: &[u32; 2]| u64::from(pair[1]) << 32 | u64::from(pair[0]);
            Record::Submit(Submit {
                channel,
                entries: pairs.as_chunks().0.iter().map(pair).collect(),
                prefetch: from.words(prefetch.into())?,
                offsets: from.words(offsets.into())?,
                words: from.words(count)?,
                deferred: from.words(deferred.into())?,
            })
        }
        13 => {
            let (time, layers, fences) = (from.u64()?, from.u32()?, from.u32()?);
            let layer = |_| {
                // 72 bytes, of which the last 24 say how layers are mixed. That is not used yet.
                let bytes = from.bytes(72)?;
                let mut from = Fields(bytes, name);
                Ok(TraceLayer {
                    address: from.u64()?,
                    offset: from.u32()?,
                    width: from.u32()?,
                    height: from.u32()?,
                    stride: from.u32()?,
                    format: from.u32()?,
                    transform: from.u32()?,
                    crop: [from.i32()?, from.i32()?, from.i32()?, from.i32()?],
                })
            };
            let layers = (0..layers).map(layer).collect::<Result<_, TraceError>>()?;
            let fences = (0..fences).map(|_| Ok((from.i32()?, from.u32()?)));
            Record::Present { time, layers, fences: fences.collect::<Result<_, TraceError>>()? }
        }
        14 => Record::Resume { channel: from.i32()? },
        15 => Record::End,
        _ => return Err(TraceError::Kind(kind)),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use ruzstd::encoding::{CompressionLevel, compress_to_vec};

    use super::*;

    /// Bytes of a payload.
    pub fn bytes(words: &[u32], longs: &[u64]) -> Vec<u8> {
        let words = words.iter().flat_map(|word| word.to_le_bytes());
        words.chain(longs.iter().flat_map(|long| long.to_le_bytes())).collect()
    }

    /// Makes a recording out of kinds and payloads.
    pub fn make(version: u32, records: &[(u32, Vec<u8>)]) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend(bytes(&[version, 64], &[0; 6]));
        let mut stream = Vec::new();
        for (kind, payload) in records {
            stream.extend(bytes(&[*kind, 0], &[payload.len() as u64]));
            stream.extend(payload);
        }
        out.extend(compress_to_vec(&stream[..], CompressionLevel::Uncompressed));
        out
    }

    fn read(file: &[u8]) -> Result<Vec<Record>, TraceError> {
        let mut reader = TraceReader::new(file)?;
        let mut records = Vec::new();
        while let Some(record) = reader.next_record()? {
            records.push(record);
        }
        Ok(records)
    }

    #[test]
    fn every_kind_of_record_is_read() {
        let name: BlobName = std::array::from_fn(|byte| byte as u8);
        let submit = [
            bytes(&[3, 2, 1, 2], &[3]),
            bytes(&[1, 0], &[0x10, 0x20]),
            bytes(&[9, 0, 1, 7, 8, 6, 1], &[]),
        ];
        let present = [
            bytes(&[], &[77]),
            bytes(&[1, 2], &[0x5000]),
            bytes(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], &[0; 3]),
            bytes(&[4, 5, u32::MAX, 0], &[]),
        ];
        let file = make(
            2,
            &[
                (1, b"{}".to_vec()),
                (2, bytes(&[1, 40], &[0, 0])),
                (
                    3,
                    [bytes(&[1, 6], &[0x1000, 0x2000, 0x3000]), vec![0, 1, 0, 0, 0, 0, 0, 0]]
                        .concat(),
                ),
                (4, bytes(&[1, 0], &[0x1000, 0x3000])),
                (5, bytes(&[], &[1, 2, 3])),
                (6, bytes(&[], &[1, 3])),
                (7, bytes(&[5, 1], &[0])),
                (8, bytes(&[9, u32::MAX, 1], &[])),
                (9, [name.to_vec(), vec![1, 2, 3]].concat()),
                (10, [bytes(&[], &[0x4000, 3]), name.to_vec()].concat()),
                (11, vec![]),
                (12, submit.concat()),
                (13, present.concat()),
                (14, bytes(&[5, 0], &[])),
                (15, vec![]),
            ],
        );
        let layer = TraceLayer {
            address: 0x5000,
            offset: 1,
            width: 2,
            height: 3,
            stride: 4,
            format: 5,
            transform: 6,
            crop: [7, 8, 9, 10],
        };
        assert_eq!(
            read(&file).unwrap(),
            [
                Record::Config("{}".into()),
                Record::AddressSpace { id: 1, bits: 40 },
                Record::Map {
                    space: 1,
                    kind: 6,
                    at: 0x1000,
                    device: 0x2000,
                    size: 0x3000,
                    sparse: true
                },
                Record::Unmap { space: 1, at: 0x1000, size: 0x3000 },
                Record::DeviceMap { device: 1, physical: 2, size: 3 },
                Record::DeviceUnmap { device: 1, size: 3 },
                Record::Channel { id: 5, space: 1 },
                Record::State { kind: 9, channel: -1, data: vec![1, 0, 0, 0] },
                Record::Blob { name, data: vec![1, 2, 3] },
                Record::Memory { physical: 0x4000, size: 3, name },
                Record::SnapshotEnd,
                Record::Submit(Submit {
                    channel: 3,
                    entries: vec![0x10, 0x20],
                    prefetch: vec![9],
                    offsets: vec![0, 1],
                    words: vec![7, 8, 6],
                    deferred: vec![1],
                }),
                Record::Present { time: 77, layers: vec![layer], fences: vec![(4, 5), (-1, 0)] },
                Record::Resume { channel: 5 },
                Record::End,
            ]
        );
    }

    #[test]
    fn a_file_that_is_cut_off_says_so() {
        let file = make(2, &[(1, vec![b'x'; 5000]), (15, vec![])]);
        assert_eq!(read(&file).unwrap().len(), 2);
        for size in [70, 1000, file.len() - 20] {
            assert!(
                matches!(read(&file[..size]), Err(TraceError::CutOff | TraceError::Damaged(_))),
                "{size}"
            );
        }
        // The stream is whole, and its last record is not there.
        assert!(matches!(read(&make(2, &[(11, vec![])])), Err(TraceError::CutOff)));
    }

    #[test]
    fn other_files_and_versions_are_refused() {
        assert!(matches!(read(b"short"), Err(TraceError::NotATrace)));
        assert!(matches!(read(&[0; 100]), Err(TraceError::NotATrace)));
        for version in [0, 3] {
            let error = read(&make(version, &[(15, vec![])])).unwrap_err();
            assert!(error.to_string().contains(&format!("version {version}")), "{error}");
        }
        assert!(read(&make(1, &[(15, vec![])])).is_ok());
        assert!(matches!(read(&make(2, &[(16, vec![])])), Err(TraceError::Kind(16))));
        assert!(matches!(read(&make(2, &[(7, vec![0; 3])])), Err(TraceError::Short("Channel"))));
        // A submit that says it has more words than there are.
        let submit = bytes(&[1, 0, 0, 0], &[u64::MAX, 0]);
        assert!(matches!(read(&make(2, &[(12, submit)])), Err(TraceError::Short("Submit"))));
    }
}
