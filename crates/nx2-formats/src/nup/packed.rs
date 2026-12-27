//! Files that are packed as Zstandard frames, one after another, over their whole length.
//!
//! Such a file can only be decoded from its start. What was decoded is kept in parts for a while, and so are the
//! decoders, each where it stopped. A read that no decoder is in front of starts at the beginning again.

use std::io::{self, BufRead, BufReader, Read};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};

use crate::cache::Cache;
use crate::{File, Source};

/// How much is decoded and kept at a time.
const PART: u64 = 1 << 20;
/// The largest window that a frame may ask for, as in the upstream reference.
const MAX_WINDOW: u64 = 128 << 20;
const CACHE_BYTES: usize = 256 << 20;
/// Decoders that are kept. Each can hold a window.
const IDLE: usize = 8;

/// Bytes of the container from one place to another, in order.
pub(super) struct Extent {
    pub file: File,
    pub at: u64,
    pub end: u64,
}

impl Read for Extent {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let count = (self.end - self.at).min(out.len() as u64) as usize;
        self.file.read_at(self.at, &mut out[..count])?;
        self.at += count as u64;
        Ok(count)
    }
}

/// A decoder that is somewhere in a file.
struct Stream {
    file: u32,
    /// The next part that comes out of it.
    part: u64,
    input: BufReader<Extent>,
    decoder: FrameDecoder,
    started: bool,
}

fn damaged(why: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.to_string())
}

impl Stream {
    fn new(file: u32, extent: Extent) -> Self {
        let mut decoder = FrameDecoder::new();
        decoder.set_max_window_size(MAX_WINDOW);
        Self { file, part: 0, input: BufReader::new(extent), decoder, started: false }
    }

    /// Decodes until there is something to take. False at the end of the last frame.
    fn more(&mut self) -> io::Result<bool> {
        while self.decoder.can_collect() == 0 {
            if self.started && !self.decoder.is_finished() {
                let some = BlockDecodingStrategy::UptoBlocks(1);
                self.decoder.decode_blocks(&mut self.input, some).map_err(damaged)?;
            } else if self.input.fill_buf()?.is_empty() {
                return Ok(false);
            } else {
                self.decoder.init(&mut self.input).map_err(damaged)?;
                self.started = true;
            }
        }
        Ok(true)
    }

    /// The next part, `len` bytes long. The last one has to end where the frames do.
    fn next(&mut self, len: usize, last: bool) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0; len];
        let mut done = 0;
        while done < len {
            if !self.more()? {
                return Err(damaged("a packed file that is shorter than it says"));
            }
            done += self.decoder.read(&mut bytes[done..])?;
        }
        if last && self.more()? {
            return Err(damaged("a packed file that is longer than it says"));
        }
        self.part += 1;
        Ok(bytes)
    }
}

/// What all packed files of a container share.
pub(super) struct Decoders {
    cache: Mutex<Cache<(u32, u64)>>,
    idle: Mutex<Vec<Stream>>,
}

impl Default for Decoders {
    fn default() -> Self {
        Self { cache: Mutex::new(Cache::new(CACHE_BYTES)), idle: Mutex::default() }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One packed file.
pub(super) struct Packed {
    pub shared: Arc<Decoders>,
    /// Its number in the container.
    pub index: u32,
    pub file: File,
    /// Where its frames are.
    pub stored: std::ops::Range<u64>,
    /// Its bytes once decoded.
    pub size: u64,
}

impl Packed {
    fn part(&self, part: u64) -> io::Result<Arc<Vec<u8>>> {
        if let Some(bytes) = lock(&self.shared.cache).get((self.index, part)) {
            return Ok(bytes);
        }
        let mut stream = self.stream(part);
        loop {
            let at = stream.part;
            let start = at * PART;
            let len = (self.size - start).min(PART);
            let last = start + len == self.size;
            let bytes = Arc::new(stream.next(len as usize, last)?);
            lock(&self.shared.cache).put((self.index, at), bytes.clone());
            if at < part {
                continue;
            }
            if !last {
                let mut idle = lock(&self.shared.idle);
                if idle.len() == IDLE {
                    idle.remove(0);
                }
                idle.push(stream);
            }
            return Ok(bytes);
        }
    }

    /// The idle decoder that is the nearest before `part`, or a new one.
    fn stream(&self, part: u64) -> Stream {
        let mut idle = lock(&self.shared.idle);
        let nearest = (0..idle.len())
            .filter(|&i| idle[i].file == self.index && idle[i].part <= part)
            .max_by_key(|&i| idle[i].part);
        nearest.map(|i| idle.remove(i)).unwrap_or_else(|| {
            let extent =
                Extent { file: self.file.clone(), at: self.stored.start, end: self.stored.end };
            Stream::new(self.index, extent)
        })
    }
}

impl Source for Packed {
    fn size(&self) -> u64 {
        self.size
    }

    fn read_at(&self, mut offset: u64, mut out: &mut [u8]) -> io::Result<()> {
        if offset.checked_add(out.len() as u64).is_none_or(|end| end > self.size) {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        while !out.is_empty() {
            let within = (offset % PART) as usize;
            let bytes = self.part(offset / PART)?;
            let (here, rest) = out.split_at_mut(out.len().min(bytes.len() - within));
            here.copy_from_slice(&bytes[within..within + here.len()]);
            offset += here.len() as u64;
            out = rest;
        }
        Ok(())
    }
}
