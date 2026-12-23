//! The blocks that files are made of: as they are, or as one Zstandard frame each, with a CRC-32C for each 16 KiB.

use std::collections::HashMap;
use std::io::Read;
use std::sync::{Arc, Mutex, PoisonError};

use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};

use super::File;
use crate::bytes::{Fault, Fields, Result, align_up, check};

/// The bytes that one CRC-32C covers.
pub(super) const SLICE: u64 = 16 * 1024;
/// The largest block, and the largest window that a frame may ask for.
const MAX_BLOCK: u32 = 1 << 20;
const MAX_BLOCKS: u64 = 4_000_000;
/// Decoded blocks that are kept, by their bytes and by their number.
const CACHE_BYTES: usize = 64 << 20;
const CACHE_BLOCKS: usize = 1024;

/// Where a block is.
#[derive(Clone, Copy)]
pub(super) struct Block {
    at: u64,
    stored: u32,
    /// Its bytes once decoded.
    pub size: u32,
    packed: bool,
    first_check: u32,
}

/// The table of blocks, and what it takes to read them.
pub(super) struct Blocks {
    file: File,
    /// 24 bytes for each block, then the checksums.
    index: Vec<u8>,
    count: u32,
    cache: Mutex<Cache>,
    /// Decoders that are not at work. There are as many as there were reads at the same time.
    decoders: Mutex<Vec<FrameDecoder>>,
}

#[derive(Default)]
struct Cache {
    /// Blocks with the time of their last use.
    blocks: HashMap<u32, (Arc<Vec<u8>>, u64)>,
    bytes: usize,
    time: u64,
}

impl Cache {
    fn get(&mut self, block: u32) -> Option<Arc<Vec<u8>>> {
        self.time += 1;
        let (bytes, used) = self.blocks.get_mut(&block)?;
        *used = self.time;
        Some(bytes.clone())
    }
    fn put(&mut self, block: u32, bytes: Arc<Vec<u8>>) {
        self.time += 1;
        self.bytes += bytes.len();
        if let Some((old, _)) = self.blocks.insert(block, (bytes, self.time)) {
            self.bytes -= old.len();
        }
        while self.bytes > CACHE_BYTES || self.blocks.len() > CACHE_BLOCKS {
            let oldest = self.blocks.iter().min_by_key(|(_, (_, used))| *used).map(|(id, _)| *id);
            let Some((old, _)) = oldest.and_then(|id| self.blocks.remove(&id)) else { return };
            self.bytes -= old.len();
        }
    }
}

impl Blocks {
    /// How many bytes the table of `count` blocks and its checksums may have.
    pub fn check_size(count: u64, checks: u64) -> Result<()> {
        if count > MAX_BLOCKS || checks.saturating_add(count * 24) > 256 << 20 {
            return Err(Fault::TooLarge("it has too many blocks"));
        }
        Ok(())
    }

    /// Checks the table of the blocks that lie in `data`.
    pub fn new(file: File, index: Vec<u8>, count: u32, data: std::ops::Range<u64>) -> Result<Self> {
        let blocks =
            Self { file, index, count, cache: Mutex::default(), decoders: Mutex::default() };
        let wrong = "a block that is wrong";
        let mut end = data.start;
        let mut checks = 0;
        for i in 0..count {
            let row = Fields(&blocks.index).part(u64::from(i) * 24, 24)?;
            row.zero(17, 3, wrong)?;
            check(row.u8(16)? <= 1, wrong)?;
            let block = blocks.get(i)?;
            check((1..=MAX_BLOCK).contains(&block.size) && block.at % 16 == 0, wrong)?;
            check((1..=MAX_BLOCK + 65536).contains(&block.stored), wrong)?;
            check(block.packed || block.stored == block.size, wrong)?;
            // What is between two blocks is free.
            check(block.at >= align_up(end, 16)? && block.at <= data.end, wrong)?;
            check(u64::from(block.stored) <= data.end - block.at, wrong)?;
            check(u64::from(block.first_check) == checks, wrong)?;
            checks += u64::from(block.size).div_ceil(SLICE);
            end = block.at + u64::from(block.stored);
        }
        check(end == data.end, "blocks that do not fill their part of the file")?;
        let size = u64::from(count) * 24 + checks * 4;
        check(size == blocks.index.len() as u64, "a wrong number of checksums")?;
        Ok(blocks)
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    pub fn get(&self, index: u32) -> Result<Block> {
        let row = Fields(&self.index).part(u64::from(index) * 24, 24)?;
        Ok(Block {
            at: row.u64(0)?,
            stored: row.u32(8)?,
            size: row.u32(12)?,
            packed: row.u8(16)? == 1,
            first_check: row.u32(20)?,
        })
    }

    /// Checks `bytes`, which start at a slice of the block and end with one, or with the block.
    fn verify(&self, block: Block, first_slice: u64, bytes: &[u8]) -> Result<()> {
        let table = u64::from(self.count) * 24 + (u64::from(block.first_check) + first_slice) * 4;
        for (i, slice) in (0..).zip(bytes.chunks(SLICE as usize)) {
            let wanted = Fields(&self.index).u32(table + i * 4)?;
            check(crc32c::crc32c(slice) == wanted, "the checksum of a block does not match")?;
        }
        Ok(())
    }

    /// Fills `out` from `offset` in a block.
    pub fn read(&self, index: u32, offset: u64, out: &mut [u8]) -> Result<()> {
        let block = self.get(index)?;
        let past = offset + out.len() as u64;
        check(past <= block.size.into(), "a read past the end of a block")?;
        if block.packed {
            let bytes = self.decoded(index, block)?;
            out.copy_from_slice(&bytes[offset as usize..past as usize]);
            return Ok(());
        }
        // Whole slices are read, as those are what can be checked.
        let first = offset / SLICE;
        let from = first * SLICE;
        let to = past.next_multiple_of(SLICE).min(block.size.into());
        if (from, to) == (offset, past) {
            self.file.read_at(block.at + from, out)?;
            return self.verify(block, first, out);
        }
        let mut whole = vec![0; (to - from) as usize];
        self.file.read_at(block.at + from, &mut whole)?;
        self.verify(block, first, &whole)?;
        out.copy_from_slice(&whole[(offset - from) as usize..][..out.len()]);
        Ok(())
    }

    /// A packed block, from the cache when it is there.
    fn decoded(&self, index: u32, block: Block) -> Result<Arc<Vec<u8>>> {
        let cached = self.cache.lock().unwrap_or_else(PoisonError::into_inner).get(index);
        if let Some(bytes) = cached {
            return Ok(bytes);
        }
        let mut stored = vec![0; block.stored as usize];
        self.file.read_at(block.at, &mut stored)?;
        let idle = self.decoders.lock().unwrap_or_else(PoisonError::into_inner).pop();
        let mut decoder = idle.unwrap_or_default();
        let mut bytes = vec![0; block.size as usize];
        decode(&mut decoder, &stored, &mut bytes)
            .ok_or(Fault::Damaged("a block that cannot be decoded"))?;
        self.verify(block, 0, &bytes)?;
        self.decoders.lock().unwrap_or_else(PoisonError::into_inner).push(decoder);
        let bytes = Arc::new(bytes);
        self.cache.lock().unwrap_or_else(PoisonError::into_inner).put(index, bytes.clone());
        Ok(bytes)
    }
}

/// Decodes one frame without a dictionary, which has to fill `out` and to end where `frame` does.
fn decode(decoder: &mut FrameDecoder, mut frame: &[u8], mut out: &mut [u8]) -> Option<()> {
    let header = frame.get(..5)?;
    let descriptor = header[4];
    if header[..4] != [0x28, 0xb5, 0x2f, 0xfd] || descriptor & 0x1b != 0 {
        return None;
    }
    let single = descriptor & 0x20 != 0;
    let size_at = 5 + usize::from(!single);
    let size = match descriptor >> 6 {
        0 if single => u64::from(*frame.get(size_at)?),
        0 => return None,
        1 => u64::from(u16::from_le_bytes(frame.get(size_at..)?.first_chunk().copied()?)) + 256,
        2 => u64::from(u32::from_le_bytes(frame.get(size_at..)?.first_chunk().copied()?)),
        _ => u64::from_le_bytes(frame.get(size_at..)?.first_chunk().copied()?),
    };
    if size != out.len() as u64 {
        return None;
    }
    decoder.set_max_window_size(MAX_BLOCK.into());
    decoder.init(&mut frame).ok()?;
    loop {
        // Few bytes at a time, so that a frame which holds more than it says is not decoded to its end.
        let done =
            decoder.decode_blocks(&mut frame, BlockDecodingStrategy::UptoBytes(1 << 18)).ok()?;
        let count = decoder.read(out).ok()?;
        out = &mut out[count..];
        if decoder.can_collect() != 0 {
            return None;
        }
        if done {
            return (out.is_empty() && frame.is_empty()).then_some(());
        }
    }
}
