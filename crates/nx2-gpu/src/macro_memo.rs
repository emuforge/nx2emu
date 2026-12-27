//! `video_core/macro_memo.h` (upstream reference): what calls of macros did that depend on nothing but their start, their parameters and
//! the words of the macros' memory that they read. A call that repeats one does the same writes again, and is not run.
//!
//! It is for hosts that no macro is compiled for: compiled code is faster than a lookup.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Left out are the counts for a log (`Statistics`). Different from the upstream reference: calls that write the macros' memory to the guest's,
// or a sync into it (`MME_DMA_WRITE`, `MME_DMA_SYNC`), are not kept. A kept call changes the macros' memory before it writes
// its methods, so that these would find the wrong words there.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;

use crate::macro_engine::MOVES_DATA;
use crate::mme::{self, Code, Error, Host, Registers};

/// The keys are hashes already.
#[derive(Default)]
struct MacroMemoHash(u64);

impl Hasher for MacroMemoHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("a key is one number");
    }
    fn write_u64(&mut self, key: u64) {
        self.0 = key;
    }
}

const NO_RECORD: u32 = u32::MAX;
/// Start, and the numbers of parameters, data reads, data writes and writes. Those come behind it, all but the parameters
/// as pairs.
const HEADER_WORDS: usize = 5;
const MAX_ARENA_WORDS: usize = 1 << 22;

/// `Effects`: where the arena has the pairs of a call.
struct Found {
    data_writes: Range<usize>,
    writes: Range<usize>,
}

/// `BasicMacroMemo`.
pub(crate) struct Memo {
    /// Where the record of a call begins, by its hash.
    entries: HashMap<u64, u32, BuildHasherDefault<MacroMemoHash>>,
    arena: Vec<u32>,
    /// `Compact`'s new arena, kept for its room.
    compacted: Vec<u32>,
    /// The last record that was found or stored for a start, and that start.
    last_by_start: Vec<(u32, u32)>,
    generation: u64,
    /// The parameters and the writes of the call that runs.
    parameters: Vec<u32>,
    writes: Vec<[u32; 2]>,
}

impl Default for Memo {
    fn default() -> Self {
        Self {
            entries: HashMap::default(),
            arena: Vec::new(),
            compacted: Vec::new(),
            last_by_start: vec![(0, NO_RECORD); 256],
            generation: 0,
            parameters: Vec::new(),
            writes: Vec::new(),
        }
    }
}

fn hash(start: u32, parameters: &[u32]) -> u64 {
    let hash = 0x9e37_79b9_7f4a_7c15 ^ u64::from(start) << 32 ^ parameters.len() as u64;
    parameters.iter().fold(hash, |hash, word| {
        let hash = (hash ^ u64::from(*word)).wrapping_mul(0xff51_afd7_ed55_8ccd);
        hash ^ hash >> 32
    })
}

/// Notes the writes of a call.
struct Recorder<'a, H> {
    host: &'a mut H,
    writes: &'a mut Vec<[u32; 2]>,
    moves_data: bool,
}

impl<H: Host> Host for Recorder<'_, H> {
    fn registers(&self) -> Registers<'_> {
        self.host.registers()
    }

    fn read_register(&mut self, method: u32) -> u32 {
        self.host.read_register(method)
    }

    fn write(&mut self, method: u32, value: u32, fifo: &mut Vec<u32>, data: &mut [u32]) -> bool {
        self.writes.push([method, value]);
        self.moves_data |= MOVES_DATA.contains(&(method as usize));
        self.host.write(method, value, fifo, data)
    }
}

impl Memo {
    /// Runs a macro of `code` for up to `most` instructions, or does again what an earlier call did. `generation` changes with
    /// the code.
    #[expect(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        most: u32,
        generation: u64,
        code: &mut Code,
        start: u32,
        fifo: &mut Vec<u32>,
        data: &mut [u32],
        host: &mut impl Host,
    ) -> Result<(), Error> {
        self.synchronize(generation);
        if let Some(Found { data_writes, writes }) = self.find(start, fifo, data) {
            for &[at, value] in self.arena[data_writes].as_chunks().0 {
                data[at as usize] = value;
            }
            for &[method, value] in self.arena[writes].as_chunks().0 {
                if !host.write(method, value, fifo, data) {
                    return Err(Error::UnsupportedEmit);
                }
            }
            return Ok(());
        }
        // The interpreter uses up the parameters.
        self.parameters.clone_from(fifo);
        self.writes.clear();
        let mut recorder = Recorder { host, writes: &mut self.writes, moves_data: false };
        mme::run(most, code, start, fifo, data, &mut recorder)?;
        let effects = &code.effects;
        if !recorder.moves_data && !effects.reads_registers && !effects.rereads_data {
            self.store(start, &effects.data_reads, &effects.data_writes);
        }
        Ok(())
    }

    /// Forgets every call when the macro code is no longer the code they ran.
    fn synchronize(&mut self, generation: u64) {
        if generation != self.generation {
            self.generation = generation;
            self.clear();
        }
    }

    fn clear(&mut self) {
        self.arena.clear();
        self.entries.clear();
        self.last_by_start.fill((0, NO_RECORD));
    }

    /// An earlier call with this start and these parameters whose data reads still hold.
    fn find(&mut self, start: u32, parameters: &[u32], data: &[u32]) -> Option<Found> {
        // Many calls repeat the previous call of the same macro.
        let slot = start as usize % self.last_by_start.len();
        let (last, record) = self.last_by_start[slot];
        if last == start && record != NO_RECORD {
            let found = self.matches(record, start, parameters, data);
            if found.is_some() {
                return found;
            }
        }
        let record = *self.entries.get(&hash(start, parameters))?;
        let found = self.matches(record, start, parameters, data)?;
        self.last_by_start[slot] = (start, record);
        Some(found)
    }

    /// Whether the record is this call with its data reads holding.
    fn matches(&self, at: u32, start: u32, parameters: &[u32], data: &[u32]) -> Option<Found> {
        let record = &self.arena[at as usize..];
        let [reads, data_writes, writes] =
            [record[2], record[3], record[4]].map(|n| n as usize * 2);
        if record[0] != start
            || record[1] as usize != parameters.len()
            || record[HEADER_WORDS..][..parameters.len()] != *parameters
        {
            return None;
        }
        let first = HEADER_WORDS + parameters.len();
        let mut pairs = record[first..][..reads].as_chunks().0.iter();
        if !pairs.all(|&[at, value]| data.get(at as usize) == Some(&value)) {
            return None;
        }
        let first = at as usize + first + reads;
        let second = first + data_writes;
        Some(Found { data_writes: first..second, writes: second..second + writes })
    }

    /// Keeps the call that ran last.
    fn store(&mut self, start: u32, data_reads: &[[u32; 2]], data_writes: &[[u32; 2]]) {
        let parameters = &self.parameters;
        let hash = hash(start, parameters);
        let all = [data_reads, data_writes, &self.writes];
        let counts = all.map(|pairs| pairs.len() as u32);
        let header = [start, parameters.len() as u32, counts[0], counts[1], counts[2]];
        // A call stored again (its data reads no longer held) usually has the same shape: rewrite its record in place, or the
        // arena fills with stale copies.
        if let Some(&at) = self.entries.get(&hash) {
            let (head, rest) = self.arena[at as usize..].split_at_mut(HEADER_WORDS);
            if *head == header && rest[..parameters.len()] == **parameters {
                let words = all.into_iter().flatten().flatten();
                rest[parameters.len()..].iter_mut().zip(words).for_each(|(to, word)| *to = *word);
                return;
            }
        }
        if self.arena.len() >= MAX_ARENA_WORDS {
            self.compact();
        }
        let at = self.arena.len() as u32;
        self.arena.extend(header);
        self.arena.extend(&self.parameters);
        for pairs in [data_reads, data_writes, &self.writes] {
            self.arena.extend(pairs.as_flattened());
        }
        self.entries.insert(hash, at);
        let slot = start as usize % self.last_by_start.len();
        self.last_by_start[slot] = (start, at);
    }

    /// Copies the records still in the map to a new arena: a call stored again with another shape leaves its old record behind.
    /// Clears only when the live records alone would fill most of it.
    fn compact(&mut self) {
        self.compacted.clear();
        for at in self.entries.values_mut() {
            let record = &self.arena[*at as usize..];
            let pairs = record[2] + record[3] + record[4];
            let words = HEADER_WORDS + record[1] as usize + 2 * pairs as usize;
            *at = self.compacted.len() as u32;
            self.compacted.extend(&record[..words]);
        }
        std::mem::swap(&mut self.arena, &mut self.compacted);
        self.last_by_start.fill((0, NO_RECORD));
        if self.arena.len() >= MAX_ARENA_WORDS / 4 * 3 {
            self.clear();
        }
    }
}
