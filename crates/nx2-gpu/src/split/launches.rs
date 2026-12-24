//! The compute launches that the back will start, so that the front knows where they write before the back comes to them
//! (`FrontQmdView` in `video_core/front_qmd.h` and `FrontNoteUpload` in `engines/kepler_compute.cpp` of Lichii).
//!
//! The front does the scheduling of the launches ([`NativeQmdScheduler`]) a second time on a table of its own. It reads a QMD
//! where the back will find it: in memory, once the back did all writes there, and else in what it sent to be written there.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Different from the C++: a signal is looked at before it is sent, so nothing has to be held back meanwhile. One whose QMD the
// front cannot read is not tried again later: the table is lost, and the back's is taken over once it did everything. The
// values of releases are not noted, as the back promises them.

use std::collections::VecDeque;

use super::writes::Writes;
use crate::memory_manager::{DAddr, GPUVAddr, MemoryManager};
use crate::native_qmd::{Descriptor, Host, NativeQmdScheduler};
use crate::renderer::View;

/// `MaxUploadBytes`.
const LARGEST_UPLOAD: u64 = 2048;
/// How many inline QMDs and uploads are kept.
const INLINE: usize = 256;
const UPLOADS: usize = 128;
/// Uploads that are put together for one read, at most.
const CHAIN: usize = 8;
const QMD_BYTES: usize = 256;
/// The bytes of a place in [`Writes`].
const GRANULE: u64 = 256;

/// `InlineWrite`: a QMD in a list, which the back writes to memory.
struct Inline {
    device: DAddr,
    position: u64,
    qmd: Descriptor,
}

/// `KeptUpload`: data in a list, which the back writes to memory.
struct Upload {
    space: u32,
    at: GPUVAddr,
    bytes: Vec<u8>,
    position: u64,
    /// The last write to its places before it.
    before: u64,
}

/// What the front needs for reading memory as the back will.
#[derive(Clone, Copy)]
pub(super) struct Eye<'a> {
    pub memory: MemoryManager<'a>,
    /// The number of the address space.
    pub space: u32,
    pub writes: &'a Writes,
    pub view: &'a dyn View,
    /// How far the back is.
    pub ran: u64,
}

impl Eye<'_> {
    /// `MemoryWritesTarget`.
    fn target(&self, at: GPUVAddr, size: u64) -> u64 {
        let runs = self.memory.runs(at, size as usize).0.into_iter();
        let targets = runs.map(|(place, part)| self.writes.memory_target(place, part.len() as u64));
        targets.max().unwrap_or(0)
    }
}

/// What a signal does.
#[derive(Default)]
pub(super) struct Signalled {
    /// Where launches release, and how many bytes.
    pub releases: Vec<(GPUVAddr, u64)>,
    /// Where launches write. `None` when that is not known.
    pub places: Option<Vec<(DAddr, u64)>>,
}

/// `FrontQmdView`: one for all channels, as they share the back's table.
#[derive(Default)]
pub(super) struct Launches {
    table: NativeQmdScheduler,
    /// `synced`: the table is as the back's will be.
    is_known: bool,
    inline: VecDeque<Inline>,
    uploads: VecDeque<Upload>,
}

impl Launches {
    pub const fn is_known(&self) -> bool {
        self.is_known
    }

    /// `TakeOver`: the back did everything that was sent, and this is its table.
    pub fn take_over(&mut self, table: NativeQmdScheduler) {
        (self.table, self.is_known) = (table, true);
    }

    /// `Lose`.
    pub const fn lose(&mut self) {
        self.is_known = false;
    }

    /// `NoteInlineWrite`. `releases` are those of the launches that the same method starts, which come after.
    pub fn note_inline(
        &mut self,
        memory: MemoryManager<'_>,
        device: DAddr,
        qmd: Descriptor,
        position: u64,
        releases: &[(GPUVAddr, u64)],
    ) {
        if releases.iter().any(|&release| overlaps(memory, release, device)) {
            return;
        }
        if self.inline.len() == INLINE {
            self.inline.pop_front();
        }
        self.inline.push_back(Inline { device, position, qmd });
    }

    /// `ReadPatched`: reads memory as the back will find it. `false` when the front cannot tell.
    fn read(&self, eye: &Eye<'_>, at: GPUVAddr, out: &mut [u8]) -> bool {
        let size = out.len();
        let Some(device) = eye.memory.runs(at, size).0.whole(size) else { return false };
        if eye.view.may_be_gpu_written(device, size as u64) {
            return false;
        }
        let mut last = eye.writes.memory_target(device, size as u64);
        let granule = at & !(GRANULE - 1);
        let (mut chain, mut base) = (Vec::new(), None);
        while last > eye.ran {
            if at + size as u64 > granule + GRANULE || chain.len() == CHAIN {
                return false;
            }
            let place = device & !(GRANULE - 1);
            // Both are in the order of their positions, and no position comes twice.
            let write = self.inline.binary_search_by_key(&last, |write| write.position);
            let write = write.ok().map(|i| &self.inline[i]);
            if let Some(write) = write.filter(|write| write.device == place) {
                base = Some(&write.qmd);
                break;
            }
            let is_there = |upload: &&Upload| {
                upload.space == eye.space
                    && upload.at < granule + GRANULE
                    && granule < upload.at + upload.bytes.len() as u64
            };
            let upload = self.uploads.binary_search_by_key(&last, |upload| upload.position);
            let upload = upload.ok().map(|i| &self.uploads[i]).filter(is_there);
            let Some(upload) = upload else { return false };
            chain.push(upload);
            last = upload.before;
        }
        let from = (at - granule) as usize;
        match base {
            Some(qmd) => {
                let bytes: Vec<u8> = qmd.iter().flat_map(|word| word.to_le_bytes()).collect();
                out.copy_from_slice(&bytes[from..from + size]);
            }
            None if !eye.memory.read_block_unsafe(at, out) => return false,
            None => {}
        }
        for upload in chain.into_iter().rev() {
            let end = upload.at + upload.bytes.len() as u64;
            let (first, end) = (upload.at.max(at), end.min(at + size as u64));
            if first < end {
                let bytes = &upload.bytes[(first - upload.at) as usize..(end - upload.at) as usize];
                out[(first - at) as usize..(end - at) as usize].copy_from_slice(bytes);
            }
        }
        true
    }

    /// `Signal`: what the back will do for an action on the QMD at `address`. `inline` is the QMD that it writes there right
    /// before. `None` when the front does not know it.
    pub fn signal(
        &mut self,
        eye: &Eye<'_>,
        address: GPUVAddr,
        argument: u32,
        inline: Option<&Descriptor>,
    ) -> Option<Signalled> {
        if !self.is_known {
            return None;
        }
        let mut table = std::mem::take(&mut self.table);
        let done = Signalled { releases: Vec::new(), places: Some(Vec::new()) };
        let inline = inline.map(|qmd| (address, qmd));
        let mut attempt = Attempt { launches: self, eye, inline, done, is_lost: false };
        // The back says what is wrong with it.
        let _ = table.signal(address, argument, &mut attempt);
        let Attempt { done, is_lost, .. } = attempt;
        (self.table, self.is_known) = (table, !is_lost);
        (!is_lost).then_some(done)
    }
}

/// `ReleasedInto`, for one release: whether it writes into the QMD at `device`.
fn overlaps(memory: MemoryManager<'_>, (at, size): (GPUVAddr, u64), device: DAddr) -> bool {
    let mut runs = memory.runs(at, size as usize).0.into_iter();
    runs.any(|(place, part)| {
        place < device + QMD_BYTES as u64 && device < place + part.len() as u64
    })
}

/// `Attempt`.
struct Attempt<'a> {
    launches: &'a Launches,
    eye: &'a Eye<'a>,
    inline: Option<(GPUVAddr, &'a Descriptor)>,
    done: Signalled,
    is_lost: bool,
}

impl Host for Attempt<'_> {
    fn read(&mut self, address: u64) -> Option<Descriptor> {
        let memory = self.eye.memory;
        if self.is_lost || !memory.is_fully_mapped_range(address, QMD_BYTES) {
            return None;
        }
        let device = memory.gpu_to_cpu_address(address)?;
        let is_released =
            self.done.releases.iter().any(|&release| overlaps(memory, release, device));
        let known = match self.inline {
            _ if is_released => None,
            Some((place, qmd)) if place == address => Some(*qmd),
            _ => {
                let mut bytes = [0; QMD_BYTES];
                let is_read = self.launches.read(self.eye, address, &mut bytes);
                let word = |at: usize| u32::from_le_bytes(bytes.as_chunks::<4>().0[at]);
                is_read.then(|| std::array::from_fn(word))
            }
        };
        self.is_lost = known.is_none();
        known
    }

    fn dispatch(&mut self, qmd: &Descriptor) -> bool {
        let Eye { memory, space, view, .. } = *self.eye;
        let read = |at: GPUVAddr, out: &mut [u8]| self.launches.read(self.eye, at, out);
        let places = view.launch_writes(memory, space, qmd, &read);
        self.done.places = self.done.places.take().zip(places).map(|(mut all, places)| {
            all.extend(places);
            all
        });
        true
    }

    fn release(&mut self, address: u64, _payload: u32, flags: u32) -> bool {
        let size = if flags >> 30 == 0 { 16 } else { 4 };
        if !self.eye.memory.is_fully_mapped_range(address, size) {
            return false;
        }
        self.done.releases.push((address, size as u64));
        true
    }
}

/// The upload that a channel's compute class is in, until all of its words were sent.
#[derive(Default)]
pub(super) struct UploadKeeper(Option<Kept>);

struct Kept {
    at: GPUVAddr,
    size: u64,
    before: u64,
    /// The last write to its places, which is its own.
    last: u64,
    words: Vec<u32>,
}

impl UploadKeeper {
    /// One begins, of one line.
    pub fn begin(&mut self, eye: &Eye<'_>, at: GPUVAddr, size: u64) {
        self.0 = (1..=LARGEST_UPLOAD).contains(&size).then(|| {
            let before = eye.target(at, size);
            Kept { at, size, before, last: before, words: Vec::new() }
        });
    }

    /// Another kind begins.
    pub fn end(&mut self) {
        self.0 = None;
    }

    /// Words are about to be sent. Something else that wrote there, or that it goes elsewhere now, ends it.
    pub fn check(&mut self, eye: &Eye<'_>, at: GPUVAddr, size: u64) {
        if let Some(kept) = &self.0
            && (kept.at, kept.size, kept.last) != (at, size, eye.target(at, size))
        {
            self.0 = None;
        }
    }

    /// They were sent and noted.
    pub fn sent(&mut self, launches: &mut Launches, eye: &Eye<'_>, words: &[u32], is_last: bool) {
        let Some(kept) = &mut self.0 else { return };
        kept.last = eye.target(kept.at, kept.size);
        kept.words.extend_from_slice(words);
        if !is_last || (kept.words.len() as u64) * 4 < kept.size {
            return;
        }
        let Some(kept) = self.0.take() else { return };
        let mut bytes: Vec<u8> = kept.words.iter().flat_map(|word| word.to_le_bytes()).collect();
        bytes.truncate(kept.size as usize);
        if launches.uploads.len() == UPLOADS {
            launches.uploads.pop_front();
        }
        launches.uploads.push_back(Upload {
            space: eye.space,
            at: kept.at,
            bytes,
            position: kept.last,
            before: kept.before,
        });
    }
}

#[cfg(test)]
mod tests {
    use nx2_mem::PhysicalMemory;
    use nx2_types::GpuVa;

    use super::*;
    use crate::space::{Memory, Space};

    /// The card wrote the page at 0x3000.
    struct Caches;
    impl View for Caches {
        fn may_be_gpu_written(&self, addr: DAddr, _: u64) -> bool {
            addr >> 12 == 3
        }
        fn may_hold_images(&self, _: DAddr, _: u64) -> bool {
            false
        }
        fn may_hold_reports(&self, _: DAddr, _: u64) -> bool {
            false
        }
        /// The address in the constant buffer that word 32 names.
        fn launch_writes(
            &self,
            _: MemoryManager<'_>,
            _: u32,
            qmd: &Descriptor,
            read: &dyn Fn(GPUVAddr, &mut [u8]) -> bool,
        ) -> Option<Vec<(DAddr, u64)>> {
            let mut place = [0; 8];
            read(qmd[32].into(), &mut place).then(|| vec![(u64::from_le_bytes(place), 0x40)])
        }
    }

    const AT: GPUVAddr = 0x1_0000;

    fn qmd(constants: GPUVAddr, dependencies: u32) -> Descriptor {
        let mut words = [0; 64];
        (words[4], words[18], words[32]) = (dependencies << 14, 0x30, constants as u32);
        (words[12], words[13], words[14]) = (1, 1, 1);
        words
    }

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    fn a_launch_is_read_as_the_back_will_find_it() {
        let memory = Memory::new(PhysicalMemory::new(0x1_0000));
        let mut space = Space::default();
        space.map(GpuVa(AT), 0, 0x8000, 6);
        let memory = MemoryManager { space: Some(&space), memory: &memory };
        let (first, constants) = (AT + 0x1000, AT + 0x2000);
        memory.write_block_unsafe(first, &bytes(&qmd(constants, 0)));
        memory.write_block_unsafe(constants, &0x5000_u64.to_le_bytes());
        let mut writes = Writes::default();
        let mut launches = Launches::default();
        macro_rules! eye {
            ($ran:expr) => {
                Eye { memory, space: 0, writes: &writes, view: &Caches, ran: $ran }
            };
        }
        let places = |done: Option<Signalled>| done.and_then(|done| done.places);
        // The table is not known yet, and then it is.
        assert!(launches.signal(&eye!(0), first, 3, None).is_none());
        launches.take_over(NativeQmdScheduler::default());
        let done = launches.signal(&eye!(0), first, 3, None);
        assert_eq!(places(done), Some(vec![(0x5000, 0x40)]));

        // Two uploads that the back did not do: the address, and half of it again.
        let mut kept = UploadKeeper::default();
        for (at, words, position) in [(constants, &[0x6000, 1][..], 7), (constants + 4, &[0], 9)] {
            let size = words.len() as u64 * 4;
            kept.begin(&eye!(0), at, size);
            kept.check(&eye!(0), at, size);
            writes.note(at - AT, size, position);
            kept.sent(&mut launches, &eye!(0), words, true);
        }
        let done = launches.signal(&eye!(0), first, 3, None);
        assert_eq!(places(done), Some(vec![(0x6000, 0x40)]));
        // Behind both, memory has it, whatever it is.
        let done = launches.signal(&eye!(9), first, 3, None);
        assert_eq!(places(done), Some(vec![(0x5000, 0x40)]));

        // A QMD in a list, to which an upload adds. It waits for another launch.
        let second = AT + 0x1100;
        writes.note(second - AT, 256, 10);
        launches.note_inline(memory, second - AT, qmd(0, 1), 10, &[]);
        kept.begin(&eye!(0), second + 32 * 4, 4);
        writes.note(second - AT + 32 * 4, 4, 11);
        kept.sent(&mut launches, &eye!(0), &[constants as u32], true);
        assert_eq!(places(launches.signal(&eye!(0), second, 3, None)), Some(vec![]));
        assert_eq!(places(launches.signal(&eye!(0), second, 7, None)), Some(vec![(0x6000, 0x40)]));
    }

    #[test]
    fn what_the_front_cannot_know_loses_the_table() {
        let memory = Memory::new(PhysicalMemory::new(0x1_0000));
        let mut space = Space::default();
        space.map(GpuVa(AT), 0, 0x8000, 6);
        let memory = MemoryManager { space: Some(&space), memory: &memory };
        let mut writes = Writes::default();
        let mut launches = Launches::default();
        let launch = qmd(AT + 0x3000, 0);
        // The place of the constants was written by the card: only where it writes is not known.
        launches.take_over(NativeQmdScheduler::default());
        let eye = Eye { memory, space: 0, writes: &writes, view: &Caches, ran: 0 };
        let done = launches.signal(&eye, AT + 0x1000, 3, Some(&launch));
        assert!(done.is_some_and(|done| done.places.is_none()) && launches.is_known());
        // The QMD itself is there.
        assert!(launches.signal(&eye, AT + 0x3000, 3, None).is_none() && !launches.is_known());
        // A write to anywhere is still to be done.
        launches.take_over(NativeQmdScheduler::default());
        writes.note_anywhere(5);
        let eye = Eye { memory, space: 0, writes: &writes, view: &Caches, ran: 4 };
        assert!(launches.signal(&eye, AT + 0x1000, 3, None).is_none() && !launches.is_known());
    }

    #[test]
    fn an_upload_that_something_else_writes_to_is_not_kept() {
        let memory = Memory::new(PhysicalMemory::new(0x1_0000));
        let mut space = Space::default();
        space.map(GpuVa(AT), 0, 0x8000, 6);
        let memory = MemoryManager { space: Some(&space), memory: &memory };
        let mut writes = Writes::default();
        let (mut launches, mut kept) = (Launches::default(), UploadKeeper::default());
        let eye = Eye { memory, space: 0, writes: &writes, view: &Caches, ran: 0 };
        kept.begin(&eye, AT, 8);
        writes.note(0, 4, 3);
        let eye = Eye { memory, space: 0, writes: &writes, view: &Caches, ran: 0 };
        kept.check(&eye, AT, 8);
        kept.sent(&mut launches, &eye, &[1, 2], true);
        assert!(launches.uploads.is_empty());
    }
}
