//! The graphics server's session for the graphics processor: 497 of the server gives it.
//!
//! Its numbers and meanings are the reference, mostly guesses.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use nx2_kernel::ipc::{KernelCalls, Signal};
use nx2_types::{GpuVa, ResultCode};

use crate::framework::{
    Answer, Call, Command, Events, Interface, Out, done, event, guess, real, results,
};
use crate::graphics::{ZEROS, handle};
use crate::images::{long, words};
use crate::saves::lock;
use crate::spaces::codes::{BAD_SIZE, NO_ROOM, NOT_THERE};
use crate::spaces::{END, FIRST, Spaces, pieces};
use crate::sparse::{Source, TileRequest};

/// Jobs that can run at a time. Each has an event.
const JOBS: u32 = 32;
/// Memory of this size holds the semaphores of queues: the graphics processor releases them in the second page, and waits for
/// them in the first (nx2_gsv.h:547-551).
const SEMAPHORES: u64 = 0x2000;
/// Numbers for devices. 0 is not a valid one.
const DEVICES: usize = 256;
/// `SparseRegionFlag`, in word 5 of 214.
const SPARSE_REGION_FLAG: u32 = 0x200;

#[derive(Default)]
struct Shared {
    /// Signalled when the job of its number is done.
    jobs: Events<u32>,
    devices: Vec<bool>,
    /// Where they start, and their sizes.
    memories: BTreeMap<u32, (u64, u64)>,
}

/// The session. A second one, from command 22, is for the same jobs.
pub struct GpuSession {
    shared: Arc<Mutex<Shared>>,
    spaces: Arc<Spaces>,
}

/// Nobody waits for it.
struct Nobody;

impl Signal for Nobody {
    fn signal(&self) {}
}

impl GpuSession {
    pub(crate) fn new(spaces: Arc<Spaces>) -> Self {
        Self { shared: Arc::default(), spaces }
    }
    fn handshake(&mut self, call: &mut Call<'_>) -> Answer {
        Out::new().bytes(8, &call.params().bytes::<8>(8)?).reply()
    }
    /// The first and the last job.
    fn jobs(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).u32(JOBS - 1).reply()
    }
    fn job_event(&mut self, call: &mut Call<'_>) -> Answer {
        let job = call.params().u32()?;
        if job >= JOBS {
            return Err(results::UNKNOWN.into());
        }
        event(lock(&self.shared).jobs.get(job, call.kernel).0)
    }
    /// What says that a job is done.
    fn job(&self, job: u32, call: &mut Call<'_>) -> Result<Arc<dyn Signal>, ResultCode> {
        if job >= JOBS {
            return Err(results::UNKNOWN);
        }
        let event = lock(&self.shared).jobs.get(job, call.kernel).0;
        Ok(call.kernel.signaller(event))
    }
    /// What it starts is not known. It is done at once.
    fn start(&mut self, call: &mut Call<'_>) -> Answer {
        self.job(call.params().u32()?, call)?.signal();
        done()
    }
    /// The caller's memory from its first to its last address. What comes after them is not known.
    fn create_memory(&mut self, call: &mut Call<'_>) -> Answer {
        let words = words::<4>(call)?;
        // Two bytes, with something else behind them.
        let rest = call.request.data[16..].as_chunks::<4>().0;
        if !matches!(rest, [] | [[0, ..], [1, ..]]) {
            let what = "graphics processor session 101: words 4 on are not understood";
            call.journal.once(format!("{what}: {rest:x?}"));
        }
        let (first, last) = (long(&words, 0), long(&words, 2));
        let pieces = pieces(call.memory(), first, last)?;
        let hold = call.kernel.hold_pages(&pieces);
        let memory = self.spaces.add_memory(pieces, Arc::new(hold))?;
        let size = last - first + 1;
        if size == SEMAPHORES {
            self.spaces.gpu.semaphore_region(GpuVa(first), true);
        }
        lock(&self.shared).memories.insert(memory, (first, size));
        Out::new().u32(memory).reply()
    }
    /// The game uses the memory for something else once the job is done.
    fn destroy_memory(&mut self, call: &mut Call<'_>) -> Answer {
        let [memory, job] = words(call)?;
        let done_signal = self.job(job, call)?;
        self.spaces.remove_memory(memory, done_signal)?;
        let gone = lock(&self.shared).memories.remove(&memory);
        self.no_semaphores(gone);
        done()
    }
    /// The semaphores of a memory that is gone are not mirrored any more.
    fn no_semaphores(&self, gone: Option<(u64, u64)>) {
        if let Some((first, SEMAPHORES)) = gone {
            self.spaces.gpu.semaphore_region(GpuVa(first), false);
        }
    }
    /// It is done at once: work that the game hands in from here on sees the memory.
    ///
    /// After the offset come what the requests of 216 have, too: whether the memory is only read, whether it is cached, the
    /// wanted kind, and the other kind. That is a guess from their order and their values.
    fn map(&mut self, call: &mut Call<'_>) -> Answer {
        let words = words::<16>(call)?;
        let ready = self.job(words[15], call)?;
        // Bytes, with something else behind them.
        let rest = [words[8], words[12], words[13], words[14]].map(|word| word as u8);
        if rest != [0, 0, 1, 1] {
            let what = "graphics processor session 211: words 8 and 12 to 14 are not understood";
            call.journal.once(format!("{what}: {rest:x?}"));
        }
        let range = (long(&words, 1), long(&words, 3));
        let kind = words[10] as u8;
        self.spaces.map(words[0], range, words[5], (long(&words, 6), kind))?;
        ready.signal();
        done()
    }
    /// The wanted kind may be one that compresses, and the other one is for memory that cannot. The first is always given.
    fn set_kind(&mut self, call: &mut Call<'_>) -> Answer {
        let words = words::<9>(call)?;
        let ready = self.job(words[8], call)?;
        let kind = words[5] as u8;
        self.spaces.set_kind(words[0], (long(&words, 1), long(&words, 3)), kind)?;
        ready.signal();
        Out::new().u32(kind.into()).reply()
    }
    fn unmap(&mut self, call: &mut Call<'_>) -> Answer {
        let words = words::<7>(call)?;
        let ready = self.job(words[6], call)?;
        self.spaces.unmap(words[0], (long(&words, 1), long(&words, 3)))?;
        self.spaces.settle(words[0], ready)?;
        done()
    }
    /// A region of a space, for memory that the game puts there with 216. What it leaves out reads as zero: a texture of
    /// which only a part is there.
    ///
    /// Word 5 has flags that differ between regions. As in the upstream reference, one with 0x200 takes 216, and one without keeps memory of
    /// its own, where 216 does nothing but for a map of a whole region ([`crate::sparse`]). A region has a range of device
    /// addresses from here to 215, and gets memory behind it, block by block, for what the graphics processor writes there
    /// before the first tile.
    fn create_region(&mut self, call: &mut Call<'_>) -> Answer {
        let words = words::<10>(call)?;
        let ready = self.job(words[9], call)?;
        let source = Source { memory: call.kernel.system_memory(), journal: call.journal.clone() };
        let gpu_only = words[5] & SPARSE_REGION_FLAG == 0;
        self.spaces.add_region(words[0], (long(&words, 1), long(&words, 3)), gpu_only, source)?;
        ready.signal();
        done()
    }
    fn destroy_region(&mut self, call: &mut Call<'_>) -> Answer {
        let words = words::<7>(call)?;
        let ready = self.job(words[6], call)?;
        self.spaces.remove_region(words[0], (long(&words, 1), long(&words, 3)))?;
        self.spaces.settle(words[0], ready)?;
        done()
    }
    /// Maps and unmaps many ranges, in order. The requests have the address, the size, four flags of which the last is the
    /// wanted kind, the kind for memory that cannot compress, the memory or 0, and the offset in it. The answer is how many
    /// are done, and the kind of each.
    fn map_many(&mut self, call: &mut Call<'_>) -> Answer {
        const SIZE: usize = 40;
        let words = words::<7>(call)?;
        let (space, ready) = (words[2], self.job(words[6], call)?);
        let requests = call.read(0)?;
        let (requests, rest) = requests.as_chunks::<SIZE>();
        if long(&words, 3) != SIZE as u64 || !rest.is_empty() {
            return Err(BAD_SIZE.into());
        }
        let mut kinds = Vec::new();
        for request in requests {
            let words: Vec<_> =
                request.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
            let (at, size) = (long(&words, 0), long(&words, 2));
            let last = at.checked_add(size).and_then(|end| end.checked_sub(1)).ok_or(BAD_SIZE)?;
            let kind = request[19];
            match words[6] {
                0 => self.spaces.unmap_tile(space, (at, last))?,
                memory => {
                    let offset = long(&words, 8);
                    let (no_write, cacheable) = (request[16] != 0, request[17] != 0);
                    let fallback_kind = request[20];
                    let request =
                        TileRequest { memory, offset, no_write, cacheable, kind, fallback_kind };
                    self.spaces.map_tile(space, (at, last), &request)?
                }
            }
            kinds.push(kind);
        }
        call.write(0, &kinds)?;
        self.spaces.settle(space, ready)?;
        Out::new().u64(kinds.len() as u64).reply()
    }
    fn second(&mut self, call: &mut Call<'_>) -> Answer {
        handle(Self { shared: self.shared.clone(), spaces: self.spaces.clone() }, call)
    }
    /// The game gives it to the server's 434 as the number of its address space.
    fn space(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.spaces.number()?).reply()
    }
    fn create_device(&mut self, _: &mut Call<'_>) -> Answer {
        let devices = &mut lock(&self.shared).devices;
        devices.resize(DEVICES, false);
        let free = devices.iter().skip(1).position(|used| !used).ok_or(NO_ROOM)? + 1;
        devices[free] = true;
        Out::new().u32(free as u32).reply()
    }
    fn destroy_device(&mut self, call: &mut Call<'_>) -> Answer {
        let device = call.params().u32()? as usize;
        match lock(&self.shared).devices.get_mut(device) {
            Some(used) if *used => *used = false,
            _ => return Err(NOT_THERE.into()),
        }
        done()
    }
    /// The first address, and how many there are.
    fn user_part(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(FIRST).u64(END - FIRST).reply()
    }
    /// The server's own part is empty: its first address is over its last. Two zeros would be a part of one byte.
    fn server_part(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(u64::MAX).u64(0).reply()
    }
    /// The same as 201 with a kind before it, for older drivers.
    fn addresses(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(1).u64(FIRST).u64(END - FIRST).reply()
    }
    /// Firmware commands without a known meaning: logged once and answered with zeros (upstream `StubReplyZeroed`).
    fn unknown(&mut self, call: &mut Call<'_>) -> Answer {
        let command = call.request.command;
        call.journal
            .once(format!("graphics processor session {command}: not known, answered with zeros"));
        Out::new().bytes(8, &[0; ZEROS]).reply()
    }
}

impl Interface for GpuSession {
    const NAME: &'static str = "graphics processor session";
    const TIPC: &'static [Command<Self>] = &[
        real(0, "Handshake", 8, 8, Self::handshake),
        guess(11, "GetIdRange", 0, 8, Self::jobs),
        guess(12, "GetIdEvent", 4, 0, Self::job_event),
        guess(21, "Start", 4, 0, Self::start),
        guess(22, "OpenSubSession", 0, 0, Self::second),
        guess(23, "Unknown23", 0, ZEROS, Self::unknown),
        guess(24, "Unknown24", 0, ZEROS, Self::unknown),
        guess(25, "Unknown25", 0, ZEROS, Self::unknown),
        guess(33, "Unknown33", 0, 4, Self::space),
        guess(34, "Unknown34", 0, ZEROS, Self::unknown),
        real(41, "CreateGraphicsDevice", 24, 4, Self::create_device),
        real(42, "DestroyGraphicsDevice", 4, 0, Self::destroy_device),
        guess(51, "Unknown51", 0, ZEROS, Self::unknown),
        guess(101, "CreateGpuAccessibleMemory", 16, 4, Self::create_memory),
        guess(102, "DestroyGpuAccessibleMemory", 8, 0, Self::destroy_memory),
        guess(201, "GetUserPartition", 0, 16, Self::user_part),
        guess(202, "GetGsvPartition", 0, 16, Self::server_part),
        guess(203, "GetVaRange", 0, 24, Self::addresses),
        guess(211, "NormalMapGpuMemory4K", 64, 0, Self::map),
        guess(212, "NormalModifyMemoryKind4K", 36, 4, Self::set_kind),
        guess(213, "NormalUnmapGpuMemory4K", 28, 0, Self::unmap),
        guess(214, "CreateSparseRegion", 40, 0, Self::create_region),
        guess(215, "DestroySparseRegion", 28, 0, Self::destroy_region),
        guess(216, "ExecuteSparseMapRequests", 28, 8, Self::map_many),
        guess(8001, "Unknown8001", 0, ZEROS, Self::unknown),
        guess(8002, "Unknown8002", 0, ZEROS, Self::unknown),
        guess(8003, "Unknown8003", 0, ZEROS, Self::unknown),
        guess(8004, "Unknown8004", 0, ZEROS, Self::unknown),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        if Arc::strong_count(&self.shared) == 1 {
            let mut shared = lock(&self.shared);
            shared.jobs.close(kernel);
            for (memory, place) in std::mem::take(&mut shared.memories) {
                let _ = self.spaces.remove_memory(memory, Arc::new(Nobody));
                self.no_semaphores(Some(place));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::*;
    use nx2_gpu::{GpuPort, SpaceId};
    use nx2_kernel::ipc::EventId;
    use nx2_mem::Permission;
    use nx2_types::{PAddr, VAddr};

    use crate::spaces::codes::{BAD_ADDRESS, NOT_MAPPED};
    use crate::testing::{AT, FakeGpu, FakeKernel, FakeSystem, Probe, SPARSE, buffer};
    use nx2_kernel::ipc::Direction::{self, In, Out as Write};

    const PAGE: u64 = 0x1000;

    fn words(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    /// The number of a space, and a range by its first and its last address.
    fn range(space: u32, range: Range<u64>) -> Vec<u8> {
        let ends = [range.start, range.end - 1].map(u64::to_le_bytes).concat();
        [&space.to_le_bytes()[..], &ends].concat()
    }

    fn map((space, memory): (u32, u32), at: Range<u64>, offset: u64, job: u32) -> Vec<u8> {
        // Values that a game sent, with what it left behind some of the bytes.
        let rest = words(&[memory, offset as u32, 0, 0, 1, 0x4943_4606, 6, 0, 1, 0x4943_4601, job]);
        [range(space, at), rest].concat()
    }

    /// A session, two spaces with the numbers 1 and 2, and the events of the first jobs.
    struct Setup {
        kernel: FakeKernel,
        port: Arc<FakeGpu>,
        spaces: Arc<Spaces>,
        gpu: Probe<GpuSession>,
        ids: [SpaceId; 2],
        jobs: Vec<EventId>,
    }

    impl Setup {
        fn new() -> Self {
            let mut kernel = FakeKernel::new();
            let port = Arc::new(FakeGpu::default());
            let spaces = Arc::new(Spaces::new(port.clone()));
            let mut gpu = Probe::new(GpuSession::new(spaces.clone())).tipc();
            // One number is there before its space, and one after it.
            gpu.gives(&mut kernel, 33, &[], &[1, 0, 0, 0]);
            let ids = [spaces.create(40), spaces.create(40)];
            gpu.gives(&mut kernel, 33, &[], &[2, 0, 0, 0]);
            let jobs = (0..4).map(|job| gpu.event(&mut kernel, 12, &words(&[job]))).collect();
            Self { kernel, port, spaces, gpu, ids, jobs }
        }
        fn memory(&mut self, at: Range<u64>) -> u32 {
            let ends = [at.start, at.end - 1].map(u64::to_le_bytes).concat();
            let reply = self.gpu.call(&mut self.kernel, 101, &ends);
            assert_eq!(reply.result, ResultCode::SUCCESS);
            u32::from_le_bytes(reply.data.try_into().expect("a handle"))
        }
        fn does(&mut self, command: u32, data: &[u8]) {
            self.gpu.gives(&mut self.kernel, command, data, &[]);
        }
        fn work(&self) {
            self.ids.iter().for_each(|id| self.port.work(*id));
        }
        /// Whether a job is done. It is waited for anew.
        fn done(&mut self, job: usize) -> bool {
            let done = self.kernel.is_signalled(self.jobs[job]);
            self.kernel.clear(self.jobs[job]);
            done
        }
        fn page(&self, space: usize, at: u64) -> Option<u64> {
            self.port.page(self.ids[space], at).map(|(page, _)| page.0)
        }
    }

    const AT_GPU: u64 = 0x21_0000_0000;

    #[test]
    fn memory_is_what_it_was_when_the_game_named_it() {
        let mut s = Setup::new();
        // Four pages of the game that lie in three places of main memory.
        let game = VAddr(0x40_0000);
        let own = [0x2_0000, 0x3_0000, 0x3_1000, 0x1_0000];
        let rw = Permission { read: true, write: true, execute: false };
        for (n, page) in (0..).zip(own) {
            s.kernel.space.map(game.add(n * PAGE), PAddr(page), PAGE, rw).expect("free");
        }
        let memory = s.memory(game.0..game.0 + 4 * PAGE);
        // The game puts another page there before it maps the memory.
        s.kernel.space.unmap(game, PAGE).expect("mapped");
        s.kernel.space.map(game, PAddr(0x5_0000), PAGE, rw).expect("free");
        s.does(211, &map((1, memory), AT_GPU..AT_GPU + 4 * PAGE, 0, 1));
        assert!(s.done(1), "a map is done at once");
        let part = AT_GPU + 0x10 * PAGE;
        s.does(211, &map((2, memory), part..part + 2 * PAGE, 2 * PAGE, 1));
        s.work();
        for (n, page) in (0..).zip(own) {
            assert_eq!(s.page(0, AT_GPU + n * PAGE), Some(page));
        }
        assert_eq!([s.page(1, part), s.page(1, part + PAGE)], [Some(own[2]), Some(own[3])]);
        assert_eq!([s.page(0, part), s.page(1, AT_GPU)], [None; 2]);
        assert_eq!(s.port.page(s.ids[0], AT_GPU), Some((PAddr(own[0]), 6)));
        assert_eq!(s.page(1, part + 2 * PAGE), None);
    }

    /// A destroyed space still does the work that it was given.
    #[test]
    fn memory_outlives_a_destroyed_space() {
        let mut s = Setup::new();
        let memory = s.memory(AT..AT + 4 * PAGE);
        for space in [1, 2] {
            s.does(211, &map((space, memory), AT_GPU..AT_GPU + 4 * PAGE, 0, 1));
        }
        s.spaces.destroy(s.ids[0]);
        s.does(102, &words(&[memory, 2]));
        s.port.work(s.ids[1]);
        assert!(!s.done(2) && s.kernel.held() == [vec![(PAddr(0), 4 * PAGE)]]);
        s.port.work(s.ids[0]);
        assert!(s.done(2) && s.kernel.held().is_empty());

        // One that has done all of its work.
        let memory = s.memory(AT..AT + PAGE);
        s.does(211, &map((2, memory), AT_GPU..AT_GPU + PAGE, 0, 1));
        s.spaces.destroy(s.ids[1]);
        s.port.work(s.ids[1]);
        s.does(102, &words(&[memory, 2]));
        assert!(s.done(2) && s.kernel.held().is_empty());
    }

    /// The session is closed with memory that work still uses.
    #[test]
    fn pages_are_held_after_the_session() {
        let mut s = Setup::new();
        let memory = s.memory(AT..AT + PAGE);
        s.memory(AT + PAGE..AT + 2 * PAGE);
        s.does(211, &map((1, memory), AT_GPU..AT_GPU + PAGE, 0, 1));
        assert_eq!(s.kernel.held().len(), 2);
        s.gpu.session.close(&mut s.kernel);
        assert_eq!(s.kernel.held(), [vec![(PAddr(0), PAGE)]]);
        s.work();
        assert!(s.kernel.held().is_empty());
    }

    #[test]
    fn memory_of_two_pages_has_semaphores() {
        let mut s = Setup::new();
        let regions = |s: &Setup| s.port.semaphore_regions.lock().expect("no test failed").clone();
        let first = s.memory(AT..AT + 2 * PAGE);
        s.memory(AT + 2 * PAGE..AT + 3 * PAGE);
        s.memory(AT + 4 * PAGE..AT + 6 * PAGE);
        assert_eq!(regions(&s), [AT, AT + 4 * PAGE]);
        s.does(102, &words(&[first, 2]));
        assert_eq!(regions(&s), [AT + 4 * PAGE]);
        s.gpu.session.close(&mut s.kernel);
        assert!(regions(&s).is_empty());
    }

    #[test]
    fn regions_and_what_is_in_them() {
        let mut s = Setup::new();
        let memory = s.memory(AT..AT + 4 * PAGE);
        let region = |command, s: &mut Setup, pages: Range<u64>, job| {
            let at = AT_GPU + pages.start * PAGE..AT_GPU + pages.end * PAGE;
            let rest: &[u32] = if command == 214 { &[0x60c, 0, 0, 0, job] } else { &[0, job] };
            s.does(command, &[range(1, at), words(rest)].concat());
        };
        // Each request is a page, how many, a kind, and the memory with a page in it.
        let many = |s: &mut Setup, requests: &[(u64, u64, u8, u32, u64)]| {
            let raw: Vec<u8> = requests
                .iter()
                .flat_map(|(at, pages, kind, memory, offset)| {
                    let ends = [AT_GPU + at * PAGE, pages * PAGE].map(u64::to_le_bytes).concat();
                    let flags = [0, 1, 0, *kind, 6, 0, 0, 0];
                    let rest = [memory.to_le_bytes(), [0; 4]].concat();
                    [&ends[..], &flags, &rest, &(offset * PAGE).to_le_bytes()].concat()
                })
                .collect();
            s.kernel.space.copy_in(VAddr(AT + 0x7000), &raw).expect("mapped");
            let buffers = [
                buffer(0x7000, raw.len() as u64, Direction::In, false),
                buffer(0x7800, requests.len() as u64, Direction::Out, false),
            ];
            let data = words(&[1, 0, 1, 40, 0, 0, 3]);
            s.gpu.full(&mut s.kernel, 216, &data, &buffers, &[])
        };
        let seen = |s: &Setup| {
            s.port.work(s.ids[0]);
            [0, 1, 2, 3, 4, 5].map(|n| match s.port.page(s.ids[0], AT_GPU + n * PAGE) {
                Some((SPARSE, _)) => 1,
                Some((page, kind)) => page.0 + u64::from(kind),
                None => 0,
            })
        };
        region(214, &mut s, 0..4, 1);
        assert!(s.done(1), "at once");
        assert_eq!(seen(&s), [1, 1, 1, 1, 0, 0]);
        let reply = many(&mut s, &[(1, 3, 0xdb, memory, 1), (2, 1, 7, 0, 0), (5, 1, 6, memory, 3)]);
        assert_eq!((reply.result, reply.data), (ResultCode::SUCCESS, vec![3, 0, 0, 0, 0, 0, 0, 0]));
        let mut kinds = [0; 3];
        s.kernel.space.copy_out(VAddr(AT + 0x7800), &mut kinds).expect("mapped");
        assert_eq!(kinds, [0xdb, 7, 6]);
        assert!(!s.done(3), "old work can still use what was there");
        // Behind the region's addresses the kind of a tile means nothing. The last one is in no region.
        assert_eq!(seen(&s), [1, 0x1000, 1, 0x3000, 0, 0x3006]);
        assert!(s.done(3));
        // One that is wrong, after one that is not.
        let reply = many(&mut s, &[(0, 1, 0, memory, 1), (1, 1, 0, memory, 4)]);
        assert_eq!(reply.result, BAD_SIZE);
        assert_eq!(seen(&s)[..2], [0x1000, 0x1000]);

        // The memory goes away: zeros in the region, nothing behind it.
        s.does(102, &words(&[memory, 2]));
        assert_eq!(seen(&s), [1, 1, 1, 1, 0, 0]);
        // A region over the last part of the old one, which goes away as a whole.
        region(214, &mut s, 2..6, 1);
        assert_eq!(seen(&s), [0, 0, 1, 1, 1, 1]);
        assert!(s.done(1) && s.done(2));
        let old = [range(1, AT_GPU..AT_GPU + 4 * PAGE), words(&[0, 1])].concat();
        s.gpu.fails(&mut s.kernel, 215, &old, NOT_THERE);
        region(215, &mut s, 2..6, 1);
        assert!(!s.done(1));
        assert_eq!(seen(&s), [0; 6]);
        assert!(s.done(1));
    }

    /// The graphics processor writes to a region before the game maps a tile there.
    #[test]
    fn a_block_has_memory_until_the_first_tile() {
        let mut s = Setup::new();
        let memory = s.memory(AT..AT + 4 * PAGE);
        let at = AT_GPU..AT_GPU + 4 * PAGE;
        s.does(214, &[range(1, at.clone()), words(&[0x20c, 0, 0, 0, 1])].concat());
        let regions = s.port.sparse_regions();
        assert!(regions.sparse_unwritten(AT_GPU, 4 * PAGE));
        s.work();
        let device = s.port.device_page(s.ids[0], AT_GPU + PAGE);
        assert_eq!(s.page(0, AT_GPU + PAGE), Some(SPARSE.0));
        // Zeros need no memory.
        regions.back_sparse_write(AT_GPU, &[0; 4]);
        assert!(s.kernel.system.taken().is_empty() && regions.sparse_unwritten(AT_GPU, 4 * PAGE));
        regions.back_sparse_write(AT_GPU, &[0, 1]);
        let taken = [(PAddr(FakeSystem::START), 4 * PAGE)];
        assert_eq!(s.kernel.system.taken(), taken);
        assert_eq!(s.page(0, AT_GPU + PAGE), Some(FakeSystem::START + PAGE));
        // The next write finds the same memory.
        regions.back_sparse_write(AT_GPU + PAGE, &[1]);
        assert_eq!(s.kernel.system.taken(), taken);

        let mut request = [AT_GPU, PAGE].map(u64::to_le_bytes).concat();
        request.extend_from_slice(&[0, 1, 0, 6, 6, 0, 0, 0]);
        request.extend_from_slice(&words(&[memory, 0, 0, 0]));
        s.kernel.space.copy_in(VAddr(AT), &request).expect("mapped");
        let buffers = [buffer(0, 40, In, false), buffer(0x100, 1, Write, false)];
        let call = words(&[1, 0, 1, 40, 0, 1, 1]);
        s.gpu.gives_with(&mut s.kernel, 216, &call, &buffers, &1_u64.to_le_bytes());
        assert_eq!(s.kernel.system.taken(), taken, "old work can still use it");
        s.work();
        assert!(s.kernel.system.taken().is_empty());
        assert_eq!([s.page(0, AT_GPU), s.page(0, AT_GPU + PAGE)], [Some(0), Some(SPARSE.0)]);
        // The mappings of the space never changed.
        assert_eq!(s.port.device_page(s.ids[0], AT_GPU + PAGE), device);
        assert_eq!(regions.sparse_data_ranges(AT_GPU, 4 * PAGE), [(0, 4 * PAGE)]);
        s.does(215, &[range(1, at), words(&[0, 1])].concat());
        assert!(!regions.in_sparse_region(AT_GPU, PAGE));
        s.work();
        assert_eq!(s.page(0, AT_GPU), None);
    }

    /// The texture cache sees a region without the sparse flag as ordinary memory, and the game's tiles stay out of it.
    #[test]
    fn a_region_without_the_sparse_flag_keeps_its_own_memory() {
        let mut s = Setup::new();
        let memory = s.memory(AT..AT + 4 * PAGE);
        let at = AT_GPU..AT_GPU + 4 * PAGE;
        s.does(214, &[range(1, at.clone()), words(&[0xc, 0, 0, 0, 1])].concat());
        let regions = s.port.sparse_regions();
        assert!(!regions.in_sparse_region(AT_GPU, PAGE));
        regions.back_sparse_write(AT_GPU, &[1]);
        for tile in [memory, 0] {
            let mut request = [AT_GPU, PAGE].map(u64::to_le_bytes).concat();
            request.extend_from_slice(&[0, 1, 0, 6, 6, 0, 0, 0]);
            request.extend_from_slice(&words(&[tile, 0, 0, 0]));
            s.kernel.space.copy_in(VAddr(AT), &request).expect("mapped");
            let buffers = [buffer(0, 40, In, false), buffer(0x100, 1, Write, false)];
            let call = words(&[1, 0, 1, 40, 0, 1, 1]);
            s.gpu.gives_with(&mut s.kernel, 216, &call, &buffers, &1_u64.to_le_bytes());
            s.work();
            assert_eq!(s.page(0, AT_GPU), Some(FakeSystem::START));
        }
        let said = s.gpu.journal.take_lines();
        let left_out = said.iter().filter(|line| line.contains("is left out")).collect::<Vec<_>>();
        assert!(matches!(left_out[..], [line] if line.contains("size 0x1000, kind 0x6")));
        // The game's memory over it, and then the region's again.
        s.does(211, &map((1, memory), AT_GPU..AT_GPU + PAGE, PAGE, 1));
        s.work();
        assert_eq!(s.page(0, AT_GPU), Some(PAGE));
        s.does(213, &[range(1, AT_GPU..AT_GPU + PAGE), words(&[0, 1])].concat());
        s.work();
        assert_eq!(s.page(0, AT_GPU), Some(FakeSystem::START));
        s.does(215, &[range(1, at), words(&[0, 1])].concat());
        assert_eq!(s.kernel.system.taken().len(), 1, "old work can still use it");
        s.work();
        assert!(s.kernel.system.taken().is_empty());
    }

    /// A map of all of a region of one block without memory gets the game's memory, also without the sparse flag, and then the
    /// region takes what follows. All of its other conditions are looked at.
    #[test]
    fn a_map_of_a_whole_region_gets_the_memory_of_the_game() {
        const SIZE: u64 = 0x1_0000;
        const PLACE: u64 = 0x8_0000;
        let mut s = Setup::new();
        let game = AT + 0x10_0000;
        let rw = Permission { read: true, write: true, execute: false };
        s.kernel.space.map(VAddr(game), PAddr(PLACE), SIZE, rw).expect("free");
        let memory = s.memory(game..game + SIZE);
        let tile = |s: &mut Setup, at: u64, size: u64, flags: [u8; 5], memory: u32| {
            let mut request = [at, size].map(u64::to_le_bytes).concat();
            request.extend_from_slice(&[&flags[..], &[0; 3]].concat());
            request.extend_from_slice(&words(&[memory, 0, 0, 0]));
            s.kernel.space.copy_in(VAddr(AT), &request).expect("mapped");
            let buffers = [buffer(0, 40, In, false), buffer(0x100, 1, Write, false)];
            let call = words(&[1, 0, 1, 40, 0, 1, 1]);
            s.gpu.gives_with(&mut s.kernel, 216, &call, &buffers, &1_u64.to_le_bytes());
            s.work();
        };
        let region = AT_GPU..AT_GPU + SIZE;
        s.does(214, &[range(1, region.clone()), words(&[0xc, 0, 0, 0, 1])].concat());
        const WHOLE: [u8; 5] = [0, 1, 0, 8, 6];
        // It cannot be written, is not cacheable, has no compressible kind, or is not all of the region.
        for (size, flags) in [
            (SIZE, [1, 1, 0, 8, 6]),
            (SIZE, [0, 0, 0, 8, 6]),
            (SIZE, [0, 1, 0, 6, 6]),
            (SIZE / 2, WHOLE),
        ] {
            tile(&mut s, AT_GPU, size, flags, memory);
            assert_eq!(s.page(0, AT_GPU), Some(SPARSE.0));
        }
        tile(&mut s, AT_GPU, SIZE, WHOLE, memory);
        assert_eq!(s.page(0, AT_GPU + PAGE), Some(PLACE + PAGE));
        // What was drawn goes to the memory before the next change, whatever its shape.
        tile(&mut s, AT_GPU, PAGE, WHOLE, 0);
        assert_eq!([0, PAGE].map(|n| s.page(0, AT_GPU + n)), [Some(SPARSE.0), Some(PLACE + PAGE)]);
        tile(&mut s, AT_GPU, PAGE, [0, 0, 0, 6, 6], memory);
        assert_eq!(s.page(0, AT_GPU), Some(PLACE));
        assert_eq!(*s.port.published.lock().unwrap(), [false, true, true]);

        // One that has memory of its own keeps it.
        let other = AT_GPU + 2 * SIZE;
        s.does(214, &[range(1, other..other + SIZE), words(&[0xc, 0, 0, 0, 1])].concat());
        s.port.sparse_regions().back_sparse_write(other, &[1]);
        tile(&mut s, other, SIZE, WHOLE, memory);
        assert_eq!(s.page(0, other), Some(FakeSystem::START));
    }

    /// One memory in the tiles of three regions.
    #[test]
    fn one_memory_is_in_many_regions() {
        let mut s = Setup::new();
        let memory = s.memory(AT..AT + 2 * PAGE);
        let kinds = [6_u8, 8, 0xb];
        for (n, kind) in (0..).zip(kinds) {
            let at = AT_GPU + n * 2 * PAGE;
            let shape = [&range(1, at..at + 2 * PAGE)[..], &words(&[0x20c, 1, 1, 1, 1])].concat();
            s.does(214, &shape);
            let mut request = [at, 2 * PAGE].map(u64::to_le_bytes).concat();
            request.extend_from_slice(&[0, 1, 0, kind, 6, 0, 0, 0]);
            request.extend_from_slice(&words(&[memory, 0, 0, 0]));
            s.kernel.space.copy_in(VAddr(AT), &request).expect("mapped");
            let buffers = [buffer(0, 40, In, false), buffer(0x100, 1, Write, false)];
            let call = words(&[1, 0, 1, 40, 0, 1, 1]);
            s.gpu.gives_with(&mut s.kernel, 216, &call, &buffers, &1_u64.to_le_bytes());
        }
        s.work();
        let seen = |n: u64| s.port.page(s.ids[0], AT_GPU + n * PAGE).expect("mapped");
        for n in 0..3 {
            assert_eq!([seen(2 * n), seen(2 * n + 1)], [(PAddr(0), 0), (PAddr(PAGE), 0)]);
        }

        // One region goes, and is made again: the others keep the memory, and the new one is empty.
        let second = |at: u64| range(1, at + 2 * PAGE..at + 4 * PAGE);
        s.done(1);
        s.does(215, &[second(AT_GPU), words(&[0, 1])].concat());
        assert!(!s.done(1), "work that was handed in before can still use it");
        s.work();
        assert!(s.done(1));
        let pages = |s: &Setup| [0, 1, 2, 3, 4, 5].map(|n| s.page(0, AT_GPU + n * PAGE));
        let [first, last] = [pages(&s)[0], pages(&s)[1]];
        assert!(first.is_some() && last.is_some());
        assert_eq!(pages(&s), [first, last, None, None, first, last]);
        s.does(214, &[second(AT_GPU), words(&[0x20c, 1, 1, 1, 1])].concat());
        s.work();
        let zeros = Some(SPARSE.0);
        assert_eq!(pages(&s), [first, last, zeros, zeros, first, last]);
        // The memory goes, and is free when the work is done.
        s.does(102, &words(&[memory, 1]));
        assert_eq!(s.kernel.held().len(), 1);
        s.work();
        assert_eq!((pages(&s), s.kernel.held().len()), ([zeros; 6], 0));
    }

    /// The spaces finish their work in either order.
    #[test]
    fn memory_is_gone_when_no_space_can_use_it() {
        for order in [[0, 1], [1, 0]] {
            let mut s = Setup::new();
            let memory = s.memory(AT..AT + 4 * PAGE);
            let other = s.memory(AT + 4 * PAGE..AT + 8 * PAGE);
            s.does(211, &map((1, memory), AT_GPU..AT_GPU + 4 * PAGE, 0, 1));
            // In the second space other memory takes all of its place, while old work can still use it.
            for what in [memory, other] {
                s.does(211, &map((2, what), AT_GPU..AT_GPU + 4 * PAGE, 0, 1));
            }
            // In the first one only the middle.
            let middle = AT_GPU + PAGE..AT_GPU + 3 * PAGE;
            s.does(211, &map((1, other), middle, 0, 1));
            s.does(102, &words(&[memory, 2]));
            assert!(!s.done(2));
            s.port.work(s.ids[order[0]]);
            assert!(!s.done(2), "the other space still has work");
            s.port.work(s.ids[order[1]]);
            assert!(s.done(2));
            let pages = |space| [0, 1, 2, 3].map(|n| s.page(space, AT_GPU + n * PAGE));
            assert_eq!(pages(0), [None, Some(0x4000), Some(0x5000), None]);
            assert_eq!(pages(1), [0x4000, 0x5000, 0x6000, 0x7000].map(Some));

            // Its handle is not valid any more, and nobody has mapped the next one.
            s.gpu.fails(&mut s.kernel, 102, &words(&[memory, 2]), NOT_THERE);
            let gone = map((1, memory), AT_GPU..AT_GPU + PAGE, 0, 1);
            s.gpu.fails(&mut s.kernel, 211, &gone, NOT_THERE);
            assert!(!s.done(2));
            let next = s.memory(AT..AT + PAGE);
            s.does(102, &words(&[next, 3]));
            assert!(s.done(3));
        }
    }

    #[test]
    fn a_range_is_taken_away_or_gets_another_kind() {
        let mut s = Setup::new();
        let memory = s.memory(AT..AT + 4 * PAGE);
        s.does(211, &map((1, memory), AT_GPU..AT_GPU + 4 * PAGE, 0, 1));
        let part = range(1, AT_GPU + PAGE..AT_GPU + 2 * PAGE);
        let kind = [&part[..], &words(&[0xdb, 6, 1, 1])].concat();
        s.gpu.gives(&mut s.kernel, 212, &kind, &[0xdb, 0, 0, 0]);
        s.work();
        let kinds = [0, 1, 2].map(|n| s.port.page(s.ids[0], AT_GPU + n * PAGE).map(|p| p.1));
        assert_eq!(kinds, [Some(6), Some(0xdb), Some(6)]);
        s.done(1);
        s.does(213, &[&part[..], &words(&[0, 1])].concat());
        assert!(!s.done(1));
        s.work();
        assert!(s.done(1));
        let left = |s: &Setup| [0, 1, 2, 3].map(|n| s.page(0, AT_GPU + n * PAGE).is_some());
        assert_eq!(left(&s), [true, false, true, true]);
        // The rest goes with the session.
        s.gpu.session.close(&mut s.kernel);
        s.work();
        assert_eq!(left(&s), [false; 4]);
    }

    #[test]
    fn requests_that_cannot_be_done() {
        let mut s = Setup::new();
        let memory = s.memory(AT..AT + 4 * PAGE);
        let ends = |first: u64, last: u64| [first, last].map(u64::to_le_bytes).concat();
        for (data, code) in [
            (ends(AT + 1, AT + 0xfff), BAD_ADDRESS),
            (ends(AT, AT + 0x1000), BAD_SIZE),
            (ends(AT, AT - 1), BAD_SIZE),
            (ends(0, u64::MAX), BAD_SIZE),
            (ends(AT, u64::MAX - 0x1000), NOT_MAPPED),
            (ends(AT + 7 * PAGE, AT + 9 * PAGE - 1), NOT_MAPPED),
        ] {
            s.gpu.fails(&mut s.kernel, 101, &data, code);
        }
        let there = AT_GPU..AT_GPU + PAGE;
        for (data, code) in [
            (map((3, memory), there.clone(), 0, 1), NOT_THERE),
            (map((1, 99), there.clone(), 0, 1), NOT_THERE),
            (map((1, memory), there.clone(), 4 * PAGE, 1), BAD_SIZE),
            (map((1, memory), there.clone(), 1, 1), BAD_ADDRESS),
            (map((1, memory), END - PAGE..END + PAGE, 0, 1), BAD_ADDRESS),
            (map((1, memory), there.clone(), 0, 32), results::UNKNOWN),
        ] {
            s.gpu.fails(&mut s.kernel, 211, &data, code);
        }
        let unmap = [range(3, there), words(&[0, 1])].concat();
        s.gpu.fails(&mut s.kernel, 213, &unmap, NOT_THERE);
        assert!(!s.done(1), "a job that failed is not done");
        s.work();
        assert_eq!(s.page(0, AT_GPU), None);
    }

    #[test]
    fn answers() {
        let kernel = &mut FakeKernel::new();
        let port = Arc::new(FakeGpu::default());
        let spaces = Arc::new(Spaces::new(port.clone()));
        let mut gpu = Probe::new(GpuSession::new(spaces.clone())).tipc();
        gpu.gives(kernel, 0, b"a token!", b"a token!");
        gpu.gives(kernel, 11, &[], &[0, 0, 0, 0, 31, 0, 0, 0]);
        let mut second: Probe<GpuSession> = gpu.hands(kernel, 22, &[]).tipc();
        let event = gpu.event(kernel, 12, &[3, 0, 0, 0]);
        assert!(!kernel.is_signalled(event));
        second.gives(kernel, 21, &[3, 0, 0, 0], &[]);
        assert!(kernel.is_signalled(event));
        for command in [12, 21] {
            gpu.fails(kernel, command, &[32, 0, 0, 0], results::UNKNOWN);
        }
        gpu.gives(kernel, 33, &[], &[1, 0, 0, 0]);
        spaces.create(40);
        let memory = [AT, AT + 0xfff].map(u64::to_le_bytes).concat();
        gpu.gives(kernel, 101, &memory, &[1, 0, 0, 0]);
        gpu.gives(kernel, 211, &map((1, 1), FIRST..FIRST + PAGE, 0, 0), &[]);
        let head = range(1, FIRST..FIRST + PAGE);
        let kind = [&head[..], &words(&[0xdb, 6, 1, 0])].concat();
        gpu.gives(kernel, 212, &kind, &[0xdb, 0, 0, 0]);
        gpu.gives(kernel, 213, &[&head[..], &words(&[0, 0])].concat(), &[]);
        gpu.fails(kernel, 215, &[&head[..], &words(&[0, 0])].concat(), NOT_THERE);
        gpu.gives(kernel, 214, &[&head[..], &words(&[0, 0, 0, 0, 0])].concat(), &[]);
        gpu.gives(kernel, 215, &[&head[..], &words(&[0, 0])].concat(), &[]);
        gpu.fails(kernel, 216, &[0; 28], results::TOO_SHORT);
        gpu.gives(kernel, 102, &words(&[1, 0]), &[]);

        for id in 1..=255 {
            gpu.gives(kernel, 41, &[0; 24], &[id, 0, 0, 0]);
        }
        gpu.fails(kernel, 41, &[0; 24], NO_ROOM);
        second.gives(kernel, 42, &[7, 0, 0, 0], &[]);
        for id in [[7, 0, 0, 0], [0; 4], [0, 1, 0, 0], [0xff; 4]] {
            gpu.fails(kernel, 42, &id, NOT_THERE);
        }
        gpu.gives(kernel, 41, &[0; 24], &[7, 0, 0, 0]);

        let user = [0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0xf8, 0xbf, 0, 0, 0];
        gpu.gives(kernel, 201, &[], &user);
        gpu.gives(kernel, 202, &[], &u128::from(u64::MAX).to_le_bytes());
        gpu.gives(kernel, 203, &[], &[&[1, 0, 0, 0, 0, 0, 0, 0], &user[..]].concat());
        for command in [23, 24, 25, 34, 51, 8001, 8002, 8003, 8004] {
            gpu.gives(kernel, command, &[], &[0; ZEROS]);
        }

        // The events stay until the last session closes.
        gpu.session.close(kernel);
        assert_eq!(kernel.events(), 2);
        gpu.all_tried(kernel);
        second.session.close(kernel);
        assert_eq!(kernel.events(), 0);
    }
}
