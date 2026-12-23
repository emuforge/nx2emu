//! The graphics server's session for the graphics processor: 497 of the server gives it.
//!
//! Its numbers and meanings are Lichii's, mostly guesses.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use nx2_kernel::ipc::{KernelCalls, Signal};
use nx2_types::ResultCode;

use crate::framework::{
    Answer, Call, Command, Events, Interface, Out, done, event, guess, named, real, results,
};
use crate::graphics::handle;
use crate::saves::lock;
use crate::spaces::codes::{NO_ROOM, NOT_THERE};
use crate::spaces::{END, FIRST, Spaces};

/// Jobs that can run at a time. Each has an event.
const JOBS: u32 = 32;
/// Numbers for devices. 0 is not a valid one.
const DEVICES: usize = 256;

#[derive(Default)]
struct Shared {
    /// Signalled when the job of its number is done.
    jobs: Events<u32>,
    devices: Vec<bool>,
    memories: BTreeSet<u32>,
}

/// The session. A second one, from command 22, is for the same jobs.
pub struct GpuSession {
    shared: Arc<Mutex<Shared>>,
    spaces: Arc<Spaces>,
}

/// Two words as one number, the low one first.
fn long(words: &[u32], at: usize) -> u64 {
    u64::from(words[at]) | u64::from(words[at + 1]) << 32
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
    /// The request's words. The addresses in them are not at multiples of 8.
    fn words<const N: usize>(call: &Call<'_>) -> Result<[u32; N], ResultCode> {
        let mut params = call.params();
        let mut words = [0; N];
        for word in &mut words {
            *word = params.u32()?;
        }
        Ok(words)
    }

    /// The caller's memory from its first to its last address. Flags follow, whose meaning is not known.
    fn create_memory(&mut self, call: &mut Call<'_>) -> Answer {
        let words = Self::words::<4>(call)?;
        let memory = self.spaces.add_memory(call.memory(), long(&words, 0), long(&words, 2))?;
        lock(&self.shared).memories.insert(memory);
        Out::new().u32(memory).reply()
    }
    /// The game uses the memory for something else once the job is done.
    fn destroy_memory(&mut self, call: &mut Call<'_>) -> Answer {
        let [memory, job] = Self::words(call)?;
        let done_signal = self.job(job, call)?;
        self.spaces.remove_memory(memory, done_signal)?;
        lock(&self.shared).memories.remove(&memory);
        done()
    }
    /// It is done at once: work that the game hands in from here on sees the memory.
    fn map(&mut self, call: &mut Call<'_>) -> Answer {
        let words = Self::words::<16>(call)?;
        let ready = self.job(words[15], call)?;
        if words[8..15].iter().any(|word| *word != 0) {
            let what = "graphics processor session 211: words 8 to 14 are not understood";
            call.journal.once(format!("{what}: {:x?}", &words[8..15]));
        }
        let range = (long(&words, 1), long(&words, 3));
        self.spaces.map(words[0], range, words[5], long(&words, 6))?;
        ready.signal();
        done()
    }
    /// The wanted kind may be one that compresses, and the other one is for memory that cannot. The first is always given.
    fn set_kind(&mut self, call: &mut Call<'_>) -> Answer {
        let words = Self::words::<9>(call)?;
        let ready = self.job(words[8], call)?;
        let kind = words[5] as u8;
        self.spaces.set_kind(words[0], (long(&words, 1), long(&words, 3)), kind)?;
        ready.signal();
        Out::new().u32(kind.into()).reply()
    }
    fn unmap(&mut self, call: &mut Call<'_>) -> Answer {
        let words = Self::words::<7>(call)?;
        let ready = self.job(words[6], call)?;
        self.spaces.unmap(words[0], (long(&words, 1), long(&words, 3)), ready)?;
        done()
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
}

impl Interface for GpuSession {
    const NAME: &'static str = "graphics processor session";
    const TIPC: &'static [Command<Self>] = &[
        real(0, "Handshake", 8, 8, Self::handshake),
        guess(11, "GetIdRange", 0, 8, Self::jobs),
        guess(12, "GetIdEvent", 4, 0, Self::job_event),
        guess(21, "Start", 4, 0, Self::start),
        guess(22, "OpenSubSession", 0, 0, Self::second),
        named(23, "Unknown23"),
        named(24, "Unknown24"),
        named(25, "Unknown25"),
        guess(33, "Unknown33", 0, 4, Self::space),
        named(34, "Unknown34"),
        real(41, "CreateGraphicsDevice", 24, 4, Self::create_device),
        real(42, "DestroyGraphicsDevice", 4, 0, Self::destroy_device),
        named(51, "Unknown51"),
        guess(101, "CreateGpuAccessibleMemory", 16, 4, Self::create_memory),
        guess(102, "DestroyGpuAccessibleMemory", 8, 0, Self::destroy_memory),
        guess(201, "GetUserPartition", 0, 16, Self::user_part),
        guess(202, "GetGsvPartition", 0, 16, Self::server_part),
        guess(203, "GetVaRange", 0, 24, Self::addresses),
        guess(211, "NormalMapGpuMemory4K", 64, 0, Self::map),
        guess(212, "NormalModifyMemoryKind4K", 36, 4, Self::set_kind),
        guess(213, "NormalUnmapGpuMemory4K", 28, 0, Self::unmap),
        named(214, "CreateSparseRegion"),
        named(215, "DestroySparseRegion"),
        named(216, "ExecuteSparseMapRequests"),
        named(8001, "Unknown8001"),
        named(8002, "Unknown8002"),
        named(8003, "Unknown8003"),
        named(8004, "Unknown8004"),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        if Arc::strong_count(&self.shared) == 1 {
            let mut shared = lock(&self.shared);
            shared.jobs.close(kernel);
            for memory in std::mem::take(&mut shared.memories) {
                let _ = self.spaces.remove_memory(memory, Arc::new(Nobody));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::*;
    use nx2_gpu::SpaceId;
    use nx2_kernel::ipc::EventId;
    use nx2_mem::Permission;
    use nx2_types::{PAddr, VAddr};

    use crate::spaces::codes::{BAD_ADDRESS, BAD_SIZE, NOT_MAPPED};
    use crate::testing::{AT, FakeGpu, FakeKernel, Probe};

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
        let rest = words(&[memory, offset as u32, 0, 0, 0, 0, 0, 0, 0, 0, job]);
        [range(space, at), rest].concat()
    }

    /// A session, two spaces with the numbers 1 and 2, and the events of the first jobs.
    struct Setup {
        kernel: FakeKernel,
        port: Arc<FakeGpu>,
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
            Self { kernel, port, gpu, ids, jobs }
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
        assert_eq!(s.page(1, part + 2 * PAGE), None);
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
        assert_eq!(kinds, [Some(0), Some(0xdb), Some(0)]);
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

        // The events stay until the last session closes.
        gpu.session.close(kernel);
        assert_eq!(kernel.events(), 2);
        gpu.all_tried(kernel);
        second.session.close(kernel);
        assert_eq!(kernel.events(), 0);
    }
}
