//! `nx2:vdec` and `nx2:vdecsvc`: movies. A game takes the packets out of its own file, sends them here, lends images for the
//! pictures, and is told by a syncpoint when there is a picture in one.
//!
//! The commands and what they mean are from Lichii. What turns packets into pictures is a [`Decoder`].

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};
use std::time::Duration;

use nx2_gpu::Syncpoints;
use nx2_kernel::ipc::{EventId, KernelCalls, Object, Signal};
use nx2_types::{Fence, ResultCode};

use crate::framework::{Answer, Call, Command, Interface, Journal, Out, done, event, real};
use crate::framework::{fixed, guess, results};
use crate::graphics::handle;
use crate::images::{Images, fence, long, words};
use crate::saves::lock;
use crate::spaces::codes;

/// The decoder has enough packets. The game sends this one again after the event.
const BUSY: ResultCode = ResultCode::new(111, 3603);
/// No picture is done.
const EMPTY: ResultCode = ResultCode(0x1c_286f);
/// Packets that wait before others are refused, as in Lichii.
const MOST_PACKETS: usize = 24;
/// Pictures that are kept while no image is free.
const MOST_AHEAD: usize = 2;

/// A picture with 8 bits for each sample, and color at half the width and height.
pub(crate) struct Picture {
    pub width: u32,
    pub height: u32,
    /// Rows of `width` samples.
    pub luma: Vec<u8>,
    /// Rows of pairs, blue first. There is one for each two samples of a row, and an odd one has its own.
    pub color: Vec<u8>,
}

/// What turns the packets of a movie into pictures.
pub(crate) trait Decoder: Send {
    /// Decodes a packet, and gives the pictures that it shows: mostly one, and none for a hidden one.
    fn decode(&mut self, packet: &[u8]) -> Result<Vec<Picture>, String>;
    /// Forgets what came before. The next packet begins a new movie or another place in it.
    fn reset(&mut self);
}

/// Makes a decoder for a name such as `video/vp9`, when there is one.
pub(crate) type Decoders = Arc<dyn Fn(&str) -> Option<Box<dyn Decoder>> + Send + Sync>;

#[derive(PartialEq, Eq)]
struct Packet {
    data: Vec<u8>,
    /// Microseconds.
    time: u64,
    end: bool,
}

/// A picture that is not in an image yet. The end of a movie can come without one.
struct Frame {
    picture: Option<Picture>,
    time: u64,
    end: bool,
}

/// An image that waits for a picture.
struct Free {
    image: u32,
    /// The game still reads it until then.
    after: Option<Fence>,
    /// The syncpoint counted it already.
    counted: bool,
}

/// An image with a picture, which the game has not asked for yet.
#[derive(Clone, Copy, Default)]
struct Ready {
    image: u32,
    size: [u32; 2],
    time: u64,
    end: bool,
}

#[derive(Default)]
struct State {
    packets: VecDeque<Packet>,
    /// The one that was refused last. Games send it again, or go on with the next one, which must not lose it.
    refused: Option<Packet>,
    frames: VecDeque<Frame>,
    free: VecDeque<Free>,
    ready: VecDeque<Ready>,
    last: Ready,
    /// An image is being written, and whether the syncpoint counted it already.
    writing: Option<bool>,
    /// What the syncpoint reaches when all images that were lent have a picture.
    goal: u32,
    running: bool,
    flushed: bool,
    /// The last packet came, and its picture is in an image.
    ended: [bool; 2],
    event: Option<Arc<dyn Signal>>,
    closed: bool,
}

impl State {
    fn has_room(&self) -> bool {
        self.running && self.ended == [false; 2] && self.packets.len() < MOST_PACKETS
    }

    /// Whether it took the packet.
    fn submit(&mut self, packet: Packet) -> bool {
        if let Some(refused) = self.refused.take_if(|refused| *refused != packet) {
            self.packets.push_back(refused);
        }
        self.refused = None;
        if !packet.end && self.packets.len() >= MOST_PACKETS {
            self.refused = Some(packet);
            return false;
        }
        self.ended = [packet.end || self.ended[0], false];
        self.packets.push_back(packet);
        true
    }
}

/// What a session shares with its thread.
struct Shared {
    state: Mutex<State>,
    news: Condvar,
    syncpoints: Arc<dyn Syncpoints>,
    /// It counts the images that have a picture.
    syncpoint: u32,
    images: Arc<Images>,
    journal: Journal,
}

impl Drop for Shared {
    fn drop(&mut self) {
        self.syncpoints.free(self.syncpoint);
    }
}

impl Shared {
    /// Tells of all images that were lent, also those without a picture. They keep their turn.
    fn count_all(&self, state: &mut State) {
        state.free.iter_mut().for_each(|free| free.counted = true);
        if let Some(counted) = &mut state.writing {
            *counted = true;
        }
        let missing = state.goal.wrapping_sub(self.syncpoints.value(self.syncpoint));
        (0..missing).for_each(|_| self.syncpoints.increment(self.syncpoint));
    }

    /// After the last picture, the images that are left are ends of the movie, too: a game takes one for each that is counted.
    /// Lichii does so for one game only; that it is so for all is a guess.
    fn end_all(&self, state: &mut State) {
        if !state.ended[1] || !state.packets.is_empty() || !state.frames.is_empty() {
            return;
        }
        for free in std::mem::take(&mut state.free) {
            state.ready.push_back(Ready { image: free.image, end: true, ..state.last });
            if !free.counted {
                self.syncpoints.increment(self.syncpoint);
            }
        }
    }

    fn run(&self, mut decoder: Box<dyn Decoder>) {
        let mut state = lock(&self.state);
        while !state.closed {
            if std::mem::take(&mut state.flushed) {
                state.frames.clear();
                drop(state);
                decoder.reset();
                state = lock(&self.state);
            } else if let (Some(_), Some(_)) = (state.frames.front(), state.free.front()) {
                state = self.fill(state);
            } else if state.frames.len() < MOST_AHEAD
                && let Some(packet) = state.packets.pop_front()
            {
                drop(state);
                let pictures = decoder.decode(&packet.data);
                state = lock(&self.state);
                self.decoded(&mut state, packet, pictures);
            } else if state.has_room()
                && let Some(event) = state.event.clone()
            {
                // One wait takes the signal, and a game can wait again without having sent anything.
                event.signal();
                let wait = self.news.wait_timeout(state, Duration::from_millis(4));
                state = wait.unwrap_or_else(PoisonError::into_inner).0;
            } else {
                state = self.news.wait(state).unwrap_or_else(PoisonError::into_inner);
            }
        }
    }

    fn decoded(&self, state: &mut State, packet: Packet, pictures: Result<Vec<Picture>, String>) {
        if state.flushed {
            return;
        }
        let pictures = pictures.unwrap_or_else(|why| {
            self.journal.once(format!("video: a packet was not decoded: {why}"));
            Vec::new()
        });
        let frame = |picture| Frame { picture, time: packet.time, end: false };
        state.frames.extend(pictures.into_iter().map(Some).map(frame));
        if packet.end {
            if state.frames.is_empty() {
                state.frames.push_back(frame(None));
            }
            state.frames.back_mut().expect("there is one").end = true;
        }
    }

    /// The size of the picture that is in the image then. An image can be gone, or its memory.
    fn write(&self, image: u32, picture: Option<&Picture>) -> [u32; 2] {
        let Ok(image) = self.images.video(image) else { return [0; 2] };
        let Some(picture) = picture else { return [image.shape.width, image.shape.height] };
        if !image.write(picture) {
            self.journal.once("video: a picture has no memory of the game to go to".into());
        }
        image.part(picture)
    }

    /// Puts the first picture into the first free image.
    fn fill<'a>(&'a self, mut state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        let (Some(frame), Some(free)) = (state.frames.pop_front(), state.free.pop_front()) else {
            return state;
        };
        state.writing = Some(free.counted);
        drop(state);
        if let Some(fence) = free.after {
            let (tell, told) = mpsc::channel();
            let call = self.syncpoints.on_reached(fence, Box::new(move || _ = tell.send(())));
            if told.recv_timeout(Duration::from_millis(100)).is_err() {
                self.syncpoints.cancel(call);
                self.journal.once("video: an image is written that the game still reads".into());
            }
        }
        let size = self.write(free.image, frame.picture.as_ref());
        let mut state = lock(&self.state);
        let ready = Ready { image: free.image, size, time: frame.time, end: frame.end };
        state.last = ready;
        state.ready.push_back(ready);
        // A flush meanwhile begins something new.
        if frame.end && !state.flushed {
            state.ended = [false, true];
        }
        if state.writing.take() == Some(false) {
            self.syncpoints.increment(self.syncpoint);
        }
        self.end_all(&mut state);
        state
    }
}

/// `nx2:vdec`: it only opens the other one.
pub(crate) struct VideoServer {
    pub images: Arc<Images>,
    pub syncpoints: Arc<dyn Syncpoints>,
    pub decoders: Decoders,
}

impl VideoServer {
    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        let syncpoint = self.syncpoints.allocate().ok_or(codes::NO_ROOM)?;
        let state = State { goal: self.syncpoints.value(syncpoint), ..State::default() };
        let shared = Arc::new(Shared {
            state: Mutex::new(state),
            news: Condvar::new(),
            syncpoints: self.syncpoints.clone(),
            syncpoint,
            images: self.images.clone(),
            journal: call.journal.clone(),
        });
        let decoders = self.decoders.clone();
        handle(VideoDecoder { shared, decoders, codec: None, event: None, taken: 0 }, call)
    }
}

impl Interface for VideoServer {
    const NAME: &'static str = "nx2:vdec";
    const TIPC: &'static [Command<Self>] =
        &[real(1, "CreateVideoDecoderService", 0, 0, Self::open)];
}

/// `nx2:vdecsvc`: one movie.
pub(crate) struct VideoDecoder {
    shared: Arc<Shared>,
    decoders: Decoders,
    /// The name of what its thread decodes.
    codec: Option<String>,
    event: Option<EventId>,
    /// Packets that were taken.
    taken: u64,
}

impl VideoDecoder {
    /// A handle of memory to work in, and its size. It is not needed here.
    fn initialize(&mut self, call: &mut Call<'_>) -> Answer {
        match call.request.copied {
            [Object::Memory(_)] => done(),
            _ => Err(results::BAD_MEMORY.into()),
        }
    }

    /// The name of the format. The width, the height, the rate and a fourth number are not needed.
    fn configure(&mut self, call: &mut Call<'_>) -> Answer {
        let raw = call.read(0)?;
        let name = String::from_utf8_lossy(raw.split(|b| *b == 0).next().unwrap_or_default());
        if self.codec.as_deref() == Some(&*name) {
            return done();
        }
        let name: String = name.chars().take(64).filter(|c| !c.is_control()).collect();
        let decoder = if self.codec.is_none() { (self.decoders)(&name) } else { None };
        let Some(decoder) = decoder else {
            call.journal.missing(format!("video: there is no decoder for {name:?}"))?;
            return Err(results::UNKNOWN.into());
        };
        let shared = self.shared.clone();
        let thread = std::thread::Builder::new().name("video".into());
        if thread.spawn(move || shared.run(decoder)).is_err() {
            call.journal.say("video: the host gave no thread, so there is no movie");
            return Err(codes::NO_ROOM.into());
        }
        self.codec = Some(name);
        done()
    }

    /// It is signalled while there is room for packets.
    fn event(&mut self, call: &mut Call<'_>) -> Answer {
        let made = *self.event.get_or_insert_with(|| call.kernel.create_event());
        lock(&self.shared.state).event = Some(call.kernel.signaller(made));
        self.shared.news.notify_one();
        event(made)
    }

    fn start(&mut self, _: &mut Call<'_>) -> Answer {
        lock(&self.shared.state).running = true;
        self.shared.news.notify_one();
        done()
    }

    /// Images keep their turn. What was not decoded or has no image yet is gone.
    fn flush(&mut self, call: &mut Call<'_>) -> Answer {
        const STOP: u32 = 207;
        let state = &mut *lock(&self.shared.state);
        state.packets.clear();
        (state.refused, state.flushed, state.ended) = (None, true, [false; 2]);
        if call.request.command == STOP {
            state.running = false;
            self.shared.count_all(state);
        }
        self.shared.news.notify_one();
        done()
    }

    fn finish(&mut self, _: &mut Call<'_>) -> Answer {
        let state = &mut *lock(&self.shared.state);
        state.running = false;
        self.shared.count_all(state);
        done()
    }

    /// Lends an image. The syncpoint reaches the value in the answer when it has a picture.
    fn lend(&mut self, image: u32, after: Option<Fence>) -> Answer {
        self.shared.images.video(image)?;
        let state = &mut *lock(&self.shared.state);
        state.goal = state.goal.wrapping_add(1);
        state.free.push_back(Free { image, after, counted: false });
        // A game gives images back after the end and after a stop, and waits for them.
        if self.taken != 0 && !state.running {
            self.shared.count_all(state);
        } else {
            self.shared.end_all(state);
        }
        self.shared.news.notify_one();
        Out::new().u32(!self.shared.syncpoint).u32(0).u64(state.goal.into()).reply()
    }
    fn register(&mut self, call: &mut Call<'_>) -> Answer {
        self.lend(call.params().u32()?, None)
    }
    /// The image, a word that is not known, and the fence of the game's own reads.
    fn give_back(&mut self, call: &mut Call<'_>) -> Answer {
        let words = words::<6>(call)?;
        self.lend(words[0], fence(words[2], words[4]))
    }
    fn unregister(&mut self, call: &mut Call<'_>) -> Answer {
        let image = call.params().u32()?;
        lock(&self.shared.state).free.retain(|free| free.image != image);
        done()
    }

    /// A packet, its time in microseconds, and whether it is the last. The answer is how many there were.
    fn submit(&mut self, call: &mut Call<'_>) -> Answer {
        let words = words::<3>(call)?;
        let packet =
            Packet { data: call.read(0)?, time: long(&words, 0), end: words[2] & 0xff != 0 };
        if !lock(&self.shared.state).submit(packet) {
            return Err(BUSY.into());
        }
        self.shared.news.notify_one();
        self.taken += 1;
        Out::new().u64(self.taken).reply()
    }

    /// The image with the next picture: its number, the size twice, 0, the time in nanoseconds, and whether it is the last.
    fn output(&mut self, _: &mut Call<'_>) -> Answer {
        let ready = lock(&self.shared.state).ready.pop_front().ok_or(EMPTY)?;
        let Ready { image, size: [width, height], time, end } = ready;
        let mut words = [0; 16];
        words[..6].copy_from_slice(&[image, width, height, width, height, 0]);
        let time = time.wrapping_mul(1000);
        (words[6], words[7], words[8]) = (time as u32, (time >> 32) as u32, end.into());
        words.into_iter().fold(Out::new(), Out::u32).reply()
    }
}

impl Interface for VideoDecoder {
    const NAME: &'static str = "nx2:vdecsvc";
    const TIPC: &'static [Command<Self>] = &[
        real(3, "GetEvent", 0, 0, Self::event),
        real(6, "Start", 0, 0, Self::start),
        real(8, "Flush", 0, 0, Self::flush),
        real(101, "Configure", 16, 0, Self::configure),
        real(109, "SubmitInputBuffer", 12, 8, Self::submit),
        real(115, "Finalize", 0, 0, Self::finish),
        fixed(200, "Initialize", 20, 0, Self::initialize),
        fixed(201, "InitializeWithFlag", 24, 0, Self::initialize),
        fixed(202, "InitializeWithFlagAndValue", 32, 0, Self::initialize),
        real(207, "Stop", 0, 0, Self::flush),
        guess(210, "Unknown210", 16, 0, Self::initialize),
        real(212, "UnregisterBuffer", 4, 0, Self::unregister),
        real(213, "GetOutputInfo", 0, 64, Self::output),
        real(311, "RegisterBuffer", 4, 16, Self::register),
        real(314, "ReleaseBuffer", 24, 16, Self::give_back),
        real(400, "SubmitInputBufferWithInfo", 12, 8, Self::submit),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        {
            let state = &mut *lock(&self.shared.state);
            (state.closed, state.running, state.event) = (true, false, None);
            self.shared.count_all(state);
        }
        self.shared.news.notify_one();
        if let Some(event) = self.event.take() {
            kernel.close_event(event);
        }
    }
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::In;
    use nx2_types::VAddr;

    use super::*;
    use crate::graphics::{Graphics, GraphicsServer};
    use crate::testing::{AT, FakeGpu, FakeKernel, Probe, buffer, memory};

    /// Its pictures are 5 by 3 pixels with the packet's first byte everywhere, and the color is one more. A 0 shows nothing.
    struct Fake;

    impl Decoder for Fake {
        fn decode(&mut self, packet: &[u8]) -> Result<Vec<Picture>, String> {
            match *packet.first().ok_or("it is empty")? {
                0 => Ok(Vec::new()),
                n => Ok(vec![Picture {
                    width: 5,
                    height: 3,
                    luma: vec![n; 15],
                    color: vec![n + 1; 12],
                }]),
            }
        }
        fn reset(&mut self) {}
    }

    struct Setup {
        kernel: FakeKernel,
        gpu: Arc<FakeGpu>,
        server: Probe<GraphicsServer>,
        decoder: Probe<VideoDecoder>,
        image: u32,
    }

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    /// Images of 4 by 4 pixels in NV12.
    fn wish(code: u32, last: &[u32]) -> Vec<u8> {
        let mut words = vec![0; 16];
        (words[1], words[2]) = (code, 3 << 16 | 3);
        words.extend_from_slice(last);
        bytes(&words)
    }

    /// A decoder with two images. The second is 0x4000 bytes behind the first.
    fn setup() -> Setup {
        let mut kernel = FakeKernel::new();
        let gpu = Arc::new(FakeGpu::default());
        let mut graphics = Graphics::new(gpu.clone());
        graphics.decoders = Arc::new(|name| (name == "video/vp9").then(|| Box::new(Fake) as _));
        let mut server = Probe::new(GraphicsServer::new(graphics)).tipc();
        let k = &mut kernel;
        server.gives(k, 991, &wish(1, &[2]), &bytes(&[0x8000, 0, 0x2000, 0]));
        server.gives(k, 111, &bytes(&[3, 0x8000, 0]), &bytes(&[1]));
        server.gives(k, 114, &bytes(&[1, AT as u32, 0, 0x8000, 0]), &[]);
        server.gives(k, 911, &wish(1, &[2, 1]), &bytes(&[1]));
        let mut video: Probe<VideoServer> = server.hands(k, 902, &[]).tipc();
        let mut decoder: Probe<VideoDecoder> = video.hands(k, 1, &bytes(&[0; 4])).tipc();
        let work = [Object::Memory(k.game_memory(0x1000))];
        for (command, size) in [(200, 20), (201, 24), (202, 32), (210, 16)] {
            let reply = decoder.full(k, command, &vec![0; size], &[], &work);
            assert_eq!(reply.result, ResultCode::SUCCESS);
            decoder.fails(k, command, &vec![0; size], results::BAD_MEMORY);
        }
        k.space.copy_in(VAddr(AT + 0x7000), b"video/vp9\0").expect("mapped");
        let name = [buffer(0x7000, 10, In, false)];
        decoder.gives_with(k, 101, &bytes(&[4, 4, 60, 0]), &name, &[]);
        decoder.gives_with(k, 101, &bytes(&[4, 4, 60, 0]), &name, &[]);
        Setup { kernel, gpu, server, decoder, image: 1 }
    }

    impl Setup {
        fn submit(&mut self, first: u8, time: u32, end: bool) -> ResultCode {
            self.kernel.space.copy_in(VAddr(AT + 0x7000), &[first]).expect("mapped");
            let data = [buffer(0x7000, 1, In, false)];
            let words = bytes(&[time, 0, end.into()]);
            let command = if end { 400 } else { 109 };
            self.decoder.full(&mut self.kernel, command, &words, &data, &[]).result
        }
        /// The value that the syncpoint has when the image has a picture.
        fn lend(&mut self, image: u32) -> u32 {
            let reply = self.decoder.call(&mut self.kernel, 311, &bytes(&[image]));
            Self::value(&reply.data)
        }
        fn give_back(&mut self, image: u32) -> u32 {
            let words = bytes(&[image, 0, 0, 0, 0, 0]);
            Self::value(&self.decoder.call(&mut self.kernel, 314, &words).data)
        }
        fn value(data: &[u8]) -> u32 {
            let words: Vec<_> =
                data.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
            assert_eq!((words.len(), words[0], words[1], words[3]), (4, !1, 0, 0));
            words[2]
        }
        fn counted(&self) -> u32 {
            self.gpu.counters.value(1)
        }
        fn until(&self, value: u32) {
            for _ in 0..2000 {
                if self.counted() == value {
                    return;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            panic!("{} and not {value}", self.counted());
        }
        /// Image, time in milliseconds, and whether it is the last.
        fn output(&mut self) -> Option<(u32, u32, bool)> {
            let reply = self.decoder.call(&mut self.kernel, 213, &[]);
            if reply.result == EMPTY {
                return None;
            }
            assert_eq!((reply.result, reply.data.len()), (ResultCode::SUCCESS, 64));
            let word = |n: usize| u32::from_le_bytes(reply.data[n * 4..][..4].try_into().unwrap());
            assert_eq!([1, 2, 3, 4, 5, 7].map(word), [4, 3, 4, 3, 0, 0]);
            Some((word(0), word(6) / 1_000_000, word(8) == 1))
        }
    }

    #[test]
    fn a_movie() {
        let mut s = setup();
        let ready = s.decoder.event(&mut s.kernel, 3, &[]);
        assert_eq!(s.decoder.event(&mut s.kernel, 3, &[]), ready);
        assert_eq!((s.lend(1), s.lend(2)), (1, 2));
        let space = s.kernel.space.clone();
        let pages = space.translate(VAddr(AT)).map(|at| at..at.add(0x8000)).expect("mapped");
        space.memory().tracker().watch(pages.clone());
        s.decoder.gives(&mut s.kernel, 6, &[], &[]);
        while !nx2_kernel::ipc::KernelCalls::is_signalled(&s.kernel, ready) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(s.output(), None);
        // The hidden one takes no image.
        for (first, time) in [(7, 0), (0, 16_000), (9, 33_000)] {
            assert_eq!(s.submit(first, time, false), ResultCode::SUCCESS);
        }
        s.until(2);
        assert_eq!((s.output(), s.output()), (Some((1, 0, false)), Some((2, 33, false))));
        assert_eq!(s.output(), None);
        let mut written = 0;
        space.memory().tracker().take_written(pages, |_| written += 1);
        assert!(written >= 4, "a renderer does not see the pictures");
        // Cut to the image, with rows of 64 bytes, and color behind 128 rows.
        for (image, value) in [(0, 7), (0x4000, 9)] {
            let raw = memory(&s.kernel, image, 0x2100);
            assert_eq!(
                (&raw[..4], &raw[0x80..0x84], raw[0xc0]),
                (&[value; 4][..], &[value; 4][..], 0)
            );
            assert_eq!((&raw[0x2000..0x2004], raw[0x2040]), (&[value + 1; 4][..], value + 1));
        }
        // What the game reads an image with.
        let mut words = [0; 32];
        (words[0], words[2], words[4], words[6], words[8]) = (0xa, 0x4000, 64, 0x6000, 64);
        s.server.gives(&mut s.kernel, 961, &bytes(&[2]), &bytes(&words));

        // After the end, an image that comes back is another end.
        assert_eq!((s.give_back(1), s.give_back(2)), (3, 4));
        assert_eq!(s.submit(11, 50_000, true), ResultCode::SUCCESS);
        s.until(4);
        assert_eq!((s.output(), s.output()), (Some((1, 50, true)), Some((2, 50, true))));
        assert_eq!((s.give_back(1), s.counted()), (5, 5));
        assert_eq!(s.output(), Some((1, 50, true)));
    }

    #[test]
    fn a_full_decoder_keeps_what_it_refused() {
        let mut s = setup();
        s.decoder.gives(&mut s.kernel, 6, &[], &[]);
        // Two pictures are made ahead, and 24 packets wait.
        let mut sent = 0;
        let mut refused = 0;
        while refused < 50 {
            if s.submit(sent as u8 + 1, sent * 1000, false) == ResultCode::SUCCESS {
                sent += 1;
                refused = 0;
            } else {
                refused += 1;
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert_eq!(sent, 26);
        // The game goes on with the one behind it, which is the last.
        assert_eq!(s.submit(28, 27_000, true), ResultCode::SUCCESS);
        for n in 0..28 {
            let value = if n == 0 { s.lend(1) } else { s.give_back(1) };
            s.until(value);
            assert_eq!(s.output(), Some((1, n, n == 27)));
        }
    }

    #[test]
    fn a_stop_ends_all_waits() {
        let mut s = setup();
        s.decoder.gives(&mut s.kernel, 6, &[], &[]);
        assert_eq!(s.submit(1, 0, false), ResultCode::SUCCESS);
        let (first, second) = (s.lend(1), s.lend(2));
        s.until(first);
        // The rest of the picture's work is behind the count.
        while s.output().is_none() {
            std::thread::sleep(Duration::from_millis(1));
        }
        s.decoder.gives(&mut s.kernel, 8, &[], &[]);
        assert_eq!(s.counted(), first);
        s.decoder.gives(&mut s.kernel, 207, &[], &[]);
        assert_eq!(s.counted(), second);
        assert_eq!((s.give_back(1), s.counted()), (3, 3));
        // It starts again. The images are not counted twice.
        s.decoder.gives(&mut s.kernel, 6, &[], &[]);
        assert_eq!(s.submit(5, 1000, false), ResultCode::SUCCESS);
        loop {
            match s.output() {
                Some(output) => break assert_eq!(output, (2, 1, false)),
                None => std::thread::sleep(Duration::from_millis(1)),
            }
        }
        assert_eq!(s.counted(), 3);
        s.decoder.gives(&mut s.kernel, 212, &bytes(&[1]), &[]);
        s.decoder.gives(&mut s.kernel, 115, &[], &[]);
        s.decoder.event(&mut s.kernel, 3, &[]);
        s.decoder.fails(&mut s.kernel, 311, &bytes(&[3]), codes::NOT_THERE);
        let Setup { mut kernel, gpu, mut decoder, .. } = s;
        decoder.session.close(&mut kernel);
        assert_eq!(kernel.events(), 0);
        drop(decoder);
        while gpu.counters.taken() != 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn what_there_is_not() {
        let mut s = setup();
        let k = &mut s.kernel;
        k.space.copy_in(VAddr(AT + 0x7000), b"video/xyz\0").expect("mapped");
        let name = [buffer(0x7000, 10, In, false)];
        let mut video: Probe<VideoServer> = s.server.hands(k, 1002, &[]).tipc();
        let mut decoder: Probe<VideoDecoder> = video.hands(k, 1, &[]).tipc();
        let reply = decoder.full(k, 101, &[0; 16], &name, &[]);
        assert_eq!(reply.result, results::UNKNOWN);
        assert!(video.journal.take_lines().iter().any(|line| line.contains("no decoder")));
        // Colors that are not made, too many, too large, and memory that is too small.
        s.server.fails(k, 991, &wish(2, &[1]), codes::BAD_SIZE);
        s.server.fails(k, 991, &wish(1, &[65]), codes::BAD_SIZE);
        let mut large = wish(1, &[1]);
        large[8..12].fill(0xff);
        s.server.fails(k, 991, &large, codes::BAD_SIZE);
        s.server.fails(k, 911, &wish(1, &[3, 1]), codes::BAD_SIZE);
        s.server.fails(k, 911, &wish(1, &[1, 9]), codes::NOT_THERE);
        // An image for the display is not one for movies, and the other way round.
        s.server.fails(k, 428, &bytes(&[s.image]), codes::NOT_THERE);
        s.server.gives(k, 912, &bytes(&[s.image]), &[]);
        s.server.fails(k, 961, &bytes(&[s.image]), codes::NOT_THERE);
    }
}
