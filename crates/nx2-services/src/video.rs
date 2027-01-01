//! `nx2:vdec` and `nx2:vdecsvc`: movies. A game takes the packets out of its own file, sends them here, lends images for the
//! pictures, and is told by a syncpoint when there is a picture in one.
//!
//! The commands, `MovieClock` pacing, and what they mean are from the upstream reference (`nx2_gsv.h` and `nx2_movie_clock.h`).
//! `nx2-video` turns the packets into pictures.

use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};
use std::time::Duration;

use nx2_gpu::Syncpoints;
use nx2_kernel::ipc::{EventId, KernelCalls, Object, Signal};
use nx2_types::{COUNTER_HZ, Clock, Fence, ResultCode};
use nx2_video::{Decoder, Picture};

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
/// Packets that wait before others are refused, as in the upstream reference.
const MOST_PACKETS: usize = 24;
/// Pictures that are kept while no image is free.
const MOST_AHEAD: usize = 2;
/// Maximum consecutive late frames dropped before outputting one (upstream `MaxDroppedInARow`).
const MAX_DROPPED_IN_A_ROW: u32 = 30;
/// A client holding more output images than this paces frames itself (upstream `MaxHeldForPacing`).
const MAX_HELD_FOR_PACING: usize = 2;

/// Makes a decoder for a format name such as `video/vp9` or `video/av1` and configured size.
pub(crate) type Decoders = Arc<dyn Fn(&str, u32, u32) -> Option<Box<dyn Decoder>> + Send + Sync>;

/// The clock a video decoder session (`nx2:vdecsvc`) drops late frames by (after the reference `Nx2MovieClock`).
///
/// Tracks the PTS the movie's audio has reached in host microseconds so unpaced players (which show one
/// decoded frame per rendered frame without skipping) stay in sync with audio instead of falling behind,
/// while paced players that hold frames until their own audio clock catches up are followed cleanly.
#[derive(Default)]
struct MovieClock {
    /// Host time minus PTS of the frame the clock started from.
    offset: Option<i64>,
    last_acquire: i64,
    last_acquired_pts: u64,
    last_acquire_presents: u64,
    last_acquire_interval: i64,
}

impl MovieClock {
    /// A longer gap between acquires is a pause; restarts the clock.
    const PAUSE_GAP: i64 = 1_000_000;
    /// A longer lag is a jump in the stream; restarts the clock.
    const MAX_CATCH_UP: i64 = 3_000_000;
    /// A client holding its last acquired frame through this many presents paces frames itself.
    const PACED_PRESENTS: u64 = 2;

    fn reset(&mut self) {
        self.offset = None;
        self.last_acquire_interval = 0;
    }

    fn acquired(&mut self, now: i64, pts: u64, pause_end: i64, presents: u64, frame_interval: i64) {
        let acquired_offset = now.saturating_sub(pts as i64);
        let restart = match self.offset {
            None => true,
            Some(off) => {
                now - self.last_acquire > Self::PAUSE_GAP
                    || pause_end > self.last_acquire
                    || pts < self.last_acquired_pts
                    || acquired_offset - off > Self::MAX_CATCH_UP
            }
        };
        if restart {
            self.offset = Some(acquired_offset);
        }
        self.last_acquire = now;
        self.last_acquired_pts = pts;
        self.last_acquire_presents = presents;
        self.last_acquire_interval = frame_interval.max(0);
    }

    fn set_frame_interval(&mut self, pts: u64, frame_interval: i64) {
        if self.offset.is_some()
            && self.last_acquire_interval == 0
            && self.last_acquired_pts == pts
            && frame_interval > 0
        {
            self.last_acquire_interval = frame_interval;
        }
    }

    /// Returns whether the client releasing `released` still holds its last acquired image, and if so
    /// whether `released` is that frame's own image.
    fn held_release(
        acquired: Option<u32>,
        released: u32,
        registered: &BTreeSet<u32>,
        free: &VecDeque<Free>,
        ready: &VecDeque<Ready>,
    ) -> Option<bool> {
        let held = acquired?;
        if !registered.contains(&held)
            || free.iter().any(|f| f.image == held)
            || ready.iter().any(|r| r.image == held)
        {
            return None;
        }
        Some(held == released)
    }

    fn released(&mut self, now: i64, presents: u64, own_image: bool, frame_interval: i64) {
        let held = presents.saturating_sub(self.last_acquire_presents);
        let interval = if self.last_acquire_interval > 0 {
            self.last_acquire_interval
        } else {
            frame_interval
        };
        let paced = if own_image {
            held > Self::PACED_PRESENTS
                && interval > 0
                && now.saturating_sub(self.last_acquire) >= interval * 3 / 2
        } else {
            held >= Self::PACED_PRESENTS
        };
        if self.offset.is_some() && paced {
            self.offset = Some(now.saturating_sub(self.last_acquired_pts as i64));
        }
    }

    fn due(&self, now: i64, pause_end: i64) -> Option<u64> {
        let off = self.offset?;
        let due = now.saturating_sub(off);
        if due < 0 || now - self.last_acquire > Self::PAUSE_GAP || pause_end > self.last_acquire {
            return None;
        }
        Some(due as u64)
    }

    fn last_acquired_pts(&self) -> u64 {
        self.last_acquired_pts
    }
}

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
    frame_interval: u64,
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
    frame_interval: u64,
}

#[derive(Default)]
struct State {
    packets: VecDeque<Packet>,
    /// The one that was refused last. Games send it again, or go on with the next one, which must not lose it.
    refused: Option<Packet>,
    frames: VecDeque<Frame>,
    free: VecDeque<Free>,
    ready: VecDeque<Ready>,
    registered: BTreeSet<u32>,
    acquired_image: Option<u32>,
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
    /// Optional Annex-B SPS/PPS prefix sent via `Configure` for H.264 streams.
    config_data: Vec<u8>,
    config_sent: bool,
    /// Movie pacing clock for dropping overtaken frames when playback lags behind audio.
    clock: MovieClock,
    last_decoded_pts: Option<u64>,
    frame_interval: u64,
    dropped_in_a_row: u32,
}

impl State {
    fn has_room(&self) -> bool {
        self.running && self.ended == [false; 2] && self.packets.len() < MOST_PACKETS
    }

    /// Output images currently held by the client (registered, neither free nor awaiting `GetOutputInfo`).
    fn client_held_images(&self) -> usize {
        self.registered.len().saturating_sub(self.free.len() + self.ready.len())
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
    clock: Arc<dyn Clock>,
    presents: Arc<AtomicU64>,
    journal: Journal,
}

impl Drop for Shared {
    fn drop(&mut self) {
        self.syncpoints.free(self.syncpoint);
    }
}

impl Shared {
    fn host_time_us(&self) -> i64 {
        ((u128::from(self.clock.ticks()) * 1_000_000) / u128::from(COUNTER_HZ)) as i64
    }

    fn present_count(&self) -> u64 {
        self.presents.load(Ordering::Relaxed)
    }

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
    /// The upstream reference does so for one game only; that it is so for all is a guess.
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

    /// Drops decoded frames already overtaken by a newer decoded frame (upstream `DropOvertakenFrames`).
    ///
    /// Returns `true` when only a single late frame remains and more input is queued, signaling the
    /// decode loop to decode the next packet before filling an output image.
    fn drop_overtaken_frames(&self, state: &mut State) -> bool {
        let Some(front_pts) = state.frames.front().map(|f| f.time) else {
            return false;
        };
        let Some(due) = state.clock.due(self.host_time_us(), 0) else {
            state.dropped_in_a_row = 0;
            return false;
        };
        if front_pts < state.clock.last_acquired_pts()
            || state.client_held_images() > MAX_HELD_FOR_PACING
        {
            state.dropped_in_a_row = 0;
            return false;
        }
        while state.frames.len() >= 2 && state.dropped_in_a_row < MAX_DROPPED_IN_A_ROW {
            let front = &state.frames[0];
            let next = &state.frames[1];
            if front.end || front.picture.is_none() || next.time <= front.time || next.time > due {
                break;
            }
            state.frames.pop_front();
            state.dropped_in_a_row += 1;
        }
        let front = state.frames.front().expect("frames is non-empty");
        state.frames.len() == 1
            && !state.packets.is_empty()
            && !front.end
            && state.dropped_in_a_row < MAX_DROPPED_IN_A_ROW
            && front.time.saturating_add(state.frame_interval) < due
    }

    fn run(&self, mut decoder: Box<dyn Decoder>) {
        let mut state = lock(&self.state);
        while !state.closed {
            if std::mem::take(&mut state.flushed) {
                state.frames.clear();
                state.config_sent = false;
                state.last_decoded_pts = None;
                state.dropped_in_a_row = 0;
                drop(state);
                decoder.reset();
                state = lock(&self.state);
            } else if !state.frames.is_empty()
                && !state.free.is_empty()
                && !self.drop_overtaken_frames(&mut state)
            {
                state.dropped_in_a_row = 0;
                state = self.fill(state);
            } else if (state.frames.len() < MOST_AHEAD
                || (!state.frames.is_empty() && !state.free.is_empty()))
                && let Some(packet) = state.packets.pop_front()
            {
                let prefix = if !state.config_sent
                    && !state.config_data.is_empty()
                    && !packet.data.is_empty()
                {
                    state.config_sent = true;
                    Some(state.config_data.clone())
                } else {
                    None
                };
                if packet.end {
                    state.config_sent = false;
                }
                drop(state);
                let mut pictures = if let Some(mut combined) = prefix {
                    combined.extend_from_slice(&packet.data);
                    decoder.decode_with_pts(&combined, packet.time)
                } else {
                    decoder.decode_with_pts(&packet.data, packet.time)
                };
                if packet.end
                    && let Ok(ref mut list) = pictures
                    && let Ok(drained) = decoder.drain()
                {
                    list.extend(drained);
                }
                state = lock(&self.state);
                self.decoded(&mut state, packet, pictures);
            } else if state.has_room()
                && !state.ended[0]
                && !state.ended[1]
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
        for picture in pictures {
            let pts = picture.pts.unwrap_or(packet.time);
            if let Some(last_pts) = state.last_decoded_pts
                && pts > last_pts
                && pts - last_pts <= 100_000
            {
                let interval = pts - last_pts;
                state.frame_interval = interval;
                if state.frames.back().is_some_and(|f| f.time == last_pts) {
                    state.frames.back_mut().expect("checked").frame_interval = interval;
                } else if state.ready.back().is_some_and(|r| r.time == last_pts) {
                    state.ready.back_mut().expect("checked").frame_interval = interval;
                } else {
                    state.clock.set_frame_interval(last_pts, interval as i64);
                }
            }
            state.last_decoded_pts = Some(pts);
            state.frames.push_back(Frame {
                picture: Some(picture),
                time: pts,
                end: false,
                frame_interval: 0,
            });
        }
        if packet.end {
            if state.frames.is_empty() {
                state.frames.push_back(Frame {
                    picture: None,
                    time: packet.time,
                    end: true,
                    frame_interval: 0,
                });
            } else {
                state.frames.back_mut().expect("there is one").end = true;
            }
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
        let ready = Ready {
            image: free.image,
            size,
            time: frame.time,
            end: frame.end,
            frame_interval: frame.frame_interval,
        };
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
    pub presents: Arc<AtomicU64>,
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
            clock: call.kernel.clock().clone(),
            presents: self.presents.clone(),
            journal: call.journal.clone(),
        });
        let decoders = self.decoders.clone();
        handle(
            VideoDecoder {
                shared,
                decoders,
                codec: None,
                configured_size: (0, 0),
                event: None,
                taken: 0,
            },
            call,
        )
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
    /// Configured dimensions for deferred codec detection on first input packet.
    configured_size: (u32, u32),
    event: Option<EventId>,
    /// Packets that were taken.
    taken: u64,
}

impl VideoDecoder {
    fn start_codec_thread(
        &mut self,
        name: String,
        width: u32,
        height: u32,
        call: &Call<'_>,
    ) -> Result<(), crate::framework::Halt> {
        let decoder =
            if self.codec.is_none() { (self.decoders)(&name, width, height) } else { None };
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
        Ok(())
    }

    /// A handle of memory to work in, and its size. It is not needed here.
    fn initialize(&mut self, call: &mut Call<'_>) -> Answer {
        match call.request.copied {
            [Object::Memory(_)] => done(),
            _ => Err(results::BAD_MEMORY.into()),
        }
    }

    /// The name of the format (or Annex-B / AVCC SPS/PPS config for H.264) and configured width, height, rate.
    fn configure(&mut self, call: &mut Call<'_>) -> Answer {
        let params = words::<4>(call).unwrap_or([0; 4]);
        let (width, height) = (params[0], params[1]);
        self.configured_size = (width, height);
        let raw = call.read(0)?;
        let mut config_data = Vec::new();
        let mut name = String::from_utf8_lossy(raw.split(|b| *b == 0).next().unwrap_or_default())
            .chars()
            .take(64)
            .filter(|c| !c.is_control())
            .collect::<String>();
        if let Some(detected) = nx2_video::detect_mime(&raw) {
            if detected == "video/avc" && nx2_video::is_h264_stream(&raw) {
                config_data = raw;
            }
            if name.is_empty() || (self.decoders)(&name, width, height).is_none() {
                name = detected.into();
            }
        }
        {
            let state = &mut *lock(&self.shared.state);
            state.config_data = config_data;
            state.config_sent = false;
            state.clock.reset();
            state.last_decoded_pts = None;
            state.dropped_in_a_row = 0;
        }
        if name.is_empty() {
            // Defer codec detection until the first input packet (upstream `INx2VideoSession::Configure`).
            return done();
        }
        if self.codec.as_deref() == Some(&*name) {
            return done();
        }
        self.start_codec_thread(name, width, height, call)?;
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
        state.clock.reset();
        state.last_decoded_pts = None;
        state.dropped_in_a_row = 0;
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
        state.clock.reset();
        state.last_decoded_pts = None;
        self.shared.count_all(state);
        done()
    }

    /// Lends an image. The syncpoint reaches the value in the answer when it has a picture.
    fn lend(&mut self, image: u32, after: Option<Fence>, allow_missing: bool) -> Answer {
        if allow_missing {
            if self.shared.images.is_other_image(image) {
                return Err(codes::NOT_THERE.into());
            }
        } else {
            self.shared.images.video(image)?;
        }
        let state = &mut *lock(&self.shared.state);
        state.goal = state.goal.wrapping_add(1);
        state.registered.insert(image);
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
        self.lend(call.params().u32()?, None, false)
    }
    /// The image, a word that is not known, and the fence of the game's own reads.
    fn give_back(&mut self, call: &mut Call<'_>) -> Answer {
        let words = words::<6>(call)?;
        let image = words[0];
        {
            let state = &mut *lock(&self.shared.state);
            if let Some(own_image) = MovieClock::held_release(
                state.acquired_image,
                image,
                &state.registered,
                &state.free,
                &state.ready,
            ) {
                let frame_interval = state.frame_interval as i64;
                state.clock.released(
                    self.shared.host_time_us(),
                    self.shared.present_count(),
                    own_image,
                    frame_interval,
                );
            }
        }
        self.lend(image, fence(words[2], words[4]), true)
    }
    fn unregister(&mut self, call: &mut Call<'_>) -> Answer {
        let image = call.params().u32()?;
        let state = &mut *lock(&self.shared.state);
        state.free.retain(|free| free.image != image);
        state.registered.remove(&image);
        done()
    }

    /// A packet, its time in microseconds, and whether it is the last. The answer is how many there were.
    fn submit(&mut self, call: &mut Call<'_>) -> Answer {
        let words = words::<3>(call)?;
        let data = call.read(0)?;
        if self.codec.is_none() && nx2_video::is_h264_stream(&data) {
            let (w, h) = self.configured_size;
            let _ = self.start_codec_thread("video/avc".into(), w, h, call);
        }
        let packet = Packet { data, time: long(&words, 0), end: words[2] & 0xff != 0 };
        if !lock(&self.shared.state).submit(packet) {
            return Err(BUSY.into());
        }
        self.shared.news.notify_one();
        self.taken += 1;
        Out::new().u64(self.taken).reply()
    }

    /// The image with the next picture: its number, the size twice, 0, the time in nanoseconds, and whether it is the last.
    fn output(&mut self, _: &mut Call<'_>) -> Answer {
        let ready = {
            let state = &mut *lock(&self.shared.state);
            let ready = state.ready.pop_front().ok_or(EMPTY)?;
            state.clock.acquired(
                self.shared.host_time_us(),
                ready.time,
                0,
                self.shared.present_count(),
                ready.frame_interval as i64,
            );
            state.acquired_image = Some(ready.image);
            ready
        };
        let Ready { image, size: [width, height], time, end, .. } = ready;
        let mut words = [0; 16];
        words[..6].copy_from_slice(&[image, width, height, width, height, 0]);
        let time = time.wrapping_mul(1000);
        (words[6], words[7], words[8]) = (time as u32, (time >> 32) as u32, end.into());
        words.into_iter().fold(Out::new(), Out::u32).reply()
    }
    fn stop_thread(&self) {
        {
            let state = &mut *lock(&self.shared.state);
            (state.closed, state.running, state.event) = (true, false, None);
            self.shared.count_all(state);
        }
        self.shared.news.notify_all();
    }
}

impl Drop for VideoDecoder {
    fn drop(&mut self) {
        self.stop_thread();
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
        self.stop_thread();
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
                    pts: None,
                }]),
            }
        }
        fn reset(&mut self) {}
    }

    struct Setup {
        kernel: FakeKernel,
        gpu: Arc<FakeGpu>,
        presents: Arc<AtomicU64>,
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
        let mut graphics = Graphics::in_dock(gpu.clone());
        let presents = graphics.presents.clone();
        graphics.decoders =
            Arc::new(|name, _, _| (name == "video/vp9").then(|| Box::new(Fake) as _));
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
        Setup { kernel, gpu, presents, server, decoder, image: 1 }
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
        s.server.fails(k, 991, &wish(0, &[1]), codes::BAD_SIZE);
        // BGRA8 (2) and RGBA8 (3) decoder images are supported (4 bpp, 64B pitch, 128-row pad).
        s.server.gives(k, 991, &wish(2, &[1]), &bytes(&[0x2000, 0, 0x2000, 0]));
        s.server.gives(k, 991, &wish(3, &[1]), &bytes(&[0x2000, 0, 0x2000, 0]));
        s.server.fails(k, 991, &wish(1, &[65]), codes::BAD_SIZE);
        let mut large = wish(1, &[1]);
        large[8..12].fill(0xff);
        s.server.fails(k, 991, &large, codes::BAD_SIZE);
        s.server.fails(k, 911, &wish(1, &[3, 1]), codes::BAD_SIZE);
        s.server.fails(k, 911, &wish(1, &[1, 9]), codes::NOT_THERE);
        // Decoder images can be queried (428) and unmapped (427) just like native images (upstream `nx2_gsv.h`).
        let queried = s.server.call(k, 428, &bytes(&[s.image]));
        assert_eq!(queried.result, ResultCode::SUCCESS);
        assert_eq!(queried.data.len(), 148);
        s.server.gives(k, 427, &bytes(&[s.image]), &[]);
        s.server.gives(k, 912, &bytes(&[s.image]), &[]);
        s.server.fails(k, 961, &bytes(&[s.image]), codes::NOT_THERE);
    }

    #[test]
    fn movie_clock_drops_overtaken_frames_and_follows_paced_clients() {
        // Unit check on MovieClock pacing rules.
        let mut clock = MovieClock::default();
        assert_eq!(clock.due(100_000, 0), None);
        clock.acquired(100_000, 0, 0, 10, 33_333);
        assert_eq!(clock.due(200_000, 0), Some(100_000));
        // Unpaced release after 1 present does not shift the clock.
        clock.released(150_000, 11, false, 33_333);
        assert_eq!(clock.due(200_000, 0), Some(100_000));
        // Paced release of an older image after >= 2 presents shifts the clock back to last_acquired_pts.
        clock.released(200_000, 12, false, 33_333);
        assert_eq!(clock.due(200_000, 0), Some(0));
        // Single-image paced client: must hold > 2 presents AND >= 1.5 * interval.
        clock.acquired(200_000, 33_333, 0, 12, 33_333);
        clock.released(240_000, 15, true, 33_333); // 40ms < 50ms -> not shifted (offset stays 200_000)
        assert_eq!(clock.due(260_000, 0), Some(60_000));
        clock.released(260_000, 15, true, 33_333); // 60ms >= 50ms and 3 > 2 presents -> shifted
        assert_eq!(clock.due(260_000, 0), Some(33_333));

        // End-to-end late-frame drop in VideoDecoder: unpaced client falls 100 ms behind.
        let mut s = setup();
        s.decoder.gives(&mut s.kernel, 6, &[], &[]);
        assert_eq!(s.submit(1, 0, false), ResultCode::SUCCESS);
        let first = s.lend(1);
        s.until(first);
        assert_eq!(s.output(), Some((1, 0, false)));
        // Queue 33ms, 66ms, 99ms, and 132ms frames while host time advances 105ms with only 1 present.
        for (i, pts) in [(2, 33_000), (3, 66_000), (4, 99_000), (5, 132_000)] {
            assert_eq!(s.submit(i, pts, i == 5), ResultCode::SUCCESS);
        }
        s.kernel.ticks_pass(COUNTER_HZ * 105 / 1000);
        s.presents.fetch_add(1, Ordering::Relaxed);
        let next = s.give_back(1);
        s.until(next);
        // 33ms and 66ms were overtaken by 99ms (<= 105ms due), so 99ms is delivered next.
        assert_eq!(s.output(), Some((1, 99, false)));
    }

    #[test]
    fn dropping_a_video_decoder_without_closing_stops_its_thread() {
        use std::sync::atomic::AtomicUsize;

        struct LiveCount(Arc<AtomicUsize>);
        impl Decoder for LiveCount {
            fn decode(&mut self, _: &[u8]) -> Result<Vec<Picture>, String> {
                Ok(Vec::new())
            }
            fn reset(&mut self) {}
        }
        impl Drop for LiveCount {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }

        let mut kernel = FakeKernel::new();
        let gpu = Arc::new(FakeGpu::default());
        let live = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&live);
        let mut graphics = Graphics::in_dock(gpu);
        graphics.decoders = Arc::new(move |name, _, _| {
            (name == "video/vp9").then(|| {
                count.fetch_add(1, Ordering::AcqRel);
                Box::new(LiveCount(Arc::clone(&count))) as _
            })
        });
        let mut server = Probe::new(GraphicsServer::new(graphics)).tipc();
        let mut video: Probe<VideoServer> = server.hands(&mut kernel, 902, &[]).tipc();
        let mut decoder: Probe<VideoDecoder> = video.hands(&mut kernel, 1, &bytes(&[0; 4])).tipc();
        kernel.space.copy_in(VAddr(AT + 0x7000), b"video/vp9\0").expect("mapped");
        let name = [buffer(0x7000, 10, In, false)];
        decoder.gives_with(&mut kernel, 101, &bytes(&[4, 4, 60, 0]), &name, &[]);
        assert_eq!(live.load(Ordering::Acquire), 1, "video thread should hold the live decoder");

        drop(decoder);
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while live.load(Ordering::Acquire) != 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "video decoder thread stayed alive after VideoDecoder was dropped without close()"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}
