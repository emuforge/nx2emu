//! `aud:u` and `audren:u`: the sound renderer as a game sees it, and the devices.
//!
//! `nx2-audio` mixes it, and a [`SoundOut`] of the front end plays it.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use nx2_audio::Output;
use nx2_kernel::ipc::{EventId, KernelCalls, MemoryId, Object, Reply, Signal};
use nx2_mem::AddressSpace;
use nx2_types::{COUNTER_HZ, Clock, ResultCode, VAddr};

use crate::framework::{
    Answer, Call, Command, Events, Interface, Out, done, event, fixed, guess, named, real,
};
use crate::saves::lock;

const TOO_SMALL: ResultCode = ResultCode::new(153, 4);
const BAD_UPDATE: ResultCode = ResultCode::new(153, 41);
const NOT_SUPPORTED: ResultCode = ResultCode::new(153, 513);
const BAD_HANDLE: ResultCode = ResultCode::new(153, 1536);
const BAD_REVISION: ResultCode = ResultCode::new(153, 1537);
/// The renderer keeps its data itself, so this is the least that a game can hand over.
const WORK_MEMORY: u32 = 0x1000;

fn word(data: &[u8], at: usize) -> u32 {
    data.get(at..at + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn long(data: &[u8], at: usize) -> u64 {
    u64::from(word(data, at)) | u64::from(word(data, at + 4)) << 32
}

/// The version of the interface that a game was built for: `REV` and a digit, or `REv` for the new console.
fn revision(raw: u32) -> Result<u32, ResultCode> {
    let [r, e, v, digit] = raw.to_le_bytes();
    let last = match [r, e, v] {
        [b'R', b'E', b'V'] => 15,
        [b'R', b'E', b'v'] => 16,
        _ => return Err(BAD_REVISION),
    };
    let number = digit.checked_sub(b'0').map(u32::from);
    number.filter(|n| *n <= last).ok_or(BAD_REVISION)
}

/// What a game asks for when it opens a renderer.
#[derive(Clone, Copy)]
struct Shape {
    mixer: nx2_audio::Shape,
    manual: bool,
}

impl Shape {
    const SIZE: usize = 0x34;

    fn read(raw: &[u8; Self::SIZE]) -> Result<Self, ResultCode> {
        let mixer = nx2_audio::Shape::read(raw, revision(word(raw, 0x30))?).ok_or(BAD_UPDATE)?;
        Ok(Self { mixer, manual: raw[0x23] == 1 })
    }
}

/// Where the console's sound goes: left and right in turn, 48,000 pairs in a second.
pub trait SoundOut: Send + Sync {
    /// Takes sound. It never waits, and only one thread at a time calls it.
    fn push(&self, samples: &[i16]);
    /// How many pairs it has that were not played yet.
    fn queued(&self) -> usize;
    /// How many pairs it plays at once.
    fn period(&self) -> usize;
}

/// The front end's output. It belongs to the renderer that was opened last.
struct Speaker {
    out: Arc<dyn SoundOut>,
    /// The number of that renderer.
    newest: Mutex<u64>,
}

/// Six channels become two with the factors that the upstream reference has for a game that says none. Of others, the first two are taken.
fn stereo(sound: &Output, volume: f32) -> Vec<i16> {
    let (channels, samples) = (sound.channels, &sound.samples);
    let pair = |from: &[i16]| match *from {
        [left, right, center, low, back_left, back_right] => {
            let [center, low] = [f32::from(center) * 0.596, f32::from(low) * 0.354];
            let side = |front, back| f32::from(front) + center + low + f32::from(back) * 0.707;
            [side(left, back_left), side(right, back_right)]
        }
        [one] => [f32::from(one); 2],
        [left, right, ..] => [f32::from(left), f32::from(right)],
        [] => [0.; 2],
    };
    // The conversion cuts what is too loud.
    samples.chunks_exact(channels.max(1)).flat_map(pair).map(|s| (s * volume) as i16).collect()
}

/// Ticks of a frame of 5 ms.
const FRAME: u64 = COUNTER_HZ / 200;

/// When the next frame is due.
struct Pace {
    /// Ticks of the console's clock up to which it has played.
    until: u64,
    /// Pairs in the output when it was last seen, and when it last had played some.
    queued: usize,
    played: u64,
}

impl Pace {
    fn new(now: u64) -> Self {
        Self { until: now, queued: 0, played: now }
    }

    /// One frame each 5 ms. What a host has missed that was late by more than 20 is not played.
    fn by_clock(&mut self, now: u64) -> bool {
        self.until = self.until.max(now.saturating_sub(20 * FRAME));
        let due = now.saturating_sub(self.until) >= FRAME;
        self.until += if due { FRAME } else { 0 };
        due
    }

    /// Whether to play a frame, and whether the output gets it. The output's clock is the one that counts, so the queue
    /// is kept at what it plays at once and 20 ms: forge-app's device starts when it has that and 800 pairs. When it plays nothing, the game still goes on, by the console's clock.
    fn by_output(&mut self, now: u64, out: &dyn SoundOut) -> (bool, bool) {
        const PAIRS: usize = 240;
        let (queued, period) = (out.queued(), out.period());
        if queued < self.queued {
            self.played = now;
        }
        self.queued = queued;
        if queued >= period + 4 * PAIRS {
            let patience = (4 * period as u64 * COUNTER_HZ / 48_000).max(COUNTER_HZ / 10);
            return (now.saturating_sub(self.played) > patience && self.by_clock(now), false);
        }
        // At most a third faster than the clock, but for what is played at once. While the console stands still, this ends.
        let most = (period / PAIRS) as u64 + 2;
        self.until = self.until.max(now.saturating_sub(most * FRAME));
        let due = now.saturating_sub(self.until) >= FRAME * 3 / 4;
        if due {
            self.until += FRAME * 3 / 4;
            self.queued += PAIRS;
        }
        (due, due)
    }
}

struct State {
    shape: Shape,
    mixer: nx2_audio::Renderer,
    /// The game's memory, where the data of its voices is.
    memory: AddressSpace,
    active: bool,
    /// Frames that were played.
    frames: u64,
    pace: Pace,
    /// Address and size of the memory that a game has attached.
    pools: Vec<(u64, u64)>,
}

impl State {
    fn new(shape: Shape, memory: AddressSpace, now: u64) -> Self {
        /// The host's.
        const CHANNELS: usize = 2;
        let nx2_audio::Shape { voices, effects, .. } = shape.mixer;
        Self {
            mixer: nx2_audio::Renderer::new(shape.mixer, CHANNELS),
            shape,
            memory,
            active: false,
            frames: 0,
            pace: Pace::new(now),
            pools: vec![(0, 0); effects + voices * 4],
        }
    }

    /// The next frame, when it is due. The second is whether the output gets it.
    fn frame(&mut self, now: u64, out: Option<&dyn SoundOut>) -> Option<(Vec<Output>, bool)> {
        if !self.active {
            self.pace = Pace::new(now);
            return None;
        }
        let (due, wanted) = match out {
            Some(out) => self.pace.by_output(now, out),
            None => (self.pace.by_clock(now), false),
        };
        due.then(|| {
            self.frames += 1;
            (self.mixer.frame(&self.memory), wanted)
        })
    }

    /// `RequestUpdate`: a header with the sizes of the parts, then the parts. The answer is built like it.
    fn update(&mut self, input: &[u8]) -> Result<Vec<u8>, ResultCode> {
        const HEADER: usize = 0x40;
        if input.len() < HEADER {
            return Err(BAD_UPDATE);
        }
        // Behavior, pools, voices, their channels, effects, mixes, sinks, performance and splitters.
        let sizes: [usize; 9] = std::array::from_fn(|n| word(input, 4 + n * 4) as usize);
        let mut rest = &input[HEADER..];
        let mut take = |size: usize| {
            let (part, after) = rest.split_at_checked(size).ok_or(BAD_UPDATE)?;
            rest = after;
            Ok::<_, ResultCode>(part)
        };
        let behavior = take(sizes[0])?;
        let pools = take(sizes[1])?;
        let channels = take(sizes[3])?;
        let voices = take(sizes[2])?;
        let effects = take(sizes[4])?;
        let [splitters, mixes, sinks] = [take(sizes[8])?, take(sizes[5])?, take(sizes[6])?];
        take(sizes[7])?;
        let number = self.shape.mixer.revision;
        if !rest.is_empty()
            || behavior.len() != 0x10
            || revision(word(behavior, 0)) != Ok(number)
            || pools.len() != self.pools.len() * 0x20
        {
            return Err(BAD_UPDATE);
        }

        let mut parts = [const { Vec::new() }; 7];
        for (pool, raw) in self.pools.iter_mut().zip(pools.as_chunks::<0x20>().0) {
            let mut status = [0; 0x10];
            status[0] = Self::pool(pool, raw);
            parts[0].extend_from_slice(&status);
        }
        let update = nx2_audio::Update { channels, voices, effects, splitters, mixes, sinks };
        let status = self.mixer.update(&update, self.active).map_err(|_| BAD_UPDATE)?;
        (parts[1], parts[2], parts[3]) = (status.voices, status.effects, status.sinks);
        // No times are measured.
        parts[4] = vec![0; 0x10];
        parts[5] = Self::errors(&status.wrong);
        if number >= 5 {
            parts[6].extend_from_slice(&self.frames.to_le_bytes());
            parts[6].extend_from_slice(&[0; 8]);
        }

        let mut answer = vec![0; HEADER];
        let last = if number > 15 { *b"REv@" } else { *b"REV?" };
        answer[..4].copy_from_slice(&last);
        for (part, at) in parts.iter().zip([0x8, 0xc, 0x14, 0x1c, 0x20, 0x4, 0x28]) {
            answer[at..at + 4].copy_from_slice(&(part.len() as u32).to_le_bytes());
            answer.extend_from_slice(part);
        }
        let size = answer.len() as u32;
        answer[0x3c..0x40].copy_from_slice(&size.to_le_bytes());
        Ok(answer)
    }

    /// The list of errors: a code and the address, for as many as fit, and how many there are.
    fn errors(wrong: &[u64]) -> Vec<u8> {
        const MOST: usize = 10;
        let mut errors = vec![0; 0xb0];
        for (error, address) in
            errors.as_chunks_mut::<0x10>().0.iter_mut().zip(&wrong[..wrong.len().min(MOST)])
        {
            error[..4].copy_from_slice(&BAD_UPDATE.0.to_le_bytes());
            error[8..].copy_from_slice(&address.to_le_bytes());
        }
        errors[0xa0] = wrong.len().min(MOST) as u8;
        errors
    }

    /// Attaches a pool or lets go of it, and returns its new state. 0 is for no change, and for what cannot be done.
    fn pool(pool: &mut (u64, u64), raw: &[u8]) -> u8 {
        const DETACH: u32 = 2;
        const DETACHED: u8 = 3;
        const ATTACH: u32 = 4;
        const ATTACHED: u8 = 5;
        let wanted = (long(raw, 0), long(raw, 8));
        if wanted.0 == 0 || wanted.1 == 0 || (wanted.0 | wanted.1) & 0xfff != 0 {
            return 0;
        }
        match word(raw, 0x10) {
            ATTACH => {
                *pool = wanted;
                ATTACHED
            }
            DETACH if *pool == wanted => {
                *pool = (0, 0);
                DETACHED
            }
            _ => 0,
        }
    }
}

struct Playing {
    state: Mutex<State>,
    clock: Arc<dyn Clock>,
    rendered: Arc<dyn Signal>,
    speaker: Option<Arc<Speaker>>,
    /// Which renderer this is.
    number: u64,
    volume: Arc<Mutex<f32>>,
}

impl Playing {
    /// Plays the frames that are due. The game can give an update between two of them.
    fn go_on(&self) {
        loop {
            // Held until the sound is in, so that no two renderers push.
            let newest = self.speaker.as_ref().map(|speaker| (speaker, lock(&speaker.newest)));
            let out = newest.as_ref().filter(|(_, newest)| **newest == self.number);
            let out = out.map(|(speaker, _)| &*speaker.out);
            let frame = lock(&self.state).frame(self.clock.ticks(), out);
            let Some((sounds, wanted)) = frame else { return };
            if let Some(out) = out.filter(|_| wanted) {
                out.push(&self.together(&sounds));
            }
            drop(newest);
            self.rendered.signal();
        }
    }

    /// The sound of all devices. A frame without a device is silent.
    fn together(&self, sounds: &[Output]) -> Vec<i16> {
        let volume = *lock(&self.volume);
        let mut all = vec![0; 480];
        for sound in sounds {
            for (all, sample) in all.iter_mut().zip(stereo(sound, volume)) {
                *all = i16::saturating_add(*all, sample);
            }
        }
        all
    }

    /// Goes on in time until the renderer is closed. While the console's clock stands still, so does this.
    fn run(playing: &Weak<Self>) {
        while let Some(playing) = playing.upgrade() {
            playing.go_on();
            drop(playing);
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

/// What all of these services share.
#[derive(Clone)]
pub struct Sound {
    /// Whether renderers go on by themselves. In a test, the test moves them.
    alone: bool,
    /// The renderer that was opened last.
    #[cfg(test)]
    last: Arc<Mutex<Weak<Playing>>>,
    /// Of the one output that has a volume.
    volume: Arc<Mutex<f32>>,
    speaker: Option<Arc<Speaker>>,
}

impl Sound {
    pub(crate) fn new(alone: bool, out: Option<Arc<dyn SoundOut>>) -> Self {
        Self {
            alone,
            speaker: out.map(|out| Arc::new(Speaker { out, newest: Mutex::new(0) })),
            #[cfg(test)]
            last: Arc::new(Mutex::new(Weak::new())),
            volume: Arc::new(Mutex::new(1.)),
        }
    }
}

/// `aud:u`: the managers of the older services.
pub struct AudioClient(pub(crate) Sound);

impl AudioClient {
    fn inputs(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(AudioInManager)
    }
    fn outputs(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(AudioOutManager(self.0.clone()))
    }
    fn renderers(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(RendererManager(self.0.clone()))
    }
}

impl Interface for AudioClient {
    const NAME: &'static str = "aud:u";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetAudioInManager", 0, 0, Self::inputs),
        guess(1, "GetAudioOutManager (guessed)", 0, 0, Self::outputs),
        guess(2, "GetAudioRendererManager (guessed)", 0, 0, Self::renderers),
    ];
}

const AUDIO_NOT_FOUND: ResultCode = ResultCode::new(153, 1);
const AUDIO_OPERATION_FAILED: ResultCode = ResultCode::new(153, 2);
const AUDIO_INVALID_RATE: ResultCode = ResultCode::new(153, 1001);
const AUDIO_INVALID_CHANNELS: ResultCode = ResultCode::new(153, 1002);
const MAX_AUDIO_BUFFERS: usize = 32;

const DEVICE_OUT: [u8; 0x100] = name("DeviceOut");
const DEVICE_IN: [u8; 0x100] = name("AudioBuiltInMicrophone");

/// `audout:u`: Switch 1/2 PCM audio output manager (upstream `audio_out_manager.cpp`).
pub struct AudioOutManager(pub(crate) Sound);

impl AudioOutManager {
    fn list(&mut self, call: &mut Call<'_>) -> Answer {
        let count = call.write_items(0, &[DEVICE_OUT])?;
        Out::new().u32(count as u32).reply()
    }

    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let sample_rate = params.u32()? as i32;
        let channel_count = (params.u32()? & 0xffff) as u16;
        let _aruid = params.u64()?;
        if !matches!(call.request.copied, [Object::Process]) {
            return Err(BAD_HANDLE.into());
        }
        let raw_name = call.read(0)?;
        let requested =
            String::from_utf8_lossy(raw_name.split(|&b| b == 0).next().unwrap_or_default());
        if !requested.is_empty() && requested != "DeviceOut" {
            return Err(AUDIO_NOT_FOUND.into());
        }
        if sample_rate > 0 && sample_rate != 48_000 {
            return Err(AUDIO_INVALID_RATE.into());
        }
        let channels = match channel_count {
            0 | 2 => 2u32,
            6 => 6u32,
            _ => return Err(AUDIO_INVALID_CHANNELS.into()),
        };
        if call.write_items(0, &[DEVICE_OUT])? == 0 {
            return Err(TOO_SMALL.into());
        }
        let release_event = call.kernel.create_event();
        let clock = call.kernel.clock().clone();
        let shared = Arc::new(AudioOutShared {
            state: Mutex::new(AudioOutState {
                started: false,
                channels,
                volume: 1.0,
                played_samples: 0,
                next_due: clock.ticks(),
                queued: VecDeque::new(),
                released: VecDeque::new(),
            }),
            memory: call.kernel.memory().clone(),
            clock,
            event: call.kernel.signaller(release_event),
            speaker: self.0.speaker.clone(),
            device_volume: self.0.volume.clone(),
        });
        if self.0.alone {
            let weak = Arc::downgrade(&shared);
            let _ = std::thread::Builder::new()
                .name("audout".to_owned())
                .spawn(move || AudioOutShared::run(&weak));
        }
        let data = Out::new().u32(48_000).u32(channels).u32(2).u32(1).into_bytes();
        let session = crate::framework::open(AudioOut { shared, release_event }, call.journal);
        let mut reply = Reply::with(data);
        reply.sessions.push(session);
        Ok(reply)
    }
}

impl Interface for AudioOutManager {
    const NAME: &'static str = "audout:u";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "ListAudioOuts", 0, 4, Self::list),
        real(1, "OpenAudioOut", 16, 16, Self::open),
        real(2, "ListAudioOutsAuto", 0, 4, Self::list),
        real(3, "OpenAudioOutAuto", 16, 16, Self::open),
    ];
}

struct QueuedAudioBuffer {
    tag: u64,
    samples: VAddr,
    size: u64,
    frames: u64,
    due: u64,
}

struct AudioOutState {
    started: bool,
    channels: u32,
    volume: f32,
    played_samples: u64,
    next_due: u64,
    queued: VecDeque<QueuedAudioBuffer>,
    released: VecDeque<u64>,
}

struct AudioOutShared {
    state: Mutex<AudioOutState>,
    memory: AddressSpace,
    clock: Arc<dyn Clock>,
    event: Arc<dyn Signal>,
    speaker: Option<Arc<Speaker>>,
    device_volume: Arc<Mutex<f32>>,
}

impl AudioOutShared {
    fn run(shared: &Weak<Self>) {
        while let Some(shared) = shared.upgrade() {
            shared.advance();
            drop(shared);
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn advance(&self) {
        let now = self.clock.ticks();
        let mut ready = Vec::new();
        let (channels, volume) = {
            let mut st = lock(&self.state);
            if !st.started {
                return;
            }
            while let Some(front) = st.queued.front() {
                if front.due > now {
                    break;
                }
                let buf = st.queued.pop_front().expect("checked");
                st.played_samples = st.played_samples.saturating_add(buf.frames);
                st.released.push_back(buf.tag);
                ready.push(buf);
            }
            (st.channels, st.volume * *lock(&self.device_volume))
        };
        if ready.is_empty() {
            return;
        }
        if let Some(speaker) = &self.speaker {
            for buf in &ready {
                let bytes = (buf.size as usize).min(48_000 * 6 * 2);
                if bytes >= 2 && buf.samples.0 != 0 {
                    let mut raw = vec![0u8; bytes & !1];
                    if self.memory.copy_out(buf.samples, &mut raw).is_ok() {
                        let samples: Vec<i16> = raw
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|pair| i16::from_le_bytes(*pair))
                            .collect();
                        let out =
                            Output { name: String::new(), channels: channels as usize, samples };
                        let mixed = stereo(&out, volume);
                        if speaker.out.queued() < speaker.out.period() + 4800 {
                            speaker.out.push(&mixed);
                        }
                    }
                }
            }
        }
        self.event.signal();
    }
}

/// `IAudioOut` (upstream `audio_out.cpp`).
pub struct AudioOut {
    shared: Arc<AudioOutShared>,
    release_event: EventId,
}

impl AudioOut {
    fn state(&mut self, _: &mut Call<'_>) -> Answer {
        self.shared.advance();
        let started = lock(&self.shared.state).started;
        Out::new().u32(u32::from(!started)).reply()
    }
    fn start(&mut self, _: &mut Call<'_>) -> Answer {
        let mut st = lock(&self.shared.state);
        if st.started {
            return Err(AUDIO_OPERATION_FAILED.into());
        }
        st.started = true;
        let mut cursor = self.shared.clock.ticks();
        for buf in &mut st.queued {
            let ticks = buf.frames.saturating_mul(COUNTER_HZ) / 48_000;
            cursor = cursor.saturating_add(ticks);
            buf.due = cursor;
        }
        st.next_due = cursor;
        done()
    }
    fn stop(&mut self, _: &mut Call<'_>) -> Answer {
        let mut st = lock(&self.shared.state);
        if st.started {
            st.started = false;
            let mut released_any = false;
            while let Some(buf) = st.queued.pop_front() {
                st.released.push_back(buf.tag);
                released_any = true;
            }
            if released_any {
                self.shared.event.signal();
            }
        }
        done()
    }
    fn append(&mut self, call: &mut Call<'_>) -> Answer {
        self.shared.advance();
        let tag = call.params().u64()?;
        let raw = call.read(0)?;
        if raw.len() < 0x28 {
            return Err(TOO_SMALL.into());
        }
        let u64_at = |at: usize| u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
        let samples = VAddr(u64_at(8));
        let size = u64_at(0x18);
        let mut st = lock(&self.shared.state);
        if st.queued.len() + st.released.len() >= MAX_AUDIO_BUFFERS {
            return Err(ResultCode::new(153, 8).into());
        }
        let frame_bytes = u64::from(st.channels) * 2;
        let frames = size / frame_bytes.max(2);
        let now = self.shared.clock.ticks();
        let base = st.next_due.max(now);
        let ticks = frames.saturating_mul(COUNTER_HZ) / 48_000;
        let due = base.saturating_add(ticks);
        st.next_due = due;
        st.queued.push_back(QueuedAudioBuffer { tag, samples, size, frames, due });
        done()
    }
    fn register_event(&mut self, _: &mut Call<'_>) -> Answer {
        event(self.release_event)
    }
    fn released(&mut self, call: &mut Call<'_>) -> Answer {
        self.shared.advance();
        let out_size = call.output_size(0);
        let cap = out_size / 8;
        let mut tags = Vec::new();
        {
            let mut st = lock(&self.shared.state);
            while tags.len() < cap {
                let Some(tag) = st.released.pop_front() else { break };
                tags.push(tag);
            }
        }
        let mut bytes = Vec::with_capacity(tags.len() * 8);
        for tag in &tags {
            bytes.extend_from_slice(&tag.to_le_bytes());
        }
        if !bytes.is_empty() {
            call.write(0, &bytes)?;
        } else if out_size >= 8 {
            call.write(0, &[0u8; 8])?;
        }
        Out::new().u32(tags.len() as u32).reply()
    }
    fn contains(&mut self, call: &mut Call<'_>) -> Answer {
        self.shared.advance();
        let tag = call.params().u64()?;
        let st = lock(&self.shared.state);
        let present = st.queued.iter().any(|b| b.tag == tag) || st.released.contains(&tag);
        Out::new().bool(present).reply()
    }
    fn count(&mut self, _: &mut Call<'_>) -> Answer {
        self.shared.advance();
        let st = lock(&self.shared.state);
        Out::new().u32((st.queued.len() + st.released.len()) as u32).reply()
    }
    fn played_samples(&mut self, _: &mut Call<'_>) -> Answer {
        self.shared.advance();
        Out::new().u64(lock(&self.shared.state).played_samples).reply()
    }
    fn flush(&mut self, _: &mut Call<'_>) -> Answer {
        let mut st = lock(&self.shared.state);
        let mut any = false;
        while let Some(buf) = st.queued.pop_front() {
            st.released.push_back(buf.tag);
            any = true;
        }
        if any {
            self.shared.event.signal();
        }
        Out::new().bool(any).reply()
    }
    fn set_volume(&mut self, call: &mut Call<'_>) -> Answer {
        lock(&self.shared.state).volume = call.params().f32()?;
        done()
    }
    fn volume(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().f32(lock(&self.shared.state).volume).reply()
    }
}

impl Interface for AudioOut {
    const NAME: &'static str = "IAudioOut";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetAudioOutState", 0, 4, Self::state),
        real(1, "Start", 0, 0, Self::start),
        real(2, "Stop", 0, 0, Self::stop),
        real(3, "AppendAudioOutBuffer", 8, 0, Self::append),
        real(4, "RegisterBufferEvent", 0, 0, Self::register_event),
        real(5, "GetReleasedAudioOutBuffers", 0, 4, Self::released),
        real(6, "ContainsAudioOutBuffer", 8, 1, Self::contains),
        real(7, "AppendAudioOutBufferAuto", 8, 0, Self::append),
        real(8, "GetReleasedAudioOutBuffersAuto", 0, 4, Self::released),
        real(9, "GetAudioOutBufferCount", 0, 4, Self::count),
        real(10, "GetAudioOutPlayedSampleCount", 0, 8, Self::played_samples),
        real(11, "FlushAudioOutBuffers", 0, 1, Self::flush),
        real(12, "SetAudioOutVolume", 4, 0, Self::set_volume),
        real(13, "GetAudioOutVolume", 0, 4, Self::volume),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        lock(&self.shared.state).started = false;
        kernel.close_event(self.release_event);
    }
}

/// `audin:u`: silent microphone capture manager (upstream `audio_in_manager.cpp`).
pub struct AudioInManager;

impl AudioInManager {
    fn list(&mut self, call: &mut Call<'_>) -> Answer {
        let count = call.write_items(0, &[DEVICE_IN])?;
        Out::new().u32(count as u32).reply()
    }

    fn open_with_protocol(&mut self, call: &mut Call<'_>, has_protocol: bool) -> Answer {
        let mut params = call.params();
        if has_protocol {
            let _protocol = params.u32()?;
        }
        let sample_rate = params.u32()? as i32;
        let channel_count = (params.u32()? & 0xffff) as u16;
        let _aruid = params.u64()?;
        if !matches!(call.request.copied, [Object::Process]) {
            return Err(BAD_HANDLE.into());
        }
        if sample_rate > 0 && sample_rate != 48_000 {
            return Err(AUDIO_INVALID_RATE.into());
        }
        let channels = match channel_count {
            0 | 2 => 2u32,
            1 => 1u32,
            _ => return Err(AUDIO_INVALID_CHANNELS.into()),
        };
        if call.write_items(0, &[DEVICE_IN])? == 0 {
            return Err(TOO_SMALL.into());
        }
        let release_event = call.kernel.create_event();
        let data = Out::new().u32(48_000).u32(channels).u32(2).u32(1).into_bytes();
        let session = crate::framework::open(
            AudioIn {
                started: false,
                channels,
                gain: 1.0,
                release_event,
                queued: VecDeque::new(),
                released: VecDeque::new(),
                next_due: call.kernel.clock().ticks(),
            },
            call.journal,
        );
        let mut reply = Reply::with(data);
        reply.sessions.push(session);
        Ok(reply)
    }

    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        self.open_with_protocol(call, false)
    }

    fn open_protocol(&mut self, call: &mut Call<'_>) -> Answer {
        self.open_with_protocol(call, true)
    }
}

impl Interface for AudioInManager {
    const NAME: &'static str = "audin:u";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "ListAudioIns", 0, 4, Self::list),
        real(1, "OpenAudioIn", 16, 16, Self::open),
        real(2, "ListAudioInsAuto", 0, 4, Self::list),
        real(3, "OpenAudioInAuto", 16, 16, Self::open),
        real(4, "ListAudioInsAutoFiltered", 0, 4, Self::list),
        real(5, "OpenAudioInProtocolSpecified", 20, 16, Self::open_protocol),
    ];
}

/// `IAudioIn`: captures silence on guest clock pace (upstream `audio_in.cpp`).
pub struct AudioIn {
    started: bool,
    channels: u32,
    gain: f32,
    release_event: EventId,
    queued: VecDeque<QueuedAudioBuffer>,
    released: VecDeque<u64>,
    next_due: u64,
}

impl AudioIn {
    fn advance(&mut self, call: &mut Call<'_>) {
        if !self.started {
            return;
        }
        let now = call.kernel.clock().ticks();
        let mut released_any = false;
        while let Some(front) = self.queued.front() {
            if front.due > now {
                break;
            }
            let buf = self.queued.pop_front().expect("checked");
            if buf.samples.0 != 0 && buf.size > 0 {
                let len = (buf.size as usize).min(48_000 * 2 * 2);
                let _ = call.memory().copy_in(buf.samples, &vec![0u8; len]);
            }
            self.released.push_back(buf.tag);
            released_any = true;
        }
        if released_any {
            call.kernel.signal(self.release_event);
        }
    }

    fn state(&mut self, call: &mut Call<'_>) -> Answer {
        self.advance(call);
        Out::new().u32(u32::from(!self.started)).reply()
    }
    fn start(&mut self, call: &mut Call<'_>) -> Answer {
        if self.started {
            return Err(AUDIO_OPERATION_FAILED.into());
        }
        self.started = true;
        let mut cursor = call.kernel.clock().ticks();
        for buf in &mut self.queued {
            let ticks = buf.frames.saturating_mul(COUNTER_HZ) / 48_000;
            cursor = cursor.saturating_add(ticks);
            buf.due = cursor;
        }
        self.next_due = cursor;
        done()
    }
    fn stop(&mut self, call: &mut Call<'_>) -> Answer {
        if self.started {
            self.started = false;
            let mut any = false;
            while let Some(buf) = self.queued.pop_front() {
                self.released.push_back(buf.tag);
                any = true;
            }
            if any {
                call.kernel.signal(self.release_event);
            }
        }
        done()
    }
    fn append(&mut self, call: &mut Call<'_>) -> Answer {
        self.advance(call);
        let tag = call.params().u64()?;
        let raw = call.read(0)?;
        if raw.len() < 0x28 {
            return Err(TOO_SMALL.into());
        }
        let u64_at = |at: usize| u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
        let samples = VAddr(u64_at(8));
        let size = u64_at(0x18);
        if self.queued.len() + self.released.len() >= MAX_AUDIO_BUFFERS {
            return Err(ResultCode::new(153, 8).into());
        }
        let frames = size / (u64::from(self.channels) * 2).max(2);
        let base = self.next_due.max(call.kernel.clock().ticks());
        let due = base.saturating_add(frames.saturating_mul(COUNTER_HZ) / 48_000);
        self.next_due = due;
        self.queued.push_back(QueuedAudioBuffer { tag, samples, size, frames, due });
        done()
    }
    fn register_event(&mut self, _: &mut Call<'_>) -> Answer {
        event(self.release_event)
    }
    fn released(&mut self, call: &mut Call<'_>) -> Answer {
        self.advance(call);
        let out_size = call.output_size(0);
        let cap = out_size / 8;
        let mut tags = Vec::new();
        while tags.len() < cap {
            let Some(tag) = self.released.pop_front() else { break };
            tags.push(tag);
        }
        let mut bytes = Vec::with_capacity(tags.len() * 8);
        for tag in &tags {
            bytes.extend_from_slice(&tag.to_le_bytes());
        }
        if !bytes.is_empty() {
            call.write(0, &bytes)?;
        } else if out_size >= 8 {
            call.write(0, &[0u8; 8])?;
        }
        Out::new().u32(tags.len() as u32).reply()
    }
    fn contains(&mut self, call: &mut Call<'_>) -> Answer {
        self.advance(call);
        let tag = call.params().u64()?;
        let present = self.queued.iter().any(|b| b.tag == tag) || self.released.contains(&tag);
        Out::new().bool(present).reply()
    }
    fn count(&mut self, call: &mut Call<'_>) -> Answer {
        self.advance(call);
        Out::new().u32((self.queued.len() + self.released.len()) as u32).reply()
    }
    fn set_gain(&mut self, call: &mut Call<'_>) -> Answer {
        self.gain = call.params().f32()?;
        done()
    }
    fn gain(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().f32(self.gain).reply()
    }
    fn flush(&mut self, call: &mut Call<'_>) -> Answer {
        let mut any = false;
        while let Some(buf) = self.queued.pop_front() {
            self.released.push_back(buf.tag);
            any = true;
        }
        if any {
            call.kernel.signal(self.release_event);
        }
        Out::new().bool(any).reply()
    }
}

impl Interface for AudioIn {
    const NAME: &'static str = "IAudioIn";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetAudioInState", 0, 4, Self::state),
        real(1, "Start", 0, 0, Self::start),
        real(2, "Stop", 0, 0, Self::stop),
        real(3, "AppendAudioInBuffer", 8, 0, Self::append),
        real(4, "RegisterBufferEvent", 0, 0, Self::register_event),
        real(5, "GetReleasedAudioInBuffers", 0, 4, Self::released),
        real(6, "ContainsAudioInBuffer", 8, 1, Self::contains),
        real(7, "AppendUacInBuffer", 8, 0, Self::append),
        real(8, "AppendAudioInBufferAuto", 8, 0, Self::append),
        real(9, "GetReleasedAudioInBuffersAuto", 0, 4, Self::released),
        real(10, "AppendUacInBufferAuto", 8, 0, Self::append),
        real(11, "GetAudioInBufferCount", 0, 4, Self::count),
        real(12, "SetDeviceGain", 4, 0, Self::set_gain),
        real(13, "GetDeviceGain", 0, 4, Self::gain),
        real(14, "FlushAudioInBuffers", 0, 1, Self::flush),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        kernel.close_event(self.release_event);
    }
}

/// `audren:u`.
pub struct RendererManager(pub(crate) Sound);

impl RendererManager {
    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let shape = Shape::read(&params.bytes(4)?)?;
        if params.i64()? < i64::from(WORK_MEMORY) {
            return Err(TOO_SMALL.into());
        }
        let [Object::Memory(memory), Object::Process] = *call.request.copied else {
            return Err(BAD_HANDLE.into());
        };
        call.kernel.keep_memory(memory);
        if self.0.speaker.is_none() {
            call.journal.once("sound: it is mixed, but not played".to_owned());
        }
        let rendered = call.kernel.create_event();
        let clock = call.kernel.clock().clone();
        let state = State::new(shape, call.kernel.memory().clone(), clock.ticks());
        let playing = Arc::new(Playing {
            state: Mutex::new(state),
            clock,
            rendered: call.kernel.signaller(rendered),
            number: self.0.speaker.as_ref().map_or(0, |speaker| {
                let mut newest = lock(&speaker.newest);
                *newest += 1;
                *newest
            }),
            speaker: self.0.speaker.clone(),
            volume: self.0.volume.clone(),
        });
        #[cfg(test)]
        {
            *lock(&self.0.last) = Arc::downgrade(&playing);
        }
        if self.0.alone {
            let playing = Arc::downgrade(&playing);
            let thread = std::thread::Builder::new().name("sound".to_owned());
            if thread.spawn(move || Playing::run(&playing)).is_err() {
                call.journal.say("sound: the host gave no thread, so nothing is played");
            }
        }
        call.session(Renderer { playing, rendered, memory, limit: 100, drop: 1. })
    }
    fn work_memory(&mut self, call: &mut Call<'_>) -> Answer {
        Shape::read(&call.params().bytes(4)?)?;
        Out::new().u64(WORK_MEMORY.into()).reply()
    }
    fn devices(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(AudioDevice { sound: self.0.clone(), events: Events::default() })
    }
}

impl Interface for RendererManager {
    const NAME: &'static str = "audren:u";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "OpenAudioRenderer", 0x48, 0, Self::open),
        real(1, "GetWorkBufferSize", 0x34, 8, Self::work_memory),
        real(2, "GetAudioDeviceService", 8, 0, Self::devices),
        named(3, "OpenAudioRendererForManualExecution"),
        real(4, "GetAudioDeviceServiceWithRevisionInfo", 0x10, 0, Self::devices),
    ];
}

/// `IAudioRenderer`.
pub struct Renderer {
    playing: Arc<Playing>,
    rendered: EventId,
    memory: MemoryId,
    limit: u32,
    drop: f32,
}

impl Renderer {
    fn shape(&self) -> Shape {
        lock(&self.playing.state).shape
    }
    fn rate(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.shape().mixer.rate).reply()
    }
    fn samples(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.shape().mixer.samples as u32).reply()
    }
    fn mixes(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.shape().mixer.buffers as u32).reply()
    }
    /// 0 while it runs.
    fn state(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32((!lock(&self.playing.state).active).into()).reply()
    }
    fn update(&mut self, call: &mut Call<'_>) -> Answer {
        let input = call.read(0)?;
        let answer = lock(&self.playing.state).update(&input)?;
        if answer.len() != call.output_size(0) {
            return Err(BAD_UPDATE.into());
        }
        call.write(0, &answer)?;
        call.kernel.clear(self.rendered);
        done()
    }
    fn start(&mut self, _: &mut Call<'_>) -> Answer {
        lock(&self.playing.state).active = true;
        done()
    }
    fn stop(&mut self, _: &mut Call<'_>) -> Answer {
        lock(&self.playing.state).active = false;
        done()
    }
    fn rendered(&mut self, _: &mut Call<'_>) -> Answer {
        if self.shape().manual { Err(NOT_SUPPORTED.into()) } else { event(self.rendered) }
    }
    fn set_limit(&mut self, call: &mut Call<'_>) -> Answer {
        self.limit = call.params().u32()?;
        done()
    }
    fn limit(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.limit).reply()
    }
    fn set_drop(&mut self, call: &mut Call<'_>) -> Answer {
        self.drop = call.params().f32()?;
        done()
    }
    fn drop(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().f32(self.drop).reply()
    }
}

impl Interface for Renderer {
    const NAME: &'static str = "IAudioRenderer";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetSampleRate", 0, 4, Self::rate),
        real(1, "GetSampleCount", 0, 4, Self::samples),
        real(2, "GetMixBufferCount", 0, 4, Self::mixes),
        real(3, "GetState", 0, 4, Self::state),
        fixed(4, "RequestUpdate", 0, 0, Self::update),
        real(5, "Start", 0, 0, Self::start),
        real(6, "Stop", 0, 0, Self::stop),
        real(7, "QuerySystemEvent", 0, 0, Self::rendered),
        real(8, "SetRenderingTimeLimit", 4, 0, Self::set_limit),
        real(9, "GetRenderingTimeLimit", 0, 4, Self::limit),
        fixed(10, "RequestUpdateAuto", 0, 0, Self::update),
        named(11, "ExecuteAudioRendererRendering"),
        real(12, "SetVoiceDropParameter", 4, 0, Self::set_drop),
        real(13, "GetVoiceDropParameter", 0, 4, Self::drop),
        named(14, "SetAsyncMemoryPoolControlEnabled"),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        lock(&self.playing.state).active = false;
        kernel.close_event(self.rendered);
        kernel.release_memory(self.memory);
    }
}

const fn name(text: &str) -> [u8; 0x100] {
    let (mut name, text) = ([0; 0x100], text.as_bytes());
    let mut n = 0;
    while n < text.len() {
        name[n] = text[n];
        n += 1;
    }
    name
}

/// The output that is in use, whose volume a game can set.
const TV: [u8; 0x100] = name("AudioTvOutput");
const JACK: [u8; 0x100] = name("AudioStereoJackOutput");
const SPEAKER: [u8; 0x100] = name("AudioBuiltInSpeakerOutput");
const USB: [u8; 0x100] = name("AudioUsbDeviceOutput");
const EXTERNAL: [u8; 0x100] = name("AudioExternalOutput");

/// `IAudioDevice`.
pub struct AudioDevice {
    sound: Sound,
    events: Events<bool>,
}

impl AudioDevice {
    fn names(&mut self, call: &mut Call<'_>) -> Answer {
        let count = call.write_items(0, &[JACK, SPEAKER, TV, USB])?;
        Out::new().u32(count as u32).reply()
    }
    fn outputs(&mut self, call: &mut Call<'_>) -> Answer {
        let count = call.write_items(0, &[SPEAKER, TV, EXTERNAL])?;
        Out::new().u32(count as u32).reply()
    }
    fn active(&mut self, call: &mut Call<'_>) -> Answer {
        if call.write_items(0, &[TV])? == 0 { Err(TOO_SMALL.into()) } else { done() }
    }
    fn is_tv(call: &Call<'_>) -> Result<bool, ResultCode> {
        let given = call.read(0)?;
        let given = given.first_chunk::<0x100>().ok_or(TOO_SMALL)?;
        let text = |name: &[u8; 0x100]| name.iter().position(|b| *b == 0).unwrap_or(0x100);
        Ok(given[..text(given)] == TV[..text(&TV)])
    }
    fn set_volume(&mut self, call: &mut Call<'_>) -> Answer {
        let volume = call.params().f32()?;
        if Self::is_tv(call)? {
            *lock(&self.sound.volume) = volume;
        }
        done()
    }
    fn volume(&mut self, call: &mut Call<'_>) -> Answer {
        let volume = if Self::is_tv(call)? { *lock(&self.sound.volume) } else { 1. };
        Out::new().f32(volume).reply()
    }
    fn channels(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(2).reply()
    }
    /// Of the devices that are there. It is signalled at the start, and nothing changes after that.
    fn changed(&mut self, call: &mut Call<'_>) -> Answer {
        let (made, new) = self.events.get(true, call.kernel);
        if new {
            call.kernel.signal(made);
        }
        event(made)
    }
    /// The same without a signal at the start.
    fn notification(&mut self, call: &mut Call<'_>) -> Answer {
        event(self.events.get(false, call.kernel).0)
    }
    fn no_notification(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn set_tuned(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn tuned(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
}

impl Interface for AudioDevice {
    const NAME: &'static str = "IAudioDevice";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "ListAudioDeviceName", 0, 4, Self::names),
        real(1, "SetAudioDeviceOutputVolume", 4, 0, Self::set_volume),
        real(2, "GetAudioDeviceOutputVolume", 0, 4, Self::volume),
        fixed(3, "GetActiveAudioDeviceName", 0, 0, Self::active),
        real(4, "QueryAudioDeviceSystemEvent", 0, 0, Self::changed),
        fixed(5, "GetActiveChannelCount", 0, 4, Self::channels),
        real(6, "ListAudioDeviceNameAuto", 0, 4, Self::names),
        real(7, "SetAudioDeviceOutputVolumeAuto", 4, 0, Self::set_volume),
        real(8, "GetAudioDeviceOutputVolumeAuto", 0, 4, Self::volume),
        fixed(10, "GetActiveAudioDeviceNameAuto", 0, 0, Self::active),
        real(11, "QueryAudioDeviceInputEvent", 0, 0, Self::changed),
        real(12, "QueryAudioDeviceOutputEvent", 0, 0, Self::changed),
        fixed(13, "GetActiveAudioOutputDeviceName", 0, 0, Self::active),
        real(14, "ListAudioOutputDeviceName", 0, 4, Self::outputs),
        real(15, "AcquireAudioInputDeviceNotification", 8, 0, Self::notification),
        real(16, "ReleaseAudioInputDeviceNotification", 8, 0, Self::no_notification),
        real(17, "AcquireAudioOutputDeviceNotification", 8, 0, Self::notification),
        real(18, "ReleaseAudioOutputDeviceNotification", 8, 0, Self::no_notification),
        fixed(19, "SetAudioDeviceOutputVolumeAutoTuneEnabled", 1, 0, Self::set_tuned),
        fixed(20, "IsAudioDeviceOutputVolumeAutoTuneEnabled", 0, 1, Self::tuned),
        named(21, "IsActiveOutputDeviceEstimatedLowLatency"),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.events.close(kernel);
    }
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::{In, Out as Write};
    use nx2_types::VAddr;

    use super::*;
    use crate::testing::{AT, FakeKernel, Probe, buffer, memory};

    /// One voice, one output and one effect.
    fn shape(digit: u8) -> Vec<u8> {
        let mut raw = [48000_u32, 240, 6, 0, 1, 1, 1, 0, 0, 0, 0, 0].map(u32::to_le_bytes).concat();
        raw.extend_from_slice(&[b'R', b'E', if digit > b'?' { b'v' } else { b'V' }, digit]);
        raw
    }

    fn put(raw: &mut [u8], at: usize, value: u32) {
        raw[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    /// A voice of 48000 samples in a second, with some data of so many samples each.
    fn voice(play: u8, new: bool, data: &[(u32, bool)], given: u32) -> Vec<u8> {
        let mut raw = vec![0; 0x188];
        raw[8..12].copy_from_slice(&[new.into(), 1, play, 2]);
        put(&mut raw, 0xc, 48000);
        put(&mut raw, 0x18, 1);
        put(&mut raw, 0x1c, 1_f32.to_bits());
        put(&mut raw, 0x54, given);
        for n in 0..4 {
            let at = 0x78 + n * 0x38;
            raw[at + 0x1a] = 1;
            if let Some((samples, looped)) = data.get(n) {
                put(&mut raw, at, 0x1000 * (n as u32 + 1));
                put(&mut raw, at + 8, samples * 2);
                put(&mut raw, at + 0x14, *samples);
                (raw[at + 0x18], raw[at + 0x1a]) = ((*looped).into(), 0);
                put(&mut raw, at + 0x1c, u32::MAX);
            }
        }
        raw
    }

    fn input(voice: &[u8], pool: &[u32], effect: [u8; 3], digit: u8) -> Vec<u8> {
        let mut pools = vec![0; 5 * 0x20];
        pool.iter().enumerate().for_each(|(n, value)| put(&mut pools, n * 4, *value));
        let mut effects = vec![0; 0xc0];
        effects[..3].copy_from_slice(&effect);
        // One channel.
        (effects[0x2c], effects[0x2e]) = (1, 1);
        let mut behavior = shape(digit)[0x30..].to_vec();
        behavior.resize(0x10, 0);
        // The final mix, with the effect in it.
        let mut mixes = vec![0; 0x950];
        [(4, 1), (0x28, 6), (0x2c, 1)].iter().for_each(|(at, n)| put(&mut mixes, *at, *n));
        let parts: [&[u8]; 7] =
            [&behavior, &pools, &[0; 0x70], voice, &effects, &mixes, &[0; 0x150]];
        let mut raw = vec![0; 0x40];
        let sizes = [0x10, 5 * 0x20, voice.len() as u32, 0x70, 0xc0, 0x950, 0x140, 0x10];
        sizes.iter().enumerate().for_each(|(n, size)| put(&mut raw, 4 + n * 4, *size));
        parts.iter().for_each(|part| raw.extend_from_slice(part));
        raw
    }

    struct Setup {
        kernel: FakeKernel,
        sound: Sound,
        renderer: Probe<Renderer>,
        memory: MemoryId,
    }

    const SIZE: usize = 0x40 + 5 * 0x10 + 0x10 + 0x90 + 0x20 + 0x10 + 0xb0 + 0x10;

    fn setup() -> Setup {
        setup_with(None)
    }

    fn setup_with(out: Option<Arc<dyn SoundOut>>) -> Setup {
        let mut kernel = FakeKernel::new();
        let sound = Sound::new(false, out);
        let mut client = Probe::new(AudioClient(sound.clone()));
        let mut manager: Probe<RendererManager> = client.opens(&mut kernel, 2, &[]);
        let size = manager.call(&mut kernel, 1, &shape(b'@')).data;
        assert_eq!(long(&size, 0), 0x1000);
        let memory = kernel.game_memory(0x1000);
        let request = [&shape(b'@')[..], &[0; 4], &size, &[0; 8]].concat();
        let copied = [Object::Memory(memory), Object::Process];
        let mut reply = manager.full(&mut kernel, 0, &request, &[], &copied);
        let renderer = Probe::over(reply.sessions.remove(0), manager.journal.clone());
        // Without its memory, with too little, and a version that is newer than what is known.
        manager.fails(&mut kernel, 0, &request, BAD_HANDLE);
        let small = [&shape(b'@')[..], &[0; 20]].concat();
        manager.fails(&mut kernel, 0, &small, TOO_SMALL);
        manager.fails(&mut kernel, 1, &shape(b'A'), BAD_REVISION);
        Setup { kernel, sound, renderer, memory }
    }

    impl Setup {
        fn update(&mut self, input: &[u8]) -> Vec<u8> {
            self.kernel.space.copy_in(VAddr(AT), input).expect("mapped");
            let buffers = [
                buffer(0, input.len() as u64, In, false),
                buffer(0x2000, SIZE as u64, Write, false),
                buffer(0x3000, 0, Write, false),
            ];
            self.renderer.gives_with(&mut self.kernel, 4, &[], &buffers, &[]);
            memory(&self.kernel, 0x2000, SIZE)
        }
        /// Samples played and data consumed.
        fn voice(&mut self, voice: &[u8]) -> (u64, u32) {
            let answer = self.update(&input(voice, &[], [0; 3], b'@'));
            (long(&answer, 0x90), word(&answer, 0x98))
        }
        /// Some frames pass.
        fn frames(&self, count: u64) {
            self.kernel.ticks_pass(count * COUNTER_HZ / 200);
            lock(&self.sound.last).upgrade().expect("it is open").go_on();
        }
    }

    #[test]
    fn a_voice_goes_through_its_data() {
        let mut s = setup();
        let event = s.renderer.event(&mut s.kernel, 7, &[]);
        let data = [(1000, false), (300, false)];
        assert_eq!(s.voice(&voice(0, true, &data, 2)), (0, 0));
        s.frames(9);
        assert!(!s.kernel.is_signalled(event), "it was not started");
        s.renderer.gives(&mut s.kernel, 3, &[], &[1, 0, 0, 0]);
        s.renderer.gives(&mut s.kernel, 5, &[], &[]);
        s.renderer.gives(&mut s.kernel, 3, &[], &[0; 4]);
        // Frames of 240 samples, of which there are only 1300. Between two frames there is no event.
        s.frames(0);
        assert!(!s.kernel.is_signalled(event));
        s.frames(3);
        assert!(s.kernel.is_signalled(event));
        let same = voice(0, false, &[], 2);
        assert_eq!(s.voice(&same), (720, 0));
        assert!(!s.kernel.is_signalled(event));
        s.frames(3);
        assert_eq!(s.voice(&same), (1300, 2));
        s.frames(5);
        assert_eq!(s.voice(&same), (1300, 2));
        // Data without an end, in the third place. A pause keeps its place, and a stop gives it back.
        let mut endless = voice(0, false, &[(0, false), (0, false), (100, true)], 1);
        endless[0x78 + 0x1a] = 1;
        endless[0x78 + 0x38 + 0x1a] = 1;
        s.voice(&endless);
        s.frames(10);
        assert_eq!(s.voice(&voice(2, false, &[], 1)), (1300 + 2400, 2));
        s.frames(10);
        assert_eq!(s.voice(&voice(1, false, &[], 1)), (3700, 2));
        s.frames(1);
        assert_eq!(s.voice(&voice(1, false, &[], 1)), (0, 3));
        // The game takes data back before it was played.
        let mut taken = voice(0, false, &[(1000, false); 4], 4);
        put(&mut taken, 0x58, 3);
        taken[0x171] = 1;
        s.voice(&taken);
        s.frames(1);
        assert_eq!(s.voice(&voice(0, false, &[], 3)).1, 4);
    }

    #[test]
    fn data_that_is_too_short_is_an_error() {
        let mut s = setup();
        s.renderer.gives(&mut s.kernel, 5, &[], &[]);
        let mut wrong = voice(0, true, &[(1000, false), (1000, false)], 2);
        put(&mut wrong, 0x78 + 0x38 + 8, 1999);
        let answer = s.update(&input(&wrong, &[], [0; 3], b'@'));
        let errors = &answer[SIZE - 0x10 - 0xb0..];
        assert_eq!((word(errors, 0), long(errors, 8)), (BAD_UPDATE.0, 0x2000));
        assert_eq!((word(errors, 0x10), word(errors, 0xa0)), (0, 1));
        // Only the first one is played.
        s.frames(20);
        assert_eq!(s.voice(&voice(0, false, &[], 2)), (1000, 1));
    }

    #[test]
    fn an_update_is_answered_part_by_part() {
        let mut s = setup();
        let unused = vec![0; 0x188];
        // A pool is attached, and an effect is new.
        let pool = |state| [0x1000, 0, 0x2000, 0, state];
        let answer = s.update(&input(&unused, &pool(4), [3, 1, 1], b'@'));
        assert_eq!(answer[..4], *b"REv@");
        let sizes = [0xb0, 0x50, 0x10, 0, 0x90, 0, 0x20, 0x10, 0, 0x10];
        assert_eq!(std::array::from_fn::<_, 10, _>(|n| word(&answer, 4 + n * 4)), sizes);
        assert_eq!((word(&answer, 0x3c) as usize, answer[0x40], answer[0xa0]), (SIZE, 5, 3));
        s.renderer.gives(&mut s.kernel, 5, &[], &[]);
        s.frames(10);
        // Another size than it was attached with, then the right one. The effect is off.
        let mut other = pool(2);
        other[2] = 0x1000;
        let answer = s.update(&input(&unused, &other, [3, 0, 0], b'@'));
        assert_eq!((answer[0x40], answer[0xa0], long(&answer, SIZE - 0x10)), (0, 3, 10));
        s.frames(1);
        let answer = s.update(&input(&unused, &pool(2), [3, 0, 0], b'@'));
        assert_eq!((answer[0x40], answer[0xa0]), (3, 4));

        let good = input(&unused, &[], [0; 3], b'@');
        let mut longer = good.clone();
        longer.extend_from_slice(&[0; 4]);
        let mut wrong = voice(0, true, &[], 0);
        wrong[0] = 1;
        let wrong = input(&wrong, &[], [0; 3], b'@');
        for bad in [
            &good[..0x20],
            &good[..good.len() - 1],
            &longer,
            &wrong,
            &input(&unused, &[], [0; 3], b'0'),
        ] {
            s.kernel.space.copy_in(VAddr(AT), bad).expect("mapped");
            let buffers =
                [buffer(0, bad.len() as u64, In, false), buffer(0x2000, SIZE as u64, Write, false)];
            let reply = s.renderer.full(&mut s.kernel, 4, &[], &buffers, &[]);
            assert_eq!(reply.result, BAD_UPDATE);
        }
    }

    #[test]
    fn the_rest_of_the_renderer() {
        let mut s = setup();
        let kernel = &mut s.kernel;
        for (command, value) in [(0, 48000), (1, 240), (2, 6), (9, 100)] {
            s.renderer.gives(kernel, command, &[], &u32::to_le_bytes(value));
        }
        for (set, get) in [(8, 9), (12, 13)] {
            s.renderer.gives(kernel, set, &[0, 0, 0x20, 0x41], &[]);
            s.renderer.gives(kernel, get, &[], &[0, 0, 0x20, 0x41]);
        }
        s.renderer.gives(kernel, 6, &[], &[]);
        assert!(kernel.kept.contains(&s.memory));
        s.renderer.session.close(kernel);
        assert!(!kernel.kept.contains(&s.memory));
        assert_eq!(kernel.events(), 0);
    }

    #[test]
    fn six_channels_become_two() {
        let sound = |channels, samples: &[i16]| Output {
            name: String::new(),
            channels,
            samples: samples.to_vec(),
        };
        let six = sound(6, &[1000, 2000, 100, 10, 200, 400, -30000, 0, -30000, 0, 0, 30000]);
        assert_eq!(stereo(&six, 1.), [1204, 2345, -32768, 3330]);
        assert_eq!(stereo(&six, 0.5), [602, 1172, -23940, 1665]);
        assert_eq!(stereo(&sound(2, &[1, -2, 3, 4]), 1.), [1, -2, 3, 4]);
        assert_eq!(stereo(&sound(1, &[5, 6]), 1.), [5, 5, 6, 6]);
    }

    #[derive(Default)]
    struct Device {
        queue: Mutex<Vec<i16>>,
        /// Pairs that it was given.
        given: Mutex<usize>,
    }

    /// Pairs besides a period without which forge-app's device does not start (`READY / 2` in its `audio.rs`).
    const TO_START: usize = 800;

    impl Device {
        fn plays(&self, pairs: usize) -> usize {
            let mut queue = lock(&self.queue);
            let count = queue.len().min(pairs * 2);
            queue.drain(..count).count() / 2
        }
    }

    impl SoundOut for Device {
        fn push(&self, samples: &[i16]) {
            *lock(&self.given) += samples.len() / 2;
            lock(&self.queue).extend_from_slice(samples);
        }
        fn queued(&self) -> usize {
            lock(&self.queue).len() / 2
        }
        fn period(&self) -> usize {
            512
        }
    }

    /// A device whose clock is a hundredth slower or faster than the console's always has enough, and never more and more.
    #[test]
    fn the_output_sets_the_pace() {
        for rate in [47_520, 48_480] {
            let device = Arc::new(Device::default());
            let s = setup_with(Some(device.clone()));
            let playing = lock(&s.sound.last).upgrade().expect("it is open");
            playing.go_on();
            assert_eq!(device.queued(), 0, "it was not started");
            lock(&playing.state).active = true;
            let (mut owed, mut played) = (0, 0);
            for millisecond in 0..20_000 {
                s.kernel.ticks_pass(COUNTER_HZ / 1000);
                playing.go_on();
                owed += rate;
                if millisecond > 100 && owed >= 512_000 {
                    owed -= 512_000;
                    assert_eq!(device.plays(512), 512, "after {millisecond} ms");
                    played += 512;
                }
                owed = owed.min(512_000);
                assert!(device.queued() < 512 + 5 * 240);
            }
            assert_eq!(*lock(&device.given), played + device.queued());
            assert!(played > 19 * rate / 1000 * 1000);
        }
    }

    /// A device that waits for its first sound gets as much as it waits for.
    #[test]
    fn a_device_gets_enough_to_start() {
        let device = Arc::new(Device::default());
        let s = setup_with(Some(device.clone()));
        let playing = lock(&s.sound.last).upgrade().expect("it is open");
        lock(&playing.state).active = true;
        (0..20).for_each(|_| s.frames(1));
        assert!(device.queued() >= 512 + TO_START, "{}", device.queued());
    }

    #[test]
    fn a_device_that_stands_still_does_not_stop_the_game() {
        let device = Arc::new(Device::default());
        let s = setup_with(Some(device.clone()));
        let playing = lock(&s.sound.last).upgrade().expect("it is open");
        lock(&playing.state).active = true;
        let pass = |count| {
            for _ in 0..count {
                s.frames(1);
            }
            lock(&playing.state).frames
        };
        let before = pass(100);
        assert!((70..=106).contains(&before), "{before}");
        assert_eq!(pass(200), before + 200);
        // It gets no more than it would keep. When it plays again, it gets sound again.
        assert!(device.queued() < 512 + 5 * 240);
        let given = *lock(&device.given);
        device.plays(512);
        pass(5);
        assert!(*lock(&device.given) > given);
        // A console that stands still ends it, too.
        let now = pass(20);
        device.plays(10_000);
        (0..100).for_each(|_| s.frames(0));
        assert!(lock(&playing.state).frames <= now + 6);
    }

    /// The renderer that was opened last has the output, and the other one goes on without it.
    #[test]
    fn one_renderer_has_the_output() {
        let device = Arc::new(Device::default());
        let s = setup_with(Some(device.clone()));
        let old = lock(&s.sound.last).upgrade().expect("it is open");
        lock(&old.state).active = true;
        *lock(&old.speaker.as_ref().expect("there is one").newest) += 1;
        s.kernel.ticks_pass(3 * FRAME);
        old.go_on();
        assert_eq!((lock(&old.state).frames, device.queued()), (3, 0));
    }

    /// With the console's clock that stands still, nothing is played. A renderer that is closed ends its thread.
    #[test]
    fn it_goes_on_alone() {
        let mut kernel = FakeKernel::new();
        let rendered = kernel.create_event();
        let mut state = State::new(
            Shape::read(&shape(b'@').try_into().expect("its size")).expect("good"),
            kernel.space.clone(),
            kernel.clock().ticks(),
        );
        state.active = true;
        let playing = Arc::new(Playing {
            state: Mutex::new(state),
            clock: kernel.clock().clone(),
            rendered: kernel.signaller(rendered),
            speaker: None,
            number: 0,
            volume: Arc::new(Mutex::new(1.)),
        });
        let weak = Arc::downgrade(&playing);
        let thread = std::thread::spawn(move || Playing::run(&weak));
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(lock(&playing.state).frames, 0);
        kernel.ticks_pass(3 * COUNTER_HZ / 200);
        while !kernel.is_signalled(rendered) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(lock(&playing.state).frames, 3);
        // A host that was asleep does not play it all.
        kernel.seconds_pass(60);
        while lock(&playing.state).frames == 3 {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(lock(&playing.state).frames, 23);
        drop(playing);
        thread.join().expect("it ends");
    }

    #[test]
    fn devices() {
        let kernel = &mut FakeKernel::new();
        let mut manager = Probe::new(RendererManager(Sound::new(false, None)));
        let _: Probe<AudioDevice> = manager.opens(kernel, 2, &[0; 8]);
        let mut device: Probe<AudioDevice> = manager.opens(kernel, 4, &[0; 16]);
        let names = [buffer(0, 0x300, Write, false)];
        for (command, last) in [(0, TV), (6, TV), (14, EXTERNAL)] {
            device.gives_with(kernel, command, &[], &names, &[3, 0, 0, 0]);
            assert_eq!(memory(kernel, 0x200, 0x100), last);
        }
        for command in [3, 10, 13] {
            device.gives_with(kernel, command, &[], &names, &[]);
            assert_eq!(memory(kernel, 0, 0x100), TV);
            device.fails(kernel, command, &[], TOO_SMALL);
        }
        let name = [buffer(0, 0x100, In, false)];
        let (half, one) = (0.5_f32.to_le_bytes(), 1_f32.to_le_bytes());
        for (set, get) in [(1, 2), (7, 8)] {
            kernel.space.copy_in(VAddr(AT), &TV).expect("mapped");
            device.gives_with(kernel, set, &half, &name, &[]);
            device.gives_with(kernel, get, &[], &name, &half);
            kernel.space.copy_in(VAddr(AT), &JACK).expect("mapped");
            device.gives_with(kernel, get, &[], &name, &one);
        }
        device.gives(kernel, 5, &[], &[2, 0, 0, 0]);
        for (command, signalled) in [(4, true), (11, true), (12, true), (15, false), (17, false)] {
            let event = device.event(kernel, command, &[0; 8]);
            assert_eq!(kernel.is_signalled(event), signalled);
        }
        for command in [16, 18, 19] {
            device.gives(kernel, command, &[0; 8], &[]);
        }
        device.gives(kernel, 20, &[], &[0; 4]);
        device.all_tried(kernel);
    }

    #[test]
    fn audio_out_and_in_release_buffers_on_clock() {
        let kernel = &mut FakeKernel::new();
        let sound = Sound::new(false, None);
        let mut client = Probe::new(AudioClient(sound));
        let mut out_mgr: Probe<AudioOutManager> = client.opens(kernel, 1, &[]);
        let mut in_mgr: Probe<AudioInManager> = client.opens(kernel, 0, &[]);

        // ListAudioOuts / ListAudioIns
        let list_buf = [buffer(0, 0x100, Write, false)];
        out_mgr.gives_with(kernel, 0, &[], &list_buf, &[1, 0, 0, 0]);
        assert_eq!(memory(kernel, 0, 10), *b"DeviceOut\0");
        in_mgr.gives_with(kernel, 0, &[], &list_buf, &[1, 0, 0, 0]);

        // OpenAudioOut (48 kHz stereo)
        kernel.space.copy_in(VAddr(AT), &DEVICE_OUT).expect("mapped");
        let open_bufs = [buffer(0, 0x100, In, false), buffer(0x200, 0x100, Write, false)];
        let params = Out::new().u32(48_000).u32(2).u64(1).into_bytes();
        let mut reply = out_mgr.full(kernel, 1, &params, &open_bufs, &[Object::Process]);
        assert_eq!(reply.result, ResultCode::SUCCESS);
        assert_eq!(reply.data, Out::new().u32(48_000).u32(2).u32(2).u32(1).into_bytes());
        let mut out = Probe::<AudioOut>::over(reply.sessions.remove(0), out_mgr.journal.clone());
        let ev = out.event(kernel, 4, &[]);
        out.gives(kernel, 0, &[], &[1, 0, 0, 0]);
        out.gives(kernel, 1, &[], &[]);
        out.gives(kernel, 0, &[], &[0, 0, 0, 0]);

        // Append a 240-frame (5 ms) stereo PCM16 buffer (960 bytes) and advance clock by 10 ms.
        let mut desc = vec![0u8; 0x28];
        desc[8..16].copy_from_slice(&(AT + 0x400).to_le_bytes());
        desc[0x18..0x20].copy_from_slice(&960u64.to_le_bytes());
        kernel.space.copy_in(VAddr(AT + 0x300), &desc).expect("mapped");
        let tag = 0x1234_5678_u64;
        out.gives_with(kernel, 3, &tag.to_le_bytes(), &[buffer(0x300, 0x28, In, false)], &[]);
        out.gives(kernel, 6, &tag.to_le_bytes(), &[1, 0, 0, 0]);
        out.gives(kernel, 9, &[], &[1, 0, 0, 0]);
        kernel.ticks_pass(COUNTER_HZ / 100);
        let rel = out.full(kernel, 5, &[], &[buffer(0x800, 16, Write, false)], &[]);
        assert_eq!(rel.result, ResultCode::SUCCESS);
        assert_eq!(rel.data, 1u32.to_le_bytes());
        assert_eq!(long(&memory(kernel, 0x800, 8), 0), tag);
        assert!(kernel.is_signalled(ev));
        out.gives(kernel, 10, &[], &240u64.to_le_bytes());
        out.gives(kernel, 2, &[], &[]);
        out.session.close(kernel);

        // OpenAudioIn and flush silent capture buffer.
        let mut reply = in_mgr.full(kernel, 1, &params, &open_bufs, &[Object::Process]);
        assert_eq!(reply.result, ResultCode::SUCCESS);
        let mut audin = Probe::<AudioIn>::over(reply.sessions.remove(0), in_mgr.journal.clone());
        let _in_ev = audin.event(kernel, 4, &[]);
        audin.gives(kernel, 1, &[], &[]);
        audin.gives_with(kernel, 3, &tag.to_le_bytes(), &[buffer(0x300, 0x28, In, false)], &[]);
        audin.gives(kernel, 14, &[], &[1, 0, 0, 0]);
        audin.session.close(kernel);
    }
}
