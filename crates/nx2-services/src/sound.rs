//! `aud:u` and `audren:u`: the sound renderer as a game sees it, and the devices.
//!
//! Voices go through their data in time and games are told so, but nothing is mixed: there is no sound yet.

use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use nx2_kernel::ipc::{EventId, KernelCalls, MemoryId, Object, Signal};
use nx2_types::{COUNTER_HZ, Clock, ResultCode};

use crate::framework::{
    Answer, Call, Command, Events, Interface, Out, done, event, fixed, guess, named, real,
};
use crate::saves::lock;

const TOO_SMALL: ResultCode = ResultCode::new(153, 4);
const BAD_UPDATE: ResultCode = ResultCode::new(153, 41);
const NOT_SUPPORTED: ResultCode = ResultCode::new(153, 513);
const BAD_HANDLE: ResultCode = ResultCode::new(153, 1536);
const BAD_REVISION: ResultCode = ResultCode::new(153, 1537);
/// The renderer and the decoder keep their data themselves, so this is the least that a game can hand over.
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
    rate: u32,
    samples: u32,
    mixes: u32,
    voices: usize,
    sinks: usize,
    effects: usize,
    manual: bool,
    revision: u32,
}

impl Shape {
    const SIZE: usize = 0x34;

    fn read(raw: &[u8; Self::SIZE]) -> Result<Self, ResultCode> {
        /// Far more than games use, so that a wrong number does not take the host's memory.
        const MOST: usize = 0x1_0000;
        let count = |at| Some(word(raw, at) as usize).filter(|n| *n <= MOST);
        let [Some(voices), Some(sinks), Some(effects)] = [0x10, 0x14, 0x18].map(count) else {
            return Err(BAD_UPDATE);
        };
        Ok(Self {
            rate: word(raw, 0),
            samples: word(raw, 4),
            mixes: word(raw, 8),
            voices,
            sinks,
            effects,
            manual: raw[0x23] == 1,
            revision: revision(word(raw, 0x30))?,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Wave {
    start: u32,
    end: u32,
    looped: bool,
    ends_stream: bool,
    loops: i32,
    again: [u32; 2],
    /// It came with an update, and the voice has not taken it yet.
    new: bool,
    /// The voice has it, and is not through with it.
    valid: bool,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Play {
    Started,
    #[default]
    Stopped,
    Stopping,
    Paused,
}

#[derive(Clone, Default)]
struct Voice {
    used: bool,
    /// It has not been played since the game made it.
    fresh: bool,
    play: Play,
    rate: u32,
    pitch: f32,
    waves: [Wave; 4],
    waves_given: u32,
    /// From which data on, and of how much, the game takes back.
    flush: (usize, u8),
    /// The count of samples starts again with each loop.
    counts_loops: bool,
    now: usize,
    offset: u32,
    fraction: f64,
    loops: i32,
    played: u64,
    consumed: u32,
}

impl Voice {
    /// Whether data has the samples that it is said to have, as the format needs so many bytes for them.
    fn fits(format: u8, from: u32, to: u32, size: u64) -> bool {
        // 14 samples of ADPCM lie in 7 bytes, with one before them.
        let packed = |n: u32| {
            let (whole, more) = (u64::from(n / 14), u64::from(n % 14));
            whole * 8 + if more == 0 { 0 } else { more / 2 + 1 + more % 2 }
        };
        let bytes = |n: u32| match format {
            2 => u64::from(n) * 2,
            5 => u64::from(n) * 4,
            6 => packed(n),
            _ => 0,
        };
        let numbers = from <= i32::MAX as u32 && to <= i32::MAX as u32;
        numbers && bytes(from) <= size && bytes(to) <= size
    }

    /// Takes what an update says. The addresses of data that cannot be right go to `wrong`. Up to the place of the first data both forms are alike, but for longer filters.
    fn update(&mut self, raw: &[u8], wrong: &mut Vec<u64>) {
        const LONG: usize = 0x188;
        let more = if raw.len() == LONG { 0x18 } else { 0 };
        let data = 0x60 + more;
        self.used = true;
        if raw[8] != 0 {
            *self = Self { used: true, fresh: true, ..Self::default() };
        }
        self.play = match raw[0xa] {
            0 => Play::Started,
            2 => Play::Paused,
            _ if self.play == Play::Stopped => Play::Stopped,
            _ => Play::Stopping,
        };
        self.rate = word(raw, 0xc);
        self.pitch = f32::from_bits(word(raw, 0x1c));
        self.waves_given = word(raw, 0x3c + more);
        let first = word(raw, 0x40 + more) as u16;
        self.flush = (usize::from(first), raw[data + 0xf9]);
        self.counts_loops = raw[data + 0xfc] & 1 != 0;
        let format = raw[0xb];
        for (wave, raw) in self.waves.iter_mut().zip(raw[data..].as_chunks::<0x38>().0) {
            if raw[0x1a] == 0 {
                let (start, end) = (word(raw, 0x10), word(raw, 0x14));
                if !Self::fits(format, start, end, long(raw, 8)) {
                    wrong.push(long(raw, 0));
                    continue;
                }
                *wave = Wave {
                    start,
                    end,
                    looped: raw[0x18] != 0,
                    ends_stream: raw[0x19] != 0,
                    loops: word(raw, 0x1c) as i32,
                    again: [word(raw, 0x30), word(raw, 0x34)],
                    new: true,
                    valid: wave.valid,
                };
            }
        }
    }

    /// 5 milliseconds.
    fn play(&mut self) {
        if !self.used || self.waves_given == 0 {
            return;
        }
        self.fresh = false;
        let (first, count) = self.flush;
        self.flush.1 = 0;
        for n in 0..usize::from(count.min(4)) {
            let place = (first + n) % 4;
            if self.now == place {
                self.now = (place + 1) % 4;
                self.consumed = self.consumed.wrapping_add(1);
            }
            (self.waves[place].new, self.waves[place].valid) = (false, false);
        }
        match self.play {
            Play::Stopped | Play::Paused => {}
            Play::Stopping => {
                for wave in &mut self.waves {
                    if wave.valid {
                        self.now = (self.now + 1) % 4;
                        self.consumed = self.consumed.wrapping_add(1);
                    }
                    (wave.new, wave.valid) = (false, false);
                }
                (self.offset, self.fraction, self.played) = (0, 0., 0);
                self.play = Play::Stopped;
            }
            Play::Started => {
                for wave in &mut self.waves {
                    wave.valid |= wave.new;
                    wave.new = false;
                }
                self.go_on();
            }
        }
    }

    fn go_on(&mut self) {
        /// The most samples that the console reads for one voice at a time.
        const MOST: f64 = 0x3f00 as f64;
        let wanted = self.fraction + f64::from(self.rate) * f64::from(self.pitch) / 200.;
        let wanted = wanted.clamp(0., MOST);
        let mut left = wanted as u32;
        self.fraction = wanted.fract();
        while left > 0 && self.waves[self.now].valid {
            let wave = self.waves[self.now];
            let [mut start, mut end] = [wave.start, wave.end];
            if self.loops > 0 && wave.again[0] != 0 && wave.again[1] != 0 {
                [start, end] = wave.again;
            }
            let size = end.saturating_sub(start);
            let taken = size.saturating_sub(self.offset).min(left);
            left -= taken;
            self.offset += taken;
            self.played += u64::from(taken);
            if self.offset < size {
                break;
            }
            self.offset = 0;
            if wave.looped {
                self.loops = self.loops.saturating_add(1);
                if wave.loops >= 0 && (self.loops > wave.loops || taken == 0) {
                    self.end(wave);
                }
                if taken == 0 {
                    break;
                }
                if self.counts_loops {
                    self.played = 0;
                }
            } else {
                self.end(wave);
            }
        }
    }

    /// It is through with its data.
    fn end(&mut self, wave: Wave) {
        self.waves[self.now].valid = false;
        self.loops = 0;
        if wave.ends_stream {
            self.played = 0;
        }
        self.now = (self.now + 1) % 4;
        self.consumed = self.consumed.wrapping_add(1);
    }

    fn status(&self) -> [u8; 0x10] {
        let mut status = [0; 0x10];
        if self.used && !self.fresh {
            status[..8].copy_from_slice(&self.played.to_le_bytes());
            status[8..12].copy_from_slice(&self.consumed.to_le_bytes());
        }
        status
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Usage {
    #[default]
    Nothing,
    New,
    On,
    Off,
}

#[derive(Clone, Copy, Default)]
struct Effect {
    kind: u8,
    enabled: bool,
    usage: Usage,
}

struct State {
    shape: Shape,
    active: bool,
    /// Frames that were played.
    frames: u64,
    /// Ticks of the console's clock up to which it has played.
    until: u64,
    voices: Vec<Voice>,
    effects: Vec<Effect>,
    /// Address and size of the memory that a game has attached.
    pools: Vec<(u64, u64)>,
}

impl State {
    fn new(shape: Shape) -> Self {
        Self {
            shape,
            active: false,
            frames: 0,
            until: 0,
            voices: vec![Voice::default(); shape.voices],
            effects: vec![Effect::default(); shape.effects],
            pools: vec![(0, 0); shape.effects + shape.voices * 4],
        }
    }

    /// Plays up to a time in ticks, and says whether that was a frame or more.
    fn play_until(&mut self, now: u64) -> bool {
        const FRAME: u64 = COUNTER_HZ / 200;
        /// What a host that was late by more than this has missed is not played.
        const MOST: u64 = 20;
        let due = now.saturating_sub(self.until) / FRAME;
        self.until = if due > MOST { now } else { self.until + due * FRAME };
        if due == 0 || !self.active {
            return false;
        }
        for _ in 0..due.min(MOST) {
            self.frames += 1;
            self.voices.iter_mut().for_each(Voice::play);
        }
        for effect in self.effects.iter_mut().filter(|effect| effect.kind != 0) {
            effect.usage = if effect.enabled { Usage::On } else { Usage::Off };
        }
        true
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
        for part in [sizes[8], sizes[5], sizes[6], sizes[7]] {
            take(part)?;
        }
        let Shape { voices: voice_count, revision: number, .. } = self.shape;
        let voice_size = if number >= 15 { 0x188 } else { 0x170 };
        if !rest.is_empty()
            || behavior.len() != 0x10
            || revision(word(behavior, 0)) != Ok(number)
            || pools.len() != self.pools.len() * 0x20
            || channels.len() != voice_count * 0x70
            || voices.len() != voice_count * voice_size
            || effects.len() != self.effects.len() * 0xc0
        {
            return Err(BAD_UPDATE);
        }

        let mut parts = [const { Vec::new() }; 7];
        for (pool, raw) in self.pools.iter_mut().zip(pools.as_chunks::<0x20>().0) {
            let mut status = [0; 0x10];
            status[0] = Self::pool(pool, raw);
            parts[0].extend_from_slice(&status);
        }
        let mut wrong = Vec::new();
        self.voices.iter_mut().for_each(|voice| voice.used = false);
        for raw in voices.chunks_exact(voice_size) {
            // Its number says which voice it is. The states are in the order of the update.
            let voice = self.voices.get_mut(word(raw, 0) as usize);
            let status = match voice {
                _ if raw[9] == 0 => [0; 0x10],
                Some(voice) => {
                    voice.update(raw, &mut wrong);
                    voice.status()
                }
                None => return Err(BAD_UPDATE),
            };
            parts[1].extend_from_slice(&status);
        }
        let status_size = if number >= 9 { 0x90 } else { 0x10 };
        for (effect, raw) in self.effects.iter_mut().zip(effects.as_chunks::<0xc0>().0) {
            if effect.kind != raw[0] {
                *effect = Effect { kind: raw[0], ..Effect::default() };
            }
            effect.enabled = raw[2] != 0;
            if effect.kind != 0 && raw[1] != 0 {
                effect.usage = Usage::New;
            }
            let used = match effect.usage {
                Usage::New => true,
                Usage::Off => false,
                Usage::On | Usage::Nothing => self.active,
            };
            let mut status = vec![0; status_size];
            status[0] = if used { 3 } else { 4 };
            parts[2].extend_from_slice(&status);
        }
        parts[3] = vec![0; self.shape.sinks * 0x20];
        // No times are measured.
        parts[4] = vec![0; 0x10];
        parts[5] = Self::errors(&wrong);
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
}

impl Playing {
    fn go_on(&self) {
        let played = lock(&self.state).play_until(self.clock.ticks());
        if played {
            self.rendered.signal();
        }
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
}

impl Sound {
    pub(crate) fn new(alone: bool) -> Self {
        Self {
            alone,
            #[cfg(test)]
            last: Arc::new(Mutex::new(Weak::new())),
            volume: Arc::new(Mutex::new(1.)),
        }
    }
}

/// `aud:u`: the managers of the older services.
pub struct AudioClient(pub(crate) Sound);

impl AudioClient {
    fn renderers(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(RendererManager(self.0.clone()))
    }
}

impl Interface for AudioClient {
    const NAME: &'static str = "aud:u";
    const CMIF: &'static [Command<Self>] = &[
        named(0, "GetAudioInManager"),
        named(1, "GetAudioOutManager (guessed)"),
        guess(2, "GetAudioRendererManager (guessed)", 0, 0, Self::renderers),
    ];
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
        call.journal.once("sound: voices are timed, but nothing is mixed yet".to_owned());
        let rendered = call.kernel.create_event();
        let clock = call.kernel.clock().clone();
        let mut state = State::new(shape);
        state.until = clock.ticks();
        let rendered_signal = call.kernel.signaller(rendered);
        let playing =
            Arc::new(Playing { state: Mutex::new(state), clock, rendered: rendered_signal });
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
        Out::new().u32(self.shape().rate).reply()
    }
    fn samples(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.shape().samples).reply()
    }
    fn mixes(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.shape().mixes).reply()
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

/// `hwopus`: only how much memory a decoder needs.
pub struct OpusDecoders;

impl OpusDecoders {
    fn work_memory(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (rate, channels) = (params.u32()?, params.u32()?);
        if !matches!(channels, 1 | 2) {
            return Err(ResultCode::new(111, 1002).into());
        }
        if !matches!(rate, 8000 | 12000 | 16000 | 24000 | 48000) {
            return Err(ResultCode::new(111, 1001).into());
        }
        Out::new().u32(WORK_MEMORY).reply()
    }
}

impl Interface for OpusDecoders {
    const NAME: &'static str = "hwopus";
    const CMIF: &'static [Command<Self>] = &[
        named(0, "OpenHardwareOpusDecoder"),
        real(1, "GetWorkBufferSize", 8, 4, Self::work_memory),
        named(2, "OpenOpusDecoderForMultiStream"),
        named(3, "GetWorkBufferSizeForMultiStream"),
        named(4, "OpenHardwareOpusDecoderEx"),
        real(5, "GetWorkBufferSizeEx", 0x10, 4, Self::work_memory),
        named(6, "OpenHardwareOpusDecoderForMultiStreamEx"),
        named(7, "GetWorkBufferSizeForMultiStreamEx"),
        real(8, "GetWorkBufferSizeExEx", 0x10, 4, Self::work_memory),
        named(9, "GetWorkBufferSizeForMultiStreamExEx"),
        named(100, "GetClientSession"),
    ];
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
        let mut behavior = shape(digit)[0x30..].to_vec();
        behavior.resize(0x10, 0);
        let parts: [&[u8]; 7] =
            [&behavior, &pools, &[0; 0x70], voice, &effects, &[0; 0x20], &[0; 0x150]];
        let mut raw = vec![0; 0x40];
        let sizes = [0x10, 5 * 0x20, voice.len() as u32, 0x70, 0xc0, 0x20, 0x140, 0x10];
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
        let mut kernel = FakeKernel::new();
        let sound = Sound::new(false);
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
        let fits = |format, samples, size| Voice::fits(format, 0, samples, size);
        for (format, samples, size) in
            [(2, 100, 200), (5, 100, 400), (6, 28, 16), (6, 29, 18), (6, 30, 18)]
        {
            assert_eq!([size, size - 1].map(|size| fits(format, samples, size)), [true, false]);
        }
        assert!(!fits(2, u32::MAX, u64::MAX));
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

    /// With the console's clock that stands still, nothing is played. A renderer that is closed ends its thread.
    #[test]
    fn it_goes_on_alone() {
        let mut kernel = FakeKernel::new();
        let rendered = kernel.create_event();
        let mut state =
            State::new(Shape::read(&shape(b'@').try_into().expect("its size")).expect("good"));
        (state.active, state.until) = (true, kernel.clock().ticks());
        let playing = Arc::new(Playing {
            state: Mutex::new(state),
            clock: kernel.clock().clone(),
            rendered: kernel.signaller(rendered),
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
        let mut manager = Probe::new(RendererManager(Sound::new(false)));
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

        let mut opus = Probe::new(OpusDecoders);
        let ask = |rate: u32, channels: u32| {
            [rate.to_le_bytes(), channels.to_le_bytes(), [0; 4], [0; 4]].concat()
        };
        for command in [1, 5, 8] {
            opus.gives(kernel, command, &ask(48000, 2), &WORK_MEMORY.to_le_bytes());
        }
        opus.fails(kernel, 8, &ask(48000, 3), ResultCode::new(111, 1002));
        opus.fails(kernel, 8, &ask(44100, 2), ResultCode::new(111, 1001));
        opus.all_tried(kernel);
    }
}
