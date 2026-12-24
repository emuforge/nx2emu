//! Voices: what a game wants played, and how far each channel is with it.

use crate::filter::{Kept, Weights};
use crate::fixed::Fixed;
use crate::raw::{Guest, float, floats, half, halves, long, number, word};
use crate::resample::{Q15, Quality, resample};

/// The most mix buffers that a voice can go into.
pub(crate) const MOST_BUFFERS: usize = 24;
/// The most samples that are read for one voice in a frame, with those from the frame before.
const MOST_READ: usize = 0x3f00;
const NO_MIX: i32 = i32::MAX;
const NO_SPLITTER: i32 = -1;

/// Where the sound of a voice or a mix goes.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) enum Target {
    #[default]
    Nowhere,
    Mix(usize),
    Splitter(usize),
}

impl Target {
    pub fn read(mix: i32, splitter: i32) -> Self {
        match (mix, splitter) {
            (NO_MIX, NO_SPLITTER) => Self::Nowhere,
            (NO_MIX, splitter) => usize::try_from(splitter).map_or(Self::Nowhere, Self::Splitter),
            (mix, _) => usize::try_from(mix).map_or(Self::Nowhere, Self::Mix),
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) enum Format {
    #[default]
    Unknown,
    Pcm16,
    Float,
    Adpcm,
}

/// A piece of data that a voice plays.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Wave {
    pub address: u64,
    pub size: u64,
    pub range: [u32; 2],
    pub looped: bool,
    pub ends_stream: bool,
    /// How many times it is repeated: below 0 is without end.
    pub loops: i32,
    pub again: [u32; 2],
    /// Address and size of the decoder's state at its start, for ADPCM.
    pub context: [u64; 2],
}

impl Wave {
    fn read(raw: &[u8]) -> Self {
        Self {
            address: long(raw, 0),
            size: long(raw, 8),
            range: [word(raw, 0x10), word(raw, 0x14)],
            looped: raw[0x18] != 0,
            ends_stream: raw[0x19] != 0,
            loops: number(raw, 0x1c),
            again: [word(raw, 0x30), word(raw, 0x34)],
            context: [long(raw, 0x20), long(raw, 0x28)],
        }
    }

    /// Whether the data has the samples that it is said to have.
    fn fits(&self, format: Format) -> bool {
        // 14 samples of ADPCM lie in 7 bytes, with one before them.
        let packed = |n: u32| {
            let (whole, more) = (u64::from(n / 14), u64::from(n % 14));
            whole * 8 + if more == 0 { 0 } else { more / 2 + 1 + more % 2 }
        };
        self.range.iter().all(|&n| {
            let bytes = match format {
                Format::Pcm16 => u64::from(n) * 2,
                Format::Float => u64::from(n) * 4,
                Format::Adpcm => packed(n),
                Format::Unknown => 0,
            };
            i32::try_from(n).is_ok() && bytes <= self.size
        })
    }
}

/// How far one channel of a voice is. A game gives each channel one of these by its number.
#[derive(Clone, Default, Debug)]
pub(crate) struct Channel {
    pub played: u64,
    pub consumed: u32,
    /// Which data it plays, how far it is in it, and how many times it has played it.
    now: usize,
    offset: u32,
    loops: i32,
    /// The data that it still has to play.
    valid: [bool; 4],
    fraction: Q15,
    history: [i16; 8],
    adpcm: Adpcm,
    pub filters: [Kept; 2],
    /// The last sample that it added to each mix buffer.
    pub last: [i32; MOST_BUFFERS],
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
enum Play {
    Started,
    #[default]
    Stopped,
    Stopping,
    Paused,
}

/// What a voice does in a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Turn {
    Nothing,
    Plays,
    /// It played in the frame before, and its last samples have to fade.
    Ends,
}

/// What a game says of a voice.
#[derive(Clone, Default, Debug)]
pub(crate) struct Voice {
    pub used: bool,
    fresh: bool,
    play: Play,
    played: Play,
    pub order: [i32; 2],
    format: Format,
    rate: u32,
    pitch: f32,
    quality: Quality,
    pub volume: f32,
    pub volume_before: f32,
    pub filters: [Weights; 2],
    /// Whether each filter was on in the frame before.
    pub filtered: [bool; 2],
    waves_given: u32,
    first_wave: usize,
    flush: u32,
    waves: [Wave; 4],
    /// Which data came with an update and is not taken yet.
    new: [bool; 4],
    /// Address and size of the weights of ADPCM.
    weights: [u64; 2],
    pub target: Target,
    pub channels: Vec<usize>,
    counts_loops: bool,
    /// Its samples are taken as they are, without a change of the rate.
    plain: bool,
}

impl Voice {
    /// The size of what an update says of a voice.
    pub fn size(revision: u32) -> usize {
        if revision >= 15 { 0x188 } else { 0x170 }
    }

    /// Takes what an update says. The addresses of data that cannot be right go to `wrong`.
    /// False when the update cannot be taken at all.
    pub fn update(
        &mut self,
        raw: &[u8],
        revision: u32,
        states: &mut [Channel],
        wrong: &mut Vec<u64>,
    ) -> bool {
        let new_form = revision >= 15;
        // Both forms are alike, but for the filters: their numbers have twice the size in the new one.
        let more = if new_form { 0x18 } else { 0 };
        let waves = 0x60 + more;
        let count = word(raw, 0x18) as usize;
        let ids = raw[waves + 0xe0..].as_chunks::<4>().0.iter().take(count);
        let channels: Vec<_> = ids.map(|id| u32::from_le_bytes(*id) as usize).collect();
        // Nobody knows what the way of changing filters, which the newest version has, sounds like.
        let unknown = revision >= 16 && raw[0x177] != 0;
        if !(1..=6).contains(&count) || channels.iter().any(|id| *id >= states.len()) || unknown {
            return false;
        }
        self.channels = channels;
        if raw[8] != 0 {
            *self = Self { channels: std::mem::take(&mut self.channels), ..Self::default() };
            self.fresh = true;
            self.channels.iter().for_each(|id| states[*id] = Channel::default());
        }
        self.used = true;
        self.played = self.play;
        self.play = match raw[0xa] {
            0 => Play::Started,
            2 => Play::Paused,
            _ if self.play == Play::Stopped => Play::Stopped,
            _ => Play::Stopping,
        };
        self.format = match raw[0xb] {
            2 => Format::Pcm16,
            5 => Format::Float,
            6 => Format::Adpcm,
            _ => Format::Unknown,
        };
        self.rate = word(raw, 0xc);
        self.order = [number(raw, 0x10), number(raw, 0x14)];
        self.pitch = float(raw, 0x1c);
        self.volume = float(raw, 0x20);
        for (n, filter) in self.filters.iter_mut().enumerate() {
            *filter = if new_form {
                let at = 0x24 + n * 0x18;
                let numbers = Weights::Float(floats(raw, at + 4), floats(raw, at + 0x10));
                if raw[at] != 0 { numbers } else { Weights::Off }
            } else {
                let at = 0x24 + n * 0xc;
                let numbers = Weights::Whole(halves(raw, at + 2), halves(raw, at + 8));
                if raw[at] != 0 { numbers } else { Weights::Off }
            };
        }
        self.waves_given = word(raw, 0x3c + more);
        self.first_wave = usize::from(half(raw, 0x40 + more) as u16);
        self.weights = [long(raw, 0x48 + more), long(raw, 0x50 + more)];
        let splitter = if revision >= 2 { number(raw, 0x5c + more) } else { NO_SPLITTER };
        self.target = Target::read(number(raw, 0x58 + more), splitter);
        if revision >= 5 {
            self.flush += u32::from(raw[waves + 0xf9]);
            self.counts_loops = raw[waves + 0xfc] & 1 != 0;
            self.plain = raw[waves + 0xfc] & 2 != 0;
        }
        self.quality = Quality::read(raw[waves + 0xfe]);
        for (n, raw) in raw[waves..].as_chunks::<0x38>().0.iter().take(4).enumerate() {
            if raw[0x1a] != 0 {
                continue;
            }
            let wave = Wave::read(raw);
            if wave.fits(self.format) {
                (self.waves[n], self.new[n]) = (wave, true);
            } else {
                wrong.push(wave.address);
            }
        }
        true
    }

    /// Samples played and pieces of data that it is through with.
    pub fn status(&self, states: &[Channel]) -> [u8; 0x10] {
        let mut status = [0; 0x10];
        if let Some(state) = self.channels.first().and_then(|id| states.get(*id))
            && !self.fresh
        {
            status[..8].copy_from_slice(&state.played.to_le_bytes());
            status[8..12].copy_from_slice(&state.consumed.to_le_bytes());
        }
        status
    }

    /// Begins a frame. `restart` is called with the channels of a voice that was not played before.
    pub fn begin(&mut self, states: &mut [Channel], mut restart: impl FnMut(usize)) -> Turn {
        if !self.used || self.waves_given == 0 {
            return Turn::Nothing;
        }
        if std::mem::take(&mut self.fresh) {
            for id in &self.channels {
                states[*id] = Channel::default();
                restart(*id);
            }
            self.volume_before = self.volume;
        }
        for n in 0..std::mem::take(&mut self.flush).min(4) as usize {
            let place = (self.first_wave + n) % 4;
            self.new[place] = false;
            for id in &self.channels {
                let state = &mut states[*id];
                if state.now == place {
                    state.next();
                }
                state.valid[place] = false;
            }
        }
        let ended = if self.played == Play::Started { Turn::Ends } else { Turn::Nothing };
        match self.play {
            Play::Started => {
                let new = std::mem::take(&mut self.new);
                for id in &self.channels {
                    let valid = states[*id].valid.iter_mut().zip(new);
                    valid.for_each(|(valid, new)| *valid |= new);
                }
                let any = states[self.channels[0]].valid.contains(&true);
                if any { Turn::Plays } else { Turn::Nothing }
            }
            Play::Stopped | Play::Paused => ended,
            Play::Stopping => {
                self.new = [false; 4];
                for id in &self.channels {
                    let state = &mut states[*id];
                    for n in 0..4 {
                        if std::mem::take(&mut state.valid[n]) {
                            state.next();
                        }
                    }
                    (state.offset, state.played, state.fraction) = (0, 0, Q15::default());
                    (state.adpcm, state.history) = (Adpcm::default(), [0; 8]);
                }
                self.play = Play::Stopped;
                ended
            }
        }
    }

    /// The samples of one channel for a frame, before filters and volume.
    pub fn play(
        &self,
        state: &mut Channel,
        channel: usize,
        rate: u32,
        guest: Guest,
        out: &mut [i32],
    ) {
        out.fill(0);
        let ratio = Q15::from_f32(self.rate as f32 / rate as f32 * self.pitch);
        let wanted = Fixed::<15>(state.fraction.0 + out.len() as i64 * ratio.0);
        let before = self.quality.before();
        if ratio.0 <= 0 || wanted.floor() as u64 + before as u64 > MOST_READ as u64 {
            return;
        }
        let wanted = wanted.floor() as usize;
        let mut data = Vec::with_capacity(before + wanted + before);
        if !self.plain {
            data.extend_from_slice(&state.history[..before]);
        }
        let start = data.len();
        while data.len() < start + wanted {
            let now = state.now;
            if !state.valid[now] {
                break;
            }
            let wave = &self.waves[now];
            if state.offset == 0 && self.format == Format::Adpcm && wave.context[0] != 0 {
                state.adpcm = Adpcm::read(&guest.read(wave.context[0], 6));
            }
            // Without a range all of it repeats, which is a guess: the base plays it once, and then silence.
            let given = wave.again[1] != 0 && wave.again[0] <= wave.again[1];
            let again = wave.looped && state.loops > 0 && given;
            let [from, to] = if again { wave.again } else { wave.range };
            let left = start + wanted - data.len();
            let had = data.len();
            let size = to.saturating_sub(from);
            let count = size.saturating_sub(state.offset).min(left as u32);
            if count > 0 && wave.address != 0 && wave.size != 0 {
                let first = u64::from(from) + u64::from(state.offset);
                match self.format {
                    Format::Pcm16 => {
                        let samples = self.pick::<2>(wave, first, count, channel, guest);
                        data.extend(samples.into_iter().map(i16::from_le_bytes));
                    }
                    Format::Float => {
                        let samples = self.pick::<4>(wave, first, count, channel, guest);
                        data.extend(samples.into_iter().map(|raw| {
                            (f32::from_le_bytes(raw) * 32767.).clamp(-32768., 32767.) as i16
                        }));
                    }
                    Format::Adpcm => {
                        let weights = guest.read(self.weights[0], 32.min(self.weights[1] as usize));
                        let weights = halves::<16>(&weights, 0);
                        state.adpcm.decode(wave, first, count, &weights, guest, &mut data);
                    }
                    Format::Unknown => {}
                }
            }
            let decoded = (data.len() - had) as u32;
            state.played += u64::from(decoded);
            state.offset += decoded;
            if decoded > 0 && state.offset < size {
                continue;
            }
            state.offset = 0;
            if !wave.looped {
                state.end(wave);
                continue;
            }
            state.loops = state.loops.saturating_add(1);
            if wave.loops >= 0 && (state.loops > wave.loops || decoded == 0) {
                state.end(wave);
            }
            if decoded == 0 {
                break;
            }
            if self.counts_loops {
                state.played = 0;
            }
        }
        if self.plain {
            for (out, sample) in out.iter_mut().zip(&data) {
                *out = i32::from(*sample);
            }
            return;
        }
        // Silence where the data ended. The last samples are where the next frame begins.
        data.resize(start + wanted, 0);
        state.history[..before].copy_from_slice(&data[wanted..]);
        resample(out, &data, ratio, &mut state.fraction, self.quality);
    }

    /// The samples of one channel, of data that has all channels next to each other.
    fn pick<const N: usize>(
        &self,
        wave: &Wave,
        first: u64,
        count: u32,
        channel: usize,
        guest: Guest,
    ) -> Vec<[u8; N]> {
        let channels = self.channels.len();
        let at = wave.address.wrapping_add(first * (channels * N) as u64);
        let data = guest.read(at, count as usize * channels * N);
        data.as_chunks::<N>().0.iter().skip(channel).step_by(channels).copied().collect()
    }
}

impl Channel {
    fn next(&mut self) {
        self.now = (self.now + 1) % 4;
        self.consumed = self.consumed.wrapping_add(1);
    }

    /// It is through with its data.
    fn end(&mut self, wave: &Wave) {
        self.valid[self.now] = false;
        self.loops = 0;
        if wave.ends_stream {
            self.played = 0;
        }
        self.next();
    }
}

/// The decoder of ADPCM: the byte before the samples that it is in, and the last two samples.
#[derive(Clone, Copy, Default, Debug)]
struct Adpcm {
    header: u8,
    last: [i16; 2],
}

impl Adpcm {
    fn read(raw: &[u8]) -> Self {
        Self { header: raw[0], last: halves(raw, 2) }
    }

    /// Decodes `count` samples from the one with the number `first` on: 14 of them in 8 bytes, of which one says how.
    fn decode(
        &mut self,
        wave: &Wave,
        first: u64,
        count: u32,
        weights: &[i16; 16],
        guest: Guest,
        out: &mut Vec<i16>,
    ) {
        let last = first + u64::from(count);
        let start = first / 14 * 8;
        let end = last.div_ceil(14) * 8;
        let data = guest.read(wave.address.wrapping_add(start), (end - start) as usize);
        for n in first..last {
            let block = &data[((n / 14) * 8 - start) as usize..][..8];
            let place = (n % 14) as usize;
            if place == 0 {
                self.header = block[0];
            }
            let byte = block[1 + place / 2];
            let code = if place.is_multiple_of(2) { byte >> 4 } else { byte & 0xf };
            // Four bits with a sign.
            let code = i64::from((code << 4).cast_signed() >> 4);
            let row = usize::from(self.header >> 4 & 7) * 2;
            let [a, b] = [0, 1].map(|n| i64::from(weights[row + n]) * i64::from(self.last[n]));
            let sample = ((code << (self.header & 0xf) << 11) + 0x400 + a + b) >> 11;
            let sample = sample.clamp(-0x8000, 0x7fff) as i16;
            self.last = [sample, self.last[0]];
            out.push(sample);
        }
    }
}
