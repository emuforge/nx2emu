//! The mixer of the console's sound renderer: voices, mixes, splitters, effects and sinks.
//!
//! A game sends the state of all of them with an update, and [`Renderer::update`] takes its parts.
//! [`Renderer::frame`] then makes 5 ms of sound. Nothing here has a thread, a clock or a device: the
//! service says when a frame is due, and takes what comes out.
//!
//! Implements the Switch/Switch 2 `audio_core/renderer` DSP pipeline (see `ATTRIBUTION.md`).
#![forbid(unsafe_code)]

mod effects;
mod filter;
mod fixed;
mod lines;
mod mix;
mod raw;
mod resample;
mod sink;
mod tables;
#[cfg(test)]
mod tests;
mod voice;

use nx2_mem::AddressSpace;

use crate::effects::{Effect, Place};
use crate::fixed::Fixed;
use crate::lines::{Lines, Precision};
use crate::mix::{Mix, Mixes, Splitters};
use crate::raw::{Guest, floats, word};
pub use crate::sink::Output;
use crate::sink::Sink;
use crate::voice::{Channel, MOST_BUFFERS, Target, Turn, Voice};

/// What a game asks for when it opens a renderer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Samples in a second: 32,000 or 48,000.
    pub rate: u32,
    /// Samples in a frame of 5 ms: 160 or 240.
    pub samples: usize,
    /// Mix buffers of all mixes together.
    pub buffers: usize,
    /// Mixes besides the final one.
    pub sub_mixes: usize,
    /// Voices, and as many channels for them.
    pub voices: usize,
    /// Sinks.
    pub sinks: usize,
    /// Effects.
    pub effects: usize,
    /// Splitters.
    pub splitters: usize,
    /// The targets of all splitters together.
    pub destinations: usize,
    /// The version of the interface, as a number.
    pub revision: u32,
}

impl Shape {
    /// Reads the parameters of `OpenAudioRenderer`. The caller has read the version out of its last word.
    /// `None` when a number is far above what games use, or no frame can have that many samples.
    #[must_use]
    pub fn read(raw: &[u8; 0x34], revision: u32) -> Option<Self> {
        /// So that a wrong number does not take the host's memory.
        const MOST: usize = 0x1_0000;
        let count = |at, most: usize| Some(word(raw, at) as usize).filter(|n| *n <= most);
        Some(Self {
            rate: Some(word(raw, 0)).filter(|rate| [32_000, 48_000].contains(rate))?,
            samples: count(4, lines::MOST_SAMPLES).filter(|n| [160, 240].contains(n))?,
            buffers: count(8, MOST)?,
            // The order of mixes is found in a table with a place for each pair.
            sub_mixes: count(0xc, 0x400)?,
            voices: count(0x10, MOST)?,
            sinks: count(0x14, MOST)?,
            effects: count(0x18, MOST)?,
            splitters: count(0x24, MOST)?,
            destinations: count(0x28, MOST)?,
            revision,
        })
    }
}

/// The parts of an update that the mixer takes, as the game wrote them.
#[derive(Clone, Copy, Default, Debug)]
#[allow(missing_docs, reason = "each is named after its part")]
pub struct Update<'a> {
    pub channels: &'a [u8],
    pub voices: &'a [u8],
    pub effects: &'a [u8],
    pub splitters: &'a [u8],
    pub mixes: &'a [u8],
    pub sinks: &'a [u8],
}

/// What goes back to the game, part by part.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct Status {
    /// For each voice, in the order of the update: samples played, and pieces of data that it is through with.
    pub voices: Vec<u8>,
    /// For each effect: whether it is in use, and what it measured.
    pub effects: Vec<u8>,
    /// For each sink: how far the game can read its ring.
    pub sinks: Vec<u8>,
    /// Addresses of data that is shorter than the game said.
    pub wrong: Vec<u64>,
}

/// An update that does not fit the renderer. The console answers it with an error, too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadUpdate;

/// The volumes with which a channel goes into the buffers of a mix: now, and in the frame before.
#[derive(Clone, Copy, Default, Debug)]
struct Volumes {
    now: [f32; MOST_BUFFERS],
    before: [f32; MOST_BUFFERS],
}

/// A sound renderer.
#[derive(Debug)]
pub struct Renderer {
    shape: Shape,
    /// How many channels the host has.
    channels: usize,
    volumes: Vec<Volumes>,
    states: Vec<Channel>,
    voices: Vec<Voice>,
    effects: Vec<Effect>,
    splitters: Splitters,
    mixes: Mixes,
    sinks: Vec<Sink>,
    /// What is left of voices that stopped, for each buffer of the mixes.
    fading: Vec<i32>,
}

impl Renderer {
    /// A renderer in which nothing plays yet. `channels` is how many the host has: with 2, a game that
    /// allows it gets its six channels mixed down.
    #[must_use]
    pub fn new(shape: Shape, channels: usize) -> Self {
        Self {
            shape,
            channels,
            volumes: vec![Volumes::default(); shape.voices],
            states: vec![Channel::default(); shape.voices],
            voices: vec![Voice::default(); shape.voices],
            effects: std::iter::repeat_with(Effect::default).take(shape.effects).collect(),
            splitters: Splitters::new(shape.splitters, shape.destinations),
            mixes: Mixes::new(shape.sub_mixes + 1),
            sinks: std::iter::repeat_with(Sink::default).take(shape.sinks).collect(),
            fading: vec![0; shape.buffers],
        }
    }

    /// Takes an update. `active` is whether the renderer was started.
    ///
    /// # Errors
    ///
    /// When a part has the wrong size, or names something that the renderer does not have.
    pub fn update(&mut self, update: &Update, active: bool) -> Result<Status, BadUpdate> {
        const CHANNEL: usize = 0x70;
        let Shape { revision, voices, effects, sinks, .. } = self.shape;
        let voice_size = Voice::size(revision);
        if update.channels.len() != voices * CHANNEL
            || update.voices.len() != voices * voice_size
            || update.effects.len() != effects * Effect::SIZE
            || update.sinks.len() != sinks * Sink::SIZE
        {
            return Err(BadUpdate);
        }
        let mut status = Status::default();
        for (volumes, raw) in self.volumes.iter_mut().zip(update.channels.as_chunks::<CHANNEL>().0)
        {
            if raw[0x64] != 0 {
                volumes.now = floats(raw, 4);
            }
        }
        self.voices.iter_mut().for_each(|voice| voice.used = false);
        for raw in update.voices.chunks_exact(voice_size) {
            if raw[9] == 0 {
                status.voices.extend_from_slice(&[0; 0x10]);
                continue;
            }
            let voice = self.voices.get_mut(word(raw, 0) as usize).ok_or(BadUpdate)?;
            if !voice.update(raw, revision, &mut self.states, &mut status.wrong) {
                return Err(BadUpdate);
            }
            status.voices.extend_from_slice(&voice.status(&self.states));
        }
        let effect_status = if revision >= 9 { 0x90 } else { 0x10 };
        for (effect, raw) in
            self.effects.iter_mut().zip(update.effects.as_chunks::<{ Effect::SIZE }>().0)
        {
            effect.update(raw, revision);
            status.effects.extend(effect.status(active, effect_status));
        }
        if revision >= 2 {
            self.splitters.update(update.splitters, revision).ok_or(BadUpdate)?;
        }
        let places: Vec<_> = self.effects.iter().map(Effect::place).collect();
        self.mixes
            .update(update.mixes, revision, self.shape.buffers, &places, &self.splitters)
            .ok_or(BadUpdate)?;
        for (sink, raw) in self.sinks.iter_mut().zip(update.sinks.as_chunks::<{ Sink::SIZE }>().0) {
            let mut out = [0; 0x20];
            out[..4].copy_from_slice(&sink.update(raw).to_le_bytes());
            status.sinks.extend_from_slice(&out);
        }
        Ok(status)
    }

    /// Makes the next 5 ms: the sound for each device that the game plays on.
    pub fn frame(&mut self, memory: &AddressSpace) -> Vec<Output> {
        let guest = Guest(memory);
        let Shape { buffers, samples, revision, .. } = self.shape;
        let precision = if revision >= 7 { Precision::Q23 } else { Precision::Q15 };
        // The channels of a voice are made in buffers behind those of the mixes.
        let mut lines = Lines::new(buffers + 6, samples);
        lines.clear();
        self.play_voices(&mut lines, guest, precision);
        self.splitters.settle();

        let subs = self.mixes.order.iter().filter(|id| **id != 0);
        for id in subs.chain([&0]) {
            let mix = &self.mixes.all[*id];
            // The final mix is always done.
            if !mix.used && *id != 0 {
                continue;
            }
            // How fast sound fades depends on the rate, so that it takes the same time.
            let decay = if self.shape.rate == 48_000 { 0.962_188_7 } else { 0.943_695_07 };
            for at in mix.first..(mix.first + mix.count).min(self.fading.len()) {
                lines.fade(at, &mut self.fading[at], Fixed::<15>::from_f32(decay).0);
            }
            let mut place =
                Place { lines: &mut lines, first: mix.first, guest, precision, revision };
            mix.effects.iter().for_each(|id| self.effects[*id].run(&mut place));
            if *id == 0 {
                for at in mix.first..mix.first + mix.count {
                    lines.volume(at, [mix.volume; 2], precision);
                }
            } else {
                Self::send(mix, &self.mixes, &self.splitters, &mut lines, precision);
            }
        }

        let first = self.mixes.all[0].first;
        let channels = self.channels;
        let outputs =
            self.sinks.iter_mut().filter_map(|sink| sink.device(&mut lines, first, channels));
        let outputs = outputs.collect();
        self.sinks.iter_mut().for_each(|sink| sink.ring(&lines, first, guest));
        outputs
    }

    /// Mixes into the mixes that come after.
    fn send(
        mix: &Mix,
        mixes: &Mixes,
        splitters: &Splitters,
        lines: &mut Lines,
        precision: Precision,
    ) {
        let mut into = |from: usize, to: &Mix, volumes: &[f32]| {
            for (n, volume) in volumes[..to.count].iter().enumerate() {
                lines.mix(mix.first + from, to.first + n, mix.volume * volume, precision);
            }
        };
        match mix.target {
            Target::Nowhere => {}
            Target::Mix(to) => {
                if let Some(to) = mixes.all.get(to) {
                    mix.volumes.iter().enumerate().for_each(|(n, row)| into(n, to, row));
                }
            }
            Target::Splitter(at) => {
                for (n, id) in splitters.of(at).iter().enumerate() {
                    let destination = &splitters.destinations[*id];
                    if let Some(to) = destination.mix().and_then(|to| mixes.all.get(to)) {
                        into(n % mix.count.max(1), to, &destination.volumes);
                    }
                }
            }
        }
    }

    fn play_voices(&mut self, lines: &mut Lines, guest: Guest, precision: Precision) {
        let Shape { buffers, rate, .. } = self.shape;
        let mut order: Vec<_> = (0..self.voices.len()).filter(|n| self.voices[*n].used).collect();
        order.sort_by_key(|n| std::cmp::Reverse(self.voices[*n].order));
        for n in order {
            let voice = &mut self.voices[n];
            let turn = voice.begin(&mut self.states, |id| {
                self.volumes[id].before = self.volumes[id].now;
            });
            match turn {
                Turn::Nothing => continue,
                Turn::Ends => {
                    voice.volume_before = 0.;
                    let targets: Vec<_> = match voice.target {
                        Target::Nowhere => Vec::new(),
                        Target::Mix(to) => vec![to],
                        Target::Splitter(at) => {
                            let ids = self.splitters.of(at).iter();
                            ids.filter_map(|id| self.splitters.destinations[*id].mix()).collect()
                        }
                    };
                    for id in &voice.channels {
                        for to in targets.iter().filter_map(|to| self.mixes.all.get(*to)) {
                            let left = &mut self.states[*id].last;
                            let fading = self.fading.iter_mut().skip(to.first).take(to.count);
                            for (fading, left) in fading.zip(left) {
                                *fading = fading.wrapping_add(std::mem::take(left));
                            }
                        }
                    }
                    continue;
                }
                Turn::Plays => {}
            }
            let count = voice.channels.len();
            let (mut volume_before, mut filtered) = (voice.volume_before, voice.filtered);
            for (channel, id) in voice.channels.iter().enumerate() {
                let at = buffers + channel;
                let state = &mut self.states[*id];
                let Some(line) = lines.get_mut(at) else { continue };
                voice.play(state, channel, rate, guest, line);
                if voice.target == Target::Nowhere {
                    continue;
                }
                for (n, weights) in voice.filters.iter().enumerate() {
                    if !filtered[n] {
                        state.filters[n] = filter::Kept::default();
                    }
                    filter::filter(line, *weights, &mut state.filters[n], self.shape.revision < 7);
                }
                lines.volume(at, [volume_before, voice.volume], precision);
                // As in the base, only the first channel sees the frame before.
                volume_before = voice.volume;
                filtered = voice.filters.map(|filter| filter != filter::Weights::Off);
                match voice.target {
                    Target::Nowhere => {}
                    Target::Mix(to) => {
                        let volumes = &mut self.volumes[*id];
                        if let Some(to) = self.mixes.all.get(to) {
                            let both = [&volumes.before, &volumes.now];
                            into_mix(lines, at, to, both, &mut state.last, precision);
                        }
                        volumes.before = volumes.now;
                    }
                    Target::Splitter(splitter) => {
                        let Some(splitter) = self.splitters.all.get(splitter) else { continue };
                        for id in splitter.destinations.iter().skip(channel).step_by(count) {
                            let destination = &mut self.splitters.destinations[*id];
                            let to = destination.mix().and_then(|to| self.mixes.all.get(to));
                            if let Some(to) = to {
                                let both = [&destination.before, &destination.volumes];
                                into_mix(lines, at, to, both, &mut state.last, precision);
                                destination.mixed = true;
                            }
                        }
                    }
                }
            }
            if voice.target != Target::Nowhere {
                (voice.volume_before, voice.filtered) = (volume_before, filtered);
            }
        }
    }
}

/// Mixes a channel of a voice into a mix, and keeps the last sample for the case that the voice stops.
fn into_mix(
    lines: &mut Lines,
    from: usize,
    to: &Mix,
    [before, now]: [&[f32; MOST_BUFFERS]; 2],
    last: &mut [i32; MOST_BUFFERS],
    precision: Precision,
) {
    for n in 0..to.count {
        let volumes = [before[n], now[n]];
        if volumes != [0.; 2] {
            last[n] = lines.mix_ramp([from, to.first + n], volumes, precision);
        } else if to.count > 8 {
            last[n] = 0;
        }
    }
}
