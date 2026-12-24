//! `hwopus`: the console's Opus decoder. libopus decodes, on the thread of the caller's request.

use nx2_types::ResultCode;
use opus::{Channels, Decoder, ErrorCode, MSDecoder};

use crate::framework::{Answer, Call, Command, Interface, Out, Params, done, fixed, named, real};

const fn error(description: u32) -> ResultCode {
    ResultCode::new(111, description)
}
const TOO_SMALL: ResultCode = error(3);
const TOO_SHORT: ResultCode = error(8);
const BAD_RATE: ResultCode = error(1001);
const BAD_CHANNELS: ResultCode = error(1002);

/// A decoder keeps its data itself, so this is the least that a game can hand over.
const WORK_MEMORY: u32 = 0x1000;

fn failed(error: opus::Error) -> ResultCode {
    self::error(match error.code() {
        ErrorCode::BadArg => 2,
        ErrorCode::BufferTooSmall => 3,
        ErrorCode::Unimplemented => 5,
        ErrorCode::InvalidState => 6,
        ErrorCode::AllocFail => 7,
        ErrorCode::InvalidPacket => 17,
        ErrorCode::InternalError | ErrorCode::Unknown => 4,
    })
}

/// What a game asks for. The Switch 1's first form of the parameters has no flag for large frames, and any size of frame is
/// decoded, so nothing is done with the flag.
struct Shape {
    rate: u32,
    channels: u32,
}

impl Shape {
    fn read(params: &mut Params<'_>) -> Result<Self, ResultCode> {
        Ok(Self { rate: params.u32()?, channels: params.u32()? })
    }

    fn check(&self, most: u32) -> Result<(), ResultCode> {
        if !(1..=most).contains(&self.channels) {
            return Err(BAD_CHANNELS);
        }
        if !matches!(self.rate, 8000 | 12000 | 16000 | 24000 | 48000) {
            return Err(BAD_RATE);
        }
        Ok(())
    }
}

/// Several streams in one, from `OpusMultiStreamParameters`.
struct Streams {
    shape: Shape,
    all: u8,
    stereo: u8,
    mapping: Vec<u8>,
}

impl Streams {
    /// `mapping` is where the list of channels starts.
    fn read(call: &Call<'_>, mapping: usize) -> Result<Self, ResultCode> {
        let data = call.read(0)?;
        let word = |at: usize| {
            let word = data.get(at..at + 4).and_then(|word| word.try_into().ok());
            word.map(u32::from_le_bytes).ok_or(TOO_SHORT)
        };
        let shape = Shape { rate: word(0)?, channels: word(4)? };
        shape.check(255)?;
        let [all, stereo] = [word(8)?, word(12)?];
        if all == 0 || stereo > all || all.saturating_add(stereo) > shape.channels {
            return Err(BAD_RATE);
        }
        let mapping = data.get(mapping..mapping + shape.channels as usize).ok_or(TOO_SHORT)?;
        Ok(Self { all: all as u8, stereo: stereo as u8, mapping: mapping.to_vec(), shape })
    }

    fn open(&self) -> Result<Kind, ResultCode> {
        let decoder = MSDecoder::new(self.shape.rate, self.all, self.stereo, &self.mapping);
        Ok(Kind::Streams(decoder.map_err(failed)?))
    }
}

/// `hwopus`.
pub struct OpusDecoders;

impl OpusDecoders {
    fn work_memory(&mut self, call: &mut Call<'_>) -> Answer {
        Shape::read(&mut call.params())?.check(2)?;
        Out::new().u32(WORK_MEMORY).reply()
    }
    fn work_memory_old_streams(&mut self, call: &mut Call<'_>) -> Answer {
        Streams::read(call, 0x10)?;
        Out::new().u32(WORK_MEMORY).reply()
    }
    fn work_memory_streams(&mut self, call: &mut Call<'_>) -> Answer {
        Streams::read(call, 0x18)?;
        Out::new().u32(WORK_MEMORY).reply()
    }
    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        let shape = Shape::read(&mut call.params())?;
        shape.check(2)?;
        let channels = if shape.channels == 1 { Channels::Mono } else { Channels::Stereo };
        let decoder = Decoder::new(shape.rate, channels).map_err(failed)?;
        call.session(OpusDecoder {
            decoder: Kind::One(decoder),
            channels: shape.channels as usize,
            most: 0x600,
        })
    }
    fn open_streams(&mut self, call: &mut Call<'_>, mapping: usize) -> Answer {
        let streams = Streams::read(call, mapping)?;
        call.session(OpusDecoder {
            decoder: streams.open()?,
            channels: streams.mapping.len(),
            most: (1500 * usize::from(streams.all)).next_multiple_of(64),
        })
    }
    fn open_old_streams(&mut self, call: &mut Call<'_>) -> Answer {
        self.open_streams(call, 0x10)
    }
    fn open_new_streams(&mut self, call: &mut Call<'_>) -> Answer {
        self.open_streams(call, 0x18)
    }
}

impl Interface for OpusDecoders {
    const NAME: &'static str = "hwopus";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "OpenHardwareOpusDecoder", 12, 0, Self::open),
        real(1, "GetWorkBufferSize", 8, 4, Self::work_memory),
        real(2, "OpenHardwareOpusDecoderForMultiStream", 4, 0, Self::open_old_streams),
        real(3, "GetWorkBufferSizeForMultiStream", 0, 4, Self::work_memory_old_streams),
        real(4, "OpenHardwareOpusDecoderEx", 0x14, 0, Self::open),
        real(5, "GetWorkBufferSizeEx", 0x10, 4, Self::work_memory),
        real(6, "OpenHardwareOpusDecoderForMultiStreamEx", 4, 0, Self::open_new_streams),
        real(7, "GetWorkBufferSizeForMultiStreamEx", 0, 4, Self::work_memory_streams),
        real(8, "GetWorkBufferSizeExEx", 0x10, 4, Self::work_memory),
        real(9, "GetWorkBufferSizeForMultiStreamExEx", 0, 4, Self::work_memory_streams),
        named(100, "GetClientSession"),
    ];
}

enum Kind {
    One(Decoder),
    Streams(MSDecoder),
}

/// `IHardwareOpusDecoder`.
pub struct OpusDecoder {
    decoder: Kind,
    channels: usize,
    /// The bytes that the console takes for one packet.
    most: usize,
}

impl OpusDecoder {
    /// Returns the bytes that were taken, the samples of each channel, and the microseconds that it took.
    fn decode(&mut self, call: &mut Call<'_>, reset: bool) -> Result<(u32, u32, u64), ResultCode> {
        /// 120 ms at 48 kHz, which is the longest packet.
        const LONGEST: usize = 5760;
        const HEADER: usize = 8;
        let start = call.uptime_ns();
        let data = call.read(0)?;
        let (header, rest) = data.split_first_chunk::<HEADER>().ok_or(TOO_SHORT)?;
        if rest.is_empty() {
            return Err(TOO_SHORT);
        }
        // The size, and then a number to check the decoder by, which Lichii does not use either. Both are big-endian.
        let [a, b, c, d, ..] = *header;
        let size = u32::from_be_bytes([a, b, c, d]) as usize;
        let packet = rest.get(..size).filter(|_| size <= self.most).ok_or(TOO_SMALL)?;
        let room = call.output_size(0) / 2 / self.channels;
        let mut samples = vec![0; room.min(LONGEST) * self.channels];
        let count = match &mut self.decoder {
            Kind::One(decoder) => {
                if reset {
                    decoder.reset_state().map_err(failed)?;
                }
                decoder.decode(packet, &mut samples, false)
            }
            Kind::Streams(decoder) => {
                if reset {
                    decoder.reset_state().map_err(failed)?;
                }
                decoder.decode(packet, &mut samples, false)
            }
        }
        .map_err(failed)?;
        let sound: Vec<u8> =
            samples[..count * self.channels].iter().flat_map(|s| s.to_le_bytes()).collect();
        call.write(0, &sound)?;
        let took = (call.uptime_ns() - start).max(0) / 1000;
        Ok(((HEADER + size) as u32, count as u32, took as u64))
    }

    fn plain(&mut self, call: &mut Call<'_>) -> Answer {
        let (bytes, samples, _) = self.decode(call, false)?;
        Out::new().u32(bytes).u32(samples).reply()
    }
    fn timed(&mut self, call: &mut Call<'_>) -> Answer {
        let (bytes, samples, took) = self.decode(call, false)?;
        Out::new().u32(bytes).u32(samples).u64(took).reply()
    }
    fn resetting(&mut self, call: &mut Call<'_>) -> Answer {
        let reset = call.params().bool()?;
        let (bytes, samples, took) = self.decode(call, reset)?;
        Out::new().u32(bytes).u32(samples).u64(took).reply()
    }
    /// It gives back work memory that the console took away meanwhile, which does not happen here.
    fn context(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

impl Interface for OpusDecoder {
    const NAME: &'static str = "IHardwareOpusDecoder";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "DecodeInterleavedOld", 0, 8, Self::plain),
        fixed(1, "SetContext", 0, 0, Self::context),
        real(2, "DecodeInterleavedForMultiStreamOld", 0, 8, Self::plain),
        fixed(3, "SetContextForMultiStream", 0, 0, Self::context),
        real(4, "DecodeInterleavedWithPerfOld", 0, 16, Self::timed),
        real(5, "DecodeInterleavedForMultiStreamWithPerfOld", 0, 16, Self::timed),
        real(6, "DecodeInterleavedWithPerfAndResetOld", 1, 16, Self::resetting),
        real(7, "DecodeInterleavedForMultiStreamWithPerfAndResetOld", 1, 16, Self::resetting),
        real(8, "DecodeInterleaved", 1, 16, Self::resetting),
        real(9, "DecodeInterleavedForMultiStream", 1, 16, Self::resetting),
    ];
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::{In, Out as Write};
    use nx2_types::VAddr;
    use opus::{Application, Encoder};

    use super::*;
    use crate::testing::{AT, FakeKernel, Probe, buffer, memory};

    /// 20 ms, with a tone in the left channel and nothing in the right.
    const FRAME: usize = 960;

    /// Packets of a tone, each with the console's header.
    fn packets(count: usize) -> Vec<Vec<u8>> {
        let mut encoder =
            Encoder::new(48000, Channels::Stereo, Application::Audio).expect("an encoder");
        let tone =
            |at: usize| ((at as f32 * 440. * std::f32::consts::TAU / 48000.).sin() * 8000.) as i16;
        let packet = |n: usize| {
            let samples: Vec<i16> = (0..FRAME).flat_map(|at| [tone(n * FRAME + at), 0]).collect();
            let packet = encoder.encode_vec(&samples, 0x600).expect("a packet");
            let mut data = (packet.len() as u32).to_be_bytes().to_vec();
            data.extend([0; 4]);
            data.extend(packet);
            data
        };
        (0..count).map(packet).collect()
    }

    /// How loud the left and the right channel are.
    fn loudness(sound: &[u8]) -> [f32; 2] {
        let samples: Vec<_> =
            sound.chunks(2).map(|s| f32::from(i16::from_le_bytes([s[0], s[1]]))).collect();
        [0, 1].map(|channel| {
            let of = samples.iter().skip(channel).step_by(2);
            (of.map(|s| s * s).sum::<f32>() / (samples.len() / 2) as f32).sqrt()
        })
    }

    #[test]
    fn a_tone_is_decoded() {
        let kernel = &mut FakeKernel::new();
        let mut service = Probe::new(OpusDecoders);
        let one = Out::new().u32(48000).u32(2).u32(0).u32(0).u32(WORK_MEMORY).into_bytes();
        for command in [1, 5, 8] {
            service.gives(kernel, command, &one[..16], &WORK_MEMORY.to_le_bytes());
        }
        let wrong =
            |rate: u32, channels: u32| Out::new().u32(rate).u32(channels).u64(0).into_bytes();
        service.fails(kernel, 8, &wrong(48000, 3), BAD_CHANNELS);
        service.fails(kernel, 8, &wrong(44100, 2), BAD_RATE);
        // One stream of two channels, which are changed: the mapping is behind the flag or not.
        let streams = |mapping: usize| {
            let mut data = [48000_u32, 2, 1, 1].map(u32::to_le_bytes).concat();
            data.resize(0x118, 0);
            data[mapping] = 1;
            data
        };
        let given = [buffer(0, 0x118, In, true)];
        let size = WORK_MEMORY.to_le_bytes();
        let mut decoders: Vec<(Probe<OpusDecoder>, [u32; 4], bool)> = vec![
            (service.opens(kernel, 0, &one[..12]), [0, 4, 6, 8], false),
            (service.opens(kernel, 4, &one), [0, 4, 6, 8], false),
        ];
        for (open, ask, mapping) in [(2, 3, 0x10), (6, 7, 0x18), (6, 9, 0x18)] {
            kernel.space.copy_in(VAddr(AT), &streams(mapping)).expect("mapped");
            service.gives_with(kernel, ask, &[], &given, &size);
            let mut reply = service.full(kernel, open, &size, &given, &[]);
            let session = reply.sessions.pop().expect("a decoder");
            let decoder = Probe::over(session, service.journal.clone());
            decoders.push((decoder, [2, 5, 7, 9], true));
        }
        let mut none = streams(0x18);
        none[8] = 0;
        kernel.space.copy_in(VAddr(AT), &none).expect("mapped");
        assert_eq!(service.full(kernel, 7, &[], &given, &[]).result, BAD_RATE);
        service.all_tried(kernel);

        for (mut decoder, commands, changed) in decoders {
            let mut last = Vec::new();
            for (packet, command) in packets(4).iter().zip(commands) {
                kernel.space.copy_in(VAddr(AT), packet).expect("mapped");
                let size = packet.len() as u64;
                let with = [buffer(0, size, In, false), buffer(0x800, 0xf00, Write, false)];
                let reply = decoder.full(kernel, command, &[0], &with, &[]);
                assert_eq!(reply.result, ResultCode::SUCCESS);
                let expected = Out::new().u32(size as u32).u32(FRAME as u32).into_bytes();
                assert_eq!(reply.data[..8], expected);
                last = memory(kernel, 0x800, FRAME * 4);
            }
            let mut loud = loudness(&last);
            if changed {
                loud.reverse();
            }
            // A sine is its height by the root of two.
            assert!((5000. ..6300.).contains(&loud[0]) && loud[1] < 300., "{loud:?}");
        }
    }

    #[test]
    fn a_bad_packet_is_an_error() {
        let kernel = &mut FakeKernel::new();
        let mut service = Probe::new(OpusDecoders);
        let one = Out::new().u32(48000).u32(2).u32(0).u32(0).u32(WORK_MEMORY).into_bytes();
        let mut decoder: Probe<OpusDecoder> = service.opens(kernel, 4, &one);
        let packet = packets(1).remove(0);
        let size = packet.len() as u64;
        let mut try_with = |kernel: &mut FakeKernel, taken: u64, room: u64| {
            let with = [buffer(0, taken, In, false), buffer(0x800, room, Write, false)];
            decoder.full(kernel, 8, &[1], &with, &[]).result
        };
        kernel.space.copy_in(VAddr(AT), &packet).expect("mapped");
        assert_eq!(try_with(kernel, size, 0xf00), ResultCode::SUCCESS);
        assert_eq!(try_with(kernel, size, 0x100), TOO_SMALL);
        assert_eq!(try_with(kernel, size - 1, 0xf00), TOO_SMALL);
        assert_eq!(try_with(kernel, 8, 0xf00), TOO_SHORT);
        assert_eq!(try_with(kernel, 7, 0xf00), TOO_SHORT);
        // A code 3 packet that says it has no frames.
        kernel.space.copy_in(VAddr(AT), &[0, 0, 0, 2, 0, 0, 0, 0, 3, 0]).expect("mapped");
        assert_eq!(try_with(kernel, 10, 0xf00), error(17));

        for command in 0..10 {
            let _ = decoder.call(kernel, command, &[0]);
        }
        decoder.gives(kernel, 1, &[], &[]);
        decoder.gives(kernel, 3, &[], &[]);
        decoder.all_tried(kernel);
    }
}
