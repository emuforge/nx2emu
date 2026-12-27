//! `hwopus`: the console's Opus decoder and Switch 2 async hardware audio codec (`hwacod`).
//! libopus decodes synchronously on the request thread (after the reference `hardware_opus_decoder_manager.cpp`
//! and `hardware_audio_codec.cpp`).

use std::sync::{Arc, Mutex};
use std::time::Instant;

use nx2_kernel::ipc::{EventId, Give, KernelCalls, MemoryId, Object, Reply};
use nx2_types::{PAGE_SIZE, ResultCode, VAddr};
use opus::{Channels, Decoder, ErrorCode, MSDecoder};

use crate::framework::{Answer, Call, Command, Interface, Out, Params, done, fixed, real};
use crate::saves::lock;

const fn error(description: u32) -> ResultCode {
    ResultCode::new(111, description)
}
const INVALID_ARG: ResultCode = ResultCode::new(153, 3);
const OPERATION_FAILED: ResultCode = ResultCode::new(153, 2);
const NOT_SUPPORTED: ResultCode = ResultCode::new(153, 5);
const OUT_OF_SESSIONS: ResultCode = ResultCode::new(153, 6);
const BUFFER_COUNT_REACHED: ResultCode = ResultCode::new(153, 8);
const INVALID_ADDRESS_INFO: ResultCode = ResultCode::new(153, 102);
const INVALID_REVISION: ResultCode = ResultCode::new(153, 513);
const INVALID_HANDLE: ResultCode = ResultCode::new(1, 114);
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

/// Shared tag allocator across `hwopus` cmd 100 (`GetClientSession`) managers.
#[derive(Default)]
pub(crate) struct CodecTags {
    live: Vec<u16>,
    next: u16,
}

impl CodecTags {
    fn acquire(&mut self) -> Result<u16, ResultCode> {
        if self.next == 0 {
            self.next = 1;
        }
        for _ in 0..65535 {
            let candidate = self.next;
            self.next = if self.next == u16::MAX { 1 } else { self.next + 1 };
            if !self.live.contains(&candidate) {
                self.live.push(candidate);
                return Ok(candidate);
            }
        }
        Err(OUT_OF_SESSIONS)
    }

    fn release(&mut self, tag: u16) {
        self.live.retain(|&t| t != tag);
    }
}

/// `hwopus`.
pub struct OpusDecoders {
    tags: Arc<Mutex<CodecTags>>,
}

impl Default for OpusDecoders {
    fn default() -> Self {
        Self { tags: Arc::new(Mutex::new(CodecTags::default())) }
    }
}

impl OpusDecoders {
    fn client_session(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(HwacodClient { tags: self.tags.clone() })
    }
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
        real(100, "GetClientSession", 0, 0, Self::client_session),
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
        // The size, and then a number to check the decoder by, which the upstream reference does not use either. Both are big-endian.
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

// --- Switch 2 async hardware audio codec (`hwacod`, the upstream reference `hardware_audio_codec.cpp`) ---

const fn align_up(value: u64, alignment: u64) -> u64 {
    (value + alignment - 1) & !(alignment - 1)
}

fn contains(total: u64, offset: u64, size: u64) -> bool {
    offset <= total && size <= total - offset
}

fn overlaps(a: u64, a_size: u64, b: u64, b_size: u64) -> bool {
    if a <= b { b - a < a_size } else { a - b < b_size }
}

struct HwacodConfig {
    kind: u32,
    rate: u32,
    channels: u32,
    streams: u32,
    coupled: u32,
    frame_samples: u32,
    mapping: Vec<u8>,
}

impl HwacodConfig {
    fn parse(bytes: &[u8]) -> Result<Self, ResultCode> {
        if bytes.len() != 0x120 {
            return Err(INVALID_ARG);
        }
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let kind = u64_at(0);
        let rate = u32_at(8) as i32;
        let channels = u32_at(12) as i32;
        let duration = u64_at(16) as i64;
        let streams = u32_at(24) as i32;
        let coupled = u32_at(28) as i32;
        if kind == 0 {
            return Err(NOT_SUPPORTED);
        }
        if kind != 1 && kind != 2 {
            return Err(INVALID_ARG);
        }
        if !matches!(rate, 8000 | 12000 | 16000 | 24000 | 48000) {
            return Err(BAD_RATE);
        }
        let max_ch = if kind == 1 { 2 } else { 255 };
        if channels <= 0 || channels > max_ch {
            return Err(BAD_CHANNELS);
        }
        let micros = duration / 1000;
        if !matches!(micros, 2500 | 5000 | 10000 | 20000) {
            return Err(INVALID_ARG);
        }
        let rate = rate as u32;
        let channels = channels as u32;
        let frame_samples = (u64::from(rate) * duration as u64).div_ceil(1_000_000_000) as u32;
        let mut mapping = Vec::new();
        let (streams_u, coupled_u) = if kind == 2 {
            if streams <= 0
                || streams > 255
                || coupled < 0
                || coupled > streams
                || streams + coupled > channels as i32
            {
                return Err(INVALID_ARG);
            }
            mapping = bytes[0x20..0x20 + channels as usize].to_vec();
            if mapping.iter().any(|&ch| ch != 255 && i32::from(ch) >= streams + coupled) {
                return Err(INVALID_ARG);
            }
            (streams as u32, coupled as u32)
        } else {
            (0, 0)
        };
        Ok(Self {
            kind: kind as u32,
            rate,
            channels,
            streams: streams_u,
            coupled: coupled_u,
            frame_samples,
            mapping,
        })
    }

    fn required_bytes(&self) -> u32 {
        // Conservative libopus instance work-buffer size aligned to 64 bytes, matching the reference
        // `DecoderOffset (0x140) + opus_decoder_get_size`.
        let per_stream = if self.kind == 1 {
            if self.channels == 1 { 0x4800 } else { 0x6a00 }
        } else {
            0x4800 * self.streams + 0x2200 * self.coupled + 0x400
        };
        align_up(0x140 + u64::from(per_stream), 64) as u32
    }

    fn open(&self) -> Result<Kind, ResultCode> {
        if self.kind == 1 {
            let channels = if self.channels == 1 { Channels::Mono } else { Channels::Stereo };
            Ok(Kind::One(Decoder::new(self.rate, channels).map_err(failed)?))
        } else {
            Ok(Kind::Streams(
                MSDecoder::new(self.rate, self.streams as u8, self.coupled as u8, &self.mapping)
                    .map_err(failed)?,
            ))
        }
    }
}

fn manager_size(io_count: u32) -> Result<u32, ResultCode> {
    if io_count == 0 || io_count > 65536 {
        return Err(INVALID_ARG);
    }
    Ok(align_up(64 + u64::from(io_count) * 16, 64) as u32)
}

#[derive(Clone, Copy)]
struct SharedMemoryWire {
    version: u32,
    manager_size: u32,
    manager_offset: u32,
    instances_size: u32,
    instances_offset: u32,
    transfer_queue_size: u32,
    transfer_queue_offset: u32,
    transfer_size: u32,
    io_size: u32,
    io_offset: u32,
    completion_size: u32,
    completion_offset: u32,
    process_size: u32,
    instance_stride: u32,
    instance_count: u32,
    input_stride: u32,
    output_stride: u32,
    io_count: u32,
    reserved: [u32; 6],
}

impl SharedMemoryWire {
    fn read(params: &mut Params<'_>) -> Result<Self, ResultCode> {
        let mut w = [0u32; 24];
        for word in &mut w {
            *word = params.u32()?;
        }
        Ok(Self {
            version: w[0],
            manager_size: w[1],
            manager_offset: w[2],
            instances_size: w[3],
            instances_offset: w[4],
            transfer_queue_size: w[5],
            transfer_queue_offset: w[6],
            transfer_size: w[7],
            io_size: w[8],
            io_offset: w[9],
            completion_size: w[10],
            completion_offset: w[11],
            process_size: w[12],
            instance_stride: w[13],
            instance_count: w[14],
            input_stride: w[15],
            output_stride: w[16],
            io_count: w[17],
            reserved: w[18..24].try_into().unwrap(),
        })
    }

    fn validate(
        &self,
        transfer_size: u64,
        process_address: u64,
        process_size: u64,
        properties: u64,
    ) -> Result<(), ResultCode> {
        if self.version != 1 {
            return Err(INVALID_REVISION);
        }
        if self.reserved.iter().any(|&v| v != 0) || (properties & 7) == 0 {
            return Err(INVALID_ARG);
        }
        if self.instance_count == 0
            || self.instance_count > 65536
            || self.instance_stride == 0
            || !self.instance_stride.is_multiple_of(64)
            || self.input_stride < 0x600
            || !self.input_stride.is_multiple_of(64)
            || self.output_stride == 0
            || !self.output_stride.is_multiple_of(64)
        {
            return Err(INVALID_ARG);
        }
        let mgr_bytes = u64::from(manager_size(self.io_count)?);
        if transfer_size == 0
            || !transfer_size.is_multiple_of(PAGE_SIZE)
            || process_size == 0
            || !process_size.is_multiple_of(PAGE_SIZE)
            || !process_address.is_multiple_of(PAGE_SIZE)
            || process_address.checked_add(process_size).is_none()
            || u64::from(self.transfer_size) > transfer_size
            || u64::from(self.process_size) > process_size
            || !u64::from(self.transfer_size).is_multiple_of(PAGE_SIZE)
            || !u64::from(self.process_size).is_multiple_of(PAGE_SIZE)
        {
            return Err(INVALID_ADDRESS_INFO);
        }
        let queue_bytes = align_up(0xc0 + u64::from(self.io_count) * 0x40, PAGE_SIZE);
        if u64::from(self.manager_size) < mgr_bytes
            || u64::from(self.instances_size)
                < u64::from(self.instance_count) * u64::from(self.instance_stride)
            || u64::from(self.io_size)
                < u64::from(self.io_count)
                    * (u64::from(self.input_stride) + u64::from(self.output_stride))
            || u64::from(self.transfer_queue_size) < queue_bytes
            || u64::from(self.completion_size) < queue_bytes
        {
            return Err(TOO_SMALL);
        }
        let transfer_regions = [
            (u64::from(self.manager_offset), u64::from(self.manager_size), 64u64),
            (u64::from(self.instances_offset), u64::from(self.instances_size), 64),
            (u64::from(self.transfer_queue_offset), u64::from(self.transfer_queue_size), PAGE_SIZE),
        ];
        for (i, &(off, sz, align)) in transfer_regions.iter().enumerate() {
            if !off.is_multiple_of(align) || !contains(u64::from(self.transfer_size), off, sz) {
                return Err(INVALID_ADDRESS_INFO);
            }
            for &(prev_off, prev_sz, _) in &transfer_regions[..i] {
                if overlaps(off, sz, prev_off, prev_sz) {
                    return Err(INVALID_ADDRESS_INFO);
                }
            }
        }
        let (io_off, io_sz) = (u64::from(self.io_offset), u64::from(self.io_size));
        let (comp_off, comp_sz) =
            (u64::from(self.completion_offset), u64::from(self.completion_size));
        if !io_off.is_multiple_of(64)
            || !comp_off.is_multiple_of(PAGE_SIZE)
            || !contains(u64::from(self.process_size), io_off, io_sz)
            || !contains(u64::from(self.process_size), comp_off, comp_sz)
            || overlaps(io_off, io_sz, comp_off, comp_sz)
        {
            return Err(INVALID_ADDRESS_INFO);
        }
        Ok(())
    }
}

/// `IClientSession` returned by `hwopus` cmd 100 (`GetClientSession`).
pub struct HwacodClient {
    tags: Arc<Mutex<CodecTags>>,
}

impl HwacodClient {
    fn instance_size(&mut self, call: &mut Call<'_>) -> Answer {
        let cfg = HwacodConfig::parse(&call.read(0)?)?;
        Out::new().u32(cfg.required_bytes()).reply()
    }

    fn manager_size(&mut self, call: &mut Call<'_>) -> Answer {
        let io_count = call.params().u32()?;
        Out::new().u32(manager_size(io_count)?).reply()
    }

    fn open_manager(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let layout = SharedMemoryWire::read(&mut params)?;
        let transfer_size = params.u64()?;
        let process_address = params.u64()?;
        let process_size = params.u64()?;
        let properties = params.u64()?;
        let [Object::Memory(transfer), Object::Process] = *call.request.copied else {
            return Err(INVALID_HANDLE.into());
        };
        layout.validate(transfer_size, process_address, process_size, properties)?;
        let tmem_bytes: u64 = call.kernel.memory_pieces(transfer).iter().map(|(_, len)| *len).sum();
        if transfer_size > tmem_bytes {
            return Err(INVALID_ADDRESS_INFO.into());
        }
        if call
            .memory()
            .check(VAddr(process_address), process_size as usize, nx2_mem::FaultKind::Write)
            .is_err()
        {
            return Err(INVALID_ADDRESS_INFO.into());
        }
        let ring = process_address + u64::from(layout.completion_offset);
        let consumer: u32 =
            call.memory().read(VAddr(ring + 0x44)).map_err(|_| INVALID_ADDRESS_INFO)?;
        if consumer != 0 {
            return Err(INVALID_ARG.into());
        }
        call.memory().copy_in(VAddr(ring), &[0u8; 64]).map_err(|_| INVALID_ADDRESS_INFO)?;
        let empty = [0u8; 0x40];
        for i in 0..=u64::from(layout.io_count) {
            call.memory()
                .copy_in(VAddr(ring + 0x80 + i * 0x40), &empty)
                .map_err(|_| INVALID_ADDRESS_INFO)?;
        }
        let tag = lock(&self.tags).acquire()?;
        let event = call.kernel.create_event();
        call.kernel.keep_memory(transfer);
        let manager = HwacodManager {
            tags: self.tags.clone(),
            tag,
            event,
            transfer,
            address: process_address,
            ring,
            layout,
            write_index: 0,
            reclaimed_read_index: 0,
            outstanding: 0,
            leases: vec![None; layout.io_count as usize],
            instances: (0..layout.instance_count).map(|_| None).collect(),
            faulted: false,
        };
        let session = crate::framework::open(manager, call.journal);
        let mut reply = Reply::with(Out::new().u32(u32::from(tag)).into_bytes());
        reply.copies.push(Give::Event(event));
        reply.sessions.push(session);
        Ok(reply)
    }
}

impl Interface for HwacodClient {
    const NAME: &'static str = "IClientSession";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetInstanceSize", 0, 4, Self::instance_size),
        real(1, "GetManagerSize", 4, 4, Self::manager_size),
        real(10, "OpenManager", 0x80, 4, Self::open_manager),
    ];
}

#[derive(Clone, Copy)]
struct IoLease {
    completion_slot: u32,
    instance: u16,
}

struct HwacodInstance {
    decoder: Kind,
    channels: usize,
    frame_samples: usize,
}

/// `IHardwareAudioCodecManagerSession` returned by `IClientSession::OpenManager` (cmd 10).
pub struct HwacodManager {
    tags: Arc<Mutex<CodecTags>>,
    tag: u16,
    event: EventId,
    transfer: MemoryId,
    address: u64,
    ring: u64,
    layout: SharedMemoryWire,
    write_index: u32,
    reclaimed_read_index: u32,
    outstanding: u32,
    leases: Vec<Option<IoLease>>,
    instances: Vec<Option<HwacodInstance>>,
    faulted: bool,
}

impl HwacodManager {
    fn reclaim(&mut self, call: &Call<'_>) -> Result<(), ResultCode> {
        if self.faulted {
            return Err(OPERATION_FAILED);
        }
        let consumer: u32 =
            call.memory().read(VAddr(self.ring + 0x44)).map_err(|_| INVALID_ADDRESS_INFO)?;
        let producer: u32 =
            call.memory().read(VAddr(self.ring + 4)).map_err(|_| INVALID_ADDRESS_INFO)?;
        let capacity = self.layout.io_count + 1;
        if consumer >= capacity || producer != self.write_index {
            return Err(INVALID_ARG);
        }
        let consumed = (consumer + capacity - self.reclaimed_read_index) % capacity;
        if consumed > self.outstanding {
            return Err(INVALID_ARG);
        }
        let count = self
            .leases
            .iter()
            .filter_map(|l| *l)
            .filter(|l| {
                (l.completion_slot + capacity - self.reclaimed_read_index) % capacity < consumed
            })
            .count() as u32;
        if count != consumed {
            return Err(INVALID_ARG);
        }
        for slot in &mut self.leases {
            if let Some(l) = *slot
                && (l.completion_slot + capacity - self.reclaimed_read_index) % capacity < consumed
            {
                *slot = None;
            }
        }
        self.reclaimed_read_index = consumer;
        self.outstanding -= consumed;
        Ok(())
    }

    fn fault(&mut self, call: &mut Call<'_>) -> ResultCode {
        self.faulted = true;
        call.kernel.signal(self.event);
        OPERATION_FAILED
    }

    fn init_instance(&mut self, call: &mut Call<'_>) -> Answer {
        if self.faulted {
            return Err(OPERATION_FAILED.into());
        }
        let id = call.params().u32()? as usize;
        if id >= self.instances.len() || self.instances[id].is_some() {
            return Err(INVALID_ARG.into());
        }
        let cfg = HwacodConfig::parse(&call.read(0)?)?;
        let pcm_bytes = align_up(u64::from(cfg.frame_samples) * u64::from(cfg.channels) * 2, 64);
        if pcm_bytes > u64::from(self.layout.output_stride)
            || cfg.required_bytes() > self.layout.instance_stride
        {
            return Err(TOO_SMALL.into());
        }
        let decoder = cfg.open()?;
        self.instances[id] = Some(HwacodInstance {
            decoder,
            channels: cfg.channels as usize,
            frame_samples: cfg.frame_samples as usize,
        });
        done()
    }

    fn finalize_instance(&mut self, call: &mut Call<'_>) -> Answer {
        self.reclaim(call)?;
        let id = call.params().u32()? as usize;
        if id >= self.instances.len() || self.instances[id].is_none() {
            return Err(INVALID_ARG.into());
        }
        if self.leases.iter().flatten().any(|l| usize::from(l.instance) == id) {
            return Err(BUFFER_COUNT_REACHED.into());
        }
        self.instances[id] = None;
        done()
    }

    fn execute(&mut self, call: &mut Call<'_>) -> Answer {
        self.reclaim(call)?;
        let bytes = call.read(0)?;
        if !bytes.len().is_multiple_of(16) {
            return Err(INVALID_ARG.into());
        }
        let task_count = bytes.len() / 16;
        if task_count > (self.layout.io_count - self.outstanding) as usize {
            return Err(BUFFER_COUNT_REACHED.into());
        }
        let mut seen = vec![false; self.layout.io_count as usize];
        let mut tasks = Vec::with_capacity(task_count);
        for chunk in bytes.as_chunks::<16>().0 {
            let tag = u16::from_le_bytes([chunk[0], chunk[1]]);
            let instance = u16::from_le_bytes([chunk[2], chunk[3]]);
            let io = u16::from_le_bytes([chunk[4], chunk[5]]);
            let sequence = u16::from_le_bytes([chunk[6], chunk[7]]);
            let input_bytes = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            let reset = chunk[12];
            let notify = chunk[13];
            let reserved = u16::from_le_bytes([chunk[14], chunk[15]]);
            if tag != self.tag
                || usize::from(instance) >= self.instances.len()
                || self.instances[usize::from(instance)].is_none()
                || u32::from(io) >= self.layout.io_count
                || input_bytes > self.layout.input_stride
                || reset > 1
                || notify > 1
                || reserved != 0
            {
                return Err(INVALID_ARG.into());
            }
            if self.leases[usize::from(io)].is_some() || seen[usize::from(io)] {
                return Err(BUFFER_COUNT_REACHED.into());
            }
            seen[usize::from(io)] = true;
            tasks.push((tag, instance, io, sequence, input_bytes, reset != 0, notify != 0));
        }
        if tasks.is_empty() {
            return done();
        }
        let stride = u64::from(self.layout.input_stride) + u64::from(self.layout.output_stride);
        let mut packets = Vec::with_capacity(tasks.len());
        for &(_, _, io, _, input_bytes, _, _) in &tasks {
            let mut buf = vec![0u8; input_bytes as usize];
            let input_at = self.address + u64::from(self.layout.io_offset) + u64::from(io) * stride;
            call.memory().copy_out(VAddr(input_at), &mut buf).map_err(|_| INVALID_ADDRESS_INFO)?;
            packets.push(buf);
        }
        let mut pcm = vec![0i16; self.layout.output_stride as usize / 2];
        for ((tag, instance, io, sequence, _, reset, notify), packet) in
            tasks.into_iter().zip(packets)
        {
            let start = Instant::now();
            let inst = self.instances[usize::from(instance)].as_mut().expect("validated");
            let decode_res = Self::decode_packet(inst, &packet, reset, &mut pcm);
            let elapsed = start.elapsed().as_nanos().min(i64::MAX as u128) as i64;
            let (result_code, output_bytes) = match decode_res {
                Ok(samples) => (ResultCode::SUCCESS, (samples * inst.channels * 2) as u32),
                Err(code) => (code, 0u32),
            };
            let output_at = self.address
                + u64::from(self.layout.io_offset)
                + u64::from(io) * stride
                + u64::from(self.layout.input_stride);
            if output_bytes > 0 {
                let raw_pcm: Vec<u8> = pcm[..(output_bytes as usize / 2)]
                    .iter()
                    .flat_map(|s| s.to_le_bytes())
                    .collect();
                if call.memory().copy_in(VAddr(output_at), &raw_pcm).is_err() {
                    return Err(self.fault(call).into());
                }
            }
            let mut completion = [0u8; 0x40];
            completion[0..2].copy_from_slice(&tag.to_le_bytes());
            completion[2..4].copy_from_slice(&instance.to_le_bytes());
            completion[4..6].copy_from_slice(&io.to_le_bytes());
            completion[6..8].copy_from_slice(&sequence.to_le_bytes());
            completion[8..16].copy_from_slice(&elapsed.to_le_bytes());
            completion[16..20].copy_from_slice(&output_bytes.to_le_bytes());
            completion[20..24].copy_from_slice(&result_code.0.to_le_bytes());
            let current = self.write_index;
            let next = (current + 1) % (self.layout.io_count + 1);
            let comp_at = self.ring + 0x80 + u64::from(current) * 0x40;
            if call.memory().copy_in(VAddr(comp_at), &completion).is_err()
                || call.memory().compare_exchange(VAddr(self.ring + 4), current, next)
                    != Ok(current)
            {
                return Err(self.fault(call).into());
            }
            self.leases[usize::from(io)] = Some(IoLease { completion_slot: current, instance });
            self.write_index = next;
            self.outstanding += 1;
            if notify {
                call.kernel.signal(self.event);
            }
        }
        done()
    }

    fn decode_packet(
        inst: &mut HwacodInstance,
        packet: &[u8],
        reset: bool,
        pcm: &mut [i16],
    ) -> Result<usize, ResultCode> {
        if reset {
            match &mut inst.decoder {
                Kind::One(d) => d.reset_state().map_err(failed)?,
                Kind::Streams(d) => d.reset_state().map_err(failed)?,
            }
        }
        if packet.len() < 8 {
            return Err(TOO_SHORT);
        }
        let payload_size =
            u32::from_be_bytes([packet[0], packet[1], packet[2], packet[3]]) as usize;
        if payload_size == 0 {
            return Err(error(17));
        }
        if payload_size > packet.len() - 8 {
            return Err(TOO_SMALL);
        }
        let frame_cap = inst.frame_samples.min(pcm.len() / inst.channels);
        if frame_cap == 0 {
            return Err(TOO_SMALL);
        }
        let out = &mut pcm[..frame_cap * inst.channels];
        let payload = &packet[8..8 + payload_size];
        match &mut inst.decoder {
            Kind::One(d) => d.decode(payload, out, false).map_err(failed),
            Kind::Streams(d) => d.decode(payload, out, false).map_err(failed),
        }
    }
}

impl Interface for HwacodManager {
    const NAME: &'static str = "IHardwareAudioCodecManagerSession";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "InitializeInstance", 4, 0, Self::init_instance),
        real(1, "FinalizeInstance", 4, 0, Self::finalize_instance),
        real(10, "Execute", 0, 0, Self::execute),
    ];

    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.instances.clear();
        kernel.close_event(self.event);
        kernel.release_memory(self.transfer);
        lock(&self.tags).release(self.tag);
    }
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
        let mut service = Probe::new(OpusDecoders::default());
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
        let _: Probe<HwacodClient> = service.opens(kernel, 100, &[]);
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
        let mut service = Probe::new(OpusDecoders::default());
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

    #[test]
    fn hwacod_executes_batch_opus_decode() {
        let kernel = &mut FakeKernel::new();
        let mut service = Probe::new(OpusDecoders::default());
        let mut client: Probe<HwacodClient> = service.opens(kernel, 100, &[]);

        // Build a 0x120-byte CodecConfig (kind=1 Opus, 48000 Hz, 2 ch, 20 ms = 20_000_000 ns).
        let mut cfg = vec![0u8; 0x120];
        cfg[0..8].copy_from_slice(&1u64.to_le_bytes());
        cfg[8..12].copy_from_slice(&48_000u32.to_le_bytes());
        cfg[12..16].copy_from_slice(&2u32.to_le_bytes());
        cfg[16..24].copy_from_slice(&20_000_000u64.to_le_bytes());
        kernel.space.copy_in(VAddr(AT), &cfg).expect("mapped");
        let cfg_buf = [buffer(0, 0x120, In, true)];
        let inst_reply = client.full(kernel, 0, &[], &cfg_buf, &[]);
        assert_eq!(inst_reply.result, ResultCode::SUCCESS);
        let inst_size = u32::from_le_bytes(inst_reply.data[..4].try_into().unwrap());
        assert!(inst_size >= 0x140 && inst_size.is_multiple_of(64));

        let mgr_reply = client.call(kernel, 1, &2u32.to_le_bytes());
        assert_eq!(mgr_reply.result, ResultCode::SUCCESS);
        let mgr_size = u32::from_le_bytes(mgr_reply.data[..4].try_into().unwrap());
        assert_eq!(mgr_size, 128);

        // OpenManager with 1 instance, 2 IO slots, process memory mapped at AT + 0x1000 (size 0x5000).
        let tmem_size = 0x1_0000u64;
        let tmem = kernel.game_memory(tmem_size);
        let proc_addr = AT + 0x1000;
        let proc_size = 0x5000u64;
        kernel.space.copy_in(VAddr(proc_addr), &vec![0u8; proc_size as usize]).expect("mapped");
        let input_stride = 0x600u32;
        let output_stride = 0x1000u32;
        let io_size = 2 * (input_stride + output_stride);
        let wire: [u32; 24] = [
            1, // version
            mgr_size,
            0, // manager_offset
            inst_size,
            0x100, // instances_offset
            0x1000,
            0x9000, // transfer_queue_offset
            tmem_size as u32,
            io_size,
            0, // io_offset
            0x1000,
            0x4000, // completion_offset
            proc_size as u32,
            inst_size,
            1, // instance_count
            input_stride,
            output_stride,
            2, // io_count
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        let mut req = Vec::new();
        for w in wire {
            req.extend_from_slice(&w.to_le_bytes());
        }
        req.extend_from_slice(&tmem_size.to_le_bytes());
        req.extend_from_slice(&proc_addr.to_le_bytes());
        req.extend_from_slice(&proc_size.to_le_bytes());
        req.extend_from_slice(&1u64.to_le_bytes());
        let mut open = client.full(kernel, 10, &req, &[], &[Object::Memory(tmem), Object::Process]);
        assert_eq!(open.result, ResultCode::SUCCESS);
        let tag = u32::from_le_bytes(open.data[..4].try_into().unwrap()) as u16;
        assert_ne!(tag, 0);
        let Give::Event(ev) = open.copies[0] else { panic!("expected event") };
        let mut mgr = Probe::<HwacodManager>::over(open.sessions.remove(0), client.journal.clone());

        // Initialize instance 0 and execute one real Opus packet.
        assert_eq!(
            mgr.full(kernel, 0, &0u32.to_le_bytes(), &cfg_buf, &[]).result,
            ResultCode::SUCCESS
        );
        let packet = packets(1).remove(0);
        kernel.space.copy_in(VAddr(proc_addr), &packet).expect("mapped");
        let mut task = [0u8; 16];
        task[0..2].copy_from_slice(&tag.to_le_bytes());
        task[2..4].copy_from_slice(&0u16.to_le_bytes());
        task[4..6].copy_from_slice(&0u16.to_le_bytes());
        task[6..8].copy_from_slice(&7u16.to_le_bytes());
        task[8..12].copy_from_slice(&(packet.len() as u32).to_le_bytes());
        task[12] = 0;
        task[13] = 1; // notify
        kernel.space.copy_in(VAddr(AT + 0x200), &task).expect("mapped");
        let exec = mgr.full(kernel, 10, &[], &[buffer(0x200, 16, In, false)], &[]);
        assert_eq!(exec.result, ResultCode::SUCCESS);
        assert!(kernel.is_signalled(ev));
        // Verify producer index advanced to 1 and completion entry matches.
        let producer: u32 = kernel.space.read(VAddr(proc_addr + 0x4004)).expect("mapped");
        assert_eq!(producer, 1);
        let comp = memory(kernel, 0x5080, 0x18);
        assert_eq!(u32::from_le_bytes(comp[16..20].try_into().unwrap()), (FRAME * 4) as u32);
        assert_eq!(u32::from_le_bytes(comp[20..24].try_into().unwrap()), 0);

        // Consumer reclaims completion 0, then finalizes instance 0.
        kernel.space.write(VAddr(proc_addr + 0x4044), 1u32).expect("mapped");
        mgr.gives(kernel, 1, &0u32.to_le_bytes(), &[]);
        mgr.session.close(kernel);
        client.all_tried(kernel);
        mgr.all_tried(kernel);
    }
}
