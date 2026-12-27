//! `auddmg:u` and `audsmx:u`: Switch 2 virtual audio devices and sysmix shared-memory ring buffer
//! streams (after the reference `nx2_audio_device_manager.h` and `nx2_sysmix.cpp`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use nx2_kernel::ipc::{EventId, KernelCalls, Object, Signal};
use nx2_mem::AddressSpace;
use nx2_types::{PAGE_SIZE, ResultCode, VAddr};

use crate::framework::{
    Answer, Call, Command, Events, Interface, Out, done, event, fixed, guess, real,
};
use crate::saves::lock;
use crate::sound::SoundOut;

const NAME_SIZE: usize = 0x100;
const DEVICE_NAME: &str = "AudioVirtualOutput0";
const PHYSICAL_DEVICE_NAME: &str = "AudioTvOutput";
const INPUT_DEVICE_NAME: &str = "AudioVirtualInput0";
const PHYSICAL_INPUT_DEVICE_NAME: &str = "AudioBuiltInMicrophone";

/// Audio service error codes (module 153, the upstream reference `audio/errors.h`).
const OPERATION_FAILED: ResultCode = ResultCode::new(153, 2);
const INVALID_ARGUMENT: ResultCode = ResultCode::new(153, 3);
const INSUFFICIENT_BUFFER: ResultCode = ResultCode::new(153, 4);
const NOT_SUPPORTED: ResultCode = ResultCode::new(153, 5);
const INVALID_ADDRESS_INFO: ResultCode = ResultCode::new(153, 102);
const INVALID_HANDLE: ResultCode = ResultCode::new(1, 114);

/// Switch 2 sysmix ring buffer layout (upstream `nx2_sysmix.cpp`).
const READ_OFFSET: u64 = 0x44;
const WRITE_OFFSET: u64 = 0x1004;
const PAYLOAD_OFFSET: u64 = 0x1040;
const BLOCK_FRAMES: u32 = 240;
const MAX_CHANNELS: u32 = 6;

/// `AudioCore::SampleFormat` values accepted by sysmix (`PcmInt16 = 2`, `PcmFloat = 5`).
const SAMPLE_PCM16: u32 = 2;
const SAMPLE_FLOAT: u32 = 5;

fn copy_name(out: &mut [u8], name: &str) {
    let len = name.len().min(NAME_SIZE - 1).min(out.len());
    out[..len].copy_from_slice(&name.as_bytes()[..len]);
}

fn align_up(value: u64, alignment: u64) -> u64 {
    (value + alignment - 1) & !(alignment - 1)
}

fn validate_region(
    memory: &AddressSpace,
    buffer: u64,
    size: u64,
    creation_flags: u32,
    input: bool,
) -> Result<(), ResultCode> {
    if creation_flags != if input { 2 } else { 0x24 } {
        return Err(NOT_SUPPORTED);
    }
    if buffer == 0
        || !buffer.is_multiple_of(PAGE_SIZE)
        || !size.is_multiple_of(PAGE_SIZE)
        || size < 0x2000
        || buffer.checked_add(size).is_none()
        || memory.check(VAddr(buffer), size as usize, nx2_mem::FaultKind::Write).is_err()
    {
        return Err(INVALID_ADDRESS_INFO);
    }
    Ok(())
}

fn is_output_format_supported(sample_type: u32, channels: u32, rate: u32) -> bool {
    matches!(sample_type, SAMPLE_PCM16 | SAMPLE_FLOAT)
        && matches!(channels, 2 | MAX_CHANNELS)
        && rate == 48_000
}

fn is_input_format_supported(sample_type: u32, channels: u32, rate: u32) -> bool {
    matches!(channels, 1 | 2) && is_output_format_supported(sample_type, 2, rate)
}

struct StreamInner {
    memory: AddressSpace,
    buffer: VAddr,
    size: u64,
    creation_flags: u32,
    input_stream: bool,
    channels: u32,
    sample_type: u32,
    frame_bytes: u32,
    slots: u32,
    consumer: u32,
    data_mode: u32,
    threshold: i32,
    gain: f32,
    open: bool,
    engaged: bool,
    faulted: bool,
    state_signal: Arc<dyn Signal>,
    data_signal: Arc<dyn Signal>,
}

impl StreamInner {
    fn fault(&mut self) {
        self.faulted = true;
        self.engaged = false;
        self.state_signal.signal();
    }

    fn read_occupancy(&self) -> Option<(u32, u32, u32)> {
        let read: u32 = self.memory.read(self.buffer.add(READ_OFFSET)).ok()?;
        let write: u32 = self.memory.read(self.buffer.add(WRITE_OFFSET)).ok()?;
        let owned = if self.input_stream { write } else { read };
        if owned != self.consumer || read >= self.slots || write >= self.slots {
            return None;
        }
        let filled = ((u64::from(write) + u64::from(self.slots) - u64::from(read))
            % u64::from(self.slots)) as u32;
        Some((read, write, filled))
    }

    fn notify(&self, filled: u32) {
        let available = if self.input_stream { filled } else { self.slots - 1 - filled };
        if self.data_mode == 2 && available >= self.threshold as u32 {
            self.data_signal.signal();
        }
    }

    fn open_stream(
        &mut self,
        sample_type: u32,
        channels: u32,
        rate: u32,
        frames: u32,
        prefill: u32,
        flags: u32,
    ) -> Result<(), ResultCode> {
        if self.open {
            return Err(OPERATION_FAILED);
        }
        let ok_fmt = if self.input_stream {
            is_input_format_supported(sample_type, channels, rate)
        } else {
            is_output_format_supported(sample_type, channels, rate)
        };
        if !ok_fmt || prefill != 0 || flags != 0 {
            return Err(NOT_SUPPORTED);
        }
        if frames == 0 || frames >= i32::MAX as u32 {
            return Err(INVALID_ARGUMENT);
        }
        validate_region(
            &self.memory,
            self.buffer.0,
            self.size,
            self.creation_flags,
            self.input_stream,
        )?;
        let slots = u64::from(frames) + 1;
        let sample_bytes = if sample_type == SAMPLE_PCM16 { 2u32 } else { 4u32 };
        let frame_bytes = channels * sample_bytes;
        let timestamp_bytes = if self.input_stream { 0 } else { slots.min(16) * 8 };
        let minimum = align_up(
            0x1000
                + align_up(0x40 + timestamp_bytes, 64)
                + align_up(slots * u64::from(frame_bytes), 64),
            0x1000,
        );
        if self.size < minimum || PAYLOAD_OFFSET + slots * u64::from(frame_bytes) > self.size {
            return Err(INSUFFICIENT_BUFFER);
        }
        let read: u32 =
            self.memory.read(self.buffer.add(READ_OFFSET)).map_err(|_| INVALID_ADDRESS_INFO)?;
        let write: u32 =
            self.memory.read(self.buffer.add(WRITE_OFFSET)).map_err(|_| INVALID_ADDRESS_INFO)?;
        if u64::from(read) >= slots || u64::from(write) >= slots {
            return Err(INVALID_ADDRESS_INFO);
        }
        self.slots = slots as u32;
        self.sample_type = sample_type;
        self.channels = channels;
        self.frame_bytes = frame_bytes;
        self.consumer = if self.input_stream { write } else { read };
        self.faulted = false;
        self.open = true;
        self.engaged = false;
        self.gain = 1.0;
        self.state_signal.signal();
        let filled = ((u64::from(write) + slots - u64::from(read)) % slots) as u32;
        self.notify(filled);
        Ok(())
    }

    fn close_stream(&mut self) {
        self.open = false;
        self.engaged = false;
        self.data_mode = 0;
        self.state_signal.signal();
    }

    fn set_engaged(&mut self, engaged: bool) -> Result<(), ResultCode> {
        if !self.open || self.faulted {
            return Err(OPERATION_FAILED);
        }
        if self.engaged != engaged {
            self.engaged = engaged;
            self.state_signal.signal();
        }
        Ok(())
    }

    fn set_data_notification(&mut self, mode: u32, threshold: i32) -> Result<(), ResultCode> {
        if !matches!(mode, 0 | 2) {
            return Err(NOT_SUPPORTED);
        }
        if !self.open || self.faulted || threshold < 0 || threshold as u32 >= self.slots {
            return Err(INVALID_ARGUMENT);
        }
        let Some((_, _, filled)) = self.read_occupancy() else {
            self.fault();
            return Err(INVALID_ADDRESS_INFO);
        };
        self.data_mode = mode;
        self.threshold = threshold;
        self.notify(filled);
        Ok(())
    }

    fn purge(&mut self, frames: u32) -> Result<u32, ResultCode> {
        if !self.open || self.faulted {
            return Err(OPERATION_FAILED);
        }
        for _ in 0..8 {
            let Some((read, _, filled)) = self.read_occupancy() else {
                self.fault();
                return Err(INVALID_ADDRESS_INFO);
            };
            let count = if frames == 0 { filled } else { frames.min(filled) };
            let next = (read + count) % self.slots;
            let exchanged = self.memory.compare_exchange(self.buffer.add(READ_OFFSET), read, next);
            match exchanged {
                Ok(found) if found == read => {
                    if !self.input_stream {
                        self.consumer = next;
                    }
                    let Some((_, _, filled)) = self.read_occupancy() else {
                        self.fault();
                        return Err(INVALID_ADDRESS_INFO);
                    };
                    self.notify(filled);
                    return Ok(count);
                }
                Ok(_) => continue,
                Err(_) => {
                    self.fault();
                    return Err(INVALID_ADDRESS_INFO);
                }
            }
        }
        Err(OPERATION_FAILED)
    }

    fn pump(&mut self, sound: Option<&dyn SoundOut>) {
        if !self.open || self.faulted {
            return;
        }
        let Some((read, write, filled)) = self.read_occupancy() else {
            self.fault();
            return;
        };
        if !self.engaged {
            self.notify(filled);
            return;
        }
        if self.input_stream {
            // Silent microphone capture into guest ring.
            let available = (self.slots - 1 - filled).min(BLOCK_FRAMES);
            if available == 0 {
                self.notify(filled);
                return;
            }
            let first = available.min(self.slots - write);
            let second = available - first;
            let zeros = vec![0u8; (available * self.frame_bytes) as usize];
            let first_bytes = (first * self.frame_bytes) as usize;
            let ok = self
                .memory
                .copy_in(
                    self.buffer
                        .add(PAYLOAD_OFFSET + u64::from(write) * u64::from(self.frame_bytes)),
                    &zeros[..first_bytes],
                )
                .is_ok()
                && (second == 0
                    || self
                        .memory
                        .copy_in(self.buffer.add(PAYLOAD_OFFSET), &zeros[first_bytes..])
                        .is_ok());
            let next = (write + available) % self.slots;
            if !ok
                || self.memory.compare_exchange(self.buffer.add(WRITE_OFFSET), write, next)
                    != Ok(write)
            {
                self.fault();
                return;
            }
            self.consumer = next;
            if let Some((_, _, filled)) = self.read_occupancy() {
                self.notify(filled);
            }
            return;
        }

        // Output stream: respect SoundOut queue limit when host audio is attached.
        if let Some(out) = sound {
            let max_queued = out.period().max(BLOCK_FRAMES as usize) + 4 * BLOCK_FRAMES as usize;
            if out.queued() >= max_queued {
                return;
            }
        }
        let taken = filled.min(BLOCK_FRAMES);
        if taken == 0 {
            self.notify(filled);
            return;
        }
        let first = taken.min(self.slots - read);
        let second = taken - first;
        let first_bytes = (first * self.frame_bytes) as usize;
        let total_bytes = (taken * self.frame_bytes) as usize;
        let mut raw = vec![0u8; total_bytes];
        let read_ok = (first == 0
            || self
                .memory
                .copy_out(
                    self.buffer.add(PAYLOAD_OFFSET + u64::from(read) * u64::from(self.frame_bytes)),
                    &mut raw[..first_bytes],
                )
                .is_ok())
            && (second == 0
                || self
                    .memory
                    .copy_out(self.buffer.add(PAYLOAD_OFFSET), &mut raw[first_bytes..])
                    .is_ok());
        if !read_ok {
            self.fault();
            return;
        }

        if let Some(out) = sound {
            let mut stereo = Vec::with_capacity(BLOCK_FRAMES as usize * 2);
            let ch = self.channels as usize;
            let gain = self.gain;
            for frame in 0..taken as usize {
                let mut f = [0.0f32; MAX_CHANNELS as usize];
                for (c, slot) in f.iter_mut().enumerate().take(ch) {
                    let idx = frame * ch + c;
                    let v = if self.sample_type == SAMPLE_PCM16 {
                        let s = i16::from_le_bytes([raw[idx * 2], raw[idx * 2 + 1]]);
                        f32::from(s) / 32768.0
                    } else {
                        let b = &raw[idx * 4..idx * 4 + 4];
                        f32::from_le_bytes([b[0], b[1], b[2], b[3]])
                    };
                    *slot = if v.is_finite() { (v * gain).clamp(-1.0, 1.0) } else { 0.0 };
                }
                let [left, right] = if ch == 6 {
                    let center = f[2] * 0.596;
                    let lfe = f[3] * 0.354;
                    [
                        (f[0] + center + lfe + f[4] * 0.707).clamp(-1.0, 1.0),
                        (f[1] + center + lfe + f[5] * 0.707).clamp(-1.0, 1.0),
                    ]
                } else if ch == 1 {
                    [f[0], f[0]]
                } else {
                    [f[0], f[1]]
                };
                stereo.push((left * 32768.0).clamp(-32768.0, 32767.0) as i16);
                stereo.push((right * 32768.0).clamp(-32768.0, 32767.0) as i16);
            }
            // Pad short final block to 240 frames for steady host cadence.
            stereo.resize(BLOCK_FRAMES as usize * 2, 0);
            out.push(&stereo);
        }

        let next = (read + taken) % self.slots;
        if self.memory.compare_exchange(self.buffer.add(READ_OFFSET), read, next) != Ok(read) {
            self.fault();
            return;
        }
        self.consumer = next;
        if let Some((_, _, filled)) = self.read_occupancy() {
            self.notify(filled);
        }
    }
}

/// Shared stream registry and background pump thread for `audsmx:u`.
pub(crate) struct SysmixState {
    next_id: AtomicU32,
    streams: Mutex<BTreeMap<u32, Arc<Mutex<StreamInner>>>>,
    sound: Option<Arc<dyn SoundOut>>,
    stop: AtomicBool,
    pump: Mutex<Option<JoinHandle<()>>>,
}

impl SysmixState {
    pub(crate) fn new(sound: Option<Arc<dyn SoundOut>>) -> Arc<Self> {
        Arc::new(Self {
            next_id: AtomicU32::new(1),
            streams: Mutex::default(),
            sound,
            stop: AtomicBool::new(false),
            pump: Mutex::default(),
        })
    }

    fn ensure_pump(self: &Arc<Self>) {
        let mut guard = lock(&self.pump);
        if guard.is_some() {
            return;
        }
        let weak = Arc::downgrade(self);
        let handle = std::thread::Builder::new()
            .name("nx2-sysmix".into())
            .spawn(move || {
                while let Some(state) = weak.upgrade() {
                    if state.stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let active: Vec<_> = lock(&state.streams).values().cloned().collect();
                    let sound = state.sound.as_deref();
                    for stream in active {
                        if let Ok(mut inner) = stream.try_lock() {
                            inner.pump(sound);
                        }
                    }
                    drop(state);
                    std::thread::sleep(Duration::from_millis(5));
                }
            })
            .ok();
        *guard = handle;
    }

    #[cfg(test)]
    fn pump_once(&self) {
        let active: Vec<_> = lock(&self.streams).values().cloned().collect();
        let sound = self.sound.as_deref();
        for stream in active {
            lock(&stream).pump(sound);
        }
    }
}

impl Drop for SysmixState {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = lock(&self.pump).take() {
            let _ = handle.join();
        }
    }
}

/// `auddmg:u`: Switch 2 audio virtual device manager service.
pub struct AudioDeviceManager(pub(crate) Arc<SysmixState>);

impl AudioDeviceManager {
    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(VirtualDeviceManager { _state: self.0.clone(), events: Events::default() })
    }
}

impl Interface for AudioDeviceManager {
    const NAME: &'static str = "auddmg:u";
    const CMIF: &'static [Command<Self>] =
        &[guess(0, "OpenVirtualDeviceManager (guessed)", 0, 0, Self::open)];
}

/// `INx2AudioVirtualDeviceManager`.
pub struct VirtualDeviceManager {
    _state: Arc<SysmixState>,
    events: Events<()>,
}

impl VirtualDeviceManager {
    fn list(&mut self, call: &mut Call<'_>) -> Answer {
        let functionality = call.params().u32()?;
        let mut names = [0u8; NAME_SIZE];
        copy_name(&mut names, if functionality == 2 { INPUT_DEVICE_NAME } else { DEVICE_NAME });
        let count = if call.output_size(0) >= NAME_SIZE {
            call.write(0, &names)?;
            1u32
        } else {
            0u32
        };
        Out::new().u32(count).reply()
    }

    fn default_device(&mut self, call: &mut Call<'_>) -> Answer {
        let functionality = call.params().u32()?;
        let mut name = [0u8; NAME_SIZE];
        copy_name(&mut name, if functionality == 2 { INPUT_DEVICE_NAME } else { DEVICE_NAME });
        call.write(0, &name)?;
        done()
    }

    fn format_supported(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let sample_type = params.u32()?;
        let channels = params.u32()?;
        let rate = params.u32()?;
        let functionality = params.u32()?;
        let supported = match functionality {
            1 => is_output_format_supported(sample_type, channels, rate),
            2 => is_input_format_supported(sample_type, channels, rate),
            _ => false,
        };
        if supported { done() } else { Err(NOT_SUPPORTED.into()) }
    }

    fn properties(&mut self, call: &mut Call<'_>) -> Answer {
        let functionality = call.params().u32()?;
        let input = functionality == 2;
        let mut block = [0u8; 0x228];
        if call.input_size(0) > 0 {
            let in_name = call.read(0)?;
            let take = in_name.len().min(NAME_SIZE - 1);
            block[..take].copy_from_slice(&in_name[..take]);
        }
        if block[0] == 0 {
            copy_name(&mut block[..NAME_SIZE], if input { INPUT_DEVICE_NAME } else { DEVICE_NAME });
        }
        block[0x100..0x104].copy_from_slice(&3u32.to_le_bytes());
        block[0x104..0x108].copy_from_slice(&SAMPLE_PCM16.to_le_bytes());
        block[0x108..0x10c].copy_from_slice(&2u32.to_le_bytes());
        block[0x10c..0x110].copy_from_slice(&48_000u32.to_le_bytes());
        copy_name(
            &mut block[0x110..0x210],
            if input { PHYSICAL_INPUT_DEVICE_NAME } else { PHYSICAL_DEVICE_NAME },
        );
        let latency_ns: u64 = 10_000_000;
        block[0x218..0x220].copy_from_slice(&latency_ns.to_le_bytes());
        let device_id: u32 = if input { 2 } else { 1 };
        block[0x220..0x224].copy_from_slice(&device_id.to_le_bytes());
        call.write(0, &block)?;
        done()
    }

    fn state_event(&mut self, call: &mut Call<'_>) -> Answer {
        let (ev, _) = self.events.get((), call.kernel);
        event(ev)
    }

    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

impl Interface for VirtualDeviceManager {
    const NAME: &'static str = "nx2:auddmg:u:manager";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "ListVirtualOutputDevices", 4, 4, Self::list),
        real(100, "GetDefaultVirtualOutputDevice", 4, 0, Self::default_device),
        real(300, "IsVirtualOutputDeviceStreamFormatSupported", 16, 0, Self::format_supported),
        real(401, "GetVirtualOutputDeviceProperties", 4, 0, Self::properties),
        guess(500, "AcquireVirtualOutputDeviceStateEvent (guessed)", 0, 0, Self::state_event),
        fixed(700, "AttachStream", 8, 0, Self::nothing),
        fixed(800, "DetachStream", 4, 0, Self::nothing),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.events.close(kernel);
    }
}

/// `audsmx:u`: Switch 2 sysmix sound mixer service.
pub struct SoundMixer(pub(crate) Arc<SysmixState>);

impl SoundMixer {
    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        if !call.request.copied.is_empty() && !call.request.copied.contains(&Object::Process) {
            return Err(INVALID_HANDLE.into());
        }
        call.session(SysmixSession(self.0.clone()))
    }
}

impl Interface for SoundMixer {
    const NAME: &'static str = "audsmx:u";
    const CMIF: &'static [Command<Self>] = &[real(0, "OpenUserSession", 0, 0, Self::open)];
}

/// `INx2SysmixUserSession`.
pub struct SysmixSession(Arc<SysmixState>);

impl SysmixSession {
    fn create_stream(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let device = params.u32()?;
        let flags = params.u32()?;
        let _aruid = params.u64()?;
        let buffer = params.u64()?;
        let size = params.u64()?;
        if !matches!(device, 1 | 2) {
            return Err(INVALID_ARGUMENT.into());
        }
        let input_stream = device == 2;
        validate_region(call.memory(), buffer, size, flags, input_stream)?;
        let id = self.0.next_id.fetch_add(1, Ordering::Relaxed);
        let state_event = call.kernel.create_event();
        let data_event = call.kernel.create_event();
        let inner = Arc::new(Mutex::new(StreamInner {
            memory: call.memory().clone(),
            buffer: VAddr(buffer),
            size,
            creation_flags: flags,
            input_stream,
            channels: 2,
            sample_type: SAMPLE_PCM16,
            frame_bytes: 4,
            slots: 0,
            consumer: 0,
            data_mode: 0,
            threshold: 0,
            gain: 1.0,
            open: false,
            engaged: false,
            faulted: false,
            state_signal: call.kernel.signaller(state_event),
            data_signal: call.kernel.signaller(data_event),
        }));
        lock(&self.0.streams).insert(id, inner.clone());
        let session = SysmixStream { state: self.0.clone(), id, inner, state_event, data_event };
        let mut reply = call.session(session)?;
        reply.data = Out::new().u32(id).into_bytes();
        Ok(reply)
    }

    fn set_engaged(&mut self, call: &mut Call<'_>, engaged: bool) -> Answer {
        let raw = call.read(0)?;
        let (chunks, rest) = raw.as_chunks::<4>();
        if !rest.is_empty() {
            return Err(INVALID_ARGUMENT.into());
        }
        if engaged {
            self.0.ensure_pump();
        }
        for chunk in chunks {
            let id = u32::from_le_bytes(*chunk);
            let stream = lock(&self.0.streams).get(&id).cloned().ok_or(INVALID_ARGUMENT)?;
            lock(&stream).set_engaged(engaged)?;
        }
        done()
    }

    fn engage(&mut self, call: &mut Call<'_>) -> Answer {
        self.set_engaged(call, true)
    }

    fn disengage(&mut self, call: &mut Call<'_>) -> Answer {
        self.set_engaged(call, false)
    }
}

impl Interface for SysmixSession {
    const NAME: &'static str = "nx2:audsmx:u:session";
    const CMIF: &'static [Command<Self>] = &[
        real(1, "CreateStream", 32, 4, Self::create_stream),
        real(2, "EngageStreams", 0, 0, Self::engage),
        real(3, "DisengageStreams", 0, 0, Self::disengage),
    ];
}

/// `INx2SysmixStreamSession`.
pub struct SysmixStream {
    state: Arc<SysmixState>,
    id: u32,
    inner: Arc<Mutex<StreamInner>>,
    state_event: EventId,
    data_event: EventId,
}

impl SysmixStream {
    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let sample_type = params.u32()?;
        let channels = params.u32()?;
        let rate = params.u32()?;
        let frames = params.u32()?;
        let prefill = params.u32()?;
        let flags = params.u32()?;
        lock(&self.inner).open_stream(sample_type, channels, rate, frames, prefill, flags)?;
        done()
    }

    fn close_stream(&mut self, _: &mut Call<'_>) -> Answer {
        lock(&self.inner).close_stream();
        done()
    }

    fn get_state(&mut self, _: &mut Call<'_>) -> Answer {
        let inner = lock(&self.inner);
        let state =
            if inner.open && !inner.faulted { if inner.engaged { 2 } else { 1 } } else { 0 };
        Out::new().u32(state).reply()
    }

    fn get_gain(&mut self, _: &mut Call<'_>) -> Answer {
        let gain = lock(&self.inner).gain;
        Out::new().f32(gain).reply()
    }

    fn set_gain(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let gain = params.f32()?;
        let _pad = params.u32()?;
        let ramp_ns = params.i64()?;
        if ramp_ns != 0 {
            return Err(NOT_SUPPORTED.into());
        }
        if !gain.is_finite() || !(0.0..=128.0).contains(&gain) {
            return Err(INVALID_ARGUMENT.into());
        }
        lock(&self.inner).gain = gain;
        done()
    }

    fn state_event(&mut self, _: &mut Call<'_>) -> Answer {
        event(self.state_event)
    }

    fn data_event(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let mode = params.u32()?;
        let threshold = params.u32()? as i32;
        lock(&self.inner).set_data_notification(mode, threshold)?;
        event(self.data_event)
    }

    fn release_data_event(&mut self, _: &mut Call<'_>) -> Answer {
        lock(&self.inner).set_data_notification(0, 0)?;
        done()
    }

    fn purge(&mut self, call: &mut Call<'_>) -> Answer {
        let frames = call.params().u32()?;
        let purged = lock(&self.inner).purge(frames)?;
        Out::new().u32(purged).reply()
    }

    fn unsupported(&mut self, _: &mut Call<'_>) -> Answer {
        Err(NOT_SUPPORTED.into())
    }

    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

impl Interface for SysmixStream {
    const NAME: &'static str = "nx2:audsmx:u:stream";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "OpenStream", 24, 0, Self::open),
        real(1, "CloseStream", 0, 0, Self::close_stream),
        real(2, "GetStreamState", 0, 4, Self::get_state),
        real(3, "GetStreamGain", 0, 4, Self::get_gain),
        real(4, "SetStreamGain", 16, 0, Self::set_gain),
        real(5, "AcquireStreamStateChangeEvent", 0, 0, Self::state_event),
        fixed(6, "ReleaseStreamStateChangeEvent", 0, 0, Self::nothing),
        real(7, "AcquireStreamDataEvent", 8, 0, Self::data_event),
        real(8, "ReleaseStreamDataEvent", 0, 0, Self::release_data_event),
        fixed(9, "ClockStream", 8, 0, Self::unsupported),
        fixed(10, "PrimeStream", 4, 0, Self::unsupported),
        real(11, "PurgeStream", 4, 4, Self::purge),
        fixed(12, "RenameStream", 0, 0, Self::nothing),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        lock(&self.state.streams).remove(&self.id);
        lock(&self.inner).close_stream();
        kernel.close_event(self.state_event);
        kernel.close_event(self.data_event);
    }
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::In;

    use super::*;
    use crate::testing::{AT, FakeKernel, Probe, buffer};

    #[derive(Default)]
    struct CaptureOut(Mutex<Vec<i16>>);

    impl SoundOut for CaptureOut {
        fn push(&self, samples: &[i16]) {
            lock(&self.0).extend_from_slice(samples);
        }
        fn queued(&self) -> usize {
            0
        }
        fn period(&self) -> usize {
            240
        }
    }

    #[test]
    fn sysmix_ring_buffer_pumps_pcm_and_purges() {
        let kernel = &mut FakeKernel::new();
        let out = Arc::new(CaptureOut::default());
        let state = SysmixState::new(Some(out.clone()));
        let mut mixer = Probe::new(SoundMixer(state.clone()));
        let mut session: Probe<SysmixSession> = mixer.opens(kernel, 0, &[]);

        // Use AT + 0x1000..AT + 0x6000 (20 KiB) as the guest ring buffer.
        let ring = AT + 0x1000;
        let ring_size = 0x5000u64;
        let req = Out::new().u32(1).u32(0x24).u64(0).u64(ring).u64(ring_size).into_bytes();
        let mut reply = session.call(kernel, 1, &req);
        assert_eq!(reply.result, ResultCode::SUCCESS);
        let id = u32::from_le_bytes(reply.data[..4].try_into().unwrap());
        let mut stream: Probe<SysmixStream> =
            Probe::over(reply.sessions.remove(0), session.journal.clone());

        // OpenStream: PCM16, 2ch, 48000 Hz, 480 frames, prefill 0, flags 0.
        let open_req =
            Out::new().u32(SAMPLE_PCM16).u32(2).u32(48_000).u32(480).u32(0).u32(0).into_bytes();
        stream.gives(kernel, 0, &open_req, &[]);
        stream.gives(kernel, 2, &[], &1u32.to_le_bytes());

        // Acquire data event (mode 2, threshold 240).
        let data_ev = stream.event(kernel, 7, &Out::new().u32(2).u32(240).into_bytes());
        assert!(kernel.is_signalled(data_ev));
        kernel.clear(data_ev);

        // Write 240 stereo PCM16 frames (1000, -1000) into the ring and advance write cursor.
        let mut pcm = Vec::with_capacity(240 * 4);
        for _ in 0..240 {
            pcm.extend_from_slice(&1000i16.to_le_bytes());
            pcm.extend_from_slice(&(-1000i16).to_le_bytes());
        }
        kernel.space.copy_in(VAddr(ring + PAYLOAD_OFFSET), &pcm).unwrap();
        kernel.space.write(VAddr(ring + WRITE_OFFSET), 240u32).unwrap();

        // Engage stream, pump once, verify sound arrived and read cursor advanced to 240.
        kernel.space.write(VAddr(AT), id).unwrap();
        session.gives_with(kernel, 2, &[], &[buffer(0, 4, In, false)], &[]);
        stream.gives(kernel, 2, &[], &2u32.to_le_bytes());
        state.pump_once();
        assert_eq!(kernel.space.read::<u32>(VAddr(ring + READ_OFFSET)), Ok(240));
        assert_eq!(lock(&out.0)[0], 1000);
        assert_eq!(lock(&out.0)[1], -1000);
        assert!(kernel.is_signalled(data_ev));

        // Write 100 more frames, then purge 60 of them.
        kernel.space.write(VAddr(ring + WRITE_OFFSET), 340u32).unwrap();
        stream.gives(kernel, 11, &60u32.to_le_bytes(), &60u32.to_le_bytes());
        assert_eq!(kernel.space.read::<u32>(VAddr(ring + READ_OFFSET)), Ok(300));

        // Disengage, close cleanly.
        session.gives_with(kernel, 3, &[], &[buffer(0, 4, In, false)], &[]);
        stream.gives(kernel, 8, &[], &[]);
        stream.gives(kernel, 1, &[], &[]);
        stream.session.close(kernel);
    }
}
