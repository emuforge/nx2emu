//! `auddmg:u` and `audsmx:u`: Switch 2 virtual audio devices and sysmix streams (after Lichii `nx2_audio_device_manager.h`).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use nx2_kernel::ipc::{EventId, KernelCalls};
use nx2_types::ResultCode;

use crate::framework::{Answer, Call, Command, Events, Interface, Out, done, event, fixed, guess, real};

const NAME_SIZE: usize = 0x100;
const DEVICE_NAME: &str = "AudioVirtualOutput0";
const PHYSICAL_DEVICE_NAME: &str = "AudioTvOutput";
const INPUT_DEVICE_NAME: &str = "AudioVirtualInput0";
const PHYSICAL_INPUT_DEVICE_NAME: &str = "AudioBuiltInMicrophone";
const NOT_SUPPORTED: ResultCode = ResultCode::new(153, 5);

fn copy_name(out: &mut [u8], name: &str) {
    let len = name.len().min(NAME_SIZE - 1).min(out.len());
    out[..len].copy_from_slice(&name.as_bytes()[..len]);
}

/// Shared stream ID counter for `audsmx:u`.
#[derive(Default)]
pub(crate) struct SysmixState {
    next_id: AtomicU32,
}

impl SysmixState {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self { next_id: AtomicU32::new(1) })
    }
}

/// `auddmg:u`: Switch 2 audio virtual device manager service.
pub struct AudioDeviceManager(pub(crate) Arc<SysmixState>);

impl AudioDeviceManager {
    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(VirtualDeviceManager {
            _state: self.0.clone(),
            events: Events::default(),
        })
    }
}

impl Interface for AudioDeviceManager {
    const NAME: &'static str = "auddmg:u";
    const CMIF: &'static [Command<Self>] = &[
        guess(0, "OpenVirtualDeviceManager (guessed)", 0, 0, Self::open),
    ];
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
            1 => matches!(sample_type, 2 | 4) && matches!(channels, 1 | 2 | 6) && rate == 48_000,
            2 => sample_type == 2 && channels == 1 && rate == 48_000,
            _ => false,
        };
        if supported {
            done()
        } else {
            Err(NOT_SUPPORTED.into())
        }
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
        block[0x104..0x108].copy_from_slice(&2u32.to_le_bytes());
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
        call.session(SysmixSession(self.0.clone()))
    }
}

impl Interface for SoundMixer {
    const NAME: &'static str = "audsmx:u";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "OpenUserSession", 0, 0, Self::open),
    ];
}

/// `INx2SysmixUserSession`.
pub struct SysmixSession(Arc<SysmixState>);

impl SysmixSession {
    fn create_stream(&mut self, call: &mut Call<'_>) -> Answer {
        let id = self.0.next_id.fetch_add(1, Ordering::Relaxed);
        let session = SysmixStream {
            state: 0,
            gain: 1.0,
            state_event: None,
            data_event: None,
        };
        let mut reply = call.session(session)?;
        reply.data = Out::new().u32(id).reply()?.data;
        Ok(reply)
    }

    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

impl Interface for SysmixSession {
    const NAME: &'static str = "nx2:audsmx:u:session";
    const CMIF: &'static [Command<Self>] = &[
        real(1, "CreateStream", 32, 4, Self::create_stream),
        fixed(2, "EngageStreams", 0, 0, Self::nothing),
        fixed(3, "DisengageStreams", 0, 0, Self::nothing),
    ];
}

/// `INx2SysmixStreamSession`.
pub struct SysmixStream {
    state: u32,
    gain: f32,
    state_event: Option<EventId>,
    data_event: Option<EventId>,
}

impl SysmixStream {
    fn open(&mut self, _: &mut Call<'_>) -> Answer {
        self.state = 1;
        done()
    }
    fn close_stream(&mut self, _: &mut Call<'_>) -> Answer {
        self.state = 0;
        done()
    }
    fn get_state(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.state).reply()
    }
    fn get_gain(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().f32(self.gain).reply()
    }
    fn set_gain(&mut self, call: &mut Call<'_>) -> Answer {
        self.gain = call.params().f32()?;
        done()
    }
    fn state_event(&mut self, call: &mut Call<'_>) -> Answer {
        let ev = *self.state_event.get_or_insert_with(|| call.kernel.create_event());
        event(ev)
    }
    fn data_event(&mut self, call: &mut Call<'_>) -> Answer {
        let ev = *self.data_event.get_or_insert_with(|| {
            let e = call.kernel.create_event();
            call.kernel.signal(e);
            e
        });
        event(ev)
    }
    fn purge(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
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
        fixed(0, "OpenStream", 24, 0, Self::open),
        fixed(1, "CloseStream", 0, 0, Self::close_stream),
        real(2, "GetStreamState", 0, 4, Self::get_state),
        real(3, "GetStreamGain", 0, 4, Self::get_gain),
        fixed(4, "SetStreamGain", 16, 0, Self::set_gain),
        real(5, "AcquireStreamStateChangeEvent", 0, 0, Self::state_event),
        fixed(6, "ReleaseStreamStateChangeEvent", 0, 0, Self::nothing),
        real(7, "AcquireStreamDataEvent", 8, 0, Self::data_event),
        fixed(8, "ReleaseStreamDataEvent", 0, 0, Self::nothing),
        fixed(9, "ClockStream", 8, 0, Self::unsupported),
        fixed(10, "PrimeStream", 4, 0, Self::unsupported),
        fixed(11, "PurgeStream", 4, 4, Self::purge),
        fixed(12, "RenameStream", 0, 0, Self::nothing),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        if let Some(e) = self.state_event.take() {
            kernel.close_event(e);
        }
        if let Some(e) = self.data_event.take() {
            kernel.close_event(e);
        }
    }
}
