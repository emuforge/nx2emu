//! The driver's devices, which a Switch 2 game reaches through 1402 of the graphics server.
//!
//! A game opens a device by its path and sends it calls (`ioctl`), whose number has the device's group, the call, and the
//! bytes of its parameters. The parameters come back changed. A call that nothing answers is logged once, stops a strict
//! machine, and has the driver's "not implemented" as its result.

use std::collections::BTreeMap;
use std::sync::Arc;

use nx2_gpu::{GpuPort, SpaceId};
use nx2_kernel::ipc::{Give, KernelCalls, Reply};
use nx2_types::GpuVa;

use crate::channel::{CLASSES, Channel};
use crate::framework::{Answer, Call, Command, Events, Interface, Out, done, fixed, named, real};
use crate::spaces::{END, FIRST, Spaces};

/// The driver's own results.
pub(crate) mod codes {
    pub const OK: u32 = 0;
    pub const NOT_IMPLEMENTED: u32 = 1;
    pub const BAD_PARAMETER: u32 = 4;
    pub const BAD_STATE: u32 = 8;
    pub const BAD_SIZE: u32 = 0xa;
    pub const BAD_VALUE: u32 = 0xb;
    pub const THERE_ALREADY: u32 = 0xd;
    pub const NO_RESOURCE: u32 = 0xf;
}

/// A device that is open.
enum Device {
    /// `/dev/nvhost-ctrl-gpu`: what the graphics processor is.
    Processor,
    /// `/dev/nvhost-as-gpu`: one address space.
    Space(Option<Space>),
    /// `/dev/nvhost-tsg-gpu`: channels that take turns together. Here every channel works on its own.
    Group,
    /// `/dev/nvhost-gpu`.
    Channel(Box<Channel>),
    /// `/dev/nvhost-ctrl`: syncpoints and their events.
    Control,
    /// Unknown Switch 2 `/dev/*` device stubbed in non-strict mode (upstream `nx2_stub_device`).
    Stub(String),
}

/// An address space of the driver.
struct Space {
    id: SpaceId,
    bits: u32,
    regions: [Region; 2],
}

/// Pages of one size, from an address on.
#[derive(Clone, Copy)]
struct Region {
    start: u64,
    page: u32,
    end: u64,
}

impl Region {
    /// The address, the size of a page, nothing, and the number of pages.
    fn words(self) -> [u32; 6] {
        let pages = (self.end - self.start) / u64::from(self.page);
        let [start, pages] = [self.start, pages].map(|v| [v as u32, (v >> 32) as u32]);
        [start[0], start[1], self.page, 0, pages[0], pages[1]]
    }
}

/// The driver's server, with the commands of `nvdrv` in the older form.
pub struct DriverSession {
    spaces: Arc<Spaces>,
    devices: BTreeMap<u32, Device>,
    next: u32,
    events: Events<(u32, u32)>,
}

/// The parameters of a call, a second buffer that some calls fill, and one that some calls read.
pub(crate) struct Data {
    parameters: Vec<u8>,
    extra: Vec<u8>,
    pub list: Vec<u8>,
    pub has_list: bool,
}

impl Data {
    pub fn word(&self, at: usize) -> Result<u32, u32> {
        let part = self.parameters.get(at..at + 4).ok_or(codes::BAD_PARAMETER)?;
        Ok(u32::from_le_bytes(part.try_into().expect("four bytes")))
    }
    pub fn long(&self, at: usize) -> Result<u64, u32> {
        Ok(u64::from(self.word(at)?) | u64::from(self.word(at + 4)?) << 32)
    }
    pub fn put(&mut self, at: usize, words: &[u32]) -> Result<(), u32> {
        let place = self.parameters.get_mut(at..at + words.len() * 4);
        let place = place.ok_or(codes::BAD_PARAMETER)?;
        for (to, word) in place.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *to = word.to_le_bytes();
        }
        Ok(())
    }
    /// Fills the second buffer as far as it goes.
    fn put_extra(&mut self, words: &[u32]) {
        for (to, from) in self.extra.iter_mut().zip(words.iter().flat_map(|w| w.to_le_bytes())) {
            *to = from;
        }
    }
}

/// What a Switch 2 driver is told about the processor, in words. The chip and the classes are what the driver accepts. The
/// rest is the reference: partly from the first Switch, and partly guessed.
fn characteristics() -> [u32; 0x34] {
    let mut words = [0; 0x34];
    let flags: u64 = 0x55
        | 1 << 8 // Channels in groups.
        | 1 << 22 // More than one context in a group.
        | 1 << 26 // A page with the values of the syncpoints.
        | 1 << 34 // Mappings that change their kind.
        | 1 << 35 // Sparse mappings.
        | 0x1f << 40; // All engines.
    let known: [(usize, &[u32]); 6] = [
        // Chip 17E, its revision, clusters, second-level cache, units of a cluster, bus and page sizes.
        (0, &[0x170, 0xe, 0xa1, 1, 0x4_0000, 0, 0, 0, 6, 0x20, 0x2_0000, 0x2_0000, 0x1b, 0x3_0000]),
        // Its clusters, the versions of its shader units, their warps, and the bits of an address.
        (14, &[1, 0x808, 0x808, 0x80, 40]),
        (20, &[flags as u32, (flags >> 32) as u32]),
        (22, &CLASSES),
        // Nine versions of the driver's interface in 16 bits each, clusters, and a mask of its cache.
        (28, &[0x40_0040, 0x40_0040, 0x40_0040, 0x40_0040, 0x40, 1, 0x2_1d70]),
        // Contexts in a group, and how graphics and compute work can be interrupted.
        (45, &[64, 3, 7]),
    ];
    for (at, values) in known {
        words[at..at + values.len()].copy_from_slice(values);
    }
    words[36..38].copy_from_slice(&[0x3130_6167, 0x66]); // "ga10f"
    words
}

/// Where the largest address space ends that a game can ask for, in bits.
const MOST_BITS: u32 = 48;
/// Bytes for big pages, when the game gives no place for them. As in the upstream reference.
const BIG_PART: u64 = 4 << 30;

impl DriverSession {
    pub(crate) fn new(spaces: Arc<Spaces>) -> Self {
        Self { spaces, devices: BTreeMap::new(), next: 1, events: Events::default() }
    }

    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        let raw = call.read(0)?;
        let path = String::from_utf8_lossy(raw.split(|b| *b == 0).next().unwrap_or_default());
        let device = match &*path {
            "/dev/nvhost-ctrl-gpu" => Device::Processor,
            "/dev/nvhost-as-gpu" => Device::Space(None),
            "/dev/nvhost-tsg-gpu" => Device::Group,
            "/dev/nvhost-ctrl" => Device::Control,
            "/dev/nvhost-gpu" => match Channel::new(self.spaces.clone()) {
                Ok(channel) => Device::Channel(Box::new(channel)),
                Err(code) => return Out::new().u32(u32::MAX).u32(code).reply(),
            },
            path => {
                let path: String = path.chars().take(64).filter(|c| !c.is_control()).collect();
                call.journal.missing(format!("the driver has no device {path:?}"))?;
                Device::Stub(path)
            }
        };
        let number = self.next;
        self.next += 1;
        self.devices.insert(number, device);
        Out::new().u32(number).u32(codes::OK).reply()
    }

    fn close_device(&mut self, call: &mut Call<'_>) -> Answer {
        let number = call.params().u32()?;
        let device = self.devices.remove(&number);
        let result = if device.is_some() { codes::OK } else { codes::NOT_IMPLEMENTED };
        self.end(device);
        self.events.close_some(call.kernel, |(owner, _)| *owner == number);
        Out::new().u32(result).reply()
    }

    fn end(&self, device: Option<Device>) {
        match device {
            Some(Device::Space(Some(space))) => self.spaces.destroy(space.id),
            Some(Device::Channel(channel)) => channel.close(),
            _ => {}
        }
    }

    /// The driver is ready from the start.
    fn initialize(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(codes::OK).reply()
    }

    fn event(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (number, which) = (params.u32()?, params.u32()?);
        let known = match self.devices.get(&number) {
            // Errors of the processor (1), and one that is not known. Neither comes yet.
            Some(Device::Processor) => matches!(which, 1 | 2),
            // Two for debuggers, an error of the channel, or any Switch 2 channel event on demand
            // (upstream `nvhost_gpu.cpp:693-701`).
            Some(Device::Channel(_)) if matches!(which, 1..=3) => true,
            Some(Device::Channel(_)) => {
                call.journal
                    .once(format!("event {which} of a channel is not understood, and never comes"));
                true
            }
            Some(Device::Stub(path)) => {
                call.journal.once(format!(
                    "stub driver device {path:?} event {which} is not understood, and never comes"
                ));
                true
            }
            _ => false,
        };
        if known {
            let event = self.events.get((number, which), call.kernel).0;
            return Ok(Reply { copies: vec![Give::Event(event)], ..Reply::with([0; 4]) });
        }
        call.journal.missing(format!("the driver has no event {which} for this device"))?;
        Out::new().u32(codes::BAD_PARAMETER).reply()
    }

    /// `Ioctl`, and the same with a second buffer that is read (`Ioctl2`) or filled (`Ioctl3`).
    fn ioctl(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (number, ioctl) = (params.u32()?, params.u32()?);
        let (size, comes_back) = (call.output_size(0).min(LARGEST), ioctl >> 31 != 0);
        // A call without parameters has no buffer.
        let mut parameters = if call.input_size(0) == 0 { Vec::new() } else { call.read(0)? };
        parameters.resize(parameters.len().max(size), 0);
        let extra = if call.request.command == 12 { call.output_size(1).min(LARGEST) } else { 0 };
        let has_list = call.request.command == 11;
        let list = if has_list { call.read(1)? } else { Vec::new() };
        let mut data = Data { parameters, extra: vec![0; extra], list, has_list };
        let result = match self.devices.get_mut(&number) {
            Some(Device::Space(Some(space))) if ioctl as u16 == BIND => {
                let space = space.id;
                Some(self.bind(space, &data, call))
            }
            Some(Device::Group) => self.group(ioctl as u16, &data, call),
            Some(Device::Channel(channel)) => channel.ioctl(ioctl as u16, &mut data, call.journal),
            Some(Device::Control | Device::Stub(_)) => None,
            None => Some(Err(codes::NOT_IMPLEMENTED)),
            Some(Device::Processor) => processor(&*self.spaces.gpu, ioctl as u16, &mut data),
            Some(Device::Space(space)) => {
                address_space(&self.spaces, space, ioctl as u16, &mut data)
            }
        };
        let result = match result {
            Some(result) => result,
            None => {
                // The upstream reference `nx2_stub_device.h`, `nvhost_gpu.cpp`, `nvhost_ctrl_gpu.cpp`: log unknown
                // Switch 2 ioctls once (stopping in strict mode) and reply OK with zeroed outputs.
                let (group, cmd) = (char::from((ioctl >> 8) as u8), ioctl & 0xff);
                call.journal.missing(format!("driver call {group:?} {cmd:#x} ({ioctl:#010x})"))?;
                data.parameters.fill(0);
                data.extra.fill(0);
                Ok(())
            }
        };
        if comes_back && result.is_ok() {
            if let Some(known) = known_size(ioctl as u16) {
                data.parameters.iter_mut().skip(known).for_each(|byte| *byte = 0);
            }
            if size != 0 {
                call.write(0, &data.parameters[..size])?;
            }
            if extra != 0 {
                call.write(1, &data.extra)?;
            }
        }
        Out::new().u32(result.err().unwrap_or(codes::OK)).reply()
    }

    /// Gives a channel its address space.
    fn bind(&mut self, space: SpaceId, data: &Data, call: &mut Call<'_>) -> Result<(), u32> {
        let number = data.word(0)?;
        let Some(Device::Channel(channel)) = self.devices.get_mut(&number) else {
            return Err(codes::BAD_PARAMETER);
        };
        let event = self.events.get((number, 3), call.kernel).0;
        let (error, clock) = (call.kernel.signaller(event), call.kernel.clock().clone());
        channel.bind(space, error, call.memory().memory().clone(), clock)
    }

    /// Calls of `/dev/nvhost-tsg-gpu`. Their meaning is from the public header of the Linux driver.
    fn group(&self, ioctl: u16, data: &Data, call: &Call<'_>) -> Said {
        const ADD_CHANNEL: u16 = self::call(b'T', 0xb);
        const TURNS: u16 = self::call(b'T', 0x8);
        const GROUP_2: u16 = self::call(b'T', 0x2);
        Some(match ioctl {
            // The channel, its context in the group, and 16 bytes that are not used.
            ADD_CHANNEL => data.word(20).and_then(|_| match self.devices.get(&data.word(0)?) {
                Some(Device::Channel(_)) => Ok(()),
                _ => Err(codes::BAD_PARAMETER),
            }),
            // In the header it is how often the group has its turn. Its size is another one there.
            TURNS => data.word(0).map(|value| {
                call.journal.once(format!("group call 'T' 0x8 with {value:#x} does nothing"));
            }),
            GROUP_2 => data.word(0).map(|value| {
                call.journal.once(format!("group call 'T' 0x2 with {value:#x} does nothing"));
            }),
            _ => return None,
        })
    }

    fn margin(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

/// The bytes of the parameters that are known, for calls that give something back. Zeros are behind them, as in the upstream reference.
fn known_size(ioctl: u16) -> Option<usize> {
    Some(match ioctl.to_be_bytes() {
        [b'G', 0x1] => 4,
        [b'G', 0x13..=0x15] => 8,
        [b'G', 0x1c | 0x1f] | [b'A', 0xb] | [b'H', 0x9 | 0xb] => 16,
        [b'G', 0x6] | [b'H', 0xc | 0x1b] => 24,
        [b'H', 0x1a] => 32,
        [b'G', 0x2] | [b'A', 0x9] => 40,
        [b'A', 0x8] => 64,
        _ => return None,
    })
}

/// Bytes that a call's number can say for its parameters, and more than any second buffer has.
const LARGEST: usize = 0x1_0000;

/// A call and the group it belongs to, as the low half of its number.
pub(crate) const fn call(group: u8, number: u8) -> u16 {
    (group as u16) << 8 | number as u16
}

/// What a device says, or `None` when it does not know the call.
pub(crate) type Said = Option<Result<(), u32>>;

fn processor(gpu: &dyn GpuPort, ioctl: u16, data: &mut Data) -> Said {
    /// Calls of `/dev/nvhost-ctrl-gpu`.
    const DEPTH_CONTEXT_SIZE: u16 = call(b'G', 0x1);
    const DEPTH_INFO: u16 = call(b'G', 0x2);
    const CHARACTERISTICS: u16 = call(b'G', 0x5);
    const UNITS: u16 = call(b'G', 0x6);
    const SHADER_UNITS: u16 = call(b'G', 0x13);
    const SET_CLEAR_SLOT: u16 = call(b'G', 0x3);
    const CLEAR_SLOTS: u16 = call(b'G', 0x14);
    const TIME: u16 = call(b'G', 0x1c);
    const ENGINES: u16 = call(b'G', 0x1f);
    Some(match ioctl {
        DEPTH_CONTEXT_SIZE => data.put(0, &[1]),
        DEPTH_INFO => data.put(0, &[0x20, 0x20, 0x400, 0x800, 0x20, 0x20, 0xc0, 0x20, 0x40, 0x10]),
        CHARACTERISTICS => {
            let words = characteristics();
            data.put_extra(&words);
            // Its size, and an address that must not be 0. A game leaves room for the block behind them, too. the upstream reference puts only
            // the older console's part there, and zeros.
            let mut all = vec![words.len() as u32 * 4, 0, 1, 0];
            all.extend(&words[..0x28]);
            all.resize((data.parameters.len() / 4).max(4), 0);
            data.put(0, &all)
        }
        UNITS => data.word(0).and_then(|size| {
            let mask = if size == 0 { data.word(16)? } else { 3 };
            data.put_extra(&[mask]);
            data.put(16, &[mask])
        }),
        // A pair for each shader unit: its cluster, and its place there with two units each.
        SHADER_UNITS => {
            for (unit, pair) in data.extra.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                *pair = [0, (unit / 2) as u8];
            }
            Ok(())
        }
        CLEAR_SLOTS => data.put(0, &[7, 1]),
        // A color (1) or a depth (2) that clears quickly. All clears are the same here.
        SET_CLEAR_SLOT => data.word(40).and_then(|kind| match kind {
            1 | 2 => Ok(()),
            _ => Err(codes::BAD_PARAMETER),
        }),
        TIME => {
            let time = gpu.time();
            data.put(0, &[time as u32, (time >> 32) as u32])
        }
        // Graphics on run list 0, and copies on 1. The first call only asks for the size.
        ENGINES => {
            let engines = [0, 0, 0, 0, 2, 0, 1, 0];
            data.put_extra(&engines);
            data.put(0, &[engines.len() as u32 * 4])
        }
        _ => return None,
    })
}

/// Gives a channel its address space. A call of `/dev/nvhost-as-gpu`.
const BIND: u16 = call(b'A', 0x1);

fn address_space(spaces: &Spaces, space: &mut Option<Space>, ioctl: u16, data: &mut Data) -> Said {
    /// Calls of `/dev/nvhost-as-gpu`.
    const REGIONS: u16 = call(b'A', 0x8);
    const ALLOCATE: u16 = call(b'A', 0x9);
    const SYNCPOINT_PAGE: u16 = call(b'A', 0xb);
    Some(match (ioctl, space) {
        (ALLOCATE, space) => regions(data).and_then(|(bits, regions)| {
            if space.is_some() {
                return Err(codes::BAD_STATE);
            }
            *space = Some(Space { id: spaces.create(bits), bits, regions });
            Ok(())
        }),
        (BIND | REGIONS | SYNCPOINT_PAGE, None) => Err(codes::BAD_STATE),
        // Both regions, after the parameters and in the second buffer.
        (REGIONS, Some(space)) => {
            let words = space.regions.map(Region::words).concat();
            data.put_extra(&words);
            data.put(8, &[words.len() as u32 * 4]).and_then(|()| data.put(16, &words))
        }
        // The last page of the space has the values of all syncpoints: its address, the bytes of each, and how many.
        (SYNCPOINT_PAGE, Some(space)) => {
            let at = (1_u64 << space.bits) - 0x1000;
            let said = data.put(0, &[at as u32, (at >> 32) as u32, 4, nx2_gpu::SYNCPOINTS]);
            if said.is_ok() {
                spaces.gpu.map_syncpoints(space.id, GpuVa(at));
            }
            said
        }
        _ => return None,
    })
}

/// The bits of the address space that a game asks for, and its parts with small and with big pages. A 0 leaves the choice to
/// the driver. Without a place for big pages, they are behind the small ones.
fn regions(data: &Data) -> Result<(u32, [Region; 2]), u32> {
    let page = match data.word(8)? {
        0 => 0x2_0000,
        page @ (0x1_0000 | 0x2_0000) => page,
        _ => return Err(codes::BAD_VALUE),
    };
    let (start, end, split) = (data.long(16)?, data.long(24)?, data.long(32)?);
    let start = if start == 0 { FIRST } else { start };
    let end = if end == 0 { END } else { end };
    if end > 1 << MOST_BITS {
        return Err(codes::BAD_VALUE);
    }
    let (split, end) = if split == 0 { (end, end + BIG_PART) } else { (split, end) };
    let even = [split, end].iter().all(|at| at.is_multiple_of(u64::from(page)));
    if !(start < split && split <= end && start.is_multiple_of(0x1000) && even) {
        return Err(codes::BAD_VALUE);
    }
    // The graphics server's part can reach further than the driver asks for. The page of syncpoints is behind both.
    let bits = (end.max(END) + 0x1000).next_power_of_two().trailing_zeros();
    let small = Region { start, page: 0x1000, end: split };
    Ok((bits, [small, Region { start: split, page, end }]))
}

impl Interface for DriverSession {
    const NAME: &'static str = "graphics driver server";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "Open", 0, 8, Self::open),
        real(1, "Ioctl", 8, 4, Self::ioctl),
        real(2, "Close", 4, 4, Self::close_device),
        fixed(3, "Initialize", 0, 4, Self::initialize),
        real(4, "QueryEvent", 8, 4, Self::event),
        named(5, "MapSharedMem"),
        named(6, "GetStatus"),
        named(7, "SetAruidForTest"),
        named(8, "SetAruid"),
        named(9, "DumpGraphicsMemoryInfo"),
        named(10, "InitializeDevtools"),
        real(11, "Ioctl2", 8, 4, Self::ioctl),
        real(12, "Ioctl3", 8, 4, Self::ioctl),
        fixed(13, "SetGraphicsFirmwareMemoryMarginEnabled", 0, 0, Self::margin),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        for device in std::mem::take(&mut self.devices).into_values() {
            self.end(Some(device));
        }
        self.events.close(kernel);
    }
}

#[cfg(test)]
mod tests {
    use nx2_gpu::Syncpoints as _;
    use nx2_kernel::ipc::Direction::{In, Out as Write};
    use nx2_kernel::ipc::{Outcome, Protocol, Request};
    use nx2_types::{Fence, PAddr, ResultCode, VAddr};

    use super::*;
    use crate::framework::{Journal, open};
    use crate::testing::{AT, FakeGpu, FakeKernel, Probe, buffer, memory};

    fn session() -> Probe<DriverSession> {
        Probe::new(DriverSession::new(Arc::new(Spaces::new(Arc::new(FakeGpu::default())))))
    }

    /// Opens a device, and returns its number and the result.
    fn device(driver: &mut Probe<DriverSession>, kernel: &mut FakeKernel, path: &str) -> [u8; 8] {
        let raw = [path.as_bytes(), b"\0"].concat();
        kernel.space.copy_in(VAddr(AT), &raw).expect("mapped");
        let from = [buffer(0, raw.len() as u64, In, false)];
        driver.full(kernel, 0, &[], &from, &[]).data.try_into().expect("two words")
    }

    /// Sends a call, and returns the result with both buffers.
    fn send(
        driver: &mut Probe<DriverSession>,
        kernel: &mut FakeKernel,
        (device, ioctl): (u8, u32),
        parameters: &[u32],
        extra: usize,
    ) -> (u32, Vec<u32>, Vec<u32>) {
        let raw: Vec<u8> = parameters.iter().flat_map(|w| w.to_le_bytes()).collect();
        kernel.space.copy_in(VAddr(AT), &raw).expect("mapped");
        kernel.space.copy_in(VAddr(AT + 0x1000), &[0xee; 0x1000]).expect("mapped");
        let size = raw.len() as u64;
        let mut buffers = vec![buffer(0, size, In, false), buffer(0x1000, size, Write, false)];
        if extra != 0 {
            buffers.push(buffer(0x1800, extra as u64, Write, false));
        }
        let request = [&[device, 0, 0, 0], &ioctl.to_le_bytes()[..]].concat();
        let command = if extra == 0 { 1 } else { 12 };
        let reply = driver.full(kernel, command, &request, &buffers, &[]);
        assert_eq!(reply.result, ResultCode::SUCCESS);
        let words = |data: Vec<u8>| {
            data.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect::<Vec<_>>()
        };
        let result = words(reply.data)[0];
        (result, words(memory(kernel, 0x1000, raw.len())), words(memory(kernel, 0x1800, extra)))
    }

    #[test]
    fn the_processor() {
        let kernel = &mut FakeKernel::new();
        let mut driver = session();
        assert_eq!(device(&mut driver, kernel, "/dev/nvhost-ctrl-gpu"), [1, 0, 0, 0, 0, 0, 0, 0]);
        let d = &mut driver;

        let (result, sizes, all) = send(d, kernel, (1, 0xc010_4705), &[0xd0, 0, 9, 9], 0xd0);
        assert_eq!((result, &sizes[..]), (0, &[0xd0, 0, 1, 0][..]));
        // The driver looks for these: the chip, the shader units' version, the classes, and the chip's name.
        assert_eq!((all[0] | all[1], all[15], all[16]), (0x17e, 0x808, 0x808));
        assert_eq!(all[23..26], [0xc797, 0xc7c0, 0xc56f]);
        assert_eq!((all[20], all[21]), (0x0440_0155, 0x1f0c));
        assert_eq!((all[36], all[37]), (0x3130_6167, 0x66));
        assert_eq!(all[45..], [64, 3, 7, 0, 0, 0, 0]);

        // The recorded game has room for the block in the parameters as well.
        let (result, inside, again) = send(d, kernel, (1, 0xc0e0_4705), &[0xd0; 0x38], 0xd0);
        assert_eq!((result, &inside[..4], again), (0, &[0xd0, 0, 1, 0][..], all.clone()));
        assert_eq!((&inside[4..0x2c], &inside[0x2c..]), (&all[..0x28], &[0; 12][..]));

        // Zeros are behind what is known, and not what the game left there.
        let (result, time, _) = send(d, kernel, (1, 0x8020_471c), &[0xd0; 8], 0);
        assert_eq!((result, &time[4..]), (0, &[0; 4][..]));
        let (result, _, engines) = send(d, kernel, (1, 0xc010_471f), &[0x20, 0, 0, 0], 0x40);
        assert_eq!((result, &engines[..9]), (0, &[0, 0, 0, 0, 2, 0, 1, 0, 0][..]));
        assert_eq!(send(d, kernel, (1, 0xc010_471f), &[0; 4], 0).1, [0x20, 0, 0, 0]);
        let (_, masks, mask) = send(d, kernel, (1, 0xc018_4706), &[4, 0, 0, 0, 0, 0], 4);
        assert_eq!((masks[4], mask[0]), (3, 3));
        assert_eq!(send(d, kernel, (1, 0xc008_4713), &[0; 2], 8).2, [0, 0x0100_0100]);
        assert_eq!(send(d, kernel, (1, 0x8004_4701), &[0], 0).1, [1]);
        assert_eq!(send(d, kernel, (1, 0x8028_4702), &[0; 10], 0).1[2..4], [0x400, 0x800]);
        assert_eq!(send(d, kernel, (1, 0x8008_4714), &[0; 2], 0).1, [7, 1]);
        assert_eq!(send(d, kernel, (1, 0x8008_471c), &[0; 2], 0).1, [0x5678_9abc, 0x1234]);

        for (kind, code) in [(1, codes::OK), (0, codes::BAD_PARAMETER)] {
            let mut color = [0; 11];
            color[10] = kind;
            assert_eq!(send(d, kernel, (1, 0x402c_4703), &color, 0).0, code);
        }

        // Too few parameters, and nothing is written.
        let short = send(d, kernel, (1, 0x8028_4702), &[0; 9], 0);
        assert_eq!(short, (codes::BAD_PARAMETER, vec![0xeeee_eeee; 9], vec![]));
        assert_eq!(send(d, kernel, (9, 0x8008_4714), &[0; 2], 0).0, codes::NOT_IMPLEMENTED);
        // Unknown Switch 2 ioctls succeed with zeroed output and log once (upstream parity).
        for _ in 0..2 {
            let unknown = send(d, kernel, (1, 0xc004_47aa), &[5], 0);
            assert_eq!(unknown, (codes::OK, vec![0], vec![]));
        }
        assert_eq!(d.journal.take_lines(), ["driver call 'G' 0xaa (0xc00447aa)"]);
    }

    #[test]
    fn an_address_space_that_is_asked_for() {
        let kernel = &mut FakeKernel::new();
        let gpu = Arc::new(FakeGpu::default());
        let mut driver = Probe::new(DriverSession::new(Arc::new(Spaces::new(gpu.clone()))));
        let d = &mut driver;
        device(d, kernel, "/dev/nvhost-as-gpu");
        let allocate = |big_page: u32, end: u64| {
            [5, 0, big_page, 0, 0x800_0000, 0, end as u32, (end >> 32) as u32, 0, 0]
        };
        for ioctl in [0x4004_4101, 0x8010_410b, 0xc040_4108] {
            assert_eq!(send(d, kernel, (1, ioctl), &[0; 16], 0).0, codes::BAD_STATE);
        }
        for (big_page, end) in [(0x3000, 0), (0, 1 << 49), (0, 0x700_0000)] {
            let result = send(d, kernel, (1, 0x4028_4109), &allocate(big_page, end), 0).0;
            assert_eq!(result, codes::BAD_VALUE);
        }
        assert_eq!(send(d, kernel, (1, 0x4018_4109), &[0; 6], 0).0, codes::BAD_PARAMETER);
        for (number, (end, bits)) in
            (2..).zip([(1 << 48, 49), (1 << 41, 42), (0x80_0000_0000, 40), (0, 40)])
        {
            device(d, kernel, "/dev/nvhost-as-gpu");
            for result in [codes::OK, codes::BAD_STATE] {
                let words = allocate(0x1_0000, end);
                assert_eq!(send(d, kernel, (number, 0x4028_4109), &words, 0).0, result);
            }
            assert_eq!(gpu.spaces().len(), usize::from(number) - 1);
            assert_eq!(gpu.spaces().last().map(|(_, bits)| *bits), Some(bits));
        }
        // The page of syncpoint values is where nothing else can be: over the game's part, and over both regions.
        let (id, bits) = gpu.spaces()[0];
        let page = send(d, kernel, (2, 0x8010_410b), &[0; 4], 0).1;
        assert_eq!(page, [0xffff_f000, 0x1_ffff, 4, 192]);
        assert_eq!(gpu.syncpoint_page(id), Some((1 << bits) - 0x1000));
        d.gives(kernel, 2, &[2, 0, 0, 0], &[0; 4]);
        d.gives(kernel, 2, &[2, 0, 0, 0], &[1, 0, 0, 0]);
        assert_eq!(gpu.spaces().len(), 3);
        d.session.close(kernel);
        assert!(gpu.spaces().is_empty());
    }

    /// The split and the size of big pages are 0 in what the recorded game sends.
    #[test]
    fn the_regions_of_an_address_space() {
        let kernel = &mut FakeKernel::new();
        let mut driver = session();
        let d = &mut driver;
        for (number, (big_page, split), small, big) in [
            (1, (0, 0), [0xc0_0000_0000, 0xbff_8000], [0xc0_0000_0000, 0x2_0000, 0x8000]),
            (2, (0x1_0000, 4), [4 << 32, 0x3f_8000], [4 << 32, 0x1_0000, 0xbc_0000]),
        ] {
            device(d, kernel, "/dev/nvhost-as-gpu");
            let words = [5, 0, big_page, 0, 0x800_0000, 0, 0, 0xc0, 0, split];
            assert_eq!(send(d, kernel, (number, 0x4028_4109), &words, 0).0, codes::OK);
            let words = |v: u64| [v as u32, (v >> 32) as u32];
            assert_eq!(small[0], big[0]);
            let expected = [
                [0x800_0000, 0],
                [0x1000, 0],
                words(small[1]),
                words(big[0]),
                [big[1] as u32, 0],
                words(big[2]),
            ]
            .concat();
            let (result, inside, _) = send(d, kernel, (number, 0xc040_4108), &[0; 16], 0);
            assert_eq!((result, inside[2], &inside[4..]), (codes::OK, 48, &expected[..]));
            assert_eq!(send(d, kernel, (number, 0xc040_4108), &[0; 16], 48).2, expected);
        }
    }

    /// Hands in a command list, and returns the result, the flags and the fence.
    fn submit(
        driver: &mut Probe<DriverSession>,
        kernel: &mut FakeKernel,
        channel: u8,
        entries: &[u64],
        (flags, fence): (u32, [u32; 2]),
    ) -> (u32, Vec<u32>) {
        let raw: Vec<u8> = entries.iter().flat_map(|e| e.to_le_bytes()).collect();
        let head = [0, 0, entries.len() as u32, flags, fence[0], fence[1]].map(u32::to_le_bytes);
        kernel.space.copy_in(VAddr(AT), &head.concat()).expect("mapped");
        kernel.space.copy_in(VAddr(AT + 0x100), &raw).expect("mapped");
        let buffers = [
            buffer(0, 24, In, false),
            buffer(0x100, raw.len() as u64, In, false),
            buffer(0x1000, 24, Write, false),
        ];
        let request = [channel, 0, 0, 0, 0x1b, 0x48, 0x18, 0xc0];
        let reply = driver.full(kernel, 11, &request, &buffers, &[]);
        let result = u32::from_le_bytes(reply.data.try_into().expect("a word"));
        let out = memory(kernel, 0x100c, 12);
        (result, out.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect())
    }

    /// The calls of a recorded game's start, in its order, up to its first command lists.
    #[test]
    fn a_channel_from_its_start_to_its_end() {
        let kernel = &mut FakeKernel::new();
        let gpu = Arc::new(FakeGpu::default());
        let spaces = Arc::new(Spaces::new(gpu.clone()));
        let notes = crate::spaces::pieces(&kernel.space, AT + 0x4000, AT + 0x4fff).expect("mapped");
        let notes = spaces.add_memory(notes, Arc::new(())).expect("there is room");
        let mut driver = Probe::new(DriverSession::new(spaces));
        let d = &mut driver;
        for path in ["/dev/nvhost-as-gpu", "/dev/nvhost-tsg-gpu", "/dev/nvhost-gpu"] {
            device(d, kernel, path);
        }
        let ok = |(result, words, _): (u32, Vec<u32>, Vec<u32>)| {
            assert_eq!(result, codes::OK);
            words
        };
        ok(send(d, kernel, (1, 0x4028_4109), &[5, 0, 0, 0, 0x800_0000, 0, 0, 0xc0, 0, 0], 0));
        let list = [1, 0, 2, 0, 0, 0];
        assert_eq!(submit(d, kernel, 3, &[1], (4, [0; 2])).0, codes::BAD_STATE);
        ok(send(d, kernel, (3, 0x4004_4820), &[0], 0));
        ok(send(d, kernel, (1, 0x4004_4101), &[3], 0));
        assert_eq!(send(d, kernel, (1, 0x4004_4101), &[3], 0).0, codes::BAD_STATE);
        assert_eq!(send(d, kernel, (1, 0x4004_4101), &[2], 0).0, codes::BAD_PARAMETER);
        assert_eq!(ok(send(d, kernel, (2, 0xc018_540b), &[3, 0, 0, 0, 0, 0], 0))[0], 3);
        assert_eq!(send(d, kernel, (2, 0xc018_540b), &list, 0).0, codes::BAD_PARAMETER);
        assert_eq!(submit(d, kernel, 3, &[1], (4, [0; 2])).0, codes::BAD_STATE);
        let made = ok(send(d, kernel, (3, 0xc020_481a), &[0x2_0000, 0, 2, 9, 9, 0, 0, 0], 0));
        assert_eq!(made[3..5], [1, 0], "the fence of nothing");
        assert_eq!(send(d, kernel, (3, 0xc020_481a), &[0; 8], 0).0, codes::THERE_ALREADY);
        for (class, code) in
            [(0xc797, codes::OK), (0xc797, codes::THERE_ALREADY), (0xb197, codes::BAD_PARAMETER)]
        {
            assert_eq!(send(d, kernel, (3, 0xc010_4809), &[class, 0, 0, 0], 0).0, code);
        }
        for event in [3, 7] {
            let reply = d.full(kernel, 4, &[3, 0, 0, 0, event, 0, 0, 0], &[], &[]);
            assert_eq!((reply.data, reply.copies.len()), (vec![0; 4], 1));
        }
        ok(send(d, kernel, (3, 0xc018_480c), &[0x20, 0, 0x100, 0, notes, 0], 0));
        for bad in [[0, 0, 0x1001, 0, notes, 0], [0, 0, 0x1000, 0, 77, 0]] {
            assert_eq!(send(d, kernel, (3, 0xc018_480c), &bad, 0).0, codes::BAD_PARAMETER);
        }
        ok(send(d, kernel, (3, 0x4008_4714), &[5, 6], 0));
        assert_eq!(ok(send(d, kernel, (3, 0x8008_4715), &[0; 2], 0)), [5, 6]);
        ok(send(d, kernel, (3, 0x4004_4803), &[1000], 0));
        assert_eq!(ok(send(d, kernel, (3, 0x8080_4816), &[7; 32], 0)), [0; 32]);
        ok(send(d, kernel, (2, 0xc004_5408), &[1], 0));
        ok(send(d, kernel, (3, 0xc010_480b), &[0, 0x21, 2, 0], 0));

        // A list that raises nothing, then one that raises by two.
        assert_eq!(submit(d, kernel, 3, &[10, 11, 12], (0x104, [0, 0])), (0, vec![0, 1, 0]));
        assert_eq!(submit(d, kernel, 3, &[13], (0x104, [0, 2])), (0, vec![0, 1, 2]));
        let value = || gpu.counters.value(1);
        assert_eq!(value(), 0, "the work is not done yet");
        let (space, _) = gpu.spaces()[0];
        gpu.work(space);
        assert_eq!(value(), 2);
        // One waits for a fence that is not reached, and one for a fence that is.
        assert_eq!(submit(d, kernel, 3, &[14], (3, [9, 1])), (0, vec![0, 1, 4]));
        assert_eq!(submit(d, kernel, 3, &[15], (1, [1, 2])), (0, vec![0, 1, 4]));
        let lists = gpu.channel(0, |c| std::mem::take(&mut c.lists));
        let fence = Fence { id: 9, value: 1 };
        let expected = [
            (vec![10, 11, 12], vec![]),
            (vec![13], vec![]),
            (vec![14], vec![fence]),
            (vec![15], vec![]),
        ];
        assert_eq!(lists, expected);
        for (flags, by) in [(0x101, 1), (0x104, 0x1001), (0x104, u32::MAX)] {
            assert_ne!(submit(d, kernel, 3, &[1], (flags, [0, by])).0, codes::OK);
        }
        assert!(gpu.channel(0, |c| c.lists.is_empty()));

        // An error is in the game's memory when its event comes.
        let reply = d.full(kernel, 4, &[3, 0, 0, 0, 3, 0, 0, 0], &[], &[]);
        let Give::Event(event) = reply.copies[0] else { panic!("an event") };
        kernel.seconds_pass(5);
        let main = kernel.space.memory().clone();
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let look = seen.clone();
        kernel.on_signal(
            event,
            Box::new(move || {
                *look.lock().expect("no test failed") =
                    vec![main.read::<u64>(PAddr(0x4020)), main.read(PAddr(0x4028))];
            }),
        );
        let error = gpu.channel(0, |c| c.error.take()).expect("somebody listens");
        error();
        assert_eq!(*seen.lock().expect("no test failed"), [5_000_000_000, 0xffff_0000_0000_000d]);

        // The syncpoint is free once the work is done.
        d.gives(kernel, 2, &[3, 0, 0, 0], &[0; 4]);
        assert!(!gpu.channel(0, |c| c.open));
        assert_eq!((gpu.counters.taken(), kernel.events()), (1, 0));
        gpu.work(space);
        assert_eq!((gpu.counters.taken(), value()), (0, 4));
        // One that never had a space.
        device(d, kernel, "/dev/nvhost-gpu");
        assert_eq!(gpu.counters.taken(), 1);
        d.session.close(kernel);
        assert_eq!(gpu.counters.taken(), 0);
    }

    #[test]
    fn devices_and_events() {
        let kernel = &mut FakeKernel::new();
        let mut driver = session();
        // Unknown Switch 2 devices open as logged stubs in non-strict mode (upstream `nx2_stub_device`).
        let stub = device(&mut driver, kernel, "/dev/none");
        assert_eq!(stub, [1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            send(&mut driver, kernel, (1, 0xc004_47bb), &[7], 0),
            (codes::OK, vec![0], vec![])
        );
        let proc_fd = device(&mut driver, kernel, "/dev/nvhost-ctrl-gpu");
        assert_eq!(proc_fd, [2, 0, 0, 0, 0, 0, 0, 0]);
        let reply = driver.full(kernel, 4, &[2, 0, 0, 0, 1, 0, 0, 0], &[], &[]);
        assert_eq!((reply.data, reply.copies.len()), (vec![0; 4], 1));
        driver.gives(kernel, 4, &[2, 0, 0, 0, 3, 0, 0, 0], &[4, 0, 0, 0]);
        driver.gives(kernel, 4, &[7, 0, 0, 0, 1, 0, 0, 0], &[4, 0, 0, 0]);
        driver.gives(kernel, 3, &[], &[0; 4]);
        driver.gives(kernel, 13, &[1], &[]);
        driver.gives(kernel, 2, &[2, 0, 0, 0], &[0; 4]);
        driver.gives(kernel, 1, &[2, 0, 0, 0, 0, 0, 0, 0], &[1, 0, 0, 0]);
        let empty = [buffer(0, 0, In, false), buffer(0, 0, In, false)];
        driver.gives_with(kernel, 11, &[2, 0, 0, 0, 0, 0, 0, 0], &empty, &[1, 0, 0, 0]);
        driver.gives(kernel, 12, &[2, 0, 0, 0, 0, 0, 0, 0], &[1, 0, 0, 0]);
        driver.session.close(kernel);
        assert_eq!(kernel.events(), 0);
        driver.all_tried(kernel);
    }

    #[test]
    fn an_unknown_device_stops_a_strict_console() {
        let kernel = &mut FakeKernel::new();
        kernel.space.copy_in(VAddr(AT), b"/dev/none").expect("mapped");
        let driver = DriverSession::new(Arc::new(Spaces::new(Arc::new(FakeGpu::default()))));
        let request = Request {
            protocol: Protocol::Cmif,
            command: 0,
            data: &[],
            copied: &[],
            moved: &[],
            objects: &[],
            buffers: &[buffer(0, 9, In, false)],
            pid: None,
        };
        let outcome = open(driver, &Journal::new(true)).request(&request, kernel);
        assert!(matches!(outcome, Outcome::Stop(why) if why.contains("/dev/none")));
    }
}
