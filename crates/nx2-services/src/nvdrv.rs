//! The driver's devices, which a Switch 2 game reaches through 1402 of the graphics server.
//!
//! A game opens a device by its path and sends it calls (`ioctl`), whose number has the device's group, the call, and the
//! bytes of its parameters. The parameters come back changed. A call that nothing answers is logged once, stops a strict
//! machine, and has the driver's "not implemented" as its result.

use std::collections::BTreeMap;
use std::sync::Arc;

use nx2_gpu::{GpuPort, SpaceId};
use nx2_kernel::ipc::{Give, KernelCalls, Reply};

use crate::framework::{Answer, Call, Command, Events, Interface, Out, done, fixed, named, real};
use crate::spaces::{END, Spaces};

/// The driver's own results.
mod codes {
    pub const OK: u32 = 0;
    pub const NOT_IMPLEMENTED: u32 = 1;
    pub const BAD_PARAMETER: u32 = 4;
    pub const BAD_STATE: u32 = 8;
    pub const BAD_VALUE: u32 = 0xb;
    pub const CANNOT_OPEN: u32 = 0x3_0003;
}

/// A device that is open.
enum Device {
    /// `/dev/nvhost-ctrl-gpu`: what the graphics processor is.
    Processor,
    /// `/dev/nvhost-as-gpu`: one address space.
    Space(Option<SpaceId>),
}

/// The driver's server, with the commands of `nvdrv` in the older form.
pub struct DriverSession {
    spaces: Arc<Spaces>,
    devices: BTreeMap<u32, Device>,
    next: u32,
    events: Events<(u32, u32)>,
}

/// The parameters of a call, and a second buffer that some calls fill.
struct Data {
    parameters: Vec<u8>,
    extra: Vec<u8>,
}

impl Data {
    fn word(&self, at: usize) -> Result<u32, u32> {
        let part = self.parameters.get(at..at + 4).ok_or(codes::BAD_PARAMETER)?;
        Ok(u32::from_le_bytes(part.try_into().expect("four bytes")))
    }
    fn long(&self, at: usize) -> Result<u64, u32> {
        Ok(u64::from(self.word(at)?) | u64::from(self.word(at + 4)?) << 32)
    }
    fn put(&mut self, at: usize, words: &[u32]) -> Result<(), u32> {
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
/// rest is Lichii's: partly from the first Switch, and partly guessed.
fn characteristics() -> [u32; 0x34] {
    let mut words = [0; 0x34];
    let flags: u64 = 0x55
        | 1 << 8 // Channels in groups.
        | 1 << 22 // More than one context in a group.
        | 1 << 26 // Syncpoints at graphics addresses.
        | 1 << 34 // Mappings that change their kind.
        | 1 << 35 // Sparse mappings.
        | 0x1f << 40; // All engines.
    let known: [(usize, &[u32]); 6] = [
        // Chip 17E, its revision, clusters, second-level cache, units of a cluster, bus and page sizes.
        (0, &[0x170, 0xe, 0xa1, 1, 0x4_0000, 0, 0, 0, 6, 0x20, 0x2_0000, 0x2_0000, 0x1b, 0x3_0000]),
        // Its clusters, the versions of its shader units, their warps, and the bits of an address.
        (14, &[1, 0x808, 0x808, 0x80, 40]),
        (20, &[flags as u32, (flags >> 32) as u32]),
        // Classes: 2D, 3D, compute, command lists, copies from the list, copies.
        (22, &[0x902d, 0xc797, 0xc7c0, 0xc56f, 0xa140, 0xc7b5]),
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

/// The bits of the largest address space.
const MOST_BITS: u32 = 49;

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
            path => {
                let path: String = path.chars().take(64).filter(|c| !c.is_control()).collect();
                call.journal.missing(format!("the driver has no device {path:?}"))?;
                return Out::new().u32(u32::MAX).u32(codes::CANNOT_OPEN).reply();
            }
        };
        let number = self.next;
        self.next += 1;
        self.devices.insert(number, device);
        Out::new().u32(number).u32(codes::OK).reply()
    }

    fn close_device(&mut self, call: &mut Call<'_>) -> Answer {
        let device = self.devices.remove(&call.params().u32()?);
        if let Some(Device::Space(Some(space))) = device {
            self.spaces.destroy(space);
        }
        Out::new().u32(if device.is_some() { codes::OK } else { codes::NOT_IMPLEMENTED }).reply()
    }

    /// The driver is ready from the start.
    fn initialize(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(codes::OK).reply()
    }

    fn event(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (number, which) = (params.u32()?, params.u32()?);
        if matches!((self.devices.get(&number), which), (Some(Device::Processor), 1 | 2)) {
            // Errors of the processor (1), and one that is not known. Neither comes yet.
            let event = self.events.get((number, which), call.kernel).0;
            return Ok(Reply { copies: vec![Give::Event(event)], ..Reply::with([0; 4]) });
        }
        call.journal.missing(format!("the driver has no event {which} for this device"))?;
        Out::new().u32(codes::BAD_PARAMETER).reply()
    }

    /// `Ioctl` and `Ioctl3`, which is the same with a second buffer that is filled.
    fn ioctl(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (number, ioctl) = (params.u32()?, params.u32()?);
        let (size, comes_back) = (call.output_size(0).min(LARGEST), ioctl >> 31 != 0);
        // A call without parameters has no buffer.
        let mut parameters = if call.input_size(0) == 0 { Vec::new() } else { call.read(0)? };
        parameters.resize(parameters.len().max(size), 0);
        let extra = if call.request.command == 12 { call.output_size(1).min(LARGEST) } else { 0 };
        let mut data = Data { parameters, extra: vec![0; extra] };
        let result = match self.devices.get_mut(&number) {
            None => Some(Err(codes::NOT_IMPLEMENTED)),
            Some(Device::Processor) => processor(&*self.spaces.gpu, ioctl as u16, &mut data),
            Some(Device::Space(space)) => {
                address_space(&self.spaces, space, ioctl as u16, &mut data)
            }
        };
        let Some(result) = result else {
            let (group, number) = (char::from((ioctl >> 8) as u8), ioctl & 0xff);
            call.journal.missing(format!("driver call {group:?} {number:#x} ({ioctl:#010x})"))?;
            return Out::new().u32(codes::NOT_IMPLEMENTED).reply();
        };
        if comes_back && result.is_ok() {
            if size != 0 {
                call.write(0, &data.parameters[..size])?;
            }
            if extra != 0 {
                call.write(1, &data.extra)?;
            }
        }
        Out::new().u32(result.err().unwrap_or(codes::OK)).reply()
    }

    fn margin(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

/// Bytes that a call's number can say for its parameters, and more than any second buffer has.
const LARGEST: usize = 0x1_0000;

/// A call and the group it belongs to, as the low half of its number.
const fn call(group: u8, number: u8) -> u16 {
    (group as u16) << 8 | number as u16
}

/// What a device says, or `None` when it does not know the call.
type Said = Option<Result<(), u32>>;

fn processor(gpu: &dyn GpuPort, ioctl: u16, data: &mut Data) -> Said {
    /// Calls of `/dev/nvhost-ctrl-gpu`.
    const DEPTH_CONTEXT_SIZE: u16 = call(b'G', 0x1);
    const DEPTH_INFO: u16 = call(b'G', 0x2);
    const CHARACTERISTICS: u16 = call(b'G', 0x5);
    const UNITS: u16 = call(b'G', 0x6);
    const SHADER_UNITS: u16 = call(b'G', 0x13);
    const CLEAR_SLOTS: u16 = call(b'G', 0x14);
    const TIME: u16 = call(b'G', 0x1c);
    const ENGINES: u16 = call(b'G', 0x1f);
    Some(match ioctl {
        DEPTH_CONTEXT_SIZE => data.put(0, &[1]),
        DEPTH_INFO => data.put(0, &[0x20, 0x20, 0x400, 0x800, 0x20, 0x20, 0xc0, 0x20, 0x40, 0x10]),
        CHARACTERISTICS => {
            let words = characteristics();
            data.put_extra(&words);
            // Its size, and an address that must not be 0.
            data.put(0, &[words.len() as u32 * 4, 0, 1, 0])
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

fn address_space(
    spaces: &Spaces,
    space: &mut Option<SpaceId>,
    ioctl: u16,
    data: &mut Data,
) -> Said {
    /// Calls of `/dev/nvhost-as-gpu`.
    const ALLOCATE: u16 = call(b'A', 0x9);
    (ioctl == ALLOCATE).then(|| {
        let bits = space_bits(data)?;
        if space.is_some() {
            return Err(codes::BAD_STATE);
        }
        *space = Some(spaces.create(bits));
        Ok(())
    })
}

/// The bits of the address space that a game asks for.
fn space_bits(data: &Data) -> Result<u32, u32> {
    let (big_page, end) = (data.word(8)?, data.long(24)?);
    if !matches!(big_page, 0 | 0x1_0000 | 0x2_0000) || end > 1 << MOST_BITS {
        return Err(codes::BAD_VALUE);
    }
    // The graphics server's part can reach further than the driver asks for.
    Ok(end.max(END).next_power_of_two().trailing_zeros())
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
        named(11, "Ioctl2"),
        real(12, "Ioctl3", 8, 4, Self::ioctl),
        fixed(13, "SetGraphicsFirmwareMemoryMarginEnabled", 0, 0, Self::margin),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        for device in std::mem::take(&mut self.devices).into_values() {
            if let Device::Space(Some(space)) = device {
                self.spaces.destroy(space);
            }
        }
        self.events.close(kernel);
    }
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::{In, Out as Write};
    use nx2_kernel::ipc::{Outcome, Protocol, Request};
    use nx2_types::{ResultCode, VAddr};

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

        // Too few parameters, and nothing is written.
        let short = send(d, kernel, (1, 0x8028_4702), &[0; 9], 0);
        assert_eq!(short, (codes::BAD_PARAMETER, vec![0xeeee_eeee; 9], vec![]));
        assert_eq!(send(d, kernel, (9, 0x8008_4714), &[0; 2], 0).0, codes::NOT_IMPLEMENTED);
        for _ in 0..2 {
            let unknown = send(d, kernel, (1, 0xc004_47aa), &[5], 0);
            assert_eq!(unknown, (codes::NOT_IMPLEMENTED, vec![0xeeee_eeee], vec![]));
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
        for (big_page, end) in [(0x3000, 0), (0, 1 << 50)] {
            let result = send(d, kernel, (1, 0x4028_4109), &allocate(big_page, end), 0).0;
            assert_eq!(result, codes::BAD_VALUE);
        }
        assert_eq!(send(d, kernel, (1, 0x4018_4109), &[0; 6], 0).0, codes::BAD_PARAMETER);
        for (number, (end, bits)) in
            (2..).zip([(1 << 49, 49), (1 << 41, 41), (0x80_0000_0000, 40), (0, 40)])
        {
            device(d, kernel, "/dev/nvhost-as-gpu");
            for result in [codes::OK, codes::BAD_STATE] {
                let words = allocate(0x1_0000, end);
                assert_eq!(send(d, kernel, (number, 0x4028_4109), &words, 0).0, result);
            }
            assert_eq!(gpu.spaces().len(), usize::from(number) - 1);
            assert_eq!(gpu.spaces().last().map(|(_, bits)| *bits), Some(bits));
        }
        d.gives(kernel, 2, &[2, 0, 0, 0], &[0; 4]);
        d.gives(kernel, 2, &[2, 0, 0, 0], &[1, 0, 0, 0]);
        assert_eq!(gpu.spaces().len(), 3);
        d.session.close(kernel);
        assert!(gpu.spaces().is_empty());
    }

    #[test]
    fn devices_and_events() {
        let kernel = &mut FakeKernel::new();
        let mut driver = session();
        let refused = device(&mut driver, kernel, "/dev/none");
        assert_eq!(refused, [0xff, 0xff, 0xff, 0xff, 3, 0, 3, 0]);
        device(&mut driver, kernel, "/dev/nvhost-ctrl-gpu");
        let reply = driver.full(kernel, 4, &[1, 0, 0, 0, 1, 0, 0, 0], &[], &[]);
        assert_eq!((reply.data, reply.copies.len()), (vec![0; 4], 1));
        driver.gives(kernel, 4, &[1, 0, 0, 0, 3, 0, 0, 0], &[4, 0, 0, 0]);
        driver.gives(kernel, 4, &[7, 0, 0, 0, 1, 0, 0, 0], &[4, 0, 0, 0]);
        driver.gives(kernel, 3, &[], &[0; 4]);
        driver.gives(kernel, 13, &[1], &[]);
        driver.gives(kernel, 2, &[1, 0, 0, 0], &[0; 4]);
        driver.gives(kernel, 1, &[1, 0, 0, 0, 0, 0, 0, 0], &[1, 0, 0, 0]);
        driver.gives(kernel, 12, &[1, 0, 0, 0, 0, 0, 0, 0], &[1, 0, 0, 0]);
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
