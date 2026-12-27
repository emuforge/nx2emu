//! `/dev/nvhost-gpu`: a channel, which takes command lists for the graphics processor.
//!
//! The layouts are the reference, which has them from the first Switch. What a game of the Switch 2 sends of them is in a
//! recording of its driver's calls.

use std::sync::{Arc, Mutex};

use nx2_gpu::SpaceId;
use nx2_kernel::ipc::Signal;
use nx2_mem::PhysicalMemory;
use nx2_types::{Clock, Fence};

use crate::framework::Journal;
use crate::nvdrv::{Data, Said, call, codes};
use crate::saves::lock;
use crate::spaces::Spaces;

/// The classes of a channel: 2D, 3D, compute, command lists, copies from the list, copies.
pub(crate) const CLASSES: [u32; 6] = [0x902d, 0xc797, 0xc7c0, 0xc56f, 0xa140, 0xc7b5];
/// How far one command list can raise the channel's syncpoint. The limit is ours: every step is done one by one.
const MOST_STEPS: u32 = 0x1000;
/// Entries of a command list that can be handed in at a time.
const MOST_ENTRIES: usize = 0x1_0000;

/// Where the game wants to read of an error: a memory's handle, and the offset in it.
type Notifier = Arc<Mutex<Option<(u32, u64)>>>;

pub(crate) struct Channel {
    spaces: Arc<Spaces>,
    /// The graphics processor's number for it, and its address space, once it has one.
    bound: Option<(u32, SpaceId)>,
    syncpoint: u32,
    /// The value that the syncpoint has when all that was handed in is done.
    goal: u32,
    has_list: bool,
    classes: Vec<u32>,
    client_data: [u32; 2],
    notifier: Notifier,
}

impl Channel {
    pub fn new(spaces: Arc<Spaces>) -> Result<Self, u32> {
        let syncpoints = spaces.gpu.syncpoints();
        let syncpoint = syncpoints.allocate().ok_or(codes::NO_RESOURCE)?;
        Ok(Self {
            goal: syncpoints.value(syncpoint),
            spaces,
            bound: None,
            syncpoint,
            has_list: false,
            classes: Vec::new(),
            client_data: [0; 2],
            notifier: Notifier::default(),
        })
    }

    /// Gives it its address space. `error` is signalled when a command list does something that is not allowed.
    pub fn bind(
        &mut self,
        space: SpaceId,
        error: Arc<dyn Signal>,
        memory: PhysicalMemory,
        clock: Arc<dyn Clock>,
    ) -> Result<(), u32> {
        if self.bound.is_some() {
            return Err(codes::BAD_STATE);
        }
        let channel = self.spaces.gpu.open_channel(space);
        self.bound = Some((channel, space));
        let (spaces, notifier) = (self.spaces.clone(), self.notifier.clone());
        let tell = move || {
            if let Some((handle, offset)) = *lock(&notifier) {
                // The time, then an error of the graphics engine (13, a guess), and that this is new.
                let time = (u128::from(clock.ticks()) * 1_000_000_000
                    / u128::from(nx2_types::COUNTER_HZ)) as u64;
                let words = [time as u32, (time >> 32) as u32, 13, 0xffff_0000];
                spaces.write(&memory, handle, offset, &words);
            }
            error.signal();
        };
        self.spaces.gpu.on_channel_error(channel, Box::new(tell));
        Ok(())
    }

    /// Gives it back. Its syncpoint is free once all of its work is done.
    pub fn close(self) {
        let (syncpoints, id) = (self.spaces.gpu.syncpoints(), self.syncpoint);
        match self.bound {
            Some((channel, space)) => {
                self.spaces.gpu.close_channel(channel);
                self.spaces.gpu.after(space, Box::new(move || syncpoints.free(id)));
            }
            None => syncpoints.free(id),
        }
    }

    pub fn ioctl(&mut self, ioctl: u16, data: &mut Data, journal: &Journal) -> Said {
        const TIMEOUT: u16 = call(b'H', 0x3);
        const CLASS: u16 = call(b'H', 0x9);
        const DEPTH_BUFFER: u16 = call(b'H', 0xb);
        const NOTIFIER: u16 = call(b'H', 0xc);
        const PRIORITY: u16 = call(b'H', 0xd);
        const ERROR: u16 = call(b'H', 0x16);
        const LIST: u16 = call(b'H', 0x1a);
        const SUBMIT: u16 = call(b'H', 0x1b);
        const TIME_SLICE: u16 = call(b'H', 0x1d);
        const WATCHDOG_OR_1F: u16 = call(b'H', 0x1f);
        const FIRST_CALL: u16 = call(b'H', 0x20);
        const SET_CLIENT_DATA: u16 = call(b'G', 0x14);
        const CLIENT_DATA: u16 = call(b'G', 0x15);
        Some(match ioctl {
            // How long and in which turn it works, and where the context keeps its depth tiles, change nothing here.
            TIMEOUT => data.word(0).map(|_| ()),
            DEPTH_BUFFER => data.word(12).map(|_| ()),
            PRIORITY => data.word(0).and_then(|priority| match priority {
                0x32 | 0x64 | 0x96 => Ok(()),
                _ => Err(codes::BAD_PARAMETER),
            }),
            TIME_SLICE => data.word(0).and_then(|time| match time {
                1000..=5000 => Ok(()),
                _ => Err(codes::BAD_PARAMETER),
            }),
            WATCHDOG_OR_1F => data.long(0).map(|value| {
                journal.once(format!("channel call 'H' 0x1f with {value:#x} is not understood"));
            }),
            FIRST_CALL => data.word(0).map(|value| {
                journal.once(format!("channel call 'H' 0x20 with {value:#x} is not understood"));
            }),
            // The kind of the error, then 31 words about it (switchbrew.org, NV services). 0 is none: `nx2-gpu` stops no
            // channel. A game asks when a fence takes too long.
            ERROR => {
                journal.once("a game asks for the error of a channel, and there is none".into());
                data.put(0, &[0; 32])
            }
            CLASS => self.class(data),
            NOTIFIER => self.set_notifier(data),
            LIST => self.make_list(data),
            SUBMIT if data.has_list => self.submit(data, journal),
            SET_CLIENT_DATA => {
                data.word(0).and_then(|a| Ok([a, data.word(4)?])).map(|d| self.client_data = d)
            }
            CLIENT_DATA => data.put(0, &self.client_data),
            _ => return None,
        })
    }

    fn class(&mut self, data: &Data) -> Result<(), u32> {
        let (raw_class, _object) = (data.word(0)?, data.long(8)?);
        // Map Ampere / Turing aliases and class 0 onto the canonical channel engine classes
        // (upstream `nvhost_gpu.cpp:310-335`).
        let class = match raw_class {
            0xc797 | 0xc697 | 0xc597 => 0xc797,
            0xc7c0 | 0xc6c0 | 0xc5c0 => 0xc7c0,
            0xc7b5 | 0xc6b5 | 0xc5b5 => 0xc7b5,
            0xc56f | 0xc76f => 0xc56f,
            0x902d | 0xa140 => raw_class,
            0 => CLASSES
                .into_iter()
                .find(|c| !self.classes.contains(c))
                .ok_or(codes::THERE_ALREADY)?,
            _ => return Err(codes::BAD_PARAMETER),
        };
        if self.classes.contains(&class) {
            return Err(codes::THERE_ALREADY);
        }
        self.classes.push(class);
        Ok(())
    }

    fn set_notifier(&mut self, data: &Data) -> Result<(), u32> {
        let (offset, size, handle) = (data.long(0)?, data.long(8)?, data.word(16)?);
        let place = (size != 0).then_some((handle, offset));
        if place.is_some() && (size < 16 || !self.spaces.has(handle, offset, size)) {
            return Err(codes::BAD_PARAMETER);
        }
        *lock(&self.notifier) = place;
        Ok(())
    }

    fn fence(&self) -> [u32; 2] {
        [self.syncpoint, self.goal]
    }

    /// The channel's list of command lists. It says how many it takes, and gets the fence of the work so far.
    fn make_list(&mut self, data: &mut Data) -> Result<(), u32> {
        if self.has_list {
            return Err(codes::THERE_ALREADY);
        }
        data.put(12, &self.fence())?;
        self.has_list = true;
        Ok(())
    }

    /// The parameters are an address (not used, as the entries come with the call), their number, flags and a fence. The fence
    /// comes back as the one of this work.
    fn submit(&mut self, data: &mut Data, journal: &Journal) -> Result<(), u32> {
        const WAIT: u32 = 1;
        const RAISE: u32 = 1 << 1;
        /// The fence's value is how far this work raises the syncpoint.
        const RAISE_BY: u32 = 1 << 8;
        /// The format of the entries, and whether the raise waits for the work, which it always does here.
        const UNDERSTOOD: u32 = 1 << 2 | 1 << 4 | WAIT | RAISE | RAISE_BY;

        let (count, flags) = (data.word(8)? as usize, data.word(12)?);
        let given = Fence { id: data.word(16)?, value: data.word(20)? };
        if flags & !UNDERSTOOD != 0 {
            journal.once(format!("a command list has flags that are not understood: {flags:#x}"));
        }
        if flags & WAIT != 0 && flags & RAISE_BY != 0 {
            return Err(codes::BAD_PARAMETER);
        }
        let mut steps = if flags & RAISE != 0 { 2 } else { 0 };
        if flags & RAISE_BY != 0 {
            steps += given.value.min(MOST_STEPS + 1);
        }
        let entries = data.list.as_chunks::<8>().0.get(..count);
        let Some(entries) = entries.filter(|_| count <= MOST_ENTRIES && steps <= MOST_STEPS) else {
            journal.once(format!("a command list is refused: {count} entries, {steps} steps"));
            return Err(codes::BAD_SIZE);
        };
        let entries: Vec<_> = entries.iter().map(|entry| u64::from_le_bytes(*entry)).collect();
        let (channel, _) = self.bound.filter(|_| self.has_list).ok_or(codes::BAD_STATE)?;
        let syncpoints = self.spaces.gpu.syncpoints();
        let wait =
            (flags & WAIT != 0 && !given.reached(syncpoints.value(given.id))).then_some(given);
        let wait = wait.as_slice();
        // The lists do not raise the syncpoint themselves: the driver does it after them.
        let raise = [(self.syncpoint, steps)];
        let raise = if steps == 0 { &[][..] } else { &raise };
        self.spaces.gpu.submit(channel, &entries, wait, raise).map_err(|_| codes::BAD_STATE)?;
        self.goal = self.goal.wrapping_add(steps);
        let fence = self.fence();
        data.put(12, &[0, fence[0], fence[1]])
    }
}
