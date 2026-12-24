//! Runs a recording: puts its snapshot back, then does what was recorded, in order.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::io::Read;

use nx2_mem::PhysicalMemory;
use nx2_types::{Fence, GpuVa, PAddr};

use crate::classes::Class;
use crate::gpu::{Counts, Gpu};
use crate::port::SYNCPOINTS;
use crate::space::{Memory, Space};
use crate::trace::{BlobName, Record, TraceError, TraceLayer, TraceReader};

/// Gigabytes of memory for each of the layouts that a recording can name. The last is that of a Switch 2, with 2 more
/// that Lichii keeps for its own graphics service.
const LAYOUTS: [u64; 5] = [4, 6, 8, 10, 14];

/// What happened up to a present.
#[derive(Clone, Debug)]
pub struct Shown {
    /// The number of the present, from 1.
    pub number: u32,
    /// The images.
    pub layers: Vec<TraceLayer>,
    /// What was done since the present before.
    pub counts: Counts,
    /// All its fences were reached when it came.
    pub ready: bool,
}

/// Runs a recording.
pub struct Replay {
    /// The graphics processor.
    pub gpu: Gpu,
    /// How many records there were of each kind.
    pub records: [u64; Record::NAMES.len()],
    /// How many records were part of the snapshot.
    pub snapshot: u64,
    blobs: HashMap<BlobName, Vec<u8>>,
    /// Presents whose fences are not reached.
    waiting: VecDeque<(u32, Vec<Fence>)>,
    before: Counts,
    presents: u32,
    restored: bool,
    /// Channels that the snapshot has a state for.
    with_state: BTreeSet<i32>,
}

impl Replay {
    /// One that has read nothing yet. With `strict` it stops at the first thing that is not understood.
    #[must_use]
    pub fn new(strict: bool) -> Self {
        Self {
            gpu: Self::gpu(LAYOUTS[4], strict),
            records: Default::default(),
            snapshot: 0,
            blobs: HashMap::new(),
            waiting: VecDeque::new(),
            before: Counts::default(),
            presents: 0,
            restored: false,
            with_state: BTreeSet::new(),
        }
    }

    fn gpu(gigabytes: u64, strict: bool) -> Gpu {
        let physical = PhysicalMemory::new(gigabytes << 30);
        let mut gpu =
            Gpu::new(Memory { physical, device: Some(Space::default()) }, SYNCPOINTS as usize);
        gpu.shared.strict = strict;
        gpu
    }

    /// Runs all of a recording. `shown` is called for each present.
    ///
    /// # Errors
    /// When the file cannot be read, or something in it cannot be right.
    pub fn run<R: Read>(
        &mut self,
        trace: &mut TraceReader<R>,
        mut shown: impl FnMut(&Shown),
    ) -> Result<(), String> {
        loop {
            let record = trace.next_record().map_err(|why: TraceError| why.to_string())?;
            let Some(record) = record else { return Ok(()) };
            if let Some(present) = self.record(record)? {
                shown(&present);
            }
            if let Some(what) = &self.gpu.shared.stopped {
                return Err(format!("stopped after {} presents at {what}", self.presents));
            }
        }
    }

    fn record(&mut self, record: Record) -> Result<Option<Shown>, String> {
        let shared = &mut self.gpu.shared;
        self.snapshot += u64::from(!self.restored);
        let kind = match record {
            Record::Config(text) => {
                // The one number that is needed. The rest of the text is for people.
                let name = "\"memory_layout\":";
                let digit =
                    text.split(name).nth(1).and_then(|rest| rest.trim_start().chars().next());
                let layout = digit.and_then(|digit| digit.to_digit(10));
                if let Some(layout) = layout {
                    let size = LAYOUTS.get(layout as usize).ok_or("an unknown memory layout")?;
                    self.gpu = Self::gpu(*size, shared.strict);
                }
                1
            }
            Record::AddressSpace { id, .. } => {
                shared.spaces.insert(id, Space::default());
                2
            }
            Record::Map { space, kind, at, device, size, sparse } => {
                let space = shared.spaces.get_mut(&space).ok_or("a mapping without its space")?;
                match sparse {
                    true => space.map_sparse(GpuVa(at), size),
                    false => space.map(GpuVa(at), device, size, kind as u8),
                }
                3
            }
            Record::Unmap { space, at, size } => {
                let space = shared.spaces.get_mut(&space).ok_or("a mapping without its space")?;
                space.unmap(GpuVa(at), size);
                4
            }
            Record::DeviceMap { device, physical, size } => {
                let space = shared.memory.device.as_mut().expect("a replay has one");
                space.map(GpuVa(device), physical, size, 0);
                5
            }
            Record::DeviceUnmap { device, size } => {
                let space = shared.memory.device.as_mut().expect("a replay has one");
                space.unmap(GpuVa(device), size);
                6
            }
            Record::Channel { id, space } => {
                self.gpu.open(id, space);
                7
            }
            Record::State { kind, channel, data } => {
                self.gpu.restore(kind, channel, &data)?;
                self.with_state.insert(channel);
                8
            }
            Record::Blob { name, data } => {
                self.blobs.insert(name, data);
                9
            }
            Record::Memory { physical, size, name } => {
                let blob =
                    self.blobs.get(&name).ok_or("memory whose contents were not recorded")?;
                if blob.len() as u64 != size
                    || !shared.memory.physical.contains(PAddr(physical), size)
                {
                    return Err(format!(
                        "{size:#x} bytes of memory at {physical:#x} with contents of {:#x}",
                        blob.len()
                    ));
                }
                shared.memory.physical.copy_in(PAddr(physical), blob);
                10
            }
            Record::SnapshotEnd => {
                self.restored = true;
                // Recordings that Lichii makes itself have no state, and send to 3D without binding it.
                for (id, channel) in &mut self.gpu.channels {
                    if !self.with_state.contains(id) {
                        channel.bind(0, Class::Threed);
                    }
                }
                11
            }
            Record::Submit(submit) => {
                if !self.gpu.submit(submit) {
                    return Err("a submit for a channel that there is not".into());
                }
                self.settle();
                12
            }
            Record::Present { layers, fences, .. } => {
                self.records[13] += 1;
                self.presents += 1;
                let fence =
                    |(id, value): (i32, u32)| Some(Fence { id: id.try_into().ok()?, value });
                self.waiting
                    .push_back((self.presents, fences.into_iter().filter_map(fence).collect()));
                self.settle();
                let counts = self.gpu.shared.counts;
                let shown = Shown {
                    number: self.presents,
                    layers,
                    counts: counts - self.before,
                    ready: self.waiting.is_empty(),
                };
                self.before = counts;
                return Ok(Some(shown));
            }
            // Written when a channel goes on. This finds that out itself.
            Record::Resume { .. } => 14,
            Record::End => {
                self.settle();
                15
            }
        };
        self.records[kind] += 1;
        Ok(None)
    }

    /// Runs what can run, and lets go of the presents that are ready, in their order.
    fn settle(&mut self) {
        self.gpu.run();
        let values = &self.gpu.shared.syncpoints;
        let reached = |fence: &Fence| {
            values.get(fence.id as usize).is_some_and(|value| fence.reached(*value))
        };
        while self.waiting.front().is_some_and(|(_, fences)| fences.iter().all(reached)) {
            self.waiting.pop_front();
        }
    }

    /// The numbers of the presents that never became ready.
    pub fn waiting(&self) -> impl Iterator<Item = u32> {
        self.waiting.iter().map(|(number, _)| *number)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::tests::{bytes, make};

    const AT: u64 = 0x10_0000;

    fn list(words: &[u32]) -> (Vec<u8>, u64) {
        (bytes(words, &[]), (words.len() as u64) << 42)
    }

    /// Two channels. The first waits for a value that the second writes after the first present.
    fn records() -> Vec<(u32, Vec<u8>)> {
        let release = |how| [1 << 29 | 5 << 16 | 0x17, AT as u32 + 0x800, 0, 1, 0, how];
        let (mut first, _) = list(&release(0));
        first.extend(bytes(&[4 << 29 | 1 << 16 | 0x674, 4 << 29 | (5 << 8 | 1) << 16 | 0x1d], &[]));
        let (second, second_size) = list(&release(1));
        let blob = |name: u8, data: &[u8]| (9, [vec![name; 16], data.to_vec()].concat());
        let memory = |at: u64, size: usize, name: u8| {
            (10, [bytes(&[], &[at, size as u64]), vec![name; 16]].concat())
        };
        // Lists of which nothing was copied.
        let submit = |channel: u32, entry: u64| (12, bytes(&[channel, 1, 0, 0], &[0, 0, entry]));
        let present = || (13, bytes(&[9, 0, 0, 1, 5, 1], &[]));
        vec![
            (1, b"{\"memory_layout\": 0}".to_vec()),
            (2, bytes(&[1, 40], &[0, 0])),
            // Graphics address to device address to memory.
            (3, bytes(&[1, 0], &[AT, 0x5000_0000, 0x1000, 0])),
            (5, bytes(&[], &[0x5000_0000, 0x7000, 0x1000])),
            (7, bytes(&[1, 1], &[0])),
            (7, bytes(&[2, 1], &[0])),
            blob(1, &first),
            memory(0x7000, first.len(), 1),
            (11, vec![]),
            submit(1, AT | (first.len() as u64 / 4) << 42),
            present(),
            blob(2, &second),
            memory(0x7100, second.len(), 2),
            submit(2, (AT + 0x100) | second_size),
            present(),
            (15, vec![]),
        ]
    }

    fn run(records: &[(u32, Vec<u8>)]) -> (Replay, Result<(), String>, Vec<Shown>) {
        let (mut replay, mut shown) = (Replay::new(false), Vec::new());
        let file = make(2, records);
        let mut trace = TraceReader::new(&file[..]).unwrap();
        let result = replay.run(&mut trace, |present| shown.push(present.clone()));
        (replay, result, shown)
    }

    #[test]
    fn work_waits_for_what_comes_later_and_presents_for_their_fences() {
        let (replay, result, shown) = run(&records());
        result.unwrap();
        let of = |shown: &Shown| (shown.ready, shown.counts.submits, shown.counts.clears);
        assert_eq!(shown.iter().map(of).collect::<Vec<_>>(), [(false, 1, 0), (true, 1, 1)]);
        assert_eq!((replay.waiting().count(), replay.gpu.shared.syncpoints[5]), (0, 1));
        assert!(replay.gpu.shared.unknown.is_empty(), "{:?}", replay.gpu.shared.unknown);
        assert_eq!((replay.snapshot, replay.records[12], replay.records[13]), (9, 2, 2));
    }

    #[test]
    fn a_present_whose_fence_nothing_reaches_is_named() {
        let mut records = records();
        records.remove(13);
        let (replay, result, _) = run(&records);
        result.unwrap();
        assert_eq!(replay.waiting().collect::<Vec<_>>(), [1, 2]);
        assert!(replay.gpu.channels[&1].hold.is_some());
    }

    #[test]
    fn records_that_cannot_be_right_are_errors() {
        for (index, record) in [
            (6, (14, vec![0; 8])),
            (4, (14, vec![0; 8])),
            (7, (10, [bytes(&[], &[4 << 30, 32]), vec![1; 16]].concat())),
            (1, (14, vec![0; 8])),
        ] {
            let mut records = records();
            records[index] = record;
            assert!(run(&records).1.is_err(), "{index}");
        }
    }
}
