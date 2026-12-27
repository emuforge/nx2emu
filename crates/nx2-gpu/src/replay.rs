//! Runs a recording: puts its snapshot back, then does what was recorded, in order.

use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::sync::Arc;

use nx2_mem::PhysicalMemory;
use nx2_types::{Fence, GpuVa, PAddr, Table};

use crate::counters::Counters;
use crate::gpu::{Channel, Counts, Gpu, Hold};
use crate::memory_manager::Mapping;
use crate::null::NullRenderer;
use crate::port::{Layer, SpaceId, SpaceKind};
use crate::queued::Queue;
use crate::renderer::Renderer;
use crate::space::{Memory, Space};
use crate::trace::{BlobName, Record, TraceError, TraceLayer, TraceReader};

/// Gigabytes of memory for each of the layouts that a recording can name. The last is that of a Switch 2, with 2 more
/// that the upstream reference keeps for its own graphics service.
const LAYOUTS: [u64; 5] = [4, 6, 8, 10, 14];

struct Waiting {
    number: u32,
    layers: Vec<Layer>,
    fences: Vec<Fence>,
}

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

/// The base-2 logarithm of the height of a block of an image that is shown. The present record does not have it. the upstream reference
/// takes the image that was drawn at the address, and 4 when there is none, which is a guess there too.
const BLOCK_HEIGHT: u32 = 4;

/// Makes a renderer for a memory. It has to take the sparse regions and device ranges of that memory, too.
pub type MakeRenderer = Box<dyn FnMut(&Memory) -> Box<dyn Renderer>>;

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
    waiting: VecDeque<Waiting>,
    renderer: MakeRenderer,
    /// The name of the space that images of presents are in: the addresses of the device.
    space: SpaceId,
    before: Counts,
    presents: u32,
    restored: bool,
}

impl Replay {
    /// One that has read nothing yet. With `strict` it stops at the first thing that is not understood.
    #[must_use]
    pub fn new(strict: bool) -> Self {
        Self::with_renderer(
            strict,
            Box::new(|memory| Box::new(NullRenderer::new(memory.physical.clone(), drop))),
        )
    }

    /// One that draws. `renderer` makes the renderer once the size of the memory is known. It can be called twice, and
    /// what it made first is dropped.
    #[must_use]
    pub fn with_renderer(strict: bool, mut renderer: MakeRenderer) -> Self {
        let mut spaces = Table::default();
        Self {
            gpu: Self::gpu(LAYOUTS[4], strict, &mut renderer),
            records: Default::default(),
            snapshot: 0,
            blobs: HashMap::new(),
            waiting: VecDeque::new(),
            before: Counts::default(),
            presents: 0,
            restored: false,
            renderer,
            space: spaces.insert(SpaceKind),
        }
    }

    fn gpu(gigabytes: u64, strict: bool, renderer: &mut MakeRenderer) -> Gpu {
        let physical = PhysicalMemory::new(gigabytes << 30);
        let mut memory = Memory::new(physical.clone());
        memory.device = Some(Space::default());
        let renderer = Queue::with_thread(renderer(&memory), physical, memory.ranges.clone());
        let mut gpu = Gpu::new(memory, Arc::new(Counters::default()), renderer);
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
                    // The first renderer goes before the second comes, as both use the same files.
                    let none = NullRenderer::new(shared.memory.physical.clone(), drop);
                    shared.split = None;
                    shared.renderer = Queue::direct(Box::new(none));
                    self.gpu = Self::gpu(*size, shared.strict, &mut self.renderer);
                }
                1
            }
            Record::AddressSpace { id, .. } => {
                self.gpu.add_space(id);
                2
            }
            Record::Map { space, kind, at, device, size, sparse } => {
                let mapping = match sparse {
                    true => Mapping::MapSparse { at, size },
                    false => Mapping::Map { at, target: device, size, kind: kind as u8 },
                };
                if !shared.change_space(space, mapping) {
                    return Err("a mapping without its space".into());
                }
                3
            }
            Record::Unmap { space, at, size } => {
                if !shared.change_space(space, Mapping::Unmap { at, size }) {
                    return Err("a mapping without its space".into());
                }
                4
            }
            Record::DeviceMap { device, physical, size } => {
                shared.catch_up();
                let address = shared.memory.ranges.map_fixed(device, PAddr(physical), size);
                shared.change_device(move |space| space.map(GpuVa(device), address, size, 0));
                5
            }
            Record::DeviceUnmap { device, size } => {
                shared.change_device(move |space| space.unmap(GpuVa(device), size));
                6
            }
            Record::Channel { id, space } => {
                self.gpu.open(id, space);
                7
            }
            Record::State { kind, channel, data } => {
                self.gpu.restore(kind, channel, &data)?;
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
                // What was sent before sees the memory as it was.
                shared.catch_up();
                shared.memory.physical.copy_in(PAddr(physical), blob);
                shared.with_caches(move |shared| shared.renderer.invalidate(PAddr(physical), size));
                10
            }
            Record::SnapshotEnd => {
                self.gpu.rebind();
                self.restored = true;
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
                self.waiting.push_back(Waiting {
                    number: self.presents,
                    layers: layers.iter().map(|layer| self.layer(layer)).collect(),
                    fences: fences.into_iter().filter_map(fence).collect(),
                });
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

    fn layer(&self, layer: &TraceLayer) -> Layer {
        // Bit 0 flips from side to side, which no layer here has, and bit 1 from top to bottom.
        let [left, top, right, bottom] = layer.crop.map(|side| side.max(0).cast_unsigned());
        Layer {
            address: GpuVa(layer.address + u64::from(layer.offset)),
            space: self.space,
            width: layer.width,
            height: layer.height,
            stride: layer.stride,
            format: layer.format,
            block_height_log2: BLOCK_HEIGHT,
            crop: [left, top, right, bottom],
            flip_y: layer.transform & 2 != 0,
        }
    }

    /// Runs what can run, and shows the presents that are ready, in their order.
    fn settle(&mut self) {
        loop {
            self.gpu.run();
            // What a channel waits for can be in the renderer's work.
            let is_held = self.gpu.channels.values().any(|channel| channel.hold.is_some());
            // One that waits for a list goes on for sure, also when another channel's wait has already finished the work. The
            // next record can write to the list's memory.
            let hold = |channel: &Channel| matches!(channel.hold, Some(Hold::List { .. }));
            let is_list_held = self.gpu.channels.values().any(hold);
            let has_finished = self.gpu.shared.finish();
            if self.gpu.shared.stopped.is_some() || !is_held || !(has_finished || is_list_held) {
                break;
            }
        }
        let shared = &mut self.gpu.shared;
        while let Some(Waiting { layers, fences, .. }) = self.waiting.front() {
            let reached = |fence: &Fence| fence.reached(shared.syncpoints.value(fence.id));
            if !fences.iter().all(reached) {
                break;
            }
            // Images of a recording are at addresses of the device.
            let device = shared.memory.device.as_ref();
            let translate = |layer: &Layer| device?.find(layer.address)?.target.map(PAddr);
            let places = layers.iter().map(translate).collect();
            shared.present(layers.clone(), fences.clone(), places, || ());
            // The picture is there when this comes back.
            shared.catch_up();
            self.waiting.pop_front();
        }
    }

    /// The numbers of the presents that never became ready.
    pub fn waiting(&self) -> impl Iterator<Item = u32> {
        self.waiting.iter().map(|present| present.number)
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
        // 1 waits for the value, and 2 writes it.
        let release = |how| [1 << 29 | 4 << 16 | 4, 0, AT as u32 + 0x800, 1, how];
        let (mut first, _) = list(&release(1));
        first.extend(bytes(&[4 << 29 | 1 << 16 | 0x674, 4 << 29 | (5 << 8 | 1) << 16 | 0x1d], &[]));
        let (second, second_size) = list(&release(2 | 1 << 24));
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
        assert_eq!((replay.waiting().count(), replay.gpu.shared.syncpoints.value(5)), (0, 1));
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
