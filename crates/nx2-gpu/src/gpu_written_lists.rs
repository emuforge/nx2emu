//! Command lists that the card wrote itself: how `video_core/dma_pusher.cpp` (upstream reference) reads them without waiting for all
//! of the card's work (`ReadGpuWrittenCommands`, `FlushGpuWrittenCommands`, `FlushCachedCommands`).
//
// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The upstream reference does this with its split graphics thread only, and that is its default. Here it is done where the renderer is, which
// has recorded what came before the list: without the split, or on its back, which `front_list` in split/front.rs asks. That
// has the waits for the other half (`WaitForSync`, `WaitForListCopyWriters`). `TakeGpuWrittenListWords`, which passes the words of some compute macros on unread, is not here yet.

use crate::cache_types::CacheType;
use crate::gpu::Context;
use crate::memory_manager::GPUVAddr;
use crate::renderer::GpuWrittenList;

const PAGE: u64 = 0x1000;

/// The words of a list as they are in memory once the card's work before it is done.
pub(crate) enum ListWords {
    Words(Vec<u32>),
    /// The card still copies them: they are there when it has reached this tick.
    Later(u64),
    /// A part is not mapped.
    Unmapped,
}

impl Context<'_> {
    /// `FlushCachedCommands`: what images and reports have of a list is written back. Whether an image was written there: the
    /// copy of the words from when the list was handed in is too old then. `live` says that it is not used anyway.
    pub(crate) fn flush_cached_commands(&mut self, at: GPUVAddr, size: usize, live: bool) -> bool {
        let holds = self.runs(at, size).into_iter().any(|(place, part)| {
            self.shared.renderer.may_hold_images_or_reports(place, part.len() as u64)
        });
        if !holds {
            return false;
        }
        if self.is_memory_dirty(at, size, CacheType::TEXTURE_CACHE) {
            self.flush_region(at, size, CacheType::ALL);
            return true;
        }
        if live {
            self.flush_region(at, size, CacheType::TEXTURE_CACHE | CacheType::QUERY_CACHE);
        }
        false
    }

    /// The words of a list that the card may have written. The renderer copies such a page from the second time on right
    /// behind the work that writes it, so that only this work is waited for, and by this channel alone.
    pub(crate) fn read_gpu_written_commands(&mut self, at: GPUVAddr, count: usize) -> ListWords {
        let mut bytes = vec![0; count * 4];
        if !self.read_block_unsafe(at, &mut bytes) {
            return ListWords::Unmapped;
        }
        let end = at + bytes.len() as u64;
        let mut chunk = at;
        while chunk < end {
            let chunk_end = end.min((chunk & !(PAGE - 1)) + PAGE);
            let Some(device) = self.gpu_memory().gpu_to_cpu_address(chunk) else {
                return ListWords::Unmapped;
            };
            let part = &mut bytes[(chunk - at) as usize..(chunk_end - at) as usize];
            let mut tick = 0;
            let renderer = &mut self.shared.renderer;
            match renderer.read_gpu_written_command_list(device, part, true, Some(&mut tick)) {
                GpuWrittenList::Copied | GpuWrittenList::Synced => {}
                GpuWrittenList::Pending => return ListWords::Later(tick),
                GpuWrittenList::Unknown | GpuWrittenList::NeedsSync => {
                    self.flush_gpu_written_commands(at, bytes.len());
                    return match self.read_block_unsafe(at, &mut bytes) {
                        true => ListWords::Words(crate::trace::words(&bytes)),
                        false => ListWords::Unmapped,
                    };
                }
            }
            chunk = chunk_end;
        }
        ListWords::Words(crate::trace::words(&bytes))
    }

    /// `FlushGpuWrittenCommands`: the whole pages, which waits for the card. Until it writes them again, lists are read from
    /// guest memory.
    fn flush_gpu_written_commands(&mut self, at: GPUVAddr, size: usize) {
        let end = at + size as u64;
        let pages: Vec<_> = (at & !(PAGE - 1)..end)
            .step_by(PAGE as usize)
            .filter_map(|page| self.gpu_memory().gpu_to_cpu_address(page))
            .collect();
        self.shared.renderer.flush_gpu_written_command_list_pages(&pages);
        for page in pages {
            self.shared.renderer.note_gpu_written_command_list_synced(page);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use nx2_mem::PhysicalMemory;
    use nx2_types::{Fence, GpuVa, PAddr};

    use crate::counters::Counters;
    use crate::gpu::tests::{AT, bind, list, semaphore, send, submit};
    use crate::gpu::{Gpu, Hold};
    use crate::memory_manager::DAddr;
    use crate::queued::Queue;
    use crate::renderer::{
        Clear, Copy2d, Dispatch, Draw, EngineState, Frame, GpuQuery, GpuWrittenList, Query,
        Renderer,
    };
    use crate::space::{Memory, Space};

    /// Where the card writes a list, as a graphics address and in memory.
    const LIST: u32 = AT + 0x2_0000;
    const PLACE: u64 = 0x2_0000;

    /// What a card does that is slower than the front end: it reaches ticks when a test says so.
    #[derive(Default)]
    struct Card {
        done: u64,
        /// The words that the card writes at `PLACE`, and the tick behind its copy of them. Without one nothing was copied.
        written: Option<(Vec<u32>, Option<u64>)>,
        /// The names of the clears, in their order.
        clears: Vec<u32>,
        flushes: usize,
    }

    struct Slow(PhysicalMemory, Arc<Mutex<Card>>);

    fn write(memory: &PhysicalMemory, words: &[u32]) {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        memory.copy_in(PAddr(PLACE), &bytes);
    }

    impl Renderer for Slow {
        fn is_rasterizer(&self) -> bool {
            true
        }
        fn clear(&mut self, _: &mut dyn EngineState, clear: &Clear) {
            self.1.lock().unwrap().clears.push(clear.flags >> 10);
        }
        fn may_be_gpu_written(&mut self, addr: DAddr, _: u64) -> bool {
            addr == PLACE && self.1.lock().unwrap().written.is_some()
        }
        fn read_gpu_written_command_list(
            &mut self,
            _: DAddr,
            out: &mut [u8],
            _: bool,
            pending_tick: Option<&mut u64>,
        ) -> GpuWrittenList {
            let card = self.1.lock().unwrap();
            let Some((words, tick)) = &card.written else { return GpuWrittenList::Synced };
            let Some(tick) = *tick else { return GpuWrittenList::Unknown };
            if tick > card.done {
                *pending_tick.unwrap() = tick;
                return GpuWrittenList::Pending;
            }
            for (out, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                *out = word.to_le_bytes();
            }
            GpuWrittenList::Copied
        }
        fn is_gpu_tick_done(&mut self, tick: u64) -> bool {
            self.1.lock().unwrap().done >= tick
        }
        fn flush_gpu_written_command_list_pages(&mut self, pages: &[DAddr]) {
            assert_eq!(pages, [PLACE]);
            let mut card = self.1.lock().unwrap();
            card.flushes += 1;
            write(&self.0, &card.written.as_ref().unwrap().0);
        }
        fn query_report(&mut self, state: &mut dyn EngineState, query: &GpuQuery) {
            let at = state.translate(GpuVa(query.gpu_addr)).unwrap().0;
            self.0.copy_in(at, &query.payload.to_le_bytes());
        }
        fn may_hold_images_or_reports(&mut self, _: DAddr, _: u64) -> bool {
            false
        }
        fn fence(&mut self, done: Box<dyn FnOnce() + Send>) {
            done();
        }
        fn draw(&mut self, _: &mut dyn EngineState, _: &Draw<'_>) {}
        fn dispatch(&mut self, _: &mut dyn EngineState, _: &Dispatch<'_>) {}
        fn copy(&mut self, _: &mut dyn EngineState, _: Copy2d) -> bool {
            true
        }
        fn inline_write(&mut self, _: PAddr, _: &[u8]) {}
        fn query(&mut self, _: &Query) {}
        fn wait_for_idle(&mut self) {}
        fn submit(&mut self) {}
        fn newer(&mut self) -> Vec<std::ops::Range<u64>> {
            Vec::new()
        }
        fn latest(&mut self, _: PAddr, _: &mut [u8]) -> bool {
            false
        }
        fn flush(&mut self, _: PAddr, _: u64) {}
        fn invalidate(&mut self, _: PAddr, _: u64) {}
        fn present(
            &mut self,
            _: &[crate::Layer],
            _: &[Fence],
            _: &dyn Fn(&crate::Layer) -> Option<PAddr>,
        ) {
        }
        fn read_frame(&mut self) -> Option<Frame> {
            None
        }
    }

    fn slow() -> (Gpu, Arc<Mutex<Card>>) {
        let physical = PhysicalMemory::new(0x10_0000);
        let card = Arc::new(Mutex::new(Card::default()));
        let renderer = Slow(physical.clone(), card.clone());
        let queue = Queue::direct(Box::new(renderer));
        let mut gpu = Gpu::new(Memory::new(physical), Arc::new(Counters::default()), queue);
        let mut space = Space::default();
        space.map(GpuVa(AT.into()), 0, 0x10_0000, 0);
        gpu.shared.spaces.insert(1, space);
        (1..=2).for_each(|channel| gpu.open(channel, 1));
        (gpu, card)
    }

    /// A clear with a name.
    fn clear(name: u32) -> Vec<u32> {
        send(0, 0x674, &[name << 10 | 0x3c])
    }

    /// Hands in the list at `LIST`, of as many words as `written`, which the card writes: memory still has clears with the
    /// name 99.
    fn submit_written(gpu: &mut Gpu, card: &Mutex<Card>, written: Vec<u32>, tick: Option<u64>) {
        let old: Vec<u32> = clear(99).into_iter().cycle().take(written.len()).collect();
        card.lock().unwrap().written = Some((written, tick));
        submit(gpu, 2, &[(LIST, old)]);
    }

    #[test]
    fn a_list_that_another_channel_writes_holds_back_its_own_channel_only() {
        let (mut gpu, card) = slow();
        list(&mut gpu, 1, &[bind(), clear(1)]);
        submit_written(&mut gpu, &card, [bind(), clear(2)].concat(), Some(7));
        assert_eq!(gpu.channels[&2].hold, Some(Hold::List { tick: 7 }));
        // What is behind it on its channel waits with it, and the other channel goes on.
        submit(&mut gpu, 2, &[(AT + 0x3_0000, clear(3))]);
        list(&mut gpu, 1, &[clear(4)]);
        assert_eq!(card.lock().unwrap().clears, [1, 4]);
        card.lock().unwrap().done = 7;
        gpu.run();
        let card = card.lock().unwrap();
        assert_eq!((&card.clears[..], card.flushes), (&[1, 4, 2, 3][..], 0));
        assert!(gpu.channels[&2].hold.is_none());
        let counts = &gpu.shared.counts;
        assert_eq!((counts.submits, counts.entries, counts.words), (4, 4, 4 + 4 + 2 + 2));
    }

    #[test]
    fn two_channels_that_wait_for_each_other_both_come_to_their_end() {
        let (mut gpu, card) = slow();
        let first = [bind(), clear(1), semaphore(0x100, 5, 4), clear(3), semaphore(0x200, 1, 2)];
        list(&mut gpu, 1, &first);
        let second = [bind(), clear(2), semaphore(0x100, 5, 2), semaphore(0x200, 1, 4), clear(4)];
        submit_written(&mut gpu, &card, second.concat(), Some(1));
        assert!(matches!(gpu.channels[&1].hold, Some(Hold::Memory { .. })));
        assert_eq!(gpu.channels[&2].hold, Some(Hold::List { tick: 1 }));
        card.lock().unwrap().done = 1;
        gpu.run();
        assert_eq!(card.lock().unwrap().clears, [1, 2, 3, 4]);
        assert!(gpu.channels.values().all(|channel| channel.hold.is_none()));
    }

    #[test]
    fn a_list_that_is_there_already_is_read_at_once() {
        let (mut gpu, card) = slow();
        card.lock().unwrap().done = 3;
        submit_written(&mut gpu, &card, [bind(), clear(1)].concat(), Some(3));
        let card = card.lock().unwrap();
        assert_eq!((&card.clears[..], card.flushes), (&[1][..], 0));
    }

    #[test]
    fn a_page_without_a_copy_is_written_back_first() {
        let (mut gpu, card) = slow();
        submit_written(&mut gpu, &card, [bind(), clear(1)].concat(), None);
        let card = card.lock().unwrap();
        assert_eq!((&card.clears[..], card.flushes), (&[1][..], 1));
    }
}
