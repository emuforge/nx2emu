//! `WriteBoundConstantBuffer` of `video_core/engines/maxwell_3d.cpp` (1592-1763) (upstream reference), with what it calls of
//! `memory_manager.cpp` (`WriteConstantBufferData`, 968-1002): the constants of a list go to memory by the device address of
//! their buffer, which is looked up once, and the ones that are there already change nothing.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Two things are different from the C++. A slot belongs to an address space, as a channel can be bound to another one. And a
// write that changes nothing is hidden from the uniforms that a draw keeps only while whole draws are reused, as only then
// `handle_memory_unchanged` learns of the processor's writes.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use nx2_types::{GpuVa, PAGE_SIZE, PAddr};

use super::fast_draw::{ChannelMemory, fast_draw_headers_size, fast_draw_samplers_size};
use crate::gpu::Context;
use crate::memory_manager::{DAddr, GPUVAddr, MemoryManager};
use crate::nx2_fast_draw::{self, DeviceSpans};

/// `BoundConstBufferSlots` (expanded to 8 to avoid thrashing across active graphics/compute stages).
const SLOTS: usize = 8;

/// Addresses and sizes of the texture and sampler header tables.
type Headers = [(GPUVAddr, u64); 2];

/// `BoundConstantBuffer`
#[derive(Clone, Copy, Debug)]
struct Slot {
    valid: bool,
    address: GPUVAddr,
    size: u32,
    space: u32,
    /// `HostPointerSerial`
    host_serial: u64,
    /// `checked_headers` and those, when draws are reused.
    headers: Option<Headers>,
    /// `None`: the general path writes its data.
    device: Option<DAddr>,
    /// The page that was written last, and where it is in memory.
    cached_page: DAddr,
    cached_place: Option<PAddr>,
    /// `G_NX2_GPU_WRITTEN_GENERATION` at which `cached_page` was verified not GPU-written.
    cached_clean_gen: u64,
    cached_watch_serial: u64,
}

impl Slot {
    const EMPTY: Self = Self {
        valid: false,
        address: 0,
        size: 0,
        space: 0,
        host_serial: 0,
        headers: None,
        device: None,
        cached_page: DAddr::MAX,
        cached_place: None,
        cached_clean_gen: 0,
        cached_watch_serial: 0,
    };

    #[inline(always)]
    fn matches_scalar(&self, address: GPUVAddr, size: u32, space: u32, host_serial: u64) -> bool {
        self.valid
            && self.address == address
            && self.size == size
            && self.host_serial == host_serial
            && self.space == space
    }
}

/// Contiguous GPU -> device mapping range memoized across ring-buffered constant buffer slices.
#[derive(Clone, Copy, Debug)]
struct RangeMemo {
    gpu_start: GPUVAddr,
    gpu_end: GPUVAddr,
    dev_start: DAddr,
    space: u32,
    host_serial: u64,
}

impl RangeMemo {
    const EMPTY: Self = Self { gpu_start: 0, gpu_end: 0, dev_start: 0, space: 0, host_serial: 0 };
}

/// The constant buffers that were last translated.
#[derive(Debug)]
pub(super) struct BoundConstantBuffers {
    slots: [Slot; SLOTS],
    next: usize,
    ranges: [RangeMemo; 4],
    range_next: usize,
}

impl Default for BoundConstantBuffers {
    fn default() -> Self {
        Self { slots: [Slot::EMPTY; SLOTS], next: 0, ranges: [RangeMemo::EMPTY; 4], range_next: 0 }
    }
}

impl BoundConstantBuffers {
    /// Out-of-line slow path when `slots[0]` misses: probes `slots[1..SLOTS]` or translates a new
    /// slot without bloating `maxwell_3d_write_cb_block`'s hot register frame.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn lookup_slow(
        &mut self,
        address: GPUVAddr,
        size: u32,
        space_id: u32,
        host_serial: u64,
        full_fast_draw: bool,
        headers: Option<Headers>,
        memory: &crate::space::Memory,
        space: &crate::space::Space,
        header_spans: &mut DeviceSpans,
        sampler_spans: &mut DeviceSpans,
    ) -> &mut Slot {
        for i in 1..SLOTS {
            if self.slots[i].matches_scalar(address, size, space_id, host_serial)
                && (!full_fast_draw || self.slots[i].headers == headers)
            {
                self.slots.swap(0, i);
                return &mut self.slots[0];
            }
        }
        let device = if headers.is_none()
            && memory.device.is_none()
            && address != 0
            && size != 0
            && address.checked_add(u64::from(size)).is_some_and(|end| end <= (1u64 << 40))
        {
            let end = address + u64::from(size);
            if let Some(hit) = self.ranges.iter().find(|r| {
                r.host_serial == host_serial
                    && r.space == space_id
                    && address >= r.gpu_start
                    && end <= r.gpu_end
            }) {
                Some(hit.dev_start + (address - hit.gpu_start))
            } else if let Some((gpu_start, gpu_end, dev_start)) = space.find_range(GpuVa(address))
                && end <= gpu_end
            {
                let idx = self.range_next & 3;
                self.range_next = self.range_next.wrapping_add(1);
                self.ranges[idx] =
                    RangeMemo { gpu_start, gpu_end, dev_start, space: space_id, host_serial };
                Some(dev_start + (address - gpu_start))
            } else {
                let serial = (space_id as usize, memory.mapping_changes(space));
                let channel_mem =
                    ChannelMemory(MemoryManager { space: Some(space), memory }, serial);
                translate(&channel_mem, address, size, headers, header_spans, sampler_spans)
            }
        } else {
            let serial = (space_id as usize, memory.mapping_changes(space));
            let channel_mem = ChannelMemory(MemoryManager { space: Some(space), memory }, serial);
            translate(&channel_mem, address, size, headers, header_spans, sampler_spans)
        };
        // Round-robin evict slots[1..SLOTS] and promote the new entry into slots[0] (MRU)
        // so the hottest constant buffer is never evicted by a cold lookup.
        let evict = 1 + (self.next % (SLOTS - 1));
        self.next = self.next.wrapping_add(1);
        self.slots[evict] = self.slots[0];
        self.slots[0] = Slot {
            valid: true,
            address,
            size,
            space: space_id,
            host_serial,
            headers,
            device,
            cached_page: DAddr::MAX,
            cached_place: None,
            cached_clean_gen: 0,
            cached_watch_serial: 0,
        };
        &mut self.slots[0]
    }
}

/// The device address of a buffer that is in one run of device memory and shares none with the header tables, whose writes
/// the general path looks at one by one.
fn translate(
    memory: &ChannelMemory<'_>,
    address: GPUVAddr,
    size: u32,
    headers: Option<Headers>,
    header_spans: &mut DeviceSpans,
    sampler_spans: &mut DeviceSpans,
) -> Option<DAddr> {
    if address == 0 || size == 0 || !memory.0.is_continuous_range(address, size as usize) {
        return None;
    }
    let device = memory.0.gpu_to_cpu_address(address)?;
    if let Some(headers) = headers {
        let end = address + u64::from(size);
        if headers.iter().any(|&(table, size)| address < table + size && table < end) {
            return None;
        }
        let device_end = device + u64::from(size);
        for ((table, size), spans) in headers.into_iter().zip([header_spans, sampler_spans]) {
            spans.update(memory, table, size);
            if spans.intersects(device, device_end) {
                return None;
            }
        }
    }
    Some(device)
}

#[cold]
#[inline(never)]
fn multipage_matches(memory: &crate::space::Memory, device: DAddr, data: &[u8]) -> bool {
    memory.ranges.matches(&memory.physical, device, data)
}

#[cold]
#[inline(never)]
fn multipage_write(memory: &crate::space::Memory, device: DAddr, data: &[u8]) {
    memory.ranges.write_block_unsafe(&memory.physical, device, data);
}

#[inline(always)]
fn bitmap_may_be_gpu_written(bitmap: &[AtomicU64], addr: DAddr, size: u64) -> bool {
    if size == 0 {
        return false;
    }
    let first = addr >> 12;
    let last = (addr + size - 1) >> 12;
    if last >= bitmap.len() as u64 * 64 {
        return true;
    }
    let mut page = first;
    while page <= last {
        let bit = page & 63;
        let bits = (64 - bit).min(last - page + 1);
        let mask = (if bits == 64 { !0 } else { (1u64 << bits) - 1 }) << bit;
        if (bitmap[(page >> 6) as usize].load(Ordering::Relaxed) & mask) != 0 {
            return true;
        }
        page += bits;
    }
    false
}

impl Context<'_> {
    /// `WriteBoundConstantBuffer`: writes constants to the buffer that is selected, from `offset` in it on. `false` when the
    /// general path has to, and nothing is written then.
    #[inline]
    pub(super) fn write_bound_constant_buffer(
        &mut self,
        address: GPUVAddr,
        cb_size: u32,
        offset: u32,
        data: &[u8],
    ) -> bool {
        let full_fast_draw = nx2_fast_draw::enabled();
        if !(full_fast_draw || nx2_fast_draw::uniform_delta_enabled()) || !self.shared.is_rasterizer
        {
            return false;
        }
        let number = self.channel.space;
        let Some(space) = self.shared.spaces.get(&number) else { return false };
        let memory = &self.shared.memory;
        let host_serial = memory.changes(space);
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        let headers = if full_fast_draw {
            let regs = &maxwell_3d.regs;
            Some([
                (regs.tex_header.address(), fast_draw_headers_size(regs)),
                (regs.tex_sampler.address(), fast_draw_samplers_size(regs)),
            ])
        } else {
            None
        };
        // Fast path: check `slots[0]` directly in registers (zero stack `Key` construction or swap
        // code in the hot path).
        let bound = if maxwell_3d.bound_constant_buffers.slots[0].matches_scalar(
            address,
            cb_size,
            number,
            host_serial,
        ) && (!full_fast_draw
            || maxwell_3d.bound_constant_buffers.slots[0].headers == headers)
        {
            &mut maxwell_3d.bound_constant_buffers.slots[0]
        } else {
            let (header_spans, sampler_spans) =
                (&mut maxwell_3d.fast_draw_header_spans, &mut maxwell_3d.fast_draw_sampler_spans);
            maxwell_3d.bound_constant_buffers.lookup_slow(
                address,
                cb_size,
                number,
                host_serial,
                full_fast_draw,
                headers,
                memory,
                space,
                header_spans,
                sampler_spans,
            )
        };
        let begin = address + u64::from(offset);
        let size = data.len();
        let Some(base) = bound.device else { return false };
        // Words on sparse memory go to who gives it memory first.
        if !memory.sparse_regions.is_outside_span(begin, size as u64) {
            return false;
        }
        let device = base + u64::from(offset);
        let page_offset = device % PAGE_SIZE;
        // Where it is in memory, when it is in one page.
        let single_page = size as u64 <= PAGE_SIZE - page_offset;
        let place = if single_page {
            let page = device - page_offset;
            if bound.cached_page != page {
                bound.cached_page = page;
                bound.cached_place = memory.ranges.place(page);
                bound.cached_clean_gen = 0;
                bound.cached_watch_serial = 0;
            }
            bound.cached_place.map(|place| PAddr(place.0 + page_offset))
        } else {
            None
        };
        // Data that memory already holds changes neither the texture handles nor the uniforms a delta draw
        // keeps from the draw before. On cached pages that the card did not write, the processor's writes
        // notify the caches directly, so an identical write is also a no-op for the host caches.
        let gpu_written_bitmap = self.shared.gpu_written_bitmap;
        let may_be_gpu = if let Some((bitmap, gen_atom)) = gpu_written_bitmap {
            if single_page {
                let cur_gen = gen_atom.load(Ordering::Relaxed);
                if bound.cached_clean_gen == cur_gen {
                    false
                } else {
                    let page_idx = bound.cached_page >> 12;
                    let written = match bitmap.get((page_idx >> 6) as usize) {
                        Some(word) => (word.load(Ordering::Relaxed) >> (page_idx & 63)) & 1 != 0,
                        None => true,
                    };
                    if !written {
                        bound.cached_clean_gen = cur_gen;
                    }
                    written
                }
            } else {
                bitmap_may_be_gpu_written(bitmap, device, size as u64)
            }
        } else {
            self.shared.renderer.may_be_gpu_written(device, size as u64)
        };
        let cached_pages = self.shared.cached_pages.as_ref();
        let is_cached = if let Some((pages, uncached_serial)) = cached_pages {
            if single_page {
                let cur_watch = uncached_serial.load(Ordering::Relaxed);
                if bound.cached_watch_serial == cur_watch {
                    true
                } else {
                    let cached = pages
                        .get((bound.cached_page >> 12) as usize)
                        .is_some_and(|p| p.load(Ordering::Relaxed) != 0);
                    if cached {
                        bound.cached_watch_serial = cur_watch;
                    }
                    cached
                }
            } else {
                let first = (device >> 12) as usize;
                let page_end = (device + size as u64).div_ceil(PAGE_SIZE) as usize;
                pages.get(first..page_end).is_some_and(|slice| {
                    slice.iter().all(|p: &AtomicU8| p.load(Ordering::Relaxed) != 0)
                })
            }
        } else {
            self.shared.renderer.is_range_cached(device, size)
        };
        if crate::perf_counters::enabled() {
            crate::perf_counters::DRAWS.gpu_wr_chk.inc();
            if may_be_gpu {
                crate::perf_counters::DRAWS.gpu_wr_hit.inc();
            }
        }
        if !may_be_gpu
            && let Some(place) = place
            && is_cached
            && !nx2_fast_draw::maybe_overlaps_deferred_direct(device, size as u64)
        {
            let changed = memory.physical.copy_in_if_changed(place, data);
            let skip_delta =
                !changed && (!full_fast_draw || nx2_fast_draw::handle_memory_unchanged());
            if !skip_delta {
                if full_fast_draw {
                    nx2_fast_draw::note_constant_and_device_data_with(
                        true,
                        begin,
                        begin + size as u64,
                        device,
                        device + size as u64,
                    );
                } else {
                    nx2_fast_draw::note_device_data_unchecked(device, device + size as u64);
                }
            }
            if changed {
                let caching = self.shared.caching.get_or_default(number);
                caching.record_constant_buffer_write(device, size);
            }
            return true;
        }
        let cached_unchanged = !may_be_gpu
            && is_cached
            && match place {
                Some(place) => memory.physical.matches(place, data),
                None => multipage_matches(memory, device, data),
            };
        let skip_delta =
            cached_unchanged && (!full_fast_draw || nx2_fast_draw::handle_memory_unchanged());
        if !skip_delta {
            if full_fast_draw {
                nx2_fast_draw::note_constant_and_device_data_with(
                    true,
                    begin,
                    begin + size as u64,
                    device,
                    device + size as u64,
                );
            } else {
                nx2_fast_draw::note_device_data_unchecked(device, device + size as u64);
            }
        }
        let read_downloads =
            may_be_gpu && self.shared.renderer.read_downloads_may_cover(device, size as u64);
        if cached_unchanged && !read_downloads {
            return true;
        }
        // `WriteConstantBufferData`
        if read_downloads {
            self.shared.renderer.finish_read(device, size as u64);
        }
        if nx2_fast_draw::maybe_overlaps_deferred_direct(device, size as u64) {
            self.shared.renderer.flush_deferred_direct_reads(device, size as u64);
        }
        match place {
            Some(place) => memory.physical.copy_in(place, data),
            None => multipage_write(memory, device, data),
        }
        let caching = self.shared.caching.get_or_default(number);
        caching.record_constant_buffer_write(device, size);
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use nx2_mem::PhysicalMemory;
    use nx2_types::{Fence, GpuVa, PAddr};

    use crate::counters::Counters;
    use crate::gpu::Gpu;
    use crate::gpu::tests::{AT, bind, list, send, word};
    use crate::memory_manager::{CachedWrites, DAddr};
    use crate::nx2_fast_draw;
    use crate::queued::Queue;
    use crate::renderer::{Clear, Copy2d, Dispatch, Draw, EngineState, Frame, Query, Renderer};
    use crate::space::{Memory, Space};

    /// Behind the lists, in memory and at two graphics addresses.
    const PLACE: u32 = 0x2_0000;
    const OTHER: u32 = AT + 0x20_0000;

    #[derive(Default)]
    struct Caches {
        is_cached: bool,
        is_gpu_written: bool,
        writes: CachedWrites,
    }

    /// A renderer that takes the writes with each clear.
    struct Rasterizer(Arc<Mutex<Caches>>);

    impl Renderer for Rasterizer {
        fn is_rasterizer(&self) -> bool {
            true
        }
        fn clear(&mut self, state: &mut dyn EngineState, _: &Clear) {
            state.flush_caching(&mut self.0.lock().unwrap().writes);
        }
        fn may_be_gpu_written(&mut self, _: DAddr, _: u64) -> bool {
            self.0.lock().unwrap().is_gpu_written
        }
        fn has_read_downloads(&self) -> bool {
            false
        }
        fn read_downloads_may_cover(&self, _: DAddr, _: u64) -> bool {
            false
        }
        fn is_range_cached(&self, _: DAddr, _: usize) -> bool {
            self.0.lock().unwrap().is_cached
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

    fn gpu() -> (Gpu, Arc<Mutex<Caches>>) {
        let physical = PhysicalMemory::new(0x10_0000);
        let caches = Arc::new(Mutex::new(Caches::default()));
        let queue = Queue::direct(Box::new(Rasterizer(caches.clone())));
        let mut gpu = Gpu::new(Memory::new(physical), Arc::new(Counters::default()), queue);
        let mut space = Space::default();
        space.map(GpuVa(AT.into()), 0, 0x10_0000, 0);
        space.map(GpuVa(OTHER.into()), u64::from(PLACE) + 0x4000, 0x4000, 0);
        gpu.shared.spaces.insert(1, space);
        gpu.open(1, 1);
        (gpu, caches)
    }

    /// Selects a buffer.
    fn buffer(at: u32, size: u32) -> Vec<u32> {
        send(0, 0x8e0, &[size, 0, at])
    }

    /// Constants from `offset` on.
    fn constants(offset: u32, words: &[u32]) -> Vec<u32> {
        let header = 5 << 29 | (words.len() as u32 + 1) << 16 | 0x8e3;
        [&[header, offset], words].concat()
    }

    /// What the caches were told of since the last time, by `InnerInvalidation` and `InvalidateConstantBufferData`.
    fn told(gpu: &mut Gpu, caches: &Mutex<Caches>) -> [Vec<(DAddr, usize)>; 2] {
        list(gpu, 1, &[send(0, 0x674, &[1])]);
        let writes = std::mem::take(&mut caches.lock().unwrap().writes);
        [writes.inner, writes.constant_buffer_data]
    }

    #[test]
    fn constants_reach_memory_and_the_caches_by_their_device_address() {
        assert!(nx2_fast_draw::enabled());
        let (mut gpu, caches) = gpu();
        let at = AT + PLACE;
        // Over the end of a page, and next to each other.
        let words = [1, 2, 3, 4];
        list(&mut gpu, 1, &[bind(), buffer(at, 0x2000), constants(0xff8, &words)]);
        list(&mut gpu, 1, &[constants(0x1008, &[5])]);
        let place = u64::from(PLACE);
        assert_eq!([0, 4, 8, 12, 16].map(|n| word(&gpu, place + 0xff8 + n)), [1, 2, 3, 4, 5]);
        assert_eq!(told(&mut gpu, &caches), [vec![], vec![(place + 0xff8, 0x14)]]);

        // The same again changes nothing, but where the caches do not see the processor's writes, or the card wrote.
        for (is_cached, is_gpu_written, is_told) in
            [(true, false, false), (false, false, true), (true, true, true)]
        {
            {
                let mut caches = caches.lock().unwrap();
                (caches.is_cached, caches.is_gpu_written) = (is_cached, is_gpu_written);
            }
            list(&mut gpu, 1, &[constants(0xff8, &words)]);
            let [inner, constants] = told(&mut gpu, &caches);
            assert_eq!((inner.len(), constants.len()), (0, usize::from(is_told)));
        }
        assert!(gpu.shared.unknown.is_empty(), "{:?}", gpu.shared.unknown);
    }

    #[test]
    fn a_buffer_is_looked_up_again_when_the_mappings_change() {
        let (mut gpu, _) = gpu();
        list(&mut gpu, 1, &[bind(), buffer(OTHER, 0x1000), constants(0, &[1])]);
        assert_eq!(word(&gpu, u64::from(PLACE) + 0x4000), 1);
        gpu.shared.spaces.get_mut(&1).unwrap().map(GpuVa(OTHER.into()), 0x3_0000, 0x1000, 0);
        list(&mut gpu, 1, &[constants(0, &[2])]);
        assert_eq!((word(&gpu, u64::from(PLACE) + 0x4000), word(&gpu, 0x3_0000)), (1, 2));
    }

    #[test]
    fn more_buffers_than_there_are_slots_keep_their_own_addresses() {
        let (mut gpu, _) = gpu();
        for round in 0..3 {
            for n in 0..super::SLOTS as u32 + 3 {
                let at = AT + PLACE + n * 0x100;
                list(&mut gpu, 1, &[bind(), buffer(at, 0x100), constants(8, &[round * 100 + n])]);
                assert_eq!(word(&gpu, u64::from(PLACE + n * 0x100) + 8), round * 100 + n);
            }
        }
    }

    #[test]
    fn a_buffer_over_the_header_table_goes_the_general_way() {
        let (mut gpu, caches) = gpu();
        // The table is at the other address of the same memory.
        let headers = send(0, 0x55d, &[0, OTHER, 15]);
        let parts = [bind(), headers, buffer(AT + PLACE + 0x4000, 0x1000), constants(0x20, &[7])];
        list(&mut gpu, 1, &parts);
        assert_eq!(word(&gpu, u64::from(PLACE) + 0x4020), 7);
        let [inner, constants] = told(&mut gpu, &caches);
        assert_eq!((inner, constants), (vec![(u64::from(PLACE) + 0x4020, 0x20)], vec![]));
    }
}
