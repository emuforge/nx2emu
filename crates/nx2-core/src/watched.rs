//! A renderer that is looked at: each picture and the end.

use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use nx2_gpu::cache_types::CacheType;
use nx2_gpu::engines::fermi_2d::{Config, Surface};
use nx2_gpu::engines::maxwell_dma::{BufferOperand, ImageCopy, ImageOperand};
use nx2_gpu::memory_manager::{DAddr, GPUVAddr, MemoryManager};
use nx2_gpu::nx2::Semaphores;
use nx2_gpu::query_cache::types::QueryType;
use nx2_gpu::{
    Clear, Copy2d, Dispatch, Draw, EngineState, FenceFunction, Frame, GpuQuery, GpuWrittenList,
    Later, Layer, Query, QueryKind, RasterizerDownloadArea, Renderer, Upcoming, View,
};
use nx2_render::VulkanRenderer;
use nx2_types::{Fence, PAddr};

use crate::Times;

/// Told about a renderer. All calls after the first come on the thread that draws.
pub trait Watcher: Send {
    /// Before anything is drawn.
    fn started(&mut self, _renderer: &VulkanRenderer) {}
    /// A picture was handed to the display: [`Renderer::read_frame`] gives it.
    fn shown(&mut self, renderer: &mut VulkanRenderer);
    /// Nothing is drawn any more.
    fn ended(&mut self, _renderer: &VulkanRenderer) {}
}

/// Passes everything on to the renderer, and tells the watcher.
pub struct Watched {
    renderer: VulkanRenderer,
    watcher: Box<dyn Watcher>,
    times: Option<Times>,
}

impl Watched {
    /// Looks at `renderer`.
    #[must_use]
    pub fn new(
        renderer: VulkanRenderer,
        mut watcher: Box<dyn Watcher>,
        times: Option<Times>,
    ) -> Self {
        watcher.started(&renderer);
        Self { renderer, watcher, times }
    }
}

impl Drop for Watched {
    fn drop(&mut self) {
        self.watcher.ended(&self.renderer);
    }
}

impl Renderer for Watched {
    fn draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>) {
        self.renderer.draw(state, draw);
    }
    fn try_draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>) -> bool {
        self.renderer.try_draw(state, draw)
    }
    fn wait(&mut self, time: Duration) -> bool {
        self.renderer.wait(time)
    }
    fn prepare(&mut self, state: &dyn EngineState, what: Upcoming<'_>, later: &Later) {
        self.renderer.prepare(state, what, later);
    }
    fn clear(&mut self, state: &mut dyn EngineState, clear: &Clear) {
        self.renderer.clear(state, clear);
    }
    fn dispatch(&mut self, state: &mut dyn EngineState, dispatch: &Dispatch<'_>) {
        self.renderer.dispatch(state, dispatch);
    }
    fn copy(&mut self, state: &mut dyn EngineState, copy: Copy2d) -> bool {
        self.renderer.copy(state, copy)
    }
    fn inline_write(&mut self, at: PAddr, data: &[u8]) {
        self.renderer.inline_write(at, data);
    }
    fn query(&mut self, query: &Query) {
        self.renderer.query(query);
    }
    fn reset_counter(&mut self, counter: QueryKind) {
        self.renderer.reset_counter(counter);
    }
    fn fence(&mut self, done: Box<dyn FnOnce() + Send>) {
        self.renderer.fence(done);
    }
    fn wait_for_idle(&mut self) {
        self.renderer.wait_for_idle();
    }
    fn submit(&mut self) {
        self.renderer.submit();
    }
    fn latest(&mut self, at: PAddr, out: &mut [u8]) -> bool {
        self.renderer.latest(at, out)
    }
    fn newer(&mut self) -> Vec<Range<u64>> {
        self.renderer.newer()
    }
    fn flush(&mut self, at: PAddr, size: u64) {
        self.renderer.flush(at, size);
    }
    fn invalidate(&mut self, at: PAddr, size: u64) {
        self.renderer.invalidate(at, size);
    }
    fn present(
        &mut self,
        layers: &[Layer],
        fences: &[Fence],
        translate: &dyn Fn(&Layer) -> Option<PAddr>,
    ) {
        if let Some(times) = &self.times {
            times.note("game");
        }
        self.renderer.present(layers, fences, translate);
        self.watcher.shown(&mut self.renderer);
    }
    fn read_frame(&mut self) -> Option<Frame> {
        self.renderer.read_frame()
    }
    // What only a renderer after the reference needs.
    fn is_rasterizer(&self) -> bool {
        self.renderer.is_rasterizer()
    }
    fn view(&self) -> Option<Arc<dyn View>> {
        self.renderer.view()
    }
    fn set_semaphores(&mut self, semaphores: Arc<Semaphores>) {
        self.renderer.set_semaphores(semaphores);
    }
    fn initialize_channel(&mut self, id: i32, state: &mut dyn EngineState) {
        self.renderer.initialize_channel(id, state);
    }
    fn bind_channel(&mut self, id: i32, state: &mut dyn EngineState) {
        self.renderer.bind_channel(id, state);
    }
    fn release_channel(&mut self, id: i32) {
        self.renderer.release_channel(id);
    }
    fn draw_indirect(&mut self, state: &mut dyn EngineState) {
        self.renderer.draw_indirect(state);
    }
    fn draw_texture(&mut self, state: &mut dyn EngineState) {
        self.renderer.draw_texture(state);
    }
    fn dispatch_compute(&mut self, state: &mut dyn EngineState, dispatch: &Dispatch<'_>) -> bool {
        self.renderer.dispatch_compute(state, dispatch)
    }
    fn reset_counter_type(&mut self, state: &mut dyn EngineState, query_type: QueryType) {
        self.renderer.reset_counter_type(state, query_type);
    }
    fn query_report(&mut self, state: &mut dyn EngineState, query: &GpuQuery) {
        self.renderer.query_report(state, query);
    }
    fn bind_graphics_uniform_buffer(
        &mut self,
        state: &mut dyn EngineState,
        stage: usize,
        index: u32,
        gpu_addr: GPUVAddr,
        size: u32,
    ) {
        self.renderer.bind_graphics_uniform_buffer(state, stage, index, gpu_addr, size);
    }
    fn disable_graphics_uniform_buffer(
        &mut self,
        state: &mut dyn EngineState,
        stage: usize,
        index: u32,
    ) {
        self.renderer.disable_graphics_uniform_buffer(state, stage, index);
    }
    fn signal_fence(&mut self, func: FenceFunction) {
        self.renderer.signal_fence(func);
    }
    fn sync_operation(&mut self, func: FenceFunction) {
        self.renderer.sync_operation(func);
    }
    fn signal_sync_point(&mut self, func: FenceFunction) {
        self.renderer.signal_sync_point(func);
    }
    fn signal_reference(&mut self) {
        self.renderer.signal_reference();
    }
    fn release_fences(&mut self, force: bool) {
        self.renderer.release_fences(force);
    }
    fn has_pending_fences(&self) -> bool {
        self.renderer.has_pending_fences()
    }
    fn kick_pending_fences(&mut self) {
        self.renderer.kick_pending_fences();
    }
    fn flush_query_results(&mut self, addr: DAddr, size: u64) {
        self.renderer.flush_query_results(addr, size);
    }
    fn flush_all(&mut self) {
        self.renderer.flush_all();
    }
    fn flush_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        self.renderer.flush_region(addr, size, which);
    }
    fn flush_region_for_read(&mut self, addr: DAddr, size: u64) {
        self.renderer.flush_region_for_read(addr, size);
    }
    fn finish_read(&mut self, addr: DAddr, size: u64) {
        self.renderer.finish_read(addr, size);
    }
    fn has_read_downloads(&self) -> bool {
        self.renderer.has_read_downloads()
    }
    fn read_downloads_counter(&self) -> Option<&'static std::sync::atomic::AtomicU32> {
        self.renderer.read_downloads_counter()
    }
    fn read_downloads_may_cover(&self, addr: DAddr, size: u64) -> bool {
        self.renderer.read_downloads_may_cover(addr, size)
    }
    fn is_range_cached(&self, addr: DAddr, size: usize) -> bool {
        self.renderer.is_range_cached(addr, size)
    }
    fn note_report_pending(&mut self, addr: DAddr, size: u64) -> bool {
        self.renderer.note_report_pending(addr, size)
    }
    fn finish_report(&mut self, addr: DAddr, size: u64) {
        self.renderer.finish_report(addr, size);
    }
    fn may_be_gpu_written(&mut self, addr: DAddr, size: u64) -> bool {
        self.renderer.may_be_gpu_written(addr, size)
    }
    fn read_gpu_written_command_list(
        &mut self,
        addr: DAddr,
        out: &mut [u8],
        past_sync: bool,
        pending_tick: Option<&mut u64>,
    ) -> GpuWrittenList {
        self.renderer.read_gpu_written_command_list(addr, out, past_sync, pending_tick)
    }
    fn gpu_written_command_list_page(&mut self, page: DAddr) -> Option<(u32, Vec<u8>)> {
        self.renderer.gpu_written_command_list_page(page)
    }
    fn is_gpu_tick_done(&mut self, tick: u64) -> bool {
        self.renderer.is_gpu_tick_done(tick)
    }
    fn set_split_active(&mut self, active: bool) {
        self.renderer.set_split_active(active);
    }
    fn flush_deferred(&mut self) {
        self.renderer.flush_deferred();
    }
    fn flush_deferred_if_due(&mut self) {
        self.renderer.flush_deferred_if_due();
    }
    fn begin_batch(&mut self) {
        self.renderer.begin_batch();
    }
    fn end_batch(&mut self) {
        self.renderer.end_batch();
    }
    fn note_gpu_written_command_list_synced(&mut self, page: DAddr) {
        self.renderer.note_gpu_written_command_list_synced(page);
    }
    fn flush_gpu_written_command_list_pages(&mut self, pages: &[DAddr]) {
        self.renderer.flush_gpu_written_command_list_pages(pages);
    }
    fn nx2_release_list_slot(&mut self, slot: u32) {
        self.renderer.nx2_release_list_slot(slot);
    }
    fn nx2_snapshot_list_words(
        &mut self,
        state: &mut dyn EngineState,
        device_addr: DAddr,
        count: u32,
        slot: u32,
    ) {
        self.renderer.nx2_snapshot_list_words(state, device_addr, count, slot);
    }
    fn nx2_note_owed_list_word(&mut self, device_addr: DAddr, value: u32) {
        self.renderer.nx2_note_owed_list_word(device_addr, value);
    }
    fn nx2_note_inline_qmd_grid(&mut self, device_addr: DAddr, x: u32, y: u32, z: u32) {
        self.renderer.nx2_note_inline_qmd_grid(device_addr, x, y, z);
    }
    fn nx2_read_list_slots(&mut self, slots: &[u32], words: &mut [u32]) {
        self.renderer.nx2_read_list_slots(slots, words);
    }
    fn must_flush_region(&mut self, addr: DAddr, size: u64, which: CacheType) -> bool {
        self.renderer.must_flush_region(addr, size, which)
    }
    fn get_flush_area(&mut self, addr: DAddr, size: u64) -> RasterizerDownloadArea {
        self.renderer.get_flush_area(addr, size)
    }
    fn has_pending_queries(&mut self, addr: DAddr, size: u64) -> bool {
        self.renderer.has_pending_queries(addr, size)
    }
    fn holds_queries(&mut self, addr: DAddr, size: u64) -> bool {
        self.renderer.holds_queries(addr, size)
    }
    fn may_hold_images_or_reports(&mut self, addr: DAddr, size: u64) -> bool {
        self.renderer.may_hold_images_or_reports(addr, size)
    }
    fn invalidate_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        self.renderer.invalidate_region(addr, size, which);
    }
    fn prepare_region_write(&mut self, addr: DAddr, size: u64, which: CacheType) {
        self.renderer.prepare_region_write(addr, size, which);
    }
    fn inner_invalidation(&mut self, sequences: &[(DAddr, usize)]) {
        self.renderer.inner_invalidation(sequences);
    }
    fn invalidate_inline_data(&mut self, sequences: &[(DAddr, usize)]) {
        self.renderer.invalidate_inline_data(sequences);
    }
    fn invalidate_constant_buffer_data(&mut self, sequences: &[(DAddr, usize)]) {
        self.renderer.invalidate_constant_buffer_data(sequences);
    }
    fn on_cache_invalidation(&mut self, addr: DAddr, size: u64) {
        self.renderer.on_cache_invalidation(addr, size);
    }
    fn on_cache_invalidations(&mut self, ranges: &[(DAddr, u64)]) {
        self.renderer.on_cache_invalidations(ranges);
    }
    fn try_cache_invalidation(&mut self, addr: DAddr, size: u64) -> bool {
        self.renderer.try_cache_invalidation(addr, size)
    }
    fn on_cpu_write(&mut self, addr: DAddr, size: u64) -> bool {
        self.renderer.on_cpu_write(addr, size)
    }
    fn invalidate_gpu_cache(&mut self) {
        self.renderer.invalidate_gpu_cache();
    }
    fn unmap_memory(&mut self, addr: DAddr, size: u64) {
        self.renderer.unmap_memory(addr, size);
    }
    fn modify_gpu_memory(
        &mut self,
        as_id: usize,
        memory: MemoryManager<'_>,
        addr: GPUVAddr,
        size: u64,
    ) {
        self.renderer.modify_gpu_memory(as_id, memory, addr, size);
    }
    fn mappings_changed(&mut self, as_id: usize, memory: MemoryManager<'_>) {
        self.renderer.mappings_changed(as_id, memory);
    }
    fn flush_and_invalidate_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        self.renderer.flush_and_invalidate_region(addr, size, which);
    }
    fn fragment_barrier(&mut self) {
        self.renderer.fragment_barrier();
    }
    fn tiled_cache_barrier(&mut self) {
        self.renderer.tiled_cache_barrier();
    }
    fn flush_commands(&mut self) {
        self.renderer.flush_commands();
    }
    fn tick_frame(&mut self) {
        self.renderer.tick_frame();
    }
    fn accelerate_conditional_rendering(&mut self, state: &mut dyn EngineState) -> bool {
        self.renderer.accelerate_conditional_rendering(state)
    }
    fn accelerate_surface_copy(
        &mut self,
        state: &mut dyn EngineState,
        src: &Surface,
        dst: &Surface,
        copy_config: &Config,
    ) -> bool {
        self.renderer.accelerate_surface_copy(state, src, dst, copy_config)
    }
    fn accelerate_inline_to_memory(
        &mut self,
        state: &mut dyn EngineState,
        address: GPUVAddr,
        memory: &[u8],
    ) {
        self.renderer.accelerate_inline_to_memory(state, address, memory);
    }
    fn buffer_clear(
        &mut self,
        state: &mut dyn EngineState,
        src_address: GPUVAddr,
        amount: u64,
        value: u32,
    ) -> bool {
        self.renderer.buffer_clear(state, src_address, amount, value)
    }
    fn buffer_copy(
        &mut self,
        state: &mut dyn EngineState,
        src_address: GPUVAddr,
        dest_address: GPUVAddr,
        amount: u64,
    ) -> bool {
        self.renderer.buffer_copy(state, src_address, dest_address, amount)
    }
    fn image_to_buffer(
        &mut self,
        state: &mut dyn EngineState,
        copy_info: &ImageCopy,
        src: &ImageOperand,
        dst: &BufferOperand,
    ) -> bool {
        self.renderer.image_to_buffer(state, copy_info, src, dst)
    }
    fn buffer_to_image(
        &mut self,
        state: &mut dyn EngineState,
        copy_info: &ImageCopy,
        src: &BufferOperand,
        dst: &ImageOperand,
    ) -> bool {
        self.renderer.buffer_to_image(state, copy_info, src, dst)
    }
    fn uses_maxwell_gob_layout(
        &mut self,
        state: &mut dyn EngineState,
        address: GPUVAddr,
        size: u64,
    ) -> bool {
        self.renderer.uses_maxwell_gob_layout(state, address, size)
    }
    fn mark_native_layout(&mut self, state: &mut dyn EngineState, address: GPUVAddr, size: u64) {
        self.renderer.mark_native_layout(state, address, size);
    }
    fn has_draw_transform_feedback(&mut self) -> bool {
        self.renderer.has_draw_transform_feedback()
    }
    fn register_transform_feedback(&mut self, tfb_object_addr: GPUVAddr) {
        self.renderer.register_transform_feedback(tfb_object_addr);
    }
    fn load_disk_resources(&mut self, title_id: u64) {
        self.renderer.load_disk_resources(title_id);
    }
}
