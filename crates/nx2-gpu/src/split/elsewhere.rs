//! What the front of the split has in the place of a renderer.

use std::ops::Range;
use std::sync::Arc;

use nx2_types::{Fence, PAddr};

use crate::log;
use crate::nx2::Semaphores;
use crate::port::Layer;
use crate::renderer::{Clear, Copy2d, Dispatch, Draw, EngineState, Frame, Query, Renderer};

/// The renderer is on the back. A call that comes here is a mistake, and is logged.
pub(crate) struct Elsewhere;

fn missing(what: &str) {
    log::missing(&format!("{what}, which the front of the split asks for"));
}

impl Renderer for Elsewhere {
    fn is_rasterizer(&self) -> bool {
        true
    }
    fn set_semaphores(&mut self, _: Arc<Semaphores>) {
        // The real renderer on the split back already received the shared `Arc<Semaphores>` in
        // `Split::start` -> `Gpu::back`.
    }
    fn has_pending_fences(&self) -> bool {
        false
    }
    fn draw(&mut self, _: &mut dyn EngineState, _: &Draw<'_>) {
        missing("a draw");
    }
    fn clear(&mut self, _: &mut dyn EngineState, _: &Clear) {
        missing("a clear");
    }
    fn dispatch(&mut self, _: &mut dyn EngineState, _: &Dispatch<'_>) {
        missing("a launch");
    }
    fn copy(&mut self, _: &mut dyn EngineState, _: Copy2d) -> bool {
        missing("a copy");
        false
    }
    fn inline_write(&mut self, _: PAddr, _: &[u8]) {
        missing("a write");
    }
    fn query(&mut self, _: &Query) {
        missing("a report");
    }
    /// The call is dropped, so that nobody waits for it.
    fn fence(&mut self, _: Box<dyn FnOnce() + Send>) {
        missing("a fence");
    }
    fn wait_for_idle(&mut self) {
        missing("WaitForIdle");
    }
    fn submit(&mut self) {
        missing("a submission");
    }
    fn flush(&mut self, _: PAddr, _: u64) {
        missing("a flush");
    }
    fn latest(&mut self, _: PAddr, _: &mut [u8]) -> bool {
        missing("the newest bytes");
        false
    }
    fn newer(&mut self) -> Vec<Range<u64>> {
        Vec::new()
    }
    fn invalidate(&mut self, _: PAddr, _: u64) {
        missing("an invalidation");
    }
    fn present(&mut self, _: &[Layer], _: &[Fence], _: &dyn Fn(&Layer) -> Option<PAddr>) {
        missing("a present");
    }
    fn read_frame(&mut self) -> Option<Frame> {
        missing("the picture");
        None
    }
}
