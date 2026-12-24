//! A renderer that is looked at: each picture and the end.

use std::time::Duration;

use nx2_gpu::{
    Clear, Copy2d, Dispatch, Draw, EngineState, Frame, Later, Layer, Query, QueryKind, Renderer,
    Upcoming,
};
use nx2_types::{Fence, PAddr};
use nx2_vk::VulkanRenderer;
use std::ops::Range;

use crate::Times;

/// Told about a renderer. All calls come on the front end's thread.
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
}
