//! Runs a recording on a card, with the validation layer, and writes each picture that is shown as a PNG.
//!
//! `cargo run -p nx2-vk --example replay -- TRACE FOLDER [CARD]`. It prints the renderer's log and the layer's messages.

use std::error::Error;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use nx2_gpu::{
    Clear, Copy2d, Dispatch, Draw, EngineState, Frame, Layer, Query, Renderer, Replay, TraceReader,
};
use nx2_types::{COUNTER_HZ, Clock, Fence, PAddr};
use nx2_vk::{Messages, Options, VulkanRenderer};

struct Watch(Instant);

impl Clock for Watch {
    fn ticks(&self) -> u64 {
        (self.0.elapsed().as_secs_f64() * COUNTER_HZ as f64) as u64
    }
    fn unix_seconds(&self) -> i64 {
        0
    }
}

/// Reads each picture back when it is shown.
struct Pictures {
    renderer: VulkanRenderer,
    frames: Arc<Mutex<Vec<Option<Frame>>>>,
}

impl Renderer for Pictures {
    fn draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>) {
        self.renderer.draw(state, draw);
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
    fn fence(&mut self, done: Box<dyn FnOnce() + Send>) {
        self.renderer.fence(done);
    }
    fn wait_for_idle(&mut self) {
        self.renderer.wait_for_idle();
    }
    fn submit(&mut self) {
        self.renderer.submit();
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
        self.renderer.present(layers, fences, translate);
        let frame = self.renderer.read_frame();
        self.frames.lock().unwrap_or_else(PoisonError::into_inner).push(frame);
    }
    fn read_frame(&mut self) -> Option<Frame> {
        self.renderer.read_frame()
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let ([trace, folder] | [trace, folder, _]) = &arguments[..] else {
        return Err("replay TRACE FOLDER [CARD]".into());
    };
    let options = Options { card: arguments.get(2).cloned(), validation: true };
    let mut trace = TraceReader::new(BufReader::new(File::open(trace)?))?;
    let frames = Arc::<Mutex<Vec<Option<Frame>>>>::default();
    let messages = Arc::<Mutex<Vec<Arc<Messages>>>>::default();
    let (pictures, heard) = (frames.clone(), messages.clone());
    let mut replay = Replay::with_renderer(
        false,
        Box::new(move |memory| {
            let log = Arc::new(|line: &str| println!("{line}"));
            let clock = Arc::new(Watch(Instant::now()));
            let renderer = VulkanRenderer::new(memory.clone(), &options, clock, log)
                .unwrap_or_else(|why| panic!("{why}"));
            println!("on {}", renderer.card());
            heard.lock().unwrap_or_else(PoisonError::into_inner).push(renderer.messages());
            Box::new(Pictures { renderer, frames: pictures.clone() })
        }),
    );
    let result = replay.run(&mut trace, |_| {});
    drop(replay);
    let messages = messages.lock().map_err(|why| why.to_string())?;
    for line in messages.iter().flat_map(|messages| messages.take()) {
        println!("validation: {line}");
    }
    std::fs::create_dir_all(folder)?;
    for (number, frame) in frames.lock().map_err(|why| why.to_string())?.iter().enumerate() {
        let Some(frame) = frame else {
            println!("picture {number}: nothing is shown");
            continue;
        };
        let file = File::create(Path::new(folder).join(format!("frame-{number:04}.png")))?;
        let mut picture = png::Encoder::new(file, frame.width, frame.height);
        picture.set_color(png::ColorType::Rgba);
        picture.write_header()?.write_image_data(&frame.rgba)?;
    }
    Ok(result?)
}
