//! Draws a recording on a card and writes each picture that is shown as a PNG.

use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use nx2_gpu::{Clear, Copy2d, Dispatch, Draw, EngineState, Frame, Layer, Query, Renderer, Replay};
use nx2_types::{COUNTER_HZ, Clock, Fence, PAddr};
use nx2_vk::{Messages, Options, Report, VulkanRenderer};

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
    report: Arc<Mutex<Report>>,
}

impl Drop for Pictures {
    fn drop(&mut self) {
        *self.report.lock().unwrap_or_else(PoisonError::into_inner) = self.renderer.report();
    }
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

/// Runs the recording, with the validation layer where there is one. The renderer's log and the layer's messages are printed.
pub fn frames(file: &Path, strict: bool, folder: &Path, card: Option<&str>) -> Result<(), String> {
    let mut trace = super::open(file)?;
    let options = Options { card: card.map(str::to_owned), validation: true };
    let frames = Arc::<Mutex<Vec<Option<Frame>>>>::default();
    let messages = Arc::<Mutex<Vec<Arc<Messages>>>>::default();
    let report = Arc::<Mutex<Report>>::default();
    let (pictures, heard, counts) = (frames.clone(), messages.clone(), report.clone());
    let mut replay = Replay::with_renderer(
        strict,
        Box::new(move |memory| {
            let log = Arc::new(|line: &str| println!("{line}"));
            let clock = Arc::new(Watch(Instant::now()));
            let renderer = VulkanRenderer::new(memory.clone(), &options, clock, log)
                .unwrap_or_else(|why| panic!("{why}"));
            heard.lock().unwrap_or_else(PoisonError::into_inner).push(renderer.messages());
            Box::new(Pictures { renderer, frames: pictures.clone(), report: counts.clone() })
        }),
    );
    let result = replay.run(&mut trace, |_| {});
    super::list("not understood", &replay.gpu.shared.unknown);
    drop(replay);
    let report = report.lock().map_err(|why| why.to_string())?;
    print(&report);
    for line in messages.lock().map_err(|why| why.to_string())?.iter().flat_map(|all| all.take()) {
        println!("validation: {line}");
    }
    std::fs::create_dir_all(folder).map_err(|why| format!("{}: {why}", folder.display()))?;
    for (number, frame) in frames.lock().map_err(|why| why.to_string())?.iter().enumerate() {
        match frame {
            Some(frame) => save(&folder.join(format!("frame-{number:04}.png")), frame)?,
            None => println!("picture {number}: nothing is shown"),
        }
    }
    result
}

fn print(report: &Report) {
    println!("draws: {}, launches: {}", report.draws, report.launches);
    println!("programs that run, and that do not: {:?}", report.programs);
    for (title, counts) in [
        ("left out", &report.left_out),
        ("seen as empty", &report.empty),
        ("written back", &report.stored),
    ] {
        println!("{title}: {}", counts.values().sum::<u64>());
        let mut counts: Vec<_> = counts.iter().collect();
        counts.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        counts.into_iter().for_each(|(what, count)| println!("  {count} times {what}"));
    }
}

fn save(path: &Path, frame: &Frame) -> Result<(), String> {
    let say = |why: &dyn std::fmt::Display| format!("{}: {why}", path.display());
    let file = File::create(path).map_err(|why| say(&why))?;
    let mut picture = png::Encoder::new(file, frame.width, frame.height);
    picture.set_color(png::ColorType::Rgba);
    let mut picture = picture.write_header().map_err(|why| say(&why))?;
    picture.write_image_data(&frame.rgba).map_err(|why| say(&why))
}
