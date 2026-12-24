//! Draws a recording on a card and writes each picture that is shown as a PNG.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use nx2_core::{Watched, Watcher};
use nx2_gpu::{Frame, Renderer, Replay};
use nx2_types::{COUNTER_HZ, Clock};
use nx2_vk::{Messages, Options, Report, Step, VulkanRenderer};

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
    frames: Arc<Mutex<Vec<Option<Frame>>>>,
    report: Arc<Mutex<Report>>,
    /// The picture whose steps are told, and the folder for them.
    steps: Option<(usize, PathBuf)>,
}

impl Pictures {
    /// Tells the steps of the next picture when it is the wanted one.
    fn next(&self, renderer: &VulkanRenderer, number: usize) {
        let Some((wanted, folder)) = &self.steps else { return };
        if number != *wanted {
            return renderer.tell(None);
        }
        let (folder, mut count) = (folder.clone(), 0);
        renderer.tell(Some(Box::new(move |step: Step| {
            println!("step {count}: {}", step.what);
            step.uses.iter().for_each(|line| println!("{line}"));
            if let Some(target) = step.target
                && let Err(why) = save(&folder.join(format!("step-{count:04}.png")), &target)
            {
                println!("{why}");
            }
            count += 1;
        })));
    }
}

impl Watcher for Pictures {
    fn started(&mut self, renderer: &VulkanRenderer) {
        self.next(renderer, 0);
    }
    fn shown(&mut self, renderer: &mut VulkanRenderer) {
        let frame = renderer.read_frame();
        let mut frames = self.frames.lock().unwrap_or_else(PoisonError::into_inner);
        frames.push(frame);
        self.next(renderer, frames.len());
    }
    fn ended(&mut self, renderer: &VulkanRenderer) {
        *self.report.lock().unwrap_or_else(PoisonError::into_inner) = renderer.report();
    }
}

/// Runs the recording, with the validation layer where there is one. The renderer's log and the layer's messages are printed.
/// With `steps`, each draw, clear and launch before the picture with that number is printed, too, and has a picture of its
/// target.
pub fn frames(
    file: &Path,
    strict: bool,
    folder: &Path,
    card: Option<&str>,
    steps: Option<usize>,
) -> Result<(), String> {
    std::fs::create_dir_all(folder).map_err(|why| format!("{}: {why}", folder.display()))?;
    let steps = steps.map(|picture| (picture, folder.to_owned()));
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
            let (frames, report, steps) = (pictures.clone(), counts.clone(), steps.clone());
            let pictures = Pictures { frames, report, steps };
            Box::new(Watched::new(renderer, Box::new(pictures), None))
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
    for (number, frame) in frames.lock().map_err(|why| why.to_string())?.iter().enumerate() {
        match frame {
            Some(frame) => save(&folder.join(format!("frame-{number:04}.png")), frame)?,
            None => println!("picture {number}: nothing is shown"),
        }
    }
    result
}

pub fn print(report: &Report) {
    println!("draws: {}, launches: {}", report.draws, report.launches);
    println!("programs that run, and that do not: {:?}", report.programs);
    println!("translations and pipelines, and their time: {:?}", report.made);
    let mut again = report.loaded.clone();
    again.retain(|_, count| *count > 1);
    for (title, counts) in [
        ("left out", &report.left_out),
        ("seen as empty", &report.empty),
        ("loaded more than once", &again),
        ("written back", &report.stored),
    ] {
        println!("{title}: {}", counts.values().sum::<u64>());
        let mut counts: Vec<_> = counts.iter().collect();
        counts.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        counts.into_iter().for_each(|(what, count)| println!("  {count} times {what}"));
    }
}

pub fn save(path: &Path, frame: &Frame) -> Result<(), String> {
    let say = |why: &dyn std::fmt::Display| format!("{}: {why}", path.display());
    let file = File::create(path).map_err(|why| say(&why))?;
    let mut picture = png::Encoder::new(file, frame.width, frame.height);
    picture.set_color(png::ColorType::Rgba);
    picture.set_compression(png::Compression::Fast);
    let mut picture = picture.write_header().map_err(|why| say(&why))?;
    picture.write_image_data(&frame.rgba).map_err(|why| say(&why))
}
