//! Draws a recording on a card and writes each picture that is shown as a PNG.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use nx2_core::{Watched, Watcher};
use nx2_gpu::{Frame, Renderer, Replay};
use nx2_lichii::vk_frame_dump::BufferData;
use nx2_lichii::{
    Given, Images, MemoryUse, Messages, Options, Readbacks, Report, Step, VulkanRenderer,
};
use nx2_types::{COUNTER_HZ, Clock};

struct Watch(Instant);

impl Clock for Watch {
    fn ticks(&self) -> u64 {
        (self.0.elapsed().as_secs_f64() * COUNTER_HZ as f64) as u64
    }
    fn unix_seconds(&self) -> i64 {
        0
    }
}

/// Which draws, clears and launches are told of.
#[derive(Clone)]
pub struct Steps {
    /// The picture that they are for.
    pub picture: usize,
    /// The first and the last one, counted from the picture before.
    pub numbers: RangeInclusive<usize>,
    /// What is read back from the card.
    pub readbacks: Readbacks,
}

/// Reads each picture back when it is shown.
struct Pictures {
    /// The files are written on their own thread. When each picture came is printed.
    files: Sender<(PathBuf, Frame)>,
    count: usize,
    start: Instant,
    /// What the card had been given at the last picture.
    given: Given,
    report: Arc<Mutex<Report>>,
    folder: PathBuf,
    steps: Option<Steps>,
    /// Only the times are wanted, and no picture is read back.
    is_timed: bool,
    card_times: Option<CardTimes>,
}

impl Pictures {
    /// Tells the steps of the next picture when it is the wanted one.
    fn next(&self, renderer: &VulkanRenderer, number: usize) {
        let Some(steps) = &self.steps else { return };
        if number != steps.picture {
            return renderer.tell_no_more();
        }
        let folder = self.folder.clone();
        let mut lines = match File::create(folder.join("steps.txt")) {
            Ok(lines) => BufWriter::new(lines),
            Err(why) => return println!("steps.txt: {why}"),
        };
        renderer.tell(
            steps.numbers.clone(),
            steps.readbacks,
            Box::new(move |step: Step| {
                let mut text = format!("step {}: {}\n", step.number, step.what);
                step.uses.iter().for_each(|line| text += &format!("{line}\n"));
                for BufferData { line, hash, data } in step.buffers {
                    text += &format!("  {line}\n");
                    let file = folder.join(format!("buffer_{hash:016x}.bin"));
                    if !data.is_empty()
                        && !file.exists()
                        && let Err(why) = std::fs::write(&file, data)
                    {
                        println!("{}: {why}", file.display());
                    }
                }
                for (name, stats, picture) in step.pictures {
                    text += &format!("  picture {name}: {stats}\n");
                    let file = folder.join(format!("step-{:05}-{name}.png", step.number));
                    if let Some(picture) = picture
                        && let Err(why) = save(&file, &picture)
                    {
                        println!("{why}");
                    }
                }
                // What cannot be written is missing in the file.
                let _ = lines.write_all(text.as_bytes());
            }),
        );
    }
}

impl Watcher for Pictures {
    fn started(&mut self, renderer: &VulkanRenderer) {
        if self.steps.is_some() {
            crate::pictures::keep_programs(renderer, &self.folder);
        }
        self.next(renderer, 0);
    }
    fn shown(&mut self, renderer: &mut VulkanRenderer) {
        let (number, at) = (self.count, self.start.elapsed().as_secs_f64());
        match if self.is_timed { None } else { renderer.read_frame() } {
            Some(frame) => {
                println!("picture {number}: after {at:.3} s");
                let file = self.folder.join(format!("frame-{number:04}.png"));
                // The writer has ended after an error, which `frames` gives.
                let _ = self.files.send((file, frame));
            }
            None if self.is_timed => println!("picture {number}: after {at:.3} s"),
            None => println!("picture {number}: after {at:.3} s, nothing is shown"),
        }
        let given = renderer.report().given;
        println!("  {:?}", given - std::mem::replace(&mut self.given, given));
        print_memory(&renderer.memory_use());
        if let Some(times) = &mut self.card_times {
            times.shown(renderer, number);
        }
        self.count += 1;
        self.next(renderer, self.count);
    }
    fn ended(&mut self, renderer: &VulkanRenderer) {
        print_images(&renderer.images());
        *self.report.lock().unwrap_or_else(PoisonError::into_inner) = renderer.report();
    }
}

/// Runs the recording, with the validation layer where there is one and it is wanted. The renderer's log and the layer's
/// messages are printed.
/// With `steps`, steps.txt gets the draws, clears and launches before one picture.
pub fn frames(
    file: &Path,
    strict: bool,
    folder: &Path,
    options: Options,
    steps: Option<Steps>,
    is_timed: bool,
    card_times: Option<CardTimes>,
) -> Result<(), String> {
    std::fs::create_dir_all(folder).map_err(|why| format!("{}: {why}", folder.display()))?;
    let mut trace = super::open(file)?;
    let (files, to_write) = channel::<(PathBuf, Frame)>();
    let writer = std::thread::spawn(move || {
        to_write.iter().try_for_each(|(path, frame)| save(&path, &frame))
    });
    let messages = Arc::<Mutex<Vec<Arc<Messages>>>>::default();
    let report = Arc::<Mutex<Report>>::default();
    let (folder, heard, counts) = (folder.to_owned(), messages.clone(), report.clone());
    let mut replay = Replay::with_renderer(
        strict,
        Box::new(move |memory| {
            let log = Arc::new(|line: &str| println!("{line}"));
            let clock = Arc::new(Watch(Instant::now()));
            let (regions, ranges) = (memory.sparse_regions.clone(), memory.ranges.clone());
            let guest = memory.physical.clone();
            let renderer = VulkanRenderer::new(guest, &options, clock, log, regions, ranges)
                .unwrap_or_else(|why| panic!("{why}"));
            heard.lock().unwrap_or_else(PoisonError::into_inner).push(renderer.messages());
            let (files, folder, report) = (files.clone(), folder.clone(), counts.clone());
            let pictures = Pictures {
                files,
                count: 0,
                start: Instant::now(),
                report,
                folder,
                steps: steps.clone(),
                given: Given::default(),
                is_timed,
                card_times: card_times.clone(),
            };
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
    writer.join().map_err(|_| "the writer of the pictures panicked")??;
    result
}

pub fn print_memory(memory: &MemoryUse) {
    let parts = [memory.held, memory.used, memory.buffers, memory.staging];
    let [held, used, buffers, staging] = parts.map(|bytes| bytes >> 20);
    let driver = memory.driver.unwrap_or(0) >> 20;
    println!(
        "  MiB on the card: {held} held, {used} used, {buffers} of it buffers; {staging} staging; \
         {driver} for the driver"
    );
}

pub fn print_images(images: &Images) {
    let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
    println!(
        "MiB of the card's memory that images have, whole ones and those with memory in parts:"
    );
    for (format, [whole, parts]) in &images.formats {
        println!("  {:8.1} {:8.1} {format}", mib(*whole), mib(*parts));
    }
    println!("the largest:");
    for (name, size) in &images.largest {
        println!("  {:8.1} {name}", mib(*size));
    }
}

type Waits = BTreeMap<String, (u64, std::time::Duration)>;

/// The pictures while which the card's work is timed.
#[derive(Clone)]
pub struct CardTimes {
    pub from: usize,
    pub to: usize,
    /// The waits before the first of them.
    before: Waits,
}

impl CardTimes {
    /// `FROM-TO`.
    pub fn parse(text: &str) -> Option<Self> {
        let (from, to) = text.split_once('-')?;
        Some(Self { from: from.parse().ok()?, to: to.parse().ok()?, before: Waits::new() })
    }

    /// After a picture was shown.
    pub fn shown(&mut self, renderer: &VulkanRenderer, number: usize) {
        if number == self.from {
            renderer.time_card(true);
            self.before = renderer.report().waits;
        } else if number == self.to {
            renderer.time_card(false);
            println!("pictures {} to {}:", self.from, self.to);
            let mut report = renderer.report();
            print_card(&report);
            for (who, (count, time)) in &self.before {
                let sum = report.waits.entry(who.clone()).or_default();
                *sum = (sum.0 - count, sum.1.saturating_sub(*time));
            }
            print_waits(&report.waits);
        }
    }
}

/// Who waited for the card how often, and for how long.
fn print_waits(waits: &Waits) {
    println!("waits, by who asked, and their time:");
    waits.iter().for_each(|(who, count)| println!("  {who}: {count:?}"));
}

/// What the card took the most time for.
fn print_card(report: &Report) {
    let mut all: Vec<_> = report.card.iter().collect();
    all.sort_by_key(|(_, (_, time))| std::cmp::Reverse(*time));
    let sum: std::time::Duration = all.iter().map(|(_, (_, time))| *time).sum();
    if !all.is_empty() {
        println!("what the card did, how often, and for how long, {sum:?} in all:");
        all.iter().take(60).for_each(|(kind, count)| println!("  {kind}: {count:?}"));
    }
}

pub fn print(report: &Report) {
    println!("draws: {}, launches: {}", report.draws, report.launches);
    let [soon, later] = report.again;
    println!(
        "images dropped to have room: {}, made again within 60 pictures: {soon}, and later: {later}",
        report.dropped
    );
    let [found, waited] = report.read_back;
    println!(
        "pages that the guest read back: {found} from a copy, {waited} after a wait for all work"
    );

    println!("copies from image to image of what several have: {}", report.shared);
    println!("programs that run, and that do not: {:?}", report.programs);
    println!("translations and pipelines, and their time: {:?}", report.made);
    println!("the picture that waited longest for them: {:?}", report.longest);
    println!("{:?}", report.given);
    print_card(report);
    print_waits(&report.waits);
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
