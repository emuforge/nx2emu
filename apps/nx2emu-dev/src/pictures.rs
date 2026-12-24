//! Pictures of a game that runs, as PNGs.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use nx2_core::Watcher;
use nx2_gpu::{Frame, Renderer};
use nx2_vk::{Report, VulkanRenderer};

/// The files are written on their own thread, so that the game does not wait for them.
pub struct Pictures {
    files: Sender<(PathBuf, Frame)>,
    writer: JoinHandle<Result<(), String>>,
    folder: PathBuf,
    every: u32,
    report: Receiver<End>,
    ended: Sender<End>,
}

struct End {
    report: Report,
    failure: Option<String>,
    messages: Vec<String>,
    shown: Vec<Duration>,
}

struct Watch {
    files: Sender<(PathBuf, Frame)>,
    folder: PathBuf,
    every: u32,
    start: Instant,
    shown: Vec<Duration>,
    ended: Sender<End>,
}

impl Pictures {
    pub fn new(folder: &Path, every: u32) -> Result<Self, String> {
        std::fs::create_dir_all(folder).map_err(|why| format!("{}: {why}", folder.display()))?;
        let (files, to_write) = channel::<(PathBuf, Frame)>();
        let writer = std::thread::spawn(move || {
            to_write.iter().try_for_each(|(path, frame)| crate::replay::save(&path, &frame))
        });
        let (ended, report) = channel();
        Ok(Self { files, writer, folder: folder.to_owned(), every, report, ended })
    }

    pub fn watcher(&self) -> Box<dyn Watcher> {
        Box::new(Watch {
            files: self.files.clone(),
            folder: self.folder.clone(),
            every: self.every,
            start: Instant::now(),
            shown: Vec::new(),
            ended: self.ended.clone(),
        })
    }

    /// After the machine is gone: waits for the files, and says what was drawn.
    pub fn finish(self) -> Result<(), String> {
        let end = self.report.recv_timeout(Duration::from_secs(20));
        let end = end.map_err(|_| "the renderer did not end within 20 s")?;
        crate::replay::print(&end.report);
        end.messages.iter().for_each(|line| println!("validation: {line}"));
        if let Some(why) = end.failure {
            println!("the renderer gave up: {why}");
        }
        // How many pictures there were in each second.
        let mut seconds = vec![0u32; end.shown.last().map_or(0, |at| at.as_secs() as usize + 1)];
        end.shown.iter().for_each(|at| seconds[at.as_secs() as usize] += 1);
        println!("{} pictures, in each second: {seconds:?}", end.shown.len());
        drop(self.files);
        self.writer.join().map_err(|_| "the writer of the pictures panicked")?
    }
}

impl Watcher for Watch {
    fn shown(&mut self, renderer: &mut VulkanRenderer) {
        let (number, at) = (self.shown.len() as u32, self.start.elapsed());
        self.shown.push(at);
        if number % self.every != 0 {
            return;
        }
        match renderer.read_frame() {
            Some(frame) => {
                let name = format!("{number:06}-{:07.2}s.png", at.as_secs_f32());
                // The writer has ended after an error, which `finish` gives.
                let _ = self.files.send((self.folder.join(name), frame));
            }
            None => println!("picture {number} at {:.2} s: nothing is shown", at.as_secs_f32()),
        }
    }

    fn ended(&mut self, renderer: &VulkanRenderer) {
        let end = End {
            report: renderer.report(),
            failure: renderer.failure().map(|why| why.to_string()),
            messages: renderer.messages().take(),
            shown: std::mem::take(&mut self.shown),
        };
        // Nobody listens when the machine ended with an error.
        let _ = self.ended.send(end);
    }
}
