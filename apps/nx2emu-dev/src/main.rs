//! The developer's program: looks into game files, boots one with traces, replays recorded graphics work and translates
//! single shaders. Each part of nx2emu adds its own command.
#![forbid(unsafe_code)]

mod pictures;
mod replay;

use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use nx2_core::{Drawing, Machine, Options};
use pictures::Pictures;

const USAGE: &str = "\
use: nx2emu-dev mount FILE     what is in a .nx or .nup file
     nx2emu-dev verify FILE    reads all of it and checks every byte
     nx2emu-dev boot FILE [--strict] [--trace svc] [--seconds N] [--jit | --check-jit]
                          [--no-drawing | --frames FOLDER [--every N] [--card NAME] [--validate]]
                               runs it. A trace holds the game's own messages. --frames draws, and writes every Nth
                               picture (60) as a PNG. Without that and --no-drawing it ends at the first command
                               list for the graphics processor
     nx2emu-dev replay TRACE [--strict]
                               runs recorded graphics work (.lxtrace) and counts what is in it
     nx2emu-dev replay TRACE --frames FOLDER [--card NAME] [--strict]
                               draws it and writes each picture that is shown as a PNG";

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let result = match arguments[..] {
        ["mount", file] => mount(Path::new(file)),
        ["boot", file, ref options @ ..] => boot(Path::new(file), options),
        ["replay", file, ref options @ ..] => run_replay(Path::new(file), options),
        ["verify", file] => nx2_core::verify(Path::new(file))
            .map(|()| println!("every checksum is right"))
            .map_err(|why| why.to_string()),
        _ => Err(USAGE.into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("{why}");
            ExitCode::FAILURE
        }
    }
}

fn mount(file: &Path) -> Result<(), String> {
    let title = nx2_core::open(file).map_err(|why| why.to_string())?;
    println!("{:016x} version {}", title.program_id, title.version);
    println!("romfs: {} files", title.romfs.0.len());
    for (path, file) in &title.exefs.0 {
        println!("exefs/{path}: {} bytes", file.size());
    }
    Ok(())
}

fn run_replay(file: &Path, mut options: &[&str]) -> Result<(), String> {
    let (mut strict, mut folder, mut card) = (false, None, None);
    while !options.is_empty() {
        options = match options {
            ["--strict", rest @ ..] => {
                strict = true;
                rest
            }
            ["--frames", name, rest @ ..] => {
                folder = Some(Path::new(*name));
                rest
            }
            ["--card", name, rest @ ..] => {
                card = Some(*name);
                rest
            }
            _ => return Err(USAGE.into()),
        };
    }
    match folder {
        Some(folder) => replay::frames(file, strict, folder, card),
        None if card.is_none() => replay::replay(file, strict),
        None => Err(USAGE.into()),
    }
}

fn boot(file: &Path, mut options: &[&str]) -> Result<(), String> {
    let (mut machine, mut seconds) = (Options::default(), None);
    let mut counts = None;
    let (mut folder, mut every, mut card) = (None, 60, nx2_vk::Options::default());
    while !options.is_empty() {
        options = match options {
            ["--strict", rest @ ..] => {
                machine.strict = true;
                rest
            }
            ["--no-drawing", rest @ ..] => {
                machine.drawing = Drawing::Count;
                rest
            }
            ["--frames", name, rest @ ..] => {
                folder = Some(Path::new(*name));
                rest
            }
            ["--every", number, rest @ ..] => {
                every = number.parse().ok().filter(|number| *number > 0).ok_or(USAGE)?;
                rest
            }
            ["--card", name, rest @ ..] => {
                card.card = Some((*name).to_owned());
                rest
            }
            ["--validate", rest @ ..] => {
                card.validation = true;
                rest
            }
            // The second runs each block in the interpreter too, and stops at the first difference.
            [which @ ("--jit" | "--check-jit"), rest @ ..] => {
                let options =
                    nx2_jit::Options { check: *which == "--check-jit", ..Default::default() };
                let jit = nx2_jit::Jit::new(options)
                    .ok_or("the processor has no BMI1, BMI2, LZCNT, SSE4.1 or FMA")?;
                counts = Some(jit.counts());
                machine.cpu = Some(Box::new(move |space, clock| jit.core(space, clock)));
                rest
            }
            ["--trace", "svc", rest @ ..] => {
                machine.trace = Some(Box::new(|line| println!("{line}")));
                rest
            }
            ["--seconds", number, rest @ ..] => {
                seconds = Some(number.parse().map_err(|_| USAGE)?);
                rest
            }
            _ => return Err(USAGE.into()),
        };
    }
    let title = nx2_core::open(file).map_err(|why| why.to_string())?;
    let pictures = folder.map(|folder| Pictures::new(folder, every)).transpose()?;
    if let Some(pictures) = &pictures {
        let log = std::sync::Arc::new(|line: &str| eprintln!("{line}"));
        machine.drawing = Drawing::Card(card, pictures.watcher(), log);
    }
    let mut machine = Machine::load(&title, machine)?;
    let (stop, start) = (AtomicBool::new(false), Instant::now());
    let ended = std::thread::scope(|scope| {
        let run = scope.spawn(|| machine.run(&stop));
        while !run.is_finished() {
            if seconds.is_some_and(|limit| start.elapsed() >= Duration::from_secs(limit)) {
                stop.store(true, Ordering::Relaxed);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        run.join().expect("the machine does not panic")
    });
    eprintln!(
        "after {:.1} s: {}",
        start.elapsed().as_secs_f32(),
        match ended {
            None => "stopped, as the time is over".into(),
            Some(why) => format!("{why:?}"),
        }
    );
    if let Some(counts) = counts {
        eprintln!("{counts}");
    }
    if let Some(left_out) = machine.left_out() {
        eprintln!("{left_out}");
    }
    drop(machine);
    pictures.map_or(Ok(()), Pictures::finish)
}
