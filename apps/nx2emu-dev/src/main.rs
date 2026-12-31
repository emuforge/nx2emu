//! The developer's program: looks into game files, boots one with traces, replays recorded graphics work and translates
//! single shaders. Each part of nx2emu adds its own command.
#![forbid(unsafe_code)]

mod pictures;
mod replay;
mod wav;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use nx2_core::{
    Anisotropy, Drawing, GpuAccuracy, Machine, MemoryUse, Options, Resolution, Settings,
    TextureCompression, hid,
};
use nx2_render::Readbacks;
use nx2_render::vk_frame_dump::Pictures as StepPictures;
use nx2_types::COUNTER_HZ;
use pictures::Pictures;

const USAGE: &str = "\
use: nx2emu-dev mount FILE     what is in a .nx or .nup file
     nx2emu-dev verify FILE    reads all of it and checks every byte
     nx2emu-dev boot FILE [--strict] [--trace svc] [--seconds N] [--jit | --check-jit]
                          [--no-drawing | --frames FOLDER [--every N] [--steps N] [--card-times FROM-TO] [--card NAME] [--validate]
                                          [--cache FOLDER]]
                          [--inputs FILE] [--times FILE] [--sound FILE] [--threads]
                          [--handheld] [--dock-at SECONDS] [--fps-limit N] [--vsync HZ] [SETTINGS]
                               runs it. A trace holds the game's own messages. --frames draws, and writes every Nth
                               picture (60) as a PNG. Without that and --no-drawing it ends at the first command
                               list for the graphics processor. A line of --inputs is SECONDS PLAYER BUTTONS LX LY RX RY:
                               what a player, from 0, holds from a time on, with the bits of the buttons in hex.
                               --times writes when the clock starts and when a picture is handed over.
                               --sound writes a WAV. --threads says at the end what the game's threads wait for.
                               --handheld starts out of the dock, and --dock-at changes between the two after a time.
                               --fps-limit holds pictures back, and --vsync is how often the display refreshes (60).
                               --steps writes each draw and launch from picture N on to steps.txt, which is slow,
                               and all programs to the folder programs. --cache keeps what makes the next start faster.
                               --card-times FROM-TO says how long the card took for what between two pictures
     nx2emu-dev replay TRACE [--strict]
                               runs recorded graphics work (.lxtrace) and counts what is in it
     nx2emu-dev replay TRACE --frames FOLDER [--card NAME] [--steps PICTURE[:FIRST[-LAST]] [--step-pictures each|passes] [--step-buffers]]
                          [--no-validation] [--times] [--card-times FROM-TO] [--strict] [--cache FOLDER] [SETTINGS]
                               draws it and writes each picture that is shown as a PNG, and says when it came.
                               With --times it only says when, and reads no picture. Take --no-validation with it.
                               --steps says of each draw, clear and launch before that picture what it used, in steps.txt.
                               --step-pictures writes colour target 0 after each of them, or each colour target when a
                               pass ends, and in both cases the images that a launch wrote, with their values' range.
                               --step-buffers writes what the buffers of each have on the card, up to 4 MiB, and compares it with
                               the guest's memory
SETTINGS are those of the app that the renderer reads. The first of each is the default:
     --resolution 1|1/4|1/2|3/4|5/4|3/2|2|3|4|5|6|7|8
     --anisotropy auto|game|2|4|8|16
     --textures bc3|bc1|exact  what becomes of ASTC on a card that cannot read it
     --memory conservative|aggressive
     --wait-for-shaders        no draw is left out while its program is compiled. A replay always waits";

fn main() -> ExitCode {
    nx2_core::configure_nvidia_shader_disk_cache();
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let result = match arguments[..] {
        ["--help"] | ["-h"] | ["help"] => {
            println!("{USAGE}");
            Ok(())
        }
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
    let (mut strict, mut folder, mut card, mut steps) = (false, None, None, None);
    let (mut validation, mut is_timed) = (true, false);
    // Pictures would depend on how long programs take to compile (replay.cpp:288-289).
    let mut settings = Settings { asynchronous_shaders: false, ..Settings::default() };
    let (mut cache, mut card_times, mut readbacks) = (None, None, Readbacks::default());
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
            ["--steps", number, rest @ ..] => {
                let (picture, range) = number.split_once(':').unwrap_or((number, "0"));
                let (first, last) = range.split_once('-').unwrap_or((range, "999999999"));
                let number = |text: &str| text.parse().map_err(|_| USAGE.to_owned());
                steps = Some((number(picture)?, number(first)?..=number(last)?));
                rest
            }
            ["--step-pictures", "each", rest @ ..] => {
                readbacks.pictures = StepPictures::Steps;
                rest
            }
            ["--step-pictures", "passes", rest @ ..] => {
                readbacks.pictures = StepPictures::Passes;
                rest
            }
            ["--step-buffers", rest @ ..] => {
                readbacks.buffers = true;
                rest
            }
            ["--cache", name, rest @ ..] => {
                cache = Some(PathBuf::from(name));
                rest
            }
            ["--no-validation", rest @ ..] => {
                validation = false;
                rest
            }
            ["--card-times", pictures, rest @ ..] => {
                card_times = Some(replay::CardTimes::parse(pictures).ok_or(USAGE)?);
                rest
            }
            ["--times", rest @ ..] => {
                is_timed = true;
                rest
            }
            _ => setting(&mut settings, options).ok_or(USAGE)?,
        };
    }
    match folder {
        Some(folder) => {
            let card = card.map(str::to_owned);
            let options = nx2_render::Options { card, validation, settings, cache };
            let steps =
                steps.map(|(picture, numbers)| replay::Steps { picture, numbers, readbacks });
            replay::frames(file, strict, folder, options, steps, is_timed, card_times)
        }
        None if card.is_none() && steps.is_none() => replay::replay(file, strict),
        None => Err(USAGE.into()),
    }
}

/// Reads one of the renderer's settings, and gives the options after it. `None`: the first option is not one.
fn setting<'a, 'b>(settings: &mut Settings, options: &'a [&'b str]) -> Option<&'a [&'b str]> {
    let (name, rest) = options.split_first()?;
    if *name == "--wait-for-shaders" {
        settings.asynchronous_shaders = false;
        return Some(rest);
    }
    let (value, rest) = rest.split_first()?;
    match *name {
        "--resolution" => {
            settings.resolution = match *value {
                "1/4" => Resolution::Quarter,
                "1/2" => Resolution::Half,
                "3/4" => Resolution::ThreeQuarters,
                "1" => Resolution::Native,
                "5/4" => Resolution::FiveQuarters,
                "3/2" => Resolution::OneAndAHalf,
                "2" => Resolution::Double,
                "3" => Resolution::Triple,
                "4" => Resolution::Quadruple,
                "5" => Resolution::Quintuple,
                "6" => Resolution::Sextuple,
                "7" => Resolution::Septuple,
                "8" => Resolution::Octuple,
                _ => return None,
            }
        }
        "--anisotropy" => {
            settings.anisotropy = match *value {
                "auto" => Anisotropy::Automatic,
                "game" => Anisotropy::Game,
                "2" => Anisotropy::X2,
                "4" => Anisotropy::X4,
                "8" => Anisotropy::X8,
                "16" => Anisotropy::X16,
                _ => return None,
            }
        }
        "--textures" => {
            settings.texture_compression = match *value {
                "exact" => TextureCompression::Uncompressed,
                "bc1" => TextureCompression::Bc1,
                "bc3" => TextureCompression::Bc3,
                _ => return None,
            }
        }
        "--memory" => {
            settings.memory_use = match *value {
                "conservative" => MemoryUse::Conservative,
                "aggressive" => MemoryUse::Aggressive,
                _ => return None,
            }
        }
        "--gpu-accuracy" => {
            settings.gpu_accuracy = match *value {
                "normal" => GpuAccuracy::Normal,
                "high" => GpuAccuracy::High,
                _ => return None,
            }
        }
        _ => return None,
    }
    Some(rest)
}

fn boot(file: &Path, mut options: &[&str]) -> Result<(), String> {
    let (mut machine, mut seconds) = (Options::default(), None);
    let mut counts = None;
    let mut sound = None;
    let mut steps = None;
    let mut card_times = None;
    let mut threads = false;
    let (mut dock_at, mut vsync_hz) = (None, 60);
    let (mut folder, mut every, mut card, mut inputs) =
        (None, 60, nx2_render::Options::default(), None);
    while !options.is_empty() {
        options = match options {
            ["--strict", rest @ ..] => {
                machine.strict = true;
                rest
            }
            ["--dock-at", number, rest @ ..] => {
                dock_at = Some(number.parse().map_err(|_| USAGE)?);
                rest
            }
            ["--vsync", number, rest @ ..] => {
                vsync_hz = number.parse().map_err(|_| USAGE)?;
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
            ["--inputs", name, rest @ ..] => {
                inputs = Some(Path::new(*name));
                rest
            }
            ["--sound", name, rest @ ..] => {
                let wav = std::sync::Arc::new(wav::Wav::new(Path::new(*name))?);
                sound = Some(wav.clone());
                machine.sound = Some(wav);
                rest
            }
            ["--times", name, rest @ ..] => {
                machine.times = Some(nx2_core::Times::new(Path::new(*name))?);
                rest
            }
            ["--steps", number, rest @ ..] => {
                steps = Some(number.parse().map_err(|_| USAGE)?);
                rest
            }
            ["--card-times", pictures, rest @ ..] => {
                card_times = Some(replay::CardTimes::parse(pictures).ok_or(USAGE)?);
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
            ["--cache", name, rest @ ..] => {
                card.cache = Some(PathBuf::from(name));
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
                let jit = nx2_jit::Jit::new(options).ok_or(
                    "the processor has no BMI1, BMI2, LZCNT, SSE4.2, PCLMULQDQ, AVX2 or FMA",
                )?;
                counts = Some(jit.counts());
                machine.cpu = Some(Box::new(move |space, clock| jit.core(space, clock)));
                rest
            }
            ["--trace", "svc", rest @ ..] => {
                machine.trace = Some(Box::new(|line| println!("{line}")));
                rest
            }
            ["--threads", rest @ ..] => {
                threads = true;
                rest
            }
            ["--seconds", number, rest @ ..] => {
                seconds = Some(number.parse().map_err(|_| USAGE)?);
                rest
            }
            ["--handheld", rest @ ..] => {
                machine.settings.docked = false;
                rest
            }
            ["--fps-limit", number, rest @ ..] => {
                machine.settings.fps_limit = number.parse().map_err(|_| USAGE)?;
                rest
            }
            _ => setting(&mut machine.settings, options).ok_or(USAGE)?,
        };
    }
    let title = nx2_core::open(file).map_err(|why| why.to_string())?;
    let pictures =
        folder.map(|folder| Pictures::new(folder, every, steps, card_times)).transpose()?;
    if let Some(pictures) = &pictures {
        let log = std::sync::Arc::new(|line: &str| eprintln!("{line}"));
        machine.drawing = Drawing::Card(card, pictures.watcher(), log);
    }
    let docked = machine.settings.docked;
    let mut machine = Machine::load(&title, machine)?;
    let applet = machine.applet().clone();
    let display = machine.display();
    display.set(nx2_core::DisplaySettings { vsync_hz, ..display.settings() });
    if let Some(file) = inputs {
        let text =
            std::fs::read_to_string(file).map_err(|why| format!("{}: {why}", file.display()))?;
        for (number, line) in text.lines().enumerate().filter(|(_, line)| !line.trim().is_empty()) {
            let (seconds, player, pad) = input(line).ok_or_else(|| {
                format!("{}:{}: not an input: {line}", file.display(), number + 1)
            })?;
            machine.pads().set_at((seconds * COUNTER_HZ as f64) as u64, player, Some(pad));
        }
    }
    let (stop, start) = (AtomicBool::new(false), Instant::now());
    let ended = std::thread::scope(|scope| {
        let run = scope.spawn(|| machine.run(&stop));
        while !run.is_finished() {
            if seconds.is_some_and(|limit| start.elapsed() >= Duration::from_secs(limit)) {
                stop.store(true, Ordering::Relaxed);
            }
            if dock_at.is_some_and(|at| start.elapsed() >= Duration::from_secs(at)) {
                applet.set_docked(!docked);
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
    for line in machine.unanswered() {
        eprintln!("services: {line}");
    }
    if let Some(counts) = counts {
        eprintln!("{counts}");
    }
    if let Some(left_out) = machine.left_out() {
        eprintln!("{left_out}");
    }
    if threads {
        eprint!("{}", machine.threads());
    }
    drop(machine);
    if let Some(sound) = sound {
        sound.finish()?;
    }
    pictures.map_or(Ok(()), Pictures::finish)
}

/// `SECONDS PLAYER BUTTONS LX LY RX RY`. What is missing at the end is 0.
fn input(line: &str) -> Option<(f64, usize, hid::Pad)> {
    let mut words = line.split_whitespace();
    let seconds = words.next()?.parse().ok().filter(|seconds: &f64| *seconds >= 0.0)?;
    let player = words.next()?.parse().ok().filter(|player| *player < hid::PLAYERS)?;
    let buttons = u32::from_str_radix(words.next()?, 16).ok()?;
    let mut stick = || words.next().map_or(Some(0), |word| word.parse().ok());
    let (left, right) = ([stick()?, stick()?], [stick()?, stick()?]);
    Some((seconds, player, hid::Pad { buttons, left, right, ..hid::Pad::default() }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_setting_is_read_with_its_value() {
        let mut settings = Settings::default();
        let rest = setting(&mut settings, &["--resolution", "3/4", "--strict"]);
        assert_eq!(rest, Some(&["--strict"][..]));
        assert_eq!(setting(&mut settings, &["--wait-for-shaders"]), Some(&[][..]));
        let wanted = Settings {
            resolution: Resolution::ThreeQuarters,
            asynchronous_shaders: false,
            ..Settings::default()
        };
        assert_eq!(settings, wanted);
        for wrong in [&["--resolution"][..], &["--textures", "bc7"], &["--other", "1"]] {
            assert_eq!(setting(&mut settings, wrong), None);
        }
    }

    #[test]
    fn a_line_of_inputs_has_a_time_a_player_buttons_and_sticks() {
        let (seconds, player, pad) = input("12.5 1 401 -32767 5").unwrap();
        assert_eq!((seconds, player, pad.buttons), (12.5, 1, 0x401));
        assert_eq!((pad.left, pad.right), ([-32767, 5], [0, 0]));
        assert!(
            ["", "1 0", "1 8 0", "-1 0 0", "1 0 g", "1 0 1 x"]
                .iter()
                .all(|line| input(line).is_none())
        );
    }
}
