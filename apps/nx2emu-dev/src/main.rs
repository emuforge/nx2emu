//! The developer's program: looks into game files, boots one with traces, replays recorded graphics work and translates
//! single shaders. Each part of nx2emu adds its own command.
#![forbid(unsafe_code)]

use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "\
use: nx2emu-dev mount FILE     what is in a .nx or .nup file
     nx2emu-dev verify FILE    reads all of it and checks every byte";

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let result = match arguments[..] {
        ["mount", file] => mount(Path::new(file)),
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
