//! Unattended batch runner and interactive session lab for `nx2emu`.
//!
//! Built on `forge-lab`, `nx2-core`, and `jpeg-encoder`. Opens all `.nx` and
//! `.nup` containers strictly read-only, runs each swept title in an isolated
//! subprocess with a wall-clock timeout, refuses titles listed in
//! `forge_lab::data::BLOCKED`, and refuses to `pack` builds stamped with
//! `-dirty` by `build.rs`.
#![forbid(unsafe_code)]

mod identify;
mod server;
mod session;
mod sweep;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use forge_lab::report::Outcome;

const LONGEST_SECONDS: u64 = 3600;
const MAX_JOBS: u64 = 64;
const DEFAULT_OUT: &str = "local/lab";
const DEFAULT_SERVE_OUT: &str = "local/lab/serve";

const USAGE: &str = "\
usage:
  nx2emu-lab identify GAME|FOLDER...
      identify Switch 2 containers (.nx/.nup) read-only
  nx2emu-lab sweep GAME|FOLDER... [--jobs N] [--seconds N] [--again OUTCOME] [--out DIR]
      run each title in its own subprocess with a wall-clock timeout, writing
      sweep.json and up to 2 JPEG pictures per release
  nx2emu-lab summary [--out DIR]
      group sweep outcomes and failure causes by normalized signature
  nx2emu-lab pack FOLDER --database DIR [--out DIR]
      validate runs against DIR/titles.json and write a publishable batch JSON
      and pictures tar to new FOLDER (refuses -dirty builds)
  nx2emu-lab serve GAME [--out DIR]
      open GAME read-only and accept interactive commands on OUT/socket
  nx2emu-lab ask SOCKET COMMAND...
      send semicolon-separated forge-lab commands to a running serve socket

OUTCOME: running relaunched exited fatal boot-error crashed hung
DIR defaults to local/lab (local/lab/serve for serve). Games are opened read-only.
";

#[derive(Debug)]
struct ParsedArgs {
    plain: Vec<String>,
    options: BTreeMap<String, String>,
    flags: BTreeSet<String>,
}

impl ParsedArgs {
    fn parse(args: &[String], known_opts: &[&str], known_flags: &[&str]) -> Result<Self, String> {
        let mut plain = Vec::new();
        let mut options = BTreeMap::new();
        let mut flags = BTreeSet::new();
        let mut iter = args.iter();
        while let Some(arg) = iter.next() {
            match arg.strip_prefix("--") {
                None => plain.push(arg.clone()),
                Some(name) if known_opts.contains(&name) => {
                    let value = iter.next().ok_or_else(|| format!("--{name} needs a value"))?;
                    options.insert(name.to_owned(), value.clone());
                }
                Some(name) if known_flags.contains(&name) => {
                    flags.insert(name.to_owned());
                }
                Some(name) => return Err(format!("unknown option --{name}")),
            }
        }
        Ok(Self { plain, options, flags })
    }

    fn number(&self, name: &str, default: u64, min: u64, max: u64) -> Result<u64, String> {
        let Some(raw) = self.options.get(name) else {
            return Ok(default);
        };
        raw.parse::<u64>()
            .ok()
            .filter(|n| (min..=max).contains(n))
            .ok_or_else(|| format!("--{name} must be an integer from {min} to {max}"))
    }

    fn out(&self, default: &str) -> PathBuf {
        self.options.get("out").map_or_else(|| PathBuf::from(default), PathBuf::from)
    }

    fn one_path(&self) -> Result<&Path, String> {
        match self.plain.as_slice() {
            [one] => Ok(Path::new(one)),
            _ => Err("exactly one path is required".into()),
        }
    }
}

fn cmd_identify(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(args, &[], &[])?;
    let files = identify::find_games(&parsed.plain)?;
    let mut errors = 0usize;
    for path in &files {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        match identify::identify_path(path) {
            Ok(ident) => {
                println!(
                    "{}\t{}\t{}\t{}\t{name}",
                    ident.id, ident.release, ident.version, ident.label
                );
            }
            Err(why) => {
                eprintln!("{name}: {why}");
                errors += 1;
            }
        }
    }
    if errors > 0 && errors == files.len() {
        return Err(format!("failed to identify all {errors} file(s)"));
    }
    Ok(())
}

fn cmd_sweep(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(args, &["jobs", "seconds", "again", "out"], &["run-one"])?;
    let seconds = parsed.number("seconds", 60, 1, LONGEST_SECONDS)?;
    let out = parsed.out(DEFAULT_OUT);

    if parsed.flags.contains("run-one") {
        let game = parsed.one_path()?;
        let _ = sweep::run_one_with_commit(game, seconds, &out, sweep::COMMIT)?;
        return Ok(());
    }

    let jobs = usize::try_from(parsed.number("jobs", 1, 1, MAX_JOBS)?).unwrap_or(1);
    let again = parsed
        .options
        .get("again")
        .map(|name| {
            Outcome::ALL
                .into_iter()
                .find(|o| o.name() == name)
                .ok_or_else(|| format!("unknown outcome '{name}'"))
        })
        .transpose()?;
    sweep::sweep(&parsed.plain, jobs, seconds, again, &out)
}

fn cmd_summary(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(args, &["out"], &[])?;
    if !parsed.plain.is_empty() {
        return Err("summary takes no positional arguments".into());
    }
    sweep::print_summary(&parsed.out(DEFAULT_OUT));
    Ok(())
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(args, &["database", "out"], &[])?;
    let to = parsed.one_path()?;
    let database = parsed
        .options
        .get("database")
        .ok_or_else(|| "--database DIR is required for pack".to_owned())?;
    let out = parsed.out(DEFAULT_OUT);
    let _ = sweep::pack_with_commit(to, Path::new(database), &out, sweep::COMMIT)?;
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(args, &["out"], &[])?;
    let game = parsed.one_path()?;
    let out = parsed.out(DEFAULT_SERVE_OUT);
    server::serve(game, &out)
}

fn cmd_ask(args: &[String]) -> Result<(), String> {
    let Some((socket, rest)) = args.split_first() else {
        return Err("usage: nx2emu-lab ask SOCKET COMMAND...".into());
    };
    if rest.is_empty() {
        return Err("ask requires at least one command".into());
    }
    let reply = server::ask(Path::new(socket), &rest.join(" "))?;
    println!("{reply}");
    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    nx2_core::configure_nvidia_shader_disk_cache();
    let Some((cmd, rest)) = args.split_first() else {
        print!("{USAGE}");
        return Ok(());
    };
    match cmd.as_str() {
        "identify" => cmd_identify(rest),
        "sweep" => cmd_sweep(rest),
        "summary" => cmd_summary(rest),
        "pack" => cmd_pack(rest),
        "serve" => cmd_serve(rest),
        "ask" => cmd_ask(rest),
        "help" | "--help" | "-h" => {
            print!("{USAGE}");
            Ok(())
        }
        other => Err(format!("unknown command '{other}'\n\n{USAGE}")),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("nx2emu-lab: {why}");
            ExitCode::FAILURE
        }
    }
}
