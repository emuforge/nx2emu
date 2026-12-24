//! `replay`: runs a recording of graphics work and says what was in it.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use nx2_gpu::{Record, Replay, TraceReader};

pub fn replay(file: &Path, strict: bool) -> Result<(), String> {
    let open = File::open(file).map_err(|why| format!("{}: {why}", file.display()))?;
    let mut trace =
        TraceReader::new(BufReader::with_capacity(1 << 20, open)).map_err(|why| why.to_string())?;
    println!("version {}", trace.version());
    let mut replay = Replay::new(strict);
    let result = replay.run(&mut trace, |present| {
        let late = if present.ready { "" } else { " (its fences are not reached yet)" };
        println!("present {}{late}: {}", present.number, present.counts);
    });
    // What was found up to an error is worth as much as the error.
    let shared = &replay.gpu.shared;
    let records = Record::NAMES.iter().zip(replay.records).filter(|(_, count)| *count > 0);
    println!("records:");
    records.for_each(|(name, count)| println!("  {name}: {count}"));
    println!("records up to the end of the snapshot: {}", replay.snapshot);
    println!("all: {}", shared.counts);
    for (id, channel) in &replay.gpu.channels {
        if channel.waiting() > 0 || channel.hold.is_some() {
            let hold = channel.hold.map(|hold| hold.to_string()).unwrap_or_default();
            println!("channel {id}: {} submits are not done. It {hold}", channel.waiting());
        }
    }
    let waiting: Vec<_> = replay.waiting().map(|number| number.to_string()).collect();
    if !waiting.is_empty() {
        println!("presents whose fences were never reached: {}", waiting.join(", "));
    }
    list("counted and not done", &shared.missing);
    list("not understood", &shared.unknown);
    result
}

fn list(title: &str, items: &BTreeMap<String, u64>) {
    println!("{title}: {}", if items.is_empty() { "nothing" } else { "" });
    for (what, count) in items {
        println!("  {count} times {what}");
    }
}
