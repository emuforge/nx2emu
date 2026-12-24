//! `replay`: runs a recording of graphics work and says what was in it.

mod frames;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use std::sync::{Arc, Mutex};

pub use frames::{CardTimes, Steps, frames, print, print_images, print_memory, save};
use nx2_gpu::{Call, NullRenderer, Record, Replay, TraceReader};

fn open(file: &Path) -> Result<TraceReader<BufReader<File>>, String> {
    let open = File::open(file).map_err(|why| format!("{}: {why}", file.display()))?;
    TraceReader::new(BufReader::with_capacity(1 << 20, open)).map_err(|why| why.to_string())
}

pub fn replay(file: &Path, strict: bool) -> Result<(), String> {
    let mut trace = open(file)?;
    println!("version {}", trace.version());
    // Nothing is drawn. The calls are counted.
    let calls = Arc::new(Mutex::new(BTreeMap::new()));
    let record = calls.clone();
    let mut replay = Replay::with_renderer(
        strict,
        Box::new(move |memory| {
            let calls = record.clone();
            Box::new(NullRenderer::new(memory.physical.clone(), move |call| {
                *calls.lock().expect("no call fails").entry(name(&call)).or_default() += 1;
            }))
        }),
    );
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
    list("calls of the renderer", &calls.lock().expect("no call fails"));
    list("counted and not done", &shared.missing);
    list("not understood", &shared.unknown);
    result
}

/// What a call is.
fn name(call: &Call) -> String {
    let text = match call {
        Call::Draw { kind, .. } => format!("draw {kind:?}"),
        Call::Query(query) => format!("query {:?}", query.kind),
        other => format!("{other:?}"),
    };
    // Up to its numbers.
    text.split([' ', '{', '('])
        .take(if text.starts_with("draw") || text.starts_with("query") { 2 } else { 1 })
        .collect::<Vec<_>>()
        .join(" ")
}

fn list(title: &str, items: &BTreeMap<String, u64>) {
    println!("{title}: {}", if items.is_empty() { "nothing" } else { "" });
    for (what, count) in items {
        println!("  {count} times {what}");
    }
}
