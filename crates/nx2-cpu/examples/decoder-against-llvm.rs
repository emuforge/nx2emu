//! Compares which words the decoder knows with LLVM's disassembler, on every value of bits 31 to 10 with other low bits:
//! `cargo run --release -p nx2-cpu --example decoder-against-llvm -- llvm-mc [SEED]`. It prints the differences by operation.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};

fn main() {
    let mut arguments = std::env::args().skip(1);
    let program = arguments.next().expect("the llvm-mc program");
    let seed: u32 = arguments.next().map_or(1, |text| text.parse().expect("a number"));
    let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
    let mut differences: BTreeMap<String, (u64, u32, String)> = BTreeMap::new();
    let mut allocated = 0;
    for part in 0..64 {
        let words: Vec<u32> = (0..1 << 16)
            .map(|n| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (part << 16 | n) << 10 | state >> 22
            })
            .collect();
        let mut text = String::new();
        for word in &words {
            let [a, b, c, d] = word.to_le_bytes();
            writeln!(text, "{a:#x} {b:#x} {c:#x} {d:#x}").unwrap();
        }
        let mut child = Command::new(&program)
            .args(["--disassemble", "--triple=aarch64"])
            .arg("--mattr=+v8.2a,+fullfp16,+dotprod,+aes,+sha2,+rcpc,+pauth,+flagm,+altnzcv,+mte,+sb,+ccdp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("llvm-mc starts");
        let mut input = child.stdin.take().unwrap();
        let writer = std::thread::spawn(move || input.write_all(text.as_bytes()).unwrap());
        let output = child.wait_with_output().unwrap();
        writer.join().unwrap();
        // It names each word that it does not know with its line, and prints a line for each other.
        let mut known = vec![true; words.len()];
        for line in String::from_utf8_lossy(&output.stderr).lines() {
            if let Some(place) = line.strip_suffix("warning: invalid instruction encoding") {
                let number: usize = place.split(':').nth(1).unwrap().parse().unwrap();
                known[number - 1] = false;
            }
        }
        let printed = String::from_utf8_lossy(&output.stdout).into_owned();
        let mut printed = printed.lines().map(str::trim).filter(|line| !line.starts_with('.'));
        for (&word, known) in words.iter().zip(known) {
            let name = if known { printed.next().unwrap_or("?") } else { "" };
            let ours = nx2_cpu::decode(word);
            allocated += u64::from(ours.is_some());
            let key = match (ours, known) {
                (Some(op), false) => format!("only here: {op:?}"),
                (None, true) => {
                    format!("only LLVM: {}", name.split_whitespace().next().unwrap_or("?"))
                }
                _ => continue,
            };
            let entry = differences.entry(key).or_insert((0, word, name.to_owned()));
            entry.0 += 1;
        }
        assert!(printed.next().is_none(), "a line for each word");
    }
    println!("{} words, {allocated} known here", 1 << 22);
    for (key, (count, word, name)) in differences {
        println!("{count:8} {key}, first {word:#010x} {name}");
    }
}
