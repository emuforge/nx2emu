//! Gives the crate a number of its own sources, by which whoever keeps translations knows which translator made them.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;

fn look(folder: &Path, sum: &mut DefaultHasher) -> std::io::Result<()> {
    let mut entries: Vec<_> = std::fs::read_dir(folder)?
        .map(|entry| Ok(entry?.path()))
        .collect::<std::io::Result<_>>()?;
    entries.sort();
    for path in entries {
        if path.is_dir() {
            look(&path, sum)?;
        } else {
            std::fs::read(&path)?.hash(sum);
        }
    }
    Ok(())
}

fn main() -> std::io::Result<()> {
    println!("cargo::rerun-if-changed=src");
    let mut sum = DefaultHasher::new();
    look(Path::new("src"), &mut sum)?;
    println!("cargo::rustc-env=NX2_SHADER_SOURCES={:016x}", sum.finish());
    Ok(())
}
