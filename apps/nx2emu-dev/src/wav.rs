//! The console's sound as a WAV file.

use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use nx2_core::SoundOut;

/// Plays at the host's pace, and writes what it plays.
pub struct Wav {
    start: Instant,
    /// The file, and how many pairs are in it.
    file: Mutex<(File, usize)>,
}

fn header(pairs: usize) -> Vec<u8> {
    let bytes = pairs as u32 * 4;
    let mut all = b"RIFF".to_vec();
    all.extend((36 + bytes).to_le_bytes());
    all.extend(b"WAVEfmt ");
    all.extend(16u32.to_le_bytes());
    all.extend([1u16, 2].into_iter().flat_map(u16::to_le_bytes));
    all.extend([48_000u32, 192_000].into_iter().flat_map(u32::to_le_bytes));
    all.extend([4u16, 16].into_iter().flat_map(u16::to_le_bytes));
    all.extend(b"data");
    all.extend(bytes.to_le_bytes());
    all
}

impl Wav {
    /// Makes the file.
    pub fn new(file: &Path) -> Result<Self, String> {
        let say = |why: std::io::Error| format!("{}: {why}", file.display());
        let mut made = File::create(file).map_err(say)?;
        made.write_all(&header(0)).map_err(say)?;
        Ok(Self { start: Instant::now(), file: Mutex::new((made, 0)) })
    }

    /// Writes the length into it.
    pub fn finish(&self) -> Result<(), String> {
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        let pairs = file.1;
        let end = file.0.seek(SeekFrom::Start(0)).and_then(|_| file.0.write_all(&header(pairs)));
        end.map_err(|why| format!("the sound: {why}"))
    }
}

impl SoundOut for Wav {
    fn push(&self, samples: &[i16]) {
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        let played = (self.start.elapsed().as_secs_f64() * 48_000.0) as usize;
        // Silence where the console had none, so that the times in the file are those of the run.
        let gap = played.saturating_sub(file.1);
        let bytes = samples.iter().flat_map(|sample| sample.to_le_bytes());
        let bytes: Vec<u8> = std::iter::repeat_n(0, gap * 4).chain(bytes).collect();
        // What cannot be written is missing in the file, as after a full disk.
        if file.0.write_all(&bytes).is_ok() {
            file.1 += gap + samples.len() / 2;
        }
    }
    fn queued(&self) -> usize {
        let file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        file.1.saturating_sub((self.start.elapsed().as_secs_f64() * 48_000.0) as usize)
    }
    fn period(&self) -> usize {
        512
    }
}
