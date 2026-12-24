//! When things happen, in a file for `tools/compare/speed`: a line `KIND NANOSECONDS` for each, by `CLOCK_MONOTONIC`.

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use rustix::time::{ClockId, clock_gettime};

/// Writes them.
#[derive(Clone, Debug)]
pub struct Times(Arc<File>);

impl Times {
    /// Makes the file.
    pub fn new(file: &Path) -> Result<Self, String> {
        let made = File::create(file).map_err(|why| format!("{}: {why}", file.display()))?;
        Ok(Self(Arc::new(made)))
    }

    /// Something happens now: `clock` when the console's clock starts, `game` when a game hands a picture over, `shown` when
    /// one goes to the screen.
    pub fn note(&self, what: &str) {
        let now = clock_gettime(ClockId::Monotonic);
        // One write, so that lines of two threads do not mix. What cannot be written is missing in the file.
        let line = format!("{what} {}{:09}\n", now.tv_sec, now.tv_nsec);
        let _ = (&*self.0).write_all(line.as_bytes());
    }
}
