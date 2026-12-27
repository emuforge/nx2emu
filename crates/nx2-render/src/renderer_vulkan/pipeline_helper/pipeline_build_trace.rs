//! `video_core/renderer_vulkan/pipeline_build_trace` (.h) (upstream reference).
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt::Write as _;
use std::fs::File;
use std::io::Write as _;
use std::sync::{LazyLock, Mutex, PoisonError};

/// NX2EMU_PIPELINE_BUILD_TRACE=<file>: appends a line before and after every driver pipeline
/// build, flushed at once, so the last BEGIN without an END names the shaders a driver crashed on.
/// END lines carry the build's wall time (ms=), which includes time spent waiting on other builds.
pub fn trace_pipeline_build(
    phase: &str,
    kind: &str,
    key_hash: u64,
    stage_hashes: &[u64],
    unoptimized: bool,
    elapsed_ms: Option<f64>,
) {
    static FILE: LazyLock<Option<Mutex<File>>> = LazyLock::new(|| {
        let path =
            std::env::var_os("NX2EMU_PIPELINE_BUILD_TRACE").filter(|path| !path.is_empty())?;
        File::options().append(true).create(true).open(path).ok().map(Mutex::new)
    });
    let Some(file) = &*FILE else {
        return;
    };
    let mut line = format!(
        "{phase} {kind} pipeline={key_hash:016x} thread={:?}{}",
        std::thread::current().id(),
        if unoptimized { " unoptimized" } else { "" }
    );
    for (stage, hash) in stage_hashes.iter().enumerate() {
        if *hash != 0 {
            let _ = write!(line, " s{stage}:{hash:016x}");
        }
    }
    if let Some(elapsed_ms) = elapsed_ms {
        let _ = write!(line, " ms={elapsed_ms:.1}");
    }
    line.push('\n');
    let mut file = file.lock().unwrap_or_else(PoisonError::into_inner);
    let _ = file.write_all(line.as_bytes());
    let _ = file.flush();
}
