//! `video_core/renderer_vulkan/vk_pipeline_cache_data.h` (upstream reference).
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::io::{self, Write};

use ash::vk;

/// Reads a driver pipeline cache through `read` (vkGetPipelineCacheData): its size, then its bytes
/// into `bytes`. Returns the first error either call returns, `ERROR_OUT_OF_HOST_MEMORY` when the
/// buffer cannot be allocated, or the second call's result: `INCOMPLETE` when pipelines were built
/// into the cache between the two calls, in which case the bytes written are a smaller valid cache
/// by the spec. `size` is then the byte count read; after `ERROR_OUT_OF_HOST_MEMORY` it is the
/// size the query asked for, and after another error 0.
pub fn try_read_vulkan_pipeline_cache_data(
    mut read: impl FnMut(&mut usize, Option<&mut [u8]>) -> vk::Result,
    size: &mut usize,
    bytes: &mut Vec<u8>,
) -> vk::Result {
    *size = 0;
    let result = read(size, None);
    if result != vk::Result::SUCCESS {
        *size = 0;
        return result;
    }
    bytes.clear();
    if bytes.try_reserve_exact(*size).is_err() {
        return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
    }
    bytes.resize(*size, 0);
    let result = read(size, Some(bytes));
    if result != vk::Result::SUCCESS && result != vk::Result::INCOMPLETE {
        *size = 0;
        return result;
    }
    *size = (*size).min(bytes.len());
    result
}

/// Whether what `try_read_vulkan_pipeline_cache_data` read is worth saving over the file: all of
/// the cache with at least the version one header (less is no cache, and would replace a good file
/// with one no driver can use), or part of it after a build overtook the read when that part holds
/// more than the header. A header alone after `INCOMPLETE` is an empty cache standing in for a
/// full one.
#[must_use]
pub fn usable_vulkan_pipeline_cache_data(result: vk::Result, size: usize) -> bool {
    const HEADER: usize = size_of::<vk::PipelineCacheHeaderVersionOne>();
    (result == vk::Result::SUCCESS && size >= HEADER)
        || (result == vk::Result::INCOMPLETE && size > HEADER)
}

/// Writes a driver pipeline cache file's contents to `out`: `magic`, `version`, then `data` in
/// pieces of `chunk` bytes (at least 1), calling `progress` after each piece. A write the stream
/// takes only part of is an error.
pub fn write_vulkan_pipeline_cache_file(
    out: &mut impl Write,
    magic: &[u8],
    version: u32,
    data: &[u8],
    chunk: usize,
    mut progress: impl FnMut(),
) -> io::Result<()> {
    out.write_all(magic)?;
    out.write_all(&version.to_le_bytes())?;
    progress();
    for piece in data.chunks(chunk.max(1)) {
        out.write_all(piece)?;
        progress();
    }
    Ok(())
}
