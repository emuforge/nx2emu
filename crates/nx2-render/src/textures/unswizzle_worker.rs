//! `video_core/textures/unswizzle_worker` (.h and.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::common::alignment::align_up_log2;
use crate::common::div_ceil::div_ceil;
use crate::common::scratch_buffer::ScratchBuffer;
use crate::common::thread_worker::ThreadWorker;
use crate::textures::decoders::{GOB_SIZE, GOB_SIZE_X, GOB_SIZE_Y, unswizzle_texture};
use crate::textures::workers::{Latch, get_thread_workers, try_queue_borrowed};

pub const PARALLEL_UNSWIZZLE_MIN_BYTES: usize = 2 * 1024 * 1024;

#[derive(Default)]
pub struct UnswizzleWorker {
    owned: ScratchBuffer<u8>,
}

impl UnswizzleWorker {
    pub fn try_unswizzle(
        &mut self,
        output: &mut [u8],
        input: &[u8],
        bytes_per_pixel: u32,
        width: u32,
        height: u32,
        depth: u32,
        block_height: u32,
        block_depth: u32,
        stride_alignment: u32,
        native_tiling: bool,
        verify: bool,
        workers: Option<&ThreadWorker>,
    ) -> bool {
        let pitch = width as usize * bytes_per_pixel as usize;
        let host_bytes = pitch * height as usize;
        if !native_tiling
            || depth != 1
            || block_depth != 0
            || host_bytes < PARALLEL_UNSWIZZLE_MIN_BYTES
            || (pitch & 3) == 0
        {
            return false;
        }
        let band_rows = GOB_SIZE_Y << block_height;
        let first_rows = height / 2 / band_rows * band_rows;
        if first_rows == 0 {
            return false;
        }
        let stride =
            align_up_log2(width, stride_alignment as usize) as usize * bytes_per_pixel as usize;
        let band_bytes =
            stride.div_ceil(GOB_SIZE_X as usize) * ((GOB_SIZE as usize) << block_height);
        let guest_bytes = div_ceil(height, band_rows) as usize * band_bytes;
        if guest_bytes > 32 * 1024 * 1024
            || guest_bytes > 2 * host_bytes
            || input.len() < guest_bytes
            || output.len() < host_bytes
        {
            return false;
        }
        self.owned.resize_destructive(guest_bytes);
        self.owned.copy_from_slice(&input[..guest_bytes]);
        let snapshot: &[u8] = &self.owned;
        let guest_split = (first_rows / band_rows) as usize * band_bytes;
        let host_split = first_rows as usize * pitch;
        let completed = Latch::new(1);
        let pool = workers.unwrap_or_else(|| get_thread_workers());
        {
            struct Wait<'a>(Option<&'a Latch>);
            impl Drop for Wait<'_> {
                fn drop(&mut self) {
                    if let Some(latch) = self.0 {
                        latch.wait();
                    }
                }
            }
            let (first, second) = output[..host_bytes].split_at_mut(host_split);
            let mut wait = Wait(Some(&completed));
            // SAFETY: `wait` waits for the task before the borrows of the buffers end.
            if !unsafe {
                try_queue_borrowed(pool, &completed, || {
                    unswizzle_texture(
                        first,
                        &snapshot[..guest_split],
                        bytes_per_pixel,
                        width,
                        first_rows,
                        1,
                        block_height,
                        0,
                        stride_alignment,
                        native_tiling,
                    );
                })
            } {
                wait.0 = None;
                return false;
            }
            unswizzle_texture(
                second,
                &snapshot[guest_split..],
                bytes_per_pixel,
                width,
                height - first_rows,
                1,
                block_height,
                0,
                stride_alignment,
                native_tiling,
            );
        }
        if verify {
            let mut reference = vec![0; host_bytes];
            unswizzle_texture(
                &mut reference,
                snapshot,
                bytes_per_pixel,
                width,
                height,
                depth,
                block_height,
                block_depth,
                stride_alignment,
                native_tiling,
            );
            if reference != output[..host_bytes] {
                eprintln!(
                    "Nx2Perf unswizzle_workers: output differs for {width}x{height} bpp={bytes_per_pixel} native={native_tiling}"
                );
            }
            output[..host_bytes].copy_from_slice(&reference);
        }
        true
    }
}
