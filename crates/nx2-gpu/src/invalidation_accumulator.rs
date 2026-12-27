//! `video_core/invalidation_accumulator` (.h) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

#![allow(missing_docs)]

use crate::memory_manager::GPUVAddr;

// A range runs from the start of the first 32-byte block a write touches to the end of the last one.
const ATOMICITY_BITS: u64 = 5;
const ATOMICITY_SIZE: u64 = 1 << ATOMICITY_BITS;
const ATOMICITY_SIZE_MASK: u64 = ATOMICITY_SIZE - 1;
const ATOMICITY_MASK: u64 = !ATOMICITY_SIZE_MASK;

#[derive(Default)]
pub struct InvalidationAccumulator {
    buffer: Vec<(GPUVAddr, usize)>,
    start_address: GPUVAddr,
    accumulated_size: usize,
}

impl InvalidationAccumulator {
    pub fn add(&mut self, mut address: GPUVAddr, size: usize) {
        let mut size = size as u64;
        let end_address = self.start_address + self.accumulated_size as u64;
        if !(address >= self.start_address && address + size <= end_address) {
            let first_block = address & ATOMICITY_MASK;
            size = ((address + size + ATOMICITY_SIZE_MASK) & ATOMICITY_MASK) - first_block;
            address = first_block;
            if self.start_address == 0 {
                self.start_address = address;
                self.accumulated_size = size as usize;
                // will now have collected as this point
            } else if address != end_address {
                self.buffer.push((self.start_address, self.accumulated_size));
                self.start_address = address;
                self.accumulated_size = size as usize;
            } else {
                self.accumulated_size += size as usize;
            }
        }
    }

    pub fn empty(&self) -> bool {
        self.start_address == 0
    }

    #[inline]
    pub fn invalidate_all(&mut self, mut f: impl FnMut(GPUVAddr, usize)) -> bool {
        if self.start_address > 0 {
            for &(address, size) in &self.buffer {
                f(address, size);
            }
            f(self.start_address, self.accumulated_size);
            self.buffer.clear();
            self.start_address = 0;
            self.accumulated_size = 0;
            return true;
        }
        false
    }
}
