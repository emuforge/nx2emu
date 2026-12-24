//! `common/scratch_buffer.h` of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! New bytes are zero here, as Rust has no uninitialised values. The buffer derefs to the slice of the last requested size.

use std::ops::{Deref, DerefMut};

#[derive(Default)]
pub struct ScratchBuffer<T> {
    last_requested_size: usize,
    buffer: Vec<T>,
}

impl<T: Copy + Default> ScratchBuffer<T> {
    pub fn new(initial_capacity: usize) -> Self {
        Self {
            last_requested_size: initial_capacity,
            buffer: vec![T::default(); initial_capacity],
        }
    }

    /// This will only grow the buffer's capacity if size is greater than the current capacity.
    /// The previously held data will remain intact.
    pub fn resize(&mut self, size: usize) {
        if size > self.buffer.len() {
            self.buffer.resize(size, T::default());
        }
        self.last_requested_size = size;
    }

    /// This will only grow the buffer's capacity if size is greater than the current capacity.
    /// Growth frees the old buffer first.
    pub fn resize_destructive(&mut self, size: usize) {
        if size > self.buffer.len() {
            self.release();
            self.buffer = vec![T::default(); size];
        }
        self.last_requested_size = size;
    }

    pub fn size(&self) -> usize {
        self.last_requested_size
    }

    pub fn capacity(&self) -> usize {
        self.buffer.len()
    }

    /// Frees the buffer; the next resize allocates it again.
    pub fn release(&mut self) {
        self.buffer = Vec::new();
        self.last_requested_size = 0;
    }

    pub fn swap(&mut self, other: &mut Self) {
        std::mem::swap(self, other);
    }
}

impl<T> Deref for ScratchBuffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.buffer[..self.last_requested_size]
    }
}

impl<T> DerefMut for ScratchBuffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.buffer[..self.last_requested_size]
    }
}
