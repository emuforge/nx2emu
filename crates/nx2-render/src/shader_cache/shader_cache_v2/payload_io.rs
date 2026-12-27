//! `video_core/shader_cache_v2/payload_io.h` (upstream reference): record payloads, values in little endian order, back to back.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#[derive(Default)]
pub struct PayloadWriter {
    bytes: Vec<u8>,
}

/// A number that a payload holds.
pub trait Value: Copy + Sized {
    const SIZE: usize;
    fn put(self, out: &mut Vec<u8>);
    fn get(bytes: &[u8]) -> Self;
}

macro_rules! values {
    ($($type:ty)*) => {$(
        impl Value for $type {
            const SIZE: usize = size_of::<$type>();
            fn put(self, out: &mut Vec<u8>) {
                out.extend(self.to_le_bytes());
            }
            fn get(bytes: &[u8]) -> Self {
                Self::from_le_bytes(bytes.try_into().expect("the bytes of a value"))
            }
        }
    )*};
}
values!(u8 u16 u32 u64 i64);

impl PayloadWriter {
    pub fn put<T: Value>(&mut self, value: T) {
        value.put(&mut self.bytes);
    }

    pub fn put_span<T: Value>(&mut self, values: &[T]) {
        for value in values {
            value.put(&mut self.bytes);
        }
    }

    #[must_use]
    pub fn take(self) -> Vec<u8> {
        self.bytes
    }
}

/// Reads give nothing where the payload has ended.
pub struct PayloadReader<'a> {
    bytes: &'a [u8],
}

impl<'a> PayloadReader<'a> {
    #[must_use]
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    pub fn get<T: Value>(&mut self) -> Option<T> {
        let (value, rest) = self.bytes.split_at_checked(T::SIZE)?;
        self.bytes = rest;
        Some(T::get(value))
    }

    pub fn get_vector<T: Value>(&mut self, count: u64) -> Option<Vec<T>> {
        if count > (self.bytes.len() / T::SIZE) as u64 {
            return None;
        }
        let (values, rest) = self.bytes.split_at(count as usize * T::SIZE);
        self.bytes = rest;
        Some(values.chunks_exact(T::SIZE).map(T::get).collect())
    }

    #[must_use]
    pub fn at_end(&self) -> bool {
        self.bytes.is_empty()
    }
}
