//! The hash of the page tables: `std::hash` of an integer in C++ is the integer itself.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// Hashes integers with a multiplication each.
#[derive(Clone, Copy, Debug, Default)]
pub struct PageHasher(u64);

impl Hasher for PageHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }
    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
    /// The table takes the place from the low bits and the tag from the top ones: a product has its best bits at the top.
    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}

/// A map by page number or id.
pub type PageMap<K, V> = HashMap<K, V, BuildHasherDefault<PageHasher>>;
/// A set by page number or id.
pub type PageSet<K> = HashSet<K, BuildHasherDefault<PageHasher>>;
