//! Decoded parts of files that are kept for the next read.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

/// The most parts that are kept, whatever their size.
const PARTS: usize = 1024;

/// Parts by their key. The one that was not used for the longest time goes first.
pub(crate) struct Cache<K> {
    /// Parts with the time of their last use.
    parts: HashMap<K, (Arc<Vec<u8>>, u64)>,
    bytes: usize,
    most: usize,
    time: u64,
}

impl<K: Copy + Eq + Hash> Cache<K> {
    /// Keeps at most `most` bytes.
    pub fn new(most: usize) -> Self {
        Self { parts: HashMap::new(), bytes: 0, most, time: 0 }
    }

    pub fn get(&mut self, key: K) -> Option<Arc<Vec<u8>>> {
        self.time += 1;
        let (bytes, used) = self.parts.get_mut(&key)?;
        *used = self.time;
        Some(bytes.clone())
    }

    pub fn put(&mut self, key: K, bytes: Arc<Vec<u8>>) {
        self.time += 1;
        self.bytes += bytes.len();
        if let Some((old, _)) = self.parts.insert(key, (bytes, self.time)) {
            self.bytes -= old.len();
        }
        while self.bytes > self.most || self.parts.len() > PARTS {
            let oldest = self.parts.iter().min_by_key(|(_, (_, used))| *used).map(|(key, _)| *key);
            let Some((old, _)) = oldest.and_then(|key| self.parts.remove(&key)) else { return };
            self.bytes -= old.len();
        }
    }
}
