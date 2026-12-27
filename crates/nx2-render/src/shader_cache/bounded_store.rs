//! `video_core/bounded_store.h` (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;

struct Entry<V> {
    value: V,
    bytes: u64,
    serial: u64,
}

/// Values by key up to a total size, the oldest added dropped first past it
pub struct BoundedStore<K, V> {
    max_bytes: u64,
    total_bytes: u64,
    last_serial: u64,
    entries: HashMap<K, Entry<V>>,
    /// (key, serial) by age, stale ones skipped
    order: VecDeque<(K, u64)>,
}

impl<K: Clone + Eq + Hash, V> BoundedStore<K, V> {
    #[must_use]
    pub fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            last_serial: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    /// Keeps `value`, which holds `bytes`, in place of any value of its key
    pub fn add(&mut self, key: K, value: V, bytes: u64) {
        self.take(&key);
        if bytes > self.max_bytes {
            return;
        }
        while self.total_bytes + bytes > self.max_bytes {
            let (old_key, serial) = self.order.pop_front().expect("an age for each value");
            if self.entries.get(&old_key).is_some_and(|entry| entry.serial == serial) {
                self.take(&old_key);
            }
        }
        // Taken and replaced values leave their age records behind; at twice the live ones they go.
        if self.order.len() >= 2 * self.entries.len() + 64 {
            let entries = &self.entries;
            self.order.retain(|(key, serial)| {
                entries.get(key).is_some_and(|entry| entry.serial == *serial)
            });
        }
        self.total_bytes += bytes;
        self.last_serial += 1;
        let serial = self.last_serial;
        self.order.push_back((key.clone(), serial));
        self.entries.insert(key, Entry { value, bytes, serial });
    }

    /// The value of `key`, forgotten once taken
    pub fn take(&mut self, key: &K) -> Option<V> {
        let entry = self.entries.remove(key)?;
        self.total_bytes -= entry.bytes;
        Some(entry.value)
    }

    #[must_use]
    pub fn size(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Age records held, live and stale
    #[must_use]
    pub fn age_records(&self) -> usize {
        self.order.len()
    }
}
