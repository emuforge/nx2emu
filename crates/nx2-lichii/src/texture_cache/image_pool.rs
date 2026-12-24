//! `video_core/texture_cache/image_pool.h` of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! An allocation that fails ends a Rust program, so the C++ paths for one that fails here have nothing to catch
//! (Doom, Put and TryMakePool). `Take` gives `None` for an empty image. The log of every ten seconds (MaybeLog,
//! image_pool.h:145) and the counters that only it reads are left out.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

struct Entry<Image, Key> {
    key: Key,
    image: Image,
    bytes: u64,
    at: Instant,
}

struct State<Image, Key> {
    entries: VecDeque<Entry<Image, Key>>,
    doomed: VecDeque<Entry<Image, Key>>,
    bytes: u64,
    doomed_bytes: u64,
    destroying_bytes: u64,
    cap: u64,
}

/// The pool behind EDEN_NX2_IMAGE_POOL: host images of destroyed cache images, kept for a few
/// seconds so that a new image with the same key can take one instead of being made. Generic over
/// the image (moved, destroyed by its destructor).
///
/// The byte counters always equal the bytes of the entries they count.
pub struct ImagePool<Image, Key> {
    state: Mutex<State<Image, Key>>,
    /// EDEN_NX2_IMAGE_POOL_MIB fixes the cap; else the texture cache sets it (set_image_pool_cap).
    fixed_cap: u64,
}

impl<Image, Key> State<Image, Key> {
    const fn retained_bytes(&self) -> u64 {
        self.bytes + self.doomed_bytes + self.destroying_bytes
    }

    /// The oldest entry leaves for `doomed`.
    fn doom(&mut self) {
        if let Some(front) = self.entries.pop_front() {
            self.bytes -= front.bytes;
            self.doomed_bytes += front.bytes;
            self.doomed.push_back(front);
        }
    }

    fn drop_old(&mut self, now: Instant, max_age: Duration) {
        while self.entries.front().is_some_and(|front| {
            self.bytes > self.cap || now.saturating_duration_since(front.at) > max_age
        }) {
            self.doom();
        }
    }
}

impl<Image, Key: PartialEq + Clone> ImagePool<Image, Key> {
    pub const MAX_AGE: Duration = Duration::from_secs(5);
    pub const MAX_POOL_BYTES: u64 = 1 << 30;
    /// Images that left the pool (expired, over the cap, trimmed) are destroyed a few at a time by
    /// the pool's later calls, outside its lock, instead of all at once where they left.
    pub const DESTROYS_PER_CALL: usize = 2;
    /// Images this large, on the host or in guest memory, are not kept. A pooled image whose first
    /// use defines none of it is given zeros, and where that happens because host memory ran
    /// short (the upload backoff, for images of 64 MiB or more in guest memory) a block-compressed
    /// one could not get the staging for them.
    pub const MAX_IMAGE_BYTES: u64 = 64 << 20;

    /// Whether an image of `guest_size` bytes in guest memory may be kept or taken: put checks it
    /// for the image given back, Vulkan's Image for the one about to take.
    pub const fn keeps_guest_size(guest_size: u64) -> bool {
        guest_size < Self::MAX_IMAGE_BYTES
    }

    pub fn new(fixed_cap: u64) -> Self {
        let fixed_cap = fixed_cap.min(Self::MAX_POOL_BYTES);
        Self {
            state: Mutex::new(State {
                entries: VecDeque::new(),
                doomed: VecDeque::new(),
                bytes: 0,
                doomed_bytes: 0,
                destroying_bytes: 0,
                cap: if fixed_cap != 0 { fixed_cap } else { 256 << 20 },
            }),
            fixed_cap,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State<Image, Key>> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn retained_bytes(&self) -> u64 {
        self.lock().retained_bytes()
    }

    pub fn set_cap(&self, next: u64) {
        let next = next.min(Self::MAX_POOL_BYTES);
        {
            let mut state = self.lock();
            if self.fixed_cap != 0 || state.cap == next {
                return;
            }
            state.cap = next;
            if state.retained_bytes() <= state.cap {
                return;
            }
        }
        self.trim(next);
    }

    /// Destroys up to `count` doomed images, and more if the aggregate is over the cap.
    pub fn destroy_doomed(&self, count: usize) {
        self.drain(None, count);
    }

    pub fn take(&self, key: &Key) -> Option<Image> {
        let image = {
            let mut state = self.lock();
            state.drop_old(Instant::now(), Self::MAX_AGE);
            let found = state.entries.iter().rposition(|entry| entry.key == *key);
            let entry = found.and_then(|index| state.entries.remove(index));
            entry.map(|entry| {
                state.bytes -= entry.bytes;
                entry.image
            })
        };
        self.destroy_doomed(Self::DESTROYS_PER_CALL);
        image
    }

    /// Keeps `image` (of `size` bytes) if it fits. Best effort: an image that is not kept (too
    /// large) is destroyed, after the lock, as without the pool.
    pub fn put(&self, key: &Key, image: Image, size: u64, guest_size: u64) {
        if size >= Self::MAX_IMAGE_BYTES || !Self::keeps_guest_size(guest_size) {
            return;
        }
        {
            let mut state = self.lock();
            if size == 0 || size > state.cap {
                drop(state);
                drop(image);
                return;
            }
            let now = Instant::now();
            state.drop_old(now, Self::MAX_AGE);
            if state.retained_bytes() > state.cap - size {
                let target = state.cap - size;
                drop(state);
                self.trim(target);
                state = self.lock();
                if size > state.cap || state.retained_bytes() > state.cap - size {
                    drop(state);
                    drop(image);
                    return;
                }
            }
            state.entries.push_back(Entry { key: key.clone(), image, bytes: size, at: now });
            state.bytes += size;
        }
        self.destroy_doomed(Self::DESTROYS_PER_CALL);
    }

    /// Once a frame: expires what is past MAX_AGE, then destroys a few that left, so the pool
    /// lets go of its images also when no image is made or collected.
    pub fn maintain(&self) {
        self.lock().drop_old(Instant::now(), Self::MAX_AGE);
        self.destroy_doomed(Self::DESTROYS_PER_CALL);
    }

    /// Destroys images until at most `target` bytes are kept, those still to destroy included:
    /// the texture cache asks when it needs the memory, so they are destroyed now. With 0 (memory
    /// ran out, or the device goes) every image goes. While the pool's own bytes are over
    /// `target`, every doomed image goes, then the oldest entries until they are not; otherwise
    /// the oldest doomed ones until the total is within it. One at a time, with no container:
    /// taken under the lock, destroyed after it.
    pub fn trim(&self, target: u64) {
        self.drain(Some(target), 0);
    }

    fn drain(&self, target: Option<u64>, count: usize) {
        let mut freed = 0;
        let mut taken = 0;
        loop {
            let image = {
                let mut state = self.lock();
                state.destroying_bytes -= freed;
                let over = state.retained_bytes() > target.unwrap_or(state.cap);
                let from_doomed = !state.doomed.is_empty() && (over || taken < count);
                if !from_doomed && (target.is_none() || !over || state.entries.is_empty()) {
                    return;
                }
                let entry = if from_doomed {
                    state.doomed.pop_front()
                } else {
                    state.entries.pop_front()
                };
                let Some(entry) = entry else { return };
                freed = entry.bytes;
                if from_doomed {
                    state.doomed_bytes -= freed;
                } else {
                    state.bytes -= freed;
                }
                state.destroying_bytes += freed;
                entry.image
            };
            drop(image);
            taken += 1;
        }
    }
}
