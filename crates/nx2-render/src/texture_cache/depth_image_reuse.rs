//! `video_core/texture_cache/depth_image_reuse.h` (upstream reference).
//!
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! `Acquire` gives `None` where C++ gives an empty resource. `AllowDepthImageReuse` (depth_image_reuse.h:14) names one
//! title and is left out: the depth pool is never made.

use std::collections::VecDeque;

/// Game-agnostic counterpart (upstream reference)'s `AllowDepthImageReuse` (`depth_image_reuse.h:14`):
/// enabled on RADV when Vulkan memory budget reporting is available.
#[must_use]
pub const fn allow_depth_image_reuse(radv: bool, reports_budget: bool) -> bool {
    radv && reports_budget
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthImageReuseKey {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
}

struct DepthEntry<Resource> {
    key: DepthImageReuseKey,
    resource: Resource,
    bytes: u64,
    frame: u64,
}

pub struct DepthImageReusePool<Resource> {
    entries: VecDeque<DepthEntry<Resource>>,
    bytes: u64,
    frame: u64,
    hits: u64,
    misses: u64,
    recycled: u64,
}

impl<Resource> Default for DepthImageReusePool<Resource> {
    fn default() -> Self {
        Self { entries: VecDeque::new(), bytes: 0, frame: 0, hits: 0, misses: 0, recycled: 0 }
    }
}

impl<Resource> DepthImageReusePool<Resource> {
    pub const MAX_BYTES: u64 = 128 << 20;
    pub const MAX_AGE: u64 = 30;
    pub const MAX_IMAGES: usize = 4;

    pub fn acquire(&mut self, key: DepthImageReuseKey) -> Option<Resource> {
        let Some(index) = self.entries.iter().position(|entry| entry.key == key) else {
            self.misses += 1;
            return None;
        };
        let entry = self.entries.remove(index)?;
        self.bytes -= entry.bytes;
        self.hits += 1;
        Some(entry.resource)
    }

    /// The resource is taken when it is kept, as C++ moves it out of the reference then.
    pub fn recycle(
        &mut self,
        key: DepthImageReuseKey,
        resource: &mut Option<Resource>,
        charge: u64,
    ) -> bool {
        if charge == 0 || charge > Self::MAX_BYTES {
            return false;
        }
        while self.bytes > Self::MAX_BYTES - charge || self.entries.len() == Self::MAX_IMAGES {
            self.drop_oldest();
        }
        let Some(resource) = resource.take() else { return false };
        self.entries.push_back(DepthEntry { key, resource, bytes: charge, frame: self.frame });
        self.bytes += charge;
        self.recycled += 1;
        true
    }

    pub fn tick(&mut self) {
        self.frame += 1;
        while self.entries.front().is_some_and(|entry| self.frame - entry.frame >= Self::MAX_AGE) {
            self.drop_oldest();
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }

    pub fn take_entries(&mut self) -> Vec<Resource> {
        self.bytes = 0;
        self.entries.drain(..).map(|entry| entry.resource).collect()
    }

    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn size(&self) -> usize {
        self.entries.len()
    }
    pub const fn hits(&self) -> u64 {
        self.hits
    }
    pub const fn misses(&self) -> u64 {
        self.misses
    }
    pub const fn recycled(&self) -> u64 {
        self.recycled
    }

    fn drop_oldest(&mut self) {
        if let Some(entry) = self.entries.pop_front() {
            self.bytes -= entry.bytes;
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransientImageReuseKey {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub levels: u32,
    pub samples: u32,
    pub flags: u32,
    pub usage: u32,
    pub view_formats_hash: u64,
}

impl TransientImageReuseKey {
    pub const fn is_valid(&self) -> bool {
        self.width != 0 && self.height != 0 && self.layers != 0 && self.levels != 0
    }
}

struct TransientEntry<Resource> {
    hash: u64,
    key: TransientImageReuseKey,
    resource: Resource,
    bytes: u64,
    frame: u64,
}

pub struct TransientImageReusePool<Resource> {
    entries: VecDeque<TransientEntry<Resource>>,
    max_bytes: u64,
    max_images: usize,
    max_age: u64,
    bytes: u64,
    frame: u64,
    hits: u64,
    misses: u64,
    recycled: u64,
}

impl<Resource> Default for TransientImageReusePool<Resource> {
    fn default() -> Self {
        Self {
            entries: VecDeque::new(),
            max_bytes: Self::MAX_BYTES,
            max_images: Self::MAX_IMAGES,
            max_age: Self::MAX_AGE,
            bytes: 0,
            frame: 0,
            hits: 0,
            misses: 0,
            recycled: 0,
        }
    }
}

impl<Resource> TransientImageReusePool<Resource> {
    pub const MAX_BYTES: u64 = 512 << 20;
    pub const MAX_AGE: u64 = 45;
    pub const MAX_IMAGES: usize = 256;
    pub const MAX_EXPIRES_PER_TICK: usize = 4;

    pub fn configure(&mut self, max_bytes: u64, max_images: usize, max_age: u64) {
        self.max_bytes = max_bytes;
        self.max_images = max_images;
        self.max_age = max_age;
        while !self.entries.is_empty()
            && (self.bytes > self.max_bytes || self.entries.len() > self.max_images)
        {
            self.drop_oldest();
        }
    }

    pub fn acquire(&mut self, key: &TransientImageReuseKey) -> Option<Resource> {
        if !key.is_valid() {
            return None;
        }
        let hash = Self::hash_key(key);
        // Search from newest to oldest to prefer hot VRAM blocks.
        if let Some(index) =
            self.entries.iter().rposition(|entry| entry.hash == hash && entry.key == *key)
        {
            let entry = self.entries.remove(index)?;
            self.bytes -= entry.bytes;
            self.hits += 1;
            return Some(entry.resource);
        }
        self.misses += 1;
        None
    }

    /// The resource is taken when it is kept, as C++ moves it out of the reference then.
    pub fn recycle(
        &mut self,
        key: &TransientImageReuseKey,
        resource: &mut Option<Resource>,
        charge: u64,
    ) -> bool {
        if !key.is_valid() || charge == 0 || charge > self.max_bytes || self.max_images == 0 {
            return false;
        }
        while !self.entries.is_empty()
            && (self.bytes > self.max_bytes - charge || self.entries.len() >= self.max_images)
        {
            self.drop_oldest();
        }
        let Some(resource) = resource.take() else { return false };
        self.entries.push_back(TransientEntry {
            hash: Self::hash_key(key),
            key: *key,
            resource,
            bytes: charge,
            frame: self.frame,
        });
        self.bytes += charge;
        self.recycled += 1;
        true
    }

    pub fn tick(&mut self) {
        self.frame += 1;
        let mut expired = 0;
        while expired < Self::MAX_EXPIRES_PER_TICK
            && self.entries.front().is_some_and(|entry| self.frame - entry.frame >= self.max_age)
        {
            self.drop_oldest();
            expired += 1;
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }

    pub fn take_entries(&mut self) -> Vec<Resource> {
        self.bytes = 0;
        self.entries.drain(..).map(|entry| entry.resource).collect()
    }

    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn size(&self) -> usize {
        self.entries.len()
    }
    pub const fn hits(&self) -> u64 {
        self.hits
    }
    pub const fn misses(&self) -> u64 {
        self.misses
    }
    pub const fn recycled(&self) -> u64 {
        self.recycled
    }

    fn hash_key(k: &TransientImageReuseKey) -> u64 {
        let mut h = u64::from(k.format) | u64::from(k.width) << 32;
        h ^= (u64::from(k.height) | u64::from(k.layers) << 32).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= (u64::from(k.levels) | u64::from(k.samples) << 16 | u64::from(k.usage) << 32)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= (u64::from(k.flags) ^ k.view_formats_hash).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 31)
    }

    fn drop_oldest(&mut self) {
        if let Some(entry) = self.entries.pop_front() {
            self.bytes -= entry.bytes;
        }
    }
}
