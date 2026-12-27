//! `video_core/renderer_vulkan/vk_resource_pool` (.h and.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use crate::renderer_vulkan::vk_master_semaphore::MasterSemaphore;

/// Handles a pool of resources protected by fences. Manages resource overflow allocating more
/// resources.
///
/// A pool that is derived from it in C++ has one as its field, and gives its `Allocate` to each `commit_resource`.
#[derive(Clone, Debug, Default)]
pub struct ResourcePool {
    /// Number of new resources created after an overflow
    grow_step: usize,
    /// Hint to where the next free resources is likely to be found
    hint_iterator: usize,
    /// Ticks for each resource
    ticks: Vec<u64>,
}

impl ResourcePool {
    #[must_use]
    pub fn new(grow_step: usize) -> Self {
        Self { grow_step, ..Self::default() }
    }

    /// `allocate(begin, end)` is called when a chunk of resources have to be allocated.
    pub fn commit_resource(
        &mut self,
        master_semaphore: &MasterSemaphore,
        allocate: impl FnOnce(usize, usize),
    ) -> usize {
        let mut found = self.find_free(master_semaphore, master_semaphore.known_gpu_tick());
        if found.is_none() {
            master_semaphore.refresh();
            found = self.find_free(master_semaphore, master_semaphore.known_gpu_tick());
        }
        let found = found.unwrap_or_else(|| {
            // Both searches failed, the pool is full; handle it.
            let free_resource = self.manage_overflow(allocate);

            self.ticks[free_resource] = master_semaphore.current_tick();
            free_resource
        });
        // Free iterator is hinted to the resource after the one that's been committed.
        self.hint_iterator = (found + 1) % self.ticks.len();
        found
    }

    fn search(
        &mut self,
        master_semaphore: &MasterSemaphore,
        begin: usize,
        end: usize,
        gpu_tick: u64,
    ) -> Option<usize> {
        let iterator = begin + self.ticks[begin..end].iter().position(|&tick| gpu_tick >= tick)?;
        self.ticks[iterator] = master_semaphore.current_tick();
        Some(iterator)
    }

    fn find_free(&mut self, master_semaphore: &MasterSemaphore, gpu_tick: u64) -> Option<usize> {
        self.search(master_semaphore, self.hint_iterator, self.ticks.len(), gpu_tick)
            .or_else(|| self.search(master_semaphore, 0, self.hint_iterator, gpu_tick))
    }

    /// Manages pool overflow allocating new resources.
    fn manage_overflow(&mut self, allocate: impl FnOnce(usize, usize)) -> usize {
        let old_capacity = self.ticks.len();
        self.grow(allocate);

        // The last entry is guaranteed to be free, since it's the first element of the freshly
        // allocated resources.
        old_capacity
    }

    /// Allocates a new page of resources.
    fn grow(&mut self, allocate: impl FnOnce(usize, usize)) {
        let old_capacity = self.ticks.len();
        self.ticks.resize(old_capacity + self.grow_step, 0);
        allocate(old_capacity, old_capacity + self.grow_step);
    }
}
