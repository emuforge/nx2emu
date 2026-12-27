//! `video_core/renderer_vulkan/vk_fence_manager` (.h and.cpp) (upstream reference).
//!
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! The class template of `fence_manager.h` is written once, for Vulkan, in [`crate::fence_manager`], so [`FenceManager`] is
//! the one from there. What the derived class adds in C++ (`CreateFence`, `QueueFence`, `IsFenceSignaled`, `WaitFence`) is in
//! [`InnerFence`], and `SubmitDeferredWork` is there too.

use crate::fence_manager::FenceBase;
pub use crate::fence_manager::FenceManager;
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_state_tracker::StateTracker;

pub struct InnerFence {
    base: FenceBase,
    wait_tick: u64,
}

/// A `std::shared_ptr` in C++. Only one owner has it at a time.
pub type Fence = InnerFence;

impl InnerFence {
    #[must_use]
    pub const fn new(is_stubbed: bool) -> Self {
        Self { base: FenceBase::new(is_stubbed), wait_tick: 0 }
    }

    #[must_use]
    pub const fn is_stubbed(&self) -> bool {
        self.base.is_stubbed()
    }

    #[must_use]
    pub const fn wait_tick(&self) -> u64 {
        self.wait_tick
    }

    pub fn queue(&mut self, scheduler: &mut Scheduler, state_tracker: &mut StateTracker) {
        if self.is_stubbed() {
            return;
        }
        // Get the current tick so we can wait for it
        self.wait_tick = scheduler.current_tick();
        if !scheduler.defer_flush() {
            scheduler.flush(state_tracker);
        }
    }

    #[must_use]
    pub fn is_signaled(&self, scheduler: &Scheduler) -> bool {
        if self.is_stubbed() {
            return true;
        }
        scheduler.is_free(self.wait_tick)
    }

    /// Without the wait for a submission of the split's back (vk_fence_manager.cpp:43 to 50).
    pub fn wait(&self, scheduler: &mut Scheduler, state_tracker: &mut StateTracker) {
        if self.is_stubbed() {
            return;
        }
        scheduler.wait(state_tracker, self.wait_tick);
    }
}
