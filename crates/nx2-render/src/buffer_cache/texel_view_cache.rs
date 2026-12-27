//! `video_core/buffer_cache/texel_view_cache` (.h) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// What a draw refreshes when it records a texel buffer binding: the tick the binding was recorded
/// in. Held separately from the cache entry so a binding can keep it alive after a sweep drops the
/// entry.
#[derive(Debug, Default)]
pub struct TexelViewStamp {
    pub last_use: AtomicU64,
}

/// The stamps of the texel buffer views one draw or dispatch binds. `restamp` or `clear` ends the
/// batch.
#[derive(Default)]
pub struct TexelViewStamps {
    stamps: Vec<Arc<TexelViewStamp>>,
}

impl TexelViewStamps {
    pub fn add(&mut self, stamp: Option<Arc<TexelViewStamp>>) {
        self.stamps.extend(stamp);
    }

    /// Stamps every held view with the tick the batch is recorded in, and releases them.
    pub fn restamp(&mut self, stamp: u64) {
        for held in self.stamps.drain(..) {
            held.last_use.store(stamp, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        if !self.stamps.is_empty() {
            self.stamps.clear();
        }
    }

    #[must_use]
    pub fn size(&self) -> usize {
        self.stamps.len()
    }
}

struct View<Handle> {
    stamp: Arc<TexelViewStamp>,
    offset: u64,
    size: u64,
    format: u32,
    handle: Handle,
}

/// A view a binding will use. The stamp is held so the draw can refresh it when it records the
/// binding, whether or not a sweep dropped the entry in between.
#[derive(Clone, Debug)]
pub struct BoundView<Handle> {
    pub handle: Handle,
    pub stamp: Arc<TexelViewStamp>,
}

/// The texel buffer views of one buffer, by offset, size and format. Games stream per-draw data
/// through texel buffers at offsets that move every frame, and NVIDIA's driver keeps views in one
/// fixed table. Each time the cache reaches its sweep size, it hands the views whose last use the
/// GPU has finished to be destroyed, then sets the sweep size to twice what is left.
///
/// A view's stamp is the tick its binding was recorded in, refreshed at that point. A view stamped
/// at or after the tick a sweep runs in is never dropped.
pub struct TexelViewCache<Handle> {
    views: Vec<View<Handle>>,
    sweep_size: usize,
}

impl<Handle: Copy> Default for TexelViewCache<Handle> {
    fn default() -> Self {
        Self { views: Vec::new(), sweep_size: Self::MIN_SWEEP_SIZE }
    }
}

impl<Handle: Copy> TexelViewCache<Handle> {
    pub const MIN_SWEEP_SIZE: usize = 64;

    /// The view for this key with its last use moved to `stamp`.
    #[must_use]
    pub fn find(
        &mut self,
        offset: u64,
        size: u64,
        format: u32,
        stamp: u64,
    ) -> Option<BoundView<Handle>> {
        let view = self
            .views
            .iter()
            .find(|view| view.offset == offset && view.size == size && view.format == format)?;
        view.stamp.last_use.store(stamp, Ordering::Relaxed);
        Some(BoundView { handle: view.handle, stamp: Arc::clone(&view.stamp) })
    }

    /// Drops the views whose last use the GPU finished before `now`, handing their handles to
    /// `retire`, and returns how many it dropped. `is_free(stamp)` tells whether the GPU finished
    /// the work recorded at a stamp.
    pub fn sweep(
        &mut self,
        now: u64,
        is_free: impl Fn(u64) -> bool,
        mut retire: impl FnMut(Handle),
    ) -> usize {
        let before = self.views.len();
        self.views.retain(|view| {
            let last_use = view.stamp.last_use.load(Ordering::Relaxed);
            let keep = last_use >= now || !is_free(last_use);
            if !keep {
                retire(view.handle);
            }
            keep
        });
        self.sweep_size = Self::MIN_SWEEP_SIZE.max(self.views.len() * 2);
        before - self.views.len()
    }

    /// Adds a view last used at `stamp`, sweeping first when the cache is full.
    pub fn insert(
        &mut self,
        offset: u64,
        size: u64,
        format: u32,
        stamp: u64,
        handle: Handle,
        is_free: impl Fn(u64) -> bool,
        retire: impl FnMut(Handle),
    ) -> BoundView<Handle> {
        if self.views.len() >= self.sweep_size {
            self.sweep(stamp, is_free, retire);
        }
        let last_use = Arc::new(TexelViewStamp { last_use: AtomicU64::new(stamp) });
        self.views.push(View { stamp: Arc::clone(&last_use), offset, size, format, handle });
        BoundView { handle, stamp: last_use }
    }

    #[must_use]
    pub fn size(&self) -> usize {
        self.views.len()
    }

    /// Hands every handle out, when the buffer goes.
    pub fn drain(&mut self) -> impl Iterator<Item = Handle> {
        self.views.drain(..).map(|view| view.handle)
    }
}
