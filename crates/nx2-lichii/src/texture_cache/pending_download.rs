//! `video_core/texture_cache/pending_download.h` of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use crate::common::slot_vector::{SlotId, SlotVector};

/// A retired image is behind a mutex, as an `Arc` alone gives no `&mut`, which its download needs. One thread has it.
pub type RetiredImage<Image> = Arc<std::sync::Mutex<Image>>;

pub struct PendingImageDownload<Image> {
    pub is_swizzle: bool,
    pub async_buffer_id: usize,
    pub object_id: SlotId,
    pub retired_image: Option<RetiredImage<Image>>,
    /// The image's modification tick when its contents were staged (asynchronous downloads).
    pub tick: u64,
    /// The GPU submission tick at deletion (0 on OpenGL).
    pub retired_tick: u64,
}

impl<Image> Clone for PendingImageDownload<Image> {
    fn clone(&self) -> Self {
        Self {
            is_swizzle: self.is_swizzle,
            async_buffer_id: self.async_buffer_id,
            object_id: self.object_id,
            retired_image: self.retired_image.clone(),
            tick: self.tick,
            retired_tick: self.retired_tick,
        }
    }
}

impl<Image> PendingImageDownload<Image> {
    pub fn new(is_swizzle: bool, async_buffer_id: usize, object_id: SlotId) -> Self {
        Self {
            is_swizzle,
            async_buffer_id,
            object_id,
            retired_image: None,
            tick: 0,
            retired_tick: 0,
        }
    }

    /// `GetImage`: calls `f` with it, as the retired one is behind a lock.
    pub fn with_image<R>(
        &self,
        images: &mut SlotVector<Image>,
        f: impl FnOnce(&mut Image) -> R,
    ) -> R {
        match &self.retired_image {
            Some(retired) => f(&mut retired.lock().expect("one thread")),
            None => f(&mut images[self.object_id]),
        }
    }

    /// Which image it is: the address of the retired one, or the slot of a live one.
    fn identity(&self) -> (usize, u32) {
        match &self.retired_image {
            Some(retired) => (Arc::as_ptr(retired) as usize, 0),
            None => (0, self.object_id.index),
        }
    }
}

// Whole-image copies are recorded together at commit time. Repeated requests
// for the same live image therefore observe the same contents. Keep the first
// occurrence so reverse CPU writeback order remains unchanged for aliases.
pub fn deduplicate_pending_image_downloads<Image>(
    downloads: &mut Vec<PendingImageDownload<Image>>,
) -> usize {
    let mut seen = HashSet::new();
    let previous_size = downloads.len();
    downloads.retain(|download| !(download.is_swizzle && !seen.insert(download.identity())));
    previous_size - downloads.len()
}

// Keep the original image past slot reuse. The caller holds the returned reference until
// the delete tick completes, since the download's fence may precede other uses of the image.
//
// `take_image` moves the image out of its slot, and is only called when a download needs it.
pub fn retain_pending_image_downloads<Image>(
    id: SlotId,
    take_image: impl FnOnce() -> Image,
    pending: &mut Vec<PendingImageDownload<Image>>,
    submitted: &mut VecDeque<Vec<PendingImageDownload<Image>>>,
    tick: u64,
) -> Option<RetiredImage<Image>> {
    let mut take_image = Some(take_image);
    let mut retained: Option<RetiredImage<Image>> = None;
    for downloads in std::iter::once(pending).chain(submitted.iter_mut()) {
        for download in downloads {
            if !download.is_swizzle
                || download.object_id != id
                || download.retired_image.is_some()
            {
                continue;
            }
            let image = retained.get_or_insert_with(|| {
                Arc::new(std::sync::Mutex::new(take_image.take().expect("taken once")()))
            });
            download.retired_image = Some(image.clone());
            download.retired_tick = tick;
        }
    }
    retained
}
