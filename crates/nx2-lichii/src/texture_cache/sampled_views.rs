//! `video_core/texture_cache/sampled_views.h` of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::ops::{Deref, Index};

use crate::texture_cache::image_base::{ImageBase, ImageFlagBits};
use crate::texture_cache::image_view_base::ImageViewBase;
use crate::texture_cache::types::{ImageId, ImageViewId, NULL_IMAGE_VIEW_ID};

/// Whether TextureCache::PrepareImageView prepares the view's image. Neither the null view, whose
/// image has no valid format and stays CpuModified (uploading it ends in UNREACHABLE), nor a
/// buffer view, which has no image, is prepared.
pub fn prepares_image<ImageViews>(image_views: &ImageViews, id: ImageViewId) -> bool
where
    ImageViews: Index<ImageViewId>,
    ImageViews::Output: Deref<Target = ImageViewBase>,
{
    id.is_valid() && id != NULL_IMAGE_VIEW_ID && !image_views[id].is_buffer()
}

/// Whether TextureCache::PrepareImage would change a sampled image: upload it from guest memory
/// or copy a newer alias into it (SynchronizeAliases).
pub fn sampling_changes_image(image: &ImageBase) -> bool {
    (image.flags & ImageFlagBits::CpuModified).any()
        || (!image.aliased_images.is_empty() && image.newest_alias_tick > image.modification_tick)
}

/// Whether sampling any of the views now needs a resolve that prepares their images (fast draw
/// delta draws keep the previous resolve's views and prepare none).
pub fn sampled_views_change<ImageViews, Images>(
    views: impl IntoIterator<Item = ImageViewId>,
    image_views: &ImageViews,
    images: &Images,
) -> bool
where
    ImageViews: Index<ImageViewId>,
    ImageViews::Output: Deref<Target = ImageViewBase>,
    Images: Index<ImageId>,
    Images::Output: Deref<Target = ImageBase>,
{
    views.into_iter().any(|id| {
        prepares_image(image_views, id)
            && sampling_changes_image(&images[image_views[id].image_id])
    })
}
