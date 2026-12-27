//! `video_core/texture_cache/conversion.h` (upstream reference).
//!
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::surface::{PixelFormat, SurfaceType, bytes_per_block, get_format_type};
use crate::texture_cache::types::ImageCopy;

pub fn get_alias_conversion_format(format: PixelFormat, other_format: PixelFormat) -> PixelFormat {
    if other_format == PixelFormat::X8_D24_UNORM
        && get_format_type(format) == SurfaceType::ColorTexture
        && bytes_per_block(format) == 4
    {
        return PixelFormat::A8B8G8R8_UNORM;
    }
    format
}

pub fn make_image_copy_layers(copies: &[ImageCopy]) -> Vec<ImageCopy> {
    let mut layer_copies = Vec::with_capacity(copies.len());
    for copy in copies {
        let num_layers = copy.dst_subresource.num_layers;
        if num_layers <= 1 || copy.src_subresource.num_layers != num_layers {
            layer_copies.push(*copy);
            continue;
        }
        for layer in 0..num_layers {
            let mut single = *copy;
            single.dst_subresource.base_layer += layer;
            single.src_subresource.base_layer += layer;
            single.dst_subresource.num_layers = 1;
            single.src_subresource.num_layers = 1;
            layer_copies.push(single);
        }
    }
    layer_copies
}
