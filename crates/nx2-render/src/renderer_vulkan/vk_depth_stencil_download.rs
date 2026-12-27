// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

//! `video_core/renderer_vulkan/vk_depth_stencil_download.h` (upstream reference).

use ash::vk;

#[derive(Clone, Copy)]
pub struct D24S8DownloadPlanes {
    pub copies: [vk::BufferImageCopy; 2],
    pub texels: vk::DeviceSize,
}

impl D24S8DownloadPlanes {
    #[must_use]
    pub const fn end(&self) -> vk::DeviceSize {
        self.copies[1].buffer_offset + self.texels.next_multiple_of(4)
    }
}

#[must_use]
pub fn split_d24s8_download(
    mut copy: vk::BufferImageCopy,
    begin: vk::DeviceSize,
    alignment: vk::DeviceSize,
) -> D24S8DownloadPlanes {
    let vk::Extent3D { width, height, depth } = copy.image_extent;
    let texels = u64::from(width)
        * u64::from(height)
        * u64::from(depth)
        * u64::from(copy.image_subresource.layer_count);
    copy.buffer_offset = begin.next_multiple_of(alignment);
    copy.buffer_row_length = 0;
    copy.buffer_image_height = 0;
    copy.image_subresource.aspect_mask = vk::ImageAspectFlags::DEPTH;
    let mut stencil = copy;
    stencil.buffer_offset = (copy.buffer_offset + texels * 4).next_multiple_of(alignment);
    stencil.image_subresource.aspect_mask = vk::ImageAspectFlags::STENCIL;
    D24S8DownloadPlanes { copies: [copy, stencil], texels }
}

pub fn append_d24s8_download_scatter(
    dst: &vk::BufferImageCopy,
    mut src_offset: vk::DeviceSize,
    mut dst_offset: vk::DeviceSize,
    copies: &mut Vec<vk::BufferCopy>,
) {
    let width = u64::from(dst.image_extent.width);
    let height = u64::from(dst.image_extent.height);
    let row = if dst.buffer_row_length != 0 { u64::from(dst.buffer_row_length) } else { width };
    let rows =
        if dst.buffer_image_height != 0 { u64::from(dst.buffer_image_height) } else { height };
    let slices = u64::from(dst.image_extent.depth) * u64::from(dst.image_subresource.layer_count);
    dst_offset += dst.buffer_offset;
    if row == width && (rows == height || slices == 1) {
        copies.push(vk::BufferCopy { src_offset, dst_offset, size: width * height * slices * 4 });
        return;
    }
    for slice in 0..slices {
        for y in 0..height {
            let dst_row = (slice * rows + y) * row * 4;
            copies.push(vk::BufferCopy {
                src_offset,
                dst_offset: dst_offset + dst_row,
                size: width * 4,
            });
            src_offset += width * 4;
        }
    }
}

#[must_use]
pub const fn is_d24s8_dma_layout(
    width_bytes: vk::DeviceSize,
    pitch_bytes: vk::DeviceSize,
    origin_bytes: vk::DeviceSize,
) -> bool {
    width_bytes > 0
        && width_bytes <= pitch_bytes
        && (width_bytes | pitch_bytes | origin_bytes) % 4 == 0
}
