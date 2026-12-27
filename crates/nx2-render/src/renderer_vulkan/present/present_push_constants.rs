//! `video_core/renderer_vulkan/present/present_push_constants.h` (upstream reference).
//
// SPDX-License-Identifier: GPL-2.0-or-later

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct ScreenRectVertex {
    pub position: [f32; 2],
    pub tex_coord: [f32; 2],
}

impl ScreenRectVertex {
    #[must_use]
    pub const fn new(x: f32, y: f32, u: f32, v: f32) -> Self {
        Self { position: [x, y], tex_coord: [u, v] }
    }
}

#[rustfmt::skip]
#[must_use]
pub fn make_orthographic_matrix(width: f32, height: f32) -> [f32; 4 * 4] {
    [ 2.0 / width, 0.0,          0.0, 0.0,
      0.0,         2.0 / height, 0.0, 0.0,
      0.0,         0.0,          1.0, 0.0,
     -1.0,        -1.0,          0.0, 1.0]
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct PresentPushConstants {
    pub modelview_matrix: [f32; 4 * 4],
    pub vertices: [ScreenRectVertex; 4],
}

const _: () = assert!(size_of::<PresentPushConstants>() <= 128, "Push constants are too large");
