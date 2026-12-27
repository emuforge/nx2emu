//! `video_core/renderer_vulkan/present` (upstream reference): how the layers of a picture are drawn into a frame.
//!
//! Left out: anti-aliasing (`fxaa`, `smaa`, `anti_alias_pass`), the upscalers (`fsr`, `fsr3`, `sgsr`), post-processing
//! (`post_process`), frame generation (`lsfg*`) and HDR output (`hdr_convert`). The scaling filter is the default, bilinear.

pub mod filters;
pub mod layer;
pub mod present_push_constants;
pub mod util;
pub mod window_adapt_pass;

use crate::framebuffer_config::Rectangle;

/// `Layout::FramebufferLayout` (`core/frontend/framebuffer_layout.h`): the frame, and the part of it that the picture fills.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FramebufferLayout {
    pub width: u32,
    pub height: u32,
    pub screen: Rectangle<i32>,
}
