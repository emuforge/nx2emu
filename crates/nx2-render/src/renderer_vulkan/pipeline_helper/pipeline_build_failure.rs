//! `video_core/renderer_vulkan/pipeline_build_failure` (.h and.cpp) (upstream reference), without the part for Windows
//! (pipeline_build_failure.cpp:17-32), which reads the system's commit limit.
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;

use crate::shader_environment::log::log_critical;

/// Says once what a driver out of host memory means.
pub fn report_pipeline_build_failure(result: vk::Result) {
    static REPORTED: AtomicBool = AtomicBool::new(false);
    if result != vk::Result::ERROR_OUT_OF_HOST_MEMORY || REPORTED.swap(true, Ordering::Relaxed) {
        return;
    }
    log_critical!(
        "The GPU driver ran out of host memory building a pipeline. Close other programs or add \
         swap; until then, pipelines that fail draw nothing."
    );
}
