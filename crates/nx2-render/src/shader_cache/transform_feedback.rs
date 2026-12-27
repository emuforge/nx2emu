//! `video_core/transform_feedback` (.h and.cpp) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use nx2_gpu::engines::maxwell_3d::regs::{NUM_TRANSFORM_FEEDBACK_BUFFERS, StreamOutLayout};

use crate::shader_environment::log::log_warning;
use crate::shader_environment::shader_info::TransformFeedbackVarying;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Layout {
    pub stream: u32,
    pub varying_count: u32,
    pub stride: u32,
}

/// Part of the bytes of a pipeline's key, so its layout is that of C++.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct TransformFeedbackState {
    pub layouts: [Layout; NUM_TRANSFORM_FEEDBACK_BUFFERS],
    pub varyings: [[StreamOutLayout; 32]; NUM_TRANSFORM_FEEDBACK_BUFFERS],
}

/// `VECTORS`: gl_Position (28), the 32 generics from 32 on, gl_FrontColor and gl_BackColor (160),
/// gl_FrontSecondaryColor and gl_BackSecondaryColor (164), and gl_TexCoord[0] to [7] from 192 on.
const fn is_vector(attribute: u32) -> bool {
    matches!(attribute / 4, 7..=41 | 48..=55)
}

#[must_use]
pub fn make_transform_feedback_varyings(
    state: &TransformFeedbackState,
) -> (Vec<TransformFeedbackVarying>, u32) {
    let mut xfb = vec![TransformFeedbackVarying::default(); 256];
    let mut count = 0;
    for (buffer, (locations, layout)) in state.varyings.iter().zip(&state.layouts).enumerate() {
        let varying_count = layout.varying_count;
        let mut highest = 0;
        let mut offset = 0;
        while offset < varying_count {
            let get_attribute = |index: u32| -> u32 {
                // SET_STREAM_OUT_LAYOUT_SELECT: four attributes of a byte each in a word
                let word = locations[index as usize / 4].raw;
                word >> (index % 4 * 8) & 0xff
            };
            let mut varying = TransformFeedbackVarying {
                buffer: buffer as u32,
                stream: layout.stream,
                stride: layout.stride,
                offset: offset * 4,
                components: 1,
            };
            let base_offset = offset;
            let attribute = get_attribute(offset);
            if is_vector(attribute) {
                if attribute % 4 != 0 {
                    log_warning!("Unaligned TFB {attribute}");
                }
                let base_index = attribute / 4;
                while offset + 1 < varying_count && base_index == get_attribute(offset + 1) / 4 {
                    offset += 1;
                    varying.components += 1;
                }
            }
            xfb[attribute as usize] = varying;
            count = count.max(attribute);
            highest = highest.max((base_offset + varying.components) * 4);
            offset += 1;
        }
        if highest != layout.stride {
            log_warning!(
                "Transform feedback buffer {buffer} has gaps: {highest} of {}",
                layout.stride
            );
        }
    }
    (xfb, count + 1)
}
