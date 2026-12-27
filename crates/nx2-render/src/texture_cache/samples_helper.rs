//! `video_core/texture_cache/samples_helper.h` (upstream reference).
//!
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! An unknown mode has one sample, as after the assert in C++.

use crate::textures::texture::MsaaMode;

pub fn samples_log2(num_samples: i32) -> (i32, i32) {
    match num_samples {
        1 => (0, 0),
        2 => (1, 0),
        4 => (1, 1),
        8 => (2, 1),
        16 => (2, 2),
        _ => {
            eprintln!("Invalid number of samples={num_samples}");
            (0, 0)
        }
    }
}

pub const fn num_samples(msaa_mode: MsaaMode) -> i32 {
    match msaa_mode {
        MsaaMode::Msaa1x1 => 1,
        MsaaMode::Msaa2x1 | MsaaMode::Msaa2x1_D3D => 2,
        MsaaMode::Msaa2x2 | MsaaMode::Msaa2x2_VC4 | MsaaMode::Msaa2x2_VC12 => 4,
        MsaaMode::Msaa4x2
        | MsaaMode::Msaa4x2_D3D
        | MsaaMode::Msaa4x2_VC8
        | MsaaMode::Msaa4x2_VC24 => 8,
        MsaaMode::Msaa4x4 => 16,
        _ => 1,
    }
}

pub const fn num_samples_x(msaa_mode: MsaaMode) -> i32 {
    match msaa_mode {
        MsaaMode::Msaa1x1 => 1,
        MsaaMode::Msaa2x1
        | MsaaMode::Msaa2x1_D3D
        | MsaaMode::Msaa2x2
        | MsaaMode::Msaa2x2_VC4
        | MsaaMode::Msaa2x2_VC12 => 2,
        MsaaMode::Msaa4x2
        | MsaaMode::Msaa4x2_D3D
        | MsaaMode::Msaa4x2_VC8
        | MsaaMode::Msaa4x2_VC24
        | MsaaMode::Msaa4x4 => 4,
        _ => 1,
    }
}

pub const fn num_samples_y(msaa_mode: MsaaMode) -> i32 {
    match msaa_mode {
        MsaaMode::Msaa1x1 | MsaaMode::Msaa2x1 | MsaaMode::Msaa2x1_D3D => 1,
        MsaaMode::Msaa2x2
        | MsaaMode::Msaa2x2_VC4
        | MsaaMode::Msaa2x2_VC12
        | MsaaMode::Msaa4x2
        | MsaaMode::Msaa4x2_D3D
        | MsaaMode::Msaa4x2_VC8
        | MsaaMode::Msaa4x2_VC24 => 2,
        MsaaMode::Msaa4x4 => 4,
        _ => 1,
    }
}
