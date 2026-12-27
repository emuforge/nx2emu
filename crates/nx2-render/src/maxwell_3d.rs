//! `video_core/engines/maxwell_3d.h` (upstream reference): the registers, dirty flags, shader stages, root tables and the draw manager
//! are those of nx2-gpu. C++ keeps a pointer to the engine of the bound channel; here it is an argument.
//!
//! SPDX-License-Identifier: GPL-3.0-or-later

pub use nx2_gpu::engines::const_buffer_info::ConstBufferInfo;
pub use nx2_gpu::engines::draw_manager::{self, DrawManager, DrawMode, DrawTextureState};
pub use nx2_gpu::engines::maxwell_3d::regs::*;
pub use nx2_gpu::engines::maxwell_3d::{
    DirtyState, EngineHint, HLEReplacementAttributeType, Maxwell3D, RootTables, ShaderStageInfo,
    State, regs,
};
