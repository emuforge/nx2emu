//! `video_core/engines/const_buffer_info.h` (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#![allow(missing_docs, reason = "the names say it")]

use crate::memory_manager::GPUVAddr;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConstBufferInfo {
    pub address: GPUVAddr,
    pub size: u32,
    pub enabled: bool,
}
