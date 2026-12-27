//! `video_core/engines/kepler_memory` (.h,.cpp) (upstream reference): the class that only writes data of a list to memory.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use crate::classes::{Class, METHODS};
use crate::engines::engine_upload;
use crate::gpu::Context;
use crate::log;

/// `KEPLERMEMORY_REG_INDEX(exec)`.
const EXEC: usize = 0x6c;
/// `KEPLERMEMORY_REG_INDEX(data)`.
const DATA: usize = 0x6d;

/// `KeplerMemory`.
pub struct KeplerMemory {
    /// Its registers.
    pub regs: Vec<u32>,
    pub(crate) upload_state: engine_upload::State,
}

impl Default for KeplerMemory {
    fn default() -> Self {
        Self { regs: vec![0; METHODS], upload_state: engine_upload::State::default() }
    }
}

impl Context<'_> {
    /// `KeplerMemory::CallMethod`.
    pub(crate) fn kepler_memory_call_method(
        &mut self,
        method: usize,
        method_argument: u32,
        is_last_call: bool,
    ) {
        let Some(register) = self.channel.engines.kepler_memory.regs.get_mut(method) else {
            return log::error(format_args!("inline to memory has no register {method:#x}"));
        };
        *register = method_argument;
        match method {
            // `exec.linear`.
            EXEC => self.upload_process_exec(Class::Upload, method_argument & 1 != 0),
            DATA => self.upload_process_data(Class::Upload, method_argument, is_last_call),
            _ => {}
        }
    }

    /// `KeplerMemory::CallMultiMethod`.
    pub(crate) fn kepler_memory_call_multi_method(
        &mut self,
        method: usize,
        words: &[u32],
        methods_pending: usize,
    ) {
        if method == DATA {
            return self.upload_process_data_words(Class::Upload, words);
        }
        for (i, &word) in words.iter().enumerate() {
            self.kepler_memory_call_method(method, word, methods_pending - i <= 1);
        }
    }
}
