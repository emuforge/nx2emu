//! SPIR-V function inline control pass (ported from upstream `video_core/spirv_inline_control.cpp`).
//!
//! Marks non-entry helper functions that exceed an instruction threshold and have multiple call
//! sites as `DontInline` so host shader compilers do not blow up CFG size and compile time by
//! repeatedly inlining shared global-memory helpers.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{HashMap, HashSet};

const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u32 = 15;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const FUNCTION_CONTROL_INLINE: u32 = 0x1;
const FUNCTION_CONTROL_DONT_INLINE: u32 = 0x2;
const HEADER_WORDS: usize = 5;

#[derive(Default)]
struct FunctionInfo {
    control_word: usize,
    instructions: usize,
    calls: usize,
}

/// Marks `DontInline` (and clears `Inline` on) every function of a SPIR-V module that is not an
/// entry point, has at least `min_instructions` instructions, and is called from at least
/// `min_calls` sites.
///
/// Returns how many functions were marked; malformed modules are left unchanged and return `0`.
pub fn mark_shared_functions_dont_inline(
    words: &mut [u32],
    min_instructions: usize,
    min_calls: usize,
) -> usize {
    if words.len() < HEADER_WORDS || words[0] != SPIRV_MAGIC {
        return 0;
    }
    let mut entry_points: HashSet<u32> = HashSet::new();
    let mut functions: HashMap<u32, FunctionInfo> = HashMap::new();
    let mut current_id: Option<u32> = None;
    let mut index = HEADER_WORDS;

    while index < words.len() {
        let count = (words[index] >> 16) as usize;
        let opcode = words[index] & 0xffff;
        if count == 0 || count > words.len() - index {
            return 0;
        }
        match opcode {
            OP_ENTRY_POINT => {
                if count < 3 {
                    return 0;
                }
                entry_points.insert(words[index + 2]);
            }
            OP_FUNCTION => {
                // OpFunction <result type> <result id> <function control> <function type>
                if count != 5 || current_id.is_some() {
                    return 0;
                }
                let id = words[index + 2];
                let entry = functions.entry(id).or_default();
                entry.control_word = index + 3;
                current_id = Some(id);
            }
            OP_FUNCTION_CALL => {
                if count < 4 {
                    return 0;
                }
                functions.entry(words[index + 3]).or_default().calls += 1;
            }
            _ => {}
        }
        if let Some(id) = current_id
            && let Some(func) = functions.get_mut(&id)
        {
            func.instructions += 1;
        }
        if opcode == OP_FUNCTION_END {
            current_id = None;
        }
        index += count;
    }

    let mut marked = 0usize;
    for (&id, func) in &functions {
        if func.control_word == 0
            || entry_points.contains(&id)
            || func.instructions < min_instructions
            || func.calls < min_calls
        {
            continue;
        }
        let control = &mut words[func.control_word];
        *control = (*control & !FUNCTION_CONTROL_INLINE) | FUNCTION_CONTROL_DONT_INLINE;
        marked += 1;
    }
    marked
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MiniModule {
        words: Vec<u32>,
    }

    impl MiniModule {
        fn new() -> Self {
            Self { words: vec![SPIRV_MAGIC, 0x0001_0500, 0, 100, 0] }
        }

        fn emit(&mut self, opcode: u32, operands: &[u32]) {
            let count = (operands.len() + 1) as u32;
            self.words.push((count << 16) | opcode);
            self.words.extend_from_slice(operands);
        }

        fn emit_function(
            &mut self,
            id: u32,
            control: u32,
            body_nops: usize,
            calls: &[u32],
        ) -> usize {
            let ctrl_idx = self.words.len() + 3;
            self.emit(OP_FUNCTION, &[1, id, control, 2]);
            for &callee in calls {
                self.emit(OP_FUNCTION_CALL, &[1, 90, callee]);
            }
            for _ in 0..body_nops {
                self.emit(0, &[]);
            }
            self.emit(OP_FUNCTION_END, &[]);
            ctrl_idx
        }
    }

    #[test]
    fn marks_multi_call_helpers_and_preserves_entry_points() {
        let mut m = MiniModule::new();
        m.emit(OP_ENTRY_POINT, &[5, 10, 0x6e69_616d, 0]);
        let ctrl_entry = m.emit_function(10, 0, 40, &[20, 20, 21, 22, 22]);
        let ctrl_shared = m.emit_function(20, FUNCTION_CONTROL_INLINE, 36, &[]);
        let ctrl_single = m.emit_function(21, 0, 36, &[]);
        let ctrl_small = m.emit_function(22, 0, 4, &[]);

        assert_eq!(mark_shared_functions_dont_inline(&mut m.words, 32, 2), 1);
        assert_eq!(m.words[ctrl_entry], 0);
        assert_eq!(m.words[ctrl_shared], FUNCTION_CONTROL_DONT_INLINE);
        assert_eq!(m.words[ctrl_single], 0);
        assert_eq!(m.words[ctrl_small], 0);
        assert_eq!(mark_shared_functions_dont_inline(&mut m.words, 128, 2), 0);
    }

    #[test]
    fn ignores_malformed_modules() {
        let mut empty = Vec::new();
        assert_eq!(mark_shared_functions_dont_inline(&mut empty, 32, 2), 0);

        let mut bad_magic = vec![0xdead_beef, 0, 0, 0, 0];
        assert_eq!(mark_shared_functions_dont_inline(&mut bad_magic, 32, 2), 0);

        let mut zero_count = vec![SPIRV_MAGIC, 0, 0, 0, 0, 0];
        assert_eq!(mark_shared_functions_dont_inline(&mut zero_count, 32, 2), 0);
    }
}
