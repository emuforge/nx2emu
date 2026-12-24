//! `video_core/macro.cpp` of Lichii for the macros of Turing and later (`MacroEngine::Execute` with `native_turing`), and the
//! same in `KeplerCompute::ProcessNativeMethod`: what a macro's methods do. [`crate::mme`] runs the instructions.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Left out are the macros of the first Switch. With the graphics thread split, macros run on its front, whose masks of writes
// that change nothing are here for both ways (`FrontState::fast_skip_mask`).

use std::ops::RangeInclusive;
use std::sync::LazyLock;

use nx2_jit::macros::{LONGEST, Program, Unchanged};

use crate::cache_types::CacheType;
use crate::classes::Class;
use crate::engines::maxwell_3d::{ShadowRamControl, is_method_executable};
use crate::gpu::{Context, MACRO_REGISTERS_START, REPORT_SEMAPHORE_EXECUTE, Shared};
use crate::macro_memo::Memo;
use crate::memory_manager::{GPUVAddr, Order};
use crate::mme::{self, CODE_WORDS, Registers};
use crate::native_qmd::reduce;
use crate::nx2_fast_draw::{self, Reason};
use crate::trace::words;

/// `positions`: where macros can start.
pub(crate) const STARTS: usize = 0x80;

/// The programs of one class, and where they start. The channels share them (`NativeGraphicsContext`).
///
/// A call runs the code that was there when it began: what it loads itself is for the next one.
pub(crate) struct Macros {
    code: mme::Code,
    /// `native_code_generation`: goes up with each word that is loaded.
    generation: u64,
    /// The code of a generation, compiled. `None` for a host that nothing is compiled for.
    program: Option<Program>,
    compiled: Option<u64>,
    memo: Memo,
    /// What is loaded while the interpreter has `code`.
    later: Option<Vec<(usize, u32)>>,
    /// The word of the code that is loaded next.
    pub next: usize,
    pub positions: Vec<u32>,
    #[cfg(test)]
    is_never_compiled: bool,
}

impl Default for Macros {
    fn default() -> Self {
        Self {
            code: mme::Code::new(CODE_WORDS),
            generation: 0,
            program: None,
            compiled: None,
            memo: Memo::default(),
            later: None,
            next: 0,
            positions: vec![0; STARTS],
            #[cfg(test)]
            is_never_compiled: false,
        }
    }
}

impl Macros {
    /// `ClearCode`: an instruction has three words, and the pointer counts instructions.
    pub fn clear_code(&mut self, instruction: u32) {
        self.next = (instruction as usize).saturating_mul(3).min(CODE_WORDS);
    }

    /// Changes a word of the code. `false` when there is no such word.
    pub fn set(&mut self, at: usize, word: u32) -> bool {
        if at >= CODE_WORDS {
            return false;
        }
        self.generation += 1;
        match &mut self.later {
            Some(later) => later.push((at, word)),
            None => _ = self.code.set(at, word),
        }
        true
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// The code, between two calls.
    pub fn words(&self) -> &[u32] {
        self.code.words()
    }

    /// `TuringMacroJit::Prepare`.
    fn prepare(&mut self) {
        #[cfg(test)]
        if self.is_never_compiled {
            return;
        }
        if self.compiled != Some(self.generation) {
            self.program = Program::new(&self.code.instructions());
            self.compiled = Some(self.generation);
        }
    }

    /// As on a host that nothing is compiled for.
    #[cfg(test)]
    pub fn never_compile(&mut self) {
        self.is_never_compiled = true;
    }
}

impl Shared {
    /// `AddCode`.
    pub(crate) fn add_code(&mut self, which: usize, word: u32) {
        let macros = &mut self.macros[which];
        if macros.set(macros.next, word) {
            macros.next += 1;
        } else {
            self.unknown("a macro is loaded behind the macro memory".into());
        }
    }

    /// Sets where a macro starts. `false` when there is no such macro.
    pub(crate) fn bind_macro(&mut self, which: usize, index: usize, start: u32) -> bool {
        let position = self.macros[which].positions.get_mut(index);
        if let Some(position) = position {
            *position = start;
            return true;
        }
        self.unknown("a macro is loaded behind the macro memory".into());
        false
    }
}

/// `std::min<u32>(value, 0x1000)`: the most words that a macro moves at once.
const LARGEST_DMA: u32 = 0x1000;
const MEM_ADDRESS_A: usize = 0x154;
const MEM_ADDRESS_B: usize = 0x155;
const DATA_RAM_ADDRESS: usize = 0x156;
const DMA_READ: usize = 0x157;
const DMA_READ_FIFOED: usize = 0x158;
const DMA_WRITE: usize = 0x159;
const DMA_REDUCTION: usize = 0x15a;
const DMA_SYNC: usize = 0x15c;
/// The methods that use the macros' memory, or add parameters.
pub(crate) const MOVES_DATA: RangeInclusive<usize> = DMA_READ..=DMA_SYNC;

/// `fast_skip_mask`: 1 for the methods of the 3D class that do nothing but set their register.
static UNCHANGED: LazyLock<Vec<u8>> = LazyLock::new(|| {
    let is_plain = |method: usize| {
        !is_method_executable(method)
            && !MOVES_DATA.contains(&method)
            && Class::Threed.names().get(method as u16).is_some()
            && method != REPORT_SEMAPHORE_EXECUTE
    };
    (0..MACRO_REGISTERS_START).map(|method| u8::from(is_plain(method))).collect()
});

/// What a macro reaches.
struct Host<'a, 'b> {
    context: &'a mut Context<'b>,
    class: Class,
}

impl Context<'_> {
    /// Which code the macro of a method is in, and where it starts.
    pub(crate) fn macro_entry(&self, class: Class, method: usize) -> (usize, u32) {
        // The compute class uses the 3D class's programs, or starts, until it loads its own.
        let compute = &self.channel.engines.kepler_compute;
        let is_compute = class == Class::Compute;
        let code = usize::from(is_compute && compute.native_compute_uploaded);
        let positions = usize::from(is_compute && compute.native_compute_positions_bound);
        let entry = (method.saturating_sub(MACRO_REGISTERS_START) >> 1) % STARTS;
        (code, self.shared.macros[positions].positions[entry])
    }

    /// Runs the macro of a method. `parameters` are what it reads, and are used up.
    pub(crate) fn execute_macro(
        &mut self,
        class: Class,
        method: usize,
        parameters: &mut Vec<u32>,
        data_ram: &mut [u32],
    ) {
        self.shared.counts.macros += 1;
        if self.is_front() && self.run_with_list_words(class, method, parameters, data_ram) {
            return;
        }
        let (code, start) = self.macro_entry(class, method);
        let macros = &mut self.shared.macros[code];
        macros.prepare();
        let result = if let Some(program) = macros.program.take() {
            let mut host = Host { context: self, class };
            let result = program.run(LONGEST, start, parameters, data_ram, &mut host);
            self.shared.macros[code].program = Some(program);
            result
        } else {
            let generation = macros.generation;
            let mut words = std::mem::take(&mut macros.code);
            let mut memo = std::mem::take(&mut macros.memo);
            macros.later = Some(Vec::new());
            let mut host = Host { context: self, class };
            let result =
                memo.run(LONGEST, generation, &mut words, start, parameters, data_ram, &mut host);
            let macros = &mut self.shared.macros[code];
            for (at, word) in macros.later.take().into_iter().flatten() {
                words.set(at, word);
            }
            (macros.code, macros.memo) = (words, memo);
            result
        };
        if let Err(why) = result {
            self.shared.unknown(format!("a macro at {start:#x} stops: {why}"));
        }
    }

    /// What is written back before a macro reads memory: words that the card may just have written, such as the arguments of
    /// indirect draws from a culling dispatch, or reports, which are held until a fence.
    fn flush_for_macro(&mut self, source: GPUVAddr, size: usize) {
        self.flush_pending_queries(source, size);
        if self.is_memory_dirty(source, size, CacheType::BUFFER_CACHE) {
            nx2_fast_draw::break_(Reason::Call, 0);
            self.flush_region(source, size, CacheType::BUFFER_CACHE);
        }
    }

    pub(crate) fn read_for_macro(&mut self, source: GPUVAddr, count: usize) -> Vec<u32> {
        if self.is_front() {
            return self.front_read_for_macro(source, count);
        }
        let mut bytes = vec![0; count * 4];
        let is_mapped = if self.shared.renderer.is_rasterizer() {
            self.flush_for_macro(source, bytes.len());
            self.read_block_unsafe(source, &mut bytes)
        } else {
            self.read_block(source, &mut bytes, CacheType::ALL)
        };
        if !is_mapped {
            self.shared.unknown("a macro reads where nothing is mapped".into());
        }
        words(&bytes)
    }

    /// The methods that move data between memory and the macros' own (`SET_MME_MEM_ADDRESS_A` and those behind it).
    fn macro_dma(
        &mut self,
        class: Class,
        method: usize,
        value: u32,
        fifo: &mut Vec<u32>,
        data_ram: &mut [u32],
    ) {
        let registers = self.channel.engines.registers(class);
        let address = u64::from(registers[MEM_ADDRESS_A] & 0x1ff_ffff) << 32
            | u64::from(registers[MEM_ADDRESS_B]);
        let ram = registers[DATA_RAM_ADDRESS] as usize;
        let taken = match method {
            DMA_WRITE => value.min(LARGEST_DMA) as usize,
            DMA_REDUCTION => 2,
            _ => 0,
        };
        // Words that only the card has yet.
        if self.has_list_words(ram..ram.saturating_add(taken)) {
            self.settle_list_words(None, data_ram);
        }
        let word = |data_ram: &[u32], at: usize| data_ram.get(at).copied().unwrap_or(0);
        match method {
            DMA_READ | DMA_READ_FIFOED => {
                let words = self.read_for_macro(address, value.min(LARGEST_DMA) as usize);
                if method == DMA_READ_FIFOED {
                    return fifo.extend(words);
                }
                for (to, word) in data_ram.iter_mut().skip(ram).zip(words) {
                    *to = word;
                }
            }
            DMA_WRITE => {
                let count = value.min(LARGEST_DMA) as usize;
                if count > 0 {
                    let words = (ram..ram + count).map(|at| word(data_ram, at));
                    let bytes: Vec<u8> = words.flat_map(u32::to_le_bytes).collect();
                    let size = bytes.len();
                    let write = move |context: &mut Context<'_>| {
                        context.write_block(address, &bytes, Order::List, "a macro");
                    };
                    match self.is_front() {
                        true => self.front_defer_write(address, size, write),
                        false => write(self),
                    }
                }
            }
            DMA_REDUCTION => {
                let is_64 = value >> 8 & 1 != 0;
                let (way, is_signed) = (value & 7, value >> 4 & 3 == 1);
                let mut operand = u64::from(word(data_ram, ram));
                if is_64 {
                    operand |= u64::from(word(data_ram, ram + 1)) << 32;
                }
                if !self.shared.renderer.is_rasterizer() {
                    let (space, size) = (self.channel.space, if is_64 { 2 } else { 1 });
                    let reduction = Some((way, is_signed));
                    return self
                        .shared
                        .release(space, address, operand, size, reduction, "a macro");
                }
                let size = if is_64 { 8 } else { 4 };
                let write = move |context: &mut Context<'_>| {
                    context.flush_for_macro(address, size);
                    let mut current = [0; 8];
                    if !context.read_block_unsafe(address, &mut current[..size]) {
                        context.shared.unknown("a macro reads where nothing is mapped".into());
                    }
                    let current = u64::from_le_bytes(current);
                    let updated = reduce(way, is_signed, current, operand, is_64).to_le_bytes();
                    context.write_block(address, &updated[..size], Order::List, "a macro");
                };
                match self.is_front() {
                    true => self.front_defer_write(address, size, write),
                    false => write(self),
                }
            }
            DMA_SYNC => {
                if let Some(to) = data_ram.get_mut(ram) {
                    *to = value;
                }
            }
            _ => {}
        }
    }
}

impl mme::Host for Host<'_, '_> {
    fn registers(&self) -> Registers<'_> {
        let engines = &self.context.channel.engines;
        let shadow = &engines.maxwell_3d.shadow_state;
        let shadow = match shadow.shadow_ram_control {
            _ if self.class != Class::Threed => None,
            ShadowRamControl::Replay => None,
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => {
                Some(Some(shadow.reg_array()))
            }
            _ => Some(None),
        };
        let unchanged = shadow.map(|shadow| Unchanged { methods: &UNCHANGED, shadow });
        Registers { values: engines.registers(self.class), unchanged }
    }

    fn left_out(&mut self, count: u32) {
        self.context.shared.counts.macro_methods += u64::from(count);
    }

    fn write(
        &mut self,
        method: u32,
        value: u32,
        fifo: &mut Vec<u32>,
        data_ram: &mut [u32],
    ) -> bool {
        let method = method as usize;
        if method >= MACRO_REGISTERS_START {
            return false;
        }
        self.context.shared.counts.macro_methods += 1;
        match self.class {
            Class::Compute => {
                self.context.kepler_compute_call_method(method, value, true, data_ram)
            }
            _ => self.context.maxwell_3d_call_method(method, value, true, data_ram),
        }
        self.context.macro_dma(self.class, method, value, fifo, data_ram);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The two tests of turing_macro_ram.cpp of Lichii.

    #[test]
    fn uploads_reach_entry_points_past_instruction_0x1000_and_nothing_behind_the_code() {
        let mut macros = Macros::default();
        let loaded = |macros: &mut Macros, start| {
            macros.clear_code(start);
            (macros.next, macros.set(macros.next, 0xabc0))
        };
        assert_eq!(loaded(&mut macros, 0x1010), (0x3030, true));
        assert_eq!(loaded(&mut macros, 0x1018), (0x3048, true));
        // Three times the last one is more than 32 bits have.
        assert_eq!(loaded(&mut macros, 0x2aab), (CODE_WORDS, false));
        assert_eq!(loaded(&mut macros, 0x5555_5556), (CODE_WORDS, false));
    }

    #[test]
    fn reductions_have_32_or_64_bits() {
        let narrow =
            |way, is_signed, current, operand| reduce(way, is_signed, current, operand, false);
        assert_eq!([0, 1, 2].map(|way| narrow(way, false, 10, 25)), [35, 10, 25]);
        assert_eq!([1, 2].map(|way| narrow(way, true, 0xffff_ffff, 1)), [0xffff_ffff, 1]);
        assert_eq!([4, 5].map(|current| narrow(3, false, current, 5)), [5, 0]);
        assert_eq!([0, 4].map(|current| narrow(4, false, current, 5)), [5, 3]);
        assert_eq!([5, 6, 7].map(|way| narrow(way, false, 0xf0, 0x3c)), [0x30, 0xfc, 0xcc]);
        assert_eq!(reduce(0, false, 0x1_0000_0000, 7, true), 0x1_0000_0007);
    }
}
