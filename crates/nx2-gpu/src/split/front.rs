//! The front of the split: what methods, macros' memory, semaphores and command lists are for it (`FrontState`, `FrontWrite`,
//! `FrontNoteWrites` and `FrontDma...` in `engines/maxwell_3d.cpp` and `engines/kepler_compute.cpp`, `CheckWithoutDrain` in
//! `engines/puller.cpp` of Lichii).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Different from the C++:
// - a list that the back has still to look at holds its own channel, and the others go on. The C++ waits for the back;
// - memory that the caches may hold is read by the back between two batches, behind what can write it, and not behind all of
//   its work;
// - `draw.begin` of the next instances is sent each time (`FrontSkipsLoopWrite`, `AddInstances`).

use std::sync::PoisonError;
use std::time::{Duration, Instant};

use super::back::ListRead;
use super::launches::{Signalled, UploadKeeper};
use super::list_words::ListWordsFront;
use super::ring::Front;
use super::{BackState, ListSlot, Split, Wrote};
use crate::classes::Class;
use crate::engines::const_buffer_info::ConstBufferInfo;
use crate::engines::engine_upload;
use crate::engines::kepler_compute::{self, is_launch};
use crate::engines::maxwell_3d::{
    self, CONST_BUFFER_DATA, CONST_BUFFER_DATA_END, MAX_CONST_BUFFERS, REPORT_SEMAPHORE_QUERY,
    RootTables, bind_group, is_method_executable, reg_index, report_semaphore,
};
use crate::engines::maxwell_dma::{self, SemaphoreType};
use crate::engines::puller::method;
use crate::gpu::{Context, Shared};
use crate::gpu_written_lists::ListWords;
use crate::log;
use crate::memory_manager::{GPUVAddr, MemoryManager, is_pitch_kind};
use crate::nx2::{ACQUIRE_GEQUAL, WRITE_LONG, matches};
use crate::nx2_fast_draw::{self, Reason};
use crate::query_cache::types::QueryType;

/// `SYNC_INFO` and the like, which [`Context::front_threed`] only sends on.
const fn is_only_sent(method: usize) -> bool {
    matches!(
        method,
        RootTables::SELECT_METHOD
            | RootTables::LOAD_METHOD
            | reg_index::WAIT_FOR_IDLE
            | maxwell_3d::RENDER_ENABLE_MODE
            | reg_index::CLEAR_REPORT_VALUE
            | reg_index::SYNC_INFO
            | reg_index::LAUNCH_DMA
            | reg_index::FRAGMENT_BARRIER
            | reg_index::INVALIDATE_TEXTURE_DATA_CACHE
            | reg_index::TILED_CACHE_BARRIER
    )
}

/// What the front keeps of a channel.
pub(crate) struct ChannelFront {
    /// `draw_pending`: draws were sent since the last macro ended, so that some can wait for its end.
    draw_pending: bool,
    /// The words of the list that the channel waits for.
    list: Option<ListSlot>,
    /// Why the list is waited for.
    pub why: &'static str,
    /// The value that is waited for is one that the back releases, which wakes the front.
    pub is_coming: bool,
    /// Those that the card takes over.
    pub(super) list_words: ListWordsFront,
    /// Those of the compute class.
    upload: UploadKeeper,
}

impl Default for ChannelFront {
    fn default() -> Self {
        Self {
            draw_pending: true,
            list: None,
            why: "a list",
            is_coming: false,
            list_words: ListWordsFront::default(),
            upload: UploadKeeper::default(),
        }
    }
}

/// Where the front finds the words of a list.
pub(crate) enum FrontList {
    /// In its copy.
    Copied,
    Words(Vec<u32>),
    Unmapped,
    /// The back looks for them.
    Later,
}

/// The place that data of a list goes to, by the upload registers of a class.
fn uploaded(registers: &[u32]) -> Wrote {
    const EXEC: usize = 0x6c;
    let upload = engine_upload::Registers::of(registers);
    if registers[EXEC] & 1 == 0 || upload.line_count == 0 {
        return Wrote::Anywhere;
    }
    let before = u64::from(upload.dest.pitch) * u64::from(upload.line_count - 1);
    Wrote::At(upload.dest.address(), before + u64::from(upload.line_length_in))
}

/// The halves of the front that a method needs: the queue, and the mappings of the channel.
macro_rules! halves {
    ($self:ident, $split:ident, $memory:ident) => {
        let space = $self.shared.spaces.get(&$self.channel.space);
        let $memory = MemoryManager { space, memory: &$self.shared.memory };
        let Some($split) = $self.shared.split.as_deref_mut() else { return };
    };
}

impl Shared {
    /// The queue to the back, when there is one.
    fn split(&mut self) -> Option<&mut Split> {
        self.split.as_deref_mut()
    }

    /// `break_unsplit` for work that is not a method, in order with the draws.
    pub(crate) fn break_fast_draw(&mut self) {
        match self.split() {
            Some(split) => split.ring.defer(|_| nx2_fast_draw::break_unsplit(Reason::Call)),
            None => nx2_fast_draw::break_unsplit(Reason::Call),
        }
    }

    /// [`nx2_fast_draw::note_sync`] in order with the draws.
    pub(crate) fn note_fast_draw_sync(&mut self) {
        match self.split() {
            Some(split) => split.ring.defer(|_| nx2_fast_draw::note_sync()),
            None => nx2_fast_draw::note_sync(),
        }
    }
}

impl Context<'_> {
    pub(crate) const fn is_front(&self) -> bool {
        self.shared.split.is_some()
    }

    /// The back does `f` with this channel, behind what was sent before `after`, and the front waits for its answer.
    pub(super) fn on_back<R: Send + 'static>(
        &mut self,
        what: &'static str,
        after: u64,
        f: impl FnOnce(&mut Context<'_>) -> R + Send + 'static,
    ) -> Option<R> {
        let id = self.channel.id;
        let split = self.shared.split()?;
        let start = Instant::now();
        let answer = split.ring.ask(after, move |back| back.context_of(id, f));
        split.waits.add(what, start.elapsed());
        answer?
    }

    /// `FrontWrite` for a method of the 3D class that is not a macro.
    pub(crate) fn front_threed(&mut self, method: usize, argument: u32, is_last_call: bool) {
        let class = Class::Threed;
        let map_serial = if bind_group(method).is_some() { self.map_serial() } else { 0 };
        let front = &mut self.channel.front;
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        let shadow = maxwell_3d.shadow_state.reg_array()[method];
        let value = maxwell_3d.process_shadow_ram(method, argument);
        let is_same_shadow = maxwell_3d.shadow_state.reg_array()[method] == shadow;
        let register = &mut maxwell_3d.regs.reg_array_mut()[method];
        let is_same = std::mem::replace(register, value) == value && is_same_shadow;
        if !is_method_executable(method) {
            if is_same {
                return self.named(class, method);
            }
            if let Some(split) = self.shared.split() {
                split.ring.method(class, method, argument, is_last_call);
            }
            return;
        }
        let regs = &mut maxwell_3d.regs;
        let mut wrote = None;
        match method {
            reg_index::SHADOW_RAM_CONTROL => {
                maxwell_3d.shadow_state.reg_array_mut()[method] = argument;
            }
            // The macros are the front's.
            maxwell_3d::LOAD_MME_INSTRUCTION_PTR => return self.shared.macros[0].clear_code(value),
            maxwell_3d::LOAD_MME_INSTRUCTION => return self.shared.add_code(0, value),
            maxwell_3d::LOAD_MME_START_ADDRESS => {
                let pointer = &mut regs.load_mme.start_address_ptr;
                let index = *pointer as usize;
                *pointer = pointer.wrapping_add(1);
                self.shared.bind_macro(0, index, value);
                return;
            }
            maxwell_3d::FALCON_4 => regs.shadow_scratch[0] = 1,
            CONST_BUFFER_DATA..=CONST_BUFFER_DATA_END => {
                let const_buffer = &mut regs.const_buffer;
                wrote = Some(Wrote::At(const_buffer.address() + u64::from(const_buffer.offset), 4));
                const_buffer.offset = const_buffer.offset.wrapping_add(4);
            }
            REPORT_SEMAPHORE_QUERY => {
                let query = regs.report_semaphore.query;
                let is_payload = query.operation() == report_semaphore::Operation::Release
                    && QueryType(query.report().0) == QueryType::Payload;
                let size = if query.short_query() != 0 { 4 } else { 16 };
                let payload = is_payload.then_some(regs.report_semaphore.payload);
                wrote = Some(Wrote::Semaphore(regs.report_semaphore.address(), size, payload));
            }
            reg_index::INLINE_DATA => wrote = Some(uploaded(regs.reg_array())),
            _ if is_only_sent(method) => {}
            _ => match bind_group(method) {
                Some(stage) => {
                    // `FrontCbBind`.
                    let bind_data = regs.bind_groups[stage];
                    let slot = bind_data.shader_slot() as usize;
                    let buffer = ConstBufferInfo {
                        address: regs.const_buffer.address(),
                        size: regs.const_buffer.size,
                        enabled: bind_data.valid() != 0,
                    };
                    if slot < MAX_CONST_BUFFERS
                        && !maxwell_3d.is_new_bind(stage, slot, buffer, map_serial)
                    {
                        return;
                    }
                }
                // Draws, and what the draw manager makes them of.
                None => {
                    front.draw_pending = true;
                    wrote = Some(Wrote::Caches);
                }
            },
        }
        halves!(self, split, memory);
        split.ring.method(class, method, argument, is_last_call);
        if let Some(wrote) = wrote {
            split.note(memory, wrote);
        }
    }

    /// The same for several words. `false` when they have to come one by one.
    pub(crate) fn front_threed_words(
        &mut self,
        method: usize,
        words: &[u32],
        pending: usize,
    ) -> bool {
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        let wrote = match method {
            CONST_BUFFER_DATA..=CONST_BUFFER_DATA_END => {
                let const_buffer = &mut maxwell_3d.regs.const_buffer;
                let (offset, size) = (const_buffer.offset, words.len() as u32 * 4);
                const_buffer.offset = offset.wrapping_add(size);
                let size = size.min(const_buffer.size.saturating_sub(offset));
                Wrote::At(const_buffer.address() + u64::from(offset), size.into())
            }
            reg_index::INLINE_DATA => uploaded(maxwell_3d.regs.reg_array()),
            _ => return false,
        };
        self.send_words(Class::Threed, method, words, pending, wrote);
        true
    }

    fn send_words(
        &mut self,
        class: Class,
        method: usize,
        words: &[u32],
        pending: usize,
        wrote: Wrote,
    ) {
        halves!(self, split, memory);
        split.ring.multi_method(class, method, words, pending);
        split.note(memory, wrote);
    }

    /// `FinishFrontMacro`.
    pub(crate) fn end_of_macro(&mut self) {
        match self.shared.split() {
            Some(split) if std::mem::take(&mut self.channel.front.draw_pending) => {
                split.ring.end_of_macro();
            }
            Some(_) => {}
            None => self.draw_deferred(false),
        }
    }

    /// `FrontCallMethod` of the compute class, for a method that is neither a macro nor loads one.
    pub(crate) fn front_compute(&mut self, method: usize, argument: u32, is_last_call: bool) {
        let registers = &mut self.channel.engines.kepler_compute.native_registers;
        self.channel.front.list_words.note_method(method, argument, registers);
        let is_same = std::mem::replace(&mut registers[method], argument) == argument;
        let wrote = match method {
            kepler_compute::REPORT_SEMAPHORE_D => {
                let address =
                    u64::from(registers[0x6c0] & 0x1ff_ffff) << 32 | u64::from(registers[0x6c1]);
                let is_reduction = argument >> 3 & 1 != 0;
                let size = if is_reduction || argument >> 28 & 1 != 0 { 4 } else { 16 };
                let payload = (!is_reduction).then_some(registers[0x6c2]);
                Some(Wrote::Semaphore(address, size, payload))
            }
            _ if is_launch(method, argument) => {
                return self.front_launch(method, argument, is_last_call);
            }
            kepler_compute::DATA_UPLOAD => {
                let wrote = uploaded(registers);
                return self.front_upload(&[argument], wrote, is_last_call, |ring| {
                    ring.method(Class::Compute, method, argument, is_last_call);
                });
            }
            kepler_compute::EXEC_UPLOAD => {
                let upload = engine_upload::Registers::of(registers);
                let wrote = uploaded(registers);
                let space = self.channel.space;
                halves!(self, split, memory);
                let kept = &mut self.channel.front.upload;
                match wrote {
                    Wrote::At(at, size) if upload.line_count == 1 => {
                        kept.begin(&split.eye(memory, space), at, size);
                    }
                    _ => kept.end(),
                }
                None
            }
            _ if is_same => return self.named_compute(method),
            _ => None,
        };
        halves!(self, split, memory);
        split.ring.method(Class::Compute, method, argument, is_last_call);
        if let Some(wrote) = wrote {
            split.note(memory, wrote);
        }
    }

    /// The same for several words. `false` when they have to come one by one.
    pub(crate) fn front_compute_words(
        &mut self,
        method: usize,
        words: &[u32],
        pending: usize,
    ) -> bool {
        let registers = &mut self.channel.engines.kepler_compute.native_registers;
        let (kepler_compute::DATA_UPLOAD, Some(&last)) = (method, words.last()) else {
            return false;
        };
        registers[method] = last;
        self.channel.front.list_words.note_upload(words.len());
        let wrote = uploaded(registers);
        self.front_upload(words, wrote, pending <= words.len(), |ring| {
            ring.multi_method(Class::Compute, method, words, pending);
        });
        true
    }

    /// `FrontNoteUpload`: words of the compute class's upload, which `send` sends.
    fn front_upload(
        &mut self,
        words: &[u32],
        wrote: Wrote,
        is_last: bool,
        send: impl FnOnce(&mut Front<BackState>),
    ) {
        let space = self.channel.space;
        halves!(self, split, memory);
        let kept = &mut self.channel.front.upload;
        match wrote {
            Wrote::At(at, size) => kept.check(&split.eye(memory, space), at, size),
            _ => kept.end(),
        }
        send(&mut split.ring);
        split.note(memory, wrote);
        let mut launches = std::mem::take(&mut split.launches);
        kept.sent(&mut launches, &split.eye(memory, space), words, is_last);
        split.launches = launches;
    }

    /// `FrontInlineQmd`, and `Signal` for the methods that signal a QMD in memory.
    fn front_launch(&mut self, method: usize, argument: u32, is_last_call: bool) {
        let space = self.channel.space;
        let registers = &self.channel.engines.kepler_compute.native_registers;
        let inline = kepler_compute::inline_qmd(registers, method);
        let signal = match &inline {
            Some(inline) => inline.is_launched.then_some((inline.address, 3)),
            None => Some((kepler_compute::signalled_qmd(registers), argument)),
        };
        halves!(self, split, memory);
        let mut device = None;
        if let Some(inline) = &inline {
            device = memory.gpu_to_cpu_address(inline.address);
            if !memory.is_fully_mapped_range(inline.address, 256) {
                // The back does nothing with it either.
                return split.ring.method(Class::Compute, method, argument, is_last_call);
            }
        }
        let signalled = signal.map(|(address, argument)| {
            let qmd = inline.as_ref().map(|inline| &inline.qmd);
            split.signal(memory, space, address, argument, qmd)
        });
        split.ring.method(Class::Compute, method, argument, is_last_call);
        if let Some(inline) = inline {
            split.note(memory, Wrote::At(inline.address, 256));
            if let Some(device) = device {
                let releases = signalled.iter().flatten().flat_map(|done| &done.releases);
                let releases: Vec<_> = releases.copied().collect();
                let position = split.ring.position();
                split.launches.note_inline(memory, device, inline.qmd, position, &releases);
            }
        }
        if let Some(signalled) = signalled {
            split.waits.add(
                match &signalled {
                    None => "(launches that the front does not know)",
                    Some(Signalled { places: None, .. }) => "(launches that write anywhere)",
                    Some(_) => "(launches with places)",
                },
                Duration::ZERO,
            );
            split.note_signalled(memory, signalled);
        }
    }

    /// Methods of the classes that have no front in the C++: they are only noted (`NoteEngineWrites`).
    pub(crate) fn front_other(
        &mut self,
        class: Class,
        method: usize,
        words: &[u32],
        pending: usize,
    ) {
        for (i, &argument) in words.iter().enumerate() {
            let is_last_call = pending - i <= 1;
            let mut wrote = [None, None];
            match class {
                Class::Upload => {
                    let regs = &mut self.channel.engines.kepler_memory.regs;
                    if let Some(register) = regs.get_mut(method) {
                        *register = argument;
                    }
                    if method == kepler_compute::DATA_UPLOAD {
                        let wrote = uploaded(regs);
                        return self.send_words(class, method, words, pending, wrote);
                    }
                }
                Class::Copy => {
                    let regs = &mut self.channel.engines.maxwell_dma.regs;
                    if regs.write_register(method, argument) && method == maxwell_dma::LAUNCH_DMA {
                        let space = self.shared.spaces.get(&self.channel.space);
                        let memory = MemoryManager { space, memory: &self.shared.memory };
                        wrote = [Some(copied(regs, memory)), released(regs)];
                    }
                }
                // Only one of them is a blit. The others are few, and in front of it.
                _ => wrote[0] = Some(Wrote::Lists),
            }
            halves!(self, split, memory);
            split.ring.method(class, method, argument, is_last_call);
            wrote.into_iter().flatten().for_each(|wrote| split.note(memory, wrote));
        }
    }

    /// The channel's own methods. `false` for those that the front does alone.
    pub(crate) fn front_puller(&mut self, method: usize, argument: u32) -> bool {
        let regs = &self.channel.engines.puller;
        let mut wrote = [None, None];
        match method {
            method::SEMAPHORE_ADDRESS_HIGH
            | method::SEMAPHORE_ADDRESS_LOW
            | method::SEMAPHORE_SEQUENCE_PAYLOAD
            | method::SEMAPHORE_ADDR_LO..=method::SEMAPHORE_ACQUIRE
            | method::REF_CNT
            | method::SYNCPOINT_OPERATION
            | method::WAIT_FOR_IDLE
            | method::MEM_OP_B => {}
            method::SEMAPHORE_OPERATION if argument & 0xf == WRITE_LONG => {
                let address = u64::from(regs[method::SEMAPHORE_ADDRESS_HIGH]) << 32
                    | u64::from(regs[method::SEMAPHORE_ADDRESS_LOW]);
                let payload = Some(regs[method::SEMAPHORE_SEQUENCE_PAYLOAD]);
                let size = if argument & 1 << 24 != 0 { 4 } else { 16 };
                let mirror = self.shared.semaphores.semaphore_mirror(address);
                wrote = [Some(address), mirror]
                    .map(|at| at.map(|at| Wrote::Semaphore(at, size, payload)));
            }
            method::SEMAPHORE_RELEASE => {
                let address = u64::from(regs[method::SEMAPHORE_ADDR_HI] & 0x1ff_ffff) << 32
                    | u64::from(regs[method::SEMAPHORE_ADDR_LO] & !3);
                let payload = regs[method::SEMAPHORE_PAYLOAD_LO];
                if argument & 7 == 1 {
                    wrote[0] = Some(Wrote::Semaphore(address, 4, Some(payload)));
                }
            }
            _ => return false,
        }
        let space = self.shared.spaces.get(&self.channel.space);
        let memory = MemoryManager { space, memory: &self.shared.memory };
        if let Some(split) = self.shared.split.as_deref_mut() {
            split.ring.method(Class::Channel, method, argument, true);
            wrote.into_iter().flatten().for_each(|wrote| split.note(memory, wrote));
            if method == method::SEMAPHORE_RELEASE && argument & 7 != 1 {
                split.writes.note_sync(split.ring.position());
            }
        }
        true
    }

    /// `CheckWithoutDrain`: whether a semaphore has its value, or gets it from work that was sent before. What comes behind it
    /// is then behind that work for the card, too.
    pub(crate) fn front_is_acquired(
        &mut self,
        address: GPUVAddr,
        operation: u32,
        value: u32,
    ) -> bool {
        let mut word = [0; 4];
        if !self.read_block_unsafe(address, &mut word) {
            self.shared.unknown("a channel waits where nothing is mapped".into());
        }
        let guest = u32::from_le_bytes(word);
        let device = self.gpu_memory().gpu_to_cpu_address(address);
        let semaphores = self.shared.semaphores.clone();
        let current = device.and_then(|device| semaphores.read(device, guest)).unwrap_or(guest);
        if matches(operation, value, current) {
            return true;
        }
        let (Some(device), Some(split)) = (device, self.shared.split()) else { return false };
        let is_queued = split.writes.semaphore(device);
        let is_queued = is_queued.is_some_and(|write| !split.ring.ran(write.position));
        self.channel.front.is_coming = is_queued || semaphores.promised(device).is_some();
        let Some(split) = self.shared.split() else { return false };
        if operation != ACQUIRE_GEQUAL {
            return false;
        }
        // Behind its position the back has made a promise of it, which goes once the value is in memory.
        let queued = split.writes.semaphore(device);
        let queued = queued.filter(|write| !split.ring.ran(write.position));
        let is_met = queued.and_then(|write| write.payload).is_some_and(|payload| payload >= value)
            || semaphores.promised(device).is_some_and(|payload| payload >= value);
        if is_met {
            split.writes.note_sync(split.ring.position());
        }
        is_met
    }

    /// The valve of `CanResumeAcquire`: a release can wait for a fence that nothing makes, and a word can be in the caches.
    pub(crate) fn front_kick(&mut self, address: GPUVAddr, operation: u32, value: u32) -> bool {
        let device = self.gpu_memory().gpu_to_cpu_address(address);
        let Some(split) = self.shared.split() else { return false };
        if device.is_some_and(|device| split.view.may_be_gpu_written(device, 4)) {
            let after = split.ring.position();
            let word = self.on_back("a value in the caches", after, move |context| {
                context.read_semaphore_word(address)
            });
            return word.is_some_and(|word| matches(operation, value, word));
        }
        split.ring.urge(0, |back| back.gpu.shared.renderer.kick_pending_fences());
        false
    }

    /// `ReadSemaphoreWord`, for a message.
    pub(crate) fn front_semaphore_word(&mut self, address: GPUVAddr) -> u32 {
        let mut word = [0; 4];
        self.read_block_unsafe(address, &mut word);
        u32::from_le_bytes(word)
    }

    /// `FrontDmaRead`: what a macro reads.
    pub(crate) fn front_read_for_macro(&mut self, source: GPUVAddr, count: usize) -> Vec<u32> {
        let size = count * 4;
        let runs = self.runs(source, size);
        let Some(split) = self.shared.split() else { return Vec::new() };
        let mut target = 0;
        for (place, part) in runs.clone() {
            target = split.writes.target(place, part.len() as u64).max(target);
        }
        let start = Instant::now();
        if split.ring.wait_until(target) {
            split.waits.add("memory for a macro", start.elapsed());
        }
        let is_cached = runs.into_iter().any(|(place, part)| {
            let size = part.len() as u64;
            split.view.may_be_gpu_written(place, size) || split.view.may_hold_reports(place, size)
        });
        if is_cached {
            const WHAT: &str = "memory for a macro, which the caches have";
            let read = move |context: &mut Context<'_>| context.read_for_macro(source, count);
            let words = self.on_back(WHAT, target, read);
            return words.unwrap_or_else(|| vec![0; count]);
        }
        let mut bytes = vec![0; size];
        if !self.read_block_unsafe(source, &mut bytes) {
            self.shared.unknown("a macro reads where nothing is mapped".into());
        }
        crate::trace::words(&bytes)
    }

    /// `FrontDmaWrite` and `FrontDmaReduction`: the back writes, and the front notes where.
    pub(crate) fn front_defer_write(
        &mut self,
        at: GPUVAddr,
        size: usize,
        f: impl FnOnce(&mut Context<'_>) + Send + 'static,
    ) {
        halves!(self, split, memory);
        split.defer(f);
        split.note(memory, Wrote::At(at, size as u64));
    }

    /// The words of a list. `is_copied`: those from when it was handed in are right, unless the card or an image wrote there.
    /// `is_new`: nothing of it was done yet.
    pub(crate) fn front_list(
        &mut self,
        at: GPUVAddr,
        size: usize,
        is_copied: bool,
        is_new: bool,
    ) -> FrontList {
        if let Some(slot) = self.channel.front.list.take() {
            let answer = slot.lock().unwrap_or_else(PoisonError::into_inner).take();
            return match answer {
                Some(None) => FrontList::Copied,
                Some(Some(ListWords::Words(words))) => FrontList::Words(words),
                Some(Some(_)) => FrontList::Unmapped,
                None => {
                    self.channel.front.list = Some(slot);
                    FrontList::Later
                }
            };
        }
        let runs = self.runs(at, size * 4);
        let id = self.channel.id;
        let Some(split) = self.shared.split() else { return FrontList::Unmapped };
        let (mut target, mut is_cached, mut is_written) = (0, false, false);
        let place = runs.whole(size * 4);
        let mut is_newer = false;
        for (place, part) in runs {
            let size = part.len() as u64;
            target = split.writes.list_target(place, size).max(target);
            is_written |= split.view.may_be_gpu_written(place, size);
            is_newer |= split.view.may_be_newer_for_lists(place, size);
            is_cached |=
                split.view.may_hold_images(place, size) || split.view.may_hold_reports(place, size);
        }
        let ran = split.ring.ran(target);
        // A launch that is still to be done writes it. The words are copied behind it, too.
        let is_launched = !ran
            && place.is_some_and(|place| {
                split.writes.is_launch_target(place, size as u64 * 4, split.ring.last_run())
            });
        if (is_newer && ran || is_launched) && !is_cached {
            let words = place.filter(|_| ran).and_then(|place| split.kept_list(place, size));
            let words = words.or_else(|| match is_new {
                true => self.take_list_words(at, size),
                false => None,
            });
            if let Some(words) = words {
                return FrontList::Words(words);
            }
        }
        let Some(split) = self.shared.split() else { return FrontList::Unmapped };
        if is_newer || is_cached || !ran {
            self.channel.front.why = match (ran, is_newer, is_cached) {
                (false, ..) => "a list, until the back is there",
                (true, true, _) => "a list that the card wrote",
                (true, false, true) => "a list where an image or a report can be",
                (true, false, false) => "a list",
            };
            let slot = ListSlot::default();
            let read =
                ListRead { channel: id, at, size, is_copied, slot: slot.clone(), tick: None };
            split.ring.urge(target, move |back| back.read_list(read));
            self.channel.front.list = Some(slot);
            return FrontList::Later;
        }
        // Its page has the game's own words again, but the snapshot can be from before.
        if is_copied && !is_written {
            return FrontList::Copied;
        }
        let mut bytes = vec![0; size * 4];
        match self.read_block_unsafe(at, &mut bytes) {
            true => FrontList::Words(crate::trace::words(&bytes)),
            false => FrontList::Unmapped,
        }
    }

    /// Whether the back has the words that the channel waits for.
    pub(crate) fn has_front_list(&self) -> bool {
        let slot = self.channel.front.list.as_ref();
        slot.is_none_or(|slot| slot.lock().unwrap_or_else(PoisonError::into_inner).is_some())
    }

    /// Says so when a compute method has no name, as [`Context::named`] does for those that are sent.
    fn named_compute(&mut self, method: usize) {
        if !kepler_compute::is_plain(method) {
            return;
        }
        self.named(Class::Compute, method);
    }
}

/// Where a launch of the copy class writes.
fn copied(regs: &maxwell_dma::Regs, memory: MemoryManager<'_>) -> Wrote {
    let launch = regs.launch_dma;
    if launch.remap_enable() {
        return Wrote::Lists;
    }
    let (at, length) = (regs.offset_out.address(), u64::from(regs.line_length_in));
    match (launch.multi_line_enable(), launch.is_dst_pitch(), u64::try_from(regs.pitch_out)) {
        (false, ..) if is_pitch_kind(memory.get_page_kind(at)) => Wrote::At(at, length),
        (true, true, Ok(pitch)) => {
            Wrote::At(at, pitch * u64::from(regs.line_count.saturating_sub(1)) + length)
        }
        _ => Wrote::Lists,
    }
}

/// The release at the end of a copy.
fn released(regs: &maxwell_dma::Regs) -> Option<Wrote> {
    let size = match regs.launch_dma.semaphore_type() {
        SemaphoreType::RELEASE_ONE_WORD_SEMAPHORE => 4,
        SemaphoreType::RELEASE_FOUR_WORD_SEMAPHORE => 16,
        SemaphoreType::NONE => return None,
        SemaphoreType::Other => {
            log::error(format_args!("a copy with an unknown release"));
            return None;
        }
    };
    let semaphore = regs.semaphore;
    Some(Wrote::Semaphore(semaphore.address.address(), size, Some(semaphore.payload)))
}
