//! Command lists whose words the card wrote and takes over itself, so that the front does not wait for them
//! (`video_core/nx2_list_indirect.h`, `TakeGpuWrittenListWords` in `dma_pusher.cpp` of Lichii).
//!
//! A game can have the card work out how much a later launch has to do, and write it into a list as the arguments of a macro.
//! Most macros only move them on, into the launch. Then the front goes on with placeholders, the back has the card copy the
//! words where the list is, and the card launches from its copy. [`super::tagged_run`] tells beforehand whether the words are only
//! moved. In all other cases they are waited for.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Different from the C++: who holds a slot is looked up and not counted. The macros' memory going to guest memory
// ([`Context::settle_list_words`]) waits for the words that it has.

use std::collections::HashMap;

use super::tagged_run::{self, Reads, TaggedRun, Word, Write};
use crate::classes::Class;
use crate::engines::kepler_compute::{DATA_UPLOAD, EXEC_UPLOAD};
use crate::gpu::{Context, MACRO_REGISTERS_START};
use crate::list_slots::{SLOT_WORDS, placeholder, placeholder_slot, placeholder_word};
use crate::memory_manager::GPUVAddr;

/// The words of a QMD in the list that say how much a launch does.
const INLINE_QMD_GRID: std::ops::RangeInclusive<usize> = 0xc8 + 12..=0xc8 + 14;

/// `UploadState`: the inline upload of the compute class as the back runs it.
#[derive(Clone, Copy, Default)]
struct UploadState {
    /// Sent since it began.
    words: u32,
    /// In bytes.
    size: u32,
    is_linear: bool,
}

impl UploadState {
    /// `NoteUploadMethod`. `register` gives what was there before.
    fn note(&mut self, method: usize, argument: u32, register: impl Fn(usize) -> u32) {
        match method {
            EXEC_UPLOAD => {
                let size = u64::from(register(0x60)) * u64::from(register(0x61));
                let size = u32::try_from(size).unwrap_or(0);
                *self = Self { words: 0, size, is_linear: argument & 1 != 0 };
            }
            DATA_UPLOAD => self.words += 1,
            _ => {}
        }
    }
}

/// Which words a call that comes next has as its arguments.
#[derive(Clone, Copy)]
struct Pending {
    slot: u32,
    count: usize,
}

/// What a channel has of list words.
#[derive(Default)]
pub(super) struct ListWordsFront {
    /// Places in the macros' memory and registers of the compute class, with the placeholders that were put there. Any other
    /// value there means that it is gone.
    data: Vec<(u32, u32)>,
    registers: Vec<(u32, u32)>,
    pending: Option<Pending>,
    /// The slots that these name.
    slots: Vec<u32>,
    upload: UploadState,
    /// What the macros can read, by code and start, with the version of the code.
    reads: HashMap<(usize, u32), (u64, Reads)>,
}

impl ListWordsFront {
    /// The back is sent a method of the compute class.
    pub fn note_method(&mut self, method: usize, argument: u32, registers: &[u32]) {
        self.upload.note(method, argument, |at| registers[at]);
    }

    pub const fn note_upload(&mut self, count: usize) {
        self.upload.words += count as u32;
    }

    const fn is_empty(&self) -> bool {
        self.data.is_empty() && self.registers.is_empty() && self.pending.is_none()
    }

    /// `Prune`: forgets what was written over.
    fn prune(&mut self, data_ram: &[u32], registers: &[u32]) {
        self.data.retain(|&(at, value)| data_ram[at as usize] == value);
        self.registers.retain(|&(at, value)| registers[at as usize] == value);
    }

    /// Slots that nothing names any more.
    fn dropped(&mut self) -> Vec<u32> {
        let Self { data, registers, pending, slots, .. } = self;
        let is_named = |slot: u32| {
            data.iter().chain(&*registers).any(|&(_, value)| placeholder_slot(value) == slot)
                || pending.is_some_and(|pending| pending.slot == slot)
        };
        slots.extract_if(.., |slot| !is_named(*slot)).collect()
    }
}

/// `Hold`: `at` has `word` from now on.
fn hold(held: &mut Vec<(u32, u32)>, Write { to, word }: Write) {
    held.retain(|&(at, _)| at != to);
    if word.is_tagged {
        held.push((to, word.value));
    }
}

/// `MayRead`.
fn may_read(reads: Option<&Vec<u32>>, held: &[(u32, u32)]) -> bool {
    !held.is_empty() && reads.is_none_or(|reads| held.iter().any(|(at, _)| reads.contains(at)))
}

impl Context<'_> {
    /// `TakeGpuWrittenListWords`: whether all of a list's words, which the card may have written, are the arguments of a compute
    /// macro that only moves them on. They are placeholders then.
    pub(super) fn take_list_words(&mut self, at: GPUVAddr, count: usize) -> Option<Vec<u32>> {
        let state = self.channel.dma_pusher.dma_state;
        let method = state.method as usize;
        let compute = &self.channel.engines.kepler_compute;
        if !(1..=SLOT_WORDS as usize).contains(&count)
            || state.method_count as usize != count
            || method < MACRO_REGISTERS_START
            || method & 1 != 0
            || self.class_of(state.subchannel) != Some(Class::Compute)
            || compute.is_in_macro()
        {
            return None;
        }
        let device = self.runs(at, count * 4).whole(count * 4)?;
        let slot = self.shared.split.as_ref()?.view.acquire_list_slot()?;
        let words: Vec<u32> = (0..count as u32).map(|word| placeholder(slot, word)).collect();
        let data_ram = std::mem::take(&mut self.channel.engines.native_data_ram);
        let is_moved = self.follow(method, &words, true, &data_ram).is_some();
        self.channel.engines.native_data_ram = data_ram;
        let split = self.shared.split.as_mut()?;
        if !is_moved {
            // Nothing was sent with it.
            split.view.release_list_slot(slot);
            return None;
        }
        let front = &mut self.channel.front.list_words;
        front.slots.push(slot);
        front.pending = Some(Pending { slot, count });
        split.defer(move |context| {
            context.render(Class::Compute, |renderer, state| {
                renderer.nx2_snapshot_list_words(state, device, count as u32, slot);
            });
        });
        Some(words)
    }

    /// `DryRun` and `Places`: what a compute call does, and for each method where in memory the word goes that it uploads. `None`
    /// when a list word would come to where the back does not look for one.
    fn follow(
        &self,
        method: usize,
        parameters: &[u32],
        is_tagged: bool,
        data_ram: &[u32],
    ) -> Option<(TaggedRun, Vec<Option<u64>>)> {
        let (code, start) = self.macro_entry(Class::Compute, method);
        let front = &self.channel.front.list_words;
        let registers = &self.channel.engines.kepler_compute.native_registers;
        let parameters: Vec<_> =
            parameters.iter().map(|&value| Word { value, is_tagged }).collect();
        let word = |held: &[(u32, u32)], all: &[u32], at: u32| {
            let value = all.get(at as usize).copied().unwrap_or(0);
            Word { value, is_tagged: held.contains(&(at, value)) }
        };
        let run = tagged_run::run(
            self.shared.macros[code].words(),
            start,
            &parameters,
            |at| word(&front.data, data_ram, at),
            |at| word(&front.registers, registers, at),
        )?;
        let mut upload = front.upload;
        let mut places = Vec::with_capacity(run.methods.len());
        for (i, &Write { to, word }) in run.methods.iter().enumerate() {
            let to = to as usize;
            let register = |at: usize| {
                let own = run.methods[..i].iter().rev().find(|write| write.to as usize == at);
                own.map_or(registers[at], |write| write.word.value)
            };
            // It loads macros.
            if (0x45..=0x48).contains(&to) {
                return None;
            }
            places.push(match to {
                DATA_UPLOAD if word.is_tagged => {
                    if !upload.is_linear
                        || register(0x61) != 1
                        || upload.words * 4 + 4 > upload.size
                    {
                        return None;
                    }
                    let start = u64::from(register(0x62)) << 32 | u64::from(register(0x63));
                    let at = start + u64::from(upload.words) * 4;
                    Some(self.runs(at, 4).whole(4)?)
                }
                _ if word.is_tagged && !INLINE_QMD_GRID.contains(&to) => return None,
                _ => None,
            });
            upload.note(to, word.value, register);
        }
        Some((run, places))
    }

    /// `ComputeFront::Run`: does a call that has list words, or can come to some. Otherwise it is `false`, and the caller runs it:
    /// what it can come to are the words themselves then.
    pub(crate) fn run_with_list_words(
        &mut self,
        class: Class,
        method: usize,
        parameters: &mut [u32],
        data_ram: &mut [u32],
    ) -> bool {
        if self.channel.front.list_words.is_empty() {
            return false;
        }
        let front = &mut self.channel.front.list_words;
        front.prune(data_ram, &self.channel.engines.kepler_compute.native_registers);
        let is_pending = class == Class::Compute
            && front.pending.is_some_and(|Pending { slot, count }| {
                let words = (0..count as u32).map(|word| placeholder(slot, word));
                parameters.iter().copied().eq(words)
            });
        if !is_pending && !self.may_read_list_words(class, method) {
            self.drop_list_slots();
            return false;
        }
        // The 3D class has nothing that takes the words over.
        let followed = match class {
            Class::Compute => self.follow(method, parameters, is_pending, data_ram),
            _ => None,
        };
        let Some((run, places)) = followed else {
            self.settle_list_words(is_pending.then_some(parameters), data_ram);
            return false;
        };
        // `Commit`.
        for write in run.data {
            data_ram[write.to as usize] = write.word.value;
            hold(&mut self.channel.front.list_words.data, write);
        }
        self.shared.counts.macro_methods += run.methods.len() as u64;
        for (write, place) in run.methods.into_iter().zip(places) {
            self.kepler_compute_call_method(write.to as usize, write.word.value, true, data_ram);
            if let (Some(device), Some(split)) = (place, &mut self.shared.split) {
                let value = write.word.value;
                split.defer(move |context| {
                    context.shared.renderer.nx2_note_owed_list_word(device, value);
                });
            }
            hold(&mut self.channel.front.list_words.registers, write);
        }
        if is_pending {
            self.channel.front.list_words.pending = None;
        }
        self.drop_list_slots();
        true
    }

    /// `MayReadHeld`.
    fn may_read_list_words(&mut self, class: Class, method: usize) -> bool {
        let front = &self.channel.front.list_words;
        if front.data.is_empty() && (class != Class::Compute || front.registers.is_empty()) {
            return false;
        }
        let (code, start) = self.macro_entry(class, method);
        let macros = &self.shared.macros[code];
        let front = &mut self.channel.front.list_words;
        let entry = front.reads.entry((code, start));
        let (generation, reads) =
            entry.or_insert_with(|| (macros.generation(), Reads::of(macros.words(), start)));
        if *generation != macros.generation() {
            (*generation, *reads) = (macros.generation(), Reads::of(macros.words(), start));
        }
        may_read(reads.data.as_ref(), &front.data)
            || class == Class::Compute && may_read(reads.registers.as_ref(), &front.registers)
    }

    /// Whether the macros' memory has list words in a range.
    pub(crate) fn has_list_words(&self, range: std::ops::Range<usize>) -> bool {
        let held = &self.channel.front.list_words.data;
        held.iter().any(|&(at, _)| range.contains(&(at as usize)))
    }

    /// `ConcretizeAll`: waits for the words, and puts them where their placeholders are.
    pub(crate) fn settle_list_words(
        &mut self,
        parameters: Option<&mut [u32]>,
        data_ram: &mut [u32],
    ) {
        let slots = self.channel.front.list_words.slots.clone();
        let after = self.shared.split.as_ref().map_or(0, |split| split.ring.position());
        let asked = slots.clone();
        let words = self.on_back("the words of a list", after, move |context| {
            let mut words = vec![0; asked.len() * SLOT_WORDS as usize];
            context.shared.renderer.nx2_read_list_slots(&asked, &mut words);
            words
        });
        let words = words.unwrap_or_else(|| vec![0; slots.len() * SLOT_WORDS as usize]);
        let real = |value: u32| {
            let slot = slots.iter().position(|&slot| slot == placeholder_slot(value));
            slot.map_or(0, |i| words[i * SLOT_WORDS as usize + placeholder_word(value) as usize])
        };
        let front = &mut self.channel.front.list_words;
        front.prune(data_ram, &self.channel.engines.kepler_compute.native_registers);
        for (at, value) in front.data.drain(..) {
            data_ram[at as usize] = real(value);
        }
        parameters.into_iter().flatten().for_each(|value| *value = real(*value));
        front.pending = None;
        for (at, value) in std::mem::take(&mut front.registers) {
            let value = real(value);
            self.channel.engines.kepler_compute.native_registers[at as usize] = value;
            // Only macros read back what was uploaded.
            if at as usize != DATA_UPLOAD
                && let Some(split) = &mut self.shared.split
            {
                split.ring.method(Class::Compute, at as usize, value, true);
            }
        }
        self.drop_list_slots();
    }

    /// `ReleaseSlot`, for all that the front names no more.
    fn drop_list_slots(&mut self) {
        let dropped = self.channel.front.list_words.dropped();
        let Some(split) = self.shared.split.as_mut().filter(|_| !dropped.is_empty()) else {
            return;
        };
        split.defer(move |context| {
            for slot in dropped {
                context.shared.renderer.nx2_release_list_slot(slot);
            }
        });
    }

    /// The channel goes.
    pub(crate) fn forget_list_words(&mut self) {
        let front = &mut self.channel.front.list_words;
        front.data.clear();
        front.registers.clear();
        front.pending = None;
        self.drop_list_slots();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_goes_with_the_last_place_that_names_it() {
        let write = |to, slot, is_tagged| Write {
            to,
            word: Word { value: placeholder(slot, 1), is_tagged },
        };
        let mut front = ListWordsFront { slots: vec![3, 4], ..ListWordsFront::default() };
        hold(&mut front.data, write(7, 3, true));
        hold(&mut front.registers, write(9, 3, true));
        front.pending = Some(Pending { slot: 4, count: 3 });
        assert_eq!(front.dropped(), []);
        front.pending = None;
        assert_eq!(front.dropped(), [4]);
        hold(&mut front.data, write(7, 3, false));
        assert_eq!(front.dropped(), []);
        front.prune(&[], &[0; 16]);
        assert_eq!(front.dropped(), [3]);
        assert!(front.is_empty());
    }

    #[test]
    fn an_upload_counts_its_words_from_the_last_beginning() {
        let mut upload = UploadState::default();
        upload.note(EXEC_UPLOAD, 1, |at| if at == 0x60 { 12 } else { 2 });
        upload.note(DATA_UPLOAD, 5, |_| 0);
        assert_eq!((upload.words, upload.size, upload.is_linear), (1, 24, true));
        upload.note(EXEC_UPLOAD, 0, |_| 0x10_0000);
        assert_eq!((upload.words, upload.size, upload.is_linear), (0, 0, false));
    }
}
