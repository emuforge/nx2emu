//! `video_core/engines/kepler_compute` (.h,.cpp) (upstream reference): the compute class.
//!
//! A channel of a Switch 2 is always native: its launches are QMDs in memory (`ProcessNativeMethod`). A renderer that is not
//! written after the reference gets them from `behind.rs`.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Left out:
// - the launch by registers of the first Switch: `ProcessLaunch` (kepler_compute.cpp:2370), the rest of `CallMethod` behind
//   `ProcessNativeMethod` (640-680), `uploads` and `indirect_compute`;
// - all that is there for one game, for upscalers and for DLSS: 28-79, 793-958 and 1010-2369, with `replay_constants`;
// - the front half of the split graphics thread (2405-3387), which is in `split`;
// - the traces. The macros' memo and their translation to x86 (300-345) are in `macro_engine.rs`.
#![allow(missing_docs, reason = "the names are those of the C++ file")]

use bytemuck::{Pod, Zeroable};

use crate::classes::{Class, METHODS};
use crate::engines::engine_upload;
use crate::gpu::{Context, MACRO_REGISTERS_START};
use crate::list_slots::{
    SLOT_WORDS, grid_slot, is_placeholder, placeholder_slot, placeholder_word,
};
use crate::log;
use crate::memory_manager::GPUVAddr;
use crate::native_qmd::{Descriptor, Host, reduce_semaphore};
use crate::nx2::GuestWord;
use crate::query_cache::types::{QueryPropertiesFlags, QueryType};
use crate::renderer::Dispatch;

/// `NumConstBuffers`.
pub const NUM_CONST_BUFFERS: usize = 8;

/// The place and the last entry of a table of textures or samplers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct DescriptorTable {
    pub address_high: u32,
    pub address_low: u32,
    pub limit: u32,
}

impl DescriptorTable {
    #[must_use]
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct CodeLoc {
    pub address_high: u32,
    pub address_low: u32,
}

impl CodeLoc {
    #[must_use]
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct LaunchDescLoc {
    pub address: u32,
}

impl LaunchDescLoc {
    #[must_use]
    pub const fn address(&self) -> GPUVAddr {
        (self.address as u64) << 8
    }
}

/// `Regs::NUM_REGS`.
pub const NUM_REGS: usize = 0xcf8;

/// `KeplerCompute::Regs`.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Regs {
    pub words_0: [u32; 0x60],
    pub upload: engine_upload::Registers,
    pub exec_upload: u32,
    pub data_upload: u32,
    pub words_6e: [u32; 0x3f],
    pub launch_desc_loc: LaunchDescLoc,
    pub word_ae: u32,
    pub launch: u32,
    pub words_b0: [u32; 0x4a7],
    pub tsc: DescriptorTable,
    pub words_55a: [u32; 0x3],
    pub tic: DescriptorTable,
    pub words_560: [u32; 0x22],
    pub code_loc: CodeLoc,
    pub words_584: [u32; 0x3fe],
    pub tex_cb_index: u32,
    pub words_983: [u32; 0x375],
}

const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<Regs>() == NUM_REGS * 4);
    assert!(offset_of!(Regs, upload) == 0x60 * 4);
    assert!(offset_of!(Regs, exec_upload) == EXEC_UPLOAD * 4);
    assert!(offset_of!(Regs, data_upload) == DATA_UPLOAD * 4);
    assert!(offset_of!(Regs, launch_desc_loc) == 0xad * 4);
    assert!(offset_of!(Regs, launch) == 0xaf * 4);
    assert!(offset_of!(Regs, tsc) == 0x557 * 4);
    assert!(offset_of!(Regs, tic) == 0x55d * 4);
    assert!(offset_of!(Regs, code_loc) == 0x582 * 4);
    assert!(offset_of!(Regs, tex_cb_index) == 0x982 * 4);
    assert!(size_of::<LaunchParams>() == 0x40 * 4);
    assert!(offset_of!(LaunchParams, const_buffer_config) == 29 * 4);
    assert!(offset_of!(LaunchParams, word_45) == 45 * 4);
};

impl Regs {
    #[must_use]
    pub fn reg_array(&self) -> &[u32] {
        bytemuck::cast_slice(bytemuck::bytes_of(self))
    }
    pub fn reg_array_mut(&mut self) -> &mut [u32] {
        bytemuck::cast_slice_mut(bytemuck::bytes_of_mut(self))
    }
}

/// `LaunchParams::ConstBufferConfig`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct ConstBufferConfig {
    pub address_low: u32,
    /// The upper 8 bits of the address, and from bit 15 on the size.
    pub raw_high: u32,
}

impl ConstBufferConfig {
    #[must_use]
    pub const fn address(&self) -> GPUVAddr {
        ((self.raw_high & 0xff) as u64) << 32 | self.address_low as u64
    }
    #[must_use]
    pub const fn size(&self) -> u32 {
        self.raw_high >> 15
    }
}

/// `KeplerCompute::LaunchParams`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct LaunchParams {
    pub words_0: [u32; 8],
    pub word_8: u32,
    pub words_9: [u32; 2],
    pub word_11: u32,
    pub word_12: u32,
    pub word_13: u32,
    pub words_14: [u32; 3],
    pub word_17: u32,
    pub word_18: u32,
    pub word_19: u32,
    pub word_20: u32,
    pub words_21: [u32; 8],
    pub const_buffer_config: [ConstBufferConfig; NUM_CONST_BUFFERS],
    pub word_45: u32,
    pub word_46: u32,
    pub word_47: u32,
    pub words_48: [u32; 0x10],
}

impl Default for LaunchParams {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl LaunchParams {
    #[must_use]
    pub const fn program_start(&self) -> u32 {
        self.word_8
    }
    #[must_use]
    pub const fn linked_tsc(&self) -> bool {
        self.word_11 >> 30 & 1 != 0
    }
    #[must_use]
    pub const fn grid_dim_x(&self) -> u32 {
        self.word_12 & 0x7fff_ffff
    }
    #[must_use]
    pub const fn grid_dim_y(&self) -> u32 {
        self.word_13 & 0xffff
    }
    #[must_use]
    pub const fn grid_dim_z(&self) -> u32 {
        self.word_13 >> 16
    }
    #[must_use]
    pub const fn shared_alloc(&self) -> u32 {
        self.word_17 & 0x3_ffff
    }
    #[must_use]
    pub const fn block_dim_x(&self) -> u32 {
        self.word_18 >> 16
    }
    #[must_use]
    pub const fn block_dim_y(&self) -> u32 {
        self.word_19 & 0xffff
    }
    #[must_use]
    pub const fn block_dim_z(&self) -> u32 {
        self.word_19 >> 16
    }
    #[must_use]
    pub const fn const_buffer_enable_mask(&self) -> u32 {
        self.word_20 & 0xff
    }
    #[must_use]
    pub const fn cache_layout(&self) -> u32 {
        self.word_20 >> 29 & 3
    }
    #[must_use]
    pub const fn local_pos_alloc(&self) -> u32 {
        self.word_45 & 0xf_ffff
    }
    #[must_use]
    pub const fn barrier_alloc(&self) -> u32 {
        self.word_45 >> 27
    }
    #[must_use]
    pub const fn local_neg_alloc(&self) -> u32 {
        self.word_46 & 0xf_ffff
    }
    #[must_use]
    pub const fn gpr_alloc(&self) -> u32 {
        self.word_46 >> 24 & 0x1f
    }
    #[must_use]
    pub const fn local_crs_alloc(&self) -> u32 {
        self.word_47 & 0xf_ffff
    }

    /// The first half of `DispatchNativeCompute`: what a QMD says. `None` when a constant buffer lies above the addresses that
    /// are supported.
    fn of(qmd: &Descriptor) -> Option<Self> {
        let mut launch = Self {
            word_12: qmd[12] & 0x7fff_ffff,
            word_13: qmd[13] & 0xffff | qmd[14] << 16,
            word_17: qmd[17] & 0x3_ffff,
            word_18: qmd[18] & 0xffff_0000,
            word_19: qmd[19],
            word_20: qmd[20] & 0xff,
            word_45: qmd[23] & 0xf_ffff,
            word_47: qmd[50] & 0xf_ffff,
            ..Self::default()
        };
        for (slot, buffer) in launch.const_buffer_config.iter_mut().enumerate() {
            let high = qmd[33 + slot * 2];
            if high & 0x1_ff00 != 0 {
                return None;
            }
            buffer.address_low = qmd[32 + slot * 2];
            buffer.raw_high = high & 0xff | (high >> 19 & 0x1fff) << 4 << 15;
        }
        Some(launch)
    }
}

/// `KeplerCompute`.
pub struct KeplerCompute {
    pub regs: Box<Regs>,
    pub launch_description: LaunchParams,
    /// All registers of the class. Those that both have are in [`Regs`] too.
    pub native_registers: Vec<u32>,
    pub(crate) upload_state: engine_upload::State,
    /// The macro whose parameters are collected, and those.
    native_executing_macro: Option<usize>,
    native_parameters: Vec<u32>,
    pub(crate) native_bind_pointer: u32,
    /// This channel loaded macros for the class itself, or places where they start. Until then those of the 3D class are used.
    pub(crate) native_compute_uploaded: bool,
    pub(crate) native_compute_positions_bound: bool,
    indirect_list_slot: Option<u32>,
}

impl Default for KeplerCompute {
    fn default() -> Self {
        Self {
            regs: Box::new(<Regs as Zeroable>::zeroed()),
            launch_description: LaunchParams::default(),
            native_registers: vec![0; METHODS],
            upload_state: engine_upload::State::default(),
            native_executing_macro: None,
            native_parameters: Vec::new(),
            native_bind_pointer: 0,
            native_compute_uploaded: false,
            native_compute_positions_bound: false,
            indirect_list_slot: None,
        }
    }
}

impl KeplerCompute {
    /// `IsNativeMode`: launches are QMDs, on every channel of a Switch 2.
    #[must_use]
    pub const fn is_native_mode(&self) -> bool {
        true
    }

    /// `GetIndirectComputeAddress`: only the launch by registers sets one.
    #[must_use]
    pub const fn get_indirect_compute_address(&self) -> Option<GPUVAddr> {
        None
    }

    /// Whether a macro has some of its arguments.
    pub(crate) const fn is_in_macro(&self) -> bool {
        self.native_executing_macro.is_some() || !self.native_parameters.is_empty()
    }

    /// `GetIndirectListSlot`: the slot of list words that the launch being made takes its grid from.
    #[must_use]
    pub const fn get_indirect_list_slot(&self) -> Option<u32> {
        self.indirect_list_slot
    }

    /// `ReplayConstant<u32>`: the launches that are made again later are there for one game, and are left out.
    #[must_use]
    pub const fn replay_constant_u32(&self, address: GPUVAddr) -> Option<u32> {
        let _ = address;
        None
    }
}

pub(crate) const EXEC_UPLOAD: usize = 0x6c;
pub(crate) const DATA_UPLOAD: usize = 0x6d;
const LOAD_MME_INSTRUCTION_PTR: usize = 0x45;
const LOAD_MME_INSTRUCTION: usize = 0x46;
const LOAD_MME_START_ADDRESS_PTR: usize = 0x47;
const LOAD_MME_START_ADDRESS: usize = 0x48;
pub(crate) const REPORT_SEMAPHORE_D: usize = 0x6c3;
/// The last word of a QMD in the list, `LOAD_INLINE_QMD_DATA(63)`.
const INLINE_QMD_END: usize = 0x107;
const INLINE_QMD: usize = 0xc8;
const SEND_PCAS_A: usize = 0xad;
const SEND_PCAS_B: usize = 0xae;
const SEND_SIGNALING_PCAS_B: usize = 0xaf;
const SEND_SIGNALING_PCAS2_B: usize = 0xb0;

/// Whether a method can start launches, or release what they do.
pub(crate) const fn is_launch(method: usize, argument: u32) -> bool {
    match method {
        INLINE_QMD_END => true,
        SEND_SIGNALING_PCAS_B => argument & 2 != 0,
        SEND_SIGNALING_PCAS2_B => argument & 15 > 1,
        _ => false,
    }
}

/// A QMD in a list.
pub(crate) struct InlineQmd {
    pub address: u64,
    pub qmd: Descriptor,
    /// Its last word starts it, or it waits for others.
    pub is_launched: bool,
}

/// The QMD that `method`, the last to come, completes.
pub(crate) fn inline_qmd(registers: &[u32], method: usize) -> Option<InlineQmd> {
    if method != INLINE_QMD_END {
        return None;
    }
    let qmd: Descriptor = std::array::from_fn(|word| registers[INLINE_QMD + word]);
    let address = (u64::from(registers[0xc6]) << 32 | u64::from(registers[0xc7])) << 8;
    let is_launched = registers[0xa7] & 1 << 24 != 0 || qmd[4] & 1 << 12 == 0;
    Some(InlineQmd { address, qmd, is_launched })
}

/// Where the QMD is that `SEND_SIGNALING_PCAS_B` is for.
pub(crate) fn signalled_qmd(registers: &[u32]) -> u64 {
    u64::from(registers[SEND_PCAS_A]) << 8
}

/// A method that only sets its register, for [`Context::named`].
pub(crate) const fn is_plain(method: usize) -> bool {
    !matches!(method, SEND_PCAS_B | SEND_SIGNALING_PCAS_B | SEND_SIGNALING_PCAS2_B)
}

impl Context<'_> {
    /// `KeplerCompute::CallMethod`.
    pub(crate) fn kepler_compute_call_method(
        &mut self,
        method: usize,
        argument: u32,
        is_last_call: bool,
        data_ram: &mut [u32],
    ) {
        if method >= METHODS {
            return log::error(format_args!("the compute engine has no register {method:#x}"));
        }
        if method >= MACRO_REGISTERS_START {
            return self.kepler_compute_process_macro(method, argument, is_last_call, data_ram);
        }
        if self.is_front() && !(LOAD_MME_INSTRUCTION_PTR..=LOAD_MME_START_ADDRESS).contains(&method)
        {
            return self.front_compute(method, argument, is_last_call);
        }
        let compute = &mut self.channel.engines.kepler_compute;
        compute.native_registers[method] = argument;
        match method {
            REPORT_SEMAPHORE_D => self.process_native_report_semaphore(argument),
            INLINE_QMD_END => self.process_inline_qmd(),
            LOAD_MME_INSTRUCTION_PTR => {
                compute.native_compute_uploaded = true;
                self.shared.macros[1].clear_code(argument);
            }
            // `native_macro`: until 0x45 was written that is the 3D class's.
            LOAD_MME_INSTRUCTION => {
                let which = usize::from(compute.native_compute_uploaded);
                self.shared.add_code(which, argument);
            }
            LOAD_MME_START_ADDRESS_PTR => {
                compute.native_compute_positions_bound = true;
                compute.native_bind_pointer = argument;
            }
            LOAD_MME_START_ADDRESS => {
                let which = usize::from(compute.native_compute_positions_bound);
                let index = compute.native_bind_pointer as usize;
                if self.shared.bind_macro(which, index, argument) {
                    self.channel.engines.kepler_compute.native_bind_pointer += 1;
                }
            }
            SEND_PCAS_B => {}
            SEND_SIGNALING_PCAS_B if argument & 2 == 0 => {}
            SEND_SIGNALING_PCAS2_B if argument & 15 <= 1 => {}
            SEND_SIGNALING_PCAS_B | SEND_SIGNALING_PCAS2_B => self.signal_native_qmd(argument),
            _ => {
                // The inline upload register block is shared with the older class.
                if let Some(register) = compute.regs.reg_array_mut().get_mut(method) {
                    *register = argument;
                }
                match method {
                    EXEC_UPLOAD => self.upload_process_exec(Class::Compute, argument & 1 != 0),
                    DATA_UPLOAD => {
                        self.upload_process_data(Class::Compute, argument, is_last_call);
                    }
                    _ => self.named(Class::Compute, method),
                }
            }
        }
    }

    /// `KeplerCompute::CallMultiMethod`.
    pub(crate) fn kepler_compute_call_multi_method(
        &mut self,
        method: usize,
        words: &[u32],
        methods_pending: usize,
        data_ram: &mut [u32],
    ) {
        let Some(&last) = words.last() else { return };
        if self.is_front() && self.front_compute_words(method, words, methods_pending) {
            return;
        }
        let compute = &mut self.channel.engines.kepler_compute;
        if method == DATA_UPLOAD && compute.upload_state.can_fast_linear_batch(&compute.regs.upload)
        {
            compute.native_registers[method] = last;
            compute.regs.data_upload = last;
            return self.upload_process_data_words(Class::Compute, words);
        }
        for (i, &word) in words.iter().enumerate() {
            let is_last_call = methods_pending - i <= 1;
            self.kepler_compute_call_method(method, word, is_last_call, data_ram);
        }
    }

    /// The macros in `ProcessNativeMethod`.
    fn kepler_compute_process_macro(
        &mut self,
        method: usize,
        argument: u32,
        is_last_call: bool,
        data_ram: &mut [u32],
    ) {
        let compute = &mut self.channel.engines.kepler_compute;
        if compute.native_executing_macro.is_none() {
            if method & 1 != 0 {
                return self.shared.unknown("a compute macro starts with its argument".into());
            }
            compute.native_executing_macro = Some(method);
        }
        compute.native_parameters.push(argument);
        if !is_last_call {
            return;
        }
        let Some(method) = compute.native_executing_macro.take() else { return };
        let mut parameters = std::mem::take(&mut compute.native_parameters);
        self.execute_macro(Class::Compute, method, &mut parameters, data_ram);
        parameters.clear();
        self.channel.engines.kepler_compute.native_parameters = parameters;
    }

    /// `ProcessNativeReportSemaphore`: the compute class's semaphore release. It has a release or a reduction in bit 3, whose
    /// operation is in bits 9 to 11, and a one-word (no timestamp) structure in bit 28. NVN2 releases queue syncs from compute
    /// this way.
    fn process_native_report_semaphore(&mut self, argument: u32) {
        let registers = &self.channel.engines.kepler_compute.native_registers;
        let address = u64::from(registers[0x6c0] & 0x1ff_ffff) << 32 | u64::from(registers[0x6c1]);
        let payload = registers[0x6c2];
        let operation = argument & 3;
        if operation != 0 && operation != 2 {
            return self
                .shared
                .unknown(format!("a compute report semaphore with the operation {operation}"));
        }
        if argument >> 3 & 1 != 0 {
            let reduction = argument >> 9 & 7;
            return self.release_reduced(address, payload, (reduction, false), false);
        }
        let is_one_word = argument >> 28 & 1 != 0;
        let flags = match is_one_word {
            true => QueryPropertiesFlags::IsAFence,
            false => QueryPropertiesFlags::HasTimeout,
        };
        self.query(Class::Compute, address, QueryType::Payload, flags, payload, 0);
    }

    /// A release that combines with the word in memory once the work before it is done. The addresses are looked up now, and
    /// not when the fence is reached. `is_noted`: those of a QMD are told to the channels that wait, and the report's are not.
    fn release_reduced(
        &mut self,
        address: GPUVAddr,
        payload: u32,
        (operation, is_signed): (u32, bool),
        is_noted: bool,
    ) {
        const WHO: &str = "a compute release";
        if !self.shared.renderer.is_rasterizer() {
            let reduction = Some((operation, is_signed));
            let space = self.channel.space;
            return self.shared.release(space, address, payload.into(), 1, reduction, WHO);
        }
        self.shared.counts.releases += 1;
        let Some(device) = self.gpu_memory().gpu_to_cpu_address(address) else {
            return self.shared.unmapped(address, WHO);
        };
        let word = GuestWord {
            memory: self.shared.memory.device_memory(),
            sparse_regions: self.shared.memory.sparse_regions.clone(),
            device_address: device,
            gpu_address: address,
        };
        // The larger of the two: at least the payload.
        if is_noted && (operation, is_signed) == (2, false) {
            self.promise(address, payload);
        }
        let semaphores = self.shared.semaphores.clone();
        let combine = move |current| reduce_semaphore(operation, is_signed, current, payload);
        self.shared.signal_fence(Box::new(move || match is_noted {
            true => semaphores.combine(&word, combine),
            false => semaphores.reduce(&word, combine),
        }));
    }

    /// The last word of a QMD that came in the list.
    fn process_inline_qmd(&mut self) {
        let registers = &self.channel.engines.kepler_compute.native_registers;
        let Some(InlineQmd { address, qmd, is_launched }) = inline_qmd(registers, INLINE_QMD_END)
        else {
            return;
        };
        if !self.gpu_memory().is_fully_mapped_range(address, 256) {
            return self.shared.unmapped(address, "a compute launch in the list");
        }
        let bytes: Vec<u8> = qmd.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.accelerate_inline_to_memory(Class::Compute, address, &bytes);
        if self.shared.renderer.is_rasterizer()
            && let Some(device) = self.gpu_memory().gpu_to_cpu_address(address)
        {
            // The slots the grid's list word placeholders name stay for its launches.
            let renderer = &mut self.shared.renderer;
            renderer.nx2_note_inline_qmd_grid(device, qmd[12], qmd[13], qmd[14]);
        }
        if is_launched {
            let register = |context: &mut Self, value: u32| {
                let registers = &mut context.channel.engines.kepler_compute.native_registers;
                std::mem::replace(&mut registers[SEND_PCAS_A], value)
            };
            let previous = register(self, (address >> 8) as u32);
            self.channel.engines.kepler_compute.native_registers[SEND_SIGNALING_PCAS2_B] = 3;
            self.signal_native_qmd(3);
            register(self, previous);
        }
    }

    /// `native_qmd.Signal` on the QMD that the registers name.
    fn signal_native_qmd(&mut self, argument: u32) {
        let qmd_address = signalled_qmd(&self.channel.engines.kepler_compute.native_registers);
        if !self.shared.renderer.is_rasterizer() {
            return self.render(Class::Compute, |renderer, state| {
                renderer.signal(state, qmd_address, argument);
            });
        }
        let mut native_qmd = std::mem::take(&mut self.shared.native_qmd);
        let error = native_qmd.signal(qmd_address, argument, self);
        self.shared.native_qmd = native_qmd;
        if let Some(error) = error {
            self.shared.unknown(format!("a compute launch: {error}"));
        }
    }

    /// `DispatchNativeCompute`: set up the compute registers from the native descriptor and submit the dispatch.
    /// Returns true if the dispatch was submitted.
    fn dispatch_native_compute(&mut self, qmd: &Descriptor) -> bool {
        // A grid of words that the card wrote into a list: one slot's three words, which it launches from, or placeholders of
        // several, whose words are read.
        let mut resolved = *qmd;
        let slot = grid_slot(qmd[12], qmd[13], qmd[14]);
        if slot.is_none() && qmd[12..15].iter().any(|&word| is_placeholder(word)) {
            for word in resolved[12..15].iter_mut().filter(|word| is_placeholder(**word)) {
                let mut words = [0; SLOT_WORDS as usize];
                self.shared.renderer.nx2_read_list_slots(&[placeholder_slot(*word)], &mut words);
                *word = words[placeholder_word(*word) as usize];
            }
            if resolved[12] == 0 || resolved[13] & 0xffff == 0 || resolved[14] & 0xffff == 0 {
                return true;
            }
        }
        self.channel.engines.kepler_compute.indirect_list_slot = slot;
        let is_done = self.dispatch_descriptor(&resolved);
        self.channel.engines.kepler_compute.indirect_list_slot = None;
        is_done
    }

    fn dispatch_descriptor(&mut self, qmd: &Descriptor) -> bool {
        let compute = &mut self.channel.engines.kepler_compute;
        compute.regs.code_loc.address_low = qmd[48];
        compute.regs.code_loc.address_high = qmd[49] & 0x1_ffff;
        let Some(launch) = LaunchParams::of(qmd) else {
            log::error(format_args!("Native compute constant address exceeds supported GPU width"));
            return false;
        };
        compute.launch_description = launch;
        if launch.block_dim_x() == 0 || launch.block_dim_y() == 0 || launch.block_dim_z() == 0 {
            return false;
        }
        self.render(Class::Compute, |renderer, state| {
            renderer.dispatch_compute(state, &Dispatch { qmd })
        })
    }
}

/// The functions that `ProcessNativeMethod` hands to `NativeQmdScheduler::Signal`.
impl Host for Context<'_> {
    fn read(&mut self, address: u64) -> Option<Descriptor> {
        const { assert!(cfg!(target_endian = "little"), "the console's order of bytes") };
        if !self.gpu_memory().is_fully_mapped_range(address, 256) {
            return None;
        }
        let mut words = [0u32; 64];
        self.gpu_memory().read_block_unsafe(address, bytemuck::cast_slice_mut(&mut words));
        Some(words)
    }

    fn dispatch(&mut self, qmd: &Descriptor) -> bool {
        self.shared.counts.dispatches += 1;
        self.dispatch_native_compute(qmd)
    }

    fn empty(&mut self) {
        self.shared.counts.empty += 1;
    }

    fn release(&mut self, address: u64, payload: u32, flags: u32) -> bool {
        let four_words = flags >> 30 == 0;
        let size = if four_words { 16 } else { 4 };
        if !self.gpu_memory().is_fully_mapped_range(address, size) {
            return false;
        }
        if flags & 1 << 26 != 0 {
            let reduction = (flags >> 20 & 7, flags >> 24 & 1 != 0);
            self.release_reduced(address, payload, reduction, true);
        } else if four_words {
            let flags = QueryPropertiesFlags::IsAFence | QueryPropertiesFlags::HasTimeout;
            self.query(Class::Compute, address, QueryType::Payload, flags, payload, 0);
        } else if flags & 1 << 19 != 0 {
            // NVN2 tracks QMD completion with a max release (bit 19) into a word other
            // releases also advance: a plain write would move it backwards and leave
            // GEQ acquires waiting forever.
            const MAX: (u32, bool) = (2, false);
            self.release_reduced(address, payload, MAX, true);
        } else {
            let flags = QueryPropertiesFlags::IsAFence;
            self.query(Class::Compute, address, QueryType::Payload, flags, payload, 0);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_qmd_says_what_a_launch_needs() {
        let mut qmd = [0; 64];
        (qmd[12], qmd[13], qmd[14]) = (4, 5, 6);
        (qmd[17], qmd[18], qmd[19], qmd[20]) = (0x400, 8 << 16 | 0x30, 2 << 16 | 3, 0x105);
        (qmd[34], qmd[35]) = (0x4000, 0x20 << 19 | 1);
        let launch = LaunchParams::of(&qmd).unwrap();
        assert_eq!((launch.grid_dim_x(), launch.grid_dim_y(), launch.grid_dim_z()), (4, 5, 6));
        assert_eq!((launch.block_dim_x(), launch.block_dim_y(), launch.block_dim_z()), (8, 3, 2));
        assert_eq!((launch.shared_alloc(), launch.const_buffer_enable_mask()), (0x400, 5));
        let buffer = launch.const_buffer_config[1];
        assert_eq!((buffer.address(), buffer.size()), (0x1_0000_4000, 0x200));
        qmd[33] = 0x100;
        assert_eq!(LaunchParams::of(&qmd), None);
    }
}
