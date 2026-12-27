//! `video_core/dirty_flags` (.h and.cpp) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

#![allow(
    missing_docs,
    non_upper_case_globals,
    clippy::manual_range_contains,
    reason = "the names and the shape are those of the C++ file"
)]

/// `Maxwell3D::Regs::NUM_REGS`.
pub const NUM_REGS: usize = 0xE00;
/// `Maxwell3D::DirtyState::Table` and `Tables`.
pub type Table = [u8; NUM_REGS];
pub type Tables = [Table; 2];
/// `Maxwell3D::DirtyState::Flags`: 256 dirty bits packed into four `u64` words (32 bytes).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flags(pub [u64; 4]);

impl Default for Flags {
    #[inline(always)]
    fn default() -> Self {
        Self::ZERO
    }
}

impl Flags {
    pub const ZERO: Self = Self([0; 4]);
    pub const ALL: Self = Self([u64::MAX; 4]);

    #[must_use]
    #[inline(always)]
    pub const fn from_words(words: [u64; 4]) -> Self {
        Self(words)
    }

    #[must_use]
    #[inline(always)]
    pub const fn words(&self) -> &[u64; 4] {
        &self.0
    }

    #[inline(always)]
    pub const fn words_mut(&mut self) -> &mut [u64; 4] {
        &mut self.0
    }

    #[must_use]
    #[inline(always)]
    pub const fn get(&self, index: usize) -> bool {
        debug_assert!(index < 256);
        ((self.0[(index >> 6) & 3] >> (index & 63)) & 1) != 0
    }

    #[inline(always)]
    pub const fn set(&mut self, index: usize) {
        debug_assert!(index < 256);
        self.0[(index >> 6) & 3] |= 1_u64 << (index & 63);
    }

    #[inline(always)]
    pub const fn clear(&mut self, index: usize) {
        debug_assert!(index < 256);
        self.0[(index >> 6) & 3] &= !(1_u64 << (index & 63));
    }

    #[inline(always)]
    pub const fn set_to(&mut self, index: usize, value: bool) {
        debug_assert!(index < 256);
        let word = &mut self.0[(index >> 6) & 3];
        let bit = 1_u64 << (index & 63);
        if value {
            *word |= bit;
        } else {
            *word &= !bit;
        }
    }

    #[inline(always)]
    pub const fn or_bit(&mut self, index: usize, value: bool) {
        debug_assert!(index < 256);
        self.0[(index >> 6) & 3] |= (value as u64) << (index & 63);
    }

    #[inline(always)]
    pub const fn take(&mut self, index: usize) -> bool {
        let old = self.get(index);
        self.clear(index);
        old
    }

    #[inline(always)]
    pub const fn exchange(&mut self, index: usize, new_value: bool) -> bool {
        let old = self.get(index);
        self.set_to(index, new_value);
        old
    }

    #[inline(always)]
    pub const fn fill(&mut self, value: bool) {
        self.0 = if value { [u64::MAX; 4] } else { [0; 4] };
    }

    #[inline(always)]
    pub const fn or_assign(&mut self, other: Self) {
        self.0[0] |= other.0[0];
        self.0[1] |= other.0[1];
        self.0[2] |= other.0[2];
        self.0[3] |= other.0[3];
    }

    #[inline(always)]
    pub const fn or_words(&mut self, words: [u64; 4]) {
        self.0[0] |= words[0];
        self.0[1] |= words[1];
        self.0[2] |= words[2];
        self.0[3] |= words[3];
    }

    #[inline(always)]
    pub const fn and_not_assign(&mut self, mask: Self) {
        self.0[0] &= !mask.0[0];
        self.0[1] &= !mask.0[1];
        self.0[2] &= !mask.0[2];
        self.0[3] &= !mask.0[3];
    }

    #[must_use]
    #[inline(always)]
    pub const fn and(self, other: Self) -> Self {
        Self([
            self.0[0] & other.0[0],
            self.0[1] & other.0[1],
            self.0[2] & other.0[2],
            self.0[3] & other.0[3],
        ])
    }

    #[must_use]
    #[inline(always)]
    pub const fn or(self, other: Self) -> Self {
        Self([
            self.0[0] | other.0[0],
            self.0[1] | other.0[1],
            self.0[2] | other.0[2],
            self.0[3] | other.0[3],
        ])
    }

    #[must_use]
    #[inline(always)]
    pub const fn and_not(self, other: Self) -> Self {
        Self([
            self.0[0] & !other.0[0],
            self.0[1] & !other.0[1],
            self.0[2] & !other.0[2],
            self.0[3] & !other.0[3],
        ])
    }

    #[must_use]
    #[inline(always)]
    pub const fn xor(self, other: Self) -> Self {
        Self([
            self.0[0] ^ other.0[0],
            self.0[1] ^ other.0[1],
            self.0[2] ^ other.0[2],
            self.0[3] ^ other.0[3],
        ])
    }

    #[must_use]
    #[inline(always)]
    pub const fn any_and(self, other: Self) -> bool {
        ((self.0[0] & other.0[0])
            | (self.0[1] & other.0[1])
            | (self.0[2] & other.0[2])
            | (self.0[3] & other.0[3]))
            != 0
    }
}

pub const NullEntry: u8 = 0;

pub const Descriptors: u8 = 1;

pub const RenderTargets: u8 = 2;
pub const RenderTargetControl: u8 = 3;
pub const ColorBuffer0: u8 = 4;
pub const ColorBuffer1: u8 = 5;
pub const ColorBuffer2: u8 = 6;
pub const ColorBuffer3: u8 = 7;
pub const ColorBuffer4: u8 = 8;
pub const ColorBuffer5: u8 = 9;
pub const ColorBuffer6: u8 = 10;
pub const ColorBuffer7: u8 = 11;
pub const ZetaBuffer: u8 = 12;
pub const RescaleViewports: u8 = 13;
pub const RescaleScissors: u8 = 14;

pub const VertexBuffers: u8 = 15;
pub const VertexBuffer0: u8 = 16;
pub const VertexBuffer31: u8 = VertexBuffer0 + 31;

pub const IndexBuffer: u8 = VertexBuffer31 + 1;

pub const Shaders: u8 = IndexBuffer + 1;

// Special entries
pub const DepthBiasGlobal: u8 = Shaders + 1;

pub const LastCommonEntry: u8 = DepthBiasGlobal + 1;

pub const fn get_dirty_flags_for_method(method: u32) -> (u8, u8) {
    const OFF_VERTEX_STREAMS: u32 = 0x2C0;
    const OFF_VERTEX_STREAM_LIMITS: u32 = 0x2F8;
    const OFF_INDEX_BUFFER: u32 = 0x460;
    const OFF_TEX_HEADER: u32 = 0x800;
    const OFF_TEX_SAMPLER: u32 = 0xA00;
    const OFF_RT: u32 = 0xE00;
    const OFF_SURFACE_CLIP: u32 = 0xE38;
    const OFF_RT_CONTROL: u32 = 0xE40;
    const OFF_ZETA_ENABLE: u32 = 0xE4C;
    const OFF_ZETA_SIZE_WIDTH: u32 = 0xE50;
    const OFF_ZETA_SIZE_HEIGHT: u32 = 0xE54;
    const OFF_ZETA: u32 = 0xE60;
    const OFF_PIPELINES: u32 = 0x1D00;

    if method >= OFF_VERTEX_STREAMS && method < OFF_VERTEX_STREAMS + 96 {
        let buffer_idx = (method - OFF_VERTEX_STREAMS) / 3;
        return (VertexBuffer0 + buffer_idx as u8, VertexBuffers);
    }

    if method >= OFF_VERTEX_STREAM_LIMITS && method < OFF_VERTEX_STREAM_LIMITS + 32 {
        let buffer_idx = method - OFF_VERTEX_STREAM_LIMITS;
        return (VertexBuffer0 + buffer_idx as u8, VertexBuffers);
    }

    if method >= OFF_INDEX_BUFFER && method < OFF_INDEX_BUFFER + 3 {
        return (IndexBuffer, NullEntry);
    }

    if method >= OFF_TEX_HEADER && method < OFF_TEX_HEADER + 256 {
        return (Descriptors, NullEntry);
    }

    if method >= OFF_TEX_SAMPLER && method < OFF_TEX_SAMPLER + 256 {
        return (Descriptors, NullEntry);
    }

    if method >= OFF_RT && method < OFF_RT + 64 {
        let rt_idx = (method - OFF_RT) / 8;
        return (ColorBuffer0 + rt_idx as u8, RenderTargets);
    }

    if method >= OFF_SURFACE_CLIP && method < OFF_SURFACE_CLIP + 4 {
        return (RenderTargets, NullEntry);
    }

    if method == OFF_RT_CONTROL {
        return (RenderTargets, RenderTargetControl);
    }

    if method == OFF_ZETA_ENABLE || method == OFF_ZETA_SIZE_WIDTH || method == OFF_ZETA_SIZE_HEIGHT
    {
        return (ZetaBuffer, RenderTargets);
    }

    if method >= OFF_ZETA && method < OFF_ZETA + 8 {
        return (ZetaBuffer, RenderTargets);
    }

    if method >= OFF_PIPELINES && method < OFF_PIPELINES + 1024 {
        return (Shaders, NullEntry);
    }

    (NullEntry, NullEntry)
}

pub fn fill_block(table: &mut Table, begin: usize, num: usize, dirty_index: u8) {
    table[begin..begin + num].fill(dirty_index);
}

/// `FillBlock` over both tables.
pub fn fill_block_tables(tables: &mut Tables, begin: usize, num: usize, index_a: u8, index_b: u8) {
    fill_block(&mut tables[0], begin, num, index_a);
    fill_block(&mut tables[1], begin, num, index_b);
}

/// The registers of `maxwell_3d.h` that are used here, in words (`OFF`), and their sizes (`NUM`).
pub mod off {
    pub const RT: usize = 0x0800 / 4;
    pub const NUM_RT: usize = 0x40 / 4;
    pub const ZETA: usize = 0x0FE0 / 4;
    pub const NUM_ZETA: usize = 5;
    pub const SURFACE_CLIP: usize = 0x0FF4 / 4;
    pub const NUM_SURFACE_CLIP: usize = 2;
    pub const MESH_CONTROL: usize = 0x114C / 4;
    pub const RT_CONTROL: usize = 0x121C / 4;
    pub const ZETA_SIZE_WIDTH: usize = 0x1228 / 4;
    pub const ZETA_SIZE_HEIGHT: usize = 0x122C / 4;
    pub const ZETA_ENABLE: usize = 0x1538 / 4;
    pub const TEX_SAMPLER: usize = 0x155C / 4;
    pub const NUM_TEX_SAMPLER: usize = 3;
    pub const TEX_HEADER: usize = 0x1574 / 4;
    pub const NUM_TEX_HEADER: usize = 3;
    pub const RT_LAYER: usize = 0x15CC / 4;
    pub const INDEX_BUFFER: usize = 0x17C8 / 4;
    pub const NUM_INDEX_BUFFER: usize = 7;
    pub const VERTEX_STREAMS: usize = 0x1C00 / 4;
    pub const NUM_VERTEX_STREAM: usize = 4;
    pub const VERTEX_STREAM_LIMITS: usize = 0x1F00 / 4;
    pub const NUM_VERTEX_STREAM_LIMIT: usize = 2;
    pub const PIPELINES: usize = 0x2000 / 4;
    pub const NUM_PIPELINE: usize = 0x40 / 4;
}

const NUM_VERTEX_ARRAYS: usize = 32;
const NUM_RENDER_TARGETS: usize = 8;
const MAX_SHADER_PROGRAM: usize = 6;

fn setup_dirty_vertex_buffers(tables: &mut Tables) {
    const NUM_ARRAY: usize = 3;
    for i in 0..NUM_VERTEX_ARRAYS {
        let array_offset = off::VERTEX_STREAMS + i * off::NUM_VERTEX_STREAM;
        let limit_offset = off::VERTEX_STREAM_LIMITS + i * off::NUM_VERTEX_STREAM_LIMIT;
        let buffer = VertexBuffer0 + i as u8;

        fill_block_tables(tables, array_offset, NUM_ARRAY, buffer, VertexBuffers);
        fill_block_tables(tables, 0x600 / 4 + i * 2, 2, buffer, VertexBuffers);
        // The size of all limits, as C++ has it: the later ones are filled again after it.
        const NUM_LIMITS: usize = NUM_VERTEX_ARRAYS * off::NUM_VERTEX_STREAM_LIMIT;
        fill_block_tables(tables, limit_offset, NUM_LIMITS, buffer, VertexBuffers);
    }
}

fn setup_index_buffer(tables: &mut Tables) {
    fill_block(&mut tables[0], off::INDEX_BUFFER, off::NUM_INDEX_BUFFER, IndexBuffer);
}

fn setup_dirty_descriptors(tables: &mut Tables) {
    fill_block(&mut tables[0], off::TEX_HEADER, off::NUM_TEX_HEADER, Descriptors);
    fill_block(&mut tables[0], off::TEX_SAMPLER, off::NUM_TEX_SAMPLER, Descriptors);
}

fn setup_dirty_render_targets(tables: &mut Tables) {
    const NUM: usize = off::NUM_RT * NUM_RENDER_TARGETS;
    for rt in 0..NUM_RENDER_TARGETS {
        let color_buffer = ColorBuffer0 + rt as u8;
        fill_block(&mut tables[0], off::RT + rt * off::NUM_RT, off::NUM_RT, color_buffer);
    }
    fill_block(&mut tables[1], off::RT, NUM, RenderTargets);
    fill_block(&mut tables[0], off::SURFACE_CLIP, off::NUM_SURFACE_CLIP, RenderTargets);

    tables[0][off::RT_CONTROL] = RenderTargets;
    tables[1][off::RT_CONTROL] = RenderTargetControl;
    tables[0][off::RT_LAYER] = RenderTargets;
    tables[1][off::RT_LAYER] = RenderTargetControl;

    const ZETA_FLAGS: [u8; 2] = [ZetaBuffer, RenderTargets];
    for (table, flag) in tables.iter_mut().zip(ZETA_FLAGS) {
        table[off::ZETA_ENABLE] = flag;
        table[off::ZETA_SIZE_WIDTH] = flag;
        table[off::ZETA_SIZE_HEIGHT] = flag;
        fill_block(table, off::ZETA, off::NUM_ZETA, flag);
    }
}

fn setup_dirty_shaders(tables: &mut Tables) {
    const RESERVED_A_WORD: usize = 2;
    const REGISTER_COUNT_WORD: usize = 3;
    const BINDING_GROUP_WORD: usize = 4;
    const RESERVED_WORD: usize = 5;
    for i in 0..MAX_SHADER_PROGRAM {
        let base = off::PIPELINES + i * off::NUM_PIPELINE;
        fill_block(&mut tables[0], base, off::NUM_PIPELINE, Shaders);
        tables[0][base + RESERVED_A_WORD] = NullEntry;
        tables[0][base + REGISTER_COUNT_WORD] = NullEntry;
        tables[0][base + BINDING_GROUP_WORD] = NullEntry;
        tables[0][base + RESERVED_WORD + 2] = NullEntry;
        tables[0][base + RESERVED_WORD + 3] = NullEntry;
    }
    // Task and mesh programs are translated with the mesh registers.
    fill_block(&mut tables[1], off::MESH_CONTROL, 4, Shaders);
}

pub fn setup_dirty_flags(tables: &mut Tables) {
    setup_dirty_vertex_buffers(tables);
    setup_index_buffer(tables);
    setup_dirty_descriptors(tables);
    setup_dirty_render_targets(tables);
    setup_dirty_shaders(tables);
}
