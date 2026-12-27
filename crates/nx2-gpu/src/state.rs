//! An engine's state as a renderer sees it.

use nx2_types::{GpuVa, PAddr};

use crate::classes::{Class, METHODS};
use crate::engines::Engines;
use crate::engines::fermi_2d::Fermi2D;
use crate::engines::kepler_compute::{KeplerCompute, NUM_CONST_BUFFERS};
use crate::engines::maxwell_3d::{MAX_CONST_BUFFERS, MAX_SHADER_STAGE, Maxwell3D, ShaderStageInfo};
use crate::engines::maxwell_dma::MaxwellDMA;
use crate::memory_manager::{CachedWrites, Caching, MemoryManager};
use crate::native_qmd::Descriptor;
use crate::renderer::{ChannelEngines, Dirty, EngineState, Mappings, ShaderStage};
use crate::space::{Memory, Space};

/// Groups of stages that share their constant buffers.
pub(crate) const GROUPS: usize = MAX_SHADER_STAGE;
/// Constant buffers of a group.
pub(crate) const SLOTS: usize = MAX_CONST_BUFFERS;
/// Constant buffers by group and slot.
pub(crate) type Constants = [ShaderStageInfo; GROUPS];

/// Where an engine's constant buffers are.
#[derive(Clone, Copy)]
pub(crate) enum Bound<'a> {
    Threed(&'a Constants),
    Compute(&'a Descriptor),
    None,
}

/// Eight root tables of 64 words.
pub(crate) type RootTables = [[u32; 64]; 8];

/// What the state is of.
pub(crate) enum Source<'a> {
    /// A class of a channel.
    Engines(&'a mut Engines, Class),
    /// A copy on the renderer's side, for a renderer that is not written after the reference's.
    Mirror {
        registers: &'a [u32],
        dirty: &'a mut Dirty,
        bound: Bound<'a>,
        root_tables: Option<&'a RootTables>,
    },
}

/// A channel's address space, as a renderer sees it.
pub(crate) struct GpuMemory<'a> {
    /// The number of the address space.
    pub number: u32,
    pub space: Option<&'a Space>,
    pub memory: &'a Memory,
    /// Writes that the renderer's caches were not told of.
    pub caching: Option<&'a mut Caching>,
}

pub(crate) struct State<'a> {
    pub source: Source<'a>,
    pub gpu_memory: GpuMemory<'a>,
    /// Only the 3D class has groups of registers. For the others all counts as changed until it is taken.
    others: Dirty,
}

impl<'a> State<'a> {
    pub const fn new(source: Source<'a>, gpu_memory: GpuMemory<'a>) -> Self {
        Self { source, gpu_memory, others: Dirty::ALL }
    }

    pub fn bound(&self) -> Bound<'_> {
        match &self.source {
            Source::Engines(engines, Class::Threed) => {
                Bound::Threed(&engines.maxwell_3d.state.shader_stages)
            }
            Source::Engines(..) => Bound::None,
            Source::Mirror { bound, .. } => *bound,
        }
    }

    pub fn root_tables(&self) -> Option<&RootTables> {
        match &self.source {
            Source::Engines(engines, Class::Threed) => {
                let tables = &engines.maxwell_3d.root_tables;
                tables.loaded.then_some(&tables.tables)
            }
            Source::Engines(..) => None,
            Source::Mirror { root_tables, .. } => *root_tables,
        }
    }
}

/// The pipeline slot whose registers have a stage's program. Task and mesh programs lie in others' slots, as the upstream reference
/// has it: the task program in the vertex slot, and the mesh program in the tessellation slot, or in the vertex slot
/// when there is no task program.
fn pipeline(registers: &[u32], stage: ShaderStage) -> usize {
    match stage {
        ShaderStage::Vertex | ShaderStage::Task => 1,
        ShaderStage::TessellationControl => 2,
        ShaderStage::Mesh if registers[0x800 + 3 * 16] & 1 == 0 => 1,
        ShaderStage::TessellationEvaluation | ShaderStage::Mesh => 3,
        ShaderStage::Geometry => 4,
        ShaderStage::Fragment | ShaderStage::Compute => 5,
    }
}

impl EngineState for GpuMemory<'_> {
    fn registers(&self) -> &[u32] {
        &[]
    }
    fn dirty(&self) -> Dirty {
        Dirty::default()
    }
    fn take_dirty(&mut self) -> Dirty {
        Dirty::default()
    }
    fn constant_buffer(&self, _: ShaderStage, _: u32) -> Option<(GpuVa, u32)> {
        None
    }
    fn translate(&self, at: GpuVa) -> Option<(PAddr, u64)> {
        let (place, left, _) = self.memory.find(self.space?, at)?;
        Some((place?, left))
    }
    fn gap(&self, at: GpuVa) -> u64 {
        self.space.map_or(u64::MAX - at.0, |space| self.memory.gap(space, at))
    }
    fn page_kind(&self, at: GpuVa) -> u8 {
        self.space.and_then(|space| space.find(at)).map_or(0, |found| found.kind)
    }
    fn mappings(&self) -> Mappings {
        let changes = self.space.map_or(0, |space| self.memory.changes(space));
        Mappings { space: self.number, changes }
    }
    fn memory_manager(&self) -> Option<MemoryManager<'_>> {
        Some(MemoryManager { space: self.space, memory: self.memory })
    }
    fn flush_caching(&mut self, writes: &mut CachedWrites) {
        let memory = MemoryManager { space: self.space, memory: self.memory };
        if let Some(caching) = self.caching.as_deref_mut() {
            caching.flush(memory, writes);
        }
    }
}

impl EngineState for State<'_> {
    fn registers(&self) -> &[u32] {
        match &self.source {
            Source::Engines(engines, class) => engines.registers(*class),
            Source::Mirror { registers, .. } => registers,
        }
    }
    fn dirty(&self) -> Dirty {
        match &self.source {
            Source::Engines(engines, Class::Threed) => engines.maxwell_3d.groups,
            Source::Engines(..) => self.others,
            Source::Mirror { dirty, .. } => **dirty,
        }
    }
    fn take_dirty(&mut self) -> Dirty {
        std::mem::take(match &mut self.source {
            Source::Engines(engines, Class::Threed) => &mut engines.maxwell_3d.groups,
            Source::Engines(..) => &mut self.others,
            Source::Mirror { dirty, .. } => dirty,
        })
    }
    fn constant_buffer(&self, stage: ShaderStage, slot: u32) -> Option<(GpuVa, u32)> {
        let slot = slot as usize;
        match self.bound() {
            Bound::Threed(constants) if stage != ShaderStage::Compute => {
                // SET_PIPELINE_BINDING of the slot.
                let registers = self.registers();
                let slot_of = 0x804 + pipeline(registers, stage) * 16;
                let group = constants.get((registers[slot_of] & 7) as usize)?;
                let buffer = group.const_buffers.get(slot).filter(|buffer| buffer.enabled)?;
                Some((GpuVa(buffer.address), buffer.size))
            }
            // CONSTANT_BUFFER_VALID and the words behind it, of version 3.0.
            Bound::Compute(qmd) if slot < NUM_CONST_BUFFERS && qmd[20] >> slot & 1 == 1 => {
                let (low, high) = (qmd[32 + slot * 2], qmd[33 + slot * 2]);
                let address = u64::from(high & 0x1_ffff) << 32 | u64::from(low);
                Some((GpuVa(address), (high >> 19) << 4))
            }
            _ => {
                let Source::Engines(engines, Class::Compute) = &self.source else { return None };
                let launch = &engines.kepler_compute.launch_description;
                let buffer = launch.const_buffer_config.get(slot)?;
                let is_enabled = launch.const_buffer_enable_mask() >> slot & 1 == 1;
                is_enabled.then(|| (GpuVa(buffer.address()), buffer.size()))
            }
        }
    }
    fn translate(&self, at: GpuVa) -> Option<(PAddr, u64)> {
        self.gpu_memory.translate(at)
    }
    fn gap(&self, at: GpuVa) -> u64 {
        self.gpu_memory.gap(at)
    }
    fn page_kind(&self, at: GpuVa) -> u8 {
        self.gpu_memory.page_kind(at)
    }
    fn root_table(&self, table: usize) -> Option<&[u32; 64]> {
        self.root_tables()?.get(table)
    }
    fn mappings(&self) -> Mappings {
        self.gpu_memory.mappings()
    }
    fn channel(&mut self) -> Option<ChannelEngines<'_>> {
        let Source::Engines(engines, _) = &mut self.source else { return None };
        Some(ChannelEngines {
            maxwell_3d: &mut engines.maxwell_3d,
            kepler_compute: &mut engines.kepler_compute,
            gpu_memory: &mut self.gpu_memory,
        })
    }
    fn maxwell_3d(&self) -> Option<&Maxwell3D> {
        let Source::Engines(engines, _) = &self.source else { return None };
        Some(&engines.maxwell_3d)
    }
    fn kepler_compute(&self) -> Option<&KeplerCompute> {
        let Source::Engines(engines, _) = &self.source else { return None };
        Some(&engines.kepler_compute)
    }
    fn fermi_2d(&self) -> Option<&Fermi2D> {
        let Source::Engines(engines, _) = &self.source else { return None };
        Some(&engines.fermi_2d)
    }
    fn maxwell_dma(&self) -> Option<&MaxwellDMA> {
        let Source::Engines(engines, _) = &self.source else { return None };
        Some(&engines.maxwell_dma)
    }
    fn memory_manager(&self) -> Option<MemoryManager<'_>> {
        self.gpu_memory.memory_manager()
    }
    fn flush_caching(&mut self, writes: &mut CachedWrites) {
        self.gpu_memory.flush_caching(writes);
    }
}

/// Which group a register of the 3D class belongs to, by its name in the class's header. A register that is not known
/// to matter for a group counts for all of them, so that a renderer looks too often and never too rarely.
pub(crate) fn groups() -> Vec<Dirty> {
    /// Orders, and values that calls carry themselves.
    const NONE: &[&str] = &[
        "LOAD_",
        "MME_",
        "SET_MME",
        "CALL_MME",
        "REPORT_SEMAPHORE",
        "SET_REPORT_SEMAPHORE",
        "SET_I2M",
        "LINE_LENGTH_IN",
        "LINE_COUNT",
        "OFFSET_OUT",
        "PITCH_OUT",
        "SET_DST_",
        "LAUNCH_DMA",
        "INVALIDATE_",
        "WAIT_FOR_IDLE",
        "DRAW_",
        "BEGIN",
        "END",
        "NO_OPERATION",
        "PM_TRIGGER",
        "SET_DRAW_CONTROL",
        "SET_VERTEX_ARRAY_START",
        "SET_INDEX_BUFFER_F",
        "SET_GLOBAL_BASE_",
        "CLEAR_",
        "SET_COLOR_CLEAR_VALUE",
        "SET_Z_CLEAR_VALUE",
        "SET_STENCIL_CLEAR_VALUE",
        "SET_CLEAR_",
        "SET_CONSTANT_BUFFER_SELECTOR",
        "INCREMENT_SYNC_POINT",
        "SET_RENDER_ENABLE",
        "NOTIFY",
        "SET_NOTIFY",
        "PEER_SEMAPHORE",
        "PIPE_NOP",
        "FE_ATOMIC",
        "SET_FALCON",
        "SET_ROOT_TABLE_SELECTOR",
        "PIXEL_SHADER_BARRIER",
        "FLUSH_",
    ];
    const RULES: &[(Dirty, &[&str])] = &[
        (Dirty::BLEND, &["BLEND", "CT_WRITE", "LOGIC_OP"]),
        (
            Dirty::TARGETS,
            &["SET_COLOR_TARGET", "SET_ZT_", "SET_CT_SELECT", "SET_CT_MRT", "SET_SURFACE_CLIP"],
        ),
        (Dirty::VIEWPORTS, &["VIEWPORT", "SCISSOR", "WINDOW"]),
        (
            Dirty::DEPTH_STENCIL,
            &[
                "STENCIL",
                "DEPTH_TEST",
                "DEPTH_WRITE",
                "DEPTH_FUNC",
                "DEPTH_BOUNDS",
                "ALPHA_TEST",
                "ALPHA_FUNC",
            ],
        ),
        (
            Dirty::VERTEX_INPUT,
            &["VERTEX_STREAM", "VERTEX_ATTRIBUTE", "INDEX_BUFFER", "DA_PRIMITIVE"],
        ),
        (
            Dirty::MULTISAMPLE,
            &["ANTI_ALIAS", "SAMPLE_MASK", "SAMPLE_POSITIONS", "ALPHA_TO_COVERAGE"],
        ),
        (Dirty::DESCRIPTORS, &["TEX_HEADER_POOL", "TEX_SAMPLER_POOL", "SAMPLER_BINDING"]),
        (
            Dirty::RASTERIZER,
            &[
                "CULL",
                "POLYGON_MODE",
                "POLY_OFFSET",
                "DEPTH_BIAS",
                "LINE_WIDTH",
                "POINT_SIZE",
                "PROVOKING",
            ],
        ),
        (Dirty::SHADERS, &["SET_PIPELINE_SHADER", "SET_PIPELINE_PROGRAM", "SET_MESH"]),
        (Dirty::CONSTANTS, &["BIND_GROUP", "ROOT_TABLE"]),
    ];
    let names = Class::Threed.names();
    let group = |method: u16| match names.get(method) {
        // The binding says which program and which constants.
        Some("SET_PIPELINE_BINDING") => Dirty::SHADERS | Dirty::CONSTANTS,
        Some(name) if NONE.iter().any(|start| name.starts_with(start)) => Dirty(0),
        Some(name) => {
            let rule = RULES.iter().find(|(_, parts)| parts.iter().any(|part| name.contains(part)));
            rule.map_or(Dirty::ALL, |(group, _)| *group)
        }
        None => Dirty::ALL,
    };
    (0..METHODS as u16).map(group).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_are_in_the_groups_of_their_names() {
        let groups = groups();
        for (method, group) in [
            (0x200, Dirty::TARGETS),
            (0x280, Dirty::VIEWPORTS),
            (0x4d8, Dirty::BLEND),
            (0x700, Dirty::VERTEX_INPUT),
            (0x5f2, Dirty::VERTEX_INPUT),
            (0x800, Dirty::SHADERS),
            (0x804, Dirty::SHADERS | Dirty::CONSTANTS),
            (0x904, Dirty::CONSTANTS),
            (0x646, Dirty::RASTERIZER),
            // What a draw, a clear or a macro takes, and orders.
            (0x35e, Dirty(0)),
            (0x586, Dirty(0)),
            (0x360, Dirty(0)),
            (0x674, Dirty(0)),
            (0x156, Dirty(0)),
            // Without a name it can be anything.
            (0x3e0, Dirty::ALL),
        ] {
            assert_eq!(
                groups[method],
                group,
                "{method:#x} {:?}",
                Class::Threed.names().get(method as u16)
            );
        }
    }
}
