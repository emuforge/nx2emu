//! `Maxwell3D::Regs` of `video_core/engines/maxwell_3d.h` (upstream reference): the registers of the 3D class with their names there.
//!
//! A C++ `BitField` is a function here, on the word that has it (`raw`, or the name of the union's own word). C++ enums are
//! words with constants, as a register can hold any value. A type inside of another lies in a module with that type's name.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
#![allow(
    missing_docs,
    non_upper_case_globals,
    non_camel_case_types,
    unused_imports,
    clippy::all,
    reason = "the names and the shape are those of the C++ header"
)]

use bytemuck::{Pod, Zeroable};

use crate::engines::engine_upload::Registers;
use crate::formats::{DepthFormat, MsaaMode, RenderTargetFormat};
use crate::memory_manager::GPUVAddr;

pub const NUM_REGS: usize = 0xE00;
pub const NUM_RENDER_TARGETS: usize = 8;
pub const NUM_VIEWPORTS: usize = 16;
pub const NUM_CB_DATA: usize = 16;
pub const NUM_VERTEX_ARRAYS: usize = 32;
pub const NUM_VERTEX_ATTRIBUTES: usize = 32;
pub const NUM_VARYINGS: usize = 31;
pub const NUM_IMAGES: usize = 8;
pub const NUM_CLIP_DISTANCES: usize = 8;
pub const NUM_TRANSFORM_FEEDBACK_BUFFERS: usize = 4;
pub const MAX_SHADER_PROGRAM: usize = 6;
pub const MAX_SHADER_STAGE: usize = 5;
/// Maximum number of const buffers per shader stage.
pub const MAX_CONST_BUFFERS: usize = 18;
pub const MAX_CONST_BUFFER_SIZE: usize = 0x10000;

/// SET_MESH_CONTROL, SET_MESH_SHADER_A and _B, SET_MESH_INIT_SHADER of clc597.h. While mesh control is on, the vertex slot
/// holds the task program (or the mesh program when there is no task), the tessellation slot the mesh program and the
/// geometry slot a pass-through header naming the per-primitive outputs.
pub const MESH_CONTROL: usize = 0x114c / 4;
pub const MESH_SHADER_A: usize = 0x1150 / 4;
pub const MESH_SHADER_B: usize = 0x1154 / 4;
pub const MESH_INIT_SHADER: usize = 0x1158 / 4;

/// An `s64` over two registers, which only have the alignment of a word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct S64 {
    pub low: u32,
    pub high: u32,
}
impl S64 {
    pub const fn value(self) -> i64 {
        ((self.high as u64) << 32 | self.low as u64) as i64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ID {
    pub raw: u32,
}
impl ID {
    pub const fn cls(&self) -> u32 {
        self.raw & 0xffff
    }
    pub const fn engine(&self) -> u32 {
        (self.raw >> 16) & 0x1f
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct LoadMME {
    pub instruction_ptr: u32,
    pub instruction: u32,
    pub start_address_ptr: u32,
    pub start_address: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Notify {
    pub address_high: u32,
    pub address_low: u32,
    pub r#type: u32,
}
impl Notify {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct PeerSemaphore {
    pub address_high: u32,
    pub address_low: u32,
}
impl PeerSemaphore {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct GlobalRender {
    pub offset_high: u32,
    pub offset_low: u32,
    pub mode: global_render::Mode,
}
impl GlobalRender {
    pub const fn address(&self) -> GPUVAddr {
        (self.offset_high as u64) << 32 | self.offset_low as u64
    }
}
pub mod global_render {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Mode(pub u32);
    impl Mode {
        pub const False: Self = Self(0);
        pub const True: Self = Self(1);
        pub const Conditional: Self = Self(2);
        pub const IfEqual: Self = Self(3);
        pub const IfNotEqual: Self = Self(4);
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct ReductionOp(pub u32);
impl ReductionOp {
    pub const RedAdd: Self = Self(0);
    pub const RedMin: Self = Self(1);
    pub const RedMax: Self = Self(2);
    pub const RedInc: Self = Self(3);
    pub const RedDec: Self = Self(4);
    pub const RedAnd: Self = Self(5);
    pub const RedOr: Self = Self(6);
    pub const RedXor: Self = Self(7);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct LaunchDMA {
    pub raw: u32,
}
impl LaunchDMA {
    pub const fn memory_layout(&self) -> launch_dma::Layout {
        launch_dma::Layout(self.raw & 0x1)
    }
    pub const fn completion_type(&self) -> launch_dma::CompletionType {
        launch_dma::CompletionType(self.raw >> 4 & 0x3)
    }
    pub const fn interrupt_type(&self) -> u32 {
        (self.raw >> 8) & 0x3
    }
    pub const fn sem_size(&self) -> u32 {
        (self.raw >> 12) & 0x1
    }
    pub const fn reduction_enable(&self) -> u32 {
        (self.raw >> 1) & 0x1
    }
    pub const fn reduction_op(&self) -> ReductionOp {
        ReductionOp(self.raw >> 13 & 0x7)
    }
    pub const fn reduction_format(&self) -> u32 {
        (self.raw >> 2) & 0x3
    }
    pub const fn sysmembar_disable(&self) -> u32 {
        (self.raw >> 6) & 0x1
    }
}
pub mod launch_dma {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Layout(pub u32);
    impl Layout {
        pub const Blocklinear: Self = Self(0);
        pub const Pitch: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct CompletionType(pub u32);
    impl CompletionType {
        pub const FlushDisable: Self = Self(0);
        pub const FlushOnly: Self = Self(1);
        pub const Release: Self = Self(2);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct I2M {
    pub address_high: u32,
    pub address_low: u32,
    pub payload: u32,
    _pad0: [u32; 0x2],
    pub nop0: u32,
    pub nop1: u32,
    pub nop2: u32,
    pub nop3: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct OpportunisticEarlyZ {
    pub raw: u32,
}
impl OpportunisticEarlyZ {
    pub const fn threshold(&self) -> u32 {
        self.raw & 0x1f
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct GeometryShaderDmFifo {
    pub raw: u32,
}
impl GeometryShaderDmFifo {
    pub const fn raster_on(&self) -> u32 {
        self.raw & 0x1fff
    }
    pub const fn raster_off(&self) -> u32 {
        (self.raw >> 16) & 0x1fff
    }
    pub const fn spill_enabled(&self) -> u32 {
        (self.raw >> 31) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct L2CacheControl {
    pub raw: u32,
}
impl L2CacheControl {
    pub const fn policy(&self) -> l2_cache_control::EvictPolicy {
        l2_cache_control::EvictPolicy(self.raw >> 4 & 0x3)
    }
}
pub mod l2_cache_control {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct EvictPolicy(pub u32);
    impl EvictPolicy {
        pub const First: Self = Self(0);
        pub const Normal: Self = Self(1);
        pub const Last: Self = Self(2);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct InvalidateShaderCache {
    pub raw: u32,
}
impl InvalidateShaderCache {
    pub const fn instruction(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn data(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
    pub const fn constant(&self) -> u32 {
        (self.raw >> 12) & 0x1
    }
    pub const fn locks(&self) -> u32 {
        (self.raw >> 1) & 0x1
    }
    pub const fn flush_data(&self) -> u32 {
        (self.raw >> 2) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SyncInfo {
    pub raw: u32,
}
impl SyncInfo {
    pub const fn sync_point(&self) -> u32 {
        self.raw & 0xffff
    }
    pub const fn clean_l2(&self) -> u32 {
        (self.raw >> 16) & 0x1
    }
    pub const fn condition(&self) -> sync_info::Condition {
        sync_info::Condition(self.raw >> 20 & 0x1)
    }
}
pub mod sync_info {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Condition(pub u32);
    impl Condition {
        pub const StreamOutWritesDone: Self = Self(0);
        pub const RopWritesDone: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SurfaceClipBlockId {
    pub raw: u32,
}
impl SurfaceClipBlockId {
    pub const fn block_width(&self) -> u32 {
        self.raw & 0xf
    }
    pub const fn block_height(&self) -> u32 {
        (self.raw >> 4) & 0xf
    }
    pub const fn block_depth(&self) -> u32 {
        (self.raw >> 8) & 0xf
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct DecompressSurface {
    pub raw: u32,
}
impl DecompressSurface {
    pub const fn mrt_select(&self) -> u32 {
        self.raw & 0x7
    }
    pub const fn rt_array_index(&self) -> u32 {
        (self.raw >> 4) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZCullRopBypass {
    pub raw: u32,
}
impl ZCullRopBypass {
    pub const fn enable(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn no_stall(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
    pub const fn cull_everything(&self) -> u32 {
        (self.raw >> 8) & 0x1
    }
    pub const fn threshold(&self) -> u32 {
        (self.raw >> 12) & 0xf
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZCullSubregion {
    pub raw: u32,
}
impl ZCullSubregion {
    pub const fn enable(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn normalized_aliquots(&self) -> u32 {
        (self.raw >> 4) & 0xffffff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct RasterBoundingBox {
    pub raw: u32,
}
impl RasterBoundingBox {
    pub const fn mode(&self) -> raster_bounding_box::Mode {
        raster_bounding_box::Mode(self.raw & 0x1)
    }
    pub const fn pad(&self) -> u32 {
        (self.raw >> 4) & 0xff
    }
}
pub mod raster_bounding_box {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Mode(pub u32);
    impl Mode {
        pub const BoundingBox: Self = Self(0);
        pub const FullViewport: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct IteratedBlendOptimization {
    pub raw: u32,
}
impl IteratedBlendOptimization {
    pub const fn noop(&self) -> iterated_blend_optimization::Noop {
        iterated_blend_optimization::Noop(self.raw & 0x1)
    }
}
pub mod iterated_blend_optimization {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Noop(pub u32);
    impl Noop {
        pub const Never: Self = Self(0);
        pub const SourceRGBA0000: Self = Self(1);
        pub const SourceAlpha: Self = Self(2);
        pub const SourceRGBA0001: Self = Self(3);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZCullSubregionAllocation {
    pub raw: u32,
}
impl ZCullSubregionAllocation {
    pub const fn id(&self) -> u32 {
        self.raw & 0xff
    }
    pub const fn aliquots(&self) -> u32 {
        (self.raw >> 8) & 0xffff
    }
    pub const fn format(&self) -> z_cull_subregion_allocation::Format {
        z_cull_subregion_allocation::Format(self.raw >> 24 & 0xf)
    }
}
pub mod z_cull_subregion_allocation {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Format(pub u32);
    impl Format {
        pub const Z_16x16x2_4x4: Self = Self(0);
        pub const ZS_16x16_4x4: Self = Self(1);
        pub const Z_16x16_4x2: Self = Self(2);
        pub const Z_16x16_2x4: Self = Self(3);
        pub const Z_16x8_4x4: Self = Self(4);
        pub const Z_8x8_4x2: Self = Self(5);
        pub const Z_8x8_2x4: Self = Self(6);
        pub const Z_16x16_4x8: Self = Self(7);
        pub const Z_4x8_2x2: Self = Self(8);
        pub const ZS_16x8_4x2: Self = Self(9);
        pub const ZS_16x8_2x4: Self = Self(10);
        pub const ZS_8x8_2x2: Self = Self(11);
        pub const Z_4x8_1x1: Self = Self(12);
        pub const None: Self = Self(15);
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct ZCullSubregionAlgorithm(pub u32);
impl ZCullSubregionAlgorithm {
    pub const Static: Self = Self(0);
    pub const Adaptive: Self = Self(1);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct PixelShaderOutputSampleMaskUsage {
    pub raw: u32,
}
impl PixelShaderOutputSampleMaskUsage {
    pub const fn enable(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn qualify_by_aa(&self) -> u32 {
        (self.raw >> 1) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct L1Configuration {
    pub raw: u32,
}
impl L1Configuration {
    pub const fn direct_addressable_memory(&self) -> l1_configuration::AddressableMemory {
        l1_configuration::AddressableMemory(self.raw & 0x7)
    }
}
pub mod l1_configuration {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct AddressableMemory(pub u32);
    impl AddressableMemory {
        pub const Size16Kb: Self = Self(0);
        pub const Size48Kb: Self = Self(3);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SPAVersion {
    pub raw: u32,
}
impl SPAVersion {
    pub const fn minor(&self) -> u32 {
        self.raw & 0xff
    }
    pub const fn major(&self) -> u32 {
        (self.raw >> 8) & 0xff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SnapGrid {
    pub line: snap_grid::Line,
    pub non_line: snap_grid::NonLine,
}
pub mod snap_grid {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Location(pub u32);
    impl Location {
        pub const Pixel2x2: Self = Self(1);
        pub const Pixel4x4: Self = Self(2);
        pub const Pixel8x8: Self = Self(3);
        pub const Pixel16x16: Self = Self(4);
        pub const Pixel32x32: Self = Self(5);
        pub const Pixel64x64: Self = Self(6);
        pub const Pixel128x128: Self = Self(7);
        pub const Pixel256x256: Self = Self(8);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Mode(pub u32);
    impl Mode {
        pub const RTNE: Self = Self(0);
        pub const Tesla: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct Line {
        pub raw: u32,
    }
    impl Line {
        pub const fn location(&self) -> Location {
            Location(self.raw & 0xf)
        }
        pub const fn rounding_mode(&self) -> Mode {
            Mode(self.raw >> 8 & 0x1)
        }
    }
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct NonLine {
        pub raw: u32,
    }
    impl NonLine {
        pub const fn location(&self) -> Location {
            Location(self.raw & 0xf)
        }
        pub const fn rounding_mode(&self) -> Mode {
            Mode(self.raw >> 8 & 0x1)
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Tessellation {
    pub params: tessellation::Parameters,
    pub lod: tessellation::LOD,
    pub reserved: [u32; 9],
}
pub mod tessellation {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct DomainType(pub u32);
    impl DomainType {
        pub const Isolines: Self = Self(0);
        pub const Triangles: Self = Self(1);
        pub const Quads: Self = Self(2);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Spacing(pub u32);
    impl Spacing {
        pub const Integer: Self = Self(0);
        pub const FractionalOdd: Self = Self(1);
        pub const FractionalEven: Self = Self(2);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct OutputPrimitives(pub u32);
    impl OutputPrimitives {
        pub const Points: Self = Self(0);
        pub const Lines: Self = Self(1);
        pub const Triangles_CW: Self = Self(2);
        pub const Triangles_CCW: Self = Self(3);
    }
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct Parameters {
        pub raw: u32,
    }
    impl Parameters {
        pub const fn domain_type(&self) -> DomainType {
            DomainType(self.raw & 0x3)
        }
        pub const fn spacing(&self) -> Spacing {
            Spacing(self.raw >> 4 & 0x3)
        }
        pub const fn output_primitives(&self) -> OutputPrimitives {
            OutputPrimitives(self.raw >> 8 & 0x3)
        }
    }
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct LOD {
        pub outer: [f32; 4],
        pub inner: [f32; 2],
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SubTilingPerf {
    pub knob_a: sub_tiling_perf::KnobA,
    pub knob_b: sub_tiling_perf::KnobB,
    pub knob_c: u32,
}
pub mod sub_tiling_perf {
    use super::*;
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct KnobA {
        pub raw: u32,
    }
    impl KnobA {
        pub const fn spm_triangle_register_file_per(&self) -> u32 {
            self.raw & 0xff
        }
        pub const fn spm_pixel_output_buffer_per(&self) -> u32 {
            (self.raw >> 8) & 0xff
        }
        pub const fn spm_triangle_ram_per(&self) -> u32 {
            (self.raw >> 16) & 0xff
        }
        pub const fn max_quads_per(&self) -> u32 {
            (self.raw >> 24) & 0xff
        }
    }
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct KnobB {
        pub raw: u32,
    }
    impl KnobB {
        pub const fn max_primitives_per(&self) -> u32 {
            self.raw & 0xff
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZCullSubregionReport {
    pub to_report: z_cull_subregion_report::ToReport,
    pub report_type: z_cull_subregion_report::ReportTypeWord,
}
pub mod z_cull_subregion_report {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct ReportType(pub u32);
    impl ReportType {
        pub const DepthTest: Self = Self(0);
        pub const DepthTestNoAccept: Self = Self(1);
        pub const DepthTestLateZ: Self = Self(2);
        pub const StencilTest: Self = Self(3);
    }
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct ToReport {
        pub raw: u32,
    }
    impl ToReport {
        pub const fn enabled(&self) -> u32 {
            self.raw & 0x1
        }
        pub const fn subregion_id(&self) -> u32 {
            (self.raw >> 4) & 0xff
        }
    }
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct ReportTypeWord {
        pub raw: u32,
    }
    impl ReportTypeWord {
        pub const fn enabled(&self) -> u32 {
            self.raw & 0x1
        }
        pub const fn r#type(&self) -> ReportType {
            ReportType(self.raw >> 4 & 0x7)
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct BalancedPrimitiveWorkload {
    pub raw: u32,
}
impl BalancedPrimitiveWorkload {
    pub const fn unpartitioned_mode(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn timesliced_mode(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct TransformFeedback {
    pub buffers: [transform_feedback::Buffer; NUM_TRANSFORM_FEEDBACK_BUFFERS],
    _pad0: [u32; 0xc0],
    pub controls: [transform_feedback::Control; NUM_TRANSFORM_FEEDBACK_BUFFERS],
}
pub mod transform_feedback {
    use super::*;
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct Buffer {
        pub enable: u32,
        pub address_high: u32,
        pub address_low: u32,
        pub size: i32,
        pub start_offset: i32,
        _pad0: [u32; 0x3],
    }
    impl Buffer {
        pub const fn address(&self) -> GPUVAddr {
            (self.address_high as u64) << 32 | self.address_low as u64
        }
    }
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct Control {
        pub stream: u32,
        pub varying_count: u32,
        pub stride: u32,
        _pad0: [u32; 0x1],
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct HybridAntiAliasControl {
    pub raw: u32,
}
impl HybridAntiAliasControl {
    pub const fn passes(&self) -> u32 {
        self.raw & 0xf
    }
    pub const fn centroid(&self) -> hybrid_anti_alias_control::Centroid {
        hybrid_anti_alias_control::Centroid(self.raw >> 4 & 0x1)
    }
    pub const fn passes_extended(&self) -> u32 {
        (self.raw >> 5) & 0x1
    }
}
pub mod hybrid_anti_alias_control {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Centroid(pub u32);
    impl Centroid {
        pub const PerFragment: Self = Self(0);
        pub const PerPass: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ShaderLocalMemory {
    pub base_address: u32,
    _pad0: [u32; 0x4],
    pub address_high: u32,
    pub address_low: u32,
    pub size_high: u32,
    pub size_low: u32,
    pub default_size_per_warp: u32,
}
impl ShaderLocalMemory {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZCullRegion {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub offset: u32,
    _pad0: [u32; 0x3],
    pub fetch_streams_once: u32,
    pub location: z_cull_region::Location,
    pub aliquots_per_layer: u32,
    pub storage_address_high: u32,
    pub storage_address_low: u32,
    pub storage_limit_address_high: u32,
    pub storage_limit_address_low: u32,
}
impl ZCullRegion {
    pub const fn storage_address(&self) -> GPUVAddr {
        (self.storage_address_high as u64) << 32 | self.storage_address_low as u64
    }
    pub const fn storage_limit_address(&self) -> GPUVAddr {
        (self.storage_limit_address_high as u64) << 32 | self.storage_limit_address_low as u64
    }
}
pub mod z_cull_region {
    use super::*;
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct Location {
        pub raw: u32,
    }
    impl Location {
        pub const fn start_aliquot(&self) -> u32 {
            self.raw & 0xffff
        }
        pub const fn aliquot_count(&self) -> u32 {
            (self.raw >> 16) & 0xffff
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZetaReadOnly {
    pub raw: u32,
}
impl ZetaReadOnly {
    pub const fn enable_z(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn enable_stencil(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct VertexAttribute {
    pub hex: u32,
}
impl VertexAttribute {
    pub const fn buffer(&self) -> u32 {
        self.hex & 0x1f
    }
    pub const fn constant(&self) -> u32 {
        (self.hex >> 6) & 0x1
    }
    pub const fn offset(&self) -> u32 {
        (self.hex >> 7) & 0x3fff
    }
    pub const fn size(&self) -> vertex_attribute::Size {
        vertex_attribute::Size(self.hex >> 21 & 0x3f)
    }
    pub const fn r#type(&self) -> vertex_attribute::Type {
        vertex_attribute::Type(self.hex >> 27 & 0x7)
    }
    pub const fn bgra(&self) -> u32 {
        (self.hex >> 31) & 0x1
    }
}
pub mod vertex_attribute {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Size(pub u32);
    impl Size {
        pub const Invalid: Self = Self(0x0);
        pub const Size_R32_G32_B32_A32: Self = Self(0x01);
        pub const Size_R32_G32_B32: Self = Self(0x02);
        pub const Size_R16_G16_B16_A16: Self = Self(0x03);
        pub const Size_R32_G32: Self = Self(0x04);
        pub const Size_R16_G16_B16: Self = Self(0x05);
        pub const Size_R8_G8_B8_A8: Self = Self(0x0A);
        pub const Size_R16_G16: Self = Self(0x0F);
        pub const Size_R32: Self = Self(0x12);
        pub const Size_R8_G8_B8: Self = Self(0x13);
        pub const Size_R8_G8: Self = Self(0x18);
        pub const Size_R16: Self = Self(0x1B);
        pub const Size_R8: Self = Self(0x1D);
        pub const Size_A2_B10_G10_R10: Self = Self(0x30);
        pub const Size_B10_G11_R11: Self = Self(0x31);
        pub const Size_G8_R8: Self = Self(0x32);
        pub const Size_X8_B8_G8_R8: Self = Self(0x33);
        pub const Size_A8: Self = Self(0x34);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Type(pub u32);
    impl Type {
        pub const UnusedEnumDoNotUseBecauseItWillGoAway: Self = Self(0);
        pub const SNorm: Self = Self(1);
        pub const UNorm: Self = Self(2);
        pub const SInt: Self = Self(3);
        pub const UInt: Self = Self(4);
        pub const UScaled: Self = Self(5);
        pub const SScaled: Self = Self(6);
        pub const Float: Self = Self(7);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct MsaaSampleLocation {
    pub raw: u32,
}
impl MsaaSampleLocation {
    pub const fn x0(&self) -> u32 {
        self.raw & 0xf
    }
    pub const fn y0(&self) -> u32 {
        (self.raw >> 4) & 0xf
    }
    pub const fn x1(&self) -> u32 {
        (self.raw >> 8) & 0xf
    }
    pub const fn y1(&self) -> u32 {
        (self.raw >> 12) & 0xf
    }
    pub const fn x2(&self) -> u32 {
        (self.raw >> 16) & 0xf
    }
    pub const fn y2(&self) -> u32 {
        (self.raw >> 20) & 0xf
    }
    pub const fn x3(&self) -> u32 {
        (self.raw >> 24) & 0xf
    }
    pub const fn y3(&self) -> u32 {
        (self.raw >> 28) & 0xf
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct MultisampleCoverageToColor {
    pub raw: u32,
}
impl MultisampleCoverageToColor {
    pub const fn enable(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn target(&self) -> u32 {
        (self.raw >> 4) & 0x7
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct DecompressZetaSurface {
    pub raw: u32,
}
impl DecompressZetaSurface {
    pub const fn z_enable(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn stencil_enable(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZetaSparse {
    pub raw: u32,
}
impl ZetaSparse {
    pub const fn enable(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn unmapped_compare(&self) -> zeta_sparse::UnmappedCompare {
        zeta_sparse::UnmappedCompare(self.raw >> 1 & 0x1)
    }
}
pub mod zeta_sparse {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct UnmappedCompare(pub u32);
    impl UnmappedCompare {
        pub const Unmapped: Self = Self(0);
        pub const FailAlways: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct RtControl {
    pub raw: u32,
}
impl RtControl {
    pub const fn count(&self) -> u32 {
        self.raw & 0xf
    }
    pub const fn target0(&self) -> u32 {
        (self.raw >> 4) & 0x7
    }
    pub const fn target1(&self) -> u32 {
        (self.raw >> 7) & 0x7
    }
    pub const fn target2(&self) -> u32 {
        (self.raw >> 10) & 0x7
    }
    pub const fn target3(&self) -> u32 {
        (self.raw >> 13) & 0x7
    }
    pub const fn target4(&self) -> u32 {
        (self.raw >> 16) & 0x7
    }
    pub const fn target5(&self) -> u32 {
        (self.raw >> 19) & 0x7
    }
    pub const fn target6(&self) -> u32 {
        (self.raw >> 22) & 0x7
    }
    pub const fn target7(&self) -> u32 {
        (self.raw >> 25) & 0x7
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct CompressionThresholdSamples {
    pub samples: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct PixelShaderInterlockControl {
    pub raw: u32,
}
impl PixelShaderInterlockControl {
    pub const fn tile_mode(&self) -> pixel_shader_interlock_control::TileMode {
        pixel_shader_interlock_control::TileMode(self.raw & 0x3)
    }
    pub const fn tile_size(&self) -> pixel_shader_interlock_control::TileSize {
        pixel_shader_interlock_control::TileSize(self.raw >> 2 & 0x1)
    }
    pub const fn fragment_order(&self) -> pixel_shader_interlock_control::FragmentOrder {
        pixel_shader_interlock_control::FragmentOrder(self.raw >> 3 & 0x1)
    }
}
pub mod pixel_shader_interlock_control {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct TileMode(pub u32);
    impl TileMode {
        pub const NoConflictDetect: Self = Self(0);
        pub const DetectSampleConflict: Self = Self(1);
        pub const DetectPixelConflict: Self = Self(2);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct TileSize(pub u32);
    impl TileSize {
        pub const Size_16x16: Self = Self(0);
        pub const Size_8x8: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct FragmentOrder(pub u32);
    impl FragmentOrder {
        pub const FragmentOrdered: Self = Self(0);
        pub const FragmentUnordered: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZetaSize {
    pub width: u32,
    pub height: u32,
    pub raw: u32,
}
impl ZetaSize {
    pub const fn depth(&self) -> u32 {
        self.raw & 0xffff
    }
    pub const fn dim_control(&self) -> zeta_size::DimensionControl {
        zeta_size::DimensionControl(self.raw >> 16 & 0x1)
    }
}
pub mod zeta_size {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct DimensionControl(pub u32);
    impl DimensionControl {
        pub const DefineArraySize: Self = Self(0);
        pub const ArraySizeIsOne: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct PrimitiveTopology(pub u32);
impl PrimitiveTopology {
    pub const Points: Self = Self(0x0);
    pub const Lines: Self = Self(0x1);
    pub const LineLoop: Self = Self(0x2);
    pub const LineStrip: Self = Self(0x3);
    pub const Triangles: Self = Self(0x4);
    pub const TriangleStrip: Self = Self(0x5);
    pub const TriangleFan: Self = Self(0x6);
    pub const Quads: Self = Self(0x7);
    pub const QuadStrip: Self = Self(0x8);
    pub const Polygon: Self = Self(0x9);
    pub const LinesAdjacency: Self = Self(0xA);
    pub const LineStripAdjacency: Self = Self(0xB);
    pub const TrianglesAdjacency: Self = Self(0xC);
    pub const TriangleStripAdjacency: Self = Self(0xD);
    pub const Patches: Self = Self(0xE);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct VertexArray {
    pub raw: u32,
}
impl VertexArray {
    pub const fn start(&self) -> u32 {
        self.raw & 0xffff
    }
    pub const fn count(&self) -> u32 {
        (self.raw >> 16) & 0xfff
    }
    pub const fn topology(&self) -> PrimitiveTopology {
        PrimitiveTopology(self.raw >> 28 & 0x7)
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct PrimitiveTopologyOverride(pub u32);
impl PrimitiveTopologyOverride {
    pub const None: Self = Self(0x0);
    pub const Points: Self = Self(0x1);
    pub const Lines: Self = Self(0x2);
    pub const LineStrip: Self = Self(0x3);
    pub const Triangles: Self = Self(0x4);
    pub const TriangleStrip: Self = Self(0x5);
    pub const LinesAdjacency: Self = Self(0xA);
    pub const LineStripAdjacency: Self = Self(0xB);
    pub const TrianglesAdjacency: Self = Self(0xC);
    pub const TriangleStripAdjacency: Self = Self(0xD);
    pub const Patches: Self = Self(0xE);
    pub const LegacyPoints: Self = Self(0x1001);
    pub const LegacyIndexedLines: Self = Self(0x1002);
    pub const LegacyIndexedTriangles: Self = Self(0x1003);
    pub const LegacyLines: Self = Self(0x100F);
    pub const LegacyLineStrip: Self = Self(0x1010);
    pub const LegacyIndexedLineStrip: Self = Self(0x1011);
    pub const LegacyTriangles: Self = Self(0x1012);
    pub const LegacyTriangleStrip: Self = Self(0x1013);
    pub const LegacyIndexedTriangleStrip: Self = Self(0x1014);
    pub const LegacyTriangleFan: Self = Self(0x1015);
    pub const LegacyIndexedTriangleFan: Self = Self(0x1016);
    pub const LegacyTriangleFanImm: Self = Self(0x1017);
    pub const LegacyLinesImm: Self = Self(0x1018);
    pub const LegacyIndexedTriangles2: Self = Self(0x101A);
    pub const LegacyIndexedLines2: Self = Self(0x101B);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct DepthMode(pub u32);
impl DepthMode {
    pub const MinusOneToOne: Self = Self(0);
    pub const ZeroToOne: Self = Self(1);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct IndexFormat(pub u32);
impl IndexFormat {
    pub const UnsignedByte: Self = Self(0x0);
    pub const UnsignedShort: Self = Self(0x1);
    pub const UnsignedInt: Self = Self(0x2);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct ComparisonOp(pub u32);
impl ComparisonOp {
    pub const Never_D3D: Self = Self(1);
    pub const Less_D3D: Self = Self(2);
    pub const Equal_D3D: Self = Self(3);
    pub const LessEqual_D3D: Self = Self(4);
    pub const Greater_D3D: Self = Self(5);
    pub const NotEqual_D3D: Self = Self(6);
    pub const GreaterEqual_D3D: Self = Self(7);
    pub const Always_D3D: Self = Self(8);
    pub const Never_GL: Self = Self(0x200);
    pub const Less_GL: Self = Self(0x201);
    pub const Equal_GL: Self = Self(0x202);
    pub const LessEqual_GL: Self = Self(0x203);
    pub const Greater_GL: Self = Self(0x204);
    pub const NotEqual_GL: Self = Self(0x205);
    pub const GreaterEqual_GL: Self = Self(0x206);
    pub const Always_GL: Self = Self(0x207);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct ClearReport(pub u32);
impl ClearReport {
    pub const ZPassPixelCount: Self = Self(0x01);
    pub const ZCullStats: Self = Self(0x02);
    pub const StreamingPrimitivesNeededMinusSucceeded: Self = Self(0x03);
    pub const AlphaBetaClocks: Self = Self(0x04);
    pub const StreamingPrimitivesSucceeded: Self = Self(0x10);
    pub const StreamingPrimitivesNeeded: Self = Self(0x11);
    pub const VerticesGenerated: Self = Self(0x12);
    pub const PrimitivesGenerated: Self = Self(0x13);
    pub const VertexShaderInvocations: Self = Self(0x15);
    pub const TessellationInitInvocations: Self = Self(0x16);
    pub const TessellationShaderInvocations: Self = Self(0x17);
    pub const TessellationShaderPrimitivesGenerated: Self = Self(0x18);
    pub const GeometryShaderInvocations: Self = Self(0x1A);
    pub const GeometryShaderPrimitivesGenerated: Self = Self(0x1B);
    pub const ClipperInvocations: Self = Self(0x1C);
    pub const ClipperPrimitivesGenerated: Self = Self(0x1D);
    pub const PixelShaderInvocations: Self = Self(0x1E);
    pub const VtgPrimitivesOut: Self = Self(0x1F);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct FrontFace(pub u32);
impl FrontFace {
    pub const ClockWise: Self = Self(0x900);
    pub const CounterClockWise: Self = Self(0x901);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct CullFace(pub u32);
impl CullFace {
    pub const Front: Self = Self(0x404);
    pub const Back: Self = Self(0x405);
    pub const FrontAndBack: Self = Self(0x408);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Blend {
    pub separate_alpha: u32,
    pub color_op: blend::Equation,
    pub color_source: blend::Factor,
    pub color_dest: blend::Factor,
    pub alpha_op: blend::Equation,
    pub alpha_source: blend::Factor,
    pub enable_global_color_key: u32,
    pub alpha_dest: blend::Factor,
    pub single_rop_control_enable: u32,
    pub enable: [u32; NUM_RENDER_TARGETS],
}
pub mod blend {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Equation(pub u32);
    impl Equation {
        pub const Add_D3D: Self = Self(1);
        pub const Subtract_D3D: Self = Self(2);
        pub const ReverseSubtract_D3D: Self = Self(3);
        pub const Min_D3D: Self = Self(4);
        pub const Max_D3D: Self = Self(5);
        pub const Add_GL: Self = Self(0x8006);
        pub const Min_GL: Self = Self(0x8007);
        pub const Max_GL: Self = Self(0x8008);
        pub const Subtract_GL: Self = Self(0x800A);
        pub const ReverseSubtract_GL: Self = Self(0x800B);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Factor(pub u32);
    impl Factor {
        pub const Zero_D3D: Self = Self(0x1);
        pub const One_D3D: Self = Self(0x2);
        pub const SourceColor_D3D: Self = Self(0x3);
        pub const OneMinusSourceColor_D3D: Self = Self(0x4);
        pub const SourceAlpha_D3D: Self = Self(0x5);
        pub const OneMinusSourceAlpha_D3D: Self = Self(0x6);
        pub const DestAlpha_D3D: Self = Self(0x7);
        pub const OneMinusDestAlpha_D3D: Self = Self(0x8);
        pub const DestColor_D3D: Self = Self(0x9);
        pub const OneMinusDestColor_D3D: Self = Self(0xA);
        pub const SourceAlphaSaturate_D3D: Self = Self(0xB);
        pub const BothSourceAlpha_D3D: Self = Self(0xC);
        pub const OneMinusBothSourceAlpha_D3D: Self = Self(0xD);
        pub const BlendFactor_D3D: Self = Self(0xE);
        pub const OneMinusBlendFactor_D3D: Self = Self(0xF);
        pub const Source1Color_D3D: Self = Self(0x10);
        pub const OneMinusSource1Color_D3D: Self = Self(0x11);
        pub const Source1Alpha_D3D: Self = Self(0x12);
        pub const OneMinusSource1Alpha_D3D: Self = Self(0x13);
        pub const Zero_GL: Self = Self(0x4000);
        pub const One_GL: Self = Self(0x4001);
        pub const SourceColor_GL: Self = Self(0x4300);
        pub const OneMinusSourceColor_GL: Self = Self(0x4301);
        pub const SourceAlpha_GL: Self = Self(0x4302);
        pub const OneMinusSourceAlpha_GL: Self = Self(0x4303);
        pub const DestAlpha_GL: Self = Self(0x4304);
        pub const OneMinusDestAlpha_GL: Self = Self(0x4305);
        pub const DestColor_GL: Self = Self(0x4306);
        pub const OneMinusDestColor_GL: Self = Self(0x4307);
        pub const SourceAlphaSaturate_GL: Self = Self(0x4308);
        pub const ConstantColor_GL: Self = Self(0xC001);
        pub const OneMinusConstantColor_GL: Self = Self(0xC002);
        pub const ConstantAlpha_GL: Self = Self(0xC003);
        pub const OneMinusConstantAlpha_GL: Self = Self(0xC004);
        pub const Source1Color_GL: Self = Self(0xC900);
        pub const OneMinusSource1Color_GL: Self = Self(0xC901);
        pub const Source1Alpha_GL: Self = Self(0xC902);
        pub const OneMinusSource1Alpha_GL: Self = Self(0xC903);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct BlendPerTarget {
    pub separate_alpha: u32,
    pub color_op: blend::Equation,
    pub color_source: blend::Factor,
    pub color_dest: blend::Factor,
    pub alpha_op: blend::Equation,
    pub alpha_source: blend::Factor,
    pub alpha_dest: blend::Factor,
    _pad0: [u32; 0x1],
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct PolygonMode(pub u32);
impl PolygonMode {
    pub const Point: Self = Self(0x1B00);
    pub const Line: Self = Self(0x1B01);
    pub const Fill: Self = Self(0x1B02);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct ShadowRamControl(pub u32);
impl ShadowRamControl {
    pub const Track: Self = Self(0);
    pub const TrackWithFilter: Self = Self(1);
    pub const Passthrough: Self = Self(2);
    pub const Replay: Self = Self(3);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct ViewportSwizzle(pub u32);
impl ViewportSwizzle {
    pub const PositiveX: Self = Self(0);
    pub const NegativeX: Self = Self(1);
    pub const PositiveY: Self = Self(2);
    pub const NegativeY: Self = Self(3);
    pub const PositiveZ: Self = Self(4);
    pub const NegativeZ: Self = Self(5);
    pub const PositiveW: Self = Self(6);
    pub const NegativeW: Self = Self(7);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct SamplerBinding(pub u32);
impl SamplerBinding {
    pub const Independently: Self = Self(0);
    pub const ViaHeaderBinding: Self = Self(1);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct TileMode {
    pub raw: u32,
}
impl TileMode {
    pub const fn block_width(&self) -> u32 {
        self.raw & 0xf
    }
    pub const fn block_height(&self) -> u32 {
        (self.raw >> 4) & 0xf
    }
    pub const fn block_depth(&self) -> u32 {
        (self.raw >> 8) & 0xf
    }
    pub const fn is_pitch_linear(&self) -> u32 {
        (self.raw >> 12) & 0x1
    }
    pub const fn dim_control(&self) -> tile_mode::DimensionControl {
        tile_mode::DimensionControl(self.raw >> 16 & 0x1)
    }
}
pub mod tile_mode {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct DimensionControl(pub u32);
    impl DimensionControl {
        pub const DefineArraySize: Self = Self(0);
        pub const DefineDepthSize: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct RenderTargetConfig {
    pub address_high: u32,
    pub address_low: u32,
    pub width: u32,
    pub height: u32,
    pub format: RenderTargetFormat,
    pub tile_mode: TileMode,
    pub raw: u32,
    pub array_pitch: u32,
    pub base_layer: u32,
    pub mark_ieee_clean: u32,
    _pad0: [u32; 0x6],
}
impl RenderTargetConfig {
    pub const fn depth(&self) -> u32 {
        self.raw & 0xffff
    }
    pub const fn volume(&self) -> u32 {
        (self.raw >> 16) & 0x1
    }
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ColorMask {
    pub raw: u32,
}
impl ColorMask {
    pub const fn r(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn g(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
    pub const fn b(&self) -> u32 {
        (self.raw >> 8) & 0x1
    }
    pub const fn a(&self) -> u32 {
        (self.raw >> 12) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ViewportTransform {
    pub scale_x: f32,
    pub scale_y: f32,
    pub scale_z: f32,
    pub translate_x: f32,
    pub translate_y: f32,
    pub translate_z: f32,
    pub swizzle: viewport_transform::Swizzle,
    pub snap_grid_precision: viewport_transform::SnapGridPrecision,
}
pub mod viewport_transform {
    use super::*;
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct Swizzle {
        pub raw: u32,
    }
    impl Swizzle {
        pub const fn x(&self) -> super::ViewportSwizzle {
            super::ViewportSwizzle(self.raw & 0x7)
        }
        pub const fn y(&self) -> super::ViewportSwizzle {
            super::ViewportSwizzle(self.raw >> 4 & 0x7)
        }
        pub const fn z(&self) -> super::ViewportSwizzle {
            super::ViewportSwizzle(self.raw >> 8 & 0x7)
        }
        pub const fn w(&self) -> super::ViewportSwizzle {
            super::ViewportSwizzle(self.raw >> 12 & 0x7)
        }
    }
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct SnapGridPrecision {
        pub raw: u32,
    }
    impl SnapGridPrecision {
        pub const fn x(&self) -> u32 {
            self.raw & 0x1f
        }
        pub const fn y(&self) -> u32 {
            (self.raw >> 8) & 0x1f
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Viewport {
    pub raw_0: u32,
    pub raw_1: u32,
    pub depth_range_near: f32,
    pub depth_range_far: f32,
}
impl Viewport {
    pub const fn x(&self) -> u32 {
        self.raw_0 & 0xffff
    }
    pub const fn width(&self) -> u32 {
        (self.raw_0 >> 16) & 0xffff
    }
    pub const fn y(&self) -> u32 {
        self.raw_1 & 0xffff
    }
    pub const fn height(&self) -> u32 {
        (self.raw_1 >> 16) & 0xffff
    }
}
pub mod viewport {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct PixelCenter(pub u32);
    impl PixelCenter {
        pub const HalfIntegers: Self = Self(0);
        pub const Integers: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Window {
    pub raw_x: u32,
    pub raw_y: u32,
}
impl Window {
    pub const fn x_min(&self) -> u32 {
        self.raw_x & 0xffff
    }
    pub const fn x_max(&self) -> u32 {
        (self.raw_x >> 16) & 0xffff
    }
    pub const fn y_min(&self) -> u32 {
        self.raw_y & 0xffff
    }
    pub const fn y_max(&self) -> u32 {
        (self.raw_y >> 16) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ClipIdExtent {
    pub raw_0: u32,
    pub raw_1: u32,
}
impl ClipIdExtent {
    pub const fn x(&self) -> u32 {
        self.raw_0 & 0xffff
    }
    pub const fn width(&self) -> u32 {
        (self.raw_0 >> 16) & 0xffff
    }
    pub const fn y(&self) -> u32 {
        self.raw_1 & 0xffff
    }
    pub const fn height(&self) -> u32 {
        (self.raw_1 >> 16) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct VisibleCallLimit(pub u32);
impl VisibleCallLimit {
    pub const Limit0: Self = Self(0);
    pub const Limit1: Self = Self(1);
    pub const Limit2: Self = Self(2);
    pub const Limit4: Self = Self(3);
    pub const Limit8: Self = Self(4);
    pub const Limit16: Self = Self(5);
    pub const Limit32: Self = Self(6);
    pub const Limit64: Self = Self(7);
    pub const Limit128: Self = Self(8);
    pub const None: Self = Self(15);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct StatisticsCounter {
    pub raw: u32,
}
impl StatisticsCounter {
    pub const fn da_vertices(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn da_primitives(&self) -> u32 {
        (self.raw >> 1) & 0x1
    }
    pub const fn vs_invocations(&self) -> u32 {
        (self.raw >> 2) & 0x1
    }
    pub const fn gs_invocations(&self) -> u32 {
        (self.raw >> 3) & 0x1
    }
    pub const fn gs_primitives(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
    pub const fn streaming_primitives_succeeded(&self) -> u32 {
        (self.raw >> 5) & 0x1
    }
    pub const fn streaming_primitives_needed(&self) -> u32 {
        (self.raw >> 6) & 0x1
    }
    pub const fn clipper_invocations(&self) -> u32 {
        (self.raw >> 7) & 0x1
    }
    pub const fn clipper_primitives(&self) -> u32 {
        (self.raw >> 8) & 0x1
    }
    pub const fn ps_invocations(&self) -> u32 {
        (self.raw >> 9) & 0x1
    }
    pub const fn ti_invocations(&self) -> u32 {
        (self.raw >> 11) & 0x1
    }
    pub const fn ts_invocations(&self) -> u32 {
        (self.raw >> 12) & 0x1
    }
    pub const fn ts_primitives(&self) -> u32 {
        (self.raw >> 13) & 0x1
    }
    pub const fn total_streaming_primitives_needed_succeeded(&self) -> u32 {
        (self.raw >> 14) & 0x1
    }
    pub const fn vtg_primitives_out(&self) -> u32 {
        (self.raw >> 10) & 0x1
    }
    pub const fn alpha_beta_clocks(&self) -> u32 {
        (self.raw >> 15) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ClearRect {
    pub raw_0: u32,
    pub raw_1: u32,
}
impl ClearRect {
    pub const fn x_min(&self) -> u32 {
        self.raw_0 & 0xffff
    }
    pub const fn x_max(&self) -> u32 {
        (self.raw_0 >> 16) & 0xffff
    }
    pub const fn y_min(&self) -> u32 {
        self.raw_1 & 0xffff
    }
    pub const fn y_max(&self) -> u32 {
        (self.raw_1 >> 16) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct VertexBuffer {
    pub first: u32,
    pub count: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct InvalidateShaderCacheNoWFI {
    pub raw: u32,
}
impl InvalidateShaderCacheNoWFI {
    pub const fn instruction(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn global_data(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
    pub const fn constant(&self) -> u32 {
        (self.raw >> 12) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZCullSerialization {
    pub raw: u32,
}
impl ZCullSerialization {
    pub const fn enable(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn applied(&self) -> z_cull_serialization::Applied {
        z_cull_serialization::Applied(self.raw >> 4 & 0x3)
    }
}
pub mod z_cull_serialization {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Applied(pub u32);
    impl Applied {
        pub const Always: Self = Self(0);
        pub const LateZ: Self = Self(1);
        pub const OutOfGamutZ: Self = Self(2);
        pub const LateZOrOutOfGamutZ: Self = Self(3);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZCullDirFormat {
    pub raw: u32,
}
impl ZCullDirFormat {
    pub const fn dir(&self) -> z_cull_dir_format::Zdir {
        z_cull_dir_format::Zdir(self.raw & 0xffff)
    }
    pub const fn format(&self) -> z_cull_dir_format::Zformat {
        z_cull_dir_format::Zformat(self.raw >> 16 & 0xffff)
    }
}
pub mod z_cull_dir_format {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Zdir(pub u32);
    impl Zdir {
        pub const Less: Self = Self(0);
        pub const Greater: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Zformat(pub u32);
    impl Zformat {
        pub const MSB: Self = Self(0);
        pub const FP: Self = Self(1);
        pub const Ztrick: Self = Self(2);
        pub const Zf32: Self = Self(3);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct IteratedBlend {
    pub raw: u32,
    pub pass_count: u32,
}
impl IteratedBlend {
    pub const fn enable(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn enable_alpha(&self) -> u32 {
        (self.raw >> 1) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZCullCriterion {
    pub raw: u32,
}
impl ZCullCriterion {
    pub const fn sfunc(&self) -> z_cull_criterion::Sfunc {
        z_cull_criterion::Sfunc(self.raw & 0xff)
    }
    pub const fn no_invalidate(&self) -> u32 {
        (self.raw >> 8) & 0x1
    }
    pub const fn force_match(&self) -> u32 {
        (self.raw >> 9) & 0x1
    }
    pub const fn sref(&self) -> u32 {
        (self.raw >> 16) & 0xff
    }
    pub const fn smask(&self) -> u32 {
        (self.raw >> 24) & 0xff
    }
}
pub mod z_cull_criterion {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Sfunc(pub u32);
    impl Sfunc {
        pub const Never: Self = Self(0);
        pub const Less: Self = Self(1);
        pub const Equal: Self = Self(2);
        pub const LessOrEqual: Self = Self(3);
        pub const Greater: Self = Self(4);
        pub const NotEqual: Self = Self(5);
        pub const GreaterOrEqual: Self = Self(6);
        pub const Always: Self = Self(7);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct LoadIteratedBlend {
    pub instruction_ptr: u32,
    pub raw: u32,
}
impl LoadIteratedBlend {
    pub const fn test(&self) -> load_iterated_blend::Test {
        load_iterated_blend::Test(self.raw & 0x7)
    }
    pub const fn operation(&self) -> load_iterated_blend::Operation {
        load_iterated_blend::Operation(self.raw >> 3 & 0x7)
    }
    pub const fn const_input(&self) -> u32 {
        (self.raw >> 6) & 0x7
    }
    pub const fn operand_a(&self) -> load_iterated_blend::OperandA {
        load_iterated_blend::OperandA(self.raw >> 9 & 0x7)
    }
    pub const fn operand_b(&self) -> load_iterated_blend::OperandB {
        load_iterated_blend::OperandB(self.raw >> 12 & 0xf)
    }
    pub const fn operand_c(&self) -> load_iterated_blend::OperandA {
        load_iterated_blend::OperandA(self.raw >> 16 & 0x7)
    }
    pub const fn operand_d(&self) -> load_iterated_blend::OperandB {
        load_iterated_blend::OperandB(self.raw >> 19 & 0xf)
    }
    pub const fn output_swizzle(&self) -> load_iterated_blend::Swizzle {
        load_iterated_blend::Swizzle(self.raw >> 23 & 0x7)
    }
    pub const fn output_mask(&self) -> load_iterated_blend::WriteMask {
        load_iterated_blend::WriteMask(self.raw >> 26 & 0x3)
    }
    pub const fn output_pass(&self) -> load_iterated_blend::Pass {
        load_iterated_blend::Pass(self.raw >> 28 & 0x3)
    }
    pub const fn test_enabled(&self) -> u32 {
        (self.raw >> 31) & 0x1
    }
}
pub mod load_iterated_blend {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Test(pub u32);
    impl Test {
        pub const False: Self = Self(0);
        pub const True: Self = Self(1);
        pub const Equal: Self = Self(2);
        pub const NotEqual: Self = Self(3);
        pub const LessThan: Self = Self(4);
        pub const LessOrEqual: Self = Self(5);
        pub const Greater: Self = Self(6);
        pub const GreaterOrEqual: Self = Self(7);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Operation(pub u32);
    impl Operation {
        pub const AddProducts: Self = Self(0);
        pub const SubProducts: Self = Self(1);
        pub const Min: Self = Self(2);
        pub const Max: Self = Self(3);
        pub const Reciprocal: Self = Self(4);
        pub const Add: Self = Self(5);
        pub const Sub: Self = Self(6);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct OperandA(pub u32);
    impl OperandA {
        pub const SrcRGB: Self = Self(0);
        pub const DstRGB: Self = Self(1);
        pub const SrcAAA: Self = Self(2);
        pub const DstAAA: Self = Self(3);
        pub const Temp0_RGB: Self = Self(4);
        pub const Temp1_RGB: Self = Self(5);
        pub const Temp2_RGB: Self = Self(6);
        pub const PBR_RGB: Self = Self(7);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct OperandB(pub u32);
    impl OperandB {
        pub const Zero: Self = Self(0);
        pub const One: Self = Self(1);
        pub const SrcRGB: Self = Self(2);
        pub const SrcAAA: Self = Self(3);
        pub const OneMinusSrcAAA: Self = Self(4);
        pub const DstRGB: Self = Self(5);
        pub const DstAAA: Self = Self(6);
        pub const OneMinusDstAAA: Self = Self(7);
        pub const Temp0_RGB: Self = Self(9);
        pub const Temp1_RGB: Self = Self(10);
        pub const Temp2_RGB: Self = Self(11);
        pub const PBR_RGB: Self = Self(12);
        pub const ConstRGB: Self = Self(13);
        pub const ZeroATimesB: Self = Self(14);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Swizzle(pub u32);
    impl Swizzle {
        pub const RGB: Self = Self(0);
        pub const GBR: Self = Self(1);
        pub const RRR: Self = Self(2);
        pub const GGG: Self = Self(3);
        pub const BBB: Self = Self(4);
        pub const RToA: Self = Self(5);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct WriteMask(pub u32);
    impl WriteMask {
        pub const RGB: Self = Self(0);
        pub const ROnly: Self = Self(1);
        pub const GOnly: Self = Self(2);
        pub const BOnly: Self = Self(3);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Pass(pub u32);
    impl Pass {
        pub const Temp0: Self = Self(0);
        pub const Temp1: Self = Self(1);
        pub const Temp2: Self = Self(2);
        pub const None: Self = Self(3);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ScissorTest {
    pub enable: u32,
    pub raw_0: u32,
    pub raw_1: u32,
    _pad0: [u32; 0x1],
}
impl ScissorTest {
    pub const fn min_x(&self) -> u32 {
        self.raw_0 & 0xffff
    }
    pub const fn max_x(&self) -> u32 {
        (self.raw_0 >> 16) & 0xffff
    }
    pub const fn min_y(&self) -> u32 {
        self.raw_1 & 0xffff
    }
    pub const fn max_y(&self) -> u32 {
        (self.raw_1 >> 16) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct VPCPerf {
    pub raw: u32,
}
impl VPCPerf {
    pub const fn culled_small_lines(&self) -> u32 {
        self.raw & 0xff
    }
    pub const fn culled_small_triangles(&self) -> u32 {
        (self.raw >> 8) & 0xff
    }
    pub const fn nonculled_lines_and_points(&self) -> u32 {
        (self.raw >> 16) & 0xff
    }
    pub const fn nonculled_triangles(&self) -> u32 {
        (self.raw >> 24) & 0xff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ConstantColorRendering {
    pub enabled: u32,
    pub red: u32,
    pub green: u32,
    pub blue: u32,
    pub alpha: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct VertexStreamSubstitute {
    pub address_high: u32,
    pub address_low: u32,
}
impl VertexStreamSubstitute {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct VTGWarpWatermarks {
    pub raw: u32,
}
impl VTGWarpWatermarks {
    pub const fn low(&self) -> u32 {
        self.raw & 0xffff
    }
    pub const fn high(&self) -> u32 {
        (self.raw >> 16) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SampleMask {}
pub mod sample_mask {
    use super::*;
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct Target {
        pub raw: u32,
        pub target: u32,
    }
    impl Target {
        pub const fn raster_out(&self) -> u32 {
            self.raw & 0x1
        }
        pub const fn color_target(&self) -> u32 {
            (self.raw >> 4) & 0x1
        }
    }
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct Pos {
        pub x0_y0: u32,
        pub x1_y0: u32,
        pub x0_y1: u32,
        pub x1_y1: u32,
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct NonMultisampledZ(pub u32);
impl NonMultisampledZ {
    pub const PerSample: Self = Self(0);
    pub const PixelCenter: Self = Self(1);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct TIRMode(pub u32);
impl TIRMode {
    pub const Disabled: Self = Self(0);
    pub const RasterNTargetM: Self = Self(1);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct AntiAliasRaster(pub u32);
impl AntiAliasRaster {
    pub const Mode1x1: Self = Self(0);
    pub const Mode2x2: Self = Self(2);
    pub const Mode4x2_D3D: Self = Self(4);
    pub const Mode2x1_D3D: Self = Self(5);
    pub const Mode4x4: Self = Self(6);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SurfaceClipIDMemory {
    pub address_high: u32,
    pub address_low: u32,
}
impl SurfaceClipIDMemory {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct TIRModulation {
    pub component: tir_modulation::Component,
    pub function: tir_modulation::Function,
}
pub mod tir_modulation {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Component(pub u32);
    impl Component {
        pub const None: Self = Self(0);
        pub const RGB: Self = Self(1);
        pub const AlphaOnly: Self = Self(2);
        pub const RGBA: Self = Self(3);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Function(pub u32);
    impl Function {
        pub const Linear: Self = Self(0);
        pub const Table: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Zeta {
    pub address_high: u32,
    pub address_low: u32,
    pub format: DepthFormat,
    pub tile_mode: TileMode,
    pub array_pitch: u32,
}
impl Zeta {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SurfaceClip {
    pub raw_0: u32,
    pub raw_1: u32,
}
impl SurfaceClip {
    pub const fn x(&self) -> u32 {
        self.raw_0 & 0xffff
    }
    pub const fn width(&self) -> u32 {
        (self.raw_0 >> 16) & 0xffff
    }
    pub const fn y(&self) -> u32 {
        self.raw_1 & 0xffff
    }
    pub const fn height(&self) -> u32 {
        (self.raw_1 >> 16) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct L2CacheControlPolicy(pub u32);
impl L2CacheControlPolicy {
    pub const First: Self = Self(0);
    pub const Normal: Self = Self(1);
    pub const Last: Self = Self(2);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct L2CacheVAFRequests {
    pub raw: u32,
}
impl L2CacheVAFRequests {
    pub const fn system_memory_volatile(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn policy(&self) -> L2CacheControlPolicy {
        L2CacheControlPolicy(self.raw >> 4 & 0x3)
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct ViewportMulticast(pub u32);
impl ViewportMulticast {
    pub const ViewportOrder: Self = Self(0);
    pub const PrimitiveOrder: Self = Self(1);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct TIRModulationCoeff {
    pub raw: u32,
}
impl TIRModulationCoeff {
    pub const fn table_v0(&self) -> u32 {
        self.raw & 0xff
    }
    pub const fn table_v1(&self) -> u32 {
        (self.raw >> 8) & 0xff
    }
    pub const fn table_v2(&self) -> u32 {
        (self.raw >> 16) & 0xff
    }
    pub const fn table_v3(&self) -> u32 {
        (self.raw >> 24) & 0xff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct DrawTexture {
    pub dst_x0: i32,
    pub dst_y0: i32,
    pub dst_width: i32,
    pub dst_height: i32,
    pub dx_du: S64,
    pub dy_dv: S64,
    pub src_sampler: u32,
    pub src_texture: u32,
    pub src_x0: i32,
    pub src_y0: i32,
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ReduceColorThreshold {
    pub raw: u32,
}
impl ReduceColorThreshold {
    pub const fn all_hit_once(&self) -> u32 {
        self.raw & 0xff
    }
    pub const fn all_covered(&self) -> u32 {
        (self.raw >> 16) & 0xff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ClearControl {
    pub raw: u32,
}
impl ClearControl {
    pub const fn respect_stencil_mask(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn use_clear_rect(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
    pub const fn use_scissor(&self) -> u32 {
        (self.raw >> 8) & 0x1
    }
    pub const fn use_viewport_clip0(&self) -> u32 {
        (self.raw >> 12) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct L2CacheRopNonInterlockedReads {
    pub raw: u32,
}
impl L2CacheRopNonInterlockedReads {
    pub const fn policy(&self) -> L2CacheControlPolicy {
        L2CacheControlPolicy(self.raw >> 4 & 0x3)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct VertexOutputAttributeSkipMasks {
    pub a: [vertex_output_attribute_skip_masks::Attributes; 2],
    pub b: [vertex_output_attribute_skip_masks::Attributes; 2],
}
pub mod vertex_output_attribute_skip_masks {
    use super::*;
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct Attributes {
        pub raw: u32,
    }
    impl Attributes {
        pub const fn attribute0_comp0(&self) -> u32 {
            self.raw & 0x1
        }
        pub const fn attribute0_comp1(&self) -> u32 {
            (self.raw >> 1) & 0x1
        }
        pub const fn attribute0_comp2(&self) -> u32 {
            (self.raw >> 2) & 0x1
        }
        pub const fn attribute0_comp3(&self) -> u32 {
            (self.raw >> 3) & 0x1
        }
        pub const fn attribute1_comp0(&self) -> u32 {
            (self.raw >> 4) & 0x1
        }
        pub const fn attribute1_comp1(&self) -> u32 {
            (self.raw >> 5) & 0x1
        }
        pub const fn attribute1_comp2(&self) -> u32 {
            (self.raw >> 6) & 0x1
        }
        pub const fn attribute1_comp3(&self) -> u32 {
            (self.raw >> 7) & 0x1
        }
        pub const fn attribute2_comp0(&self) -> u32 {
            (self.raw >> 8) & 0x1
        }
        pub const fn attribute2_comp1(&self) -> u32 {
            (self.raw >> 9) & 0x1
        }
        pub const fn attribute2_comp2(&self) -> u32 {
            (self.raw >> 10) & 0x1
        }
        pub const fn attribute2_comp3(&self) -> u32 {
            (self.raw >> 11) & 0x1
        }
        pub const fn attribute3_comp0(&self) -> u32 {
            (self.raw >> 12) & 0x1
        }
        pub const fn attribute3_comp1(&self) -> u32 {
            (self.raw >> 13) & 0x1
        }
        pub const fn attribute3_comp2(&self) -> u32 {
            (self.raw >> 14) & 0x1
        }
        pub const fn attribute3_comp3(&self) -> u32 {
            (self.raw >> 15) & 0x1
        }
        pub const fn attribute4_comp0(&self) -> u32 {
            (self.raw >> 16) & 0x1
        }
        pub const fn attribute4_comp1(&self) -> u32 {
            (self.raw >> 17) & 0x1
        }
        pub const fn attribute4_comp2(&self) -> u32 {
            (self.raw >> 18) & 0x1
        }
        pub const fn attribute4_comp3(&self) -> u32 {
            (self.raw >> 19) & 0x1
        }
        pub const fn attribute5_comp0(&self) -> u32 {
            (self.raw >> 20) & 0x1
        }
        pub const fn attribute5_comp1(&self) -> u32 {
            (self.raw >> 21) & 0x1
        }
        pub const fn attribute5_comp2(&self) -> u32 {
            (self.raw >> 22) & 0x1
        }
        pub const fn attribute5_comp3(&self) -> u32 {
            (self.raw >> 23) & 0x1
        }
        pub const fn attribute6_comp0(&self) -> u32 {
            (self.raw >> 24) & 0x1
        }
        pub const fn attribute6_comp1(&self) -> u32 {
            (self.raw >> 25) & 0x1
        }
        pub const fn attribute6_comp2(&self) -> u32 {
            (self.raw >> 26) & 0x1
        }
        pub const fn attribute6_comp3(&self) -> u32 {
            (self.raw >> 27) & 0x1
        }
        pub const fn attribute7_comp0(&self) -> u32 {
            (self.raw >> 28) & 0x1
        }
        pub const fn attribute7_comp1(&self) -> u32 {
            (self.raw >> 29) & 0x1
        }
        pub const fn attribute7_comp2(&self) -> u32 {
            (self.raw >> 30) & 0x1
        }
        pub const fn attribute7_comp3(&self) -> u32 {
            (self.raw >> 31) & 0x1
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct TIRControl {
    pub raw: u32,
}
impl TIRControl {
    pub const fn z_pass_pixel_count_use_raster_samples(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn alpha_coverage_use_raster_samples(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
    pub const fn reduce_coverage(&self) -> u32 {
        (self.raw >> 1) & 0x1
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct FillViaTriangleMode(pub u32);
impl FillViaTriangleMode {
    pub const Disabled: Self = Self(0);
    pub const FillAll: Self = Self(1);
    pub const FillBoundingBox: Self = Self(2);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct PsTicketDispenserValue {
    pub raw: u32,
}
impl PsTicketDispenserValue {
    pub const fn index(&self) -> u32 {
        self.raw & 0xff
    }
    pub const fn value(&self) -> u32 {
        (self.raw >> 8) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct RegisterWatermarks {
    pub raw: u32,
}
impl RegisterWatermarks {
    pub const fn low(&self) -> u32 {
        self.raw & 0xffff
    }
    pub const fn high(&self) -> u32 {
        (self.raw >> 16) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct InvalidateCacheLines(pub u32);
impl InvalidateCacheLines {
    pub const All: Self = Self(0);
    pub const One: Self = Self(1);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct InvalidateTextureDataCacheNoWfi {
    pub raw: u32,
}
impl InvalidateTextureDataCacheNoWfi {
    pub const fn lines(&self) -> InvalidateCacheLines {
        InvalidateCacheLines(self.raw & 0x1)
    }
    pub const fn tag(&self) -> u32 {
        (self.raw >> 4) & 0x3fffff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZCullRegionEnable {
    pub raw: u32,
}
impl ZCullRegionEnable {
    pub const fn enable_z(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn enable_stencil(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
    pub const fn rect_clear(&self) -> u32 {
        (self.raw >> 1) & 0x1
    }
    pub const fn use_rt_array_index(&self) -> u32 {
        (self.raw >> 2) & 0x1
    }
    pub const fn rt_array_index(&self) -> u32 {
        (self.raw >> 5) & 0xffff
    }
    pub const fn make_conservative(&self) -> u32 {
        (self.raw >> 3) & 0x1
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct FillMode(pub u32);
impl FillMode {
    pub const Point: Self = Self(1);
    pub const Wireframe: Self = Self(2);
    pub const Solid: Self = Self(3);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct ShadeMode(pub u32);
impl ShadeMode {
    pub const Flat: Self = Self(0x1);
    pub const Gouraud: Self = Self(0x2);
    pub const GL_Flat: Self = Self(0x1D00);
    pub const GL_Smooth: Self = Self(0x1D01);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct AlphaToCoverageDither(pub u32);
impl AlphaToCoverageDither {
    pub const Footprint_1x1: Self = Self(0);
    pub const Footprint_2x2: Self = Self(1);
    pub const Footprint_1x1_Virtual: Self = Self(2);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct InlineIndex4x8 {
    pub raw_0: u32,
    pub raw_1: u32,
}
impl InlineIndex4x8 {
    pub const fn count(&self) -> u32 {
        self.raw_0 & 0x3fffffff
    }
    pub const fn start(&self) -> u32 {
        (self.raw_0 >> 30) & 0x3
    }
    pub const fn index0(&self) -> u32 {
        self.raw_1 & 0xff
    }
    pub const fn index1(&self) -> u32 {
        (self.raw_1 >> 8) & 0xff
    }
    pub const fn index2(&self) -> u32 {
        (self.raw_1 >> 16) & 0xff
    }
    pub const fn index3(&self) -> u32 {
        (self.raw_1 >> 24) & 0xff
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct D3DCullMode(pub u32);
impl D3DCullMode {
    pub const None: Self = Self(0);
    pub const CW: Self = Self(1);
    pub const CCW: Self = Self(2);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct BlendColor {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct StencilOp {
    pub fail: stencil_op::Op,
    pub zfail: stencil_op::Op,
    pub zpass: stencil_op::Op,
    pub func: ComparisonOp,
}
pub mod stencil_op {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Op(pub u32);
    impl Op {
        pub const Keep_D3D: Self = Self(1);
        pub const Zero_D3D: Self = Self(2);
        pub const Replace_D3D: Self = Self(3);
        pub const IncrSaturate_D3D: Self = Self(4);
        pub const DecrSaturate_D3D: Self = Self(5);
        pub const Invert_D3D: Self = Self(6);
        pub const Incr_D3D: Self = Self(7);
        pub const Decr_D3D: Self = Self(8);
        pub const Keep_GL: Self = Self(0x1E00);
        pub const Zero_GL: Self = Self(0);
        pub const Replace_GL: Self = Self(0x1E01);
        pub const IncrSaturate_GL: Self = Self(0x1E02);
        pub const DecrSaturate_GL: Self = Self(0x1E03);
        pub const Invert_GL: Self = Self(0x150A);
        pub const Incr_GL: Self = Self(0x8507);
        pub const Decr_GL: Self = Self(0x8508);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct PsSaturate {
    pub raw: u32,
}
impl PsSaturate {
    pub const fn output0_enable(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn output0_range(&self) -> ps_saturate::Depth {
        ps_saturate::Depth(self.raw >> 1 & 0x1)
    }
    pub const fn output1_enable(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
    pub const fn output1_range(&self) -> ps_saturate::Depth {
        ps_saturate::Depth(self.raw >> 5 & 0x1)
    }
    pub const fn output2_enable(&self) -> u32 {
        (self.raw >> 8) & 0x1
    }
    pub const fn output2_range(&self) -> ps_saturate::Depth {
        ps_saturate::Depth(self.raw >> 9 & 0x1)
    }
    pub const fn output3_enable(&self) -> u32 {
        (self.raw >> 12) & 0x1
    }
    pub const fn output3_range(&self) -> ps_saturate::Depth {
        ps_saturate::Depth(self.raw >> 13 & 0x1)
    }
    pub const fn output4_enable(&self) -> u32 {
        (self.raw >> 16) & 0x1
    }
    pub const fn output4_range(&self) -> ps_saturate::Depth {
        ps_saturate::Depth(self.raw >> 17 & 0x1)
    }
    pub const fn output5_enable(&self) -> u32 {
        (self.raw >> 20) & 0x1
    }
    pub const fn output5_range(&self) -> ps_saturate::Depth {
        ps_saturate::Depth(self.raw >> 21 & 0x1)
    }
    pub const fn output6_enable(&self) -> u32 {
        (self.raw >> 24) & 0x1
    }
    pub const fn output6_range(&self) -> ps_saturate::Depth {
        ps_saturate::Depth(self.raw >> 25 & 0x1)
    }
    pub const fn output7_enable(&self) -> u32 {
        (self.raw >> 28) & 0x1
    }
    pub const fn output7_range(&self) -> ps_saturate::Depth {
        ps_saturate::Depth(self.raw >> 29 & 0x1)
    }
}
pub mod ps_saturate {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Depth(pub u32);
    impl Depth {
        pub const ZeroToOne: Self = Self(0);
        pub const MinusOneToOne: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct WindowOrigin {
    pub raw: u32,
}
impl WindowOrigin {
    pub const fn mode(&self) -> window_origin::Mode {
        window_origin::Mode(self.raw & 0x1)
    }
    pub const fn flip_y(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
}
pub mod window_origin {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Mode(pub u32);
    impl Mode {
        pub const UpperLeft: Self = Self(0);
        pub const LowerLeft: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct IteratedBlendConstants {
    pub r: u32,
    pub g: u32,
    pub b: u32,
    _pad0: [u32; 0x1],
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct UserClip {}
pub mod user_clip {
    use super::*;
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct Enable {
        pub raw: u32,
    }
    impl Enable {
        pub const fn plane0(&self) -> u32 {
            self.raw & 0x1
        }
        pub const fn plane1(&self) -> u32 {
            (self.raw >> 1) & 0x1
        }
        pub const fn plane2(&self) -> u32 {
            (self.raw >> 2) & 0x1
        }
        pub const fn plane3(&self) -> u32 {
            (self.raw >> 3) & 0x1
        }
        pub const fn plane4(&self) -> u32 {
            (self.raw >> 4) & 0x1
        }
        pub const fn plane5(&self) -> u32 {
            (self.raw >> 5) & 0x1
        }
        pub const fn plane6(&self) -> u32 {
            (self.raw >> 6) & 0x1
        }
        pub const fn plane7(&self) -> u32 {
            (self.raw >> 7) & 0x1
        }
    }
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct Op {
        pub raw: u32,
    }
    impl Op {
        pub const fn plane0(&self) -> op::ClipOrCull {
            op::ClipOrCull(self.raw & 0x1)
        }
        pub const fn plane1(&self) -> op::ClipOrCull {
            op::ClipOrCull(self.raw >> 4 & 0x1)
        }
        pub const fn plane2(&self) -> op::ClipOrCull {
            op::ClipOrCull(self.raw >> 8 & 0x1)
        }
        pub const fn plane3(&self) -> op::ClipOrCull {
            op::ClipOrCull(self.raw >> 12 & 0x1)
        }
        pub const fn plane4(&self) -> op::ClipOrCull {
            op::ClipOrCull(self.raw >> 16 & 0x1)
        }
        pub const fn plane5(&self) -> op::ClipOrCull {
            op::ClipOrCull(self.raw >> 20 & 0x1)
        }
        pub const fn plane6(&self) -> op::ClipOrCull {
            op::ClipOrCull(self.raw >> 24 & 0x1)
        }
        pub const fn plane7(&self) -> op::ClipOrCull {
            op::ClipOrCull(self.raw >> 28 & 0x1)
        }
    }
    pub mod op {
        use super::*;
        #[derive(
            Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable,
        )]
        #[repr(transparent)]
        pub struct ClipOrCull(pub u32);
        impl ClipOrCull {
            pub const Clip: Self = Self(0);
            pub const Cull: Self = Self(1);
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct AntiAliasAlphaControl {
    pub raw: u32,
}
impl AntiAliasAlphaControl {
    pub const fn alpha_to_coverage(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn alpha_to_one(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct RenderEnable {
    pub address_high: u32,
    pub address_low: u32,
    pub mode: render_enable::Mode,
}
impl RenderEnable {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
pub mod render_enable {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Override(pub u32);
    impl Override {
        pub const UseRenderEnable: Self = Self(0);
        pub const AlwaysRender: Self = Self(1);
        pub const NeverRender: Self = Self(2);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Mode(pub u32);
    impl Mode {
        pub const False: Self = Self(0);
        pub const True: Self = Self(1);
        pub const Conditional: Self = Self(2);
        pub const IfEqual: Self = Self(3);
        pub const IfNotEqual: Self = Self(4);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct TexSampler {
    pub address_high: u32,
    pub address_low: u32,
    pub limit: u32,
}
impl TexSampler {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct TexHeader {
    pub address_high: u32,
    pub address_low: u32,
    pub limit: u32,
}
impl TexHeader {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct ZCullRegionFormat(pub u32);
impl ZCullRegionFormat {
    pub const Z_4x4: Self = Self(0);
    pub const ZS_4x4: Self = Self(1);
    pub const Z_4x2: Self = Self(2);
    pub const Z_2x4: Self = Self(3);
    pub const Z_16x8_4x4: Self = Self(4);
    pub const Z_8x8_4x2: Self = Self(5);
    pub const Z_8x8_2x4: Self = Self(6);
    pub const Z_16x16_4x8: Self = Self(7);
    pub const Z_4x8_2x2: Self = Self(8);
    pub const ZS_16x8_4x2: Self = Self(9);
    pub const ZS_16x8_2x4: Self = Self(10);
    pub const ZS_8x8_2x2: Self = Self(11);
    pub const Z_4x8_1x1: Self = Self(12);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct RtLayer {
    pub raw: u32,
}
impl RtLayer {
    pub const fn layer(&self) -> u32 {
        self.raw & 0xffff
    }
    pub const fn control(&self) -> u32 {
        (self.raw >> 16) & 0x1
    }
}
pub mod rt_layer {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Control(pub u32);
    impl Control {
        pub const LayerSelectsLayer: Self = Self(0);
        pub const GeometryShaderSelectsLayer: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct InlineIndex2x16 {
    pub raw_0: u32,
    pub raw_1: u32,
}
impl InlineIndex2x16 {
    pub const fn count(&self) -> u32 {
        self.raw_0 & 0x7fffffff
    }
    pub const fn start_odd(&self) -> u32 {
        (self.raw_0 >> 31) & 0x1
    }
    pub const fn even(&self) -> u32 {
        self.raw_1 & 0xffff
    }
    pub const fn odd(&self) -> u32 {
        (self.raw_1 >> 16) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct VertexGlobalBaseOffset {
    pub address_high: u32,
    pub address_low: u32,
}
impl VertexGlobalBaseOffset {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZCullRegionPixelOffset {
    pub width: u32,
    pub height: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct PointSprite {
    pub raw: u32,
}
impl PointSprite {
    pub const fn rmode(&self) -> point_sprite::RMode {
        point_sprite::RMode(self.raw & 0x3)
    }
    pub const fn origin(&self) -> point_sprite::Origin {
        point_sprite::Origin(self.raw >> 2 & 0x1)
    }
    pub const fn texture0(&self) -> point_sprite::Texture {
        point_sprite::Texture(self.raw >> 3 & 0x1)
    }
    pub const fn texture1(&self) -> point_sprite::Texture {
        point_sprite::Texture(self.raw >> 4 & 0x1)
    }
    pub const fn texture2(&self) -> point_sprite::Texture {
        point_sprite::Texture(self.raw >> 5 & 0x1)
    }
    pub const fn texture3(&self) -> point_sprite::Texture {
        point_sprite::Texture(self.raw >> 6 & 0x1)
    }
    pub const fn texture4(&self) -> point_sprite::Texture {
        point_sprite::Texture(self.raw >> 7 & 0x1)
    }
    pub const fn texture5(&self) -> point_sprite::Texture {
        point_sprite::Texture(self.raw >> 8 & 0x1)
    }
    pub const fn texture6(&self) -> point_sprite::Texture {
        point_sprite::Texture(self.raw >> 9 & 0x1)
    }
    pub const fn texture7(&self) -> point_sprite::Texture {
        point_sprite::Texture(self.raw >> 10 & 0x1)
    }
    pub const fn texture8(&self) -> point_sprite::Texture {
        point_sprite::Texture(self.raw >> 11 & 0x1)
    }
    pub const fn texture9(&self) -> point_sprite::Texture {
        point_sprite::Texture(self.raw >> 12 & 0x1)
    }
}
pub mod point_sprite {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct RMode(pub u32);
    impl RMode {
        pub const Zero: Self = Self(0);
        pub const FromR: Self = Self(1);
        pub const FromS: Self = Self(2);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Origin(pub u32);
    impl Origin {
        pub const Bottom: Self = Self(0);
        pub const Top: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Texture(pub u32);
    impl Texture {
        pub const Passthrough: Self = Self(0);
        pub const Generate: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ProgramRegion {
    pub address_high: u32,
    pub address_low: u32,
}
impl ProgramRegion {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct DefaultAttributes {
    pub raw: u32,
}
impl DefaultAttributes {
    pub const fn color_front_diffuse(&self) -> default_attributes::Diffuse {
        default_attributes::Diffuse(self.raw & 0x1)
    }
    pub const fn color_front_specular(&self) -> default_attributes::Specular {
        default_attributes::Specular(self.raw >> 1 & 0x1)
    }
    pub const fn generic_vector(&self) -> default_attributes::Vector {
        default_attributes::Vector(self.raw >> 2 & 0x1)
    }
    pub const fn fixed_fnc_texture(&self) -> default_attributes::FixedFncTexture {
        default_attributes::FixedFncTexture(self.raw >> 3 & 0x1)
    }
    pub const fn dx9_color0(&self) -> default_attributes::DX9Color0 {
        default_attributes::DX9Color0(self.raw >> 4 & 0x1)
    }
    pub const fn dx9_color1_to_15(&self) -> default_attributes::DX9Color1To15 {
        default_attributes::DX9Color1To15(self.raw >> 5 & 0x1)
    }
}
pub mod default_attributes {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Diffuse(pub u32);
    impl Diffuse {
        pub const Vector_0001: Self = Self(0);
        pub const Vector_1111: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Specular(pub u32);
    impl Specular {
        pub const Vector_0000: Self = Self(0);
        pub const Vector_0001: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Vector(pub u32);
    impl Vector {
        pub const Vector_0000: Self = Self(0);
        pub const Vector_0001: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct FixedFncTexture(pub u32);
    impl FixedFncTexture {
        pub const Vector_0000: Self = Self(0);
        pub const Vector_0001: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct DX9Color0(pub u32);
    impl DX9Color0 {
        pub const Vector_0000: Self = Self(0);
        pub const Vector_1111: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct DX9Color1To15(pub u32);
    impl DX9Color1To15 {
        pub const Vector_0000: Self = Self(0);
        pub const Vector_0001: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Draw {
    pub end: u32,
    pub begin: u32,
}
impl Draw {
    pub const fn topology(&self) -> PrimitiveTopology {
        PrimitiveTopology(self.begin & 0xffff)
    }
    pub const fn primitive_id(&self) -> draw::PrimitiveId {
        draw::PrimitiveId(self.begin >> 24 & 0x1)
    }
    pub const fn instance_id(&self) -> draw::InstanceId {
        draw::InstanceId(self.begin >> 26 & 0x3)
    }
    pub const fn split_mode(&self) -> draw::SplitMode {
        draw::SplitMode(self.begin >> 29 & 0x3)
    }
}
pub mod draw {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct PrimitiveId(pub u32);
    impl PrimitiveId {
        pub const First: Self = Self(0);
        pub const Unchanged: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct InstanceId(pub u32);
    impl InstanceId {
        pub const First: Self = Self(0);
        pub const Subsequent: Self = Self(1);
        pub const Unchanged: Self = Self(2);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct SplitMode(pub u32);
    impl SplitMode {
        pub const NormalBeginNormal: Self = Self(0);
        pub const NormalBeginOpen: Self = Self(1);
        pub const OpenBeginOpen: Self = Self(2);
        pub const OpenBeginNormal: Self = Self(3);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct VertexIdCopy {
    pub raw: u32,
}
impl VertexIdCopy {
    pub const fn enable(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn attribute_slot(&self) -> u32 {
        (self.raw >> 4) & 0xff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ShaderBasedCull {
    pub raw: u32,
}
impl ShaderBasedCull {
    pub const fn batch_cull_enable(&self) -> u32 {
        (self.raw >> 1) & 0x1
    }
    pub const fn before_fetch_enable(&self) -> u32 {
        self.raw & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ClassVersion {
    pub raw: u32,
}
impl ClassVersion {
    pub const fn current(&self) -> u32 {
        self.raw & 0xffff
    }
    pub const fn oldest_supported(&self) -> u32 {
        (self.raw >> 16) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct PrimitiveRestart {
    pub enabled: u32,
    pub index: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct OutputVertexId {
    pub raw: u32,
}
impl OutputVertexId {
    pub const fn uses_array_start(&self) -> u32 {
        (self.raw >> 12) & 0x1
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct PointCenterMode(pub u32);
impl PointCenterMode {
    pub const GL: Self = Self(0);
    pub const D3D: Self = Self(1);
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct LineSmoothParams(pub u32);
impl LineSmoothParams {
    pub const Falloff_1_00: Self = Self(0);
    pub const Falloff_1_33: Self = Self(1);
    pub const Falloff_1_66: Self = Self(2);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct LineSmoothEdgeTable {
    pub raw: u32,
}
impl LineSmoothEdgeTable {
    pub const fn v0(&self) -> u32 {
        self.raw & 0xff
    }
    pub const fn v1(&self) -> u32 {
        (self.raw >> 8) & 0xff
    }
    pub const fn v2(&self) -> u32 {
        (self.raw >> 16) & 0xff
    }
    pub const fn v3(&self) -> u32 {
        (self.raw >> 24) & 0xff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct LineStippleParams {
    pub raw: u32,
}
impl LineStippleParams {
    pub const fn factor(&self) -> u32 {
        self.raw & 0xff
    }
    pub const fn pattern(&self) -> u32 {
        (self.raw >> 8) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct ProvokingVertex(pub u32);
impl ProvokingVertex {
    pub const First: Self = Self(0);
    pub const Last: Self = Self(1);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ShaderControl {
    pub raw: u32,
}
impl ShaderControl {
    pub const fn default_partial(&self) -> shader_control::Partial {
        shader_control::Partial(self.raw & 0x1)
    }
    pub const fn fp32_nan_behavior(&self) -> shader_control::FP32NanBehavior {
        shader_control::FP32NanBehavior(self.raw >> 1 & 0x1)
    }
    pub const fn fp32_f2i_nan_behavior(&self) -> shader_control::FP32F2INanBehavior {
        shader_control::FP32F2INanBehavior(self.raw >> 2 & 0x1)
    }
}
pub mod shader_control {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Partial(pub u32);
    impl Partial {
        pub const Zero: Self = Self(0);
        pub const Infinity: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct FP32NanBehavior(pub u32);
    impl FP32NanBehavior {
        pub const Legacy: Self = Self(0);
        pub const FP64Compatible: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct FP32F2INanBehavior(pub u32);
    impl FP32F2INanBehavior {
        pub const PassZero: Self = Self(0);
        pub const PassIndefinite: Self = Self(1);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SphVersion {
    pub raw: u32,
}
impl SphVersion {
    pub const fn current(&self) -> u32 {
        self.raw & 0xffff
    }
    pub const fn oldest_supported(&self) -> u32 {
        (self.raw >> 16) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct AlphaToCoverageOverride {
    pub raw: u32,
}
impl AlphaToCoverageOverride {
    pub const fn qualify_by_anti_alias_enable(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn qualify_by_ps_sample_mask_enable(&self) -> u32 {
        (self.raw >> 1) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct AamVersion {
    pub raw: u32,
}
impl AamVersion {
    pub const fn current(&self) -> u32 {
        self.raw & 0xffff
    }
    pub const fn oldest_supported(&self) -> u32 {
        (self.raw >> 16) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct IndexBuffer {
    pub start_addr_high: u32,
    pub start_addr_low: u32,
    pub limit_addr_high: u32,
    pub limit_addr_low: u32,
    pub format: IndexFormat,
    pub first: u32,
    pub count: u32,
}
impl IndexBuffer {
    pub const fn start_address(&self) -> GPUVAddr {
        (self.start_addr_high as u64) << 32 | self.start_addr_low as u64
    }
    pub const fn end_address(&self) -> GPUVAddr {
        (self.limit_addr_high as u64) << 32 | self.limit_addr_low as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct IndexBufferSmall {
    pub raw: u32,
}
impl IndexBufferSmall {
    pub const fn first(&self) -> u32 {
        self.raw & 0xffff
    }
    pub const fn count(&self) -> u32 {
        (self.raw >> 16) & 0xfff
    }
    pub const fn topology(&self) -> PrimitiveTopology {
        PrimitiveTopology(self.raw >> 28 & 0xf)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct VertexStreamInstances {
    pub is_instanced: [u32; NUM_VERTEX_ARRAYS],
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct AttributePointSize {
    pub raw: u32,
}
impl AttributePointSize {
    pub const fn enabled(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn slot(&self) -> u32 {
        (self.raw >> 4) & 0xff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ViewportClipControl {
    pub raw: u32,
}
impl ViewportClipControl {
    pub const fn depth_0_to_1(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn pixel_min_z(&self) -> u32 {
        (self.raw >> 3) & 0x1
    }
    pub const fn pixel_max_z(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
    pub const fn geometry_guardband(&self) -> viewport_clip_control::GeometryGuardband {
        viewport_clip_control::GeometryGuardband(self.raw >> 7 & 0x1)
    }
    pub const fn geometry_clip(&self) -> viewport_clip_control::GeometryClip {
        viewport_clip_control::GeometryClip(self.raw >> 11 & 0x7)
    }
    pub const fn geometry_guardband_z(&self) -> viewport_clip_control::GeometryGuardbandZ {
        viewport_clip_control::GeometryGuardbandZ(self.raw >> 1 & 0x3)
    }
}
pub mod viewport_clip_control {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct GeometryGuardband(pub u32);
    impl GeometryGuardband {
        pub const Scale256: Self = Self(0);
        pub const Scale1: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct GeometryClip(pub u32);
    impl GeometryClip {
        pub const WZero: Self = Self(0);
        pub const Passthrough: Self = Self(1);
        pub const FrustumXY: Self = Self(2);
        pub const FrustumXYZ: Self = Self(3);
        pub const WZeroNoZCull: Self = Self(4);
        pub const FrustumZ: Self = Self(5);
        pub const WZeroTriFillOrClip: Self = Self(6);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct GeometryGuardbandZ(pub u32);
    impl GeometryGuardbandZ {
        pub const SameAsXY: Self = Self(0);
        pub const Scale256: Self = Self(1);
        pub const Scale1: Self = Self(2);
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct PrimitiveTopologyControl(pub u32);
impl PrimitiveTopologyControl {
    pub const UseInBeginMethods: Self = Self(0);
    pub const UseSeparateState: Self = Self(1);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct WindowClip {
    pub enable: u32,
    pub r#type: window_clip::Type,
}
pub mod window_clip {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Type(pub u32);
    impl Type {
        pub const Inclusive: Self = Self(0);
        pub const Exclusive: Self = Self(1);
        pub const ClipAll: Self = Self(2);
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct InvalidateZCull(pub u32);
impl InvalidateZCull {
    pub const Invalidate: Self = Self(0);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ZCull {
    pub raw_0: u32,
    pub raw_1: u32,
}
impl ZCull {
    pub const fn z_enable(&self) -> u32 {
        self.raw_0 & 0x1
    }
    pub const fn stencil_enable(&self) -> u32 {
        (self.raw_0 >> 1) & 0x1
    }
    pub const fn z_min_enbounded(&self) -> u32 {
        self.raw_1 & 0x1
    }
    pub const fn z_max_unbounded(&self) -> u32 {
        (self.raw_1 >> 1) & 0x1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct LogicOp {
    pub enable: u32,
    pub op: logic_op::Op,
}
pub mod logic_op {
    use super::*;
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Op(pub u32);
    impl Op {
        pub const Clear: Self = Self(0x1500);
        pub const And: Self = Self(0x1501);
        pub const AndReverse: Self = Self(0x1502);
        pub const Copy: Self = Self(0x1503);
        pub const AndInverted: Self = Self(0x1504);
        pub const NoOp: Self = Self(0x1505);
        pub const Xor: Self = Self(0x1506);
        pub const Or: Self = Self(0x1507);
        pub const Nor: Self = Self(0x1508);
        pub const Equiv: Self = Self(0x1509);
        pub const Invert: Self = Self(0x150A);
        pub const OrReverse: Self = Self(0x150B);
        pub const CopyInverted: Self = Self(0x150C);
        pub const OrInverted: Self = Self(0x150D);
        pub const Nand: Self = Self(0x150E);
        pub const Set: Self = Self(0x150F);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ClearSurface {
    pub raw: u32,
}
impl ClearSurface {
    pub const fn z(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn s(&self) -> u32 {
        (self.raw >> 1) & 0x1
    }
    pub const fn r(&self) -> u32 {
        (self.raw >> 2) & 0x1
    }
    pub const fn g(&self) -> u32 {
        (self.raw >> 3) & 0x1
    }
    pub const fn b(&self) -> u32 {
        (self.raw >> 4) & 0x1
    }
    pub const fn a(&self) -> u32 {
        (self.raw >> 5) & 0x1
    }
    pub const fn rt(&self) -> u32 {
        (self.raw >> 6) & 0xf
    }
    pub const fn layer(&self) -> u32 {
        (self.raw >> 10) & 0xffff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ReportSemaphore {
    pub address_high: u32,
    pub address_low: u32,
    pub payload: u32,
    pub query: report_semaphore::Query,
}
impl ReportSemaphore {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
pub mod report_semaphore {
    use super::*;
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct Compare {
        pub initial_sequence: u32,
        pub initial_mode: u32,
        pub unknown1: u32,
        pub unknown2: u32,
        pub current_sequence: u32,
        pub current_mode: u32,
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Operation(pub u32);
    impl Operation {
        pub const Release: Self = Self(0);
        pub const Acquire: Self = Self(1);
        pub const ReportOnly: Self = Self(2);
        pub const Trap: Self = Self(3);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Release(pub u32);
    impl Release {
        pub const AfterAllPrecedingReads: Self = Self(0);
        pub const AfterAllPrecedingWrites: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Acquire(pub u32);
    impl Acquire {
        pub const BeforeAnyFollowingWrites: Self = Self(0);
        pub const BeforeAnyFollowingReads: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Location(pub u32);
    impl Location {
        pub const None: Self = Self(0);
        pub const VertexFetch: Self = Self(1);
        pub const VertexShader: Self = Self(2);
        pub const VPC: Self = Self(4);
        pub const StreamingOutput: Self = Self(5);
        pub const GeometryShader: Self = Self(6);
        pub const ZCull: Self = Self(7);
        pub const TessellationInit: Self = Self(8);
        pub const TessellationShader: Self = Self(9);
        pub const PixelShader: Self = Self(10);
        pub const DepthTest: Self = Self(12);
        pub const All: Self = Self(15);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Comparison(pub u32);
    impl Comparison {
        pub const NotEqual: Self = Self(0);
        pub const GreaterOrEqual: Self = Self(1);
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
    #[repr(transparent)]
    pub struct Report(pub u32);
    impl Report {
        pub const Payload: Self = Self(0);
        pub const VerticesGenerated: Self = Self(1);
        pub const ZPassPixelCount: Self = Self(2);
        pub const PrimitivesGenerated: Self = Self(3);
        pub const AlphaBetaClocks: Self = Self(4);
        pub const VertexShaderInvocations: Self = Self(5);
        pub const StreamingPrimitivesNeededMinusSucceeded: Self = Self(6);
        pub const GeometryShaderInvocations: Self = Self(7);
        pub const GeometryShaderPrimitivesGenerated: Self = Self(9);
        pub const ZCullStats0: Self = Self(10);
        pub const StreamingPrimitivesSucceeded: Self = Self(11);
        pub const ZCullStats1: Self = Self(12);
        pub const StreamingPrimitivesNeeded: Self = Self(13);
        pub const ZCullStats2: Self = Self(14);
        pub const ClipperInvocations: Self = Self(15);
        pub const ZCullStats3: Self = Self(16);
        pub const ClipperPrimitivesGenerated: Self = Self(17);
        pub const VtgPrimitivesOut: Self = Self(18);
        pub const PixelShaderInvocations: Self = Self(19);
        pub const ZPassPixelCount64: Self = Self(21);
        pub const IEEECleanColorTarget: Self = Self(24);
        pub const IEEECleanZetaTarget: Self = Self(25);
        pub const StreamingByteCount: Self = Self(26);
        pub const TessellationInitInvocations: Self = Self(27);
        pub const BoundingRectangle: Self = Self(28);
        pub const TessellationShaderInvocations: Self = Self(29);
        pub const TotalStreamingPrimitivesNeededMinusSucceeded: Self = Self(30);
        pub const TessellationShaderPrimitivesGenerated: Self = Self(31);
    }
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct Query {
        pub raw: u32,
    }
    impl Query {
        pub const fn operation(&self) -> Operation {
            Operation(self.raw & 0x3)
        }
        pub const fn release(&self) -> Release {
            Release(self.raw >> 4 & 0x1)
        }
        pub const fn acquire(&self) -> Acquire {
            Acquire(self.raw >> 8 & 0x1)
        }
        pub const fn location(&self) -> Location {
            Location(self.raw >> 12 & 0xf)
        }
        pub const fn comparison(&self) -> Comparison {
            Comparison(self.raw >> 16 & 0x1)
        }
        pub const fn awaken_enable(&self) -> u32 {
            (self.raw >> 20) & 0x1
        }
        pub const fn report(&self) -> Report {
            Report(self.raw >> 23 & 0x1f)
        }
        pub const fn short_query(&self) -> u32 {
            (self.raw >> 28) & 0x1
        }
        pub const fn sub_report(&self) -> u32 {
            (self.raw >> 5) & 0x7
        }
        pub const fn dword_number(&self) -> u32 {
            (self.raw >> 21) & 0x1
        }
        pub const fn disable_flush(&self) -> u32 {
            (self.raw >> 2) & 0x1
        }
        pub const fn reduction_enable(&self) -> u32 {
            (self.raw >> 3) & 0x1
        }
        pub const fn reduction_op(&self) -> super::ReductionOp {
            super::ReductionOp(self.raw >> 9 & 0x7)
        }
        pub const fn format_signed(&self) -> u32 {
            (self.raw >> 17) & 0x3
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct VertexStream {
    pub raw: u32,
    pub address_high: u32,
    pub address_low: u32,
    pub frequency: u32,
}
impl VertexStream {
    pub const fn stride(&self) -> u32 {
        self.raw & 0xfff
    }
    pub const fn enable(&self) -> u32 {
        (self.raw >> 12) & 0x1
    }
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct VertexStreamLimit {
    pub address_high: u32,
    pub address_low: u32,
}
impl VertexStreamLimit {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct ShaderType(pub u32);
impl ShaderType {
    pub const VertexA: Self = Self(0);
    pub const VertexB: Self = Self(1);
    pub const TessellationInit: Self = Self(2);
    pub const Tessellation: Self = Self(3);
    pub const Geometry: Self = Self(4);
    pub const Pixel: Self = Self(5);
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Pipeline {
    pub raw: u32,
    pub offset: u32,
    pub reserved_a: u32,
    pub register_count: u32,
    pub binding_group: u32,
    pub reserved: [u32; 4],
    _pad0: [u32; 0x7],
}
impl Pipeline {
    pub const fn enable(&self) -> u32 {
        self.raw & 0x1
    }
    pub const fn program(&self) -> ShaderType {
        ShaderType(self.raw >> 4 & 0xf)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ConstantBuffer {
    pub size: u32,
    pub address_high: u32,
    pub address_low: u32,
    pub offset: u32,
    pub buffer: [u32; NUM_CB_DATA],
}
impl ConstantBuffer {
    pub const fn address(&self) -> GPUVAddr {
        (self.address_high as u64) << 32 | self.address_low as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct BindGroup {
    pub reserved: [u32; 4],
    pub raw_config: u32,
    _pad0: [u32; 0x3],
}
impl BindGroup {
    pub const fn valid(&self) -> u32 {
        self.raw_config & 0x1
    }
    pub const fn shader_slot(&self) -> u32 {
        (self.raw_config >> 4) & 0x1f
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct StreamOutLayout {
    pub raw: u32,
}
impl StreamOutLayout {
    pub const fn attribute0(&self) -> u32 {
        self.raw & 0xff
    }
    pub const fn attribute1(&self) -> u32 {
        (self.raw >> 8) & 0xff
    }
    pub const fn attribute2(&self) -> u32 {
        (self.raw >> 16) & 0xff
    }
    pub const fn attribute3(&self) -> u32 {
        (self.raw >> 24) & 0xff
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ShaderPerformance {
    pub values_upper: [u32; 8],
    pub values: [u32; 8],
    pub events: [u32; 8],
    pub control_a: [shader_performance::ControlA; 8],
    pub control_b: [shader_performance::ControlB; 8],
    pub trap_control_mask: u32,
    pub start_shader_mask: u32,
    pub stop_shader_mask: u32,
}
pub mod shader_performance {
    use super::*;
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct ControlA {
        pub raw: u32,
    }
    impl ControlA {
        pub const fn event0(&self) -> u32 {
            self.raw & 0x3
        }
        pub const fn bit0(&self) -> u32 {
            (self.raw >> 2) & 0x7
        }
        pub const fn event1(&self) -> u32 {
            (self.raw >> 5) & 0x3
        }
        pub const fn bit1(&self) -> u32 {
            (self.raw >> 7) & 0x7
        }
        pub const fn event2(&self) -> u32 {
            (self.raw >> 10) & 0x3
        }
        pub const fn bit2(&self) -> u32 {
            (self.raw >> 12) & 0x7
        }
        pub const fn event3(&self) -> u32 {
            (self.raw >> 15) & 0x3
        }
        pub const fn bit3(&self) -> u32 {
            (self.raw >> 17) & 0x7
        }
        pub const fn event4(&self) -> u32 {
            (self.raw >> 20) & 0x3
        }
        pub const fn bit4(&self) -> u32 {
            (self.raw >> 22) & 0x7
        }
        pub const fn event5(&self) -> u32 {
            (self.raw >> 25) & 0x3
        }
        pub const fn bit5(&self) -> u32 {
            (self.raw >> 27) & 0x7
        }
        pub const fn spare(&self) -> u32 {
            (self.raw >> 30) & 0x3
        }
    }
    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    pub struct ControlB {
        pub raw: u32,
    }
    impl ControlB {
        pub const fn edge(&self) -> u32 {
            self.raw & 0x1
        }
        pub const fn mode(&self) -> u32 {
            (self.raw >> 1) & 0x3
        }
        pub const fn windowed(&self) -> u32 {
            (self.raw >> 3) & 0x1
        }
        pub const fn func(&self) -> u32 {
            (self.raw >> 4) & 0xffff
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct InlineDraw {
    pub mode: u32,
    pub instance_count: u32,
    pub index_first: u32,
    pub index_count: u32,
    pub vertex_first: u32,
    pub vertex_count: u32,
}
/// The registers of the 3D class, as [`super::Maxwell3D`] keeps them.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Regs {
    /// 0x0000
    pub object_id: ID,
    _pad0: [u32; 0x3f],
    /// 0x0100
    pub nop: u32,
    /// 0x0104
    pub notify: Notify,
    /// 0x0110
    pub wait_for_idle: u32,
    /// 0x0114
    pub load_mme: LoadMME,
    /// 0x0124
    pub shadow_ram_control: ShadowRamControl,
    /// 0x0128
    pub peer: PeerSemaphore,
    /// 0x0130
    pub global_render: GlobalRender,
    /// 0x013c
    pub go_idle: u32,
    /// 0x0140
    pub trigger: u32,
    /// 0x0144
    pub trigger_wfi: u32,
    _pad1: [u32; 0x2],
    /// 0x0150
    pub instrumentation_method_header: u32,
    /// 0x0154
    pub instrumentation_method_data: u32,
    _pad2: [u32; 0xa],
    /// 0x0180
    pub upload: Registers,
    /// 0x01b0
    pub launch_dma: LaunchDMA,
    /// 0x01b4
    pub inline_data: u32,
    _pad3: [u32; 0x9],
    /// 0x01dc
    pub i2m: I2M,
    /// 0x0200
    pub run_ds_now: u32,
    /// 0x0204
    pub opportunistic_early_z: OpportunisticEarlyZ,
    _pad4: [u32; 0x1],
    /// 0x020c
    pub aliased_line_width_enabled: u32,
    /// 0x0210
    pub mandated_early_z: u32,
    /// 0x0214
    pub gs_dm_fifo: GeometryShaderDmFifo,
    /// 0x0218
    pub l2_cache_control: L2CacheControl,
    /// 0x021c
    pub invalidate_shader_cache: InvalidateShaderCache,
    _pad5: [u32; 0x10],
    /// 0x0260
    pub inline_draw: InlineDraw,
    _pad6: [u32; 0x14],
    /// 0x02c8
    pub sync_info: SyncInfo,
    _pad7: [u32; 0x1],
    /// 0x02d0
    pub prim_circular_buffer_throttle: u32,
    /// 0x02d4
    pub flush_invalidate_rop_mini_cache: u32,
    /// 0x02d8
    pub surface_clip_block_id: SurfaceClipBlockId,
    /// 0x02dc
    pub alpha_circular_buffer_size: u32,
    /// 0x02e0
    pub decompress_surface: DecompressSurface,
    /// 0x02e4
    pub zcull_rop_bypass: ZCullRopBypass,
    /// 0x02e8
    pub zcull_subregion: ZCullSubregion,
    /// 0x02ec
    pub raster_bounding_box: RasterBoundingBox,
    /// 0x02f0
    pub peer_semaphore_release: u32,
    /// 0x02f4
    pub iterated_blend_optimization: u32,
    /// 0x02f8
    pub zcull_subregion_allocation: ZCullSubregionAllocation,
    /// 0x02fc
    pub zcull_subregion_algorithm: ZCullSubregionAlgorithm,
    /// 0x0300
    pub ps_output_sample_mask_usage: PixelShaderOutputSampleMaskUsage,
    /// 0x0304
    pub draw_zero_index: u32,
    /// 0x0308
    pub l1_configuration: L1Configuration,
    /// 0x030c
    pub render_enable_control_load_const_buffer: u32,
    /// 0x0310
    pub spa_version: SPAVersion,
    /// 0x0314
    pub ieee_clean_update: u32,
    /// 0x0318
    pub snap_grid: SnapGrid,
    /// 0x0320
    pub tessellation: Tessellation,
    /// 0x0360
    pub sub_tiling_perf: SubTilingPerf,
    /// 0x036c
    pub zcull_subregion_report: ZCullSubregionReport,
    /// 0x0374
    pub balanced_primitive_workload: BalancedPrimitiveWorkload,
    /// 0x0378
    pub max_patches_per_batch: u32,
    /// 0x037c
    pub rasterize_enable: u32,
    /// 0x0380
    pub transform_feedback: TransformFeedback,
    /// 0x0740
    pub raster_input: u32,
    /// 0x0744
    pub transform_feedback_enabled: u32,
    /// 0x0748
    pub primitive_restart_topology_change_enable: u32,
    /// 0x074c
    pub alpha_fraction: u32,
    _pad8: [u32; 0x1],
    /// 0x0754
    pub hybrid_aa_control: HybridAntiAliasControl,
    _pad9: [u32; 0x9],
    /// 0x077c
    pub shader_local_memory: ShaderLocalMemory,
    /// 0x07a4
    pub color_zero_bandwidth_clear: u32,
    /// 0x07a8
    pub z_zero_bandwidth_clear: u32,
    /// 0x07ac
    pub isbe_save_restore_program_offset: u32,
    _pad10: [u32; 0x4],
    /// 0x07c0
    pub zcull_region: ZCullRegion,
    /// 0x07f8
    pub zeta_read_only: ZetaReadOnly,
    _pad11: [u32; 0x1],
    /// 0x0800
    pub rt: [RenderTargetConfig; NUM_RENDER_TARGETS],
    /// 0x0a00
    pub viewport_transform: [ViewportTransform; NUM_VIEWPORTS],
    /// 0x0c00
    pub viewports: [Viewport; NUM_VIEWPORTS],
    /// 0x0d00
    pub windows: [Window; 8],
    /// 0x0d40
    pub clip_id_extent: [ClipIdExtent; 4],
    /// 0x0d60
    pub max_geometry_instances_per_task: u32,
    /// 0x0d64
    pub visible_call_limit: VisibleCallLimit,
    /// 0x0d68
    pub statistics_count: StatisticsCounter,
    /// 0x0d6c
    pub clear_rect: ClearRect,
    /// 0x0d74
    pub vertex_buffer: VertexBuffer,
    /// 0x0d7c
    pub depth_mode: DepthMode,
    /// 0x0d80
    pub clear_color: [f32; 4],
    /// 0x0d90
    pub clear_depth: f32,
    /// 0x0d94
    pub shader_cache_icache_prefetch: u32,
    /// 0x0d98
    pub force_transition_to_beta: u32,
    /// 0x0d9c
    pub reduce_colour_thresholds: u32,
    /// 0x0da0
    pub clear_stencil: i32,
    /// 0x0da4
    pub invalidate_shader_cache_no_wfi: InvalidateShaderCacheNoWFI,
    /// 0x0da8
    pub zcull_serialization: ZCullSerialization,
    /// 0x0dac
    pub polygon_mode_front: PolygonMode,
    /// 0x0db0
    pub polygon_mode_back: PolygonMode,
    /// 0x0db4
    pub polygon_smooth: u32,
    /// 0x0db8
    pub zeta_mark_clean_ieee: u32,
    /// 0x0dbc
    pub zcull_dir_format: ZCullDirFormat,
    /// 0x0dc0
    pub polygon_offset_point_enable: u32,
    /// 0x0dc4
    pub polygon_offset_line_enable: u32,
    /// 0x0dc8
    pub polygon_offset_fill_enable: u32,
    /// 0x0dcc
    pub patch_vertices: u32,
    /// 0x0dd0
    pub iterated_blend: IteratedBlend,
    /// 0x0dd8
    pub zcull_criteria: ZCullCriterion,
    _pad12: [u32; 0x1],
    /// 0x0de0
    pub fragment_barrier: u32,
    /// 0x0de4
    pub sm_timeout: u32,
    /// 0x0de8
    pub primitive_restart_array: u32,
    _pad13: [u32; 0x1],
    /// 0x0df0
    pub load_iterated_blend: LoadIteratedBlend,
    /// 0x0df8
    pub window_offset_x: u32,
    /// 0x0dfc
    pub window_offset_y: u32,
    /// 0x0e00
    pub scissor_test: [ScissorTest; NUM_VIEWPORTS],
    _pad14: [u32; 0x4],
    /// 0x0f10
    pub select_texture_headers: u32,
    /// 0x0f14
    pub vpc_perf: VPCPerf,
    /// 0x0f18
    pub pm_local_trigger: u32,
    /// 0x0f1c
    pub post_z_pixel_imask: u32,
    _pad15: [u32; 0x8],
    /// 0x0f40
    pub const_color_rendering: ConstantColorRendering,
    /// 0x0f54
    pub stencil_back_ref: u32,
    /// 0x0f58
    pub stencil_back_mask: u32,
    /// 0x0f5c
    pub stencil_back_func_mask: u32,
    _pad16: [u32; 0x5],
    /// 0x0f74
    pub invalidate_texture_data_cache: u32,
    _pad17: [u32; 0x1],
    /// 0x0f7c
    pub tiled_cache_barrier: u32,
    _pad18: [u32; 0x1],
    /// 0x0f84
    pub vertex_stream_substitute: VertexStreamSubstitute,
    /// 0x0f8c
    pub line_mode_clip_generated_edge_do_not_draw: u32,
    /// 0x0f90
    pub color_mask_common: u32,
    _pad19: [u32; 0x1],
    /// 0x0f98
    pub vtg_warp_watermarks: VTGWarpWatermarks,
    /// 0x0f9c
    pub depth_bounds: [f32; 2],
    /// 0x0fa4
    pub sample_mask_target: sample_mask::Target,
    /// 0x0fac
    pub color_target_mrt_enable: u32,
    /// 0x0fb0
    pub non_multisampled_z: NonMultisampledZ,
    /// 0x0fb4
    pub tir_mode: TIRMode,
    /// 0x0fb8
    pub anti_alias_raster: AntiAliasRaster,
    /// 0x0fbc
    pub sample_mask_pos: sample_mask::Pos,
    /// 0x0fcc
    pub surface_clip_id_memory: SurfaceClipIDMemory,
    /// 0x0fd4
    pub tir_modulation: TIRModulation,
    /// 0x0fdc
    pub blend_control_allow_float_pixel_kills: u32,
    /// 0x0fe0
    pub zeta: Zeta,
    /// 0x0ff4
    pub surface_clip: SurfaceClip,
    /// 0x0ffc
    pub tiled_cache_treat_heavy_as_light: u32,
    /// 0x1000
    pub l2_cache_vaf: L2CacheVAFRequests,
    /// 0x1004
    pub viewport_multicast: ViewportMulticast,
    /// 0x1008
    pub tessellation_cut_height: u32,
    /// 0x100c
    pub max_gs_instances_per_task: u32,
    /// 0x1010
    pub max_gs_output_vertices_per_task: u32,
    /// 0x1014
    pub reserved_sw_method0: u32,
    /// 0x1018
    pub gs_output_cb_storage_multiplier: u32,
    /// 0x101c
    pub beta_cb_storage_constant: u32,
    /// 0x1020
    pub ti_output_cb_storage_multiplier: u32,
    /// 0x1024
    pub alpha_cb_storage_constraint: u32,
    /// 0x1028
    pub reserved_sw_method1: u32,
    /// 0x102c
    pub reserved_sw_method2: u32,
    /// 0x1030
    pub tir_modulation_coeff: [TIRModulationCoeff; 5],
    /// 0x1044
    pub spare_nop: [u32; 15],
    /// 0x1080
    pub draw_texture: DrawTexture,
    /// 0x10b0
    pub reserved_sw_method3_to_7: [u32; 7],
    /// 0x10cc
    pub reduce_color_thresholds_unorm8: ReduceColorThreshold,
    /// 0x10d0
    pub reserved_sw_method10_to_13: [u32; 4],
    /// 0x10e0
    pub reduce_color_thresholds_unorm10: ReduceColorThreshold,
    /// 0x10e4
    pub reduce_color_thresholds_unorm16: ReduceColorThreshold,
    /// 0x10e8
    pub reduce_color_thresholds_fp11: ReduceColorThreshold,
    /// 0x10ec
    pub reduce_color_thresholds_fp16: ReduceColorThreshold,
    /// 0x10f0
    pub reduce_color_thresholds_srgb8: ReduceColorThreshold,
    /// 0x10f4
    pub unbind_all_constant_buffers: u32,
    /// 0x10f8
    pub clear_control: ClearControl,
    /// 0x10fc
    pub l2_cache_rop_non_interlocked_reads: L2CacheRopNonInterlockedReads,
    /// 0x1100
    pub reserved_sw_method14: u32,
    /// 0x1104
    pub reserved_sw_method15: u32,
    _pad20: [u32; 0x1],
    /// 0x110c
    pub no_operation_data_high: u32,
    /// 0x1110
    pub depth_bias_control: u32,
    /// 0x1114
    pub pm_trigger_end: u32,
    /// 0x1118
    pub vertex_id_base: u32,
    /// 0x111c
    pub stencil_compression_enabled: u32,
    /// 0x1120
    pub vertex_output_attribute_skip_masks: VertexOutputAttributeSkipMasks,
    /// 0x1130
    pub tir_control: TIRControl,
    /// 0x1134
    pub mutable_method_treat_mutable_as_heavy: u32,
    /// 0x1138
    pub post_ps_use_pre_ps_coverage: u32,
    /// 0x113c
    pub fill_via_triangle_mode: FillViaTriangleMode,
    /// 0x1140
    pub blend_per_format_snorm8_unorm16_snorm16_enabled: u32,
    /// 0x1144
    pub flush_pending_writes_sm_gloal_store: u32,
    /// 0x1148
    pub conservative_raster_enable: u32,
    _pad21: [u32; 0x5],
    /// 0x1160
    pub vertex_attrib_format: [VertexAttribute; NUM_VERTEX_ATTRIBUTES],
    /// 0x11e0
    pub multisample_sample_locations: [MsaaSampleLocation; 4],
    /// 0x11f0
    pub offset_render_target_index_by_viewport_index: u32,
    /// 0x11f4
    pub force_heavy_method_sync: u32,
    /// 0x11f8
    pub multisample_coverage_to_color: MultisampleCoverageToColor,
    /// 0x11fc
    pub decompress_zeta_surface: DecompressZetaSurface,
    _pad22: [u32; 0x2],
    /// 0x1208
    pub zeta_sparse: ZetaSparse,
    /// 0x120c
    pub invalidate_sampler_cache: u32,
    /// 0x1210
    pub invalidate_texture_header_cache: u32,
    /// 0x1214
    pub vertex_array_instance_first: VertexArray,
    /// 0x1218
    pub vertex_array_instance_subsequent: VertexArray,
    /// 0x121c
    pub rt_control: RtControl,
    /// 0x1220
    pub compression_threshold_samples: CompressionThresholdSamples,
    /// 0x1224
    pub ps_interlock_control: PixelShaderInterlockControl,
    /// 0x1228
    pub zeta_size: ZetaSize,
    /// 0x1234
    pub sampler_binding: SamplerBinding,
    _pad23: [u32; 0x1],
    /// 0x123c
    pub draw_auto_byte_count: u32,
    /// 0x1240
    pub post_vtg_shader_attrib_skip_mask: [u32; 8],
    /// 0x1260
    pub ps_ticket_dispenser_value: PsTicketDispenserValue,
    _pad24: [u32; 0x7],
    /// 0x1280
    pub circular_buffer_size: u32,
    /// 0x1284
    pub vtg_register_watermarks: RegisterWatermarks,
    /// 0x1288
    pub invalidate_texture_cache_no_wfi: InvalidateTextureDataCacheNoWfi,
    _pad25: [u32; 0x1],
    /// 0x1290
    pub l2_cache_rop_interlocked_reads: L2CacheRopNonInterlockedReads,
    _pad26: [u32; 0x4],
    /// 0x12a4
    pub primitive_restart_topology_change_index: u32,
    _pad27: [u32; 0x8],
    /// 0x12c8
    pub zcull_region_enable: ZCullRegionEnable,
    /// 0x12cc
    pub depth_test_enable: u32,
    /// 0x12d0
    pub fill_mode: FillMode,
    /// 0x12d4
    pub shade_mode: ShadeMode,
    /// 0x12d8
    pub l2_cache_rop_non_interlocked_writes: L2CacheRopNonInterlockedReads,
    /// 0x12dc
    pub l2_cache_rop_interlocked_writes: L2CacheRopNonInterlockedReads,
    /// 0x12e0
    pub alpha_to_coverage_dither: AlphaToCoverageDither,
    /// 0x12e4
    pub blend_per_target_enabled: u32,
    /// 0x12e8
    pub depth_write_enabled: u32,
    /// 0x12ec
    pub alpha_test_enabled: u32,
    _pad28: [u32; 0x4],
    /// 0x1300
    pub inline_index_4x8: InlineIndex4x8,
    /// 0x1308
    pub d3d_cull_mode: D3DCullMode,
    /// 0x130c
    pub depth_test_func: ComparisonOp,
    /// 0x1310
    pub alpha_test_ref: f32,
    /// 0x1314
    pub alpha_test_func: ComparisonOp,
    /// 0x1318
    pub draw_auto_stride: u32,
    /// 0x131c
    pub blend_color: BlendColor,
    _pad29: [u32; 0x1],
    /// 0x1330
    pub invalidate_sampler_cache_lines: InvalidateCacheLines,
    /// 0x1334
    pub invalidate_texture_header_cache_lines: InvalidateCacheLines,
    /// 0x1338
    pub invalidate_texture_data_cache_lines: InvalidateCacheLines,
    /// 0x133c
    pub blend: Blend,
    /// 0x1380
    pub stencil_enable: u32,
    /// 0x1384
    pub stencil_front_op: StencilOp,
    /// 0x1394
    pub stencil_front_ref: u32,
    /// 0x1398
    pub stencil_front_func_mask: u32,
    /// 0x139c
    pub stencil_front_mask: u32,
    _pad30: [u32; 0x1],
    /// 0x13a4
    pub draw_auto_start_byte_count: u32,
    /// 0x13a8
    pub frag_color_clamp: PsSaturate,
    /// 0x13ac
    pub window_origin: WindowOrigin,
    /// 0x13b0
    pub line_width_smooth: f32,
    /// 0x13b4
    pub line_width_aliased: f32,
    _pad31: [u32; 0x18],
    /// 0x1418
    pub line_override_multisample: u32,
    _pad32: [u32; 0x1],
    /// 0x1420
    pub alpha_hysteresis_rounds: u32,
    /// 0x1424
    pub invalidate_sampler_cache_no_wfi: InvalidateCacheLines,
    /// 0x1428
    pub invalidate_texture_header_cache_no_wfi: InvalidateCacheLines,
    _pad33: [u32; 0x2],
    /// 0x1434
    pub global_base_vertex_index: u32,
    /// 0x1438
    pub global_base_instance_index: u32,
    _pad34: [u32; 0x5],
    /// 0x1450
    pub ps_warp_watermarks: RegisterWatermarks,
    /// 0x1454
    pub ps_register_watermarks: RegisterWatermarks,
    _pad35: [u32; 0x3],
    /// 0x1464
    pub store_zcull: u32,
    _pad36: [u32; 0x6],
    /// 0x1480
    pub iterated_blend_constants: [IteratedBlendConstants; NUM_RENDER_TARGETS],
    /// 0x1500
    pub load_zcull: u32,
    /// 0x1504
    pub surface_clip_id_height: u32,
    /// 0x1508
    pub surface_clip_id_clear_rect: Window,
    /// 0x1510
    pub user_clip_enable: user_clip::Enable,
    /// 0x1514
    pub zpass_pixel_count_enable: u32,
    /// 0x1518
    pub point_size: f32,
    /// 0x151c
    pub zcull_stats_enable: u32,
    /// 0x1520
    pub point_sprite_enable: u32,
    _pad37: [u32; 0x1],
    /// 0x1528
    pub shader_exceptions_enable: u32,
    _pad38: [u32; 0x1],
    /// 0x1530
    pub clear_report_value: ClearReport,
    /// 0x1534
    pub anti_alias_enable: u32,
    /// 0x1538
    pub zeta_enable: u32,
    /// 0x153c
    pub anti_alias_alpha_control: AntiAliasAlphaControl,
    _pad39: [u32; 0x4],
    /// 0x1550
    pub render_enable: RenderEnable,
    /// 0x155c
    pub tex_sampler: TexSampler,
    _pad40: [u32; 0x1],
    /// 0x156c
    pub slope_scale_depth_bias: f32,
    /// 0x1570
    pub line_anti_alias_enable: u32,
    /// 0x1574
    pub tex_header: TexHeader,
    _pad41: [u32; 0x4],
    /// 0x1590
    pub active_zcull_region_id: u32,
    /// 0x1594
    pub stencil_two_side_enable: u32,
    /// 0x1598
    pub stencil_back_op: StencilOp,
    _pad42: [u32; 0x4],
    /// 0x15b8
    pub framebuffer_srgb: u32,
    /// 0x15bc
    pub depth_bias: f32,
    _pad43: [u32; 0x2],
    /// 0x15c8
    pub zcull_region_format: ZCullRegionFormat,
    /// 0x15cc
    pub rt_layer: RtLayer,
    /// 0x15d0
    pub anti_alias_samples_mode: MsaaMode,
    _pad44: [u32; 0x4],
    /// 0x15e4
    pub edge_flag: u32,
    /// 0x15e8
    pub draw_inline_index: u32,
    /// 0x15ec
    pub inline_index_2x16: InlineIndex2x16,
    /// 0x15f4
    pub vertex_global_base_offset: VertexGlobalBaseOffset,
    /// 0x15fc
    pub zcull_region_pixel_offset: ZCullRegionPixelOffset,
    /// 0x1604
    pub point_sprite: PointSprite,
    /// 0x1608
    pub program_region: ProgramRegion,
    /// 0x1610
    pub default_attributes: DefaultAttributes,
    /// 0x1614
    pub draw: Draw,
    /// 0x161c
    pub vertex_id_copy: VertexIdCopy,
    /// 0x1620
    pub add_to_primitive_id: u32,
    /// 0x1624
    pub load_to_primitive_id: u32,
    _pad45: [u32; 0x1],
    /// 0x162c
    pub shader_based_cull: ShaderBasedCull,
    _pad46: [u32; 0x2],
    /// 0x1638
    pub class_version: ClassVersion,
    _pad47: [u32; 0x2],
    /// 0x1644
    pub primitive_restart: PrimitiveRestart,
    /// 0x164c
    pub output_vertex_id: OutputVertexId,
    _pad48: [u32; 0x2],
    /// 0x1658
    pub anti_alias_point_enable: u32,
    /// 0x165c
    pub point_center_mode: PointCenterMode,
    _pad49: [u32; 0x2],
    /// 0x1668
    pub line_smooth_params: LineSmoothParams,
    /// 0x166c
    pub line_stipple_enable: u32,
    /// 0x1670
    pub line_smooth_edge_table: [LineSmoothEdgeTable; 4],
    /// 0x1680
    pub line_stipple_params: LineStippleParams,
    /// 0x1684
    pub provoking_vertex: ProvokingVertex,
    /// 0x1688
    pub two_sided_light_enabled: u32,
    /// 0x168c
    pub polygon_stipple_enabled: u32,
    /// 0x1690
    pub shader_control: ShaderControl,
    _pad50: [u32; 0x3],
    /// 0x16a0
    pub class_version_check: ClassVersion,
    /// 0x16a4
    pub sph_version: SphVersion,
    /// 0x16a8
    pub sph_version_check: SphVersion,
    _pad51: [u32; 0x2],
    /// 0x16b4
    pub alpha_to_coverage_override: AlphaToCoverageOverride,
    _pad52: [u32; 0x12],
    /// 0x1700
    pub polygon_stipple_pattern: [u32; 32],
    _pad53: [u32; 0x4],
    /// 0x1790
    pub aam_version: AamVersion,
    /// 0x1794
    pub aam_version_check: AamVersion,
    _pad54: [u32; 0x1],
    /// 0x179c
    pub zeta_layer_offset: u32,
    _pad55: [u32; 0xa],
    /// 0x17c8
    pub index_buffer: IndexBuffer,
    /// 0x17e4
    pub index_buffer32_first: IndexBufferSmall,
    /// 0x17e8
    pub index_buffer16_first: IndexBufferSmall,
    /// 0x17ec
    pub index_buffer8_first: IndexBufferSmall,
    /// 0x17f0
    pub index_buffer32_subsequent: IndexBufferSmall,
    /// 0x17f4
    pub index_buffer16_subsequent: IndexBufferSmall,
    /// 0x17f8
    pub index_buffer8_subsequent: IndexBufferSmall,
    _pad56: [u32; 0x20],
    /// 0x187c
    pub depth_bias_clamp: f32,
    /// 0x1880
    pub vertex_stream_instances: VertexStreamInstances,
    _pad57: [u32; 0x4],
    /// 0x1910
    pub point_size_attribute: AttributePointSize,
    _pad58: [u32; 0x1],
    /// 0x1918
    pub gl_cull_test_enabled: u32,
    /// 0x191c
    pub gl_front_face: FrontFace,
    /// 0x1920
    pub gl_cull_face: CullFace,
    /// 0x1924
    pub viewport_pixel_center: viewport::PixelCenter,
    _pad59: [u32; 0x1],
    /// 0x192c
    pub viewport_scale_offset_enabled: u32,
    _pad60: [u32; 0x3],
    /// 0x193c
    pub viewport_clip_control: ViewportClipControl,
    /// 0x1940
    pub user_clip_op: user_clip::Op,
    /// 0x1944
    pub render_enable_override: render_enable::Override,
    /// 0x1948
    pub primitive_topology_control: PrimitiveTopologyControl,
    /// 0x194c
    pub window_clip_enable: WindowClip,
    _pad61: [u32; 0x1],
    /// 0x1958
    pub invalidate_zcull: InvalidateZCull,
    _pad62: [u32; 0x3],
    /// 0x1968
    pub zcull: ZCull,
    /// 0x1970
    pub topology_override: PrimitiveTopologyOverride,
    _pad63: [u32; 0x1],
    /// 0x1978
    pub zcull_sync: u32,
    /// 0x197c
    pub clip_id_test_enable: u32,
    /// 0x1980
    pub surface_clip_id_width: u32,
    /// 0x1984
    pub clip_id: u32,
    _pad64: [u32; 0xd],
    /// 0x19bc
    pub depth_bounds_enable: u32,
    /// 0x19c0
    pub blend_float_zero_times_anything_is_zero: u32,
    /// 0x19c4
    pub logic_op: LogicOp,
    /// 0x19cc
    pub z_compression_enable: u32,
    /// 0x19d0
    pub clear_surface: ClearSurface,
    /// 0x19d4
    pub clear_clip_id_surface: u32,
    _pad65: [u32; 0x2],
    /// 0x19e0
    pub color_compression_enable: [u32; NUM_RENDER_TARGETS],
    /// 0x1a00
    pub color_mask: [ColorMask; NUM_RENDER_TARGETS],
    _pad66: [u32; 0x3],
    /// 0x1a2c
    pub pipe_nop: u32,
    /// 0x1a30
    pub spare: [u32; 4],
    _pad67: [u32; 0x30],
    /// 0x1b00
    pub report_semaphore: ReportSemaphore,
    _pad68: [u32; 0x3c],
    /// 0x1c00
    pub vertex_streams: [VertexStream; NUM_VERTEX_ARRAYS],
    /// 0x1e00
    pub blend_per_target: [BlendPerTarget; NUM_RENDER_TARGETS],
    /// 0x1f00
    pub vertex_stream_limits: [VertexStreamLimit; NUM_VERTEX_ARRAYS],
    /// 0x2000
    pub pipelines: [Pipeline; MAX_SHADER_PROGRAM],
    _pad69: [u32; 0x60],
    /// 0x2300
    pub falcon: [u32; 32],
    /// 0x2380
    pub const_buffer: ConstantBuffer,
    _pad70: [u32; 0xc],
    /// 0x2400
    pub bind_groups: [BindGroup; MAX_SHADER_STAGE],
    _pad71: [u32; 0x58],
    /// 0x2600
    pub color_clamp_enable: u32,
    _pad72: [u32; 0x1],
    /// 0x2608
    pub bindless_texture_const_buffer_slot: u32,
    /// 0x260c
    pub trap_handler: u32,
    _pad73: [u32; 0x7c],
    /// 0x2800
    pub stream_out_layout: [[StreamOutLayout; 32]; NUM_TRANSFORM_FEEDBACK_BUFFERS],
    _pad74: [u32; 0x24f],
    /// 0x333c
    pub shader_performance: ShaderPerformance,
    _pad75: [u32; 0x6],
    /// 0x3400
    pub shadow_scratch: [u32; 0x100],
}
/// `MAXWELL3D_REG_INDEX` of each field: its method number.
pub mod reg_index {
    pub const OBJECT_ID: usize = 0x0;
    pub const NOP: usize = 0x40;
    pub const NOTIFY: usize = 0x41;
    pub const WAIT_FOR_IDLE: usize = 0x44;
    pub const LOAD_MME: usize = 0x45;
    pub const SHADOW_RAM_CONTROL: usize = 0x49;
    pub const PEER: usize = 0x4a;
    pub const GLOBAL_RENDER: usize = 0x4c;
    pub const GO_IDLE: usize = 0x4f;
    pub const TRIGGER: usize = 0x50;
    pub const TRIGGER_WFI: usize = 0x51;
    pub const INSTRUMENTATION_METHOD_HEADER: usize = 0x54;
    pub const INSTRUMENTATION_METHOD_DATA: usize = 0x55;
    pub const UPLOAD: usize = 0x60;
    pub const LAUNCH_DMA: usize = 0x6c;
    pub const INLINE_DATA: usize = 0x6d;
    pub const I2M: usize = 0x77;
    pub const RUN_DS_NOW: usize = 0x80;
    pub const OPPORTUNISTIC_EARLY_Z: usize = 0x81;
    pub const ALIASED_LINE_WIDTH_ENABLED: usize = 0x83;
    pub const MANDATED_EARLY_Z: usize = 0x84;
    pub const GS_DM_FIFO: usize = 0x85;
    pub const L2_CACHE_CONTROL: usize = 0x86;
    pub const INVALIDATE_SHADER_CACHE: usize = 0x87;
    pub const INLINE_DRAW: usize = 0x98;
    pub const SYNC_INFO: usize = 0xb2;
    pub const PRIM_CIRCULAR_BUFFER_THROTTLE: usize = 0xb4;
    pub const FLUSH_INVALIDATE_ROP_MINI_CACHE: usize = 0xb5;
    pub const SURFACE_CLIP_BLOCK_ID: usize = 0xb6;
    pub const ALPHA_CIRCULAR_BUFFER_SIZE: usize = 0xb7;
    pub const DECOMPRESS_SURFACE: usize = 0xb8;
    pub const ZCULL_ROP_BYPASS: usize = 0xb9;
    pub const ZCULL_SUBREGION: usize = 0xba;
    pub const RASTER_BOUNDING_BOX: usize = 0xbb;
    pub const PEER_SEMAPHORE_RELEASE: usize = 0xbc;
    pub const ITERATED_BLEND_OPTIMIZATION: usize = 0xbd;
    pub const ZCULL_SUBREGION_ALLOCATION: usize = 0xbe;
    pub const ZCULL_SUBREGION_ALGORITHM: usize = 0xbf;
    pub const PS_OUTPUT_SAMPLE_MASK_USAGE: usize = 0xc0;
    pub const DRAW_ZERO_INDEX: usize = 0xc1;
    pub const L1_CONFIGURATION: usize = 0xc2;
    pub const RENDER_ENABLE_CONTROL_LOAD_CONST_BUFFER: usize = 0xc3;
    pub const SPA_VERSION: usize = 0xc4;
    pub const IEEE_CLEAN_UPDATE: usize = 0xc5;
    pub const SNAP_GRID: usize = 0xc6;
    pub const TESSELLATION: usize = 0xc8;
    pub const SUB_TILING_PERF: usize = 0xd8;
    pub const ZCULL_SUBREGION_REPORT: usize = 0xdb;
    pub const BALANCED_PRIMITIVE_WORKLOAD: usize = 0xdd;
    pub const MAX_PATCHES_PER_BATCH: usize = 0xde;
    pub const RASTERIZE_ENABLE: usize = 0xdf;
    pub const TRANSFORM_FEEDBACK: usize = 0xe0;
    pub const RASTER_INPUT: usize = 0x1d0;
    pub const TRANSFORM_FEEDBACK_ENABLED: usize = 0x1d1;
    pub const PRIMITIVE_RESTART_TOPOLOGY_CHANGE_ENABLE: usize = 0x1d2;
    pub const ALPHA_FRACTION: usize = 0x1d3;
    pub const HYBRID_AA_CONTROL: usize = 0x1d5;
    pub const SHADER_LOCAL_MEMORY: usize = 0x1df;
    pub const COLOR_ZERO_BANDWIDTH_CLEAR: usize = 0x1e9;
    pub const Z_ZERO_BANDWIDTH_CLEAR: usize = 0x1ea;
    pub const ISBE_SAVE_RESTORE_PROGRAM_OFFSET: usize = 0x1eb;
    pub const ZCULL_REGION: usize = 0x1f0;
    pub const ZETA_READ_ONLY: usize = 0x1fe;
    pub const RT: usize = 0x200;
    pub const VIEWPORT_TRANSFORM: usize = 0x280;
    pub const VIEWPORTS: usize = 0x300;
    pub const WINDOWS: usize = 0x340;
    pub const CLIP_ID_EXTENT: usize = 0x350;
    pub const MAX_GEOMETRY_INSTANCES_PER_TASK: usize = 0x358;
    pub const VISIBLE_CALL_LIMIT: usize = 0x359;
    pub const STATISTICS_COUNT: usize = 0x35a;
    pub const CLEAR_RECT: usize = 0x35b;
    pub const VERTEX_BUFFER: usize = 0x35d;
    pub const DEPTH_MODE: usize = 0x35f;
    pub const CLEAR_COLOR: usize = 0x360;
    pub const CLEAR_DEPTH: usize = 0x364;
    pub const SHADER_CACHE_ICACHE_PREFETCH: usize = 0x365;
    pub const FORCE_TRANSITION_TO_BETA: usize = 0x366;
    pub const REDUCE_COLOUR_THRESHOLDS: usize = 0x367;
    pub const CLEAR_STENCIL: usize = 0x368;
    pub const INVALIDATE_SHADER_CACHE_NO_WFI: usize = 0x369;
    pub const ZCULL_SERIALIZATION: usize = 0x36a;
    pub const POLYGON_MODE_FRONT: usize = 0x36b;
    pub const POLYGON_MODE_BACK: usize = 0x36c;
    pub const POLYGON_SMOOTH: usize = 0x36d;
    pub const ZETA_MARK_CLEAN_IEEE: usize = 0x36e;
    pub const ZCULL_DIR_FORMAT: usize = 0x36f;
    pub const POLYGON_OFFSET_POINT_ENABLE: usize = 0x370;
    pub const POLYGON_OFFSET_LINE_ENABLE: usize = 0x371;
    pub const POLYGON_OFFSET_FILL_ENABLE: usize = 0x372;
    pub const PATCH_VERTICES: usize = 0x373;
    pub const ITERATED_BLEND: usize = 0x374;
    pub const ZCULL_CRITERIA: usize = 0x376;
    pub const FRAGMENT_BARRIER: usize = 0x378;
    pub const SM_TIMEOUT: usize = 0x379;
    pub const PRIMITIVE_RESTART_ARRAY: usize = 0x37a;
    pub const LOAD_ITERATED_BLEND: usize = 0x37c;
    pub const WINDOW_OFFSET_X: usize = 0x37e;
    pub const WINDOW_OFFSET_Y: usize = 0x37f;
    pub const SCISSOR_TEST: usize = 0x380;
    pub const SELECT_TEXTURE_HEADERS: usize = 0x3c4;
    pub const VPC_PERF: usize = 0x3c5;
    pub const PM_LOCAL_TRIGGER: usize = 0x3c6;
    pub const POST_Z_PIXEL_IMASK: usize = 0x3c7;
    pub const CONST_COLOR_RENDERING: usize = 0x3d0;
    pub const STENCIL_BACK_REF: usize = 0x3d5;
    pub const STENCIL_BACK_MASK: usize = 0x3d6;
    pub const STENCIL_BACK_FUNC_MASK: usize = 0x3d7;
    pub const INVALIDATE_TEXTURE_DATA_CACHE: usize = 0x3dd;
    pub const TILED_CACHE_BARRIER: usize = 0x3df;
    pub const VERTEX_STREAM_SUBSTITUTE: usize = 0x3e1;
    pub const LINE_MODE_CLIP_GENERATED_EDGE_DO_NOT_DRAW: usize = 0x3e3;
    pub const COLOR_MASK_COMMON: usize = 0x3e4;
    pub const VTG_WARP_WATERMARKS: usize = 0x3e6;
    pub const DEPTH_BOUNDS: usize = 0x3e7;
    pub const SAMPLE_MASK_TARGET: usize = 0x3e9;
    pub const COLOR_TARGET_MRT_ENABLE: usize = 0x3eb;
    pub const NON_MULTISAMPLED_Z: usize = 0x3ec;
    pub const TIR_MODE: usize = 0x3ed;
    pub const ANTI_ALIAS_RASTER: usize = 0x3ee;
    pub const SAMPLE_MASK_POS: usize = 0x3ef;
    pub const SURFACE_CLIP_ID_MEMORY: usize = 0x3f3;
    pub const TIR_MODULATION: usize = 0x3f5;
    pub const BLEND_CONTROL_ALLOW_FLOAT_PIXEL_KILLS: usize = 0x3f7;
    pub const ZETA: usize = 0x3f8;
    pub const SURFACE_CLIP: usize = 0x3fd;
    pub const TILED_CACHE_TREAT_HEAVY_AS_LIGHT: usize = 0x3ff;
    pub const L2_CACHE_VAF: usize = 0x400;
    pub const VIEWPORT_MULTICAST: usize = 0x401;
    pub const TESSELLATION_CUT_HEIGHT: usize = 0x402;
    pub const MAX_GS_INSTANCES_PER_TASK: usize = 0x403;
    pub const MAX_GS_OUTPUT_VERTICES_PER_TASK: usize = 0x404;
    pub const RESERVED_SW_METHOD0: usize = 0x405;
    pub const GS_OUTPUT_CB_STORAGE_MULTIPLIER: usize = 0x406;
    pub const BETA_CB_STORAGE_CONSTANT: usize = 0x407;
    pub const TI_OUTPUT_CB_STORAGE_MULTIPLIER: usize = 0x408;
    pub const ALPHA_CB_STORAGE_CONSTRAINT: usize = 0x409;
    pub const RESERVED_SW_METHOD1: usize = 0x40a;
    pub const RESERVED_SW_METHOD2: usize = 0x40b;
    pub const TIR_MODULATION_COEFF: usize = 0x40c;
    pub const SPARE_NOP: usize = 0x411;
    pub const DRAW_TEXTURE: usize = 0x420;
    pub const RESERVED_SW_METHOD3_TO_7: usize = 0x42c;
    pub const REDUCE_COLOR_THRESHOLDS_UNORM8: usize = 0x433;
    pub const RESERVED_SW_METHOD10_TO_13: usize = 0x434;
    pub const REDUCE_COLOR_THRESHOLDS_UNORM10: usize = 0x438;
    pub const REDUCE_COLOR_THRESHOLDS_UNORM16: usize = 0x439;
    pub const REDUCE_COLOR_THRESHOLDS_FP11: usize = 0x43a;
    pub const REDUCE_COLOR_THRESHOLDS_FP16: usize = 0x43b;
    pub const REDUCE_COLOR_THRESHOLDS_SRGB8: usize = 0x43c;
    pub const UNBIND_ALL_CONSTANT_BUFFERS: usize = 0x43d;
    pub const CLEAR_CONTROL: usize = 0x43e;
    pub const L2_CACHE_ROP_NON_INTERLOCKED_READS: usize = 0x43f;
    pub const RESERVED_SW_METHOD14: usize = 0x440;
    pub const RESERVED_SW_METHOD15: usize = 0x441;
    pub const NO_OPERATION_DATA_HIGH: usize = 0x443;
    pub const DEPTH_BIAS_CONTROL: usize = 0x444;
    pub const PM_TRIGGER_END: usize = 0x445;
    pub const VERTEX_ID_BASE: usize = 0x446;
    pub const STENCIL_COMPRESSION_ENABLED: usize = 0x447;
    pub const VERTEX_OUTPUT_ATTRIBUTE_SKIP_MASKS: usize = 0x448;
    pub const TIR_CONTROL: usize = 0x44c;
    pub const MUTABLE_METHOD_TREAT_MUTABLE_AS_HEAVY: usize = 0x44d;
    pub const POST_PS_USE_PRE_PS_COVERAGE: usize = 0x44e;
    pub const FILL_VIA_TRIANGLE_MODE: usize = 0x44f;
    pub const BLEND_PER_FORMAT_SNORM8_UNORM16_SNORM16_ENABLED: usize = 0x450;
    pub const FLUSH_PENDING_WRITES_SM_GLOAL_STORE: usize = 0x451;
    pub const CONSERVATIVE_RASTER_ENABLE: usize = 0x452;
    pub const VERTEX_ATTRIB_FORMAT: usize = 0x458;
    pub const MULTISAMPLE_SAMPLE_LOCATIONS: usize = 0x478;
    pub const OFFSET_RENDER_TARGET_INDEX_BY_VIEWPORT_INDEX: usize = 0x47c;
    pub const FORCE_HEAVY_METHOD_SYNC: usize = 0x47d;
    pub const MULTISAMPLE_COVERAGE_TO_COLOR: usize = 0x47e;
    pub const DECOMPRESS_ZETA_SURFACE: usize = 0x47f;
    pub const ZETA_SPARSE: usize = 0x482;
    pub const INVALIDATE_SAMPLER_CACHE: usize = 0x483;
    pub const INVALIDATE_TEXTURE_HEADER_CACHE: usize = 0x484;
    pub const VERTEX_ARRAY_INSTANCE_FIRST: usize = 0x485;
    pub const VERTEX_ARRAY_INSTANCE_SUBSEQUENT: usize = 0x486;
    pub const RT_CONTROL: usize = 0x487;
    pub const COMPRESSION_THRESHOLD_SAMPLES: usize = 0x488;
    pub const PS_INTERLOCK_CONTROL: usize = 0x489;
    pub const ZETA_SIZE: usize = 0x48a;
    pub const SAMPLER_BINDING: usize = 0x48d;
    pub const DRAW_AUTO_BYTE_COUNT: usize = 0x48f;
    pub const POST_VTG_SHADER_ATTRIB_SKIP_MASK: usize = 0x490;
    pub const PS_TICKET_DISPENSER_VALUE: usize = 0x498;
    pub const CIRCULAR_BUFFER_SIZE: usize = 0x4a0;
    pub const VTG_REGISTER_WATERMARKS: usize = 0x4a1;
    pub const INVALIDATE_TEXTURE_CACHE_NO_WFI: usize = 0x4a2;
    pub const L2_CACHE_ROP_INTERLOCKED_READS: usize = 0x4a4;
    pub const PRIMITIVE_RESTART_TOPOLOGY_CHANGE_INDEX: usize = 0x4a9;
    pub const ZCULL_REGION_ENABLE: usize = 0x4b2;
    pub const DEPTH_TEST_ENABLE: usize = 0x4b3;
    pub const FILL_MODE: usize = 0x4b4;
    pub const SHADE_MODE: usize = 0x4b5;
    pub const L2_CACHE_ROP_NON_INTERLOCKED_WRITES: usize = 0x4b6;
    pub const L2_CACHE_ROP_INTERLOCKED_WRITES: usize = 0x4b7;
    pub const ALPHA_TO_COVERAGE_DITHER: usize = 0x4b8;
    pub const BLEND_PER_TARGET_ENABLED: usize = 0x4b9;
    pub const DEPTH_WRITE_ENABLED: usize = 0x4ba;
    pub const ALPHA_TEST_ENABLED: usize = 0x4bb;
    pub const INLINE_INDEX_4X8: usize = 0x4c0;
    pub const D3D_CULL_MODE: usize = 0x4c2;
    pub const DEPTH_TEST_FUNC: usize = 0x4c3;
    pub const ALPHA_TEST_REF: usize = 0x4c4;
    pub const ALPHA_TEST_FUNC: usize = 0x4c5;
    pub const DRAW_AUTO_STRIDE: usize = 0x4c6;
    pub const BLEND_COLOR: usize = 0x4c7;
    pub const INVALIDATE_SAMPLER_CACHE_LINES: usize = 0x4cc;
    pub const INVALIDATE_TEXTURE_HEADER_CACHE_LINES: usize = 0x4cd;
    pub const INVALIDATE_TEXTURE_DATA_CACHE_LINES: usize = 0x4ce;
    pub const BLEND: usize = 0x4cf;
    pub const STENCIL_ENABLE: usize = 0x4e0;
    pub const STENCIL_FRONT_OP: usize = 0x4e1;
    pub const STENCIL_FRONT_REF: usize = 0x4e5;
    pub const STENCIL_FRONT_FUNC_MASK: usize = 0x4e6;
    pub const STENCIL_FRONT_MASK: usize = 0x4e7;
    pub const DRAW_AUTO_START_BYTE_COUNT: usize = 0x4e9;
    pub const FRAG_COLOR_CLAMP: usize = 0x4ea;
    pub const WINDOW_ORIGIN: usize = 0x4eb;
    pub const LINE_WIDTH_SMOOTH: usize = 0x4ec;
    pub const LINE_WIDTH_ALIASED: usize = 0x4ed;
    pub const LINE_OVERRIDE_MULTISAMPLE: usize = 0x506;
    pub const ALPHA_HYSTERESIS_ROUNDS: usize = 0x508;
    pub const INVALIDATE_SAMPLER_CACHE_NO_WFI: usize = 0x509;
    pub const INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI: usize = 0x50a;
    pub const GLOBAL_BASE_VERTEX_INDEX: usize = 0x50d;
    pub const GLOBAL_BASE_INSTANCE_INDEX: usize = 0x50e;
    pub const PS_WARP_WATERMARKS: usize = 0x514;
    pub const PS_REGISTER_WATERMARKS: usize = 0x515;
    pub const STORE_ZCULL: usize = 0x519;
    pub const ITERATED_BLEND_CONSTANTS: usize = 0x520;
    pub const LOAD_ZCULL: usize = 0x540;
    pub const SURFACE_CLIP_ID_HEIGHT: usize = 0x541;
    pub const SURFACE_CLIP_ID_CLEAR_RECT: usize = 0x542;
    pub const USER_CLIP_ENABLE: usize = 0x544;
    pub const ZPASS_PIXEL_COUNT_ENABLE: usize = 0x545;
    pub const POINT_SIZE: usize = 0x546;
    pub const ZCULL_STATS_ENABLE: usize = 0x547;
    pub const POINT_SPRITE_ENABLE: usize = 0x548;
    pub const SHADER_EXCEPTIONS_ENABLE: usize = 0x54a;
    pub const CLEAR_REPORT_VALUE: usize = 0x54c;
    pub const ANTI_ALIAS_ENABLE: usize = 0x54d;
    pub const ZETA_ENABLE: usize = 0x54e;
    pub const ANTI_ALIAS_ALPHA_CONTROL: usize = 0x54f;
    pub const RENDER_ENABLE: usize = 0x554;
    pub const TEX_SAMPLER: usize = 0x557;
    pub const SLOPE_SCALE_DEPTH_BIAS: usize = 0x55b;
    pub const LINE_ANTI_ALIAS_ENABLE: usize = 0x55c;
    pub const TEX_HEADER: usize = 0x55d;
    pub const ACTIVE_ZCULL_REGION_ID: usize = 0x564;
    pub const STENCIL_TWO_SIDE_ENABLE: usize = 0x565;
    pub const STENCIL_BACK_OP: usize = 0x566;
    pub const FRAMEBUFFER_SRGB: usize = 0x56e;
    pub const DEPTH_BIAS: usize = 0x56f;
    pub const ZCULL_REGION_FORMAT: usize = 0x572;
    pub const RT_LAYER: usize = 0x573;
    pub const ANTI_ALIAS_SAMPLES_MODE: usize = 0x574;
    pub const EDGE_FLAG: usize = 0x579;
    pub const DRAW_INLINE_INDEX: usize = 0x57a;
    pub const INLINE_INDEX_2X16: usize = 0x57b;
    pub const VERTEX_GLOBAL_BASE_OFFSET: usize = 0x57d;
    pub const ZCULL_REGION_PIXEL_OFFSET: usize = 0x57f;
    pub const POINT_SPRITE: usize = 0x581;
    pub const PROGRAM_REGION: usize = 0x582;
    pub const DEFAULT_ATTRIBUTES: usize = 0x584;
    pub const DRAW: usize = 0x585;
    pub const VERTEX_ID_COPY: usize = 0x587;
    pub const ADD_TO_PRIMITIVE_ID: usize = 0x588;
    pub const LOAD_TO_PRIMITIVE_ID: usize = 0x589;
    pub const SHADER_BASED_CULL: usize = 0x58b;
    pub const CLASS_VERSION: usize = 0x58e;
    pub const PRIMITIVE_RESTART: usize = 0x591;
    pub const OUTPUT_VERTEX_ID: usize = 0x593;
    pub const ANTI_ALIAS_POINT_ENABLE: usize = 0x596;
    pub const POINT_CENTER_MODE: usize = 0x597;
    pub const LINE_SMOOTH_PARAMS: usize = 0x59a;
    pub const LINE_STIPPLE_ENABLE: usize = 0x59b;
    pub const LINE_SMOOTH_EDGE_TABLE: usize = 0x59c;
    pub const LINE_STIPPLE_PARAMS: usize = 0x5a0;
    pub const PROVOKING_VERTEX: usize = 0x5a1;
    pub const TWO_SIDED_LIGHT_ENABLED: usize = 0x5a2;
    pub const POLYGON_STIPPLE_ENABLED: usize = 0x5a3;
    pub const SHADER_CONTROL: usize = 0x5a4;
    pub const CLASS_VERSION_CHECK: usize = 0x5a8;
    pub const SPH_VERSION: usize = 0x5a9;
    pub const SPH_VERSION_CHECK: usize = 0x5aa;
    pub const ALPHA_TO_COVERAGE_OVERRIDE: usize = 0x5ad;
    pub const POLYGON_STIPPLE_PATTERN: usize = 0x5c0;
    pub const AAM_VERSION: usize = 0x5e4;
    pub const AAM_VERSION_CHECK: usize = 0x5e5;
    pub const ZETA_LAYER_OFFSET: usize = 0x5e7;
    pub const INDEX_BUFFER: usize = 0x5f2;
    pub const INDEX_BUFFER32_FIRST: usize = 0x5f9;
    pub const INDEX_BUFFER16_FIRST: usize = 0x5fa;
    pub const INDEX_BUFFER8_FIRST: usize = 0x5fb;
    pub const INDEX_BUFFER32_SUBSEQUENT: usize = 0x5fc;
    pub const INDEX_BUFFER16_SUBSEQUENT: usize = 0x5fd;
    pub const INDEX_BUFFER8_SUBSEQUENT: usize = 0x5fe;
    pub const DEPTH_BIAS_CLAMP: usize = 0x61f;
    pub const VERTEX_STREAM_INSTANCES: usize = 0x620;
    pub const POINT_SIZE_ATTRIBUTE: usize = 0x644;
    pub const GL_CULL_TEST_ENABLED: usize = 0x646;
    pub const GL_FRONT_FACE: usize = 0x647;
    pub const GL_CULL_FACE: usize = 0x648;
    pub const VIEWPORT_PIXEL_CENTER: usize = 0x649;
    pub const VIEWPORT_SCALE_OFFSET_ENABLED: usize = 0x64b;
    pub const VIEWPORT_CLIP_CONTROL: usize = 0x64f;
    pub const USER_CLIP_OP: usize = 0x650;
    pub const RENDER_ENABLE_OVERRIDE: usize = 0x651;
    pub const PRIMITIVE_TOPOLOGY_CONTROL: usize = 0x652;
    pub const WINDOW_CLIP_ENABLE: usize = 0x653;
    pub const INVALIDATE_ZCULL: usize = 0x656;
    pub const ZCULL: usize = 0x65a;
    pub const TOPOLOGY_OVERRIDE: usize = 0x65c;
    pub const ZCULL_SYNC: usize = 0x65e;
    pub const CLIP_ID_TEST_ENABLE: usize = 0x65f;
    pub const SURFACE_CLIP_ID_WIDTH: usize = 0x660;
    pub const CLIP_ID: usize = 0x661;
    pub const DEPTH_BOUNDS_ENABLE: usize = 0x66f;
    pub const BLEND_FLOAT_ZERO_TIMES_ANYTHING_IS_ZERO: usize = 0x670;
    pub const LOGIC_OP: usize = 0x671;
    pub const Z_COMPRESSION_ENABLE: usize = 0x673;
    pub const CLEAR_SURFACE: usize = 0x674;
    pub const CLEAR_CLIP_ID_SURFACE: usize = 0x675;
    pub const COLOR_COMPRESSION_ENABLE: usize = 0x678;
    pub const COLOR_MASK: usize = 0x680;
    pub const PIPE_NOP: usize = 0x68b;
    pub const SPARE: usize = 0x68c;
    pub const REPORT_SEMAPHORE: usize = 0x6c0;
    pub const VERTEX_STREAMS: usize = 0x700;
    pub const BLEND_PER_TARGET: usize = 0x780;
    pub const VERTEX_STREAM_LIMITS: usize = 0x7c0;
    pub const PIPELINES: usize = 0x800;
    pub const FALCON: usize = 0x8c0;
    pub const CONST_BUFFER: usize = 0x8e0;
    pub const BIND_GROUPS: usize = 0x900;
    pub const COLOR_CLAMP_ENABLE: usize = 0x980;
    pub const BINDLESS_TEXTURE_CONST_BUFFER_SLOT: usize = 0x982;
    pub const TRAP_HANDLER: usize = 0x983;
    pub const STREAM_OUT_LAYOUT: usize = 0xa00;
    pub const SHADER_PERFORMANCE: usize = 0xccf;
    pub const SHADOW_SCRATCH: usize = 0xd00;
}

const _: () = assert!(size_of::<Regs>() == NUM_REGS * 4 && align_of::<Regs>() == 4);

impl OpportunisticEarlyZ {
    pub const fn threshold_value(&self) -> u32 {
        match self.threshold() {
            0 => 0,
            0x1F => 0x1F,
            // Thresholds begin at 0x10 (1 << 4). Threshold is in the range 0x1 to 0x13.
            threshold => 1u32.wrapping_shl(4 + threshold - 1),
        }
    }
}

impl ShaderLocalMemory {
    pub const fn size(&self) -> u64 {
        (self.size_high as u64) << 32 | self.size_low as u64
    }
}

impl VertexAttribute {
    pub fn component_count(&self) -> u32 {
        use vertex_attribute::Size;
        match self.size() {
            Size::Size_R32_G32_B32_A32
            | Size::Size_R16_G16_B16_A16
            | Size::Size_R8_G8_B8_A8
            | Size::Size_X8_B8_G8_R8
            | Size::Size_A2_B10_G10_R10 => 4,
            Size::Size_R32_G32_B32
            | Size::Size_R16_G16_B16
            | Size::Size_R8_G8_B8
            | Size::Size_B10_G11_R11 => 3,
            Size::Size_R32_G32 | Size::Size_R16_G16 | Size::Size_R8_G8 | Size::Size_G8_R8 => 2,
            Size::Size_R32 | Size::Size_R16 | Size::Size_R8 | Size::Size_A8 => 1,
            _ => {
                crate::log::error(format_args!(
                    "VertexAttribute::ComponentCount: size {:?}",
                    self.size()
                ));
                1
            }
        }
    }

    pub fn size_in_bytes(&self) -> u32 {
        use vertex_attribute::Size;
        match self.size() {
            Size::Size_R32_G32_B32_A32 => 16,
            Size::Size_R32_G32_B32 => 12,
            Size::Size_R16_G16_B16_A16 | Size::Size_R32_G32 => 8,
            Size::Size_R16_G16_B16 => 6,
            Size::Size_R8_G8_B8_A8
            | Size::Size_X8_B8_G8_R8
            | Size::Size_R16_G16
            | Size::Size_R32
            | Size::Size_A2_B10_G10_R10
            | Size::Size_B10_G11_R11 => 4,
            Size::Size_R8_G8_B8 => 3,
            Size::Size_R8_G8 | Size::Size_G8_R8 | Size::Size_R16 => 2,
            Size::Size_R8 | Size::Size_A8 => 1,
            _ => {
                crate::log::error(format_args!(
                    "VertexAttribute::SizeInBytes: size {:?}",
                    self.size()
                ));
                1
            }
        }
    }

    pub fn is_normalized(&self) -> bool {
        matches!(self.r#type(), vertex_attribute::Type::SNorm | vertex_attribute::Type::UNorm)
    }

    pub fn is_valid(&self) -> bool {
        self.size() != vertex_attribute::Size::Invalid
    }
}

impl MsaaSampleLocation {
    pub fn location(&self, index: usize) -> (u32, u32) {
        match index {
            0 => (self.x0(), self.y0()),
            1 => (self.x1(), self.y1()),
            2 => (self.x2(), self.y2()),
            3 => (self.x3(), self.y3()),
            _ => {
                crate::log::error(format_args!("MsaaSampleLocation::Location({index})"));
                (0, 0)
            }
        }
    }
}

impl RtControl {
    pub fn map(&self, index: usize) -> u32 {
        let maps = [
            self.target0(),
            self.target1(),
            self.target2(),
            self.target3(),
            self.target4(),
            self.target5(),
            self.target6(),
            self.target7(),
        ];
        maps[index]
    }
}

impl CompressionThresholdSamples {
    pub const fn samples_value(&self) -> u32 {
        if self.samples == 0 { 0 } else { 1u32.wrapping_shl(self.samples - 1) }
    }
}

/// `Common::Rectangle<f32>`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rectangle {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

impl ViewportTransform {
    pub fn get_rect(&self) -> Rectangle {
        Rectangle {
            left: self.get_x(),
            top: self.get_y() + self.get_height(),
            right: self.get_x() + self.get_width(),
            bottom: self.get_y(),
        }
    }
    pub fn get_x(&self) -> f32 {
        std_max(0.0, self.translate_x - self.scale_x.abs())
    }
    pub fn get_y(&self) -> f32 {
        std_max(0.0, self.translate_y - self.scale_y.abs())
    }
    pub fn get_width(&self) -> f32 {
        self.translate_x + self.scale_x.abs() - self.get_x()
    }
    pub fn get_height(&self) -> f32 {
        self.translate_y + self.scale_y.abs() - self.get_y()
    }
}

/// `std::max`: the first one when they cannot be compared.
fn std_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

impl PsSaturate {
    pub const fn any_enabled(&self) -> bool {
        self.raw & 0x1111_1111 != 0
    }
}

impl user_clip::Enable {
    pub const fn any_enabled(&self) -> bool {
        self.raw & 0xff != 0
    }
}

impl IndexBuffer {
    pub fn format_size_in_bytes(&self) -> usize {
        match self.format {
            IndexFormat::UnsignedByte => 1,
            IndexFormat::UnsignedShort => 2,
            IndexFormat::UnsignedInt => 4,
            other => {
                crate::log::error(format_args!("IndexBuffer::FormatSizeInBytes: format {other:?}"));
                1
            }
        }
    }
    /// Adjust the index buffer offset so it points to the first desired index.
    pub fn index_start(&self) -> GPUVAddr {
        self.start_address() + u64::from(self.first) * self.format_size_in_bytes() as u64
    }
}

impl VertexStreamInstances {
    /// Returns whether the vertex array specified by index is supposed to be accessed per instance or not.
    pub const fn is_instancing_enabled(&self, index: usize) -> bool {
        self.is_instanced[index] != 0
    }
}

impl VertexStream {
    pub const fn is_enabled(&self) -> bool {
        self.enable() != 0 && self.address() != 0
    }
}

impl Regs {
    /// `reg_array`.
    #[inline]
    pub fn reg_array(&self) -> &[u32] {
        self.reg_array_fixed()
    }
    /// Fixed-size register array view (eliminates slice bounds checks in safe code).
    #[inline]
    pub fn reg_array_fixed(&self) -> &[u32; NUM_REGS] {
        bytemuck::cast_ref(self)
    }
    /// The same, to write them.
    #[inline]
    pub fn reg_array_mut(&mut self) -> &mut [u32] {
        self.reg_array_fixed_mut()
    }
    /// Fixed-size mutable register array view (eliminates slice bounds checks in safe code).
    #[inline]
    pub fn reg_array_fixed_mut(&mut self) -> &mut [u32; NUM_REGS] {
        bytemuck::cast_mut(self)
    }
    pub fn is_shader_config_enabled(&self, index: usize) -> bool {
        // The VertexB is always enabled.
        index == ShaderType::VertexB.0 as usize || self.pipelines[index].enable() != 0
    }
    pub fn is_shader_config_enabled_type(&self, r#type: ShaderType) -> bool {
        self.is_shader_config_enabled(r#type.0 as usize)
    }
    pub fn is_mesh_enabled(&self) -> bool {
        self.reg_array()[MESH_CONTROL] & 1 != 0
    }
    /// Native C597/C797 use byte counts at 0x600 rather than legacy end addresses.
    pub fn native_vertex_stream_size(&self, index: usize) -> u64 {
        let method = 0x600 / 4 + index * 2;
        let all = self.reg_array();
        u64::from(all[method] & 0xff) << 32 | u64::from(all[method + 1])
    }
}
