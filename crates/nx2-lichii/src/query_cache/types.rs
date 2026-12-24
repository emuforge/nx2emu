//! `video_core/query_cache/types` (.h) of Lichii.
//
// SPDX-License-Identifier: GPL-3.0-or-later

use crate::enum_flags;

enum_flags! {
    pub struct QueryPropertiesFlags: u32 {
        const HAS_TIMEOUT = 1 << 0;
        const IS_A_FENCE = 1 << 1;
        /// The puller's copy of a Switch 2 second-page release into the first page (nx2.h).
        const NX2_MIRROR = 1 << 2;
    }
}

/// This should always be equivalent to maxwell3d Report Semaphore Reports. A number without a name comes from the guest,
/// so this is no Rust enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QueryType(pub u32);

#[allow(non_upper_case_globals)]
impl QueryType {
    /// "None" in docs, but confirmed via hardware to return the payload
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
    // max.
    pub const MaxQueryTypes: Self = Self(32);
}

/// Comparison modes for Host Conditional Rendering
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ComparisonMode {
    False = 0,
    True = 1,
    Conditional = 2,
    IfEqual = 3,
    IfNotEqual = 4,
    MaxComparisonMode,
}

impl ComparisonMode {
    pub fn from_raw(raw: u32) -> Self {
        match raw {
            0 => Self::False,
            1 => Self::True,
            2 => Self::Conditional,
            3 => Self::IfEqual,
            4 => Self::IfNotEqual,
            _ => Self::MaxComparisonMode,
        }
    }
}

/// Reduction ops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ReductionOp {
    RedAdd = 0,
    RedMin = 1,
    RedMax = 2,
    RedInc = 3,
    RedDec = 4,
    RedAnd = 5,
    RedOr = 6,
    RedXor = 7,
    MaxReductionOp,
}
