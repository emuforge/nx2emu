//! `video_core/query_cache/types` (.h) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
#![allow(missing_docs, non_upper_case_globals)]

use std::ops::{BitOr, BitOrAssign};

/// How a query is written. `Nx2Mirror` is the puller's copy of a Switch 2 second-page release into the first page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct QueryPropertiesFlags(pub u32);

impl QueryPropertiesFlags {
    pub const HasTimeout: Self = Self(1 << 0);
    pub const IsAFence: Self = Self(1 << 1);
    pub const Nx2Mirror: Self = Self(1 << 2);
}

impl QueryPropertiesFlags {
    /// `True(flags & other)`.
    #[must_use]
    pub const fn has(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}

impl BitOr for QueryPropertiesFlags {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOrAssign for QueryPropertiesFlags {
    fn bitor_assign(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

/// This should always be equivalent to maxwell3d Report Semaphore Reports. `Payload` is "None" in docs, but confirmed via
/// hardware to return the payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct QueryType(pub u32);

impl QueryType {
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
    pub const MaxQueryTypes: Self = Self(32);
}

/// Comparison modes for Host Conditional Rendering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ComparisonMode(pub u32);

impl ComparisonMode {
    pub const False: Self = Self(0);
    pub const True: Self = Self(1);
    pub const Conditional: Self = Self(2);
    pub const IfEqual: Self = Self(3);
    pub const IfNotEqual: Self = Self(4);
    pub const MaxComparisonMode: Self = Self(5);
}

/// Reduction ops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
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
    pub const MaxReductionOp: Self = Self(8);
}
