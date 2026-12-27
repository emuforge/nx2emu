//! Shader pipeline stage definitions (ported from upstream `stage.h`).

/// Shader execution stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u32)]
pub enum Stage {
    #[default]
    VertexB = 0,
    TessellationControl = 1,
    TessellationEval = 2,
    Geometry = 3,
    Fragment = 4,
    Compute = 5,
    VertexA = 6,
    /// Switch 2 (NVN) task program, bound in the vertex slot while mesh control is enabled.
    Task = 7,
    /// Switch 2 (NVN) mesh program, bound in the tessellation slot while mesh control is enabled.
    Mesh = 8,
}

/// Number of standard graphics + compute stage types (VertexB..=Compute).
pub const MAX_STAGE_TYPES: u32 = 6;

/// Converts a zero-based stage index (`0..=8`) to a [`Stage`].
#[must_use]
pub const fn stage_from_index(index: usize) -> Stage {
    match index {
        0 => Stage::VertexB,
        1 => Stage::TessellationControl,
        2 => Stage::TessellationEval,
        3 => Stage::Geometry,
        4 => Stage::Fragment,
        5 => Stage::Compute,
        6 => Stage::VertexA,
        7 => Stage::Task,
        8 => Stage::Mesh,
        _ => Stage::VertexB,
    }
}

impl Stage {
    /// Returns the numeric stage index.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Returns a human-readable lowercase stage name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::VertexA | Self::VertexB => "vertex",
            Self::TessellationControl => "tessellation control",
            Self::TessellationEval => "tessellation evaluation",
            Self::Geometry => "geometry",
            Self::Fragment => "fragment",
            Self::Compute => "compute",
            Self::Task => "task",
            Self::Mesh => "mesh",
        }
    }
}
