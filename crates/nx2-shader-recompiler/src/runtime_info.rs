//! Per-pipeline runtime state passed to the SPIR-V backend (ported from upstream `runtime_info.h`).

use std::collections::BTreeMap;

use crate::frontend::ir::attribute::Attribute;
use crate::varying_state::VaryingState;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum AttributeType {
    #[default]
    Float = 0,
    SignedInt = 1,
    UnsignedInt = 2,
    SignedScaled = 3,
    UnsignedScaled = 4,
    Disabled = 5,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum InputTopology {
    #[default]
    Points,
    Lines,
    LinesAdjacency,
    Triangles,
    TrianglesAdjacency,
}

impl InputTopology {
    /// Returns the number of vertices per input primitive.
    #[must_use]
    pub const fn vertices(self) -> u32 {
        match self {
            Self::Lines => 2,
            Self::LinesAdjacency => 4,
            Self::Triangles => 3,
            Self::TrianglesAdjacency => 6,
            Self::Points => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CompareFunction {
    #[default]
    Never,
    Less,
    Equal,
    LessThanEqual,
    Greater,
    NotEqual,
    GreaterThanEqual,
    Always,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TessPrimitive {
    #[default]
    Isolines,
    Triangles,
    Quads,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TessSpacing {
    #[default]
    Equal,
    FractionalOdd,
    FractionalEven,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TransformFeedbackVarying {
    pub buffer: u32,
    pub stream: u32,
    pub stride: u32,
    pub offset: u32,
    pub components: u32,
}

/// Pipeline runtime configuration specializing SPIR-V code generation.
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeInfo {
    pub generic_input_types: [AttributeType; 32],
    pub previous_stage_stores: VaryingState,
    /// 32-bit mask of generic inputs written per primitive by a preceding mesh shader.
    pub per_primitive_generics: u32,
    pub per_primitive_flat: bool,
    pub primitive_id_location: u32,
    pub mesh_primitive_id_base: bool,
    /// 32-bit mask of generic outputs read screen-linear by the fragment stage.
    pub noperspective_outputs: u32,
    pub scaled_noperspective_inputs: bool,
    pub previous_stage_legacy_stores_mapping: BTreeMap<Attribute, Attribute>,

    pub convert_depth_mode: bool,
    pub force_early_z: bool,
    pub quantize_frag_depth_d24: bool,

    pub tess_primitive: TessPrimitive,
    pub tess_spacing: TessSpacing,
    pub tess_clockwise: bool,

    pub input_topology: InputTopology,

    pub fixed_state_point_size: Option<f32>,
    pub alpha_test_func: Option<CompareFunction>,
    pub alpha_test_reference: f32,

    pub y_negate: bool,

    pub xfb_varyings: [TransformFeedbackVarying; 256],
    pub xfb_count: u32,

    pub color_output_types: [AttributeType; 8],
    pub dual_source_blend: bool,

    pub mesh_as_compute: bool,
    pub mesh_output_binding: u32,
    pub mesh_task_payload_binding: u32,
    pub mesh_task_offsets_binding: u32,
    pub mesh_task_args_binding: u32,
    pub mesh_task_payload_stride: u32,
}

impl Default for RuntimeInfo {
    fn default() -> Self {
        Self {
            generic_input_types: [AttributeType::Float; 32],
            previous_stage_stores: VaryingState::default(),
            per_primitive_generics: 0,
            per_primitive_flat: false,
            primitive_id_location: u32::MAX,
            mesh_primitive_id_base: false,
            noperspective_outputs: 0,
            scaled_noperspective_inputs: false,
            previous_stage_legacy_stores_mapping: BTreeMap::new(),
            convert_depth_mode: false,
            force_early_z: false,
            quantize_frag_depth_d24: false,
            tess_primitive: TessPrimitive::Isolines,
            tess_spacing: TessSpacing::Equal,
            tess_clockwise: false,
            input_topology: InputTopology::Points,
            fixed_state_point_size: None,
            alpha_test_func: None,
            alpha_test_reference: 0.0,
            y_negate: false,
            xfb_varyings: [TransformFeedbackVarying::default(); 256],
            xfb_count: 0,
            color_output_types: [AttributeType::Float; 8],
            dual_source_blend: false,
            mesh_as_compute: false,
            mesh_output_binding: 0,
            mesh_task_payload_binding: u32::MAX,
            mesh_task_offsets_binding: u32::MAX,
            mesh_task_args_binding: u32::MAX,
            mesh_task_payload_stride: 0,
        }
    }
}
