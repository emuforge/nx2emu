//! `video_core/renderer_vulkan/mesh_vertex_input.h` (upstream reference).
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use nx2_gpu::engines::maxwell_3d::regs::{NUM_VERTEX_ARRAYS, NUM_VERTEX_ATTRIBUTES};

use crate::renderer_vulkan::fixed_pipeline_state::{FixedPipelineState, VertexAttribute};
use crate::renderer_vulkan::vk_graphics_pipeline::{GraphicsPipeline, GraphicsPipelineCacheKey};

/// Only successful native mesh pipelines can lend vertex input to equivalent draws.
/// A failed boot pipeline may otherwise hide an equivalent working cache entry.
#[must_use]
pub fn can_seed_mesh_vertex_input(pipeline: Option<&GraphicsPipeline>) -> bool {
    pipeline.is_some_and(|pipeline| pipeline.is_mesh_pipeline() && !pipeline.failed())
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct VertexInput {
    attribute_types: u64,
    attributes: [VertexAttribute; NUM_VERTEX_ATTRIBUTES],
    binding_divisors: [u32; NUM_VERTEX_ARRAYS],
    vertex_strides: [u16; NUM_VERTEX_ARRAYS],
}

impl Default for VertexInput {
    fn default() -> Self {
        take(&FixedPipelineState::default())
    }
}

/// A native mesh draw's pipeline key holds the vertex input state the last vertex draw left in the
/// registers, which a mesh pipeline has no use for (it has no vertex input state). That split one
/// mesh pipeline into several, each a driver compile the draw waits for (#1986: 99 mesh pipelines
/// in nine Ocarina of Time frames are 80 without it). The first key seen for a pipeline lends its
/// vertex input to every later one, so that they find the pipeline it named.
#[derive(Default)]
pub struct MeshVertexInputs {
    lenders: HashMap<GraphicsPipelineCacheKey, VertexInput>,
}

impl MeshVertexInputs {
    /// Gives `key` the vertex input of the first key equal to it but for that state, recording
    /// `key` as the first when there is none. True when it changed `key`.
    pub fn lend(&mut self, key: &mut GraphicsPipelineCacheKey) -> bool {
        let own = take(&key.state);
        match self.lenders.entry(without_vertex_input(key)) {
            Entry::Vacant(entry) => {
                entry.insert(own);
                false
            }
            Entry::Occupied(entry) => {
                if *entry.get() == own {
                    return false;
                }
                give(&mut key.state, entry.get());
                true
            }
        }
    }

    /// Records `key` as the first of its pipeline unless another one is.
    pub fn add(&mut self, key: &GraphicsPipelineCacheKey) {
        self.lenders.entry(without_vertex_input(key)).or_insert_with(|| take(&key.state));
    }
}

const fn take(state: &FixedPipelineState) -> VertexInput {
    VertexInput {
        attribute_types: state.attribute_types,
        attributes: state.attributes,
        binding_divisors: state.binding_divisors,
        vertex_strides: state.vertex_strides,
    }
}

const fn give(state: &mut FixedPipelineState, input: &VertexInput) {
    state.attribute_types = input.attribute_types;
    state.attributes = input.attributes;
    state.binding_divisors = input.binding_divisors;
    state.vertex_strides = input.vertex_strides;
}

fn without_vertex_input(key: &GraphicsPipelineCacheKey) -> GraphicsPipelineCacheKey {
    let mut key = *key;
    give(&mut key.state, &VertexInput::default());
    key
}
