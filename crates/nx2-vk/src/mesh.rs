//! Draws of task and mesh programs.
//!
//! With bit 0 of `SET_MESH_CONTROL`, the slots of the programs mean something else: slot 1 is a task program and slot 3 its
//! mesh program, or slot 1 is a mesh program when slot 3 is off. Slot 4 has no program then, but a header for what a mesh
//! program writes for whole primitives. This is from the upstream reference (`vk_pipeline_cache.cpp`).
//!
//! `docs/hw/shaders.md` has what these programs read and write, and how one gets its buffers by address.

use std::sync::Arc;

use ash::vk;
use nx2_gpu::EngineState;
use nx2_types::GpuVa;

use crate::buffers::Buffers;
use crate::draw::{Bound, piece};
use crate::gpu::Error;
use crate::programs::Shader;
use crate::record::Recorder;
use crate::regs::Regs;

/// What the registers say about task and mesh programs beside their addresses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Setup {
    /// `SET_MESH_SHADER_A`, `SET_MESH_SHADER_B` and `SET_MESH_INIT_SHADER`.
    pub words: [u32; 3],
    /// The header for whole primitives.
    pub header: Option<[u32; 32]>,
}

/// The address of the task program, and that of the mesh program.
pub fn programs(regs: Regs<'_>) -> (Option<GpuVa>, GpuVa) {
    let first = regs.address(0x2054);
    if regs.get(0x20c0) & 1 != 0 { (Some(first), regs.address(0x20d4)) } else { (None, first) }
}

/// What a mesh program makes: points, lines or triangles.
pub fn topology(regs: Regs<'_>) -> Option<vk::PrimitiveTopology> {
    match regs.get(0x1150) & 0xf {
        0 => Some(vk::PrimitiveTopology::POINT_LIST),
        1 => Some(vk::PrimitiveTopology::LINE_LIST),
        4 => Some(vk::PrimitiveTopology::TRIANGLE_LIST),
        _ => None,
    }
}

/// Reads the setup of a draw. The inner error says why it cannot be used.
pub fn setup(
    recorder: &mut Recorder,
    buffers: &mut Buffers,
    state: &dyn EngineState,
) -> Result<Result<Setup, String>, Error> {
    let regs = Regs(state.registers());
    let words = [0x1150, 0x1154, 0x1158].map(|at| regs.get(at));
    if regs.get(0x2100) & 1 == 0 {
        return Ok(Ok(Setup { words, header: None }));
    }
    let mut bytes = [0; 128];
    match piece(state, buffers, regs.address(0x2114), 128) {
        Ok(from) => buffers.read(recorder, from, &mut bytes)?,
        Err(why) => {
            return Ok(Err(format!("a header for whole primitives {why} is not supported")));
        }
    }
    let all = bytes.as_chunks::<4>().0;
    let header = std::array::from_fn(|at| u32::from_le_bytes(all[at]));
    Ok(Ok(Setup { words, header: Some(header) }))
}

/// Writes the table with the addresses of what these programs read, and gives the 32 bytes that are pushed for it.
pub fn table<'a>(
    recorder: &mut Recorder,
    programs: impl Iterator<Item = (&'a Arc<Shader>, &'a [Bound])> + Clone,
) -> Result<[u8; 32], Error> {
    let gpu = recorder.gpu.clone();
    let address = |buffer| {
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: the buffer is alive, and all buffers are made for this, as `Gpu::has_addresses` is true for these programs.
        unsafe { gpu.device.get_buffer_device_address(&info) }
    };
    let rows = programs.flat_map(|(shader, bound)| {
        let first = shader.first_row.unwrap_or(0) as usize;
        (first..).zip(bound).map(|(row, bound)| {
            // The programs have no textures or images, which the translator refuses here.
            let (part, least) = match *bound {
                Bound::Uniform(part) => (part, 16),
                Bound::Storage(part) => (part, 0),
                Bound::Texture(..) | Bound::Image(_) => return (row, [0; 4]),
            };
            let (at, size) = (address(part.0) + part.1, part.2.max(least));
            (row, [at as u32, (at >> 32) as u32, u32::try_from(size).unwrap_or(u32::MAX), 0])
        })
    });
    let rows: Vec<(usize, [u32; 4])> = rows.collect();
    let count = rows.iter().map(|(row, _)| row + 1).max().unwrap_or(1);
    let (buffer, offset) = recorder.upload(count as u64 * 16, |out| {
        out.fill(0);
        for (row, words) in rows {
            for (out, word) in out[row * 16..].as_chunks_mut::<4>().0.iter_mut().zip(words) {
                *out = word.to_le_bytes();
            }
        }
    })?;
    // Mesa before 25.1 on Intel has them two words further on, so they are there twice.
    let at = (address(buffer) + offset).to_le_bytes();
    let mut pushed = [0; 32];
    pushed[..8].copy_from_slice(&at);
    pushed[8..16].copy_from_slice(&at);
    Ok(pushed)
}
