//! What the renderer reads of `Tegra::Engines::Maxwell3D` and `KeplerCompute` of Lichii: the registers as nx2-gpu names
//! them, and the dirty flags. C++ keeps a pointer to the engine of the bound channel; here they are arguments.

pub use nx2_gpu::engines::maxwell_3d::regs::*;

use crate::dirty_flags::Flags;

/// `RtControl::Map`
pub trait RtControlMap {
    fn map(&self, index: usize) -> u32;
}

impl RtControlMap for RtControl {
    fn map(&self, index: usize) -> u32 {
        (self.raw >> (4 + 3 * index)) & 7
    }
}

pub struct Maxwell3D<'a> {
    pub regs: &'a Regs,
    /// `dirty.flags`
    pub dirty: &'a mut Flags,
}

/// `KeplerCompute::Regs::tsc` and `tic`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputePool {
    pub address: u64,
    pub limit: u32,
}

/// What the texture cache reads of `KeplerCompute`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeplerCompute {
    pub tsc: ComputePool,
    pub tic: ComputePool,
    /// `launch_description.linked_tsc`
    pub linked_tsc: bool,
}

impl KeplerCompute {
    /// Reads the registers of the compute class (words, by method) and its launch description.
    pub fn new(registers: &[u32], launch_description: &[u32]) -> Self {
        let pool = |method: usize| ComputePool {
            address: u64::from(registers[method]) << 32 | u64::from(registers[method + 1]),
            limit: registers[method + 2],
        };
        Self {
            tsc: pool(0x557),
            tic: pool(0x55D),
            linked_tsc: (launch_description[11] >> 30) & 1 != 0,
        }
    }
}
