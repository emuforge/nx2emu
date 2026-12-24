//! What the renderer reads of `Tegra::Engines::Maxwell3D` and `KeplerCompute` of Lichii, as nx2-gpu has them. C++ keeps a
//! pointer to the engine of the bound channel; here they are arguments.

pub use nx2_gpu::engines::kepler_compute::KeplerCompute;
pub use nx2_gpu::engines::maxwell_3d::Maxwell3D;
pub use nx2_gpu::engines::maxwell_3d::regs::*;

/// `RtControl::Map`
pub trait RtControlMap {
    fn map(&self, index: usize) -> u32;
}

impl RtControlMap for RtControl {
    fn map(&self, index: usize) -> u32 {
        (self.raw >> (4 + 3 * index)) & 7
    }
}
