//! `video_core/engines` (upstream reference): the classes that command lists are for.

pub mod const_buffer_info;
pub mod draw_manager;
pub mod engine_upload;
pub mod fermi_2d;
pub mod kepler_compute;
pub mod kepler_memory;
pub mod maxwell_3d;
pub mod maxwell_dma;
pub(crate) mod puller;
pub(crate) mod sw_blitter;

use crate::classes::{Class, METHODS};

/// The engines of a channel (`Tegra::Control::ChannelState`).
pub struct Engines {
    /// The 3D engine.
    pub maxwell_3d: maxwell_3d::Maxwell3D,
    /// The 2D engine.
    pub fermi_2d: fermi_2d::Fermi2D,
    /// The compute engine.
    pub kepler_compute: kepler_compute::KeplerCompute,
    /// The copy engine.
    pub maxwell_dma: maxwell_dma::MaxwellDMA,
    /// Inline to memory.
    pub kepler_memory: kepler_memory::KeplerMemory,
    /// The puller's registers: the channel's own methods.
    pub puller: Vec<u32>,
    /// `native_data_ram`: what macros of this channel keep, those of the 3D and of the compute class.
    pub native_data_ram: Vec<u32>,
}

impl Default for Engines {
    fn default() -> Self {
        Self {
            maxwell_3d: maxwell_3d::Maxwell3D::default(),
            fermi_2d: fermi_2d::Fermi2D::default(),
            kepler_compute: kepler_compute::KeplerCompute::default(),
            maxwell_dma: maxwell_dma::MaxwellDMA::default(),
            kepler_memory: kepler_memory::KeplerMemory::default(),
            puller: vec![0; METHODS],
            native_data_ram: vec![0; crate::mme::DATA_WORDS],
        }
    }
}

impl Engines {
    /// The registers of a class, by method number.
    #[must_use]
    pub fn registers(&self, class: Class) -> &[u32] {
        match class {
            Class::Channel => &self.puller,
            Class::Threed => self.maxwell_3d.regs.reg_array(),
            Class::Compute => &self.kepler_compute.native_registers,
            Class::Copy => self.maxwell_dma.regs.reg_array(),
            Class::Twod => self.fermi_2d.regs.reg_array(),
            Class::Upload => &self.kepler_memory.regs,
        }
    }

    /// The same, to write them.
    pub fn registers_mut(&mut self, class: Class) -> &mut [u32] {
        match class {
            Class::Channel => &mut self.puller,
            Class::Threed => self.maxwell_3d.regs.reg_array_mut(),
            Class::Compute => &mut self.kepler_compute.native_registers,
            Class::Copy => self.maxwell_dma.regs.reg_array_mut(),
            Class::Twod => self.fermi_2d.regs.reg_array_mut(),
            Class::Upload => &mut self.kepler_memory.regs,
        }
    }
}
